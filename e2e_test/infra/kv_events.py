"""gRPC SubscribeKvEvents client helper for E2E cache-event assertions."""

from __future__ import annotations

import queue
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse

from .constants import host_port

_DP_RANK_SUFFIX = re.compile(r"@\d+$")


def grpc_target_from_worker_url(url: str) -> str:
    """Convert a gateway worker URL (``grpc://host:port``) to a gRPC channel target."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"worker URL must be a non-empty string, got {url!r}")
    normalized = _DP_RANK_SUFFIX.sub("", url.strip().rstrip("/"))
    parsed = urlparse(normalized)
    if parsed.scheme.lower() != "grpc":
        raise ValueError(f"expected a grpc:// worker URL, got {url!r}")
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError(f"gRPC worker URL {url!r} must not contain a path, query, or fragment")
    host = parsed.hostname
    if not host:
        raise ValueError(f"gRPC worker URL {url!r} is missing a hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"gRPC worker URL {url!r} has an invalid port: {exc}") from None
    if port is None:
        raise ValueError(f"gRPC worker URL {url!r} must include an explicit port")
    return host_port(host, port)


def is_load_only_batch(batch: Any) -> bool:
    """Whether ``batch`` is flagged ``EngineLoad.load_only`` (skipped by gateway indexing)."""
    return batch.HasField("load") and batch.load.load_only


def batch_event_kinds(batch: Any) -> tuple[str, ...]:
    """Return the ``KvCacheEvent.data`` oneof field name for each event in ``batch``."""
    return tuple(event.WhichOneof("data") or "empty" for event in batch.events)


def is_standalone_all_blocks_cleared(batch: Any) -> bool:
    """Whether ``batch`` is a live, non-snapshot, non-load-only batch with only cleared events."""
    if is_load_only_batch(batch) or batch.HasField("snapshot") or not batch.events:
        return False
    return all(event.WhichOneof("data") == "cleared" for event in batch.events)


def _is_mixed_clear_batch(batch: Any) -> bool:
    if is_load_only_batch(batch) or batch.HasField("snapshot") or not batch.events:
        return False
    kinds = batch_event_kinds(batch)
    return "cleared" in kinds and any(kind != "cleared" for kind in kinds)


def _has_blocks_stored(batch: Any) -> bool:
    if is_load_only_batch(batch) or batch.HasField("snapshot") or not batch.events:
        return False
    return any(event.WhichOneof("data") == "stored" for event in batch.events)


def _rank_of(batch: Any) -> int | None:
    return batch.dp_rank if batch.HasField("dp_rank") else None


def _describe_batch(batch: Any, *, fresh: bool) -> str:
    rank = _rank_of(batch)
    snapshot = batch.HasField("snapshot")
    load_only = is_load_only_batch(batch)
    kinds = batch_event_kinds(batch)
    return (
        f"seq={batch.sequence_number} dp_rank={rank} snapshot={snapshot} "
        f"load_only={load_only} fresh={fresh} kinds={kinds}"
    )


def _advance_snapshot_progress(
    progress: tuple[int, int] | None,
    snap: Any,
    target: str,
) -> tuple[int, int] | None:
    """Advance stream-wide snapshot chunk progress (matching gateway subscription.rs)."""
    index, count = snap.index, snap.count
    if index == 0 and count > 0:
        return (1, count) if count > 1 else None
    if progress is not None and count == progress[1] and index == progress[0]:
        next_index = index + 1
        return (next_index, count) if next_index < count else None
    raise AssertionError(
        f"malformed snapshot chunk sequence: expected={progress}, "
        f"got index={index} count={count} (target={target})"
    )


class VllmKvEventStream:
    """Context-managed gRPC ``SubscribeKvEvents`` subscriber for a vLLM worker.

    A background reader thread buffers streamed ``KvEventBatch`` messages into a
    queue so callers can issue HTTP requests (such as ``POST /flush_cache``) and
    assert on events emitted before, during, or immediately after those requests.
    Exiting the context cancels the RPC, joins the reader thread, and closes the
    channel.
    """

    def __init__(
        self,
        target: str,
        *,
        start_sequence_number: int = 0,
        load_records_before_first_batch: bool = True,
        connect_timeout: float = 10.0,
        stream_timeout: float | None = 120.0,
    ) -> None:
        self.target = target
        self._start_sequence_number = start_sequence_number
        self._load_records_before_first_batch = load_records_before_first_batch
        self._connect_timeout = connect_timeout
        self._stream_timeout = stream_timeout
        self._channel: Any = None
        self._call: Any = None
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._ready = threading.Event()
        self._ready_error: BaseException | None = None
        self._high_water: dict[int | None, int] = {}
        self._closed = False

    def __enter__(self) -> VllmKvEventStream:
        if self._channel is not None or self._closed:
            raise RuntimeError("VllmKvEventStream cannot be entered more than once")
        try:
            import grpc
            from smg_grpc_proto import vllm_engine_pb2_grpc
            from smg_grpc_proto.generated import common_pb2
        except ImportError as exc:
            raise RuntimeError(
                "VllmKvEventStream requires grpcio and smg-grpc-proto packages"
            ) from exc

        try:
            self._channel = grpc.insecure_channel(self.target)
            stub = vllm_engine_pb2_grpc.VllmEngineStub(self._channel)
            request = common_pb2.SubscribeKvEventsRequest(
                start_sequence_number=self._start_sequence_number,
                load_records_before_first_batch=self._load_records_before_first_batch,
            )
            self._call = stub.SubscribeKvEvents(request, timeout=self._stream_timeout)
            self._thread = threading.Thread(
                target=self._read_loop,
                name=f"kv-events-{self.target}",
                daemon=True,
            )
            self._thread.start()
            if not self._ready.wait(timeout=self._connect_timeout):
                raise TimeoutError(
                    f"SubscribeKvEvents to {self.target} did not return initial metadata "
                    f"within {self._connect_timeout:.1f}s"
                )
            if self._ready_error is not None:
                raise self._ready_error
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Cancel the stream, join the reader thread, and close the gRPC channel."""
        self._closed = True
        call = self._call
        if call is not None:
            call.cancel()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        channel = self._channel
        if channel is not None:
            self._channel = None
            channel.close()

    def _read_loop(self) -> None:
        import grpc

        assert self._call is not None
        try:
            self._call.initial_metadata()
            if not self._call.is_active() and self._call.code() != grpc.StatusCode.OK:
                for batch in self._call:
                    self._queue.put(("batch", batch))
                raise RuntimeError(
                    f"SubscribeKvEvents failed with {self._call.code()}: {self._call.details()}"
                )
            self._ready.set()
            for batch in self._call:
                self._queue.put(("batch", batch))
            self._queue.put(("eof", None))
        except BaseException as exc:
            if not self._ready.is_set():
                self._ready_error = exc
                self._ready.set()
            self._queue.put(("error", exc))

    def _ensure_open(self) -> None:
        if self._closed or self._thread is None:
            raise RuntimeError("VllmKvEventStream is not open")

    def _is_fresh(self, batch: Any) -> bool:
        rank = _rank_of(batch)
        prev = self._high_water.get(rank)
        return prev is None or batch.sequence_number > prev

    def _record_watermark(self, batch: Any) -> None:
        if is_load_only_batch(batch):
            return
        rank = _rank_of(batch)
        prev = self._high_water.get(rank)
        if prev is None or batch.sequence_number > prev:
            self._high_water[rank] = batch.sequence_number

    def _consume_drain_item(
        self,
        kind: str,
        payload: Any,
        snapshot_progress: tuple[int, int] | None,
    ) -> tuple[tuple[int, int] | None, int, bool]:
        if kind == "eof":
            raise AssertionError(
                f"SubscribeKvEvents stream closed during drain (target={self.target})"
            )
        if kind == "error":
            raise AssertionError(
                f"SubscribeKvEvents stream failed during drain (target={self.target}): {payload}"
            ) from payload

        batch = payload
        if is_load_only_batch(batch):
            if batch.events:
                raise AssertionError(
                    f"load_only batch unexpectedly carried KV events: "
                    f"{_describe_batch(batch, fresh=False)} (target={self.target})"
                )
            return snapshot_progress, 0, snapshot_progress is None

        self._record_watermark(batch)
        if batch.HasField("snapshot"):
            snapshot_progress = _advance_snapshot_progress(
                snapshot_progress, batch.snapshot, self.target
            )
        return snapshot_progress, 1, False

    def drain_initial(
        self,
        *,
        timeout: float = 10.0,
        idle_timeout: float = 0.25,
        require_heartbeat: bool = False,
    ) -> int:
        """Drain pre-existing history and snapshot chunks before issuing new traffic.

        When ``require_heartbeat`` is True, returns only after any open snapshot
        completes, a valid empty ``load_only`` heartbeat arrives, and all batches
        already buffered behind it are drained. Otherwise also settles after
        ``idle_timeout`` of silence once no snapshot is open.
        """
        self._ensure_open()
        if timeout <= 0 or (not require_heartbeat and idle_timeout <= 0):
            raise ValueError("timeout and idle_timeout must be positive")
        now = time.monotonic()
        hard_deadline = now + timeout
        drained = 0
        snapshot_progress: tuple[int, int] | None = None

        while True:
            remaining = hard_deadline - now
            if remaining <= 0:
                raise AssertionError(
                    f"SubscribeKvEvents drain did not settle within {timeout:.1f}s "
                    f"(target={self.target}, drained={drained}, "
                    f"pending_snapshot={snapshot_progress})"
                )
            wait_slice = (
                remaining
                if (require_heartbeat or snapshot_progress is not None)
                else min(idle_timeout, remaining)
            )
            try:
                kind, payload = self._queue.get(timeout=wait_slice)
            except queue.Empty:
                if (
                    not require_heartbeat
                    and snapshot_progress is None
                    and wait_slice >= idle_timeout
                ):
                    return drained
                raise AssertionError(
                    f"SubscribeKvEvents drain did not settle within {timeout:.1f}s "
                    f"(target={self.target}, drained={drained}, "
                    f"pending_snapshot={snapshot_progress})"
                ) from None

            snapshot_progress, delta, saw_heartbeat = self._consume_drain_item(
                kind, payload, snapshot_progress
            )
            drained += delta
            if saw_heartbeat:
                # Flush any batches already buffered behind the heartbeat so a
                # pre-POST boundary cannot leave an earlier clear in the queue.
                while True:
                    try:
                        next_kind, next_payload = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    snapshot_progress, extra, _ = self._consume_drain_item(
                        next_kind, next_payload, snapshot_progress
                    )
                    drained += extra
                if snapshot_progress is None:
                    return drained
            now = time.monotonic()

    def drain_until_heartbeat(self, *, timeout: float = 10.0) -> int:
        """Drain until no snapshot is open, a valid ``load_only`` heartbeat arrives,
        and no further buffered batches remain in the local queue."""
        return self.drain_initial(timeout=timeout, require_heartbeat=True)

    def wait_for_blocks_stored(self, *, timeout: float = 10.0) -> Any:
        """Wait for a fresh, live, non-snapshot batch containing ``KvBlocksStored``."""
        self._ensure_open()
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        deadline = time.monotonic() + timeout
        observed: list[str] = []
        load_only_count = 0

        while (remaining := deadline - time.monotonic()) > 0:
            try:
                kind, payload = self._queue.get(timeout=remaining)
            except queue.Empty:
                break
            if kind == "eof":
                raise AssertionError(
                    f"SubscribeKvEvents stream closed while waiting for KvBlocksStored "
                    f"(target={self.target}, observed={observed})"
                )
            if kind == "error":
                raise AssertionError(
                    f"SubscribeKvEvents stream failed while waiting for KvBlocksStored "
                    f"(target={self.target}, observed={observed}): {payload}"
                ) from payload

            batch = payload
            if is_load_only_batch(batch):
                if batch.events:
                    raise AssertionError(
                        f"load_only batch unexpectedly carried KV events: "
                        f"{_describe_batch(batch, fresh=False)} (target={self.target})"
                    )
                load_only_count += 1
                continue
            fresh = self._is_fresh(batch)
            self._record_watermark(batch)
            if fresh and _has_blocks_stored(batch):
                return batch
            observed.append(_describe_batch(batch, fresh=fresh))

        raise AssertionError(
            f"no fresh KvBlocksStored batch arrived within {timeout:.1f}s "
            f"(target={self.target}, watermark={self._high_water}, "
            f"load_only={load_only_count}, observed={observed})"
        )

    def wait_for_all_blocks_cleared(self, *, timeout: float = 10.0) -> Any:
        """Wait for a fresh, live, standalone ``AllBlocksCleared`` batch.

        Ignores empty ``load_only`` heartbeats, rejects ``load_only`` batches
        carrying events, relay snapshot chunks, and stale sequence numbers, and
        fails immediately on a live mixed batch combining ``cleared`` with
        another event type.
        """
        self._ensure_open()
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        deadline = time.monotonic() + timeout
        observed: list[str] = []
        load_only_count = 0

        while (remaining := deadline - time.monotonic()) > 0:
            try:
                kind, payload = self._queue.get(timeout=remaining)
            except queue.Empty:
                break
            if kind == "eof":
                raise AssertionError(
                    f"SubscribeKvEvents stream closed while waiting for standalone "
                    f"AllBlocksCleared (target={self.target}, observed={observed})"
                )
            if kind == "error":
                raise AssertionError(
                    f"SubscribeKvEvents stream failed while waiting for standalone "
                    f"AllBlocksCleared (target={self.target}, observed={observed}): {payload}"
                ) from payload

            batch = payload
            if is_load_only_batch(batch):
                if batch.events:
                    raise AssertionError(
                        f"load_only batch unexpectedly carried KV events: "
                        f"{_describe_batch(batch, fresh=False)} (target={self.target})"
                    )
                load_only_count += 1
                continue
            fresh = self._is_fresh(batch)
            self._record_watermark(batch)
            if fresh and is_standalone_all_blocks_cleared(batch):
                return batch
            if fresh and _is_mixed_clear_batch(batch):
                raise AssertionError(
                    f"expected standalone AllBlocksCleared batch before next generation, "
                    f"got mixed batch: {_describe_batch(batch, fresh=fresh)} "
                    f"(target={self.target})"
                )
            observed.append(_describe_batch(batch, fresh=fresh))

        raise AssertionError(
            f"no standalone AllBlocksCleared batch arrived within {timeout:.1f}s "
            f"before next generation (target={self.target}, watermark={self._high_water}, "
            f"load_only={load_only_count}, observed={observed})"
        )
