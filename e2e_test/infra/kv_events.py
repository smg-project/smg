"""gRPC SubscribeKvEvents client helper for E2E cache-event assertions."""

from __future__ import annotations

import ipaddress
import queue
import re
import threading
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

from .constants import host_port

_DP_RANK_SUFFIX = re.compile(r"@\d+$")


def is_loopback_target(target: str) -> bool:
    """Whether a gRPC ``host:port`` target points at the local host (shared wall clock)."""
    parsed = urlparse(f"grpc://{target}")
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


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


def _contains_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> bool:
    n = len(needle)
    if n == 0:
        return True
    limit = len(haystack) - n + 1
    if limit <= 0:
        return False
    first = needle[0]
    needle_tuple = tuple(needle)
    for idx in range(limit):
        if haystack[idx] == first and tuple(haystack[idx : idx + n]) == needle_tuple:
            return True
    return False


def _has_blocks_stored(batch: Any, expected_tokens: Sequence[int] | None = None) -> bool:
    if is_load_only_batch(batch) or batch.HasField("snapshot") or not batch.events:
        return False
    for event in batch.events:
        if event.WhichOneof("data") != "stored":
            continue
        if expected_tokens is None:
            return True
        stored_tokens = [token_id for block in event.stored.blocks for token_id in block.token_ids]
        if _contains_subsequence(stored_tokens, expected_tokens):
            return True
    return False


def _rank_of(batch: Any) -> int | None:
    return batch.dp_rank if batch.HasField("dp_rank") else None


def _describe_batch(batch: Any, *, fresh: bool, after_min_ts: bool | None = None) -> str:
    rank = _rank_of(batch)
    snapshot = batch.HasField("snapshot")
    load_only = is_load_only_batch(batch)
    kinds = batch_event_kinds(batch)
    ts_part = "" if after_min_ts is None else f" after_min_ts={after_min_ts}"
    return (
        f"seq={batch.sequence_number} dp_rank={rank} snapshot={snapshot} "
        f"load_only={load_only} fresh={fresh}{ts_part} kinds={kinds}"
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
        self._snapshot_progress: tuple[int, int] | None = None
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

    def _track_snapshot(self, batch: Any) -> None:
        if batch.HasField("snapshot"):
            self._snapshot_progress = _advance_snapshot_progress(
                self._snapshot_progress, batch.snapshot, self.target
            )

    def _consume_drain_item(self, kind: str, payload: Any) -> tuple[int, bool]:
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
            return 0, self._snapshot_progress is None

        self._record_watermark(batch)
        self._track_snapshot(batch)
        return 1, False

    def drain_initial(
        self,
        *,
        timeout: float = 10.0,
        idle_timeout: float = 0.25,
    ) -> int:
        """Drain pre-existing history and snapshot chunks before issuing new traffic.

        Returns once no snapshot is open and either a valid empty ``load_only``
        heartbeat arrives (after flushing any batches already buffered behind it)
        or the stream stays quiet for ``idle_timeout``.
        """
        self._ensure_open()
        if timeout <= 0 or idle_timeout <= 0:
            raise ValueError("timeout and idle_timeout must be positive")
        now = time.monotonic()
        hard_deadline = now + timeout
        drained = 0

        while True:
            remaining = hard_deadline - now
            if remaining <= 0:
                raise AssertionError(
                    f"SubscribeKvEvents drain did not settle within {timeout:.1f}s "
                    f"(target={self.target}, drained={drained}, "
                    f"pending_snapshot={self._snapshot_progress})"
                )
            wait_slice = (
                remaining if self._snapshot_progress is not None else min(idle_timeout, remaining)
            )
            try:
                kind, payload = self._queue.get(timeout=wait_slice)
            except queue.Empty:
                if self._snapshot_progress is None and wait_slice >= idle_timeout:
                    return drained
                raise AssertionError(
                    f"SubscribeKvEvents drain did not settle within {timeout:.1f}s "
                    f"(target={self.target}, drained={drained}, "
                    f"pending_snapshot={self._snapshot_progress})"
                ) from None

            delta, saw_heartbeat = self._consume_drain_item(kind, payload)
            drained += delta
            if saw_heartbeat:
                # Flush any batches already buffered behind the heartbeat while
                # enforcing hard_deadline under continuous producers.
                while True:
                    if time.monotonic() >= hard_deadline:
                        raise AssertionError(
                            f"SubscribeKvEvents drain did not settle within {timeout:.1f}s "
                            f"(target={self.target}, drained={drained}, "
                            f"pending_snapshot={self._snapshot_progress})"
                        )
                    try:
                        next_kind, next_payload = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    extra, _ = self._consume_drain_item(next_kind, next_payload)
                    drained += extra
                if time.monotonic() >= hard_deadline:
                    raise AssertionError(
                        f"SubscribeKvEvents drain did not settle within {timeout:.1f}s "
                        f"(target={self.target}, drained={drained}, "
                        f"pending_snapshot={self._snapshot_progress})"
                    )
                if self._snapshot_progress is None:
                    return drained
            now = time.monotonic()

    def drain_buffered(self, *, timeout: float = 10.0) -> int:
        """Drain batches already buffered in the local queue before ``timeout`` expires."""
        self._ensure_open()
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        hard_deadline = time.monotonic() + timeout
        drained = 0

        while True:
            if time.monotonic() >= hard_deadline:
                raise AssertionError(
                    f"SubscribeKvEvents buffered drain did not settle within {timeout:.1f}s "
                    f"(target={self.target}, drained={drained}, "
                    f"pending_snapshot={self._snapshot_progress})"
                )
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                if self._snapshot_progress is None:
                    return drained
                remaining = hard_deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        f"SubscribeKvEvents buffered drain did not settle within {timeout:.1f}s "
                        f"(target={self.target}, drained={drained}, "
                        f"pending_snapshot={self._snapshot_progress})"
                    ) from None
                try:
                    kind, payload = self._queue.get(timeout=remaining)
                except queue.Empty:
                    raise AssertionError(
                        f"SubscribeKvEvents buffered drain did not settle within {timeout:.1f}s "
                        f"(target={self.target}, drained={drained}, "
                        f"pending_snapshot={self._snapshot_progress})"
                    ) from None
            delta, _ = self._consume_drain_item(kind, payload)
            drained += delta

    def wait_for_blocks_stored(
        self,
        *,
        timeout: float = 10.0,
        expected_tokens: Sequence[int] | None = None,
    ) -> Any:
        """Wait for a fresh, live, non-snapshot batch containing ``KvBlocksStored``.

        Validates stream-wide snapshot chunk ordering and requires any open
        snapshot to complete before accepting a store. When ``expected_tokens``
        is supplied, requires a stored event whose concatenated
        ``KvBlock.token_ids`` contain ``expected_tokens`` as a contiguous
        subsequence.
        """
        self._ensure_open()
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        needle = tuple(expected_tokens) if expected_tokens is not None else None
        if needle is not None and not needle:
            raise ValueError("expected_tokens must be non-empty")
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
            self._track_snapshot(batch)
            fresh = self._is_fresh(batch)
            self._record_watermark(batch)
            if self._snapshot_progress is None and fresh and _has_blocks_stored(batch, needle):
                return batch
            observed.append(_describe_batch(batch, fresh=fresh))

        raise AssertionError(
            f"no fresh KvBlocksStored batch arrived within {timeout:.1f}s "
            f"(target={self.target}, watermark={self._high_water}, "
            f"pending_snapshot={self._snapshot_progress}, "
            f"load_only={load_only_count}, observed={observed})"
        )

    def wait_for_all_blocks_cleared(
        self,
        *,
        timeout: float = 10.0,
        min_timestamp: float | None = None,
    ) -> Any:
        """Wait for a fresh, live, standalone ``AllBlocksCleared`` batch.

        Ignores empty ``load_only`` heartbeats, rejects ``load_only`` batches
        carrying events, validates relay snapshot chunks, rejects stale sequence
        numbers, and (when ``min_timestamp`` is set) skips batches whose
        publisher timestamp predates ``min_timestamp``. Fails immediately on a
        live mixed batch combining ``cleared`` with another event type.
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
            self._track_snapshot(batch)
            fresh = self._is_fresh(batch)
            self._record_watermark(batch)
            after_min_ts = min_timestamp is None or batch.timestamp >= min_timestamp
            if (
                self._snapshot_progress is None
                and fresh
                and after_min_ts
                and is_standalone_all_blocks_cleared(batch)
            ):
                return batch
            if (
                self._snapshot_progress is None
                and fresh
                and after_min_ts
                and _is_mixed_clear_batch(batch)
            ):
                raise AssertionError(
                    f"expected standalone AllBlocksCleared batch before next generation, "
                    f"got mixed batch: "
                    f"{_describe_batch(batch, fresh=fresh, after_min_ts=after_min_ts)} "
                    f"(target={self.target})"
                )
            observed.append(
                _describe_batch(
                    batch,
                    fresh=fresh,
                    after_min_ts=None if min_timestamp is None else after_min_ts,
                )
            )

        raise AssertionError(
            f"no standalone AllBlocksCleared batch arrived within {timeout:.1f}s "
            f"before next generation (target={self.target}, watermark={self._high_water}, "
            f"pending_snapshot={self._snapshot_progress}, "
            f"load_only={load_only_count}, observed={observed})"
        )
