"""Unit tests for the gRPC SubscribeKvEvents E2E helper (no GPU required)."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent import futures
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from infra import constants
from infra.constants import DEFAULT_HOST, host_port
from infra.kv_events import (
    VllmKvEventStream,
    grpc_target_from_worker_url,
    is_load_only_batch,
    is_loopback_target,
    is_standalone_all_blocks_cleared,
)


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("127.0.0.1:50111", True),
        ("[::1]:50111", True),
        ("localhost:50111", True),
        ("10.0.0.5:30000", False),
        ("worker.internal:30000", False),
        ("", False),
    ],
)
def test_is_loopback_target(target: str, expected: bool) -> None:
    assert is_loopback_target(target) is expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("grpc://127.0.0.1:50111", "127.0.0.1:50111"),
        ("grpc://127.0.0.1:50111/", "127.0.0.1:50111"),
        ("grpc://127.0.0.1:50111@0", "127.0.0.1:50111"),
        ("grpc://[::1]:50111", "[::1]:50111"),
        ("grpc://[::1]:50111@1/", "[::1]:50111"),
        ("GRPC://worker.internal:30000", "worker.internal:30000"),
    ],
)
def test_grpc_target_from_worker_url_accepts_valid_urls(url: str, expected: str) -> None:
    assert grpc_target_from_worker_url(url) == expected


@pytest.mark.parametrize(
    ("url", "fragment"),
    [
        ("", "non-empty"),
        ("http://127.0.0.1:8000", "grpc://"),
        ("grpc://127.0.0.1", "explicit port"),
        ("grpc://:50111", "missing a hostname"),
        ("grpc://127.0.0.1:notaport", "invalid port"),
    ],
)
def test_grpc_target_from_worker_url_rejects_invalid_urls(url: str, fragment: str) -> None:
    with pytest.raises(ValueError, match=fragment):
        grpc_target_from_worker_url(url)


def _fake_tokenize(text: str) -> list[int]:
    """Deterministic byte-level tokenizer used by the loopback fake gateway and worker."""
    return [b + 256 for b in text.encode("utf-8")]


def _stored_batch(
    common_pb2: Any,
    seq: int,
    *,
    dp_rank: int = 0,
    block_hash: int = 101,
    token_ids: list[int] | None = None,
) -> Any:
    raw = list(range(16)) if token_ids is None else list(token_ids)
    blocks = [
        common_pb2.KvBlock(
            block_hash=block_hash + idx,
            token_ids=raw[offset : offset + 16],
            block_size=16,
        )
        for idx, offset in enumerate(range(0, max(16, len(raw) - (len(raw) % 16)), 16))
        if len(raw[offset : offset + 16]) == 16
    ]
    if not blocks:
        blocks = [
            common_pb2.KvBlock(block_hash=block_hash, token_ids=raw, block_size=len(raw) or 16)
        ]
    return common_pb2.KvEventBatch(
        sequence_number=seq,
        timestamp=time.time(),
        dp_rank=dp_rank,
        events=[
            common_pb2.KvCacheEvent(
                event_id=seq + 1,
                stored=common_pb2.KvBlocksStored(blocks=blocks),
            )
        ],
    )


def _removed_batch(common_pb2: Any, seq: int, *, dp_rank: int = 0) -> Any:
    return common_pb2.KvEventBatch(
        sequence_number=seq,
        timestamp=time.time(),
        dp_rank=dp_rank,
        events=[
            common_pb2.KvCacheEvent(
                event_id=seq + 1,
                removed=common_pb2.KvBlocksRemoved(block_hashes=[101]),
            )
        ],
    )


def _cleared_batch(
    common_pb2: Any,
    seq: int,
    *,
    dp_rank: int = 0,
    with_load: bool = True,
    timestamp: float | None = None,
) -> Any:
    batch = common_pb2.KvEventBatch(
        sequence_number=seq,
        timestamp=time.time() if timestamp is None else timestamp,
        dp_rank=dp_rank,
        events=[
            common_pb2.KvCacheEvent(
                event_id=seq + 1,
                cleared=common_pb2.KvCacheCleared(),
            )
        ],
    )
    if with_load:
        batch.load.CopyFrom(common_pb2.EngineLoad(load_only=False, sample=seq + 1))
    return batch


def _load_only_batch(common_pb2: Any, seq: int, *, dp_rank: int = 0) -> Any:
    return common_pb2.KvEventBatch(
        sequence_number=seq,
        timestamp=time.time(),
        dp_rank=dp_rank,
        load=common_pb2.EngineLoad(load_only=True, sample=1),
    )


def _snapshot_chunk(
    common_pb2: Any,
    seq: int,
    *,
    index: int,
    count: int,
    dp_rank: int = 0,
    include_clear: bool = False,
) -> Any:
    events = []
    if include_clear:
        events.append(common_pb2.KvCacheEvent(event_id=0, cleared=common_pb2.KvCacheCleared()))
    events.append(
        common_pb2.KvCacheEvent(
            event_id=0,
            stored=common_pb2.KvBlocksStored(
                blocks=[
                    common_pb2.KvBlock(
                        block_hash=200 + index,
                        token_ids=list(range(16)),
                        block_size=16,
                    )
                ]
            ),
        )
    )
    return common_pb2.KvEventBatch(
        sequence_number=seq,
        timestamp=time.time(),
        dp_rank=dp_rank,
        events=events,
        snapshot=common_pb2.KvSnapshotChunk(index=index, count=count, blocks=count),
    )


class _StreamController:
    """Thread-safe queue feeding a loopback ``SubscribeKvEvents`` RPC."""

    def __init__(self) -> None:
        self._items: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.subscribed = threading.Event()
        self.cancelled = threading.Event()
        self.requests: list[Any] = []

    def push(self, batch: Any) -> None:
        self._items.put(("batch", batch))

    def close_eof(self) -> None:
        self._items.put(("eof", None))

    def abort(self, code_name: str, detail: str = "injected error") -> None:
        self._items.put(("abort", (code_name, detail)))

    def serve(self, request: Any, context: Any, grpc_mod: Any) -> Iterator[Any]:
        self.requests.append(request)
        context.add_callback(self.cancelled.set)
        context.send_initial_metadata(())
        self.subscribed.set()
        while context.is_active():
            try:
                kind, payload = self._items.get(timeout=0.05)
            except queue.Empty:
                continue
            if kind == "batch":
                yield payload
            elif kind == "eof":
                return
            elif kind == "abort":
                code_name, detail = payload
                context.abort(getattr(grpc_mod.StatusCode, code_name), detail)


@contextmanager
def _fake_vllm_server(
    handler: Callable[[Any, Any], Iterator[Any]] | None = None,
) -> Iterator[tuple[str, _StreamController, Any]]:
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("smg_grpc_proto")
    from smg_grpc_proto import vllm_engine_pb2_grpc
    from smg_grpc_proto.generated import common_pb2

    controller = _StreamController()

    class FakeVllmEngine(vllm_engine_pb2_grpc.VllmEngineServicer):
        def SubscribeKvEvents(self, request: Any, context: Any) -> Iterator[Any]:
            if handler is not None:
                return handler(request, context)
            return controller.serve(request, context, grpc)

    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        server = grpc.server(pool)
        vllm_engine_pb2_grpc.add_VllmEngineServicer_to_server(FakeVllmEngine(), server)
        port = server.add_insecure_port(host_port(DEFAULT_HOST, 0))
        assert port > 0
        server.start()
        try:
            yield host_port(DEFAULT_HOST, port), controller, common_pb2
        finally:
            controller.close_eof()
            server.stop(0).wait(timeout=2)


def test_immediate_standalone_all_blocks_cleared_passes_and_ignores_heartbeats() -> None:
    """Fixed vLLM: FlushCache immediately emits standalone AllBlocksCleared before next gen."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            # First live heartbeat at seq=0 must not pollute the sequence watermark.
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            assert sub.drain_initial(timeout=2.0, idle_timeout=0.05) == 0

            # Populate request stores first block at seq=0.
            ctrl.push(_stored_batch(common_pb2, seq=0))
            stored = sub.wait_for_blocks_stored(timeout=2.0)
            assert stored.sequence_number == 0

            # FlushCache emits a load_only heartbeat followed by standalone AllBlocksCleared
            # stamped with EngineLoad(load_only=False).
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            ctrl.push(_cleared_batch(common_pb2, seq=1, with_load=True))
            cleared = sub.wait_for_all_blocks_cleared(timeout=2.0)
            assert cleared.sequence_number == 1
            assert is_standalone_all_blocks_cleared(cleared)
            assert not is_load_only_batch(cleared)

        assert ctrl.cancelled.wait(timeout=2.0)
        assert sub._thread is not None and not sub._thread.is_alive()


def test_wait_for_all_blocks_cleared_times_out_when_only_heartbeats_arrive() -> None:
    """When only load_only heartbeats arrive after store, wait_for_all_blocks_cleared times out."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            sub.drain_initial(timeout=2.0, idle_timeout=0.05)

            ctrl.push(_stored_batch(common_pb2, seq=0))
            sub.wait_for_blocks_stored(timeout=2.0)

            ctrl.push(_load_only_batch(common_pb2, seq=0))
            with pytest.raises(AssertionError, match="no standalone AllBlocksCleared batch"):
                sub.wait_for_all_blocks_cleared(timeout=0.2)


def test_load_only_batch_carrying_events_is_rejected() -> None:
    """Gateway indexing skips every load_only batch; any load_only batch with events must fail."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        bad_clear = common_pb2.KvEventBatch(
            sequence_number=1,
            dp_rank=0,
            events=[common_pb2.KvCacheEvent(event_id=1, cleared=common_pb2.KvCacheCleared())],
            load=common_pb2.EngineLoad(load_only=True, sample=2),
        )
        assert is_load_only_batch(bad_clear)
        assert not is_standalone_all_blocks_cleared(bad_clear)

        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            sub.drain_initial(timeout=2.0, idle_timeout=0.05)

            rejection = r"^load_only batch unexpectedly carried KV events"
            ctrl.push(bad_clear)
            with pytest.raises(AssertionError, match=rejection):
                sub.wait_for_all_blocks_cleared(timeout=2.0)

            ctrl.push(bad_clear)
            with pytest.raises(AssertionError, match=rejection):
                sub.wait_for_blocks_stored(timeout=2.0)

            ctrl.push(bad_clear)
            with pytest.raises(AssertionError, match=rejection):
                sub.drain_initial(timeout=2.0, idle_timeout=2.0)


def test_multi_rank_snapshot_completes_with_global_chunk_progress_and_per_rank_watermarks() -> None:
    """Multi-rank snapshots share one stream-wide index/count while watermarks stay per rank."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(
                _snapshot_chunk(common_pb2, seq=10, index=0, count=2, dp_rank=0, include_clear=True)
            )
            ctrl.push(
                _snapshot_chunk(
                    common_pb2, seq=20, index=1, count=2, dp_rank=1, include_clear=False
                )
            )
            ctrl.push(_load_only_batch(common_pb2, seq=10, dp_rank=0))

            assert sub.drain_initial(timeout=0.5, idle_timeout=0.05) == 2

            # Watermarks remain tracked independently per rank.
            ctrl.push(_cleared_batch(common_pb2, seq=10, dp_rank=0))
            ctrl.push(_cleared_batch(common_pb2, seq=20, dp_rank=1))
            with pytest.raises(AssertionError, match="fresh=False"):
                sub.wait_for_all_blocks_cleared(timeout=0.2)

            ctrl.push(_cleared_batch(common_pb2, seq=21, dp_rank=1))
            cleared = sub.wait_for_all_blocks_cleared(timeout=2.0)
            assert (cleared.dp_rank, cleared.sequence_number) == (1, 21)


def test_wrong_events_only_fail_and_report_observed_batches() -> None:
    """Store, remove, and empty batches must never satisfy wait_for_all_blocks_cleared."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            sub.drain_initial(timeout=2.0, idle_timeout=0.05)

            ctrl.push(_stored_batch(common_pb2, seq=1))
            ctrl.push(_removed_batch(common_pb2, seq=2))
            ctrl.push(common_pb2.KvEventBatch(sequence_number=3, dp_rank=0))

            with pytest.raises(AssertionError) as exc_info:
                sub.wait_for_all_blocks_cleared(timeout=0.2)
            msg = str(exc_info.value)
            assert "kinds=('stored',)" in msg
            assert "kinds=('removed',)" in msg
            assert "kinds=()" in msg


def test_mixed_cleared_and_stored_batch_fails_immediately() -> None:
    """A non-standalone batch combining cleared + stored must be rejected immediately."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            sub.drain_initial(timeout=2.0, idle_timeout=0.05)

            mixed = common_pb2.KvEventBatch(
                sequence_number=1,
                dp_rank=0,
                events=[
                    common_pb2.KvCacheEvent(event_id=1, cleared=common_pb2.KvCacheCleared()),
                    common_pb2.KvCacheEvent(
                        event_id=2,
                        stored=common_pb2.KvBlocksStored(
                            blocks=[
                                common_pb2.KvBlock(
                                    block_hash=99, token_ids=list(range(16)), block_size=16
                                )
                            ]
                        ),
                    ),
                ],
            )
            ctrl.push(mixed)

            start = time.monotonic()
            with pytest.raises(AssertionError, match="mixed batch"):
                sub.wait_for_all_blocks_cleared(timeout=5.0)
            assert time.monotonic() - start < 2.0


def test_snapshot_chunk_cleared_event_does_not_count_as_live_flush_clear() -> None:
    """Relay snapshot chunk 0 begins with a synthesized cleared event; it is not a flush clear."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            sub.drain_initial(timeout=2.0, idle_timeout=0.05)

            snap = common_pb2.KvEventBatch(
                sequence_number=5,
                dp_rank=0,
                events=[common_pb2.KvCacheEvent(event_id=0, cleared=common_pb2.KvCacheCleared())],
                snapshot=common_pb2.KvSnapshotChunk(index=0, count=1, blocks=0),
            )
            assert not is_standalone_all_blocks_cleared(snap)
            ctrl.push(snap)

            with pytest.raises(AssertionError, match="snapshot=True"):
                sub.wait_for_all_blocks_cleared(timeout=0.2)


def test_historical_clear_and_snapshot_drained_before_flush_cannot_falsely_pass() -> None:
    """Warmup clears and snapshots replayed on subscribe are drained and never satisfy flush."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            # Multi-chunk snapshot + historical warmup clear + live heartbeat barrier.
            ctrl.push(_snapshot_chunk(common_pb2, seq=9, index=0, count=2, include_clear=True))
            ctrl.push(_snapshot_chunk(common_pb2, seq=10, index=1, count=2, include_clear=False))
            ctrl.push(_cleared_batch(common_pb2, seq=11))
            ctrl.push(_load_only_batch(common_pb2, seq=11))

            assert sub.drain_initial(timeout=2.0, idle_timeout=0.05) == 3

            # Populate stores fresh block at seq=12.
            ctrl.push(_stored_batch(common_pb2, seq=12))
            stored = sub.wait_for_blocks_stored(timeout=2.0)
            assert stored.sequence_number == 12

            # A stale/replayed clear at seq<=12 must not satisfy wait_for_all_blocks_cleared.
            ctrl.push(_cleared_batch(common_pb2, seq=11))
            with pytest.raises(AssertionError, match="fresh=False"):
                sub.wait_for_all_blocks_cleared(timeout=0.2)

            # A fresh standalone clear at seq=13 passes.
            ctrl.push(_cleared_batch(common_pb2, seq=13))
            cleared = sub.wait_for_all_blocks_cleared(timeout=2.0)
            assert cleared.sequence_number == 13


def test_drain_initial_settles_quiet_stream_without_load_heartbeats() -> None:
    """Servers without load_only heartbeats settle after idle_timeout once snapshots finish."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_cleared_batch(common_pb2, seq=1, with_load=False))
            assert sub.drain_initial(timeout=2.0, idle_timeout=0.05) == 1

            ctrl.push(_cleared_batch(common_pb2, seq=2, with_load=False))
            cleared = sub.wait_for_all_blocks_cleared(timeout=2.0)
            assert cleared.sequence_number == 2


def test_unimplemented_subscribe_raises_immediately_on_enter() -> None:
    grpc = pytest.importorskip("grpc")

    def abort_unimplemented(request: Any, context: Any) -> Iterator[Any]:
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "KV cache events not enabled")
        return iter(())

    with _fake_vllm_server(handler=abort_unimplemented) as (target, _, _):
        with pytest.raises(grpc.RpcError) as exc_info:
            with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=5.0):
                pass
        assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED


def test_mid_stream_error_and_eof_fail_fast() -> None:
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            sub.drain_initial(timeout=2.0, idle_timeout=0.05)
            ctrl.abort("DATA_LOSS", "relay fell behind")
            start = time.monotonic()
            with pytest.raises(AssertionError, match="DATA_LOSS|relay fell behind"):
                sub.wait_for_all_blocks_cleared(timeout=5.0)
            assert time.monotonic() - start < 2.0

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            sub.drain_initial(timeout=2.0, idle_timeout=0.05)
            ctrl.close_eof()
            start = time.monotonic()
            with pytest.raises(AssertionError, match="stream closed"):
                sub.wait_for_all_blocks_cleared(timeout=5.0)
            assert time.monotonic() - start < 2.0


def test_late_snapshot_during_wait_for_blocks_stored_is_skipped() -> None:
    """Snapshot chunks arriving after drain_initial must not satisfy wait_for_blocks_stored."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            sub.drain_initial(timeout=1.0, idle_timeout=0.05)
            ctrl.push(_snapshot_chunk(common_pb2, seq=4, index=0, count=1, include_clear=True))
            ctrl.push(_stored_batch(common_pb2, seq=5))
            stored = sub.wait_for_blocks_stored(timeout=2.0)
            assert stored.sequence_number == 5
            assert not stored.HasField("snapshot")


def test_stream_lifecycle_guards_and_connect_timeout() -> None:
    release = threading.Event()

    def stall_headers(request: Any, context: Any) -> Iterator[Any]:
        release.wait(timeout=5.0)
        return iter(())

    with _fake_vllm_server(handler=stall_headers) as (target, _, _):
        try:
            with pytest.raises(TimeoutError, match="initial metadata"):
                with VllmKvEventStream(target, connect_timeout=0.15, stream_timeout=5.0):
                    pass
        finally:
            release.set()

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        stream = VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0)
        with pytest.raises(RuntimeError, match="not open"):
            stream.wait_for_all_blocks_cleared(timeout=0.1)
        with stream:
            ctrl.push(_load_only_batch(common_pb2, seq=0))
            with pytest.raises(ValueError, match="positive"):
                stream.wait_for_all_blocks_cleared(timeout=0)
            with pytest.raises(ValueError, match="positive"):
                stream.wait_for_blocks_stored(timeout=-1)
            with pytest.raises(RuntimeError, match="more than once"):
                stream.__enter__()
        with pytest.raises(RuntimeError, match="not open"):
            stream.wait_for_all_blocks_cleared(timeout=0.1)


@contextmanager
def _fake_flush_gateway(
    worker_url: str,
    on_flush: Callable[[], None],
) -> Iterator[Any]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length else b""
            if self.path == "/v1/tokenize":
                req = json.loads(body.decode("utf-8"))
                prompt = req["prompt"]
                tokens = _fake_tokenize(prompt)
                payload = json.dumps(
                    {"tokens": tokens, "count": len(tokens), "char_count": len(prompt)}
                ).encode("utf-8")
            elif self.path == "/flush_cache":
                on_flush()
                payload = json.dumps(
                    {
                        "status": "success",
                        "workers_flushed": 1,
                        "total_workers": 1,
                        "total_grpc_workers": 1,
                    }
                ).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    gateway = SimpleNamespace(
        base_url=f"http://127.0.0.1:{port}",
        list_workers=lambda strict=False: [SimpleNamespace(url=worker_url)],
    )
    try:
        yield gateway
    finally:
        server.shutdown()
        thread.join(timeout=2.0)
        server.server_close()


def _set_runtime(monkeypatch: pytest.MonkeyPatch, runtime: str) -> None:
    monkeypatch.setattr(constants, "_RUNTIME_CACHE", None)
    monkeypatch.setenv("E2E_RUNTIME", runtime)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
@pytest.mark.parametrize("emit_clear_on_flush", [True, False])
def test_vllm_flush_cache_e2e_test_requires_immediate_all_blocks_cleared(
    monkeypatch: pytest.MonkeyPatch,
    emit_clear_on_flush: bool,
) -> None:
    """Exercise TestFlushCacheVllm directly against a loopback worker + gateway.

    Passes when FlushCache emits a standalone AllBlocksCleared before the next
    generation; fails before issuing the post-flush generation when the clear
    stays queued until the following scheduler step (#12745 / #13121).
    """
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "vllm")
    monkeypatch.setattr(admin_ops, "KV_EVENT_TIMEOUT", 0.3)

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        # Simulate pre-existing warmup clear in relay history before subscribe.
        ctrl.push(_cleared_batch(common_pb2, seq=0))
        ctrl.push(_load_only_batch(common_pb2, seq=0))

        seq = 0
        queued_clear = False
        prompts: list[str] = []

        def on_chat_create(**kwargs: Any) -> Any:
            nonlocal seq, queued_clear
            messages = kwargs.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            prompts.append(prompt)
            seq += 1
            if queued_clear:
                queued_clear = False
                ctrl.push(_cleared_batch(common_pb2, seq=seq))
                seq += 1
            ctrl.push(
                _stored_batch(
                    common_pb2, seq=seq, block_hash=1000 + seq, token_ids=_fake_tokenize(prompt)
                )
            )
            ctrl.push(_load_only_batch(common_pb2, seq=seq))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        def on_flush() -> None:
            nonlocal seq, queued_clear
            if emit_clear_on_flush:
                seq += 1
                ctrl.push(_cleared_batch(common_pb2, seq=seq))
            else:
                queued_clear = True

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=on_chat_create))
        )
        with _fake_flush_gateway(f"grpc://{target}", on_flush) as gateway:
            case = admin_ops.TestFlushCacheVllm()
            if emit_clear_on_flush:
                case.test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                    ("grpc", "fake-model", client, gateway)
                )
                assert len(prompts) == 2
            else:
                with pytest.raises(AssertionError, match="no standalone AllBlocksCleared batch"):
                    case.test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                        ("grpc", "fake-model", client, gateway)
                    )
                # Must fail before sending the post-flush generation request.
                assert len(prompts) == 1


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
def test_delayed_historical_replay_cannot_satisfy_noop_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pause in historical replay longer than 250ms must not let old stored/cleared
    batches satisfy TestFlushCacheVllm when POST /flush_cache emits nothing."""
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "vllm")
    monkeypatch.setattr(admin_ops, "KV_EVENT_TIMEOUT", 1.0)

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        prompts: list[str] = []
        replay_delivered = threading.Event()

        def delayed_history() -> None:
            assert ctrl.subscribed.wait(timeout=2.0)
            time.sleep(0.35)
            ctrl.push(_stored_batch(common_pb2, seq=10, block_hash=10))
            ctrl.push(_cleared_batch(common_pb2, seq=11))
            ctrl.push(_load_only_batch(common_pb2, seq=11))
            replay_delivered.set()

        replay_thread = threading.Thread(target=delayed_history, daemon=True)
        replay_thread.start()

        def on_chat_create(**kwargs: Any) -> Any:
            messages = kwargs.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            prompts.append(prompt)
            assert replay_delivered.wait(timeout=2.0)
            ctrl.push(
                _stored_batch(common_pb2, seq=12, block_hash=12, token_ids=_fake_tokenize(prompt))
            )
            ctrl.push(_load_only_batch(common_pb2, seq=12))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=on_chat_create))
        )
        with _fake_flush_gateway(f"grpc://{target}", lambda: None) as gateway:
            case = admin_ops.TestFlushCacheVllm()
            with pytest.raises(AssertionError, match="no standalone AllBlocksCleared batch"):
                case.test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                    ("grpc", "fake-model", client, gateway)
                )
            assert len(prompts) == 1
        replay_thread.join(timeout=2.0)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
def test_pre_post_boundary_excludes_already_queued_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An AllBlocksCleared emitted before POST /flush_cache must not satisfy a no-op flush."""
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "vllm")
    monkeypatch.setattr(admin_ops, "KV_EVENT_TIMEOUT", 0.4)

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        ctrl.push(_load_only_batch(common_pb2, seq=0))
        prompts: list[str] = []

        def on_chat_create(**kwargs: Any) -> Any:
            messages = kwargs.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            prompts.append(prompt)
            ctrl.push(
                _stored_batch(common_pb2, seq=1, block_hash=101, token_ids=_fake_tokenize(prompt))
            )
            ctrl.push(_cleared_batch(common_pb2, seq=2))
            ctrl.push(_load_only_batch(common_pb2, seq=2))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=on_chat_create))
        )
        with _fake_flush_gateway(f"grpc://{target}", lambda: None) as gateway:
            case = admin_ops.TestFlushCacheVllm()
            with pytest.raises(AssertionError, match="no standalone AllBlocksCleared batch"):
                case.test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                    ("grpc", "fake-model", client, gateway)
                )
            assert len(prompts) == 1


def test_drain_initial_flushes_clear_buffered_behind_heartbeat() -> None:
    """Batches already buffered behind a heartbeat in the client queue are drained too."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_load_only_batch(common_pb2, seq=1))
            ctrl.push(_cleared_batch(common_pb2, seq=2))
            deadline = time.monotonic() + 2.0
            while sub._queue.qsize() < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert sub._queue.qsize() >= 2

            assert sub.drain_initial(timeout=2.0, idle_timeout=0.05) == 1
            with pytest.raises(AssertionError, match="no standalone AllBlocksCleared batch"):
                sub.wait_for_all_blocks_cleared(timeout=0.2)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
def test_vllm_flush_cache_skips_for_non_vllm_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct pytest invocation defaults to sglang; TestFlushCacheVllm must skip non-vLLM."""
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "sglang")
    marks = [
        mark
        for mark in getattr(admin_ops.TestFlushCacheVllm, "pytestmark", [])
        if mark.name == "skip_for_runtime"
    ]
    assert any("sglang" in mark.args for mark in marks)

    called = False

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("should have skipped before touching gateway or client")

    gateway = SimpleNamespace(base_url="http://127.0.0.1:1", list_workers=fail_if_called)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fail_if_called))
    )
    with pytest.raises(pytest.skip.Exception):
        admin_ops.TestFlushCacheVllm().test_flush_cache_emits_all_blocks_cleared_before_next_generation(
            ("grpc", "fake-model", client, gateway)
        )
    assert not called


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
def test_vllm_flush_cache_passes_without_load_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When scheduler stats are disabled (no load_only heartbeats), TestFlushCacheVllm
    still establishes a KV-specific boundary via the populate prompt's stored tokens."""
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "vllm")
    monkeypatch.setattr(admin_ops, "KV_EVENT_TIMEOUT", 1.0)

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        # Historical replay with zero load records / heartbeats.
        ctrl.push(_stored_batch(common_pb2, seq=10, block_hash=10))
        ctrl.push(_cleared_batch(common_pb2, seq=11, with_load=False))
        prompts: list[str] = []
        seq = 11

        def on_chat_create(**kwargs: Any) -> Any:
            nonlocal seq
            messages = kwargs.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            prompts.append(prompt)
            seq += 1
            ctrl.push(
                _stored_batch(
                    common_pb2, seq=seq, block_hash=100 + seq, token_ids=_fake_tokenize(prompt)
                )
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        def on_flush() -> None:
            nonlocal seq
            seq += 1
            ctrl.push(_cleared_batch(common_pb2, seq=seq, with_load=False))

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=on_chat_create))
        )
        with _fake_flush_gateway(f"grpc://{target}", on_flush) as gateway:
            admin_ops.TestFlushCacheVllm().test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                ("grpc", "fake-model", client, gateway)
            )
        assert len(prompts) == 2


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
def test_in_transit_pre_post_clear_cannot_satisfy_noop_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An AllBlocksCleared published before POST /flush_cache but delivered during a no-op
    POST must be rejected by publisher timestamp on colocated workers."""
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "vllm")
    monkeypatch.setattr(admin_ops, "KV_EVENT_TIMEOUT", 0.4)

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        ctrl.push(_load_only_batch(common_pb2, seq=0))
        prompts: list[str] = []
        stale_clear_ts: float | None = None

        def on_chat_create(**kwargs: Any) -> Any:
            nonlocal stale_clear_ts
            messages = kwargs.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            prompts.append(prompt)
            ctrl.push(
                _stored_batch(common_pb2, seq=10, block_hash=100, token_ids=_fake_tokenize(prompt))
            )
            ctrl.push(_load_only_batch(common_pb2, seq=10))
            # Record a clear timestamp strictly before POST /flush_cache starts.
            stale_clear_ts = time.time() - 0.1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        def on_noop_flush_delivering_in_transit_clear() -> None:
            # Flush itself emits nothing; the earlier clear arrives in transit during POST.
            assert stale_clear_ts is not None
            ctrl.push(_cleared_batch(common_pb2, seq=11, timestamp=stale_clear_ts))

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=on_chat_create))
        )
        with _fake_flush_gateway(
            f"grpc://{target}", on_noop_flush_delivering_in_transit_clear
        ) as gateway:
            case = admin_ops.TestFlushCacheVllm()
            with pytest.raises(AssertionError, match="no standalone AllBlocksCleared batch"):
                case.test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                    ("grpc", "fake-model", client, gateway)
                )
            assert len(prompts) == 1


def test_drain_initial_enforces_deadline_under_continuous_queue_replenishment() -> None:
    """Continuous replenishment behind a heartbeat must fail at hard_deadline, not return OK."""

    class _ReplenishingQueue(queue.Queue[tuple[str, Any]]):
        def __init__(self, initial: list[tuple[str, Any]], batch_fn: Callable[[int], Any]) -> None:
            super().__init__()
            for item in initial:
                self.put(item)
            self._batch_fn = batch_fn
            self._seq = 1
            self._stop_at = time.monotonic() + 0.25

        def get_nowait(self) -> tuple[str, Any]:
            if time.monotonic() < self._stop_at:
                self._seq += 1
                return ("batch", self._batch_fn(self._seq))
            raise queue.Empty

    with _fake_vllm_server() as (target, _ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            sub._queue = _ReplenishingQueue(
                [("batch", _load_only_batch(common_pb2, seq=0))],
                lambda s: _stored_batch(common_pb2, seq=s),
            )
            start = time.monotonic()
            with pytest.raises(AssertionError, match="did not settle"):
                sub.drain_initial(timeout=0.05, idle_timeout=0.05)
            assert time.monotonic() - start < 0.2

        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            sub._queue = _ReplenishingQueue(
                [],
                lambda s: _stored_batch(common_pb2, seq=s),
            )
            start = time.monotonic()
            with pytest.raises(AssertionError, match="did not settle"):
                sub.drain_buffered(timeout=0.05)
            assert time.monotonic() - start < 0.2


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
def test_vllm_flush_cache_skips_kv_check_but_keeps_smoke_for_non_loopback_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-loopback external workers keep the inherited flush smoke test and skip only the
    shared-clock KV-event timing assertion."""
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "vllm")
    stream_opened = False

    def fail_if_stream_opened(*args: Any, **kwargs: Any) -> Any:
        nonlocal stream_opened
        stream_opened = True
        raise AssertionError("should not open SubscribeKvEvents for non-loopback worker")

    monkeypatch.setattr(admin_ops, "VllmKvEventStream", fail_if_stream_opened)
    prompts: list[str] = []
    flushes = 0

    def on_chat_create(**kwargs: Any) -> Any:
        messages = kwargs.get("messages", [])
        prompts.append(messages[-1]["content"] if messages else "")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    def on_flush() -> None:
        nonlocal flushes
        flushes += 1

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=on_chat_create))
    )
    with _fake_flush_gateway("grpc://10.0.0.5:30000", on_flush) as gateway:
        case = admin_ops.TestFlushCacheVllm()
        # Inherited smoke test still runs against non-loopback external workers.
        try:
            case.test_flush_cache_full_cycle(("grpc", "fake-model", client, gateway))
        except pytest.skip.Exception as exc:
            pytest.fail(f"inherited flush smoke test unexpectedly skipped: {exc}")
        assert flushes == 1
        assert len(prompts) == 2

        # Loopback-only KV-event check skips cleanly without opening a stream.
        with pytest.raises(pytest.skip.Exception, match="loopback"):
            case.test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                ("grpc", "fake-model", client, gateway)
            )
    assert not stream_opened


def test_mixed_clear_rejected_even_during_open_snapshot() -> None:
    """A live mixed cleared+stored batch must be rejected even while a snapshot is open."""
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            mixed = common_pb2.KvEventBatch(
                sequence_number=11,
                timestamp=time.time(),
                dp_rank=0,
                events=[
                    common_pb2.KvCacheEvent(event_id=1, cleared=common_pb2.KvCacheCleared()),
                    common_pb2.KvCacheEvent(
                        event_id=2,
                        stored=common_pb2.KvBlocksStored(
                            blocks=[
                                common_pb2.KvBlock(
                                    block_hash=99, token_ids=list(range(16)), block_size=16
                                )
                            ]
                        ),
                    ),
                ],
            )
            ctrl.push(
                _snapshot_chunk(common_pb2, seq=10, index=0, count=2, dp_rank=0, include_clear=True)
            )
            ctrl.push(mixed)
            ctrl.push(_snapshot_chunk(common_pb2, seq=12, index=1, count=2, dp_rank=1))
            ctrl.push(_cleared_batch(common_pb2, seq=13))

            with pytest.raises(AssertionError) as exc_info:
                sub.wait_for_all_blocks_cleared(timeout=2.0)
            msg = str(exc_info.value)
            assert "mixed batch: seq=11" in msg
            assert "snapshot=False" in msg


def test_wait_for_blocks_stored_validates_snapshot_sequence_and_completion() -> None:
    """wait_for_blocks_stored must reject malformed snapshot chunks and incomplete snapshots."""
    marker = tuple(range(500, 508))
    matching_tokens = list(range(500, 516))

    # Malformed snapshot starting at chunk 1/2 must fail immediately even if a matching store follows.
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(_snapshot_chunk(common_pb2, seq=1, index=1, count=2, dp_rank=0))
            ctrl.push(_stored_batch(common_pb2, seq=2, block_hash=200, token_ids=matching_tokens))
            with pytest.raises(AssertionError, match="malformed snapshot chunk sequence"):
                sub.wait_for_blocks_stored(timeout=2.0, expected_tokens=marker)

    # Incomplete snapshot (chunk 0/2 without 1/2) must not accept a following store.
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(
                _snapshot_chunk(common_pb2, seq=1, index=0, count=2, dp_rank=0, include_clear=True)
            )
            ctrl.push(_stored_batch(common_pb2, seq=2, block_hash=201, token_ids=matching_tokens))
            with pytest.raises(AssertionError, match="pending_snapshot=\\(1, 2\\)"):
                sub.wait_for_blocks_stored(timeout=0.2, expected_tokens=marker)

    # Valid complete multi-chunk snapshot followed by a matching live store passes.
    with _fake_vllm_server() as (target, ctrl, common_pb2):
        with VllmKvEventStream(target, connect_timeout=2.0, stream_timeout=10.0) as sub:
            ctrl.push(
                _snapshot_chunk(common_pb2, seq=1, index=0, count=2, dp_rank=0, include_clear=True)
            )
            ctrl.push(_snapshot_chunk(common_pb2, seq=2, index=1, count=2, dp_rank=1))
            ctrl.push(_stored_batch(common_pb2, seq=3, block_hash=202, token_ids=matching_tokens))
            stored = sub.wait_for_blocks_stored(timeout=2.0, expected_tokens=marker)
            assert stored.sequence_number == 3


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_admin_ops")
def test_vllm_flush_cache_fails_before_flush_when_only_unrelated_tokens_are_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrelated historical stores must not unlock POST /flush_cache when marker tokens are absent."""
    from router import test_admin_ops as admin_ops

    _set_runtime(monkeypatch, "vllm")
    monkeypatch.setattr(admin_ops, "KV_EVENT_TIMEOUT", 0.3)

    with _fake_vllm_server() as (target, ctrl, common_pb2):
        ctrl.push(_stored_batch(common_pb2, seq=10, block_hash=10, token_ids=list(range(16))))
        flush_calls = 0

        def on_chat_create(**kwargs: Any) -> Any:
            # Emit only unrelated tokens, never the populate prompt's marker tokens.
            ctrl.push(
                _stored_batch(common_pb2, seq=11, block_hash=11, token_ids=list(range(16, 32)))
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        def on_flush() -> None:
            nonlocal flush_calls
            flush_calls += 1

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=on_chat_create))
        )
        with _fake_flush_gateway(f"grpc://{target}", on_flush) as gateway:
            with pytest.raises(AssertionError, match="no fresh KvBlocksStored batch"):
                admin_ops.TestFlushCacheVllm().test_flush_cache_emits_all_blocks_cleared_before_next_generation(
                    ("grpc", "fake-model", client, gateway)
                )
        assert flush_calls == 0
