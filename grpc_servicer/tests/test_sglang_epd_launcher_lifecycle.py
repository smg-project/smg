"""Unit tests for managed SGLang encoder TP follower liveness, shutdown, and tracing init."""

from __future__ import annotations

import asyncio
import sys
import time
from types import SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import epd_encoder, epd_launcher, model_artifacts
from smg_grpc_servicer.sglang.warmup import WARMUP_ENV


class _FakeProcess:
    def __init__(
        self,
        *,
        alive=True,
        exitcode=None,
        die_on_terminate=True,
        die_on_kill=True,
        join_delay=0.0,
        raise_on_is_alive=False,
        raise_on_terminate=False,
        raise_on_join=False,
        raise_on_kill=False,
    ):
        self.alive = alive
        self.exitcode = exitcode
        self.die_on_terminate = die_on_terminate
        self.die_on_kill = die_on_kill
        self.join_delay = join_delay
        self.raise_on_is_alive = raise_on_is_alive
        self.raise_on_terminate = raise_on_terminate
        self.raise_on_join = raise_on_join
        self.raise_on_kill = raise_on_kill
        self.events = []

    def is_alive(self):
        if self.raise_on_is_alive:
            raise OSError("broken process handle")
        return self.alive

    def terminate(self):
        self.events.append("terminate")
        if self.raise_on_terminate:
            raise ProcessLookupError("already exited")
        if self.die_on_terminate:
            self.alive = False
            self.exitcode = -15

    def kill(self):
        self.events.append("kill")
        if self.raise_on_kill:
            raise OSError("kill failed")
        if self.die_on_kill:
            self.alive = False
            self.exitcode = -9

    def join(self, timeout=None):
        self.events.append(("join", timeout))
        if self.join_delay > 0:
            time.sleep(self.join_delay)
        if self.raise_on_join:
            raise ValueError("join failed")


def _healthy_server():
    return SimpleNamespace(last_error=lambda: None, running=lambda: True)


@pytest.mark.asyncio
async def test_wait_encoder_shutdown_fails_fast_on_dead_tp_follower():
    """wait_encoder_shutdown raises immediately when a TP>1 follower exits or fails liveness."""
    stopped = asyncio.Event()
    alive_rank1 = _FakeProcess(alive=True)
    dead_rank2 = _FakeProcess(alive=False, exitcode=-9)

    with pytest.raises(
        RuntimeError, match=r"TP follower rank 2 exited unexpectedly \(exitcode=-9\)"
    ):
        await epd_launcher.wait_encoder_shutdown(
            _healthy_server(), stopped, tp_processes=[alive_rank1, dead_rank2], poll_interval=0.01
        )

    broken_rank1 = _FakeProcess(raise_on_is_alive=True)
    with pytest.raises(
        RuntimeError, match=r"TP follower rank 1 exited unexpectedly.*liveness check"
    ):
        await epd_launcher.wait_encoder_shutdown(
            _healthy_server(), stopped, tp_processes=[broken_rank1], poll_interval=0.01
        )


@pytest.mark.asyncio
async def test_wait_encoder_shutdown_ignores_follower_exit_after_stop_signal():
    """Graceful stop signal exits wait_encoder_shutdown cleanly even if followers also exit."""
    stopped = asyncio.Event()
    rank1 = _FakeProcess(alive=True)

    task = asyncio.create_task(
        epd_launcher.wait_encoder_shutdown(
            _healthy_server(), stopped, tp_processes=[rank1], poll_interval=0.01
        )
    )
    await asyncio.sleep(0.02)
    assert not task.done()
    rank1.alive = False
    stopped.set()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_stop_followers_signals_all_isolates_errors_and_joins_in_parallel():
    """stop_followers isolates per-rank errors, reaps zombies, escalates to kill, and joins concurrently."""
    # Rank 1: raises on terminate, still alive for kill, raises on join
    r1 = _FakeProcess(
        alive=True,
        die_on_terminate=False,
        raise_on_terminate=True,
        raise_on_join=True,
        join_delay=0.12,
    )
    # Rank 2: ignores SIGTERM, dies on SIGKILL
    r2 = _FakeProcess(alive=True, die_on_terminate=False, join_delay=0.12)
    # Rank 3: already exited (zombie), should still be joined once without terminate or kill
    r3 = _FakeProcess(alive=False, exitcode=-9, join_delay=0.12)
    # Rank 4: exits cleanly on SIGTERM (should not be killed)
    r4 = _FakeProcess(alive=True, die_on_terminate=True, join_delay=0.12)

    start = time.monotonic()
    await epd_launcher.stop_followers(SimpleNamespace(tp_processes=[r1, r2, r3, r4]))
    elapsed = time.monotonic() - start

    # Two parallel join rounds (0.12s each = ~0.24s), not 6 sequential joins (0.72s).
    assert elapsed < 0.55, f"stop_followers joined sequentially ({elapsed:.2f}s)"
    assert r1.events == ["terminate", ("join", 1), "kill", ("join", 1)]
    assert r2.events == ["terminate", ("join", 1), "kill", ("join", 1)]
    assert r3.events == [("join", 1)]
    assert r4.events == ["terminate", ("join", 1)]


@pytest.mark.asyncio
async def test_serve_exits_and_reaps_followers_when_tp_follower_dies_idle(monkeypatch, tmp_path):
    """A TP>1 follower dying during steady-state serve_native triggers drain, stop, and follower reap."""
    events = []
    rank1 = _FakeProcess(alive=True)
    rank2 = _FakeProcess(alive=True)
    native_entered = asyncio.Event()

    class _FakeServer:
        def __init__(self, *_args):
            pass

        def reserve_cpu_bytes(self, _n):
            return None

        def running(self):
            return True

        def last_error(self):
            return None

        def drain(self):
            events.append("drain")

        def active(self):
            return 0

        def stop(self, _timeout):
            events.append("server_stop")

    async def fake_serve_native(_cfg, _backend, _reserve):
        native_entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            events.append("native_cancelled")
            raise

    async def fake_backend_stop():
        events.append("backend_stop")

    backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl")),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
        ),
        scheduler=SimpleNamespace(max_batch_size=8),
        tp_processes=[rank1, rank2],
        start=lambda: events.append("backend_start"),
        stop=fake_backend_stop,
    )

    real_wait = epd_launcher.wait_encoder_shutdown
    monkeypatch.setattr(
        epd_launcher,
        "wait_encoder_shutdown",
        lambda srv, st, tp=(): real_wait(srv, st, tp_processes=tp, poll_interval=0.01),
    )
    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_FakeServer)
    )
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _a: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _a, _m: backend)
    monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
    monkeypatch.setattr(epd_launcher, "fetch_options", lambda overrides=None: {})
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-tp-die"))
    monkeypatch.setenv(WARMUP_ENV, "off")

    args = SimpleNamespace(
        host="127.0.0.1",
        port=30000,
        model_path="m",
        served_model_name=None,
    )
    cfg = {
        "max_active": 8,
        "max_context_bytes": epd_launcher.MAX_CONTEXT_BYTES,
        "max_control_bytes": 1024 * 1024,
        "max_receivers": 4,
        "embedding_dtype": "bfloat16",
        "embedding_backend": "mooncake",
        "processor_options": {},
        "shutdown_timeout_seconds": 1.0,
    }

    serve_task = asyncio.create_task(epd_launcher.serve(cfg, args))
    await asyncio.wait_for(native_entered.wait(), timeout=2.0)
    rank2.alive = False
    rank2.exitcode = -9

    with pytest.raises(RuntimeError, match="TP follower rank 2 exited unexpectedly"):
        await asyncio.wait_for(serve_task, timeout=2.0)

    assert "drain" in events
    assert "server_stop" in events
    assert "native_cancelled" in events
    assert "backend_stop" in events
    assert rank1.events[0] == "terminate"
    assert ("join", 1) in rank2.events


@pytest.mark.asyncio
async def test_serve_fatal_last_error_at_idle_reaps_followers_and_calls_os_exit(
    monkeypatch, tmp_path
):
    """Fatal server.last_error() with active=0 skips server.stop/backend.stop, reaps TP, and exits 1."""
    events = []
    rank1 = _FakeProcess(alive=True)
    fatal_state = [None]
    native_entered = asyncio.Event()

    class _FatalExit(BaseException):
        pass

    class _FakeServer:
        def __init__(self, *_args):
            pass

        def reserve_cpu_bytes(self, _n):
            return None

        def running(self):
            return True

        def last_error(self):
            return fatal_state[0]

        def drain(self):
            events.append("drain")

        def active(self):
            return 0

        def stop(self, _timeout):
            events.append("server_stop")

    async def fake_serve_native(_cfg, _backend, _reserve):
        native_entered.set()
        await asyncio.Future()

    async def fake_backend_stop():
        events.append("backend_stop")

    backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl")),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
        ),
        scheduler=SimpleNamespace(max_batch_size=8),
        tp_processes=[rank1],
        start=lambda: None,
        stop=fake_backend_stop,
    )

    real_wait = epd_launcher.wait_encoder_shutdown
    monkeypatch.setattr(
        epd_launcher,
        "wait_encoder_shutdown",
        lambda srv, st, tp=(): real_wait(srv, st, tp_processes=tp, poll_interval=0.01),
    )

    def fake_exit(code):
        events.append(("os_exit", code))
        assert "terminate" in rank1.events
        assert "server_stop" not in events
        assert "backend_stop" not in events
        raise _FatalExit(code)

    monkeypatch.setattr(epd_launcher.os, "_exit", fake_exit)
    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_FakeServer)
    )
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _a: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _a, _m: backend)
    monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
    monkeypatch.setattr(epd_launcher, "fetch_options", lambda overrides=None: {})
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-fatal-idle"))
    monkeypatch.setenv(WARMUP_ENV, "off")

    args = SimpleNamespace(host="127.0.0.1", port=30000, model_path="m", served_model_name=None)
    cfg = {
        "max_active": 8,
        "max_context_bytes": epd_launcher.MAX_CONTEXT_BYTES,
        "max_control_bytes": 1024 * 1024,
        "max_receivers": 4,
        "embedding_dtype": "bfloat16",
        "embedding_backend": "mooncake",
        "processor_options": {},
        "shutdown_timeout_seconds": 1.0,
    }

    serve_task = asyncio.create_task(epd_launcher.serve(cfg, args))
    await asyncio.wait_for(native_entered.wait(), timeout=2.0)
    fatal_state[0] = "unconfirmed native release"

    with pytest.raises(_FatalExit) as exc:
        await asyncio.wait_for(serve_task, timeout=2.0)
    assert exc.value.args == (1,)
    assert ("os_exit", 1) in events
    assert "drain" in events
    assert "server_stop" not in events
