"""Unit tests for managed SGLang encoder TP follower liveness, shutdown, and tracing init."""

from __future__ import annotations

import asyncio
import signal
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
        on_dead=None,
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
        self.on_dead = on_dead
        self.events = []

    def is_alive(self):
        if self.raise_on_is_alive:
            raise OSError("broken process handle")
        if not self.alive and self.on_dead is not None:
            callback = self.on_dead
            self.on_dead = None
            callback()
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
async def test_stop_followers_signals_all_isolates_errors_and_joins_in_parallel(caplog):
    """stop_followers isolates errors, signals unknown-liveness ranks, logs survivors, and joins concurrently."""
    # Rank 1: raises on terminate, still alive after kill, raises on join
    r1 = _FakeProcess(
        alive=True,
        die_on_terminate=False,
        die_on_kill=False,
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
    # Rank 5: is_alive() raises; still receives best-effort terminate + kill + join
    r5 = _FakeProcess(alive=True, raise_on_is_alive=True, join_delay=0.12)

    with caplog.at_level("WARNING", logger=epd_launcher.logger.name):
        start = time.monotonic()
        await epd_launcher.stop_followers(SimpleNamespace(tp_processes=[r1, r2, r3, r4, r5]))
        elapsed = time.monotonic() - start

    # Two parallel join rounds (0.12s each = ~0.24s), not 9 sequential joins (1.08s).
    assert elapsed < 0.55, f"stop_followers joined sequentially ({elapsed:.2f}s)"
    assert r1.events == ["terminate", ("join", 1), "kill", ("join", 1)]
    assert r2.events == ["terminate", ("join", 1), "kill", ("join", 1)]
    assert r3.events == [("join", 1)]
    assert r4.events == ["terminate", ("join", 1)]
    assert r5.events == ["terminate", ("join", 1), "kill", ("join", 1)]
    messages = [rec.message for rec in caplog.records]
    assert any("rank 1 terminate failed" in m for m in messages)
    assert any("rank 1 join after terminate failed" in m for m in messages)
    assert any("rank 1 still alive after SIGKILL" in m for m in messages)
    assert any("rank 5 liveness check failed" in m for m in messages)
    assert any("rank 5 post-kill liveness check failed" in m for m in messages)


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
    try:
        await asyncio.wait_for(native_entered.wait(), timeout=2.0)
        fatal_state[0] = "fatal encoder server error"

        done, _ = await asyncio.wait((serve_task,), timeout=2.0)
        assert serve_task in done, "wait_encoder_shutdown failed to detect fatal last_error()"
        with pytest.raises(_FatalExit) as exc:
            serve_task.result()
        assert exc.value.args == (1,)
        assert ("os_exit", 1) in events
        assert "drain" in events
        assert "server_stop" not in events
    finally:
        if not serve_task.done():
            serve_task.cancel()
            await asyncio.gather(serve_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_serve_fatal_drains_inflight_and_logs_drain_induced_or_follower_errors(
    monkeypatch, tmp_path, caplog
):
    """Fatal errors wait for bounded drain to release SHM, and shutdown causes are logged before _exit."""

    class _FatalExit(BaseException):
        pass

    real_wait = epd_launcher.wait_encoder_shutdown

    async def _run_case(
        *,
        initial_fatal=None,
        post_poll_fatal=None,
        release_after_poll=False,
        kill_follower=False,
        native_error=None,
        simultaneous_fail=False,
        shutdown_timeout_seconds=0.15,
    ):
        events = []
        logs_at_exit = []
        active = [1]
        fatal_state = [None]
        rank1 = _FakeProcess(alive=True)
        native_entered = asyncio.Event()
        first_active_poll = asyncio.Event()
        both_fail = asyncio.Event()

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
                first_active_poll.set()
                return active[0]

            def stop(self, _timeout):
                events.append("server_stop")

        async def fake_serve_native(_cfg, _backend, _reserve):
            native_entered.set()
            if simultaneous_fail:
                await both_fail.wait()
            if native_error is not None:
                raise native_error
            if post_poll_fatal:
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            await asyncio.Future()

        async def _post_poll_driver():
            await first_active_poll.wait()
            if release_after_poll:
                await asyncio.sleep(0.02)
                active[0] = 0
                events.append("released_inflight")
            if post_poll_fatal:
                fatal_state[0] = post_poll_fatal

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
            stop=lambda: asyncio.sleep(0),
        )

        def fake_exit(code):
            events.append(("os_exit", code))
            logs_at_exit.extend(r.getMessage() for r in caplog.records)
            raise _FatalExit(code)

        monkeypatch.setattr(
            epd_launcher,
            "wait_encoder_shutdown",
            lambda srv, st, tp=(): real_wait(srv, st, tp_processes=tp, poll_interval=0.01),
        )
        monkeypatch.setattr(epd_launcher.os, "_exit", fake_exit)
        monkeypatch.setitem(
            sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_FakeServer)
        )
        monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _a: ("/m", "/t"))
        monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _a, _m: backend)
        monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
        monkeypatch.setattr(epd_launcher, "fetch_options", lambda overrides=None: {})
        monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-drain-cases"))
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
            "shutdown_timeout_seconds": shutdown_timeout_seconds,
        }
        driver = asyncio.create_task(_post_poll_driver())
        task = asyncio.create_task(epd_launcher.serve(cfg, args))
        try:
            await asyncio.wait_for(native_entered.wait(), timeout=2.0)
            if initial_fatal:
                fatal_state[0] = initial_fatal
            if kill_follower:
                if simultaneous_fail:
                    rank1.on_dead = both_fail.set
                rank1.alive = False
                rank1.exitcode = -9
            done, _ = await asyncio.wait((task,), timeout=2.0)
            assert task in done
            with pytest.raises(_FatalExit) as exc:
                task.result()
            assert exc.value.args == (1,)
        finally:
            for bg in (driver, task):
                if not bg.done():
                    bg.cancel()
            await asyncio.gather(driver, task, return_exceptions=True)
        return events, logs_at_exit

    # 1. Fatal error with in-flight work lets other owners release before fast _exit(1) without timeout.
    caplog.clear()
    with caplog.at_level("ERROR", logger=epd_launcher.logger.name):
        ev, logs = await _run_case(
            initial_fatal="fatal release error",
            release_after_poll=True,
            shutdown_timeout_seconds=0.5,
        )
    assert "released_inflight" in ev
    assert ("os_exit", 1) in ev
    assert ev.index("released_inflight") < ev.index(("os_exit", 1))
    assert "server_stop" not in ev
    assert not any("drain timed out" in m for m in logs)
    assert any("fatal release error" in m for m in logs)

    # 2. Drain-induced fatal error recorded asynchronously after first active() poll is logged in-loop.
    caplog.clear()
    with caplog.at_level("ERROR", logger=epd_launcher.logger.name):
        _, logs = await _run_case(
            post_poll_fatal="drain cancel unconfirmed release",
            shutdown_timeout_seconds=0.3,
        )
    assert any("drain cancel unconfirmed release" in m for m in logs)

    # 3. Dead TP follower with stuck active encode logs rank + exitcode before forced _exit(1).
    caplog.clear()
    with caplog.at_level("ERROR", logger=epd_launcher.logger.name):
        _, logs = await _run_case(kill_follower=True)
    assert any("TP follower rank 1 exited unexpectedly (exitcode=-9)" in m for m in logs)

    # 4. serve_native exception with stuck active encode is logged before forced _exit(1).
    caplog.clear()
    with caplog.at_level("ERROR", logger=epd_launcher.logger.name):
        _, logs = await _run_case(native_error=ValueError("invalid native encoder control frames"))
    assert any("invalid native encoder control frames" in m for m in logs)

    # 5. Simultaneous serve_native and TP follower failures log both diagnostics before forced _exit(1).
    caplog.clear()
    with caplog.at_level("ERROR", logger=epd_launcher.logger.name):
        _, logs = await _run_case(
            kill_follower=True,
            native_error=ValueError("invalid native encoder control frames"),
            simultaneous_fail=True,
        )
    assert any("TP follower rank 1 exited unexpectedly (exitcode=-9)" in m for m in logs)
    assert any("invalid native encoder control frames" in m for m in logs)


@pytest.mark.asyncio
async def test_serve_outer_cleanup_timeout_logs_error_and_forces_exit(
    monkeypatch, tmp_path, caplog
):
    """Outer cleanup timeout logs the forced exit and any propagating startup error before _exit(1)."""

    class _FatalExit(BaseException):
        pass

    rank1 = _FakeProcess(alive=True)
    exit_snapshots = []

    def _fail_server(*_args):
        raise ValueError("bad encoder server config")

    async def _hanging_stop():
        await asyncio.Future()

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
        stop=_hanging_stop,
    )

    def fake_exit(code):
        exit_snapshots.append((caplog.text, list(rank1.events)))
        raise _FatalExit(code)

    async def fast_wait_for(coro, timeout=None):
        coro.close()
        raise asyncio.TimeoutError  # noqa: UP041 - Python 3.10

    monkeypatch.setattr(epd_launcher.os, "_exit", fake_exit)
    monkeypatch.setattr(epd_launcher.asyncio, "wait_for", fast_wait_for)
    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_fail_server)
    )
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _a: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _a, _m: backend)
    monkeypatch.setattr(epd_launcher, "fetch_options", lambda overrides=None: {})
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-outer-timeout"))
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
        "shutdown_timeout_seconds": 0.1,
    }
    with (
        caplog.at_level("ERROR", logger=epd_launcher.logger.name),
        pytest.raises(_FatalExit) as exc,
    ):
        await epd_launcher.serve(cfg, args)

    assert exc.value.args == (1,)
    assert len(exit_snapshots) == 1
    logs_at_exit, follower_events_at_exit = exit_snapshots[0]
    assert "terminate" in follower_events_at_exit
    assert ("join", 1) in follower_events_at_exit
    assert "shutdown cleanup timed out" in logs_at_exit
    assert "bad encoder server config" in logs_at_exit


@pytest.mark.asyncio
async def test_serve_propagates_unexpected_child_task_cancellation(monkeypatch, tmp_path, caplog):
    """Unexpected cancellation of warmup_task or native_task logs and propagates CancelledError."""
    for cancel_stage in ("warmup", "native"):
        events = []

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

        async def fake_warmup(_backend, _server, _setting, _pending):
            events.append("warmup")
            if cancel_stage == "warmup":
                raise asyncio.CancelledError

        async def fake_serve_native(_cfg, _backend, _reserve):
            events.append("serve_native")
            if cancel_stage == "native":
                raise asyncio.CancelledError
            pytest.fail("serve_native started after cancelled warmup")

        backend = SimpleNamespace(
            encoder=SimpleNamespace(
                _smg_item_cache_budget_bytes=0,
                preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
                model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl")),
                model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
            ),
            scheduler=SimpleNamespace(max_batch_size=8),
            tp_processes=[],
            start=lambda: None,
            stop=lambda: asyncio.sleep(0),
        )

        monkeypatch.setitem(
            sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_FakeServer)
        )
        monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _a: ("/m", "/t"))
        monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _a, _m: backend)
        monkeypatch.setattr(epd_encoder, "warmup_encoder", fake_warmup)
        monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
        monkeypatch.setattr(epd_launcher, "fetch_options", lambda overrides=None: {})
        monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / f"epd-cancel-{cancel_stage}"))
        monkeypatch.setenv(WARMUP_ENV, "fast" if cancel_stage == "warmup" else "off")

        args = SimpleNamespace(host="127.0.0.1", port=30000, model_path="m", served_model_name=None)
        cfg = {
            "max_active": 8,
            "max_context_bytes": epd_launcher.MAX_CONTEXT_BYTES,
            "max_control_bytes": 1024 * 1024,
            "max_receivers": 4,
            "embedding_dtype": "bfloat16",
            "embedding_backend": "mooncake",
            "processor_options": {},
            "shutdown_timeout_seconds": 0.5,
        }
        caplog.clear()
        with (
            caplog.at_level("ERROR", logger=epd_launcher.logger.name),
            pytest.raises(asyncio.CancelledError),
        ):
            await epd_launcher.serve(cfg, args)

        assert "ended cancelled unexpectedly" in caplog.text
        if cancel_stage == "warmup":
            assert "serve_native" not in events
        else:
            assert "serve_native" in events
        assert "drain" in events
        assert "server_stop" in events


@pytest.mark.asyncio
async def test_serve_graceful_stop_during_warmup_cancels_warmup_cleanly(
    monkeypatch, tmp_path, caplog
):
    """SIGTERM during warm-up cancels warmup_task cleanly without leaking CancelledError."""
    events = []
    warmup_started = asyncio.Event()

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

    async def fake_warmup(_backend, _server, _setting, _pending):
        warmup_started.set()
        await asyncio.Future()

    async def fake_serve_native(_cfg, _backend, _reserve):
        events.append("serve_native")
        pytest.fail("serve_native started after graceful SIGTERM during warmup")

    backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl")),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
        ),
        scheduler=SimpleNamespace(max_batch_size=8),
        tp_processes=[],
        start=lambda: None,
        stop=lambda: asyncio.sleep(0),
    )

    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_FakeServer)
    )
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _a: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _a, _m: backend)
    monkeypatch.setattr(epd_encoder, "warmup_encoder", fake_warmup)
    monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
    monkeypatch.setattr(epd_launcher, "fetch_options", lambda overrides=None: {})
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-sigterm-warmup"))
    monkeypatch.setenv(WARMUP_ENV, "fast")

    args = SimpleNamespace(host="127.0.0.1", port=30000, model_path="m", served_model_name=None)
    cfg = {
        "max_active": 8,
        "max_context_bytes": epd_launcher.MAX_CONTEXT_BYTES,
        "max_control_bytes": 1024 * 1024,
        "max_receivers": 4,
        "embedding_dtype": "bfloat16",
        "embedding_backend": "mooncake",
        "processor_options": {},
        "shutdown_timeout_seconds": 0.5,
    }
    caplog.clear()
    with caplog.at_level("ERROR", logger=epd_launcher.logger.name):
        serve_task = asyncio.create_task(epd_launcher.serve(cfg, args))
        try:
            await asyncio.wait_for(warmup_started.wait(), timeout=2.0)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            done, _ = await asyncio.wait((serve_task,), timeout=2.0)
            assert serve_task in done
            assert not serve_task.cancelled(), "intentional warm-up cancel escaped serve()"
            assert serve_task.result() is None
        finally:
            if not serve_task.done():
                serve_task.cancel()
                await asyncio.gather(serve_task, return_exceptions=True)

    assert "serve_native" not in events
    assert "drain" in events
    assert "server_stop" in events
    assert "ended cancelled unexpectedly" not in caplog.text
