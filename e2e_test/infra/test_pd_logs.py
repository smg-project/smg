"""Unit tests for PD pair log parsing and pool-survival cleanup (no GPU)."""

from __future__ import annotations

import importlib
import logging
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
from infra.pd_logs import nixl_push_received, parse_pd_pairs, pd_pairs_logged


def _write_sample_router_log(log_dir: Path) -> None:
    lines = [
        "2026-12-16 18:30:00 DEBUG smg::routers::common::placement: "
        "Selected PD pair \x1b[32mprefill=grpc://127.0.0.1:20001\x1b[0m "
        "decode=grpc://127.0.0.1:20002",
        "2026-12-16 18:31:00 DEBUG smg::other: unrelated prefill=http://ignored decode=http://ignored",
        "2026-12-16 18:32:50 DEBUG smg::routers::common::placement: "
        "Grand Central placed a PD pair prefill=grpc://127.0.0.1:20389 "
        "decode=grpc://127.0.0.1:20107",
        "2026-12-16 18:47:49 DEBUG smg::routers::common::placement: "
        "Grand Central placed a PD pair prefill=http://127.0.0.1:29915 "
        "decode=http://127.0.0.1:21706",
    ]
    (log_dir / "smg.2026-12-16").write_text("\n".join(lines) + "\n", encoding="utf-8")


_EXPECTED_PAIRS = [
    ("grpc://127.0.0.1:20001", "grpc://127.0.0.1:20002"),
    ("grpc://127.0.0.1:20389", "grpc://127.0.0.1:20107"),
    ("http://127.0.0.1:29915", "http://127.0.0.1:21706"),
]


def test_parse_pd_pairs_and_pd_pairs_logged(tmp_path):
    _write_sample_router_log(tmp_path)
    text = (tmp_path / "smg.2026-12-16").read_text(encoding="utf-8")

    assert parse_pd_pairs(text) == _EXPECTED_PAIRS
    assert pd_pairs_logged(tmp_path) == _EXPECTED_PAIRS


@pytest.mark.parametrize(
    "module_name",
    ["router.test_pd_topologies", "router.test_pd_scheduler_wires"],
)
def test_pd_pair_logs_match_classic_and_grand_central_markers(tmp_path, monkeypatch, module_name):
    _write_sample_router_log(tmp_path)
    mod = importlib.import_module(module_name)
    monkeypatch.setattr(mod, "_LOG_DIR", tmp_path)

    assert mod._pairs_logged() == _EXPECTED_PAIRS


def test_pool_survives_losing_one_restarts_victim_on_failure(monkeypatch):
    sweep = importlib.import_module("router.test_pd_topologies")
    events: list[str] = []
    status_waits: list[tuple[str, str]] = []

    class _FakeWorker:
        def __init__(self, url: str) -> None:
            self.base_url = url
            self._alive = True

        def is_alive(self) -> bool:
            return self._alive

        def stop(self) -> None:
            self._alive = False
            events.append("stop")

        def start(self, timeout: int = 0) -> None:
            self._alive = True
            events.append("start")

    survivor = _FakeWorker("grpc://127.0.0.1:20001")
    victim = _FakeWorker("grpc://127.0.0.1:20002")
    gateway = SimpleNamespace(
        prefill_workers=[_FakeWorker("grpc://127.0.0.1:20000")],
        decode_workers=[survivor, victim],
    )

    monkeypatch.setattr(sweep, "_moriio_holds_memory_of", lambda _role: False)
    monkeypatch.setattr(
        sweep, "_wait_for_status", lambda _gw, url, st, timeout=0: status_waits.append((url, st))
    )
    monkeypatch.setattr(sweep, "_pairs_logged", lambda: [])
    monkeypatch.setattr(sweep, "_ask", lambda *_a, **_kw: None)

    def _fail_pairs(*_a, **_kw):
        raise AssertionError("router logged 0 PD pair selections")

    monkeypatch.setattr(sweep, "_wait_for_pairs", _fail_pairs)

    with pytest.raises(AssertionError, match="0 PD pair selections"):
        sweep.TestPDTopology()._pool_survives_losing_one(("pd_grpc", "m", None, gateway), "decode")

    assert victim.is_alive()
    assert events == ["stop", "start"]
    assert status_waits == [(victim.base_url, "unhealthy"), (victim.base_url, "healthy")]


@pytest.mark.parametrize("alive", [True, False])
def test_pool_survives_losing_one_does_not_restart_if_stop_fails(monkeypatch, alive):
    sweep = importlib.import_module("router.test_pd_topologies")
    started = False

    class _StubbornWorker:
        def __init__(self, url: str) -> None:
            self.base_url = url

        def is_alive(self) -> bool:
            return alive

        def stop(self) -> None:
            raise RuntimeError("stop failed")

        def start(self, timeout: int = 0) -> None:
            nonlocal started
            started = True

    gateway = SimpleNamespace(
        prefill_workers=[_StubbornWorker("grpc://127.0.0.1:20000")],
        decode_workers=[
            _StubbornWorker("grpc://127.0.0.1:20001"),
            _StubbornWorker("grpc://127.0.0.1:20002"),
        ],
    )
    monkeypatch.setattr(sweep, "_moriio_holds_memory_of", lambda _role: False)

    with pytest.raises(RuntimeError, match="stop failed"):
        sweep.TestPDTopology()._pool_survives_losing_one(("pd_grpc", "m", None, gateway), "decode")

    assert not started


def test_pool_survives_losing_one_preserves_placement_failure_when_restart_fails(monkeypatch):
    sweep = importlib.import_module("router.test_pd_topologies")

    class _DyingOnRestartWorker:
        def __init__(self, url: str) -> None:
            self.base_url = url
            self._alive = True

        def is_alive(self) -> bool:
            return self._alive

        def stop(self) -> None:
            self._alive = False

        def start(self, timeout: int = 0) -> None:
            try:
                raise OSError("worker process exited")
            except OSError:
                raise RuntimeError("worker died during startup") from None

    gateway = SimpleNamespace(
        prefill_workers=[_DyingOnRestartWorker("http://127.0.0.1:20000")],
        decode_workers=[
            _DyingOnRestartWorker("http://127.0.0.1:20001"),
            _DyingOnRestartWorker("http://127.0.0.1:20002"),
        ],
    )
    monkeypatch.setattr(sweep, "_moriio_holds_memory_of", lambda _role: False)
    monkeypatch.setattr(sweep, "_wait_for_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(sweep, "_pairs_logged", lambda: [])
    monkeypatch.setattr(sweep, "_ask", lambda *_a, **_kw: None)

    def _fail_pairs(*_a, **_kw):
        raise AssertionError("router logged 0 PD pair selections")

    monkeypatch.setattr(sweep, "_wait_for_pairs", _fail_pairs)

    with pytest.raises(ExceptionGroup) as exc_info:
        sweep.TestPDTopology()._pool_survives_losing_one(("pd_http", "m", None, gateway), "decode")

    assert [type(e) for e in exc_info.value.exceptions] == [AssertionError, RuntimeError]
    formatted = "".join(traceback.format_exception(exc_info.value))
    assert "0 PD pair selections" in formatted
    assert "worker died during startup" in formatted


def test_pool_survives_losing_one_logs_and_skips_restart_when_victim_outlives_stop(
    monkeypatch, caplog
):
    sweep = importlib.import_module("router.test_pd_topologies")
    started = False

    class _ImmortalWorker:
        def __init__(self, url: str) -> None:
            self.base_url = url

        def is_alive(self) -> bool:
            return True

        def stop(self) -> None:
            return None

        def start(self, timeout: int = 0) -> None:
            nonlocal started
            started = True

    victim = _ImmortalWorker("grpc://127.0.0.1:20002")
    gateway = SimpleNamespace(
        prefill_workers=[_ImmortalWorker("grpc://127.0.0.1:20000")],
        decode_workers=[_ImmortalWorker("grpc://127.0.0.1:20001"), victim],
    )
    monkeypatch.setattr(sweep, "_moriio_holds_memory_of", lambda _role: False)
    monkeypatch.setattr(sweep, "_wait_for_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(sweep, "_pairs_logged", lambda: [])
    monkeypatch.setattr(sweep, "_ask", lambda *_a, **_kw: None)

    def _fail_pairs(*_a, **_kw):
        raise AssertionError("router logged 0 PD pair selections")

    monkeypatch.setattr(sweep, "_wait_for_pairs", _fail_pairs)

    with (
        caplog.at_level(logging.WARNING, logger=sweep.logger.name),
        pytest.raises(AssertionError, match="0 PD pair selections"),
    ):
        sweep.TestPDTopology()._pool_survives_losing_one(("pd_grpc", "m", None, gateway), "decode")

    assert not started
    assert f"{victim.base_url} outlived stop(); not restarted" in caplog.text


def test_pool_survives_losing_one_propagates_keyboard_interrupt_during_restart(monkeypatch):
    sweep = importlib.import_module("router.test_pd_topologies")

    class _InterruptedOnRestartWorker:
        def __init__(self, url: str) -> None:
            self.base_url = url
            self._alive = True

        def is_alive(self) -> bool:
            return self._alive

        def stop(self) -> None:
            self._alive = False

        def start(self, timeout: int = 0) -> None:
            raise KeyboardInterrupt

    gateway = SimpleNamespace(
        prefill_workers=[_InterruptedOnRestartWorker("http://127.0.0.1:20000")],
        decode_workers=[
            _InterruptedOnRestartWorker("http://127.0.0.1:20001"),
            _InterruptedOnRestartWorker("http://127.0.0.1:20002"),
        ],
    )
    monkeypatch.setattr(sweep, "_moriio_holds_memory_of", lambda _role: False)
    monkeypatch.setattr(sweep, "_wait_for_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(sweep, "_pairs_logged", lambda: [])
    monkeypatch.setattr(sweep, "_ask", lambda *_a, **_kw: None)

    def _fail_pairs(*_a, **_kw):
        raise AssertionError("router logged 0 PD pair selections")

    monkeypatch.setattr(sweep, "_wait_for_pairs", _fail_pairs)

    with pytest.raises(KeyboardInterrupt) as exc_info:
        sweep.TestPDTopology()._pool_survives_losing_one(("pd_http", "m", None, gateway), "decode")

    assert isinstance(exc_info.value.__context__, AssertionError)
    assert "0 PD pair selections" in str(exc_info.value.__context__)


def test_pool_survives_losing_one_skips_restart_on_keyboard_interrupt(monkeypatch):
    sweep = importlib.import_module("router.test_pd_topologies")
    started = False

    class _FailingRestartWorker:
        def __init__(self, url: str) -> None:
            self.base_url = url
            self._alive = True

        def is_alive(self) -> bool:
            return self._alive

        def stop(self) -> None:
            self._alive = False

        def start(self, timeout: int = 0) -> None:
            nonlocal started
            started = True
            raise RuntimeError("worker died during startup")

    gateway = SimpleNamespace(
        prefill_workers=[_FailingRestartWorker("http://127.0.0.1:20000")],
        decode_workers=[
            _FailingRestartWorker("http://127.0.0.1:20001"),
            _FailingRestartWorker("http://127.0.0.1:20002"),
        ],
    )
    monkeypatch.setattr(sweep, "_moriio_holds_memory_of", lambda _role: False)
    monkeypatch.setattr(sweep, "_wait_for_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(sweep, "_pairs_logged", lambda: [])
    monkeypatch.setattr(sweep, "_ask", lambda *_a, **_kw: None)

    def _interrupt_pairs(*_a, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(sweep, "_wait_for_pairs", _interrupt_pairs)

    with pytest.raises(KeyboardInterrupt):
        sweep.TestPDTopology()._pool_survives_losing_one(("pd_http", "m", None, gateway), "decode")

    assert not started


def test_nixl_push_requires_the_measured_receive_to_finish():
    prefill = "calling _xfer_blocks on remote rank 0 with remote block size 16 for req chatcmpl-measured-ab12"
    decode = (
        "NixlPushConnector update_state_after_alloc: num_external_tokens=64, "
        "kv_transfer_params={'transfer_id': 'xfer-measured'}\n"
        "Sent PUSH_REG for chatcmpl-measured-ef34 to engine p\n"
        "Rank 0, get_finished: 0 requests done sending and 1 requests done recving (0 failed)\n"
        "NixlPushConnector request_finished(chatcmpl-measured-ef34), request_status=FINISHED_STOPPED\n"
    )
    assert nixl_push_received(prefill, decode, "measured")
    assert not nixl_push_received(prefill, decode, "another")
    assert not nixl_push_received(prefill.replace("measured", "readiness"), decode, "measured")
    allocation, registration, completion, finish = decode.splitlines(keepends=True)
    for invalid in [
        allocation + completion + registration + finish,
        allocation + registration + finish + completion,
        decode.replace("measured", "readiness"),
        decode.replace("tokens=64", "tokens=0"),
        decode.replace("0 failed", "1 failed"),
        decode.replace("1 requests done recving", "0 requests done recving"),
        decode.replace("get_finished", "Sent PUSH_REG for readiness\nget_finished"),
        decode.replace("request_finished", "cancelled"),
        decode + "recomputing after a failed transfer",
    ]:
        assert not nixl_push_received(prefill, invalid, "measured")
    assert not nixl_push_received(prefill + " transfer_failed", decode, "measured")
