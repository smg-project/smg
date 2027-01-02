"""CPU-only checks for the PD fleet's launch, readiness and cleanup contract."""

from importlib import import_module
from types import SimpleNamespace

import pytest
from infra import worker as worker_module
from infra.constants import ENV_STARTUP_PROFILE, ENV_STARTUP_TIMEOUT, ConnectionMode, WorkerType
from infra.no_startup_profile import no_startup_profile  # noqa: F401

setup = import_module("fixtures.setup_backend")


@pytest.fixture
def fleet(monkeypatch):
    events = []
    clock = [100.0]
    monkeypatch.delenv(ENV_STARTUP_TIMEOUT, raising=False)
    monkeypatch.delenv(ENV_STARTUP_PROFILE, raising=False)
    # The fleet's readiness bound is `worker_startup_timeout`, which reads the
    # spec through the worker module: both readers get the stub.
    for module in (setup, worker_module):
        monkeypatch.setattr(module, "get_model_spec", lambda _: {"tp": 1, "startup_timeout": 10})
    monkeypatch.setattr(setup.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(setup, "_worker_start_failures", {})

    def ready(worker, timeout):
        events.append(("ready", worker, timeout))
        clock[0] += 1

    def start(**kwargs):
        workers = []
        wait_ready = kwargs.get("wait_ready", True)  # the pool's default
        for index in range(kwargs["count"]):
            worker = SimpleNamespace(gpu_ids=[kwargs["gpu_offset"] + index])
            worker.wait_ready = lambda timeout, worker=worker: ready(worker, timeout)
            worker.stop = lambda worker=worker: events.append(("stop", worker))
            workers.append(worker)
            events.append(("start", worker, wait_ready))
            clock[0] += 1
            if wait_ready:
                ready(worker, 10)
        return workers

    monkeypatch.setattr(setup, "_start_workers_tracked", start)
    monkeypatch.setattr(
        setup,
        "_start_gateway",
        lambda gateway, gateway_config, **kw: events.append(("gateway", gateway_config)),
    )
    monkeypatch.setattr(setup, "_wait_for_serving", lambda *a: events.append(("serving",)))
    monkeypatch.setattr(setup, "_make_openai_client", lambda _: None)
    gateway = SimpleNamespace(base_url="http://test", shutdown=lambda: events.append(("shutdown",)))
    config = {**setup._WORKER_DEFAULTS, "prefill": 2, "decode": 2}

    def create(**overrides):
        return setup._setup_pd(
            "model",
            "path",
            "vllm",
            ConnectionMode.HTTP,
            {**config, **overrides},
            setup._GW_DEFAULTS,
            gateway,
            None,
        )

    return events, clock, create


def test_nixl_push_rejects_a_mixed_fleet_before_starting_workers(fleet, monkeypatch):
    events, _, create = fleet
    monkeypatch.setattr(setup, "vllm_kv_backend", lambda: "nixl-push")
    with pytest.raises(ValueError, match="Push on both sides"):
        next(create(decode_kv=["nixl-push", "nixl"]))
    assert events == []


def test_nixl_push_resolves_explicit_workers_and_the_lane_default(monkeypatch):
    monkeypatch.setattr(setup, "vllm_kv_backend", lambda: "nixl-push")
    assert setup._pd_kv_backends("vllm", ["nixl-push"], None) == {"nixl-push"}
    assert setup._pd_kv_backends("vllm", ["nixl"], ["nixl"]) == {"nixl"}
    assert setup._pd_kv_backends("sglang", None, None) == set()


def test_pd_default_spawns_all_pools_before_waiting(fleet):
    events, _, create = fleet
    backend = create()
    next(backend)
    assert [event[0] for event in events] == ["start"] * 4 + ["ready"] * 4 + [
        "gateway",
        "serving",
    ]
    assert all(event[2] is False for event in events[:4])
    assert [event[1].gpu_ids for event in events[:4]] == [[0], [1], [2], [3]]
    assert [event[2] for event in events[4:8]] == [10, 9, 8, 7]
    backend.close()
    assert [event[0] for event in events[-5:]] == ["shutdown"] + ["stop"] * 4


def test_pd_explicit_false_retains_serial_escape_hatch(fleet):
    events, _, create = fleet
    backend = create(parallel_start=False)
    next(backend)
    assert [event[0] for event in events[:8]] == ["start", "ready"] * 4
    assert all(event[2] is True for event in events[:8] if event[0] == "start")
    backend.close()


def test_pd_previous_pool_cleanup_does_not_consume_readiness_budget(fleet, monkeypatch):
    events, clock, create = fleet
    start = setup._start_workers_tracked

    def slow_start(**kwargs):
        # Pool acquisition can stop old workers before spawning replacements.
        clock[0] += 80
        workers = start(**kwargs)
        return workers

    monkeypatch.setattr(setup, "_start_workers_tracked", slow_start)
    backend = create()
    next(backend)
    assert len([event for event in events if event[0] == "ready"]) == 4
    assert setup._worker_start_failures == {}
    backend.close()


def test_pd_expired_readiness_deadline_stops_the_fleet(fleet, monkeypatch):
    events, clock, create = fleet
    start = setup._start_workers_tracked

    def slow_ready_start(**kwargs):
        workers = start(**kwargs)

        def ready(timeout):
            events.append(("ready", workers[0], timeout))
            clock[0] += timeout

        workers[0].wait_ready = ready
        return workers

    monkeypatch.setattr(setup, "_start_workers_tracked", slow_ready_start)
    with pytest.raises(TimeoutError):
        next(create())
    assert [event[0] for event in events] == ["start"] * 4 + ["ready", "shutdown"] + ["stop"] * 4
    assert setup._worker_start_failures == {"vllm": 1}


def test_pd_readiness_failure_stops_the_entire_fleet(fleet, monkeypatch):
    events, _, create = fleet
    start = setup._start_workers_tracked

    def failing_start(**kwargs):
        workers = start(**kwargs)
        if kwargs["worker_type"] == WorkerType.DECODE:

            def fail(timeout):
                raise RuntimeError("decode died")

            workers[0].wait_ready = fail
        return workers

    monkeypatch.setattr(setup, "_start_workers_tracked", failing_start)
    with pytest.raises(RuntimeError, match="decode died"):
        next(create())
    assert [event[1] for event in events if event[0] == "stop"] == [
        event[1] for event in events if event[0] == "start"
    ]
    assert setup._worker_start_failures == {"vllm": 1}


def test_partial_pd_pool_failure_stops_previously_started_workers(fleet, monkeypatch):
    events, _, _ = fleet
    start = setup._start_workers_tracked

    def fail_second(**kwargs):
        if kwargs["gpu_offset"] == 1:
            raise RuntimeError("second launch failed")
        return start(**kwargs)

    monkeypatch.setattr(setup, "_start_workers_tracked", fail_second)
    with pytest.raises(RuntimeError, match="second launch failed"):
        setup._start_pd_pool(
            model_id="model",
            engine="vllm",
            mode=ConnectionMode.HTTP,
            count=2,
            worker_type=WorkerType.PREFILL,
            log_dir=None,
            gpu_offset=0,
            wait_ready=False,
            tp=None,
            kv_backends=["nixl", "mooncake"],
        )
    assert [event[0] for event in events] == ["start", "stop"]
    assert events[0][1] is events[1][1]


def _gateway_timeout(events):
    """The readiness timeout the fleet's gateway started with."""
    return next(event[1]["timeout"] for event in events if event[0] == "gateway")


def test_pd_gateway_wait_takes_the_startup_floor(fleet, monkeypatch):
    events, _, create = fleet
    monkeypatch.setenv(ENV_STARTUP_TIMEOUT, "900")
    backend = create()
    next(backend)
    assert setup._GW_DEFAULTS["timeout"] < 900
    assert _gateway_timeout(events) == 900
    backend.close()


def test_epd_gateway_wait_takes_the_startup_floor(fleet, monkeypatch):
    events, _, _ = fleet
    monkeypatch.setenv(ENV_STARTUP_TIMEOUT, "900")
    gateway = SimpleNamespace(base_url="http://test", shutdown=lambda: events.append(("shutdown",)))
    backend = setup._setup_epd(
        "model",
        "path",
        "vllm",
        ConnectionMode.HTTP,
        (1, 1, 1),
        setup._WORKER_DEFAULTS,
        setup._GW_DEFAULTS,
        gateway,
        None,
    )
    next(backend)
    assert [event[0] for event in events] == ["start", "ready"] * 3 + ["gateway", "serving"]
    assert _gateway_timeout(events) == 900
    backend.close()
    assert [event[0] for event in events[-4:]] == ["shutdown"] + ["stop"] * 3


@pytest.fixture
def exported_profile(monkeypatch):
    # A startup profile left in the shell, as a profile lane exports it.
    monkeypatch.setenv(ENV_STARTUP_PROFILE, "vllm-mooncake-pd2")


def test_pd_fleet_ignores_a_startup_profile_left_in_the_shell(exported_profile, fleet):
    events, _, create = fleet
    backend = create()
    next(backend)
    assert [event[2] for event in events[4:8]] == [10, 9, 8, 7]
    backend.close()
