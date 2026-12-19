"""Engine-free tests for SGLang gRPC server startup ordering."""

import asyncio
import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from smg_grpc_proto import sglang_scheduler_pb2 as pb


def _module(name, **attrs):
    module = ModuleType(name)
    for attr, value in attrs.items():
        setattr(module, attr, value)
    return module


def test_object_storage_metadata_is_prepared_before_native_publish(server_mod, monkeypatch):
    calls = []

    class Published(Exception):
        pass

    monkeypatch.setattr(
        server_mod,
        "default_kv_events_config",
        lambda _args, exclude=(), **_kwargs: None,
    )
    monkeypatch.setattr(
        server_mod, "prepare_model_metadata", lambda args: calls.append(args.model_path)
    )

    def publish(args, *, role):
        assert calls == [args.model_path]
        assert role == "tokenizer"
        raise Published

    monkeypatch.setattr(server_mod, "publish", publish)
    args = SimpleNamespace(model_path="s3://bucket/checkpoint", disaggregation_mode="null")
    with pytest.raises(Published):
        asyncio.run(server_mod.serve_grpc(args))


def test_object_storage_download_failure_is_a_startup_configuration_error(server_mod, monkeypatch):
    from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

    def denied(_args):
        raise ServicerConfigError("object storage access denied")

    monkeypatch.setattr(
        server_mod,
        "default_kv_events_config",
        lambda _args, exclude=(), **_kwargs: None,
    )
    monkeypatch.setattr(server_mod, "prepare_model_metadata", denied)
    args = SimpleNamespace(model_path="s3://bucket/checkpoint", disaggregation_mode="null")
    with pytest.raises(SystemExit) as error:
        asyncio.run(server_mod.serve_grpc(args))
    assert error.value.code == 2


@pytest.fixture(autouse=True)
def python_servicer(monkeypatch):
    """These tests drive the Python servicer's start-up: since the Rust servicer
    became the default, the Python one is an explicit choice."""
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")


@pytest.fixture
def server_mod(monkeypatch):
    """Load server.py with lightweight stand-ins for optional runtime deps."""

    class PortArgs:
        @staticmethod
        def init_new(_server_args):
            raise AssertionError("test must replace PortArgs.init_new")

    class ServerArgs:
        pass

    stubs = {
        "grpc": _module("grpc", aio=SimpleNamespace()),
        "grpc_health": _module("grpc_health"),
        "grpc_health.v1": _module(
            "grpc_health.v1",
            health_pb2_grpc=SimpleNamespace(),
        ),
        "grpc_reflection": _module("grpc_reflection"),
        "grpc_reflection.v1alpha": _module(
            "grpc_reflection.v1alpha",
            reflection=SimpleNamespace(),
        ),
        "sglang": _module("sglang"),
        "sglang.srt": _module("sglang.srt"),
        "sglang.srt.configs": _module("sglang.srt.configs"),
        "sglang.srt.configs.model_config": _module(
            "sglang.srt.configs.model_config",
            ModelConfig=object,
        ),
        "sglang.srt.disaggregation": _module("sglang.srt.disaggregation"),
        "sglang.srt.disaggregation.utils": _module(
            "sglang.srt.disaggregation.utils",
            FAKE_BOOTSTRAP_HOST="2.2.2.2",
            DisaggregationMode=object,
        ),
        "sglang.srt.managers": _module("sglang.srt.managers"),
        "sglang.srt.managers.disagg_service": _module(
            "sglang.srt.managers.disagg_service",
            start_disagg_service=lambda _args: None,
        ),
        "sglang.srt.runtime_context": _module(
            "sglang.srt.runtime_context",
            publish=lambda _args, role: None,
        ),
        "sglang.srt.server_args": _module(
            "sglang.srt.server_args",
            PortArgs=PortArgs,
            ServerArgs=ServerArgs,
        ),
        "sglang.srt.utils": _module(
            "sglang.srt.utils",
            kill_process_tree=lambda _pid: None,
        ),
        "sglang.utils": _module(
            "sglang.utils",
            get_exception_traceback=lambda: "",
        ),
        "smg_grpc_proto": _module(
            "smg_grpc_proto",
            sglang_scheduler_pb2=SimpleNamespace(),
            sglang_scheduler_pb2_grpc=SimpleNamespace(),
        ),
        "smg_grpc_servicer.sglang.health_servicer": _module(
            "smg_grpc_servicer.sglang.health_servicer",
            SGLangHealthServicer=object,
        ),
        "smg_grpc_servicer.sglang.request_manager": _module(
            "smg_grpc_servicer.sglang.request_manager",
            GrpcRequestManager=object,
            init_request_tracing=lambda: False,
        ),
        "smg_grpc_servicer.sglang.scheduler_launcher": _module(
            "smg_grpc_servicer.sglang.scheduler_launcher",
            SchedulerStartError=type("SchedulerStartError", (RuntimeError,), {}),
            launch_scheduler_process_only=lambda **_kwargs: None,
            terminate_scheduler_processes=lambda _procs: None,
        ),
        "smg_grpc_servicer.sglang.servicer": _module(
            "smg_grpc_servicer.sglang.servicer",
            SGLangSchedulerServicer=object,
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    module_path = Path(__file__).parents[1] / "smg_grpc_servicer" / "sglang" / "server.py"
    spec = importlib.util.spec_from_file_location("test_sglang_grpc_server", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The exit over a dead engine without its guard: the guard would end the
    # test process after its grace.
    monkeypatch.setattr(module, "guarded_exit", lambda code, **_kwargs: SystemExit(code))
    return module


def test_request_manager_binds_before_scheduler_launch(monkeypatch, server_mod):
    events = []
    server_args = object()
    port_args = object()
    request_manager = SimpleNamespace(shutdown=AsyncMock())
    scheduler_info = {"status": "ready"}
    scheduler_procs = [object()]

    def init_ports(args):
        assert args is server_args
        events.append("ports")
        return port_args

    def create_request_manager(**kwargs):
        assert kwargs == {
            "server_args": server_args,
            "port_args": port_args,
            "bootstrap_server": "bootstrap",
        }
        events.append("request-manager")
        return request_manager

    def launch_scheduler(**kwargs):
        assert kwargs == {
            "server_args": server_args,
            "port_args": port_args,
        }
        events.append("scheduler")
        return scheduler_info, port_args, scheduler_procs

    monkeypatch.setattr(server_mod.PortArgs, "init_new", init_ports)
    monkeypatch.setattr(server_mod, "GrpcRequestManager", create_request_manager)
    monkeypatch.setattr(server_mod, "launch_scheduler_process_only", launch_scheduler)

    result = asyncio.run(
        server_mod._launch_scheduler_with_request_manager(
            server_args,
            bootstrap_server="bootstrap",
        )
    )

    assert events == ["ports", "request-manager", "scheduler"]
    assert result == (scheduler_info, port_args, scheduler_procs, request_manager)
    request_manager.shutdown.assert_not_awaited()


def test_scheduler_launch_failure_closes_bound_manager(monkeypatch, server_mod):
    events = []
    manager = None

    class BoundSocket:
        closed = False

        def close(self):
            self.closed = True

    class RequestManager:
        def __init__(self, **_kwargs):
            nonlocal manager
            manager = self
            self.socket = BoundSocket()
            self.asyncio_tasks = {asyncio.create_task(asyncio.Event().wait())}
            self.shutdown_called = False
            events.append("request-manager")

        async def shutdown(self):
            self.shutdown_called = True
            events.append("shutdown")
            for task in self.asyncio_tasks:
                task.cancel()
            await asyncio.gather(*self.asyncio_tasks, return_exceptions=True)
            self.socket.close()

    def fail_launch(**_kwargs):
        events.append("scheduler")
        raise RuntimeError("scheduler failed")

    monkeypatch.setattr(server_mod.PortArgs, "init_new", lambda _args: object())
    monkeypatch.setattr(server_mod, "GrpcRequestManager", RequestManager)
    monkeypatch.setattr(server_mod, "launch_scheduler_process_only", fail_launch)

    async def launch():
        with pytest.raises(RuntimeError, match="scheduler failed"):
            await server_mod._launch_scheduler_with_request_manager(object())

    asyncio.run(launch())

    assert events == ["request-manager", "scheduler", "shutdown"]
    assert manager.shutdown_called
    assert manager.socket.closed
    assert all(task.done() for task in manager.asyncio_tasks)


def test_scheduler_launch_failure_never_starts_serving(monkeypatch, server_mod):
    grpc_server_factory = Mock()
    health_servicer_factory = Mock()
    warmup_thread_factory = Mock()

    launcher = sys.modules["smg_grpc_servicer.sglang.scheduler_launcher"]

    async def fail_launch(**_kwargs):
        raise launcher.SchedulerStartError("scheduler failed")

    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", fail_launch)
    monkeypatch.setattr(server_mod.grpc.aio, "server", grpc_server_factory, raising=False)
    monkeypatch.setattr(server_mod, "SGLangHealthServicer", health_servicer_factory)
    monkeypatch.setattr(server_mod.threading, "Thread", warmup_thread_factory)

    server_args = SimpleNamespace(disaggregation_mode="null")
    # smg-lab #292: an engine that did not start is a named exit, not a traceback.
    with pytest.raises(SystemExit) as raised:
        asyncio.run(server_mod.serve_grpc(server_args))
    assert raised.value.code == 1

    grpc_server_factory.assert_not_called()
    health_servicer_factory.assert_not_called()
    warmup_thread_factory.assert_not_called()


def test_generation_warmup_sends_valid_sampling_defaults(monkeypatch, server_mod):
    """Proto scalar defaults must not leak into SGLang sampling validation."""
    complete = Mock()
    complete.HasField.return_value = True
    stub = Mock()
    stub.GetModelInfo.return_value = pb.GetModelInfoResponse(is_generation=True)
    stub.Generate.return_value = [complete]
    channel = Mock()

    monkeypatch.setattr(
        server_mod.grpc,
        "insecure_channel",
        Mock(return_value=channel),
        raising=False,
    )
    monkeypatch.setattr(server_mod, "sglang_scheduler_pb2", pb)
    monkeypatch.setattr(
        server_mod,
        "sglang_scheduler_pb2_grpc",
        SimpleNamespace(SglangSchedulerStub=lambda _channel: stub),
    )
    monkeypatch.setattr(
        server_mod,
        "DisaggregationMode",
        SimpleNamespace(NULL=SimpleNamespace(value="null")),
    )
    monkeypatch.setattr(server_mod.time, "sleep", lambda _seconds: None)

    server_args = SimpleNamespace(
        host="127.0.0.1",
        port=30000,
        disaggregation_mode="null",
    )
    assert server_mod._execute_grpc_server_warmup(server_args) is True

    params = stub.Generate.call_args.args[0].sampling_params
    assert params.temperature == 0.0
    assert params.top_p == 1.0
    assert params.top_k == 1
    assert params.repetition_penalty == 1.0
    assert params.n == 1
    assert params.max_new_tokens == 8
    channel.close.assert_called_once()


def test_the_planned_warm_up_stays_off_on_a_disaggregation_role(monkeypatch, server_mod, caplog):
    """This servicer's own warm-up request carried the stand-in bootstrap
    already; the planned pass on a prefill or decode side is the Rust
    launcher's, so the planner is never asked here, and a single engine still
    plans."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        server_mod, "DisaggregationMode", SimpleNamespace(NULL=SimpleNamespace(value="null"))
    )
    never = Mock(side_effect=AssertionError("the planner must not be asked on a side"))
    monkeypatch.setattr(server_mod, "warmup_inputs", never)
    for mode in ("prefill", "decode"):
        side = SimpleNamespace(disaggregation_mode=mode)
        assert server_mod._planned_warmup(side, SimpleNamespace(), channel=None) is None
    never.assert_not_called()
    assert any(
        "Planned warm-up: none on a disaggregation role on this servicer" in r.getMessage()
        for r in caplog.records
    )
    asked = Mock(return_value=None)
    monkeypatch.setattr(server_mod, "warmup_inputs", asked)
    single = SimpleNamespace(disaggregation_mode="null")
    assert server_mod._planned_warmup(single, SimpleNamespace(), channel=None) is None
    asked.assert_called_once()


def test_a_failed_planned_warm_up_never_ends_the_server(monkeypatch, server_mod, caplog):
    """The planned pass is an optimisation: when it raises past its own
    guards, the first warm-up request still counts and the process stays up
    (the outer guard of the warm-up would otherwise kill the process tree)."""
    caplog.set_level(logging.ERROR)
    complete = Mock()
    complete.HasField.return_value = True
    stub = Mock()
    stub.GetModelInfo.return_value = pb.GetModelInfoResponse(is_generation=True)
    stub.Generate.return_value = [complete]
    channel = Mock()
    killed = Mock()

    monkeypatch.setattr(
        server_mod.grpc, "insecure_channel", Mock(return_value=channel), raising=False
    )
    monkeypatch.setattr(server_mod, "sglang_scheduler_pb2", pb)
    monkeypatch.setattr(
        server_mod,
        "sglang_scheduler_pb2_grpc",
        SimpleNamespace(SglangSchedulerStub=lambda _channel: stub),
    )
    monkeypatch.setattr(
        server_mod, "DisaggregationMode", SimpleNamespace(NULL=SimpleNamespace(value="null"))
    )
    monkeypatch.setattr(server_mod.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(server_mod, "kill_process_tree", killed)

    def broken(_server_args, _facts):
        raise AttributeError("no such argument on this engine release")

    monkeypatch.setattr(server_mod, "warmup_inputs", broken)

    server_args = SimpleNamespace(host="127.0.0.1", port=30000, disaggregation_mode="null")
    assert server_mod._execute_grpc_server_warmup(server_args) is True
    killed.assert_not_called()
    channel.close.assert_called_once()
    assert any(
        "The planned warm-up failed; the server serves without it" in r.getMessage()
        for r in caplog.records
    )


def _serving_server(monkeypatch, server_mod, events, *, scheduler_exited):
    """`serve_grpc` up to the wait for the scheduler, every collaborator stood in
    for; the wait reports `scheduler_exited`."""
    scheduler_procs = [object(), object()]
    request_manager = object()

    async def stop_server(grace):
        events.append("server-stop")

    async def shutdown_servicer():
        events.append("servicer-shutdown")

    async def wait_for_shutdown(*_args):
        events.append("scheduler-wait")
        return scheduler_exited

    grpc_server = SimpleNamespace(
        add_insecure_port=Mock(),
        start=AsyncMock(),
        stop=AsyncMock(side_effect=stop_server),
    )
    health_servicer = SimpleNamespace(
        set_not_serving=Mock(side_effect=lambda: events.append("health"))
    )
    servicer = SimpleNamespace(shutdown=AsyncMock(side_effect=shutdown_servicer))
    warmup_thread = SimpleNamespace(start=Mock(), is_alive=Mock(return_value=False))

    async def launch(**_kwargs):
        return {}, object(), scheduler_procs, request_manager

    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", launch)
    monkeypatch.setattr(
        server_mod,
        "ModelConfig",
        SimpleNamespace(from_server_args=Mock(return_value=object())),
    )
    monkeypatch.setattr(
        server_mod.grpc.aio, "server", Mock(return_value=grpc_server), raising=False
    )
    monkeypatch.setattr(server_mod, "SGLangHealthServicer", Mock(return_value=health_servicer))
    monkeypatch.setattr(
        server_mod.health_pb2_grpc, "add_HealthServicer_to_server", Mock(), raising=False
    )
    monkeypatch.setattr(server_mod, "SGLangSchedulerServicer", Mock(return_value=servicer))
    monkeypatch.setattr(
        server_mod.sglang_scheduler_pb2_grpc,
        "add_SglangSchedulerServicer_to_server",
        Mock(),
        raising=False,
    )
    monkeypatch.setattr(
        server_mod,
        "sglang_scheduler_pb2",
        SimpleNamespace(
            DESCRIPTOR=SimpleNamespace(
                services_by_name={
                    "SglangScheduler": SimpleNamespace(full_name="test.SglangScheduler")
                }
            )
        ),
    )
    monkeypatch.setattr(server_mod.reflection, "SERVICE_NAME", "reflection", raising=False)
    monkeypatch.setattr(server_mod.reflection, "enable_server_reflection", Mock(), raising=False)
    monkeypatch.setattr(server_mod.threading, "Thread", Mock(return_value=warmup_thread))
    monkeypatch.setattr(
        server_mod, "wait_for_scheduler_shutdown", AsyncMock(side_effect=wait_for_shutdown)
    )
    monkeypatch.setattr(
        server_mod,
        "terminate_scheduler_processes",
        Mock(side_effect=lambda _procs: events.append("scheduler-terminate")),
    )
    return SimpleNamespace(
        disaggregation_mode="null",
        host="127.0.0.1",
        port=50051,
        ssl_certfile=None,
        ssl_keyfile=None,
    )


def test_a_scheduler_exit_after_start_up_ends_the_server_with_exit_code_1(monkeypatch, server_mod):
    """smg-lab #292: when the watchdog reports that a scheduler process exited
    on its own, the server shuts down as on a signal and the servicer exits
    with code 1 instead of 0 (an orchestrator restarts it)."""
    events = []
    server_args = _serving_server(monkeypatch, server_mod, events, scheduler_exited=True)

    with pytest.raises(SystemExit) as raised:
        asyncio.run(server_mod.serve_grpc(server_args, model_info={}))

    assert raised.value.code == 1
    assert events == [
        "scheduler-wait",
        "health",
        "server-stop",
        "servicer-shutdown",
        "scheduler-terminate",
    ]


def test_a_signal_shutdown_still_returns_normally(monkeypatch, server_mod):
    events = []
    server_args = _serving_server(monkeypatch, server_mod, events, scheduler_exited=False)
    assert asyncio.run(server_mod.serve_grpc(server_args, model_info={})) is None
    assert events[0] == "scheduler-wait" and events[-1] == "scheduler-terminate"


def test_a_servicer_configuration_error_is_a_named_exit_not_a_traceback(
    monkeypatch, server_mod, caplog
):
    """smg-lab #292: a knob the servicer cannot use (the implementation
    selector here) ends the start with one ERROR line naming it and exit
    code 2, before any scheduler or engine work."""
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "bogus")
    launched = Mock()
    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", launched)
    caplog.set_level(logging.ERROR)

    with pytest.raises(SystemExit) as raised:
        asyncio.run(server_mod.serve_grpc(SimpleNamespace(disaggregation_mode="null")))

    assert raised.value.code == 2
    assert "SMG_SGLANG_SERVICER_IMPL" in caplog.text and "bogus" in caplog.text
    launched.assert_not_called()


def test_server_waits_for_scheduler_shutdown(monkeypatch, server_mod):
    events = []
    scheduler_procs = [object(), object()]
    request_manager = object()

    async def stop_server(grace):
        assert grace == 5.0
        events.append("server-stop")

    async def shutdown_servicer():
        events.append("servicer-shutdown")

    async def wait_for_shutdown(*_args):
        events.append("scheduler-wait")

    grpc_server = SimpleNamespace(
        add_insecure_port=Mock(),
        start=AsyncMock(),
        stop=AsyncMock(side_effect=stop_server),
    )
    health_servicer = SimpleNamespace(
        set_not_serving=Mock(side_effect=lambda: events.append("health"))
    )
    servicer = SimpleNamespace(shutdown=AsyncMock(side_effect=shutdown_servicer))
    warmup_thread = SimpleNamespace(
        start=Mock(),
        is_alive=Mock(return_value=False),
    )
    wait_for_scheduler_shutdown = AsyncMock(side_effect=wait_for_shutdown)
    terminate_scheduler_processes = Mock(
        side_effect=lambda _procs: events.append("scheduler-terminate")
    )

    async def launch(**_kwargs):
        return {}, object(), scheduler_procs, request_manager

    model_config = object()
    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", launch)
    monkeypatch.setattr(
        server_mod,
        "ModelConfig",
        SimpleNamespace(from_server_args=Mock(return_value=model_config)),
    )
    monkeypatch.setattr(
        server_mod.grpc.aio,
        "server",
        Mock(return_value=grpc_server),
        raising=False,
    )
    monkeypatch.setattr(
        server_mod,
        "SGLangHealthServicer",
        Mock(return_value=health_servicer),
    )
    monkeypatch.setattr(
        server_mod.health_pb2_grpc,
        "add_HealthServicer_to_server",
        Mock(),
        raising=False,
    )
    monkeypatch.setattr(
        server_mod,
        "SGLangSchedulerServicer",
        Mock(return_value=servicer),
    )
    monkeypatch.setattr(
        server_mod.sglang_scheduler_pb2_grpc,
        "add_SglangSchedulerServicer_to_server",
        Mock(),
        raising=False,
    )
    monkeypatch.setattr(
        server_mod,
        "sglang_scheduler_pb2",
        SimpleNamespace(
            DESCRIPTOR=SimpleNamespace(
                services_by_name={
                    "SglangScheduler": SimpleNamespace(full_name="test.SglangScheduler")
                }
            )
        ),
    )
    monkeypatch.setattr(server_mod.reflection, "SERVICE_NAME", "reflection", raising=False)
    monkeypatch.setattr(
        server_mod.reflection,
        "enable_server_reflection",
        Mock(),
        raising=False,
    )
    monkeypatch.setattr(
        server_mod.threading,
        "Thread",
        Mock(return_value=warmup_thread),
    )
    monkeypatch.setattr(
        server_mod,
        "wait_for_scheduler_shutdown",
        wait_for_scheduler_shutdown,
    )
    monkeypatch.setattr(
        server_mod,
        "terminate_scheduler_processes",
        terminate_scheduler_processes,
    )

    server_args = SimpleNamespace(
        disaggregation_mode="null",
        host="127.0.0.1",
        port=50051,
        ssl_certfile=None,
        ssl_keyfile=None,
    )
    asyncio.run(server_mod.serve_grpc(server_args, model_info={}))

    wait_for_scheduler_shutdown.assert_awaited_once()
    waited_processes, stop_event = wait_for_scheduler_shutdown.await_args.args
    assert waited_processes is scheduler_procs
    assert isinstance(stop_event, asyncio.Event)
    assert events == [
        "scheduler-wait",
        "health",
        "server-stop",
        "servicer-shutdown",
        "scheduler-terminate",
    ]
    grpc_server.start.assert_awaited_once_with()
    grpc_server.stop.assert_awaited_once_with(5.0)
    servicer.shutdown.assert_awaited_once_with()
    terminate_scheduler_processes.assert_called_once_with(scheduler_procs)


def test_post_launch_startup_failure_releases_owned_resources(monkeypatch, server_mod):
    request_manager = SimpleNamespace(shutdown=AsyncMock())
    scheduler_procs = [object(), object()]
    terminate_scheduler_processes = Mock()

    async def launch(**_kwargs):
        return {"status": "ready"}, object(), scheduler_procs, request_manager

    model_config_factory = Mock(side_effect=RuntimeError("model config failed"))
    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", launch)
    monkeypatch.setattr(
        server_mod,
        "ModelConfig",
        SimpleNamespace(from_server_args=model_config_factory),
    )
    monkeypatch.setattr(
        server_mod,
        "terminate_scheduler_processes",
        terminate_scheduler_processes,
        raising=False,
    )

    server_args = SimpleNamespace(disaggregation_mode="null")
    with pytest.raises(RuntimeError, match="model config failed"):
        asyncio.run(server_mod.serve_grpc(server_args))

    request_manager.shutdown.assert_awaited_once_with()
    terminate_scheduler_processes.assert_called_once_with(scheduler_procs)


def test_failed_startup_cleanup_runs_in_reverse_ownership_order(monkeypatch, server_mod):
    events = []
    scheduler_procs = [object()]

    health_servicer = SimpleNamespace(
        set_not_serving=Mock(side_effect=lambda: events.append("health"))
    )

    async def stop_server(grace):
        assert grace == 0
        events.append("server")

    async def shutdown_manager():
        events.append("manager")

    server = SimpleNamespace(stop=AsyncMock(side_effect=stop_server))
    request_manager = SimpleNamespace(shutdown=AsyncMock(side_effect=shutdown_manager))
    terminate_scheduler_processes = Mock(side_effect=lambda _procs: events.append("schedulers"))
    monkeypatch.setattr(
        server_mod,
        "terminate_scheduler_processes",
        terminate_scheduler_processes,
    )

    asyncio.run(
        server_mod._cleanup_failed_startup(
            server,
            health_servicer,
            request_manager,
            scheduler_procs,
        )
    )

    assert events == ["health", "server", "schedulers", "manager"]
    terminate_scheduler_processes.assert_called_once_with(scheduler_procs)


def test_request_tracing_initializes_after_the_runtime_context_is_published(
    monkeypatch, server_mod
):
    """smg-lab#182: the Python servicer initializes SGLang's tracing in its
    own process (as SGLang's HTTP frontend does) once the runtime context is
    published and before anything else starts; the request manager then
    starts each request's trace from the Router's context."""
    events = []
    monkeypatch.setattr(server_mod, "publish", lambda _args, role: events.append(f"publish:{role}"))

    def init_tracing():
        events.append("tracing")
        return True

    async def stop_here(**_kwargs):
        events.append("launch")
        raise RuntimeError("stop here")

    monkeypatch.setattr(server_mod, "init_request_tracing", init_tracing)
    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", stop_here)
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")
    with pytest.raises(RuntimeError, match="stop here"):
        asyncio.run(server_mod.serve_grpc(SimpleNamespace(disaggregation_mode="null")))
    assert events == ["publish:tokenizer", "tracing", "launch"]


def test_the_python_servicer_is_refused_under_the_tls_variables(monkeypatch, server_mod, caplog):
    """The Python servicer does not read the servicer's TLS variables: a
    launch that set them is one ERROR line and exit code 2 before the
    schedulers start, not a listener without the rules they ask for."""
    launched = []

    async def launch(**_kwargs):
        launched.append("launch")
        raise RuntimeError("the schedulers must not start")

    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", launch)
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")
    monkeypatch.setenv("SMG_SERVICER_TLS_CALLERS", "spiffe://example/router=/pkg.S/Generate")
    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as raised:
            asyncio.run(server_mod.serve_grpc(SimpleNamespace(disaggregation_mode="null")))
    assert raised.value.code == 2 and launched == []
    assert "SGLang's Python servicer serves no TLS" in caplog.text


def test_the_python_servicer_turns_the_kv_event_publisher_on_by_default_too(
    monkeypatch, server_mod, caplog
):
    """A launcher without --kv-events-config left SGLang publishing nothing
    under the Python servicer, while the Rust path turned the publisher on by
    itself: `serve_grpc` applies the same default to the server args before
    the schedulers and the servicer are built from them, with the same opt-out
    and the same log line."""
    from smg_grpc_servicer.sglang import rust as sglang_rust

    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")
    monkeypatch.delenv(sglang_rust.KV_EVENTS_ENV, raising=False)

    def serve(configure):
        """One start with every collaborator stood in for; what the scheduler
        launch and the server args ended up with."""
        events = []
        server_args = _serving_server(monkeypatch, server_mod, events, scheduler_exited=False)
        configure(server_args)
        launch = server_mod._launch_scheduler_with_request_manager
        seen = {}

        async def recording_launch(**kwargs):
            seen["launched_with"] = getattr(kwargs["server_args"], "kv_events_config", None)
            return await launch(**kwargs)

        monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", recording_launch)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            assert asyncio.run(server_mod.serve_grpc(server_args, model_info={})) is None
        assert server_mod.SGLangSchedulerServicer.call_args.kwargs["server_args"] is server_args
        return seen["launched_with"], getattr(server_args, "kv_events_config", None)

    # Nothing given: the schedulers start with the publisher on, at a free
    # port of this host rather than SGLang's fixed default, the servicer reads
    # the same server args, and the operator reads why.
    launched_with, applied = serve(lambda args: None)
    assert launched_with == applied
    config = json.loads(applied)
    assert config == {
        "publisher": "zmq",
        "endpoint": config["endpoint"],
        "replay_endpoint": config["replay_endpoint"],
    }
    assert config["endpoint"].startswith("tcp://*:") and config["endpoint"] != "tcp://*:5557"
    assert (
        config["replay_endpoint"].startswith("tcp://*:")
        and config["replay_endpoint"] != config["endpoint"]
    )
    assert (
        "KV event publishing enabled: no --kv-events-config was given, so SGLang's ZMQ "
        "publisher is on at a port found free on this host and SubscribeKvEvents relays "
        f"it; pass --kv-events-config to name the endpoint, or set {sglang_rust.KV_EVENTS_ENV}=0 to leave it off"
    ) in caplog.text
    # The opt-out: the server args reach the schedulers as parsed, and nothing is said.
    monkeypatch.setenv(sglang_rust.KV_EVENTS_ENV, "0")
    assert serve(lambda args: None) == (None, None)
    assert "KV event publishing" not in caplog.text
    # An explicit configuration is kept as given, off included.
    monkeypatch.delenv(sglang_rust.KV_EVENTS_ENV)
    given = '{"publisher": "null"}'
    assert serve(lambda args: setattr(args, "kv_events_config", given)) == (given, given)
    assert "KV event publishing" not in caplog.text


def test_a_host_with_no_free_publisher_port_is_a_named_exit_on_the_python_path_too(
    monkeypatch, server_mod, caplog
):
    """The default's endpoint is a port found free on the host; a host with no
    free block of them is a configuration error, and the Python path answers
    it as the Rust path does: one ERROR line naming the knob and exit code 2,
    before any scheduler starts, not a traceback."""
    from smg_grpc_servicer import rust_lifecycle
    from smg_grpc_servicer.sglang import rust as sglang_rust

    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")
    monkeypatch.delenv(sglang_rust.KV_EVENTS_ENV, raising=False)
    refusal = "no block of 1 consecutive free ports for the KV event publishers"

    def no_block(ranks=1, exclude=()):
        raise rust_lifecycle.ServicerConfigError(
            f"{refusal} after 64 draws; pass --kv-events-config with an endpoint"
        )

    monkeypatch.setattr(rust_lifecycle, "_free_kv_events_endpoint_pair", no_block)
    server_args = _serving_server(monkeypatch, server_mod, [], scheduler_exited=False)
    launched = Mock()
    monkeypatch.setattr(server_mod, "_launch_scheduler_with_request_manager", launched)
    caplog.set_level(logging.ERROR)
    with pytest.raises(SystemExit) as raised:
        asyncio.run(server_mod.serve_grpc(server_args, model_info={}))
    assert raised.value.code == 2
    assert refusal in caplog.text and "--kv-events-config" in caplog.text
    launched.assert_not_called()


@pytest.mark.parametrize(
    ("hook", "sidecar_port", "mode", "excluded"),
    [
        (True, None, "null", {50052}),
        (True, 29300, "null", {29300}),
        (False, None, "null", set()),
        (False, None, "prefill", {20000}),
        (True, None, "prefill", {20000, 50052}),
    ],
    ids=["default-port", "named-port", "no-hook", "prefill-bootstrap", "bootstrap-and-sidecar"],
)
def test_the_python_path_draws_the_publishers_clear_of_sglangs_http_sidecar(
    monkeypatch, server_mod, hook, sidecar_port, mode, excluded
):
    """SGLang's embedding process binds its HTTP sidecar from
    `on_request_manager_ready`, after the schedulers started and so after the
    publishers' ports were drawn, at --smg-http-sidecar-port or else the gRPC
    port + 1, and a prefill side starts its bootstrap server after the draw:
    the draw is told to keep clear of both. Without the hook nothing binds at
    the sidecar's port, and without the prefill role nothing at the
    bootstrap port."""
    from smg_grpc_servicer import rust_lifecycle

    asked: list = []

    def recorded(server_args, exclude=(), *, skip_multinode=False):
        asked.append((set(exclude), skip_multinode))
        raise rust_lifecycle.ServicerConfigError("the draw is where this test stops")

    monkeypatch.setattr(server_mod, "default_kv_events_config", recorded)
    server_args = _serving_server(monkeypatch, server_mod, [], scheduler_exited=False)
    server_args.smg_http_sidecar_port = sidecar_port
    server_args.disaggregation_mode = mode
    server_args.disaggregation_bootstrap_port = 20000
    callback = AsyncMock() if hook else None
    with pytest.raises(SystemExit):
        asyncio.run(
            server_mod.serve_grpc(server_args, model_info={}, on_request_manager_ready=callback)
        )
    assert asked == [(excluded, True)]


def test_the_python_path_leaves_kv_events_off_on_sealed_multinode_attention_dp(
    monkeypatch, server_mod
):
    """Multi-node attention DP runs remote ranks on other hosts; the Python servicer leaves
    automatic KV events off on sealed ServerArgs instead of declaring a loopback relay."""

    class _SealedArgs:
        def __init__(self, **fields):
            object.__setattr__(self, "_resolution_finished", False)
            for key, value in fields.items():
                object.__setattr__(self, key, value)
            object.__setattr__(self, "_resolved_overrides", [])
            object.__setattr__(self, "_resolution_finished", True)

        def __setattr__(self, name, value):
            if not name.startswith("_") and getattr(self, "_resolution_finished", False):
                raise AttributeError(f"server_args.{name} assigned after resolution")
            object.__setattr__(self, name, value)

    class _ResolvedView:
        def __init__(self, server_args):
            overlay = {}
            for _source, declared in getattr(server_args, "_resolved_overrides", ()):
                overlay.update(declared)
            object.__setattr__(self, "_server_args", server_args)
            object.__setattr__(self, "_overlay", overlay)

        def __getattr__(self, name):
            overlay = object.__getattribute__(self, "_overlay")
            if name in overlay:
                return overlay[name]
            return getattr(object.__getattribute__(self, "_server_args"), name)

    def _declare_resolution(server_args, source, **fields):
        server_args._resolved_overrides.append((source, dict(fields)))

    monkeypatch.setitem(sys.modules, "sglang.srt.arg_groups", _module("sglang.srt.arg_groups"))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.arg_groups.model_override_base",
        _module("sglang.srt.arg_groups.model_override_base", resolved_view=_ResolvedView),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.arg_groups.overrides",
        _module("sglang.srt.arg_groups.overrides", declare_resolution=_declare_resolution),
    )
    monkeypatch.delenv("SMG_SGLANG_SERVICER_KV_EVENTS", raising=False)
    monkeypatch.setattr(server_mod, "prepare_model_metadata", lambda _args: None)

    class _Published(Exception):
        pass

    def _publish(_args, *, role):
        raise _Published

    monkeypatch.setattr(server_mod, "publish", _publish)
    multi = _SealedArgs(
        model_path="org/model",
        nnodes=2,
        node_rank=0,
        tp_size=2,
        dp_size=1,
        attn_dp_size=2,
        enable_dp_attention=False,
        kv_events_config=None,
        disaggregation_mode="null",
        host="127.0.0.1",
        port=30011,
    )
    with pytest.raises(_Published):
        asyncio.run(server_mod.serve_grpc(multi))
    assert multi._resolved_overrides == []
    assert _ResolvedView(multi).kv_events_config is None

    single = _SealedArgs(
        model_path="org/model",
        nnodes=1,
        node_rank=0,
        tp_size=2,
        dp_size=1,
        attn_dp_size=2,
        enable_dp_attention=False,
        kv_events_config=None,
        disaggregation_mode="null",
        host="127.0.0.1",
        port=30011,
    )
    with pytest.raises(_Published):
        asyncio.run(server_mod.serve_grpc(single))
    assert len(single._resolved_overrides) == 1
    assert _ResolvedView(single).kv_events_config is not None


def test_the_sidecar_note_on_the_rust_servicer_names_metrics_and_warns_when_asked_for(
    monkeypatch, server_mod, caplog
):
    """On the Rust servicer SGLang's HTTP sidecar never starts, so its admin and
    profiling endpoints stay off, and of its /metrics only the scheduler's
    series are served (by the launcher, on the sidecar's port): a note on every
    launch that hands the request-manager callback, naming where the frontend's
    request metrics are instead and the Python servicer as the way to keep the
    sidecar; a WARNING when the launch asked for the sidecar's metrics
    (--enable-metrics), whose frontend series it does not get."""
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "rust")

    async def rust_served(_server_args):
        return 0

    monkeypatch.setattr(server_mod, "serve_rust", rust_served)

    def launch(enable_metrics):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            with pytest.raises(SystemExit) as raised:
                asyncio.run(
                    server_mod.serve_grpc(
                        SimpleNamespace(disaggregation_mode="null", enable_metrics=enable_metrics),
                        on_request_manager_ready=lambda _manager: None,
                    )
                )
        assert raised.value.code == 0
        return [r for r in caplog.records if "HTTP sidecar" in r.getMessage()]

    (note,) = launch(False)
    assert note.levelno == logging.INFO
    assert "(its admin and profiling endpoints stay off)" in note.getMessage()
    assert (
        "under --enable-metrics the launcher serves the scheduler's metrics on the sidecar's "
        "port; the frontend's request metrics are the servicer's own, on "
        "--metrics-port / SMG_SGLANG_SERVICER_METRICS_PORT"
    ) in note.getMessage()
    assert "(--servicer-impl python / SMG_SGLANG_SERVICER_IMPL=python) keeps the sidecar" in (
        note.getMessage()
    )
    (warning,) = launch(True)
    assert warning.levelno == logging.WARNING
    assert warning.getMessage() == note.getMessage()


def test_the_handshake_vocabulary_is_the_loaded_model_configs_not_a_constant(server_mod):
    """The gateway bounds a pretokenized prompt's ids by the ``vocab_size`` label
    this model info becomes. The scheduler's ready message carries no vocabulary
    (status, running figures, start-up time), so the figure is the loaded model
    config's, whatever the model serves; a constant of one model family would let
    an id past a smaller table reach the engine as an out-of-range index."""
    server_args = SimpleNamespace(model_path="org/model", context_length=None)
    ready = {
        "status": "ready",
        "max_total_num_tokens": 4096,
        "max_req_input_len": 2048,
        "startup_time": 1.0,
    }
    facts = SimpleNamespace(
        vocab_size=32000, model_type="llama", architectures=["X"], id2label=None, num_labels=0
    )

    info = server_mod.handshake_model_info(server_args, ready, facts)

    assert info["vocab_size"] == 32000
    assert info["max_context_length"] == 4096
    assert info["max_req_input_len"] == 2048
    # A ready message that does carry a vocabulary is the engine's own figure.
    told = server_mod.handshake_model_info(server_args, {**ready, "vocab_size": 151936}, facts)
    assert told["vocab_size"] == 151936
