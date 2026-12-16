"""The Python servicer's encode dispatch on a language-only SGLang worker:
media requests go through the shared bridge (``rust_encode``) to SGLang's
receiver, faked as in ``test_sglang_rust_encode``, and on to a real request
manager whose scheduler socket records what it is sent."""

from __future__ import annotations

import asyncio
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
import pytest
from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.sglang import GRAMMAR_REJECTED_ERR_TYPE
from smg_grpc_servicer.sglang.rust_encode import EncodeDispatchBridge
from test_sglang_request_manager_exits import _settle
from test_sglang_request_manager_exits import manager as _manager_fixture
from test_sglang_rust_encode import FakeBootstrapServer, FakeReceiver, Modality
from test_sglang_rust_encode import sglang as _sglang_fixture
from test_sglang_server_info import servicer_mod as _servicer_fixture
from test_sglang_server_startup import server_mod as _server_fixture

manager = _manager_fixture
sglang = _sglang_fixture
servicer_mod = _servicer_fixture
server_mod = _server_fixture

IMAGE = "https://example.com/cat.png"
VIDEO = "https://example.com/cat.mp4"


@pytest.fixture
def scheduler_notices(sglang, monkeypatch):
    io_struct = sys.modules["sglang.srt.managers.io_struct"]
    for name in ("AbortReq", "EncoderDispatchErrorReq"):
        monkeypatch.setattr(io_struct, name, SimpleNamespace, raising=False)


def _bridge(sglang, encoder_urls, fail_with=None, transport_mode="http") -> EncodeDispatchBridge:
    args = SimpleNamespace(
        language_only=True,
        encoder_transfer_backend="zmq_to_scheduler",
        encoder_urls=list(encoder_urls),
        host="127.0.0.1",
        encoder_bootstrap_port=8997,
    )
    bridge = EncodeDispatchBridge(args)
    bridge.transport_mode = transport_mode
    sglang["receiver"] = FakeReceiver(bridge.encoder_urls, fail_with=fail_with)
    bridge.start()
    return bridge


class Context:
    aborted = None

    async def abort(self, code, details, trailing_metadata=None):
        self.aborted = (code, details)
        raise grpc.aio.AbortError()


def _scheduler_socket(manager, refuse_notices=False):
    """The scheduler socket as the asyncio ZeroMQ socket answers a send: with
    a future, here failed for an encode failure notice when ``refuse_notices``."""

    def send_pyobj(obj):
        manager.sent.append(obj)
        sent = asyncio.get_running_loop().create_future()
        if refuse_notices and hasattr(obj, "error_msg"):
            sent.set_exception(OSError("the scheduler socket is closed"))
        else:
            sent.set_result(None)
        return sent

    manager.send_to_scheduler = SimpleNamespace(send_pyobj=send_pyobj)


def _servicer(servicer_mod, monkeypatch, bridge, manager, n=1, stream=True):
    _scheduler_socket(manager)
    servicer = servicer_mod.SGLangSchedulerServicer.__new__(servicer_mod.SGLangSchedulerServicer)
    servicer.encode_dispatch = bridge
    servicer.request_manager = manager
    monkeypatch.setattr(
        servicer,
        "_convert_generate_request",
        lambda _request: SimpleNamespace(
            stream=stream,
            sampling_params=SimpleNamespace(n=n, max_new_tokens=8),
            need_wait_for_mm_inputs=None,
            num_items_assigned=None,
            encoder_urls=None,
        ),
    )
    return servicer


def _request(servicer_mod, request_id, **mm):
    pb = servicer_mod.sglang_scheduler_pb2
    return pb.GenerateRequest(
        request_id=request_id, mm_inputs=pb.MultimodalInputs(**(mm or {"image_urls": [IMAGE]}))
    )


async def _start(servicer, request):
    """Run ``Generate`` until the request waits on the scheduler."""
    context = Context()

    async def run():
        try:
            async for _ in servicer.Generate(request, context):
                pass
        except grpc.aio.AbortError:
            pass

    task = asyncio.create_task(run())
    await _settle()
    return task, context


def _generations(manager):
    return [sent for sent in manager.sent if hasattr(sent, "stream")]


def test_an_image_request_carries_the_receivers_dispatch_to_the_scheduler(
    manager, monkeypatch, servicer_mod, sglang
):
    bridge = _bridge(sglang, ["http://e0:9000"])
    # An encoder that registers after the start, as the bootstrap server adds it.
    FakeBootstrapServer.instances[-1].urls.append("http://e1:9000")
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)

    async def scenario():
        task, _ = await _start(servicer, _request(servicer_mod, "r1"))
        task.cancel()

    asyncio.run(scenario())

    assert [(call.rid, call.image_data) for call in sglang["receiver"].calls] == [("r1", [IMAGE])]
    (sent,) = _generations(manager)
    assert sent.rid == "r1" and sent.need_wait_for_mm_inputs is True
    assert sent.num_items_assigned == {Modality.IMAGE: [1, 0]}
    assert sent.encoder_urls == ["http://e0:9000", "http://e1:9000"]


def test_each_request_of_parallel_sampling_is_dispatched_under_its_own_id(
    manager, monkeypatch, servicer_mod, sglang
):
    servicer = _servicer(
        servicer_mod, monkeypatch, _bridge(sglang, ["http://e0:9000"]), manager, n=2
    )

    async def scenario():
        task, _ = await _start(servicer, _request(servicer_mod, "r"))
        manager.rid_to_state["r-prefix"].out_queue.put_nowait({"finished": True})
        await _settle()
        task.cancel()

    asyncio.run(scenario())

    rids = ["r-prefix", "r-0", "r-1"]
    assert [call.rid for call in sglang["receiver"].calls] == rids
    assert [(sent.rid, sent.need_wait_for_mm_inputs) for sent in _generations(manager)] == [
        (rid, True) for rid in rids
    ]


def test_a_prefix_the_engine_aborts_ends_parallel_sampling_before_any_choice(
    manager, monkeypatch, servicer_mod, sglang
):
    servicer = _servicer(
        servicer_mod, monkeypatch, _bridge(sglang, ["http://e0:9000"]), manager, n=2
    )
    reason = {"type": "abort", "message": "encoder e0 refused the image", "status_code": 503}

    async def scenario():
        task, context = await _start(servicer, _request(servicer_mod, "r"))
        await manager._handle_abort_req(SimpleNamespace(rid="r-prefix", finished_reason=reason))
        await task
        return context

    context = asyncio.run(scenario())

    assert context.aborted == (grpc.StatusCode.UNAVAILABLE, "encoder e0 refused the image")
    assert [sent.rid for sent in _generations(manager)] == ["r-prefix"]


@pytest.mark.parametrize(
    ("finish_reason", "code"),
    [
        (
            {"type": "abort", "message": "encoder e0 refused the image", "status_code": 503},
            grpc.StatusCode.UNAVAILABLE,
        ),
        # The grammar's abort carries no status of its own.
        (
            {"type": "abort", "message": "no token fits", "err_type": GRAMMAR_REJECTED_ERR_TYPE},
            grpc.StatusCode.FAILED_PRECONDITION,
        ),
    ],
)
def test_a_failed_choice_ends_non_streaming_parallel_sampling_with_its_error(
    manager, monkeypatch, servicer_mod, sglang, finish_reason, code
):
    """The choices after a failed one are not sent, so no later dispatch
    replaces its error."""
    servicer = _servicer(
        servicer_mod, monkeypatch, _bridge(sglang, ["http://e0:9000"]), manager, n=2, stream=False
    )

    async def scenario():
        task, context = await _start(servicer, _request(servicer_mod, "r"))
        manager.rid_to_state["r-prefix"].out_queue.put_nowait({"finished": True})
        await _settle()
        manager.rid_to_state["r-0"].out_queue.put_nowait(
            {"finished": True, "meta_info": {"finish_reason": finish_reason}}
        )
        await _settle()
        task.cancel()
        return context

    context = asyncio.run(scenario())

    assert context.aborted is not None and context.aborted[0] == code
    assert [sent.rid for sent in _generations(manager)] == ["r-prefix", "r-0"]


def test_the_receiver_is_released_once_the_request_is_on_the_scheduler_socket(
    manager, monkeypatch, servicer_mod, sglang
):
    """As SGLang's own frontend releases it: right after the request is handed
    to the socket, which sends a later failure notice behind it."""
    bridge = _bridge(sglang, ["http://e0:9000"])
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)
    receiver, releases, held_at_send = sglang["receiver"], [], []
    send_encode_request = receiver.send_encode_request

    def recorded(obj, **kwargs):
        releases.append(send_encode_request(obj, **kwargs))
        return releases[-1]

    def send_pyobj(obj):
        held_at_send.append(not releases[0].is_set())
        sent = asyncio.get_running_loop().create_future()
        sent.set_result(None)
        return sent

    receiver.send_encode_request = recorded
    manager.send_to_scheduler = SimpleNamespace(send_pyobj=send_pyobj)

    async def scenario():
        task, _ = await _start(servicer, _request(servicer_mod, "r7"))
        released = releases[0].is_set()
        task.cancel()
        return released

    assert asyncio.run(scenario())
    assert held_at_send[0]


@pytest.mark.parametrize("encoders", [None, []], ids=["no dispatch", "no encoder registered"])
def test_media_that_no_encoder_can_take_is_refused(
    manager, monkeypatch, servicer_mod, sglang, caplog, encoders
):
    bridge = None if encoders is None else _bridge(sglang, encoders)
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)

    async def scenario():
        task, context = await _start(servicer, _request(servicer_mod, "r0"))
        await asyncio.wait_for(task, timeout=1.0)
        return context

    with caplog.at_level(logging.WARNING, logger=servicer_mod.logger.name):
        context = asyncio.run(scenario())

    assert context.aborted[0] == grpc.StatusCode.FAILED_PRECONDITION
    assert _generations(manager) == [] and manager.rid_to_state == {}
    assert any("r0" in record.getMessage() for record in caplog.records)


def test_a_failure_the_receiver_reports_reaches_the_scheduler_for_that_request(
    manager, monkeypatch, servicer_mod, sglang, scheduler_notices
):
    error = SimpleNamespace(error_msg="encoder e0 refused the image", error_code=503)
    bridge = _bridge(sglang, ["http://e0:9000"], fail_with=error)
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)

    async def scenario():
        task, _ = await _start(servicer, _request(servicer_mod, "r2"))
        sglang["receiver"].threads[-1].join(timeout=5)
        await _settle()
        task.cancel()

    asyncio.run(scenario())

    (request,) = _generations(manager)
    (notice,) = [sent for sent in manager.sent if hasattr(sent, "error_msg")]
    assert manager.sent.index(request) < manager.sent.index(notice)
    assert vars(notice) == {
        "rid": "r2",
        "error_msg": "encoder e0 refused the image",
        "error_code": 503,
    }


def test_a_failure_the_scheduler_cannot_be_told_ends_the_request_with_the_receivers_error(
    manager, monkeypatch, servicer_mod, sglang, scheduler_notices
):
    error = SimpleNamespace(error_msg="encoder e0 refused the image", error_code=503)
    bridge = _bridge(sglang, ["http://e0:9000"], fail_with=error)
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)
    _scheduler_socket(manager, refuse_notices=True)

    async def scenario():
        task, context = await _start(servicer, _request(servicer_mod, "r6"))
        sglang["receiver"].threads[-1].join(timeout=5)
        await asyncio.wait_for(task, timeout=5)
        return context

    context = asyncio.run(scenario())

    assert context.aborted == (grpc.StatusCode.UNAVAILABLE, "encoder e0 refused the image")
    assert manager.rid_to_state == {}


def test_a_notice_not_sent_in_time_ends_the_request_and_stays_queued(
    manager, monkeypatch, servicer_mod, sglang, scheduler_notices
):
    error = SimpleNamespace(error_msg="encoder e0 refused the image", error_code=503)
    bridge = _bridge(sglang, ["http://e0:9000"], fail_with=error)
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)
    monkeypatch.setattr(servicer_mod, "ENCODE_FAILURE_SEND_TIMEOUT", 0.05, raising=False)
    stalled = []

    def send_pyobj(obj):
        manager.sent.append(obj)
        future = asyncio.get_running_loop().create_future()
        if hasattr(obj, "error_msg"):
            stalled.append(future)
        else:
            future.set_result(None)
        return future

    manager.send_to_scheduler = SimpleNamespace(send_pyobj=send_pyobj)

    async def scenario():
        task, context = await _start(servicer, _request(servicer_mod, "r8"))
        sglang["receiver"].threads[-1].join(timeout=5)
        await asyncio.wait_for(task, timeout=1.0)
        assert stalled and not stalled[0].done()
        return context

    context = asyncio.run(scenario())

    assert context.aborted == (grpc.StatusCode.UNAVAILABLE, "encoder e0 refused the image")
    assert manager.rid_to_state == {}


def test_cancelling_a_request_ends_it_at_once_and_leaves_its_failure_notice_queued(
    manager, monkeypatch, servicer_mod, sglang, scheduler_notices
):
    error = SimpleNamespace(error_msg="encoder e0 refused the image", error_code=503)
    bridge = _bridge(sglang, ["http://e0:9000"], fail_with=error)
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)
    monkeypatch.setattr(servicer_mod, "ENCODE_FAILURE_SEND_TIMEOUT", 60.0, raising=False)
    stalled = []

    def send_pyobj(obj):
        manager.sent.append(obj)
        future = asyncio.get_running_loop().create_future()
        if hasattr(obj, "error_msg"):
            stalled.append(future)
        else:
            future.set_result(None)
        return future

    manager.send_to_scheduler = SimpleNamespace(send_pyobj=send_pyobj)

    async def scenario():
        task, _ = await _start(servicer, _request(servicer_mod, "r9"))
        sglang["receiver"].threads[-1].join(timeout=5)
        await _settle()
        assert stalled and not stalled[0].done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert not stalled[0].done()

    asyncio.run(scenario())

    assert manager.rid_to_state == {}


@pytest.mark.parametrize(
    ("request_id", "refused"),
    [
        ("HEALTH_CHECK", True),
        ("HEALTH_CHECK-client", True),
        ("HEALTH_CHECK_1", True),
        ("health_check-1", False),
        ("r-HEALTH_CHECK", False),
    ],
)
def test_only_a_request_id_with_the_health_probes_prefix_is_refused(
    manager, monkeypatch, servicer_mod, sglang, request_id, refused
):
    servicer = _servicer(servicer_mod, monkeypatch, None, manager)
    pb = servicer_mod.sglang_scheduler_pb2

    async def scenario():
        task, generate = await _start(servicer, pb.GenerateRequest(request_id=request_id))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        embed = Context()
        with pytest.raises(grpc.aio.AbortError):
            await servicer.Embed(pb.EmbedRequest(request_id=request_id), embed)
        return generate, embed

    generate, embed = asyncio.run(scenario())

    assert (generate.aborted is not None) == refused
    assert (_generations(manager) == []) == refused
    assert ("reserves" in embed.aborted[1]) == refused
    if refused:
        assert generate.aborted == (grpc.StatusCode.INVALID_ARGUMENT, embed.aborted[1])


def test_a_request_its_scheduler_send_fails_ends_with_that_error(
    manager, monkeypatch, servicer_mod, sglang
):
    servicer = _servicer(servicer_mod, monkeypatch, None, manager)

    def send_pyobj(obj):
        manager.sent.append(obj)
        future = asyncio.get_running_loop().create_future()
        future.set_exception(OSError("the scheduler socket is closed"))
        return future

    manager.send_to_scheduler = SimpleNamespace(send_pyobj=send_pyobj)
    request = servicer_mod.sglang_scheduler_pb2.GenerateRequest(request_id="r10")

    async def scenario():
        task, context = await _start(servicer, request)
        await asyncio.wait_for(task, timeout=1.0)
        return context

    context = asyncio.run(scenario())

    assert context.aborted == (grpc.StatusCode.INTERNAL, "the scheduler socket is closed")
    assert manager.rid_to_state == {}


@pytest.mark.parametrize("ended", ["finished", "replaced"])
def test_a_failure_reported_after_the_request_ended_is_dropped(
    manager, monkeypatch, servicer_mod, sglang, scheduler_notices, ended
):
    servicer = _servicer(servicer_mod, monkeypatch, _bridge(sglang, []), manager)
    state = SimpleNamespace(finished=ended == "finished")
    # A finished request keeps its id until its consumer removes it; a
    # replaced one's id is a later request's.
    manager.rid_to_state["r3"] = state if ended == "finished" else SimpleNamespace(finished=False)

    asyncio.run(servicer._forward_encode_failure("r3", state, "late", 502))

    assert manager.sent == []


def test_video_on_the_grpc_transport_is_refused_before_any_dispatch(
    manager, monkeypatch, servicer_mod, sglang
):
    bridge = _bridge(sglang, ["http://e0:9000"], transport_mode="grpc")
    servicer = _servicer(servicer_mod, monkeypatch, bridge, manager)

    async def scenario():
        task, context = await _start(servicer, _request(servicer_mod, "r4", video_urls=[VIDEO]))
        await task
        return context

    context = asyncio.run(scenario())

    assert context.aborted[0] == grpc.StatusCode.INVALID_ARGUMENT
    assert sglang["receiver"].calls == [] and manager.sent == []


def test_preprocessed_pixels_are_not_encoded_again(manager, monkeypatch, servicer_mod, sglang):
    servicer = _servicer(servicer_mod, monkeypatch, _bridge(sglang, ["http://e0:9000"]), manager)
    pb = servicer_mod.sglang_scheduler_pb2
    request = _request(
        servicer_mod, "r5", image_urls=[IMAGE], pixel_values=pb.TensorData(shape=[1])
    )

    assert servicer._encode_dispatch_for(request) is None
    assert sglang["receiver"].calls == []


def _no_receiver(*_args, **_kwargs):
    raise RuntimeError("no receiver")


def _a_receiver_without_its_send(*_args, **_kwargs):
    return SimpleNamespace()


@pytest.mark.parametrize("create_mm_receiver", [_no_receiver, _a_receiver_without_its_send])
def test_a_receiver_that_fails_to_start_frees_the_bootstrap_port(
    monkeypatch, sglang, create_mm_receiver
):
    module = sys.modules["sglang.srt.disaggregation.encoder.receiver"]
    monkeypatch.setattr(module, "create_mm_receiver", create_mm_receiver)
    bridge = EncodeDispatchBridge(SimpleNamespace(encoder_urls=[]))

    with pytest.raises((RuntimeError, AttributeError)):
        bridge.start()

    assert FakeBootstrapServer.instances[-1].closed and not bridge.started


def test_a_language_only_launch_whose_frontend_is_the_receiver_does_not_start(servicer_mod, sglang):
    args = SimpleNamespace(
        language_only=True,
        encoder_transfer_backend="zmq_to_tokenizer",
        skip_tokenizer_init=True,
        kv_events_config=None,
        lora_paths=None,
    )
    request_manager = SimpleNamespace(auto_create_handle_loop=lambda: None)

    with pytest.raises(ServicerConfigError, match="zmq_to_tokenizer"):
        servicer_mod.SGLangSchedulerServicer(request_manager, args, None, {}, {})

    assert not FakeBootstrapServer.instances


def test_serve_grpc_refuses_a_frontend_receiver_before_launching_schedulers(
    server_mod, monkeypatch, sglang
):
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")
    monkeypatch.setattr(server_mod, "default_kv_events_config", lambda _args, exclude=(): None)
    monkeypatch.setattr(server_mod, "prepare_model_metadata", lambda _args: None)
    launched = []
    monkeypatch.setattr(server_mod, "publish", lambda *_a, **_kw: launched.append("publish"))
    monkeypatch.setattr(
        server_mod,
        "_launch_scheduler_with_request_manager",
        AsyncMock(side_effect=lambda **_kw: launched.append("launch")),
    )
    args = SimpleNamespace(
        language_only=True,
        encoder_transfer_backend="zmq_to_tokenizer",
        disaggregation_mode="null",
    )

    with pytest.raises(SystemExit) as error:
        asyncio.run(server_mod.serve_grpc(args))

    assert error.value.code == 2
    assert launched == []


def test_a_failed_start_after_the_dispatch_exists_frees_the_bootstrap_port(server_mod, sglang):
    bridge = _bridge(sglang, [])
    request_manager = SimpleNamespace(shutdown=AsyncMock())

    asyncio.run(
        server_mod._cleanup_failed_startup(None, None, request_manager, [], encode_dispatch=bridge)
    )

    assert FakeBootstrapServer.instances[-1].closed


@pytest.mark.parametrize("manager_stop", [None, RuntimeError("the manager failed to stop")])
def test_the_servicer_stops_the_dispatch_when_it_stops(servicer_mod, sglang, manager_stop):
    servicer = servicer_mod.SGLangSchedulerServicer.__new__(servicer_mod.SGLangSchedulerServicer)
    servicer.encode_dispatch = _bridge(sglang, [])
    servicer.request_manager = SimpleNamespace(shutdown=AsyncMock(side_effect=manager_stop))
    servicer.health_servicer = None

    if manager_stop is None:
        asyncio.run(servicer.shutdown())
    else:
        with pytest.raises(RuntimeError, match="failed to stop"):
            asyncio.run(servicer.shutdown())

    assert FakeBootstrapServer.instances[-1].closed
