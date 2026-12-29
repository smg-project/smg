"""Tests for managed SGLang encoder ownership, zero-copy bridge, and launcher config."""

import asyncio
import ctypes
import gc
import json
import math
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http import HTTPStatus
from types import SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import epd_encoder, epd_launcher, epd_plugin


@pytest.mark.parametrize("images_per_request", [[1], [2, 1]])
def test_materialized_pixels_remain_owned_after_artifact_release(monkeypatch, images_per_request):
    """Single and fused inputs retain writable storage without mutating wire artifacts."""
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )
    from smg_grpc_proto.generated import sglang_scheduler_pb2 as sg

    request = sg.GenerateRequest()
    mm = request.mm_inputs
    mm.pixel_values.dtype = "float32"
    mm.pixel_values.shape.extend([4, 1])
    mm.pixel_values.data = struct.pack("4f", 1, 2, 3, 4)
    grid = mm.model_specific_tensors["image_grid_thw"]
    grid.dtype = "int64"
    grid.shape.extend([1, 3])
    grid.data = struct.pack("3q", 1, 2, 2)
    mm.mm_placeholders.add(length=1)

    requests, expected = [], []
    for count in images_per_request:
        artifact = sg.GenerateRequest(mm_inputs=mm)
        for index in range(count):
            batch = artifact.extra_mm_inputs.add() if index else artifact.mm_inputs
            batch.CopyFrom(mm)
            values = list(range(len(expected), len(expected) + 4))
            batch.pixel_values.data = struct.pack("4f", *values)
            expected.extend(values)
        requests.append(
            {epd_encoder.ARTIFACT_KEY: artifact.SerializeToString(), "mm_items": [None] * count}
        )
    first_wire = requests[0][epd_encoder.ARTIFACT_KEY]
    result, counts = epd_encoder.RustPreprocessorBridge(None, 4096)._materialize_batch(
        requests, SimpleNamespace(name="IMAGE")
    )
    del requests, request
    gc.collect()
    pixels = result.mm_inputs["pixel_values"]
    assert torch.equal(pixels.flatten(), torch.tensor(expected))
    pixels[0, 0] = 9
    unchanged = sg.GenerateRequest.FromString(first_wire)
    assert struct.unpack("4f", unchanged.mm_inputs.pixel_values.data) == (0, 1, 2, 3)
    assert counts == images_per_request
    assert result.token_counts == [1] * sum(images_per_request)
    assert result.grid_thw.tolist() == [[1, 2, 2]] * sum(images_per_request)


@pytest.mark.asyncio
async def test_run_uninterruptible_retains_owner_across_repeated_cancel():
    entered, release = threading.Event(), threading.Event()
    finished = []

    def work():
        entered.set()
        release.wait(2)
        finished.append(True)
        return "ok"

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = asyncio.create_task(epd_encoder.run_uninterruptible(pool, work))
        while not entered.is_set():
            await asyncio.sleep(0.005)
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished == [True]


class _FakeEncoder:
    transfer_backend = "mooncake"
    _embedding_dims = {}
    _element_size = 2

    def __init__(self, calls=None, fail_release=None, hang_abandon=False):
        self.calls = calls if calls is not None else []
        self.fail_release = fail_release or [False]
        self.hang_abandon = hang_abandon

    async def abandon_request(self, rid):
        self.calls.append(("abandon", rid))
        if self.hang_abandon:
            await asyncio.sleep(10)

    async def release_request(self, rid):
        self.calls.append(("release", rid))
        if self.fail_release[0]:
            raise RuntimeError("release failed")

    def clear_abandoned_request(self, rid):
        self.calls.append(("clear", rid))


def _ipc_sockets(tmp_path):
    zmq = pytest.importorskip("zmq")
    zmq_asyncio = pytest.importorskip("zmq.asyncio")
    cmd_ep = f"ipc://{tmp_path}/cmd.sock"
    evt_ep = f"ipc://{tmp_path}/evt.sock"
    ctx = zmq_asyncio.Context()
    push, pull = ctx.socket(zmq.PUSH), ctx.socket(zmq.PULL)
    push.setsockopt(zmq.LINGER, 0)
    pull.setsockopt(zmq.LINGER, 0)
    push.bind(cmd_ep)
    pull.bind(evt_ep)
    return ctx, push, pull, cmd_ep, evt_ep


@pytest.mark.asyncio
async def test_native_encoder_early_facade_and_release_barrier(monkeypatch):
    """Early facade waits for execute, enforces host fence, and release waits for active sends."""
    release_send, send_started = asyncio.Event(), asyncio.Event()
    calls, fail_release = [], [True]

    async def fake_send(encoder, req, *, release_without_count):
        send_started.set()
        await release_send.wait()
        return True

    server_mod = SimpleNamespace(
        meta_registry=SimpleNamespace(publish=lambda *a, **kw: asyncio.sleep(0))
    )
    runtime_mod = SimpleNamespace(send_staged_embedding=fake_send)
    encoder_pkg = SimpleNamespace(server=server_mod, runtime=runtime_mod)
    for name, mod in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.disaggregation", SimpleNamespace()),
        ("sglang.srt.disaggregation.encoder", encoder_pkg),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
        ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    backend = SimpleNamespace(
        encoder=_FakeEncoder(calls, fail_release), scheduler=SimpleNamespace()
    )
    owner = epd_encoder.NativeEncoder({"max_receivers": 4}, backend)

    # Early facade waits for entry registration.
    early = asyncio.create_task(
        owner.facade(
            "send",
            {
                "req_id": "r1",
                "receive_count": 1,
                "prefill_host": "10.0.0.1",
                "embedding_port": 5000,
            },
        )
    )
    try:
        await asyncio.sleep(0.02)
        assert not early.done()
        entry = epd_encoder.NativeEntry(time.monotonic() + 5.0, "r1", prefill_host="10.0.0.1")
        owner.entries["r1"] = entry
        owner._wake_waiters("r1", "registered")
        await asyncio.wait_for(send_started.wait(), timeout=2.0)

        # Wrong host is rejected.
        with pytest.raises(epd_encoder.Rejected, match="frozen P host"):
            await owner.facade(
                "send",
                {
                    "req_id": "r1",
                    "receive_count": 1,
                    "prefill_host": "10.0.0.2",
                    "embedding_port": 5000,
                },
            )

        finish_task = asyncio.create_task(owner._finish(entry, "cancelled"))
        await asyncio.sleep(0.02)
        assert not finish_task.done()
        assert ("release", "r1") not in calls

        release_send.set()
        await asyncio.wait_for(early, timeout=2.0)
        receipt = await asyncio.wait_for(finish_task, timeout=2.0)
        assert receipt["released"] is False
        assert "r1" in owner.entries
    finally:
        release_send.set()
        if not early.done():
            early.cancel()
            await asyncio.gather(early, return_exceptions=True)

    fail_release[0] = False
    entry2 = epd_encoder.NativeEntry(time.monotonic() + 5.0, "r2", prefill_host="10.0.0.1")
    owner.entries["r2"] = entry2
    assert await owner._finish(entry2, None) == {"released": True, "error": None}
    assert "r2" not in owner.entries


@pytest.mark.asyncio
async def test_serve_native_ipc_roundtrip_and_clean_shutdown(tmp_path):
    ctx, push, pull, cmd_ep, evt_ep = _ipc_sockets(tmp_path)
    backend = SimpleNamespace(encoder=_FakeEncoder(), scheduler=SimpleNamespace())
    cfg = {
        "native_commands": cmd_ep,
        "native_events": evt_ep,
        "max_control_bytes": 4096,
        "max_artifact_bytes": 4096,
        "max_receivers": 2,
    }
    task = asyncio.create_task(epd_encoder.serve_native(cfg, backend))
    try:
        assert await asyncio.wait_for(pull.recv_json(), timeout=2) == {
            "ready": True,
            "heartbeat": True,
        }
        await push.send_json({"sequence": 1, "operation": "cancel", "rid": "missing"})
        assert await asyncio.wait_for(pull.recv_json(), timeout=2) == {
            "sequence": 1,
            "result": None,
        }
        await push.send_json({"sequence": 2, "operation": "ping"})
        assert await asyncio.wait_for(pull.recv_json(), timeout=2) == {
            "sequence": 2,
            "result": {"pong": True},
        }
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        push.close()
        pull.close()
        ctx.term()


@pytest.mark.asyncio
async def test_serve_native_heartbeat_handshake_and_ping_pong(monkeypatch):
    """serve_native advertises heartbeat support on ready and answers ping with pong."""
    backend = SimpleNamespace(encoder=_FakeEncoder(), scheduler=SimpleNamespace())
    owner = epd_encoder.NativeEncoder({"max_receivers": 2}, backend)
    assert await owner.dispatch({"operation": "ping", "sequence": 1}, b"") == {"pong": True}

    published = []
    pong_sent = asyncio.Event()
    incoming = [json.dumps({"sequence": 7, "operation": "ping"}).encode("utf-8")]

    async def _recv_multipart():
        if incoming:
            return [incoming.pop(0)]
        await asyncio.wait_for(pong_sent.wait(), timeout=2)
        raise asyncio.CancelledError

    def _send_json(payload):
        async def _emit():
            published.append(payload)
            if payload.get("sequence") == 7:
                pong_sent.set()

        return asyncio.create_task(_emit())

    sock = SimpleNamespace(
        setsockopt=lambda *_a: None,
        connect=lambda *_a: None,
        close=lambda *_a: None,
        recv_multipart=_recv_multipart,
        send_json=_send_json,
    )
    zmq_asyncio = SimpleNamespace(
        Context=lambda: SimpleNamespace(socket=lambda *_: sock, term=lambda: None)
    )
    zmq_mod = SimpleNamespace(PULL=1, PUSH=2, LINGER=3, asyncio=zmq_asyncio)
    monkeypatch.setitem(sys.modules, "zmq", zmq_mod)
    monkeypatch.setitem(sys.modules, "zmq.asyncio", zmq_asyncio)

    cfg = {
        "native_commands": "ipc:///tmp/cmd.sock",
        "native_events": "ipc:///tmp/evt.sock",
        "max_control_bytes": 4096,
        "max_artifact_bytes": 4096,
        "max_receivers": 2,
    }
    with pytest.raises(asyncio.CancelledError):
        await epd_encoder.serve_native(cfg, backend)
    assert published == [
        {"ready": True, "heartbeat": True},
        {"sequence": 7, "result": {"pong": True}},
    ]


def test_launcher_complete_and_window_validation():
    args = SimpleNamespace(
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        tp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="10.0.0.1",
        port=30000,
        dtype="bfloat16",
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="model",
    )
    cfg = epd_launcher.complete(args, "encoder")
    assert cfg["control_listen"] == "10.0.0.1:30010"
    assert cfg["receive_endpoint"] == "http://10.0.0.1:30000"
    args.host = "::1"
    args.dtype = "half"
    v6_cfg = epd_launcher.complete(args, "encoder")
    assert v6_cfg["control_listen"] == "[::1]:30010"
    assert v6_cfg["receive_endpoint"] == "http://[::1]:30000"
    assert v6_cfg["embedding_dtype"] == "float16"

    args.dtype = "float"
    assert epd_launcher.complete(args, "encoder")["embedding_dtype"] == "float32"

    # P/D support native DP (e.g. Decode DP8); only encoder restricts dp_size/attn_dp_size to 1.
    args.dp_size = 8
    args.attn_dp_size = 8
    assert epd_launcher.complete(args, "decode")["role"] == "decode"
    assert epd_launcher.complete(args, "prefill")["role"] == "prefill"
    with pytest.raises(ValueError, match="dp_size"):
        epd_launcher.complete(args, "encoder")
    args.dp_size = 1
    with pytest.raises(ValueError, match="attn_dp_size"):
        epd_launcher.complete(args, "encoder")
    args.attn_dp_size = 1

    args.revision = None
    with pytest.raises(ValueError, match="--revision"):
        epd_launcher.complete(args, "prefill")
    args.revision = "rev1"

    args.port = 65530
    with pytest.raises(ValueError, match="--port"):
        epd_launcher.complete(args, "encoder")
    args.port = 30000


@pytest.mark.parametrize(
    "queue",
    ["process_disagg_prefill_transfer_queue", "process_disagg_prefill_inflight_queue", None],
)
def test_plugin_register_hooks_by_role(monkeypatch, queue):
    """Attach the release hook to the completion queue exposed by this scheduler."""

    class _MultimodalInputs:
        def release_features(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(Scheduler=SimpleNamespace(**({queue: lambda: []} if queue else {}))),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.req_types",
        SimpleNamespace(MultimodalInputs=_MultimodalInputs),
    )
    registered = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=SimpleNamespace(register=lambda *a: registered.append(a)),
            HookType=SimpleNamespace(AROUND="around", AFTER="after"),
        ),
    )
    monkeypatch.setattr(epd_plugin, "_registered_role", None)
    monkeypatch.setenv(epd_plugin.ROLE_ENV, "prefill")
    if queue is None:
        with pytest.raises(ValueError, match="missing Scheduler prefill completion queue"):
            epd_plugin.register()
        assert not registered
        return
    epd_plugin.register()
    targets = {t for t, _, _ in registered}
    assert [
        (target, kind)
        for target, hook, kind in registered
        if hook is epd_plugin.release_inflight_owners
    ] == [(f"sglang.srt.managers.scheduler.Scheduler.{queue}", "after")]
    assert [
        (target, kind)
        for target, hook, kind in registered
        if hook is epd_plugin.release_mm_features_owner
    ] == [("sglang.srt.managers.req_types.MultimodalInputs.release_features", "after")]
    assert any(t.endswith("._add_request_to_queue") for t in targets)
    assert any(t.endswith("._get_multimodal_inputs") for t in targets)


@pytest.mark.parametrize(
    ("layout", "expected_target"),
    [
        ("req_types_only", "sglang.srt.managers.req_types.MultimodalInputs.release_features"),
        ("reexport", "sglang.srt.managers.req_types.MultimodalInputs.release_features"),
        (
            "legacy_schedule_batch",
            "sglang.srt.managers.schedule_batch.MultimodalInputs.release_features",
        ),
        (
            "partial_req_types",
            "sglang.srt.managers.schedule_batch.MultimodalInputs.release_features",
        ),
        (
            "class_without_release_features",
            "sglang.srt.managers.schedule_batch.MultimodalInputs.release_features",
        ),
        ("missing", None),
        ("non_class", None),
    ],
)
def test_plugin_resolves_mm_inputs_release_features_across_sglang_layouts(
    monkeypatch, layout, expected_target
):
    """Resolve MultimodalInputs.release_features across req_types and legacy schedule_batch."""

    class _MultimodalInputs:
        def release_features(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(
            Scheduler=SimpleNamespace(process_disagg_prefill_transfer_queue=lambda: [])
        ),
    )
    if layout == "req_types_only":
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.req_types",
            SimpleNamespace(MultimodalInputs=_MultimodalInputs),
        )
        monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", SimpleNamespace())
    elif layout == "reexport":
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.req_types",
            SimpleNamespace(MultimodalInputs=_MultimodalInputs),
        )
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.schedule_batch",
            SimpleNamespace(MultimodalInputs=_MultimodalInputs),
        )
    elif layout == "legacy_schedule_batch":
        monkeypatch.setitem(sys.modules, "sglang.srt.managers.req_types", None)
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.schedule_batch",
            SimpleNamespace(MultimodalInputs=_MultimodalInputs),
        )
    elif layout == "partial_req_types":
        monkeypatch.setitem(sys.modules, "sglang.srt.managers.req_types", SimpleNamespace())
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.schedule_batch",
            SimpleNamespace(MultimodalInputs=_MultimodalInputs),
        )
    elif layout == "class_without_release_features":
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.req_types",
            SimpleNamespace(MultimodalInputs=type("MultimodalInputs", (), {})),
        )
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.schedule_batch",
            SimpleNamespace(MultimodalInputs=_MultimodalInputs),
        )
    elif layout == "non_class":
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.managers.req_types",
            SimpleNamespace(MultimodalInputs=SimpleNamespace(release_features=lambda: None)),
        )
        monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", SimpleNamespace())
    else:
        monkeypatch.setitem(sys.modules, "sglang.srt.managers.req_types", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", SimpleNamespace())

    registered = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=SimpleNamespace(register=lambda *a: registered.append(a)),
            HookType=SimpleNamespace(AROUND="around", AFTER="after"),
        ),
    )
    monkeypatch.setattr(epd_plugin, "_registered_role", None)
    monkeypatch.setenv(epd_plugin.ROLE_ENV, "prefill")

    if expected_target is None:
        with pytest.raises(ValueError, match="missing MultimodalInputs.release_features"):
            epd_plugin.register()
        assert not registered
        assert epd_plugin._registered_role is None
        return

    epd_plugin.register()
    mm_hooks = [
        (target, kind)
        for target, hook, kind in registered
        if hook is epd_plugin.release_mm_features_owner
    ]
    assert mm_hooks == [(expected_target, "after")]


def test_plugin_mm_inputs_resolution_propagates_dependency_import_error(monkeypatch):
    """Do not swallow transitive missing-dependency errors when resolving MultimodalInputs."""
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(
            Scheduler=SimpleNamespace(process_disagg_prefill_transfer_queue=lambda: [])
        ),
    )
    registered = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=SimpleNamespace(register=lambda *a: registered.append(a)),
            HookType=SimpleNamespace(AROUND="around", AFTER="after"),
        ),
    )
    attempted = []
    failure = ModuleNotFoundError("dependency missing", name="missing_dependency")

    def fail_import(name):
        attempted.append(name)
        raise failure

    monkeypatch.setattr(epd_plugin.importlib, "import_module", fail_import)
    monkeypatch.setattr(epd_plugin, "_registered_role", None)
    monkeypatch.setenv(epd_plugin.ROLE_ENV, "prefill")

    with pytest.raises(ModuleNotFoundError) as raised:
        epd_plugin.register()
    assert raised.value is failure
    assert attempted == ["sglang.srt.managers.req_types"]
    assert not registered
    assert epd_plugin._registered_role is None


@pytest.mark.asyncio
async def test_native_encoder_forget_and_unknown_cancel_wake_waiters():
    backend = SimpleNamespace(
        encoder=SimpleNamespace(transfer_backend="mooncake"),
        scheduler=SimpleNamespace(),
    )
    owner = epd_encoder.NativeEncoder({"max_receivers": 4}, backend)

    waiter_forget = asyncio.create_task(owner._wait_entry("r-forget", timeout=120.0))
    await asyncio.sleep(0.01)
    owner.forget("r-forget")
    with pytest.raises(epd_encoder.Rejected, match="aborted before execution"):
        await asyncio.wait_for(waiter_forget, timeout=0.5)

    with pytest.raises(epd_encoder.Rejected, match="aborted before execution"):
        await asyncio.wait_for(owner._wait_entry("r-forget", timeout=120.0), timeout=0.5)

    waiter_cancel = asyncio.create_task(owner._wait_entry("r-cancel", timeout=120.0))
    await asyncio.sleep(0.01)
    await owner.cancel("r-cancel")
    with pytest.raises(epd_encoder.Rejected, match="aborted before execution"):
        await asyncio.wait_for(waiter_cancel, timeout=0.5)

    waiter_race = asyncio.create_task(owner._wait_entry("r-race", timeout=120.0))
    await asyncio.sleep(0.01)
    owner.forget("r-race")
    owner.abandoned.pop("r-race", None)
    owner.entries["r-race"] = epd_encoder.NativeEntry(
        time.monotonic() + 5.0, "r-race", prefill_host="10.0.0.1"
    )
    with pytest.raises(epd_encoder.Rejected, match="aborted before execution"):
        await asyncio.wait_for(waiter_race, timeout=0.5)
    owner.entries.pop("r-race", None)

    assert "r-forget" in owner.abandoned

    # Re-executing a previously forgotten rid must clear the abandoned tombstone.
    monkeypatch = pytest.MonkeyPatch()
    try:
        server_mod = SimpleNamespace(
            meta_registry=SimpleNamespace(publish=lambda *a, **kw: asyncio.sleep(0))
        )
        runtime_mod = SimpleNamespace(execute_encode_pipeline=lambda *a, **kw: asyncio.sleep(0))
        for name, mod in [
            ("sglang", SimpleNamespace()),
            ("sglang.srt", SimpleNamespace()),
            ("sglang.srt.disaggregation", SimpleNamespace()),
            ("sglang.srt.disaggregation.encoder", SimpleNamespace()),
            ("sglang.srt.disaggregation.encoder.server", server_mod),
            ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
            ("sglang.srt.managers", SimpleNamespace()),
            (
                "sglang.srt.managers.req_types",
                SimpleNamespace(Modality=SimpleNamespace(IMAGE="img")),
            ),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)
        owner.backend.encoder = _FakeEncoder()
        receipt = await owner.execute(
            {
                "rid": "r-forget",
                "prefill_host": "10.0.0.1",
                "remaining_ms": 5000,
                "embedding_tokens": 0,
            },
            b"",
        )
        assert receipt["released"] is True
        assert "r-forget" not in owner.abandoned
    finally:
        monkeypatch.undo()


@pytest.mark.asyncio
async def test_http_facade_body_limit_independent_of_max_control_bytes(monkeypatch):
    backend = SimpleNamespace(
        encoder=SimpleNamespace(transfer_backend="mooncake"),
        scheduler=SimpleNamespace(),
    )
    owner = epd_encoder.NativeEncoder({"max_receivers": 4}, backend)
    captured = {}

    class StubRouter:
        def add_post(self, path, handler):
            captured["path"] = path
            captured["handler"] = handler

    class StubApp:
        def __init__(self, *, client_max_size):
            captured["client_max_size"] = client_max_size
            self.router = StubRouter()

    class StubRunner:
        def __init__(self, app, *, access_log=None):
            captured["app"] = app

        async def setup(self):
            pass

        async def cleanup(self):
            pass

    class StubSite:
        def __init__(self, runner, host, port):
            captured["bind"] = (host, port)

        async def start(self):
            pass

    class StubResp:
        def __init__(self, payload, *, status=200):
            self.payload = payload
            self.status = status

    stub_web = SimpleNamespace(
        Application=StubApp,
        AppRunner=StubRunner,
        TCPSite=StubSite,
        json_response=lambda payload, status=200: StubResp(payload, status=status),
    )
    monkeypatch.setitem(sys.modules, "aiohttp", SimpleNamespace(web=stub_web))
    await epd_encoder._start_http_facade(
        owner,
        {
            "http_listen": "127.0.0.1:0",
            "max_control_bytes": 64 * 1024**2,
            "max_http_connections": 16,
        },
    )
    expected_cap = epd_encoder.MAX_RECEIVER_HTTP_BODY_BYTES
    assert captured["client_max_size"] == expected_cap + 1024

    class OversizedRequest:
        match_info = {"route": "send"}

        async def read(self):
            return b'{"pad":"' + b"a" * expected_cap + b'"}'

    resp = await captured["handler"](OversizedRequest())
    assert resp.status == 413

    assert epd_encoder._HTTP_STATUS
    for code in epd_encoder._HTTP_STATUS.values():
        assert isinstance(code, HTTPStatus)
        assert int(code) != 499
        assert HTTPStatus(int(code)) == code

    for mod in list(sys.modules):
        if mod == "sglang" or mod.startswith("sglang."):
            monkeypatch.setitem(sys.modules, mod, None)
    monkeypatch.setitem(sys.modules, "sglang", None)
    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.encoder.server", None)
    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.encoder.runtime", None)
    owner.forget("cancelled-rid")

    class CancelledRequest:
        match_info = {"route": "metadata"}

        async def read(self):
            return json.dumps({"req_id": "cancelled-rid", "part_idx": 0}).encode()

    cancelled_resp = await captured["handler"](CancelledRequest())
    assert cancelled_resp.status == 404


@pytest.mark.asyncio
async def test_serve_native_bounded_shutdown_on_hung_task(tmp_path, monkeypatch):
    ctx, push, pull, cmd_ep, evt_ep = _ipc_sockets(tmp_path)
    started, calls = asyncio.Event(), []

    async def hung_execute_encode_pipeline(encoder, submitter, native):
        started.set()
        await asyncio.sleep(10)

    server_mod = SimpleNamespace(
        meta_registry=SimpleNamespace(publish=lambda *a, **kw: asyncio.sleep(0))
    )
    runtime_mod = SimpleNamespace(execute_encode_pipeline=hung_execute_encode_pipeline)
    for name, mod in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.disaggregation", SimpleNamespace()),
        ("sglang.srt.disaggregation.encoder", SimpleNamespace()),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
        ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
        ("sglang.srt.managers", SimpleNamespace()),
        (
            "sglang.srt.managers.req_types",
            SimpleNamespace(Modality=SimpleNamespace(IMAGE="img")),
        ),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    encoder = _FakeEncoder(calls, hang_abandon=True)
    encoder._embedding_dims = {"img": 16}
    backend = SimpleNamespace(encoder=encoder, scheduler=SimpleNamespace())
    cfg = {
        "native_commands": cmd_ep,
        "native_events": evt_ep,
        "max_control_bytes": 4096,
        "max_artifact_bytes": 4096,
        "max_receivers": 2,
        "shutdown_timeout_seconds": 0.15,
    }
    task = asyncio.create_task(epd_encoder.serve_native(cfg, backend))
    try:
        assert await asyncio.wait_for(pull.recv_json(), timeout=2) == {
            "ready": True,
            "heartbeat": True,
        }
        await push.send_json(
            {
                "sequence": 1,
                "operation": "execute",
                "rid": "hung",
                "prefill_host": "10.0.0.1",
                "remaining_ms": 5000,
                "embedding_tokens": 4,
                "image_count": 1,
            }
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        start = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)
        assert ("abandon", "hung") in calls
        assert time.monotonic() - start < 1.0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        push.close()
        pull.close()
        ctx.term()


def test_launcher_pd_item_limits_and_high_token_windows(monkeypatch):
    args = SimpleNamespace(
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        tp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="10.0.0.1",
        port=30000,
        dtype="bfloat16",
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="model",
        limit_mm_data_per_request='{"image": 64, "video": 2}',
    )
    from smg_grpc_servicer.sglang import mm_defaults

    for name in (env for spec in mm_defaults._FETCH_OPTION_SPECS for env in spec[1:3]):
        monkeypatch.delenv(name, raising=False)
    cfg = epd_launcher.complete(args, "encoder")
    assert cfg["max_active"] == 256
    assert cfg["max_http_connections"] == 256 * (8 + 1) + 16
    assert cfg["max_images"] == 1024
    assert cfg["max_control_bytes"] == 256 * 1024**2
    assert cfg["mm_item_limits"] == "image=64,video=2"
    assert cfg["partial_cache_hit"] is True
    assert cfg["processor_options"]["engine_item_limits"] == {"image": 64, "video": 2}
    assert cfg["processor_options"]["fetch_timeout_ms"] == 10_000
    assert cfg["processor_options"]["video_fetch_timeout_ms"] == 30_000
    assert cfg["processor_options"]["fetch_max_retries"] == 0
    assert cfg["processor_options"]["fetch_initial_backoff_ms"] == 50
    assert cfg["processor_options"]["fetch_max_backoff_ms"] == 5_000
    assert cfg["shutdown_timeout_seconds"] == 30.0

    # Native --max-running-requests controls max_active; invalid/non-positive values are rejected.
    args.max_running_requests = 128
    custom_active_cfg = epd_launcher.complete(args, "encoder")
    assert custom_active_cfg["max_active"] == 128
    assert custom_active_cfg["max_http_connections"] == 128 * (8 + 1) + 16
    for invalid_max_running in (0, -4, True, 1.5, "not-an-int"):
        args.max_running_requests = invalid_max_running
        with pytest.raises(ValueError, match="--max-running-requests"):
            epd_launcher.complete(args, "encoder")
    args.max_running_requests = None

    # SMG_SGLANG_SERVICER_DRAIN_SECS controls shutdown_timeout_seconds via rust_lifecycle.env_float.
    monkeypatch.setenv("SMG_SGLANG_SERVICER_DRAIN_SECS", "45.5")
    assert epd_launcher.complete(args, "encoder")["shutdown_timeout_seconds"] == 45.5
    for invalid_drain in ("0", "-1", "nan", "inf", "abc"):
        monkeypatch.setenv("SMG_SGLANG_SERVICER_DRAIN_SECS", invalid_drain)
        with pytest.raises(ValueError, match="SMG_SGLANG_SERVICER_DRAIN_SECS"):
            epd_launcher.complete(args, "encoder")
    monkeypatch.delenv("SMG_SGLANG_SERVICER_DRAIN_SECS")

    assert epd_launcher.max_execution_capacity(None) == epd_launcher.DEFAULT_MAX_EXECUTION_CAPACITY
    assert epd_launcher.max_execution_capacity(0) == epd_launcher.DEFAULT_MAX_EXECUTION_CAPACITY
    assert epd_launcher.max_execution_capacity(-2) == epd_launcher.DEFAULT_MAX_EXECUTION_CAPACITY

    # Verify resolve_max_cpu default and SMG_SGLANG_MM_MAX_INFLIGHT reuse/validation.
    monkeypatch.delenv("SMG_SGLANG_MM_MAX_INFLIGHT", raising=False)
    monkeypatch.setattr(epd_launcher, "available_cpus", lambda: 16)
    assert epd_launcher.resolve_max_cpu(8, max_batch_size=8) == 8
    assert epd_launcher.resolve_max_cpu(20, max_batch_size=4) == 8
    monkeypatch.setattr(epd_launcher, "available_cpus", lambda: 2)
    assert epd_launcher.resolve_max_cpu(8, max_batch_size=8) == 2
    monkeypatch.setenv("SMG_SGLANG_MM_MAX_INFLIGHT", "12")
    assert epd_launcher.resolve_max_cpu(8, max_batch_size=8) == 12
    for invalid_inflight in ("", "0", "-3", "sixteen"):
        monkeypatch.setenv("SMG_SGLANG_MM_MAX_INFLIGHT", invalid_inflight)
        with pytest.raises(ValueError, match="SMG_SGLANG_MM_MAX_INFLIGHT must be positive"):
            epd_launcher.resolve_max_cpu(8, max_batch_size=8)
    monkeypatch.delenv("SMG_SGLANG_MM_MAX_INFLIGHT")


@pytest.mark.asyncio
async def test_native_encoder_video_and_multipart_metadata(monkeypatch):
    published_calls = []
    fake_modality = SimpleNamespace(IMAGE="img", VIDEO="vid")
    execute_started = asyncio.Event()
    allow_deliver = asyncio.Event()

    class FakeMetaRegistry:
        async def publish(self, *args, **kwargs):
            published_calls.append((args, kwargs))

        async def wait(self, rid):
            return {"embedding_size": 128}

    server_mod = SimpleNamespace(meta_registry=FakeMetaRegistry())

    async def fake_execute(encoder, submitter, native, send_sockets=None):
        published_calls.append(("execute", dict(native), send_sockets))
        execute_started.set()
        await allow_deliver.wait()
        owner.entries[native["req_id"]].delivered.set()

    runtime_mod = SimpleNamespace(
        execute_encode_pipeline=fake_execute,
        send_staged_embedding=lambda *a, **kw: asyncio.sleep(0, result=True),
    )
    for name, mod in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.disaggregation", SimpleNamespace()),
        (
            "sglang.srt.disaggregation.encoder",
            SimpleNamespace(server=server_mod, runtime=runtime_mod),
        ),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
        ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
        ("sglang.srt.managers", SimpleNamespace()),
        ("sglang.srt.managers.req_types", SimpleNamespace(Modality=fake_modality)),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    encoder = _FakeEncoder()
    encoder._embedding_dims = {"img": 16, "vid": 16}
    backend = SimpleNamespace(
        encoder=encoder, scheduler=SimpleNamespace(), send_sockets=["tp-sock-1"]
    )
    owner = epd_encoder.NativeEncoder({"max_receivers": 2}, backend)

    bridge = epd_encoder.RustPreprocessorBridge(None, 4096)
    assert bridge.supports_modality(SimpleNamespace(name="IMAGE"))
    assert bridge.supports_modality(SimpleNamespace(name="VIDEO"))
    assert not bridge.supports_modality(SimpleNamespace(name="AUDIO"))

    exec_task = asyncio.create_task(
        owner.execute(
            {
                "rid": "vid-rid",
                "prefill_host": "10.0.0.1",
                "remaining_ms": 5000,
                "embedding_tokens": 8,
                "item_count": 1,
                "modality": "video",
                "num_parts": 2,
                "part_idx": 1,
            },
            b"artifact",
        )
    )
    await asyncio.wait_for(execute_started.wait(), timeout=1.0)
    expected_native = {
        "req_id": "vid-rid",
        "num_parts": 2,
        "part_idx": 1,
        "modality": "video",
        "mm_items": [{epd_encoder.ARTIFACT_KEY: b"artifact"}],
    }
    assert ("execute", expected_native, ["tp-sock-1"]) in published_calls
    meta = await asyncio.wait_for(
        owner.facade("metadata", {"req_id": "vid-rid", "part_idx": 1}), timeout=1.0
    )
    assert meta == {"req_id": "vid-rid", "part_idx": 1, "embedding_size": 128}
    with pytest.raises(epd_encoder.Rejected, match="invalid part index"):
        await asyncio.wait_for(
            owner.facade("metadata", {"req_id": "vid-rid", "part_idx": 0}), timeout=1.0
        )
    allow_deliver.set()
    assert await asyncio.wait_for(exec_task, timeout=1.0) == {"released": True, "error": None}

    # Multi-encoder fan-out (num_parts > 2, e.g. 4 encoders) is accepted and validated.
    execute_started.clear()
    allow_deliver.clear()
    fanout_task = asyncio.create_task(
        owner.execute(
            {
                "rid": "fanout-rid_local_part_3",
                "prefill_host": "10.0.0.1",
                "remaining_ms": 5000,
                "embedding_tokens": 8,
                "item_count": 1,
                "modality": "image",
                "num_parts": 4,
                "part_idx": 3,
            },
            b"artifact",
        )
    )
    await asyncio.wait_for(execute_started.wait(), timeout=1.0)
    fanout_meta = await asyncio.wait_for(
        owner.facade("metadata", {"req_id": "fanout-rid_local_part_3", "part_idx": 3}),
        timeout=1.0,
    )
    assert fanout_meta == {
        "req_id": "fanout-rid_local_part_3",
        "part_idx": 3,
        "embedding_size": 128,
    }
    allow_deliver.set()
    assert await asyncio.wait_for(fanout_task, timeout=1.0) == {"released": True, "error": None}

    with pytest.raises(epd_encoder.Rejected, match="invalid native part count"):
        await owner.execute(
            {
                "rid": "bad-parts",
                "prefill_host": "10.0.0.1",
                "remaining_ms": 5000,
                "embedding_tokens": 8,
                "item_count": 1,
                "modality": "image",
                "num_parts": 1025,
                "part_idx": 0,
            },
            b"artifact",
        )


def test_materialized_video_and_timing_metadata(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )
    from smg_grpc_proto.generated import sglang_scheduler_pb2 as sg

    request = sg.GenerateRequest()
    mm = request.mm_inputs
    mm.pixel_values.dtype = "float32"
    mm.pixel_values.shape.extend([8, 1])
    mm.pixel_values.data = struct.pack("8f", *range(8))
    grid = mm.model_specific_tensors["video_grid_thw"]
    grid.dtype = "int64"
    grid.shape.extend([1, 3])
    grid.data = struct.pack("3q", 2, 2, 2)
    spg = mm.model_specific_tensors["video_second_per_grid"]
    spg.dtype = "float32"
    spg.shape.extend([1])
    spg.data = struct.pack("1f", 1.0)
    mm.mm_placeholders.add(length=1)
    mm.mm_placeholders.add(length=1)

    result, counts = epd_encoder.RustPreprocessorBridge(None, 4096)._materialize_batch(
        [{"mm_items": [{epd_encoder.ARTIFACT_KEY: request.SerializeToString()}]}],
        SimpleNamespace(name="VIDEO"),
    )
    assert counts == [1]
    assert result.token_counts == [2]
    assert torch.equal(result.mm_inputs["second_per_grid_ts"], torch.tensor([1.0]))
    assert torch.equal(result.mm_inputs["video_grid_thw"], torch.tensor([[2, 2, 2]]))


def test_encoder_main_initializes_tracing_and_sets_mooncake_send_timeout(monkeypatch):
    args = SimpleNamespace(
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        tp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="10.0.0.1",
        port=30000,
        dtype="bfloat16",
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="model",
        encoder_only=True,
        language_only=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "smg_grpc_servicer.sglang.mm_defaults",
        SimpleNamespace(configure_threads=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "smg_grpc_servicer.sglang.epd_plugin",
        SimpleNamespace(EVENTS_ENV="E", ROLE_ENV="R", load_role_hooks=lambda: None),
    )
    monkeypatch.setattr(epd_launcher, "ROLE_ENV", "SMG_TEST_ROLE")
    events = []
    monkeypatch.setitem(
        sys.modules,
        "smg.servicer",
        SimpleNamespace(init_servicer_tracing=lambda: events.append("tracing")),
    )

    async def fake_serve(_cfg, _args):
        events.append(("serve", os.environ.get("SGLANG_ENCODER_SEND_TIMEOUT")))

    monkeypatch.setattr(epd_launcher, "serve", fake_serve)
    # Record unset variables so teardown restores direct launcher writes.
    for name in (epd_launcher.ROLE_ENV, "SGLANG_ENCODER_SEND_TIMEOUT"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    before_keys = set(os.environ)
    epd_launcher.encoder_main(args)
    assert events == ["tracing", ("serve", "15")]
    assert set(os.environ) - before_keys <= {epd_launcher.ROLE_ENV, "SGLANG_ENCODER_SEND_TIMEOUT"}

    monkeypatch.setenv("SGLANG_ENCODER_SEND_TIMEOUT", "42")
    epd_launcher.encoder_main(args)
    assert events == ["tracing", ("serve", "15"), "tracing", ("serve", "42")]


@pytest.mark.asyncio
async def test_native_encoder_cancel_wakes_embedding_waiter(monkeypatch):
    req_states = {}
    abandoned = []

    class FakeMetaRegistry:
        async def publish(self, *args, **kwargs):
            pass

    server_mod = SimpleNamespace(meta_registry=FakeMetaRegistry())
    encoder_mod = SimpleNamespace(server=server_mod)
    disagg_mod = SimpleNamespace(encoder=encoder_mod)
    srt_mod = SimpleNamespace(disaggregation=disagg_mod)
    sglang_mod = SimpleNamespace(srt=srt_mod)
    for name, mod in (
        ("sglang", sglang_mod),
        ("sglang.srt", srt_mod),
        ("sglang.srt.disaggregation", disagg_mod),
        ("sglang.srt.disaggregation.encoder", encoder_mod),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    class FakeBackend:
        scheduler = SimpleNamespace()

        class _Encoder:
            transfer_backend = "mooncake"
            _embedding_dims = {}
            _element_size = 2

            def __init__(self):
                self.req_states = req_states

            async def abandon_request(self, rid):
                abandoned.append(rid)

            async def release_request(self, rid):
                req_states.pop(rid, None)

            def clear_abandoned_request(self, rid):
                pass

        encoder = _Encoder()

    owner = epd_encoder.NativeEncoder({"max_receivers": 1, "max_active": 8}, FakeBackend())
    entry = epd_encoder.NativeEntry(time.monotonic() + 30.0, "req-stuck", prefill_host="10.0.0.1")
    owner.entries["req-stuck"] = entry
    ready_event = asyncio.Event()
    req_states["req-stuck"] = SimpleNamespace(active_encodes=1, embedding_ready=ready_event)

    # Active encode prevents premature waking.
    owner._wake_abandoned_sends("req-stuck")
    assert not ready_event.is_set()

    # Once active_encodes reaches 0, cancel breaks an orphaned _wait_for_embedding waiter.
    req_states["req-stuck"].active_encodes = 0
    await owner.cancel("req-stuck")
    assert ready_event.is_set()
    assert abandoned == ["req-stuck"]
    assert await asyncio.wait_for(owner._finish(entry, "cancelled"), timeout=1.0) == {
        "released": True,
        "error": "cancelled",
    }


@pytest.mark.asyncio
async def test_per_item_embedding_cache_hits_eviction_and_bypass(monkeypatch):
    """Per-item LRU cache reuses hit items across turns/batches and evicts oldest entries."""
    torch = pytest.importorskip("torch")
    from smg_grpc_servicer.sglang import epd_encoder

    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "1")
    forward_calls = []

    class FakePreprocessor:
        @staticmethod
        def get_num_patches(row, modality):
            return int(row[0]) * int(row[1]) * int(row[2])

    class FakeEncoder:
        tp_size = 1
        cache_namespace = "ns-v1"
        preprocessor = FakePreprocessor()
        _build_calls = []

        def _build_model_mm_items(self, mm_feature, preprocess_result, indices, modality):
            self._build_calls.append(list(indices))
            # Return dummy slice indices so get_feature_fn produces deterministic outputs per item.
            grid = preprocess_result.grid_thw
            pix = preprocess_result.mm_inputs["pixel_values"]
            offsets = [0]
            cur = 0
            for r in grid.tolist():
                cur += self.preprocessor.get_num_patches(r, modality)
                offsets.append(cur)
            return [(idx, pix[offsets[idx] : offsets[idx + 1]]) for idx in indices]

    def get_feature_fn(mm_items):
        forward_calls.append([idx for idx, _ in mm_items])
        chunks = []
        for _, feat in mm_items:
            # 1 token per item with 4-d embedding derived from patch sum so ordering is verifiable.
            chunks.append(feat.sum(dim=0, keepdim=True).expand(1, 4).clone())
        return torch.cat(chunks, dim=0)

    encoder = FakeEncoder()

    def make_ctx(imgs):
        pix = torch.cat(imgs, dim=0)
        grid = torch.tensor([[1, 2, 2] for _ in imgs], dtype=torch.int64)
        return SimpleNamespace(
            is_health_check=False,
            modality=SimpleNamespace(name="IMAGE"),
            num_items=len(imgs),
            mm_feature=pix,
            preprocess_result=SimpleNamespace(
                mm_inputs={"pixel_values": pix, "image_grid_thw": grid},
                grid_thw=grid,
                token_counts=[1] * len(imgs),
            ),
            get_feature_fn=get_feature_fn,
        )

    img1 = torch.full((4, 1), 10.0)
    img2 = torch.full((4, 1), 20.0)
    img3 = torch.full((4, 1), 30.0)

    async def fallback(*args, **kwargs):
        raise AssertionError("original should not be called when item cache applies")

    # 1. Turn 1: full miss [img1]
    out1 = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, make_ctx([img1]), keep_on_gpu=False
    )
    assert forward_calls == [[0]]
    assert torch.equal(out1, torch.full((1, 4), 40.0))

    # 1b. Two consecutive single-item hits must not alias cached tensor storage
    # (MooncakeDelivery deregisters mm_data.embedding.data_ptr() per request).
    hit_a = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, make_ctx([img1]), keep_on_gpu=False
    )
    hit_b = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, make_ctx([img1]), keep_on_gpu=False
    )
    assert forward_calls == [[0]]
    assert torch.equal(hit_a, out1) and torch.equal(hit_b, out1)
    assert hit_a.data_ptr() != hit_b.data_ptr()

    # 2. Turn 2: [img1, img2] -> img1 hits cache, only idx 1 (img2) runs forward!
    out2 = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, make_ctx([img1, img2]), keep_on_gpu=False
    )
    assert forward_calls == [[0], [1]]
    assert torch.equal(out2, torch.cat([torch.full((1, 4), 40.0), torch.full((1, 4), 80.0)]))

    # 3. Multi-request batch [img2, img1, img3] -> only idx 2 (img3) runs forward, order preserved.
    out3 = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, make_ctx([img2, img1, img3]), keep_on_gpu=False
    )
    assert forward_calls == [[0], [1], [2]]
    assert torch.equal(
        out3,
        torch.cat([torch.full((1, 4), 80.0), torch.full((1, 4), 40.0), torch.full((1, 4), 120.0)]),
    )

    # 4. Repeat [img1, img2, img3] -> 100% cache hit, zero forward calls!
    out4 = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, make_ctx([img1, img2, img3]), keep_on_gpu=False
    )
    assert forward_calls == [[0], [1], [2]]
    assert torch.equal(
        out4,
        torch.cat([torch.full((1, 4), 40.0), torch.full((1, 4), 80.0), torch.full((1, 4), 120.0)]),
    )

    # 5. LRU eviction test on PerItemEmbeddingCache directly.
    lru = epd_encoder.PerItemEmbeddingCache(max_bytes=32)  # holds at most two 16-byte tensors
    t_a = torch.ones(4, dtype=torch.float32)  # 16 bytes
    t_b = torch.ones(4, dtype=torch.float32) * 2
    t_c = torch.ones(4, dtype=torch.float32) * 3
    lru.put(b"a", t_a)
    lru.put(b"b", t_b)
    assert lru.get(b"a") is not None  # touch a so b becomes LRU
    lru.put(b"c", t_c)
    assert lru.get(b"b") is None
    assert lru.get(b"a") is not None
    assert lru.get(b"c") is not None

    # 6. Bypass when SMG_SGLANG_ENCODER_ITEM_CACHE_MB=0 or _has_native_item_cache=True.
    bypass_calls = []

    async def fallback_ok(enc, ctx, *, keep_on_gpu=False):
        bypass_calls.append((enc, keep_on_gpu))
        return "bypassed"

    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "0")
    assert (
        await epd_encoder.cached_compute_direct_embedding(
            fallback_ok, FakeEncoder(), make_ctx([img1]), keep_on_gpu=True
        )
        == "bypassed"
    )
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "1")
    encoder._has_native_item_cache = True
    assert (
        await epd_encoder.cached_compute_direct_embedding(
            fallback_ok, encoder, make_ctx([img1]), keep_on_gpu=True
        )
        == "bypassed"
    )
    assert len(bypass_calls) == 2


@pytest.mark.asyncio
async def test_cache_copies_only_embeddings_that_fit(monkeypatch):
    """An oversized embedding stays in the result without a host cache copy."""
    torch = pytest.importorskip("torch")
    embeddings = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    keys = [b"fits", b"too-large"]
    encoder = SimpleNamespace(
        _smg_item_cache_budget_bytes=embeddings[:1].nbytes,
        _build_model_mm_items=lambda *_: [],
    )
    ctx = SimpleNamespace(
        preprocess_result=SimpleNamespace(_smg_item_keys=keys, token_counts=[1, 2]),
        modality=SimpleNamespace(name="IMAGE"),
        is_health_check=False,
        num_items=2,
        mm_feature=None,
        get_feature_fn=lambda _: embeddings,
    )
    host_copies = []
    original_to = torch.Tensor.to

    def track_to(tensor, *args, **kwargs):
        if kwargs.get("device") == "cpu" and kwargs.get("copy"):
            host_copies.append(tensor.nbytes)
        return original_to(tensor, *args, **kwargs)

    async def fallback(*args, **kwargs):
        pytest.fail("the managed item-cache path should handle the request")

    monkeypatch.setattr(torch.Tensor, "to", track_to)
    output = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, ctx, keep_on_gpu=True
    )
    assert torch.equal(output, embeddings)
    assert host_copies == [embeddings[:1].nbytes]
    assert encoder._smg_item_cache.contains(keys[0])
    assert not encoder._smg_item_cache.contains(keys[1])


@pytest.mark.asyncio
async def test_mixed_cache_hit_keeps_its_cpu_charge_after_eviction(monkeypatch):
    """A hit remains charged while assembly still uses it after a miss evicts it."""
    import weakref

    torch = pytest.importorskip("torch")
    hit = torch.ones((1, 4))
    miss = torch.full((1, 4), 2.0)
    cache = epd_encoder.PerItemEmbeddingCache(hit.nbytes)
    cache.put(b"hit", hit)

    class Lease:
        """A weakly observed stand-in for the Rust host reservation."""

    reservations = []

    def reserve_cpu(nbytes):
        lease = Lease()
        reservations.append((nbytes, weakref.ref(lease)))
        return lease

    encoder = SimpleNamespace(
        _smg_item_cache_budget_bytes=cache.max_bytes,
        _smg_item_cache=cache,
        _smg_reserve_cpu_bytes=reserve_cpu,
        _build_model_mm_items=lambda *_: [],
    )
    ctx = SimpleNamespace(
        preprocess_result=SimpleNamespace(_smg_item_keys=[b"hit", b"miss"], token_counts=[1, 1]),
        modality=SimpleNamespace(name="IMAGE"),
        is_health_check=False,
        num_items=2,
        mm_feature=None,
        get_feature_fn=lambda _: miss,
    )
    original_cat = torch.cat
    original_copy = torch.Tensor.copy_
    observed_hit_copy = []

    def forbid_cat(*args, **kwargs):
        raise AssertionError("direct slice assembly must not call torch.cat")

    def track_copy(dst, src, *args, **kwargs):
        if src.data_ptr() == hit.data_ptr():
            assert cache.get(b"hit") is None
            assert reservations[0][1]() is not None
            observed_hit_copy.append(True)
        return original_copy(dst, src, *args, **kwargs)

    async def fallback(*args, **kwargs):
        pytest.fail("the managed item-cache path should handle the request")

    monkeypatch.setattr(torch, "cat", forbid_cat)
    monkeypatch.setattr(torch.Tensor, "copy_", track_copy)
    output = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, ctx, keep_on_gpu=True
    )
    assert observed_hit_copy == [True]
    assert torch.equal(output, original_cat((hit, miss)))
    assert [nbytes for nbytes, _ in reservations] == [hit.nbytes, miss.nbytes]
    assert all(lease() is None for _, lease in reservations)


@pytest.mark.asyncio
async def test_follower_discards_consumed_input_without_masking_native_results():
    """Batch and direct follower calls drop media from the IPC dict they consumed."""

    async def consume(request, *_):
        return request

    encoder = SimpleNamespace(batch_encode=consume, encode_request=consume)
    epd_encoder._release_follower_inputs(encoder)
    batch = [{"req_id": "image", "mm_items": [object()]}]
    single = {"req_id": "video", "mm_items": [object()]}
    assert await encoder.batch_encode(batch) == [{"req_id": "image"}]
    assert await encoder.encode_request(single) == {"req_id": "video"}
    request = SimpleNamespace(mm_items=[object()])
    assert await encoder.encode_request(request) is request


def test_plugin_registers_item_cache_hook_on_encoder(monkeypatch):
    registered = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=SimpleNamespace(register=lambda *a: registered.append(a)),
            HookType=SimpleNamespace(AROUND="around", AFTER="after"),
        ),
    )
    monkeypatch.setattr(epd_plugin, "_registered_role", None)
    monkeypatch.setenv(epd_plugin.ROLE_ENV, "encoder")
    epd_plugin.register()
    targets = {t for t, _, _ in registered}
    assert any(t.endswith(".MMEncoder._compute_direct_embedding") for t in targets)


def _make_single_image_artifact(sg, values):
    req = sg.GenerateRequest()
    mm = req.mm_inputs
    mm.pixel_values.dtype = "float32"
    mm.pixel_values.shape.extend([4, 1])
    mm.pixel_values.data = struct.pack("4f", *values)
    grid = mm.model_specific_tensors["image_grid_thw"]
    grid.dtype = "int64"
    grid.shape.extend([1, 3])
    grid.data = struct.pack("3q", 1, 2, 2)
    mm.mm_placeholders.add(length=1)
    return req.SerializeToString()


def test_stable_identity_namespace_ignores_model_path_differences():
    def fake_enc(model_path, *, revision="rev-1", hidden_size=1152):
        return SimpleNamespace(
            model_type="glm5_next",
            _embedding_dtype="bfloat16",
            server_args=SimpleNamespace(revision=revision),
            model_config=SimpleNamespace(
                revision=revision,
                hf_config=SimpleNamespace(
                    model_type="glm5_next",
                    vision_config={
                        "_name_or_path": model_path,
                        "hidden_size": hidden_size,
                        "patch_size": 14,
                    },
                ),
            ),
        )

    ns0 = epd_encoder._build_stable_identity_namespace(fake_enc("/scratch/vision-0"), "c-v1")
    ns1 = epd_encoder._build_stable_identity_namespace(fake_enc("/scratch/vision-1"), "c-v1")
    ns_rev = epd_encoder._build_stable_identity_namespace(
        fake_enc("/scratch/vision-0", revision="rev-2"), "c-v1"
    )
    ns_cfg = epd_encoder._build_stable_identity_namespace(
        fake_enc("/scratch/vision-0", hidden_size=1024), "c-v1"
    )
    assert len(ns0) == 32
    assert ns0 == ns1
    assert ns0 != ns_rev
    assert ns0 != ns_cfg


@pytest.mark.asyncio
async def test_materialize_batch_produces_stable_item_identities_across_batch_sizes(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )
    from smg_grpc_proto.generated import sglang_scheduler_pb2 as sg

    art_a = _make_single_image_artifact(sg, (1.0, 2.0, 3.0, 4.0))
    art_b = _make_single_image_artifact(sg, (5.0, 6.0, 7.0, 8.0))
    sink_solo = {}
    sink_fused = {}
    ns = epd_encoder._build_stable_identity_namespace(
        SimpleNamespace(model_type="glm5_next", _embedding_dtype="bfloat16"), "smg-image-grid-v1"
    )
    bridge_solo = epd_encoder.RustPreprocessorBridge(
        None, 4096, stable_identity_ns=ns, identity_sink=sink_solo
    )
    bridge_fused = epd_encoder.RustPreprocessorBridge(
        None, 4096, stable_identity_ns=ns, identity_sink=sink_fused
    )
    res_solo, _ = bridge_solo._materialize_batch(
        [{"req_id": "r1", "mm_items": [{epd_encoder.ARTIFACT_KEY: art_a}]}],
        SimpleNamespace(name="IMAGE"),
    )
    res_fused, _ = bridge_fused._materialize_batch(
        [
            {"req_id": "r0", "mm_items": [{epd_encoder.ARTIFACT_KEY: art_b}]},
            {"req_id": "r1-fused", "mm_items": [{epd_encoder.ARTIFACT_KEY: art_a}]},
        ],
        SimpleNamespace(name="IMAGE"),
    )
    assert sink_solo["r1"] == sink_fused["r1-fused"]
    assert len(sink_solo["r1"]) == 1 and len(sink_solo["r1"][0]) == 64
    assert res_solo._smg_item_keys == [res_fused._smg_item_keys[1]]

    # NativeEncoder.facade("metadata", ...) exposes item_identities and _finish cleans up.
    meta_wait = asyncio.Future()
    meta_wait.set_result({"embedding_size": 16, "token_count": 1, "embedding_dim": 8})
    server_mod = SimpleNamespace(meta_registry=SimpleNamespace(wait=lambda rid: meta_wait))
    # facade() imports ``server`` from the package, so the package is stubbed as well.
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder",
        SimpleNamespace(server=server_mod),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.encoder.server", server_mod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.runtime",
        SimpleNamespace(send_staged_embedding=None),
    )
    fake_enc = _FakeEncoder()
    fake_enc._smg_req_item_identities = dict(sink_solo)
    owner = epd_encoder.NativeEncoder(
        {"max_receivers": 4},
        SimpleNamespace(encoder=fake_enc, scheduler=SimpleNamespace()),
    )
    entry = epd_encoder.NativeEntry(time.monotonic() + 10.0, "r1", "127.0.0.1", part_idx=0)
    owner.entries["r1"] = entry
    resp = await owner.facade("metadata", {"req_id": "r1", "part_idx": 0})
    assert resp["item_identities"] == sink_solo["r1"]
    await owner._finish(entry, None)
    assert "r1" not in fake_enc._smg_req_item_identities


@pytest.mark.asyncio
async def test_cached_compute_direct_embedding_reuses_materialized_item_keys(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "4")

    def boom(*args, **kwargs):
        raise AssertionError(
            "_compute_image_item_keys should not be called when _smg_item_keys set"
        )

    monkeypatch.setattr(epd_encoder, "_compute_image_item_keys", boom)
    pix = torch.full((4, 1), 3.0)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int64)
    encoder = SimpleNamespace(
        tp_size=1,
        _build_model_mm_items=lambda feat, res, indices, mod: [(0, feat)],
    )
    ctx = SimpleNamespace(
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=1,
        mm_feature=pix,
        preprocess_result=SimpleNamespace(
            mm_inputs={"pixel_values": pix, "image_grid_thw": grid},
            grid_thw=grid,
            token_counts=[1],
            _smg_item_keys=[b"k" * 32],
        ),
        get_feature_fn=lambda items: torch.full((1, 4), 12.0),
    )

    async def fallback(*args, **kwargs):
        raise AssertionError("original should not run")

    out1 = await epd_encoder.cached_compute_direct_embedding(fallback, encoder, ctx)
    out2 = await epd_encoder.cached_compute_direct_embedding(fallback, encoder, ctx)
    assert torch.equal(out1, torch.full((1, 4), 12.0))
    assert torch.equal(out2, out1)
    assert encoder._smg_item_cache.hits == 1
    assert encoder._smg_item_cache.misses == 1


def test_install_bridge_preserves_sha256_cache_namespace_format():
    from smg_grpc_servicer.sglang import epd_encoder

    encoder = SimpleNamespace(
        rank=0,
        cache_namespace="sha256:" + "a" * 64,
        preprocessor=SimpleNamespace(
            process_batch_mm_items=lambda *a, **k: None,
            get_num_patches=lambda *a, **k: 1,
            supports_modality=lambda *a, **k: True,
            preproc_executor=SimpleNamespace(submit=lambda *a, **k: None),
        ),
    )
    epd_encoder.install_bridge(encoder, "smg-image-grid-v1", 1024)
    assert encoder.cache_namespace.startswith("sha256:")
    digest = encoder.cache_namespace.removeprefix("sha256:")
    assert len(digest) == 64
    bytes.fromhex(digest)


def test_materialize_compact_v2_inline_and_shm_numerical_equivalence(monkeypatch, tmp_path):
    """Compact v2 (inline + /dev/shm) matches legacy proto numerically without Python pixel SHA-256."""
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )
    from smg_grpc_proto.generated import sglang_scheduler_pb2 as sg

    def forbid_full_tensor_hash(*args, **kwargs):
        raise AssertionError("_hash_materialized_item must not run on compact v2 artifacts")

    monkeypatch.setattr(epd_encoder, "_hash_materialized_item", forbid_full_tensor_hash)

    vals_a = (1.0, 2.0, 3.0, 4.0)
    vals_b = (5.0, 6.0, 7.0, 8.0)
    bytes_a = struct.pack("4f", *vals_a)
    bytes_b = struct.pack("4f", *vals_b)
    hash_a = "11" * 32
    hash_b = "22" * 32
    ns = epd_encoder._build_stable_identity_namespace(
        SimpleNamespace(model_type="qwen3_vl", _embedding_dtype="bfloat16"), "smg-image-grid-v1"
    )

    # Legacy reference tensor values.
    legacy_art = _make_single_image_artifact(sg, vals_a)
    monkeypatch.undo()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )
    legacy_res, _ = epd_encoder.RustPreprocessorBridge(
        None, 4096, stable_identity_ns=ns
    )._materialize_batch(
        [{"req_id": "leg", "mm_items": [{epd_encoder.ARTIFACT_KEY: legacy_art}]}],
        SimpleNamespace(name="IMAGE"),
    )
    monkeypatch.setattr(epd_encoder, "_hash_materialized_item", forbid_full_tensor_hash)

    # Compact v2 inline single-item.
    sink_inline = {}
    bridge_inline = epd_encoder.RustPreprocessorBridge(
        None, 4096, stable_identity_ns=ns, identity_sink=sink_inline, tp_size=1
    )
    inline_art = {
        "kind": "compact",
        "shm_name": None,
        "shm_nbytes": 0,
        "inline_pixels": bytes_a,
        "batches": [
            {
                "pixel_dtype": "float32",
                "pixel_shape": [4, 1],
                "pixel_offset": 0,
                "pixel_nbytes": len(bytes_a),
                "grid_thw": [[1, 2, 2]],
                "placeholder_lengths": [1],
                "item_hashes": [hash_a],
            }
        ],
    }
    res_inline, counts_inline = bridge_inline._materialize_batch(
        [{"req_id": "inl-1", "mm_items": [{epd_encoder.ARTIFACT_V2_KEY: inline_art}]}],
        SimpleNamespace(name="IMAGE"),
    )
    assert counts_inline == [1]
    assert torch.equal(res_inline.mm_inputs["pixel_values"], legacy_res.mm_inputs["pixel_values"])
    assert torch.equal(res_inline.grid_thw, legacy_res.grid_thw)
    assert res_inline.token_counts == [1]
    assert len(sink_inline["inl-1"]) == 1 and len(sink_inline["inl-1"][0]) == 64

    # Compact v2 SHM stays available if a fused batch is retried one request at a time.
    monkeypatch.setattr(epd_encoder, "_EPD_SHM_DIR", str(tmp_path))
    shm_name = f"smg-epd-pytest-{os.getpid()}-single"
    shm_path = tmp_path / shm_name
    shm_path.write_bytes(bytes_a)
    try:
        sink_shm = {}
        bridge_shm = epd_encoder.RustPreprocessorBridge(
            None, 4096, stable_identity_ns=ns, identity_sink=sink_shm, tp_size=1
        )
        shm_art = {
            "kind": "compact",
            "shm_name": shm_name,
            "shm_nbytes": len(bytes_a),
            "batches": [
                {
                    "pixel_dtype": "float32",
                    "pixel_shape": [4, 1],
                    "pixel_offset": 0,
                    "pixel_nbytes": len(bytes_a),
                    "grid_thw": [[1, 2, 2]],
                    "placeholder_lengths": [1],
                    "item_hashes": [hash_a],
                }
            ],
        }
        request = {"req_id": "shm-1", "mm_items": [{epd_encoder.ARTIFACT_V2_KEY: shm_art}]}
        invalid_batch = {**inline_art["batches"][0], "pixel_nbytes": len(bytes_a) - 1}
        invalid_art = {**inline_art, "batches": [invalid_batch]}
        invalid_request = {"mm_items": [{epd_encoder.ARTIFACT_V2_KEY: invalid_art}]}
        modality = SimpleNamespace(name="IMAGE")
        with pytest.raises(ValueError, match="invalid managed artifact byte length"):
            bridge_shm._materialize_batch([request, invalid_request], modality)

        res_shm, counts_shm = bridge_shm._materialize_batch([request], modality)
        assert counts_shm == [1]
        assert torch.equal(res_shm.mm_inputs["pixel_values"], legacy_res.mm_inputs["pixel_values"])
        assert sink_shm["shm-1"] == sink_inline["inl-1"]
        assert res_shm._smg_item_keys == res_inline._smg_item_keys
        # Writable COW storage survives GC without error.
        gc.collect()
        res_shm.mm_inputs["pixel_values"][0, 0] = 99.0
        assert float(res_shm.mm_inputs["pixel_values"][0, 0]) == 99.0
        assert shm_path.read_bytes() == bytes_a
    finally:
        shm_path.unlink(missing_ok=True)

    # Multi-item batch with different Rust hashes produces distinct keys; same hash matches solo.
    sink_multi = {}
    bridge_multi = epd_encoder.RustPreprocessorBridge(
        None, 4096, stable_identity_ns=ns, identity_sink=sink_multi, tp_size=1
    )
    multi_art = {
        "kind": "compact",
        "shm_name": None,
        "shm_nbytes": 0,
        "inline_pixels": bytes_b + bytes_a,
        "batches": [
            {
                "pixel_dtype": "float32",
                "pixel_shape": [8, 1],
                "pixel_offset": 0,
                "pixel_nbytes": len(bytes_b) + len(bytes_a),
                "grid_thw": [[1, 2, 2], [1, 2, 2]],
                "placeholder_lengths": [1, 1],
                "item_hashes": [hash_b, hash_a],
            }
        ],
    }
    res_multi, counts_multi = bridge_multi._materialize_batch(
        [{"req_id": "mul-1", "mm_items": [{epd_encoder.ARTIFACT_V2_KEY: multi_art}, None]}],
        SimpleNamespace(name="IMAGE"),
    )
    assert counts_multi == [2]
    assert sink_multi["mul-1"][1] == sink_inline["inl-1"][0]
    assert sink_multi["mul-1"][0] != sink_multi["mul-1"][1]
    assert torch.equal(
        res_multi.mm_inputs["pixel_values"].flatten(),
        torch.tensor([*vals_b, *vals_a], dtype=torch.float32),
    )


@pytest.mark.asyncio
async def test_early_cache_hit_mixed_batch_and_eviction_race(monkeypatch):
    """Early cache_hit pins embeddings, fuses with compact misses, and reports evictions cleanly."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "4")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )

    ns = epd_encoder._build_stable_identity_namespace(
        SimpleNamespace(model_type="qwen3_vl", _embedding_dtype="bfloat16"), "smg-image-grid-v1"
    )
    forward_calls = []

    class FakeEncoder(_FakeEncoder):
        tp_size = 1
        _has_native_item_cache = True
        _embedding_dims = {"img": 4}

        def __init__(self):
            super().__init__()
            self._smg_item_cache = epd_encoder.PerItemEmbeddingCache(4 * 1024 * 1024)
            self._smg_req_item_identities = {}
            self.preprocessor = SimpleNamespace(
                get_num_patches=lambda row, _mod: int(row[0]) * int(row[1]) * int(row[2])
            )

        def _build_model_mm_items(self, mm_feature, preprocess_result, indices, modality):
            grid = preprocess_result.grid_thw
            offsets = [0]
            cur = 0
            for r in grid.tolist():
                cur += self.preprocessor.get_num_patches(r, modality)
                offsets.append(cur)
            return [(idx, mm_feature[offsets[idx] : offsets[idx + 1]]) for idx in indices]

    enc = FakeEncoder()
    key_a = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "aa" * 32, [1, 2, 2])
    key_a_hex = key_a.hex()
    emb_a = torch.full((1, 4), 42.0)
    enc._smg_item_cache.put(key_a, emb_a)

    # 1. Mixed batch: [Req0 (cache_hit, no pixels), Req1 (compact miss, has pixels)].
    sink = {}
    bridge = epd_encoder.RustPreprocessorBridge(
        enc.preprocessor, 4096, stable_identity_ns=ns, identity_sink=sink, tp_size=1
    )
    bytes_b = struct.pack("4f", 1.0, 2.0, 3.0, 4.0)
    req_hit = {
        "req_id": "r-hit",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "cache_hit",
                    "item_keys": [key_a_hex],
                    "grid_thw": [[1, 2, 2]],
                    "token_counts": [1],
                    "pinned_embeddings": [emb_a],
                }
            }
        ],
    }
    req_miss = {
        "req_id": "r-miss",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "compact",
                    "shm_name": None,
                    "shm_nbytes": 0,
                    "inline_pixels": bytes_b,
                    "batches": [
                        {
                            "pixel_dtype": "float32",
                            "pixel_shape": [4, 1],
                            "pixel_offset": 0,
                            "pixel_nbytes": len(bytes_b),
                            "grid_thw": [[1, 2, 2]],
                            "placeholder_lengths": [1],
                            "item_hashes": ["bb" * 32],
                        }
                    ],
                }
            }
        ],
    }
    preproc, items_per_req = bridge._materialize_batch(
        [req_hit, req_miss], SimpleNamespace(name="IMAGE")
    )
    assert items_per_req == [1, 1]
    assert sink["r-hit"] == [key_a_hex]
    assert getattr(preproc, "_smg_pixel_item_indices") == [1]
    assert preproc._smg_batch_rids == ("r-hit", "r-miss")

    def get_feature_fn(mm_items):
        forward_calls.append(len(mm_items))
        return torch.cat(
            [feat.sum(dim=0, keepdim=True).expand(1, 4).clone() for _, feat in mm_items]
        )

    ctx = SimpleNamespace(
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=2,
        mm_feature=preproc.mm_inputs["pixel_values"],
        preprocess_result=preproc,
        get_feature_fn=get_feature_fn,
    )

    async def fallback(*args, **kwargs):
        raise AssertionError("original must not run when _smg_item_keys is set")

    out = await epd_encoder.cached_compute_direct_embedding(fallback, enc, ctx, keep_on_gpu=False)
    assert forward_calls == [1], "only the miss item should execute ViT forward"
    assert torch.equal(out[0:1], torch.full((1, 4), 42.0))
    assert torch.equal(out[1:2], torch.full((1, 4), 10.0))

    # 2. All-hit batch touches zero pixels and zero forward calls.
    preproc_all_hit, _ = bridge._materialize_batch([req_hit], SimpleNamespace(name="IMAGE"))
    ctx_hit = SimpleNamespace(
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=1,
        mm_feature=preproc_all_hit.mm_inputs["pixel_values"],
        preprocess_result=preproc_all_hit,
        get_feature_fn=lambda _: (_ for _ in ()).throw(AssertionError("no forward on all-hit")),
    )
    out_hit = await epd_encoder.cached_compute_direct_embedding(
        fallback, enc, ctx_hit, keep_on_gpu=False
    )
    assert torch.equal(out_hit, torch.full((1, 4), 42.0))
    assert out_hit.data_ptr() != emb_a.data_ptr()

    # 3. reuse_materialized_feature_hashes hook returns _smg_item_keys without calling original.
    reused = epd_plugin.reuse_materialized_feature_hashes(
        lambda *a: (_ for _ in ()).throw(AssertionError("must not call original")),
        enc,
        preproc.mm_inputs["pixel_values"],
        preproc,
        SimpleNamespace(name="IMAGE"),
    )
    assert reused == preproc._smg_item_keys

    # 4. NativeEncoder.execute returns cache_miss=True without registering entry when evicted.
    server_mod = SimpleNamespace(
        meta_registry=SimpleNamespace(publish=lambda *a, **kw: asyncio.sleep(0))
    )
    runtime_mod = SimpleNamespace(
        execute_encode_pipeline=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("pipeline must not run on cache_miss")
        )
    )
    for name, mod in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.disaggregation", SimpleNamespace()),
        (
            "sglang.srt.disaggregation.encoder",
            SimpleNamespace(server=server_mod, runtime=runtime_mod),
        ),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
        ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
        ("sglang.srt.managers", SimpleNamespace()),
        ("sglang.srt.managers.req_types", SimpleNamespace(Modality=SimpleNamespace(IMAGE="img"))),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    owner = epd_encoder.NativeEncoder(
        {"max_receivers": 2},
        SimpleNamespace(encoder=enc, scheduler=SimpleNamespace()),
    )
    missing_hex = "ff" * 32
    miss_receipt = await owner.execute(
        {
            "rid": "r-evicted",
            "prefill_host": "10.0.0.1",
            "remaining_ms": 5000,
            "embedding_tokens": 1,
            "item_count": 1,
            "modality": "image",
            "artifact_v2": {
                "kind": "cache_hit",
                "item_keys": [missing_hex],
                "grid_thw": [[1, 2, 2]],
                "token_counts": [1],
            },
        },
        b"",
    )
    assert miss_receipt["released"] is True
    assert miss_receipt["cache_miss"] is True
    assert missing_hex in miss_receipt["cache_evicted"]
    assert "r-evicted" not in owner.entries

    # 5. PerItemEmbeddingCache drain_evictions tracks evicted hex keys accurately.
    small = epd_encoder.PerItemEmbeddingCache(max_bytes=16)
    k1, k2 = b"\x01" * 32, b"\x02" * 32
    small.put(k1, torch.ones(4, dtype=torch.float32))
    assert small.drain_evictions() == []
    small.put(k2, torch.ones(4, dtype=torch.float32) * 2)
    assert small.drain_evictions() == [k1.hex()]
    assert small.drain_evictions() == []


def test_plugin_registers_feature_hash_reuse_hook(monkeypatch):
    registered = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=SimpleNamespace(register=lambda *a: registered.append(a)),
            HookType=SimpleNamespace(AROUND="around", AFTER="after"),
        ),
    )
    monkeypatch.setattr(epd_plugin, "_registered_role", None)
    monkeypatch.setenv(epd_plugin.ROLE_ENV, "encoder")
    epd_plugin.register()
    targets = {t for t, _, _ in registered}
    assert any(t.endswith(".MMEncoder._calculate_hashes_from_features") for t in targets)


def test_item_cache_budget_env_defaults_disable_and_strict_validation(monkeypatch):
    monkeypatch.delenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", raising=False)
    monkeypatch.delenv("SGLANG_VLM_CACHE_SIZE_MB", raising=False)
    monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: 256 * 1024**3)
    assert epd_encoder._item_cache_budget_bytes() == 16384 * 1024 * 1024

    # Container-safe scaling on smaller cgroup RAM limits (1/16 of available RAM = 1/8 of context).
    monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: 8 * 1024**3)
    assert epd_encoder._item_cache_budget_bytes() == 512 * 1024**2

    # Falls back to SGLANG_VLM_CACHE_SIZE_MB when SMG_SGLANG_ENCODER_ITEM_CACHE_MB is unset.
    monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", "0")
    assert epd_encoder._item_cache_budget_bytes() == 0
    monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", "256")
    assert epd_encoder._item_cache_budget_bytes() == 256 * 1024 * 1024
    monkeypatch.delenv("SGLANG_VLM_CACHE_SIZE_MB", raising=False)

    # Explicit SMG_SGLANG_ENCODER_ITEM_CACHE_MB overrides and validates strictly.
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "0")
    assert epd_encoder._item_cache_budget_bytes() == 0
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "512")
    assert epd_encoder._item_cache_budget_bytes() == 512 * 1024 * 1024
    for bad in ("", "   ", "-32", "not-a-number"):
        monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", bad)
        with pytest.raises(ValueError, match="SMG_SGLANG_ENCODER_ITEM_CACHE_MB"):
            epd_encoder._item_cache_budget_bytes()


@pytest.mark.asyncio
async def test_partial_pixel_cache_hit_with_invalid_keys_raises_instead_of_fallback(monkeypatch):
    """Never fall through to original() when pinned_embs is present on a partial-pixel batch."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    preproc = SimpleNamespace(
        token_counts=[4, 4],
        _smg_item_keys=[b"only-one"],
        _smg_pinned_embeddings=[object(), None],
    )
    ctx = SimpleNamespace(
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=2,
        preprocess_result=preproc,
    )
    encoder = SimpleNamespace(tp_size=1)
    called = []

    async def original(*_a, **_kw):
        called.append(True)
        return "should-not-run"

    with pytest.raises(ValueError, match="missing valid per-item keys"):
        await epd_encoder.cached_compute_direct_embedding(original, encoder, ctx)
    assert not called


def test_encoder_window_reserves_host_bytes_and_keeps_native_batch_limit():
    """Control and host caches share cgroup RAM while native batch slots stay independent."""
    gib = 1024**3
    config = dict(
        max_active=16,
        max_context_bytes=16 * gib,
        max_queued_control_bytes=2 * gib,
        item_cache_bytes=4 * gib,
        native_host_cache_bytes=2 * gib,
    )
    assert epd_launcher.encoder_window(config, max_batch_size=8) == (8, 8 * gib)
    assert epd_launcher.encoder_window(config, max_batch_size=64) == (16, 8 * gib)
    with pytest.raises(ValueError, match="cannot admit queued controls and native work"):
        epd_launcher.encoder_window({**config, "max_context_bytes": 8 * gib})


def test_encoder_initialized_uses_derived_context_bytes_without_handoff_envs(monkeypatch, tmp_path):
    """Resolve TP size from server_args (sglang 0.5.21 MMEncoder has no tp_size attr)."""
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "64")
    monkeypatch.setattr(epd_launcher, "resolve_max_context_bytes", lambda: 96 * 1024**3)
    native_cache = object()
    encoder = SimpleNamespace(
        rank=0,
        server_args=SimpleNamespace(tp_size=2),
        _item_embedding_cache=native_cache,
        cache_namespace="sha256:" + "b" * 64,
        preprocessor=SimpleNamespace(
            process_batch_mm_items=lambda *a, **k: None,
            get_num_patches=lambda *a, **k: 1,
            supports_modality=lambda *a, **k: True,
            preproc_executor=SimpleNamespace(submit=lambda *a, **k: None),
        ),
    )
    epd_plugin.encoder_initialized(None, encoder)
    assert isinstance(encoder.preprocessor, epd_encoder.RustPreprocessorBridge)
    assert encoder.preprocessor.max_artifact_bytes == 96 * 1024**3
    assert encoder._smg_tp_size == 2
    assert encoder.preprocessor.tp_size == 2
    assert encoder._smg_item_cache_budget_bytes == 0
    assert getattr(encoder, "_smg_item_cache", None) is None
    assert encoder._item_embedding_cache is native_cache

    # At TP=2, SHM segments must stay linked so follower ranks can open them before native release.
    monkeypatch.setattr(epd_encoder, "_EPD_SHM_DIR", str(tmp_path))
    shm_name = f"smg-epd-tp2-{os.getpid()}"
    shm_path = tmp_path / shm_name
    payload = b"0123456789abcdef"
    shm_path.write_bytes(payload)
    mm = epd_encoder._open_shm_mmap(shm_name, len(payload))
    try:
        assert bytes(mm) == payload
        assert shm_path.exists(), "tp_size=2 must not unlink SHM immediately after mmap"
    finally:
        mm.close()

    # cached_compute_direct_embedding also resolves TP=2 and bypasses _smg_item_cache.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    called = []

    async def fake_original(enc, ctx, *, keep_on_gpu=False):
        called.append((enc, ctx, keep_on_gpu))
        return "native-tp2-result"

    ctx = SimpleNamespace(
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=1,
        preprocess_result=SimpleNamespace(_smg_item_keys=[b"k" * 32], token_counts=[4]),
    )
    result = asyncio.run(
        epd_encoder.cached_compute_direct_embedding(fake_original, encoder, ctx, keep_on_gpu=True)
    )
    assert result == "native-tp2-result"
    assert len(called) == 1
    assert getattr(encoder, "_smg_item_cache", None) is None


def test_stable_identity_namespace_uses_model_dtype_not_mm_dtype(monkeypatch):
    monkeypatch.setenv("SMG_SGLANG_MM_DTYPE", "float32")
    enc_a = SimpleNamespace(
        model_type="qwen3_vl",
        model_config=SimpleNamespace(dtype="bfloat16", revision="r1", hf_config=None),
    )
    ns_a = epd_encoder._build_stable_identity_namespace(enc_a, "smg-image-grid-v1")
    monkeypatch.setenv("SMG_SGLANG_MM_DTYPE", "float16")
    ns_b = epd_encoder._build_stable_identity_namespace(enc_a, "smg-image-grid-v1")
    assert ns_a == ns_b


@pytest.mark.asyncio
async def test_serve_uses_mm_dtype_mm_max_inflight_and_zmq_socket_dir(monkeypatch, tmp_path):
    from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
    from smg_grpc_servicer.sglang import model_artifacts

    captured = {}

    class FakeServer:
        def __init__(self, cfg_json, proc_opts, tok_dir, max_art_bytes):
            captured["config"] = json.loads(cfg_json)
            captured["processor_options"] = dict(proc_opts)
            captured["max_artifact_bytes"] = max_art_bytes

        def reserve_cpu_bytes(self, size):
            raise AssertionError("fake backend has no active requests")

        def drain(self):
            pass

        def active(self):
            return 0

        def running(self):
            return True

        def last_error(self):
            return None

        def stop(self, timeout):
            pass

    backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
            model_config=SimpleNamespace(
                hidden_size=4096,
                hf_config=SimpleNamespace(
                    model_type="qwen3_vl",
                    vision_config={
                        "patch_size": 16,
                        "temporal_patch_size": 2,
                        "spatial_merge_size": 2,
                        "in_chans": 3,
                    },
                ),
            ),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
        ),
        scheduler=SimpleNamespace(max_batch_size=8),
        tp_processes=[],
        start=lambda: None,
        stop=lambda: asyncio.sleep(0),
    )

    monkeypatch.setitem(sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=FakeServer))
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda args, max_active: backend)
    monkeypatch.setattr(epd_encoder, "serve_native", lambda cfg, b, reserve_cpu: asyncio.sleep(0))

    socket_root = tmp_path / "epd-sockets"
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(socket_root))
    monkeypatch.setenv("SMG_SGLANG_MM_DTYPE", "float32")
    monkeypatch.setenv("SMG_SGLANG_MM_MAX_INFLIGHT", "12")
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "0")
    from smg_grpc_servicer.sglang import mm_defaults

    for name in (env for spec in mm_defaults._FETCH_OPTION_SPECS for env in spec[1:3]):
        monkeypatch.delenv(name, raising=False)

    args = SimpleNamespace(model_path="m", served_model_name=None, host="127.0.0.1", port=30000)
    config = dict(
        max_active=256,
        max_context_bytes=epd_launcher.MAX_CONTEXT_BYTES,
        max_control_bytes=256 * 1024**2,
        max_artifact_bytes=388 * 1024**2,
        max_receivers=8,
        embedding_dtype="bfloat16",
        embedding_backend="mooncake",
        processor_options={"model_id": "m"},
        shutdown_timeout_seconds=30.0,
    )
    await epd_launcher.serve(config, args)

    assert captured["processor_options"]["encoder_dtype"] == "float32"
    assert captured["processor_options"]["max_inflight"] == 12
    assert captured["processor_options"]["fetch_timeout_ms"] == 10_000
    assert captured["processor_options"]["video_fetch_timeout_ms"] == 30_000
    assert captured["processor_options"]["fetch_max_retries"] == 0
    assert captured["processor_options"]["fetch_initial_backoff_ms"] == 50
    assert captured["processor_options"]["fetch_max_backoff_ms"] == 5_000
    assert captured["config"]["max_cpu"] == 12
    assert captured["max_artifact_bytes"] == captured["config"]["max_cpu_work_bytes"]
    assert captured["config"]["native_commands"].startswith(f"ipc://{socket_root}/smg-encoder-")
    assert captured["config"]["native_events"].startswith(f"ipc://{socket_root}/smg-encoder-")
    # TemporaryDirectory cleans up the per-run subdir while socket_root stays created.
    assert socket_root.is_dir()
    assert list(socket_root.iterdir()) == []

    # Invalid SMG_SGLANG_MM_DTYPE is rejected before server bind.
    monkeypatch.setenv("SMG_SGLANG_MM_DTYPE", "fp8")
    with pytest.raises(ValueError, match="SMG_SGLANG_MM_DTYPE"):
        await epd_launcher.serve(dict(config, processor_options={"model_id": "m"}), args)

    # Regular file as SMG_ZMQ_SOCKET_DIR raises ServicerConfigError.
    monkeypatch.delenv("SMG_SGLANG_MM_DTYPE")
    bad_socket_path = tmp_path / "not-a-dir"
    bad_socket_path.write_text("x")
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(bad_socket_path))
    with pytest.raises(ServicerConfigError, match="SMG_ZMQ_SOCKET_DIR"):
        await epd_launcher.serve(dict(config, processor_options={"model_id": "m"}), args)


def test_run_server_uses_zmq_socket_dir_and_clears_stale_events_for_decode(monkeypatch, tmp_path):
    from smg_grpc_servicer.sglang import rust

    seen = []

    class FakeLauncher:
        def __init__(self, cfg):
            self.cfg = cfg

        async def serve(self, args):
            seen.append(
                (
                    self.cfg["role"],
                    self.cfg["metadata_endpoint"],
                    os.environ.get(epd_plugin.EVENTS_ENV),
                )
            )
            return 0

    monkeypatch.setattr(rust, "resolve_servicer_impl", lambda args: "rust")
    monkeypatch.setattr(epd_launcher, "launcher", FakeLauncher)
    monkeypatch.setattr(epd_plugin, "load_role_hooks", lambda: None)

    socket_root = tmp_path / "pd-sockets"
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(socket_root))
    # Record unset variables so teardown restores direct launcher writes.
    for name in (epd_plugin.ROLE_ENV, epd_plugin.EVENTS_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    args = SimpleNamespace(
        encoder_only=False,
        disaggregation_mode="prefill",
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        tp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="10.0.0.1",
        port=30000,
        dtype="bfloat16",
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="model",
    )
    with pytest.raises(SystemExit) as exc:
        epd_launcher.run_server(args)
    assert exc.value.code == 0
    role, endpoint, env_ep = seen[-1]
    assert role == "prefill"
    assert endpoint.startswith(f"ipc://{socket_root}/smg-managed-")
    assert env_ep == endpoint
    assert list(socket_root.iterdir()) == []

    # Decode clears any stale EVENTS_ENV left in the environment.
    args.disaggregation_mode = "decode"
    with pytest.raises(SystemExit) as exc:
        epd_launcher.run_server(args)
    assert exc.value.code == 0
    assert seen[-1] == ("decode", None, None)


def test_available_memory_and_context_bytes_cgroup_v2_v1_and_host_fallback(monkeypatch, tmp_path):
    gib = 1024**3
    v2_path = tmp_path / "memory.max"
    v1_path = tmp_path / "memory.limit_in_bytes"
    meminfo_path = tmp_path / "meminfo"

    monkeypatch.setattr(epd_launcher, "_CGROUP_V2_MEMORY_MAX", v2_path)
    monkeypatch.setattr(epd_launcher, "_CGROUP_V1_MEMORY_LIMIT", v1_path)
    monkeypatch.setattr(epd_launcher, "_PROC_MEMINFO", meminfo_path)
    monkeypatch.setattr(epd_launcher, "_host_memory_bytes", lambda: 1024 * gib)

    # 1. cgroup v2 explicit limit (e.g. GLM-5.4 8e4p2d 928 GiB pod).
    v2_path.write_text(f"{928 * gib}\n")
    assert epd_launcher.available_memory_bytes() == 928 * gib
    assert epd_launcher.resolve_max_context_bytes() == 464 * gib

    # Small container limit never exceeds container RAM.
    v2_path.write_text(f"{16 * gib}\n")
    assert epd_launcher.available_memory_bytes() == 16 * gib
    assert epd_launcher.resolve_max_context_bytes() == 8 * gib

    # cgroup v2 limit larger than physical host RAM is capped at host RAM.
    v2_path.write_text(f"{2048 * gib}\n")
    assert epd_launcher.available_memory_bytes() == 1024 * gib
    assert epd_launcher.resolve_max_context_bytes() == 512 * gib

    # 2. cgroup v2 "max" (e.g. GLM-5.4 8e1p1d) falls back to host RAM even if a v1 file exists.
    v2_path.write_text("max\n")
    v1_path.write_text(f"{64 * gib}\n")
    assert epd_launcher.available_memory_bytes() == 1024 * gib
    assert epd_launcher.resolve_max_context_bytes() == 512 * gib

    # Malformed or non-positive cgroup v2 value falls back to host RAM.
    for bad_v2 in ("", "0\n", "-100\n", "not-a-number\n"):
        v2_path.write_text(bad_v2)
        assert epd_launcher.available_memory_bytes() == 1024 * gib

    # 3. cgroup v1 fallback when cgroup v2 file is absent.
    v2_path.unlink()
    v1_path.write_text(f"{128 * gib}\n")
    assert epd_launcher.available_memory_bytes() == 128 * gib
    assert epd_launcher.resolve_max_context_bytes() == 64 * gib

    # cgroup v1 unlimited sentinel (~2^63-4096) falls back to host RAM.
    v1_path.write_text(f"{(1 << 63) - 4096}\n")
    assert epd_launcher.available_memory_bytes() == 1024 * gib

    # cgroup v1 limit larger than host RAM is capped at host RAM.
    v1_path.write_text(f"{2048 * gib}\n")
    assert epd_launcher.available_memory_bytes() == 1024 * gib

    # 4. Neither cgroup file present -> falls back to host RAM via /proc/meminfo when sysconf fails.
    v1_path.unlink()
    monkeypatch.undo()
    monkeypatch.setattr(epd_launcher, "_CGROUP_V2_MEMORY_MAX", v2_path)
    monkeypatch.setattr(epd_launcher, "_CGROUP_V1_MEMORY_LIMIT", v1_path)
    monkeypatch.setattr(epd_launcher, "_PROC_MEMINFO", meminfo_path)

    def broken_sysconf(_name):
        raise OSError("unavailable")

    monkeypatch.setattr(os, "sysconf", broken_sysconf)
    meminfo_path.write_text("MemTotal:       67108864 kB\nMemFree:        1024 kB\n")
    assert epd_launcher.available_memory_bytes() == 64 * gib
    assert epd_launcher.resolve_max_context_bytes() == 32 * gib

    # 5. Ultimate fallback to MAX_CONTEXT_BYTES (48 GiB) when all detection fails.
    meminfo_path.unlink()
    assert epd_launcher.available_memory_bytes() is None
    assert epd_launcher.resolve_max_context_bytes() == epd_launcher.MAX_CONTEXT_BYTES


@pytest.mark.asyncio
async def test_serve_reserves_cpu_bytes_independent_of_context_length(monkeypatch, tmp_path):
    from smg_grpc_servicer.sglang import model_artifacts

    gib = 1024**3
    captured = {}

    class FakeServer:
        def __init__(self, cfg_json, proc_opts, tok_dir, max_art_bytes):
            captured["config"] = json.loads(cfg_json)
            captured["max_artifact_bytes"] = max_art_bytes

        def reserve_cpu_bytes(self, size):
            raise AssertionError("fake backend has no active requests")

        def drain(self):
            pass

        def active(self):
            return 0

        def running(self):
            return True

        def last_error(self):
            return None

        def stop(self, timeout):
            pass

    monkeypatch.setitem(sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=FakeServer))
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "serve_native", lambda cfg, b, reserve_cpu: asyncio.sleep(0))
    monkeypatch.delenv("SMG_SGLANG_MM_DTYPE", raising=False)
    monkeypatch.delenv("SMG_SGLANG_MM_MAX_INFLIGHT", raising=False)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "sockets"))

    async def run_case(ram_gib, cli_ctx):
        monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: ram_gib * gib)
        backend = SimpleNamespace(
            encoder=SimpleNamespace(
                _smg_item_cache_budget_bytes=gib,
                preprocessor=SimpleNamespace(
                    max_artifact_bytes=epd_launcher.resolve_max_context_bytes()
                ),
                model_config=SimpleNamespace(
                    context_len=1_013_760,
                    hf_config=SimpleNamespace(model_type="glm5_next"),
                ),
                model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
            ),
            scheduler=SimpleNamespace(max_batch_size=8),
            tp_processes=[],
            start=lambda: None,
            stop=lambda: asyncio.sleep(0),
        )
        monkeypatch.setattr(epd_encoder, "launch_runtime", lambda args, max_active: backend)
        args = SimpleNamespace(
            nnodes=1,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            tp_size=1,
            enable_unified_memory=False,
            revision="glm54-rev",
            host="127.0.0.1",
            port=30000,
            dtype="bfloat16",
            disaggregation_transfer_backend="mooncake",
            encoder_transfer_backend="mooncake",
            disaggregation_bootstrap_port=8998,
            model_path="m",
            served_model_name=None,
            context_length=cli_ctx,
        )
        config = epd_launcher.complete(args, "encoder")
        await epd_launcher.serve(config, args)
        return dict(captured["config"]), captured["max_artifact_bytes"]

    for ram_gib in (32, 128, 928):
        for cli_context in (None, 1_048_576):
            config, artifact_bytes = await run_case(ram_gib, cli_context)
            assert config["max_context_bytes"] == ram_gib * gib // 2
            assert config["execution_capacity"] == 8
            assert config["item_cache_bytes"] == gib
            assert artifact_bytes == config["max_cpu_work_bytes"]
            assert artifact_bytes == (
                config["max_context_bytes"] - config["max_queued_control_bytes"] - gib
            )


@pytest.mark.parametrize(
    ("transfer_backend", "initial_send_timeout", "initial_sweep_timeout", "expected_sweep_timeout"),
    [
        ("mooncake", 15.0, 15.0, epd_encoder.ABANDONED_TTL_SECONDS),
        ("mooncake", 15.0, 180.0, 180.0),
        ("zmq_to_scheduler", 180.0, 180.0, 180.0),
        ("zmq_to_scheduler", 15.0, 15.0, epd_encoder.ABANDONED_TTL_SECONDS),
    ],
)
def test_launch_runtime_decouples_meta_registry_sweep_timeout_from_send_timeout(
    monkeypatch,
    transfer_backend,
    initial_send_timeout,
    initial_sweep_timeout,
    expected_sweep_timeout,
):
    """launch_runtime raises meta_registry.sweep_timeout >= 125s without altering send_timeout."""
    meta_registry = SimpleNamespace(sweep_timeout=initial_sweep_timeout)
    server_mod = SimpleNamespace(meta_registry=meta_registry)
    published = []
    seen_targets = []
    original_launch_encoder = object()

    def fake_launch_local_runtime(server_args):
        seen_targets.append(runtime_mod.launch_encoder)
        # Mimic MMEncoder.__init__ writing sweep_timeout before launch_local_runtime returns.
        meta_registry.sweep_timeout = initial_sweep_timeout
        return SimpleNamespace(
            encoder=SimpleNamespace(
                transfer_backend=transfer_backend,
                send_timeout=initial_send_timeout,
            ),
            scheduler=SimpleNamespace(),
        )

    runtime_mod = SimpleNamespace(
        launch_encoder=original_launch_encoder,
        launch_local_runtime=fake_launch_local_runtime,
    )
    encoder_pkg = SimpleNamespace(runtime=runtime_mod, server=server_mod)
    runtime_context_mod = SimpleNamespace(
        publish=lambda args, role=None: published.append((args, role))
    )
    for name, mod in (
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.runtime_context", runtime_context_mod),
        ("sglang.srt.disaggregation", SimpleNamespace(encoder=encoder_pkg)),
        ("sglang.srt.disaggregation.encoder", encoder_pkg),
        ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    server_args = SimpleNamespace(dp_size=1, nnodes=1)
    backend = epd_encoder.launch_runtime(server_args, max_active=8)

    assert published == [(server_args, "encoder")]
    assert seen_targets == [epd_encoder.launch_managed_rank]
    assert runtime_mod.launch_encoder is original_launch_encoder
    assert backend.scheduler.pending_queue.maxsize == 8
    assert backend.encoder.send_timeout == initial_send_timeout
    assert meta_registry.sweep_timeout == expected_sweep_timeout


@pytest.mark.parametrize("bad_value", [None, "15", True, False, float("nan"), -5.0, float("-inf")])
def test_configure_meta_registry_sweep_timeout_normalizes_invalid_values(monkeypatch, bad_value):
    meta_registry = SimpleNamespace(sweep_timeout=bad_value)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.server",
        SimpleNamespace(meta_registry=meta_registry),
    )
    assert epd_encoder._configure_meta_registry_sweep_timeout() == epd_encoder.ABANDONED_TTL_SECONDS
    assert meta_registry.sweep_timeout == epd_encoder.ABANDONED_TTL_SECONDS


def test_configure_meta_registry_sweep_timeout_edge_cases(monkeypatch):
    # Positive infinity stays untouched (never shrunk).
    inf_registry = SimpleNamespace(sweep_timeout=float("inf"))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.server",
        SimpleNamespace(meta_registry=inf_registry),
    )
    assert epd_encoder._configure_meta_registry_sweep_timeout() == float("inf")
    assert inf_registry.sweep_timeout == float("inf")

    # Missing sweep_timeout attribute is a clean no-op without adding a bogus attribute.
    no_attr_registry = SimpleNamespace()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.server",
        SimpleNamespace(meta_registry=no_attr_registry),
    )
    assert epd_encoder._configure_meta_registry_sweep_timeout() is None
    assert not hasattr(no_attr_registry, "sweep_timeout")

    # None meta_registry is a clean no-op.
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.server",
        SimpleNamespace(meta_registry=None),
    )
    assert epd_encoder._configure_meta_registry_sweep_timeout() is None

    # Missing server module is a clean no-op.
    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.encoder.server", None)
    assert epd_encoder._configure_meta_registry_sweep_timeout() is None


def test_reuse_materialized_feature_hashes_v0521_and_0523_compat():
    """Verify reuse_materialized_feature_hashes supports both sglang v0.5.21 and 0.5.23+ signatures."""
    from smg_grpc_servicer.sglang import epd_plugin

    calls = []

    def original_0523(encoder, mm_feature, preprocess_result, modality):
        calls.append(("0523", mm_feature, preprocess_result, modality))
        return ["orig-0523"]

    def original_v0521(encoder, mm_feature, grid_thw, modality, mm_inputs=None):
        calls.append(("v0521", mm_feature, grid_thw, modality, mm_inputs))
        return ["orig-v0521"]

    # sglang 0.5.23+ 3-arg signature with _smg_item_keys -> fast path reuses Rust keys.
    preproc = SimpleNamespace(_smg_item_keys=[b"k1", b"k2"], grid_thw=[[1, 2, 2], [1, 2, 2]])
    assert epd_plugin.reuse_materialized_feature_hashes(
        original_0523, object(), "feat", preproc, "IMAGE"
    ) == [b"k1", b"k2"]
    assert calls == []

    # sglang v0.5.21 4-arg signature (positional mm_inputs=None) -> clean fallback, no TypeError.
    grid = [[1, 2, 2]]
    assert epd_plugin.reuse_materialized_feature_hashes(
        original_v0521, object(), "feat", grid, "IMAGE", None
    ) == ["orig-v0521"]
    assert len(calls) == 1 and calls[0][0] == "v0521"

    # sglang v0.5.21 4-arg signature (keyword mm_inputs with _smg_item_keys) -> fast path.
    assert epd_plugin.reuse_materialized_feature_hashes(
        original_v0521, object(), "feat", grid, "IMAGE", mm_inputs={"_smg_item_keys": [b"kv21"]}
    ) == [b"kv21"]

    # install_bridge on v0.5.21 MMEncoder lacking cache_namespace succeeds cleanly.
    encoder = SimpleNamespace(
        preprocessor=SimpleNamespace(
            process_batch_mm_items=lambda *a, **kw: None,
            get_num_patches=lambda *a, **kw: 1,
            supports_modality=lambda *a, **kw: True,
            preproc_executor=SimpleNamespace(submit=lambda *a, **kw: None),
        ),
        tp_size=1,
        rank=0,
    )
    epd_encoder.install_bridge(encoder, "smg-image-grid-v1", 1024 * 1024)
    assert not hasattr(encoder, "cache_namespace")
    assert isinstance(encoder.preprocessor, epd_encoder.RustPreprocessorBridge)


@pytest.mark.asyncio
async def test_native_staging_charges_host_tensors_and_preserves_owned_storage():
    """Mooncake uses no GPU byte quota and ZMQ keeps each CPU slice independently owned."""
    torch = pytest.importorskip("torch")
    reservations = []
    published = []

    def reserve_cpu(size):
        reservations.append(size)
        return object()

    encoder = SimpleNamespace(
        transfer_backend="mooncake",
        _embedding_dims={"image": 6144},
        _element_size=2,
        _stage_embedding_batch=published.extend,
        tp_size=2,
    )
    backend = SimpleNamespace(encoder=encoder, scheduler=SimpleNamespace())
    owner = epd_encoder.NativeEncoder({}, backend, reserve_cpu)
    assert owner._reserve_cpu_staging("image", 398650, None) is None
    assert reservations == []

    old_cache_entry = torch.zeros((2, 32))
    pinned = {"pinned_embeddings": [old_cache_entry, old_cache_entry]}
    owner._reserve_cpu_staging("image", 398650, pinned)
    assert reservations == [old_cache_entry.nbytes]

    encoder.transfer_backend = "zmq_to_scheduler"
    owner = epd_encoder.NativeEncoder({}, backend, reserve_cpu)
    lease = owner._reserve_cpu_staging("image", 9, None)
    assert reservations[-1] == 9 * 6144 * 2 * 3
    backing = torch.zeros((8, 32))
    entry = epd_encoder.NativeEntry(time.monotonic() + 1, "r", prefill_host="127.0.0.1")
    entry.staging_memory = lease
    owner.entries["r"] = entry
    item = SimpleNamespace(req_id="r", embedding=backing[2:4])
    encoder._stage_embedding_batch([item])
    assert published == [item]
    assert item.embedding.untyped_storage().nbytes() == item.embedding.nbytes
    assert item.embedding._smg_staging_memory is lease


@pytest.mark.asyncio
async def test_cached_compute_direct_embedding_raises_on_pinned_miss_shape_mismatch(monkeypatch):
    """Mismatched miss embedding rows on a partial-pixel pinned batch must raise, not fall back."""

    class _NoopCtx:
        def __enter__(self):
            return None

        def __exit__(self, *_exc):
            return False

    class _FakeTensor:
        def __init__(self, rows, cols):
            self.shape = (rows, cols)

        def cpu(self):
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=lambda: _NoopCtx()))
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "64")

    preproc = SimpleNamespace(
        token_counts=[4, 6],
        _smg_item_keys=[b"k0", b"k1"],
        _smg_pinned_embeddings=[object(), None],
        mm_inputs={},
        grid_thw=None,
    )
    ctx = SimpleNamespace(
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=2,
        preprocess_result=preproc,
        mm_feature=None,
        get_feature_fn=lambda _items: _FakeTensor(3, 8),  # expected 6 rows for miss idx 1
    )
    encoder = SimpleNamespace(
        tp_size=1,
        _build_model_mm_items=lambda *_a: ["miss-item"],
    )
    called = []

    async def original(*_a, **_kw):
        called.append(True)
        return "should-not-run"

    with pytest.raises(ValueError, match="miss embedding token count mismatch"):
        await epd_encoder.cached_compute_direct_embedding(original, encoder, ctx)
    assert not called


def test_encoder_item_cache_budget_is_cached_on_encoder(monkeypatch):
    """Hot-path budget lookup resolves available_memory_bytes once per encoder, not per request."""
    monkeypatch.delenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", raising=False)
    monkeypatch.delenv("SGLANG_VLM_CACHE_SIZE_MB", raising=False)
    calls = []

    def fake_avail():
        calls.append(1)
        return 64 * 1024**3

    monkeypatch.setattr(epd_launcher, "available_memory_bytes", fake_avail)
    encoder = SimpleNamespace(tp_size=1)
    first = epd_encoder._encoder_item_cache_budget_bytes(encoder)
    second = epd_encoder._encoder_item_cache_budget_bytes(encoder)
    third = epd_encoder._encoder_item_cache_budget_bytes(encoder)
    assert first == second == third == 4 * 1024**3
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_serve_does_not_reserve_item_cache_bytes_when_tp_gt_1(monkeypatch):
    """tp_size > 1 must not reserve per-item cache RAM since the cache is only built at tp_size == 1."""
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "1024")
    captured = {}

    class _FakeServer:
        def reserve_cpu_bytes(self, size):
            raise AssertionError("fake backend has no active requests")

        def __init__(self, cfg_json, *_a):
            captured.update(json.loads(cfg_json))

        def drain(self):
            pass

        def active(self):
            return 0

        def running(self):
            return True

        def last_error(self):
            return None

        def stop(self, _timeout):
            pass

    async def fake_stop():
        return None

    fake_backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            preprocessor=SimpleNamespace(max_artifact_bytes=1),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
            model_config=SimpleNamespace(
                hidden_size=4096,
                context_len=32768,
                hf_config=SimpleNamespace(model_type="qwen3_vl", vision_config={"patch_size": 16}),
            ),
            _embedding_dims={"image": 4096},
            _element_size=2,
        ),
        scheduler=SimpleNamespace(max_batch_size=8),
        tp_processes=[],
        start=lambda: None,
        stop=fake_stop,
    )
    monkeypatch.setitem(
        sys.modules,
        "smg",
        SimpleNamespace(smg_rs=SimpleNamespace(ManagedEncoderServer=_FakeServer)),
    )
    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_FakeServer)
    )
    monkeypatch.setattr(
        "smg_grpc_servicer.sglang.model_artifacts.encoder_artifact_dirs",
        lambda _args: ("/tmp/m", "/tmp/t"),
    )
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda *_a, **_kw: fake_backend)

    async def fake_serve_native(*_a, **_kw):
        return None

    monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
    monkeypatch.setattr(epd_launcher, "resolve_max_context_bytes", lambda: 64 * 1024**3)

    cfg = {
        "max_active": 8,
        "max_control_bytes": 64 * 1024**2,
        "max_receivers": 4,
        "embedding_backend": "mooncake",
        "embedding_dtype": "bfloat16",
        "processor_options": {},
        "shutdown_timeout_seconds": 1.0,
    }
    args = SimpleNamespace(
        model_path="m", served_model_name=None, host="127.0.0.1", port=30000, tp_size=2
    )
    await epd_launcher.serve(cfg, args)
    assert captured["item_cache_bytes"] == 0


@pytest.mark.asyncio
async def test_finish_cleans_shm_and_preserves_pending_evictions_on_release_failure(
    monkeypatch, tmp_path
):
    """A failed release still unlinks pixels and preserves pending cache evictions."""
    server_mod = SimpleNamespace(meta_registry=SimpleNamespace())
    encoder_pkg = SimpleNamespace(server=server_mod)
    for name, mod in (
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.disaggregation", SimpleNamespace(encoder=encoder_pkg)),
        ("sglang.srt.disaggregation.encoder", encoder_pkg),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    cache = epd_encoder.PerItemEmbeddingCache(max_bytes=16)
    cache._pending_evictions.append("deadbeef")

    class _FailingReleaseEncoder(_FakeEncoder):
        def __init__(self):
            super().__init__()
            self._smg_item_cache = cache

        async def release_request(self, rid):
            raise RuntimeError("release boom")

    owner = epd_encoder.NativeEncoder(
        {"max_receivers": 4},
        SimpleNamespace(encoder=_FailingReleaseEncoder(), scheduler=SimpleNamespace()),
    )
    monkeypatch.setattr(epd_encoder, "_EPD_SHM_DIR", str(tmp_path))
    shm_path = tmp_path / "smg-epd-release-failure"
    shm_path.write_bytes(b"pixels")
    entry = epd_encoder.NativeEntry(
        time.monotonic() + 10.0, "r-fail", "127.0.0.1", part_idx=0, shm_name=shm_path.name
    )
    owner.entries["r-fail"] = entry
    receipt = await owner._finish(entry, None)
    assert receipt["released"] is False
    assert not shm_path.exists()
    assert cache.drain_evictions() == ["deadbeef"]


@pytest.mark.asyncio
async def test_epd_launcher_forwards_fetch_options_in_complete_and_serve(monkeypatch, tmp_path):
    """Managed encoder forwards all five media fetch options via complete() and serve()."""
    from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
    from smg_grpc_servicer.sglang import mm_defaults, model_artifacts

    for name in (env for spec in mm_defaults._FETCH_OPTION_SPECS for env in spec[1:3]):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "25000")
    monkeypatch.setenv("SMG_MM_VIDEO_FETCH_TIMEOUT_MS", "90000")
    monkeypatch.setenv("SMG_SGLANG_MM_FETCH_MAX_RETRIES", "4")
    monkeypatch.setenv("SMG_MM_FETCH_INITIAL_BACKOFF_MS", "120")
    monkeypatch.setenv("SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS", "4000")

    args = SimpleNamespace(
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        tp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="127.0.0.1",
        port=30000,
        dtype="bfloat16",
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="m",
        served_model_name=None,
        limit_mm_data_per_request='{"image": 8}',
    )
    cfg = epd_launcher.complete(args, "encoder")
    expected_fetch = {
        "fetch_timeout_ms": 25_000,
        "video_fetch_timeout_ms": 90_000,
        "fetch_max_retries": 4,
        "fetch_initial_backoff_ms": 120,
        "fetch_max_backoff_ms": 4_000,
    }
    for key, val in expected_fetch.items():
        assert cfg["processor_options"][key] == val

    captured = {}

    class FakeServer:
        def __init__(self, cfg_json, proc_opts, tok_dir, max_art_bytes):
            captured["processor_options"] = dict(proc_opts)

        def reserve_cpu_bytes(self, size):
            raise AssertionError("unused")

        def drain(self):
            pass

        def active(self):
            return 0

        def running(self):
            return True

        def last_error(self):
            return None

        def stop(self, timeout):
            pass

    backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
            model_config=SimpleNamespace(
                hidden_size=4096,
                hf_config=SimpleNamespace(model_type="qwen3_vl", vision_config={}),
            ),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
        ),
        scheduler=SimpleNamespace(max_batch_size=8),
        tp_processes=[],
        start=lambda: None,
        stop=lambda: asyncio.sleep(0),
    )

    monkeypatch.setitem(sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=FakeServer))
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _args, _max_active: backend)
    monkeypatch.setattr(epd_encoder, "serve_native", lambda _cfg, _b, _res: asyncio.sleep(0))
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-fetch-sockets"))

    # Direct serve() call with minimal processor_options resolves fetch options from env.
    direct_config = dict(cfg, processor_options={"model_id": "m"})
    await epd_launcher.serve(direct_config, args)
    for key, val in expected_fetch.items():
        assert captured["processor_options"][key] == val

    # Pre-populated processor_options from complete() are preserved even if env changes later.
    monkeypatch.setenv("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "99999")
    await epd_launcher.serve(dict(cfg, processor_options=dict(cfg["processor_options"])), args)
    assert captured["processor_options"]["fetch_timeout_ms"] == 25_000

    # Invalid fetch env fails fast before resolving artifacts or launching runtime.
    monkeypatch.setenv("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "0")
    with pytest.raises(ServicerConfigError, match="SMG_SGLANG_MM_FETCH_TIMEOUT_MS"):
        epd_launcher.complete(args, "encoder")

    def fail_if_artifacts(_args):
        raise AssertionError("encoder_artifact_dirs must not run on invalid fetch options")

    def fail_if_launched(_args, _max_active):
        raise AssertionError("launch_runtime must not run on invalid fetch options")

    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", fail_if_artifacts)
    monkeypatch.setattr(epd_encoder, "launch_runtime", fail_if_launched)
    with pytest.raises(ServicerConfigError, match="SMG_SGLANG_MM_FETCH_TIMEOUT_MS"):
        await epd_launcher.serve(dict(cfg, processor_options={"model_id": "m"}), args)

    # Partial processor_options override whose backoff conflicts with filled max_backoff fails fast.
    monkeypatch.setenv("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "25000")
    with pytest.raises(
        ServicerConfigError,
        match=r"SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS \(4000\) must be >= fetch_initial_backoff_ms \(6000\)",
    ):
        await epd_launcher.serve(
            dict(cfg, processor_options={"model_id": "m", "fetch_initial_backoff_ms": 6000}),
            args,
        )

    # Invalid pre-populated processor_options values fail fast before launching runtime.
    for bad_opts, match in (
        ({"model_id": "m", "fetch_timeout_ms": 0}, "fetch_timeout_ms"),
        ({"model_id": "m", "video_fetch_timeout_ms": True}, "video_fetch_timeout_ms"),
        ({"model_id": "m", "fetch_max_retries": 1 << 32}, "fetch_max_retries"),
        ({"model_id": "m", "fetch_max_backoff_ms": "5000"}, "fetch_max_backoff_ms"),
    ):
        with pytest.raises(ServicerConfigError, match=match):
            await epd_launcher.serve(dict(cfg, processor_options=bad_opts), args)

    # Valid partial override merges with env before checking backoff bounds.
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _args, _max_active: backend)
    monkeypatch.setenv("SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS", "6000")
    monkeypatch.delenv("SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS", raising=False)
    monkeypatch.delenv("SMG_MM_FETCH_MAX_BACKOFF_MS", raising=False)
    await epd_launcher.serve(
        dict(cfg, processor_options={"model_id": "m", "fetch_max_backoff_ms": 10_000}),
        args,
    )
    assert captured["processor_options"]["fetch_initial_backoff_ms"] == 6_000
    assert captured["processor_options"]["fetch_max_backoff_ms"] == 10_000


@pytest.mark.asyncio
async def test_warmup_encoder_runs_health_prefixed_forward_and_releases_state(monkeypatch):
    """Managed encoder warmup preprocesses via Rust, materializes through the bridge, and releases state."""
    from smg_grpc_servicer.sglang.warmup import WARMUP_IMAGE_PNG_BASE64
    from smg_grpc_servicer.warmup import WarmupSetting

    class FakePending:
        def __init__(self, request, loop, *, observe_queue_wait=True):
            self.request = request
            self.future = loop.create_future()
            self.observe_queue_wait = observe_queue_wait

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.runtime",
        SimpleNamespace(PendingRequest=FakePending),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.constants",
        SimpleNamespace(HEALTH_CHECK_RID_PREFIX="HEALTH_CHECK"),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )

    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:

        class _MiniTensor:
            def __init__(self, data, dtype, shape):
                self.data = data
                self.dtype = dtype
                self.shape = tuple(shape)
                self.ndim = len(self.shape)

            def reshape(self, shape):
                return _MiniTensor(self.data, self.dtype, shape)

            def __len__(self):
                return self.shape[0]

        def _fake_frombuffer(buf, *, dtype, count, offset=0):
            return _MiniTensor(bytes(buf[offset : offset + count * 4]), dtype, (count,))

        def _fake_tensor(rows, *, dtype):
            shape = (len(rows), len(rows[0])) if rows else (0,)
            return _MiniTensor(rows, dtype, shape)

        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(
                float32="float32",
                float16="float16",
                bfloat16="bfloat16",
                int64="int64",
                frombuffer=_fake_frombuffer,
                tensor=_fake_tensor,
            ),
        )

    events = []
    seen_prepare = []
    seen_requests = []
    materialized = []
    released_artifacts = []
    pixel_bytes = struct.pack("4f", 1.0, 2.0, 3.0, 4.0)

    class FakePrepared:
        def __init__(self, artifact_v2, inline_pixels):
            self.artifact_v2_json = json.dumps(artifact_v2)
            self.inline_pixels = inline_pixels
            self.legacy_proto = None
            self.embedding_tokens = 4

        def release(self):
            released_artifacts.append(True)

    class FakeServer:
        def prepare_warmup_image(self, image_url, timeout):
            seen_prepare.append((image_url, timeout))
            return FakePrepared(
                {
                    "kind": "compact",
                    "shm_name": None,
                    "shm_nbytes": 0,
                    "batches": [
                        {
                            "pixel_dtype": "float32",
                            "pixel_shape": [4, 1],
                            "pixel_offset": 0,
                            "pixel_nbytes": len(pixel_bytes),
                            "grid_thw": [[1, 2, 2]],
                            "placeholder_lengths": [4],
                            "item_hashes": ["aa" * 32],
                        }
                    ],
                },
                pixel_bytes,
            )

    identities = {}
    stable_ns = epd_encoder._build_stable_identity_namespace(
        SimpleNamespace(model_type="qwen3_vl", _embedding_dtype="bfloat16"),
        "smg-image-grid-v1",
    )
    bridge = epd_encoder.RustPreprocessorBridge(
        None,
        4096,
        stable_identity_ns=stable_ns,
        identity_sink=identities,
        tp_size=1,
    )

    class FakeEncoder:
        _smg_req_item_identities = identities

        async def abandon_request(self, rid):
            events.append(("abandon", rid))

        async def release_request(self, rid):
            events.append(("release", rid))

        def clear_abandoned_request(self, rid):
            events.append(("clear_abandoned", rid))

    queue = asyncio.Queue()

    async def worker():
        pending = await queue.get()
        assert pending.observe_queue_wait is False
        seen_requests.append(dict(pending.request))
        result, counts = bridge._materialize_batch([pending.request], SimpleNamespace(name="IMAGE"))
        materialized.append((result, counts, list(identities.get(pending.request["req_id"], ()))))
        pending.future.set_result((16, 4, 2, None, None))

    worker_task = asyncio.create_task(worker())
    backend = SimpleNamespace(encoder=FakeEncoder(), scheduler=SimpleNamespace(pending_queue=queue))
    pending_tasks = set()

    ok = await epd_encoder.warmup_encoder(
        backend, FakeServer(), WarmupSetting(True, "full", 30.0), pending_tasks
    )
    await worker_task

    assert ok is True
    assert not pending_tasks
    assert len(seen_prepare) == 1
    assert seen_prepare[0][0] == f"data:image/png;base64,{WARMUP_IMAGE_PNG_BASE64}"
    assert 0 < seen_prepare[0][1] <= 30.0

    assert len(seen_requests) == 1
    req = seen_requests[0]
    assert req["req_id"].startswith("HEALTH_CHECK")
    assert req["num_parts"] == 1
    assert req["part_idx"] == 0
    assert req["modality"] == "image"
    art_v2 = req["mm_items"][0][epd_encoder.ARTIFACT_V2_KEY]
    assert art_v2["kind"] == "compact"
    assert art_v2["inline_pixels"] == pixel_bytes

    assert len(materialized) == 1
    mat_result, mat_counts, recorded_ids = materialized[0]
    assert mat_counts == [1]
    assert mat_result.token_counts == [4]
    assert tuple(mat_result.mm_inputs["pixel_values"].shape) == (4, 1)
    assert len(recorded_ids) == 1 and len(recorded_ids[0]) == 64

    assert events == [
        ("abandon", req["req_id"]),
        ("release", req["req_id"]),
        ("clear_abandoned", req["req_id"]),
    ]
    assert identities == {}
    assert released_artifacts == [True]


@pytest.mark.asyncio
async def test_warmup_encoder_handles_off_missing_method_failure_and_timeout(monkeypatch):
    """Warmup skips when off or unsupported, and never blocks startup on failure or timeout."""
    from smg_grpc_servicer.warmup import WarmupSetting

    class FakePending:
        def __init__(self, request, loop):
            self.request = request
            self.future = loop.create_future()

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.runtime",
        SimpleNamespace(PendingRequest=FakePending),
    )

    released = []
    cleaned = []

    class FakePrepared:
        artifact_v2_json = json.dumps({"kind": "compact", "shm_name": "smg-epd-w", "batches": []})
        inline_pixels = None
        legacy_proto = None

        def release(self):
            released.append(True)

    class FakeEncoder:
        async def abandon_request(self, rid):
            cleaned.append(("abandon", rid))

        async def release_request(self, rid):
            cleaned.append(("release", rid))

        def clear_abandoned_request(self, rid):
            cleaned.append(("clear", rid))

    # Disabled setting does nothing.
    called = []
    off_server = SimpleNamespace(prepare_warmup_image=lambda *_a: called.append(True))
    backend = SimpleNamespace(
        encoder=FakeEncoder(), scheduler=SimpleNamespace(pending_queue=asyncio.Queue())
    )
    assert await epd_encoder.warmup_encoder(backend, off_server, WarmupSetting(False)) is False
    assert called == []

    # Older server without prepare_warmup_image skips cleanly.
    assert (
        await epd_encoder.warmup_encoder(backend, SimpleNamespace(), WarmupSetting(True, "full", 5))
        is False
    )

    # Preprocessing failure returns False cleanly.
    def fail_prepare(_url, _timeout):
        raise RuntimeError("bad image")

    assert (
        await epd_encoder.warmup_encoder(
            backend,
            SimpleNamespace(prepare_warmup_image=fail_prepare),
            WarmupSetting(True, "full", 5.0),
        )
        is False
    )

    # Forward error tuple releases both encoder state and Rust artifact.
    queue = asyncio.Queue()

    async def fail_worker():
        pending = await queue.get()
        pending.future.set_result((0, 0, 0, "vit forward failed", 500))

    worker_task = asyncio.create_task(fail_worker())
    fail_backend = SimpleNamespace(
        encoder=FakeEncoder(), scheduler=SimpleNamespace(pending_queue=queue)
    )
    assert (
        await epd_encoder.warmup_encoder(
            fail_backend,
            SimpleNamespace(prepare_warmup_image=lambda _u, _t: FakePrepared()),
            WarmupSetting(True, "full", 5.0),
        )
        is False
    )
    await worker_task
    assert len(released) == 1
    assert len(cleaned) == 3

    # Budget timeout detaches the in-flight encode task and releases SHM only once it completes.
    # Run to_thread inline here so the 50 ms budget is spent strictly on the queued forward.
    released.clear()
    cleaned.clear()
    slow_queue = asyncio.Queue()
    slow_backend = SimpleNamespace(
        encoder=FakeEncoder(), scheduler=SimpleNamespace(pending_queue=slow_queue)
    )
    pending_tasks = set()

    async def _inline_to_thread(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(epd_encoder.asyncio, "to_thread", _inline_to_thread)
        ok = await epd_encoder.warmup_encoder(
            slow_backend,
            SimpleNamespace(prepare_warmup_image=lambda _u, _t: FakePrepared()),
            WarmupSetting(True, "full", 0.05),
            pending_tasks,
        )
    assert ok is False
    assert len(pending_tasks) == 1
    assert released == []

    queued = await slow_queue.get()
    queued.future.set_result((16, 4, 2, None, None))
    await asyncio.gather(*list(pending_tasks))
    assert not pending_tasks
    assert released == [True]
    assert len(cleaned) == 3


@pytest.mark.asyncio
async def test_serve_runs_warmup_before_serve_native_and_validates_warmup_env(
    monkeypatch, tmp_path
):
    """Managed encoder serve() runs warmup before serve_native(), honors off, and rejects bad env."""
    from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
    from smg_grpc_servicer.sglang import model_artifacts
    from smg_grpc_servicer.sglang.warmup import WARMUP_ENV

    order = []

    class FakeServer:
        def __init__(self, *_a):
            self._running = True

        def reserve_cpu_bytes(self, _n):
            return object()

        def prepare_warmup_image(self, image_url, timeout):
            order.append(("prepare", image_url.startswith("data:image/png;base64,"), timeout > 0))
            return SimpleNamespace(
                artifact_v2_json=json.dumps({"kind": "compact", "shm_name": None, "batches": []}),
                inline_pixels=b"\x00" * 8,
                legacy_proto=None,
                release=lambda: order.append("release_prepared"),
            )

        def drain(self):
            pass

        def active(self):
            return 0

        def running(self):
            return self._running

        def last_error(self):
            return None

        def stop(self, _timeout):
            pass

    class FakePending:
        def __init__(self, request, loop):
            self.request = request
            self.future = loop.create_future()

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.runtime",
        SimpleNamespace(PendingRequest=FakePending),
    )

    queue = asyncio.Queue()
    worker_tasks = []

    def start_backend():
        order.append("backend_start")

        async def _consume():
            while True:
                pending = await queue.get()
                order.append(("encode", pending.request["req_id"].startswith("HEALTH_CHECK")))
                pending.future.set_result((16, 4, 2, None, None))

        worker_tasks.append(asyncio.create_task(_consume()))

    async def stop_backend():
        for task in worker_tasks:
            task.cancel()
        if worker_tasks:
            await asyncio.gather(*worker_tasks, return_exceptions=True)
        worker_tasks.clear()

    class FakeEncoder:
        _smg_item_cache_budget_bytes = 0
        preprocessor = SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES)
        model_config = SimpleNamespace(
            hidden_size=4096,
            hf_config=SimpleNamespace(model_type="qwen3_vl", vision_config={}),
        )
        model = SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16"))

        async def abandon_request(self, _rid):
            pass

        async def release_request(self, _rid):
            pass

        def clear_abandoned_request(self, _rid):
            pass

    backend = SimpleNamespace(
        encoder=FakeEncoder(),
        scheduler=SimpleNamespace(max_batch_size=8, pending_queue=queue),
        tp_processes=[],
        start=start_backend,
        stop=stop_backend,
    )

    async def fake_serve_native(_cfg, _b, _res):
        order.append("serve_native")

    async def _inline_to_thread(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setitem(sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=FakeServer))
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _args, _max_active: backend)
    monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
    monkeypatch.setattr(epd_encoder.asyncio, "to_thread", _inline_to_thread)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-warmup-sockets"))

    args = SimpleNamespace(
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        tp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="127.0.0.1",
        port=30000,
        dtype="bfloat16",
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="m",
        served_model_name=None,
    )

    def base_cfg():
        return dict(
            max_active=256,
            max_context_bytes=epd_launcher.MAX_CONTEXT_BYTES,
            max_control_bytes=256 * 1024**2,
            max_artifact_bytes=388 * 1024**2,
            max_receivers=8,
            embedding_dtype="bfloat16",
            embedding_backend="mooncake",
            processor_options={"model_id": "m"},
            shutdown_timeout_seconds=30.0,
        )

    # Default (unset): warmup runs after backend.start() and strictly before serve_native().
    monkeypatch.delenv(WARMUP_ENV, raising=False)
    await epd_launcher.serve(base_cfg(), args)
    assert order == [
        "backend_start",
        ("prepare", True, True),
        ("encode", True),
        "release_prepared",
        "serve_native",
    ]

    # Explicit off skips warmup entirely.
    order.clear()
    monkeypatch.setenv(WARMUP_ENV, "off")
    await epd_launcher.serve(base_cfg(), args)
    assert order == ["backend_start", "serve_native"]

    # Invalid value (e.g. trailing 's') fails fast in both complete() and serve().
    monkeypatch.setenv(WARMUP_ENV, "full:180s")
    with pytest.raises(ServicerConfigError, match=WARMUP_ENV):
        epd_launcher.complete(args, "encoder")

    monkeypatch.setattr(
        epd_encoder,
        "launch_runtime",
        lambda *_a: (_ for _ in ()).throw(AssertionError("must not launch on bad warmup env")),
    )
    with pytest.raises(ServicerConfigError, match=WARMUP_ENV):
        await epd_launcher.serve(base_cfg(), args)

    # Non-fatal server exit during warmup cancels warmup, skips serve_native(), and releases resources.
    order.clear()
    monkeypatch.delenv(WARMUP_ENV, raising=False)
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _args, _max_active: backend)

    stall_queue = asyncio.Queue()

    async def stop_stalled_backend():
        order.append("backend_stop")
        while not stall_queue.empty():
            pending = stall_queue.get_nowait()
            if not pending.future.done():
                pending.future.set_exception(RuntimeError("EncoderScheduler stopped"))

    stall_backend = SimpleNamespace(
        encoder=FakeEncoder(),
        scheduler=SimpleNamespace(max_batch_size=8, pending_queue=stall_queue),
        tp_processes=[],
        start=lambda: order.append("backend_start"),
        stop=stop_stalled_backend,
    )

    class FailingServer(FakeServer):
        def running(self):
            return stall_queue.empty()

        def stop(self, _timeout):
            order.append("server_stop")

    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=FailingServer)
    )
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _args, _max_active: stall_backend)
    with pytest.raises(RuntimeError, match="server exited"):
        await epd_launcher.serve(base_cfg(), args)

    assert "serve_native" not in order
    assert "server_stop" in order
    assert "backend_stop" in order
    assert "release_prepared" in order

    # Fatal server.last_error() during warmup reaps followers and exits immediately even at active=0.
    order.clear()

    class _FatalExit(BaseException):
        pass

    def fake_exit(code):
        assert "server_stop" not in order
        assert "backend_stop" not in order
        raise _FatalExit(code)

    monkeypatch.setattr(epd_launcher.os, "_exit", fake_exit)
    monkeypatch.setattr(
        FailingServer,
        "last_error",
        lambda self: "startup watchdog fired" if not stall_queue.empty() else None,
    )
    with pytest.raises(_FatalExit) as exc:
        await epd_launcher.serve(base_cfg(), args)
    assert exc.value.args == (1,)
    assert "serve_native" not in order


@pytest.mark.asyncio
async def test_serve_shutdown_forces_exit_when_stalled_warmup_never_settles(monkeypatch, tmp_path):
    """Shutdown bounds waiting on a detached warmup task whose future never resolves."""
    from smg_grpc_servicer.sglang import model_artifacts
    from smg_grpc_servicer.sglang.warmup import WARMUP_ENV

    class FakeServer:
        def __init__(self, *_a):
            pass

        def reserve_cpu_bytes(self, _n):
            return object()

        def prepare_warmup_image(self, _url, _timeout):
            return SimpleNamespace(
                artifact_v2_json=json.dumps({"kind": "compact", "shm_name": None, "batches": []}),
                inline_pixels=b"\x00" * 8,
                legacy_proto=None,
                release=lambda: None,
            )

        def drain(self):
            pass

        def active(self):
            return 0

        def running(self):
            return True

        def last_error(self):
            return None

        def stop(self, _timeout):
            pass

    class FakePending:
        def __init__(self, request, loop):
            self.request = request
            self.future = loop.create_future()

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.runtime",
        SimpleNamespace(PendingRequest=FakePending),
    )

    stalled_queue = asyncio.Queue()

    class FakeEncoder:
        _smg_item_cache_budget_bytes = 0
        preprocessor = SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES)
        model_config = SimpleNamespace(
            hidden_size=4096,
            hf_config=SimpleNamespace(model_type="qwen3_vl", vision_config={}),
        )
        model = SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16"))

        async def abandon_request(self, _rid):
            pass

        async def release_request(self, _rid):
            pass

        def clear_abandoned_request(self, _rid):
            pass

    async def stop_without_settling():
        # Simulate a stuck forward whose pending future never resolves on stop.
        return None

    backend = SimpleNamespace(
        encoder=FakeEncoder(),
        scheduler=SimpleNamespace(max_batch_size=8, pending_queue=stalled_queue),
        tp_processes=[],
        start=lambda: None,
        stop=stop_without_settling,
    )

    async def fake_serve_native(_cfg, _b, _res):
        return None

    forced_exits = []

    class _ForcedExit(BaseException):
        pass

    def fake_exit(code):
        forced_exits.append(code)
        raise _ForcedExit(code)

    original_wait = asyncio.wait

    async def short_shutdown_wait(fs, *, timeout=None, return_when=asyncio.ALL_COMPLETED):
        # Cap the 5 s shutdown floor in epd_launcher.remaining() so the test finishes fast.
        if timeout is not None and timeout >= 4.0:
            timeout = 0.05
        return await original_wait(fs, timeout=timeout, return_when=return_when)

    async def _inline_to_thread(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setitem(sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=FakeServer))
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _args, _max_active: backend)
    monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
    monkeypatch.setattr(epd_encoder.asyncio, "to_thread", _inline_to_thread)
    monkeypatch.setattr(epd_launcher.os, "_exit", fake_exit)
    monkeypatch.setattr(epd_launcher.asyncio, "wait", short_shutdown_wait)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-stalled-warmup"))
    monkeypatch.setenv(WARMUP_ENV, "0.05")

    args = SimpleNamespace(
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        tp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="127.0.0.1",
        port=30000,
        dtype="bfloat16",
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="m",
        served_model_name=None,
    )
    cfg = dict(
        max_active=256,
        max_context_bytes=epd_launcher.MAX_CONTEXT_BYTES,
        max_control_bytes=256 * 1024**2,
        max_artifact_bytes=388 * 1024**2,
        max_receivers=8,
        embedding_dtype="bfloat16",
        embedding_backend="mooncake",
        processor_options={"model_id": "m"},
        shutdown_timeout_seconds=0.05,
    )

    serve_task = asyncio.create_task(epd_launcher.serve(cfg, args))
    try:
        done, _ = await original_wait((serve_task,), timeout=2.0)
        assert serve_task in done, "serve() hung on stalled detached warmup task"
        with pytest.raises(_ForcedExit):
            serve_task.result()
        assert forced_exits == [1]
    finally:
        # Resolve any orphaned future before loop teardown even if the assertion above fails.
        while not stalled_queue.empty():
            pending = stalled_queue.get_nowait()
            if not pending.future.done():
                pending.future.set_exception(RuntimeError("test teardown"))
        if not serve_task.done():
            serve_task.cancel()
            await asyncio.gather(serve_task, return_exceptions=True)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_native_encoder_finish_fails_release_when_hook_missing(monkeypatch):
    """Live NativeEncoder._finish returns released=False when a required rank-0 hook is absent."""

    class _NoopRegistry:
        async def publish(self, *_args, **_kwargs):
            pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.server",
        SimpleNamespace(meta_registry=_NoopRegistry()),
    )

    class _IncompleteEncoder:
        transfer_backend = "mooncake"
        _smg_req_item_identities = {"rid-missing-hook": ["abc"]}

        async def abandon_request(self, _rid):
            pass

    backend = SimpleNamespace(encoder=_IncompleteEncoder(), scheduler=SimpleNamespace())
    native = epd_encoder.NativeEncoder(
        {"max_receivers": 1, "max_active": 4}, backend, lambda _n: object()
    )
    entry = epd_encoder.NativeEntry(
        deadline=time.monotonic() + 5.0, rid="rid-missing-hook", prefill_host="p"
    )
    native.entries[entry.rid] = entry

    receipt = await native._finish(entry, None)
    assert receipt["released"] is False
    assert "release_request" in receipt["error"]
    assert entry.rid not in _IncompleteEncoder._smg_req_item_identities


def test_compact_video_timestamps_materialize_hash_and_prompt_parity(monkeypatch):
    """Compact video_timestamps survive materialization, affect video keys, and drive +8*grid_t expansion."""
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )

    def _compact_video_request(
        req_id,
        grid_rows,
        pixel_count,
        placeholder_lengths,
        *,
        video_timestamps=None,
        second_per_grid_ts=None,
        item_hashes=None,
    ):
        batch = {
            "pixel_dtype": "float32",
            "pixel_shape": [pixel_count, 1],
            "pixel_offset": 0,
            "pixel_nbytes": pixel_count * 4,
            "grid_thw": grid_rows,
            "placeholder_lengths": placeholder_lengths,
        }
        if video_timestamps is not None:
            batch["video_timestamps"] = video_timestamps
        if second_per_grid_ts is not None:
            batch["second_per_grid_ts"] = second_per_grid_ts
            batch["second_per_grid_shape"] = [len(second_per_grid_ts)]
        if item_hashes is not None:
            batch["item_hashes"] = item_hashes
        return {
            "req_id": req_id,
            "mm_items": [{} for _ in grid_rows],
            epd_encoder.ARTIFACT_V2_KEY: {
                "kind": "compact",
                "shm_name": None,
                "shm_nbytes": 0,
                "inline_pixels": struct.pack(f"<{pixel_count}f", *range(pixel_count)),
                "batches": [batch],
            },
        }

    # Two videos with ragged temporal grid lengths (grid_t=2 and grid_t=3) and per-frame
    # flattened placeholder lengths ([1, 1, 1, 1, 1], as Qwen3-VL emits), exercising
    # get_num_tokens reconstruction -> [2, 3].
    original = SimpleNamespace(
        get_num_patches=lambda row, _mod: int(row[0]) * int(row[1]) * int(row[2]),
        get_num_tokens=lambda row, _mod: (int(row[0]) * int(row[1]) * int(row[2])) // 4,
    )
    identities = {}
    bridge = epd_encoder.RustPreprocessorBridge(
        original, 1024 * 1024, identity_sink=identities, item_cache_enabled=True
    )
    req_vts = _compact_video_request(
        "vid-qwen3",
        [[2, 2, 2], [3, 2, 2]],
        20,
        [1, 1, 1, 1, 1],
        video_timestamps=[[0.25, 1.25], [0.5, 1.5, 2.5]],
        item_hashes=["a" * 64, "b" * 64],
    )
    result, items_per_req = bridge._materialize_batch([req_vts], SimpleNamespace(name="VIDEO"))
    assert items_per_req == [2]
    assert result.token_counts == [2, 3]
    assert result.mm_inputs["video_timestamps"] == [[0.25, 1.25], [0.5, 1.5, 2.5]]
    assert "second_per_grid_ts" not in result.mm_inputs
    assert torch.equal(result.mm_inputs["video_grid_thw"], torch.tensor([[2, 2, 2], [3, 2, 2]]))
    keys_first = list(identities["vid-qwen3"])

    # Different timestamps on identical pixel hashes must produce distinct video item keys.
    req_vts_shifted = _compact_video_request(
        "vid-qwen3-shifted",
        [[2, 2, 2], [3, 2, 2]],
        20,
        [1, 1, 1, 1, 1],
        video_timestamps=[[0.5, 1.5], [0.5, 1.5, 2.5]],
        item_hashes=["a" * 64, "b" * 64],
    )
    bridge._materialize_batch([req_vts_shifted], SimpleNamespace(name="VIDEO"))
    keys_shifted = list(identities["vid-qwen3-shifted"])
    assert keys_shifted[0] != keys_first[0]
    assert keys_shifted[1] == keys_first[1]

    # MiniMax-M3 sampled + unsampled (None) requests fuse cleanly with distinct item keys.
    req_m3_sampled = _compact_video_request(
        "vid-m3-sampled",
        [[2, 2, 2]],
        8,
        [1, 1],
        video_timestamps=[[0.0, 1.0]],
        item_hashes=["d" * 64],
    )
    req_m3_unsampled = _compact_video_request(
        "vid-m3-unsampled",
        [[2, 2, 2]],
        8,
        [1, 1],
        video_timestamps=[None],
        item_hashes=["d" * 64],
    )
    res_fused, fused_items = bridge._materialize_batch(
        [req_m3_sampled, req_m3_unsampled], SimpleNamespace(name="VIDEO")
    )
    assert fused_items == [1, 1]
    assert res_fused.token_counts == [2, 2]
    assert res_fused.mm_inputs["video_timestamps"] == [[0.0, 1.0], None]
    assert "second_per_grid_ts" not in res_fused.mm_inputs
    assert identities["vid-m3-sampled"][0] != identities["vid-m3-unsampled"][0]

    # Legacy Qwen2.5-VL path (second_per_grid_ts only, no video_timestamps) stays unchanged.
    req_spg = _compact_video_request(
        "vid-qwen25",
        [[2, 2, 2]],
        8,
        [2],
        second_per_grid_ts=[1.0],
        item_hashes=["c" * 64],
    )
    res_spg, _ = bridge._materialize_batch([req_spg], SimpleNamespace(name="VIDEO"))
    assert "video_timestamps" not in res_spg.mm_inputs
    assert torch.equal(res_spg.mm_inputs["second_per_grid_ts"], torch.tensor([1.0]))
    assert identities["vid-qwen25"] == [
        epd_encoder._derive_item_key_from_rust_hash(
            bridge.stable_identity_ns,
            "VIDEO",
            "c" * 64,
            [2, 2, 2],
            torch.tensor([1.0]),
        ).hex()
    ]


def test_compact_video_timestamps_sglang_prefill_prompt_and_mrope_parity():
    """Engine-gated check: materialized video_timestamps drive SGLang's timestamped expansion and M-RoPE."""
    torch = pytest.importorskip("torch")
    schedule_batch = pytest.importorskip("sglang.srt.managers.schedule_batch")
    qwen_vl = pytest.importorskip("sglang.srt.multimodal.processors.qwen_vl")
    mrope = pytest.importorskip("sglang.srt.multimodal.mrope_rope_index")

    raw_pixels = torch.ones((16, 12), dtype=torch.bfloat16)
    raw_bytes = bytes(raw_pixels.view(torch.uint8).numpy().tobytes())
    bridge = epd_encoder.RustPreprocessorBridge(
        original=SimpleNamespace(
            get_num_patches=lambda row, _mod: int(row[0]) * int(row[1]) * int(row[2]),
            get_num_tokens=lambda row, _mod: (int(row[0]) * int(row[1]) * int(row[2])) // 4,
        ),
        max_artifact_bytes=1024 * 1024,
    )
    req = {
        "req_id": "sglang-parity",
        "mm_items": [{}],
        epd_encoder.ARTIFACT_V2_KEY: {
            "kind": "compact",
            "shm_name": None,
            "shm_nbytes": 0,
            "inline_pixels": raw_bytes,
            "batches": [
                {
                    "pixel_dtype": "bfloat16",
                    "pixel_shape": [16, 12],
                    "pixel_offset": 0,
                    "pixel_nbytes": len(raw_bytes),
                    "grid_thw": [[4, 2, 2]],
                    "placeholder_lengths": [1, 1, 1, 1],
                    "video_timestamps": [[0.25, 1.25, 2.25, 3.25]],
                    "item_hashes": ["a" * 64],
                }
            ],
        },
    }
    res, items_per_req = bridge._materialize_batch([req], schedule_batch.Modality.VIDEO)
    assert items_per_req == [1]
    assert res.token_counts == [4]
    assert res.mm_inputs["video_timestamps"] == [[0.25, 1.25, 2.25, 3.25]]
    assert "second_per_grid_ts" not in res.mm_inputs

    seen_stamps = []

    class _StubTokenizer:
        def encode(self, text, add_special_tokens=False):
            seen_stamps.append(text)
            return [100 + i for i in range(6)]

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    proc = object.__new__(qwen_vl.QwenVLImageProcessor)
    proc.IM_TOKEN_ID = 151655
    proc.VIDEO_TOKEN_ID = 151656
    proc.vision_start_token_id = 151652
    proc.vision_end_token_id = 151653
    proc._spatial_merge_size = 2
    proc._processor = SimpleNamespace(tokenizer=_StubTokenizer())

    expanded, offsets, modality_list = proc.build_input_ids_with_timestamps(
        prompt=[1, 151652, 151656, 151653, 2],
        embeddings=[torch.zeros((4, 8), dtype=torch.bfloat16)],
        img_grid_thw=None,
        video_grid_thw=res.mm_inputs["video_grid_thw"],
        video_timestamps=res.mm_inputs["video_timestamps"],
    )
    assert seen_stamps == ["<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>", "<3.2 seconds>"]
    assert len(expanded) == 40
    assert len(offsets) == 4
    assert modality_list == [schedule_batch.Modality.VIDEO] * 4

    pos, delta = mrope.get_rope_index(
        spatial_merge_size=2,
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        model_type="qwen3_vl",
        input_ids=torch.tensor([expanded], dtype=torch.long),
        video_grid_thw=res.mm_inputs["video_grid_thw"],
        second_per_grid_ts=res.mm_inputs.get("second_per_grid_ts"),
    )
    assert tuple(pos.shape) == (3, 1, len(expanded))
    assert int(delta.item()) == 0

    with pytest.raises(IndexError):
        mrope.get_rope_index(
            spatial_merge_size=2,
            image_token_id=151655,
            video_token_id=151656,
            vision_start_token_id=151652,
            model_type="qwen3_vl",
            input_ids=torch.tensor([expanded], dtype=torch.long),
            video_grid_thw=res.mm_inputs["video_grid_thw"],
            second_per_grid_ts=torch.tensor([1.0], dtype=torch.float32),
        )


def test_compact_glm_video_timestamps_backward_compat_with_base_get_mm_data():
    """Engine-gated check: BaseMultimodalProcessor.get_mm_data ignores extra video_timestamps."""
    torch = pytest.importorskip("torch")
    schedule_batch = pytest.importorskip("sglang.srt.managers.schedule_batch")
    base_processor = pytest.importorskip("sglang.srt.multimodal.processors.base_processor")
    glm4v = pytest.importorskip("sglang.srt.multimodal.processors.glm4v")

    raw_pixels = torch.ones((8, 12), dtype=torch.bfloat16)
    raw_bytes = bytes(raw_pixels.view(torch.uint8).numpy().tobytes())
    bridge = epd_encoder.RustPreprocessorBridge(
        original=SimpleNamespace(
            get_num_patches=lambda row, _mod: int(row[0]) * int(row[1]) * int(row[2]),
            get_num_tokens=lambda row, _mod: (int(row[0]) * int(row[1]) * int(row[2])) // 4,
        ),
        max_artifact_bytes=1024 * 1024,
    )
    req = {
        "req_id": "glm-vts-compat",
        "mm_items": [{}],
        epd_encoder.ARTIFACT_V2_KEY: {
            "kind": "compact",
            "shm_name": None,
            "shm_nbytes": 0,
            "inline_pixels": raw_bytes,
            "batches": [
                {
                    "pixel_dtype": "bfloat16",
                    "pixel_shape": [8, 12],
                    "pixel_offset": 0,
                    "pixel_nbytes": len(raw_bytes),
                    "grid_thw": [[2, 2, 2]],
                    "placeholder_lengths": [1, 1],
                    "video_timestamps": [[0.0, 1.0]],
                    "item_hashes": ["b" * 64],
                }
            ],
        },
    }
    res, items_per_req = bridge._materialize_batch([req], schedule_batch.Modality.VIDEO)
    assert items_per_req == [1]
    assert res.mm_inputs["video_timestamps"] == [[0.0, 1.0]]
    assert "second_per_grid_ts" not in res.mm_inputs

    proc = object.__new__(glm4v.Glm4vImageProcessor)
    proc.IM_TOKEN_ID = 154854
    proc.VIDEO_TOKEN_ID = 154855
    proc.IM_START_TOKEN_ID = 154830
    proc.IM_END_TOKEN_ID = 154831
    proc.hf_config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))

    out = base_processor.BaseMultimodalProcessor.get_mm_data(
        proc,
        prompt=[1, 154832, 154855, 154833, 2],
        embeddings={schedule_batch.Modality.VIDEO: torch.zeros((2, 8), dtype=torch.bfloat16)},
        video_grid_thw=res.mm_inputs["video_grid_thw"],
        video_timestamps=res.mm_inputs["video_timestamps"],
    )
    assert len(out.mm_items) == 1
    assert out.mm_items[0].modality == schedule_batch.Modality.VIDEO


def test_compact_video_timestamps_validation_rejects_malformed_and_conflicting(monkeypatch):
    """Malformed, conflicting, non-video, or mixed video_timestamps batches fail loudly."""
    pytest.importorskip("torch")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )
    bridge = epd_encoder.RustPreprocessorBridge(None, 1024 * 1024, item_cache_enabled=False)
    base = {
        "pixel_dtype": "float32",
        "pixel_shape": [8, 1],
        "pixel_offset": 0,
        "pixel_nbytes": 32,
        "grid_thw": [[2, 2, 2]],
        "placeholder_lengths": [2],
    }

    def _req(batch):
        return {
            "req_id": "bad",
            "mm_items": [{}],
            epd_encoder.ARTIFACT_V2_KEY: {
                "kind": "compact",
                "shm_name": None,
                "shm_nbytes": 0,
                "inline_pixels": struct.pack("<8f", *range(8)),
                "batches": [batch],
            },
        }

    bad_video_cases = [
        (
            {"video_timestamps": [[0.25, 1.25]], "second_per_grid_ts": [1.0]},
            "conflicting Rust video timing metadata",
        ),
        ({"video_timestamps": [[0.25, 1.25], [0.5, 1.5]]}, "invalid Rust video_timestamps layout"),
        ({"video_timestamps": [[0.25]]}, "invalid Rust video_timestamps temporal length"),
        ({"video_timestamps": [[0.25, float("nan")]]}, "invalid Rust video_timestamps value"),
        ({"video_timestamps": [[0.25, float("inf")]]}, "invalid Rust video_timestamps value"),
        ({"video_timestamps": [[0.25, True]]}, "invalid Rust video_timestamps value"),
        ({"video_timestamps": [[0.25, "0.5"]]}, "invalid Rust video_timestamps value"),
    ]
    for extra, pattern in bad_video_cases:
        with pytest.raises(ValueError, match=pattern):
            bridge._materialize_batch([_req({**base, **extra})], SimpleNamespace(name="VIDEO"))

    img_batch = {**base, "grid_thw": [[1, 2, 2]], "pixel_shape": [4, 1], "pixel_nbytes": 16}
    with pytest.raises(ValueError, match="videos only"):
        bridge._materialize_batch(
            [_req({**img_batch, "video_timestamps": [[0.0]]})], SimpleNamespace(name="IMAGE")
        )
    with pytest.raises(ValueError, match="inconsistent Rust video timing metadata"):
        bridge._materialize_batch(
            [_req({**base, "video_timestamps": [[0.25, 1.25]]}), _req(base)],
            SimpleNamespace(name="VIDEO"),
        )


def _v41_compact_request(req_id, raw_bytes, shape, grid_thw, lengths, hashes, *, dtype="float32"):
    batch = {
        "pixel_dtype": dtype,
        "pixel_shape": shape,
        "pixel_offset": 0,
        "pixel_nbytes": len(raw_bytes),
        "grid_thw": grid_thw,
        "placeholder_lengths": lengths,
        "item_hashes": hashes,
    }
    first = {
        epd_encoder.ARTIFACT_V2_KEY: {
            "kind": "compact",
            "shm_name": None,
            "shm_nbytes": 0,
            "inline_pixels": raw_bytes,
            "batches": [batch],
        }
    }
    return {"req_id": req_id, "mm_items": [first, *([None] * (len(grid_thw) - 1))]}


def _v41_fake_encoder(hf_config, *, dtype="bfloat16", supports_mod=lambda _m: True):
    preproc = SimpleNamespace(
        process_batch_mm_items=lambda *_a, **_kw: None,
        get_num_patches=lambda grid, _mod: int(grid[0]) * int(grid[1]) * int(grid[2]),
        supports_modality=supports_mod,
        preproc_executor=SimpleNamespace(submit=lambda *_a, **_kw: None),
    )
    return SimpleNamespace(
        preprocessor=preproc,
        model_type="deepseek_v41",
        model_config=SimpleNamespace(hf_config=hf_config, revision="rev-v41", dtype=dtype),
        server_args=SimpleNamespace(tp_size=1, revision="rev-v41"),
        rank=0,
        cache_namespace="base-ns",
    )


def test_resolve_visual_dtype_handles_deepseek_v41_vision_and_skips_fp8():
    """Vision dtype resolution handles model.vision without .dtype and skips unsupported FP8 params."""
    torch = pytest.importorskip("torch")
    fp8 = SimpleNamespace(dtype=getattr(torch, "float8_e4m3fn", "torch.float8_e4m3fn"))
    fp32 = torch.nn.Parameter(torch.ones((1,), dtype=torch.float32))
    bf16 = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16))

    def _vision(*params):
        return SimpleNamespace(vision=SimpleNamespace(parameters=lambda: iter(params)))

    assert (
        epd_launcher._resolve_visual_dtype(
            SimpleNamespace(visual=SimpleNamespace(dtype=torch.float16)), "bfloat16"
        )
        == "float16"
    )
    assert epd_launcher._resolve_visual_dtype(_vision(fp8, fp32, bf16), "float32") == "bfloat16"
    assert epd_launcher._resolve_visual_dtype(_vision(fp8, fp32), "bfloat16") == "bfloat16"
    assert epd_launcher._resolve_visual_dtype(_vision(fp32), "bfloat16") == "float32"
    assert epd_launcher._resolve_visual_dtype(_vision(fp8), "bfloat16") == "bfloat16"


def test_stable_identity_namespace_fingerprints_flattened_deepseek_v41_vision():
    """Flattened DeepSeek-V4.1 vision_* fields affect item identity without changing other models."""

    def _enc(model_type, **hf_fields):
        return SimpleNamespace(
            model_type=model_type,
            _embedding_dtype="bfloat16",
            model_config=SimpleNamespace(
                revision="rev1",
                dtype="bfloat16",
                hf_config=SimpleNamespace(model_type=model_type, vision_config=None, **hf_fields),
            ),
        )

    v41_base = dict(
        vision_n_layers=32,
        vision_dim=1024,
        vision_n_heads=16,
        vision_inter_dim=2816,
        vision_patch_size=14,
        vision_rope_theta=10000,
        vision_downsample_ratio=3,
        vision_min_pixels=295936,
        vision_max_wh_ratio=None,
    )
    assert epd_encoder._build_stable_identity_namespace(
        _enc("deepseek_v41", vision_max_n_token=1024, **v41_base), "smg-image-grid-v1"
    ) != epd_encoder._build_stable_identity_namespace(
        _enc("deepseek_v41", vision_max_n_token=512, **v41_base), "smg-image-grid-v1"
    )
    assert epd_encoder._build_stable_identity_namespace(
        _enc("qwen3_vl"), "smg-image-grid-v1"
    ) == epd_encoder._build_stable_identity_namespace(
        _enc("qwen3_vl", vision_patch_size=14, vision_downsample_ratio=3, vision_max_n_token=1024),
        "smg-image-grid-v1",
    )


def _install_fake_v41_sglang_modules(monkeypatch):
    class _FakeEncoderPreprocessOutput(dict):
        def __init__(self, values=None, *, mm_items):
            super().__init__(values or {})
            self.mm_items = list(mm_items)
            if not self.mm_items:
                raise ValueError("EncoderPreprocessOutput requires at least one item")

    class _FakeMmItem:
        def __init__(self, *, modality, feature, model_specific_data):
            self.modality, self.feature = modality, feature
            self.model_specific_data = dict(model_specific_data)

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(
            EncoderPreprocessResult=SimpleNamespace,
            EncoderPreprocessOutput=_FakeEncoderPreprocessOutput,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.multimodal.encoder_preprocessing",
        SimpleNamespace(EncoderPreprocessOutput=_FakeEncoderPreprocessOutput),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.req_types",
        SimpleNamespace(MultimodalDataItem=_FakeMmItem, MultimodalProcessorOutput=SimpleNamespace),
    )
    return _FakeEncoderPreprocessOutput, _FakeMmItem


def test_deepseek_v41_bridge_materializes_per_image_items_and_rejects_invalid(monkeypatch):
    """DeepSeek-V4.1 bridge emits EncoderPreprocessOutput per-image items and refuses video/bad shapes."""
    torch = pytest.importorskip("torch")
    FakeOutput, _ = _install_fake_v41_sglang_modules(monkeypatch)

    bridge = epd_encoder.RustPreprocessorBridge(
        None,
        64 * 1024 * 1024,
        model_type="deepseek_v41",
        v41_vision=(2, 3),
        item_cache_enabled=True,
    )
    assert bridge.supports_modality(SimpleNamespace(name="IMAGE")) is True
    assert bridge.supports_modality(SimpleNamespace(name="VIDEO")) is False

    raw_tensor = torch.arange(33 * 3 * 2 * 2, dtype=torch.float32).reshape(33, 3, 2, 2)
    raw_bytes = raw_tensor.numpy().tobytes()
    request = _v41_compact_request(
        "v41-req-1", raw_bytes, [33, 3, 2, 2], [[1, 3, 3], [1, 4, 6]], [4, 8], ["h0", "h1"]
    )
    result, items_per_req = bridge._materialize_batch([request], SimpleNamespace(name="IMAGE"))
    assert items_per_req == [2]
    assert result.token_counts == [4, 8]
    assert result.grid_thw.tolist() == [[1, 3, 3], [1, 4, 6]]
    assert isinstance(result.mm_inputs, FakeOutput)
    item0, item1 = result.mm_inputs.mm_items
    assert item0.model_specific_data == {"n_vit_h": 3, "n_vit_w": 3}
    assert item1.model_specific_data == {"n_vit_h": 4, "n_vit_w": 6}
    assert torch.equal(item0.feature, raw_tensor[:9])
    assert torch.equal(item1.feature, raw_tensor[9:])

    # Fused multi-request batches slice per-image items from the concatenated pixel_values tensor
    # so per-batch buffers are not retained alongside the concatenated copy.
    req_a = _v41_compact_request(
        "v41-req-a", raw_tensor[:9].numpy().tobytes(), [9, 3, 2, 2], [[1, 3, 3]], [4], ["ha"]
    )
    req_b = _v41_compact_request(
        "v41-req-b", raw_tensor[9:].numpy().tobytes(), [24, 3, 2, 2], [[1, 4, 6]], [8], ["hb"]
    )
    fused, fused_items = bridge._materialize_batch([req_a, req_b], SimpleNamespace(name="IMAGE"))
    assert fused_items == [1, 1]
    cat_ptr = fused.mm_inputs["pixel_values"].untyped_storage().data_ptr()
    assert [it.feature.untyped_storage().data_ptr() for it in fused.mm_inputs.mm_items] == [
        cat_ptr,
        cat_ptr,
    ]
    assert torch.equal(fused.mm_inputs.mm_items[0].feature, raw_tensor[:9])
    assert torch.equal(fused.mm_inputs.mm_items[1].feature, raw_tensor[9:])

    assert (
        epd_encoder._compute_image_item_keys(
            SimpleNamespace(), SimpleNamespace(preprocess_result=result, num_items=2)
        )
        is None
    )

    with pytest.raises(ValueError, match="DeepSeek-V4.1 encoder supports image modality only"):
        bridge._materialize_batch([request], SimpleNamespace(name="VIDEO"))

    bad_tokens = _v41_compact_request(
        "v41-bad-tok", raw_bytes, [33, 3, 2, 2], [[1, 3, 3], [1, 4, 6]], [5, 8], ["h0", "h1"]
    )
    with pytest.raises(ValueError, match="token count 5 disagrees"):
        bridge._materialize_batch([bad_tokens], SimpleNamespace(name="IMAGE"))

    bad_grid = _v41_compact_request(
        "v41-bad-t", raw_bytes[: 9 * 3 * 2 * 2 * 4], [9, 3, 2, 2], [[2, 3, 3]], [4], ["h0"]
    )
    with pytest.raises(ValueError, match="invalid DeepSeek-V4.1 grid row"):
        bridge._materialize_batch([bad_grid], SimpleNamespace(name="IMAGE"))


@pytest.mark.asyncio
async def test_deepseek_v41_cached_direct_embedding_list_output_and_mixed_hit_miss(monkeypatch):
    """DeepSeek-V4.1 handles list[Tensor] get_image_feature and mixed cache_hit + compact batches."""
    torch = pytest.importorskip("torch")
    from smg_grpc_servicer.sglang.config_view import v41_image_tokens

    FakeOutput, _ = _install_fake_v41_sglang_modules(monkeypatch)
    bridge = epd_encoder.RustPreprocessorBridge(
        None,
        64 * 1024 * 1024,
        model_type="deepseek_v41",
        v41_vision=(2, 3),
        item_cache_enabled=True,
    )
    pinned_hit = torch.full((4, 8), 7.0, dtype=torch.float32)
    miss_bytes = (
        torch.arange(33 * 3 * 2 * 2, dtype=torch.float32).reshape(33, 3, 2, 2).numpy().tobytes()
    )
    hit_req = {
        "req_id": "v41-hit",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "cache_hit",
                    "item_keys": ["11" * 32],
                    "grid_thw": [[1, 3, 3]],
                    "token_counts": [4],
                    "pinned_embeddings": [pinned_hit],
                }
            }
        ],
    }
    miss_req = _v41_compact_request(
        "v41-miss", miss_bytes, [33, 3, 2, 2], [[1, 3, 3], [1, 4, 6]], [4, 8], ["m0", "m1"]
    )
    preproc, items_per_req = bridge._materialize_batch(
        [hit_req, miss_req], SimpleNamespace(name="IMAGE")
    )
    assert items_per_req == [1, 2]
    assert type(preproc.mm_inputs) is dict
    assert len(preproc._smg_pixel_mm_items) == 2
    assert preproc._smg_pixel_item_indices == [1, 2]

    forwarded_items = []

    class _FakeV41Encoder:
        _smg_tp_size = 1
        _smg_item_cache_budget_bytes = 16 * 1024 * 1024

        def __init__(self):
            self._smg_item_cache = epd_encoder.PerItemEmbeddingCache(16 * 1024 * 1024)

        def _build_model_mm_items(self, _mm_feature, build_preproc, indices, _modality):
            assert isinstance(build_preproc.mm_inputs, FakeOutput)
            assert len(build_preproc.mm_inputs.mm_items) == len(build_preproc.grid_thw)
            return [build_preproc.mm_inputs.mm_items[i] for i in indices]

    def fake_get_image_feature(mm_items):
        forwarded_items.append(
            [(it.model_specific_data, tuple(it.feature.shape)) for it in mm_items]
        )
        return [
            torch.full(
                (
                    v41_image_tokens(
                        it.model_specific_data["n_vit_h"], it.model_specific_data["n_vit_w"], 3
                    ),
                    8,
                ),
                float(it.model_specific_data["n_vit_h"]),
                dtype=torch.float32,
            )
            for it in mm_items
        ]

    encoder = _FakeV41Encoder()
    preseeded = torch.full((4, 8), 9.0, dtype=torch.float32)
    encoder._smg_item_cache.put(preproc._smg_item_keys[1], preseeded)

    async def should_not_fallback(*_a, **_kw):
        raise AssertionError("original fallback must not run on managed V4.1 cache path")

    ctx = SimpleNamespace(
        preprocess_result=preproc,
        mm_feature=preproc.mm_inputs["pixel_values"],
        modality=SimpleNamespace(name="IMAGE"),
        num_items=3,
        is_health_check=False,
        get_feature_fn=fake_get_image_feature,
    )
    combined = await epd_encoder.cached_compute_direct_embedding(
        should_not_fallback, encoder, ctx, keep_on_gpu=False
    )
    assert forwarded_items == [[({"n_vit_h": 4, "n_vit_w": 6}, (24, 3, 2, 2))]]
    assert combined.shape == (16, 8)
    assert torch.equal(combined[0:4], pinned_hit)
    assert torch.equal(combined[4:8], preseeded)
    assert torch.equal(combined[8:16], torch.full((8, 8), 4.0, dtype=torch.float32))
    assert encoder._smg_item_cache.contains(preproc._smg_item_keys[2])

    # Two-miss list output with matching total (5+7 == 4+8) is refused before caching.
    two_miss_preproc, _ = bridge._materialize_batch([miss_req], SimpleNamespace(name="IMAGE"))
    bad_enc = _FakeV41Encoder()
    bad_ctx = SimpleNamespace(
        preprocess_result=two_miss_preproc,
        mm_feature=two_miss_preproc.mm_inputs["pixel_values"],
        modality=SimpleNamespace(name="IMAGE"),
        num_items=2,
        is_health_check=False,
        get_feature_fn=lambda _items: [torch.ones((5, 8)), torch.ones((7, 8))],
    )
    with pytest.raises(ValueError, match="item 0 returned 5 rows, expected 4"):
        await epd_encoder.cached_compute_direct_embedding(
            should_not_fallback, bad_enc, bad_ctx, keep_on_gpu=False
        )
    assert not bad_enc._smg_item_cache.contains(two_miss_preproc._smg_item_keys[0])
    assert not bad_enc._smg_item_cache.contains(two_miss_preproc._smg_item_keys[1])

    with pytest.raises(ValueError, match="returned 1 tensors for 2 items"):
        epd_encoder._normalize_feature_output([torch.zeros((12, 8))], expected_token_counts=[4, 8])
    with pytest.raises(ValueError, match="empty embedding sequence"):
        epd_encoder._normalize_feature_output([])
    with pytest.raises(ValueError, match="non-scalar tensors"):
        epd_encoder._normalize_feature_output([torch.tensor(1.0)])
    with pytest.raises(ValueError, match="non-scalar tensors"):
        epd_encoder._normalize_feature_output(["not-a-tensor"])


@pytest.mark.asyncio
async def test_deepseek_v41_startup_fails_fast_on_missing_container_or_geometry(
    monkeypatch, tmp_path
):
    """Startup fails fast if EncoderPreprocessOutput or V4.1 geometry is absent, and forwards geometry."""
    from smg_grpc_servicer.sglang import model_artifacts

    with pytest.raises(ValueError, match="positive vision_patch_size and vision_downsample_ratio"):
        epd_encoder.install_bridge(
            _v41_fake_encoder(SimpleNamespace(model_type="deepseek_v41")),
            "smg-image-grid-v1",
            64 * 1024 * 1024,
        )

    monkeypatch.setattr(
        epd_encoder,
        "_import_encoder_preprocess_output",
        lambda: (_ for _ in ()).throw(
            ValueError("managed deepseek_v41 encoder requires SGLang EncoderPreprocessOutput")
        ),
    )
    with pytest.raises(ValueError, match="EncoderPreprocessOutput"):
        epd_encoder.install_bridge(
            _v41_fake_encoder(
                SimpleNamespace(
                    model_type="deepseek_v41", vision_patch_size=14, vision_downsample_ratio=3
                )
            ),
            "smg-image-grid-v1",
            64 * 1024 * 1024,
        )

    captured = {}

    def _fake_server(_cfg_json, proc_opts, _tok_dir, _max_art_bytes):
        captured["processor_options"] = dict(proc_opts)
        return SimpleNamespace(
            reserve_cpu_bytes=lambda _n: None,
            drain=lambda: None,
            active=lambda: 0,
            running=lambda: True,
            last_error=lambda: None,
            stop=lambda _t: None,
        )

    def _make_backend(hf_config):
        return SimpleNamespace(
            encoder=SimpleNamespace(
                _smg_item_cache_budget_bytes=0,
                preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
                model_config=SimpleNamespace(hf_config=hf_config),
                model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
            ),
            scheduler=SimpleNamespace(max_batch_size=8),
            tp_processes=[],
            start=lambda: None,
            stop=lambda: asyncio.sleep(0),
        )

    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_fake_server)
    )
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "serve_native", lambda *_a: asyncio.sleep(0))
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "sock"))
    monkeypatch.setenv("SMG_WARMUP", "off")
    args = SimpleNamespace(model_path="m", served_model_name=None, host="127.0.0.1", port=30000)

    def _cfg():
        return dict(
            max_active=16,
            max_context_bytes=epd_launcher.MAX_CONTEXT_BYTES,
            max_control_bytes=256 * 1024**2,
            max_artifact_bytes=64 * 1024**2,
            max_receivers=8,
            embedding_dtype="bfloat16",
            embedding_backend="mooncake",
            processor_options={"model_id": "m"},
            shutdown_timeout_seconds=30.0,
        )

    monkeypatch.setattr(
        epd_encoder,
        "launch_runtime",
        lambda _a, _m: _make_backend(
            SimpleNamespace(
                model_type="deepseek_v41", vision_patch_size=16, vision_downsample_ratio=2
            )
        ),
    )
    await epd_launcher.serve(_cfg(), args)
    assert captured["processor_options"]["vision_patch_size"] == 16
    assert captured["processor_options"]["vision_downsample_ratio"] == 2

    monkeypatch.setattr(
        epd_encoder,
        "launch_runtime",
        lambda _a, _m: _make_backend(SimpleNamespace(model_type="deepseek_v41")),
    )
    with pytest.raises(ValueError, match="positive vision_patch_size and vision_downsample_ratio"):
        await epd_launcher.serve(_cfg(), args)


def test_deepseek_v41_real_sglang_config_and_mm_encoder_build_items():
    """Verify real SGLang DeepseekV41Config flattening and MMEncoder._build_model_mm_items contract."""
    torch = pytest.importorskip("torch")
    server_mod = pytest.importorskip("sglang.srt.disaggregation.encoder.server")
    v41_cfg_mod = pytest.importorskip("sglang.srt.configs.deepseek_v41")
    ep_mod = pytest.importorskip("sglang.srt.multimodal.encoder_preprocessing")
    from smg_grpc_servicer.sglang import prepared_input as native

    _, _, Modality, _ = native._import_mm_types()

    hf_config = v41_cfg_mod.DeepseekV41Config(
        architectures=["DeepseekV41ForCausalLM"],
        image_token_id=129264,
        vision_config={
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 32,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "intermediate_size": 2816,
            "patch_size": 14,
            "rope_theta": 10000,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936,
            "max_wh_ratio": None,
        },
    )
    assert getattr(hf_config, "vision_config", None) is None
    assert hf_config.model_type == "deepseek_v41"
    assert native._has_vision_model(hf_config) is True
    assert (
        native._has_vision_model(
            v41_cfg_mod.DeepseekV41Config(architectures=["DeepseekV41ForCausalLM"])
        )
        is False
    )

    fake_encoder = _v41_fake_encoder(
        hf_config, dtype=torch.bfloat16, supports_mod=lambda mod: mod == Modality.IMAGE
    )
    epd_encoder.install_bridge(fake_encoder, "smg-image-grid-v1", 64 * 1024 * 1024)
    assert fake_encoder.preprocessor.model_type == "deepseek_v41"
    assert fake_encoder.preprocessor.v41_vision == (14, 3)

    total_patches = 34 * 45 + 39 * 39
    raw_bytes = bytes(
        torch.zeros((total_patches, 3, 14, 14), dtype=torch.bfloat16)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )
    request = _v41_compact_request(
        "v41-real-sglang",
        raw_bytes,
        [total_patches, 3, 14, 14],
        [[1, 34, 45], [1, 39, 39]],
        [194, 184],
        ["real-h0", "real-h1"],
        dtype="bfloat16",
    )
    preproc, items_per_req = fake_encoder.preprocessor._materialize_batch([request], Modality.IMAGE)
    assert items_per_req == [2]
    assert isinstance(preproc.mm_inputs, ep_mod.EncoderPreprocessOutput)

    built = server_mod.MMEncoder._build_model_mm_items(
        fake_encoder, preproc.mm_inputs["pixel_values"], preproc, [0, 1], Modality.IMAGE
    )
    assert [(tuple(it.feature.shape), it.model_specific_data) for it in built] == [
        ((34 * 45, 3, 14, 14), {"n_vit_h": 34, "n_vit_w": 45}),
        ((39 * 39, 3, 14, 14), {"n_vit_h": 39, "n_vit_w": 39}),
    ]
    if hasattr(built[0], "processor_fingerprint"):
        assert built[0].processor_fingerprint == fake_encoder.cache_namespace

    built_subset = server_mod.MMEncoder._build_model_mm_items(
        fake_encoder, preproc.mm_inputs["pixel_values"], preproc, [1], Modality.IMAGE
    )
    assert len(built_subset) == 1
    assert tuple(built_subset[0].feature.shape) == (39 * 39, 3, 14, 14)
    assert built_subset[0].model_specific_data == {"n_vit_h": 39, "n_vit_w": 39}
    if hasattr(built_subset[0], "processor_fingerprint"):
        assert built_subset[0].processor_fingerprint == fake_encoder.cache_namespace


def _install_mini_torch_if_absent(monkeypatch):
    """Install a lightweight torch stand-in when PyTorch is absent so bridge tests always run."""
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        pass
    else:
        return None

    class _MiniTensor:
        def __init__(self, data, dtype, shape):
            self.data = data
            self.dtype = dtype
            self.shape = tuple(shape)
            self.ndim = len(self.shape)

        def __len__(self):
            return self.shape[0] if self.shape else 0

        def reshape(self, shape):
            return _MiniTensor(self.data, self.dtype, shape)

        def tolist(self):
            return list(self.data)

        def __getitem__(self, slc):
            if isinstance(slc, slice):
                start, stop, _ = slc.indices(self.shape[0])
                return _MiniTensor(
                    self.data[start:stop], self.dtype, (stop - start, *self.shape[1:])
                )
            return self.data[slc]

    def _frombuffer(buf, *, dtype, count, offset=0):
        width = {"float32": 4, "float16": 2, "bfloat16": 2, "int64": 8}[dtype]
        return _MiniTensor(bytes(buf[offset : offset + count * width]), dtype, (count,))

    def _tensor(rows, *, dtype):
        shape = (len(rows), len(rows[0])) if rows else (0,)
        return _MiniTensor(list(rows), dtype, shape)

    def _cat(tensors, dim=0):
        assert dim == 0
        first = tensors[0]
        if isinstance(first.data, (bytes, bytearray)):
            joined = b"".join(t.data for t in tensors)
            return _MiniTensor(
                joined, first.dtype, (sum(t.shape[0] for t in tensors), *first.shape[1:])
            )
        joined = [row for t in tensors for row in t.data]
        return _MiniTensor(joined, first.dtype, (len(joined), *first.shape[1:]))

    fake = SimpleNamespace(
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        int64="int64",
        frombuffer=_frombuffer,
        tensor=_tensor,
        cat=_cat,
        empty=lambda shape, dtype="bfloat16": _MiniTensor(b"", dtype, shape),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


def test_partial_cache_hit_materialize_interleaves_hits_and_misses_and_fuses_batches(monkeypatch):
    """RustPreprocessorBridge interleaves partial_cache_hit slots in order across standard and V4.1."""
    _install_mini_torch_if_absent(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )

    ns = epd_encoder._build_stable_identity_namespace(
        SimpleNamespace(model_type="qwen3_vl", _embedding_dtype="bfloat16"), "smg-image-grid-v1"
    )
    key0 = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "11" * 32, [1, 2, 2])
    key2 = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "33" * 32, [1, 4, 4])
    key_miss1 = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "22" * 32, [1, 2, 4])
    key_miss3 = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "44" * 32, [1, 6, 6])
    key_solo_hit = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "55" * 32, [1, 2, 2])
    key_solo_miss = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "66" * 32, [1, 2, 2])

    emb0, emb2, emb_solo = object(), object(), object()
    miss_px1 = struct.pack("8f", *[1.0] * 8)
    miss_px3 = struct.pack("36f", *[3.0] * 36)
    solo_px = struct.pack("4f", *[5.0] * 4)

    partial_req = {
        "req_id": "r-partial",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "partial_cache_hit",
                    "hit_indices": [0, 2],
                    "miss_indices": [1, 3],
                    "item_keys": [key0.hex(), key2.hex()],
                    "grid_thw": [[1, 2, 2], [1, 4, 4]],
                    "token_counts": [4, 16],
                    "pinned_embeddings": [emb0, emb2],
                    "shm_name": None,
                    "shm_nbytes": 0,
                    "inline_pixels": miss_px1 + miss_px3,
                    "batches": [
                        {
                            "pixel_dtype": "float32",
                            "pixel_shape": [8, 1],
                            "pixel_offset": 0,
                            "pixel_nbytes": len(miss_px1),
                            "grid_thw": [[1, 2, 4]],
                            "placeholder_lengths": [8],
                            "item_hashes": ["22" * 32],
                        },
                        {
                            "pixel_dtype": "float32",
                            "pixel_shape": [36, 1],
                            "pixel_offset": len(miss_px1),
                            "pixel_nbytes": len(miss_px3),
                            "grid_thw": [[1, 6, 6]],
                            "placeholder_lengths": [36],
                            "item_hashes": ["44" * 32],
                        },
                    ],
                }
            },
            None,
            None,
            None,
        ],
    }

    sink = {}
    bridge = epd_encoder.RustPreprocessorBridge(
        None, 1024 * 1024, stable_identity_ns=ns, identity_sink=sink, tp_size=1
    )
    res, items_per_req = bridge._materialize_batch([partial_req], SimpleNamespace(name="IMAGE"))
    assert items_per_req == [4]
    assert res.grid_thw.tolist() == [[1, 2, 2], [1, 2, 4], [1, 4, 4], [1, 6, 6]]
    assert res.token_counts == [4, 8, 16, 36]
    assert res._smg_pinned_embeddings == [emb0, None, emb2, None]
    assert res._smg_pixel_item_indices == [1, 3]
    assert res._smg_item_keys == [key0, key_miss1, key2, key_miss3]
    assert sink["r-partial"] == [k.hex() for k in (key0, key_miss1, key2, key_miss3)]
    assert res.mm_inputs["pixel_values"].shape == (44, 1)

    # Fuse [cache_hit(1), partial_cache_hit(4), compact(1)] in one batch.
    hit_req = {
        "req_id": "r-hit",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "cache_hit",
                    "item_keys": [key_solo_hit.hex()],
                    "grid_thw": [[1, 2, 2]],
                    "token_counts": [4],
                    "pinned_embeddings": [emb_solo],
                }
            }
        ],
    }
    compact_req = {
        "req_id": "r-compact",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "compact",
                    "shm_name": None,
                    "shm_nbytes": 0,
                    "inline_pixels": solo_px,
                    "batches": [
                        {
                            "pixel_dtype": "float32",
                            "pixel_shape": [4, 1],
                            "pixel_offset": 0,
                            "pixel_nbytes": len(solo_px),
                            "grid_thw": [[1, 2, 2]],
                            "placeholder_lengths": [4],
                            "item_hashes": ["66" * 32],
                        }
                    ],
                }
            }
        ],
    }
    fused, fused_counts = bridge._materialize_batch(
        [hit_req, partial_req, compact_req], SimpleNamespace(name="IMAGE")
    )
    assert fused_counts == [1, 4, 1]
    assert fused._smg_pinned_embeddings == [emb_solo, emb0, None, emb2, None, None]
    assert fused._smg_pixel_item_indices == [2, 4, 5]
    assert fused._smg_item_keys == [
        key_solo_hit,
        key0,
        key_miss1,
        key2,
        key_miss3,
        key_solo_miss,
    ]
    assert fused.mm_inputs["pixel_values"].shape == (48, 1)

    # DeepSeek-V4.1 partial_cache_hit builds `_smg_pixel_mm_items` only for misses.
    FakeOutput, _ = _install_fake_v41_sglang_modules(monkeypatch)
    v41_bridge = epd_encoder.RustPreprocessorBridge(
        None,
        64 * 1024 * 1024,
        model_type="deepseek_v41",
        v41_vision=(2, 3),
        item_cache_enabled=True,
    )
    v41_miss_bytes = b"\x00" * (24 * 3 * 2 * 2 * 4)
    v41_partial = {
        "req_id": "v41-partial",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "partial_cache_hit",
                    "hit_indices": [0, 2],
                    "miss_indices": [1],
                    "item_keys": ["11" * 32, "33" * 32],
                    "grid_thw": [[1, 3, 3], [1, 3, 3]],
                    "token_counts": [4, 4],
                    "pinned_embeddings": [emb0, emb2],
                    "shm_name": None,
                    "shm_nbytes": 0,
                    "inline_pixels": v41_miss_bytes,
                    "batches": [
                        {
                            "pixel_dtype": "float32",
                            "pixel_shape": [24, 3, 2, 2],
                            "pixel_offset": 0,
                            "pixel_nbytes": len(v41_miss_bytes),
                            "grid_thw": [[1, 4, 6]],
                            "placeholder_lengths": [8],
                            "item_hashes": ["22" * 32],
                        }
                    ],
                }
            },
            None,
            None,
        ],
    }
    v41_res, v41_counts = v41_bridge._materialize_batch(
        [v41_partial], SimpleNamespace(name="IMAGE")
    )
    assert v41_counts == [3]
    assert type(v41_res.mm_inputs) is dict
    assert v41_res._smg_v41_output_cls is FakeOutput
    assert v41_res._smg_pixel_item_indices == [1]
    assert v41_res._smg_pinned_embeddings == [emb0, None, emb2]
    assert len(v41_res._smg_pixel_mm_items) == 1
    assert v41_res._smg_pixel_mm_items[0].model_specific_data == {"n_vit_h": 4, "n_vit_w": 6}

    # Invalid partial_cache_hit layouts are rejected explicitly.
    with pytest.raises(ValueError, match="images only"):
        bridge._materialize_batch([partial_req], SimpleNamespace(name="VIDEO"))
    for bad_patch in (
        {"hit_indices": [0, 1], "miss_indices": [1, 3]},
        {"hit_indices": [2, 0], "miss_indices": [1, 3]},
        {"hit_indices": [], "miss_indices": [0, 1, 2, 3]},
        {"token_counts": [4, 0]},
    ):
        bad_art = {**partial_req["mm_items"][0][epd_encoder.ARTIFACT_V2_KEY], **bad_patch}
        bad_req = {
            "req_id": "r-bad",
            "mm_items": [{epd_encoder.ARTIFACT_V2_KEY: bad_art}, None, None, None],
        }
        with pytest.raises(ValueError, match="partial_cache_hit"):
            bridge._materialize_batch([bad_req], SimpleNamespace(name="IMAGE"))


@pytest.mark.asyncio
async def test_native_encoder_partial_cache_hit_pins_and_unlinks_shm_on_eviction(monkeypatch):
    """NativeEncoder.execute pins hits for partial_cache_hit and unlinks SHM on race eviction."""
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "4")
    dispatched = []
    unlinked = []
    reserved = []
    monkeypatch.setattr(epd_encoder, "_unlink_shm_best_effort", lambda name: unlinked.append(name))

    async def fake_execute_pipeline(encoder, submitter, native, **_kw):
        dispatched.append(dict(native["mm_items"][0][epd_encoder.ARTIFACT_V2_KEY]))

    server_mod = SimpleNamespace(
        meta_registry=SimpleNamespace(publish=lambda *a, **kw: asyncio.sleep(0))
    )
    runtime_mod = SimpleNamespace(execute_encode_pipeline=fake_execute_pipeline)
    for name, mod in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.disaggregation", SimpleNamespace()),
        (
            "sglang.srt.disaggregation.encoder",
            SimpleNamespace(server=server_mod, runtime=runtime_mod),
        ),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
        ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
        ("sglang.srt.managers", SimpleNamespace()),
        (
            "sglang.srt.managers.req_types",
            SimpleNamespace(Modality=SimpleNamespace(IMAGE="img", VIDEO="vid")),
        ),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    class _FakeTensor:
        def __init__(self, nbytes):
            self.nbytes = nbytes
            self.shape = (4, nbytes // 4)
            self.is_cuda = False
            self.device = SimpleNamespace(type="cpu")

        def numel(self):
            return self.nbytes

        def element_size(self):
            return 1

    class _FakeEncoderCache(_FakeEncoder):
        tp_size = 1
        transfer_backend = "zmq"
        _embedding_dims = {"img": 4}
        _element_size = 2

        def __init__(self):
            super().__init__()
            self._smg_item_cache = epd_encoder.PerItemEmbeddingCache(4 * 1024 * 1024)
            self._smg_req_item_identities = {}

    enc = _FakeEncoderCache()
    key0 = b"\x11" * 32
    key2 = b"\x33" * 32
    emb0 = _FakeTensor(32)
    emb2 = _FakeTensor(64)
    enc._smg_item_cache.put(key0, emb0)
    enc._smg_item_cache.put(key2, emb2)

    owner = epd_encoder.NativeEncoder(
        {"max_receivers": 2},
        SimpleNamespace(encoder=enc, scheduler=SimpleNamespace()),
        reserve_cpu=lambda n: reserved.append(n) or object(),
    )

    # 1. All hit keys present: pins both embeddings, reserves host bytes, attaches inline pixels.
    receipt = await owner.execute(
        {
            "rid": "r-partial-ok",
            "prefill_host": "10.0.0.1",
            "remaining_ms": 5000,
            "embedding_tokens": 12,
            "item_count": 3,
            "modality": "image",
            "artifact_v2": {
                "kind": "partial_cache_hit",
                "hit_indices": [0, 2],
                "miss_indices": [1],
                "item_keys": [key0.hex(), key2.hex()],
                "grid_thw": [[1, 2, 2], [1, 2, 2]],
                "token_counts": [4, 4],
                "shm_name": None,
                "shm_nbytes": 0,
                "batches": [{"grid_thw": [[1, 2, 2]]}],
            },
        },
        b"miss-pixels",
    )
    assert receipt["released"] is True
    assert receipt["error"] is None
    assert len(dispatched) == 1
    art_sent = dispatched[0]
    assert art_sent["pinned_embeddings"] == [emb0, emb2]
    assert art_sent["inline_pixels"] == b"miss-pixels"
    # 12 tokens * 4 dims * 2 bytes * (tp_size=1 + 1) = 192 staging bytes + 32 + 64 pinned bytes.
    assert reserved == [288]

    # 2. Race eviction of one hit key: returns cache_miss without running pipeline and unlinks SHM.
    missing_hex = "99" * 32
    miss_receipt = await owner.execute(
        {
            "rid": "r-partial-evicted",
            "prefill_host": "10.0.0.1",
            "remaining_ms": 5000,
            "embedding_tokens": 12,
            "item_count": 3,
            "modality": "image",
            "artifact_v2": {
                "kind": "partial_cache_hit",
                "hit_indices": [0, 2],
                "miss_indices": [1],
                "item_keys": [key0.hex(), missing_hex],
                "grid_thw": [[1, 2, 2], [1, 2, 2]],
                "token_counts": [4, 4],
                "shm_name": "smg-epd-evicted-miss",
                "shm_nbytes": 16,
                "batches": [{"grid_thw": [[1, 2, 2]]}],
            },
        },
        b"",
    )
    assert miss_receipt["released"] is True
    assert miss_receipt["cache_miss"] is True
    assert missing_hex in miss_receipt["cache_evicted"]
    assert len(dispatched) == 1, "pipeline must not execute on partial_cache_hit race eviction"
    assert "r-partial-evicted" not in owner.entries
    assert unlinked == ["smg-epd-evicted-miss"]

    # 3. Non-image modality or malformed indices reject before entry registration and unlink SHM.
    bad_cases = [
        (
            "r-partial-video",
            "video",
            [0],
            [1],
            [key0.hex()],
            [[1, 2, 2]],
            [4],
            "smg-epd-bad-video",
        ),
        (
            "r-partial-overlap",
            "image",
            [0],
            [0],
            [key0.hex()],
            [[1, 2, 2]],
            [4],
            "smg-epd-bad-overlap",
        ),
        (
            "r-partial-key-mismatch",
            "image",
            [0],
            [1],
            [key0.hex(), key2.hex()],
            [[1, 2, 2]],
            [4],
            "smg-epd-bad-keys",
        ),
    ]
    for rid, modality, hit_idx, miss_idx, keys, grids, counts, shm_name in bad_cases:
        with pytest.raises(epd_encoder.Rejected) as exc_info:
            await owner.execute(
                {
                    "rid": rid,
                    "prefill_host": "10.0.0.1",
                    "remaining_ms": 5000,
                    "embedding_tokens": 12,
                    "item_count": 2,
                    "modality": modality,
                    "artifact_v2": {
                        "kind": "partial_cache_hit",
                        "hit_indices": hit_idx,
                        "miss_indices": miss_idx,
                        "item_keys": keys,
                        "grid_thw": grids,
                        "token_counts": counts,
                        "shm_name": shm_name,
                        "shm_nbytes": 16,
                        "batches": [{"grid_thw": [[1, 2, 2]]}],
                    },
                },
                b"",
            )
        assert exc_info.value.code == epd_encoder.grpc.StatusCode.INVALID_ARGUMENT
        assert rid not in owner.entries
        assert shm_name in unlinked


@pytest.mark.asyncio
async def test_partial_cache_hit_end_to_end_cached_direct_embedding(monkeypatch):
    """partial_cache_hit runs ViT only for misses, preserves order, and populates cache."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "4")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(EncoderPreprocessResult=SimpleNamespace),
    )

    ns = epd_encoder._build_stable_identity_namespace(
        SimpleNamespace(model_type="qwen3_vl", _embedding_dtype="bfloat16"), "smg-image-grid-v1"
    )
    forward_indices = []

    class FakeEncoder(_FakeEncoder):
        tp_size = 1
        _has_native_item_cache = True
        _embedding_dims = {"img": 4}

        def __init__(self):
            super().__init__()
            self._smg_item_cache = epd_encoder.PerItemEmbeddingCache(4 * 1024 * 1024)
            self.preprocessor = SimpleNamespace(
                get_num_patches=lambda row, _mod: int(row[0]) * int(row[1]) * int(row[2])
            )

        def _build_model_mm_items(self, mm_feature, preprocess_result, indices, modality):
            grid = preprocess_result.grid_thw
            offsets = [0]
            cur = 0
            for row in grid.tolist():
                cur += self.preprocessor.get_num_patches(row, modality)
                offsets.append(cur)
            return [(idx, mm_feature[offsets[idx] : offsets[idx + 1]]) for idx in indices]

    enc = FakeEncoder()
    key0 = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "11" * 32, [1, 2, 2])
    key2 = epd_encoder._derive_item_key_from_rust_hash(ns, "IMAGE", "33" * 32, [1, 2, 2])
    emb0 = torch.full((1, 4), 42.0)
    emb2 = torch.full((1, 4), 30.0)
    enc._smg_item_cache.put(key0, emb0)
    enc._smg_item_cache.put(key2, emb2)

    bytes_m1 = struct.pack("4f", 1.0, 2.0, 3.0, 4.0)
    bytes_m3 = struct.pack("4f", 5.0, 5.0, 5.0, 5.0)
    req = {
        "req_id": "r-partial-e2e",
        "mm_items": [
            {
                epd_encoder.ARTIFACT_V2_KEY: {
                    "kind": "partial_cache_hit",
                    "hit_indices": [0, 2],
                    "miss_indices": [1, 3],
                    "item_keys": [key0.hex(), key2.hex()],
                    "grid_thw": [[1, 2, 2], [1, 2, 2]],
                    "token_counts": [1, 1],
                    "pinned_embeddings": [emb0, emb2],
                    "shm_name": None,
                    "shm_nbytes": 0,
                    "inline_pixels": bytes_m1 + bytes_m3,
                    "batches": [
                        {
                            "pixel_dtype": "float32",
                            "pixel_shape": [8, 1],
                            "pixel_offset": 0,
                            "pixel_nbytes": len(bytes_m1) + len(bytes_m3),
                            "grid_thw": [[1, 2, 2], [1, 2, 2]],
                            "placeholder_lengths": [1, 1],
                            "item_hashes": ["22" * 32, "44" * 32],
                        }
                    ],
                }
            },
            None,
            None,
            None,
        ],
    }

    bridge = epd_encoder.RustPreprocessorBridge(
        enc.preprocessor, 4096, stable_identity_ns=ns, tp_size=1
    )
    preproc, items_per_req = bridge._materialize_batch([req], SimpleNamespace(name="IMAGE"))
    assert items_per_req == [4]

    def get_feature_fn(mm_items):
        forward_indices.append([idx for idx, _ in mm_items])
        return torch.cat(
            [feat.sum(dim=0, keepdim=True).expand(1, 4).clone() for _, feat in mm_items]
        )

    async def fallback(*_a, **_kw):
        raise AssertionError("original must not run on partial_cache_hit")

    ctx = SimpleNamespace(
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=4,
        mm_feature=preproc.mm_inputs["pixel_values"],
        preprocess_result=preproc,
        get_feature_fn=get_feature_fn,
    )
    out = await epd_encoder.cached_compute_direct_embedding(fallback, enc, ctx, keep_on_gpu=False)
    assert forward_indices == [[0, 1]], "ViT must execute only on the two remapped miss items"
    assert torch.equal(out[0:1], torch.full((1, 4), 42.0))
    assert torch.equal(out[1:2], torch.full((1, 4), 10.0))
    assert torch.equal(out[2:3], torch.full((1, 4), 30.0))
    assert torch.equal(out[3:4], torch.full((1, 4), 20.0))
    assert enc._smg_item_cache.contains(preproc._smg_item_keys[1])
    assert enc._smg_item_cache.contains(preproc._smg_item_keys[3])


_FAKE_DTYPE_WIDTH = {"uint8": 1, "float16": 2, "bfloat16": 2, "float32": 4, "int64": 8}


class _HitFakeDevice:
    """Minimal device-agnostic stand-in for ``torch.device`` in torch-less CI."""

    def __init__(self, spec, index=None):
        if isinstance(spec, _HitFakeDevice):
            self.type, self.index = spec.type, spec.index
        elif ":" in str(spec):
            kind, idx = str(spec).split(":", 1)
            self.type, self.index = kind, int(idx)
        else:
            self.type, self.index = str(spec), index

    def __eq__(self, other):
        return (
            isinstance(other, _HitFakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __repr__(self):
        return f"device(type={self.type!r}, index={self.index!r})"


class _HitFakeTensor:
    """Byte-backed tensor stand-in supporting slices, pinning, and copy tracking."""

    def __init__(self, buf, offset, shape, dtype, device, *, pinned=False, recorder=None):
        self._buf, self._offset = buf, offset
        self.shape, self.dtype = tuple(shape), dtype
        self.device, self._pinned, self._recorder = _HitFakeDevice(device), bool(pinned), recorder
        self._elem_size = _FAKE_DTYPE_WIDTH[dtype]
        self.nbytes = math.prod(self.shape) * self._elem_size
        self.ndim = len(self.shape)
        self._base_addr = (
            ctypes.addressof((ctypes.c_ubyte * len(buf)).from_buffer(buf)) if len(buf) else 0
        )

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return self._elem_size

    def data_ptr(self):
        return self._base_addr + self._offset

    def is_pinned(self):
        return self._pinned

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self if self.device.type == "cpu" else self.to(device="cpu", copy=True)

    def clone(self, memory_format=None):
        del memory_format
        if self._recorder is not None:
            self._recorder["clones"].append(self.shape)
        return _HitFakeTensor(
            bytearray(self.raw_bytes()),
            0,
            self.shape,
            self.dtype,
            self.device,
            recorder=self._recorder,
        )

    def to(self, device=None, copy=False, non_blocking=False, memory_format=None):
        del memory_format
        target = self.device if device is None else _HitFakeDevice(device)
        if self._recorder is not None:
            self._recorder["to_calls"].append((self.device, target, copy, non_blocking))
        if not copy and target == self.device:
            return self
        return _HitFakeTensor(
            bytearray(self.raw_bytes()), 0, self.shape, self.dtype, target, recorder=self._recorder
        )

    def __getitem__(self, slc):
        assert isinstance(slc, slice)
        start = 0 if slc.start is None else slc.start
        stop = self.shape[0] if slc.stop is None else slc.stop
        row_bytes = (math.prod(self.shape[1:]) if len(self.shape) > 1 else 1) * self._elem_size
        return _HitFakeTensor(
            self._buf,
            self._offset + start * row_bytes,
            (stop - start, *self.shape[1:]),
            self.dtype,
            self.device,
            pinned=self._pinned,
            recorder=self._recorder,
        )

    def view(self, dtype):
        width = _FAKE_DTYPE_WIDTH[dtype]
        assert self.nbytes % width == 0
        return _HitFakeTensor(
            self._buf,
            self._offset,
            (self.nbytes // width,),
            dtype,
            self.device,
            pinned=self._pinned,
            recorder=self._recorder,
        )

    def reshape(self, shape):
        shape = tuple(shape)
        assert math.prod(shape) * self._elem_size == self.nbytes
        return _HitFakeTensor(
            self._buf,
            self._offset,
            shape,
            self.dtype,
            self.device,
            pinned=self._pinned,
            recorder=self._recorder,
        )

    def copy_(self, src, non_blocking=False):
        assert self.nbytes == src.nbytes
        if self._recorder is not None:
            self._recorder["copies"].append(
                (self.device, src.device, src.is_pinned(), non_blocking, self.nbytes)
            )
        self._buf[self._offset : self._offset + self.nbytes] = src._buf[
            src._offset : src._offset + src.nbytes
        ]
        return self

    def raw_bytes(self):
        return bytes(self._buf[self._offset : self._offset + self.nbytes])


def _install_hit_fake_torch(
    monkeypatch,
    *,
    device_type="cuda",
    event_cls=None,
    device_mod=None,
    stream_sync=None,
    device_sync=None,
):
    """Install a device-agnostic fake ``torch`` module forbidding ``torch.cat`` on the hit path."""
    monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)
    rec = {
        "copies": [],
        "to_calls": [],
        "clones": [],
        "empty_calls": [],
        "events_synced": 0,
        "stream_syncs": 0,
        "device_syncs": 0,
    }

    class _SimpleEvent:
        def record(self, _stream=None):
            return None

        def query(self):
            return True

        def synchronize(self):
            rec["events_synced"] += 1

    def _default_stream_sync():
        rec["stream_syncs"] += 1
        if stream_sync is not None:
            stream_sync()

    def _default_device_sync(_dev=None):
        rec["device_syncs"] += 1
        if device_sync is not None:
            device_sync()

    resolved_device_mod = (
        device_mod
        if device_mod is not None
        else SimpleNamespace(
            Event=event_cls or _SimpleEvent,
            current_stream=lambda _dev: SimpleNamespace(synchronize=_default_stream_sync),
            synchronize=_default_device_sync,
            current_device=lambda: 0,
        )
    )

    def _empty(shape, dtype="float32", device="cpu"):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        dev = _HitFakeDevice(device)
        rec["empty_calls"].append((shape, dtype, dev))
        return _HitFakeTensor(
            bytearray(math.prod(shape) * _FAKE_DTYPE_WIDTH[dtype]),
            0,
            shape,
            dtype,
            dev,
            recorder=rec,
        )

    def _split(tensor, sizes, dim=0):
        assert dim == 0
        out, off = [], 0
        for sz in sizes:
            out.append(tensor[off : off + sz])
            off += sz
        return tuple(out)

    def _get_device_module(dev_type):
        if dev_type == device_type and dev_type != "cpu":
            return resolved_device_mod
        raise RuntimeError(f"unsupported device module {dev_type}")

    fake_torch = SimpleNamespace(
        Tensor=_HitFakeTensor,
        device=_HitFakeDevice,
        uint8="uint8",
        float32="float32",
        contiguous_format="contiguous",
        no_grad=nullcontext,
        inference_mode=nullcontext,
        empty=_empty,
        split=_split,
        cat=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("hot path must not allocate via torch.cat")
        ),
        get_device_module=_get_device_module,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return fake_torch, rec


def _make_hit_tensor(fill_byte, rows, cols, device, *, pinned=False, recorder=None):
    """Build a deterministic byte-filled fake tensor of shape ``(rows, cols)``."""
    return _HitFakeTensor(
        bytearray([fill_byte]) * (rows * cols * 4),
        0,
        (rows, cols),
        "float32",
        device,
        pinned=pinned,
        recorder=recorder,
    )


def _make_hit_ctx(
    keys, token_counts, feature_map, *, device, recorder, items_per_req=None, req_id="req-hit"
):
    """Build a minimal EncodeContext stand-in for ``cached_compute_direct_embedding``."""

    def _get_feature_fn(mm_items):
        chunks = [feature_map[idx] for idx in mm_items]
        buf = bytearray()
        for c in chunks:
            buf.extend(c.raw_bytes())
        return _HitFakeTensor(
            buf,
            0,
            (sum(c.shape[0] for c in chunks), chunks[0].shape[1]),
            chunks[0].dtype,
            device,
            recorder=recorder,
        )

    ctx = SimpleNamespace(
        req_id=req_id,
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=len(keys),
        mm_feature=None,
        preprocess_result=SimpleNamespace(
            _smg_item_keys=list(keys), token_counts=list(token_counts)
        ),
        get_feature_fn=_get_feature_fn,
    )
    if items_per_req is not None:
        ctx.items_per_req = list(items_per_req)
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("device_spec", ["cuda:0", "npu:1", "xpu:0", "musa:0", "cpu"])
async def test_item_cache_device_agnostic_single_multi_and_partial_hit_without_extra_copies(
    monkeypatch, device_spec
):
    """All device backends assemble single/multi/partial hits into one buffer with zero torch.cat."""
    is_cpu = device_spec == "cpu"
    dev_type, dev_idx = (
        ("cpu", None) if is_cpu else (device_spec.split(":")[0], int(device_spec.split(":")[1]))
    )
    _fake_torch, rec = _install_hit_fake_torch(monkeypatch, device_type=dev_type)
    dev = _HitFakeDevice(dev_type, dev_idx)
    cache = epd_encoder.PerItemEmbeddingCache(4096)
    forward_indices = []
    encoder = SimpleNamespace(
        tp_size=1,
        device=dev_type,
        gpu_id=dev_idx,
        _smg_item_cache_budget_bytes=cache.max_bytes,
        _smg_item_cache=cache,
        _build_model_mm_items=lambda _f, _p, idxs, _m: (
            forward_indices.append(list(idxs)) or list(idxs)
        ),
    )
    t0 = _make_hit_tensor(0x11, 2, 4, dev, recorder=rec)
    t1 = _make_hit_tensor(0x22, 3, 4, dev, recorder=rec)
    t2 = _make_hit_tensor(0x33, 1, 4, dev, recorder=rec)
    k0, k1, k2 = b"k0" * 16, b"k1" * 16, b"k2" * 16

    async def fallback(*_a, **_kw):
        pytest.fail("item cache path must handle image requests")

    # 1. Full miss returns miss_embedding directly with zero torch.cat or extra clones.
    out_miss = await epd_encoder.cached_compute_direct_embedding(
        fallback,
        encoder,
        _make_hit_ctx([k0, k1], [2, 3], {0: t0, 1: t1}, device=dev, recorder=rec),
        keep_on_gpu=True,
    )
    assert forward_indices == [[0, 1]] and out_miss.device == dev
    assert out_miss.raw_bytes() == t0.raw_bytes() + t1.raw_bytes()
    assert rec["clones"] == []

    # Replace k0 with a pinned host buffer on accelerators to verify non-blocking H2D + sync.
    if not is_cpu:
        cache.put(k0, _make_hit_tensor(0x11, 2, 4, "cpu", pinned=True, recorder=rec))

    # 2. Consecutive single-item hits allocate distinct target buffers without clone/to/cat.
    rec["copies"].clear()
    rec["to_calls"].clear()
    rec["empty_calls"].clear()
    hit_a = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, _make_hit_ctx([k0], [2], {}, device=dev, recorder=rec), keep_on_gpu=True
    )
    hit_b = await epd_encoder.cached_compute_direct_embedding(
        fallback, encoder, _make_hit_ctx([k0], [2], {}, device=dev, recorder=rec), keep_on_gpu=True
    )
    assert forward_indices == [[0, 1]]
    assert hit_a.device == dev and hit_b.device == dev
    assert hit_a.raw_bytes() == t0.raw_bytes() and hit_b.raw_bytes() == t0.raw_bytes()
    assert hit_a.data_ptr() != hit_b.data_ptr(), "consecutive single hits must not alias"
    assert rec["clones"] == [] and rec["to_calls"] == []
    assert [nb for *_r, nb, _n in rec["copies"]] == [not is_cpu, not is_cpu]
    if not is_cpu:
        assert rec["events_synced"] >= 2, "pinned H2D must await device event off-loop"

    # 3. Multi-item hit [k1 (pageable), k0 (pinned on accel)] uses one target buffer, no torch.cat.
    rec["copies"].clear()
    rec["empty_calls"].clear()
    out_multi = await epd_encoder.cached_compute_direct_embedding(
        fallback,
        encoder,
        _make_hit_ctx([k1, k0], [3, 2], {}, device=dev, recorder=rec),
        keep_on_gpu=True,
    )
    assert out_multi.device == dev and out_multi.shape == (5, 4)
    assert out_multi.raw_bytes() == t1.raw_bytes() + t0.raw_bytes()
    assert len(rec["empty_calls"]) == 1, "multi-hit must allocate exactly one target buffer"
    assert [nb for *_r, nb, _n in rec["copies"]] == [False, not is_cpu]

    # 4. Partial-hit [k0 (hit), k2 (miss)] assembles into one target buffer with zero torch.cat.
    rec["copies"].clear()
    rec["empty_calls"].clear()
    out_partial = await epd_encoder.cached_compute_direct_embedding(
        fallback,
        encoder,
        _make_hit_ctx([k0, k2], [2, 1], {1: t2}, device=dev, recorder=rec),
        keep_on_gpu=True,
    )
    assert forward_indices == [[0, 1], [1]]
    assert out_partial.device == dev and out_partial.shape == (3, 4)
    assert out_partial.raw_bytes() == t0.raw_bytes() + t2.raw_bytes()
    assert len(rec["empty_calls"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("device_spec", ["cuda:0", "npu:0"])
async def test_item_cache_direct_prestaged_mooncake_pool_avoids_second_device_copy(
    monkeypatch, device_spec
):
    """Single-request cache hits stage straight into MooncakeStagingPool with zero GPU->GPU copy."""
    dev_type, dev_idx = device_spec.split(":")[0], int(device_spec.split(":")[1])
    _fake_torch, rec = _install_hit_fake_torch(monkeypatch, device_type=dev_type)
    dev = _HitFakeDevice(dev_type, dev_idx)
    registered, staged_batches = {}, []
    engine = SimpleNamespace(
        register=lambda ptr, n: registered.__setitem__(ptr, n),
        deregister=lambda ptr: registered.pop(ptr, None),
    )
    cache = epd_encoder.PerItemEmbeddingCache(8192)
    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device=dev_type,
        gpu_id=dev_idx,
        engine=engine,
        _smg_item_cache_budget_bytes=cache.max_bytes,
        _smg_item_cache=cache,
        _register_shared_mr=lambda *_a: pytest.fail("pool must handle staging"),
        _deregister_shared_mr=lambda *_a: None,
        _stage_embedding_batch=lambda embs: staged_batches.extend(embs),
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
    )
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 4096)
    pool = epd_encoder._install_mooncake_staging_pool(encoder)
    assert pool is not None

    k0, k1, k2 = b"a" * 32, b"b" * 32, b"c" * 32
    h0 = _make_hit_tensor(0x41, 2, 4, "cpu", pinned=True, recorder=rec)
    h1 = _make_hit_tensor(0x42, 1, 4, "cpu", pinned=True, recorder=rec)
    cache.put(k0, h0)
    cache.put(k1, h1)

    async def fallback(*_a, **_kw):
        pytest.fail("item cache path must handle request")

    try:
        # 1. Single-request all-hit populates pool slot directly; register_shared_mr does zero copy.
        rec["copies"].clear()
        ctx_hit = _make_hit_ctx(
            [k0, k1], [2, 1], {}, device=dev, recorder=rec, items_per_req=[2], req_id="r-hit"
        )
        mm_emb = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx_hit, keep_on_gpu=True
        )
        assert pool.hits == 1 and pool.direct_hits == 0 and pool.in_flight_slots == 1
        assert pool.contains_ptr(mm_emb.data_ptr()) and len(rec["copies"]) == 2

        rec["copies"].clear()
        view_emb = mm_emb[0:3]
        mm_data = SimpleNamespace(req_id="r-hit", embedding=view_emb, _mr_ptr=None)
        encoder._register_shared_mr(mm_data, view_emb)
        assert rec["copies"] == [] and pool.hits == 1 and pool.direct_hits == 1
        assert mm_data._mr_ptr == view_emb.data_ptr()
        assert mm_data.embedding.raw_bytes() == h0.raw_bytes() + h1.raw_bytes()
        assert mm_emb._smg_prestaged_lease.lease is None, (
            "claim must transfer lease ownership off mm_emb"
        )
        assert ctx_hit.preprocess_result._smg_prestaged_lease.lease is None, (
            "claim must transfer lease ownership off encode request context"
        )

        encoder._stage_embedding_batch([mm_data])
        del mm_emb, view_emb
        gc.collect()
        assert pool.in_flight_slots == 1, "mm_data lease must hold slot until deregister"
        encoder._deregister_shared_mr(mm_data)
        assert pool.in_flight_slots == 0

        # 2. Single-request partial-hit also pre-stages directly into pool with zero second copy.
        m2 = _make_hit_tensor(0x43, 1, 4, dev, recorder=rec)
        ctx_partial = _make_hit_ctx(
            [k0, k2],
            [2, 1],
            {1: m2},
            device=dev,
            recorder=rec,
            items_per_req=[2],
            req_id="r-partial",
        )
        mm_partial = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx_partial, keep_on_gpu=True
        )
        rec["copies"].clear()
        mm_data_p = SimpleNamespace(req_id="r-partial", embedding=mm_partial, _mr_ptr=None)
        encoder._register_shared_mr(mm_data_p, mm_partial)
        assert rec["copies"] == [] and pool.direct_hits == 2
        assert mm_data_p.embedding.raw_bytes() == h0.raw_bytes() + m2.raw_bytes()
        encoder._deregister_shared_mr(mm_data_p)
        assert pool.in_flight_slots == 0

        # 3. Unclaimed pre-staged tensor + request context reclaims its slot cleanly on abort/GC.
        ctx_unclaimed = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="r-unclaimed"
        )
        unclaimed = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx_unclaimed, keep_on_gpu=True
        )
        assert pool.in_flight_slots == 1
        del unclaimed, ctx_unclaimed
        gc.collect()
        assert pool.in_flight_slots == 0

        # 4. Fused multi-request batch skips pre-staging so per-request slices stage independently.
        hits_before = pool.hits
        fused = await epd_encoder.cached_compute_direct_embedding(
            fallback,
            encoder,
            _make_hit_ctx(
                [k0, k1], [2, 1], {}, device=dev, recorder=rec, items_per_req=[1, 1], req_id="r-f"
            ),
            keep_on_gpu=True,
        )
        assert pool.hits == hits_before and not pool.contains_ptr(fused.data_ptr())
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_prestaged_view_ownership_allocation_identity_and_stage_abort_cleanup(monkeypatch):
    """Request-owned pre-staged leases survive dropping ``out`` and reject unmatched slab views."""
    import inspect

    _fake_torch, rec = _install_hit_fake_torch(monkeypatch, device_type="cuda")
    dev = _HitFakeDevice("cuda", 0)
    registered = {}
    engine = SimpleNamespace(
        register=lambda ptr, n: registered.__setitem__(ptr, n),
        deregister=lambda ptr: registered.pop(ptr, None),
    )
    cache = epd_encoder.PerItemEmbeddingCache(8192)
    stage_fail = [False]

    async def _orig_stage_embeddings(_ctx, _reqs, _emb, *, keep_on_gpu=False):
        if stage_fail[0]:
            raise RuntimeError("staging aborted before register")
        return []

    fallback_regs = []
    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device="cuda",
        gpu_id=0,
        engine=engine,
        _smg_item_cache_budget_bytes=cache.max_bytes,
        _smg_item_cache=cache,
        _register_shared_mr=lambda mm, emb: fallback_regs.append((mm.req_id, emb.data_ptr())),
        _deregister_shared_mr=lambda *_a: None,
        _stage_embeddings=_orig_stage_embeddings,
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
    )
    # 256-byte one-slot pool (matches MooncakeStagingPool._ALIGN = 256).
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 256)
    pool = epd_encoder._install_mooncake_staging_pool(encoder)
    assert pool is not None
    assert inspect.iscoroutinefunction(encoder._stage_embeddings)

    k0, k1 = b"v" * 32, b"w" * 32
    h0 = _make_hit_tensor(0x55, 2, 4, "cpu", pinned=True, recorder=rec)
    h1 = _make_hit_tensor(0xAA, 2, 4, "cpu", pinned=True, recorder=rec)
    cache.put(k0, h0)
    cache.put(k1, h1)

    async def fallback(*_a, **_kw):
        pytest.fail("item cache path must handle request")

    try:
        # 1. Dropping ``out1`` while ``ctx1`` and ``view1 = out1[:]`` stay alive keeps slot 0 pinned.
        ctx1 = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-1"
        )
        out1 = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx1, keep_on_gpu=True
        )
        view1 = out1[:]
        del out1
        gc.collect()
        assert pool.in_flight_slots == 1, "encode request must retain lease while view1 is live"

        # A second hit in the 1-slot pool must fall back off-pool instead of overwriting view1.
        ctx2 = _make_hit_ctx(
            [k1], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-2"
        )
        out2 = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx2, keep_on_gpu=True
        )
        assert not pool.contains_ptr(out2.data_ptr())
        assert view1.raw_bytes() == h0.raw_bytes(), "second hit must not overwrite live view1"

        # Same-size reshaped view for req-1 claims the verified lease and retains it past staging.
        reshaped1 = view1.reshape((4, 2))
        mm_data1 = SimpleNamespace(req_id="req-1", embedding=reshaped1, _mr_ptr=None)
        encoder._register_shared_mr(mm_data1, reshaped1)
        assert pool.direct_hits == 1 and mm_data1.embedding.raw_bytes() == h0.raw_bytes()
        assert ctx1.preprocess_result._smg_prestaged_lease.lease is None
        await encoder._stage_embeddings(ctx1, [{"req_id": "req-1"}], reshaped1)
        assert pool.in_flight_slots == 1, "verified lease must survive _stage_embeddings exit"
        out_other = await epd_encoder.cached_compute_direct_embedding(
            fallback,
            encoder,
            _make_hit_ctx(
                [k1], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-2b"
            ),
            keep_on_gpu=True,
        )
        assert not pool.contains_ptr(out_other.data_ptr())
        assert mm_data1.embedding.raw_bytes() == h0.raw_bytes()
        encoder._deregister_shared_mr(mm_data1)
        assert pool.in_flight_slots == 0

        # 2. Aborted request's stale view and mismatched sub-slices are rejected before orig_register.
        ctx3 = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-aborted"
        )
        out3 = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx3, keep_on_gpu=True
        )
        stale_view = out3[:]
        stale_ptr = stale_view.data_ptr()
        del out3, ctx3
        gc.collect()
        assert pool.in_flight_slots == 0

        ctx4 = _make_hit_ctx(
            [k1], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-live-4"
        )
        out4 = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx4, keep_on_gpu=True
        )
        assert out4.data_ptr() == stale_ptr and out4.nbytes == stale_view.nbytes

        mm_stale = SimpleNamespace(req_id="req-aborted", embedding=stale_view, _mr_ptr=None)
        with pytest.raises(ValueError, match="unmatched Mooncake staging slab view"):
            encoder._register_shared_mr(mm_stale, stale_view)
        mm_sub = SimpleNamespace(req_id="req-live-4", embedding=out4[0:1], _mr_ptr=None)
        with pytest.raises(ValueError, match="unmatched Mooncake staging slab view"):
            encoder._register_shared_mr(mm_sub, out4[0:1])
        assert fallback_regs == [] and pool.direct_hits == 1
        mm_data4 = SimpleNamespace(req_id="req-live-4", embedding=out4, _mr_ptr=None)
        encoder._register_shared_mr(mm_data4, out4)
        assert pool.direct_hits == 2 and mm_data4.embedding.raw_bytes() == h1.raw_bytes()
        encoder._deregister_shared_mr(mm_data4)
        assert pool.in_flight_slots == 0

        # 3. _stage_embeddings abort eagerly discards unclaimed pre-staged slot even while ctx lives.
        ctx5 = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-stage-abort"
        )
        out5 = await epd_encoder.cached_compute_direct_embedding(
            fallback, encoder, ctx5, keep_on_gpu=True
        )
        assert pool.in_flight_slots == 1
        stage_fail[0] = True
        with pytest.raises(RuntimeError, match="staging aborted"):
            await encoder._stage_embeddings(ctx5, [{"req_id": "req-stage-abort"}], out5)
        assert pool.in_flight_slots == 0, "stage abort must discard unclaimed pre-staged slot"
        assert ctx5.preprocess_result._smg_prestaged_lease.lease is None
        assert out5._smg_prestaged_lease.lease is None
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_stage_embeddings_wrapper_preserves_sync_sglang_0_5_23_batch_encode(monkeypatch):
    """Sync MMEncoder._stage_embeddings (SGLang 0.5.23) stays sync when called by batch_encode."""
    import inspect

    _fake_torch, rec = _install_hit_fake_torch(monkeypatch, device_type="cuda")
    dev = _HitFakeDevice("cuda", 0)
    engine = SimpleNamespace(register=lambda _p, _n: None, deregister=lambda _p: None)
    cache = epd_encoder.PerItemEmbeddingCache(8192)
    staged_items = []
    stage_fail = [False]

    class _SyncStagingEncoder:
        rank = 0
        tp_size = 1
        transfer_backend = "mooncake"
        device = "cuda"
        gpu_id = 0

        def __init__(self):
            self.engine = engine
            self._smg_item_cache_budget_bytes = cache.max_bytes
            self._smg_item_cache = cache

        def _build_model_mm_items(self, _f, _p, idxs, _m):
            return list(idxs)

        def _register_shared_mr(self, _mm, _emb):
            pytest.fail("pool must handle staging")

        def _deregister_shared_mr(self, _mm):
            return None

        def _stage_embedding_batch(self, embs):
            staged_items.extend(embs)

        def _stage_embeddings(self, ctx, requests, mm_embedding, *, keep_on_gpu=False):
            if stage_fail[0]:
                raise RuntimeError("sync staging aborted")
            mm_data = SimpleNamespace(
                req_id=requests[0]["req_id"], embedding=mm_embedding, _mr_ptr=None
            )
            if keep_on_gpu:
                self._register_shared_mr(mm_data, mm_embedding[0 : mm_embedding.shape[0]])
            self._stage_embedding_batch([mm_data])
            return [(mm_embedding.nbytes, mm_embedding.shape[0], mm_embedding.shape[1], None, None)]

        async def batch_encode(self, ctx, requests):
            async def fallback(*_a, **_kw):
                pytest.fail("item cache path must handle request")

            mm_emb = await epd_encoder.cached_compute_direct_embedding(
                fallback, self, ctx, keep_on_gpu=True
            )
            # Mirrors SGLang 0.5.23 server.py: returns sync _stage_embeddings without awaiting.
            return self._stage_embeddings(ctx, requests, mm_emb, keep_on_gpu=True)

    enc = _SyncStagingEncoder()
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 4096)
    pool = epd_encoder._install_mooncake_staging_pool(enc)
    assert pool is not None
    assert not inspect.iscoroutinefunction(enc._stage_embeddings)

    k0 = b"s" * 32
    h0 = _make_hit_tensor(0x3C, 2, 4, "cpu", pinned=True, recorder=rec)
    cache.put(k0, h0)
    try:
        ctx_ok = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="sync-1"
        )
        results = await enc.batch_encode(ctx_ok, [{"req_id": "sync-1"}])
        assert isinstance(results, list) and not inspect.isawaitable(results)
        assert len(results) == 1 and results[0][0] == h0.nbytes
        assert len(staged_items) == 1 and pool.direct_hits == 1
        assert staged_items[0].embedding.raw_bytes() == h0.raw_bytes()
        enc._deregister_shared_mr(staged_items[0])
        assert pool.in_flight_slots == 0

        stage_fail[0] = True
        ctx_abort = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="sync-abort"
        )
        with pytest.raises(RuntimeError, match="sync staging aborted"):
            await enc.batch_encode(ctx_abort, [{"req_id": "sync-abort"}])
        assert pool.in_flight_slots == 0, "sync stage abort must discard unclaimed slot"
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_missing_device_sync_api_forbids_async_copy_and_prestaging(monkeypatch):
    """Non-CPU backends without Event or synchronize stay synchronous and bypass pooled staging."""
    _fake_torch, rec = _install_hit_fake_torch(
        monkeypatch, device_type="npu", device_mod=SimpleNamespace()
    )
    dev = _HitFakeDevice("npu", 0)
    orig_copy = _HitFakeTensor.copy_
    deferred_async_writes = []

    def _delayed_nonblocking_copy(self, src, non_blocking=False):
        if non_blocking and self.device.type != "cpu":
            rec["copies"].append(
                (self.device, src.device, src.is_pinned(), non_blocking, self.nbytes)
            )
            payload = src.raw_bytes()
            dst_buf, dst_off, dst_len = self._buf, self._offset, self.nbytes
            deferred_async_writes.append(
                lambda: dst_buf.__setitem__(slice(dst_off, dst_off + dst_len), payload)
            )
            return self
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(_HitFakeTensor, "copy_", _delayed_nonblocking_copy)

    fallback_registered = {}
    fallback_deregistered = []
    engine = SimpleNamespace(register=lambda _p, _n: None, deregister=lambda _p: None)
    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device="npu",
        gpu_id=0,
        engine=engine,
        _register_shared_mr=lambda mm, emb: (
            fallback_registered.__setitem__(mm.req_id, emb.raw_bytes()),
            setattr(mm, "_mr_ptr", emb.data_ptr()),
        ),
        _deregister_shared_mr=lambda mm: (
            fallback_deregistered.append(mm._mr_ptr),
            setattr(mm, "_mr_ptr", None),
        ),
    )
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 2048)
    pool = epd_encoder._install_mooncake_staging_pool(encoder)
    assert pool is not None
    pinned_hit = _make_hit_tensor(0x55, 2, 4, "cpu", pinned=True, recorder=rec)
    dev_miss = _make_hit_tensor(0x34, 1, 4, dev, recorder=rec)
    try:
        confirmed = [False]
        assert await epd_encoder._sync_and_confirm(None, None, confirmed) == (False, False)
        assert confirmed == [False], "missing sync API must never report copy confirmation"

        rec["copies"].clear()
        out = await epd_encoder._assemble_embedding_slices(
            [pinned_hit, dev_miss],
            dev,
            staging_pool=pool,
            req_id="req-no-sync",
            owner=SimpleNamespace(),
        )
        assert pool.hits == 0 and pool.in_flight_slots == 0
        assert not pool.contains_ptr(out.data_ptr())
        assert [nb for *_r, nb, _n in rec["copies"]] == [False, False], (
            "must not submit non_blocking copies without a usable completion fence"
        )
        expected = pinned_hit.raw_bytes() + dev_miss.raw_bytes()
        assert out.raw_bytes() == expected

        # _register_shared_mr must also bypass pooled async copy without a completion fence.
        mm_data = SimpleNamespace(req_id="req-no-sync", embedding=out, _mr_ptr=None)
        encoder._register_shared_mr(mm_data, out)
        assert deferred_async_writes == [], "no unfenced non_blocking copy may be submitted"
        assert pool.hits == 0 and pool.fallbacks == 1 and pool.in_flight_slots == 0
        assert fallback_registered == {"req-no-sync": expected}
        assert mm_data._mr_ptr == out.data_ptr()

        encoder._deregister_shared_mr(mm_data)
        assert fallback_deregistered == [out.data_ptr()] and mm_data._mr_ptr is None
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_incomplete_event_api_falls_back_to_stream_and_device_fences(monkeypatch):
    """Incomplete events fall back to stream/device fences after copy submission and on rollback."""
    stream_syncs = [0]
    device_syncs = [0]
    pending_writes = []
    dev_sync_observed_pending = []
    fail_device_sync = [False]

    class _NoSyncEvent:
        def record(self, _stream=None):
            return None

    class _NoRecordEvent:
        def synchronize(self):
            return None

    active_event_cls = [_NoSyncEvent]

    def _run_stream_sync():
        stream_syncs[0] += 1
        while pending_writes:
            pending_writes.pop(0)()

    def _run_device_sync(_dev=None):
        device_syncs[0] += 1
        dev_sync_observed_pending.append(len(pending_writes))
        if fail_device_sync[0]:
            raise RuntimeError("device sync failed")
        while pending_writes:
            pending_writes.pop(0)()

    incomplete_mod = SimpleNamespace(
        Event=lambda: active_event_cls[0](),
        current_stream=lambda _dev: SimpleNamespace(synchronize=_run_stream_sync),
        synchronize=_run_device_sync,
    )
    _fake_torch, rec = _install_hit_fake_torch(
        monkeypatch, device_type="cuda", device_mod=incomplete_mod
    )
    orig_copy = _HitFakeTensor.copy_

    def _deferred_nonblocking_copy(self, src, non_blocking=False):
        if non_blocking and self.device.type != "cpu":
            rec["copies"].append(
                (self.device, src.device, src.is_pinned(), non_blocking, self.nbytes)
            )
            payload = src.raw_bytes()
            dst_buf, dst_off, dst_len = self._buf, self._offset, self.nbytes
            pending_writes.append(
                lambda: dst_buf.__setitem__(slice(dst_off, dst_off + dst_len), payload)
            )
            return self
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(_HitFakeTensor, "copy_", _deferred_nonblocking_copy)

    dev = _HitFakeDevice("cuda", 0)
    event, stream, dev_sync = epd_encoder._prepare_device_sync(dev)
    assert event is None and stream is not None and callable(dev_sync)

    # Direct rollback drain with an incomplete event still falls through to stream/device fences.
    assert epd_encoder._drain_device_copy(event=_NoSyncEvent(), stream=stream, device_sync=dev_sync)
    assert stream_syncs[0] == 1

    # 1. Assembly with event missing synchronize() defers copy until device_sync runs AFTER copy.
    engine = SimpleNamespace(register=lambda _p, _n: None, deregister=lambda _p: None)
    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device="cuda",
        gpu_id=0,
        engine=engine,
        _register_shared_mr=lambda *_a: pytest.fail("pool must handle staging"),
        _deregister_shared_mr=lambda *_a: None,
    )
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 2048)
    pool = epd_encoder._install_mooncake_staging_pool(encoder)
    assert pool is not None
    pinned_hit = _make_hit_tensor(0x44, 2, 4, "cpu", pinned=True, recorder=rec)
    try:
        owner = SimpleNamespace()
        out = await epd_encoder._assemble_embedding_slices(
            [pinned_hit], dev, staging_pool=pool, req_id="req-nosync-ev", owner=owner
        )
        assert device_syncs[0] == 1 and dev_sync_observed_pending == [1]
        assert not pending_writes and pool.in_flight_slots == 1
        assert out.raw_bytes() == pinned_hit.raw_bytes()
        pool.discard_prestaged("req-nosync-ev")
        assert pool.in_flight_slots == 0

        # 2. Fallback MR registration with event missing record() and failing device_sync still
        #    drains via the unused issuing stream and releases the slot.
        active_event_cls[0] = _NoRecordEvent
        fail_device_sync[0] = True
        stream_syncs[0] = 0
        dev_src = _make_hit_tensor(0x77, 2, 4, dev, recorder=rec)
        mm_fb = SimpleNamespace(req_id="req-fb-drain", embedding=dev_src, _mr_ptr=None)
        with pytest.raises(RuntimeError, match="device sync failed"):
            encoder._register_shared_mr(mm_fb, dev_src)
        assert stream_syncs[0] == 1 and not pending_writes, (
            "rollback must drain pending write via unused stream after device_sync fails"
        )
        assert pool.in_flight_slots == 0 and not pool._pinned_failed_slots
    finally:
        pending_writes.clear()
        pool.close()


@pytest.mark.asyncio
async def test_quarantined_id_cache_hit_retains_staging_reservation_and_reports_unreleased(
    monkeypatch,
):
    """Only requests participating in an unconfirmed failed batch are quarantined and unreleased."""
    import weakref

    active_reservations = [0]

    class _Reservation:
        def __init__(self, nbytes):
            self.nbytes = nbytes
            active_reservations[0] += nbytes

        def __del__(self):
            active_reservations[0] -= self.nbytes

    class _BrokenEvent:
        def record(self, _stream=None):
            return None

        def query(self):
            return False

        def synchronize(self):
            raise RuntimeError("event sync failed")

    _fake_torch, rec = _install_hit_fake_torch(
        monkeypatch,
        device_type="cuda",
        event_cls=_BrokenEvent,
        stream_sync=lambda: (_ for _ in ()).throw(RuntimeError("stream sync failed")),
        device_sync=lambda: (_ for _ in ()).throw(RuntimeError("device sync failed")),
    )
    dev = _HitFakeDevice("cuda", 0)
    cache = epd_encoder.PerItemEmbeddingCache(96)
    hit_key = b"z" * 32
    other_key = b"x" * 32
    hit_tensor = _make_hit_tensor(0x66, 2, 4, "cpu", pinned=True, recorder=rec)
    other_tensor = _make_hit_tensor(0x22, 2, 4, "cpu", pinned=True, recorder=rec)
    miss_tensor = _make_hit_tensor(0x99, 2, 4, dev, recorder=rec)
    evicted_ref = weakref.ref(hit_tensor)
    cache.put(hit_key, hit_tensor)
    cache.put(other_key, other_tensor)
    del hit_tensor, other_tensor

    async def _noop_async(_rid):
        return None

    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device="cuda",
        gpu_id=0,
        _smg_item_cache_budget_bytes=96,
        _smg_item_cache=cache,
        _smg_reserve_cpu_bytes=lambda n: _Reservation(n),
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
        abandon_request=_noop_async,
        release_request=_noop_async,
        clear_abandoned_request=lambda _rid: None,
    )

    class _GridTensor:
        def __init__(self, rows):
            self.rows = [list(r) for r in rows]
            self.dtype = "int64"
            self.ndim = 2
            self.shape = (len(self.rows), 3)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            if isinstance(idx, list):
                return _GridTensor([self.rows[i] for i in idx])
            return self.rows[idx]

    class _FakePreprocessResult:
        def __init__(self, mm_inputs, grid_thw, token_counts):
            self.mm_inputs = mm_inputs
            self.grid_thw = grid_thw
            self.token_counts = token_counts

    bridge = epd_encoder.RustPreprocessorBridge(
        SimpleNamespace(get_num_patches=lambda _r, _m: 4),
        max_artifact_bytes=1024,
        stable_identity_ns=b"ns",
        tp_size=1,
        item_cache_enabled=True,
    )

    async def _fallback(*_a, **_kw):
        pytest.fail("item cache path must handle request")

    cancel_gate = asyncio.Event()
    failed_done = asyncio.Event()
    cancelled_after_fail = [False]
    forward_calls = []

    async def _fake_execute_pipeline(enc, _submitter, native, **_kw):
        rid = native["req_id"]
        if rid == "rid-delivered":
            # Independently delivered hit sharing ``hit_key`` completes cleanly.
            entry = native_encoder.entries[rid]
            entry.delivered.set()
            return
        if rid == "rid-cancelled":
            # Unrelated overlapping request waits until failed batch completes, then cancels.
            cancel_gate.set()
            await asyncio.wait_for(failed_done.wait(), timeout=2.0)
            cancelled_after_fail[0] = True
            raise asyncio.CancelledError
        # Materialize a mixed V2 batch (compact miss + ID-cache hit) via a single-pass iterator,
        # placing the ID-cache-hit request second so partial-hit assembly must use _smg_batch_rids.
        pinned = native["mm_items"][0][epd_encoder.ARTIFACT_V2_KEY]["pinned_embeddings"]
        req_first = {
            "req_id": "rid-fused-first",
            "mm_items": [
                {
                    epd_encoder.ARTIFACT_V2_KEY: {
                        "kind": "compact",
                        "shm_name": None,
                        "shm_nbytes": 0,
                        "inline_pixels": bytes(16),
                        "batches": [
                            {
                                "pixel_dtype": "float32",
                                "pixel_shape": [4, 1],
                                "pixel_offset": 0,
                                "pixel_nbytes": 16,
                                "grid_thw": [[1, 2, 2]],
                                "placeholder_lengths": [2],
                                "item_hashes": ["aa" * 32],
                            }
                        ],
                    }
                }
            ],
        }
        req_second = {
            "req_id": rid,
            "mm_items": [
                {
                    epd_encoder.ARTIFACT_V2_KEY: {
                        "kind": "cache_hit",
                        "item_keys": [hit_key.hex()],
                        "grid_thw": [[1, 2, 2]],
                        "token_counts": [2],
                        "pinned_embeddings": [pinned[0]],
                    }
                }
            ],
        }
        orig_cat = _fake_torch.cat
        _fake_torch.int64 = "int64"
        _fake_torch.float16 = "float16"
        _fake_torch.bfloat16 = "bfloat16"
        _fake_torch.frombuffer = lambda buf, dtype, count, offset=0: _HitFakeTensor(
            bytearray(buf), offset, (count,), dtype, "cpu", recorder=rec
        )
        _fake_torch.tensor = lambda rows, dtype=None: _GridTensor(rows)
        _fake_torch.cat = lambda seq, dim=0: _GridTensor([r for g in seq for r in g.rows])
        try:
            preproc, items_per_req = bridge._materialize_batch(
                iter([req_first, req_second]), SimpleNamespace(name="IMAGE")
            )
        finally:
            _fake_torch.cat = orig_cat
        assert preproc._smg_batch_rids == ("rid-fused-first", rid)
        ctx = SimpleNamespace(
            req_id="rid-fused-first",
            is_health_check=False,
            modality=SimpleNamespace(name="IMAGE"),
            num_items=2,
            mm_feature=preproc.mm_inputs["pixel_values"],
            preprocess_result=preproc,
            items_per_req=items_per_req,
            get_feature_fn=lambda mm_items: forward_calls.append(list(mm_items)) or miss_tensor,
        )
        try:
            await epd_encoder.cached_compute_direct_embedding(_fallback, enc, ctx, keep_on_gpu=True)
        finally:
            failed_done.set()

    published_errors = []
    fake_server = SimpleNamespace(
        meta_registry=SimpleNamespace(
            publish=lambda rid, *a, error=None: asyncio.sleep(
                0, result=published_errors.append((rid, error))
            )
        )
    )
    fake_runtime = SimpleNamespace(execute_encode_pipeline=_fake_execute_pipeline)
    fake_preprocessor = SimpleNamespace(EncoderPreprocessResult=_FakePreprocessResult)
    fake_req_types = SimpleNamespace(
        Modality=SimpleNamespace(from_str=lambda s: SimpleNamespace(name=s.upper()))
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.encoder.server", fake_server)
    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.encoder.runtime", fake_runtime)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.disaggregation.encoder.preprocessor", fake_preprocessor
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.req_types", fake_req_types)

    native_encoder = epd_encoder.NativeEncoder(
        {"max_images": 16},
        SimpleNamespace(encoder=encoder, scheduler=None, send_sockets=None),
        reserve_cpu=lambda n: _Reservation(n),
    )

    def _cmd(rid, key_bytes):
        return {
            "rid": rid,
            "remaining_ms": 5000,
            "prefill_host": "127.0.0.1:0",
            "num_parts": 1,
            "part_idx": 0,
            "item_count": 1,
            "embedding_tokens": 2,
            "modality": "image",
            "artifact_v2": {"kind": "cache_hit", "item_keys": [key_bytes.hex()]},
        }

    cancel_task = None
    try:
        # Start overlapping cancelled hit on another key, run failed fused batch (non-first hit),
        # and run an independently delivered hit sharing the exact same cached tensor.
        cancel_task = asyncio.create_task(
            native_encoder.execute(_cmd("rid-cancelled", other_key), b"")
        )
        await asyncio.wait_for(cancel_gate.wait(), timeout=2.0)
        failed_receipt = await native_encoder.execute(_cmd("rid-fused-hit", hit_key), b"")
        cancel_receipt = await asyncio.wait_for(cancel_task, timeout=2.0)
        delivered_receipt = await native_encoder.execute(_cmd("rid-delivered", hit_key), b"")

        assert forward_calls == [[0]], (
            "mixed batch must execute the partial-hit ViT forward path for the compact miss"
        )
        assert failed_receipt["released"] is False, (
            "non-first ID-cache hit in failed fused batch must report released=False"
        )
        assert "event sync failed" in failed_receipt["error"]
        assert cancelled_after_fail[0] is True, (
            "overlapping request must cancel after failed_done instead of timing out"
        )
        assert cancel_receipt["released"] is True and cancel_receipt["error"] == "CancelledError", (
            "overlapping cancelled hit outside the failed batch must still release cleanly"
        )
        assert delivered_receipt["released"] is True and delivered_receipt["error"] is None, (
            "independently delivered hit sharing a cached tensor must not be quarantined"
        )
        # Evict hit_key from cache so only the quarantined copy retains it.
        cache.put(b"e" * 32, _make_hit_tensor(0x11, 2, 4, "cpu", recorder=rec))
        cache.put(b"f" * 32, _make_hit_tensor(0x12, 2, 4, "cpu", recorder=rec))
        cache.put(b"g" * 32, _make_hit_tensor(0x13, 2, 4, "cpu", recorder=rec))
        await asyncio.sleep(0.05)
        gc.collect()
        assert evicted_ref() is not None, "evicted ID-cache hit must remain pinned"
        assert active_reservations[0] == 32, (
            "only the quarantined entry's 32-byte reservation should remain charged"
        )
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            await asyncio.gather(cancel_task, return_exceptions=True)
        with epd_encoder._PINNED_UNCONFIRMED_COPY_REFS_LOCK:
            epd_encoder._PINNED_UNCONFIRMED_COPY_REFS.clear()
        for _ in range(50):
            gc.collect()
            if active_reservations[0] == 0:
                break
            await asyncio.sleep(0.01)
        assert active_reservations[0] == 0


@pytest.mark.asyncio
async def test_prestaged_slot_discarded_when_metrics_fails_or_rank0_releases(monkeypatch):
    """Pre-staging cleans up on post-assembly metrics failure and in ``_release_rank0_request``."""
    _fake_torch, rec = _install_hit_fake_torch(monkeypatch, device_type="cuda")
    dev = _HitFakeDevice("cuda", 0)
    engine = SimpleNamespace(register=lambda _p, _n: None, deregister=lambda _p: None)
    cache = epd_encoder.PerItemEmbeddingCache(4096)

    async def _noop_async(_rid):
        return None

    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device="cuda",
        gpu_id=0,
        engine=engine,
        _smg_item_cache_budget_bytes=cache.max_bytes,
        _smg_item_cache=cache,
        _register_shared_mr=lambda *_a: None,
        _deregister_shared_mr=lambda *_a: None,
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
        abandon_request=_noop_async,
        release_request=_noop_async,
        clear_abandoned_request=lambda _rid: None,
    )
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 256)
    pool = epd_encoder._install_mooncake_staging_pool(encoder)
    assert pool is not None

    k0 = b"m" * 32
    cache.put(k0, _make_hit_tensor(0x33, 2, 4, "cpu", pinned=True, recorder=rec))

    async def _fallback(*_a, **_kw):
        pytest.fail("item cache path must handle request")

    try:
        # 1. Metrics failure right after all-hit assembly immediately discards pre-staged slot.
        orig_metrics = epd_encoder._record_item_cache_metrics
        monkeypatch.setattr(
            epd_encoder,
            "_record_item_cache_metrics",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("metrics boom")),
        )
        ctx_m = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-metrics-err"
        )
        with pytest.raises(RuntimeError, match="metrics boom"):
            await epd_encoder.cached_compute_direct_embedding(
                _fallback, encoder, ctx_m, keep_on_gpu=True
            )
        assert pool.in_flight_slots == 0, "metrics failure must discard pre-staged slot immediately"

        # 2. Failure after cached_compute_direct_embedding returns (before _stage_embeddings) is
        #    reclaimed by _release_rank0_request even while the returned tensor stays referenced.
        monkeypatch.setattr(epd_encoder, "_record_item_cache_metrics", orig_metrics)
        ctx_r = _make_hit_ctx(
            [k0], [2], {}, device=dev, recorder=rec, items_per_req=[1], req_id="req-pre-stage-err"
        )
        held_result = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_r, keep_on_gpu=True
        )
        assert pool.in_flight_slots == 1
        await epd_encoder._release_rank0_request(encoder, "req-pre-stage-err")
        assert pool.in_flight_slots == 0, (
            "_release_rank0_request must discard unclaimed pre-staged slot even if tensor is held"
        )
        assert held_result._smg_prestaged_lease.lease is None
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_unpooled_assembly_failure_drains_stream_while_retaining_source_ownership(
    monkeypatch,
):
    """Unpooled post-submission failure drains via backup fences or pins sources when all fail."""
    import weakref

    dev = _HitFakeDevice("cuda", 0)
    evicted_ref = [None]
    active_reservations = [0]
    drain_observations = []
    mode = {"fail_record": True, "fail_event_sync": False, "fail_stream": False, "fail_dev": False}

    class _Reservation:
        def __init__(self, nbytes):
            self.nbytes = nbytes
            active_reservations[0] += nbytes

        def __del__(self):
            active_reservations[0] -= self.nbytes

    class _FaultEvent:
        def record(self, _stream=None):
            if mode["fail_record"]:
                raise RuntimeError("event.record failed")

        def query(self):
            return False

        def synchronize(self):
            if mode["fail_record"]:
                pytest.fail("unrecorded event must not synchronize")
            if mode["fail_event_sync"]:
                raise RuntimeError("event.synchronize failed")

    def _on_stream_sync():
        drain_observations.append(("stream", evicted_ref[0]() is not None, active_reservations[0]))
        if mode["fail_stream"]:
            raise RuntimeError("stream.synchronize failed")

    def _on_device_sync():
        drain_observations.append(("device", evicted_ref[0]() is not None, active_reservations[0]))
        if mode["fail_dev"]:
            raise RuntimeError("device.synchronize failed")

    _fake_torch, rec = _install_hit_fake_torch(
        monkeypatch,
        device_type="cuda",
        event_cls=_FaultEvent,
        stream_sync=_on_stream_sync,
        device_sync=_on_device_sync,
    )

    async def fallback(*_a, **_kw):
        pytest.fail("item cache path must handle request")

    def _make_setup():
        cache = epd_encoder.PerItemEmbeddingCache(32)
        enc = SimpleNamespace(
            tp_size=1,
            device="cuda",
            gpu_id=0,
            _smg_item_cache_budget_bytes=32,
            _smg_item_cache=cache,
            _smg_reserve_cpu_bytes=lambda n: _Reservation(n),
            _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
        )
        hit = _make_hit_tensor(0x77, 2, 4, "cpu", pinned=True, recorder=rec)
        evicted_ref[0] = weakref.ref(hit)
        cache.put(b"u" * 32, hit)
        del hit
        miss = _make_hit_tensor(0x88, 2, 4, dev, recorder=rec)
        ctx = _make_hit_ctx(
            [b"u" * 32, b"v" * 32],
            [2, 2],
            {1: miss},
            device=dev,
            recorder=rec,
            items_per_req=[1, 1],
        )
        return enc, ctx

    async def _flush_gc_until_zero():
        for _ in range(50):
            gc.collect()
            if active_reservations[0] == 0:
                return
            await asyncio.sleep(0.01)

    try:
        # 1. event.record() failure drains via stream.synchronize() while sources stay alive.
        enc1, ctx1 = _make_setup()
        with pytest.raises(RuntimeError, match="event.record failed"):
            await epd_encoder.cached_compute_direct_embedding(
                fallback, enc1, ctx1, keep_on_gpu=True
            )
        assert drain_observations == [("stream", True, 32)]
        del enc1, ctx1
        await _flush_gc_until_zero()
        assert active_reservations[0] == 0

        # 2. event.synchronize() failure falls back to backup stream/device fence cleanly.
        drain_observations.clear()
        mode.update(fail_record=False, fail_event_sync=True, fail_stream=True, fail_dev=False)
        enc2, ctx2 = _make_setup()
        with pytest.raises(RuntimeError, match="event.synchronize failed"):
            await epd_encoder.cached_compute_direct_embedding(
                fallback, enc2, ctx2, keep_on_gpu=True
            )
        assert drain_observations == [("stream", True, 32), ("device", True, 32)]
        del enc2, ctx2
        await _flush_gc_until_zero()
        assert active_reservations[0] == 0

        # 3. When event, stream, and device sync ALL fail, evicted tensor + reservation stay pinned.
        drain_observations.clear()
        mode.update(fail_record=False, fail_event_sync=True, fail_stream=True, fail_dev=True)
        enc3, ctx3 = _make_setup()
        with pytest.raises(RuntimeError, match="event.synchronize failed"):
            await epd_encoder.cached_compute_direct_embedding(
                fallback, enc3, ctx3, keep_on_gpu=True
            )
        assert drain_observations == [("stream", True, 32), ("device", True, 32)]
        del enc3, ctx3
        await asyncio.sleep(0.05)
        gc.collect()
        assert evicted_ref[0]() is not None, "unconfirmed evicted host tensor must stay pinned"
        assert active_reservations[0] >= 32, "unconfirmed CPU reservation must stay pinned"
    finally:
        with epd_encoder._PINNED_UNCONFIRMED_COPY_REFS_LOCK:
            epd_encoder._PINNED_UNCONFIRMED_COPY_REFS.clear()
        await _flush_gc_until_zero()
        assert active_reservations[0] == 0


@pytest.mark.asyncio
async def test_prestaged_pending_device_event_handoff_and_sync_failure_quarantine(monkeypatch):
    """Pending device events from pageable-hit + device-miss pre-staging fence before publication."""
    dev = _HitFakeDevice("cuda", 0)
    pending_writes = []
    fail_sync = [False]

    class _DelayedEvent:
        def __init__(self):
            self._captured = []
            self.synced = False

        def record(self, _stream=None):
            self._captured.extend(pending_writes)
            pending_writes.clear()

        def query(self):
            return self.synced

        def synchronize(self):
            if fail_sync[0]:
                raise RuntimeError("fence sync failed")
            while self._captured:
                self._captured.pop(0)()
            self.synced = True

    _fake_torch, rec = _install_hit_fake_torch(
        monkeypatch, device_type="cuda", event_cls=_DelayedEvent
    )
    orig_copy = _HitFakeTensor.copy_

    def _delayed_copy(self, src, non_blocking=False):
        if non_blocking and self.device == src.device and self.device.type != "cpu":
            rec["copies"].append(
                (self.device, src.device, src.is_pinned(), non_blocking, self.nbytes)
            )
            payload = src.raw_bytes()
            dst_buf, dst_off, dst_len = self._buf, self._offset, self.nbytes

            def _commit():
                dst_buf[dst_off : dst_off + dst_len] = payload

            pending_writes.append(_commit)
            return self
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(_HitFakeTensor, "copy_", _delayed_copy)

    async def fallback(*_a, **_kw):
        pytest.fail("item cache path must handle request")

    def _make_encoder(*, with_stage_batch):
        cache = epd_encoder.PerItemEmbeddingCache(8192)
        published = []
        engine = SimpleNamespace(register=lambda _p, _n: None, deregister=lambda _p: None)
        enc = SimpleNamespace(
            rank=0,
            tp_size=1,
            transfer_backend="mooncake",
            device="cuda",
            gpu_id=0,
            engine=engine,
            _smg_item_cache_budget_bytes=cache.max_bytes,
            _smg_item_cache=cache,
            _register_shared_mr=lambda *_a: pytest.fail("pool must handle staging"),
            _deregister_shared_mr=lambda *_a: None,
            _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
        )
        if with_stage_batch:
            enc._stage_embedding_batch = lambda embs: published.extend(
                (m.req_id, m.embedding.raw_bytes()) for m in embs
            )
        monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 4096)
        pool = epd_encoder._install_mooncake_staging_pool(enc)
        return enc, pool, cache, published

    k0, k1 = b"p" * 32, b"q" * 32
    pageable_hit = _make_hit_tensor(0x21, 2, 4, "cpu", pinned=False, recorder=rec)
    dev_miss = _make_hit_tensor(0x65, 1, 4, dev, recorder=rec)
    expected = pageable_hit.raw_bytes() + dev_miss.raw_bytes()

    # 1. With _stage_embedding_batch: record() captures write; batch staging fences before publish.
    enc_b, pool_b, cache_b, published_b = _make_encoder(with_stage_batch=True)
    cache_b.put(k0, pageable_hit)
    try:
        ctx_b = _make_hit_ctx(
            [k0, k1],
            [2, 1],
            {1: dev_miss},
            device=dev,
            recorder=rec,
            items_per_req=[2],
            req_id="rb",
        )
        out_b = await epd_encoder.cached_compute_direct_embedding(
            fallback, enc_b, ctx_b, keep_on_gpu=True
        )
        assert not pending_writes, "assembly must record its event to capture pending D2D writes"
        assert out_b.raw_bytes() != expected, "delayed D2D copy must not be committed before sync"
        mm_b = SimpleNamespace(req_id="rb", embedding=out_b, _mr_ptr=None)
        enc_b._register_shared_mr(mm_b, out_b)
        assert pool_b.direct_hits == 1 and mm_b._smg_staging_event is not None
        assert mm_b.embedding.raw_bytes() != expected
        enc_b._stage_embedding_batch([mm_b])
        assert mm_b._smg_staging_event is None and published_b == [("rb", expected)]
        enc_b._deregister_shared_mr(mm_b)
        assert pool_b.in_flight_slots == 0
    finally:
        pool_b.close()

    # 2. Without _stage_embedding_batch: register fences recorded event, or quarantines on failure.
    enc_s, pool_s, cache_s, _ = _make_encoder(with_stage_batch=False)
    cache_s.put(k0, pageable_hit)
    try:
        ctx_ok = _make_hit_ctx(
            [k0, k1],
            [2, 1],
            {1: dev_miss},
            device=dev,
            recorder=rec,
            items_per_req=[2],
            req_id="rs-ok",
        )
        out_ok = await epd_encoder.cached_compute_direct_embedding(
            fallback, enc_s, ctx_ok, keep_on_gpu=True
        )
        assert not pending_writes and out_ok.raw_bytes() != expected
        mm_ok = SimpleNamespace(req_id="rs-ok", embedding=out_ok, _mr_ptr=None)
        enc_s._register_shared_mr(mm_ok, out_ok)
        assert mm_ok._smg_staging_event is None and mm_ok.embedding.raw_bytes() == expected
        enc_s._deregister_shared_mr(mm_ok)
        assert pool_s.in_flight_slots == 0

        # Sync failure in register_shared_mr must disarm lease and quarantine the slot.
        k2 = b"r" * 32
        dev_miss_err = _make_hit_tensor(0x7A, 1, 4, dev, recorder=rec)
        expected_err = pageable_hit.raw_bytes() + dev_miss_err.raw_bytes()
        ctx_err = _make_hit_ctx(
            [k0, k2],
            [2, 1],
            {1: dev_miss_err},
            device=dev,
            recorder=rec,
            items_per_req=[2],
            req_id="rs-err",
        )
        out_err = await epd_encoder.cached_compute_direct_embedding(
            fallback, enc_s, ctx_err, keep_on_gpu=True
        )
        assert not pending_writes and out_err.raw_bytes() != expected_err
        fail_sync[0] = True
        mm_err = SimpleNamespace(req_id="rs-err", embedding=out_err, _mr_ptr=None)
        with pytest.raises(RuntimeError, match="fence sync failed"):
            enc_s._register_shared_mr(mm_err, out_err)
        del out_err, ctx_err, mm_err
        gc.collect()
        assert pool_s.in_flight_slots == 1 and len(pool_s._pinned_failed_slots) == 1
    finally:
        pending_writes.clear()
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            epd_encoder._PINNED_FAILED_SLABS.clear()
        pool_s.close()


@pytest.mark.asyncio
async def test_prestaged_assembly_rollback_handles_cancel_sync_error_and_executor_shutdown(
    monkeypatch,
):
    """Pre-staged assembly releases slots on confirmed cancel/shutdown sync and quarantines on fault."""
    dev = _HitFakeDevice("cuda", 0)
    sync_gate = threading.Event()
    fail_event_sync = [None]
    fail_backup_sync = [False]
    sync_calls = []

    class _ControlledEvent:
        def record(self, _stream=None):
            return None

        def query(self):
            return sync_gate.is_set()

        def synchronize(self):
            sync_calls.append(1)
            assert sync_gate.wait(timeout=5.0)
            if fail_event_sync[0] is not None:
                raise fail_event_sync[0]

    def _maybe_fail_backup():
        if fail_backup_sync[0]:
            raise RuntimeError("backup sync failed")

    _fake_torch, rec = _install_hit_fake_torch(
        monkeypatch,
        device_type="cuda",
        event_cls=_ControlledEvent,
        stream_sync=_maybe_fail_backup,
        device_sync=_maybe_fail_backup,
    )
    engine = SimpleNamespace(register=lambda _p, _n: None, deregister=lambda _p: None)
    pool = epd_encoder.MooncakeStagingPool(device=dev, size_bytes=2048, engine=engine)
    pinned_slice = _make_hit_tensor(0x99, 2, 4, "cpu", pinned=True, recorder=rec)
    try:
        # 1. Cancellation during async H2D finishes event.synchronize() and releases slot.
        task = asyncio.create_task(
            epd_encoder._assemble_embedding_slices(
                [pinned_slice], dev, staging_pool=pool, req_id="r-cancel", owner=SimpleNamespace()
            )
        )
        await asyncio.sleep(0.01)
        assert pool.in_flight_slots == 1
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done(), "cancellation must wait for in-flight H2D sync before unwinding"
        sync_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)
        assert pool.in_flight_slots == 0, "confirmed sync on cancel must release staging slot"

        # 2. Unrecoverable device sync error quarantines slot without calling event.synchronize twice.
        sync_calls.clear()
        fail_event_sync[0] = RuntimeError("device fault")
        fail_backup_sync[0] = True
        with pytest.raises(RuntimeError, match="device fault"):
            await epd_encoder._assemble_embedding_slices(
                [pinned_slice], dev, staging_pool=pool, req_id="r-fault", owner=SimpleNamespace()
            )
        assert len(sync_calls) == 1 and pool.in_flight_slots == 1

        # 3. Executor-shutdown RuntimeError before _run falls back to sync and releases slot.
        sync_calls.clear()
        fail_event_sync[0] = None
        fail_backup_sync[0] = False

        async def _executor_shutdown(*_a, **_kw):
            raise RuntimeError("cannot schedule new futures after shutdown")

        monkeypatch.setattr(epd_encoder, "run_uninterruptible", _executor_shutdown)
        with pytest.raises(RuntimeError, match="cannot schedule"):
            await epd_encoder._assemble_embedding_slices(
                [pinned_slice], dev, staging_pool=pool, req_id="r-shutdown", owner=SimpleNamespace()
            )
        assert len(sync_calls) == 1
        assert pool.in_flight_slots == 1, (
            "confirmed slot must release (only prior quarantined slot left)"
        )
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            epd_encoder._PINNED_FAILED_SLABS.clear()
        with epd_encoder._PINNED_UNCONFIRMED_COPY_REFS_LOCK:
            epd_encoder._PINNED_UNCONFIRMED_COPY_REFS.clear()
        pool.close()
