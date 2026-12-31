"""Native layout parity and managed plugin checks."""

import asyncio
import os
import signal
import sys
from types import SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import epd_plugin as plugin


@pytest.mark.parametrize(
    ("model_type", "has_vision"),
    [("qwen3_vl", True), ("vision_vlm", True), ("other_vision", True), ("qwen3", False)],
)
def test_verify_contract_checks_vision_capability(monkeypatch, model_type, has_vision):
    native = plugin.native
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.req_types",
        SimpleNamespace(
            MultimodalDataItem=SimpleNamespace(__struct_fields__=native._ITEM_FIELDS),
            MultimodalProcessorOutput=SimpleNamespace(__struct_fields__=native._OUTPUT_FIELDS),
        ),
    )

    class Scheduler:
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type=model_type, vision_config=SimpleNamespace() if has_vision else None
            )
        )

        def _add_request_to_queue(self, req):
            pass

        def handle_generate_request(self, recv_req, *, mm_input_error=None):
            pass

        _get_multimodal_inputs = _maybe_compute_mrope_positions = _add_request_to_queue

    if has_vision:
        native.verify_contract(Scheduler())

        class MissingMmInputError(Scheduler):
            def handle_generate_request(self, recv_req):
                pass

        with pytest.raises(ValueError, match="mm_input_error"):
            native.verify_contract(MissingMmInputError())
    else:
        with pytest.raises(ValueError, match="requires a vision model"):
            native.verify_contract(Scheduler())


@pytest.mark.parametrize(
    ("image_token_id", "image_start_id", "image_end_id", "require_mrope"),
    [(151655, None, None, True), (154854, 154830, 154831, True), (200025, None, None, False)],
    ids=["qwen3-vl", "mrope-with-delimiters", "without-mrope"],
)
def test_native_epd_metadata_roundtrip_without_media_or_embeddings(
    image_token_id, image_start_id, image_end_id, require_mrope
):
    """Preserve native absence as well as identity, sentinel sequences and positions."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sglang.srt.managers.req_types")
    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalInputs,
        MultimodalProcessorOutput,
    )
    from sglang.srt.multimodal.modality import Modality
    from smg_grpc_servicer.sglang import prepared_input as native

    m = native._proto()
    b = m.InputBinding(
        prefill_rid="p",
        decode_rid="d",
        layout_contract=native.LAYOUT,
        model_revision="weights",
        processor_contract="smg-image-grid-v1",
        bootstrap=m.Bootstrap(host="p", port=8998, room=1),
    )
    prefix = [1] if image_start_id is None else [1, image_start_id]
    suffix = [2] if image_end_id is None else [image_end_id, 2]
    unpadded_ids = [*prefix, *([image_token_id] * 4), *suffix]
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(len(prefix), len(prefix) + 3)],
        precomputed_embeddings=torch.zeros((4, 8)),
    )
    item.set_pad_value()
    mm = MultimodalInputs.from_processor_output(
        MultimodalProcessorOutput(
            mm_items=[item],
            input_ids=unpadded_ids,
            im_token_id=image_token_id,
            im_start_id=image_start_id,
            im_end_id=image_end_id,
            mrope_positions=torch.zeros((3, len(unpadded_ids)), dtype=torch.int64)
            if require_mrope
            else None,
            mrope_position_delta=torch.tensor([0]) if require_mrope else None,
        )
    )
    req = SimpleNamespace(
        multimodal_inputs=mm,
        to_finish=None,
        rid="p",
        origin_input_ids_unpadded=unpadded_ids,
        origin_input_ids=[*prefix, *item.padding_sequence(4), *suffix],
    )
    export = native.export_layout(req, b, require_mrope=require_mrope)
    restored = native.decode_input(export, require_mrope=require_mrope)
    assert restored.im_token_id == image_token_id
    assert restored.im_start_id == image_start_id
    assert restored.im_end_id == image_end_id
    assert restored.mm_items[0].model_specific_data == {}
    assert restored.mm_items[0].identity == item.identity
    assert restored.mm_items[0].padding_sequence(4) == item.padding_sequence(4)
    assert (
        restored.mm_items[0].feature is None and restored.mm_items[0].precomputed_embeddings is None
    )
    if require_mrope:
        assert torch.equal(restored.mrope_positions, mm.mrope_positions)
    else:
        assert restored.mrope_positions is None and restored.mrope_position_delta is None
        with pytest.raises(ValueError, match="requires native M-RoPE"):
            native.decode_input(export)

    export.images[0].routing_label = "media-1"
    if native.supports_routing_labels():
        assert (
            native.decode_input(export, require_mrope=require_mrope).mm_items[0].routing_label
            == "media-1"
        )
    else:
        with pytest.raises(ValueError, match="does not support media routing labels"):
            native.decode_input(export, require_mrope=require_mrope)


def test_plugin_intake_queue_and_backpressure_errors(monkeypatch):
    zmq = pytest.importorskip("zmq")

    request = SimpleNamespace(rid="bad", sampling_params=SimpleNamespace(custom_params={}))
    seen = []
    plugin.prepare_request(
        lambda s, r, **kw: seen.append((r, kw["mm_input_error"])), object(), request
    )
    assert seen[0][0] is request and "unregistered legacy Generate" in seen[0][1]

    req = SimpleNamespace(rid="bad", to_finish=None)
    req.set_finish_with_abort = lambda reason: setattr(req, "to_finish", reason)
    monkeypatch.setattr(plugin, "_envelope", lambda r: ({}, object()))
    monkeypatch.setattr(
        plugin.native, "export_layout", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad"))
    )
    queued = []
    plugin.before_queue(lambda s, r: queued.append(r), SimpleNamespace(model_config=object()), req)
    assert queued == [req] and "bad" in req.to_finish

    req2 = SimpleNamespace(rid="blocked", to_finish=None)
    req2.set_finish_with_abort = lambda reason: setattr(req2, "to_finish", reason)
    monkeypatch.setattr(
        plugin.native,
        "export_layout",
        lambda *a, **kw: SimpleNamespace(SerializeToString=lambda **kw: b"layout", images=[]),
    )
    monkeypatch.setattr(
        plugin,
        "_sender",
        SimpleNamespace(send_multipart=lambda *a, **kw: (_ for _ in ()).throw(zmq.Again())),
    )
    queued.clear()
    plugin.before_queue(
        lambda s, r: queued.append(r),
        SimpleNamespace(model_config=object(), server_args=SimpleNamespace(tp_size=1)),
        req2,
    )
    assert queued == [req2] and "metadata publication failed" in req2.to_finish
    assert not getattr(req2, "_smg_managed_exported", False)

    # At TP > 1 (or when TP size cannot be determined), rank 0 must NOT unilaterally abort
    # on metadata publish failure so PrefillBootstrapQueue stays symmetric across ranks.
    req3 = SimpleNamespace(rid="blocked-tp4", to_finish=None)
    req3.set_finish_with_abort = lambda reason: setattr(req3, "to_finish", reason)
    queued.clear()
    plugin.before_queue(
        lambda s, r: queued.append(r),
        SimpleNamespace(model_config=object(), server_args=SimpleNamespace(tp_size=4)),
        req3,
    )
    assert queued == [req3] and req3.to_finish is None
    assert not getattr(req3, "_smg_managed_exported", False)


@pytest.mark.parametrize(
    "managed,terminal,expected", [(False, False, 1), (True, False, 0), (True, True, 1)]
)
def test_conversion_error_is_not_a_managed_native_receipt(monkeypatch, managed, terminal, expected):
    from smg_grpc_servicer.sglang.zmq_msgpack import MsgpackSendSocket

    sender = MsgpackSendSocket()
    sender.managed_native_receipts = managed
    sent = []
    monkeypatch.setattr(sender, "_relay", lambda *a: (_ for _ in ()).throw(ValueError("bad")))
    monkeypatch.setattr(sender, "send_terminal_abort", lambda *a, **kw: sent.append(a))
    sender.send_output(
        SimpleNamespace(rids=["r"], finished_reasons=[{"type": "stop"} if terminal else None])
    )
    assert len(sent) == expected and list(sender.pending_aborts) == ["r"]


def test_normalized_prefill_input_retains_native_receiver_pool_owner():
    """Normalization must not free a pool slot while the request still holds its tensor views."""
    import gc
    import weakref

    torch = pytest.importorskip("torch")
    pytest.importorskip("sglang.srt.managers.req_types")
    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalInputs,
        MultimodalProcessorOutput,
    )
    from sglang.srt.multimodal.modality import Modality

    released = []
    item = MultimodalDataItem(
        modality=Modality.IMAGE, offsets=[(1, 4)], precomputed_embeddings=torch.zeros((4, 8))
    )
    item.set_pad_value()
    received = MultimodalProcessorOutput(
        mm_items=[item], input_ids=[1, 151655, 151655, 151655, 151655, 2], im_token_id=151655
    )
    owner = weakref.ref(received)
    finalizer = weakref.finalize(received, released.append, "pool slot")
    prepared = plugin.retain_receiver_owner(
        lambda scheduler, raw: MultimodalInputs.from_processor_output(raw), object(), received
    )
    del received
    gc.collect()
    assert owner() is not None and finalizer.alive and not released
    del prepared
    gc.collect()
    assert owner() is None and not finalizer.alive and released == ["pool slot"]


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"mm_inputs": None, "need_wait_for_mm_inputs": False}, True),
        ({"mm_inputs": object(), "need_wait_for_mm_inputs": False}, False),
        ({"mm_inputs": None, "need_wait_for_mm_inputs": True}, False),
        ({"mm_inputs": None, "input_embeds": [1.0]}, False),
        ({"sampling_params": SimpleNamespace(custom_params={plugin.ENVELOPE: {}})}, False),
    ],
)
def test_ordinary_text_predicate(attrs, expected):
    req = SimpleNamespace(
        sampling_params=SimpleNamespace(custom_params={}),
        mm_inputs=None,
        need_wait_for_mm_inputs=False,
        input_embeds=None,
    )
    for k, v in attrs.items():
        setattr(req, k, v)
    assert plugin._ordinary_text(req) is expected


@pytest.mark.asyncio
async def test_encoder_shutdown_drains_and_exits_on_stuck_active(monkeypatch):
    from smg_grpc_servicer.sglang import epd_encoder, epd_launcher, model_artifacts

    events = []
    active_count = [1]

    class FakeServer:
        def __init__(self, *args):
            self.drained = False

        def reserve_cpu_bytes(self, size):
            raise AssertionError("fake backend has no active requests")

        def drain(self):
            self.drained = True
            events.append("drain")

        def active(self):
            return active_count[0]

        def running(self):
            return True

        def last_error(self):
            return None

        def stop(self, timeout):
            events.append("stop")

    class FakeProc:
        def __init__(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.alive = False

        def join(self, timeout=None):
            pass

    backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            preprocessor=SimpleNamespace(max_artifact_bytes=1024),
            model_config=SimpleNamespace(
                hidden_size=64, hf_config=SimpleNamespace(model_type="qwen3_vl", image_token_id=1)
            ),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
        ),
        scheduler=SimpleNamespace(max_batch_size=4),
        tp_processes=[FakeProc()],
        start=lambda: events.append("backend.start"),
        stop=lambda: asyncio.sleep(0),
    )
    monkeypatch.setitem(sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=FakeServer))
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda args, max_active: backend)

    async def fake_serve_native(cfg, b, reserve_cpu):
        events.append("serve_native")
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        await asyncio.Future()

    monkeypatch.setattr(epd_encoder, "serve_native", fake_serve_native)
    monkeypatch.setattr(os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))

    args = SimpleNamespace(model_path="m", served_model_name=None, host="127.0.0.1", port=30000)
    config = dict(
        max_active=4,
        max_control_bytes=4096,
        max_artifact_bytes=4096,
        max_receivers=2,
        embedding_dtype="bfloat16",
        embedding_backend="mooncake",
        processor_options={"model_id": "m"},
        shutdown_timeout_seconds=0.05,
    )
    with pytest.raises(SystemExit) as exc:
        await epd_launcher.serve(config, args)
    assert exc.value.code == 1
    assert "serve_native" in events
    assert "drain" in events
    assert "stop" not in events


def test_prepared_input_video_metadata_roundtrip_and_limits_without_torch(monkeypatch):
    from smg_grpc_servicer.sglang import prepared_input as native

    assert native.MAX_MANIFEST_BYTES == 32 * 1024 * 1024
    assert native.MAX_TOKENS == 1_048_576
    assert native.MAX_IMAGES == 1024

    class FakeTensor:
        def __init__(self, values, shape=None, dtype="int64"):
            self._values = list(values) if isinstance(values, (list, tuple)) else [values]
            self.shape = tuple(shape) if shape is not None else (len(self._values),)
            self.dtype = dtype

        @property
        def ndim(self):
            return len(self.shape)

        def numel(self):
            return len(self._values)

        def detach(self):
            return self

        def cpu(self):
            return self

        def reshape(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], tuple):
                shape = shape[0]
            return FakeTensor(self._values, shape, self.dtype)

        def tolist(self):
            if self.shape == (1, 3):
                return [self._values]
            return list(self._values)

    fake_torch = SimpleNamespace(
        int32="int32",
        int64="int64",
        float32="float32",
        Tensor=FakeTensor,
        tensor=lambda vals, dtype=None: FakeTensor(vals, dtype=dtype),
    )

    class ProtoMsg:
        def __init__(self, **kw):
            self._fields = set(kw)
            for k, v in kw.items():
                setattr(self, k, v)

        def HasField(self, name):
            val = getattr(self, name, None)
            return val is not None

        def CopyFrom(self, other):
            for k, v in other.__dict__.items():
                if not k.startswith("_"):
                    setattr(self, k, v)
                    self._fields.add(k)

    class RepeatedList(list):
        def __init__(self, factory):
            super().__init__()
            self._factory = factory

        def add(self, **kw):
            obj = self._factory(**kw)
            self.append(obj)
            return obj

    class PreparedDecodeInputStub(ProtoMsg):
        def __init__(self, **kw):
            kw.setdefault("images", RepeatedList(ProtoMsg))
            kw.setdefault("mrope_positions", ProtoMsg())
            kw.setdefault("mrope_delta", ProtoMsg())
            kw.setdefault("token_types", ProtoMsg())
            super().__init__(**kw)

    class ModalityEnum:
        def __init__(self, name, value):
            self.name = name
            self.value = value

    ModalityStub = SimpleNamespace(IMAGE=ModalityEnum("IMAGE", 1), VIDEO=ModalityEnum("VIDEO", 2))
    ModalityStub.AUDIO = ModalityEnum("AUDIO", 3)

    class InputFormatStub:
        def __init__(self, val):
            self.value = val

    class DataItemStub:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    class ProcessorOutputStub:
        __struct_fields__ = {
            "mm_items",
            "input_ids",
            "padded_input_ids",
            "im_token_id",
            "im_start_id",
            "im_end_id",
            "video_token_id",
            "mrope_positions",
            "mrope_position_delta",
            "token_type_ids",
        }

        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    pb_stub = SimpleNamespace(
        PreparedDecodeInput=PreparedDecodeInputStub,
        IntegerArray=ProtoMsg,
        Offset=ProtoMsg,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(native, "_proto", lambda: pb_stub)
    monkeypatch.setattr(
        native,
        "supports_routing_labels",
        lambda: True,
    )
    for mod_name, mod_obj in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.managers", SimpleNamespace()),
        (
            "sglang.srt.managers.req_types",
            SimpleNamespace(
                MultimodalDataItem=DataItemStub, MultimodalProcessorOutput=ProcessorOutputStub
            ),
        ),
        ("sglang.srt.multimodal", SimpleNamespace()),
        (
            "sglang.srt.multimodal.modality",
            SimpleNamespace(Modality=ModalityStub, MultimodalInputFormat=InputFormatStub),
        ),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    binding = ProtoMsg(prefill_rid="p")
    video_item = SimpleNamespace(
        modality=ModalityStub.VIDEO,
        identity=b"\x01" * 32,
        pad_values=[1_000_002],
        processor_fingerprint=None,
        offsets=[(1, 2)],
        format=InputFormatStub(1),
        hash=99,
        model_specific_data={
            "video_grid_thw": FakeTensor([1, 2, 2], (1, 3)),
            "second_per_grid_ts": FakeTensor([0.5], (1,), dtype="float32"),
        },
    )
    req = SimpleNamespace(
        rid="p",
        to_finish=None,
        origin_input_ids_unpadded=[1, 154854, 154854, 2],
        origin_input_ids=[1, 1_000_002, 1_000_002, 2],
        multimodal_inputs=SimpleNamespace(
            mm_items=[video_item],
            im_token_id=154854,
            im_start_id=154830,
            im_end_id=154831,
            video_token_id=154855,
            mrope_positions=FakeTensor([0] * 12, (3, 4)),
            mrope_position_delta=FakeTensor([0], (1,)),
            token_type_ids=None,
        ),
    )
    manifest = native.export_layout(req, binding)
    assert manifest.video_token_id == 154855
    assert manifest.images[0].modality == 2
    assert manifest.images[0].grid_thw == [1, 2, 2]
    assert manifest.images[0].second_per_grid_ts == [0.5]
    manifest.mrope_positions._has = True
    manifest.HasField = lambda name: name == "mrope_positions"
    manifest.images[0].HasField = lambda name: False
    restored = native.decode_input(manifest)
    assert restored.video_token_id == 154855
    assert restored.mm_items[0].modality is ModalityStub.VIDEO
    assert restored.mm_items[0].model_specific_data["video_grid_thw"].tolist() == [[1, 2, 2]]
    assert restored.mm_items[0].model_specific_data["second_per_grid_ts"].tolist() == [0.5]

    audio_item = SimpleNamespace(modality=ModalityStub.AUDIO, model_specific_data={})
    req.multimodal_inputs.mm_items = [audio_item]
    with pytest.raises(ValueError, match="image and video"):
        native.export_layout(req, binding)


def test_split_work_and_control_reqs_preserves_dp_targeted_aborts(monkeypatch):
    from smg_grpc_servicer.sglang import zmq_msgpack, zmq_plugin

    class AbortReq:
        def __init__(self, rid):
            self.rid = rid

    class EncoderDispatchErrorReq:
        def __init__(self, rid):
            self.rid = rid

    class FlushCacheReqInput:
        pass

    io_mod = SimpleNamespace(
        AbortReq=AbortReq,
        EncoderDispatchErrorReq=EncoderDispatchErrorReq,
        FlushCacheReqInput=FlushCacheReqInput,
    )
    managers_mod = SimpleNamespace(io_struct=io_mod)
    srt_mod = SimpleNamespace(managers=managers_mod)
    sglang_mod = SimpleNamespace(srt=srt_mod)
    for name, mod in (
        ("sglang", sglang_mod),
        ("sglang.srt", srt_mod),
        ("sglang.srt.managers", managers_mod),
        ("sglang.srt.managers.io_struct", io_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    abort_req = AbortReq("r-dp1")
    err_req = EncoderDispatchErrorReq("r-dp2")
    flush_req = FlushCacheReqInput()
    work_item = SimpleNamespace(rid="r-work")

    def fake_original(receiver, recv_reqs):
        return [work_item], [abort_req, err_req, flush_req]

    msgpack_receiver = SimpleNamespace(
        recv_from_tokenizer=object.__new__(zmq_msgpack.MsgpackRecvSocket)
    )
    work, control = zmq_plugin.split_work_and_control_reqs(
        fake_original, msgpack_receiver, [work_item, abort_req, err_req, flush_req]
    )
    assert work == [work_item, abort_req, err_req]
    assert control == [flush_req]

    plain_receiver = SimpleNamespace(recv_from_tokenizer=object())
    work2, control2 = zmq_plugin.split_work_and_control_reqs(
        fake_original, plain_receiver, [work_item, abort_req, err_req, flush_req]
    )
    assert work2 == [work_item]
    assert control2 == [abort_req, err_req, flush_req]


def test_prepared_input_v0521_schedule_batch_schema_compat(monkeypatch):
    """Verify v0.5.21 schedule_batch module path and MultimodalDataItem schema without identity/pad_values."""
    import enum

    torch = pytest.importorskip("torch")
    from smg_grpc_servicer.sglang import prepared_input as native

    class Modality(enum.Enum):
        IMAGE = 1
        VIDEO = 2

    class MultimodalInputFormat(enum.Enum):
        EMBEDDING = 1

    v0521_item_fields = (
        "modality",
        "hash",
        "pad_value",
        "offsets",
        "format",
        "feature",
        "precomputed_embeddings",
        "keep_device_embedding",
        "model_specific_data",
    )

    class V0521Item:
        __struct_fields__ = v0521_item_fields

        def __init__(self, **kwargs):
            unexpected = set(kwargs) - set(self.__struct_fields__)
            assert not unexpected, f"unexpected v0.5.21 fields: {unexpected}"
            for k, v in kwargs.items():
                setattr(self, k, v)

    class V0521Output:
        __struct_fields__ = tuple(native._OUTPUT_FIELDS)

        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    sb_mod = SimpleNamespace(
        MultimodalDataItem=V0521Item,
        MultimodalProcessorOutput=V0521Output,
        Modality=Modality,
        MultimodalInputFormat=MultimodalInputFormat,
    )
    # Hide req_types & multimodal.modality so compat fallback resolves schedule_batch.
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.req_types", None)
    monkeypatch.setitem(sys.modules, "sglang.srt.multimodal.modality", None)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", sb_mod)

    class Scheduler:
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_vl", vision_config=SimpleNamespace())
        )

        def _add_request_to_queue(self, req):
            pass

        def handle_generate_request(self, recv_req, *, mm_input_error=None):
            pass

        _get_multimodal_inputs = _maybe_compute_mrope_positions = _add_request_to_queue

    native.verify_contract(Scheduler())
    assert native.supports_routing_labels() is False

    pb = native._proto()
    binding = pb.InputBinding(
        prefill_rid="p-521",
        decode_rid="d-521",
        layout_contract=native.LAYOUT,
        model_revision="rev1",
        processor_contract="smg-image-grid-v1",
        bootstrap=pb.Bootstrap(host="127.0.0.1", port=8998, room=9),
    )
    item = V0521Item(
        modality=Modality.IMAGE,
        hash=123456789,
        pad_value=987654,
        offsets=[(1, 2)],
        format=MultimodalInputFormat.EMBEDDING,
        feature=None,
        precomputed_embeddings=None,
        keep_device_embedding=False,
        model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.int64)},
    )
    req = SimpleNamespace(
        rid="p-521",
        to_finish=None,
        origin_input_ids_unpadded=[1, 151655, 151655, 2],
        origin_input_ids=[1, 987654, 987654, 2],
        multimodal_inputs=SimpleNamespace(
            mm_items=[item],
            im_token_id=151655,
            im_start_id=None,
            im_end_id=None,
            mrope_positions=torch.zeros((3, 4), dtype=torch.int64),
            mrope_position_delta=torch.tensor([0], dtype=torch.int64),
            token_type_ids=None,
        ),
    )
    manifest = native.export_layout(req, binding)
    assert len(manifest.images[0].full_identity) == 32
    assert list(manifest.images[0].pad_values) == [987654]
    assert manifest.images[0].native_hash == 123456789
    restored = native.decode_input(manifest)
    assert len(restored.mm_items) == 1
    assert restored.mm_items[0].hash == 123456789
    assert restored.mm_items[0].pad_value == 987654
    assert not hasattr(restored.mm_items[0], "identity")
    assert not hasattr(restored.mm_items[0], "pad_values")


def test_prepare_request_preserves_array_input_ids(monkeypatch):
    """Preserve array.array input_ids on sglang v0.5.21 while keeping list compatibility."""
    from array import array

    proto = plugin.native._proto()
    manifest = proto.PreparedDecodeInput(version=1, unpadded_ids=[10, 151655, 151655, 20])
    binding = SimpleNamespace(bootstrap=SimpleNamespace(room=77))
    envelope = {"role": "decode", "manifest": manifest.SerializeToString().hex()}

    monkeypatch.setattr(plugin, "_envelope", lambda _req: (envelope, binding))
    monkeypatch.setattr(plugin.native, "decode_input", lambda _m, require_mrope=True: "bound-mm")
    scheduler = SimpleNamespace(model_config=SimpleNamespace(model_is_mrope=True))

    # sglang v0.5.21 passes array('i', ...) for TokenizedGenerateReqInput.input_ids
    req_arr = SimpleNamespace(
        rid="d-array",
        mm_inputs=None,
        need_wait_for_mm_inputs=False,
        input_ids=array("i", [1, 2]),
        input_text="ignored",
        sampling_params=SimpleNamespace(custom_params={plugin.ENVELOPE: envelope}),
    )
    seen = []
    plugin.prepare_request(lambda _s, r, **kw: seen.append((r, kw)), scheduler, req_arr)
    assert len(seen) == 1 and "mm_input_error" not in seen[0][1]
    assert isinstance(req_arr.input_ids, array)
    assert req_arr.input_ids.typecode == "i"
    assert list(req_arr.input_ids) == [10, 151655, 151655, 20]
    assert list(req_arr.input_ids + array("i", [99])) == [10, 151655, 151655, 20, 99]
    assert req_arr.mm_inputs == "bound-mm" and req_arr.input_text is None

    # sglang v0.5.23+ passes list[int]
    req_list = SimpleNamespace(
        rid="d-list",
        mm_inputs=None,
        need_wait_for_mm_inputs=False,
        input_ids=[1, 2],
        input_text="ignored",
        sampling_params=SimpleNamespace(custom_params={plugin.ENVELOPE: envelope}),
    )
    seen.clear()
    plugin.prepare_request(lambda _s, r, **kw: seen.append((r, kw)), scheduler, req_list)
    assert len(seen) == 1 and "mm_input_error" not in seen[0][1]
    assert isinstance(req_list.input_ids, list)
    assert req_list.input_ids == [10, 151655, 151655, 20]


def test_prefill_receiver_owner_deterministic_release_and_chunked_safety():
    """Release EmbeddingPool slots immediately on done/abort without waiting for cyclic GC."""
    import weakref

    class _DummyOwner:
        pass

    def _make_req(label):
        received = _DummyOwner()
        released = []
        finalizer = weakref.finalize(received, released.append, label)
        prepared = plugin.retain_receiver_owner(
            lambda _sched, _raw: SimpleNamespace(mm_items=[]), object(), received
        )
        req = SimpleNamespace(rid=label, multimodal_inputs=prepared)
        # Create a reference cycle on req (matching SGLang Req <-> batch/output graphs)
        # so the slot would leak until Gen-2 GC without deterministic owner clearing.
        req._cycle = req
        del received
        return req, released, finalizer

    # 1. Chunked prefill safety + normal completion: an in-flight chunked req retains its slot
    # while another completed req is released immediately without gc.collect().
    chunked_req, chunked_released, chunked_fin = _make_req("chunked")
    done_req, done_released, done_fin = _make_req("done")
    assert plugin.release_inflight_owners([done_req], object()) is None
    assert done_released == ["done"] and not done_fin.alive
    assert not chunked_released and chunked_fin.alive

    # Once the chunked req finishes all chunks and KV transfer, its slot frees immediately.
    assert plugin.release_inflight_owners([chunked_req], object()) is None
    assert chunked_released == ["chunked"] and not chunked_fin.alive

    # 2. release_features hook frees the slot immediately even while Req stays alive.
    rf_req, rf_released, rf_fin = _make_req("release_features")
    assert plugin.release_mm_features_owner(None, rf_req.multimodal_inputs) is None
    assert rf_released == ["release_features"] and not rf_fin.alive

    # 3. _retire_aborted_prefill_result only releases when retirement actually occurred (True).
    abort_req, abort_released, abort_fin = _make_req("aborted")
    assert plugin.release_aborted_prefill_owner(False, object(), abort_req) is None
    assert not abort_released and abort_fin.alive
    assert plugin.release_aborted_prefill_owner(True, object(), abort_req) is None
    assert abort_released == ["aborted"] and not abort_fin.alive

    # 4. handle_bootstrap_failure frees the slot immediately.
    boot_req, boot_released, boot_fin = _make_req("bootstrap_fail")
    assert plugin.release_bootstrap_failure_owner(None, object(), boot_req) is None
    assert boot_released == ["bootstrap_fail"] and not boot_fin.alive


def test_prefill_hooks_apply_cleanly_and_release_pool_owner_on_real_sglang(monkeypatch, caplog):
    """Prefill hooks apply with zero errors against real SGLang and release owners once."""
    import gc
    import logging
    import pkgutil
    import weakref

    torch = pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from sglang.srt.plugins.hook_registry import HookRegistry

    try:
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalInputs,
            MultimodalProcessorOutput,
        )
    except ImportError:
        from sglang.srt.managers.schedule_batch import (
            MultimodalDataItem,
            MultimodalInputs,
            MultimodalProcessorOutput,
        )
    try:
        from sglang.srt.multimodal.modality import Modality
    except ImportError:
        from sglang.srt.managers.schedule_batch import Modality

    class _FakePoolLease:
        pass

    HookRegistry.reset()
    monkeypatch.setattr(plugin, "_registered_role", None)
    monkeypatch.setenv(plugin.ROLE_ENV, "prefill")
    req = None
    try:
        plugin.register()
        expected_targets = set(HookRegistry._hooks)
        expected_release_target = f"{MultimodalInputs.__module__}.MultimodalInputs.release_features"
        assert expected_release_target in expected_targets

        # Snapshot every patched attribute so monkeypatch restores real SGLang classes.
        for target in expected_targets:
            owner_path, attr_name = target.rsplit(".", 1)
            owner = pkgutil.resolve_name(owner_path)
            raw_attr = (
                owner.__dict__[attr_name]
                if isinstance(owner, type) and attr_name in owner.__dict__
                else getattr(owner, attr_name)
            )
            monkeypatch.setattr(owner, attr_name, raw_attr)

        original_release = MultimodalInputs.release_features
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger="sglang.srt.plugins.hook_registry"):
            HookRegistry.apply_hooks()

        hook_errors = [
            record
            for record in caplog.records
            if record.name == "sglang.srt.plugins.hook_registry" and record.levelno >= logging.ERROR
        ]
        assert not hook_errors, f"unexpected hook errors: {[r.message for r in hook_errors]}"
        assert expected_targets.issubset(HookRegistry._patched)
        assert getattr(MultimodalInputs.release_features, "__wrapped__", None) is original_release

        legacy_released = []
        lease_released = []
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 4)],
            precomputed_embeddings=torch.zeros((4, 8)),
        )
        item.set_pad_value()
        received = MultimodalProcessorOutput(
            mm_items=[item],
            input_ids=[1, 151655, 151655, 151655, 151655, 2],
            im_token_id=151655,
        )
        legacy_fin = weakref.finalize(received, legacy_released.append, "legacy")

        has_item_lease = hasattr(item, "set_embedding_pool_lease")
        lease_fin = None
        if has_item_lease:
            lease = _FakePoolLease()
            lease_fin = weakref.finalize(lease, lease_released.append, "lease")
            received.__dict__["_embedding_pool_lease"] = lease
            item.set_embedding_pool_lease(lease)
            del lease

        prepared = plugin.retain_receiver_owner(
            lambda _sched, raw: MultimodalInputs.from_processor_output(raw),
            object(),
            received,
        )
        req = SimpleNamespace(rid="real-sglang-release", multimodal_inputs=prepared)
        req._cycle = req
        del received
        gc.collect()

        assert legacy_fin.alive and not legacy_released
        if has_item_lease:
            assert lease_fin is not None and lease_fin.alive and not lease_released

        # Real hooked MultimodalInputs.release_features() drops owner immediately.
        prepared.release_features()
        assert legacy_released == ["legacy"] and not legacy_fin.alive
        if has_item_lease:
            assert lease_released == ["lease"] and not lease_fin.alive

        # Repeat release_features() and later release_inflight_owners() stay idempotent.
        prepared.release_features()
        assert plugin.release_inflight_owners([req], object()) is None
        assert legacy_released == ["legacy"]
        if has_item_lease:
            assert lease_released == ["lease"]
    finally:
        if req is not None:
            req._cycle = None
        HookRegistry.reset()


def test_managed_launcher_launch_wires_bootstrap_and_scheduler_metrics(monkeypatch):
    """ManagedLauncher.launch delegates to SglangLauncher.launch so bootstrap + metrics both run."""
    import smg_grpc_servicer.sglang.epd_launcher as epd_launcher
    import smg_grpc_servicer.sglang.rust as sglang_rust

    calls = []
    metrics_sentinel = object()
    monkeypatch.setattr(
        sglang_rust,
        "launch_scheduler_ranks",
        lambda args, *, handshake_port, encode_bridge=None: (
            calls.append(("ranks", handshake_port, encode_bridge)) or "engine"
        ),
    )
    monkeypatch.setattr(
        sglang_rust,
        "serve_scheduler_metrics",
        lambda args: calls.append(("metrics", args)) or metrics_sentinel,
    )
    args = SimpleNamespace(host="127.0.0.1", encoder_bootstrap_port=9100)

    prefill_launcher = epd_launcher.launcher({"role": "prefill"})
    assert not hasattr(prefill_launcher, "launch_ranks")
    assert prefill_launcher.launch(args, 5555, {}) == "engine"
    assert prefill_launcher.scheduler_metrics is metrics_sentinel
    assert calls[0][0] == "ranks" and calls[0][1] == 5555
    assert isinstance(calls[0][2], epd_launcher.ManagedBootstrap)
    assert calls[1] == ("metrics", args)

    calls.clear()
    decode_launcher = epd_launcher.launcher({"role": "decode"})
    assert decode_launcher.launch(args, 5556, {}) == "engine"
    assert decode_launcher.scheduler_metrics is metrics_sentinel
    assert calls[0] == ("ranks", 5556, None)
    assert calls[1] == ("metrics", args)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_advertise_preserves_ready_response_struct_and_wire_payload(monkeypatch, role):
    """AFTER hook on ready_response_for_scheduler must keep WireEngineCoreReadyResponse intact."""
    msgspec = pytest.importorskip("msgspec")
    pytest.importorskip("zmq")
    from smg_grpc_servicer.sglang import zmq_msgpack as wire

    verified = []
    scheduler = SimpleNamespace(name=f"sched-{role}")
    monkeypatch.setattr(plugin.native, "verify_contract", verified.append)
    monkeypatch.setenv(plugin.ROLE_ENV, role)

    original = wire.WireEngineCoreReadyResponse(
        max_model_len=8192,
        num_gpu_blocks=256,
        block_size=16,
        vllm_version="sglang-test",
        data_parallel_size=4,
        data_parallel_rank=2,
    )
    assert original.sglang_managed is None

    advertised = plugin.advertise(original, scheduler)

    assert verified == [scheduler]
    assert isinstance(advertised, wire.WireEngineCoreReadyResponse)
    assert original.sglang_managed is None
    assert advertised.data_parallel_size == 4
    assert advertised.data_parallel_rank == 2
    assert advertised.max_model_len == 8192
    expected_managed = {
        "version": 1,
        "role": role,
        "layout": plugin.native.LAYOUT,
        "envelope": "b64",
    }
    if plugin.native.supports_compact_layout():
        expected_managed["layouts"] = [plugin.native.LAYOUT, plugin.native.LAYOUT_COMPACT]
    assert advertised.sglang_managed == expected_managed

    # When smg-grpc-proto predates compact v2 fields, advertise() omits layouts cleanly.
    monkeypatch.setattr(plugin.native, "supports_compact_layout", lambda: False)
    legacy_adv = plugin.advertise(original, scheduler)
    assert legacy_adv.sglang_managed == {
        "version": 1,
        "role": role,
        "layout": plugin.native.LAYOUT,
        "envelope": "b64",
    }

    decoded = msgspec.msgpack.decode(wire.encode(advertised))
    assert decoded["sglang_managed"] == expected_managed
    assert decoded["data_parallel_size"] == 4
    assert decoded["max_model_len"] == 8192

    non_epd = msgspec.msgpack.decode(wire.encode(original))
    assert non_epd["sglang_managed"] is None


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_advertise_ready_response_completes_zmq_msgpack_handshake(monkeypatch, role):
    """Managed EPD ready response returned by advertise() must complete connect_msgpack_engine."""
    import struct
    import tempfile
    import threading

    msgspec = pytest.importorskip("msgspec")
    zmq = pytest.importorskip("zmq")
    from smg_grpc_servicer.sglang import zmq_msgpack as wire

    monkeypatch.setattr(plugin.native, "verify_contract", lambda _scheduler: None)
    monkeypatch.setenv(plugin.ROLE_ENV, role)
    monkeypatch.setattr(wire, "INIT_TIMEOUT_MS", 5_000)
    monkeypatch.setattr(wire, "INIT_POLL_SLICE_MS", 100)

    ready = plugin.advertise(
        wire.WireEngineCoreReadyResponse(
            max_model_len=4096,
            num_gpu_blocks=100,
            block_size=64,
            vllm_version="sglang-test",
            data_parallel_size=4,
        ),
        SimpleNamespace(),
    )

    context = zmq.Context()
    handshake = input_sock = output_sock = None
    thread = None
    recv = None
    outcome = {}
    sender = wire.MsgpackSendSocket()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            handshake = context.socket(zmq.ROUTER)
            handshake.bind("tcp://127.0.0.1:0")
            handshake_addr = handshake.getsockopt_string(zmq.LAST_ENDPOINT)

            input_sock = context.socket(zmq.ROUTER)
            input_addr = f"ipc://{os.path.join(tmp, 'in.sock')}"
            input_sock.bind(input_addr)

            output_sock = context.socket(zmq.PULL)
            output_addr = f"ipc://{os.path.join(tmp, 'out.sock')}"
            output_sock.bind(output_addr)

            def engine_side():
                try:
                    outcome["recv"] = wire.connect_msgpack_engine(
                        context, handshake_addr, 3, ready, 1000, sender
                    )
                except BaseException as exc:
                    outcome["error"] = exc

            thread = threading.Thread(target=engine_side, daemon=True)
            thread.start()

            assert handshake.poll(5000), (
                f"timed out waiting for HELLO (engine error: {outcome.get('error')!r})"
            )
            identity, hello_raw = handshake.recv_multipart()
            hello = msgspec.msgpack.decode(hello_raw)
            assert identity == struct.pack("<H", 3)
            assert (hello["status"], hello["engine_count"]) == ("HELLO", 4)

            init = wire.WireHandshakeInitMessage(
                addresses=wire.WireHandshakeAddresses(inputs=[input_addr], outputs=[output_addr])
            )
            handshake.send_multipart([identity, wire.encode(init)])

            assert handshake.poll(5000), "timed out waiting for READY"
            identity2, ready_raw = handshake.recv_multipart()
            ready_msg = msgspec.msgpack.decode(ready_raw)
            assert identity2 == identity
            assert (ready_msg["status"], ready_msg["engine_count"]) == ("READY", 4)

            assert input_sock.poll(5000), "timed out waiting for registration"
            reg_identity, reg_raw = input_sock.recv_multipart()
            registration = msgspec.msgpack.decode(reg_raw)
            assert reg_identity == identity
            assert registration["max_model_len"] == 4096
            assert registration["data_parallel_size"] == 4
            expected_reg = {
                "version": 1,
                "role": role,
                "layout": plugin.native.LAYOUT,
                "envelope": "b64",
            }
            if plugin.native.supports_compact_layout():
                expected_reg["layouts"] = [plugin.native.LAYOUT, plugin.native.LAYOUT_COMPACT]
            assert registration["sglang_managed"] == expected_reg

            thread.join(timeout=10)
            assert not thread.is_alive(), "connect_msgpack_engine thread hung"
            assert "error" not in outcome, f"handshake failed: {outcome.get('error')!r}"
            recv = outcome["recv"]
    finally:
        if thread is not None:
            thread.join(timeout=10.0)
        recv = recv or outcome.get("recv")
        if recv is not None:
            recv.close()
        sender.close()
        for sock in (handshake, input_sock, output_sock):
            if sock is not None:
                sock.close(linger=0)
        if thread is None or not thread.is_alive():
            # Thread has exited, so destroy() is thread-safe and also closes
            # any DEALER socket still held by outcome["error"].__traceback__.
            context.destroy(linger=0)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_managed_launcher_inherits_warmup_env_and_plans_text_only_stand_in(monkeypatch, role):
    """Managed P/D inherits SMG_SGLANG_SERVICER_WARMUP and plans text-only stand-in warmup."""
    from smg_grpc_servicer.sglang import epd_launcher, rust
    from smg_grpc_servicer.sglang.warmup import WARMUP_ENV
    from smg_grpc_servicer.warmup import plan_warmup

    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.mode", None)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.utils",
        SimpleNamespace(DisaggregationMode=object, FAKE_BOOTSTRAP_HOST="2.2.2.2"),
    )
    monkeypatch.setattr(
        rust,
        "media_warmup",
        lambda *_args, **_kwargs: pytest.fail("managed P/D must not plan a media warmup step"),
    )

    monkeypatch.setattr("smg_grpc_servicer.sglang.warmup.standin_kv_freed", lambda: False)
    managed = epd_launcher.launcher({"role": role})
    assert managed.warmup_env == WARMUP_ENV

    args = SimpleNamespace(
        disaggregation_mode=role,
        language_only=True,
        encoder_only=False,
        encoder_transfer_backend="mooncake",
        dp_size=2,
        enable_dp_attention=False,
        attn_dp_size=1,
        max_running_requests=16,
        chunked_prefill_size=2048,
        max_prefill_tokens=None,
        context_length=4096,
    )
    facts = {"is_generation": True, "max_context_length": 4096, "vocab_size": 32000}

    inputs = managed.warmup_inputs(args, facts)
    assert inputs is not None
    assert inputs.lone_leg_bootstrap == "2.2.2.2"
    assert inputs.prefill_only is (role == "prefill")
    assert inputs.media_leg is False
    assert inputs.data_parallel_size == 2
    assert managed.media is None

    plan = plan_warmup(inputs, level="fast", nonce="abcd1234")
    assert plan.steps
    assert all(step.kind != "media" for step in plan.steps)
    all_reqs = [req for step in plan.steps for req in step.requests]
    assert all(not req.media for req in all_reqs)
    assert all(req.lone_leg_bootstrap == "2.2.2.2" for req in all_reqs)
    assert all(req.request_id.startswith("smg-warmup-abcd1234-") for req in all_reqs)
    if role == "prefill":
        assert len(plan.steps) == 1
        assert [req.data_parallel_rank for req in plan.steps[0].requests] == [0, 1]
        # Opting into SMG_SGLANG_SERVICER_WARMUP_PREFILL_STEP runs the full prefill
        # ladder, multi-sequence prefill batches, logprob step, and second pass
        # (still skipping the decode staircase and keeping media_leg off).
        monkeypatch.setattr(rust, "prepare_model_metadata", lambda _args: None)
        monkeypatch.setenv(rust.PREFILL_STEP_ENV, "on")
        managed.prepare(args)
        opted_inputs = managed.warmup_inputs(args, facts)
        assert opted_inputs.prefill_only_step is True
        assert opted_inputs.media_leg is False
        opted_plan = plan_warmup(opted_inputs, level="fast", nonce="abcd1234")
        assert not any(s.kind == "decode" for s in opted_plan.steps)
        assert not any(s.kind == "media" for s in opted_plan.steps)
        names = [s.name for s in opted_plan.steps]
        assert "prefill 65 tokens" in names and "prefill 2048 tokens" in names
        assert "prefill batch 4x64 tokens" in names and "prefill batch 4x65 tokens" in names
        assert "prefill 8 tokens (logprob)" in names
        assert all({r.data_parallel_rank for r in s.requests} == {0, 1} for s in opted_plan.steps)
    else:
        assert any(step.kind == "decode" for step in plan.steps)
        assert any(step.kind == "prefill" for step in plan.steps)


def test_managed_launcher_resolves_server_args_for_warmup_after_kv_events_default(monkeypatch):
    """ManagedLauncher.warmup_inputs resolves unresolved server_args so resolved
    chunked_prefill_size reaches the warm-up planner without sealing args before
    kv_events_default."""
    from smg_grpc_servicer.sglang import epd_launcher
    from smg_grpc_servicer.sglang import warmup as sglang_warmup

    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.mode", None)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.utils",
        SimpleNamespace(DisaggregationMode=object, FAKE_BOOTSTRAP_HOST="2.2.2.2"),
    )
    monkeypatch.setattr(
        sglang_warmup, "resolved_server_args", lambda args: getattr(args, "resolved", args)
    )

    class SealingArgs(SimpleNamespace):
        def resolve_once(self):
            assert self.kv_events_config is not None
            self.resolved = SimpleNamespace(
                disaggregation_mode="prefill", attn_dp_size=2, chunked_prefill_size=4096
            )
            self._resolution_finished = True

    args = SealingArgs(
        disaggregation_mode="prefill",
        language_only=True,
        dp_size=2,
        enable_dp_attention=True,
        chunked_prefill_size=8192,
        kv_events_config=None,
        port=30011,
    )
    facts = {"is_generation": True, "max_context_length": 4096, "vocab_size": 32000}

    managed = epd_launcher.launcher({"role": "prefill"})
    monkeypatch.delenv(managed.kv_events_env, raising=False)
    # kv_events_default mutates kv_events_config while args are still unsealed.
    assert managed.kv_events_default(args) is not None
    assert args.kv_events_config is not None
    assert not hasattr(args, "resolved")

    inputs = managed.warmup_inputs(args, facts)
    assert inputs is not None
    assert inputs.max_num_batched_tokens == 4096
    assert inputs.data_parallel_size == 2


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_managed_launcher_serve_wires_warmup_and_respects_off(monkeypatch, tmp_path, role):
    """ManagedLauncher.serve holds readiness and passes warmup to supervise unless knob is off."""
    import types

    from smg_grpc_servicer import rust_lifecycle
    from smg_grpc_servicer.sglang import epd_launcher, prepared_input, rust
    from smg_grpc_servicer.sglang.warmup import WARMUP_ENV

    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.mode", None)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.utils",
        SimpleNamespace(DisaggregationMode=object, FAKE_BOOTSTRAP_HOST="2.2.2.2"),
    )
    monkeypatch.setattr(prepared_input, "supports_routing_labels", lambda: True)
    monkeypatch.setenv(rust.HANDSHAKE_PORT_ENV, "24322")
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    monkeypatch.setattr(
        rust.SglangLauncher,
        "facts",
        lambda self, args: {
            "model_path": args.model_path,
            "data_parallel_size": 1,
            "is_generation": True,
            "max_context_length": 4096,
            "vocab_size": 32000,
        },
    )
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda args: None)
    monkeypatch.setattr(rust, "launch_scheduler_ranks", lambda *a, **kw: "engine")
    monkeypatch.setattr(rust, "serve_scheduler_metrics", lambda *a, **kw: None)

    def run_once(env_value):
        if env_value is None:
            monkeypatch.delenv(WARMUP_ENV, raising=False)
        else:
            monkeypatch.setenv(WARMUP_ENV, env_value)
        captured = {}

        class FakeServer:
            def __init__(self, **kwargs):
                self.address = kwargs["bind_address"]
                self.ready_calls = []
                captured["server_kwargs"] = kwargs
                captured["server"] = self

            def set_ready(self, ready: bool):
                self.ready_calls.append(ready)

        servicer = types.ModuleType("smg.servicer")
        servicer.SglangGrpcServer = FakeServer
        servicer.init_servicer_tracing = lambda *_a, **_kw: None
        pkg = types.ModuleType("smg")
        pkg.servicer = servicer
        monkeypatch.setitem(sys.modules, "smg", pkg)
        monkeypatch.setitem(sys.modules, "smg.servicer", servicer)

        async def fake_supervise(server, engine, *, warmup=None, **_kwargs):
            captured["warmup"] = warmup
            return 0

        monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
        args = SimpleNamespace(
            model_path="org/vlm",
            tokenizer_path=None,
            served_model_name="org/vlm",
            host="127.0.0.1",
            port=30011,
            dp_size=1,
            disaggregation_mode=role,
            language_only=True,
            encoder_only=False,
            encoder_transfer_backend="mooncake",
            max_running_requests=8,
            chunked_prefill_size=2048,
            max_prefill_tokens=None,
            context_length=4096,
            enable_metrics=False,
        )
        assert asyncio.run(epd_launcher.launcher({"role": role}).serve(args)) == 0
        return captured

    default_enabled = run_once(None)
    assert callable(default_enabled["warmup"])
    assert default_enabled["server"].ready_calls == [False]
    default_nonce = default_enabled["server_kwargs"]["warmup_nonce"]
    default_plan = default_enabled["warmup"].args[0]
    assert default_plan.steps
    assert all(
        req.request_id.startswith(f"smg-warmup-{default_nonce}-")
        for step in default_plan.steps
        for req in step.requests
    )

    enabled = run_once("fast")
    assert callable(enabled["warmup"])
    assert enabled["server"].ready_calls == [False]
    enabled_nonce = enabled["server_kwargs"]["warmup_nonce"]
    enabled_plan = enabled["warmup"].args[0]
    assert enabled_plan.steps
    assert all(
        req.request_id.startswith(f"smg-warmup-{enabled_nonce}-")
        for step in enabled_plan.steps
        for req in step.requests
    )

    disabled = run_once("off")
    assert disabled["warmup"] is None
    assert disabled["server"].ready_calls == []


@pytest.mark.parametrize(
    "dp_kwargs",
    [
        {"dp_size": 8, "enable_dp_attention": True, "attn_dp_size": None},
        {"dp_size": 1, "enable_dp_attention": False, "attn_dp_size": 8},
    ],
    ids=["pinned-dp-attention", "rewritten-attn-dp"],
)
def test_managed_decode_attention_dp_scales_per_rank_warmup_window(monkeypatch, dp_kwargs):
    """Managed decode warmup divides --max-running-requests across attention-DP ranks."""
    from smg_grpc_servicer.sglang import epd_launcher
    from smg_grpc_servicer.warmup import plan_warmup

    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.mode", None)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.utils",
        SimpleNamespace(DisaggregationMode=object, FAKE_BOOTSTRAP_HOST="2.2.2.2"),
    )
    managed = epd_launcher.launcher({"role": "decode"})
    args = SimpleNamespace(
        disaggregation_mode="decode",
        language_only=True,
        encoder_only=False,
        encoder_transfer_backend="mooncake",
        max_running_requests=128,
        chunked_prefill_size=2048,
        max_prefill_tokens=None,
        context_length=4096,
        **dp_kwargs,
    )
    facts = {"is_generation": True, "max_context_length": 4096, "vocab_size": 32000}

    inputs = managed.warmup_inputs(args, facts)
    assert inputs is not None
    assert inputs.max_num_seqs == 16
    assert inputs.data_parallel_size == 8

    plan = plan_warmup(inputs, level="fast", nonce="abcd1234")
    decode_steps = [step for step in plan.steps if step.kind == "decode"]
    assert decode_steps
    # Each attention-DP rank receives at most its 16-slot share per decode step.
    for step in decode_steps:
        per_rank_counts = {}
        for req in step.requests:
            per_rank_counts[req.data_parallel_rank] = (
                per_rank_counts.get(req.data_parallel_rank, 0) + 1
            )
        assert max(per_rank_counts.values()) <= 16


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_managed_plugin_hooks_pass_stand_in_bootstrap_warmup_without_epd_transfer(
    monkeypatch, role
):
    """Stand-in bootstrap text warmup bypasses managed envelope/export and cleanly releases."""
    monkeypatch.setenv(plugin.ROLE_ENV, role)
    sent_metadata = []

    class FakeSender:
        def send_multipart(self, frames, flags=0):
            sent_metadata.append(frames)

    monkeypatch.setattr(plugin, "_sender", FakeSender() if role == "prefill" else None)

    recv_req = SimpleNamespace(
        rid="smg-warmup-abcd1234-0",
        input_ids=[1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008],
        mm_inputs=None,
        need_wait_for_mm_inputs=False,
        input_embeds=None,
        bootstrap_host="2.2.2.2",
        bootstrap_port=None,
        bootstrap_room=0,
        sampling_params=SimpleNamespace(custom_params=None),
    )
    handled = []

    def original_handle(scheduler, req, *args, **kwargs):
        handled.append((req, kwargs))
        return "handled"

    assert plugin.prepare_request(original_handle, object(), recv_req) == "handled"
    assert len(handled) == 1
    assert "mm_input_error" not in handled[0][1]

    if role == "prefill":
        req = SimpleNamespace(
            rid="smg-warmup-abcd1234-0",
            multimodal_inputs=None,
            need_wait_for_mm_inputs=False,
            input_embeds=None,
            bootstrap_host="2.2.2.2",
            bootstrap_port=None,
            bootstrap_room=0,
            to_finish=None,
            sampling_params=SimpleNamespace(custom_params=None),
        )
        queued = []
        assert (
            plugin.before_queue(lambda _s, r: queued.append(r) or "queued", object(), req)
            == "queued"
        )
        assert queued == [req]
        assert sent_metadata == []
        assert not getattr(req, "_smg_managed_exported", False)
        assert plugin.release_inflight_owners([req], object()) is None
        assert plugin.release_aborted_prefill_owner(True, object(), req) is None
        assert plugin.release_bootstrap_failure_owner(None, object(), req) is None


@pytest.mark.parametrize(
    ("vision_n_layers", "should_pass"),
    [(32, True), (1, True), (0, False), (None, False), (True, False)],
)
def test_verify_contract_accepts_flattened_deepseek_v41_vision_only_when_layers_positive(
    monkeypatch, vision_n_layers, should_pass
):
    """DeepSeek-V4.1 flattens vision_config onto hf_config; accept vision_n_layers > 0 only."""
    native = plugin.native
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.req_types",
        SimpleNamespace(
            MultimodalDataItem=SimpleNamespace(__struct_fields__=native._ITEM_FIELDS),
            MultimodalProcessorOutput=SimpleNamespace(__struct_fields__=native._OUTPUT_FIELDS),
        ),
    )

    class _V41Scheduler:
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                vision_config=None,
                vision_n_layers=vision_n_layers,
            )
        )

        def _add_request_to_queue(self, req):
            pass

        def handle_generate_request(self, recv_req, *, mm_input_error=None):
            pass

        _get_multimodal_inputs = _maybe_compute_mrope_positions = _add_request_to_queue

    if should_pass:
        native.verify_contract(_V41Scheduler())
    else:
        with pytest.raises(ValueError, match="requires a vision model"):
            native.verify_contract(_V41Scheduler())


def test_deepseek_v41_export_and_decode_omit_grid_and_mrope_and_reject_invalid_metadata(
    monkeypatch,
):
    """DeepSeek-V4.1 P->D roundtrip validates n_vit_h/n_vit_w without fabricating image_grid_thw."""
    torch = pytest.importorskip("torch")
    from smg_grpc_servicer.sglang import prepared_input as native

    class _FakeModality:
        IMAGE = SimpleNamespace(name="IMAGE")
        VIDEO = SimpleNamespace(name="VIDEO")

    class _FakeItem(SimpleNamespace):
        __struct_fields__ = native._ITEM_FIELDS | {
            "identity",
            "pad_values",
            "processor_fingerprint",
        }

        def __init__(self, **kw):
            kw.setdefault("feature", None)
            kw.setdefault("precomputed_embeddings", None)
            kw.setdefault("keep_device_embedding", False)
            kw["model_specific_data"] = dict(kw.get("model_specific_data") or {})
            super().__init__(**kw)

    class _FakeOutput(SimpleNamespace):
        __struct_fields__ = native._OUTPUT_FIELDS

        def __init__(self, **kw):
            kw.setdefault("mrope_positions", None)
            kw.setdefault("mrope_position_delta", None)
            kw.setdefault("token_type_ids", None)
            super().__init__(**kw)

    monkeypatch.setattr(
        native,
        "_import_mm_types",
        lambda: (_FakeItem, _FakeOutput, _FakeModality, lambda v: SimpleNamespace(value=v)),
    )
    monkeypatch.setattr(native, "_import_mm_item_types", lambda: (_FakeItem, _FakeOutput))

    pb = native._proto()
    binding = pb.InputBinding(
        prefill_rid="v41-p",
        decode_rid="v41-d",
        layout_contract=native.LAYOUT,
        model_revision="rev1",
        processor_contract="smg-image-grid-v1",
        bootstrap=pb.Bootstrap(host="127.0.0.1", port=8998, room=7),
    )

    def _make_req(model_specific_data, modality=_FakeModality.IMAGE):
        item = _FakeItem(
            modality=modality,
            hash=42,
            pad_value=1_000_001,
            offsets=[(1, 4)],
            format=SimpleNamespace(value=1),
            identity=b"\x07" * 32,
            pad_values=(1_000_001,),
            model_specific_data=model_specific_data,
        )
        mm = SimpleNamespace(
            mm_items=[item],
            im_token_id=129264,
            im_start_id=None,
            im_end_id=None,
            video_token_id=None,
            mrope_positions=None,
            mrope_position_delta=None,
            token_type_ids=None,
        )
        return SimpleNamespace(
            multimodal_inputs=mm,
            to_finish=None,
            rid="v41-p",
            origin_input_ids_unpadded=[1, 129264, 129264, 129264, 129264, 2],
            origin_input_ids=[1, 1_000_001, 1_000_001, 1_000_001, 1_000_001, 2],
        )

    for valid_meta in (
        {"n_vit_h": 39, "n_vit_w": 39},
        {
            "n_vit_h": torch.tensor(39, dtype=torch.int64),
            "n_vit_w": torch.tensor(45, dtype=torch.int64),
        },
        {},
    ):
        manifest = native.export_layout(_make_req(valid_meta), binding, require_mrope=False)
        assert manifest.image_token_id == 129264
        assert manifest.image_start_id == 0
        assert manifest.image_end_id == 0
        assert not manifest.HasField("mrope_positions")
        assert list(manifest.images[0].grid_thw) == []

        decoded = native.decode_input(manifest, require_mrope=False)
        assert decoded.im_token_id == 129264
        assert decoded.im_start_id is None
        assert decoded.im_end_id is None
        assert decoded.mrope_positions is None
        assert decoded.mm_items[0].model_specific_data == {}
        assert decoded.mm_items[0].feature is None
        assert decoded.mm_items[0].precomputed_embeddings is None

    for bad_meta in (
        {"n_vit_h": 39},
        {"n_vit_h": 39, "n_vit_w": 39, "image_grid_thw": [[1, 39, 39]]},
        {"n_vit_h": True, "n_vit_w": 39},
        {"n_vit_h": 0, "n_vit_w": 39},
        {"n_vit_h": -1, "n_vit_w": 39},
        {"n_vit_h": torch.tensor([39], dtype=torch.int64), "n_vit_w": 39},
        {"n_vit_h": torch.tensor(39.0, dtype=torch.float32), "n_vit_w": 39},
        {"n_vit_h": torch.tensor(True), "n_vit_w": 39},
    ):
        with pytest.raises(ValueError):
            native.export_layout(_make_req(bad_meta), binding, require_mrope=False)

    # n_vit_h/n_vit_w on VIDEO is rejected.
    with pytest.raises(ValueError, match="unsupported managed media metadata"):
        native.export_layout(
            _make_req({"n_vit_h": 39, "n_vit_w": 39}, modality=_FakeModality.VIDEO),
            binding,
            require_mrope=False,
        )


def test_decode_envelope_bytes_accepts_b64_and_legacy_hex_with_bounds(monkeypatch):
    """Envelope decoder accepts b64: and legacy hex strings under strict byte bounds."""
    import base64

    for payload in (b"", b"\x00", b"\x01\x02", b"\x01\x02\x03", b"\x00\xff\xfe\x80\x7f"):
        b64_value = "b64:" + base64.b64encode(payload).decode("ascii")
        assert plugin._decode_envelope_bytes(b64_value, "manifest") == payload
        assert plugin._decode_envelope_bytes(payload.hex(), "manifest") == payload

    monkeypatch.setattr(plugin.native, "MAX_MANIFEST_BYTES", 5)

    assert (
        plugin._decode_envelope_bytes(
            "b64:" + base64.b64encode(b"12345").decode("ascii"), "manifest"
        )
        == b"12345"
    )
    assert plugin._decode_envelope_bytes(b"12345".hex(), "manifest") == b"12345"

    # Base64 string exceeding pre-decode char cap (max_b64_len = 4 + 8 = 12 for 5 bytes).
    with pytest.raises(ValueError, match="exceeds byte bound"):
        plugin._decode_envelope_bytes("b64:" + "!" * 13, "manifest")

    # Base64 string within pre-decode char cap (12 chars) whose decoded length is 6 > 5 bytes.
    six_byte_b64 = "b64:" + base64.b64encode(b"123456").decode("ascii")
    assert len(six_byte_b64) == 12
    with pytest.raises(ValueError, match="exceeds byte bound"):
        plugin._decode_envelope_bytes(six_byte_b64, "manifest")

    # Legacy hex string exceeding 2x MAX_MANIFEST_BYTES.
    with pytest.raises(ValueError, match="exceeds byte bound"):
        plugin._decode_envelope_bytes(b"123456".hex(), "manifest")

    # Invalid base64 syntax, misaligned length, excess/leading/discontinuous padding, whitespace,
    # non-ASCII, and unsupported non-string value types.
    for bad_b64 in (
        "b64:not!",
        "b64:abc",
        "b64:TWFu=",
        "b64:TWFu====",
        "b64:\u00e9===",
        "b64:====",
        "b64: AA==",
        "b64:AAAA    ",
        "b64:AAAA!!!!",
        "b64:AA=A",
    ):
        with pytest.raises(ValueError, match="invalid base64"):
            plugin._decode_envelope_bytes(bad_b64, "binding")

    # Exercise Python 3.10 decoder selection without mutating the shared stdlib binascii module.
    real_b64decode = base64.b64decode
    fallback_calls = []

    def _legacy_a2b_base64(_data, **_kwargs):
        raise TypeError("a2b_base64() got an unexpected keyword argument 'strict_mode'")

    def _recording_b64decode(payload, validate=False):
        fallback_calls.append(validate)
        return real_b64decode(payload, validate=validate)

    monkeypatch.setattr(plugin, "binascii", SimpleNamespace(a2b_base64=_legacy_a2b_base64))
    monkeypatch.setattr(plugin, "base64", SimpleNamespace(b64decode=_recording_b64decode))
    monkeypatch.setattr(plugin, "_B64_DECODE_STRICT", plugin._select_b64_decoder())
    assert (
        plugin._decode_envelope_bytes(
            "b64:" + base64.b64encode(b"12345").decode("ascii"), "manifest"
        )
        == b"12345"
    )
    assert fallback_calls == [True]
    with pytest.raises(ValueError, match="invalid base64"):
        plugin._decode_envelope_bytes("b64:not!", "binding")

    for bad_type in (None, 123, b"12345", bytearray(b"12345"), memoryview(b"12345"), ["aa"]):
        with pytest.raises(ValueError, match="must be str"):
            plugin._decode_envelope_bytes(bad_type, "binding")


@pytest.mark.parametrize("encoding", ["b64", "hex"])
def test_prepare_request_roundtrips_b64_and_legacy_hex_envelopes(monkeypatch, encoding):
    """Decode prepare_request decodes binding and manifest across b64: and legacy hex."""
    import base64

    binding_raw = b"\x08\x01\x12\x07binding"
    manifest_raw = b"\x08\x01\x12\x08manifest"

    def _encode(data: bytes):
        if encoding == "b64":
            return "b64:" + base64.b64encode(data).decode("ascii")
        return data.hex()

    seen_binding = []
    seen_manifest = []

    class _BindingStub:
        @classmethod
        def FromString(cls, payload: bytes):
            seen_binding.append(payload)
            return SimpleNamespace(bootstrap=SimpleNamespace(room=42))

    class _ManifestStub:
        @classmethod
        def FromString(cls, payload: bytes):
            seen_manifest.append(payload)
            return SimpleNamespace(unpadded_ids=[10, 151655, 20], images=[object()])

    monkeypatch.setenv(plugin.ROLE_ENV, "decode")
    monkeypatch.setattr(
        plugin.native,
        "_proto",
        lambda: SimpleNamespace(InputBinding=_BindingStub, PreparedDecodeInput=_ManifestStub),
    )
    monkeypatch.setattr(plugin.native, "decode_input", lambda _m, require_mrope=True: "bound-mm")

    envelope = {
        "role": "decode",
        "binding": _encode(binding_raw),
        "manifest": _encode(manifest_raw),
        "text_only": False,
    }
    recv_req = SimpleNamespace(
        rid=f"decode-{encoding}",
        mm_inputs=None,
        need_wait_for_mm_inputs=False,
        input_ids=[1],
        input_text="ignored",
        sampling_params=SimpleNamespace(custom_params={plugin.ENVELOPE: envelope}),
    )
    scheduler = SimpleNamespace(model_config=SimpleNamespace(model_is_mrope=True))

    handled = []
    plugin.prepare_request(lambda _s, req, **kw: handled.append((req, kw)), scheduler, recv_req)
    assert len(handled) == 1 and "mm_input_error" not in handled[0][1]
    assert seen_binding == [binding_raw]
    assert seen_manifest == [manifest_raw]
    assert recv_req.mm_inputs == "bound-mm"
    assert recv_req.input_ids == [10, 151655, 20]
    assert recv_req.input_text is None


def test_compact_prepared_input_ids_and_derived_padding_without_torch(monkeypatch):
    """Compact unpadded_ids_le and derive_padded_ids round-trip, fall back, and reject ambiguity."""
    from array import array

    from smg_grpc_servicer.sglang import prepared_input as native

    # _pack_u32_le and extract_unpadded_ids across list, array('I'), array('q'), and error bounds.
    sample_ids = [1, 151655, 151655, 151655, 2]
    for src in (sample_ids, array("I", sample_ids), array("q", sample_ids)):
        arr_u32, raw_le = native._pack_u32_le(src)
        assert arr_u32.tolist() == sample_ids
        assert len(raw_le) == len(sample_ids) * 4
        compact_stub = SimpleNamespace(unpadded_ids=[], unpadded_ids_le=raw_le)
        assert native.extract_unpadded_ids(compact_stub) == sample_ids

    assert native.extract_unpadded_ids(SimpleNamespace(unpadded_ids=sample_ids)) == sample_ids

    _, valid_le = native._pack_u32_le(sample_ids)
    with pytest.raises(ValueError, match="ambiguous managed unpadded_ids"):
        native.extract_unpadded_ids(
            SimpleNamespace(unpadded_ids=sample_ids, unpadded_ids_le=valid_le)
        )
    with pytest.raises(ValueError, match="carries no unpadded ids"):
        native.extract_unpadded_ids(SimpleNamespace(unpadded_ids=[]))
    with pytest.raises(ValueError, match="invalid managed unpadded_ids_le byte length"):
        native.extract_unpadded_ids(
            SimpleNamespace(unpadded_ids=[], unpadded_ids_le=valid_le + b"\x00")
        )
    monkeypatch.setattr(native, "MAX_TOKENS", 4)
    with pytest.raises(ValueError, match="exceeds token bound"):
        native.extract_unpadded_ids(SimpleNamespace(unpadded_ids=[], unpadded_ids_le=valid_le))
    with pytest.raises(ValueError, match="exceeds token bound"):
        native.extract_unpadded_ids(SimpleNamespace(unpadded_ids=sample_ids))
    monkeypatch.setattr(native, "MAX_TOKENS", 1_048_576)

    # _padding_sequence, _derive_padded_ids_from_manifest, and _matches_derived_padded_ids.
    assert native._padding_sequence([99], 3) == [99, 99, 99]
    assert native._padding_sequence([10, 20], 5) == [10, 20, 10, 20, 10]
    cycling_images = [
        SimpleNamespace(pad_values=[700, 701], offsets=[SimpleNamespace(start=1, end=3)])
    ]
    assert native._derive_padded_ids_from_manifest(sample_ids, cycling_images) == [
        1,
        700,
        701,
        700,
        2,
    ]
    with pytest.raises(ValueError, match="lacks pad_values"):
        native._derive_padded_ids_from_manifest(
            sample_ids, [SimpleNamespace(pad_values=[], offsets=[SimpleNamespace(start=1, end=2)])]
        )
    with pytest.raises(ValueError, match="invalid managed media offset"):
        native._derive_padded_ids_from_manifest(
            sample_ids,
            [
                SimpleNamespace(
                    pad_values=[700],
                    offsets=[SimpleNamespace(start=1, end=2), SimpleNamespace(start=2, end=3)],
                )
            ],
        )

    class _ProtoMsg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

        def HasField(self, name):
            return getattr(self, name, None) is not None

    class _Repeated(list):
        def __init__(self, factory):
            super().__init__()
            self._factory = factory

        def add(self, **kw):
            item = self._factory(**kw)
            self.append(item)
            return item

    class _CompactManifest(_ProtoMsg):
        DESCRIPTOR = SimpleNamespace(
            fields_by_name={"unpadded_ids_le", "derive_padded_ids", "mrope_runs_le"}
        )

        def __init__(self, **kw):
            kw.setdefault("unpadded_ids", [])
            kw.setdefault("padded_ids", [])
            kw.setdefault("unpadded_ids_le", b"")
            kw.setdefault("derive_padded_ids", False)
            kw.setdefault("mrope_runs_le", b"")
            kw.setdefault("mrope_positions", None)
            kw.setdefault("mrope_delta", None)
            kw.setdefault("token_types", None)
            kw.setdefault("images", _Repeated(_ProtoMsg))
            super().__init__(**kw)

    class _LegacyManifest(_CompactManifest):
        DESCRIPTOR = SimpleNamespace(fields_by_name={"unpadded_ids", "padded_ids"})

    class _FakeModality:
        IMAGE = SimpleNamespace(name="IMAGE")
        VIDEO = SimpleNamespace(name="VIDEO")

    class _FakeItem(SimpleNamespace):
        __struct_fields__ = native._ITEM_FIELDS | {"identity", "pad_values"}

    class _FakeOutput(SimpleNamespace):
        __struct_fields__ = native._OUTPUT_FIELDS

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(tensor=lambda v, dtype=None: v, int64="int64")
    )
    monkeypatch.setattr(
        native,
        "_import_mm_types",
        lambda: (_FakeItem, _FakeOutput, _FakeModality, lambda v: SimpleNamespace(value=v)),
    )
    monkeypatch.setattr(native, "_import_mm_item_types", lambda: (_FakeItem, _FakeOutput))

    pb_compact = SimpleNamespace(PreparedDecodeInput=_CompactManifest, Offset=_ProtoMsg)
    pb_legacy = SimpleNamespace(PreparedDecodeInput=_LegacyManifest, Offset=_ProtoMsg)
    assert native._supports_compact_proto(pb_compact) is True
    assert native._supports_compact_proto(pb_legacy) is False
    assert native._supports_compact_proto(SimpleNamespace(PreparedDecodeInput=object)) is False

    # supports_compact_layout() propagates import and malformed-descriptor errors instead of
    # silently advertising v1 for a broken smg-grpc-proto install.
    monkeypatch.setattr(
        native,
        "_proto",
        lambda: (_ for _ in ()).throw(ImportError("missing smg_grpc_proto")),
    )
    with pytest.raises(ImportError, match="missing smg_grpc_proto"):
        native.supports_compact_layout()
    monkeypatch.setattr(native, "_proto", lambda: SimpleNamespace(PreparedDecodeInput=object))
    with pytest.raises(RuntimeError, match="lacks DESCRIPTOR"):
        native.supports_compact_layout()
    monkeypatch.setattr(native, "_proto", lambda: pb_legacy)
    assert native.supports_compact_layout() is False
    monkeypatch.setattr(native, "_proto", lambda: pb_compact)
    assert native.supports_compact_layout() is True

    binding_v2 = SimpleNamespace(prefill_rid="p-compact", layout_contract=native.LAYOUT_COMPACT)
    binding_v1 = SimpleNamespace(prefill_rid="p-compact", layout_contract=native.LAYOUT)
    # Multi-offset video item with two odd-length spans and cycling pad_values=[700, 701].
    multi_unpadded = [1, 151655, 151655, 151655, 9, 151655, 151655, 151655, 2]
    multi_padded = [1, 700, 701, 700, 9, 700, 701, 700, 2]
    _, multi_le = native._pack_u32_le(multi_unpadded)
    item = SimpleNamespace(
        modality=_FakeModality.VIDEO,
        identity=b"\x02" * 32,
        pad_values=[700, 701],
        offsets=[(1, 3), (5, 7)],
        format=SimpleNamespace(value=1),
        hash=77,
        model_specific_data={},
    )
    mm = SimpleNamespace(
        mm_items=[item],
        im_token_id=151655,
        im_start_id=None,
        im_end_id=None,
        video_token_id=151656,
        mrope_positions=None,
        mrope_position_delta=None,
        token_type_ids=None,
    )
    req = SimpleNamespace(
        rid="p-compact",
        to_finish=None,
        origin_input_ids_unpadded=multi_unpadded,
        origin_input_ids=multi_padded,
        multimodal_inputs=mm,
    )

    monkeypatch.setattr(native, "_proto", lambda: pb_compact)
    # Negotiated v2 emits compact fields and reconstructs multi-offset cycling pad_values exactly.
    compact = native.export_layout(req, binding_v2, require_mrope=False)
    assert compact.unpadded_ids == []
    assert compact.padded_ids == []
    assert compact.derive_padded_ids is True
    assert compact.unpadded_ids_le == multi_le
    restored = native.decode_input(compact, require_mrope=False)
    assert restored.input_ids == multi_unpadded
    assert restored.padded_input_ids == multi_padded

    # An in-span pad mismatch triggers explicit padded_ids fallback under v2 and decodes identically.
    in_span_custom = [1, 700, 999, 700, 9, 700, 701, 700, 2]
    req_in_span = SimpleNamespace(**{**req.__dict__, "origin_input_ids": in_span_custom})
    fallback = native.export_layout(req_in_span, binding_v2, require_mrope=False)
    assert fallback.derive_padded_ids is False
    assert fallback.padded_ids == in_span_custom
    assert native.decode_input(fallback, require_mrope=False).padded_input_ids == in_span_custom

    # Mixed-version pair (v1 binding on compact-capable worker) emits legacy-only fields.
    v1_out = native.export_layout(req, binding_v1, require_mrope=False)
    assert v1_out.unpadded_ids == multi_unpadded
    assert v1_out.padded_ids == multi_padded
    assert v1_out.unpadded_ids_le == b""
    assert v1_out.derive_padded_ids is False
    assert native.decode_input(v1_out, require_mrope=False).padded_input_ids == multi_padded

    # v2 binding fails closed if local smg-grpc-proto lacks compact fields.
    monkeypatch.setattr(native, "_proto", lambda: pb_legacy)
    with pytest.raises(ValueError, match="requires updated smg-grpc-proto"):
        native.export_layout(req, binding_v2, require_mrope=False)
    # v1 binding continues to work on legacy smg-grpc-proto.
    legacy = native.export_layout(req, binding_v1, require_mrope=False)
    assert legacy.unpadded_ids == multi_unpadded
    assert legacy.padded_ids == multi_padded

    # Over-limit serialized manifest aborts deterministically on every TP rank (sender and
    # follower) in before_queue without publishing, serializing once per rank.
    monkeypatch.setattr(native, "_proto", lambda: pb_compact)
    monkeypatch.setattr(native, "MAX_MANIFEST_BYTES", 8)
    published = []
    aborted = []
    serialize_calls = []
    monkeypatch.setattr(
        plugin, "_envelope", lambda _r: ({"role": "prefill", "text_only": False}, binding_v2)
    )

    class _OversizedManifest:
        images = []

        def SerializeToString(self):
            serialize_calls.append(1)
            return b"0123456789"

    monkeypatch.setattr(native, "export_layout", lambda *_a, **_kw: _OversizedManifest())
    sender_stub = SimpleNamespace(send_multipart=lambda parts, flags=0: published.append(parts))
    for rank_sender in (sender_stub, None):
        monkeypatch.setattr(plugin, "_sender", rank_sender)
        oversized_req = SimpleNamespace(
            rid="p-oversize",
            to_finish=None,
            multimodal_inputs=mm,
            sampling_params=SimpleNamespace(custom_params={plugin.ENVELOPE: {"role": "prefill"}}),
            set_finish_with_abort=lambda msg: aborted.append(msg),
        )
        queued_oversize = []
        plugin.before_queue(
            lambda _s, r: queued_oversize.append(r),
            SimpleNamespace(model_config=SimpleNamespace(model_is_mrope=False), tp_size=2),
            oversized_req,
        )
        assert queued_oversize == [oversized_req]
    assert serialize_calls == [1, 1]
    assert published == []
    assert len(aborted) == 2 and all("exceeds byte limit" in msg for msg in aborted)
    monkeypatch.setattr(native, "MAX_MANIFEST_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(plugin, "_sender", None)

    # Malformed non-(3, seq_len) position tensor is rejected before publication on both v1 and v2.
    bad_shape_mm = SimpleNamespace(
        **{
            **mm.__dict__,
            "mrope_positions": SimpleNamespace(ndim=3, shape=(3, 1, len(multi_unpadded))),
        }
    )
    bad_shape_req = SimpleNamespace(**{**req.__dict__, "multimodal_inputs": bad_shape_mm})
    monkeypatch.undo()
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(tensor=lambda v, dtype=None: v, int64="int64")
    )
    monkeypatch.setattr(
        native,
        "_import_mm_types",
        lambda: (_FakeItem, _FakeOutput, _FakeModality, lambda v: SimpleNamespace(value=v)),
    )
    monkeypatch.setattr(native, "_import_mm_item_types", lambda: (_FakeItem, _FakeOutput))
    monkeypatch.setattr(native, "_proto", lambda: pb_compact)
    for bad_binding in (binding_v1, binding_v2):
        with pytest.raises(ValueError, match="shape must be \\(3, seq_len\\)"):
            native.export_layout(bad_shape_req, bad_binding, require_mrope=True)

    # decode_input refuses compact fields under a v1 binding, empty/stale-schema manifests,
    # ambiguous padded_ids, ambiguous M-RoPE, and missing mrope_delta.
    compact_on_v1 = _CompactManifest(**{**compact.__dict__, "binding": binding_v1})
    with pytest.raises(ValueError, match="require layout contract v2"):
        native.decode_input(compact_on_v1, require_mrope=False)

    stale_empty = SimpleNamespace(
        binding=binding_v2,
        unpadded_ids=[],
        padded_ids=[],
        images=[],
        image_token_id=151655,
        image_start_id=0,
        image_end_id=0,
        video_token_id=0,
        HasField=lambda _name: False,
    )
    with pytest.raises(ValueError, match="carries no unpadded ids"):
        native.decode_input(stale_empty, require_mrope=False)

    missing_padded = _CompactManifest(**{**compact.__dict__, "derive_padded_ids": False})
    with pytest.raises(ValueError, match="incomplete managed media layout"):
        native.decode_input(missing_padded, require_mrope=False)

    ambig_pad = _CompactManifest(**{**compact.__dict__, "padded_ids": multi_padded})
    with pytest.raises(ValueError, match="ambiguous managed padded_ids"):
        native.decode_input(ambig_pad, require_mrope=False)

    ambig_mrope = _CompactManifest(
        **{**compact.__dict__, "mrope_positions": object(), "mrope_runs_le": b"\x00" * 56}
    )
    with pytest.raises(ValueError, match="ambiguous native M-RoPE"):
        native.decode_input(ambig_mrope, require_mrope=False)

    no_delta = _CompactManifest(**{**compact.__dict__, "mrope_runs_le": b"\x00" * 56})
    with pytest.raises(ValueError, match="incomplete native M-RoPE"):
        native.decode_input(no_delta, require_mrope=False)


def test_prepare_request_reads_compact_unpadded_ids_le(monkeypatch):
    """epd_plugin.prepare_request populates array/list input_ids from compact unpadded_ids_le."""
    from array import array

    from smg_grpc_servicer.sglang import prepared_input as native

    expected_ids = [10, 151655, 151655, 20]
    _, raw_le = native._pack_u32_le(expected_ids)
    manifest_stub = SimpleNamespace(unpadded_ids=[], unpadded_ids_le=raw_le, images=[object()])
    binding = SimpleNamespace(bootstrap=SimpleNamespace(room=19))
    envelope = {"role": "decode", "manifest": b"wire".hex()}

    monkeypatch.setattr(plugin, "_envelope", lambda _req: (envelope, binding))
    monkeypatch.setattr(
        plugin.native,
        "_proto",
        lambda: SimpleNamespace(
            PreparedDecodeInput=SimpleNamespace(FromString=lambda _raw: manifest_stub)
        ),
    )
    scheduler = SimpleNamespace(model_config=SimpleNamespace(model_is_mrope=False))

    # When decode_input returns an object carrying .input_ids, prepare_request reuses it.
    monkeypatch.setattr(
        plugin.native,
        "decode_input",
        lambda _m, require_mrope=True: SimpleNamespace(input_ids=expected_ids),
    )
    req_list = SimpleNamespace(
        rid="d-compact-list",
        mm_inputs=None,
        need_wait_for_mm_inputs=False,
        input_ids=[1],
        input_text="ignored",
        sampling_params=SimpleNamespace(custom_params={plugin.ENVELOPE: envelope}),
    )
    seen = []
    plugin.prepare_request(lambda _s, r, **kw: seen.append((r, kw)), scheduler, req_list)
    assert len(seen) == 1 and "mm_input_error" not in seen[0][1]
    assert req_list.input_ids == expected_ids

    # When decode_input returns a stub without .input_ids, prepare_request falls back to extract_unpadded_ids.
    monkeypatch.setattr(plugin.native, "decode_input", lambda _m, require_mrope=True: "bound-mm")
    req_arr = SimpleNamespace(
        rid="d-compact-array",
        mm_inputs=None,
        need_wait_for_mm_inputs=False,
        input_ids=array("i", [1]),
        input_text="ignored",
        sampling_params=SimpleNamespace(custom_params={plugin.ENVELOPE: envelope}),
    )
    seen.clear()
    plugin.prepare_request(lambda _s, r, **kw: seen.append((r, kw)), scheduler, req_arr)
    assert len(seen) == 1 and "mm_input_error" not in seen[0][1]
    assert isinstance(req_arr.input_ids, array) and req_arr.input_ids.typecode == "i"
    assert list(req_arr.input_ids) == expected_ids


def test_compact_mrope_rle_roundtrip_threshold_and_validation(monkeypatch):
    """Piecewise-affine M-RoPE runs fold singletons, compare exact dense bytes, and enforce bounds."""
    from array import array

    torch = pytest.importorskip("torch")
    from smg_grpc_servicer.sglang import prepared_input as native

    # Small 40-token prompt: dense varints are 120 B < 4 folded runs (224 B), so gate picks dense,
    # while force=True proves transition singletons fold into 4 runs ([16, 4, 4, 16]) instead of 6.
    text1 = torch.arange(16, dtype=torch.int64).unsqueeze(0).expand(3, 16)
    img_t = torch.full((1, 8), 16, dtype=torch.int64)
    img_h = torch.tensor([[16, 16, 16, 16, 17, 17, 17, 17]], dtype=torch.int64)
    img_w = torch.tensor([[16, 17, 18, 19, 16, 17, 18, 19]], dtype=torch.int64)
    img = torch.cat((img_t, img_h, img_w), dim=0)
    text2 = (torch.arange(16, dtype=torch.int64) + 20).unsqueeze(0).expand(3, 16)
    small_positions = torch.cat((text1, img, text2), dim=1).contiguous()
    assert native._encode_mrope_runs(small_positions, 40) is None
    folded_small = native._encode_mrope_runs(small_positions, 40, force=True)
    assert folded_small is not None
    assert len(folded_small) == 4 * native._MROPE_RUN_BYTES
    assert torch.equal(native._decode_mrope_runs(folded_small, 40), small_positions)

    # Larger prompt (128 text + 2x4 image + 128 text = 264 tokens): 4 folded runs (224 B) << dense.
    long1 = torch.arange(128, dtype=torch.int64).unsqueeze(0).expand(3, 128)
    long_img = torch.cat(
        (
            torch.full((1, 8), 128, dtype=torch.int64),
            torch.tensor([[128, 128, 128, 128, 129, 129, 129, 129]], dtype=torch.int64),
            torch.tensor([[128, 129, 130, 131, 128, 129, 130, 131]], dtype=torch.int64),
        ),
        dim=0,
    )
    long2 = (torch.arange(128, dtype=torch.int64) + 132).unsqueeze(0).expand(3, 128)
    positions = torch.cat((long1, long_img, long2), dim=1).contiguous()

    runs_le = native._encode_mrope_runs(positions, 264)
    assert runs_le is not None
    assert len(runs_le) == 4 * native._MROPE_RUN_BYTES
    restored = native._decode_mrope_runs(runs_le, 264)
    assert restored.dtype == torch.int64
    assert torch.equal(restored, positions)

    # Narrow 5-column grid (64x5 = 320 tokens, 64 runs = 3584 B > dense varint 960 B) picks dense.
    rows_5 = []
    for row in range(64):
        rows_5.append(
            torch.tensor(
                [
                    [10] * 5,
                    [row] * 5,
                    [0, 1, 2, 3, 4],
                ],
                dtype=torch.int64,
            )
        )
    narrow_grid = torch.cat(rows_5, dim=1).contiguous()
    assert native._encode_mrope_runs(narrow_grid, 320) is None

    # End-to-end export_layout emits mrope_runs_le (not mrope_positions) under v2 for long prompt.
    class _ProtoMsg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

        def CopyFrom(self, other):
            for k, v in other.__dict__.items():
                setattr(self, k, v)

        def HasField(self, name):
            return getattr(self, name, None) is not None

    class _Repeated(list):
        def add(self, **kw):
            item = _ProtoMsg(**kw)
            self.append(item)
            return item

    class _TorchManifest(_ProtoMsg):
        DESCRIPTOR = SimpleNamespace(
            fields_by_name={"unpadded_ids_le", "derive_padded_ids", "mrope_runs_le"}
        )

        def __init__(self, **kw):
            kw.setdefault("unpadded_ids", [])
            kw.setdefault("padded_ids", [])
            kw.setdefault("unpadded_ids_le", b"")
            kw.setdefault("derive_padded_ids", False)
            kw.setdefault("mrope_runs_le", b"")
            kw.setdefault("mrope_positions", None)
            kw.setdefault("mrope_delta", _ProtoMsg())
            kw.setdefault("token_types", None)
            kw.setdefault("images", _Repeated())
            super().__init__(**kw)

    monkeypatch.setattr(
        native,
        "_proto",
        lambda: SimpleNamespace(
            PreparedDecodeInput=_TorchManifest, IntegerArray=_ProtoMsg, Offset=_ProtoMsg
        ),
    )
    unpadded_264 = [1] * 128 + [151655] * 8 + [2] * 128
    padded_264 = [1] * 128 + [700] * 8 + [2] * 128
    req_264 = SimpleNamespace(
        rid="p-rle",
        to_finish=None,
        origin_input_ids_unpadded=unpadded_264,
        origin_input_ids=padded_264,
        multimodal_inputs=SimpleNamespace(
            mm_items=[
                SimpleNamespace(
                    modality=SimpleNamespace(name="IMAGE"),
                    identity=b"\x03" * 32,
                    pad_values=[700],
                    offsets=[(128, 135)],
                    format=SimpleNamespace(value=1),
                    hash=88,
                    model_specific_data={},
                )
            ],
            im_token_id=151655,
            im_start_id=None,
            im_end_id=None,
            video_token_id=None,
            mrope_positions=positions,
            mrope_position_delta=torch.tensor([-4], dtype=torch.int64),
            token_type_ids=None,
        ),
    )
    exported = native.export_layout(
        req_264,
        SimpleNamespace(prefill_rid="p-rle", layout_contract=native.LAYOUT_COMPACT),
        require_mrope=True,
    )
    assert exported.mrope_runs_le == runs_le
    assert not exported.HasField("mrope_positions")

    # Malformed 3-D position tensor (3, 1, N) is rejected directly instead of falling back to dense.
    with pytest.raises(ValueError, match="shape must be \\(3, seq_len\\)"):
        native._encode_mrope_runs(positions.unsqueeze(1), 264)
    monkeypatch.undo()

    # Short 1- and 2-token sequences fall back unless forced, and round-trip when forced.
    for seq_len in (1, 2):
        small = small_positions[:, :seq_len].contiguous()
        assert native._encode_mrope_runs(small, seq_len) is None
        forced = native._encode_mrope_runs(small, seq_len, force=True)
        assert forced is not None
        assert torch.equal(native._decode_mrope_runs(forced, seq_len), small)

    # Non-compressible alternating sequence returns None (dense fallback).
    noisy = torch.tensor(
        [
            [0, 5, 1, 9, 2, 8, 3, 7],
            [1, 0, 4, 2, 7, 1, 6, 0],
            [2, 9, 0, 5, 1, 4, 0, 8],
        ],
        dtype=torch.int64,
    )
    assert native._encode_mrope_runs(noisy, 8) is None

    # Invalid run bytes, run counts, non-positive lengths, int64 wraparound lengths, and endpoint overflow fail closed.
    with pytest.raises(ValueError, match="invalid native M-RoPE run bytes"):
        native._decode_mrope_runs(b"\x00" * 55, 4)

    def _pack_runs(*rows):
        arr = array("q", [v for row in rows for v in row])
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()

    with pytest.raises(ValueError, match="exceeds prompt length"):
        native._decode_mrope_runs(_pack_runs([1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0]), 1)
    with pytest.raises(ValueError, match="invalid native position shape"):
        native._decode_mrope_runs(_pack_runs([0, 0, 0, 0, 0, 0, 0]), 4)
    with pytest.raises(ValueError, match="invalid native position shape"):
        native._decode_mrope_runs(_pack_runs([3, 0, 0, 0, 1, 1, 1]), 4)
    wrap = 1 << 62
    with pytest.raises(ValueError, match="invalid native position shape"):
        native._decode_mrope_runs(_pack_runs([wrap, 0, 0, 0, 0, 0, 0], [wrap, 0, 0, 0, 0, 0, 0]), 4)
    with pytest.raises(ValueError, match="position overflow"):
        native._decode_mrope_runs(_pack_runs([4, (1 << 63) - 2, 0, 0, 2, 0, 0]), 4)
