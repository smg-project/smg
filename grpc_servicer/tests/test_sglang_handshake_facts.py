"""The facts the SGLang scheduler plugin reports at the engine handshake of the
Rust servicer path, from the scheduler's resolved arguments: the running window
in the flag's units, the scheduler count and one attention group's TP width, on
either engine release."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

# The wire module rides on pyzmq and msgspec; the plain unit-test job installs
# msgspec but not pyzmq and skips this module, as it does the wire's own tests.
msgspec = pytest.importorskip("msgspec")
pytest.importorskip("zmq")
from smg_grpc_servicer.sglang import zmq_msgpack as wire  # noqa: E402


def _install(monkeypatch, name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent, _, child = name.rpartition(".")
    if parent:
        parent_module = sys.modules.get(parent) or _install(monkeypatch, parent)
        # Undone with the test: the parent is the real package where an engine is installed.
        monkeypatch.setattr(parent_module, child, module, raising=False)
    return module


@pytest.fixture(autouse=True)
def request_structs(monkeypatch):
    """The engine's request structs the ready response reads its field order
    off, as small as the shape allows: tagged, positional, base class first."""

    # Keep preloaded modern engine types out of this legacy-layout fixture.
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.req_types", None)

    class BaseReq(msgspec.Struct, tag=True, kw_only=True, array_like=True):
        rid: str | None = None
        http_worker_ipc: str | None = None

    class TokenizedGenerateReqInput(BaseReq, kw_only=True):
        input_ids: list[int] | None = None
        stream: bool = False

    class TokenizedEmbeddingReqInput(BaseReq, kw_only=True):
        input_ids: list[int] | None = None
        dimensions: int | None = None

    class EncoderDispatchErrorReq(BaseReq, kw_only=True):
        error_msg: str | None = None
        error_code: int | None = None

    class SamplingParams(msgspec.Struct, kw_only=True, array_like=True):
        max_new_tokens: int | None = 128
        custom_params: dict | None = None
        stop_strs: list[str] | None = None

    class MultimodalDataItem(msgspec.Struct, kw_only=True, array_like=True):
        modality: int | None = None
        offsets: list[tuple[int, int]] | None = None

    class MultimodalProcessorOutput(msgspec.Struct, kw_only=True, array_like=True):
        mm_items: list[MultimodalDataItem] | None = None
        im_token_id: int | None = None

    _install(
        monkeypatch,
        "sglang.srt.managers.io_struct",
        TokenizedGenerateReqInput=TokenizedGenerateReqInput,
        TokenizedEmbeddingReqInput=TokenizedEmbeddingReqInput,
        EncoderDispatchErrorReq=EncoderDispatchErrorReq,
    )
    _install(
        monkeypatch,
        "sglang.srt.managers.schedule_batch",
        MultimodalProcessorOutput=MultimodalProcessorOutput,
        MultimodalDataItem=MultimodalDataItem,
        Modality=object,
    )
    _install(monkeypatch, "sglang.srt.sampling.sampling_params", SamplingParams=SamplingParams)
    _install(
        monkeypatch,
        "sglang.srt.managers.schedule_batch",
        MultimodalProcessorOutput=MultimodalProcessorOutput,
        MultimodalDataItem=MultimodalDataItem,
        Modality=object,
    )


def _scheduler(**server_args):
    args = SimpleNamespace(
        tp_size=16, pp_size=1, dp_size=1, enable_dp_attention=False, served_model_name="served"
    )
    for key, value in server_args.items():
        setattr(args, key, value)
    return SimpleNamespace(
        server_args=args,
        page_size=16,
        max_total_num_tokens=4096,
        chunked_prefill_size=2048,
        max_running_requests=2048,
        ps=SimpleNamespace(dp_rank=0),
        model_config=SimpleNamespace(context_len=8192, dtype="bfloat16", model_path="org/model"),
    )


def _facts(ready):
    return (
        ready.data_parallel_size,
        ready.tensor_parallel_size,
        ready.max_num_seqs,
        ready.world_size,
    )


def test_the_handshake_reports_the_window_in_the_flags_units_on_either_release():
    """Eight attention-DP workers computing 2048 each: the window goes out as
    16384 (the flag's units, what an explicit flag and GetServerInfo report),
    eight schedulers dial, and each attention group runs a TP width of 2 out
    of the group of 16, whether the engine keeps the flag as given (the pinned
    release) or resolves it into attn_dp_size (the newer releases)."""
    pinned = wire.ready_response_for_scheduler(_scheduler(dp_size=8, enable_dp_attention=True))
    assert _facts(pinned) == (8, 2, 16384, 16)
    rewritten = wire.ready_response_for_scheduler(
        _scheduler(attn_dp_size=8, dp_size=1, enable_dp_attention=False)
    )
    assert _facts(rewritten) == (8, 2, 16384, 16)
    # Attention context parallelism (the newer releases) splits one attention
    # group's TP width further and leaves the window and the scheduler count alone.
    context = wire.ready_response_for_scheduler(
        _scheduler(attn_dp_size=4, attn_cp_size=2, dp_size=1, enable_dp_attention=False)
    )
    assert _facts(context) == (4, 2, 8192, 16)


def test_plain_data_parallelism_and_a_single_scheduler_report_their_own_figures():
    """Replicas each run the whole flag and the whole TP group; a single
    scheduler's bound is the flag."""
    replicas = wire.ready_response_for_scheduler(_scheduler(dp_size=8))
    assert _facts(replicas) == (8, 16, 2048, 16)
    single = wire.ready_response_for_scheduler(_scheduler())
    assert _facts(single) == (1, 16, 2048, 16)
    assert (single.max_model_len, single.block_size, single.num_gpu_blocks) == (8192, 16, 256)
    assert single.instance_id == "served" and single.data_parallel_rank == 0


def test_the_handshake_declares_the_request_structs_field_order():
    """What SMG compares the prefixes it encodes with: each struct's fields in
    declaration order, base classes first, the tag not counted, under the
    class name; a plain map in the ready response."""
    layouts = {
        "TokenizedGenerateReqInput": ["rid", "http_worker_ipc", "input_ids", "stream"],
        "TokenizedEmbeddingReqInput": ["rid", "http_worker_ipc", "input_ids", "dimensions"],
        "EncoderDispatchErrorReq": ["rid", "http_worker_ipc", "error_msg", "error_code"],
        "SamplingParams": ["max_new_tokens", "custom_params", "stop_strs"],
        "MultimodalProcessorOutput": ["mm_items", "im_token_id"],
        "MultimodalDataItem": ["modality", "offsets"],
    }
    assert wire.request_layouts() == layouts
    ready = wire.ready_response_for_scheduler(_scheduler())
    assert ready.positional_layouts == layouts
    decoded = msgspec.msgpack.decode(wire.encode(ready))
    assert decoded["positional_layouts"] == layouts


def test_each_scheduler_reports_its_own_rank_on_either_release():
    """The pinned release's dp_rank is the attention-DP rank. The newer
    releases keep the attention group's rank in attn_dp_rank: it is the
    scheduler's rank for one replica, whichever index dp_rank carries (the engine runs one of
    dp_size and attn_dp_size at 1), so two schedulers of one engine never share an identity or a
    data_parallel_rank."""
    pinned = _scheduler(dp_size=8, enable_dp_attention=True)
    pinned.ps = SimpleNamespace(dp_rank=3)
    assert wire.scheduler_dp_rank(pinned) == 3
    first = _scheduler(attn_dp_size=8, dp_size=1, enable_dp_attention=False)
    first.ps = SimpleNamespace(dp_rank=0, attn_dp_rank=0)
    second = _scheduler(attn_dp_size=8, dp_size=1, enable_dp_attention=False)
    second.ps = SimpleNamespace(dp_rank=0, attn_dp_rank=1)
    assert (wire.scheduler_dp_rank(first), wire.scheduler_dp_rank(second)) == (0, 1)
    assert wire.ready_response_for_scheduler(second).data_parallel_rank == 1
    # A release that numbers dp_rank as the flat index too: attn_dp_rank is the rank.
    flat = _scheduler(attn_dp_size=8, dp_size=1, enable_dp_attention=False)
    flat.ps = SimpleNamespace(dp_rank=5, attn_dp_rank=5)
    assert wire.scheduler_dp_rank(flat) == 5
    # Plain data parallelism on those releases resolves to attn_dp_size=1 and
    # keeps dp_rank, the replica index (attn_dp_rank is 0 in every replica).
    plain = _scheduler(dp_size=8, attn_dp_size=1, enable_dp_attention=False)
    plain.ps = SimpleNamespace(dp_rank=5, attn_dp_rank=0)
    assert wire.scheduler_dp_rank(plain) == 5
    assert wire.ready_response_for_scheduler(plain).data_parallel_rank == 5
    # A state that carries attn_dp_rank on a release that did not resolve
    # attn_dp_size keeps dp_rank as the rank.
    unresolved = _scheduler(dp_size=8, enable_dp_attention=True)
    unresolved.ps = SimpleNamespace(dp_rank=5, attn_dp_rank=5)
    assert wire.scheduler_dp_rank(unresolved) == 5


@pytest.mark.parametrize(
    "hf_config, declared",
    [
        (
            SimpleNamespace(
                model_type="deepseek_v41", vision_patch_size=14, vision_downsample_ratio=3
            ),
            (14, 3),
        ),
        (SimpleNamespace(model_type="deepseek_v41", vision_patch_size=14), (None, None)),
        (
            SimpleNamespace(
                model_type="deepseek_v41", vision_patch_size=14, vision_downsample_ratio=0
            ),
            (None, None),
        ),
        (
            SimpleNamespace(
                model_type="deepseek_v41", vision_patch_size=True, vision_downsample_ratio=3
            ),
            (None, None),
        ),
        (
            SimpleNamespace(
                model_type="deepseek_v41", vision_patch_size=14, vision_downsample_ratio=3.0
            ),
            (None, None),
        ),
        (
            SimpleNamespace(model_type="qwen3_vl", vision_patch_size=14, vision_downsample_ratio=3),
            (None, None),
        ),
        (None, (None, None)),
    ],
    ids=[
        "v41",
        "v41-missing-one",
        "v41-zero",
        "v41-bool",
        "v41-float",
        "another-model",
        "no-hf-config",
    ],
)
def test_the_handshake_declares_a_v41_models_patch_geometry(hf_config, declared):
    """SMG checks a DeepSeek-V4.1 image batch's patch rows and spans against the
    served model's patch size and downsample ratio. The scheduler declares them
    from the model config it loads, so model overrides are in them. Another
    model, or a config that does not hold both as counts above zero, declares
    neither: a value of another type would not decode on SMG's side."""
    scheduler = _scheduler()
    scheduler.model_config.hf_config = hf_config
    ready = wire.ready_response_for_scheduler(scheduler)
    assert (ready.vision_patch_size, ready.vision_downsample_ratio) == declared
    decoded = msgspec.msgpack.decode(wire.encode(ready))
    assert (decoded["vision_patch_size"], decoded["vision_downsample_ratio"]) == declared


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_handshake_publishes_resolved_encoder_dtype(dtype):
    """A direct gateway receives the same effective dtype as the gRPC servicer."""
    scheduler = _scheduler()
    scheduler.model_config.dtype = "torch." + dtype
    ready = wire.ready_response_for_scheduler(scheduler)
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(ready))
    assert decoded["multimodal_encoder_dtype"] == dtype


def test_handshake_sglang_managed_defaults_none_and_survives_epd_advertise(monkeypatch):
    """Non-EPD leaves sglang_managed None; EPD advertise() preserves the struct for callers."""
    from smg_grpc_servicer.sglang import epd_plugin

    scheduler = _scheduler(dp_size=4)
    ready = wire.ready_response_for_scheduler(scheduler)
    assert ready.sglang_managed is None
    assert msgspec.msgpack.decode(wire.encode(ready))["sglang_managed"] is None

    monkeypatch.setattr(epd_plugin.native, "verify_contract", lambda _sched: None)
    monkeypatch.setenv(epd_plugin.ROLE_ENV, "prefill")
    advertised = epd_plugin.advertise(ready, scheduler)
    assert isinstance(advertised, wire.WireEngineCoreReadyResponse)
    assert advertised.data_parallel_size == 4
    assert advertised.sglang_managed == {
        "version": 1,
        "role": "prefill",
        "layout": epd_plugin.native.LAYOUT,
    }
    decoded = msgspec.msgpack.decode(wire.encode(advertised))
    assert decoded["sglang_managed"] == advertised.sglang_managed
    assert decoded["data_parallel_size"] == 4
