"""The facts the SGLang scheduler plugin reports at the engine handshake of the
Rust servicer path, from the scheduler's resolved arguments: the running window
in the flag's units, the scheduler count and one attention group's TP width, on
either engine release."""

from __future__ import annotations

import json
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
    # SGLang v0.5.23 with legacy `--dp-size N --enable-dp-attention`: raw
    # ServerArgs keeps `attn_dp_size=1`, while ParallelContext publishes the
    # resolved `attn_dp_size=8` and `attn_dp_rank=0..7` with `dp_rank=0`.
    legacy_v0523 = _scheduler(dp_size=8, attn_dp_size=1, enable_dp_attention=True)
    legacy_v0523.ps = SimpleNamespace(dp_rank=0, attn_dp_size=8, attn_dp_rank=6)
    assert wire.scheduler_dp_rank(legacy_v0523) == 6


def test_scheduler_dp_rank_uses_resolved_width_when_state_omits_attn_dp_size(monkeypatch):
    """Two schedulers whose ParallelContext omits attn_dp_size and whose raw
    width 1 resolves to 2 dial with distinct ranks (and engine identities)."""
    monkeypatch.setattr(wire, "resolved_server_args", lambda args: getattr(args, "resolved", args))
    ranks = []
    for attn_rank in (0, 1):
        sched = _scheduler(dp_size=1, attn_dp_size=1, enable_dp_attention=False)
        sched.server_args.resolved = SimpleNamespace(
            dp_size=1, attn_dp_size=2, enable_dp_attention=False
        )
        sched.ps = SimpleNamespace(dp_rank=0, attn_dp_rank=attn_rank)
        ranks.append(wire.scheduler_dp_rank(sched))
    assert ranks == [0, 1]
    assert wire.engine_identity(ranks[0]) != wire.engine_identity(ranks[1])


def test_scheduler_kv_events_config_resolves_rank_ports_and_node_ip(monkeypatch):
    """Both v0.5.21 (before init_kv_events_publisher) and v0.5.23 (bound
    `_local_pub_endpoint`) resolve wildcard TCP endpoints to the node's
    reachable IP and rank-offset port for multi-node TCP discovery."""
    monkeypatch.setenv("SGLANG_HOST_IP", "10.116.218.82")

    # v0.5.21 path: no `kv_events_publisher` attribute yet at handshake time.
    sched_v21 = _scheduler(
        dp_size=16,
        enable_dp_attention=True,
        kv_events_config=(
            '{"publisher":"zmq","endpoint":"tcp://*:5557",'
            '"replay_endpoint":"tcp://*:5657","topic":"kv."}'
        ),
    )
    sched_v21.ps = SimpleNamespace(dp_rank=9, attn_dp_size=16, attn_dp_rank=9)
    cfg_v21 = wire.scheduler_kv_events_config(sched_v21, "tcp://10.116.218.18:20029")
    assert cfg_v21 == {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": "tcp://10.116.218.82:5566",
        "replay_endpoint": "tcp://10.116.218.82:5666",
        "buffer_steps": 10_000,
        "hwm": 100_000,
        "max_queue_size": 100_000,
        "topic": "kv.",
    }

    # v0.5.23 path: publisher already bound with `_local_pub_endpoint`.
    sched_v23 = _scheduler(
        dp_size=1,
        attn_dp_size=16,
        enable_dp_attention=False,
        kv_events_config='{"publisher":"zmq","endpoint":"tcp://*:5557"}',
    )
    sched_v23.ps = SimpleNamespace(dp_rank=0, attn_dp_size=16, attn_dp_rank=10)
    sched_v23.kv_events_publisher = SimpleNamespace(
        enable_kv_cache_events=True,
        kv_event_publisher=SimpleNamespace(
            _local_pub_endpoint="tcp://0.0.0.0:5567",
            _local_replay_endpoint=None,
        ),
    )
    cfg_v23 = wire.scheduler_kv_events_config(sched_v23, "tcp://10.116.218.18:20029")
    assert cfg_v23 is not None
    assert cfg_v23["endpoint"] == "tcp://10.116.218.82:5567"
    assert cfg_v23["replay_endpoint"] is None

    # Six-digit zero-padded KV endpoint normalizes cleanly and applies rank offset.
    padded_kv = _scheduler(
        dp_size=2,
        enable_dp_attention=True,
        kv_events_config='{"publisher":"zmq","endpoint":"tcp://*:005557"}',
    )
    padded_kv.ps = SimpleNamespace(dp_rank=1, attn_dp_size=2, attn_dp_rank=1)
    cfg_padded = wire.scheduler_kv_events_config(padded_kv, "tcp://10.116.218.18:20029")
    assert cfg_padded is not None
    assert cfg_padded["endpoint"] == "tcp://10.116.218.82:5558"

    # Connect-style concrete PUB endpoint without bind=True is omitted.
    connect_only = _scheduler(
        dp_size=16,
        enable_dp_attention=True,
        kv_events_config='{"publisher":"zmq","endpoint":"tcp://10.0.0.9:5557"}',
    )
    connect_only.ps = SimpleNamespace(dp_rank=0, attn_dp_size=16, attn_dp_rank=0)
    assert wire.scheduler_kv_events_config(connect_only, "tcp://10.116.218.18:20029") is None

    # Explicit bind=False or Pydantic falsy coercion ("false", 0, "f") is omitted on v0.5.23+,
    # while v0.5.21 ignores `bind` so wildcard publishers still report their endpoint.
    monkeypatch.setattr(wire, "kv_events_supports_bind", lambda: True)
    for raw_bind in (False, "false", 0, 0.0, "f"):
        bind_false = _scheduler(
            dp_size=16,
            enable_dp_attention=True,
            kv_events_config=json.dumps(
                {"publisher": "zmq", "endpoint": "tcp://*:5557", "bind": raw_bind}
            ),
        )
        bind_false.ps = SimpleNamespace(dp_rank=0, attn_dp_size=16, attn_dp_rank=0)
        assert wire.scheduler_kv_events_config(bind_false, "tcp://10.116.218.18:20029") is None
    monkeypatch.setattr(wire, "kv_events_supports_bind", lambda: False)
    legacy_bind_false = _scheduler(
        dp_size=16,
        enable_dp_attention=True,
        kv_events_config='{"publisher":"zmq","endpoint":"tcp://*:5557","bind":false}',
    )
    legacy_bind_false.ps = SimpleNamespace(dp_rank=0, attn_dp_size=16, attn_dp_rank=0)
    assert (
        wire.scheduler_kv_events_config(legacy_bind_false, "tcp://10.116.218.18:20029") is not None
    )

    # Concrete endpoint with bind=True is omitted on v0.5.21 (lacks bind field),
    # and reported when the installed release supports bind (v0.5.23+).
    concrete_bind_true = _scheduler(
        dp_size=16,
        enable_dp_attention=True,
        kv_events_config='{"publisher":"zmq","endpoint":"tcp://10.0.0.9:5557","bind":true}',
    )
    concrete_bind_true.ps = SimpleNamespace(dp_rank=0, attn_dp_size=16, attn_dp_rank=2)
    monkeypatch.setattr(wire, "kv_events_supports_bind", lambda: False)
    assert wire.scheduler_kv_events_config(concrete_bind_true, "tcp://10.116.218.18:20029") is None
    monkeypatch.setattr(wire, "kv_events_supports_bind", lambda: True)
    cfg_bind_true = wire.scheduler_kv_events_config(concrete_bind_true, "tcp://10.116.218.18:20029")
    assert cfg_bind_true is not None
    assert cfg_bind_true["endpoint"] == "tcp://10.0.0.9:5559"

    # Non-positive SGLang queue settings (e.g. max_queue_size=-1 for unbounded)
    # normalize to 0 so Rust's u32 handshake schema accepts them; numeric float strings
    # and invalid queue values do not abort scheduler registration.
    unbounded_queue = _scheduler(
        dp_size=1,
        kv_events_config=(
            '{"publisher":"zmq","endpoint":"tcp://*:5557","max_queue_size":-1,"hwm":-5,"buffer_steps":-1}'
        ),
    )
    unbounded_queue.ps = SimpleNamespace(dp_rank=0, attn_dp_size=1, attn_dp_rank=0)
    cfg_unbounded = wire.scheduler_kv_events_config(unbounded_queue, "tcp://10.116.218.18:20029")
    assert cfg_unbounded is not None
    assert (
        cfg_unbounded["max_queue_size"],
        cfg_unbounded["hwm"],
        cfg_unbounded["buffer_steps"],
    ) == (0, 0, 0)

    string_queue = _scheduler(
        dp_size=1,
        kv_events_config=(
            '{"publisher":"zmq","endpoint":"tcp://*:5557","max_queue_size":"100.0","hwm":"invalid"}'
        ),
    )
    string_queue.ps = SimpleNamespace(dp_rank=0, attn_dp_size=1, attn_dp_rank=0)
    cfg_string_queue = wire.scheduler_kv_events_config(string_queue, "tcp://10.116.218.18:20029")
    assert cfg_string_queue is not None
    assert cfg_string_queue["max_queue_size"] == 100
    assert cfg_string_queue["hwm"] == 100_000

    # Dual-stack leader: IPv4 wildcard publisher requests an AF_INET route so an
    # IPv6 route to the same leader hostname does not disable the IPv4 relay.
    monkeypatch.delenv("SGLANG_HOST_IP", raising=False)
    seen_families: list[int] = []

    def fake_getaddrinfo(host, port, family=0, type=0):
        seen_families.append(family)
        if family in (0, wire.socket.AF_INET):
            return [(wire.socket.AF_INET, wire.socket.SOCK_DGRAM, 0, "", ("10.116.218.18", port))]
        return [(wire.socket.AF_INET6, wire.socket.SOCK_DGRAM, 0, "", ("fd00::1", port, 0, 0))]

    class FakeProbe:
        def __init__(self, fam, *_args):
            self._fam = fam

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def connect(self, _addr):
            pass

        def getsockname(self):
            return (
                ("10.116.218.82", 0) if self._fam == wire.socket.AF_INET else ("fd00::2", 0, 0, 0)
            )

    monkeypatch.setattr(wire.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(wire.socket, "socket", FakeProbe)
    dual_stack_sched = _scheduler(
        dp_size=2,
        enable_dp_attention=True,
        kv_events_config='{"publisher":"zmq","endpoint":"tcp://*:5557"}',
    )
    dual_stack_sched.ps = SimpleNamespace(dp_rank=0, attn_dp_size=2, attn_dp_rank=1)
    cfg_dual = wire.scheduler_kv_events_config(dual_stack_sched, "tcp://leader.internal:20029")
    assert cfg_dual is not None
    assert cfg_dual["endpoint"] == "tcp://10.116.218.82:5558"
    assert seen_families[-1] == wire.socket.AF_INET

    # Loopback SGLANG_HOST_IP is ignored for cross-host TCP peer discovery in favor of peer route.
    monkeypatch.setenv("SGLANG_HOST_IP", "127.0.0.1")
    assert (
        wire._resolve_node_host_for_peer("tcp://10.116.218.18:20029", family=wire.socket.AF_INET)
        == "10.116.218.82"
    )
    monkeypatch.delenv("SGLANG_HOST_IP", raising=False)

    # _enable_ipv6_if_needed enables ZMQ_IPV6 for all tcp:// URLs (including DNS
    # hostnames that may resolve to IPv6-only AAAA records), not ipc://.
    opts: list[tuple[int, int]] = []

    class FakeSock:
        def setsockopt(self, opt, val):
            opts.append((opt, val))

    wire._enable_ipv6_if_needed(FakeSock(), "tcp://leader.internal:20029")
    wire._enable_ipv6_if_needed(FakeSock(), "tcp://[fd00::1]:20029")
    wire._enable_ipv6_if_needed(FakeSock(), "ipc:///tmp/sglang.sock")
    assert opts == [(wire.zmq.IPV6, 1), (wire.zmq.IPV6, 1)]

    # Address-family mismatch leaves wildcard unrewritten so Rust refuses it cleanly.
    assert wire._resolve_bound_kv_endpoint("tcp://*:5557", "fd00::2") == "tcp://*:5557"
    assert wire._resolve_bound_kv_endpoint("tcp://0.0.0.0:5557", "fd00::2") == "tcp://0.0.0.0:5557"
    assert wire._resolve_bound_kv_endpoint("tcp://[::]:5557", "10.0.0.2") == "tcp://[::]:5557"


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
    expected_managed = {
        "version": 1,
        "role": "prefill",
        "layout": epd_plugin.native.LAYOUT,
        "envelope": "b64",
    }
    if epd_plugin.native.supports_compact_layout():
        expected_managed["layouts"] = [
            epd_plugin.native.LAYOUT,
            epd_plugin.native.LAYOUT_COMPACT,
        ]
    assert advertised.sglang_managed == expected_managed
    decoded = msgspec.msgpack.decode(wire.encode(advertised))
    assert decoded["sglang_managed"] == advertised.sglang_managed
    assert decoded["data_parallel_size"] == 4


def test_scheduler_kv_events_config_reads_resolved_view_when_raw_is_none(monkeypatch):
    """Sealed ServerArgs keep raw kv_events_config None; handshake reads the resolved view."""
    monkeypatch.setenv("SGLANG_HOST_IP", "10.116.218.82")
    declared = '{"publisher":"zmq","endpoint":"tcp://*:24557"}'
    sched = _scheduler(dp_size=1, kv_events_config=None)
    sched.server_args.resolved = SimpleNamespace(dp_size=1, kv_events_config=declared)
    monkeypatch.setattr(wire, "resolved_server_args", lambda args: getattr(args, "resolved", args))
    cfg = wire.scheduler_kv_events_config(sched, "tcp://10.116.218.18:20029")
    assert cfg is not None
    assert cfg["publisher"] == "zmq"
    assert cfg["endpoint"] == "tcp://10.116.218.82:24557"
