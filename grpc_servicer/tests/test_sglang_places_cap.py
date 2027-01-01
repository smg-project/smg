"""Tests for SGLang decode fast-path places cap in ``start_defaults``."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.sglang import rust, start_defaults


class _SealedArgs:
    """Stand-in for SGLang's sealed ``ServerArgs``."""

    def __init__(self, *, resolved: dict, **raw):
        self._resolved_overrides = [("sglang.resolve_once", dict(resolved))]
        self._resolution_finished = False
        for key, value in raw.items():
            object.__setattr__(self, key, value)

    def resolve_once(self) -> None:
        self._resolution_finished = True

    def check_server_args(self) -> None:
        pass

    def __setattr__(self, name: str, value) -> None:
        if not name.startswith("_") and getattr(self, "_resolution_finished", False):
            raise AttributeError(f"server_args.{name} assigned after resolution")
        object.__setattr__(self, name, value)


def _view(args):
    vals = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    for _, declared in getattr(args, "_resolved_overrides", ()):
        vals.update(declared)
    if hasattr(args, "_model_config"):
        vals["_model_config"] = args._model_config
    return SimpleNamespace(**vals)


def _mod(name: str, **attrs) -> ModuleType:
    m = ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _graph(backend: str = "full", max_bs: int | None = 256):
    return SimpleNamespace(decode=SimpleNamespace(backend=backend, max_bs=max_bs))


def _setup(monkeypatch, *, resolved_overrides=None, **raw_overrides):
    def declare(args, source, **fields):
        args._resolved_overrides.append((source, dict(fields)))

    for name, attrs in (
        ("sglang", {}),
        ("sglang.srt", {}),
        ("sglang.srt.arg_groups", {}),
        ("sglang.srt.arg_groups.model_override_base", {"resolved_view": _view}),
        ("sglang.srt.arg_groups.overrides", {"declare_resolution": declare}),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))

    cfg = SimpleNamespace(
        dtype="torch.bfloat16",
        context_len=4096,
        vocab_size=1024,
        is_generation=True,
        is_multimodal=False,
        hf_eos_token_id={2},
        hf_config=SimpleNamespace(
            model_type="qwen4",
            architectures=["Qwen4ExpForConditionalGeneration"],
            pad_token_id=0,
            bos_token_id=1,
            id2label=None,
            num_labels=0,
        ),
        get_default_sampling_params=lambda: {},
    )
    monkeypatch.delenv("SGLANG_DECODE_STATE_FREE_RADIX", raising=False)
    monkeypatch.setattr(rust, "_model_config", lambda _a: cfg)
    monkeypatch.setattr(rust, "resolve_auto_parsers", lambda _a: None)

    raw = {
        "model_path": "org/model",
        "tokenizer_path": None,
        "served_model_name": "model",
        "weight_version": None,
        "preferred_sampling_params": None,
        "max_running_requests": None,
        "dp_size": 1,
        "attn_dp_size": 1,
        "enable_dp_attention": False,
        "pp_size": 1,
        "host": "127.0.0.1",
        "port": 30011,
        "revision": None,
        "device": "cuda",
        "disaggregation_mode": "null",
        "disaggregation_decode_enable_radix_cache": False,
        "encoder_only": False,
        "is_embedding": False,
        "disable_radix_cache": False,
        "disable_overlap_schedule": False,
        "prefill_decode_interval": None,
        "mamba_radix_cache_strategy": "auto",
        "kv_events_config": None,
        "enable_metrics": False,
        **raw_overrides,
    }
    resolved = {
        "prefill_decode_interval": (
            0 if raw["prefill_decode_interval"] is None else raw["prefill_decode_interval"]
        ),
        "uses_mamba_radix_cache": True,
        "mamba_radix_cache_strategy": (
            "extra_buffer"
            if raw["mamba_radix_cache_strategy"] == "auto"
            else raw["mamba_radix_cache_strategy"]
        ),
        "max_running_requests": raw["max_running_requests"],
        "cuda_graph_config": _graph("full", 256),
        "decode_state_free_radix_default": False,
        "dp_size": raw["dp_size"],
        "attn_dp_size": raw["attn_dp_size"],
        "enable_dp_attention": raw["enable_dp_attention"],
        "pp_size": raw["pp_size"],
        "device": raw["device"],
        "disable_radix_cache": (
            True
            if raw["disaggregation_mode"] == "decode"
            and not raw["disaggregation_decode_enable_radix_cache"]
            else raw["disable_radix_cache"]
        ),
        "disable_overlap_schedule": raw["disable_overlap_schedule"],
        "disaggregation_mode": raw["disaggregation_mode"],
        "disaggregation_decode_enable_radix_cache": raw["disaggregation_decode_enable_radix_cache"],
        "encoder_only": raw["encoder_only"],
        "is_embedding": raw["is_embedding"],
        **(resolved_overrides or {}),
    }
    args = _SealedArgs(resolved=resolved, **raw)
    args._model_config = SimpleNamespace(is_hybrid_swa=False)
    return args


@pytest.mark.parametrize(
    ("raw", "res", "want_cap", "want_interval", "want_strategy"),
    [
        # Aggregated launch (1 GPU or --tp 2): caps at decode.max_bs=256.
        ({}, {}, 256, 2, "extra_buffer_lazy"),
        # Default PD decode resolves disable_radix_cache=True and still caps at 256.
        ({"disaggregation_mode": "decode"}, {}, 256, 0, "extra_buffer"),
        # Default PD decode with attention DP scales by attn_dp_width.
        ({"disaggregation_mode": "decode", "attn_dp_size": 4}, {}, 1024, 0, "extra_buffer"),
        # Disaggregated decode with decode radix cache on: caps at decode.max_bs=256.
        (
            {"disaggregation_mode": "decode", "disaggregation_decode_enable_radix_cache": True},
            {},
            256,
            0,
            "extra_buffer",
        ),
        # Operator stated --cuda-graph-max-bs-decode 384: follows resolved 384.
        ({}, {"cuda_graph_config": _graph("full", 384)}, 384, 2, "extra_buffer_lazy"),
        # Attention DP (SGLang 1.0+ attn_dp_size=4): global cap = 256 * 4.
        ({"attn_dp_size": 4}, {}, 1024, 2, "extra_buffer_lazy"),
        # Attention DP (SGLang 0.5.21 dp_size=4 + enable_dp_attention): global cap = 256 * 4.
        (
            {"dp_size": 4, "attn_dp_size": None, "enable_dp_attention": True},
            {},
            1024,
            2,
            "extra_buffer_lazy",
        ),
        # Plain DP replicas (dp_size=4, attention_dp_width=1): per-replica cap = 256.
        ({"dp_size": 4}, {}, 256, 2, "extra_buffer_lazy"),
    ],
)
def test_decode_fast_path_caps_unstated_max_running_requests(
    monkeypatch, caplog, raw, res, want_cap, want_interval, want_strategy
):
    args = _setup(monkeypatch, resolved_overrides=res, **raw)
    launcher = rust.SglangLauncher()
    with caplog.at_level("INFO"):
        facts = launcher.facts(args)
        launcher.facts(args)  # decide-once: second call logs nothing new

    view = _view(args)
    assert view.max_running_requests == want_cap
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (
        want_interval,
        want_strategy,
    )
    # Raw arg and server_args_json stay None so a 1-GPU server whose KV/Mamba bound
    # is lower than decode.max_bs still advertises the scheduler's computed window.
    assert getattr(args, "max_running_requests") is None
    advertised = json.loads(facts["server_args_json"])
    assert advertised["max_running_requests"] is None

    cap_logs = [
        r.message
        for r in caplog.records
        if f"Start default: --max-running-requests {want_cap}" in r.message
    ]
    assert len(cap_logs) == 1
    assert "ceiling" in cap_logs[0] and "clamp lower" in cap_logs[0]
    assert "SMG_SGLANG_SERVICER_DEFAULTS=off" in cap_logs[0]


@pytest.mark.parametrize(
    ("raw", "res", "env", "want"),
    [
        ({"max_running_requests": 512}, {}, {}, 512),
        ({"disaggregation_mode": "prefill"}, {}, {}, None),
        ({}, {"cuda_graph_config": _graph("disabled", 256)}, {}, None),
        ({}, {"cuda_graph_config": None}, {}, None),
        ({}, {"cuda_graph_config": _graph("full", None)}, {}, None),
        ({}, {"cuda_graph_config": _graph("full", 0)}, {}, None),
        ({"encoder_only": True}, {}, {}, None),
        ({"is_embedding": True}, {}, {}, None),
        ({"pp_size": 2}, {}, {}, None),
        ({"disable_radix_cache": True}, {}, {}, None),
        ({"disaggregation_mode": "decode", "max_running_requests": 512}, {}, {}, 512),
        (
            {"disaggregation_mode": "decode"},
            {"cuda_graph_config": _graph("disabled", 256)},
            {},
            None,
        ),
        (
            {"disaggregation_mode": "decode", "disaggregation_decode_enable_radix_cache": True},
            {"decode_state_free_radix_default": True},
            {},
            None,
        ),
        (
            {"disaggregation_mode": "decode", "disaggregation_decode_enable_radix_cache": True},
            {},
            {"SGLANG_DECODE_STATE_FREE_RADIX": "1"},
            None,
        ),
        (
            {"disaggregation_mode": "decode", "disaggregation_decode_enable_radix_cache": True},
            {},
            {"SGLANG_DECODE_STATE_FREE_RADIX": "y"},
            None,
        ),
        ({"device": "cpu"}, {}, {}, None),
        ({"device": "mps"}, {}, {}, None),
        ({}, {"max_running_requests": 48}, {}, 48),
    ],
)
def test_stated_or_ineligible_launches_leave_max_running_requests_alone(
    monkeypatch, caplog, raw, res, env, want
):
    args = _setup(monkeypatch, resolved_overrides=res, **raw)
    monkeypatch.delenv("SGLANG_DECODE_STATE_FREE_RADIX", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with caplog.at_level("INFO"):
        rust.SglangLauncher().facts(args)
    assert _view(args).max_running_requests == want
    assert not any("--max-running-requests" in r.message for r in caplog.records)


@pytest.mark.parametrize("off", ["0", "false", "n", "off"])
def test_state_free_radix_false_override_allows_places_cap(monkeypatch, off):
    args = _setup(
        monkeypatch,
        disaggregation_mode="decode",
        disaggregation_decode_enable_radix_cache=True,
        resolved_overrides={"decode_state_free_radix_default": True},
    )
    monkeypatch.setenv("SGLANG_DECODE_STATE_FREE_RADIX", off)
    rust.SglangLauncher().facts(args)
    assert _view(args).max_running_requests == 256


@pytest.mark.parametrize("default_state_free", [True, False])
def test_invalid_state_free_radix_env_raises_config_error(monkeypatch, default_state_free):
    args = _setup(
        monkeypatch,
        disaggregation_mode="decode",
        disaggregation_decode_enable_radix_cache=True,
        resolved_overrides={"decode_state_free_radix_default": default_state_free},
    )
    monkeypatch.setenv("SGLANG_DECODE_STATE_FREE_RADIX", "maybe")
    with pytest.raises(ServicerConfigError, match="SGLANG_DECODE_STATE_FREE_RADIX"):
        rust.SglangLauncher().facts(args)
    assert _view(args).max_running_requests is None
    assert not getattr(args, "_smg_start_defaults_decided", False)


def test_python_serve_grpc_invalid_state_free_radix_exits_2(monkeypatch, caplog):
    args = _setup(
        monkeypatch,
        disaggregation_mode="decode",
        disaggregation_decode_enable_radix_cache=True,
    )
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")
    monkeypatch.setenv("SGLANG_DECODE_STATE_FREE_RADIX", "maybe")
    published = []

    for name, attrs in (
        ("grpc", {"aio": SimpleNamespace()}),
        ("grpc_health", {}),
        ("grpc_health.v1", {"health_pb2_grpc": SimpleNamespace()}),
        ("grpc_reflection", {}),
        ("grpc_reflection.v1alpha", {"reflection": SimpleNamespace()}),
        ("sglang.srt.configs", {}),
        ("sglang.srt.configs.model_config", {"ModelConfig": object}),
        ("sglang.srt.disaggregation", {}),
        (
            "sglang.srt.disaggregation.utils",
            {"FAKE_BOOTSTRAP_HOST": "2.2.2.2", "DisaggregationMode": object},
        ),
        ("sglang.srt.managers", {}),
        ("sglang.srt.managers.disagg_service", {"start_disagg_service": lambda _a=None: None}),
        ("sglang.srt.runtime_context", {"publish": lambda *_a, **_k: published.append(True)}),
        ("sglang.srt.server_args", {"PortArgs": object, "ServerArgs": object}),
        ("sglang.srt.utils", {"kill_process_tree": lambda _p: None}),
        (
            "smg_grpc_proto",
            {
                "sglang_scheduler_pb2": SimpleNamespace(),
                "sglang_scheduler_pb2_grpc": SimpleNamespace(),
            },
        ),
        ("smg_grpc_servicer.sglang.health_servicer", {"SGLangHealthServicer": object}),
        (
            "smg_grpc_servicer.sglang.request_manager",
            {"GrpcRequestManager": object, "init_request_tracing": lambda: False},
        ),
        (
            "smg_grpc_servicer.sglang.scheduler_launcher",
            {
                "SchedulerStartError": RuntimeError,
                "launch_scheduler_process_only": lambda **_k: None,
                "terminate_scheduler_processes": lambda _p: None,
            },
        ),
        ("smg_grpc_servicer.sglang.servicer", {"SGLangSchedulerServicer": object}),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))

    path = Path(__file__).parents[1] / "smg_grpc_servicer" / "sglang" / "server.py"
    spec = importlib.util.spec_from_file_location("test_sglang_places_cap_server", path)
    assert spec is not None and spec.loader is not None
    server_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_mod)
    monkeypatch.setattr(server_mod, "default_kv_events_config", lambda *_a, **_k: None)
    monkeypatch.setattr(server_mod, "prepare_model_metadata", lambda _a: None)
    monkeypatch.setattr(server_mod, "resolve_auto_parsers", lambda _a: None)

    with caplog.at_level("ERROR"), pytest.raises(SystemExit) as exc:
        asyncio.run(server_mod.serve_grpc(args))
    assert exc.value.code == 2
    assert "SGLANG_DECODE_STATE_FREE_RADIX" in caplog.text
    assert not published


def test_server_args_without_max_running_requests_field_is_untouched(monkeypatch):
    args = _setup(monkeypatch)
    delattr(args, "max_running_requests")
    assert "max_running_requests" not in start_defaults.apply_start_defaults(args)
    assert not hasattr(args, "max_running_requests")


@pytest.mark.parametrize("off", ["off", "0", "engine"])
@pytest.mark.parametrize("mode", ["null", "decode"])
def test_opt_out_env_disables_places_cap(monkeypatch, caplog, off, mode):
    args = _setup(monkeypatch, disaggregation_mode=mode)
    monkeypatch.setenv("SMG_SGLANG_SERVICER_DEFAULTS", off)
    with caplog.at_level("INFO"):
        rust.SglangLauncher().facts(args)
    assert _view(args).max_running_requests is None
    assert not any("--max-running-requests" in r.message for r in caplog.records)


def test_default_pd_decode_caps_when_sglang_disables_radix_cache(monkeypatch, caplog):
    args = _setup(monkeypatch, disaggregation_mode="decode")
    pre_view = _view(args)
    assert pre_view.disaggregation_mode == "decode"
    assert pre_view.disable_radix_cache is True
    assert pre_view.max_running_requests is None
    assert start_defaults._decode_fast_path_places(pre_view, {}) == 256

    with caplog.at_level("INFO"):
        facts = rust.SglangLauncher().facts(args)

    view = _view(args)
    assert view.max_running_requests == 256
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (0, "extra_buffer")
    assert getattr(args, "max_running_requests") is None
    assert json.loads(facts["server_args_json"])["max_running_requests"] is None
    assert any("Start default: --max-running-requests 256" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    ("raw", "res", "model_cfg", "want"),
    [
        (
            {"disaggregation_mode": "decode"},
            {},
            SimpleNamespace(is_hybrid_swa=True, is_compressed_kv_arch=False),
            None,
        ),
        (
            {"disaggregation_mode": "decode"},
            {"enable_unified_memory": True},
            SimpleNamespace(is_hybrid_swa=True, is_compressed_kv_arch=False),
            None,
        ),
        (
            {"disaggregation_mode": "decode"},
            {},
            None,
            None,
        ),
        (
            {"disaggregation_mode": "decode"},
            {},
            SimpleNamespace(),
            None,
        ),
        (
            {"disaggregation_mode": "decode"},
            {},
            SimpleNamespace(is_hybrid_swa=None),
            None,
        ),
        (
            {"disaggregation_mode": "decode"},
            {},
            SimpleNamespace(is_compressed_kv_arch=True),
            256,
        ),
        (
            {"disaggregation_mode": "decode"},
            {},
            SimpleNamespace(is_hybrid_swa=None, is_compressed_kv_arch=True),
            256,
        ),
        (
            {"disaggregation_mode": "decode"},
            {"disable_hybrid_swa_memory": True},
            None,
            256,
        ),
        (
            {"disaggregation_mode": "decode"},
            {"disable_hybrid_swa_memory": True},
            SimpleNamespace(is_hybrid_swa=True, is_compressed_kv_arch=False),
            256,
        ),
        (
            {"disaggregation_mode": "decode", "disaggregation_decode_enable_radix_cache": True},
            {},
            SimpleNamespace(is_hybrid_swa=True, is_compressed_kv_arch=False),
            256,
        ),
        (
            {"disaggregation_mode": "decode"},
            {},
            SimpleNamespace(is_hybrid_swa=True, is_compressed_kv_arch=True),
            256,
        ),
        (
            {"disaggregation_mode": "decode"},
            {},
            SimpleNamespace(is_hybrid_swa=False, is_compressed_kv_arch=False),
            256,
        ),
    ],
)
def test_default_pd_decode_hybrid_swa_request_cap_guard(
    monkeypatch, caplog, raw, res, model_cfg, want
):
    args = _setup(monkeypatch, resolved_overrides=res, **raw)
    if model_cfg is None:
        delattr(args, "_model_config")
    else:
        args._model_config = model_cfg
    with caplog.at_level("INFO"):
        rust.SglangLauncher().facts(args)
    assert _view(args).max_running_requests == want
    logged = any("--max-running-requests" in r.message for r in caplog.records)
    assert logged == (want is not None)


def test_already_published_refusal_warns_and_persists_across_headless_pickle(monkeypatch, caplog):
    pytest.importorskip("msgspec")
    pytest.importorskip("zmq")
    from smg_grpc_servicer.sglang import headless

    args = _setup(
        monkeypatch,
        disaggregation_mode="decode",
        disaggregation_decode_enable_radix_cache=True,
    )
    args.resolve_once()

    def refuse_parent(target, source, **fields):
        if target is args:
            raise ValueError("already published")
        target._resolved_overrides.append((source, dict(fields)))

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.arg_groups.overrides",
        _mod("sglang.srt.arg_groups.overrides", declare_resolution=refuse_parent),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        _mod("sglang.srt.runtime_context", get_context=lambda: SimpleNamespace(server_args=args)),
    )

    with caplog.at_level("WARNING"):
        assert start_defaults.apply_start_defaults(args) == {}
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "--max-running-requests 256" in warnings[0] and "keeping None" in warnings[0]

    child_args = pickle.loads(pickle.dumps(args))
    published = []

    class _Stop(Exception):
        pass

    def fake_publish(a, *, role):
        published.append(_view(a))
        raise _Stop

    def child_ctx():
        raise ValueError("config not published")

    for name, attrs in (
        ("sglang.srt.entrypoints", {}),
        (
            "sglang.srt.entrypoints.engine",
            {"Engine": object, "_set_envs_and_config": lambda _a: None},
        ),
        ("sglang.srt.managers", {}),
        ("sglang.srt.managers.scheduler", {"run_scheduler_process": lambda *_a: None}),
        ("sglang.srt.plugins", {"load_plugins": lambda: None}),
        ("sglang.srt.runtime_context", {"publish": fake_publish, "get_context": child_ctx}),
        ("sglang.srt.server_args", {"PortArgs": object}),
        (
            "sglang.srt.utils",
            {"configure_logger": lambda _a: None, "kill_process_tree": lambda *_a, **_k: None},
        ),
        (
            "smg_grpc_servicer.sglang.scheduler_launcher",
            {"terminate_scheduler_processes": lambda _p: None},
        ),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))
    monkeypatch.setattr(
        "smg_grpc_servicer.rust_lifecycle.ensure_spawn_start_method", lambda _w: None
    )
    monkeypatch.setattr("smg_grpc_servicer.sglang.compat.resolve_auto_parsers", lambda _a: None)

    with pytest.raises(_Stop):
        headless.run(child_args, "tcp://127.0.0.1:9999")
    assert published[0].max_running_requests is None


def test_native_server_args_places_cap_with_sglang_installed(tmp_path):
    ServerArgs = pytest.importorskip("sglang.srt.server_args").ServerArgs
    overrides_mod = pytest.importorskip("sglang.srt.arg_groups.overrides")
    cg_mod = pytest.importorskip("sglang.srt.model_executor.cuda_graph_config")

    args = ServerArgs(model_path="dummy")
    args.resolve_once()
    cfg = cg_mod.default_cuda_graph_config()
    cfg.decode.backend = cg_mod.Backend.FULL
    cfg.decode.max_bs = 256
    overrides_mod.declare_resolution(args, "test", cuda_graph_config=cfg)

    applied = start_defaults.apply_start_defaults(args)
    assert applied["max_running_requests"] == 256
    assert args.resolved_dict()["max_running_requests"] == 256
    assert args.max_running_requests is None
    advertised = json.loads(rust.server_facts(args)["server_args_json"])
    assert advertised["max_running_requests"] is None

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "vocab_size": 128,
                "max_position_embeddings": 2048,
            }
        )
    )
    decode_args = ServerArgs(model_path=str(tmp_path), device="cuda", disaggregation_mode="decode")
    decode_args.resolve_once()
    assert decode_args.resolved_dict()["disable_radix_cache"] is True
    assert getattr(decode_args, "_model_config", None) is not None
    overrides_mod.declare_resolution(decode_args, "test", cuda_graph_config=cfg)
    decode_applied = start_defaults.apply_start_defaults(decode_args)
    assert decode_applied == {"max_running_requests": 256}
    assert decode_args.resolved_dict()["max_running_requests"] == 256
    assert decode_args.max_running_requests is None
