"""Unit tests for the Rust request path of the TokenSpeed servicer
(``smg_grpc_servicer.tokenspeed.rust``).

Everything TokenSpeed-shaped is lazy in the module, so these run without
TokenSpeed: the facts get a fake model config and a stub servicer module,
``serve_rust`` gets a fake Rust server class and a fake scheduler launch.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import importlib.util
import inspect
import json
import logging
import os
import signal
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from smg_grpc_servicer import constrained_decoding as cd
from smg_grpc_servicer import rust_lifecycle
from smg_grpc_servicer.tokenspeed import rust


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


def _install_fake_servicer(monkeypatch, server, init_servicer_tracing=None):
    """A fake ``smg.servicer`` binding under a fake ``smg`` package: the
    installed package, where there is one, keeps its own ``servicer`` module."""
    _install(monkeypatch, "smg")
    return _install(
        monkeypatch,
        "smg.servicer",
        TokenSpeedGrpcServer=server,
        init_servicer_tracing=init_servicer_tracing or (lambda level=None: None),
    )


def _stub_servicer_module(monkeypatch, modalities=(1,)):
    """The pieces of ``smg_grpc_servicer.tokenspeed.servicer`` the facts use,
    without importing TokenSpeed."""

    class Servicer:
        @staticmethod
        def _static_supported_modalities(model_config, hf_config):
            return list(modalities) if getattr(model_config, "is_multimodal", False) else []

    def make_json_serializable(obj):
        if obj is None or isinstance(obj, str | int | float | bool):
            return obj
        if isinstance(obj, list | tuple | set):
            return [make_json_serializable(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): make_json_serializable(v) for k, v in obj.items()}
        return str(obj)

    _install(
        monkeypatch,
        "smg_grpc_servicer.tokenspeed.servicer",
        TokenSpeedSchedulerServicer=Servicer,
        _make_json_serializable=make_json_serializable,
        _shm_namespace_id=lambda: "boot:7",
    )


@dataclasses.dataclass
class FakeServerArgs:
    model: str = "org/m"
    tokenizer: str | None = None
    served_model_name: str | None = "served"
    host: str = "127.0.0.1"
    port: int = 50051
    max_num_seqs: int | None = 64
    preferred_sampling_params: str | None = '{"temperature": 0.6}'
    kv_events_config: str | None = None
    mapping: SimpleNamespace = dataclasses.field(
        default_factory=lambda: SimpleNamespace(
            attn=SimpleNamespace(dp_size=1, has_dp=False), rank=None
        )
    )
    enable_memory_saver: bool = False
    zmq_msgpack: bool = False
    skip_tokenizer_init: bool = False
    rl_control_api_key: str | None = None
    hf_token: str | None = None
    data_parallel_address: str = "127.0.0.1"
    data_parallel_rpc_port: int = 30500
    zmq_engine_index: int = 0
    disaggregation_mode: str = "null"
    disaggregation_bootstrap_port: int = 8998
    disaggregation_transfer_backend: str = "mooncake"


def test_package_exposes_the_flag_and_the_rust_entry_points():
    import smg_grpc_servicer.tokenspeed as pkg

    assert pkg.SERVICER_IMPL_ENV == "SMG_TOKENSPEED_SERVICER_IMPL"
    assert pkg.resolve_servicer_impl is rust.resolve_servicer_impl
    assert pkg.serve_rust is rust.serve_rust


def test_resolve_servicer_impl_prefers_the_launcher_flag_then_the_env():
    assert rust.resolve_servicer_impl(environ={}) == "rust"
    assert (
        rust.resolve_servicer_impl(environ={"SMG_TOKENSPEED_SERVICER_IMPL": "python"}) == "python"
    )
    assert rust.resolve_servicer_impl(environ={"SMG_TOKENSPEED_SERVICER_IMPL": " Rust "}) == "rust"
    args = argparse.Namespace(servicer_impl="rust")
    assert rust.resolve_servicer_impl(args, environ={}) == "rust"
    # The flag wins over the environment, in both directions.
    assert (
        rust.resolve_servicer_impl(args, environ={"SMG_TOKENSPEED_SERVICER_IMPL": "python"})
        == "rust"
    )
    args = argparse.Namespace(servicer_impl="python")
    assert (
        rust.resolve_servicer_impl(args, environ={"SMG_TOKENSPEED_SERVICER_IMPL": "rust"})
        == "python"
    )
    # An unset launcher flag falls through to the env.
    args = argparse.Namespace(servicer_impl=None)
    assert (
        rust.resolve_servicer_impl(args, environ={"SMG_TOKENSPEED_SERVICER_IMPL": "rust"}) == "rust"
    )
    with pytest.raises(ValueError, match="SMG_TOKENSPEED_SERVICER_IMPL must be one of"):
        rust.resolve_servicer_impl(environ={"SMG_TOKENSPEED_SERVICER_IMPL": "go"})
    with pytest.raises(ValueError, match="SMG_TOKENSPEED_SERVICER_IMPL must be one of"):
        rust.resolve_servicer_impl(argparse.Namespace(servicer_impl="go"), environ={})


def test_servicer_impl_source_names_the_origin_and_writes_a_flag_back():
    assert rust.servicer_impl_source(environ={}) == ("rust", "default")
    assert rust.servicer_impl_source(environ={"SMG_TOKENSPEED_SERVICER_IMPL": "rust"}) == (
        "rust",
        "env",
    )
    # `--servicer-impl python` with `rust` still exported: the flag decides,
    # and the environment the headless child inherits says the same.
    environ = {"SMG_TOKENSPEED_SERVICER_IMPL": "rust"}
    args = argparse.Namespace(servicer_impl="python")
    assert rust.servicer_impl_source(args, environ=environ) == ("python", "flag")
    assert environ == {"SMG_TOKENSPEED_SERVICER_IMPL": "python"}
    # Without a flag in hand nothing is written.
    environ = {}
    assert rust.servicer_impl_source(SimpleNamespace(), environ=environ) == ("rust", "default")
    assert environ == {}


def test_the_flag_joins_a_parser_once_with_argparse_validation():
    parser = argparse.ArgumentParser(prog="launcher")
    assert rust.add_servicer_impl_argument(parser) is True
    assert rust.add_servicer_impl_argument(parser) is False
    assert "--servicer-impl {python,rust}" in parser.format_help()
    assert "SMG_TOKENSPEED_SERVICER_IMPL" in parser.format_help()
    assert parser.parse_args([]).servicer_impl is None
    assert parser.parse_args(["--servicer-impl", "rust"]).servicer_impl == "rust"
    with pytest.raises(SystemExit):
        parser.parse_args(["--servicer-impl", "go"])


@pytest.fixture
def launcher(monkeypatch):
    """``python -m smg_grpc_servicer.tokenspeed`` with TokenSpeed's argument
    parsing and both serving paths stood in for: ``prepare_server_args``
    records the argv it is handed (and prints a help line on --help, as
    TokenSpeed's parser would, then exits), the two servers record which ran."""
    calls = {"argv": None, "served": None}

    def prepare_server_args(argv):
        calls["argv"] = list(argv)
        if any(arg in ("-h", "--help") for arg in argv):
            print("usage: tokenspeed [--model MODEL] (TokenSpeed's own help)")
            raise SystemExit(0)
        mode = "null"
        if "--disaggregation-mode" in argv:
            mode = argv[argv.index("--disaggregation-mode") + 1]
        return FakeServerArgs(model=argv[argv.index("--model") + 1], disaggregation_mode=mode)

    _install(
        monkeypatch,
        "tokenspeed.runtime.utils.server_args",
        prepare_server_args=prepare_server_args,
        ServerArgs=FakeServerArgs,
    )

    async def serve_grpc(server_args):
        calls["served"] = ("python", server_args)

    _install(monkeypatch, "smg_grpc_servicer.tokenspeed.server", serve_grpc=serve_grpc)
    path = Path(rust.__file__).with_name("__main__.py")
    spec = importlib.util.spec_from_file_location("test_tokenspeed_launcher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def serve_rust(server_args):
        calls["served"] = ("rust", server_args)
        return 3

    monkeypatch.setattr(module, "serve_rust", serve_rust)
    monkeypatch.setattr(module, "uvloop", None)
    return module, calls


def test_the_launcher_takes_the_flag_ahead_of_tokenspeeds_args(launcher, monkeypatch, caplog):
    module, calls = launcher
    monkeypatch.setenv(rust.SERVICER_IMPL_ENV, "python")
    with caplog.at_level("INFO", logger=module.logger.name):
        with pytest.raises(SystemExit) as raised:
            module.main(["--model", "org/m", "--servicer-impl", "rust", "--port", "50051"])
    assert raised.value.code == 3
    # TokenSpeed's parser never sees this package's flag; the rest is verbatim.
    assert calls["argv"] == ["--model", "org/m", "--port", "50051"]
    assert calls["served"][0] == "rust" and calls["served"][1].model == "org/m"
    assert "Servicer implementation: rust (source=flag)" in caplog.text
    # The decision reaches the environment the headless child inherits.
    assert os.environ[rust.SERVICER_IMPL_ENV] == "rust"


def test_the_launcher_falls_back_to_the_environment_then_rust(launcher, monkeypatch, caplog):
    module, calls = launcher
    monkeypatch.setenv(rust.SERVICER_IMPL_ENV, "rust")
    with caplog.at_level("INFO", logger=module.logger.name):
        with pytest.raises(SystemExit) as raised:
            module.main(["--model", "org/m"])
    assert raised.value.code == 3 and calls["served"][0] == "rust"
    assert calls["argv"] == ["--model", "org/m"]
    assert "Servicer implementation: rust (source=env)" in caplog.text
    assert "deprecated" not in caplog.text
    # `--servicer-impl python` overrides the exported `rust`, environment
    # included, and is announced as deprecated.
    caplog.clear()
    with caplog.at_level("INFO", logger=module.logger.name):
        module.main(["--servicer-impl=python", "--model", "org/m"])
    assert calls["served"][0] == "python" and calls["argv"] == ["--model", "org/m"]
    assert "Servicer implementation: python (source=flag)" in caplog.text
    assert "The Python gRPC servicer is deprecated" in caplog.text
    assert os.environ[rust.SERVICER_IMPL_ENV] == "python"
    # Neither: the Rust servicer (the default), no deprecation line, and the
    # environment is left alone.
    monkeypatch.delenv(rust.SERVICER_IMPL_ENV)
    caplog.clear()
    with caplog.at_level("INFO", logger=module.logger.name):
        with pytest.raises(SystemExit) as raised:
            module.main(["--model", "org/m"])
    assert raised.value.code == 3 and calls["served"][0] == "rust"
    assert "Servicer implementation: rust (source=default)" in caplog.text
    assert "deprecated" not in caplog.text
    assert rust.SERVICER_IMPL_ENV not in os.environ


def test_the_launcher_lists_the_flag_ahead_of_tokenspeeds_help(launcher, capsys):
    module, calls = launcher
    with pytest.raises(SystemExit) as raised:
        module.main(["--help"])
    assert raised.value.code == 0
    out = capsys.readouterr().out
    assert "--servicer-impl {python,rust}" in out
    assert out.index("--servicer-impl") < out.index("TokenSpeed's own help")
    assert calls["argv"] == ["--help"]
    # An invalid choice is refused by this package's parser, before TokenSpeed's runs.
    calls["argv"] = None
    with pytest.raises(SystemExit) as raised:
        module.main(["--model", "org/m", "--servicer-impl", "go"])
    assert raised.value.code == 2 and calls["argv"] is None


def test_engine_metrics_flags_reach_both_servicer_implementations(launcher, monkeypatch):
    module, calls = launcher
    monkeypatch.delenv(rust.METRICS_PORT_ENV, raising=False)
    monkeypatch.delenv(rust.METRICS_HOST_ENV, raising=False)
    argv = [
        "--model",
        "org/m",
        "--enable-metrics",
        "--metrics-port",
        "29100",
        "--metrics-host",
        "::1",
    ]

    with pytest.raises(SystemExit) as raised:
        module.main(argv)
    assert raised.value.code == 3 and calls["served"][0] == "rust"
    assert calls["argv"] == argv
    engine_args = argparse.Namespace(
        host="127.0.0.1", port=50051, metrics_port=29100, metrics_host="::1"
    )
    assert rust.TokenSpeedLauncher().metrics_bind_address(engine_args) is None

    module.main(["--servicer-impl=python", *argv])
    assert calls["served"][0] == "python"
    assert calls["argv"] == argv


def test_servicer_metrics_flags_override_only_the_servicer_environment(
    launcher, monkeypatch, caplog
):
    module, calls = launcher
    monkeypatch.setenv(rust.METRICS_PORT_ENV, "29101")
    monkeypatch.setenv(rust.METRICS_HOST_ENV, "127.0.0.2")
    engine_argv = ["--model", "org/m", "--metrics-port", "29100", "--metrics-host", "127.0.0.1"]
    argv = ["--servicer-metrics-port", "29102", "--servicer-metrics-host", "::1", *engine_argv]

    with pytest.raises(SystemExit) as raised:
        module.main(argv)
    assert raised.value.code == 3 and calls["served"][0] == "rust"
    assert calls["argv"] == engine_argv
    engine_args = argparse.Namespace(
        host="127.0.0.1", port=50051, metrics_port=29100, metrics_host="127.0.0.1"
    )
    rust_launcher = rust.TokenSpeedLauncher()
    assert rust_launcher.metrics_bind_address(engine_args) == "[::1]:29102"

    calls["served"] = None
    with pytest.raises(SystemExit) as raised:
        module.main(["--servicer-impl=python", *argv])
    assert raised.value.code == 2 and calls["served"] is None
    assert "--servicer-metrics-port" in caplog.text

    monkeypatch.setenv(rust.METRICS_PORT_ENV, "50051")
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="--servicer-metrics-port=50051"):
        rust_launcher.metrics_bind_address(engine_args)
    monkeypatch.setenv(rust.METRICS_PORT_ENV, "0")
    assert rust_launcher.metrics_bind_address(engine_args) == "[::1]:0"


def test_model_facts_mirror_the_python_servicer(monkeypatch):
    _stub_servicer_module(monkeypatch, modalities=(1, 3))
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            eos_token_id=[151645, 151643],
            model_type="qwen3_vl",
            architectures=["Qwen3VLForConditionalGeneration"],
            pad_token_id=None,
            bos_token_id=None,
        ),
        context_len=8192,
        vocab_size=151936,
        dtype="torch.bfloat16",
        is_multimodal=True,
    )
    facts = rust.model_facts(FakeServerArgs(), model_config=model_config)
    assert facts == {
        "model_path": "org/m",
        "tokenizer_path": "org/m",
        "served_model_name": "served",
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "max_context_length": 8192,
        "vocab_size": 151936,
        "eos_token_ids": [151645, 151643],
        "pad_token_id": 0,
        "bos_token_id": 0,
        "default_sampling_params_json": '{"temperature": 0.6}',
        "supports_vision": True,
        "supports_multimodal": True,
        "supported_modalities": [1, 3],
        "mrope_positions": None,
        "spatial_merge_size": None,
        "image_token_id": None,
        "video_token_id": None,
        "position_id_per_seconds": None,
        "seconds_per_chunk": None,
        "model_dtype": "bfloat16",
        "multimodal_encoder_dtype": "bfloat16",
        "constrained_decoding": "",
    }
    # A text model: no modalities, an int EOS.
    text = SimpleNamespace(
        hf_config=SimpleNamespace(eos_token_id=2, model_type="qwen3", architectures=["Q"]),
        context_len=4096,
        vocab_size=100,
        dtype="torch.float16",
        is_multimodal=False,
    )
    facts = rust.model_facts(FakeServerArgs(served_model_name=None), model_config=text)
    assert facts["served_model_name"] == "org/m"
    assert facts["eos_token_ids"] == [2]
    assert facts["supports_vision"] is False
    assert facts["supported_modalities"] == []


def test_server_facts_carry_labels_window_and_kv_events(monkeypatch):
    _stub_servicer_module(monkeypatch)
    monkeypatch.setenv("SMG_PAIRING_PROTOCOL", " nixl ")
    args = FakeServerArgs(
        kv_events_config='{"enable_kv_cache_events": true, "publisher": "zmq", '
        '"endpoint": "tcp://*:5600", "replay_endpoint": "tcp://*:5601", "topic": "kv"}',
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2)),
    )
    facts = rust.server_facts(args)
    server_args = json.loads(facts["server_args_json"])
    assert server_args["model"] == "org/m"
    assert server_args["max_num_seqs"] == 64
    # The DP width (only when > 1) and the pairing protocol ride with the
    # server args, as the Python servicer adds them.
    assert server_args["dp_size"] == 2
    assert server_args["pairing_protocol"] == "nixl"
    assert json.loads(facts["scheduler_info_json"]) == {"shm_namespace_id": "boot:7"}
    assert facts["max_running_requests"] == 32
    assert facts["data_parallel_size"] == 2
    assert (facts["kv_events_endpoint"], facts["kv_events_topic"]) == ("tcp://*:5600", "kv")
    assert facts["kv_events_replay_endpoint"] == "tcp://*:5601"

    monkeypatch.delenv("SMG_PAIRING_PROTOCOL")
    plain = rust.server_facts(FakeServerArgs())
    server_args = json.loads(plain["server_args_json"])
    assert "dp_size" not in server_args and "pairing_protocol" not in server_args
    assert plain["data_parallel_size"] == 1
    assert plain["kv_events_endpoint"] == ""
    assert plain["kv_events_replay_endpoint"] == ""


@dataclasses.dataclass
class _DecodeExtraSlotsServerArgs(FakeServerArgs):
    disaggregation_decode_extra_slots: int | None = None


@pytest.mark.parametrize(
    ("mode", "max_num_seqs", "extra_slots", "dp_size", "want_per_rank", "want_label"),
    [
        ("decode", 160, 160, 1, 320, 320),
        ("decode", 160, 80, 2, 160, 320),
        ("decode", 160, 16, 2, 96, 192),
        ("decode", 163, 40, 4, 80, 320),
        ("decode", 160, 0, 1, 160, 160),
        ("decode", 160, None, 1, 160, 160),
        ("decode", None, 160, 1, 0, None),
        ("prefill", 160, 160, 1, 160, 160),
        ("null", 160, 160, 1, 160, 160),
    ],
)
def test_server_facts_include_decode_extra_slots_in_window_and_labels(
    monkeypatch, mode, max_num_seqs, extra_slots, dp_size, want_per_rank, want_label
):
    _stub_servicer_module(monkeypatch)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    args = _DecodeExtraSlotsServerArgs(
        disaggregation_mode=mode,
        max_num_seqs=max_num_seqs,
        disaggregation_decode_extra_slots=extra_slots,
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=dp_size, has_dp=dp_size > 1)),
    )
    facts = rust.server_facts(args)
    advertised = json.loads(facts["server_args_json"])
    assert facts["max_running_requests"] == want_per_rank
    assert advertised["max_num_seqs"] == want_label
    # Caller's ServerArgs stays unmutated so the engine does not double-count extra slots.
    assert args.max_num_seqs == max_num_seqs


def test_server_facts_decode_extra_slots_update_max_running_requests_spelling(monkeypatch):
    _stub_servicer_module(monkeypatch)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    args = SimpleNamespace(
        model="org/m",
        disaggregation_mode="decode",
        max_running_requests=160,
        disaggregation_decode_extra_slots=160,
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=1)),
    )
    facts = rust.server_facts(args)
    advertised = json.loads(facts["server_args_json"])
    assert facts["max_running_requests"] == 320
    assert advertised["max_running_requests"] == 320
    assert "max_num_seqs" not in advertised
    assert args.max_running_requests == 160


@dataclasses.dataclass
class _ReasoningServerArgs(FakeServerArgs):
    reasoning_parser: str | None = None


def test_server_facts_carry_where_the_engine_starts_a_grammar(monkeypatch):
    # The engine's reasoning parser and where it starts a request's grammar on
    # a thinking prompt ride with the server args, as the Python servicer adds
    # them: this engine starts every grammar at the first token, parser or not.
    _stub_servicer_module(monkeypatch)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    gated = json.loads(
        rust.server_facts(_ReasoningServerArgs(reasoning_parser="kimi_k25"))["server_args_json"]
    )
    assert gated["engine_reasoning_parser"] == "kimi_k25"
    assert gated["constrained_decoding_start"] == "first_token"
    # The engine's own argument stays under its own name; the Router's label
    # readers never take it as the per-model parser override.
    assert gated["reasoning_parser"] == "kimi_k25"

    plain = json.loads(rust.server_facts(_ReasoningServerArgs())["server_args_json"])
    assert plain["constrained_decoding_start"] == "first_token"
    assert "engine_reasoning_parser" not in plain


@dataclasses.dataclass
class _GrammarServerArgs(FakeServerArgs):
    grammar_backend: str | None = "none"


def test_server_facts_carry_the_grammar_backend_the_scheduler_runs(monkeypatch):
    # The grammar backend, resolved, under the engine's own argument name: the
    # Rust servicer refuses a constraint that backend cannot enforce before
    # the scheduler. An unset flag is the checkpoint's default, which the
    # engine resolves once it has read the checkpoint; until then nothing is
    # written, so nothing is judged ahead of the engine.
    _stub_servicer_module(monkeypatch)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    pinned = json.loads(
        rust.server_facts(_GrammarServerArgs(grammar_backend="xgrammar"))["server_args_json"]
    )
    assert pinned["grammar_backend"] == "xgrammar"
    explicit_none = _GrammarServerArgs(grammar_backend="none")
    explicit_none._grammar_backend_unset = False
    assert json.loads(rust.server_facts(explicit_none)["server_args_json"])["grammar_backend"] == (
        "none"
    )
    unset = _GrammarServerArgs(grammar_backend="none")
    unset._grammar_backend_unset = True
    unset._beam_checkpoint = None
    assert "grammar_backend" not in json.loads(rust.server_facts(unset)["server_args_json"])
    unset._beam_checkpoint = True
    assert json.loads(rust.server_facts(unset)["server_args_json"])["grammar_backend"] == "xgrammar"


def test_server_facts_ask_the_engine_for_a_checkpoint_it_has_not_read(monkeypatch, caplog):
    # An unset flag on a checkpoint the engine had not read when it parsed its
    # arguments (a hub id its cache did not hold): the facts ask the engine's
    # own method again, bare and on a deep copy, so the launch still finds its
    # arguments unread and settles them itself.
    _stub_servicer_module(monkeypatch)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    monkeypatch.setattr(
        "smg_grpc_servicer.constrained_decoding.installed_xgrammar_version", lambda: "0.1.32"
    )
    calls = []

    class UnreadCheckpoint(_GrammarServerArgs):
        def resolve_model_defaults(self, download=False):
            calls.append(download)
            self.nested.append("read")
            if isinstance(self.outcome, Exception):
                raise self.outcome
            self._beam_checkpoint = self.outcome
            if self.outcome:
                self.grammar_backend = "xgrammar"

    def facts_of(outcome, backend="none", unset=True, checkpoint=None):
        calls.clear()
        args = UnreadCheckpoint(grammar_backend=backend)
        args._grammar_backend_unset, args._beam_checkpoint = unset, checkpoint
        args.outcome, args.nested = outcome, []
        facts = json.loads(rust.server_facts(args)["server_args_json"])
        # The arguments handed in are as they were, down to a nested object.
        assert (args.grammar_backend, args._beam_checkpoint, args.nested) == (
            backend,
            checkpoint,
            [],
        )
        return facts.get("grammar_backend"), facts.get("structural_tag_vocabulary"), list(calls)

    # The engine settles its default: the key and the vocabulary label of an
    # older xgrammar follow what it settled.
    assert facts_of(True) == ("xgrammar", "older", [False])
    assert facts_of(False) == ("none", None, [False])
    # A checkpoint the cache still does not hold (the method returns with its
    # mark unset) and a refusal the method raises: nothing is written and
    # nothing is logged, as before; the launch raises the refusal again.
    with caplog.at_level("DEBUG"):
        assert facts_of(None) == (None, "older", [False])
        assert facts_of(ValueError("a flag this checkpoint refuses")) == (None, "older", [False])
    assert not caplog.records
    # A flag that was given and a checkpoint already read are not asked again.
    assert facts_of(True, backend="xgrammar", unset=False) == ("xgrammar", "older", [])
    assert facts_of(True, checkpoint=False) == ("none", None, [])


def test_server_facts_never_carry_credentials(monkeypatch):
    """The Rust server reports the same server args as the Python one, so the
    in-engine RL control key and tokens must not leave the engine here either.
    """
    _stub_servicer_module(monkeypatch)
    facts = rust.server_facts(FakeServerArgs(rl_control_api_key="s3cret", hf_token="hf_abc"))
    server_args = json.loads(facts["server_args_json"])
    assert "rl_control_api_key" not in server_args
    assert "hf_token" not in server_args
    assert server_args["model"] == "org/m", "non-secrets stay"


def test_headless_server_args_dial_the_servicer():
    args = FakeServerArgs()
    headless = rust.headless_server_args(args, handshake_port=24321)
    assert headless is not args
    assert headless.zmq_msgpack is True
    assert headless.skip_tokenizer_init is True
    assert headless.data_parallel_address == "127.0.0.1"
    assert headless.data_parallel_rpc_port == 24321
    assert headless.zmq_engine_index == 0
    # The caller's args are untouched.
    assert args.zmq_msgpack is False


def test_kv_event_publishing_is_on_by_default_under_the_rust_servicer(monkeypatch):
    """A launcher without --kv-events-config left TokenSpeed publishing nothing
    and the router's cache-aware routing blind (smg-lab #1): the Rust path
    turns the ZMQ publisher on itself unless told otherwise, at a free port of
    this host (one per attention-DP rank) rather than TokenSpeed's fixed
    default."""
    monkeypatch.setattr(rust, "_model_config", lambda _args: _model_config_of("full_attention"))

    def published_at(args) -> tuple[int, int]:
        """The publisher and replay ports from the JSON the server args carry:
        both on, at distinct free ports of this host, never the fixed default;
        TokenSpeed's own defaults for the rest."""
        config = json.loads(args.kv_events_config)
        expected = {"enable_kv_cache_events": True, "publisher": "zmq"}
        assert config == {
            **expected,
            "endpoint": config["endpoint"],
            "replay_endpoint": config["replay_endpoint"],
        }
        endpoint = config["endpoint"]
        replay = config["replay_endpoint"]
        assert endpoint.startswith("tcp://*:") and endpoint != "tcp://*:5557"
        assert replay.startswith("tcp://*:") and replay != endpoint
        port = int(endpoint.rpartition(":")[2])
        replay_port = int(replay.rpartition(":")[2])
        assert rust_lifecycle._bindable(port)
        assert rust_lifecycle._bindable(replay_port)
        return port, replay_port

    # Nothing given: the ZMQ publisher and replay ROUTER at free ports, and
    # the relay is told both endpoints.
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={}) == args.kv_events_config
    port, replay_port = published_at(args)
    resolved = rust.resolve_kv_events_config(args)
    assert resolved is not None
    assert resolved.endpoint == f"tcp://*:{port}"
    assert resolved.replay_endpoint == f"tcp://*:{replay_port}"
    args = FakeServerArgs(kv_events_config="")
    assert rust.default_kv_events_config(args, environ={}) == args.kv_events_config
    published_at(args)
    # Two attention-DP ranks publish and replay on two consecutive non-overlapping ports each: all free.
    args = FakeServerArgs(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2, has_dp=True), rank=None)
    )
    rust.default_kv_events_config(args, environ={})
    base, replay_base = published_at(args)
    assert rust_lifecycle._bindable(base + 1)
    assert rust_lifecycle._bindable(replay_base + 1)
    assert set(range(base, base + 2)).isdisjoint(range(replay_base, replay_base + 2))
    # The opt-out.
    for value in ("0", "false", "No", " off "):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={rust.KV_EVENTS_ENV: value}) is None
        assert args.kv_events_config is None
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={rust.KV_EVENTS_ENV: "1"}) is not None
    published_at(args)
    # An explicit configuration is kept as given, its endpoint and off included.
    for given in (
        '{"enable_kv_cache_events": false}',
        '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5600"}',
    ):
        args = FakeServerArgs(kv_events_config=given)
        assert rust.default_kv_events_config(args, environ={}) is None
        assert args.kv_events_config == given
    resolved = rust.resolve_kv_events_config(args)
    assert resolved is not None and resolved.endpoint == "tcp://*:5600"
    # Server args that cannot be written are left alone.

    class Frozen:
        __slots__ = ()
        kv_events_config = None

    assert rust.default_kv_events_config(Frozen(), environ={}) is None


def _install_cache_vocabulary(
    monkeypatch, state_labels=("linear_attention",), layer_kinds: dict[str, str] | None = None
):
    """TokenSpeed's own word on cache-group layer kinds: the cache recipes'
    vocabulary module, with nothing else of the engine."""
    attrs: dict[str, object] = {"STATE_LAYER_TYPES": frozenset(state_labels)}
    if layer_kinds is not None:
        attrs["_LAYER_TYPE_ATTN_KIND"] = layer_kinds
    return _install(
        monkeypatch,
        "tokenspeed.runtime.layers.attention.kv_cache.recipes.spec",
        **attrs,
    )


def _install_scheduler_events(
    monkeypatch,
    per_group: bool,
    module_name: str = "tokenspeed_engine.scheduler",
):
    """The engine's scheduler extension, as far as the launcher reads it: the
    ``KVEvent.BlockStored`` class, with the cache-group field when the engine
    publishes its events per group."""
    fields = {"group_idx": 0, "kv_cache_spec_kind": "full_attention"} if per_group else {}
    return _install(
        monkeypatch,
        module_name,
        KVEvent=SimpleNamespace(BlockStored=type("BlockStored", (), fields)),
    )


def _model_config_of(*labels, nested=False, attribute="layer_types"):
    """A model config whose checkpoint labels its layers ``labels`` (on the
    config itself, or on the text config nested in it), as TokenSpeed's
    ``ModelConfig`` holds it; the facts' fields as well, for a launcher."""
    text = SimpleNamespace(
        eos_token_id=2,
        model_type="m",
        architectures=["MForCausalLM"],
        pad_token_id=None,
        bos_token_id=None,
        **{attribute: list(labels)},
    )
    return SimpleNamespace(
        hf_config=SimpleNamespace(text_config=text) if nested else text,
        context_len=8192,
        vocab_size=151936,
        dtype="torch.bfloat16",
        is_multimodal=False,
    )


def test_kv_event_publishing_per_group_still_requires_full_history_group(
    monkeypatch,
):
    """Per-group events (``KVEvent.BlockStored.group_idx``) allow Full + State
    hybrids on legacy wheels, while State-only, SWA-only, and State + SWA
    layouts stay off on every engine (TokenSpeed rejects layouts without a
    continuous full-history cache group regardless of ``group_idx``)."""
    _install_cache_vocabulary(monkeypatch)
    hybrid = _model_config_of("linear_attention", "full_attention")
    state_only = _model_config_of("linear_attention", "linear_attention")
    swa_only = _model_config_of("sliding_attention", "sliding_attention")
    state_swa = _model_config_of("linear_attention", "sliding_attention")

    # Current TokenSpeed wheel: scheduler in tokenspeed_engine.scheduler, legacy absent.
    monkeypatch.setitem(sys.modules, "tokenspeed_scheduler.tokenspeed_scheduler_ext", None)
    _install_scheduler_events(
        monkeypatch, per_group=True, module_name="tokenspeed_engine.scheduler"
    )
    assert rust.kv_events_name_their_group() is True
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={}, model_config=hybrid) is not None
    assert json.loads(args.kv_events_config)["enable_kv_cache_events"] is True
    for unsupported in (state_only, swa_only, state_swa):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={}, model_config=unsupported) is None
        assert args.kv_events_config is None
    assert rust.kv_events_publish_full_history() is True

    # tokenspeed_engine.scheduler without group_idx stops probing (does not read stale legacy wheel).
    _install_scheduler_events(
        monkeypatch, per_group=False, module_name="tokenspeed_engine.scheduler"
    )
    _install_scheduler_events(
        monkeypatch,
        per_group=True,
        module_name="tokenspeed_scheduler.tokenspeed_scheduler_ext",
    )
    assert rust.kv_events_name_their_group() is False
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={}, model_config=state_only) is None
    assert args.kv_events_config is None

    # tokenspeed_engine.scheduler present without KVEvent.BlockStored falls back to legacy wheel.
    _install(monkeypatch, "tokenspeed_engine.scheduler", KVEvent=SimpleNamespace())
    assert rust.kv_events_name_their_group() is True

    # Legacy wheel fallback when tokenspeed_engine.scheduler is absent.
    monkeypatch.setitem(sys.modules, "tokenspeed_engine.scheduler", None)
    assert rust.kv_events_publish_full_history() is False
    assert rust.kv_events_name_their_group() is True
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={}, model_config=hybrid) is not None
    for unsupported in (state_only, swa_only, state_swa):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={}, model_config=unsupported) is None
    _install_scheduler_events(
        monkeypatch,
        per_group=False,
        module_name="tokenspeed_scheduler.tokenspeed_scheduler_ext",
    )
    assert rust.kv_events_name_their_group() is False

    # Neither scheduler module installed: clean False, no ImportError.
    monkeypatch.setitem(sys.modules, "tokenspeed_scheduler.tokenspeed_scheduler_ext", None)
    assert rust.kv_events_name_their_group() is False


def test_kv_event_scheduler_probe_surfaces_broken_installs_instead_of_falling_back(monkeypatch):
    """Only missing module/parent imports fall back; a broken transitive dep or
    native-extension load error surfaces with the scheduler module name instead
    of silently falling through to a stale legacy wheel."""
    _install_cache_vocabulary(monkeypatch)
    _install_scheduler_events(
        monkeypatch,
        per_group=True,
        module_name="tokenspeed_scheduler.tokenspeed_scheduler_ext",
    )
    real_import = rust.importlib.import_module
    hybrid = _model_config_of("linear_attention", "full_attention")

    for exc in (
        ModuleNotFoundError(
            "No module named 'tokenspeed_engine._host'", name="tokenspeed_engine._host"
        ),
        ImportError("libfoo.so: cannot open shared object file"),
        # A parent's name on a plain ImportError (a failed `from tokenspeed_engine import`).
        ImportError(
            "cannot import name 'KVEvent' from 'tokenspeed_engine'", name="tokenspeed_engine"
        ),
        # A string prefix of the module that is no dotted parent of it.
        ModuleNotFoundError("No module named 'tokenspeed'", name="tokenspeed"),
    ):

        def broken_import(name, *, _exc=exc):
            if name == "tokenspeed_engine.scheduler":
                raise _exc
            return real_import(name)

        monkeypatch.setattr(rust.importlib, "import_module", broken_import)
        with pytest.raises(ImportError, match=r"tokenspeed_engine\.scheduler"):
            rust.kv_events_name_their_group()
        with pytest.raises(ImportError, match=r"tokenspeed_engine\.scheduler"):
            rust.kv_events_publish_full_history()
        with pytest.raises(ImportError, match=r"tokenspeed_engine\.scheduler"):
            rust.default_kv_events_config(FakeServerArgs(), environ={}, model_config=hybrid)

    # Explicit missing-parent ModuleNotFoundError pins fallback even if tokenspeed_engine exists.
    def missing_parent(name):
        if name == "tokenspeed_engine.scheduler":
            raise ModuleNotFoundError(
                "No module named 'tokenspeed_engine'", name="tokenspeed_engine"
            )
        return real_import(name)

    monkeypatch.setattr(rust.importlib, "import_module", missing_parent)
    assert rust.kv_events_publish_full_history() is False
    assert rust.kv_events_name_their_group() is True


def test_kv_event_publishing_keeps_full_state_hybrids_off_on_legacy_schedulers(monkeypatch, caplog):
    """Older TokenSpeed schedulers (without ``tokenspeed_engine.scheduler`` and
    without per-group ``group_idx``) cannot publish a Full + State hybrid's
    history chain; default KV events stay off for them with the State-group
    reason, while Pure Full and Full + SWA still turn on."""
    _install_cache_vocabulary(monkeypatch)
    monkeypatch.setitem(sys.modules, "tokenspeed_engine.scheduler", None)
    qwen4_layout = _model_config_of(*(["linear_attention"] * 30), *(["full_attention"] * 10))

    for install_legacy in (True, False):
        if install_legacy:
            _install_scheduler_events(
                monkeypatch,
                per_group=False,
                module_name="tokenspeed_scheduler.tokenspeed_scheduler_ext",
            )
        else:
            monkeypatch.setitem(sys.modules, "tokenspeed_scheduler.tokenspeed_scheduler_ext", None)
        args = FakeServerArgs()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=rust_lifecycle.logger.name):
            assert (
                rust.default_kv_events_config(args, environ={}, model_config=qwen4_layout) is None
            )
        assert args.kv_events_config is None
        assert (
            "KV event publishing left off: org/m keeps recurrent state in 30 of its 40 layers "
            "(linear_attention): State groups of TokenSpeed's cache, and this engine's KV-event "
            "feed publishes a boundary only while every group holds it, so the model's history "
            "chain would never reach the router (a TokenSpeed that ships "
            "tokenspeed_engine.scheduler publishes it)"
        ) in caplog.text
        # Pure Full and Full + SWA still enable on legacy engines.
        for ok_config in (
            _model_config_of("full_attention", "full_attention"),
            _model_config_of("full_attention", "sliding_attention"),
        ):
            args = FakeServerArgs()
            assert (
                rust.default_kv_events_config(args, environ={}, model_config=ok_config) is not None
            )


def test_kv_event_publishing_keeps_sliding_window_guard_when_state_vocabulary_is_absent(
    monkeypatch,
):
    """Missing ``STATE_LAYER_TYPES`` on ``recipes.spec`` must not disable the
    independent sliding-window guard (custom ``_LAYER_TYPE_ATTN_KIND`` entries
    and built-in ``sliding_attention`` labels still keep SWA-only layouts off)."""
    _install_scheduler_events(
        monkeypatch, per_group=False, module_name="tokenspeed_engine.scheduler"
    )
    monkeypatch.setitem(sys.modules, "tokenspeed_scheduler.tokenspeed_scheduler_ext", None)

    # recipes.spec provides _LAYER_TYPE_ATTN_KIND without STATE_LAYER_TYPES.
    _install(
        monkeypatch,
        "tokenspeed.runtime.layers.attention.kv_cache.recipes.spec",
        _LAYER_TYPE_ATTN_KIND={"custom_swa": "sliding_window", "custom_state": "state"},
    )
    for blocked in (
        _model_config_of("custom_swa", "custom_swa"),
        _model_config_of("sliding_attention", "sliding_attention"),
        _model_config_of("sliding_attention_0", "sliding_attention_1"),
        _model_config_of("custom_state", "custom_state"),
    ):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={}, model_config=blocked) is None
        assert args.kv_events_config is None
    for allowed in (
        _model_config_of("full_attention", "custom_swa"),
        _model_config_of("full_attention", "custom_state"),
    ):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={}, model_config=allowed) is not None

    # Empty recipes.spec (neither STATE_LAYER_TYPES nor _LAYER_TYPE_ATTN_KIND):
    # built-in sliding_attention labels still stay guarded.
    _install(monkeypatch, "tokenspeed.runtime.layers.attention.kv_cache.recipes.spec")
    args = FakeServerArgs()
    assert (
        rust.default_kv_events_config(
            args,
            environ={},
            model_config=_model_config_of("sliding_attention", "sliding_attention"),
        )
        is None
    )
    assert args.kv_events_config is None
    args = FakeServerArgs()
    assert (
        rust.default_kv_events_config(
            args, environ={}, model_config=_model_config_of("full_attention")
        )
        is not None
    )


def test_kv_event_publishing_allows_full_history_hybrids_and_guards_layouts_without_one(
    monkeypatch, caplog
):
    """On engines shipping ``tokenspeed_engine.scheduler``, TokenSpeed's
    KV-event publisher requires a continuous Full/history cache group
    (matching ``validate_kv_events_cache_groups``): hybrid Full + State
    (Qwen4 / Qwen3.5), Full + SWA, and Full + State + SWA models are enabled by
    default, while State-only, SWA-only, and State + SWA layouts stay off with
    one info log unless an explicit ``--kv-events-config`` is given."""
    _install_scheduler_events(
        monkeypatch, per_group=False, module_name="tokenspeed_engine.scheduler"
    )
    monkeypatch.setitem(sys.modules, "tokenspeed_scheduler.tokenspeed_scheduler_ext", None)
    _install_cache_vocabulary(monkeypatch)

    # Hybrid Full + State (e.g. Qwen4: 10 full_attention + 30 linear_attention),
    # Full + SWA, Full + State + SWA, pure Full, unknown-only, and unlabeled
    # models all have default KV events enabled.
    qwen4_layout = (*(["linear_attention"] * 30), *(["full_attention"] * 10))
    for config in (
        _model_config_of(*qwen4_layout),
        _model_config_of("full_attention", "linear_attention", nested=True),
        _model_config_of("full_attention", "linear_attention", attribute="cache_layer_types"),
        _model_config_of("deepseek_sparse_attention", "linear_attention"),
        _model_config_of("indexed_attention", "linear_attention"),
        _model_config_of("full_attention", "full_attention"),
        _model_config_of("full_attention", "sliding_attention"),
        _model_config_of("full_attention", "sliding_attention_0", "sliding_attention_1"),
        _model_config_of("full_attention", "linear_attention", "sliding_attention"),
        _model_config_of("deepseek_sparse_attention"),
        _model_config_of("indexed_attention"),
        _model_config_of("minimax_m3_sparse", "minimax_m3_sparse"),
        _model_config_of(),
        SimpleNamespace(hf_config=None),
    ):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={}, model_config=config) is not None
        assert json.loads(args.kv_events_config)["enable_kv_cache_events"] is True

    # State-only, State + SWA, and SWA-only layouts have no full-history group:
    # default KV events stay off with one clear info log.
    state_only = _model_config_of("linear_attention", "linear_attention", "linear_attention")
    args = FakeServerArgs()
    with caplog.at_level(logging.INFO, logger=rust_lifecycle.logger.name):
        assert rust.default_kv_events_config(args, environ={}, model_config=state_only) is None
    assert args.kv_events_config is None
    assert (
        "KV event publishing left off: org/m has no full-history cache group "
        "(3 of its 3 layers are linear_attention): TokenSpeed's KV-event publisher "
        "requires a continuous full-history cache group; pass --kv-events-config to "
        "turn the publisher on anyway"
    ) in caplog.text

    for config in (
        _model_config_of("linear_attention", "linear_attention", nested=True),
        _model_config_of("linear_attention", attribute="cache_layer_types"),
        _model_config_of("linear_attention", "sliding_attention"),
        _model_config_of("linear_attention", "sliding_attention_0"),
        _model_config_of("sliding_attention", "sliding_attention"),
        _model_config_of("sliding_attention_0", "sliding_attention_1"),
    ):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={}, model_config=config) is None
        assert args.kv_events_config is None

    # Without a model config given, the launcher's own is built: State-only
    # stays off, hybrid Full + State turns on.
    monkeypatch.setattr(rust, "_model_config", lambda args: state_only)
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={}) is None and args.kv_events_config is None
    monkeypatch.setattr(rust, "_model_config", lambda args: _model_config_of(*qwen4_layout))
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={}) is not None
    assert json.loads(args.kv_events_config)["enable_kv_cache_events"] is True

    # An explicit configuration and the opt-out never read the model config.
    def never(args):
        raise AssertionError("the model config is not read when no default would apply")

    monkeypatch.setattr(rust, "_model_config", never)
    given = '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5600"}'
    args = FakeServerArgs(kv_events_config=given)
    assert rust.default_kv_events_config(args, environ={}) is None
    assert args.kv_events_config == given
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={rust.KV_EVENTS_ENV: "0"}) is None
    assert args.kv_events_config is None

    # Engine-declared extra full_history and sliding_window labels in
    # _LAYER_TYPE_ATTN_KIND are honored.
    _install_cache_vocabulary(
        monkeypatch,
        layer_kinds={
            "custom_full_attn": "full_history",
            "custom_swa": "sliding_window",
            "linear_attention": "state",
        },
    )
    for config in (
        _model_config_of("custom_full_attn", "linear_attention"),
        _model_config_of("custom_full_attn", "custom_swa"),
    ):
        args = FakeServerArgs()
        assert rust.default_kv_events_config(args, environ={}, model_config=config) is not None
    args = FakeServerArgs()
    assert (
        rust.default_kv_events_config(
            args, environ={}, model_config=_model_config_of("custom_swa", "custom_swa")
        )
        is None
    )
    assert args.kv_events_config is None

    # An engine without the vocabulary has no State/SWA recipes: the publisher
    # is on, and no model config is read for the decision.
    monkeypatch.setitem(
        sys.modules, "tokenspeed.runtime.layers.attention.kv_cache.recipes.spec", None
    )
    args = FakeServerArgs()
    assert rust.default_kv_events_config(args, environ={}) is not None
    assert json.loads(args.kv_events_config)["enable_kv_cache_events"] is True


def test_the_launcher_builds_the_model_config_once_for_the_default_and_the_facts(monkeypatch):
    """The Rust launcher reads the KV-events decision and the model facts off
    one ``ModelConfig``, built on first use and kept on the instance."""
    _install_scheduler_events(
        monkeypatch, per_group=False, module_name="tokenspeed_engine.scheduler"
    )
    monkeypatch.setitem(sys.modules, "tokenspeed_scheduler.tokenspeed_scheduler_ext", None)
    _install_cache_vocabulary(monkeypatch)
    _stub_servicer_module(monkeypatch)
    builds: list[str] = []

    def build_state_only(args):
        builds.append(args.model)
        return _model_config_of("linear_attention", "linear_attention")

    monkeypatch.setattr(rust, "_model_config", build_state_only)
    launcher = rust.TokenSpeedLauncher()
    args = FakeServerArgs()
    assert launcher.kv_events_default(args) is None and args.kv_events_config is None
    facts = launcher.facts(args)
    assert facts["model_path"] == "org/m" and facts["kv_events_endpoint"] == ""
    assert builds == ["org/m"]
    # A hybrid Full + State model under a fresh launcher: on, at a free port,
    # and the facts carry the endpoint the relay dials.
    monkeypatch.setattr(
        rust, "_model_config", lambda args: _model_config_of("linear_attention", "full_attention")
    )
    launcher = rust.TokenSpeedLauncher()
    args = FakeServerArgs()
    assert launcher.kv_events_default(args) == args.kv_events_config
    assert (
        launcher.facts(args)["kv_events_endpoint"] == json.loads(args.kv_events_config)["endpoint"]
    )


def test_the_facts_say_why_the_default_left_the_publisher_off(monkeypatch, caplog):
    """A launcher whose engine cannot serve the publisher for the model writes
    the line it logged into the server args (``kv_events_left_off``), where
    the Rust servicer reads what it refuses ``SubscribeKvEvents`` with. A
    publisher that is on, or off by an explicit configuration or the opt-out,
    writes none."""
    _install_scheduler_events(
        monkeypatch, per_group=False, module_name="tokenspeed_engine.scheduler"
    )
    monkeypatch.setitem(sys.modules, "tokenspeed_scheduler.tokenspeed_scheduler_ext", None)
    _install_cache_vocabulary(monkeypatch)
    _stub_servicer_module(monkeypatch)
    state_only = _model_config_of("linear_attention", "sliding_attention")
    monkeypatch.setattr(rust, "_model_config", lambda args: state_only)

    def server_args_of(args):
        launcher = rust.TokenSpeedLauncher()
        launcher.kv_events_default(args)
        return json.loads(launcher.facts(args)["server_args_json"])

    with caplog.at_level(logging.INFO, logger=rust_lifecycle.logger.name):
        left_off = server_args_of(FakeServerArgs())["kv_events_left_off"]
    assert left_off.startswith(
        "KV event publishing left off: org/m has no full-history cache group "
    )
    assert left_off.endswith("; pass --kv-events-config to turn the publisher on anyway")
    assert left_off in caplog.text

    given = '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5600"}'
    assert "kv_events_left_off" not in server_args_of(FakeServerArgs(kv_events_config=given))
    monkeypatch.setenv(rust.KV_EVENTS_ENV, "0")
    assert "kv_events_left_off" not in server_args_of(FakeServerArgs())
    monkeypatch.delenv(rust.KV_EVENTS_ENV)
    monkeypatch.setattr(
        rust, "_model_config", lambda args: _model_config_of("linear_attention", "full_attention")
    )
    assert "kv_events_left_off" not in server_args_of(FakeServerArgs())


@pytest.fixture
def restore_fault_signals():
    """The rank launch installs SIGUSR1/SIGQUIT handlers in this process; put
    the previous dispositions back."""
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGUSR1, signal.SIGQUIT)}
    yield
    for sig, handler in previous.items():
        signal.signal(sig, handler if handler is not None else signal.SIG_DFL)


class _FakeRankProcess:
    """`multiprocessing.Process` as `launch_scheduler_ranks` uses it: records
    the target, the arguments and the process that started it; reports ready
    on the pipe it was given, as the scheduler entry point does once the
    model is loaded."""

    started: list[_FakeRankProcess] = []

    def __init__(self, *, target, args, name):
        self.target, self.args, self.name = target, args, name
        self.pid = 2000 + len(_FakeRankProcess.started)
        self.exitcode: int | None = None
        self.events: list[str] = []
        self.started_in: int | None = None
        _FakeRankProcess.started.append(self)

    report: dict | None = None  # what `start` sends; the ready report by default

    def start(self) -> None:
        self.started_in = os.getpid()
        self.handlers_in_at_start = callable(signal.getsignal(signal.SIGUSR1)) and callable(
            signal.getsignal(signal.SIGQUIT)
        )
        self.args[2].send(self.report or {"status": "ready", "pid": self.pid})

    def is_alive(self) -> bool:
        return self.exitcode is None

    def terminate(self) -> None:
        self.events.append("terminate")
        self.exitcode = -signal.SIGTERM

    def kill(self) -> None:
        self.events.append("kill")
        self.exitcode = -signal.SIGKILL

    def join(self, timeout=None) -> None:
        self.events.append("join")


class _FakePipeEnd:
    def __init__(self, queue: list):
        self._queue = queue
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def send(self, report) -> None:
        self._queue.append(report)

    def poll(self, timeout=None) -> bool:
        return bool(self._queue)

    def recv(self):
        return self._queue.pop(0)


def _fake_pipe(duplex=True):
    queue: list = []
    return _FakePipeEnd(queue), _FakePipeEnd(queue)


def _stub_rank_launch(monkeypatch, *, ranks: int = 2, missing: str | None = None) -> dict:
    """Stub what `launch_scheduler_ranks` takes from TokenSpeed's launcher
    module (the preparation calls recorded in order) and the `multiprocessing`
    pieces it spawns the ranks with. `missing` drops one entry point, as an
    engine without it would."""
    recorded: dict = {"calls": []}
    port_args = SimpleNamespace(name="port-args")

    def run_event_loop(*_args, **_kwargs):
        raise AssertionError("the rank entry point runs in the ranks, not here")

    def run_data_parallel_controller_process(*_args, **_kwargs):
        raise AssertionError("the controller entry point runs in the controller, not here")

    class PortArgs:
        @staticmethod
        def init_new(server_args):
            recorded["calls"].append("port_args")
            return port_args

    class MemorySaver:
        @classmethod
        def create(cls, enable):
            recorded["memory_saver_enable"] = enable
            return cls()

        @contextlib.contextmanager
        def configure_subprocess(self):
            recorded["calls"].append("memory_saver")
            yield

    def prepare_model_and_tokenizer(model, tokenizer):
        recorded["calls"].append("prepare_model_and_tokenizer")
        return f"/local/{model}", f"/local/{tokenizer or model}"

    attrs = dict(
        _set_envs_and_config=lambda args: recorded["calls"].append("set_envs_and_config"),
        _scheduler_ranks=lambda args: range(ranks),
        run_event_loop=run_event_loop,
        run_data_parallel_controller_process=run_data_parallel_controller_process,
        prepare_model_and_tokenizer=prepare_model_and_tokenizer,
        configure_logger=lambda args: recorded["calls"].append("configure_logger"),
        PortArgs=PortArgs,
        TorchMemorySaverAdapter=MemorySaver,
    )
    if missing:
        del attrs[missing]
    _install(monkeypatch, "tokenspeed.runtime.entrypoints.engine", **attrs)
    monkeypatch.setattr(_FakeRankProcess, "started", [])
    monkeypatch.setattr(rust.multiprocessing, "Process", _FakeRankProcess)
    monkeypatch.setattr(rust.multiprocessing, "Pipe", _fake_pipe)
    # TokenSpeed's own setup sets the spawn method; the launcher's guard
    # reads it and must not switch this test process over.
    recorded["start_method_calls"] = []
    monkeypatch.setattr(
        rust_lifecycle.multiprocessing, "get_start_method", lambda allow_none=False: "spawn"
    )
    monkeypatch.setattr(
        rust_lifecycle.multiprocessing,
        "set_start_method",
        lambda method, force=False: recorded["start_method_calls"].append((method, force)),
    )
    recorded["attrs"] = attrs
    recorded["port_args"] = port_args
    return recorded


def _wait_until(condition, what: str, deadline_secs: float = 5.0) -> None:
    deadline = time.monotonic() + deadline_secs
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)


def test_launch_scheduler_ranks_starts_them_from_this_process_as_the_headless_launcher_does(
    monkeypatch, caplog, restore_fault_signals
):
    """smg-lab#181: one process per rank of this node, on TokenSpeed's own
    scheduler entry point with per-rank server args, started from the
    servicer process the way `launch_scheduler_headless` starts them; no
    `multiprocessing` child runs a launcher. The ready reports are drained on
    a thread, and a rank's failure signal ends the group rather than this
    process."""
    recorded = _stub_rank_launch(monkeypatch, ranks=2)
    monkeypatch.setattr(
        rust.multiprocessing,
        "get_context",
        lambda method: pytest.fail(f"a {method} launcher child was started"),
    )
    headless = rust.headless_server_args(FakeServerArgs(), handshake_port=24321)

    with caplog.at_level("INFO"):
        engine = rust.launch_scheduler_ranks(headless)

    assert isinstance(engine, rust_lifecycle.EngineProcessGroup)
    assert recorded["calls"] == [
        "configure_logger",
        "set_envs_and_config",
        "port_args",
        "prepare_model_and_tokenizer",
        "memory_saver",
        "memory_saver",
    ]
    assert recorded["memory_saver_enable"] is False
    assert headless.model == "/local/org/m" and headless.tokenizer == "/local/org/m"
    processes = _FakeRankProcess.started
    assert len(processes) == 2
    for rank, process in enumerate(processes):
        assert process.started_in == os.getpid()
        assert process.target is recorded["attrs"]["run_event_loop"]
        assert process.name == f"smg-scheduler-rank-{rank}"
        rank_args, port_args, _writer = process.args
        assert port_args is recorded["port_args"]
        assert rank_args is not headless and rank_args.mapping is not headless.mapping
        assert rank_args.mapping.rank == rank
        assert rank_args.data_parallel_rpc_port == 24321 and rank_args.zmq_msgpack is True
    assert headless.mapping.rank is None  # the servicer's own copy is untouched
    assert engine.pids == [2000, 2001] and engine.pid == 2000 and engine.poll() is None
    _wait_until(
        lambda: "TokenSpeed scheduler: 2 scheduler process(es) ready" in caplog.text,
        "the ready log line never appeared",
    )
    assert "Started 2 scheduler rank process(es) from the servicer process: pids 2000, 2001" in (
        caplog.text
    )
    assert callable(signal.getsignal(signal.SIGUSR1)) and callable(signal.getsignal(signal.SIGQUIT))


def test_launch_scheduler_ranks_starts_the_data_parallel_controller_for_attention_dp(
    monkeypatch, restore_fault_signals
):
    """With attention data parallelism the controller is the one process this
    node starts (it spawns the ranks), as in TokenSpeed's own launcher."""
    recorded = _stub_rank_launch(monkeypatch)
    args = FakeServerArgs(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2, has_dp=True), rank=None)
    )
    headless = rust.headless_server_args(args, handshake_port=24321)

    engine = rust.launch_scheduler_ranks(headless)

    (controller,) = _FakeRankProcess.started
    assert controller.started_in == os.getpid()
    assert controller.target is recorded["attrs"]["run_data_parallel_controller_process"]
    assert controller.name == "smg-scheduler-dp-controller"
    assert controller.args[0] is headless and controller.args[1] is recorded["port_args"]
    assert "memory_saver" not in recorded["calls"]
    assert engine.pids == [2000] and engine.poll() is None


def test_a_failing_rank_ends_the_group_through_its_signal_not_the_servicer(
    monkeypatch, caplog, restore_fault_signals
):
    """A rank that hits an exception sends its parent SIGUSR1 and exits on its
    own terms (TokenSpeed's own launch-phase SIGQUIT handler would kill the
    whole tree): the group reports exit code 1 and the other rank is
    terminated; the servicer process goes on to drain through its lifecycle."""
    _stub_rank_launch(monkeypatch)
    engine = rust.launch_scheduler_ranks(
        rust.headless_server_args(FakeServerArgs(), handshake_port=1)
    )

    with caplog.at_level("ERROR"):
        signal.raise_signal(signal.SIGUSR1)

    assert engine.poll() == 1
    assert [process.events[0] for process in _FakeRankProcess.started] == ["terminate", "terminate"]
    assert "TokenSpeed scheduler: a scheduler process signalled a failure (signal 10)" in (
        caplog.text
    )


def test_launch_scheduler_ranks_keeps_the_spawned_launcher_without_the_engines_entry_points(
    monkeypatch, caplog
):
    """An engine whose launcher module lacks one of the internals this launch
    uses still runs: through its own headless launcher in a spawned process,
    with the reason logged."""
    recorded = _stub_rank_launch(monkeypatch, missing="_scheduler_ranks")
    fallback = object()
    launched: list = []

    def fake_launch(headless):
        launched.append(headless)
        return fallback

    monkeypatch.setattr(rust, "launch_headless_scheduler", fake_launch)
    headless = rust.headless_server_args(FakeServerArgs(), handshake_port=1)
    with caplog.at_level("WARNING", logger=rust.logger.name):
        assert rust.launch_scheduler_ranks(headless) is fallback
    assert launched == [headless] and _FakeRankProcess.started == [] and recorded["calls"] == []
    assert "left to TokenSpeed's headless launcher in a spawned process" in caplog.text
    assert "_scheduler_ranks" in caplog.text


def test_launch_scheduler_ranks_off_the_main_thread_keeps_the_spawned_launcher(monkeypatch):
    """Where no signal handler can be installed, the spawned headless launcher
    (with a supervisor of its own) still serves."""
    recorded = _stub_rank_launch(monkeypatch)
    fallback = object()
    launched: list = []
    monkeypatch.setattr(
        rust, "launch_headless_scheduler", lambda headless: launched.append(headless) or fallback
    )
    headless = rust.headless_server_args(FakeServerArgs(), handshake_port=1)
    result: dict = {}
    thread = threading.Thread(
        target=lambda: result.update(engine=rust.launch_scheduler_ranks(headless))
    )
    thread.start()
    thread.join(5)
    assert result["engine"] is fallback and launched == [headless]
    assert _FakeRankProcess.started == [] and recorded["calls"] == []


def test_serve_rust_starts_the_scheduler_ranks_from_this_process(
    monkeypatch, tmp_path, restore_fault_signals
):
    """smg-lab#181 end to end: `serve_rust` binds the server, then starts the
    ranks in this process on the headless server args aimed at the server's
    handshake port; the supervisor gets the ranks' handle."""
    recorded = _stub_rank_launch(monkeypatch)
    created: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.address = kwargs["bind_address"]

    _install(
        monkeypatch,
        "smg.servicer",
        TokenSpeedGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    monkeypatch.setattr(rust.multiprocessing, "get_context", lambda method: pytest.fail(method))
    monkeypatch.setattr(rust, "_model_config", lambda args: SimpleNamespace(hf_config=None))
    monkeypatch.setattr(
        rust, "model_facts", lambda args, model_config=None: {"model_path": args.model}
    )
    monkeypatch.setattr(
        rust,
        "server_facts",
        lambda args, **_: {"server_args_json": "{}", "data_parallel_size": 1},
    )
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda args: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.delenv("SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT", raising=False)
    supervised: dict = {}

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        supervised["server"], supervised["engine"] = server, engine
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    args = FakeServerArgs(port=50123)

    assert asyncio.run(rust.serve_rust(args)) == 0

    engine = supervised["engine"]
    assert isinstance(engine, rust_lifecycle.EngineProcessGroup) and engine.pids == [2000, 2001]
    assert created["handshake_address"] == "tcp://127.0.0.1:24321"
    for process in _FakeRankProcess.started:
        assert process.started_in == os.getpid()
        rank_args = process.args[0]
        assert rank_args.data_parallel_rpc_port == 24321 and rank_args.zmq_msgpack is True
        assert rank_args.skip_tokenizer_init is True
    assert args.zmq_msgpack is False and recorded["calls"][0] == "configure_logger"
    assert isinstance(supervised["server"], FakeServer)


def test_serve_rust_wires_the_server_the_scheduler_and_the_supervisor(monkeypatch, tmp_path):
    """The Rust server binds the launcher's host:port, the scheduler is
    launched headless against the handshake port, both are supervised."""
    recorded: dict = {}

    class FakeServer:
        def __init__(self, bind_address, ipc_base_url, handshake_address, **kwargs):
            recorded["server"] = dict(
                bind_address=bind_address,
                ipc_base_url=ipc_base_url,
                handshake_address=handshake_address,
                **kwargs,
            )
            self.address = bind_address

    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust, "_model_config", lambda args: SimpleNamespace(hf_config=None))
    monkeypatch.setattr(
        rust, "model_facts", lambda args, model_config=None: {"model_path": args.model}
    )
    monkeypatch.setattr(
        rust,
        "server_facts",
        lambda args, **_: {"server_args_json": "{}", "data_parallel_size": 2},
    )
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda args: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))

    def fake_launch(headless):
        recorded["headless"] = headless
        return "engine-handle"

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        recorded["supervised"] = (server, engine, drain_secs)
        return 0

    monkeypatch.setattr(rust, "launch_scheduler_ranks", fake_launch)
    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    monkeypatch.delenv("SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT", raising=False)
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DRAIN_SECS", "1.5")
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_STARTUP_TIMEOUT_SECS", "42")
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_STARTUP_CEILING_SECS", "0")
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_SILENCE_TIMEOUT_SECS", "900")
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_PREFILL_TOKENS_PER_SEC", "1000")

    assert asyncio.run(rust.serve_rust(FakeServerArgs(port=50123))) == 0

    server = recorded["server"]
    assert server["bind_address"] == "127.0.0.1:50123"
    assert server["handshake_address"] == "tcp://127.0.0.1:24321"
    assert server["ipc_base_url"].startswith(f"ipc://{tmp_path / 'sockets'}/tokenspeed-servicer-")
    assert server["engine_count"] == 2
    assert server["tokenizer_dir"] == str(tmp_path)
    assert server["engine_startup_timeout_secs"] == 42.0
    assert server["engine_startup_ceiling_secs"] == 0.0  # 0 lifts the ceiling
    assert server["engine_silence_timeout_secs"] == 900.0
    assert server["engine_prefill_tokens_per_sec"] == 1000
    assert server["model_path"] == "org/m"
    headless = recorded["headless"]
    assert headless.zmq_msgpack is True and headless.skip_tokenizer_init is True
    # No --kv-events-config was given: the headless scheduler publishes and
    # serves replay at distinct free ports of this host.
    published = json.loads(headless.kv_events_config)
    expected = {"enable_kv_cache_events": True, "publisher": "zmq"}
    assert published == {
        **expected,
        "endpoint": published["endpoint"],
        "replay_endpoint": published["replay_endpoint"],
    }
    assert published["endpoint"].startswith("tcp://*:") and published["endpoint"] != "tcp://*:5557"
    assert (
        published["replay_endpoint"].startswith("tcp://*:")
        and published["replay_endpoint"] != published["endpoint"]
    )
    assert headless.data_parallel_rpc_port == 24321
    supervised_server, engine, drain_secs = recorded["supervised"]
    assert isinstance(supervised_server, FakeServer)
    assert engine == "engine-handle"
    assert drain_secs == 1.5


def _run_serve_rust(monkeypatch, tmp_path) -> dict:
    """``serve_rust`` against a recording fake server with the launcher's own
    fact producers (over a fake model config and the stub servicer module), the
    scheduler launch and the supervisor stubbed; the keywords the server was
    constructed with."""
    created: dict = {}
    recorded: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.address = kwargs["bind_address"]
            self.serving: list[bool] = []
            self.ready: list[bool] = []
            recorded["server"] = self

        def set_serving(self, serving: bool) -> None:
            self.serving.append(serving)

        def set_ready(self, ready: bool) -> None:
            self.ready.append(ready)

    _install_fake_servicer(monkeypatch, FakeServer)
    _stub_servicer_module(monkeypatch)
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            eos_token_id=2, model_type="qwen3", architectures=["Qwen3ForCausalLM"]
        ),
        context_len=8192,
        vocab_size=151936,
        dtype="torch.bfloat16",
        is_multimodal=False,
    )
    monkeypatch.setattr(rust, "_model_config", lambda args: model_config)
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda args: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setattr(rust, "launch_scheduler_ranks", lambda headless, **_: "engine-handle")

    async def fake_supervise(server, engine, *, drain_secs, **kwargs):
        recorded["supervise_kwargs"] = kwargs
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    monkeypatch.delenv("SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT", raising=False)
    assert asyncio.run(rust.serve_rust(FakeServerArgs(port=50123))) == 0
    _run_serve_rust.recorded = recorded
    return created


class _FakeBootstrapServer:
    """The engine's KV bootstrap server as the launcher drives it: built on a
    port (which starts it), closed once."""

    built: list[_FakeBootstrapServer] = []

    def __init__(self, port: int) -> None:
        self.port = port
        self.closed = 0
        _FakeBootstrapServer.built.append(self)

    def close(self) -> None:
        self.closed += 1


def _install_fake_pd_utils(monkeypatch, *, hands_out_bootstrap_server: bool = True) -> dict:
    """``tokenspeed.runtime.pd.utils`` as the launcher reads it: the transfer
    backend enum and, on an engine before its Rust control plane, the
    class-type enum and the registry that hands out the bootstrap server
    class (an engine since then has neither: its headless launcher hosts the
    server itself); records what was asked for."""
    import enum

    asked: dict = {}

    class TransferBackend(enum.Enum):
        MOONCAKE = "mooncake"

    class KVClassType(enum.Enum):
        MANAGER_PREFILL = "manager_prefill"
        BOOTSTRAP_SERVER = "bootstrap_server"

    def get_kv_class(backend, class_type):
        asked["backend"], asked["class_type"] = backend, class_type
        assert class_type is KVClassType.BOOTSTRAP_SERVER
        return _FakeBootstrapServer

    registry = (
        {"KVClassType": KVClassType, "get_kv_class": get_kv_class}
        if hands_out_bootstrap_server
        else {}
    )
    _install(
        monkeypatch, "tokenspeed.runtime.pd.utils", TransferBackend=TransferBackend, **registry
    )
    _FakeBootstrapServer.built = []
    return asked


def _serve_rust_role(monkeypatch, tmp_path, caplog, mode: str, *, in_process: bool = True) -> dict:
    """``serve_rust`` for a launch in disaggregation ``mode`` against the
    recording fakes: when the ranks were launched relative to the bootstrap
    server, and the supervisor's end. With ``in_process`` the rank launch is
    a fake standing for the start from this process; without it the real
    launch runs and, on an engine without the in-process entry points, goes
    to the (faked) spawned headless launcher."""
    recorded: dict = {"launched_with_servers": None}

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]

        def set_ready(self, ready: bool) -> None:
            pass

    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust, "_model_config", lambda args: SimpleNamespace(hf_config=None))
    monkeypatch.setattr(
        rust, "model_facts", lambda args, model_config=None: {"model_path": args.model}
    )
    monkeypatch.setattr(
        rust,
        "server_facts",
        lambda args, **_: {"server_args_json": "{}", "data_parallel_size": 1},
    )
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda args: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.delenv("SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT", raising=False)

    def record_launch(headless):
        # The ranks register with the bootstrap server when they start: what
        # is up at the launch is what they find, whichever way they start.
        recorded["launched_with_servers"] = [
            (server.port, server.closed) for server in _FakeBootstrapServer.built
        ]
        return "engine-handle"

    async def fake_supervise(server, engine, *, drain_secs, **kwargs):
        recorded["supervised"] = engine
        return 0

    if in_process:
        monkeypatch.setattr(rust, "launch_scheduler_ranks", record_launch)
    else:
        monkeypatch.setattr(rust, "launch_headless_scheduler", record_launch)
    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    with caplog.at_level("INFO", logger=rust.logger.name):
        recorded["exit"] = asyncio.run(
            rust.serve_rust(FakeServerArgs(port=50123, disaggregation_mode=mode))
        )
    return recorded


def test_a_prefill_launch_starts_the_engines_kv_bootstrap_server_before_the_ranks(
    monkeypatch, tmp_path, caplog
):
    """The prefill side hosts the rendezvous the decode side discovers its KV
    at. The engine's frontend starts it on the Python path; here the
    launcher starts the same class, through the engine's registry for the
    transfer backend, on the configured port, before the ranks (each
    registers with it once), logs it, and closes it when it ends."""
    asked = _install_fake_pd_utils(monkeypatch)
    recorded = _serve_rust_role(monkeypatch, tmp_path, caplog, "prefill")
    assert recorded["exit"] == 0 and recorded["supervised"] == "engine-handle"
    assert recorded["launched_with_servers"] == [(8998, 0)]
    assert asked["backend"].value == "mooncake"
    assert asked["class_type"].value == "bootstrap_server"
    (server,) = _FakeBootstrapServer.built
    assert server.closed == 1
    assert (
        "Bootstrap server started for disaggregation mode on port 8998 (mooncake transfer)"
        in caplog.text
    )


@pytest.mark.parametrize("mode", ["null", "decode"])
def test_a_decode_or_aggregated_launch_starts_no_bootstrap_server(
    monkeypatch, tmp_path, caplog, mode
):
    """Only the prefill side hosts the rendezvous: the other roles start
    nothing and never reach for the engine's PD registry."""
    _install_fake_pd_utils(monkeypatch)
    recorded = _serve_rust_role(monkeypatch, tmp_path, caplog, mode)
    assert recorded["exit"] == 0
    assert recorded["launched_with_servers"] == []
    assert _FakeBootstrapServer.built == []
    assert "Bootstrap server started" not in caplog.text


@pytest.mark.parametrize(
    "missing",
    [None, "run_event_loop"],
    ids=["every in-process entry point present", "one entry point missing"],
)
def test_a_prefill_launch_on_an_engine_whose_launcher_hosts_the_bootstrap_server_is_left_to_it(
    monkeypatch, tmp_path, caplog, missing
):
    """Since the engine's Rust control plane its headless launcher brings the
    prefill side's bootstrap server up itself, and its PD registry no longer
    hands the server class out. A prefill launch on such an engine is left to
    that launcher whatever entry points the engine has: ranks started from
    this process would have no server to register with (the engine of today
    lacks an entry point as well; one with every entry point is the launcher
    follow-up's case). The servicer starts none and says so: no rank starts
    here, no preparation call runs, the port is bound once."""
    launch = _stub_rank_launch(monkeypatch, missing=missing)
    asked = _install_fake_pd_utils(monkeypatch, hands_out_bootstrap_server=False)
    recorded = _serve_rust_role(monkeypatch, tmp_path, caplog, "prefill", in_process=False)
    assert recorded["exit"] == 0 and recorded["supervised"] == "engine-handle"
    assert recorded["launched_with_servers"] == [] and _FakeBootstrapServer.built == []
    assert asked == {} and _FakeRankProcess.started == [] and launch["calls"] == []
    assert "Bootstrap server started" not in caplog.text
    assert (
        "left to TokenSpeed's headless launcher in a spawned process (it hosts the prefill "
        "side's KV bootstrap server)" in caplog.text
    )


def test_a_prefill_launch_left_to_an_older_engines_launcher_hosts_the_bootstrap_server_here(
    monkeypatch, tmp_path, caplog
):
    """An engine before its Rust control plane may lack an in-process entry
    point as well (the one of 2026-10-06 has no ``_scheduler_ranks``), so its
    ranks are left to its spawned headless launcher, which starts no
    bootstrap server (that engine's frontend did). Its registry hands the
    class out, so the servicer hosts the server here, up before the spawned
    launch, and closes it at the end: the ownership follows the engine, not
    the launch path."""
    _stub_rank_launch(monkeypatch, missing="_scheduler_ranks")
    asked = _install_fake_pd_utils(monkeypatch)
    recorded = _serve_rust_role(monkeypatch, tmp_path, caplog, "prefill", in_process=False)
    assert recorded["exit"] == 0 and recorded["supervised"] == "engine-handle"
    assert recorded["launched_with_servers"] == [(8998, 0)]
    assert asked["class_type"].value == "bootstrap_server"
    (server,) = _FakeBootstrapServer.built
    assert server.closed == 1
    assert (
        "Bootstrap server started for disaggregation mode on port 8998 (mooncake transfer)"
        in caplog.text
    )
    assert "left to TokenSpeed's headless launcher in a spawned process" in caplog.text


def test_an_encode_launch_runs_on_the_rust_path_with_its_rendezvous_fact(launcher, monkeypatch):
    """The EPD encode role runs on the Rust path: the launch is not refused,
    the facts carry the worker's own rendezvous address (the host every
    encode request names, read the engine's way, next to the bootstrap port
    the server args already carry) for the encode role only, and the
    KV-events default stays off for it (a vision tower has no KV cache to
    publish from), as the Python server leaves it."""
    _stub_servicer_module(monkeypatch)
    monkeypatch.setattr(rust, "encode_bootstrap_host", lambda args: "10.0.0.9")
    encode = FakeServerArgs(disaggregation_mode="encode", disaggregation_bootstrap_port=8998)
    facts = rust.server_facts(encode)
    args = json.loads(facts["server_args_json"])
    assert args["encode_bootstrap_host"] == "10.0.0.9"
    assert args["disaggregation_bootstrap_port"] == 8998
    for mode in ("null", "prefill", "decode"):
        other = json.loads(
            rust.server_facts(FakeServerArgs(disaggregation_mode=mode))["server_args_json"]
        )
        assert "encode_bootstrap_host" not in other
    assert rust.TokenSpeedLauncher().kv_events_default(encode) is None

    module, calls = launcher
    served = {}

    async def fake_serve_rust(server_args):
        served["mode"] = server_args.disaggregation_mode
        return 0

    monkeypatch.setattr(module, "serve_rust", fake_serve_rust)
    with pytest.raises(SystemExit) as raised:
        module.main(
            ["--servicer-impl", "rust", "--model", "org/m", "--disaggregation-mode", "encode"]
        )
    assert raised.value.code == 0 and served == {"mode": "encode"}


def test_the_rendezvous_host_is_the_engines_reading_or_empty(monkeypatch):
    """The host is the engine's own reading (``get_local_ip_by_remote``); a
    helper that yields nothing, or an engine that cannot be imported, gives
    an empty host, which the Rust servicer refuses by name (never the
    launch's ``--host``, an unspecified address no peer can reach)."""
    import sys
    import types

    network = types.ModuleType("tokenspeed.runtime.utils.network")
    network.get_local_ip_by_remote = lambda: "192.0.2.7"
    monkeypatch.setitem(sys.modules, "tokenspeed.runtime.utils.network", network)
    assert rust.encode_bootstrap_host(FakeServerArgs(host="0.0.0.0")) == "192.0.2.7"
    network.get_local_ip_by_remote = lambda: None
    assert rust.encode_bootstrap_host(FakeServerArgs(host="10.1.2.3")) == ""
    monkeypatch.delitem(sys.modules, "tokenspeed.runtime.utils.network")
    monkeypatch.setitem(sys.modules, "tokenspeed.runtime.utils", None)
    assert rust.encode_bootstrap_host(FakeServerArgs(host="10.1.2.3")) == ""


def test_an_encode_launch_on_an_engine_without_the_encode_wire_is_refused_first(monkeypatch):
    """An engine before the encode request never dials the servicer's
    handshake in the encode role, so the handshake-time refusal is
    unreachable: the capability is read off the installed engine's wire
    module before anything starts and the launch fails by name (a
    configuration error, exit code 2 through ``main``). An engine whose
    encode ranks register over the wire (its wire module builds the encode
    role's READY response; the request type lives in its wire crate) passes,
    as does a wire whose Python side carries the request type itself; the
    other roles pass on either, an installed engine whose wire module does
    not import is refused by name too, and only a missing engine is left to
    the handshake-time check."""
    wire = types.ModuleType("tokenspeed.runtime.engine.zmq_wire")
    monkeypatch.setitem(sys.modules, "tokenspeed.runtime.engine.zmq_wire", wire)
    encode = FakeServerArgs(disaggregation_mode="encode")
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="carries no encode request"):
        rust.refuse_encode_role_without_wire(encode)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="carries no encode request"):
        asyncio.run(rust.serve_rust(encode))
    for mode in ("null", "prefill", "decode"):
        rust.refuse_encode_role_without_wire(FakeServerArgs(disaggregation_mode=mode))
    wire.encode_ready_response = lambda **facts: facts
    rust.refuse_encode_role_without_wire(encode)
    del wire.encode_ready_response
    wire.REQ_TYPE_ENCODE = b"\x03"
    rust.refuse_encode_role_without_wire(encode)
    monkeypatch.delitem(sys.modules, "tokenspeed.runtime.engine.zmq_wire")
    monkeypatch.setitem(sys.modules, "tokenspeed.runtime.engine", None)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="cannot read the EPD encode"):
        rust.refuse_encode_role_without_wire(encode)
    monkeypatch.delitem(sys.modules, "tokenspeed.runtime.engine")

    def no_engine(name):
        raise ModuleNotFoundError("No module named 'tokenspeed'", name="tokenspeed")

    monkeypatch.setattr(importlib, "import_module", no_engine)
    rust.refuse_encode_role_without_wire(encode)


def test_serve_rust_holds_readiness_for_the_planned_warm_up(monkeypatch, tmp_path):
    """With a warm-up planned (the default knob, a generation model whose
    facts carry a vocabulary and a context), the server's readiness is held
    before the scheduler starts (the health-only setter: admission stays open
    for the pass's own requests, never the drain switch) and the supervisor is
    handed the pass, which flips SERVING when it ran; with the knob off,
    neither happens."""
    _run_serve_rust(monkeypatch, tmp_path)
    recorded = _run_serve_rust.recorded
    assert recorded["server"].ready == [False] and recorded["server"].serving == []
    assert callable(recorded["supervise_kwargs"]["warmup"])

    monkeypatch.setenv(rust.WARMUP_ENV, "off")
    _run_serve_rust(monkeypatch, tmp_path)
    recorded = _run_serve_rust.recorded
    assert recorded["server"].ready == [] and recorded["server"].serving == []
    assert "warmup" not in recorded["supervise_kwargs"]
    assert recorded["supervise_kwargs"]["linger_secs"] == rust_lifecycle.DRAIN_LINGER_SECS


def test_serve_rust_refuses_a_warm_up_knob_it_cannot_read_before_the_server_binds(
    monkeypatch, tmp_path
):
    created: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)

    _install_fake_servicer(monkeypatch, FakeServer)
    _stub_servicer_module(monkeypatch)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setenv(rust.WARMUP_ENV, "warm")
    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="SMG_TOKENSPEED_SERVICER_WARMUP='warm'"
    ):
        asyncio.run(rust.serve_rust(FakeServerArgs(port=50123)))
    assert created == {}


def test_the_remainders_knob_is_a_named_configuration_error_where_the_launchers_read_it():
    assert rust.read_remainders_setting({}) == "auto"
    assert rust.read_remainders_setting({rust.REMAINDERS_ENV: " Off "}) == "off"
    assert rust.read_remainders_setting({rust.REMAINDERS_ENV: "1"}) == "on"
    with pytest.raises(
        rust_lifecycle.ServicerConfigError,
        match="SMG_TOKENSPEED_SERVICER_WARMUP_REMAINDERS='sometimes'",
    ):
        rust.read_remainders_setting({rust.REMAINDERS_ENV: "sometimes"})


@pytest.mark.parametrize(
    ("warmup", "role"),
    [(None, "null"), ("off", "null"), (None, "decode")],
    ids=["warm-up on", "warm-up off", "decode role"],
)
def test_serve_rust_refuses_a_remainders_knob_it_cannot_read_before_any_engine_work(
    monkeypatch, tmp_path, warmup, role
):
    """The chunk-remainders knob is read with the launcher's other knobs, so a
    value it does not take refuses the start before the model config is read
    and the server binds, whether or not the warm-up runs and on a
    disaggregation role, which plans none."""
    created: dict = {}
    configs_read: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)

    _install_fake_servicer(monkeypatch, FakeServer)
    _stub_servicer_module(monkeypatch)
    monkeypatch.setattr(rust, "_model_config", lambda args: configs_read.append(args))
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    if warmup is not None:
        monkeypatch.setenv(rust.WARMUP_ENV, warmup)
    monkeypatch.setenv(rust.REMAINDERS_ENV, "sometimes")
    with pytest.raises(
        rust_lifecycle.ServicerConfigError,
        match="SMG_TOKENSPEED_SERVICER_WARMUP_REMAINDERS='sometimes'",
    ):
        asyncio.run(rust.serve_rust(FakeServerArgs(port=50123, disaggregation_mode=role)))
    assert created == {} and configs_read == []


def test_serve_rust_plans_the_chunk_remainders_the_knob_asks_for(monkeypatch, tmp_path, caplog):
    """The setting read with the launcher's knobs reaches the plan: on the
    fake engine's unstated layout, auto keeps the chunk remainders, and off
    plans the rest without them and says the hazard is open."""
    _run_serve_rust(monkeypatch, tmp_path)
    plan = _run_serve_rust.recorded["supervise_kwargs"]["warmup"].args[0]
    assert any(step.kind == "remainder" for step in plan.steps)

    monkeypatch.setenv(rust.REMAINDERS_ENV, "off")
    caplog.set_level(logging.WARNING, logger="smg_grpc_servicer")
    _run_serve_rust(monkeypatch, tmp_path)
    plan = _run_serve_rust.recorded["supervise_kwargs"]["warmup"].args[0]
    assert plan.steps and not any(step.kind == "remainder" for step in plan.steps)
    assert any(
        "no chunk remainders" in r.getMessage()
        and "an unknown number of processes" in r.getMessage()
        for r in caplog.records
    )


def test_serve_rust_defaults_both_startup_bounds(monkeypatch, tmp_path):
    """Without the environment variables the server gets the lifecycle's
    defaults for the silence bound and the ceiling."""
    monkeypatch.delenv(rust.STARTUP_TIMEOUT_SECS_ENV, raising=False)
    monkeypatch.delenv(rust.STARTUP_CEILING_SECS_ENV, raising=False)
    monkeypatch.delenv(rust.SILENCE_TIMEOUT_SECS_ENV, raising=False)
    monkeypatch.delenv(rust.PREFILL_TOKENS_PER_SEC_ENV, raising=False)
    created = _run_serve_rust(monkeypatch, tmp_path)
    assert created["engine_startup_timeout_secs"] == rust.DEFAULT_STARTUP_TIMEOUT_SECS
    assert created["engine_startup_ceiling_secs"] == rust.DEFAULT_STARTUP_CEILING_SECS
    assert created["engine_silence_timeout_secs"] == rust.DEFAULT_SILENCE_TIMEOUT_SECS
    assert created["engine_prefill_tokens_per_sec"] == rust.DEFAULT_PREFILL_TOKENS_PER_SEC


def test_serve_rust_constructs_the_server_with_keywords_the_binding_takes(monkeypatch, tmp_path):
    """The keyword set `serve_rust` hands the Rust server is bound against the
    compiled binding's constructor: a fact or a knob the launcher gains without
    a parameter on the binding fails here, not at the scheduler's start.
    Skipped where the `smg` wheel is not installed."""
    servicer = pytest.importorskip("smg.servicer")
    signature = inspect.signature(servicer.TokenSpeedGrpcServer)
    created = _run_serve_rust(monkeypatch, tmp_path)
    unexpected = sorted(set(created) - set(signature.parameters))
    assert not unexpected, f"keywords the binding's constructor does not take: {unexpected}"
    # The required parameters are all given too; pyo3 refuses the call otherwise.
    signature.bind(**created)


def test_serve_rust_fakes_leave_the_installed_package_untouched(tmp_path):
    """The fakes `_run_serve_rust` installs go under a fake ``smg`` package, so
    the installed one keeps its own ``servicer`` module once the test is over.
    Skipped where the `smg` wheel is not installed."""
    servicer = pytest.importorskip("smg.servicer")
    package = sys.modules["smg"]
    with pytest.MonkeyPatch.context() as monkeypatch:
        _run_serve_rust(monkeypatch, tmp_path)
    assert sys.modules["smg"] is package
    assert package.servicer is servicer


def test_install_undoes_a_fake_under_a_real_package():
    """A fake installed under a real package is undone with the test, the
    attribute on the package like the ``sys.modules`` entry, so a later
    ``from smg_grpc_servicer.tokenspeed import servicer`` gets the real module.
    ``_stub_servicer_module`` and the launcher test's fake ``server`` take this path."""
    from smg_grpc_servicer import tokenspeed as package

    name = "smg_grpc_servicer.tokenspeed.servicer"
    before = (vars(package).get("servicer"), sys.modules.get(name))
    with pytest.MonkeyPatch.context() as monkeypatch:
        fake = _install(monkeypatch, name)
        assert package.servicer is fake and sys.modules[name] is fake
    assert (vars(package).get("servicer"), sys.modules.get(name)) == before


def test_the_fault_handlers_are_in_before_the_first_rank_starts_and_the_pipes_close(
    monkeypatch, restore_fault_signals
):
    """A rank that fails during its start signals its parent at once, so the
    SIGUSR1/SIGQUIT handlers are installed before any rank starts; the
    parent's end of each ready pipe is closed after the start (a rank that
    dies before reporting shows as EOF, and no descriptor pair outlives the
    launch); the start method set by the engine's setup is left alone."""
    recorded = _stub_rank_launch(monkeypatch, ranks=2)

    rust.launch_scheduler_ranks(rust.headless_server_args(FakeServerArgs(), handshake_port=1))

    processes = _FakeRankProcess.started
    assert len(processes) == 2
    assert all(process.handlers_in_at_start for process in processes)
    assert all(process.args[2].closed for process in processes)
    assert recorded["start_method_calls"] == []


def test_a_rank_that_reports_a_failed_start_ends_the_group(
    monkeypatch, caplog, restore_fault_signals
):
    """A report that is not `ready` (a rank that failed to load and stays up)
    is a fault of the group: its poll turns 1 and the other rank is
    terminated, so the servicer drains and exits instead of supervising a
    scheduler that never came up."""
    _stub_rank_launch(monkeypatch, ranks=2)
    monkeypatch.setattr(_FakeRankProcess, "report", {"status": "error", "message": "no model"})

    with caplog.at_level("ERROR"):
        engine = rust.launch_scheduler_ranks(
            rust.headless_server_args(FakeServerArgs(), handshake_port=1)
        )
        _wait_until(lambda: engine.poll() == 1, "the failed start never ended the group")

    assert [process.events[0] for process in _FakeRankProcess.started] == ["terminate", "terminate"]
    assert "TokenSpeed scheduler: the scheduler processes did not start" in caplog.text


def test_the_spawn_start_method_is_forced_when_the_engines_setup_left_it_unset(
    monkeypatch, restore_fault_signals
):
    recorded = _stub_rank_launch(monkeypatch, ranks=1)
    monkeypatch.setattr(
        rust_lifecycle.multiprocessing, "get_start_method", lambda allow_none=False: None
    )

    rust.launch_scheduler_ranks(rust.headless_server_args(FakeServerArgs(), handshake_port=1))

    assert recorded["start_method_calls"] == [("spawn", True)]


# ── the knobs are validated before the bind (smg-lab #292) ─────────────────────


@pytest.mark.parametrize(
    "name, value, text",
    [
        ("SMG_TOKENSPEED_SERVICER_DRAIN_SECS", "abc", "is not a number"),
        ("SMG_TOKENSPEED_SERVICER_DRAIN_SECS", "-5", "must be at least 0"),
        ("SMG_TOKENSPEED_SERVICER_STARTUP_TIMEOUT_SECS", "abc", "is not a number"),
        ("SMG_TOKENSPEED_SERVICER_STARTUP_TIMEOUT_SECS", "-1", "must be greater than 0"),
        ("SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT", "70000", "must be between 1 and 65535"),
        ("SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT", "abc", "is not a port number"),
    ],
)
def test_serve_rust_refuses_a_bad_knob_before_the_server_binds(
    monkeypatch, tmp_path, name, value, text
):
    """smg-lab #292: every knob is read and validated first; a value the
    servicer cannot use is a named error before any engine work, before the
    server is constructed (and so before the port is bound), and before the
    scheduler ranks start. The drain was read only once the engine ran."""
    created: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)

    _install_fake_servicer(monkeypatch, FakeServer)
    _stub_servicer_module(monkeypatch)

    def no_engine_work(*_args, **_kwargs):
        raise AssertionError("no engine work before the knobs are validated")

    monkeypatch.setattr(rust, "model_facts", no_engine_work)
    monkeypatch.setattr(rust, "server_facts", no_engine_work)
    monkeypatch.setattr(rust, "launch_scheduler_ranks", no_engine_work)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setenv(name, value)

    with pytest.raises(rust_lifecycle.ServicerConfigError, match=f"{name}='{value}' {text}"):
        asyncio.run(rust.serve_rust(FakeServerArgs(port=50123)))
    assert created == {}


def test_serve_rust_refuses_a_socket_dir_that_is_a_file_before_the_server_binds(
    monkeypatch, tmp_path
):
    created: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)

    _install_fake_servicer(monkeypatch, FakeServer)
    _stub_servicer_module(monkeypatch)
    a_file = tmp_path / "a-file"
    a_file.write_text("not a directory")
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(a_file))

    with pytest.raises(rust_lifecycle.ServicerConfigError, match="SMG_ZMQ_SOCKET_DIR=.*not a dir"):
        asyncio.run(rust.serve_rust(FakeServerArgs(port=50123)))
    assert created == {}


def test_the_launcher_answers_a_configuration_error_with_exit_code_2(launcher, monkeypatch, caplog):
    """smg-lab #292: a knob the servicer cannot use ends the launcher with one
    ERROR line naming it and exit code 2, not a traceback."""
    module, calls = launcher
    caplog.set_level(logging.ERROR)
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_IMPL", "bogus")
    with pytest.raises(SystemExit) as raised:
        module.main(["--model", "org/m"])
    assert raised.value.code == 2 and calls["served"] is None
    assert "SMG_TOKENSPEED_SERVICER_IMPL must be one of" in caplog.text

    async def failing_serve_rust(server_args):
        raise rust_lifecycle.ServicerConfigError(
            "SMG_TOKENSPEED_SERVICER_DRAIN_SECS='abc' is not a number"
        )

    monkeypatch.setattr(module, "serve_rust", failing_serve_rust)
    with pytest.raises(SystemExit) as raised:
        module.main(["--servicer-impl", "rust", "--model", "org/m"])
    assert raised.value.code == 2
    assert "SMG_TOKENSPEED_SERVICER_DRAIN_SECS='abc' is not a number" in caplog.text


def test_a_launch_that_fails_stops_the_already_bound_server(monkeypatch, tmp_path):
    """The server owns the port and a runtime thread: a scheduler launch that
    raises must not leave them to the process exit (what the vLLM launcher
    does), and nothing is supervised."""
    events: list[str] = []

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]

        def set_serving(self, serving: bool) -> None:
            events.append(f"serving:{serving}")

        def stop(self, timeout: float) -> None:
            events.append(f"stop:{timeout}")

    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust, "_model_config", lambda args: SimpleNamespace(hf_config=None))
    monkeypatch.setattr(
        rust, "model_facts", lambda args, model_config=None: {"model_path": args.model}
    )
    monkeypatch.setattr(
        rust,
        "server_facts",
        lambda args, **_: {"server_args_json": "{}", "data_parallel_size": 1},
    )
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda args: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.delenv("SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT", raising=False)

    def failing_launch(headless, **_kwargs):
        raise RuntimeError("scheduler would not start")

    async def never_supervise(*_args, **_kwargs):
        pytest.fail("a failed launch was supervised")

    monkeypatch.setattr(rust, "launch_scheduler_ranks", failing_launch)
    monkeypatch.setattr(rust_lifecycle, "supervise", never_supervise)
    with pytest.raises(RuntimeError, match="scheduler would not start"):
        asyncio.run(rust.serve_rust(FakeServerArgs(port=50123)))
    assert events == ["serving:False", "stop:5.0"]


def test_model_facts_carry_the_engines_constrained_decoding_policy(monkeypatch):
    """The Rust servicer reports the engine's declared constrained-decoding
    policy as the Python servicer reads it: off the server args, else the
    model config, which the launcher's model facts hold; neither declaring
    one leaves the field empty, and the server facts never carry it."""
    _stub_servicer_module(monkeypatch)
    text = SimpleNamespace(
        hf_config=SimpleNamespace(eos_token_id=2, model_type="qwen3", architectures=["Q"]),
        context_len=4096,
        vocab_size=100,
        dtype="torch.float16",
        is_multimodal=False,
    )
    assert rust.model_facts(FakeServerArgs(), model_config=text)["constrained_decoding"] == ""
    declared = SimpleNamespace(constrained_decoding="ALWAYS", **vars(text))
    assert rust.model_facts(FakeServerArgs(), model_config=declared)["constrained_decoding"] == (
        "always"
    )
    args = SimpleNamespace(model="org/m", constrained_decoding="requested")
    assert rust.model_facts(args, model_config=declared)["constrained_decoding"] == "requested"
    assert "constrained_decoding" not in rust.server_facts(FakeServerArgs())


def test_mrope_layout_facts_are_read_as_the_engines_input_processor_reads_them():
    # A Qwen3.5 checkpoint: the merge size on the vision config, the
    # placeholder ids at the top level (the engine's compute_mrope_positions
    # reads hf_config.vision_config.spatial_merge_size and hf_config.image_token_id).
    qwen35 = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=248056,
        video_token_id=248057,
    )
    none = {
        "spatial_merge_size": None,
        "image_token_id": None,
        "video_token_id": None,
        "position_id_per_seconds": None,
        "seconds_per_chunk": None,
    }
    assert rust.mrope_layout(qwen35) == {
        **none,
        "spatial_merge_size": 2,
        "image_token_id": 248056,
        "video_token_id": 248057,
    }
    # A dict-shaped config reads the same; a checkpoint without a vision
    # config or the ids ships None for each (the Rust rule then refuses the
    # item instead of guessing).
    assert rust.mrope_layout({"vision_config": {"spatial_merge_size": 2}, "image_token_id": 5}) == {
        **none,
        "spatial_merge_size": 2,
        "image_token_id": 5,
    }
    assert rust.mrope_layout(SimpleNamespace(image_token_id="x")) == none
    assert rust.mrope_layout(None) == none
    # A Qwen Omni wrapper keeps the facts below thinker_config, where the
    # engine's own Omni rule reads them, with the rule's clock beside them
    # (an integer in the checkpoint, a number to the rule).
    omni = SimpleNamespace(
        thinker_config=SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=151655,
            video_token_id=151656,
            position_id_per_seconds=13,
            seconds_per_chunk=2,
        ),
    )
    assert rust.mrope_layout(omni) == {
        "spatial_merge_size": 2,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "position_id_per_seconds": 13.0,
        "seconds_per_chunk": 2.0,
    }
    # A clock the thinker leaves unsaid is the engine's default, read as the
    # engine reads it (getattr(thinker_config, name, default)), never the
    # wrapper's top-level value, which the engine does not read; a value that
    # is not a number is None (the rule then refuses by name). The top-level
    # placeholder ids do not leak into the thinker's facts either.
    assert rust.mrope_layout(
        {
            "thinker_config": {
                "vision_config": {"spatial_merge_size": 2},
                "seconds_per_chunk": "2",
            },
            "position_id_per_seconds": 25,
            "image_token_id": 7,
        }
    ) == {**none, "spatial_merge_size": 2, "position_id_per_seconds": 13.0}
    assert rust.mrope_layout({"thinker_config": {"vision_config": {"spatial_merge_size": 2}}}) == {
        **none,
        "spatial_merge_size": 2,
        "position_id_per_seconds": 13.0,
        "seconds_per_chunk": 2.0,
    }


def test_mrope_positions_are_read_as_the_engines_executor_reads_them():
    # With the engine's own text config (ModelConfig.hf_text_config, the
    # nested text config below a Qwen Omni wrapper's thinker_config as the
    # engine resolves it), the reading is the executor's: an mrope_section in
    # its rope parameters.
    omni_text = SimpleNamespace(
        rope_parameters={"rope_type": "default", "mrope_section": [24, 20, 20]},
    )
    assert rust.mrope_positions(SimpleNamespace(thinker_config=object()), omni_text) is True
    # A text model with a plain rope, or without any rope config (a recurrent
    # hybrid), runs 1-D positions: False, not the conservative None.
    plain_text = SimpleNamespace(rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    assert rust.mrope_positions(SimpleNamespace(), plain_text) is False
    assert rust.mrope_positions(SimpleNamespace(), SimpleNamespace(hidden_size=8)) is False
    # The executor reads rope_parameters only: a rope_scaling spelling, or a
    # rope type named mrope without a section, is 1-D to it (the engine's
    # config class fills rope_parameters at load for a checkpoint that spells
    # it the old way).
    assert (
        rust.mrope_positions(SimpleNamespace(), {"rope_scaling": {"mrope_section": [1, 1, 1]}})
        is False
    )
    assert (
        rust.mrope_positions(SimpleNamespace(), {"rope_parameters": {"rope_type": "mrope"}})
        is False
    )
    # Without the engine's text config the Omni wrapper's nesting is out of
    # reach and the reading is None: the launcher passes the engine's.
    assert rust.mrope_positions(SimpleNamespace(thinker_config=object())) is None


def test_mrope_positions_are_read_off_the_text_rope_config():
    # Qwen-VL style: the rope scaling carries an mrope_section.
    qwen_vl = SimpleNamespace(
        rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20]},
    )
    assert rust.mrope_positions(qwen_vl) is True
    # Qwen2-VL style: the rope type itself says mrope.
    assert rust.mrope_positions(SimpleNamespace(rope_scaling={"type": "mrope"})) is True
    # A nested text config with a plain rope: 1-D positions.
    plain = SimpleNamespace(
        text_config={"rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}},
    )
    assert rust.mrope_positions(plain) is False
    # A plain rope on the text config does not hide an MRoPE section at the top level.
    both = SimpleNamespace(
        rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]},
        text_config={"rope_parameters": {"rope_type": "default", "rope_theta": 1e6}},
    )
    assert rust.mrope_positions(both) is True
    # Dict-shaped configs read the same way; no rope section at all says nothing.
    assert rust.mrope_positions({"text_config": {"rope_scaling": {"mrope_section": [1]}}}) is True
    assert rust.mrope_positions(SimpleNamespace(model_type="x")) is None
    assert rust.mrope_positions(None) is None


def test_server_facts_carry_the_structural_tag_vocabulary_of_an_older_xgrammar(monkeypatch):
    # The xgrammar installed beside the engine predates the structural-tag
    # forms the Router writes (0.1.34 is the first release with all of them): the
    # key says so under xgrammar, and under a backend the engine has not
    # resolved yet (its default where a grammar runs at all). A current
    # xgrammar is named only under a resolved backend, and an explicit `none`
    # leaves no key.
    _stub_servicer_module(monkeypatch)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    monkeypatch.setattr(cd, "installed_xgrammar_version", lambda: "0.1.32")
    pinned = json.loads(
        rust.server_facts(_GrammarServerArgs(grammar_backend="xgrammar"))["server_args_json"]
    )
    assert pinned["structural_tag_vocabulary"] == "older"
    unset = _GrammarServerArgs(grammar_backend="none")
    unset._grammar_backend_unset = True
    unset._beam_checkpoint = None
    unresolved = json.loads(rust.server_facts(unset)["server_args_json"])
    assert "grammar_backend" not in unresolved
    assert unresolved["structural_tag_vocabulary"] == "older"
    explicit_none = _GrammarServerArgs(grammar_backend="none")
    explicit_none._grammar_backend_unset = False
    assert "structural_tag_vocabulary" not in json.loads(
        rust.server_facts(explicit_none)["server_args_json"]
    )
    monkeypatch.setattr(cd, "installed_xgrammar_version", lambda: "0.2.8")
    current = json.loads(
        rust.server_facts(_GrammarServerArgs(grammar_backend="xgrammar"))["server_args_json"]
    )
    assert current["structural_tag_vocabulary"] == "xgrammar-0.2.7"
    unresolved = json.loads(rust.server_facts(unset)["server_args_json"])
    assert "structural_tag_vocabulary" not in unresolved


def test_the_launchers_kv_events_default_hands_its_exclusions_to_the_draw(monkeypatch):
    """``serve`` names the ports it is about to bind (the servicer's metrics
    port among them, which ``target.port`` does not cover): the launcher
    passes them on to the publishers' draw."""
    asked: list = []

    def endpoint_pair(ranks=1, exclude=()):
        asked.append(set(exclude))
        return "tcp://*:20000", "tcp://*:20100"

    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    monkeypatch.setattr(rust_lifecycle, "_free_kv_events_endpoint_pair", endpoint_pair)
    monkeypatch.setattr(rust, "kv_events_unpublishable", lambda server_args, model_config: None)
    launcher = rust.TokenSpeedLauncher()
    launcher._cached_model_config = _model_config_of("full_attention")
    assert launcher.kv_events_default(FakeServerArgs(), exclude=(29100,)) is not None
    assert len(asked) == 1 and {50051, 29100} <= asked[0]


@pytest.mark.parametrize(
    ("mode", "port", "ports"),
    [("prefill", 20000, (20000,)), ("decode", 20000, ()), ("null", 20000, ()), ("prefill", 0, ())],
    ids=["prefill", "decode", "single", "prefill-no-port"],
)
def test_the_launcher_names_the_bootstrap_port_bound_beside_the_engine(mode, port, ports):
    """A prefill side's KV bootstrap server binds its port after the port
    draws, whoever starts it: ``serve`` keeps the draws clear of it."""
    args = FakeServerArgs(disaggregation_mode=mode, disaggregation_bootstrap_port=port)
    assert rust.bootstrap_ports(args) == ports
    assert rust.TokenSpeedLauncher().listener_ports(args) == ports


@dataclasses.dataclass
class _PeerServerArgs(FakeServerArgs):
    peer_prefix_port: int | None = None
    peer_prefix_host: str | None = None
    peer_prefix_landing_tier: str | None = None
    revision: str | None = None
    weight_version: str = "default"
    dtype: str = "auto"
    kv_cache_dtype: str = "auto"
    kv_cache_quant_method: str = "none"
    quantization: str | None = None
    attn_tp_size: int | None = None
    pipeline_parallel_size: int = 1
    page_size: int | None = None
    enforce_eager: bool = False


class _LegacyPeerReady:
    __struct_fields__ = ("max_model_len", "prefix_granularity")


@pytest.fixture
def legacy_peer_wire(monkeypatch):
    """Stub a legacy TokenSpeed wire whose ready response omits peer prefix fields."""
    return _install(
        monkeypatch,
        "tokenspeed.runtime.engine.zmq_wire",
        WireEngineCoreReadyResponse=_LegacyPeerReady,
    )


def test_server_facts_advertise_peer_prefix_fallback_when_port_is_configured(
    monkeypatch, legacy_peer_wire
):
    _stub_servicer_module(monkeypatch)
    args = _PeerServerArgs(
        host="0.0.0.0",
        peer_prefix_port=7100,
        peer_prefix_host="10.4.19.50",
        disaggregation_mode="prefill",
        peer_prefix_landing_tier="host",
    )
    scheduler_info = json.loads(rust.server_facts(args)["scheduler_info_json"])
    assert scheduler_info["shm_namespace_id"] == "boot:7"
    assert scheduler_info["peer_prefix_endpoints"] == ["10.4.19.50:7100"]
    identity = scheduler_info["peer_prefix_identity"]
    assert isinstance(identity, str) and len(identity) == 64
    assert all(ch in "0123456789abcdef" for ch in identity)


@pytest.mark.parametrize("port", [None, 0, -1, 65536, False, True, "7100"])
def test_server_facts_omit_peer_prefix_fallback_when_disabled_or_invalid(
    monkeypatch, legacy_peer_wire, port
):
    _stub_servicer_module(monkeypatch)
    args = _PeerServerArgs(peer_prefix_port=port, peer_prefix_host="10.4.19.50")
    scheduler_info = json.loads(rust.server_facts(args)["scheduler_info_json"])
    assert scheduler_info == {"shm_namespace_id": "boot:7"}


def test_server_facts_omit_peer_prefix_fallback_for_encode_workers(monkeypatch, legacy_peer_wire):
    _stub_servicer_module(monkeypatch)
    _install(
        monkeypatch,
        "tokenspeed.runtime.utils.network",
        get_local_ip_by_remote=lambda: "10.4.19.50",
    )
    args = _PeerServerArgs(
        disaggregation_mode="encode",
        peer_prefix_port=7100,
        peer_prefix_host="10.4.19.50",
    )
    scheduler_info = json.loads(rust.server_facts(args)["scheduler_info_json"])
    assert scheduler_info == {"shm_namespace_id": "boot:7"}


def test_server_facts_peer_prefix_endpoints_cover_multi_rank_dp_and_ipv6(
    monkeypatch, legacy_peer_wire
):
    _stub_servicer_module(monkeypatch)
    dp3 = _PeerServerArgs(
        peer_prefix_port=7100,
        peer_prefix_host="10.4.19.50",
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=3, tp_size=1, has_dp=True), rank=None),
    )
    assert json.loads(rust.server_facts(dp3)["scheduler_info_json"])["peer_prefix_endpoints"] == [
        "10.4.19.50:7100",
        "10.4.19.50:7100/1",
        "10.4.19.50:7100/2",
    ]
    ipv6_bare = _PeerServerArgs(
        peer_prefix_port=7100,
        peer_prefix_host="2001:db8::1",
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2, tp_size=1, has_dp=True), rank=None),
    )
    assert json.loads(rust.server_facts(ipv6_bare)["scheduler_info_json"])[
        "peer_prefix_endpoints"
    ] == ["[2001:db8::1]:7100", "[2001:db8::1]:7100/1"]
    ipv6_bracketed = _PeerServerArgs(peer_prefix_port=7100, peer_prefix_host="[2001:db8::1]")
    assert json.loads(rust.server_facts(ipv6_bracketed)["scheduler_info_json"])[
        "peer_prefix_endpoints"
    ] == ["[2001:db8::1]:7100"]


def test_server_facts_peer_prefix_host_precedence_and_unspecified_rejection(
    monkeypatch, caplog, legacy_peer_wire
):
    _stub_servicer_module(monkeypatch)
    # 1. Explicit peer_prefix_host beats local IP detection and --host.
    _install(
        monkeypatch,
        "tokenspeed.runtime.utils.network",
        get_local_ip_by_remote=lambda: "10.0.0.99",
    )
    explicit = _PeerServerArgs(
        host="10.0.0.1", peer_prefix_host="10.4.19.50", peer_prefix_port=7100
    )
    assert json.loads(rust.server_facts(explicit)["scheduler_info_json"])[
        "peer_prefix_endpoints"
    ] == ["10.4.19.50:7100"]
    scoped_v6 = _PeerServerArgs(peer_prefix_host="fe80::1%eth0", peer_prefix_port=7100)
    assert json.loads(rust.server_facts(scoped_v6)["scheduler_info_json"])[
        "peer_prefix_endpoints"
    ] == ["[fe80::1%eth0]:7100"]
    # 2. Unset, malformed, or unspecified peer_prefix_host falls back to get_local_ip_by_remote().
    for raw_host in (
        None,
        "",
        "[]",
        "[   ]",
        "[::1",
        "::1]",
        "[[::1]]",
        "10.0.0.1:7100",
        "[10.0.0.1:7100]",
        "http://10.0.0.1",
        "10.0.0.1 10.0.0.2",
        "0.0.0.0",
        "::",
        "[::]",
        "*",
    ):
        args = _PeerServerArgs(host="0.0.0.0", peer_prefix_host=raw_host, peer_prefix_port=7100)
        assert json.loads(rust.server_facts(args)["scheduler_info_json"])[
            "peer_prefix_endpoints"
        ] == ["10.0.0.99:7100"]

    # 3. When local IP detection fails, fall back to a non-unspecified --host, never wildcard.
    def fail_local_ip():
        raise ValueError("Can not get local ip")

    _install(monkeypatch, "tokenspeed.runtime.utils.network", get_local_ip_by_remote=fail_local_ip)
    routable = _PeerServerArgs(host="10.0.0.5", peer_prefix_port=7100)
    assert json.loads(rust.server_facts(routable)["scheduler_info_json"])[
        "peer_prefix_endpoints"
    ] == ["10.0.0.5:7100"]
    for wildcard in (
        "0.0.0.0",
        "::",
        "[::]",
        "*",
        "[]",
        "[   ]",
        "[::1",
        "::1]",
        "[[::1]]",
        "10.0.0.1:7100",
    ):
        caplog.clear()
        unusable = _PeerServerArgs(host=wildcard, peer_prefix_port=7100)
        with caplog.at_level(logging.WARNING, logger=rust.logger.name):
            assert json.loads(rust.server_facts(unusable)["scheduler_info_json"]) == {
                "shm_namespace_id": "boot:7"
            }
        assert "--peer-prefix-port 7100 is set but no routable host resolved" in caplog.text


def test_server_facts_peer_prefix_identity_is_deterministic_and_isolates_incompatible_configs(
    monkeypatch, legacy_peer_wire
):
    _stub_servicer_module(monkeypatch)

    def identity_of(**overrides) -> str:
        params: dict[str, object] = {"peer_prefix_port": 7100, "peer_prefix_host": "10.4.19.50"}
        params.update(overrides)
        args = _PeerServerArgs(**params)
        return json.loads(rust.server_facts(args)["scheduler_info_json"])["peer_prefix_identity"]

    base = identity_of(
        disaggregation_mode="prefill",
        peer_prefix_landing_tier="host",
        enforce_eager=True,
        port=21000,
    )
    # Compatible PD decode peer on another node/port/DP width gets the identical digest.
    decode_peer = identity_of(
        disaggregation_mode="decode",
        peer_prefix_landing_tier=None,
        enforce_eager=False,
        port=25000,
        peer_prefix_port=7104,
        peer_prefix_host="10.4.4.51",
        max_num_seqs=320,
        weight_version="",
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2, tp_size=1, has_dp=True), rank=None),
    )
    assert decode_peer == base

    # Every layout/model/precision difference must produce a distinct digest.
    incompatible = [
        {"model": "org/other"},
        {"revision": "abc123"},
        {"weight_version": "v2"},
        {"dtype": "bfloat16"},
        {"kv_cache_dtype": "fp8_e4m3"},
        {"kv_cache_quant_method": "fp8"},
        {"quantization": "fp8"},
        {"attn_tp_size": 2},
        {
            "mapping": SimpleNamespace(
                attn=SimpleNamespace(dp_size=1, tp_size=4, has_dp=False), pp_size=1, rank=None
            )
        },
        {"pipeline_parallel_size": 2},
        {"page_size": 64},
    ]
    for diff in incompatible:
        assert identity_of(**diff) != base, f"expected distinct identity for {diff}"

    # Equivalent spellings across TokenSpeed versions produce identical digests.
    assert identity_of(dtype="torch.bfloat16") == identity_of(dtype="bfloat16")
    assert identity_of(dtype="   ") == base
    assert identity_of(kv_cache_dtype="   ") == base
    assert identity_of(kv_cache_quant_method="   ") == base
    assert identity_of(quantization="   ") == base
    tp2_attn = identity_of(attn_tp_size=2)
    tp2_mapping = identity_of(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=1, tp_size=2, has_dp=False), rank=None)
    )
    for extra in ({"tp_size": 2}, {"tensor_parallel_size": 2}):
        ns = SimpleNamespace(
            model_path="org/m",
            host="10.4.19.50",
            peer_prefix_port=7100,
            peer_prefix_host="10.4.19.50",
            **extra,
        )
        assert (
            json.loads(rust.server_facts(ns)["scheduler_info_json"])["peer_prefix_identity"]
            == tp2_attn
            == tp2_mapping
            != base
        )
    block64 = SimpleNamespace(
        model="org/m",
        host="10.4.19.50",
        peer_prefix_port=7100,
        peer_prefix_host="10.4.19.50",
        block_size=64,
    )
    gran64 = SimpleNamespace(
        model="org/m",
        host="10.4.19.50",
        peer_prefix_port=7100,
        peer_prefix_host="10.4.19.50",
        prefix_granularity=64,
    )
    gran128 = SimpleNamespace(
        model="org/m",
        host="10.4.19.50",
        peer_prefix_port=7100,
        peer_prefix_host="10.4.19.50",
        prefix_granularity=128,
    )
    id_block64 = json.loads(rust.server_facts(block64)["scheduler_info_json"])[
        "peer_prefix_identity"
    ]
    id_gran64 = json.loads(rust.server_facts(gran64)["scheduler_info_json"])["peer_prefix_identity"]
    id_gran128 = json.loads(rust.server_facts(gran128)["scheduler_info_json"])[
        "peer_prefix_identity"
    ]
    assert id_block64 == id_gran64 == identity_of(page_size=64)
    assert id_gran64 != id_gran128 != base
    pp2 = SimpleNamespace(
        model="org/m",
        host="10.4.19.50",
        peer_prefix_port=7100,
        peer_prefix_host="10.4.19.50",
        pp_size=2,
    )
    assert json.loads(rust.server_facts(pp2)["scheduler_info_json"])[
        "peer_prefix_identity"
    ] == identity_of(pipeline_parallel_size=2)


def test_launcher_facts_peer_prefix_identity_uses_resolved_model_dtype(
    monkeypatch, legacy_peer_wire
):
    _stub_servicer_module(monkeypatch)

    def launcher_identity(model_dtype: str, **overrides) -> str:
        model_config = _model_config_of("full_attention")
        model_config.dtype = model_dtype
        launcher = rust.TokenSpeedLauncher()
        launcher._cached_model_config = model_config
        args = _PeerServerArgs(peer_prefix_port=7100, peer_prefix_host="10.4.19.50", **overrides)
        return json.loads(launcher.facts(args)["scheduler_info_json"])["peer_prefix_identity"]

    auto_bf16 = launcher_identity("torch.bfloat16", dtype="auto", kv_cache_dtype="auto")
    auto_fp16 = launcher_identity("torch.float16", dtype="auto", kv_cache_dtype="auto")
    explicit_bf16 = launcher_identity("torch.bfloat16", dtype="bfloat16", kv_cache_dtype="auto")
    explicit_kv_bf16 = launcher_identity(
        "torch.bfloat16", dtype="bfloat16", kv_cache_dtype="bfloat16"
    )
    fp8_kv = launcher_identity("torch.bfloat16", dtype="auto", kv_cache_dtype="fp8_e4m3")

    assert auto_bf16 != auto_fp16
    assert auto_bf16 == explicit_bf16
    assert explicit_kv_bf16 != auto_bf16
    assert fp8_kv != auto_bf16


def test_server_facts_warns_when_peer_prefix_port_has_no_routable_host(
    monkeypatch, caplog, legacy_peer_wire
):
    _stub_servicer_module(monkeypatch)

    def fail_local_ip():
        raise ValueError("Can not get local ip")

    _install(monkeypatch, "tokenspeed.runtime.utils.network", get_local_ip_by_remote=fail_local_ip)
    args = _PeerServerArgs(host="0.0.0.0", peer_prefix_port=7100)
    with caplog.at_level(logging.WARNING, logger=rust.logger.name):
        assert json.loads(rust.server_facts(args)["scheduler_info_json"]) == {
            "shm_namespace_id": "boot:7"
        }
    assert "--peer-prefix-port 7100 is set but no routable host resolved" in caplog.text


def test_server_facts_omit_peer_prefix_fallback_when_engine_wire_registers_peer_prefix(
    monkeypatch, caplog, legacy_peer_wire
):
    _stub_servicer_module(monkeypatch)
    args = _PeerServerArgs(host="0.0.0.0", peer_prefix_port=7100, peer_prefix_host="10.4.19.50")
    legacy = json.loads(rust.server_facts(args)["scheduler_info_json"])
    assert legacy["peer_prefix_endpoints"] == ["10.4.19.50:7100"]
    assert "peer_prefix_identity" in legacy

    class RegistrationReady:
        __struct_fields__ = (
            "max_model_len",
            "peer_prefix_endpoint",
            "peer_prefix_identity",
        )

    _install(
        monkeypatch,
        "tokenspeed.runtime.engine.zmq_wire",
        WireEngineCoreReadyResponse=RegistrationReady,
    )
    with caplog.at_level(logging.WARNING, logger=rust.logger.name):
        assert json.loads(rust.server_facts(args)["scheduler_info_json"]) == {
            "shm_namespace_id": "boot:7"
        }
    assert not caplog.records


def test_server_facts_refuse_broken_wire_import_for_peer_prefix_fallback(monkeypatch):
    _stub_servicer_module(monkeypatch)
    args = _PeerServerArgs(host="0.0.0.0", peer_prefix_port=7100, peer_prefix_host="10.4.19.50")

    def missing_transitive_dep(name):
        raise ModuleNotFoundError("No module named 'msgspec'", name="msgspec")

    monkeypatch.setattr(rust.importlib, "import_module", missing_transitive_dep)
    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="cannot read the peer prefix capability"
    ):
        rust.server_facts(args)

    monkeypatch.undo()
    _stub_servicer_module(monkeypatch)
    monkeypatch.delitem(sys.modules, "tokenspeed.runtime.engine.zmq_wire", raising=False)
    monkeypatch.setitem(sys.modules, "tokenspeed.runtime.engine", None)
    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="cannot read the peer prefix capability"
    ):
        rust.server_facts(args)

    monkeypatch.delitem(sys.modules, "tokenspeed.runtime.engine")
    _install(monkeypatch, "tokenspeed.runtime.engine.zmq_wire")
    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="lacks WireEngineCoreReadyResponse"
    ):
        rust.server_facts(args)

    def missing_export(name):
        raise ImportError("cannot import name 'Wire' from 'tokenspeed'", name="tokenspeed")

    monkeypatch.setattr(rust.importlib, "import_module", missing_export)
    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="cannot read the peer prefix capability"
    ):
        rust.server_facts(args)

    def no_engine(name):
        raise ModuleNotFoundError("No module named 'tokenspeed'", name="tokenspeed")

    monkeypatch.setattr(rust.importlib, "import_module", no_engine)
    fallback = json.loads(rust.server_facts(args)["scheduler_info_json"])
    assert fallback["peer_prefix_endpoints"] == ["10.4.19.50:7100"]
    assert "peer_prefix_identity" in fallback


# Fake host rank pids sit above Linux's PID_MAX_LIMIT (2^22), and the stub also
# disables /proc scanning so fake ranks can never map to real host processes.
_FAKE_HOST_PID = 4_194_304 + 3000


class _FakeHostProcess:
    """``tokenspeed.runtime.engine.rust_host.HostProcess`` surface for tests."""

    def __init__(self, pid: int, *, stubborn: bool = False) -> None:
        self.pid = pid
        self.exitcode: int | None = None
        self.events: list[str] = []
        self._stubborn = stubborn

    def is_alive(self) -> bool:
        return self.exitcode is None

    def terminate(self) -> None:
        self.events.append("terminate")
        if not self._stubborn:
            self.exitcode = -signal.SIGTERM

    def kill(self) -> None:
        self.events.append("kill")
        self.exitcode = -signal.SIGKILL

    def join(self, timeout: float | None = None) -> None:
        self.events.append("join")


def _stub_host_rank_launch(
    monkeypatch,
    *,
    ranks: int = 2,
    producer_configs: dict | None = None,
    refusals: list[str] | None = None,
    stubborn_ranks: set[int] = frozenset(),
    start_error: Exception | None = None,
    start_ranks_override: object = ...,
    include_encode_ranks: bool = True,
    include_optional_hooks: bool = True,
    ready_report: dict | None = None,
    relay_close_error: Exception | None = None,
    service_close_error: Exception | None = None,
) -> dict:
    """Stub ``tokenspeed.runtime.entrypoints.engine`` as shipped by
    ``tokenspeed >= 0.1.1.post20261231`` (``ts-host`` without ``run_event_loop``)."""
    recorded: dict = {
        "calls": [],
        "starts": [],
        "procs": [],
        "readers": [],
        "metrics_server": None,
        "relay": None,
    }
    port_args = SimpleNamespace(name="port-args", metrics_producer_configs={})

    class PortArgs:
        @staticmethod
        def init_new(server_args):
            recorded["calls"].append("port_args")
            return port_args

    class MetricsService:
        def prepare(self, server_args):
            recorded["calls"].append("metrics_service.prepare")

        def start(self, server_args, ports):
            recorded["calls"].append("metrics_service.start")
            if producer_configs:
                ports.metrics_producer_configs = dict(producer_configs)

        def close(self, timeout: float = 2.0):
            recorded["calls"].append(f"metrics_service.close:{timeout}")
            if service_close_error is not None:
                raise service_close_error

    class MetricsServer:
        def __init__(self) -> None:
            self._should_exit = False

        @property
        def should_exit(self) -> bool:
            return self._should_exit

        @should_exit.setter
        def should_exit(self, value: bool) -> None:
            self._should_exit = value
            recorded["calls"].append(f"metrics_server.should_exit:{value}")

    class MetricsRelay:
        def __init__(self, configs):
            self.configs = configs
            self.endpoint = "ipc:///tmp/fake-ts-metrics-relay"
            recorded["relay"] = self
            recorded["calls"].append("metrics_relay.start")

        def close(self, timeout: float = 2.0):
            recorded["calls"].append(f"metrics_relay.close:{timeout}")
            if relay_close_error is not None:
                raise relay_close_error

    def launch_metrics_server(server_args):
        recorded["calls"].append("launch_metrics_server")
        server = MetricsServer()
        recorded["metrics_server"] = server
        return server

    def rust_host_refusals(server_args):
        recorded["calls"].append("rust_host_refusals")
        return list(refusals or ())

    def prepare_model_and_tokenizer(model, tokenizer):
        recorded["calls"].append("prepare_model_and_tokenizer")
        return f"/local/{model}", f"/local/{tokenizer or model}"

    def _make_starter(kind: str):
        def starter(
            server_args,
            ports,
            metrics_relay,
            parent_death_signal,
            *,
            stop_requested=None,
        ):
            recorded["calls"].append(kind)
            recorded["starts"].append(
                {
                    "kind": kind,
                    "server_args": server_args,
                    "port_args": ports,
                    "metrics_relay": metrics_relay,
                    "parent_death_signal": parent_death_signal,
                    "handlers_in": callable(signal.getsignal(signal.SIGUSR1))
                    and callable(signal.getsignal(signal.SIGQUIT)),
                }
            )
            if start_error is not None:
                raise start_error
            procs, readers = [], []
            for rank in range(ranks):
                proc = _FakeHostProcess(_FAKE_HOST_PID + rank, stubborn=rank in stubborn_ranks)
                reader, writer = _fake_pipe()
                writer.send(ready_report or {"status": "ready", "pid": proc.pid})
                procs.append(proc)
                readers.append(reader)
            recorded["procs"].extend(procs)
            recorded["readers"].extend(readers)
            return procs, readers

        return starter

    attrs: dict = dict(
        configure_logger=lambda args: recorded["calls"].append("configure_logger"),
        _set_envs_and_config=lambda args: recorded["calls"].append("set_envs_and_config"),
        _scheduler_ranks=lambda args: range(ranks),
        PortArgs=PortArgs,
        TorchMemorySaverAdapter=SimpleNamespace(create=lambda **kw: None),
        prepare_model_and_tokenizer=prepare_model_and_tokenizer,
    )
    if include_optional_hooks:
        attrs.update(
            metrics_service=MetricsService(),
            launch_metrics_server=launch_metrics_server,
            MetricsRelay=MetricsRelay,
            rust_host_refusals=rust_host_refusals,
        )
    if start_ranks_override is ...:
        attrs["_start_ranks"] = _make_starter("_start_ranks")
    elif start_ranks_override is not None:
        attrs["_start_ranks"] = start_ranks_override
    if include_encode_ranks:
        attrs["_start_encode_ranks"] = _make_starter("_start_encode_ranks")

    _install(monkeypatch, "tokenspeed.runtime.entrypoints.engine", **attrs)
    monkeypatch.setattr(
        rust_lifecycle,
        "ProcessTree",
        lambda: SimpleNamespace(descendants=lambda pid: [], start_time=lambda pid: None),
    )
    monkeypatch.setattr(
        rust_lifecycle.multiprocessing, "get_start_method", lambda allow_none=False: "spawn"
    )
    recorded["port_args"] = port_args
    return recorded


@pytest.mark.parametrize(
    ("mode", "has_dp"),
    [("null", False), ("decode", False), ("null", True)],
    ids=["plain", "decode", "attention-dp"],
)
def test_launch_scheduler_ranks_starts_modern_ts_host_ranks_in_process(
    monkeypatch, caplog, restore_fault_signals, mode, has_dp
):
    """Modern TokenSpeed (no ``run_event_loop``, exposes ``_start_ranks``)
    launches ``ts-host`` ranks directly from the servicer without spawning a
    second Python/PyTorch headless launcher or logging a fallback warning."""
    recorded = _stub_host_rank_launch(monkeypatch, ranks=2, producer_configs={"plugin": {"x": 1}})
    monkeypatch.setattr(
        rust.multiprocessing,
        "get_context",
        lambda method: pytest.fail(f"a {method} launcher child was started"),
    )
    monkeypatch.setattr(
        rust,
        "launch_headless_scheduler",
        lambda args: pytest.fail("fell back to spawned headless launcher"),
    )
    args = FakeServerArgs(
        disaggregation_mode=mode,
        mapping=SimpleNamespace(
            attn=SimpleNamespace(dp_size=2 if has_dp else 1, has_dp=has_dp), rank=None
        ),
    )
    headless = rust.headless_server_args(args, handshake_port=24321)

    caplog.set_level("INFO")
    engine = rust.launch_scheduler_ranks(headless)

    assert isinstance(engine, rust_lifecycle.EngineProcessGroup)
    assert engine.pids == [_FAKE_HOST_PID, _FAKE_HOST_PID + 1] and engine.poll() is None
    assert recorded["calls"] == [
        "configure_logger",
        "set_envs_and_config",
        "rust_host_refusals",
        "metrics_service.prepare",
        "launch_metrics_server",
        "port_args",
        "prepare_model_and_tokenizer",
        "metrics_service.start",
        "metrics_relay.start",
        "_start_ranks",
    ]
    (start,) = recorded["starts"]
    assert start["kind"] == "_start_ranks"
    assert start["server_args"] is headless
    assert start["port_args"] is recorded["port_args"]
    assert start["metrics_relay"] is recorded["relay"]
    assert start["parent_death_signal"] is True
    assert start["handlers_in"] is True
    assert headless.model == "/local/org/m" and headless.tokenizer == "/local/org/m"
    _wait_until(
        lambda: "TokenSpeed scheduler: 2 scheduler process(es) ready" in caplog.text,
        "the ready log line never appeared",
    )
    assert all(reader.closed for reader in recorded["readers"])
    assert "run_event_loop" not in caplog.text
    assert "left to TokenSpeed's headless launcher" not in caplog.text


def test_launch_scheduler_ranks_modern_host_handles_minimal_hooks_and_failed_ready(
    monkeypatch, caplog, restore_fault_signals
):
    """A modern host launcher without optional metrics/refusal hooks still
    launches in-process, and a non-ready report faults the group, closes pipe
    readers, and terminates all host ranks."""
    recorded = _stub_host_rank_launch(monkeypatch, ranks=1, include_optional_hooks=False)
    monkeypatch.setattr(
        rust,
        "launch_headless_scheduler",
        lambda args: pytest.fail("fell back to spawned headless launcher"),
    )
    engine = rust.launch_scheduler_ranks(
        rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
    )
    assert isinstance(engine, rust_lifecycle.EngineProcessGroup) and engine.pids == [_FAKE_HOST_PID]
    assert recorded["starts"][0]["metrics_relay"] is None
    _wait_until(
        lambda: all(reader.closed for reader in recorded["readers"]),
        "ready pipe readers were not closed",
    )
    engine.terminate()

    recorded_bad = _stub_host_rank_launch(
        monkeypatch,
        ranks=2,
        producer_configs={"plugin": {}},
        ready_report={"status": "error", "message": "oom"},
    )
    with caplog.at_level("ERROR"):
        bad_engine = rust.launch_scheduler_ranks(
            rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
        )
        _wait_until(lambda: bad_engine.poll() == 1, "failed host ready report never faulted group")
    assert all(reader.closed for reader in recorded_bad["readers"])
    assert [proc.events[0] for proc in recorded_bad["procs"]] == ["terminate", "terminate"]
    assert recorded_bad["calls"][-3:] == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]


def test_launch_scheduler_ranks_starts_modern_encode_ranks_and_skips_refusals(
    monkeypatch, restore_fault_signals
):
    """EPD encode launches on modern TokenSpeed use ``_start_encode_ranks``
    and skip ``rust_host_refusals``, matching ``launch_scheduler_headless``."""
    recorded = _stub_host_rank_launch(
        monkeypatch, ranks=1, refusals=["--disaggregation-mode encode"]
    )
    monkeypatch.setattr(
        rust,
        "launch_headless_scheduler",
        lambda args: pytest.fail("fell back to spawned headless launcher"),
    )
    headless = rust.headless_server_args(
        FakeServerArgs(disaggregation_mode="encode"), handshake_port=24321
    )

    engine = rust.launch_scheduler_ranks(headless)

    assert isinstance(engine, rust_lifecycle.EngineProcessGroup)
    assert engine.pids == [_FAKE_HOST_PID]
    assert "rust_host_refusals" not in recorded["calls"]
    assert recorded["starts"][0]["kind"] == "_start_encode_ranks"
    assert recorded["starts"][0]["metrics_relay"] is None
    assert recorded["starts"][0]["parent_death_signal"] is True


def test_launch_scheduler_ranks_host_shutdown_kills_stubborn_ranks_and_closes_metrics(
    monkeypatch, restore_fault_signals
):
    """Shutdown terminates every ``HostProcess``, escalates stubborn ranks to
    ``SIGKILL`` after the grace period, and closes the metrics relay, server,
    and service in LIFO order; rank ``SIGUSR1`` faults and partial-start errors
    clean up the same resources."""
    recorded = _stub_host_rank_launch(
        monkeypatch, ranks=2, producer_configs={"plugin": {}}, stubborn_ranks={1}
    )
    monkeypatch.setattr(
        rust,
        "launch_headless_scheduler",
        lambda args: pytest.fail("fell back to spawned headless launcher"),
    )
    engine = rust.launch_scheduler_ranks(
        rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
    )
    engine._manager._grace_secs = 0.01

    engine.terminate()

    assert recorded["procs"][0].events[:2] == ["terminate", "join"]
    assert recorded["procs"][1].events == ["terminate", "join", "kill", "join"]
    assert recorded["procs"][1].exitcode == -signal.SIGKILL
    teardown = recorded["calls"][-3:]
    assert teardown == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]

    # A rank SIGUSR1 fault ends the group and tears down every peer + metrics.
    recorded_fault = _stub_host_rank_launch(monkeypatch, ranks=2, producer_configs={"plugin": {}})
    engine_fault = rust.launch_scheduler_ranks(
        rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
    )
    signal.raise_signal(signal.SIGUSR1)
    assert engine_fault.poll() == 1
    assert [proc.events[0] for proc in recorded_fault["procs"]] == ["terminate", "terminate"]
    assert recorded_fault["calls"][-3:] == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]

    # A spawn error cleans up already-started metrics resources before re-raising.
    recorded_err = _stub_host_rank_launch(
        monkeypatch,
        ranks=1,
        producer_configs={"plugin": {}},
        start_error=RuntimeError("ts-host spawn failed"),
    )
    with pytest.raises(RuntimeError, match="ts-host spawn failed"):
        rust.launch_scheduler_ranks(
            rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
        )
    assert recorded_err["calls"][-3:] == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]

    # Host refusals raise before starting metrics or ranks.
    recorded_refused = _stub_host_rank_launch(monkeypatch, refusals=["bad publisher"])
    with pytest.raises(NotImplementedError, match="The engine host does not support bad publisher"):
        rust.launch_scheduler_ranks(
            rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
        )
    assert "metrics_service.prepare" not in recorded_refused["calls"]
    assert "_start_ranks" not in recorded_refused["calls"]


@pytest.mark.parametrize(
    ("override", "expected_reason"),
    [
        (None, "missing _start_ranks"),
        (lambda only_one_arg: None, "incompatible _start_ranks signature"),
    ],
    ids=["neither-present", "incompatible-host-signature"],
)
def test_launch_scheduler_ranks_falls_back_when_neither_host_nor_legacy_is_usable(
    monkeypatch, caplog, override, expected_reason
):
    """When neither a compatible ``_start_ranks`` nor legacy ``run_event_loop``
    is available, ``launch_scheduler_ranks`` falls back cleanly to
    ``launch_headless_scheduler`` before any preparation runs."""
    recorded = _stub_host_rank_launch(
        monkeypatch, start_ranks_override=override, include_encode_ranks=False
    )
    fallback = object()
    launched: list = []
    monkeypatch.setattr(
        rust, "launch_headless_scheduler", lambda headless: launched.append(headless) or fallback
    )
    headless = rust.headless_server_args(FakeServerArgs(), handshake_port=1)

    with caplog.at_level("WARNING", logger=rust.logger.name):
        assert rust.launch_scheduler_ranks(headless) is fallback

    assert launched == [headless] and recorded["calls"] == []
    assert "left to TokenSpeed's headless launcher in a spawned process" in caplog.text
    assert expected_reason in caplog.text
    assert "run_event_loop" in caplog.text


def test_launch_scheduler_ranks_narrows_import_fallback_to_missing_launcher_module(
    monkeypatch, caplog
):
    """Missing ``tokenspeed.runtime.entrypoints.engine`` falls back to the
    spawned headless launcher, while broken transitive dependencies or native
    extension load errors inside that module re-raise immediately."""
    import importlib.machinery

    for name in list(sys.modules):
        if name == "tokenspeed" or name.startswith("tokenspeed."):
            monkeypatch.delitem(sys.modules, name)
    for pkg in ("tokenspeed", "tokenspeed.runtime", "tokenspeed.runtime.entrypoints"):
        mod = _install(monkeypatch, pkg)
        mod.__path__ = []

    fallback = object()
    launched: list = []
    monkeypatch.setattr(
        rust, "launch_headless_scheduler", lambda headless: launched.append(headless) or fallback
    )
    headless = rust.headless_server_args(FakeServerArgs(), handshake_port=1)

    with caplog.at_level("WARNING", logger=rust.logger.name):
        assert rust.launch_scheduler_ranks(headless) is fallback
    assert launched == [headless]
    assert "left to TokenSpeed's headless launcher in a spawned process" in caplog.text

    def _install_failing_engine_import(error: BaseException) -> None:
        monkeypatch.delitem(sys.modules, "tokenspeed.runtime.entrypoints.engine", raising=False)

        class _FailingLoader:
            def create_module(self, spec):
                return None

            def exec_module(self, module):
                raise error

        class _FailingFinder:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "tokenspeed.runtime.entrypoints.engine":
                    return importlib.machinery.ModuleSpec(fullname, _FailingLoader())
                return None

        monkeypatch.setattr(sys, "meta_path", [_FailingFinder(), *sys.meta_path])

    launched.clear()
    _install_failing_engine_import(
        ModuleNotFoundError("No module named 'tokenspeed_engine'", name="tokenspeed_engine")
    )
    with pytest.raises(ModuleNotFoundError, match="tokenspeed_engine"):
        rust.launch_scheduler_ranks(headless)
    assert launched == []

    _install_failing_engine_import(ImportError("libfoo.so: cannot open shared object file"))
    with pytest.raises(ImportError, match="libfoo.so"):
        rust.launch_scheduler_ranks(headless)
    assert launched == []


@pytest.mark.parametrize("ranks", [1, 2], ids=["single-rank", "all-ranks-exited"])
def test_launch_scheduler_ranks_self_exit_of_all_ranks_closes_metrics_resources(
    monkeypatch, restore_fault_signals, ranks
):
    """When a single rank (or every rank) exits before the next supervision
    poll, ``EngineProcessGroup.poll()`` still shuts down held node-owned
    metrics resources exactly once."""
    recorded = _stub_host_rank_launch(monkeypatch, ranks=ranks, producer_configs={"plugin": {}})
    monkeypatch.setattr(
        rust,
        "launch_headless_scheduler",
        lambda args: pytest.fail("fell back to spawned headless launcher"),
    )
    engine = rust.launch_scheduler_ranks(
        rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
    )
    _wait_until(
        lambda: all(reader.closed for reader in recorded["readers"]),
        "ready pipe readers were not closed",
    )

    monkeypatch.setattr(
        rust_lifecycle.os,
        "kill",
        lambda pid, sig: pytest.fail(f"unexpected os.kill({pid}, {sig}) on fake host pid"),
    )

    for proc in recorded["procs"]:
        proc.exitcode = 1

    assert engine.poll() == 1
    rust_lifecycle.terminate_engine(engine)
    assert engine.poll() == 1
    assert recorded["calls"][-3:] == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]
    assert recorded["calls"].count("metrics_relay.close:2.0") == 1


@pytest.mark.parametrize(
    "fail_target",
    ["watch_ready", "EngineProcessGroup"],
    ids=["watch_ready-fails", "EngineProcessGroup-fails"],
)
def test_launch_scheduler_ranks_cleans_up_host_ranks_on_post_spawn_error(
    monkeypatch, restore_fault_signals, fail_target
):
    """An exception raised after ``host_starter`` returns running ``ts-host``
    ranks terminates those ranks, closes ready pipe readers, and tears down
    node-owned metrics resources before re-raising."""
    recorded = _stub_host_rank_launch(monkeypatch, ranks=2, producer_configs={"plugin": {}})
    monkeypatch.setattr(
        rust,
        "launch_headless_scheduler",
        lambda args: pytest.fail("fell back to spawned headless launcher"),
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError(f"{fail_target} boom")

    if fail_target == "watch_ready":
        monkeypatch.setattr(rust.SchedulerProcesses, "watch_ready", boom)
    else:
        monkeypatch.setattr(rust, "EngineProcessGroup", boom)

    with pytest.raises(RuntimeError, match=f"{fail_target} boom"):
        rust.launch_scheduler_ranks(
            rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
        )

    assert [proc.events[0] for proc in recorded["procs"]] == ["terminate", "terminate"]
    assert all(reader.closed for reader in recorded["readers"])
    assert recorded["calls"][-3:] == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]


def test_engine_metrics_port_is_excluded_from_kv_events_and_handshake_draws(monkeypatch, tmp_path):
    """When TokenSpeed's own Prometheus metrics server is enabled on a fixed
    ``--metrics-port``, ``TokenSpeedLauncher.listener_ports`` includes it so
    neither the KV publisher/replay draw nor the handshake port draw can
    collide with it."""

    @dataclasses.dataclass
    class _MetricsServerArgs(FakeServerArgs):
        enable_metrics: bool = False
        metrics_port: int | None = None
        metrics_reporters: list[str] | None = None

    launcher = rust.TokenSpeedLauncher()
    assert (
        launcher.listener_ports(_MetricsServerArgs(enable_metrics=False, metrics_port=29100)) == ()
    )
    assert launcher.listener_ports(_MetricsServerArgs(enable_metrics=True, metrics_port=29100)) == (
        29100,
    )
    assert launcher.listener_ports(
        _MetricsServerArgs(
            enable_metrics=True, metrics_port=29100, metrics_reporters=["prometheus", "custom"]
        )
    ) == (29100,)
    assert (
        launcher.listener_ports(
            _MetricsServerArgs(
                enable_metrics=True, metrics_port=29100, metrics_reporters=["custom"]
            )
        )
        == ()
    )
    assert launcher.listener_ports(_MetricsServerArgs(enable_metrics=True, metrics_port=0)) == ()
    assert launcher.listener_ports(_MetricsServerArgs(enable_metrics=True, metrics_port=None)) == ()
    assert launcher.listener_ports(
        _MetricsServerArgs(
            disaggregation_mode="prefill",
            disaggregation_bootstrap_port=20000,
            enable_metrics=True,
            metrics_port=29100,
        )
    ) == (20000, 29100)

    # End-to-end through serve_rust: both the KV-events draw and the handshake
    # free_port draw receive 29100 in their exclusion sets.
    kv_excludes: list[set[int | None]] = []
    handshake_excludes: list[set[int | None]] = []

    def fake_kv_pair(ranks=1, exclude=()):
        kv_excludes.append(set(exclude))
        return "tcp://*:29200", "tcp://*:29300"

    def fake_free_port(exclude=()):
        handshake_excludes.append(set(exclude))
        return 24321

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]

        def set_ready(self, ready: bool) -> None:
            pass

    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    monkeypatch.delenv(rust.HANDSHAKE_PORT_ENV, raising=False)
    monkeypatch.delenv(rust.METRICS_PORT_ENV, raising=False)
    monkeypatch.setenv(rust.WARMUP_ENV, "off")
    monkeypatch.setattr(rust_lifecycle, "_free_kv_events_endpoint_pair", fake_kv_pair)
    monkeypatch.setattr(rust_lifecycle, "free_port", fake_free_port)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setattr(rust, "_model_config", lambda args: SimpleNamespace(hf_config=None))
    monkeypatch.setattr(
        rust, "model_facts", lambda args, model_config=None: {"model_path": args.model}
    )
    monkeypatch.setattr(
        rust,
        "server_facts",
        lambda args, **_: {
            "server_args_json": "{}",
            "data_parallel_size": 1,
            "kv_events_endpoint": "tcp://*:29200",
            "kv_events_replay_endpoint": "tcp://*:29300",
        },
    )
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda args: str(tmp_path))
    monkeypatch.setattr(rust, "launch_scheduler_ranks", lambda headless: "engine-handle")

    async def fake_supervise(*_args, **_kwargs):
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)

    metrics_args = _MetricsServerArgs(port=50123, enable_metrics=True, metrics_port=29100)
    assert asyncio.run(rust.serve_rust(metrics_args)) == 0
    assert len(kv_excludes) == 1 and 29100 in kv_excludes[0]
    assert len(handshake_excludes) == 1 and 29100 in handshake_excludes[0]


def test_launch_scheduler_ranks_cleanup_failure_logs_and_preserves_launch_error(
    monkeypatch, caplog, restore_fault_signals
):
    """A failing metrics close callback logs its failure rather than masking
    the original launch exception on startup errors or disappearing silently
    during normal shutdown."""
    recorded_err = _stub_host_rank_launch(
        monkeypatch,
        ranks=1,
        producer_configs={"plugin": {}},
        start_error=RuntimeError("ts-host spawn failed"),
        relay_close_error=OSError("relay close failed"),
        service_close_error=OSError("service close failed"),
    )
    monkeypatch.setattr(
        rust,
        "launch_headless_scheduler",
        lambda args: pytest.fail("fell back to spawned headless launcher"),
    )
    with caplog.at_level("ERROR", logger=rust.logger.name):
        with pytest.raises(RuntimeError, match="ts-host spawn failed"):
            rust.launch_scheduler_ranks(
                rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
            )
    assert recorded_err["calls"][-3:] == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]
    assert "Failed to close TokenSpeed metrics relay" in caplog.text
    assert "Failed to close TokenSpeed metrics service" in caplog.text

    caplog.clear()
    recorded_stop = _stub_host_rank_launch(
        monkeypatch,
        ranks=1,
        producer_configs={"plugin": {}},
        relay_close_error=OSError("relay shutdown failed"),
        service_close_error=OSError("service shutdown failed"),
    )
    engine = rust.launch_scheduler_ranks(
        rust.headless_server_args(FakeServerArgs(), handshake_port=24321)
    )
    with caplog.at_level("ERROR", logger=rust.logger.name):
        engine.terminate()
    assert recorded_stop["calls"][-3:] == [
        "metrics_relay.close:2.0",
        "metrics_server.should_exit:True",
        "metrics_service.close:2.0",
    ]
    assert "Failed to close TokenSpeed metrics relay" in caplog.text
    assert "Failed to close TokenSpeed metrics service" in caplog.text
