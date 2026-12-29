"""CPU-only unit tests for mock SGLang managed EPD setup helpers."""

from __future__ import annotations

import json
from importlib import import_module
from types import SimpleNamespace

import pytest
from infra.constants import ENV_MOCK_WIRE, ConnectionMode, Runtime, WorkerType
from infra.no_startup_profile import no_startup_profile  # noqa: F401
from infra.worker import Worker

setup = import_module("fixtures.setup_backend")

_MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def _mock_worker(
    worker_type: WorkerType,
    *,
    port: int,
    bootstrap_port: int | None = None,
    host: str = "127.0.0.1",
) -> Worker:
    return Worker(
        model_id=_MODEL,
        engine="mock",
        host=host,
        port=port,
        gpu_ids=[],
        mode=ConnectionMode.GRPC,
        worker_type=worker_type,
        bootstrap_port=bootstrap_port,
    )


def test_effective_mock_wire_prefers_last_class_override_over_lane_env(monkeypatch):
    monkeypatch.setenv(ENV_MOCK_WIRE, "vllm")
    assert setup._effective_mock_wire(None) == "vllm"
    assert setup._effective_mock_wire(["--engine", "realistic"]) == "vllm"
    assert setup._effective_mock_wire(["--grpc-wire", "sglang"]) == "sglang"
    assert (
        setup._effective_mock_wire(["--grpc-wire", "sglang", "--grpc-wire", "tokenspeed"])
        == "tokenspeed"
    )
    monkeypatch.delenv(ENV_MOCK_WIRE, raising=False)
    assert setup._effective_mock_wire(None) is None


@pytest.mark.parametrize(
    ("host", "expected_receive_endpoint"),
    [
        ("127.0.0.1", "http://127.0.0.1:31901"),
        ("::1", "http://[::1]:31901"),
    ],
)
def test_sglang_prepared_info_patch_populates_role_capabilities_and_pairing(
    host, expected_receive_endpoint
):
    encode = _mock_worker(WorkerType.ENCODE, port=31001, bootstrap_port=31901, host=host)
    prefill = _mock_worker(WorkerType.PREFILL, port=31002, bootstrap_port=31902, host=host)
    decode = _mock_worker(WorkerType.DECODE, port=31003, host=host)

    encode_patch = setup._sglang_prepared_info_patch(encode)
    prefill_patch = setup._sglang_prepared_info_patch(prefill)
    decode_patch = setup._sglang_prepared_info_patch(decode)

    encode_cap = json.loads(encode_patch["sglang_prepared"])
    prefill_cap = json.loads(prefill_patch["sglang_prepared"])
    decode_cap = json.loads(decode_patch["sglang_prepared"])

    assert encode_cap["role"] == "encoder"
    assert encode_cap["receive_endpoint"] == expected_receive_endpoint
    assert encode_cap["bootstrap_host"] == host
    assert encode_cap["bootstrap_port"] == 31901
    assert encode_patch["mm_processor"] == "smg"
    assert encode_patch["mm_media_ref_schemes"] == "http,https,data"
    assert encode_patch["supports_vision"] is True
    assert "sglang_prepared_key" not in encode_patch

    assert prefill_cap["role"] == "prefill"
    assert prefill_cap["bootstrap_port"] == 31902
    assert decode_cap["role"] == "decode"
    assert "bootstrap_port" not in decode_cap
    assert prefill_patch["sglang_prepared_key"] == decode_patch["sglang_prepared_key"]
    assert prefill_patch["supports_vision"] is True
    assert decode_patch["supports_vision"] is True

    for key in (
        "model_revision",
        "processor_contract",
        "layout_contract",
        "embedding_dtype",
        "kv_backend",
        "embedding_backend",
        "topology_contract",
        "tp_size",
        "ready",
    ):
        assert encode_cap[key] == prefill_cap[key] == decode_cap[key]


def test_sglang_prepared_info_patch_rejects_regular_worker():
    regular = _mock_worker(WorkerType.REGULAR, port=31000)
    with pytest.raises(ValueError, match="unsupported SGLang EPD worker type"):
        setup._sglang_prepared_info_patch(regular)


def test_has_cli_flag_detects_separate_and_equals_forms():
    assert setup._has_cli_flag(["--backend", "sglang"], "--backend")
    assert setup._has_cli_flag(["--backend=sglang"], "--backend")
    assert not setup._has_cli_flag(["--prefill-policy", "round_robin"], "--backend")
    assert not setup._has_cli_flag(None, "--backend")


@pytest.mark.parametrize(
    ("wire", "initial_gw_args", "expect_patch", "expect_gw_args"),
    [
        ("sglang", None, True, ["--backend", "sglang"]),
        (
            "sglang",
            ["--prefill-policy", "round_robin", "--backend", "sglang"],
            True,
            ["--prefill-policy", "round_robin", "--backend", "sglang"],
        ),
        (
            "sglang",
            ["--prefill-policy", "round_robin", "--runtime", "vllm"],
            True,
            ["--prefill-policy", "round_robin", "--runtime", "vllm"],
        ),
        ("vllm", ["--prefill-policy", "round_robin"], False, ["--prefill-policy", "round_robin"]),
    ],
)
def test_setup_epd_configures_mock_sglang_fleet_only_on_sglang_wire(
    monkeypatch, wire, initial_gw_args, expect_patch, expect_gw_args
):
    monkeypatch.delenv(ENV_MOCK_WIRE, raising=False)
    events: list[tuple[str, object]] = []
    next_port = [31100]

    def start_workers(**kwargs):
        port = next_port[0]
        next_port[0] += 1
        worker_type = kwargs["worker_type"]
        bootstrap = port + 1000 if worker_type != WorkerType.DECODE else None
        worker = _mock_worker(worker_type, port=port, bootstrap_port=bootstrap)
        worker.admin_port = port + 2000
        worker.stop = lambda: None
        return [worker]

    monkeypatch.setattr(setup, "get_model_spec", lambda _: {"tp": 1, "startup_timeout": 10})
    monkeypatch.setattr(setup, "_start_workers_tracked", start_workers)
    monkeypatch.setattr(
        setup,
        "_configure_mock_sglang_epd",
        lambda workers: events.append(("patch", [w.worker_type for w in workers])),
    )
    monkeypatch.setattr(
        setup,
        "_start_gateway",
        lambda _gw, gw_cfg, **_kw: events.append(("gateway", gw_cfg["extra_args"])),
    )
    monkeypatch.setattr(setup, "_wait_for_serving", lambda *_a: None)
    monkeypatch.setattr(setup, "_make_openai_client", lambda _gw: None)

    gateway = SimpleNamespace(base_url="http://127.0.0.1:30000", shutdown=lambda: None)
    gen = setup._setup_epd(
        _MODEL,
        _MODEL,
        Runtime.MOCK,
        ConnectionMode.GRPC,
        (1, 1, 1),
        {**setup._WORKER_DEFAULTS, "extra_engine_args": ["--grpc-wire", wire]},
        {**setup._GW_DEFAULTS, "extra_args": initial_gw_args},
        gateway,
        None,
    )
    next(gen)
    gen.close()

    if expect_patch:
        assert events == [
            ("patch", [WorkerType.ENCODE, WorkerType.PREFILL, WorkerType.DECODE]),
            ("gateway", expect_gw_args),
        ]
    else:
        assert events == [("gateway", expect_gw_args)]
