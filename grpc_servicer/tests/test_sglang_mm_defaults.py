"""Automatic worker defaults preserve explicit overrides and engine precision."""

from types import SimpleNamespace

import pytest
from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.sglang import mm_broadcast, mm_defaults, rust

_FETCH_ENV_VARS = tuple(env for spec in mm_defaults._FETCH_OPTION_SPECS for env in spec[1:3])


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_dtype_uses_effective_engine_config(dtype):
    """Verify dtype uses effective engine config."""
    assert mm_defaults.encoder_dtype(None, lambda: "torch." + dtype) == dtype


def test_dtype_override_does_not_load_model():
    """Verify dtype override does not load model."""

    def unavailable():
        """Fail if an explicit dtype override attempts to load model configuration."""
        raise AssertionError("explicit dtype must not load model")

    assert mm_defaults.encoder_dtype("float16", unavailable) == "float16"
    with pytest.raises(ValueError):
        mm_defaults.encoder_dtype("fp8", unavailable)


def test_unknown_dtype_retains_float32_but_config_errors_propagate():
    """Verify unknown dtype retains float32 but config errors propagate."""
    assert mm_defaults.encoder_dtype(None, lambda: "float8_e4m3fn") == "float32"

    def invalid_config():
        """Simulate a model configuration error that must propagate."""
        raise RuntimeError("invalid model")

    with pytest.raises(RuntimeError, match="invalid model"):
        mm_defaults.encoder_dtype(None, invalid_config)


def test_worker_thread_defaults_and_explicit_overrides():
    """Verify worker thread defaults and explicit overrides."""
    env = {}
    mm_defaults.configure_threads(env)
    assert env == {
        "SMG_SERVICER_WORKER_THREADS": "8",
        "SMG_MM_THREADS": "32",
        "SMG_MM_IMAGE_CONCURRENCY": "8",
    }
    env["SMG_MM_THREADS"] = "4"
    env["SMG_SERVICER_WORKER_THREADS"] = "1"
    mm_defaults.configure_threads(env)
    assert env["SMG_MM_THREADS"] == "4"
    assert env["SMG_SERVICER_WORKER_THREADS"] == "1"


def test_worker_launch_derives_dtype_and_admission(monkeypatch):
    """Verify worker launch derives dtype and admission."""
    monkeypatch.setenv("SMG_SGLANG_MM_PROCESSOR", "smg")
    for key in [
        "SMG_SGLANG_MM_DTYPE",
        "SMG_SGLANG_MM_MAX_INFLIGHT",
        "SMG_SERVICER_WORKER_THREADS",
        "SMG_MM_THREADS",
        "SMG_MM_IMAGE_CONCURRENCY",
        *_FETCH_ENV_VARS,
    ]:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setattr(rust, "_model_config", lambda _: SimpleNamespace(dtype="torch.bfloat16"))
    args = SimpleNamespace(model_path="model", limit_mm_data_per_request={})
    options = rust.SglangLauncher().server_extras(args, "tokenizer")
    assert options["smg_media_processor"]["encoder_dtype"] == "bfloat16"
    assert options["smg_media_processor"]["max_inflight"] == 64
    import os

    assert os.environ["SMG_MM_THREADS"] == "32"
    assert os.environ["SMG_SERVICER_WORKER_THREADS"] == "8"


def test_router_mode_leaves_threads_and_model_config_untouched(monkeypatch):
    """Verify router mode leaves threads and model config untouched."""
    monkeypatch.delenv("SMG_SGLANG_MM_PROCESSOR", raising=False)

    def unexpected(*args):
        """Fail if router mode reads worker-only model configuration."""
        raise AssertionError("worker-only defaults reached router mode")

    monkeypatch.setattr(rust, "_model_config", unexpected)
    monkeypatch.setattr(mm_defaults, "configure_threads", unexpected)
    assert rust.SglangLauncher().server_extras(SimpleNamespace(), None) == {}


def test_shm_auto_requires_worker_mode_and_honors_opt_out(monkeypatch):
    """Verify shm auto requires worker mode and honors opt out."""
    monkeypatch.delenv(mm_broadcast.ENV, raising=False)
    monkeypatch.delenv("SMG_SGLANG_MM_PROCESSOR", raising=False)
    assert not mm_broadcast.enabled()
    monkeypatch.setenv("SMG_SGLANG_MM_PROCESSOR", "smg")
    assert mm_broadcast.enabled()
    monkeypatch.setenv(mm_broadcast.ENV, "0")
    assert not mm_broadcast.enabled()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float8_e4m3fn"])
def test_rust_server_facts_advertise_effective_encoder_dtype(dtype):
    """The Rust servicer's server args carry the same precision as the Python RPC."""
    import json

    facts = rust.server_facts(SimpleNamespace(), SimpleNamespace(dtype="torch." + dtype))
    expected = "float32" if dtype == "float8_e4m3fn" else dtype
    assert json.loads(facts["server_args_json"])["multimodal_encoder_dtype"] == expected


def test_fetch_options_defaults_and_blank_env():
    """Unset or blank fetch env vars resolve to Rust servicer defaults."""
    expected = {
        "fetch_timeout_ms": 10_000,
        "video_fetch_timeout_ms": 30_000,
        "fetch_max_retries": 0,
        "fetch_initial_backoff_ms": 50,
        "fetch_max_backoff_ms": 5_000,
    }
    assert mm_defaults.fetch_options({}) == expected
    assert (
        mm_defaults.fetch_options(
            {
                "SMG_SGLANG_MM_FETCH_TIMEOUT_MS": " ",
                "SMG_MM_FETCH_TIMEOUT_MS": "",
                "SMG_SGLANG_MM_VIDEO_FETCH_TIMEOUT_MS": "",
                "SMG_MM_VIDEO_FETCH_TIMEOUT_MS": "   ",
                "SMG_SGLANG_MM_FETCH_MAX_RETRIES": " ",
                "SMG_MM_FETCH_MAX_RETRIES": "",
                "SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS": "",
                "SMG_MM_FETCH_INITIAL_BACKOFF_MS": " ",
                "SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS": " ",
                "SMG_MM_FETCH_MAX_BACKOFF_MS": "",
            }
        )
        == expected
    )


def test_fetch_options_env_precedence_and_generic_fallback():
    """SGLang-specific env vars override generic SMG_MM_* fallbacks, including zero retries."""
    assert mm_defaults.fetch_options(
        {
            "SMG_MM_FETCH_TIMEOUT_MS": "15000",
            "SMG_MM_VIDEO_FETCH_TIMEOUT_MS": "45000",
            "SMG_MM_FETCH_MAX_RETRIES": "3",
            "SMG_MM_FETCH_INITIAL_BACKOFF_MS": "100",
            "SMG_MM_FETCH_MAX_BACKOFF_MS": "2000",
        }
    ) == {
        "fetch_timeout_ms": 15_000,
        "video_fetch_timeout_ms": 45_000,
        "fetch_max_retries": 3,
        "fetch_initial_backoff_ms": 100,
        "fetch_max_backoff_ms": 2_000,
    }
    assert mm_defaults.fetch_options(
        {
            "SMG_SGLANG_MM_FETCH_TIMEOUT_MS": "20000",
            "SMG_MM_FETCH_TIMEOUT_MS": "15000",
            "SMG_SGLANG_MM_VIDEO_FETCH_TIMEOUT_MS": " ",
            "SMG_MM_VIDEO_FETCH_TIMEOUT_MS": "60000",
            "SMG_SGLANG_MM_FETCH_MAX_RETRIES": "0",
            "SMG_MM_FETCH_MAX_RETRIES": "5",
            "SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS": "250",
            "SMG_MM_FETCH_INITIAL_BACKOFF_MS": "100",
            "SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS": "250",
            "SMG_MM_FETCH_MAX_BACKOFF_MS": "2000",
        }
    ) == {
        "fetch_timeout_ms": 20_000,
        "video_fetch_timeout_ms": 60_000,
        "fetch_max_retries": 0,
        "fetch_initial_backoff_ms": 250,
        "fetch_max_backoff_ms": 250,
    }


@pytest.mark.parametrize(
    ("env_name", "bad_value"),
    [
        ("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "0"),
        ("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "-5"),
        ("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "bad"),
        ("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", "1.5"),
        ("SMG_SGLANG_MM_FETCH_TIMEOUT_MS", str(1 << 64)),
        ("SMG_MM_FETCH_TIMEOUT_MS", "0"),
        ("SMG_SGLANG_MM_VIDEO_FETCH_TIMEOUT_MS", "0"),
        ("SMG_MM_VIDEO_FETCH_TIMEOUT_MS", "bad"),
        ("SMG_SGLANG_MM_FETCH_MAX_RETRIES", "-1"),
        ("SMG_SGLANG_MM_FETCH_MAX_RETRIES", "bad"),
        ("SMG_SGLANG_MM_FETCH_MAX_RETRIES", str(1 << 32)),
        ("SMG_MM_FETCH_MAX_RETRIES", "-1"),
        ("SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS", "0"),
        ("SMG_MM_FETCH_INITIAL_BACKOFF_MS", "bad"),
        ("SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS", "0"),
        ("SMG_MM_FETCH_MAX_BACKOFF_MS", "-10"),
    ],
)
def test_fetch_options_rejects_invalid_values(env_name, bad_value):
    """Invalid integer, range, or overflow values raise ServicerConfigError naming the var."""
    with pytest.raises(ServicerConfigError, match=env_name):
        mm_defaults.fetch_options({env_name: bad_value})


def test_fetch_options_rejects_max_backoff_below_initial():
    """Backoff upper bound below initial backoff fails fast with both knob names."""
    with pytest.raises(
        ServicerConfigError,
        match=r"SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS \(200\) must be >= SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS \(500\)",
    ):
        mm_defaults.fetch_options(
            {
                "SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS": "500",
                "SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS": "200",
            }
        )
    with pytest.raises(
        ServicerConfigError,
        match=r"SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS \(5000\) must be >= SMG_MM_FETCH_INITIAL_BACKOFF_MS \(6000\)",
    ):
        mm_defaults.fetch_options({"SMG_MM_FETCH_INITIAL_BACKOFF_MS": "6000"})
    with pytest.raises(
        ServicerConfigError,
        match=r"SMG_MM_FETCH_MAX_BACKOFF_MS \(10\) must be >= SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS \(50\)",
    ):
        mm_defaults.fetch_options({"SMG_MM_FETCH_MAX_BACKOFF_MS": "10"})


def test_fetch_options_accepts_inclusive_upper_bounds_and_rejects_bad_primary():
    """Inclusive u32/u64 maxima succeed; an invalid primary env fails without falling back."""
    u32_max = (1 << 32) - 1
    u64_max = (1 << 64) - 1
    assert mm_defaults.fetch_options(
        {
            "SMG_SGLANG_MM_FETCH_TIMEOUT_MS": str(u64_max),
            "SMG_SGLANG_MM_VIDEO_FETCH_TIMEOUT_MS": str(u64_max),
            "SMG_SGLANG_MM_FETCH_MAX_RETRIES": str(u32_max),
            "SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS": str(u64_max),
            "SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS": str(u64_max),
        }
    ) == {
        "fetch_timeout_ms": u64_max,
        "video_fetch_timeout_ms": u64_max,
        "fetch_max_retries": u32_max,
        "fetch_initial_backoff_ms": u64_max,
        "fetch_max_backoff_ms": u64_max,
    }
    with pytest.raises(ServicerConfigError, match="SMG_SGLANG_MM_FETCH_TIMEOUT_MS"):
        mm_defaults.fetch_options(
            {
                "SMG_SGLANG_MM_FETCH_TIMEOUT_MS": "bad",
                "SMG_MM_FETCH_TIMEOUT_MS": "15000",
            }
        )


def test_fetch_options_overrides_merge_and_validate_strictly():
    """Valid partial overrides merge before backoff checks; invalid overrides raise ServicerConfigError."""
    # Override max_backoff above env initial_backoff (6000 > default 5000) succeeds.
    assert (
        mm_defaults.fetch_options(
            {"SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS": "6000"},
            overrides={"fetch_max_backoff_ms": 10_000},
        )["fetch_max_backoff_ms"]
        == 10_000
    )
    # Override initial_backoff below env max_backoff (20 < default 50) succeeds.
    assert (
        mm_defaults.fetch_options(
            {"SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS": "20"},
            overrides={"fetch_initial_backoff_ms": 10},
        )["fetch_initial_backoff_ms"]
        == 10
    )
    # Invalid env for an already-overridden key does not fail.
    assert (
        mm_defaults.fetch_options(
            {"SMG_SGLANG_MM_FETCH_TIMEOUT_MS": "bad"},
            overrides={"fetch_timeout_ms": 12_000},
        )["fetch_timeout_ms"]
        == 12_000
    )
    for bad_overrides, match in (
        ({"fetch_timeout_ms": 0}, "fetch_timeout_ms"),
        ({"video_fetch_timeout_ms": False}, "video_fetch_timeout_ms"),
        ({"fetch_max_retries": True}, "fetch_max_retries"),
        ({"fetch_max_retries": -1}, "fetch_max_retries"),
        ({"fetch_max_retries": 1 << 32}, "fetch_max_retries"),
        ({"fetch_initial_backoff_ms": 1.5}, "fetch_initial_backoff_ms"),
        ({"fetch_max_backoff_ms": "5000"}, "fetch_max_backoff_ms"),
    ):
        with pytest.raises(ServicerConfigError, match=match):
            mm_defaults.fetch_options({}, overrides=bad_overrides)
