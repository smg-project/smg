"""Defaults scoped to SGLang Rust media pipelines.

Resolve the effective engine dtype, thread defaults, and media fetch timeout
and retry options, rather than guessing from quantized weight storage or a
model name. Explicit overrides retain their original semantics.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, MutableMapping
from typing import Any

from smg_grpc_servicer.rust_lifecycle import ServicerConfigError, env_int

logger = logging.getLogger(__name__)

DEFAULT_FETCH_TIMEOUT_MS = 10_000
DEFAULT_VIDEO_FETCH_TIMEOUT_MS = 30_000
DEFAULT_FETCH_MAX_RETRIES = 0
DEFAULT_FETCH_INITIAL_BACKOFF_MS = 50
DEFAULT_FETCH_MAX_BACKOFF_MS = 5_000

_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1

# (processor_options key, sglang env var, generic SMG fallback env var, default, minimum, maximum)
_FETCH_OPTION_SPECS: tuple[tuple[str, str, str, int, int, int], ...] = (
    (
        "fetch_timeout_ms",
        "SMG_SGLANG_MM_FETCH_TIMEOUT_MS",
        "SMG_MM_FETCH_TIMEOUT_MS",
        DEFAULT_FETCH_TIMEOUT_MS,
        1,
        _U64_MAX,
    ),
    (
        "video_fetch_timeout_ms",
        "SMG_SGLANG_MM_VIDEO_FETCH_TIMEOUT_MS",
        "SMG_MM_VIDEO_FETCH_TIMEOUT_MS",
        DEFAULT_VIDEO_FETCH_TIMEOUT_MS,
        1,
        _U64_MAX,
    ),
    (
        "fetch_max_retries",
        "SMG_SGLANG_MM_FETCH_MAX_RETRIES",
        "SMG_MM_FETCH_MAX_RETRIES",
        DEFAULT_FETCH_MAX_RETRIES,
        0,
        _U32_MAX,
    ),
    (
        "fetch_initial_backoff_ms",
        "SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS",
        "SMG_MM_FETCH_INITIAL_BACKOFF_MS",
        DEFAULT_FETCH_INITIAL_BACKOFF_MS,
        1,
        _U64_MAX,
    ),
    (
        "fetch_max_backoff_ms",
        "SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS",
        "SMG_MM_FETCH_MAX_BACKOFF_MS",
        DEFAULT_FETCH_MAX_BACKOFF_MS,
        1,
        _U64_MAX,
    ),
)


def _validate_override_int(
    key: str,
    value: Any,
    *,
    minimum: int,
    maximum: int,
) -> int:
    """Validate an explicit integer fetch option override (rejecting bool/float/str/out-of-range)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ServicerConfigError(f"{key}={value!r} is not a whole number")
    if value < minimum:
        raise ServicerConfigError(f"{key}={value!r} must be at least {minimum}")
    if value > maximum:
        raise ServicerConfigError(f"{key}={value!r} must be at most {maximum}")
    return value


def _resolve_fetch_env_int(
    source: Mapping[str, str],
    primary_env: str,
    fallback_env: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> tuple[int, str]:
    """Read an integer media-fetch knob: SGLang-specific env > generic SMG env > default."""
    for env_name in (primary_env, fallback_env):
        raw = source.get(env_name)
        if raw is None or not raw.strip():
            continue
        value = env_int(env_name, default, environ=source, minimum=minimum)
        if value > maximum:
            raise ServicerConfigError(f"{env_name}={raw!r} must be at most {maximum}")
        return value, env_name
    return default, primary_env


def fetch_options(
    environ: Mapping[str, str] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Resolve and validate media fetch timeout and retry options for SGLang Rust media pipelines.

    Non-``None`` entries in ``overrides`` take precedence over environment variables and are
    validated strictly before enforcing ``fetch_max_backoff_ms >= fetch_initial_backoff_ms``
    on the merged effective values.
    """
    source = os.environ if environ is None else environ
    values: dict[str, int] = {}
    sources: dict[str, str] = {}
    for key, primary_env, fallback_env, default, minimum, maximum in _FETCH_OPTION_SPECS:
        override = None if overrides is None else overrides.get(key)
        if override is not None:
            values[key] = _validate_override_int(key, override, minimum=minimum, maximum=maximum)
            sources[key] = key
            continue
        value, label = _resolve_fetch_env_int(
            source, primary_env, fallback_env, default, minimum=minimum, maximum=maximum
        )
        values[key] = value
        sources[key] = label
    if values["fetch_max_backoff_ms"] < values["fetch_initial_backoff_ms"]:
        raise ServicerConfigError(
            f"{sources['fetch_max_backoff_ms']} ({values['fetch_max_backoff_ms']}) must be >= "
            f"{sources['fetch_initial_backoff_ms']} ({values['fetch_initial_backoff_ms']})"
        )
    return values


def encoder_dtype(override: str | None, model_dtype: Callable[[], Any]) -> str:
    """Resolve the effective engine dtype unless an explicit supported override is set."""
    supported = {"float32", "bfloat16", "float16"}
    if override is not None:
        value = override.strip().lower()
        if value not in supported:
            raise ValueError("SMG_SGLANG_MM_DTYPE must be float32, bfloat16 or float16")
        return value
    # ModelConfig applies the model's dtype and any explicit engine --dtype.
    # Configuration/load errors must propagate, not silently change precision.
    value = str(model_dtype()).removeprefix("torch.").lower()
    if value in supported:
        return value
    logger.warning("Unsupported model media dtype %s; retaining float32 transport", value)
    return "float32"


def configure_threads(environ: MutableMapping[str, str] | None = None) -> None:
    """Set worker-local defaults before pipeline creation, preserving explicit settings."""
    # Set before creating the native pipeline/runtime or spawning scheduler
    # ranks. Do not change shared defaults for Router, Python or vLLM processes.
    environ = os.environ if environ is None else environ
    for name, value in {
        "SMG_SERVICER_WORKER_THREADS": "8",
        "SMG_MM_THREADS": "32",
        "SMG_MM_IMAGE_CONCURRENCY": "8",
    }.items():
        environ.setdefault(name, value)
