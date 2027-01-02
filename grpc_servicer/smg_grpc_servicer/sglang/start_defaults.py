"""Measured SGLang start defaults applied when left unstated."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

from smg_grpc_servicer.config_view import positive_int
from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.sglang.compat import declare_server_args, resolved_server_args
from smg_grpc_servicer.sglang.config_view import EngineConfigView

logger = logging.getLogger(__name__)
START_DEFAULTS_ENV = "SMG_SGLANG_SERVICER_DEFAULTS"
_MAMBA_FLAG = "--mamba-radix-cache-strategy"
_MISSING = object()


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    norm = (raw or "").strip().lower()
    if norm in ("", "auto", "on", "1", "true", "yes"):
        return True
    if norm in ("off", "engine", "0", "false", "no"):
        return False
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def _mamba_flag_in(tokens: Sequence[str], *, stop_at_dash: bool = False) -> bool:
    for token in tokens:
        if stop_at_dash and token == "--":
            return False
        if token.startswith("--") and token.split("=", 1)[0].replace("_", "-") == _MAMBA_FLAG:
            return True
    return False


def remember_cli_argv(server_args: Any, argv: Sequence[str]) -> None:
    if _mamba_flag_in(argv, stop_at_dash=True):
        with contextlib.suppress(AttributeError, TypeError):
            server_args._smg_mamba_strategy_stated = True


_RESOLVED_FIELDS = (
    "prefill_decode_interval",
    "mamba_radix_cache_strategy",
    "hybrid_cache_checkpoints_level",
    "hybrid_cache_checkpoint_policy",
    "mamba_max_states_per_path",
)


def copy_resolved(target: dict[str, Any], server_args: Any) -> None:
    res = resolved_server_args(server_args)
    for field in _RESOLVED_FIELDS:
        val = getattr(res, field, _MISSING)
        if val is _MISSING:
            continue
        if val is None:
            target.pop(field, None)
        elif target.get(field) != val:
            target[field] = val
    val = getattr(res, "uses_mamba_radix_cache", _MISSING)
    if val is None:
        target.pop("uses_mamba_radix_cache", None)
    elif isinstance(val, bool) and target.get("uses_mamba_radix_cache") is not val:
        target["uses_mamba_radix_cache"] = val


def _choose(args: Any, field: str, value: Any, kept: Any, why: str, log: logging.Logger) -> bool:
    wrote = False
    if not getattr(args, "_resolution_finished", False):
        with contextlib.suppress(AttributeError):
            setattr(args, field, value)
            wrote = True
    flag = field.replace("_", "-")
    if not wrote and not declare_server_args(args, __name__, **{field: value}):
        log.warning(
            "Start default --%s %s cannot be set on %s; keeping %r",
            flag,
            value,
            type(args).__name__,
            kept,
        )
        return False
    log.info("Start default: --%s %s (%s; %s=off opts out)", flag, value, why, START_DEFAULTS_ENV)
    return True


def _hybrid_swa_request_cap(res: Any) -> bool:
    if not getattr(res, "disable_radix_cache", False) or getattr(
        res, "disable_hybrid_swa_memory", False
    ):
        return False
    mc = getattr(res, "_model_config", None)
    if mc is None:
        return True
    return getattr(mc, "is_hybrid_swa", None) is not False and not getattr(
        mc, "is_compressed_kv_arch", False
    )


def _decode_fast_path_places(res: Any, environ: Mapping[str, str]) -> int | None:
    mode = getattr(res, "disaggregation_mode", None) or "null"
    if (
        mode not in ("null", "decode")
        or getattr(res, "encoder_only", False)
        or getattr(res, "is_embedding", False)
        or (mode != "decode" and getattr(res, "disable_radix_cache", False))
        or _hybrid_swa_request_cap(res)
        or (getattr(res, "pp_size", 1) or 1) != 1
        or str(getattr(res, "device", "") or "").split(":", 1)[0].lower() in ("cpu", "mps")
    ):
        return None
    if (
        mode == "decode"
        and getattr(res, "disaggregation_decode_enable_radix_cache", False)
        and not getattr(res, "disable_radix_cache", False)
    ):
        forced = environ.get("SGLANG_DECODE_STATE_FREE_RADIX")
        norm = (forced or "").strip().lower()
        if norm in ("1", "true", "yes", "y", "on"):
            return None
        if norm not in ("", "0", "false", "no", "n", "off"):
            raise ServicerConfigError(
                f"SGLANG_DECODE_STATE_FREE_RADIX={forced!r}: expected 1/true/yes/y/on "
                "or 0/false/no/n/off"
            )
        if not norm and getattr(res, "decode_state_free_radix_default", False):
            return None
    decode = getattr(getattr(res, "cuda_graph_config", None), "decode", None)
    if decode is None:
        return None
    backend = getattr(decode, "backend", None)
    if backend is None or str(getattr(backend, "value", backend)).strip().lower() in (
        "",
        "disabled",
    ):
        return None
    max_bs = positive_int(getattr(decode, "max_bs", None))
    if max_bs is None:
        return None
    return max_bs * EngineConfigView(res).server_args.attention_dp_width


def apply_start_defaults(
    args: Any, *, environ: Mapping[str, str] | None = None, log: logging.Logger = logger
) -> dict[str, Any]:
    if getattr(args, "_smg_start_defaults_decided", False):
        return {}
    source = os.environ if environ is None else environ
    enabled = start_defaults_enabled(source)
    applied: dict[str, Any] = {}
    if enabled:
        res = resolved_server_args(args)
        if (
            (getattr(res, "disaggregation_mode", None) or "null") == "null"
            and not getattr(res, "encoder_only", False)
            and not getattr(res, "is_embedding", False)
        ):
            cur_interval = getattr(res, "prefill_decode_interval", None)
            if getattr(args, "prefill_decode_interval", _MISSING) is None and cur_interval in (
                None,
                0,
            ):
                why = (
                    "two decode steps per prefill chunk shorten pauses "
                    "(may raise TTFT for long prompts)"
                )
                if _choose(args, "prefill_decode_interval", 2, cur_interval, why, log):
                    applied["prefill_decode_interval"] = 2
            cmd = getattr(args, "_launch_command", None)
            stated = getattr(args, "_smg_mamba_strategy_stated", False) or (
                bool(cmd) and _mamba_flag_in(cmd.split() if isinstance(cmd, str) else cmd)
            )
            if (
                getattr(args, "mamba_radix_cache_strategy", None) == "auto"
                and not stated
                and getattr(res, "uses_mamba_radix_cache", False)
                and getattr(res, "mamba_radix_cache_strategy", None) == "extra_buffer"
                and not getattr(res, "disable_radix_cache", False)
                and not getattr(res, "disable_overlap_schedule", False)
                and (getattr(res, "pp_size", 1) or 1) == 1
            ):
                why = "fewer recurrent-state slots per request raise hybrid concurrency"
                if _choose(
                    args,
                    "mamba_radix_cache_strategy",
                    "extra_buffer_lazy",
                    "extra_buffer",
                    why,
                    log,
                ):
                    applied["mamba_radix_cache_strategy"] = "extra_buffer_lazy"
        if (
            getattr(args, "max_running_requests", _MISSING) is None
            and getattr(res, "max_running_requests", None) is None
        ):
            cap = _decode_fast_path_places(res, source)
            if cap is not None:
                why = (
                    "decode CUDA-graph fast-path ceiling; SGLang may clamp lower for "
                    "KV or state cache"
                )
                if _choose(args, "max_running_requests", cap, None, why, log):
                    applied["max_running_requests"] = cap
    with contextlib.suppress(AttributeError, TypeError):
        args._smg_start_defaults_decided = True
    return applied
