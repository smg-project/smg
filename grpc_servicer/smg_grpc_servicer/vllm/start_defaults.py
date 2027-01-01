"""Measured vLLM start defaults applied when left unstated."""

import json
import logging
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any

from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.vllm import attach_vllm_logging

logger = logging.getLogger(__name__)
START_DEFAULTS_ENV = "SMG_VLLM_SERVICER_DEFAULTS"
DEFAULT_MAX_NUM_SEQS_TP1, DEFAULT_MAX_NUM_SEQS_MULTI_TP = 160, 256
_FLAG, _MISSING, _logged = "--max-num-seqs", object(), set[str]()


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    norm = (raw or "").strip().lower()
    if norm in ("", "auto", "on", "1", "true", "yes", "off", "engine", "0", "false", "no"):
        return norm in ("", "auto", "on", "1", "true", "yes")
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def _pos_int(val: Any) -> int | None:
    with suppress(TypeError, ValueError):
        return n if not isinstance(val, bool) and (n := int(val)) > 0 else None
    return None


def _attr(parsed: Any, attr: str, key: str | None = None) -> str:
    v = getattr(parsed, attr, None)
    if key is not None:
        with suppress(ValueError):
            v = json.loads(v) if isinstance(v, str) else v
        v = v.get(key) if isinstance(v, Mapping) else getattr(v, key, None)
    if v is None or isinstance(v, bool):
        return ""
    val = getattr(v, "value", v)
    out = val if isinstance(val, str) else getattr(v, "name", val)
    return "" if out is None or isinstance(out, bool) else str(out).strip().lower()


def detect_engine_default_max_num_seqs() -> int | None:
    with suppress(Exception):
        from vllm.platforms import current_platform

        if current_platform.is_cuda():
            with suppress(Exception):
                if mem := _pos_int(current_platform.get_device_total_memory()):
                    return 1024 if mem >= 70 * 1024**3 else 256 if mem >= 20 * 1024**3 else None
            cc = current_platform.get_device_capability()
            raw = (cc.major, cc.minor) if hasattr(cc, "major") else cc
            if isinstance(raw, tuple) and (9, 0) <= (int(raw[0]), int(raw[1])) < (12, 0):
                return 1024
    return None


def default_max_num_seqs_cap(parsed: Any) -> int:
    tp = _pos_int(getattr(parsed, "tensor_parallel_size", None)) or 1
    return DEFAULT_MAX_NUM_SEQS_MULTI_TP if tp >= 2 else DEFAULT_MAX_NUM_SEQS_TP1


def apply_start_defaults(
    parsed: Any,
    *,
    argv: Sequence[Any] | None = None,
    explicit: bool = False,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    cur = getattr(parsed, "max_num_seqs", _MISSING)
    if not start_defaults_enabled(environ) or cur is _MISSING or isinstance(cur, bool) or explicit:
        return {}
    for t in argv or ():
        if t == "--":
            break
        if isinstance(t, str) and t[:2] == "--" and t.split("=", 1)[0].replace("_", "-") == _FLAG:
            return {}
    cap = default_max_num_seqs_cap(parsed)
    if (
        getattr(parsed, "enforce_eager", False)
        or getattr(parsed, "speculative_config", None)
        or _attr(parsed, "cudagraph_mode") in ("0", "none")
        or _attr(parsed, "compilation_config", "cudagraph_mode") in ("0", "none")
        or (_pos_int(getattr(parsed, "max_num_batched_tokens", None)) or cap + 1) <= cap
        or (_pos_int(getattr(parsed, "pipeline_parallel_size", None)) or 1) != 1
        or _attr(parsed, "kv_transfer_config", "kv_role") == "kv_producer"
        or _attr(parsed, "ec_transfer_config", "ec_role") == "ec_producer"
        or {_attr(parsed, "runner"), _attr(parsed, "task")} - {"", "auto", "generate"}
        or _attr(parsed, "convert") not in ("", "auto", "none")
        or not (res := _pos_int(cur) if cur is not None else detect_engine_default_max_num_seqs())
        or res <= cap
    ):
        return {}
    try:
        parsed.max_num_seqs = cap
    except (AttributeError, TypeError):
        logger.warning("Start default %s %s cannot be set; keeping %r", _FLAG, cap, cur)
        return {}
    why = f"CUDA-graph headroom; default was {res}; override: {_FLAG} or {START_DEFAULTS_ENV}=off"
    if (msg := f"Start default: {_FLAG} {cap} ({why})") not in _logged:
        _logged.add(msg)
        attach_vllm_logging()
        logger.info("%s", msg)
    return {"max_num_seqs": cap}
