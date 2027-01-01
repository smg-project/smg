"""Measured vLLM start defaults applied when left unstated."""

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any

from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.vllm import attach_vllm_logging

logger, START_DEFAULTS_ENV = logging.getLogger(__name__), "SMG_VLLM_SERVICER_DEFAULTS"
DEFAULT_MAX_NUM_SEQS_TP1, DEFAULT_MAX_NUM_SEQS_MULTI_TP = 160, 256
_FLAG, _MISSING, _logged = "--max-num-seqs", object(), set[str]()


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    norm = (raw or "").strip().lower()
    if norm in ("", "auto", "on", "1", "true", "yes", "off", "engine", "0", "false", "no"):
        return norm in ("", "auto", "on", "1", "true", "yes")
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def _pi(val: Any, attr: str | None = None) -> int | None:
    with suppress(TypeError, ValueError):
        v: Any = val if attr is None else getattr(val, attr, None)
        return n if not isinstance(v, bool) and (n := int(v)) > 0 else None
    return None


def _attr(parsed: Any, attr: str, key: str | None = None) -> str:
    v = getattr(parsed, attr, None)
    if key is not None:
        with suppress(ValueError):
            v = json.loads(v) if isinstance(v, str) else v
        v = v.get(key) if isinstance(v, Mapping) else getattr(v, key, None)
    o = val if isinstance(val := getattr(v, "value", v), str) else getattr(v, "name", val)
    return "" if o is None or isinstance(v, bool) or isinstance(o, bool) else str(o).strip().lower()


def detect_engine_default_max_num_seqs(*, _sm10x: bool = False) -> Any:
    p: Any = None
    with suppress(ImportError):
        from vllm.platforms import current_platform as p
    try:
        if p is None or not p.is_cuda():
            return False if _sm10x else None
        if _sm10x:
            if callable(fam := getattr(p, "is_device_capability_family", None)):
                return bool(fam(100))
            cc = p.get_device_capability()
            return int(cc.major if hasattr(cc, "major") else cc[0]) == 10
        if not (mem := _pi(p.get_device_total_memory())):
            raise ValueError("unusable CUDA device memory")
        if mem >= 160 * 1024**3 or mem < 70 * 1024**3:
            return 1024 if mem >= 160 * 1024**3 else 256
        if not isinstance(name := p.get_device_name(), str) or not name.strip():
            raise ValueError(f"unusable CUDA device name {name!r}")
        return 256 if "a100" in name.lower() else 1024
    except Exception as exc:
        attach_vllm_logging()
        logger.warning("Start default probe failed (%s); leaving %s unset", exc, _FLAG)
        return True if _sm10x else None


def default_max_num_seqs_cap(parsed: Any) -> int:
    tp = _pi(parsed, "tensor_parallel_size") or 1
    return DEFAULT_MAX_NUM_SEQS_MULTI_TP if tp >= 2 else DEFAULT_MAX_NUM_SEQS_TP1


def apply_start_defaults(
    parsed: Any,
    *,
    argv: Sequence[Any] | None = None,
    explicit: bool = False,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    env, cur = os.environ if environ is None else environ, getattr(parsed, "max_num_seqs", _MISSING)
    if not start_defaults_enabled(env) or cur is _MISSING or isinstance(cur, bool) or explicit:
        return {}
    auto = (env.get(START_DEFAULTS_ENV) or "").strip().lower() in ("", "auto")
    dp, d = _pi(parsed, "data_parallel_size") or 1, _pi(parsed, "data_parallel_size_local")
    multi = getattr(parsed, "headless", False) or (_pi(parsed, "nnodes") or 1) > 1 or (d or dp) < dp
    if auto and (multi or _pi(parsed, "node_rank") or _pi(parsed, "data_parallel_start_rank")):
        return {}
    for a in argv or ():
        if a == "--":
            break
        if isinstance(a, str) and a[:2] == "--" and a.split("=", 1)[0].replace("_", "-") == _FLAG:
            return {}
    cap, cc, m = default_max_num_seqs_cap(parsed), "compilation_config", "cudagraph_mode"
    cap_raw = _attr(parsed, k := "max_cudagraph_capture_size") or _attr(parsed, cc, k)
    r, t, c = _attr(parsed, "runner"), _attr(parsed, "task"), _attr(parsed, "convert")
    bad = getattr(parsed, "enforce_eager", False) or getattr(parsed, "speculative_config", None)
    bad = bad or (_attr(parsed, m) or _attr(parsed, cc, m)) in ("0", "none")
    bad = bad or (cap_raw and not _pi(cap_raw)) or (_pi(parsed, "pipeline_parallel_size") or 1) != 1
    bad = bad or (_pi(parsed, "max_num_batched_tokens") or cap + 1) <= cap
    bad = bad or c not in ("", "auto", "none") or bool({r, t} - {"", "auto", "generate"})
    bad = bad or _attr(parsed, "kv_transfer_config", "kv_role") == "kv_producer"
    bad = bad or _attr(parsed, "ec_transfer_config", "ec_role") == "ec_producer"
    res = None if bad else (_pi(cur) if cur is not None else detect_engine_default_max_num_seqs())
    if not res or res <= cap or detect_engine_default_max_num_seqs(_sm10x=True):
        return {}
    if not (rt := _attr(parsed, "runner_type") or (r if r == "generate" else "")):
        try:
            from vllm.engine.arg_utils import AsyncEngineArgs

            ns = argparse.Namespace(**vars(parsed))
            ns.model = getattr(ns, "model_tag", None) or getattr(ns, "model", None)
            rt = _attr(AsyncEngineArgs.from_cli_args(ns).create_model_config(), "runner_type")
        except Exception as exc:
            if not isinstance(exc, ImportError):
                attach_vllm_logging()
                logger.warning("Start default probe failed (%s); leaving %s unset", exc, _FLAG)
    if rt != "generate":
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
