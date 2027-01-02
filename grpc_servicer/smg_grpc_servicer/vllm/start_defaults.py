"""Measured vLLM start defaults applied when left unstated."""

import argparse
import importlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any

from smg_grpc_servicer.hostport import host_flags, split_tcp_host_port
from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.vllm import attach_vllm_logging, settle_logging

logger, START_DEFAULTS_ENV = logging.getLogger(__name__), "SMG_VLLM_SERVICER_DEFAULTS"
DEFAULT_MAX_NUM_SEQS_TP1, DEFAULT_MAX_NUM_SEQS_MULTI_TP = 160, 256
_FLAG, _MISSING, _logged = "--max-num-seqs", object(), set[str]()
_RANKS = ("node_rank", "data_parallel_start_rank")
_LB = ("data_parallel_hybrid_lb", "data_parallel_external_lb")
_RAY = ("data_parallel_backend", "distributed_executor_backend")


class RunnerProbeFailed:
    """A runner lookup that ran and failed; ``None`` in the handoff means none ran."""

    def __init__(self, err: BaseException) -> None:
        msg = " ".join(str(err).split())
        why = f"{type(err).__name__}: {msg}" if msg else type(err).__name__
        self.note = f"runner type unresolved ({why}); treated as generate"


RunnerLookup = str | RunnerProbeFailed


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    norm = (raw or "").strip().lower()
    if norm in ("", "auto", "on", "1", "true", "yes", "off", "engine", "0", "false", "no"):
        return norm in ("", "auto", "on", "1", "true", "yes")
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def _pi(val: Any, attr: str | None = None, zero: bool = False) -> int | None:
    with suppress(TypeError, ValueError):
        v: Any = val if attr is None else getattr(val, attr, None)
        return n if not isinstance(v, bool) and (n := int(v)) >= (0 if zero else 1) else None
    return None


def _attr(parsed: Any, attr: str, key: str | None = None) -> str:
    v = getattr(parsed, attr, None)
    if key is not None:
        with suppress(ValueError):
            v = json.loads(v) if isinstance(v, str) else v
        v = v.get(key) if isinstance(v, Mapping) else getattr(v, key, None)
    o = val if isinstance(val := getattr(v, "value", v), str) else getattr(v, "name", val)
    return "" if o is None or isinstance(v, bool) or isinstance(o, bool) else str(o).strip().lower()


def _local(parsed: Any, attr: str, empty: bool = False, ep: bool = False) -> bool:
    if not (raw := _attr(parsed, attr)) or (ep and raw.startswith("ipc://")):
        return empty or bool(raw)
    h = split_tcp_host_port(raw)[0] if ep and raw.startswith("tcp://") else ("" if ep else raw)
    return bool(h) and host_flags(h[1:-1] if h[:1] == "[" and h[-1:] == "]" else h)[0]


def _probe_platform(res: int | None) -> int | None:
    p = importlib.import_module("vllm.platforms").current_platform
    if not p.is_cuda():
        return None
    if callable(fam := getattr(p, "is_device_capability_family", None)):
        if fam(100):
            return None
        if callable(gc := getattr(p, "get_device_capability", None)) and gc() is None:
            raise ValueError("unusable CUDA device capability")
    elif int(cc.major if hasattr(cc := p.get_device_capability(), "major") else cc[0]) == 10:
        return None
    if res is not None:
        return res
    if not (mem := _pi(p.get_device_total_memory())):
        raise ValueError("unusable CUDA device memory")
    if mem >= 160 * 1024**3 or mem < 70 * 1024**3:
        return 1024 if mem >= 160 * 1024**3 else 256
    if not isinstance(name := p.get_device_name(), str) or not name.strip():
        raise ValueError(f"unusable CUDA device name {name!r}")
    return 256 if "a100" in name.lower() else 1024


def resolve_runner_type(parsed: Any) -> str:
    """Resolve vLLM's ``runner_type`` for ``--runner auto`` launches."""
    tag, raw = getattr(parsed, "model_tag", None), getattr(parsed, "model", None)
    m = tag if isinstance(tag, str) and tag.strip() else raw
    m = None if isinstance(m, str) and not m.strip() else m
    ns = argparse.Namespace(**{**vars(parsed), "model": m})
    cfg = importlib.import_module("vllm.engine.arg_utils").AsyncEngineArgs.from_cli_args(ns)
    if not (rt := _attr(cfg.create_model_config(), "runner_type")):
        raise ValueError("unusable runner_type")
    return rt


def _headless_is_local(parsed: Any) -> bool:
    dp, d = _pi(parsed, "data_parallel_size") or 1, _pi(parsed, "data_parallel_size_local", True)
    ok = d == dp or (getattr(parsed, "data_parallel_size_local", None) is None and dp == 1)
    ok = ok and _local(parsed, "data_parallel_address") and _local(parsed, "master_addr", True)
    ok = ok and _local(parsed, "headless_client_handshake_address", True, True)
    return ok and all(_attr(parsed, k) != "ray" for k in _RAY)


def default_max_num_seqs_cap(parsed: Any) -> int:
    tp = _pi(parsed, "tensor_parallel_size") or 1
    return DEFAULT_MAX_NUM_SEQS_MULTI_TP if tp >= 2 else DEFAULT_MAX_NUM_SEQS_TP1


def apply_start_defaults(
    parsed: Any,
    *,
    argv: Sequence[Any] | None = None,
    explicit: bool = False,
    environ: Mapping[str, str] | None = None,
    runner_out: list[RunnerLookup] | None = None,
) -> dict[str, Any]:
    env, cur = os.environ if environ is None else environ, getattr(parsed, "max_num_seqs", _MISSING)
    if not start_defaults_enabled(env) or cur is _MISSING or isinstance(cur, bool) or explicit:
        return {}
    dp, d = _pi(parsed, "data_parallel_size") or 1, _pi(parsed, "data_parallel_size_local", True)
    g, headless = getattr, bool(getattr(parsed, "headless", False))
    multi = (_pi(parsed, "nnodes") or 1) > 1 or (d is not None and d < dp)
    multi = multi or any(_pi(parsed, k) for k in _RANKS) or any(g(parsed, k, False) for k in _LB)
    multi = multi or g(parsed, "data_parallel_rank", None) is not None
    multi = multi or _attr(parsed, "distributed_executor_backend") == "external_launcher"
    if (env.get(START_DEFAULTS_ENV) or "").strip().lower() in ("", "auto") and (multi or headless):
        return {}
    if headless and not multi:
        multi = not _headless_is_local(parsed)
    for a in argv or ():
        if a == "--":
            break
        if isinstance(a, str) and a[:2] == "--" and a.split("=", 1)[0].replace("_", "-") == _FLAG:
            return {}
    cap, cc, m = default_max_num_seqs_cap(parsed), "compilation_config", "cudagraph_mode"
    cap_raw = _attr(parsed, k := "max_cudagraph_capture_size") or _attr(parsed, cc, k)
    r, t, c = _attr(parsed, "runner"), _attr(parsed, "task"), _attr(parsed, "convert")
    bad = getattr(parsed, "enforce_eager", False) or getattr(parsed, "speculative_config", None)
    bad = bad or _attr(parsed, m) in ("0", "none") or _attr(parsed, cc, m) in ("0", "none")
    bad = bad or (cap_raw and not _pi(cap_raw)) or (_pi(parsed, "pipeline_parallel_size") or 1) != 1
    bad = bad or (_pi(parsed, "max_num_batched_tokens") or cap + 1) <= cap
    bad = bad or c not in ("", "auto", "none") or bool({r, t} - {"", "auto", "generate"})
    bad = bad or _attr(parsed, "kv_transfer_config", "kv_role") == "kv_producer"
    bad = bad or _attr(parsed, "ec_transfer_config", "ec_role") == "ec_producer"
    res = _pi(cur) if cur is not None else None
    if bad or (cur is not None and (not res or res <= cap)):
        return {}
    rt: str | None = None
    try:
        if not (res := _probe_platform(res)) or res <= cap:
            return {}
        if not (rt := _attr(parsed, "runner_type") or (r if r == "generate" else "")):
            rt = resolve_runner_type(parsed)
    except Exception as exc:
        if multi:
            msg = f"Multi-node start default probe failed ({exc}); pass shared {_FLAG} on every pod"
            raise ServicerConfigError(f"{msg} or set {START_DEFAULTS_ENV}=off") from exc
        (settle_logging if headless else attach_vllm_logging)()
        if rt == "":
            logger.debug("Runner type probe failed (%s)", type(exc).__name__, exc_info=True)
            if runner_out is not None:
                runner_out.append(RunnerProbeFailed(exc))
        logger.warning("Start default probe failed (%s); leaving %s unset", exc, _FLAG)
        return {}
    if runner_out is not None:
        runner_out.append(rt)
    if rt != "generate":
        return {}
    try:
        parsed.max_num_seqs = cap
    except (AttributeError, TypeError):
        (settle_logging if headless else attach_vllm_logging)()
        logger.warning("Start default %s %s cannot be set; keeping %r", _FLAG, cap, cur)
        return {}
    why = f"CUDA-graph headroom; default was {res}; override: {_FLAG} or {START_DEFAULTS_ENV}=off"
    if (msg := f"Start default: {_FLAG} {cap} ({why})") not in _logged:
        _logged.add(msg)
        attach_vllm_logging()
        logger.info("%s", msg)
    return {"max_num_seqs": cap}
