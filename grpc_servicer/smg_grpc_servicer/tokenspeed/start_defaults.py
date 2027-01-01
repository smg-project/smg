"""Measured TokenSpeed start defaults applied when left unstated."""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
import threading
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

logger = logging.getLogger(__name__)
START_DEFAULTS_ENV = "SMG_TOKENSPEED_SERVICER_DEFAULTS"
DEFAULT_PREFILL_DECODE_INTERVAL = 2
_FLAG = "--prefill-decode-interval"
_MISSING = object()
_GATE_FIELDS = ("prefill_attempt_interval", "prefill_any_attempt_interval")
_WHY = "two decode steps per prefill chunk shorten pauses (may raise TTFT for long prompts)"
_STATE_LOCK = threading.RLock()
_WEAK_STATE: dict[int, tuple[weakref.ref[Any], dict[str, bool | None]]] = {}
_STRONG_STATE: dict[int, tuple[Any, dict[str, bool | None]]] = {}
_strong_sweep_at = 64


def _drop_weak(key: int, ref: weakref.ref[Any]) -> None:
    with _STATE_LOCK:
        if (entry := _WEAK_STATE.get(key)) is not None and entry[0] is ref:
            del _WEAK_STATE[key]


def _state_for(args: Any) -> dict[str, bool | None]:
    global _strong_sweep_at
    dead: list[Any] = []
    with _STATE_LOCK:
        if (entry := _WEAK_STATE.get(key := id(args))) is not None and entry[0]() is args:
            return entry[1]
        if (strong := _STRONG_STATE.get(key)) is not None and strong[0] is args:
            return strong[1]
        state: dict[str, bool | None] = {"stated": None, "decided": False}
        try:
            _WEAK_STATE[key] = (weakref.ref(args, lambda r, k=key: _drop_weak(k, r)), state)
        except TypeError:
            if hasattr(sys, "getrefcount") and len(_STRONG_STATE) >= _strong_sweep_at:
                probe = (object(),)
                sole = sys.getrefcount(probe[0])
                stale = [k for k, e in _STRONG_STATE.items() if sys.getrefcount(e[0]) <= sole]
                dead.extend(_STRONG_STATE.pop(k)[0] for k in stale)
                _strong_sweep_at = max(64, len(_STRONG_STATE) * 2)
            _STRONG_STATE[key] = (args, state)
    return state


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    if (norm := (raw or "").strip().lower()) in ("", "auto", "on", "1", "true", "yes"):
        return True
    if norm in ("off", "engine", "0", "false", "no"):
        return False
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def remember_cli_argv(server_args: Any, argv: Sequence[str]) -> None:
    head = argv[: argv.index("--")] if "--" in argv else argv
    _state_for(server_args)["stated"] = any(
        t.startswith("--") and t.split("=", 1)[0].replace("_", "-") == _FLAG for t in head
    )


def _int_gt(obj: Any, attr: str, floor: int) -> bool:
    return isinstance(v := getattr(obj, attr, None), int) and not isinstance(v, bool) and v > floor


def _should_default_interval(args: Any, cur: Any, stated: bool | None) -> bool:
    mode = getattr(raw := getattr(args, "disaggregation_mode", None), "value", raw)
    if (str(mode).strip().lower() if mode is not None else "") not in ("", "null"):
        return False
    if getattr(args, "encoder_only", False) or getattr(args, "is_embedding", False):
        return False
    # TokenSpeed refuses a decode interval beside its prefill-delay gate (validate_prefill_delay).
    if getattr(args, "prefill_single_round", False) or any(
        getattr(args, f, None) is not None for f in _GATE_FIELDS
    ):
        return False
    # Worker pods run TokenSpeed's headless CLI at 0; mirrored rank schedulers must agree.
    mapping = getattr(args, "mapping", None)
    if _int_gt(args, "nnodes", 1) or _int_gt(mapping, "nnodes", 1) or _int_gt(args, "node_rank", 0):
        return False
    if cur is _MISSING or isinstance(cur, bool) or cur not in (None, 0):
        return False
    if stated is True or (cur == 0 and stated is not False):
        return False
    if dataclasses.is_dataclass(args) and not isinstance(args, type):
        for f in dataclasses.fields(args):
            if f.name == "prefill_decode_interval" and (d := f.default) is not dataclasses.MISSING:
                return cur is None if d is None else d == 0 and not isinstance(d, bool)
    return True


def apply_start_defaults(
    args: Any, *, environ: Mapping[str, str] | None = None, log: logging.Logger = logger
) -> dict[str, Any]:
    enabled, state = start_defaults_enabled(environ), _state_for(args)
    if state["decided"]:
        return {}
    cur = getattr(args, "prefill_decode_interval", _MISSING)
    applied: dict[str, Any] = {}
    if enabled and _should_default_interval(args, cur, state["stated"]):
        val, kept = DEFAULT_PREFILL_DECODE_INTERVAL, 0 if cur is None else cur
        try:
            args.prefill_decode_interval = val
        except (AttributeError, TypeError):
            cls = type(args).__name__
            log.warning("Start default %s %s cannot be set on %s; keeping %r", _FLAG, val, cls, cur)
        else:
            try:
                if callable(validate := getattr(args, "validate_prefill_delay", None)):
                    validate()
            except ValueError as error:
                args.prefill_decode_interval = cur
                log.info("Skipping start default %s %s: %s", _FLAG, val, error)
            except BaseException:
                args.prefill_decode_interval = cur
                raise
            else:
                opt = f"pass {_FLAG} {kept} to override or {START_DEFAULTS_ENV}=off to opt out"
                log.info("Start default: %s %s (%s; %s)", _FLAG, val, _WHY, opt)
                applied["prefill_decode_interval"] = val
    state["decided"] = True
    return applied
