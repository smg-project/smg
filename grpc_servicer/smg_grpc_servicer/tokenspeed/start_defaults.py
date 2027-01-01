"""Measured TokenSpeed start defaults applied when left unstated."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

logger = logging.getLogger(__name__)
START_DEFAULTS_ENV = "SMG_TOKENSPEED_SERVICER_DEFAULTS"
DEFAULT_PREFILL_DECODE_INTERVAL = 2
_FLAG = "--prefill-decode-interval"
_MISSING = object()
_WHY = "two decode steps per prefill chunk shorten pauses (may raise TTFT for long prompts)"


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    norm = (raw or "").strip().lower()
    if norm in ("", "auto", "on", "1", "true", "yes"):
        return True
    if norm in ("off", "engine", "0", "false", "no"):
        return False
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def _flag_in(tokens: Sequence[str]) -> bool:
    for token in tokens:
        if token == "--":
            return False
        if token.startswith("--") and token.split("=", 1)[0].replace("_", "-") == _FLAG:
            return True
    return False


def remember_cli_argv(server_args: Any, argv: Sequence[str]) -> None:
    if _flag_in(argv):
        with contextlib.suppress(AttributeError, TypeError):
            server_args._smg_prefill_decode_interval_stated = True


def _should_default_interval(args: Any, cur: Any) -> bool:
    mode = getattr(raw := getattr(args, "disaggregation_mode", None), "value", raw)
    if (str(mode).strip().lower() if mode is not None else "") not in ("", "null"):
        return False
    if getattr(args, "encoder_only", False) or getattr(args, "is_embedding", False):
        return False
    if cur is _MISSING or isinstance(cur, bool) or cur not in (None, 0):
        return False
    cmd = getattr(args, "_launch_command", None)
    tokens = cmd.split() if isinstance(cmd, str) else cmd if isinstance(cmd, (list, tuple)) else ()
    if getattr(args, "_smg_prefill_decode_interval_stated", False) or _flag_in(tokens):
        return False
    if dataclasses.is_dataclass(args) and not isinstance(args, type):
        for f in dataclasses.fields(args):
            if f.name == "prefill_decode_interval" and (d := f.default) is not dataclasses.MISSING:
                return cur is None if d is None else d == 0 and not isinstance(d, bool)
    return True


def apply_start_defaults(
    args: Any, *, environ: Mapping[str, str] | None = None, log: logging.Logger = logger
) -> dict[str, Any]:
    if getattr(args, "_smg_start_defaults_decided", False):
        return {}
    applied: dict[str, Any] = {}
    cur = getattr(args, "prefill_decode_interval", _MISSING)
    if start_defaults_enabled(environ) and _should_default_interval(args, cur):
        val, kept = DEFAULT_PREFILL_DECODE_INTERVAL, 0 if cur is None else cur
        try:
            args.prefill_decode_interval = val
        except (AttributeError, TypeError):
            kind = type(args).__name__
            log.warning(f"Start default {_FLAG} {val} cannot be set on {kind}; keeping {cur!r}")
        else:
            applied["prefill_decode_interval"] = val
            opt = f"pass {_FLAG} {kept} to override or {START_DEFAULTS_ENV}=off to opt out"
            log.info("Start default: %s %s (%s; %s)", _FLAG, val, _WHY, opt)
    with contextlib.suppress(AttributeError, TypeError):
        args._smg_start_defaults_decided = True
    return applied
