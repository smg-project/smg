"""Measured TokenSpeed start defaults applied when left unstated."""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

logger = logging.getLogger(__name__)
START_DEFAULTS_ENV = "SMG_TOKENSPEED_SERVICER_DEFAULTS"
DEFAULT_PREFILL_DECODE_INTERVAL = 2
_FLAG = "--prefill-decode-interval"
_SKIP_FLAGS = ("encoder_only", "is_embedding", "prefill_single_round")
_GATE_FIELDS = ("prefill_attempt_interval", "prefill_any_attempt_interval")
_WHY = "two decode steps per prefill chunk shorten pauses (may raise TTFT for long prompts)"
_State = dict[str, bool]
_STATE_LOCK = threading.RLock()
_WEAK_STATE: dict[int, tuple[weakref.ref[Any], _State]] = {}
_LAUNCH_STATE: ContextVar[tuple[tuple[Any, _State], ...]] = ContextVar("_LAUNCH_STATE", default=())


def _drop_weak(key: int, ref: weakref.ref[Any]) -> None:
    with _STATE_LOCK:
        if _WEAK_STATE.get(key, (None,))[0] is ref:
            del _WEAK_STATE[key]


def _tracked_state(args: Any) -> _State | None:
    with _STATE_LOCK:
        if (entry := _WEAK_STATE.get(key := id(args))) is not None and entry[0]() is args:
            return entry[1]
        try:
            _WEAK_STATE[key] = (weakref.ref(args, lambda r, k=key: _drop_weak(k, r)), state := {})
            return state
        except TypeError:
            return next((s for obj, s in reversed(_LAUNCH_STATE.get()) if obj is args), None)


@contextmanager
def launch_context(server_args: Any, argv: Sequence[str] | None = None) -> Iterator[None]:
    pushed = _tracked_state(server_args) is None
    token = _LAUNCH_STATE.set((*_LAUNCH_STATE.get(), (server_args, {}))) if pushed else None
    try:
        if argv is not None:
            remember_cli_argv(server_args, argv)
        yield
    finally:
        if token is not None:
            _LAUNCH_STATE.reset(token)


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    if (norm := (raw or "").strip().lower()) in ("", "auto", "on", "1", "true", "yes"):
        return True
    if norm in ("off", "engine", "0", "false", "no"):
        return False
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def remember_cli_argv(server_args: Any, argv: Sequence[str]) -> None:
    if (state := _tracked_state(server_args)) is not None:
        head = argv[: argv.index("--")] if "--" in argv else argv
        state["stated"] = any(
            t.startswith("--") and t.split("=", 1)[0].replace("_", "-") == _FLAG for t in head
        )


def _should_default_interval(args: Any, cur: Any, stated: bool | None) -> bool:
    if isinstance(cur, bool) or (cur, stated) not in ((None, None), (None, False), (0, False)):
        return False
    mode = getattr(raw := getattr(args, "disaggregation_mode", None), "value", raw)
    mapping = getattr(args, "mapping", None)
    # TokenSpeed rejects decode intervals beside prefill-delay gates; multi-node pods stay at 0.
    if (
        ("" if mode is None else str(mode).strip().lower()) not in ("", "null")
        or any(getattr(args, f, False) for f in _SKIP_FLAGS)
        or any(getattr(args, f, None) is not None for f in _GATE_FIELDS)
        or any(
            isinstance(v := getattr(o, a, None), int) and not isinstance(v, bool) and v > n
            for o, a, n in ((args, "nnodes", 1), (mapping, "nnodes", 1), (args, "node_rank", 0))
        )
    ):
        return False
    if dataclasses.is_dataclass(args) and not isinstance(args, type):
        for f in dataclasses.fields(args):
            if f.name == "prefill_decode_interval" and (d := f.default) is not dataclasses.MISSING:
                return cur is None if d is None else d == 0 and not isinstance(d, bool)
    return True


def apply_start_defaults(
    args: Any, *, environ: Mapping[str, str] | None = None, log: logging.Logger = logger
) -> dict[str, Any]:
    enabled, tracked = start_defaults_enabled(environ), _tracked_state(args)
    if (state := {} if tracked is None else tracked).get("decided"):
        return {}
    cur, applied = getattr(args, "prefill_decode_interval", False), {}
    if enabled and _should_default_interval(args, cur, state.get("stated")):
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
            except BaseException as error:
                args.prefill_decode_interval = cur
                if not isinstance(error, ValueError):
                    raise
                log.info("Skipping start default %s %s: %s", _FLAG, val, error)
            else:
                opt = f"pass {_FLAG} {kept} to override or {START_DEFAULTS_ENV}=off to opt out"
                log.info("Start default: %s %s (%s; %s)", _FLAG, val, _WHY, opt)
                applied["prefill_decode_interval"] = val
    state["decided"] = True
    return applied
