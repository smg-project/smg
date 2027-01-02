"""Measured TokenSpeed start defaults applied when left unstated."""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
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


@dataclasses.dataclass(slots=True)
class _Entry:
    stated: bool | None = None
    decided: bool = False


@dataclasses.dataclass(slots=True)
class _ArgLock:
    lock: threading.RLock = dataclasses.field(default_factory=threading.RLock)
    refs: int = 0


class _ActiveArgs(threading.local):
    def __init__(self) -> None:
        self.pending: dict[int, dict[int, _Entry | StartDefaultsState]] = {}
        self.locks: dict[int, int] = {}


_STATE_LOCK = threading.RLock()
_ARG_LOCKS: dict[int, _ArgLock] = {}
_WEAK_STATE: dict[int, tuple[weakref.ref[Any], _Entry]] = {}
_LAUNCH_STATE: ContextVar[tuple[tuple[Any, _Entry, _Entry | None], ...]] = ContextVar(
    "_LAUNCH_STATE", default=()
)
_ACTIVE = _ActiveArgs()


class StartDefaultsState:
    """Caller-owned start-default state for non-weakrefable argument objects.

    Keeps each non-weakrefable args object passed with it alive until the state is dropped, so
    keep one per launch. Weakrefable args never use it. Inside a ``launch_context`` for the same
    args, CLI provenance stays scoped to the context while completed decisions are shared with any
    state passed to the context or to ``apply_start_defaults``.
    """

    def __init__(self) -> None:
        self._entries: dict[int, tuple[Any, _Entry]] = {}

    def _for_args(self, args: Any) -> _Entry:
        with _STATE_LOCK:
            key = id(args)
            if (entry := self._entries.get(key)) is not None:
                return entry[1]
            self._entries[key] = (args, state := _Entry())
            return state


def _drop_weak(key: int, ref: weakref.ref[Any]) -> None:
    with _STATE_LOCK:
        if _WEAK_STATE.get(key, (None,))[0] is ref:
            del _WEAK_STATE[key]


def _weak_entry(args: Any) -> _Entry | None:
    with _STATE_LOCK:
        if (entry := _WEAK_STATE.get(key := id(args))) is not None and entry[0]() is args:
            return entry[1]
        try:
            _WEAK_STATE[key] = (
                weakref.ref(args, lambda r, k=key: _drop_weak(k, r)),
                entry_state := _Entry(),
            )
            return entry_state
        except TypeError:
            return None


def _argv_states_flag(argv: Sequence[str]) -> bool:
    head = argv[: argv.index("--")] if "--" in argv else argv
    return any(t.startswith("--") and t.split("=", 1)[0].replace("_", "-") == _FLAG for t in head)


def _tracked_entries(args: Any, state: StartDefaultsState | None = None) -> tuple[_Entry, ...]:
    if (weak := _weak_entry(args)) is not None:
        return (weak,)
    frames: list[_Entry] = []
    owners: list[_Entry] = []
    seen: set[int] = set()
    for obj, frame, owner in reversed(_LAUNCH_STATE.get()):
        if obj is args:
            frames.append(frame)
            if owner is not None and id(owner) not in seen:
                seen.add(id(owner))
                owners.append(owner)
    if state is not None and id(supplied := state._for_args(args)) not in seen:
        owners.append(supplied)
    return (*frames, *owners)


@contextmanager
def launch_context(
    server_args: Any,
    argv: Sequence[str] | None = None,
    *,
    state: StartDefaultsState | None = None,
) -> Iterator[None]:
    stated = None if argv is None else _argv_states_flag(argv)
    if (weak := _weak_entry(server_args)) is not None:
        with _STATE_LOCK:
            prev_stated = weak.stated
            if stated is not None:
                weak.stated = stated
        try:
            yield
        finally:
            with _STATE_LOCK:
                weak.stated = prev_stated
        return
    owner = None if state is None else state._for_args(server_args)
    token = _LAUNCH_STATE.set((*_LAUNCH_STATE.get(), (server_args, _Entry(stated=stated), owner)))
    try:
        yield
    finally:
        _LAUNCH_STATE.reset(token)


def start_defaults_enabled(environ: Mapping[str, str] | None = None) -> bool:
    raw = (os.environ if environ is None else environ).get(START_DEFAULTS_ENV)
    if (norm := (raw or "").strip().lower()) in ("", "auto", "on", "1", "true", "yes"):
        return True
    if norm in ("off", "engine", "0", "false", "no"):
        return False
    raise ServicerConfigError(f"{START_DEFAULTS_ENV}={raw!r}: expected auto, on, off, or engine")


def remember_cli_argv(
    server_args: Any, argv: Sequence[str], *, state: StartDefaultsState | None = None
) -> None:
    if (weak := _weak_entry(server_args)) is not None:
        target: _Entry | None = weak
    else:
        target = next(
            (frame for obj, frame, _ in reversed(_LAUNCH_STATE.get()) if obj is server_args),
            None,
        )
        if target is None and state is not None:
            target = state._for_args(server_args)
    if target is not None:
        stated = _argv_states_flag(argv)
        with _STATE_LOCK:
            target.stated = stated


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


@contextmanager
def _held_arg_lock(key: int) -> Iterator[None]:
    _ACTIVE.locks[key] = _ACTIVE.locks.get(key, 0) + 1
    try:
        yield
    finally:
        if (remaining := _ACTIVE.locks[key] - 1) == 0:
            del _ACTIVE.locks[key]
        else:
            _ACTIVE.locks[key] = remaining


@contextmanager
def _arg_lock(args: Any) -> Iterator[None]:
    key = id(args)
    with _STATE_LOCK:
        if (slot := _ARG_LOCKS.get(key)) is None:
            _ARG_LOCKS[key] = (slot := _ArgLock())
        slot.refs += 1
    try:
        # A thread that holds an argument lock never waits for another one, so no wait cycle
        # can form; a nested call fails fast even when the holder would have finished.
        nested = bool(_ACTIVE.locks) and key not in _ACTIVE.locks
        if nested:
            acquired = False
            try:
                try:
                    acquired = slot.lock.acquire(blocking=False)
                except BaseException:
                    if not acquired:
                        with suppress(RuntimeError):
                            slot.lock.release()
                    raise
                if not acquired:
                    raise RuntimeError(
                        "Concurrent start-default preparation rejected contended nested argument lock"
                    )
                with _held_arg_lock(key):
                    yield
            finally:
                if acquired:
                    slot.lock.release()
        else:
            with slot.lock, _held_arg_lock(key):
                yield
    finally:
        with _STATE_LOCK:
            slot.refs -= 1
            if slot.refs == 0 and _ARG_LOCKS.get(key) is slot:
                del _ARG_LOCKS[key]


def apply_start_defaults(
    args: Any,
    *,
    environ: Mapping[str, str] | None = None,
    log: logging.Logger = logger,
    state: StartDefaultsState | None = None,
) -> dict[str, Any]:
    enabled = start_defaults_enabled(environ)
    with _arg_lock(args):
        if (pending := _ACTIVE.pending.get(arg_id := id(args))) is not None:
            if _weak_entry(args) is None:
                for obj, frame, owner in _LAUNCH_STATE.get():
                    if obj is args:
                        pending[id(frame)] = frame
                        if owner is not None:
                            pending[id(owner)] = owner
                if state is not None:
                    pending[id(state)] = state
            return {}
        entries = _tracked_entries(args, state)
        with _STATE_LOCK:
            if any(entry.decided for entry in entries):
                for entry in entries:
                    entry.decided = True
                return {}
            stated = next((entry.stated for entry in entries if entry.stated is not None), None)
        _ACTIVE.pending[arg_id] = (pending := {})
        try:
            cur, applied = getattr(args, "prefill_decode_interval", False), {}
            if enabled and _should_default_interval(args, cur, stated):
                val, kept = DEFAULT_PREFILL_DECODE_INTERVAL, 0 if cur is None else cur
                try:
                    args.prefill_decode_interval = val
                except (AttributeError, TypeError):
                    cls = type(args).__name__
                    log.warning(
                        "Start default %s %s cannot be set on %s; keeping %r",
                        _FLAG,
                        val,
                        cls,
                        cur,
                    )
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
        finally:
            _ACTIVE.pending.pop(arg_id, None)
        with _STATE_LOCK:
            for entry in entries:
                entry.decided = True
            for item in pending.values():
                entry = item._for_args(args) if isinstance(item, StartDefaultsState) else item
                entry.decided = True
        return applied
