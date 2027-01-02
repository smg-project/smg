"""Measured TokenSpeed start defaults applied when left unstated."""

from __future__ import annotations

import dataclasses
import importlib
import logging
import os
import sys
import threading
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any

from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

logger = logging.getLogger(__name__)
START_DEFAULTS_ENV = "SMG_TOKENSPEED_SERVICER_DEFAULTS"
DEFAULT_PREFILL_DECODE_INTERVAL, DEFAULT_MAX_CONSECUTIVE_PREFILL_ROUNDS = 2, 4
DEFAULT_PREFILL_INTERVAL_MIN_DECODING, DEFAULT_PREFILL_INTERVAL_MIN_DECODING_SM100 = 48, 64
_FLAG = "--prefill-decode-interval"
_MIN_FLAG, _CONSEC_FLAG = "--prefill-interval-min-decoding", "--max-consecutive-prefill-rounds"
_MIN_ATTR, _CONSEC_ATTR = "prefill_interval_min_decoding", "max_consecutive_prefill_rounds"
_SKIP_FLAGS = ("encoder_only", "is_embedding", "prefill_single_round")
_GATE_FIELDS = ("prefill_attempt_interval", "prefill_any_attempt_interval")
_SCHED_MODS = ("tokenspeed_engine.scheduler", "tokenspeed_scheduler.tokenspeed_scheduler_ext")
_WHY = "two decode steps per prefill chunk shorten pauses (may raise TTFT for long prompts)"
_DIRTY_ATTR = "_smg_start_defaults_dirty"


@dataclasses.dataclass(slots=True)
class _Entry:
    stated: frozenset[str] | None = None
    decided: bool = False
    owner: weakref.ref[StartDefaultsState] | None = None


class _DirtyMark(frozenset):
    pass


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
_DIRTY_ARGS: dict[int, tuple[str, Any, set[str]]] = {}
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
            self._entries[key] = (args, state := _Entry(owner=weakref.ref(self)))
            return state

    def close(self) -> None:
        """Release tracked non-weakrefable args and dirty records bound only to this state."""
        with _STATE_LOCK:
            keys, sid, dirty = tuple(self._entries), id(self), _DIRTY_ARGS
            self._entries.clear()
            for k in keys:
                if (r := dirty.get(k)) and r[0] == "owners" and r[1].pop(sid, None) and not r[1]:
                    del dirty[k]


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


def _argv_states_flag(argv: Sequence[str]) -> frozenset[str]:
    head = argv[: argv.index("--")] if "--" in argv else argv
    fs = (t.split("=", 1)[0].replace("_", "-") for t in head if t[:2] == "--")
    return frozenset(f for f in fs if f in (_FLAG, _MIN_FLAG, _CONSEC_FLAG))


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


def _should_default_interval(args: Any, cur: Any, stated: frozenset[str] | None) -> bool:
    if not _field_defaultable(args, "prefill_decode_interval", cur, _FLAG, stated):
        return False
    mode = getattr(raw := getattr(args, "disaggregation_mode", None), "value", raw)
    # TokenSpeed rejects decode intervals beside prefill-delay gates; multi-node pods stay at 0.
    if (
        ("" if mode is None else str(mode).strip().lower()) not in ("", "null")
        or any(getattr(args, f, False) for f in _SKIP_FLAGS)
        or any(getattr(args, f, None) is not None for f in _GATE_FIELDS)
        or _is_multinode(args)
    ):
        return False
    return True


def _is_multinode(args: Any) -> bool:
    mapping = getattr(args, "mapping", None)
    return any(
        isinstance(v := getattr(o, a, None), int) and not isinstance(v, bool) and v > n
        for o, a, n in ((args, "nnodes", 1), (mapping, "nnodes", 1), (args, "node_rank", 0))
    )


def _field_defaultable(args: Any, name: str, cur: Any, flag: str, stated: Any) -> bool:
    st = None if stated is None else flag in stated
    if isinstance(cur, bool) or (cur, st) not in ((None, None), (None, False), (0, False)):
        return False
    if dataclasses.is_dataclass(args) and not isinstance(args, type):
        for f in dataclasses.fields(args):
            if f.name == name and (d := f.default) is not dataclasses.MISSING:
                return cur is None if d is None else d == 0 and not isinstance(d, bool)
    return True


def detect_compute_capability() -> tuple[int, int] | None:
    """Best-effort CUDA SM probe (may initialize CUDA via platform); ``None`` falls back to 48."""
    try:
        try:
            cp = importlib.import_module("tokenspeed_kernel.platform").current_platform
        except ImportError:
            t = sys.modules.get("torch")
            c, hip = getattr(t, "cuda", None), getattr(getattr(t, "version", None), "hip", None)
            ci = getattr(c, "is_initialized", None)
            cap = None
            if c is not None and not hip and callable(ci) and ci() and c.is_available():
                cap = c.get_device_capability()
        else:
            p = cp() if callable(cp) else cp
            nv = getattr(p, "is_nvidia", False)
            cap = getattr(p, "arch_version", None) if (nv() if callable(nv) else nv) else None
        if cap is not None and hasattr(cap, "major") and hasattr(cap, "minor"):
            cap = (cap.major, cap.minor)
        if isinstance(cap, tuple) and len(cap) >= 2 and not any(type(x) is bool for x in cap[:2]):
            return (int(cap[0]), int(cap[1])) if int(cap[0]) > 0 and int(cap[1]) >= 0 else None
    except Exception as err:
        logger.debug("GPU capability probe failed (%s); falling back", err)
    return None


def default_prefill_interval_min_decoding(args: Any = None) -> int:
    """Default ``--prefill-interval-min-decoding``: 64 on SM 10.x CUDA GPUs, 48 otherwise."""
    low, high = DEFAULT_PREFILL_INTERVAL_MIN_DECODING, DEFAULT_PREFILL_INTERVAL_MIN_DECODING_SM100
    d = str(getattr(raw := getattr(args, "device", None), "value", raw) or "").strip().lower()
    non_cuda = d not in ("", "auto", "cuda", "gpu") and not d.startswith("cuda:")
    if args is not None and (_is_multinode(args) or non_cuda):
        return low
    return high if (cap := detect_compute_capability()) and cap[0] == 10 else low


def _import_optional_module(module_name: str) -> Any | None:
    """Import ``module_name``, returning ``None`` only when it or a parent is absent."""
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        parts = module_name.split(".")
        parents = {".".join(parts[: i + 1]) for i in range(len(parts))}
        if isinstance(error, ModuleNotFoundError) and error.name in parents:
            return None
        raise ImportError(f"failed to import {module_name}: {error}", name=error.name) from error


@dataclasses.dataclass(slots=True)
class _Write:
    attr: str
    old: Any
    new: Any
    done: bool = False
    failed: bool = False


def _dirty_mark(args: Any) -> _DirtyMark | None:
    with suppress(Exception):
        return m if type(m := object.__getattribute__(args, _DIRTY_ATTR)) is _DirtyMark else None
    return None


def _drop_dirty(key: int, token: Any, sid: int | None = None) -> None:
    with _STATE_LOCK:
        rec = _DIRTY_ARGS.get(key)
        if rec and sid is None and rec[0] == "ref" and rec[1] is token:
            del _DIRTY_ARGS[key]
        elif rec and sid is not None and rec[0] == "owners" and rec[1].get(sid) is token:
            del rec[1][sid]
            if not rec[1]:
                del _DIRTY_ARGS[key]


def _dirty_matches(key: int, rec: tuple[str, Any, set[str]], args: Any) -> bool:
    k, h, _ = rec
    if k != "owners":
        return (h() if k == "ref" else h) is args
    return any((st := r()) and st._entries.get(key, (None,))[0] is args for r in h.values())


def _bind_owners(key: int, owners: dict[int, Any], args: Any, states: Iterable[Any]) -> None:
    for st in states:
        st._for_args(args)
        if (old := owners.get(sid := id(st))) is None or old() is not st:
            owners[sid] = weakref.ref(st, lambda r, k=key, s=sid: _drop_dirty(k, r, s))


def _owner_states(args: Any, state: Any, pending: Any = None) -> set[StartDefaultsState]:
    raw = [o for obj, _, o in _LAUNCH_STATE.get() if obj is args and o]
    raw += list(pending.values()) if pending else []
    sts = {x.owner() for x in raw if isinstance(x, _Entry) and x.owner}
    sts |= {x for x in (*raw, state) if isinstance(x, StartDefaultsState)}
    return {st for st in sts if st is not None}


def _dirty_attrs(args: Any, state: StartDefaultsState | None = None) -> set[str]:
    with _STATE_LOCK:
        if (rec := _DIRTY_ARGS.get(key := id(args))) and _dirty_matches(key, rec, args):
            if rec[0] == "owners":
                _bind_owners(key, rec[1], args, _owner_states(args, state))
            return set(rec[2])
    return set(mark) if (mark := _dirty_mark(args)) else set()


def _mark_dirty(args: Any, attrs: Iterable[str], states: Iterable[Any] = ()) -> None:
    if not (names := set(attrs)):
        return
    key, ref = id(args), None
    with suppress(TypeError):
        ref = weakref.ref(args, lambda r, k=key: _drop_dirty(k, r))
    if ref is None:
        mark = _DirtyMark((_dirty_mark(args) or frozenset()) | names)
        with suppress(Exception):
            object.__setattr__(args, _DIRTY_ATTR, mark)
            if _dirty_mark(args) is mark:
                return
    with _STATE_LOCK:
        if (rec := _DIRTY_ARGS.get(key)) and _dirty_matches(key, rec, args):
            rec[2].update(names)
        else:
            holder: Any = ref if ref is not None else ({} if states else args)
            kind = "ref" if ref is not None else ("owners" if states else "pin")
            _DIRTY_ARGS[key] = (rec := (kind, holder, names))
        if rec[0] == "owners":
            _bind_owners(key, rec[1], args, states)


def discard_dirty_args(args: Any) -> bool:
    """Release process-global rollback-failure tracking for discarded slot-only ``args``."""
    with _STATE_LOCK:
        rec = _DIRTY_ARGS.get(key := id(args))
        if not rec or rec[0] == "ref" or not _dirty_matches(key, rec, args):
            return False
        for ref in list(rec[1].values()) if rec[0] == "owners" else ():
            if (st := ref()) and st._entries.get(key, (None,))[0] is args:
                del st._entries[key]
        del _DIRTY_ARGS[key]
        return True


def _restore_written(args: Any, entries: list[_Write], cause: Any, *, start: int = 0) -> None:
    first_err: BaseException | None = None
    restored: set[int] = set()
    try:
        for item in reversed(entries[start:]):
            if item.failed:
                continue
            try:
                if not item.done:
                    with suppress(Exception):
                        cur, old = getattr(args, item.attr), item.old
                        if cur is old or (type(cur) is type(old) and bool(cur == old)):
                            restored.add(id(item))
                            continue
                setattr(args, item.attr, item.old)
            except BaseException as err:
                item.failed = True
                if first_err is None:
                    first_err = err
            else:
                restored.add(id(item))
    finally:
        entries[start:] = [item for item in entries[start:] if id(item) not in restored]
    if first_err is not None:
        raise first_err from cause


def _apply_min_decoding(args: Any, stated: Any, written: list[_Write], log: Any) -> None:
    cur_min = getattr(args, _MIN_ATTR, False)
    # The threshold also gates --prefill-decode-min-interval; keep an explicit one unconditional.
    if getattr(args, "prefill_decode_min_interval", 0) or not _field_defaultable(
        args, _MIN_ATTR, cur_min, _MIN_FLAG, stated
    ):
        return
    cur_max = getattr(args, _CONSEC_ATTR, None) if hasattr(args, _CONSEC_ATTR) else 1
    need_max = not (isinstance(cur_max, int) and type(cur_max) is not bool and cur_max > 0)
    if need_max and not _field_defaultable(args, _CONSEC_ATTR, cur_max, _CONSEC_FLAG, stated):
        return
    plan = [(_CONSEC_ATTR, cur_max, DEFAULT_MAX_CONSECUTIVE_PREFILL_ROUNDS)] if need_max else []
    for m in _SCHED_MODS:
        if (cfg := getattr(_import_optional_module(m), "SchedulerConfig", None)) is not None:
            if not all(hasattr(cfg, f) for f in (_MIN_ATTR, *(k for k, _, _ in plan))):
                return
            break
    plan.append((_MIN_ATTR, cur_min, default_prefill_interval_min_decoding(args)))
    for attr, old_v, new_v in plan:
        item = _Write(attr, old_v, new_v)
        try:
            written.append(item)
            setattr(args, attr, new_v)
            item.done = True
        except (AttributeError, TypeError) as error:
            _restore_written(args, written, error, start=1)
            msg = "Start default --%s %s cannot be set on %s; keeping %r"
            log.warning(msg, attr.replace("_", "-"), new_v, type(args).__name__, old_v)
            return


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
        if dirty := _dirty_attrs(args, state):
            names = ", ".join(sorted(dirty))
            raise RuntimeError(
                f"Start-default rollback left arguments dirty ({names}); pass fresh ServerArgs"
            )
        entries = _tracked_entries(args, state)
        with _STATE_LOCK:
            if any(entry.decided for entry in entries):
                for entry in entries:
                    entry.decided = True
                return {}
            stated = next((entry.stated for entry in entries if entry.stated is not None), None)
        pending = {}
        written: list[_Write] = []
        try:
            _ACTIVE.pending[arg_id] = pending
            cur, applied = getattr(args, "prefill_decode_interval", False), {}
            if enabled and _should_default_interval(args, cur, stated):
                val, kept = DEFAULT_PREFILL_DECODE_INTERVAL, 0 if cur is None else cur
                pdi = _Write("prefill_decode_interval", cur, val)
                try:
                    written.append(pdi)
                    args.prefill_decode_interval = val
                    pdi.done = True
                except BaseException as error:
                    _restore_written(args, written, error)
                    if not isinstance(error, (AttributeError, TypeError)):
                        raise
                    cls = type(args).__name__
                    log.warning(
                        "Start default %s %s cannot be set on %s; keeping %r",
                        _FLAG,
                        val,
                        cls,
                        cur,
                    )
                else:
                    validating = False
                    try:
                        _apply_min_decoding(args, stated, written, log)
                        if callable(validate := getattr(args, "validate_prefill_delay", None)):
                            validating = True
                            validate()
                            validating = False
                        applied = {item.attr: item.new for item in written}
                        flags = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in applied.items())
                        md = applied.get(_MIN_ATTR)
                        why = _WHY if md is None else f"two decode steps once {md}+ requests decode"
                        ov = f"{_FLAG} {kept}" + ("" if md is None else f" or {_MIN_FLAG} 0")
                        opt = f"pass {ov} to override or {START_DEFAULTS_ENV}=off to opt out"
                        log.info("Start default: %s (%s; %s)", flags, why, opt)
                        written.clear()
                    except BaseException as error:
                        _restore_written(args, written, error)
                        if not (validating and isinstance(error, ValueError)):
                            raise
                        log.info("Skipping start default %s %s: %s", _FLAG, val, error)
        finally:
            _ACTIVE.pending.pop(arg_id, None)
            if written:
                _mark_dirty(args, (w.attr for w in written), _owner_states(args, state, pending))
        with _STATE_LOCK:
            for entry in entries:
                entry.decided = True
            for item in pending.values():
                entry = item._for_args(args) if isinstance(item, StartDefaultsState) else item
                entry.decided = True
        return applied
