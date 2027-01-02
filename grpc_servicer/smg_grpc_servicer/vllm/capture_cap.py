"""The CUDA-graph capture cap a gRPC launch derives from the admission step.

The engine captures a CUDA graph for each size of a list of token counts and
replays the smallest captured one that holds a step; a step above the largest
size runs eagerly, kernel by kernel from Python. Its default for that largest
size (``max_cudagraph_capture_size``) is twice the running window
(``--max-num-seqs``), at most 512 (1024 on one newer GPU platform): it
covers the decode-only steps and little else. With a window of 32 the cap is 64
tokens, and a step that admits a prefill chunk beside a dozen decodes is above
it and runs eagerly, every such step, for as long as the engine runs. An
engine whose eager step is expensive (hundreds of launches per rank: a
sparse-attention or MoE model) spends that time on the host, and its step
grows with the number of running requests instead of staying GPU-bound.

A gRPC launch derives the cap from what the scheduler can admit per step
instead, where the operator set none: ``--max-num-batched-tokens`` (unset:
unbounded, the engine's own step-size defaults are 2048 or more), at most a
ceiling of 512 (1024 on single-node SM 9.0+ CUDA GPUs), so capture stays
within what the engine chooses for itself at a large window (51 sizes at 512
against 11 at 64; each size costs capture time at start and graph memory per
rank). The derived cap applies only where it raises the engine's default. An
operator's cap or size list (``--max-cudagraph-capture-size``,
``--cudagraph-capture-sizes``, or the same keys of ``--compilation-config``)
is kept as given, and the engine's default stays where it is the better one:
``--enforce-eager`` (no graphs), a ``cudagraph_mode`` of NONE, speculative
decoding (the engine's default adds the uniform-decode sizes an explicit cap
drops), non-generate runners, or no ``--max-num-seqs`` (the engine's own window defaults reach the
512 ceiling already; 1024+ from the knob or single-node SM 9.0+ default still
applies where it raises the engine's default, keeping SM 10.x split 8192).

:data:`CAPTURE_CAP_ENV` is the knob: ``auto`` (the default), ``engine`` (the
opt-out: the engine's default, as before this derivation), or a positive
integer, the ceiling in place of the default, rounded down to the capture
grid (1, 2, 4, multiples of 8 up to 248, multiples of 16 from 256).

The rule and the grid are the engine's (``vllm/config/vllm.py``,
``VllmConfig._set_cudagraph_sizes``, the same from 0.28 through 0.31): the
engine clamps any cap to ``max_num_batched_tokens``, builds the list as
``[1, 2, 4] + range(8, 256, 8) + range(256, cap + 1, 16)`` plus
``max_num_batched_tokens`` when it fits under the cap, and truncates a cap
that is not the list's last entry. A derived cap is the step size itself or
a grid value, so the engine takes it as it is.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import os
import sys
from collections.abc import Mapping
from typing import Any

from smg_grpc_servicer.vllm import has_handlers
from smg_grpc_servicer.vllm import start_defaults as _sd
from smg_grpc_servicer.vllm.start_defaults import RunnerLookup

logger = logging.getLogger(__name__)

CAPTURE_CAP_ENV = "SMG_VLLM_CUDAGRAPH_CAPTURE_CAP"
AUTO = "auto"
ENGINE = "engine"
# The ceiling of the derived cap: the engine's own default ceiling. On one
# newer GPU platform the engine's default ceiling is 1024, which the launch
# cannot tell apart: a derived cap raises the 512 default and never lowers the
# 1024 one (a knob ceiling between the two is kept out where it could), see
# `derive_capture_cap`.
DEFAULT_CEILING = 512
# Single-node SM 9.0+ defaults to 1024; SM 10.x/unknown split keeps 8192.
DEFAULT_CEILING_SM90 = 1024
ENGINE_DEFAULT_CEILING = 512
ENGINE_PLATFORM_CEILING = 1024
_SPLIT_CAP = ("max_prefill_cudagraph_capture_tokens", "max_decode_cudagraph_capture_requests")
_EXTRA_CAP = (*_SPLIT_CAP, "max_decode_cudagraph_capture_tokens")
_EXTRA_SIZES = ("prefill_cudagraph_capture_token_sizes", "decode_cudagraph_capture_request_sizes")
_MN_FLAGS = ("headless", "data_parallel_hybrid_lb", "data_parallel_external_lb")
_MN_RANKS = ("node_rank", "data_parallel_start_rank")
# The engine's flags that set the cap outright, for the messages.
CAP_FLAGS = "--max-cudagraph-capture-size / --cudagraph-capture-sizes (or --compilation-config)"


@dataclasses.dataclass(frozen=True)
class Probe:
    """Outcome of the fork-safe GPU capability probe."""

    capability: tuple[int, int] | None = None
    note: str | None = None
    non_cuda: bool = False


def detect_compute_capability() -> Probe:
    """Fork-safe CUDA capability probe before workers start; ``capability=None`` falls back to 512."""
    try:
        try:
            from vllm.platforms import current_platform
        except ImportError:
            t = sys.modules.get("torch")
            c, hip = getattr(t, "cuda", None), getattr(getattr(t, "version", None), "hip", None)
            if hip:
                return Probe(non_cuda=True)
            cap = c.get_device_capability() if c and c.is_available() else None
        else:
            if not current_platform.is_cuda():
                return Probe(non_cuda=True)
            cap = current_platform.get_device_capability()
        if cap is not None and hasattr(cap, "major") and hasattr(cap, "minor"):
            return Probe((int(cap.major), int(cap.minor)))
        if isinstance(cap, tuple) and len(cap) >= 2:
            return Probe((int(cap[0]), int(cap[1])))
        return Probe()
    except Exception as err:
        note = f"GPU probe failed ({type(err).__name__}{f': {err}' if str(err) else ''})"
        logger.debug("%s; fallback %d", note, DEFAULT_CEILING, exc_info=True)
        return Probe(None, note, False)


def grid_floor(size: int) -> int:
    """The largest value of the engine's capture grid at or below ``size``
    (1, 2, 4, multiples of 8 up to 248, multiples of 16 from 256); 0 below 1."""
    if size < 1:
        return 0
    if size < 8:
        return 4 if size >= 4 else 2 if size >= 2 else 1
    if size < 256:
        return size - size % 8
    return size - (size - 256) % 16


def capture_sizes(cap: int) -> list[int]:
    """The engine's capture list for a cap on its grid (its default list
    rule, without the step size it appends when that fits): what a setting
    costs, in graphs to capture."""
    sizes = [i for i in (1, 2, 4) if i <= cap]
    sizes += list(range(8, min(cap + 1, 256), 8))
    sizes += list(range(256, cap + 1, 16))
    return sizes


@dataclasses.dataclass(frozen=True)
class CaptureCap:
    """What a launch does about the capture cap: the cap it sets (``None``:
    the engine's default stays), why, in a word and in a sentence."""

    cap: int | None
    source: str
    """``derived``, or why the engine's default stays: ``engine`` (the
    opt-out), ``operator`` (an explicit cap or list), ``eager`` (no graphs),
    ``speculative``, ``runner``, ``window`` (no ``--max-num-seqs``), ``default`` (the
    engine's default is not below the derived value)."""
    detail: str
    """The sentence the launch logs."""

    @property
    def derived(self) -> bool:
        return self.cap is not None


def ceiling_from_setting(setting: str | None, *, compute_capability: Any = None) -> int | None:
    """The derivation's ceiling for a value of :data:`CAPTURE_CAP_ENV`:
    ``None`` for ``engine`` (opt-out), 1024 on SM 9.0+ else :data:`DEFAULT_CEILING` for
    ``auto`` or unset, an integer rounded down to the grid; ``ValueError``
    names the variable and the value for anything else."""
    default = DEFAULT_CEILING_SM90 if (compute_capability or ()) >= (9, 0) else DEFAULT_CEILING
    text = (setting or "").strip().lower()
    if text in ("", AUTO):
        return default
    if text == ENGINE:
        return None
    if text.isdigit() and int(text) >= 1:
        return grid_floor(int(text))
    raise ValueError(
        f"{CAPTURE_CAP_ENV}={setting!r}: expected {AUTO} (the default), {ENGINE} (the "
        f"engine's own capture cap) or a positive integer (the ceiling of the derived cap, "
        f"{default} by default)"
    )


def derive_capture_cap(
    *,
    max_num_seqs: int | None,
    max_num_batched_tokens: int | None,
    explicit_cap: int | None = None,
    explicit_sizes: list[int] | None = None,
    enforce_eager: bool = False,
    cudagraph_mode: Any = None,
    speculative: bool = False,
    runner: str | None = None,
    setting: str | None = None,
    compute_capability: tuple[int, int] | None = None,
    explicit_name: str | None = None,
    capability_note: str | None = None,
    split_fields: bool = False,
    non_cuda: bool = False,
) -> CaptureCap:
    """The capture cap for a launch, from the scheduler's two sizes and the
    settings that make the engine's default the better one (the module's
    docstring has the table); ``ValueError`` for a ``setting`` the knob does
    not take."""
    ceiling = ceiling_from_setting(setting, compute_capability=compute_capability)
    if ceiling is None:
        return CaptureCap(
            None,
            ENGINE,
            f"the engine's own default ({CAPTURE_CAP_ENV}={ENGINE}: twice --max-num-seqs, at "
            f"most {ENGINE_DEFAULT_CEILING})",
        )
    if explicit_cap is not None:
        given = f"{explicit_name or 'max_cudagraph_capture_size'}={explicit_cap!r}"
        return CaptureCap(None, "operator", f"the operator's {given} is kept")
    if explicit_sizes is not None:
        ints = isinstance(explicit_sizes, list) and all(
            isinstance(x, int) and not isinstance(x, bool) for x in explicit_sizes
        )
        s = sorted(set(explicit_sizes)) if ints else explicit_sizes
        given = f"{explicit_name or 'cudagraph_capture_sizes'}={s!r}"
        return CaptureCap(None, "operator", f"the operator's {given} is kept")
    if enforce_eager:
        return CaptureCap(None, "eager", "no CUDA graphs (--enforce-eager)")
    if _is_none_mode(cudagraph_mode):
        return CaptureCap(None, "eager", "no CUDA graphs (cudagraph_mode NONE)")
    if speculative:
        return CaptureCap(
            None,
            "speculative",
            "the engine's own default under speculative decoding (it adds the uniform-decode "
            "sizes an explicit cap drops)",
        )
    if runner:
        msg = f"the engine's own default for non-generate runner ({runner})"
        return CaptureCap(None, "runner", msg)
    cap = ceiling if max_num_batched_tokens is None else min(max_num_batched_tokens, ceiling)
    step = "unset" if max_num_batched_tokens is None else str(max_num_batched_tokens)
    fallback = "non-CUDA platform" if non_cuda else "GPU capability undetected"
    sm = f"SM {compute_capability[0]}.{compute_capability[1]}" if compute_capability else fallback
    cap_label = capability_note or sm
    if compute_capability and compute_capability[0] == 10:
        raw10 = 8192 if split_fields else min(2 * max_num_seqs, 1024) if max_num_seqs else 1024
        sm100 = _engine_default(raw10, max_num_batched_tokens)
        if cap <= sm100 or (split_fields and max_num_seqs is not None and cap < max_num_seqs):
            kept = max(sm100, max_num_seqs or 0) if split_fields else sm100
            msg = f"{cap_label} default ({kept}) kept (--max-num-batched-tokens {step}, ceiling {ceiling})"
            return CaptureCap(None, "window" if max_num_seqs is None else "default", msg)
    # The engine's own default is twice the window, at most 512, or at most
    # 1024 on one platform the launch cannot tell apart, each as the engine's
    # list ends it (the step size where that fits under it, else the grid): a
    # derived cap raises the former and never lowers the latter. Without a
    # window flag the engine's window defaults reach both ceilings.
    if max_num_seqs is None:
        low_raw, high_raw = ENGINE_DEFAULT_CEILING, ENGINE_PLATFORM_CEILING
        source = "window"
        origin = "--max-num-seqs unset: the engine's window defaults reach the default ceiling"
    else:
        low_raw = min(2 * max_num_seqs, ENGINE_DEFAULT_CEILING)
        high_raw = min(2 * max_num_seqs, ENGINE_PLATFORM_CEILING)
        source = "default"
        origin = f"twice --max-num-seqs {max_num_seqs}"
    low = _engine_default(low_raw, max_num_batched_tokens)
    high = _engine_default(high_raw, max_num_batched_tokens)
    if max_num_batched_tokens is not None and max_num_batched_tokens <= high_raw:
        origin += ", at most the admission step"
    elif low != low_raw or high != high_raw:
        origin += ", on the capture grid"
    if low == high:
        engine_default = f"{low} ({origin})"
    elif max_num_seqs is None:
        engine_default = f"{low} or {high} by platform ({origin})"
    else:
        engine_default = (
            f"{low} or {high} by platform ({origin}, at most {ENGINE_DEFAULT_CEILING} or "
            f"{ENGINE_PLATFORM_CEILING})"
        )
    plat_ceil = ENGINE_PLATFORM_CEILING
    if split_fields and compute_capability is None and not non_cuda:
        high = max(_engine_default(8192, max_num_batched_tokens), max_num_seqs or 0)
        plat_ceil = max(8192, max_num_seqs or 0)
        if high != low:
            so = origin.removesuffix(", on the capture grid") if low == low_raw else origin
            engine_default = f"{low} or {high} by platform ({so}; SM 10.x split default {high})"
    if cap <= low:
        return CaptureCap(
            None,
            source,
            f"the engine's own default {engine_default} covers the admission step "
            f"(--max-num-batched-tokens {step}, ceiling {ceiling}); {cap_label}",
        )
    if cap < high:
        return CaptureCap(
            None,
            source,
            f"the engine's own default {engine_default} is kept: a cap of {cap} "
            f"(--max-num-batched-tokens {step}, ceiling {ceiling}) could lower it on the platform "
            f"whose default ceiling is {plat_ceil}; {cap_label}",
        )
    return CaptureCap(
        cap,
        "derived",
        f"{cap}, derived from the admission step (--max-num-batched-tokens {step}, ceiling "
        f"{ceiling}); the engine's own default was {engine_default}. {CAPTURE_CAP_ENV}={ENGINE} "
        f"keeps the engine's default, a number is another ceiling, {CAP_FLAGS} set the cap "
        f"outright ({cap_label})",
    )


def _engine_default(raw: int, step: int | None) -> int:
    """The cap the engine's own default comes out at, for the raw default
    ``raw`` (twice the window under a ceiling): the engine clamps it to the
    step size and appends the step to its list where that fits, so the step
    is the cap then; else the list ends at the grid value under ``raw`` and
    the cap is truncated to it."""
    if step is not None and step <= raw:
        return step
    return grid_floor(raw)


def _is_none_mode(mode: Any) -> bool:
    if mode is None:
        return False
    name = getattr(mode, "name", None)
    if name is not None:
        return str(name).upper() == "NONE"
    if isinstance(mode, int):
        return mode == 0
    return str(mode).strip().upper() == "NONE"


def _positive_int_from_text(value: Any, zero: bool = False) -> int | None:
    """``value`` (text or a number, as argparse hands it over) as a count above
    zero (at or above zero with ``zero``), else ``None``; unlike :func:`config_view.positive_int`, text is read."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= (0 if zero else 1) else None


def _other_runner(parsed: Any, runner_type: RunnerLookup | None = None) -> str | None:
    for f, ok in (("runner", "generate"), ("task", "generate"), ("convert", "none")):
        if (val := _sd._attr(parsed, f)) not in ("", "auto", ok):
            return f"--{f} {val}"
    rt = _sd._attr(parsed, "runner_type") or (runner_type if isinstance(runner_type, str) else "")
    return rt if (rt := rt.strip().lower()) and rt != "generate" else None


def detect_runner_type(parsed: Any) -> RunnerLookup:
    """Resolve vLLM's ``runner_type`` for ``--runner auto``, or return :class:`RunnerProbeFailed`."""
    try:
        return _sd.resolve_runner_type(parsed)
    except Exception as err:
        failed, headless = _sd.RunnerProbeFailed(err), bool(getattr(parsed, "headless", False))
        (_sd.settle_logging if headless else _sd.attach_vllm_logging)()
        logger.debug("Runner type probe failed (%s: %s)", type(err).__name__, err, exc_info=True)
        if headless and not has_handlers():
            logger.warning("CUDA-graph capture cap: %s", failed.note)
        return failed


def _compilation_config(parsed: Any) -> Any:
    """The parsed ``--compilation-config``: the engine's config object, a
    dict, or ``None``; a JSON string is read, anything else is ``None``."""
    config = getattr(parsed, "compilation_config", None)
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except ValueError:
            return None
    return config


def _field(config: Any, name: str) -> Any:
    if config is None:
        return None
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def _is_multinode(p: Any, standalone_headless_ok: bool = False) -> bool:
    pos, g = _positive_int_from_text, getattr
    dp, d = pos(g(p, "data_parallel_size", None)), pos(g(p, "data_parallel_size_local", None), True)
    flags = _MN_FLAGS[1:] if standalone_headless_ok and _sd._headless_is_local(p) else _MN_FLAGS
    if any(g(p, a, False) for a in flags) or any(pos(g(p, a, None)) for a in _MN_RANKS):
        return True
    if (pos(g(p, "nnodes", None)) or 1) > 1 or g(p, "data_parallel_rank", None) is not None:
        return True
    be = str(g(p, "distributed_executor_backend", None) or "").strip().lower()
    return (d is not None and d < (dp or 1)) or be == "external_launcher"


def _split_target(parsed: Any, config: Any) -> Any:
    for t in (parsed, config):
        m = t is config and isinstance(t, Mapping)
        if all((k in t) if m else hasattr(t, k) for k in _SPLIT_CAP):
            return t
    return None


def launch_settings(
    parsed: Any, environ: Mapping[str, str] = os.environ, *, runner_type: RunnerLookup | None = None
) -> dict[str, Any]:
    """The keyword arguments of :func:`derive_capture_cap`, read off a
    launcher's parsed namespace (the engine's flags: the scheduler's sizes,
    the capture settings at the top level and inside ``--compilation-config``,
    ``--enforce-eager``, ``--speculative-config``) and the environment."""
    config = _compilation_config(parsed)
    explicit_cap = getattr(parsed, "max_cudagraph_capture_size", None)
    if explicit_cap is None:
        explicit_cap = _field(config, "max_cudagraph_capture_size")
    cap_name = sizes_name = None
    if explicit_cap is None:
        hits = ((n, v) for n in _EXTRA_CAP for v in (getattr(parsed, n, None), _field(config, n)))
        cap_name, explicit_cap = next(((n, v) for n, v in hits if v is not None), (None, None))
    explicit_sizes = getattr(parsed, "cudagraph_capture_sizes", None)
    if explicit_sizes is None:
        explicit_sizes = _field(config, "cudagraph_capture_sizes")
    if explicit_sizes is None:
        hits = ((n, v) for n in _EXTRA_SIZES for v in (getattr(parsed, n, None), _field(config, n)))
        sizes_name, explicit_sizes = next(((n, v) for n, v in hits if v is not None), (None, None))
    probe = (
        Probe(None, "multi-node default", False)
        if _is_multinode(parsed)
        else detect_compute_capability()
    )
    return {
        "max_num_seqs": _positive_int_from_text(getattr(parsed, "max_num_seqs", None)),
        "max_num_batched_tokens": _positive_int_from_text(
            getattr(parsed, "max_num_batched_tokens", None)
        ),
        "explicit_cap": _positive_int_from_text(explicit_cap) or explicit_cap,
        "explicit_sizes": explicit_sizes,
        "explicit_name": cap_name if explicit_cap is not None else sizes_name,
        "enforce_eager": bool(getattr(parsed, "enforce_eager", False)),
        "cudagraph_mode": _field(config, "cudagraph_mode"),
        "speculative": bool(getattr(parsed, "speculative_config", None)),
        "runner": _other_runner(parsed, None if _is_multinode(parsed, True) else runner_type),
        "setting": environ.get(CAPTURE_CAP_ENV),
        "compute_capability": probe.capability,
        "capability_note": probe.note,
        "split_fields": _split_target(parsed, config) is not None,
        "non_cuda": probe.non_cuda,
    }


def apply_capture_cap(
    parsed: Any, environ: Mapping[str, str] = os.environ, *, runner_type: RunnerLookup | None = None
) -> CaptureCap:
    """Derive the cap for a launcher's parsed namespace and put a derived one
    where the engine reads it: the top-level ``max_cudagraph_capture_size``
    the engine's own flag sets (the engine merges it into its compilation
    config), else a copy of the parsed ``--compilation-config`` (the parser's
    default object is shared by every parse of the process, so it is never
    written). Returns what was decided; ``ValueError`` for a knob value the
    derivation does not take."""
    settings = launch_settings(parsed, environ, runner_type=runner_type)
    cap = derive_capture_cap(**settings)
    if cap.cap is None:
        return cap
    if not _is_multinode(parsed, True):
        probed = runner_type.strip() or None if isinstance(runner_type, str) else runner_type
        gen = "generate" in (_sd._attr(parsed, "runner"), _sd._attr(parsed, "runner_type"))
        if probed is None and not gen:
            probed = detect_runner_type(parsed)
        if isinstance(probed, _sd.RunnerProbeFailed):
            cap = dataclasses.replace(cap, detail=f"{cap.detail}; {probed.note}")
            if getattr(parsed, "headless", False) and not (_sd.settle_logging() or has_handlers()):
                _logged.add(cap.detail)
                if probed is runner_type:
                    logger.warning("CUDA-graph capture cap: %s", cap.detail)
        elif probed and probed.lower() != "generate":
            return derive_capture_cap(**{**settings, "runner": probed})
    if (target := _split_target(parsed, _compilation_config(parsed))) is not None:
        if target is not parsed and isinstance(target, Mapping):
            parsed.compilation_config = {**target, **{k: cap.cap for k in _SPLIT_CAP}}
        else:
            if target is not parsed:
                target = parsed.compilation_config = copy.deepcopy(target)
            for k in _SPLIT_CAP:
                setattr(target, k, cap.cap)
        return cap
    if hasattr(parsed, "max_cudagraph_capture_size"):
        parsed.max_cudagraph_capture_size = cap.cap
        return cap
    config = _compilation_config(parsed)
    if isinstance(config, Mapping):
        parsed.compilation_config = {**config, "max_cudagraph_capture_size": cap.cap}
    elif config is not None and hasattr(config, "max_cudagraph_capture_size"):
        config = copy.deepcopy(config)
        config.max_cudagraph_capture_size = cap.cap
        parsed.compilation_config = config
    else:
        parsed.max_cudagraph_capture_size = cap.cap
    return cap


# The decisions this process logged: one line per distinct decision, however
# many parses the launcher runs (the CLI parses its subcommand's parser once,
# a stock launcher once; a second parse with the same flags says nothing new).
_logged: set[str] = set()


def log_capture_cap(cap: CaptureCap) -> bool:
    """One INFO line at start for what a launch does about the capture cap,
    through vLLM's handlers once vLLM configured them (held until then by
    :func:`~smg_grpc_servicer.vllm.attach_vllm_logging`: a parse under vLLM
    0.31 runs before the launcher configures logging); returns whether this
    decision was new to the process."""
    if cap.detail in _logged:
        return False
    _logged.add(cap.detail)
    from smg_grpc_servicer.vllm import attach_vllm_logging

    attach_vllm_logging()
    logger.info("CUDA-graph capture cap: %s", cap.detail)
    return True
