"""smg's vLLM general plugin: ``--servicer-impl``, the ``--metrics-*`` flags
and the ``--mm-*`` flags on vLLM's gRPC server parsers, defined by this
package.

vLLM loads ``vllm.general_plugins`` entry points while it builds the engine
CLI (``AsyncEngineArgs.add_cli_args``), for plugins that extend the parser.
Which implementation serves the gRPC contract is this package's decision, so
the flag is this package's too: :func:`register` makes every
``FlexibleArgumentParser`` that serves gRPC (the ``vllm serve`` parser, which
defines ``--grpc``, and the stock gRPC launcher's own) grow
``--servicer-impl {python,rust}`` as it parses, and
:func:`smg_grpc_servicer.vllm.rust.resolve_servicer_impl` reads it from the
parsed namespace ahead of the environment. The plugin's load and its parse
step are also the two moments inside the launcher's ``main()`` where a
launcher running as ``__main__`` (``python -m`` on the launcher module) is
bound to the servicer switch (:mod:`smg_grpc_servicer.vllm.launcher_switch`).
The worker-side media settings
(``--mm-processor`` and the other flags :class:`MmSettings.from_args` reads)
join every parser that serves gRPC and lacks them: the ``vllm serve`` parser,
and the stock ``python -m vllm.entrypoints.grpc_server`` launcher's, which
defines none of its own (its process's ``__main__`` is the launcher module).
Their parsed values are carried into the environment as well, for a launcher
that builds the servicer without its namespace. Parsers of other commands
are untouched. A ``VLLM_PLUGINS`` setting that leaves this plugin out removes
the flags (the environment variables work regardless) and skips the
``EngineCore.reset_prefix_cache`` KV-flush hook.

The parse step is also where a launch that builds an engine for gRPC gets
its CUDA-graph capture cap derived from the admission step when the operator
set none (:mod:`smg_grpc_servicer.vllm.capture_cap`): the value joins the
parsed namespace the launcher builds the engine from, for both servicer
implementations and for the engine-only ranks of a multi-node engine.

In ``EngineCore`` processes, :func:`register` also wraps
``EngineCore.reset_prefix_cache`` (:func:`install_kv_flush_hook`) so that when
a cache reset succeeds, pending KV events (including ``AllBlocksCleared``) are
drained and published immediately instead of waiting for the next scheduler
step.

In the frontend process, :func:`register` (and ``smg_grpc_servicer.vllm.servicer``
at import time) wraps ``MPClient._apply_ready_response``
(:func:`smg_grpc_servicer.vllm.ready_capacity.install_ready_capacity_hook`) so
each data-parallel rank retains its own profiled ``kv_cache_size_tokens``.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import inspect
import logging
import os
import sys
import time
import types
from typing import TYPE_CHECKING, Any

# Loaded in every vLLM process: nothing heavier than the package init here.
from smg_grpc_servicer import metrics_flag, servicer_impl_flag
from smg_grpc_servicer.vllm import (
    METRICS_HOST_ENV,
    METRICS_PORT_ENV,
    SERVICER_IMPL_ENV,
    attach_vllm_logging,
    settle_logging,
)
from smg_grpc_servicer.vllm.import_hook import install_post_exec_finder
from smg_grpc_servicer.vllm.launcher_switch import (
    LAUNCHER_MODULES,
    SUPPORTED_VLLM_RELEASES,
    install_launcher_switch,
)
from smg_grpc_servicer.vllm.ready_capacity import install_ready_capacity_hook

if TYPE_CHECKING:
    from smg_grpc_servicer.vllm.start_defaults import RunnerLookup

logger = logging.getLogger(__name__)

SERVICER_IMPL_FLAG = servicer_impl_flag.SERVICER_IMPL_FLAG
SERVICER_IMPL_CHOICES = servicer_impl_flag.IMPLS
_FLAG_MARK = "_smg_servicer_impl_flag"
_ENGINE_CORE_MODULE = "vllm.v1.engine.core"
_KV_EVENTS_MODULE = "vllm.distributed.kv_events"
_FLUSH_MARK = "_smg_kv_flush_hook"
_flush_fallback_logged: set[str] = set()


def add_servicer_impl_argument(parser: argparse.ArgumentParser) -> bool:
    """Add ``--servicer-impl`` to a parser that serves gRPC (``vllm serve``'s,
    which defines ``--grpc``, or the stock gRPC launcher's own, see
    :func:`serves_grpc`) and lacks it; returns whether it was added."""
    return servicer_impl_flag.add_servicer_impl_argument(
        parser,
        applies=serves_grpc,
        help=(
            "Which implementation serves the gRPC contract under --grpc: the Rust "
            "servicer (default; smg.servicer.VllmGrpcServer, with the engine headless) or "
            f"the deprecated Python one. Unset falls back to ${SERVICER_IMPL_ENV}, then rust. "
            "The Rust one needs "
            "a launcher the switch binds (`vllm serve <model> --grpc`, or `python -m` on the "
            f"launcher module; vLLM {SUPPORTED_VLLM_RELEASES} checked) or one that carries "
            "the check in its own source; any other launcher is refused at this parse, "
            "before the engine is built."
        ),
    )


def add_metrics_arguments(parser: argparse.ArgumentParser) -> bool:
    """Add ``--metrics-port`` and ``--metrics-host`` (the Rust servicer's
    Prometheus endpoint) to a parser that serves gRPC and lacks them; returns
    whether they were added."""
    if not serves_grpc(parser):
        return False
    return metrics_flag.add_metrics_arguments(
        parser,
        port_env=METRICS_PORT_ENV,
        host_env=METRICS_HOST_ENV,
        server_class="smg.servicer.VllmGrpcServer",
    )


def serves_grpc(parser: argparse.ArgumentParser) -> bool:
    """Whether a parser is a gRPC launcher's: it defines ``--grpc`` (``vllm
    serve``), or it is the stock gRPC launcher's own parser, which has no
    ``--grpc`` because gRPC is all it serves: the process's ``__main__`` is
    the launcher module, and the parser carries the listener's ``--port``."""
    actions = parser._option_string_actions  # noqa: SLF001 — argparse's registry of option strings
    if "--grpc" in actions:
        return True
    main_spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return getattr(main_spec, "name", None) in LAUNCHER_MODULES and "--port" in actions


def add_mm_arguments_to_grpc_parser(parser: argparse.ArgumentParser) -> list[str]:
    """Add the ``--mm-*`` flags to a gRPC launcher's parser that lacks them;
    returns the flags added (none for other parsers)."""
    if not serves_grpc(parser):
        return []
    from smg_grpc_servicer.vllm.mm_processor import add_mm_arguments

    return add_mm_arguments(parser)


def handoff_mm_flags(parser: argparse.ArgumentParser, parsed: Any) -> Any | None:
    """After a parse by a parser that serves gRPC: its `--mm-*` values go to
    the servicer this process builds and into the environment, whether this
    parse defined the flags or the parser had them already (a `vllm serve`
    with its own; a second parse of the same parser). Returns the settings
    kept, None for a parser of another command."""
    if not serves_grpc(parser):
        return None
    from smg_grpc_servicer.vllm.mm_processor import carry_mm_flags

    return carry_mm_flags(parsed)


def launches_engine(parser: argparse.ArgumentParser, parsed: Any) -> bool:
    """Whether a parse builds an engine this package serves: the stock gRPC
    launcher's (gRPC is all it serves), ``vllm serve --grpc``, and ``vllm
    serve --headless`` (the engine-only ranks of a multi-node engine, started
    with the leader's flags). An HTTP ``vllm serve`` is not this package's
    launch and keeps the engine's own defaults."""
    if not serves_grpc(parser):
        return False
    actions = parser._option_string_actions  # noqa: SLF001 — argparse's registry of option strings
    if "--grpc" not in actions:
        return True
    return bool(getattr(parsed, "grpc", False) or getattr(parsed, "headless", False))


def handoff_start_defaults(
    parser: Any,
    parsed: Any,
    args: Any = None,
    *,
    explicit: bool = False,
    runner_out: list[RunnerLookup] | None = None,
):
    if not launches_engine(parser, parsed):
        return None
    from smg_grpc_servicer.vllm.start_defaults import apply_start_defaults

    argv = sys.argv[1:] if args is None else args
    stated = explicit or getattr(parsed, "max_num_seqs", None) != parser.get_default("max_num_seqs")
    try:
        return apply_start_defaults(parsed, argv=argv, explicit=stated, runner_out=runner_out)
    except ValueError as error:
        parser.error(str(error))


def handoff_capture_cap(
    parser: argparse.ArgumentParser, parsed: Any, *, runner_type: RunnerLookup | None = None
) -> Any | None:
    """After a parse that launches an engine for gRPC: the CUDA-graph capture
    cap derived from the admission step joins the namespace where the
    operator set none, and one line says what applies. A knob value the
    derivation does not take is a usage error (exit code 2, the variable and
    the value named), as a bad flag value would be. Returns the decision,
    ``None`` for any other parse."""
    if not launches_engine(parser, parsed):
        return None
    from smg_grpc_servicer.vllm.capture_cap import apply_capture_cap, log_capture_cap

    try:
        cap = apply_capture_cap(parsed, runner_type=runner_type)
    except ValueError as error:
        parser.error(str(error))
    log_capture_cap(cap)
    return cap


def check_servicer_impl(parser: argparse.ArgumentParser, parsed: Any) -> str | None:
    """After a parse that serves gRPC (a gRPC launcher's parser, with
    ``--grpc`` given where the parser has the flag): the implementation the
    parse selected (the flag, else the environment), with a Rust selection
    verified against the launcher here, in the launcher's own argument parse
    and before it builds the engine: a value the switch cannot use, or a
    launcher the switch cannot bind (``launcher_switch.require_launcher_hook``),
    is one ERROR line and exit code 2 now, not a Python servicer that refuses
    once the model has loaded. ``None`` for a parse that serves no gRPC
    (another command's, ``vllm serve`` without ``--grpc``), which selects
    nothing."""
    if not serves_grpc(parser) or getattr(parsed, "grpc", None) is False:
        return None
    from smg_grpc_servicer.rust_lifecycle import (
        ServicerConfigError,
        check_metrics_port_needs_rust,
        configuration_exit,
    )
    from smg_grpc_servicer.vllm.launcher_switch import require_launcher_hook
    from smg_grpc_servicer.vllm.rust import configure_logging, resolve_servicer_impl

    try:
        impl = resolve_servicer_impl(parsed)
        if impl == "rust":
            require_launcher_hook()
        # A metrics port under the Python servicer is a port nobody serves:
        # refused here, with the other configuration errors.
        check_metrics_port_needs_rust(impl, parsed, METRICS_PORT_ENV)
    except ServicerConfigError as error:
        configure_logging()
        raise configuration_exit(error) from None
    return impl


def _log_flush_fallback_once(reason: str, *, runtime: bool = False) -> None:
    if reason in _flush_fallback_logged:
        return
    _flush_fallback_logged.add(reason)
    if runtime:
        settle_logging()
    else:
        attach_vllm_logging()
    logger.info(
        "vLLM KV flush event publishing disabled (%s); leaving reset_prefix_cache unchanged",
        reason,
    )


def _accepts_call(fn: Any, *args: Any, **kwargs: Any) -> bool:
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    try:
        sig.bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def _resolve_kv_event_batch() -> Any | None:
    try:
        module = importlib.import_module(_KV_EVENTS_MODULE)
    except ImportError as error:
        _log_flush_fallback_once(f"{_KV_EVENTS_MODULE} unavailable: {error}")
        return None
    batch_cls = getattr(module, "KVEventBatch", None)
    if not callable(batch_cls):
        _log_flush_fallback_once(f"{_KV_EVENTS_MODULE}.KVEventBatch is missing")
        return None
    if not _accepts_call(batch_cls, ts=0.0, events=[]):
        _log_flush_fallback_once(f"{_KV_EVENTS_MODULE}.KVEventBatch signature changed")
        return None
    return batch_cls


def _restore_kv_events(kv_cache_manager: Any, events: list[Any], *, prepend: bool = True) -> bool:
    if not events:
        return True
    block_pool = getattr(kv_cache_manager, "block_pool", None)
    if block_pool is None or not getattr(block_pool, "enable_kv_cache_events", True):
        return False
    queue = getattr(block_pool, "kv_event_queue", None)
    if not isinstance(queue, list):
        return False
    if prepend:
        queue[:0] = events
    else:
        queue.extend(events)
    return True


def _publish_pending_kv_events(engine_core: Any, batch_cls: Any) -> None:
    # Validate every internal (including rollback queue) before draining so an
    # incompatible vLLM leaves both queues untouched for the next scheduler step.
    scheduler = getattr(engine_core, "scheduler", None)
    if scheduler is None:
        _log_flush_fallback_once("EngineCore.scheduler is missing", runtime=True)
        return
    kv_cache_manager = getattr(scheduler, "kv_cache_manager", None)
    take_events = getattr(kv_cache_manager, "take_events", None)
    if not callable(take_events) or not _accepts_call(take_events):
        _log_flush_fallback_once(
            "scheduler.kv_cache_manager.take_events() is unavailable", runtime=True
        )
        return
    block_pool = getattr(kv_cache_manager, "block_pool", None)
    if block_pool is not None and not getattr(block_pool, "enable_kv_cache_events", True):
        return
    if block_pool is None or not isinstance(getattr(block_pool, "kv_event_queue", None), list):
        _log_flush_fallback_once(
            "scheduler.kv_cache_manager.block_pool.kv_event_queue is unavailable",
            runtime=True,
        )
        return
    publisher = getattr(scheduler, "kv_event_publisher", None)
    publish = getattr(publisher, "publish", None)
    if not callable(publish) or not _accepts_call(publish, None):
        _log_flush_fallback_once(
            "scheduler.kv_event_publisher.publish(batch) is unavailable", runtime=True
        )
        return
    connector = getattr(scheduler, "connector", None)
    take_connector_events = None
    if connector is not None:
        take_connector_events = getattr(connector, "take_events", None)
        if not callable(take_connector_events) or not _accepts_call(take_connector_events):
            _log_flush_fallback_once(
                "scheduler.connector.take_events() is unavailable", runtime=True
            )
            return

    connector_events: list[Any] = []
    manager_events: list[Any] = []
    manager_drained = False
    try:
        # Drain connector first so block_pool stays undrained; partial yields append on error.
        if take_connector_events is not None:
            raw_connector_events: Any = take_connector_events()
            if raw_connector_events:
                for event in raw_connector_events:
                    connector_events.append(event)
        raw_events: Any = take_events()
        manager_drained = True
        if raw_events:
            for event in raw_events:
                manager_events.append(event)
        events = [*manager_events, *connector_events]
        if not events:
            return
        publish(batch_cls(ts=time.time(), events=events))
    except Exception:
        unsent = [*manager_events, *connector_events]
        # Connectors have no rollback queue; restored connector events share
        # block_pool.kv_event_queue and are re-annotated by KVCacheManager.take_events.
        restored = _restore_kv_events(kv_cache_manager, unsent, prepend=manager_drained)
        settle_logging()
        if not unsent:
            detail = "before draining"
        elif restored:
            detail = f"restored {len(unsent)} pending event(s)"
        else:
            detail = f"could not restore {len(unsent)} pending event(s)"
        logger.warning(
            "vLLM KV flush event publishing failed (%s); keeping reset_prefix_cache result",
            detail,
            exc_info=True,
        )


def _wrap_engine_core_module(module: types.ModuleType) -> bool:
    if type(module) is _PendingEngineCoreModule:
        object.__setattr__(module, "__class__", types.ModuleType)
    engine_core = getattr(module, "EngineCore", None)
    if not isinstance(engine_core, type):
        _log_flush_fallback_once(f"{_ENGINE_CORE_MODULE}.EngineCore is missing")
        return False
    original = getattr(engine_core, "reset_prefix_cache", None)
    if getattr(original, _FLUSH_MARK, False):
        return True
    if not callable(original):
        _log_flush_fallback_once(f"{_ENGINE_CORE_MODULE}.EngineCore.reset_prefix_cache is missing")
        return False
    batch_cls = _resolve_kv_event_batch()
    if batch_cls is None:
        return False

    # functools.wraps preserves the signature EngineCoreProc._convert_msgspec_args reads.
    @functools.wraps(original)
    def reset_prefix_cache(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        if result is True:
            _publish_pending_kv_events(self, batch_cls)
        return result

    setattr(reset_prefix_cache, _FLUSH_MARK, True)
    engine_core.reset_prefix_cache = reset_prefix_cache  # type: ignore[method-assign]
    return True


class _PendingEngineCoreModule(types.ModuleType):
    """One-shot wrapper for ``vllm.v1.engine.core`` when registered mid-import."""

    def __getattribute__(self, name: str) -> Any:
        if name not in ("__dict__", "__class__", "__spec__"):
            spec = object.__getattribute__(self, "__dict__").get("__spec__")
            if not getattr(spec, "_initializing", False):
                _wrap_engine_core_module(self)
        return types.ModuleType.__getattribute__(self, name)


def install_kv_flush_hook() -> bool:
    """Wrap ``EngineCore.reset_prefix_cache`` to publish pending KV events on
    ``True``: wraps now if ``vllm.v1.engine.core`` is loaded, arranges a
    one-shot post-import wrap if it is mid-import, and installs a meta-path
    hook for deferred imports so forked children inherit it without eagerly
    importing engine core on CLI invocations."""
    install_post_exec_finder(_ENGINE_CORE_MODULE, _wrap_engine_core_module)
    module = sys.modules.get(_ENGINE_CORE_MODULE)
    if module is None:
        return False
    if getattr(getattr(module, "__spec__", None), "_initializing", False):
        if type(module) is types.ModuleType:
            module.__class__ = _PendingEngineCoreModule
        return False
    return _wrap_engine_core_module(module)


def register() -> None:
    """The ``vllm.general_plugins`` entry point. Idempotent, and loaded in
    every vLLM process: it wraps the parser class's parse step, installs the
    launcher switch's import hook, hooks ``EngineCore.reset_prefix_cache`` to
    publish pending KV events, and hooks ``MPClient._apply_ready_response`` to
    retain per-rank KV capacities."""
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    install_kv_flush_hook()
    install_ready_capacity_hook()
    if getattr(FlexibleArgumentParser, _FLAG_MARK, False):
        return
    original = FlexibleArgumentParser.parse_known_args

    @functools.wraps(original)
    def parse_known_args(self: Any, args: Any = None, namespace: Any = None) -> Any:
        # The launcher's own parse runs inside its main(), after its body
        # defined serve_grpc: a launcher running as __main__ (python -m on the
        # launcher module) is bound here when register() ran before that
        # definition existed (vLLM loaded the plugins during the launcher's
        # own imports). Idempotent and cheap on every other parse.
        install_launcher_switch()
        # The option joins right before parsing, after the launcher finished
        # building the parser, so it is there for `--help` and for the
        # subcommand parse `vllm serve` dispatches to.
        add_servicer_impl_argument(self)
        add_metrics_arguments(self)
        add_mm_arguments_to_grpc_parser(self)
        k, unset, prev = "max_num_seqs", object(), getattr(namespace, "max_num_seqs", None)
        had = namespace is not None and hasattr(namespace, k)
        track = serves_grpc(self) and prev is None and any(a.dest == k for a in self._actions)  # noqa: SLF001
        ns = (argparse.Namespace() if namespace is None else namespace) if track else namespace
        if track:
            setattr(ns, k, unset)
        args = None if args is None else list(args)
        try:
            parsed, extras = original(self, args, ns)
        finally:
            wrote = track and getattr(ns, k, unset) is not unset
            if track and not wrote:
                setattr(ns, k, prev) if had else delattr(ns, k)
        if track and not (wrote or had) and (dflt := self.get_default(k)) is not argparse.SUPPRESS:
            setattr(parsed, k, dflt)
        impl = getattr(parsed, "servicer_impl", None)
        if impl:
            # The Python servicer's guard reads only the environment: carry the
            # flag there, so a switch that never bound still fails loudly.
            os.environ[SERVICER_IMPL_ENV] = impl
        # A Rust selection is checked against the launcher first, before
        # anything else is derived or logged for a launch that is not going
        # ahead: a launcher the switch cannot bind is refused here, not by the
        # Python servicer after the model loaded, and the refusal is the only
        # line such a launch prints.
        check_servicer_impl(self, parsed)
        # Upstream's launcher builds the Python servicer without its
        # namespace: a gRPC parser's parsed settings are kept for it in this
        # process (so a flag stays `source=flag`), and the set values go into
        # the environment too; on every gRPC parse, the flags' origin aside.
        handoff_mm_flags(self, parsed)
        runner: list[RunnerLookup] = []
        exp = prev is not None or wrote
        handoff_start_defaults(self, parsed, args, explicit=exp, runner_out=runner)
        # A launch that builds an engine for gRPC: the capture cap the
        # engine would default below the admission step is derived here.
        handoff_capture_cap(self, parsed, runner_type=runner[0] if runner else None)
        return parsed, extras

    FlexibleArgumentParser.parse_known_args = parse_known_args  # type: ignore[method-assign]
    setattr(FlexibleArgumentParser, _FLAG_MARK, True)
    # `vllm serve` imports the launcher after the parse; the finder binds the
    # switch as it loads. A launcher running as __main__ has defined
    # serve_grpc by the time vLLM loads the plugins from its main(), and is
    # bound in its namespace now.
    install_launcher_switch()
