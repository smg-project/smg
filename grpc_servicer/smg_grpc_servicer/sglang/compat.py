"""Adapt SGLang module moves and scheduler layouts at the engine boundary."""

import importlib
import logging
from collections.abc import Callable
from typing import Any


def get_tokenizer(*args: Any, **kwargs: Any) -> Any:
    """Load through the engine's tokenizer factory on either module layout."""
    try:
        module = importlib.import_module("sglang.srt.hf_transformers.tokenizer")
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "sglang.srt.hf_transformers",
            "sglang.srt.hf_transformers.tokenizer",
        }:
            raise
        module = importlib.import_module("sglang.srt.utils.hf_transformers_utils")
    return module.get_tokenizer(*args, **kwargs)


def get_disaggregation_types() -> tuple[Any, str]:
    """Return the engine's mode enum and fake host without eager engine imports."""
    try:
        module = importlib.import_module("sglang.srt.disaggregation.mode")
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.disaggregation.mode":
            raise
        module = importlib.import_module("sglang.srt.disaggregation.utils")
    return module.DisaggregationMode, module.FAKE_BOOTSTRAP_HOST


def get_multimodal_types() -> tuple[Any, Any, Any]:
    """Return the engine's modality, data item and processor output types."""
    try:
        module = importlib.import_module("sglang.srt.managers.req_types")
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.managers.req_types":
            raise
        module = importlib.import_module("sglang.srt.managers.schedule_batch")
    return module.Modality, module.MultimodalDataItem, module.MultimodalProcessorOutput


class SchedulerOutputAdapter:
    """Normalize one scheduler socket's outputs without changing the wire schema.

    Select token/usage layouts independently on the first batch: upstream changed
    them in separate commits. Only sparse usage needs retained request state.
    """

    def __init__(self, *, allow_empty_rows: bool = False) -> None:
        """Own one stream; only the Python consumer permits absent legacy rows."""
        self._allow_empty_rows = allow_empty_rows
        self._rows: Callable[[Any], list[list[int]]] | None = None
        self._usage: Callable[[SchedulerOutputAdapter, Any], tuple[list[int], list[int]]] | None = (
            None
        )
        self._counts: dict[str, tuple[int, int]] = {}
        self._has_dense_usage = False

    def read(self, out: Any) -> tuple[list[list[int]], list[int], list[int]]:
        """Return token rows and cumulative counts without mutating engine output."""
        if self._rows is None:
            # msgspec structs in SGLang; vars also supports dataclass/test outputs.
            fields = getattr(type(out), "__struct_fields__", None)
            if fields is None:
                fields = vars(out)
            if "output_ids_flat" in fields and "output_ids_offsets" in fields:
                self._rows = self._flat_rows
            elif "output_ids" in fields:
                self._rows = (
                    self._legacy_rows_or_empty if self._allow_empty_rows else self._legacy_rows
                )
            else:
                raise ValueError("unsupported BatchTokenIDOutput token layout")
        rows = self._rows(out)
        prompts, cached = self.read_usage(out)
        return rows, prompts, cached

    def read_usage(self, out: Any) -> tuple[list[int], list[int]]:
        """Read generation or embedding usage, retaining only sparse updates."""
        if self._usage is None:
            fields = getattr(type(out), "__struct_fields__", None)
            if fields is None:
                fields = vars(out)
            self._has_dense_usage = "prompt_tokens" in fields and "cached_tokens" in fields
            # Store an unbound reader: a bound sparse method would retain this
            # adapter until cyclic GC, including one-shot embedding adapters.
            self._usage = (
                type(self)._sparse_usage if "request_stats" in fields else type(self)._dense_usage
            )
        return self._usage(self, out)

    def forget(self, rid: str) -> None:
        """Release retained counts on cancellation or terminal output."""
        self._counts.pop(rid, None)

    @staticmethod
    def _legacy_rows(out: Any) -> list[list[int]]:
        """Reuse list rows and box legacy array rows once for MessagePack."""
        rows = out.output_ids
        if rows is None or len(rows) != len(out.rids):
            raise ValueError("output_ids row count does not match rids")
        # Older engines use array('q') rows; lists need no second copy.
        return [row if isinstance(row, list) else list(row) for row in rows]

    @staticmethod
    def _legacy_rows_or_empty(out: Any) -> list[list[int]]:
        """Preserve the Python consumer's empty-token fallback on older engines."""
        if not out.output_ids:
            return [[] for _ in out.rids]
        return SchedulerOutputAdapter._legacy_rows(out)

    @staticmethod
    def _flat_rows(out: Any) -> list[list[int]]:
        """Validate offsets and box the flat array once before slicing rows."""
        flat, offsets = out.output_ids_flat, out.output_ids_offsets
        if (
            flat is None
            or offsets is None
            or len(offsets) != len(out.rids) + 1
            or offsets[0] != 0
            or offsets[-1] != len(flat)
        ):
            raise ValueError("invalid BatchTokenIDOutput flat token offsets")
        # Box the flat array once, avoiding an intermediate array per row.
        tokens = flat if isinstance(flat, list) else list(flat)
        rows = []
        for start, end in zip(offsets, offsets[1:]):
            if start < 0 or end < start:
                raise ValueError("invalid BatchTokenIDOutput flat token offsets")
            rows.append(tokens[start:end])
        return rows

    def _dense_usage(self, out: Any) -> tuple[list[int], list[int]]:
        """Reuse complete legacy columns without creating request state."""

        def column(values: list[int] | None) -> list[int]:
            """Pad absent counts to the batch width."""
            if values is not None and len(values) == len(out.rids):
                return values
            values = list(values or [])
            values.extend(0 for _ in range(len(out.rids) - len(values)))
            return values

        return column(out.prompt_tokens), column(out.cached_tokens)

    def _sparse_usage(self, out: Any) -> tuple[list[int], list[int]]:
        """Carry first/retracted counts forward until each request finishes."""
        prompts, cached = [], []
        stats = out.request_stats or []
        # Modern SGLang also retains dense headers for its native Rust sink.
        dense_prompts = (out.prompt_tokens or []) if self._has_dense_usage else []
        dense_cached = (out.cached_tokens or []) if self._has_dense_usage else []
        reasons = out.finished_reasons or []
        for i, rid in enumerate(out.rids):
            current = stats[i] if i < len(stats) else None
            if current is not None:
                counts = (current.prompt_tokens, current.cached_tokens)
                self._counts[rid] = counts
            elif i < len(dense_prompts):
                counts = (dense_prompts[i], dense_cached[i] if i < len(dense_cached) else 0)
                self._counts[rid] = counts
            else:
                counts = self._counts.get(rid, (0, 0))
            prompts.append(counts[0])
            cached.append(counts[1])
            if i < len(reasons) and reasons[i] is not None:
                self.forget(rid)
        return prompts, cached


# The server args a later release of the engine declares secret: its
# credentials and its watermark secrets.
_DECLARED_SECRETS = frozenset(
    {
        "api_key",
        "admin_api_key",
        "ssl_keyfile_password",
        "hicache_storage_backend_extra_config",
        "unified_cache_external_linker_config",
        "watermark_key",
        "watermark_key_b",
        "watermark_keys",
        "watermark_config",
    }
)


def redact_engine_secrets(server_args: dict[str, Any]) -> dict[str, Any]:
    """Replace what the engine itself declares secret among its server args,
    on a release that declares it; an older release drops, by name, what a
    later release declares secret."""
    try:
        from sglang.srt.server_args import redact_server_args_secrets
    except ImportError:
        return {k: v for k, v in server_args.items() if k not in _DECLARED_SECRETS}
    return redact_server_args_secrets(server_args)


def kv_events_supports_bind() -> bool:
    """Whether the installed SGLang ``KVEventsConfig`` honors an explicit ``bind`` flag.

    SGLang v0.5.21 has no ``bind`` field (Pydantic silently drops unknown keys
    and ``ZmqEventPublisher`` connects instead of binding concrete endpoints);
    v0.5.23+ added ``bind: Optional[bool]``. Returns ``False`` when SGLang is
    absent or predates the field so concrete PUB endpoints are never assumed to
    bind.
    """
    try:
        from sglang.srt.disaggregation.kv_events import KVEventsConfig
    except ImportError:
        return False
    fields = getattr(KVEventsConfig, "model_fields", None)
    if fields is not None:
        return "bind" in fields
    legacy_fields = getattr(KVEventsConfig, "__fields__", None)
    return legacy_fields is not None and "bind" in legacy_fields


def parse_kv_bind(raw: Any) -> bool | None:
    """Parse ``KVEventsConfig.bind`` matching Pydantic bool coercion."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int | float) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        norm = raw.lower()
        if norm in ("true", "t", "1", "yes", "y", "on"):
            return True
        if norm in ("false", "f", "0", "no", "n", "off"):
            return False
    return None


def resolved_server_args(server_args: Any) -> Any:
    """Return SGLang's resolved view of ``server_args`` when installed.

    Only falls back to ``server_args`` when the resolver module is absent
    (older SGLang releases); errors raised by an installed resolver propagate.
    """
    try:
        from sglang.srt.arg_groups.model_override_base import resolved_view
    except ImportError:
        return server_args
    return resolved_view(server_args)


def resolve_server_args(server_args: Any) -> None:
    """Run SGLang's idempotent ``resolve_once()`` when present and not yet finished."""
    if getattr(server_args, "_resolution_finished", False):
        return
    resolve_once = getattr(server_args, "resolve_once", None)
    if callable(resolve_once):
        resolve_once()


def resolve_auto_parsers(server_args: Any) -> None:
    """Detect an ``auto`` reasoning or tool-call parser before publishing, as
    SGLang's own launcher does; a scheduler takes an unresolved ``auto`` as a
    parser name and fails to start. A parser already resolved is left alone."""
    resolved = resolved_server_args(server_args)
    if "auto" not in (
        getattr(resolved, "reasoning_parser", None),
        getattr(resolved, "tool_call_parser", None),
    ):
        return
    from sglang.srt.parser.template_detection import resolve_auto_parsers as detect

    detect(server_args)


_OVERRIDES_MODULES = frozenset(
    {
        "sglang",
        "sglang.srt",
        "sglang.srt.arg_groups",
        "sglang.srt.arg_groups.overrides",
    }
)
_RUNTIME_CONTEXT_MODULES = frozenset(
    {
        "sglang",
        "sglang.srt",
        "sglang.srt.runtime_context",
    }
)


def _is_published(server_args: Any) -> bool:
    """Return whether ``server_args`` is already published in SGLang's runtime context."""
    try:
        module = importlib.import_module("sglang.srt.runtime_context")
    except ModuleNotFoundError as exc:
        if exc.name in _RUNTIME_CONTEXT_MODULES:
            return False
        raise
    get_context = getattr(module, "get_context", None)
    if get_context is None:
        return False
    try:
        return get_context().server_args is server_args
    except ValueError:
        return False


def declare_server_args(server_args: Any, source: str, **fields: Any) -> bool:
    """Record resolved overrides on SGLang's sealed ``ServerArgs`` when installed.

    Returns ``False`` when the override API is absent (older SGLang releases)
    or ``server_args`` is already published; errors from an installed resolver
    propagate.
    """
    try:
        module = importlib.import_module("sglang.srt.arg_groups.overrides")
    except ModuleNotFoundError as exc:
        if exc.name in _OVERRIDES_MODULES:
            return False
        raise
    declare_resolution = getattr(module, "declare_resolution", None)
    if declare_resolution is None:
        return False
    try:
        declare_resolution(server_args, source, **fields)
    except ValueError:
        if _is_published(server_args):
            return False
        raise
    return True


_FAKE_CONN_MODULES = frozenset(
    {
        "sglang",
        "sglang.srt",
        "sglang.srt.disaggregation",
        "sglang.srt.disaggregation.fake",
        "sglang.srt.disaggregation.fake.conn",
    }
)
_PREFILL_DISAGG_MODULES = frozenset(
    {
        "sglang",
        "sglang.srt",
        "sglang.srt.disaggregation",
        "sglang.srt.disaggregation.prefill",
    }
)


def standin_kv_freed() -> bool:
    """Only enable the ladder if stand-in prefill requests send an empty final chunk.

    A sender that has ``should_send_kv_chunk`` decides it. Without that predicate, a
    prefill mixin with ``send_kv`` and no ``send_kv_chunk`` always sends the last chunk.
    """
    log = logging.getLogger(__name__)
    try:
        try:
            fake_mod = importlib.import_module("sglang.srt.disaggregation.fake.conn")
        except ModuleNotFoundError as error:
            if error.name in _FAKE_CONN_MODULES:
                log.debug("SGLang stand-in KV probe unavailable: %r", error)
                return False
            raise

        sender_cls = getattr(fake_mod, "FakeKVSender", None)
        if sender_cls is None:
            log.debug("SGLang stand-in KV probe unavailable: FakeKVSender missing")
            return False

        if hasattr(sender_cls, "should_send_kv_chunk"):
            try:
                # The predicate needs no live transfer. Bind it once so a signature
                # mismatch cannot shift last_chunk into the num_pages argument.
                sender = sender_cls.__new__(sender_cls)
                return sender.should_send_kv_chunk(0, True) is True
            except (AttributeError, TypeError) as error:
                log.debug("SGLang stand-in KV probe unavailable: %r", error)
                return False

        if not (
            callable(getattr(sender_cls, "send", None))
            and callable(getattr(sender_cls, "poll", None))
        ):
            return False

        try:
            prefill_mod = importlib.import_module("sglang.srt.disaggregation.prefill")
        except ModuleNotFoundError as error:
            if error.name in _PREFILL_DISAGG_MODULES:
                log.debug("SGLang stand-in KV probe unavailable: %r", error)
                return False
            raise

        mixin = getattr(prefill_mod, "SchedulerDisaggregationPrefillMixin", None)
        if mixin is None:
            log.debug(
                "SGLang stand-in KV probe unavailable: SchedulerDisaggregationPrefillMixin missing"
            )
            return False

        return callable(getattr(mixin, "send_kv", None)) and not hasattr(mixin, "send_kv_chunk")
    except Exception:
        log.warning("SGLang stand-in KV probe failed, using minimal prefill warm-up", exc_info=True)
        return False
