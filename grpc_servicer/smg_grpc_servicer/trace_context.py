"""The Router's W3C trace context, from a call's gRPC metadata to the engine's tracer.

Every servicer reads it the same way; each hands it to its engine the way the
engine's own frontend does, so the engine's spans for the request join the
Router's trace.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

try:
    from opentelemetry import trace
    from opentelemetry.sdk import trace as sdk_trace
    from opentelemetry.sdk.trace.sampling import DEFAULT_OFF, DEFAULT_ON, ParentBasedTraceIdRatio
except ImportError:
    sdk_trace = None

#: The W3C Trace Context headers, as the Router injects them into gRPC metadata.
TRACE_CONTEXT_KEYS = ("traceparent", "tracestate")


def trace_headers(metadata: Iterable[tuple[str, str | bytes]]) -> dict[str, str] | None:
    """The trace context among the call's ``invocation_metadata()``, keyed by
    header name (the shape an engine's tracer takes as external headers), or
    ``None`` when the call carries none (the engine then starts no span, or a
    trace of its own, for the request)."""
    headers = {
        key: value
        for key, value in metadata
        if key in TRACE_CONTEXT_KEYS and isinstance(value, str)
    }
    return headers or None


# SMG emits W3C version 00. Both IDs must be nonzero and the low flag bit
# must be clear. Leave malformed and future versions to the engine.
_UNSAMPLED = re.compile(r"00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f][02468ace]")


def _drops_unsampled_parent() -> bool:
    """Only skip work for the SDK's built-in remote-parent drop policy."""
    if sdk_trace is None:
        return False
    provider = trace.get_tracer_provider()
    if type(provider) is not sdk_trace.TracerProvider:
        return False
    sampler = getattr(provider, "sampler", None)
    # A custom ParentBased can record unsampled parents. Leave its decision
    # to the engine so a stateful sampler runs only once.
    return (
        sampler is DEFAULT_ON or sampler is DEFAULT_OFF or type(sampler) is ParentBasedTraceIdRatio
    )


def skip_request_trace(headers: Mapping[str, str] | None) -> bool:
    """Skip engine span setup only when the sampler follows an unsampled parent."""
    if not headers:
        return False
    parent = headers.get("traceparent")
    return (
        isinstance(parent, str)
        and _UNSAMPLED.fullmatch(parent) is not None
        and _drops_unsampled_parent()
    )
