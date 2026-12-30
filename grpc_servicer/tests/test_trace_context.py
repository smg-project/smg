"""The Router's trace context, read off a call's metadata (engine-free)."""

import pytest
from smg_grpc_servicer import trace_context
from smg_grpc_servicer.trace_context import trace_headers

TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def test_trace_context_metadata_becomes_trace_headers():
    metadata = (
        ("user-agent", "grpc-rust/0.1"),
        ("traceparent", TRACEPARENT),
        ("tracestate", "vendor=a"),
    )
    assert trace_headers(metadata) == {"traceparent": TRACEPARENT, "tracestate": "vendor=a"}


def test_a_call_without_the_context_sets_none():
    assert trace_headers((("user-agent", "grpc-rust/0.1"),)) is None
    assert trace_headers(()) is None


def test_binary_metadata_is_not_a_trace_header():
    assert trace_headers((("traceparent", b"binary"),)) is None


def test_only_valid_unsampled_parents_skip_request_tracing(monkeypatch):
    monkeypatch.setattr(trace_context, "_drops_unsampled_parent", lambda: True)
    skip = trace_context.skip_request_trace
    parent = TRACEPARENT[:-2] + "00"
    assert skip({"traceparent": parent})
    assert skip({"traceparent": TRACEPARENT[:-2] + "02"})
    assert not skip(None)
    assert not skip({"tracestate": "vendor=a"})
    for value in (
        TRACEPARENT,
        TRACEPARENT[:-2] + "03",
        "ff" + parent[2:],
        "00-bad-00",
        parent + "-extra",
        parent.replace(parent[3:35], "0" * 32),
        parent.replace(parent[36:52], "0" * 16),
    ):
        assert not skip({"traceparent": value})

    monkeypatch.setattr(trace_context, "_drops_unsampled_parent", lambda: False)
    assert not skip({"traceparent": parent})


def test_missing_sdk_preserves_engine_tracing(monkeypatch):
    monkeypatch.setattr(trace_context, "sdk_trace", None)
    assert not trace_context.skip_request_trace({"traceparent": TRACEPARENT[:-2] + "00"})


def test_active_sampler_overrides_environment_for_remote_parents(monkeypatch):
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    sampling = sdk.sampling
    headers = {"traceparent": TRACEPARENT[:-2] + "00"}

    class CustomRatio(sampling.ParentBasedTraceIdRatio):
        def should_sample(self, *args, **kwargs):
            raise AssertionError("Only the engine should call a custom sampler")

    custom = sampling.ParentBased(sampling.ALWAYS_ON, remote_parent_not_sampled=sampling.ALWAYS_ON)
    for sampler, expected in (
        (sampling.DEFAULT_ON, True),
        (sampling.DEFAULT_OFF, True),
        (sampling.ParentBasedTraceIdRatio(0.1), True),
        (sampling.ALWAYS_ON, False),
        (sampling.ParentBased(sampling.ALWAYS_ON), False),
        (custom, False),
        (CustomRatio(0.1), False),
    ):
        monkeypatch.setenv(
            "OTEL_TRACES_SAMPLER", "always_on" if expected else "parentbased_always_on"
        )
        provider = sdk.TracerProvider(sampler=sampler, shutdown_on_exit=False)
        monkeypatch.setattr(trace_context.trace, "get_tracer_provider", lambda: provider)
        assert trace_context.skip_request_trace(headers) is expected
