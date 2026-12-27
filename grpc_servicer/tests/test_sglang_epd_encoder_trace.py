"""Tests for W3C trace context consumption in managed SGLang NativeEncoder.execute."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from smg_grpc_servicer import trace_context
from smg_grpc_servicer.sglang import epd_encoder

TRACE_ID_HEX = "4bf92f3577b34da6a3ce929d0e0e4736"
PARENT_SPAN_HEX = "00f067aa0ba902b7"
TRACEPARENT = f"00-{TRACE_ID_HEX}-{PARENT_SPAN_HEX}-01"
TRACE_HEADERS = {"traceparent": TRACEPARENT, "tracestate": "vendor=a"}


class _FakeEncoder:
    transfer_backend = "http"
    _embedding_dims = {}
    _element_size = 2

    async def abandon_request(self, rid):
        return None

    async def release_request(self, rid):
        return None

    def clear_abandoned_request(self, rid):
        return None


class _FakeModality:
    IMAGE = "IMAGE"

    @classmethod
    def from_str(cls, value):
        return value.upper()


def _install_fake_sglang(monkeypatch, execute_pipeline):
    async def _publish(*args, **kwargs):
        return None

    server_mod = SimpleNamespace(meta_registry=SimpleNamespace(publish=_publish))
    runtime_mod = SimpleNamespace(execute_encode_pipeline=execute_pipeline)
    req_types_mod = SimpleNamespace(Modality=_FakeModality)
    for name, mod in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.disaggregation", SimpleNamespace()),
        (
            "sglang.srt.disaggregation.encoder",
            SimpleNamespace(server=server_mod, runtime=runtime_mod),
        ),
        ("sglang.srt.disaggregation.encoder.server", server_mod),
        ("sglang.srt.disaggregation.encoder.runtime", runtime_mod),
        ("sglang.srt.managers", SimpleNamespace(req_types=req_types_mod)),
        ("sglang.srt.managers.req_types", req_types_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def _execute_command(rid="trace-req", trace_headers=None):
    command = {
        "rid": rid,
        "remaining_ms": 5000,
        "modality": "image",
        "num_parts": 1,
        "part_idx": 0,
        "item_count": 1,
        "embedding_tokens": 4,
        "prefill_host": "127.0.0.1",
    }
    if trace_headers is not None:
        command["trace_headers"] = trace_headers
    return command


def _make_owner():
    backend = SimpleNamespace(encoder=_FakeEncoder(), scheduler=SimpleNamespace())
    return epd_encoder.NativeEncoder({"max_receivers": 4}, backend)


def _install_stub_otel(monkeypatch, *, provider_kind="active", extract_raises=False):
    events = []

    class _NoOpTracerProvider:
        pass

    class _ProxyTracerProvider:
        def __init__(self, real=None):
            self._real_tracer_provider = real

    class _ActiveProvider:
        pass

    class _SpanKind:
        SERVER = "SERVER"

    class _Tracer:
        def start_as_current_span(self, name, *, context=None, kind=None, attributes=None):
            @contextmanager
            def _cm():
                events.append(("enter", name, context, kind, dict(attributes or {})))
                try:
                    yield
                except BaseException as exc:
                    events.append(("error", name, type(exc).__name__))
                    raise
                finally:
                    events.append(("exit", name))

            return _cm()

    if provider_kind == "noop":
        active_provider = _NoOpTracerProvider()
    elif provider_kind == "unset_proxy":
        active_provider = _ProxyTracerProvider(real=None)
    else:
        active_provider = _ActiveProvider()

    def _extract(headers):
        if extract_raises:
            raise RuntimeError("broken propagator")
        events.append(("extract", dict(headers)))
        return {"extracted": dict(headers)}

    propagate_mod = SimpleNamespace(extract=_extract)
    trace_mod = SimpleNamespace(
        NoOpTracerProvider=_NoOpTracerProvider,
        ProxyTracerProvider=_ProxyTracerProvider,
        SpanKind=_SpanKind,
        get_tracer_provider=lambda: active_provider,
        get_tracer=lambda name: _Tracer(),
    )
    otel_pkg = SimpleNamespace(propagate=propagate_mod, trace=trace_mod)
    monkeypatch.setitem(sys.modules, "opentelemetry", otel_pkg)
    monkeypatch.setitem(sys.modules, "opentelemetry.propagate", propagate_mod)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace_mod)
    return events


@pytest.mark.asyncio
async def test_native_encoder_execute_joins_w3c_trace_span(monkeypatch):
    """NativeEncoder.execute opens a SERVER child span around pipeline execution."""
    events = _install_stub_otel(monkeypatch)
    monkeypatch.setattr(trace_context, "skip_request_trace", lambda _h: False)

    async def fake_pipeline(encoder, submitter, native, **kwargs):
        events.append(("pipeline", native["req_id"]))

    _install_fake_sglang(monkeypatch, fake_pipeline)
    owner = _make_owner()

    receipt = await owner.execute(_execute_command("traced-1", TRACE_HEADERS), b"artifact")
    assert receipt == {"released": True, "error": None}
    assert events == [
        ("extract", TRACE_HEADERS),
        (
            "enter",
            "sglang.encoder.execute",
            {"extracted": TRACE_HEADERS},
            "SERVER",
            {"sglang.req_id": "traced-1", "sglang.modality": "image"},
        ),
        ("pipeline", "traced-1"),
        ("exit", "sglang.encoder.execute"),
    ]


@pytest.mark.asyncio
async def test_native_encoder_execute_closes_span_and_preserves_error_on_failure(monkeypatch):
    """Pipeline exceptions close the trace span and still produce the error receipt."""
    events = _install_stub_otel(monkeypatch)
    monkeypatch.setattr(trace_context, "skip_request_trace", lambda _h: False)

    async def failing_pipeline(encoder, submitter, native, **kwargs):
        raise RuntimeError("encoder boom")

    _install_fake_sglang(monkeypatch, failing_pipeline)
    owner = _make_owner()

    receipt = await owner.execute(_execute_command("traced-err", TRACE_HEADERS), b"artifact")
    assert receipt["released"] is True
    assert "encoder boom" in receipt["error"]
    assert ("error", "sglang.encoder.execute", "RuntimeError") in events
    assert events[-1] == ("exit", "sglang.encoder.execute")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["absent", "skipped", "noop_provider", "unset_proxy", "extract_error"]
)
async def test_native_encoder_execute_skips_trace_safely_when_disabled_or_broken(monkeypatch, case):
    """Missing headers, unsampled drop policy, unconfigured OTel, or OTel errors never fail encode."""
    provider_kind = (
        "noop" if case == "noop_provider" else "unset_proxy" if case == "unset_proxy" else "active"
    )
    events = _install_stub_otel(
        monkeypatch,
        provider_kind=provider_kind,
        extract_raises=(case == "extract_error"),
    )
    monkeypatch.setattr(trace_context, "skip_request_trace", lambda _h: case == "skipped")

    ran = []

    async def fake_pipeline(encoder, submitter, native, **kwargs):
        ran.append(native["req_id"])

    _install_fake_sglang(monkeypatch, fake_pipeline)
    owner = _make_owner()

    headers = None if case == "absent" else TRACE_HEADERS
    receipt = await owner.execute(_execute_command(f"case-{case}", headers), b"artifact")
    assert receipt == {"released": True, "error": None}
    assert ran == [f"case-{case}"]
    assert events == []


@pytest.mark.asyncio
async def test_native_encoder_execute_records_real_otel_child_span(monkeypatch):
    """With the real OpenTelemetry SDK configured, execute emits a span linked to traceparent."""
    otel_trace = pytest.importorskip("opentelemetry.trace")
    sdk_trace = pytest.importorskip("opentelemetry.sdk.trace")
    sdk_export = pytest.importorskip("opentelemetry.sdk.trace.export")
    in_memory = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")

    exporter = in_memory.InMemorySpanExporter()
    provider = sdk_trace.TracerProvider()
    provider.add_span_processor(sdk_export.SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(otel_trace, "get_tracer", provider.get_tracer)

    async def fake_pipeline(encoder, submitter, native, **kwargs):
        assert otel_trace.get_current_span().get_span_context().trace_id == int(TRACE_ID_HEX, 16)

    _install_fake_sglang(monkeypatch, fake_pipeline)
    owner = _make_owner()

    receipt = await owner.execute(_execute_command("real-otel", TRACE_HEADERS), b"artifact")
    assert receipt == {"released": True, "error": None}

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "sglang.encoder.execute"
    assert span.kind == otel_trace.SpanKind.SERVER
    assert span.context.trace_id == int(TRACE_ID_HEX, 16)
    assert span.parent is not None
    assert span.parent.span_id == int(PARENT_SPAN_HEX, 16)
    assert span.attributes["sglang.req_id"] == "real-otel"
    assert span.attributes["sglang.modality"] == "image"
