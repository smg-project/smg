//! Each vLLM servicer owns its tracer and emits one span per completed choice.

use std::{
    collections::BTreeMap,
    env,
    sync::{Arc, OnceLock},
    time::{Duration, SystemTime},
};

use engine_zmq_adapter::VllmEngineTiming;
use opentelemetry::{
    propagation::{Extractor, TextMapPropagator},
    trace::{Span, SpanKind, Tracer, TracerProvider},
    Context, KeyValue,
};
use opentelemetry_otlp::{
    SpanExporter, WithExportConfig, OTEL_EXPORTER_OTLP_PROTOCOL_GRPC as GRPC,
    OTEL_EXPORTER_OTLP_PROTOCOL_HTTP_PROTOBUF as HTTP_PROTOBUF, OTEL_EXPORTER_OTLP_TRACES_PROTOCOL,
};
use opentelemetry_sdk::{
    error::OTelSdkError,
    propagation::TraceContextPropagator,
    trace::{SdkTracer, SdkTracerProvider},
};
use tokio::time::Instant;

struct Headers<'a>(&'a BTreeMap<String, String>);

impl Extractor for Headers<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    fn keys(&self) -> Vec<&str> {
        self.0.keys().map(String::as_str).collect()
    }
}

pub(super) struct Trace {
    provider: SdkTracerProvider,
    pub(super) tracer: SdkTracer,
}

impl Trace {
    pub(super) fn init(endpoint: &str, slot: &OnceLock<Self>) -> Result<(), String> {
        let protocol = env::var(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL);
        let protocol = match protocol.as_deref() {
            Ok(value) => value,
            Err(env::VarError::NotPresent) => GRPC,
            Err(e) => return Err(format!("{OTEL_EXPORTER_OTLP_TRACES_PROTOCOL}: {e}")),
        };
        let endpoint = match endpoint.split_once("://") {
            None => format!("http://{endpoint}"),
            Some(("http", _)) => endpoint.to_owned(),
            Some(("grpc", addr)) if protocol == GRPC => format!("http://{addr}"),
            Some((scheme, _)) => return Err(format!("unsupported {protocol} scheme {scheme:?}")),
        };
        let builder = SpanExporter::builder();
        let exporter = match protocol {
            GRPC => builder.with_tonic().with_endpoint(endpoint).build(),
            HTTP_PROTOBUF => builder.with_http().with_endpoint(endpoint).build(),
            other => return Err(format!("unsupported OTLP traces protocol {other:?}")),
        }
        .map_err(|e| format!("vLLM trace export: {e}"))?;
        let provider = SdkTracerProvider::builder()
            .with_batch_exporter(exporter)
            .build();
        let tracer = provider.tracer("vllm.llm_engine");
        slot.set(Self { provider, tracer })
            .map_err(|_| "vLLM tracer already initialized".into())
    }

    pub(super) fn request(
        &self,
        request_id: &Arc<str>,
        arrival: Instant,
        headers: Option<&BTreeMap<String, String>>,
    ) -> Arc<RequestTrace> {
        let parent = headers.map_or_else(Context::new, |headers| {
            TraceContextPropagator::new().extract_with_context(&Context::new(), &Headers(headers))
        });
        Arc::new(RequestTrace {
            tracer: self.tracer.clone(),
            request_id: Arc::clone(request_id),
            parent,
            arrival,
        })
    }

    pub(super) fn shutdown(&self, timeout: Duration) {
        match self.provider.shutdown_with_timeout(timeout) {
            Ok(()) | Err(OTelSdkError::AlreadyShutdown) => {}
            Err(error) => tracing::warn!(%error, "failed to shut down vLLM trace export"),
        }
    }
}

pub(super) struct RequestTrace {
    tracer: SdkTracer,
    request_id: Arc<str>,
    parent: Context,
    arrival: Instant,
}

impl RequestTrace {
    pub(super) fn finish(
        &self,
        timing: &VllmEngineTiming,
        first_output: Option<Instant>,
        prompt: u32,
        completion: u32,
    ) {
        self.finish_at(timing, first_output, prompt, completion, SystemTime::now());
    }

    fn finish_at(
        &self,
        timing: &VllmEngineTiming,
        first_output: Option<Instant>,
        prompt: u32,
        completion: u32,
        end: SystemTime,
    ) {
        let elapsed = self.arrival.elapsed();
        let start = end.checked_sub(elapsed).unwrap_or(end);
        let mut span = self
            .tracer
            .span_builder("llm_request")
            .with_kind(SpanKind::Server)
            .with_start_time(start)
            .with_attributes([
                KeyValue::new("gen_ai.request.id", Arc::clone(&self.request_id)),
                KeyValue::new("gen_ai.usage.prompt_tokens", i64::from(prompt)),
                KeyValue::new("gen_ai.usage.completion_tokens", i64::from(completion)),
                KeyValue::new("gen_ai.latency.e2e", elapsed.as_secs_f64()),
            ])
            .start_with_context(&self.tracer, &self.parent);
        let ttft = first_output.map(|at| at.saturating_duration_since(self.arrival).as_secs_f64());
        let [queue, prefill, decode, inference] = durations(timing);
        for (key, value) in [
            ("gen_ai.latency.time_to_first_token", ttft),
            ("gen_ai.latency.time_in_queue", queue),
            ("gen_ai.latency.time_in_model_prefill", prefill),
            ("gen_ai.latency.time_in_model_decode", decode),
            ("gen_ai.latency.time_in_model_inference", inference),
        ] {
            if let Some(seconds) = value {
                span.set_attribute(KeyValue::new(key, seconds));
            }
        }
        span.end_with_timestamp(end);
    }
}

/// Queue, prefill, decode and total inference time in seconds.
/// Non-finite or inverted timestamps yield `None`.
fn durations(timing: &VllmEngineTiming) -> [Option<f64>; 4] {
    let elapsed = |start: Option<f64>, end: Option<f64>| {
        let diff = end? - start?;
        (diff.is_finite() && diff >= 0.0).then_some(diff)
    };
    [
        elapsed(timing.queued, timing.scheduled),
        elapsed(timing.scheduled, timing.first_token),
        elapsed(timing.first_token, timing.last_token),
        elapsed(timing.scheduled, timing.last_token),
    ]
}

#[cfg(test)]
#[path = "../../tests/unit/vllm/trace/tests.rs"]
mod tests;
