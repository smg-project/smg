use std::{
    borrow::Cow,
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
    time::Duration,
};

use anyhow::Result;
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use opentelemetry::{global, trace::TracerProvider as _, KeyValue};
use opentelemetry_otlp::WithExportConfig;
use opentelemetry_sdk::{
    propagation::TraceContextPropagator,
    trace::{BatchConfigBuilder, BatchSpanProcessor, SdkTracer, SdkTracerProvider},
    Resource,
};
use tokio::task::spawn_blocking;
use tonic::metadata::{MetadataKey, MetadataMap, MetadataValue};
use tracing::{Metadata, Subscriber};
use tracing_opentelemetry::{self, OpenTelemetrySpanExt};
use tracing_subscriber::{
    filter::LevelFilter,
    layer::{Context, Filter},
    Layer,
};

use super::events::get_module_path as events_module_path;

/// Initialize `TRACER` and `PROVIDER` before publishing `true` with Release. Readers use
/// Acquire. At shutdown, publish `false` only after the provider shutdown attempt.
static ENABLED: AtomicBool = AtomicBool::new(false);
static TRACER: OnceLock<SdkTracer> = OnceLock::new();
static PROVIDER: OnceLock<SdkTracerProvider> = OnceLock::new();
static ALLOWED_TARGETS: OnceLock<[&'static str; 3]> = OnceLock::new();

#[inline]
fn get_allowed_targets() -> &'static [&'static str; 3] {
    ALLOWED_TARGETS.get_or_init(|| {
        [
            "smg::otel-trace",
            "smg::observability::otel_trace",
            events_module_path(),
        ]
    })
}

#[derive(Clone, Copy)]
pub(crate) struct CustomOtelFilter {
    level: LevelFilter,
}

impl CustomOtelFilter {
    #[inline]
    pub fn with_log_level(log_level: LevelFilter) -> Self {
        Self {
            level: log_level.max(LevelFilter::INFO),
        }
    }

    #[inline]
    fn is_allowed(target: &str) -> bool {
        get_allowed_targets()
            .iter()
            .any(|allowed| target.starts_with(allowed))
    }
}

impl<S> Filter<S> for CustomOtelFilter
where
    S: Subscriber,
{
    #[inline]
    fn enabled(&self, meta: &Metadata<'_>, _cx: &Context<'_, S>) -> bool {
        Self::is_allowed(meta.target()) && meta.level() <= &self.level
    }

    #[inline]
    fn callsite_enabled(&self, meta: &'static Metadata<'static>) -> tracing::subscriber::Interest {
        if Self::is_allowed(meta.target()) && meta.level() <= &self.level {
            tracing::subscriber::Interest::always()
        } else {
            tracing::subscriber::Interest::never()
        }
    }

    #[inline]
    fn max_level_hint(&self) -> Option<LevelFilter> {
        Some(self.level)
    }
}

pub fn otel_tracing_init(enable: bool, otlp_endpoint: Option<&str>) -> Result<()> {
    if !enable {
        ENABLED.store(false, Ordering::Release);
        return Ok(());
    }

    let endpoint = otlp_endpoint.unwrap_or("localhost:4317");
    let endpoint = if !endpoint.starts_with("http://") && !endpoint.starts_with("https://") {
        format!("http://{endpoint}")
    } else {
        endpoint.to_string()
    };

    global::set_text_map_propagator(TraceContextPropagator::new());

    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_tonic()
        .with_endpoint(&endpoint)
        .with_protocol(opentelemetry_otlp::Protocol::Grpc)
        .build()
        .map_err(|e| {
            #[expect(
                clippy::print_stderr,
                reason = "the logger may not be up during the OTEL setup"
            )]
            {
                eprintln!("[tracing] Failed to create OTLP exporter: {e}");
            }
            anyhow::anyhow!("Failed to create OTLP exporter: {e}")
        })?;

    let batch_config = BatchConfigBuilder::default()
        .with_scheduled_delay(Duration::from_millis(500))
        .with_max_export_batch_size(64)
        .build();

    let span_processor = BatchSpanProcessor::builder(exporter)
        .with_batch_config(batch_config)
        .build();

    let resource = Resource::builder()
        .with_attribute(KeyValue::new("service.name", "smg"))
        .build();

    let provider = SdkTracerProvider::builder()
        .with_span_processor(span_processor)
        .with_resource(resource)
        .build();

    PROVIDER
        .set(provider.clone())
        .map_err(|_| anyhow::anyhow!("Provider already initialized"))?;

    let tracer = provider.tracer("smg");

    TRACER
        .set(tracer)
        .map_err(|_| anyhow::anyhow!("Tracer already initialized"))?;

    global::set_tracer_provider(provider);

    ENABLED.store(true, Ordering::Release);

    #[expect(
        clippy::print_stderr,
        reason = "the logger may not be up during the OTEL setup"
    )]
    {
        eprintln!("[tracing] OpenTelemetry initialized successfully");
    }
    Ok(())
}

/// Get the OpenTelemetry tracing layer. Must be called after `otel_tracing_init`.
pub fn get_otel_layer<S>() -> Result<Box<dyn Layer<S> + Send + Sync + 'static>>
where
    S: Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a> + Send + Sync,
{
    get_otel_layer_at(LevelFilter::INFO)
}

/// Trace targets keep INFO spans at any log level and add finer events as `log_level` permits.
pub fn get_otel_layer_at<S>(
    log_level: LevelFilter,
) -> Result<Box<dyn Layer<S> + Send + Sync + 'static>>
where
    S: Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a> + Send + Sync,
{
    if !is_otel_enabled() {
        anyhow::bail!("OpenTelemetry is not enabled");
    }

    let tracer = TRACER
        .get()
        .ok_or_else(|| anyhow::anyhow!("Tracer not initialized. Call otel_tracing_init first."))?
        .clone();

    let layer = tracing_opentelemetry::layer()
        .with_tracer(tracer)
        .with_filter(CustomOtelFilter::with_log_level(log_level));

    Ok(Box::new(layer))
}

/// A `true` result guarantees both tracer and provider have been initialized.
#[inline]
pub fn is_otel_enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

pub async fn flush_spans_async() -> Result<()> {
    if !is_otel_enabled() {
        return Ok(());
    }

    let provider = PROVIDER
        .get()
        .ok_or_else(|| anyhow::anyhow!("Provider not initialized"))?
        .clone();

    spawn_blocking(move || provider.force_flush())
        .await
        .map_err(|e| anyhow::anyhow!("Failed to join flush task: {e}"))?
        .map_err(|e| anyhow::anyhow!("Failed to flush spans: {e}"))?;

    Ok(())
}

/// Use the SDK default. A responsive collector costs one round trip. If it never answers,
/// shutdown waits up to this limit once and loses the queued spans.
pub const OTEL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Call on every exit after initialization, including failed startup, while the exporter's
/// runtime is still running. Allow [`OTEL_SHUTDOWN_TIMEOUT`] to flush queued spans and shut down.
/// Does nothing when tracing is off or already shut down.
pub fn shutdown_otel() {
    if ENABLED.load(Ordering::Acquire) {
        // The stored provider shares its state with the global provider.
        if let Some(provider) = PROVIDER.get() {
            if let Err(e) = provider.shutdown_with_timeout(OTEL_SHUTDOWN_TIMEOUT) {
                #[expect(clippy::print_stderr, reason = "the logger may be gone at teardown")]
                {
                    eprintln!("[tracing] Failed to shut down OpenTelemetry: {e}");
                }
            }
        }
        ENABLED.store(false, Ordering::Release);
        #[expect(clippy::print_stderr, reason = "the logger may be gone at teardown")]
        {
            eprintln!("[tracing] OpenTelemetry shut down");
        }
    }
}

/// Pass the caller's W3C context to [`OpenTelemetrySpanExt::set_parent`] to link server spans.
/// With tracing off or `traceparent` absent, the empty context has no effect on `set_parent`.
#[inline]
pub fn extract_trace_context_http(headers: &HeaderMap) -> opentelemetry::Context {
    if !is_otel_enabled() {
        return opentelemetry::Context::new();
    }

    struct HeaderExtractor<'a>(&'a HeaderMap);

    impl opentelemetry::propagation::Extractor for HeaderExtractor<'_> {
        #[inline]
        fn get(&self, key: &str) -> Option<&str> {
            self.0.get(key).and_then(|v| v.to_str().ok())
        }

        #[inline]
        fn keys(&self) -> Vec<&str> {
            self.0.keys().map(|k| k.as_str()).collect()
        }
    }

    global::get_text_map_propagator(|propagator| propagator.extract(&HeaderExtractor(headers)))
}

/// Inject W3C trace context headers into an HTTP request.
#[inline]
pub fn inject_trace_context_http(headers: &mut HeaderMap) {
    if !is_otel_enabled() {
        return;
    }

    let context = tracing::Span::current().context();

    struct HeaderInjector<'a>(&'a mut HeaderMap);

    impl opentelemetry::propagation::Injector for HeaderInjector<'_> {
        #[inline]
        fn set(&mut self, key: &str, value: String) {
            if let Ok(header_name) = HeaderName::from_bytes(key.as_bytes()) {
                if let Ok(header_value) = HeaderValue::from_str(&value) {
                    self.0.insert(header_name, header_value);
                }
            }
        }
    }

    global::get_text_map_propagator(|propagator| {
        propagator.inject_context(&context, &mut HeaderInjector(headers));
    });
}

/// Borrow the caller's headers when present and tracing is off. With tracing on, use an
/// owned map to inject the current span's W3C context for the worker.
pub(crate) fn with_trace_context_http(headers: Option<&HeaderMap>) -> Cow<'_, HeaderMap> {
    match headers {
        Some(headers) if !is_otel_enabled() => Cow::Borrowed(headers),
        _ => {
            let mut traced = headers.cloned().unwrap_or_default();
            inject_trace_context_http(&mut traced);
            Cow::Owned(traced)
        }
    }
}

/// Inject W3C trace context into gRPC metadata.
#[inline]
pub fn inject_trace_context_grpc(metadata: &mut MetadataMap) {
    if !is_otel_enabled() {
        return;
    }

    let context = tracing::Span::current().context();

    struct MetadataInjector<'a>(&'a mut MetadataMap);

    impl opentelemetry::propagation::Injector for MetadataInjector<'_> {
        #[inline]
        fn set(&mut self, key: &str, value: String) {
            if let Ok(metadata_key) = MetadataKey::from_bytes(key.as_bytes()) {
                if let Ok(metadata_value) = MetadataValue::try_from(&value) {
                    self.0.insert(metadata_key, metadata_value);
                }
            }
        }
    }

    global::get_text_map_propagator(|propagator| {
        propagator.inject_context(&context, &mut MetadataInjector(metadata));
    });
}

#[derive(Clone, Default)]
pub struct OtelTraceInjector;

impl smg_grpc_client::TraceInjector for OtelTraceInjector {
    fn inject(
        &self,
        metadata: &mut MetadataMap,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        inject_trace_context_grpc(metadata);
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/otel_trace/tests.rs"]
mod tests;
