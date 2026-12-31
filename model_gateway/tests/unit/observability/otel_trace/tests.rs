use std::{
    borrow::Cow,
    sync::{Arc, Mutex},
};

use axum::http::{HeaderMap, HeaderValue};
use tracing::{Level, Subscriber};
use tracing_subscriber::{filter::LevelFilter, Layer};

use super::{build_trace_exporter, is_otel_enabled, with_trace_context_http, CustomOtelFilter};
use crate::observability::logging::test_support::test_subscriber;

#[tokio::test]
async fn the_trace_exporter_validates_collector_endpoints() {
    for (endpoint, expected) in [
        ("localhost:4317", true),
        ("http://localhost:4317", true),
        ("https://localhost:4317", true),
        ("http://", false),
        ("https://", false),
        ("https://invalid host:4317", false),
    ] {
        assert_eq!(
            build_trace_exporter(endpoint).is_ok(),
            expected,
            "unexpected exporter result for {endpoint}"
        );
    }
}

#[test]
fn the_callers_headers_are_lent_while_tracing_is_off() {
    // No test of this binary may turn tracing on: the flag is process-wide.
    assert!(!is_otel_enabled());
    let mut headers = HeaderMap::new();
    headers.insert("x-request-id", HeaderValue::from_static("r-1"));

    let lent = with_trace_context_http(Some(&headers));
    assert!(matches!(lent, Cow::Borrowed(_)));
    assert_eq!(*lent, headers);
    assert!(with_trace_context_http(None).is_empty());
}

#[test]
fn the_trace_filter_sits_at_info_or_finer_with_the_log_level() {
    for (log_level, expected) in [
        (LevelFilter::ERROR, LevelFilter::INFO),
        (LevelFilter::WARN, LevelFilter::INFO),
        (LevelFilter::INFO, LevelFilter::INFO),
        (LevelFilter::DEBUG, LevelFilter::DEBUG),
        (LevelFilter::TRACE, LevelFilter::TRACE),
    ] {
        assert_eq!(
            CustomOtelFilter::with_log_level(log_level).level,
            expected,
            "log level {log_level}"
        );
    }
}

struct Recorder(Arc<Mutex<Vec<Level>>>);

impl<S: Subscriber> Layer<S> for Recorder {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.0.lock().unwrap().push(*event.metadata().level());
    }
}

#[test]
fn the_filter_admits_the_trace_targets_at_its_own_level() {
    let seen = |log_level: LevelFilter| {
        let levels = Arc::new(Mutex::new(Vec::new()));
        let subscriber = test_subscriber(
            Recorder(Arc::clone(&levels)).with_filter(CustomOtelFilter::with_log_level(log_level)),
        );
        tracing::info!(target: "smg::otel-trace", "an info event of a trace target");
        tracing::debug!(target: "smg::otel-trace", "a debug event of a trace target");
        tracing::info!(target: "smg::elsewhere", "an info event of another target");
        drop(subscriber);
        let levels = levels.lock().unwrap().clone();
        levels
    };
    assert_eq!(seen(LevelFilter::WARN), vec![Level::INFO]);
    assert_eq!(seen(LevelFilter::DEBUG), vec![Level::INFO, Level::DEBUG]);
}
