use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use axum::{
    body::{Body, Bytes},
    http::{Request, StatusCode},
    routing::get,
    Router,
};
use http_body_util::BodyExt;
use tower::ServiceExt;
use tracing::Level;
use tracing_subscriber::Layer;

use super::*;
use crate::{
    middleware::{scheduler::SchedulerError, HttpMetricsLayer},
    observability::{
        inflight_tracker::InFlightRequestTracker,
        logging::test_support::{test_subscriber, ResponseLines},
    },
    routers::{
        common::{
            attempt_ledger::mark_upstream_answer,
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
            placement::{preempted, PREEMPTED_CODE},
        },
        error::{service_unavailable, too_many_requests, HOLD_FULL_CODE, POLICY_RATE_LIMIT_CODE},
    },
};

/// Counts how often any span is entered on this thread's subscriber.
struct EnterCounter(Arc<AtomicUsize>);

impl<S: tracing::Subscriber> Layer<S> for EnterCounter {
    fn on_enter(&self, _id: &tracing::span::Id, _ctx: tracing_subscriber::layer::Context<'_, S>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[tokio::test]
async fn a_streamed_body_does_not_enter_the_request_span_per_frame() {
    let enters = Arc::new(AtomicUsize::new(0));
    let _subscriber = test_subscriber(EnterCounter(enters.clone()));
    let frames = 64usize;
    let app = Router::new()
        .route(
            "/stream",
            get(move || async move {
                Body::from_stream(futures::stream::iter(
                    (0..frames)
                        .map(|_| Ok::<_, std::io::Error>(Bytes::from_static(b"data: x\n\n"))),
                ))
            }),
        )
        .layer(create_logging_layer(AccessLogFields::NONE))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    let response = app
        .oneshot(
            Request::builder()
                .uri("/stream")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let before_body = enters.load(Ordering::Relaxed);
    assert!(before_body >= 1, "the request itself runs under the span");
    let body = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    assert_eq!(body.len(), frames * b"data: x\n\n".len());
    let during_body = enters.load(Ordering::Relaxed) - before_body;
    assert!(
        during_body < frames,
        "the request span was entered {during_body} times while {frames} frames streamed"
    );
}

/// Counts the events of one level on this thread's subscriber.
struct LevelCounter(Level, Arc<AtomicUsize>);

impl<S: tracing::Subscriber> Layer<S> for LevelCounter {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if *event.metadata().level() == self.0 {
            self.1.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A 503 the refusing stage reported itself is not logged again at ERROR
/// by the access log; an unmarked 503 still is.
#[tokio::test]
async fn a_reported_refusal_is_not_logged_again_at_error() {
    let errors = Arc::new(AtomicUsize::new(0));
    let _subscriber = test_subscriber(LevelCounter(Level::ERROR, errors.clone()));
    let refused = || async {
        let mut response = Response::new(Body::empty());
        *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
        response.extensions_mut().insert(ReportedRefusal);
        response
    };
    let failed = || async {
        let mut response = Response::new(Body::empty());
        *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
        response
    };
    let app = Router::new()
        .route("/refused", get(refused))
        .route("/failed", get(failed))
        .layer(create_logging_layer(AccessLogFields::NONE))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    for (path, expected_errors) in [("/refused", 0), ("/failed", 1)] {
        errors.store(0, Ordering::Relaxed);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            errors.load(Ordering::Relaxed),
            expected_errors,
            "ERROR lines written for {path}"
        );
    }
}

/// A policy refusal or preemption with a 5xx is one WARN line naming its code
/// and leaves the span's status unset; any other 5xx, a worker's own included,
/// is still the server's failure.
#[tokio::test]
async fn a_policy_refusal_with_a_server_error_status_is_logged_as_a_refusal() {
    let reported = || async {
        let mut response = Response::new(Body::empty());
        *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
        response.extensions_mut().insert(ReportedRefusal);
        response
    };
    // A worker's 503 under a policy code, kept as the Decisions adapter keeps it.
    let worker_hold_full = || async {
        let mut response = service_unavailable(HOLD_FULL_CODE, "full");
        mark_upstream_answer(&mut response);
        response
    };
    let reported_shed = || async {
        let mut response =
            service_unavailable(WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, "overloaded");
        response.extensions_mut().insert(ReportedRefusal);
        response
    };
    let unreported_shed =
        || async { service_unavailable(WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, "overloaded") };
    let worker_shed = || async {
        let mut response =
            service_unavailable(WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, "overloaded");
        mark_upstream_answer(&mut response);
        response
    };
    let app = Router::new()
        .route(
            "/hold_full",
            get(|| async { service_unavailable(HOLD_FULL_CODE, "full") }),
        )
        .route("/preempted", get(|| async { preempted(None) }))
        .route(
            "/scheduler_preempted",
            get(|| async { SchedulerError::Preempted }),
        )
        .route("/worker_hold_full", get(worker_hold_full))
        .route("/reported_shed", get(reported_shed))
        .route("/unreported_shed", get(unreported_shed))
        .route("/worker_shed", get(worker_shed))
        .route(
            "/relayed_preempted",
            get(|| async {
                let header = [(HEADER_X_SMG_PREEMPTED, "true")];
                (StatusCode::SERVICE_UNAVAILABLE, header)
            }),
        )
        .route(
            "/no_workers",
            get(|| async { service_unavailable("no_available_workers", "none") }),
        )
        .route(
            "/rate_limited",
            get(|| async { too_many_requests(POLICY_RATE_LIMIT_CODE, "limited") }),
        )
        .route("/reported", get(reported))
        .layer(create_logging_layer(AccessLogFields::NONE))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    let refused = (Level::WARN, "request refused by policy");
    let failed = (Level::ERROR, "request failed with server error");
    let client_error = (Level::WARN, "request failed with client error");
    let reported = (
        Level::DEBUG,
        "request refused; reported by the refusing router",
    );
    for (path, (level, message), span_failed, code) in [
        ("/hold_full", refused, false, Some(HOLD_FULL_CODE)),
        ("/preempted", refused, false, Some(PREEMPTED_CODE)),
        (
            "/scheduler_preempted",
            refused,
            false,
            Some("scheduler_preempted"),
        ),
        ("/worker_hold_full", failed, true, None),
        ("/relayed_preempted", failed, true, None),
        ("/no_workers", failed, true, None),
        ("/rate_limited", client_error, false, None),
        ("/reported", reported, true, None),
        ("/reported_shed", reported, false, None),
        (
            "/unreported_shed",
            refused,
            false,
            Some(WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE),
        ),
        ("/worker_shed", failed, true, None),
    ] {
        let lines = ResponseLines::default();
        let fields = Fields::default();
        let _subscriber = test_subscriber(lines.clone().and_then(fields.clone()));
        app.clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(
            lines.lines(),
            [(level, message.to_owned())],
            "access log lines for {path}"
        );
        let recorded = fields.0.lock().expect("fields").clone();
        assert_eq!(
            recorded
                .iter()
                .any(|field| field.starts_with("otel.status_code=")),
            span_failed,
            "span status for {path}: {recorded:?}"
        );
        if let Some(code) = code {
            assert!(
                recorded.contains(&format!("error_code={code:?}")),
                "the refusal's code is missing for {path}: {recorded:?}"
            );
        }
    }
}

/// Every field a span is opened with, recorded later, or carried by an
/// event on this thread's subscriber, as `name=value`.
#[derive(Clone, Default)]
struct Fields(Arc<Mutex<Vec<String>>>);

impl Fields {
    fn visit(&self, record: &dyn Fn(&mut dyn tracing::field::Visit)) {
        struct Collect<'a>(&'a mut Vec<String>);
        impl tracing::field::Visit for Collect<'_> {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.push(format!("{}={value:?}", field.name()));
            }
        }
        record(&mut Collect(&mut self.0.lock().expect("fields")));
    }
}

impl<S: tracing::Subscriber> Layer<S> for Fields {
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        _id: &tracing::span::Id,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.visit(&|visitor| attrs.record(visitor));
    }

    fn on_record(
        &self,
        _id: &tracing::span::Id,
        values: &tracing::span::Record<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.visit(&|visitor| values.record(visitor));
    }

    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.visit(&|visitor| event.record(visitor));
    }
}

/// The access log keeps the request's path and never its query string: a
/// credential a client mistakenly puts in the URL stays out of the logs,
/// even though the request itself is refused.
#[tokio::test]
async fn the_access_log_carries_the_path_without_the_query_string() {
    let fields = Fields::default();
    let _subscriber = test_subscriber(fields.clone());
    let app = Router::new()
        .route("/v1/models", get(|| async { "ok" }))
        .layer(create_logging_layer(AccessLogFields::NONE))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    let key = "sk-test-7f3a9c0e11";
    let response = app
        .oneshot(
            Request::builder()
                .uri(format!("/v1/models?api_key={key}"))
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let recorded = fields.0.lock().expect("fields").clone();
    assert!(
        !recorded.iter().any(|field| field.contains(key)),
        "the credential reached the log fields: {recorded:?}"
    );
    assert!(
        recorded.iter().any(|field| field == "path=/v1/models"),
        "the request path is missing from the log fields: {recorded:?}"
    );
}
