//! The tracer is process-wide and initialized once, and the exporter's connection lives on the
//! initializing test's runtime; so this export assertion lives in a binary of its own.

use std::{sync::Arc, time::Duration};

use axum::{body::Body, extract::Request, http::StatusCode};
use common::mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType};
use serde_json::json;
use smg::{
    config::{RouterConfig, TraceConfig},
    observability::{logging, otel_trace},
    routers::RouterFactory,
    workflow::Job,
};
use smg_test_harness as common;
use tokio::sync::oneshot;
use tower::ServiceExt;
use tracing::info_span;

use crate::collector::start_collector;

#[path = "otel/collector.rs"]
mod collector;

#[expect(clippy::print_stdout, reason = "test diagnostic output")]
#[tokio::test]
async fn a_router_request_under_tracing_reaches_the_collector_as_two_spans() {
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let (collector, port) = start_collector(shutdown_rx)
        .await
        .expect("Failed to start collector");
    let collector_endpoint = format!("0.0.0.0:{port}");
    println!("OTLP Collector started on: {collector_endpoint}");

    let mut mock_worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });

    let worker_url = mock_worker.start().await.unwrap();
    println!("Mock worker started on: {worker_url}");

    let mut router_config = RouterConfig::builder()
        .regular_mode(vec![worker_url.clone()])
        .random_policy()
        .host("0.0.0.0")
        .port(0)
        .max_payload_size(256 * 1024 * 1024)
        .request_timeout_secs(60)
        .worker_startup_timeout_secs(1)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .enable_trace(&collector_endpoint)
        .build_unchecked();
    router_config.health_check.disable_health_check = true;

    assert!(
        !otel_trace::is_otel_enabled(),
        "nothing in this binary initializes the tracer before this test"
    );
    otel_trace::otel_tracing_init(true, Some(&collector_endpoint))
        .expect("the tracer initializes against this test's collector");
    println!("OpenTelemetry initialized successfully");

    let trace_config = TraceConfig {
        enable_trace: true,
        otlp_traces_endpoint: collector_endpoint.clone(),
    };
    let _log_guard = logging::init_logging(
        logging::LoggingConfig {
            // Warn with the default targets: spans must export with no log directive for them.
            level: tracing::Level::WARN,
            json_format: false,
            log_dir: None,
            colorize: false,
            log_file_name: "test-otel".to_string(),
            log_targets: None,
        },
        Some(trace_config),
    );
    println!("Logging initialized with OTEL layer");

    let _span = info_span!(target: "smg::otel-trace", "test_router_with_tracing");
    drop(_span);

    let app_context = common::create_test_context(router_config.clone()).await;

    let job_queue = app_context
        .worker_job_queue
        .get()
        .expect("JobQueue should be initialized");

    let job = Job::InitializeWorkersFromConfig {
        router_config: Box::new(router_config.clone()),
    };

    job_queue
        .submit(job)
        .await
        .expect("Failed to submit worker init job");

    common::wait_for_worker_registration(&app_context, &worker_url, Duration::from_secs(10)).await;
    println!("Workers initialized");

    let router = RouterFactory::create_router(&app_context)
        .await
        .expect("Failed to create router");

    println!("Router created");

    let app =
        common::test_app::create_test_app_with_context(Arc::from(router), app_context.clone());

    println!("App created with logging middleware");

    let request_body = json!({
        "model": "mock-model",
        "messages": [
            {"role": "user", "content": "Hello, test OpenTelemetry tracing!"}
        ],
        "temperature": 0.7,
        "max_tokens": 50
    });

    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(request_body.to_string()))
        .unwrap();

    println!("Sending request to router...");
    let response = app.oneshot(request).await.unwrap();

    assert_eq!(response.status(), StatusCode::OK, "Request should succeed");

    println!("Request completed successfully");
    drop(response);

    match otel_trace::flush_spans_async().await {
        Ok(()) => println!("Spans flushed successfully"),
        Err(e) => println!("Failed to flush spans: {e:?}"),
    }

    let span_count = collector.get_span_count();
    println!("Total spans received by collector: {span_count}");
    assert_eq!(
        span_count, 2,
        "the collector receives exactly the test's span and the request's http_request span; \
         fewer means spans are not exported to the OTLP collector, more means a new span joined \
         the request path and this count needs updating"
    );

    let _ = shutdown_tx.send(());
    mock_worker.stop().await;

    println!("Cleanup completed");
}
