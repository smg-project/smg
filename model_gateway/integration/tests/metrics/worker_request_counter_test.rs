//! `smg_worker_requests_total{worker, model}` moves once per dispatch.
//!
//! The per-worker gauges (`smg_worker_requests_active`, the engine's running
//! and waiting counts) miss short requests and cannot be summed over a
//! window, and `smg_worker_selection_total` has no worker label, so the share
//! of traffic per worker could not be read from a scrape. The counter exists
//! from a worker's registration and counts every send to it, on the HTTP and
//! on the gRPC path; this drives both through the real routers against
//! in-process upstreams and reads the counter from the metrics endpoint.
//!
//! The recorder is this binary's, installed once for all its tests (see
//! `recorder()` in the group's `mod.rs`).

#![expect(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "test failures should panic; the upstream tasks live for the test process"
)]

use std::{sync::Arc, time::Duration};

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
    routing::post,
    Json, Router,
};
use openai_protocol::{completion::CompletionRequest, model_card::ModelCard};
use serde_json::json;
use smg::{
    middleware::TenantRequestMeta,
    observability::metrics_server::start_metrics_server,
    routers::{
        factory::router_ids, gateway::Gateway, grpc::backend_client::BasicWorkerBuilder,
        http::router::Router as HttpRouter, RouterTrait,
    },
    server::connection_timeouts::ConnectionTimeouts,
    tenant::TenantKey,
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    metrics::series as worker_series,
};
use tokio::net::TcpListener;
use tower::ServiceExt;

use crate::{
    common::{
        grpc_harness::{
            build_grpc_router, grpc_router_config, health_checks_off, serve_canned_worker, Canned,
        },
        test_app::{create_test_app_context, create_test_app_with_context, scrape},
    },
    metrics::recorder,
};

const MODEL: &str = "counter-test-model";

/// The value of the worker's request counter in a scrape, if the series exists.
///
/// The series is the one carrying both of this test's labels: the binary's
/// other tests leave the series of their own workers in the shared recorder,
/// and an ephemeral port can come round again.
fn requests_total(body: &str, worker_url: &str, model: &str) -> Option<u64> {
    let worker = format!("worker=\"{worker_url}\"");
    let model = format!("model=\"{model}\"");
    body.lines()
        .find(|line| {
            line.starts_with("smg_worker_requests_total{")
                && line.contains(&worker)
                && line.contains(&model)
        })
        .map(|line| line.rsplit(' ').next().unwrap().parse().unwrap())
}

/// An HTTP upstream that answers every `/generate` with a completion.
async fn start_http_upstream() -> String {
    let app = Router::new().route(
        "/generate",
        post(|| async { Json(json!({"text": "ok", "meta_info": {"finish_reason": "stop"}})) }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

/// The production HTTP app with one regular worker at `upstream`.
async fn http_app(upstream: &str) -> Router {
    let ctx = create_test_app_context().await;
    ctx.worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(upstream)
                .model(ModelCard::new(MODEL))
                .health_config(health_checks_off())
                .build(),
        ))
        .unwrap();
    let router = Arc::new(HttpRouter::new(&ctx).await.unwrap());
    let gateway = Arc::new(Gateway::new(ctx.worker_registry.clone()));
    gateway.register_router(router_ids::HTTP_REGULAR, router);
    create_test_app_with_context(gateway, ctx)
}

fn generate_request() -> Request {
    Request::builder()
        .method("POST")
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({"text": "hello", "sampling_params": {"max_new_tokens": 2}}).to_string(),
        ))
        .unwrap()
}

/// An in-process mock gRPC engine that answers any prompt.
async fn start_grpc_upstream(model: &'static str) -> String {
    let port = serve_canned_worker(Canned {
        model,
        gen_delay: Duration::ZERO,
        output_tokens: 2,
    })
    .await;
    format!("grpc://127.0.0.1:{port}")
}

/// The production gRPC router with one regular worker at `upstream`.
async fn grpc_router(upstream: &str, model: &str) -> Box<dyn RouterTrait> {
    let config = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .build_unchecked();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(upstream)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(health_checks_off())
            .build(),
    );
    build_grpc_router(config, model, vec![worker]).await
}

fn completion() -> CompletionRequest {
    serde_json::from_value(json!({
        "model": MODEL,
        "prompt": "Hello Hello Hello",
        "max_tokens": 2,
        "stream": false,
    }))
    .unwrap()
}

#[tokio::test]
async fn every_dispatch_moves_the_worker_request_counter() {
    let handle = recorder();
    let (metrics_addr, _server) = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .expect("metrics server binds an ephemeral port");

    // HTTP: the counter exists at zero from the registration, and moves once
    // per request sent to the worker.
    let http_upstream = start_http_upstream().await;
    let app = http_app(&http_upstream).await;
    let body = scrape(metrics_addr).await;
    assert_eq!(
        requests_total(&body, &http_upstream, MODEL),
        Some(0),
        "counter missing or non-zero after registration:\n{body}"
    );
    for _ in 0..3 {
        let response = app.clone().oneshot(generate_request()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
    let body = scrape(metrics_addr).await;
    assert_eq!(
        requests_total(&body, &http_upstream, MODEL),
        Some(3),
        "three HTTP dispatches:\n{body}"
    );

    // gRPC: the same counter, on the request-execution stage.
    let grpc_upstream = start_grpc_upstream(MODEL).await;
    let router = grpc_router(&grpc_upstream, MODEL).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("counter-test-tenant"));
    for _ in 0..2 {
        let response = router
            .route_completion(None, &tenant, completion(), MODEL)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
    }
    let body = scrape(metrics_addr).await;
    assert_eq!(
        requests_total(&body, &grpc_upstream, MODEL),
        Some(2),
        "two gRPC dispatches:\n{body}"
    );
    assert_eq!(
        requests_total(&body, &http_upstream, MODEL),
        Some(3),
        "the HTTP worker's count is its own:\n{body}"
    );
}

#[tokio::test]
async fn refused_chat_budget_counts_the_request_and_error() {
    const REFUSED_MODEL: &str = "refused-chat-budget-model";
    let metrics = recorder();
    let upstream = start_grpc_upstream(REFUSED_MODEL).await;
    let router = grpc_router(&upstream, REFUSED_MODEL).await;
    let request = serde_json::from_value(json!({
        "model": REFUSED_MODEL, "messages": [{"role": "user", "content": "hi"}],
        "stream": true, "thinking_token_budget": 0
    }))
    .unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("test"));
    let response = router
        .route_chat(None, &tenant, Arc::new(request), REFUSED_MODEL)
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    assert_eq!(
        response.headers()["x-smg-error-code"],
        "unsupported_thinking_token_budget"
    );

    let model_label = format!(r#"model="{REFUSED_MODEL}""#);
    let mut scrape = metrics.render();
    worker_series::render_into(&mut scrape);
    for (family, label) in [
        ("smg_router_requests_total{", r#"streaming="true""#),
        (
            "smg_router_request_errors_total{",
            r#"error_type="validation_error""#,
        ),
    ] {
        assert!(
            scrape.lines().any(|line| {
                line.starts_with(family)
                    && line.contains(&model_label)
                    && line.contains(r#"endpoint="chat""#)
                    && line.contains(label)
                    && line.ends_with(" 1")
            }),
            "expected one sample for {family} with {label} on {REFUSED_MODEL}"
        );
    }
    assert_eq!(requests_total(&scrape, &upstream, REFUSED_MODEL), Some(0));
}
