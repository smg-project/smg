use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::{Body, Bytes},
    http::{header::CONTENT_TYPE, Method, Request, StatusCode},
    response::Response,
    Router,
};
use http_body_util::BodyExt;
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg::{
    config::{RouterConfig, RoutingMode},
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory},
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::{net::TcpListener, task::JoinHandle, time::Instant};
use tower::ServiceExt;

use crate::{
    create_test_context_with_mock_tokenizer, held_worker::HeldWorker,
    test_app::create_test_app_with_context,
};

pub const MODEL: &str = "sse-keepalive-test-model";

#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "test helper: failures should panic; the in-process worker is aborted after the test"
)]
pub async fn app(
    first_token_after: Duration,
    keepalive_secs: Option<u64>,
) -> (Router, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(
        HeldWorker {
            first_token_after,
            output_tokens: 3,
        }
        .serve(listener),
    );
    let worker = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let mut builder = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024);
    if let Some(secs) = keepalive_secs {
        builder = builder.sse_keepalive_secs(secs);
    }
    let mut config = builder.build_unchecked();
    config.health_check.disable_health_check = true;
    let context = create_test_context_with_mock_tokenizer(config, MODEL).await;
    context.worker_registry.register(worker).unwrap();
    let router = RouterFactory::create_router(&context)
        .await
        .expect("gRPC router");
    let app = create_test_app_with_context(Arc::from(router), context);
    (app, server)
}

#[derive(Debug)]
pub struct Arrival {
    pub at: Duration,
    pub bytes: Bytes,
}

impl Arrival {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.bytes).into_owned()
    }
}

/// The request, its dial and its hops to the engine run on the wall clock, because a paused clock's
/// auto-advance polls I/O once and moves on to the next timer, which on a loaded host would be the
/// dial's own timeout.
pub async fn stream_paused_from_the_headers(
    app: &Router,
    path: &str,
    body: serde_json::Value,
    budget: Duration,
) -> (Vec<Arrival>, Duration) {
    let sent = Instant::now();
    let response = send(app, path, body).await;
    tokio::time::pause();
    let slack = sent.elapsed();
    (read(path, response, budget).await.0, slack)
}

pub const RESUME_MARGIN: Duration = Duration::from_millis(100);

#[derive(Debug)]
pub struct PausedRead {
    pub arrivals: Vec<Arrival>,
    pub eof: bool,
    pub slack: Duration,
    pub resumed_at: Duration,
}

/// The clock resumes RESUME_MARGIN before the silence ends, because a paused clock's auto-advance
/// walks past frames crossing a real socket; a frame written at the silence's end would be read at
/// the next timer.
#[expect(
    clippy::disallowed_methods,
    reason = "test helper: the resume task is done or aborted before the helper returns"
)]
pub async fn stream_to_end_paused_through(
    app: &Router,
    path: &str,
    body: serde_json::Value,
    budget: Duration,
    silence: Duration,
) -> PausedRead {
    let sent = Instant::now();
    let response = send(app, path, body).await;
    tokio::time::pause();
    let slack = sent.elapsed();
    let resumed_at = silence.saturating_sub(slack + RESUME_MARGIN);
    let resume_at = Instant::now() + resumed_at;
    let resumed = Arc::new(AtomicBool::new(false));
    let resumer = tokio::spawn({
        let resumed = Arc::clone(&resumed);
        async move {
            tokio::time::sleep_until(resume_at).await;
            tokio::time::resume();
            resumed.store(true, Ordering::SeqCst);
        }
    });
    let (arrivals, eof) = read(path, response, budget).await;
    if !resumed.load(Ordering::SeqCst) {
        resumer.abort();
        tokio::time::resume();
    }
    PausedRead {
        arrivals,
        eof,
        slack,
        resumed_at,
    }
}

#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
async fn send(app: &Router, path: &str, body: serde_json::Value) -> Response {
    let request = Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    app.clone().oneshot(request).await.unwrap()
}

async fn read(path: &str, response: Response, budget: Duration) -> (Vec<Arrival>, bool) {
    let started = Instant::now();
    let (parts, body) = response.into_parts();
    if parts.status != StatusCode::OK {
        let text = axum::body::to_bytes(body, 1 << 16)
            .await
            .unwrap_or_default();
        assert_eq!(
            parts.status,
            StatusCode::OK,
            "{path}: {}",
            String::from_utf8_lossy(&text)
        );
        return (Vec::new(), false);
    }
    let content_type = parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        content_type.starts_with("text/event-stream"),
        "{path}: {content_type}"
    );
    let mut body = body;
    let mut arrivals = Vec::new();
    let mut failure = None;
    let mut eof = false;
    loop {
        let left = budget.saturating_sub(started.elapsed());
        if left.is_zero() {
            break;
        }
        match tokio::time::timeout(left, body.frame()).await {
            Ok(Some(Ok(frame))) => {
                if let Ok(bytes) = frame.into_data() {
                    arrivals.push(Arrival {
                        at: started.elapsed(),
                        bytes,
                    });
                }
            }
            Ok(Some(Err(error))) => {
                failure = Some(error.to_string());
                break;
            }
            Ok(None) => {
                eof = true;
                break;
            }
            Err(_) => break,
        }
    }
    assert!(failure.is_none(), "{path}: the body failed: {failure:?}");
    (arrivals, eof)
}
