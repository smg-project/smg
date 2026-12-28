#![expect(
    clippy::unwrap_used,
    reason = "a failed request or missing test event must fail the case"
)]

use std::{
    convert::Infallible,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::post,
    Router,
};
use futures_util::StreamExt;
use http_body_util::BodyExt;
use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use serde_json::{json, Value};
use smg::{
    app_context::AppContext,
    config::RouterConfig,
    routers::{grpc::backend_client::BasicWorkerBuilder, http::router::Router as HttpRouter},
};
use smg_worker::{
    identity::basic::Worker,
    jobs::queue::testing::QueueTest,
    registry::{event::WorkerEvent, WorkerId},
};
use tokio::{
    net::TcpListener,
    sync::{broadcast, mpsc, oneshot},
    task::JoinHandle,
    time::{self, timeout},
};
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;
use uuid::Uuid;

use super::worker_management_test::{json_of, send};
use crate::common::{create_test_context, test_app::create_test_app_with_context};

const LIMIT: Duration = Duration::from_secs(10);
const SETTLE: u64 = 30;

async fn gateway() -> (Arc<AppContext>, Router) {
    let context = create_test_context(RouterConfig {
        disable_load_monitoring: true,
        sse_keepalive_secs: 0,
        ..Default::default()
    })
    .await;
    let router = Arc::new(HttpRouter::new(&context).await.unwrap());
    let app = create_test_app_with_context(router, context.clone());
    (context, app)
}

fn worker(url: &str, model: &str, drain_settle_secs: u64) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                drain_settle_secs,
                ..Default::default()
            })
            .http_client(Arc::new(
                smg::server::http_client_builder()
                    .no_proxy()
                    .build()
                    .unwrap(),
            ))
            .build(),
    )
}

async fn wait_for_worker(
    events: &mut broadcast::Receiver<WorkerEvent>,
    id: &WorkerId,
    status: Option<WorkerStatus>,
) {
    timeout(LIMIT, async {
        loop {
            match events.recv().await.unwrap() {
                WorkerEvent::StatusChanged {
                    worker_id,
                    new_status,
                    ..
                } if worker_id == *id && status == Some(new_status) => break,
                WorkerEvent::Removed { worker_id, .. } if worker_id == *id && status.is_none() => {
                    break
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap();
}

fn accepted(id: &WorkerId) -> Value {
    json!({"status":"accepted", "worker_id":id, "message":"Worker removal queued for background processing"})
}

async fn report(app: &Router, id: &WorkerId, revision: u64) -> Value {
    let uri = format!("/workers/{}?report_drain=true", id.as_str());
    let (status, mut body) = send(app, "DELETE", &uri, None).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let receipt = body.as_object_mut().unwrap().remove("drain").unwrap();
    assert_eq!(body, accepted(id));
    let instance = Uuid::parse_str(receipt["gateway_instance_id"].as_str().unwrap()).unwrap();
    let key = Uuid::parse_str(receipt["receipt_id"].as_str().unwrap()).unwrap();
    assert_eq!(
        receipt,
        json!({
            "worker_id": id, "registration_revision": revision,
            "gateway_instance_id": instance, "receipt_id": key,
            "status_url": format!("/worker-drains/{instance}/{key}")
        })
    );
    receipt
}

async fn expect_state(app: &Router, receipt: &Value, state: &str) {
    let answer = json_of(app, receipt["status_url"].as_str().unwrap()).await;
    let mut expected = receipt.clone();
    expected["state"] = json!(state);
    if state == "not_proven" {
        expected["reason"] = json!("registration_changed");
    }
    assert_eq!(answer, expected);
}

async fn expect_missing(app: &Router, receipt: &Value) {
    let result = send(app, "GET", receipt["status_url"].as_str().unwrap(), None).await;
    assert_eq!(
        result,
        (
            StatusCode::NOT_FOUND,
            json!({"code":"WORKER_DRAIN_NOT_FOUND", "error":"Worker drain receipt not found"})
        )
    );
}

#[tokio::test]
async fn issue_9777_invalid_drain_queries_never_fall_back_to_plain_removal() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let url = "http://valid:8000";
    let id = registry.register(worker(url, "m", 0)).unwrap();
    for query in [
        "report_drain=bogus",
        "report_drain=",
        "report_drain=true&report_drain=false",
        "report_drian=true",
    ] {
        let uri = format!("/workers/{}?{query}", id.as_str());
        let (status, error) = send(&app, "DELETE", &uri, None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {error}");
        assert_eq!(error["code"], "BAD_REQUEST");
        assert!(error["error"].is_string());
        assert!(context
            .worker_job_queue
            .get()
            .unwrap()
            .get_status(url)
            .is_none());
        assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Ready);
    }
    let pending = "http://pending:8000";
    let reserved = registry.reserve_id_for_url(pending);
    for (raw, expected, code) in [
        ("bad", StatusCode::BAD_REQUEST, "BAD_REQUEST"),
        (
            "00000000-0000-0000-0000-000000000000",
            StatusCode::NOT_FOUND,
            "WORKER_NOT_FOUND",
        ),
        (
            reserved.as_str(),
            StatusCode::CONFLICT,
            "WORKER_DRAIN_UNSUPPORTED",
        ),
    ] {
        let uri = format!("/workers/{raw}?report_drain=true");
        let (status, error) = send(&app, "DELETE", &uri, None).await;
        assert_eq!(status, expected);
        assert_eq!(error["code"], code);
        if expected == StatusCode::CONFLICT {
            assert_eq!(error["error"], "Drain reporting requires one locally managed regular HTTP worker without Realtime support");
        }
    }
    assert_eq!(
        registry.get_id_by_url_or_reservation(pending),
        Some(reserved)
    );
}

#[tokio::test]
async fn issue_9777_only_opted_in_deletes_mint_a_gateway_local_receipt() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let mut events = registry.subscribe_events();
    for (name, query) in [("plain", ""), ("disabled", "?report_drain=false")] {
        let id = registry
            .register(worker(&format!("http://{name}:8000"), "m", 0))
            .unwrap();
        let uri = format!("/workers/{}{query}", id.as_str());
        assert_eq!(
            send(&app, "DELETE", &uri, None).await,
            (StatusCode::ACCEPTED, accepted(&id))
        );
        wait_for_worker(&mut events, &id, None).await;
    }
    let id = registry
        .register(worker("http://idle:8000", "m", 0))
        .unwrap();
    let revision = registry
        .observe_http_drain(&id)
        .unwrap()
        .target
        .registration_revision;
    let receipt = report(&app, &id, revision).await;
    wait_for_worker(&mut events, &id, None).await;
    expect_state(&app, &receipt, "drained").await;
    let (_, other) = gateway().await;
    expect_missing(&other, &receipt).await;
}

#[tokio::test]
async fn issue_9777_full_store_rejects_removal_until_receipts_expire() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let queue = context.worker_job_queue.get().unwrap();
    let url = "http://held:8000";
    let next = "http://next:8000";
    let id = registry.register(worker(url, "m", 0)).unwrap();
    let other = registry.register(worker(next, "m", 0)).unwrap();
    let revision = registry
        .observe_http_drain(&id)
        .unwrap()
        .target
        .registration_revision;
    let mut events = registry.subscribe_events();
    QueueTest::hold_url_for_tests(queue, url, "UpdateWorker");
    time::pause();
    let receipt = report(&app, &id, revision).await;
    // These submissions share one deferred job but each consumes a receipt slot.
    for _ in 1..4096 {
        context
            .worker_service
            .delete_worker_with_drain(id.as_str())
            .await
            .unwrap();
    }
    let uri = format!("/workers/{}?report_drain=true", other.as_str());
    let result = send(&app, "DELETE", &uri, None).await;
    assert_eq!(
        result,
        (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"code":"WORKER_DRAIN_RECEIPTS_FULL", "error":"The gateway cannot retain another worker drain receipt"})
        )
    );
    assert!(queue.get_status(next).is_none() && !QueueTest::kept_for(queue, next));
    let tick = Duration::from_nanos(1);
    time::advance(Duration::from_secs(48 * 60 * 60) - tick).await;
    expect_state(&app, &receipt, "pending").await;
    time::advance(tick).await;
    expect_missing(&app, &receipt).await;
    time::resume();
    assert_eq!(
        send(&app, "DELETE", &uri, None).await.0,
        StatusCode::ACCEPTED
    );
    wait_for_worker(&mut events, &other, None).await;
}

// Keep loopback I/O on the real clock. Only jump over the workflow's settle timer.
async fn pass_settle_window() {
    time::pause();
    time::advance(Duration::from_secs(SETTLE + 1)).await;
    time::resume();
}

#[tokio::test]
async fn issue_9777_queued_removal_tracks_the_original_registration_on_either_side_of_the_fence() {
    let url = "http://replaced:8000";
    for before_fence in [true, false] {
        let (context, app) = gateway().await;
        let registry = &context.worker_registry;
        let id = registry.register(worker(url, "old", SETTLE)).unwrap();
        let observed = registry.observe_http_drain(&id).unwrap();
        let owner = observed.gate.clone().try_reserve().unwrap().first_polled();
        let queue = context.worker_job_queue.get().unwrap();
        let dispatcher = QueueTest::state(queue).concurrency_limit;
        let hold = dispatcher
            .acquire_many(dispatcher.available_permits() as u32)
            .await
            .unwrap();
        let mut events = registry.subscribe_events();
        let receipt = report(&app, &id, observed.target.registration_revision).await;
        assert!(queue.get_status(url).is_some());
        expect_state(&app, &receipt, "pending").await;
        let successor = worker(url, "new", 0);
        if before_fence {
            assert!(registry.replace(&id, successor.clone()));
            drop(hold);
        } else {
            drop(hold);
            wait_for_worker(&mut events, &id, Some(WorkerStatus::Draining)).await;
            expect_state(&app, &receipt, "stopped").await;
            assert!(registry.replace(&id, successor.clone()));
            pass_settle_window().await;
        }
        // A queued job must actually finish before successor survival proves anything.
        timeout(LIMIT, async {
            while let Some(job) = queue.get_status(url) {
                assert_ne!(job.status, "failed", "{:?}", job.message);
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &successor));
        assert_ne!(
            registry
                .observe_http_drain(&id)
                .unwrap()
                .target
                .registration_revision,
            observed.target.registration_revision
        );
        expect_state(
            &app,
            &receipt,
            if before_fence {
                "not_proven"
            } else {
                "stopped"
            },
        )
        .await;
        drop(owner);
        expect_state(
            &app,
            &receipt,
            if before_fence {
                "not_proven"
            } else {
                "drained"
            },
        )
        .await;
    }
}

const CHAT: &str = "/v1/chat/completions";
const FIRST: &str = r#"{"choices":[{"index":0,"delta":{"content":"first"}}]}"#;
const NEXT: &str = r#"{"choices":[{"index":0,"delta":{"content":"next"}}]}"#;

struct ControlledUpstream {
    url: String,
    arrivals: Arc<AtomicUsize>,
    entered: oneshot::Receiver<()>,
    headers: oneshot::Sender<()>,
    events: mpsc::Sender<&'static str>,
    server: JoinHandle<()>,
}

#[expect(
    clippy::disallowed_methods,
    reason = "the test owns the loopback server"
)]
async fn controlled_upstream() -> ControlledUpstream {
    let (arrived, entered) = oneshot::channel();
    let (headers, ready) = oneshot::channel();
    let (events, stream) = mpsc::channel::<&'static str>(1);
    let controls = Arc::new(Mutex::new(Some((arrived, ready, stream))));
    let arrivals = Arc::new(AtomicUsize::new(0));
    let seen = arrivals.clone();
    let handler = move |_: axum::body::Bytes| {
        seen.fetch_add(1, Ordering::SeqCst);
        let first = controls.lock().unwrap().take();
        async move {
            let Some((arrived, ready, stream)) = first else {
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            };
            arrived.send(()).unwrap();
            ready.await.unwrap();
            Sse::new(
                ReceiverStream::new(stream)
                    .map(|data| Ok::<_, Infallible>(Event::default().data(data))),
            )
            .into_response()
        }
    };
    let app = Router::new().route(CHAT, post(handler));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    ControlledUpstream {
        url,
        arrivals,
        entered,
        headers,
        events,
        server,
    }
}

async fn chat(app: Router, model: &str) -> Response {
    let mut chat = super::streaming_chat_request();
    chat.model = model.to_owned();
    let request = Request::post(CHAT)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(serde_json::to_vec(&chat).unwrap()))
        .unwrap();
    timeout(LIMIT, app.oneshot(request)).await.unwrap().unwrap()
}

async fn relay_event(events: &mpsc::Sender<&'static str>, body: &mut Body, data: &'static str) {
    timeout(LIMIT, async {
        events.send(data).await.unwrap();
        let mut bytes = Vec::new();
        while !bytes.ends_with(b"\n\n") {
            bytes.extend_from_slice(&body.frame().await.unwrap().unwrap().into_data().unwrap());
        }
        let event = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(event.strip_prefix("data:").unwrap().trim(), data);
    })
    .await
    .unwrap();
}

async fn finish(events: mpsc::Sender<&'static str>, body: Body) {
    events.send("[DONE]").await.unwrap();
    drop(events);
    let tail = timeout(LIMIT, body.collect())
        .await
        .unwrap()
        .unwrap()
        .to_bytes();
    assert!(std::str::from_utf8(&tail).unwrap().contains("[DONE]"));
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "join both requests after releasing their response headers"
)]
async fn issue_9777_worker_drain_tracks_held_headers_and_sse_after_row_removal() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let a = controlled_upstream().await;
    let b = controlled_upstream().await;
    let id = registry
        .register(worker(&a.url, "worker-a", SETTLE))
        .unwrap();
    registry.register(worker(&b.url, "worker-b", 0)).unwrap();
    let observed = registry.observe_http_drain(&id).unwrap();

    let open_b = tokio::spawn(chat(app.clone(), "worker-b"));
    timeout(LIMIT, b.entered).await.unwrap().unwrap();
    b.headers.send(()).unwrap();
    let response_b = open_b.await.unwrap();
    assert_eq!(response_b.status(), StatusCode::OK);
    let mut body_b = response_b.into_body();
    relay_event(&b.events, &mut body_b, FIRST).await;

    let open_a = tokio::spawn(chat(app.clone(), "worker-a"));
    timeout(LIMIT, a.entered).await.unwrap().unwrap();
    let mut events = registry.subscribe_events();
    let receipt = report(&app, &id, observed.target.registration_revision).await;
    wait_for_worker(&mut events, &id, Some(WorkerStatus::Draining)).await;
    assert!(!open_a.is_finished());
    assert!(registry.get(&id).is_some());
    expect_state(&app, &receipt, "stopped").await;
    assert!(observed.gate.try_reserve().is_none());
    let refused = chat(app.clone(), "worker-a").await;
    assert!(!refused.status().is_success());
    assert_eq!(a.arrivals.load(Ordering::SeqCst), 1);

    a.headers.send(()).unwrap();
    let response_a = open_a.await.unwrap();
    assert_eq!(response_a.status(), StatusCode::OK);
    let mut body_a = response_a.into_body();
    relay_event(&a.events, &mut body_a, FIRST).await;
    expect_state(&app, &receipt, "stopped").await;
    assert!(registry.get(&id).is_some());

    pass_settle_window().await;
    wait_for_worker(&mut events, &id, None).await;
    let uri = format!("/workers/{}", id.as_str());
    assert_eq!(send(&app, "GET", &uri, None).await.0, StatusCode::NOT_FOUND);
    expect_state(&app, &receipt, "stopped").await;
    finish(a.events, body_a).await;
    expect_state(&app, &receipt, "drained").await;
    relay_event(&b.events, &mut body_b, NEXT).await;
    assert_eq!(a.arrivals.load(Ordering::SeqCst), 1);
    finish(b.events, body_b).await;
    a.server.abort();
    b.server.abort();
}
