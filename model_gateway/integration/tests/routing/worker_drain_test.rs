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

async fn strict_delete(app: &Router, id: &WorkerId, revision: u64) -> Value {
    let uri = format!("/workers/{}?drain_mode=strict", id.as_str());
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
async fn invalid_drain_queries_never_fall_back_to_plain_removal() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let url = "http://valid:8000";
    let id = registry.register(worker(url, "m", 0)).unwrap();
    for query in [
        "report_drain=true",
        "report_drain=false",
        "drain_mode",
        "drain_mode=",
        "drain_mode=true",
        "drain_mode=false",
        "drain_mode=ordinary",
        "drain_mode=STRICT",
        "drain_mode=strict&drain_mode=strict",
        "drain_mode=strict&drain_mode=bogus",
        "drain_mode=strict&report_drain=false",
        "drain_mode=strict&unknown=1",
        "drain_mdoe=strict",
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
        let uri = format!("/workers/{raw}?drain_mode=strict");
        let (status, error) = send(&app, "DELETE", &uri, None).await;
        assert_eq!(status, expected);
        assert_eq!(error["code"], code);
        if expected == StatusCode::CONFLICT {
            assert_eq!(error["error"], "Strict removal requires one locally managed regular HTTP worker without Realtime support");
        }
    }
    assert_eq!(
        registry.get_id_by_url_or_reservation(pending),
        Some(reserved)
    );
}

#[tokio::test]
async fn only_opted_in_deletes_mint_a_gateway_local_receipt() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let mut events = registry.subscribe_events();
    let plain = registry
        .register(worker("http://plain:8000", "m", 0))
        .unwrap();
    let uri = format!("/workers/{}", plain.as_str());
    assert_eq!(
        send(&app, "DELETE", &uri, None).await,
        (StatusCode::ACCEPTED, accepted(&plain))
    );
    wait_for_worker(&mut events, &plain, None).await;
    let id = registry
        .register(worker("http://idle:8000", "m", 0))
        .unwrap();
    let revision = registry
        .observe_http_drain(&id)
        .unwrap()
        .target()
        .registration_revision();
    let receipt = strict_delete(&app, &id, revision).await;
    wait_for_worker(&mut events, &id, None).await;
    expect_state(&app, &receipt, "drained").await;
    let (_, other) = gateway().await;
    expect_missing(&other, &receipt).await;
}

#[tokio::test]
async fn repeated_reports_reuse_the_receipt_without_extending_its_expiry() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let url = "http://held:8000";
    let id = registry.register(worker(url, "m", 0)).unwrap();
    let observed = registry.observe_http_drain(&id).unwrap();
    let revision = observed.target().registration_revision();
    QueueTest::hold_url_for_tests(context.worker_job_queue.get().unwrap(), url, "UpdateWorker");

    time::pause();
    let receipt = strict_delete(&app, &id, revision).await;
    let day = Duration::from_secs(24 * 60 * 60);
    time::advance(day).await;
    assert_eq!(strict_delete(&app, &id, revision).await, receipt);
    let tick = Duration::from_nanos(1);
    time::advance(day - tick).await;
    expect_state(&app, &receipt, "pending").await;
    time::advance(tick).await;
    expect_missing(&app, &receipt).await;
    let renewed = strict_delete(&app, &id, revision).await;
    assert_ne!(renewed["receipt_id"], receipt["receipt_id"]);
    expect_state(&app, &renewed, "pending").await;
}

#[tokio::test]
async fn full_store_evicts_oldest_terminal_receipts_before_live_drains() {
    const CAPACITY: usize = 4096;
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let queue = context.worker_job_queue.get().unwrap();

    // The oldest receipt stays pending until first poll, then stopped until release.
    let active = registry
        .register(worker("http://active:8000", "m", 0))
        .unwrap();
    let observed = registry.observe_http_drain(&active).unwrap();
    let handoff = observed.gate().clone().try_reserve().unwrap();
    let mut events = registry.subscribe_events();
    let live = strict_delete(&app, &active, observed.target().registration_revision()).await;
    wait_for_worker(&mut events, &active, None).await;
    drop(events);

    // Alternate two handles at one URL. Each publication has a distinct revision
    // and supersedes the previous gate before its deferred job can fence it.
    let url = "http://held:8000";
    let handles = [worker(url, "m", 0), worker(url, "m", 0)];
    let mut handles = handles.iter().cycle().cloned();
    let id = registry.register(handles.next().unwrap()).unwrap();
    QueueTest::hold_url_for_tests(queue, url, "UpdateWorker");
    let mut replace = || {
        assert!(registry.replace(&id, handles.next().unwrap()));
        // Discard only the now-stale deferred removal to avoid a quadratic queue scan.
        QueueTest::state(queue).kept.remove(url).unwrap();
    };
    let report_current = || {
        let revision = registry
            .observe_http_drain(&id)
            .unwrap()
            .target()
            .registration_revision();
        strict_delete(&app, &id, revision)
    };

    time::pause();
    let first = report_current().await;
    let tick = Duration::from_secs(1);
    time::advance(tick).await;
    replace();
    let second = report_current().await;
    time::advance(tick).await;
    for _ in 3..CAPACITY {
        replace();
        context
            .worker_service
            .delete_worker_strict(id.as_str())
            .await
            .unwrap();
    }
    expect_state(&app, &first, "not_proven").await;
    expect_state(&app, &second, "not_proven").await;

    replace();
    let next = report_current().await;
    expect_missing(&app, &first).await;
    expect_state(&app, &second, "not_proven").await;
    expect_state(&app, &live, "pending").await;
    let owner = handoff.first_polled();
    assert_eq!(report_current().await, next);
    expect_state(&app, &second, "not_proven").await;
    replace();
    let newest = report_current().await;
    expect_missing(&app, &second).await;
    expect_state(&app, &newest, "pending").await;
    expect_state(&app, &live, "stopped").await;
    drop(owner);
    expect_state(&app, &live, "drained").await;
}

// Keep loopback I/O on the real clock. Only jump over the workflow's settle timer.
async fn pass_settle_window() {
    time::pause();
    time::advance(Duration::from_secs(SETTLE + 1)).await;
    time::resume();
}

#[tokio::test]
async fn patch_cannot_replace_a_fenced_worker_during_settle() {
    let (context, app) = gateway().await;
    let registry = &context.worker_registry;
    let original = worker("http://settling:8000", "m", SETTLE);
    let id = registry.register(original.clone()).unwrap();
    let observed = registry.observe_http_drain(&id).unwrap();
    let mut events = registry.subscribe_events();
    let receipt = strict_delete(&app, &id, observed.target().registration_revision()).await;
    wait_for_worker(&mut events, &id, Some(WorkerStatus::Draining)).await;

    let uri = format!("/workers/{}", id.as_str());
    let (status, error) = send(&app, "PATCH", &uri, Some(json!({"priority": 7}))).await;
    assert_eq!(status, StatusCode::CONFLICT, "{error}");
    assert_eq!(error["code"], "WORKER_ALREADY_EXISTS");
    let message = error["error"].as_str().unwrap();
    assert!(
        message.contains("permanently fenced")
            && message.contains(&format!(
                "DELETE /workers/{}?drain_mode=strict",
                id.as_str()
            )),
        "{error}"
    );
    assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &original));

    pass_settle_window().await;
    wait_for_worker(&mut events, &id, None).await;
    assert!(registry.get(&id).is_none());
    assert_eq!(send(&app, "GET", &uri, None).await.0, StatusCode::NOT_FOUND);
    expect_state(&app, &receipt, "drained").await;
}

#[tokio::test]
async fn queued_removal_tracks_the_original_registration_on_either_side_of_the_fence() {
    let url = "http://replaced:8000";
    for before_fence in [true, false] {
        let (context, app) = gateway().await;
        let registry = &context.worker_registry;
        let id = registry.register(worker(url, "old", SETTLE)).unwrap();
        let observed = registry.observe_http_drain(&id).unwrap();
        let owner = observed
            .gate()
            .clone()
            .try_reserve()
            .unwrap()
            .first_polled();
        let queue = context.worker_job_queue.get().unwrap();
        let dispatcher = QueueTest::state(queue).concurrency_limit;
        let hold = dispatcher
            .acquire_many(dispatcher.available_permits() as u32)
            .await
            .unwrap();
        let mut events = registry.subscribe_events();
        let receipt = strict_delete(&app, &id, observed.target().registration_revision()).await;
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
                .target()
                .registration_revision(),
            observed.target().registration_revision()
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
async fn worker_drain_tracks_held_headers_and_sse_after_row_removal() {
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
    let receipt = strict_delete(&app, &id, observed.target().registration_revision()).await;
    wait_for_worker(&mut events, &id, Some(WorkerStatus::Draining)).await;
    assert!(!open_a.is_finished());
    assert!(registry.get(&id).is_some());
    expect_state(&app, &receipt, "stopped").await;
    assert!(observed.gate().clone().try_reserve().is_none());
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
