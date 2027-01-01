use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
    task::{Context, Poll},
};

use axum::{routing::post, Router};
use bytes::Bytes;
use http_body::Frame;
use http_body_util::BodyExt;
use llm_tokenizer::registry::TokenizerRegistry;
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::worker::WorkerStatus;
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use smg_worker::identity::basic::Worker;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot, Notify},
};
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;

use super::*;
use crate::{
    app_context::AppContext,
    config::RouterConfig,
    middleware::{
        edge_body::at_the_edge,
        test_support::{echo_request, echo_route, ECHO_PATH},
        HttpMetricsLayer,
    },
    observability::inflight_tracker::InFlightRequestTracker,
    routers::{
        common::{placement::hold::placing_by, snapshot::WorkerRegistry},
        gateway::Gateway,
    },
    server::{health::ProbeState, http_client},
};

fn test_app_state(
    bucket: Arc<TokenBucket>,
    admission_queue: Option<Arc<AdmissionQueue>>,
) -> Arc<AppState> {
    let router_config = RouterConfig::default();
    let context = Arc::new(
        AppContext::builder()
            .client(http_client())
            .rate_limiter(Some(bucket))
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .worker_registry(Arc::new(WorkerRegistry::new()))
            .policy_registry(Arc::new(placing_by(&router_config, &WorkerRegistry::new())))
            .router_config(router_config)
            .response_storage(Arc::new(MemoryResponseStorage::new()))
            .conversation_storage(Arc::new(MemoryConversationStorage::new()))
            .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
            .worker_monitor(None)
            .worker_job_queue(Arc::new(OnceLock::new()))
            .workflow_engines(Arc::default())
            .mcp_orchestrator(Arc::new(OnceLock::new()))
            .build()
            .unwrap(),
    );
    Arc::new(AppState {
        secret_sources: Default::default(),
        secrets: None,
        router: Arc::new(Gateway::new(context.worker_registry.clone())),
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context,
        admission_queue,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
    })
}

fn echo_app(app_state: Arc<AppState>) -> Router {
    Router::new()
        .route(ECHO_PATH, echo_route())
        .layer(ConcurrencyLimitLayer::new(app_state))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()))
}

fn stream_app(bucket: Arc<TokenBucket>) -> (Router, mpsc::Sender<Result<Bytes, Infallible>>) {
    let (frame_tx, frame_rx) = mpsc::channel(4);
    let frame_rx = Arc::new(std::sync::Mutex::new(Some(frame_rx)));
    let stream = move || {
        let rx = frame_rx
            .lock()
            .unwrap()
            .take()
            .expect("stream route is one-shot");
        async move { Body::from_stream(ReceiverStream::new(rx)) }
    };
    let app = Router::new()
        .route("/stream", post(stream))
        .route(ECHO_PATH, echo_route())
        .layer(ConcurrencyLimitLayer::new(test_app_state(bucket, None)))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    (app, frame_tx)
}

fn stream_request() -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/stream")
        .body(Body::empty())
        .unwrap()
}

fn assert_metric_line(rendered: &str, series: &str, value: &str) {
    let expected = format!("{series} {value}");
    assert!(
        rendered.lines().any(|line| line == expected),
        "expected `{expected}`; rendered:\n{rendered}"
    );
}

async fn wait_for_slots(queue: &AdmissionQueue, expected: usize) {
    while queue.slots.available_permits() != expected {
        tokio::task::yield_now().await;
    }
}

async fn wait_for_bucket_waiters(bucket: &TokenBucket, expected: usize) {
    while bucket.waiter_count() != expected {
        tokio::task::yield_now().await;
    }
}

struct PollRecordingBody {
    polled: Arc<AtomicBool>,
    payload: Option<Bytes>,
}

impl http_body::Body for PollRecordingBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        this.polled.store(true, Ordering::SeqCst);
        Poll::Ready(this.payload.take().map(|bytes| Ok(Frame::data(bytes))))
    }
}

#[test]
fn response_body_holds_token_until_dropped() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let permit = TokenPermit::try_acquire(bucket.clone(), 1.0).unwrap();
    let mut response = Response::new(Body::from("payload"));
    BodyDuties::hand(&mut response, |duties| {
        duties.permit = Some(Box::new(permit));
    });
    let body = at_the_edge(response).into_body();

    assert_eq!(bucket.available_tokens(), 0.0);
    drop(body);
    assert_eq!(bucket.available_tokens(), 1.0);
}

#[test]
fn an_already_complete_body_returns_the_token_at_the_edge() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let permit = TokenPermit::try_acquire(bucket.clone(), 1.0).unwrap();
    let mut response = Response::new(Body::empty());
    BodyDuties::hand(&mut response, |duties| {
        duties.permit = Some(Box::new(permit));
    });
    let response = at_the_edge(response);
    assert_eq!(bucket.available_tokens(), 1.0);
    drop(response);
}

#[tokio::test]
async fn streaming_response_holds_token_until_stream_consumed() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let (app, frame_tx) = stream_app(bucket.clone());

    let response = app.clone().oneshot(stream_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let shed = app
        .clone()
        .oneshot(echo_request(Body::from("x")))
        .await
        .unwrap();
    assert_eq!(shed.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        shed.headers().get(RETRY_AFTER).unwrap(),
        &HeaderValue::from(SHED_RETRY_AFTER_SECS)
    );

    frame_tx
        .send(Ok(Bytes::from_static(b"chunk")))
        .await
        .unwrap();
    let mut body = response.into_body();
    let frame = body.frame().await.unwrap().unwrap();
    assert_eq!(frame.into_data().unwrap(), Bytes::from_static(b"chunk"));

    let shed = app
        .clone()
        .oneshot(echo_request(Body::from("x")))
        .await
        .unwrap();
    assert_eq!(
        shed.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "token must stay held mid-stream"
    );

    drop(frame_tx);
    assert!(body.frame().await.is_none());
    drop(body);
    assert_eq!(bucket.available_tokens(), 1.0);

    let admitted = app.oneshot(echo_request(Body::from("x"))).await.unwrap();
    assert_eq!(admitted.status(), StatusCode::OK);
}

#[tokio::test]
async fn client_disconnect_mid_stream_returns_token() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let (app, frame_tx) = stream_app(bucket.clone());

    let response = app.clone().oneshot(stream_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    frame_tx
        .send(Ok(Bytes::from_static(b"first")))
        .await
        .unwrap();
    let mut body = response.into_body();
    body.frame().await.unwrap().unwrap();

    assert_eq!(bucket.available_tokens(), 0.0);
    drop(body);
    assert_eq!(bucket.available_tokens(), 1.0);

    let admitted = app.oneshot(echo_request(Body::from("x"))).await.unwrap();
    assert_eq!(admitted.status(), StatusCode::OK);
}

#[tokio::test]
async fn buffered_response_holds_token_until_body_consumed() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let app = echo_app(test_app_state(bucket.clone(), None));

    let response = app
        .clone()
        .oneshot(echo_request(Body::from("payload")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let shed = app
        .clone()
        .oneshot(echo_request(Body::from("x")))
        .await
        .unwrap();
    assert_eq!(shed.status(), StatusCode::TOO_MANY_REQUESTS);

    let echoed = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(&echoed[..], b"payload");
    assert_eq!(bucket.available_tokens(), 1.0);

    let admitted = app.oneshot(echo_request(Body::from("x"))).await.unwrap();
    assert_eq!(admitted.status(), StatusCode::OK);
}

#[tokio::test]
async fn cancellation_returns_acquired_token() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let task_bucket = bucket.clone();
    let (acquired_tx, acquired_rx) = oneshot::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "Test helper: the spawned task is explicitly aborted and awaited before the test ends"
    )]
    let task = tokio::spawn(async move {
        let _permit = TokenPermit::try_acquire(task_bucket, 1.0).unwrap();
        let _ = acquired_tx.send(());
        std::future::pending::<()>().await;
    });

    acquired_rx.await.unwrap();
    assert_eq!(bucket.available_tokens(), 0.0);
    task.abort();
    let _ = task.await;
    assert_eq!(bucket.available_tokens(), 1.0);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks requests in background tasks while asserting the bound"
)]
async fn queue_admits_exactly_queue_size_waiters_then_sheds() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(5)));
    let app = echo_app(test_app_state(bucket.clone(), Some(queue.clone())));

    let held = TokenPermit::try_acquire(bucket.clone(), 1.0).unwrap();

    let first = tokio::spawn(app.clone().oneshot(echo_request(Body::from("first"))));
    wait_for_slots(&queue, 1).await;
    wait_for_bucket_waiters(&bucket, 1).await;
    let second = tokio::spawn(app.clone().oneshot(echo_request(Body::from("second"))));
    wait_for_slots(&queue, 0).await;
    wait_for_bucket_waiters(&bucket, 2).await;

    let shed = app
        .clone()
        .oneshot(echo_request(Body::from("overflow")))
        .await
        .unwrap();
    assert_eq!(shed.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        shed.headers().get(RETRY_AFTER).unwrap(),
        &HeaderValue::from(SHED_RETRY_AFTER_SECS)
    );
    assert!(!first.is_finished());
    assert!(!second.is_finished());

    drop(held);
    let first_response = first.await.unwrap().unwrap();
    assert_eq!(first_response.status(), StatusCode::OK);
    assert!(
        !second.is_finished(),
        "second waiter must stay parked until the first releases"
    );
    let echoed = axum::body::to_bytes(first_response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(&echoed[..], b"first");

    let second_response = second.await.unwrap().unwrap();
    assert_eq!(second_response.status(), StatusCode::OK);
    let echoed = axum::body::to_bytes(second_response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(&echoed[..], b"second");

    wait_for_slots(&queue, 2).await;
}

fn ready_window_worker(url: &str, window: Option<u16>) -> Arc<dyn Worker> {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut b = BasicWorkerBuilder::new(url).status(WorkerStatus::Ready);
    if let Some(n) = window {
        b = b.label("max_running_requests", n.to_string());
    }
    Arc::new(b.build())
}

async fn wait_for_tokens(bucket: &TokenBucket, expected: f64) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while bucket.available_tokens() != expected && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(bucket.available_tokens(), expected);
}

#[test]
fn auto_bound_follows_reported_windows_and_exports_metric() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut config = RouterConfig::default();
            config.health_check.disable_health_check = true;
            let ctx = AppContext::from_config(config, 30, None, None)
                .await
                .expect("app context");
            let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");

            for url in ["http://w1:8000", "http://w2:8000"] {
                ctx.worker_registry
                    .register(ready_window_worker(url, Some(100)))
                    .expect("register");
            }

            wait_for_tokens(bucket, 180.0).await;
            assert!(bucket.try_acquire(180.0).is_ok());
            assert!(bucket.try_acquire(1.0).is_err());
            bucket.return_tokens_sync(180.0);
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "180");
        });
    });
}

#[tokio::test]
async fn auto_bound_follows_join_leave_and_load_record_moves() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    let registry = Arc::new(WorkerRegistry::new());
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    bound.watch_workers(Arc::clone(&registry));

    let w1 = ready_window_worker("http://w1:8000", None);
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");
    wait_for_tokens(&bucket, 4096.0).await;

    let report = |max_running_requests| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests,
            ..Default::default()
        }],
        ..Default::default()
    };
    w1.record_running_window(&report(100));
    wait_for_tokens(&bucket, 90.0).await;

    let id2 = registry
        .register(ready_window_worker("http://w2:8000", Some(100)))
        .expect("register w2");
    wait_for_tokens(&bucket, 180.0).await;

    w1.record_running_window(&report(20));
    wait_for_tokens(&bucket, 108.0).await;

    assert!(registry.replace(&id2, ready_window_worker("http://w2:8000", Some(80))));
    wait_for_tokens(&bucket, 90.0).await;

    assert!(registry.replace(&id2, ready_window_worker("http://w2:8000", None)));
    wait_for_tokens(&bucket, 36.0).await;

    registry.transition_status(&id2, WorkerStatus::NotReady);
    wait_for_tokens(&bucket, 18.0).await;

    registry.transition_status(&id1, WorkerStatus::Draining);
    wait_for_tokens(&bucket, 4096.0).await;

    registry.transition_status(&id1, WorkerStatus::Ready);
    wait_for_tokens(&bucket, 18.0).await;

    registry.remove(&id2);
    registry.remove(&id1);
    wait_for_tokens(&bucket, 4096.0).await;
}

#[tokio::test]
async fn auto_bound_shares_across_gateways() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(ready_window_worker("http://w1:8000", Some(200)))
        .expect("register");
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    bound.watch_workers(Arc::clone(&registry));
    assert_eq!(bucket.available_tokens(), 180.0);

    bound.set_gateways(NonZeroU32::new(2).unwrap());
    assert_eq!(bucket.available_tokens(), 90.0);

    bound.set_gateways(NonZeroU32::new(3).unwrap());
    assert_eq!(bucket.available_tokens(), 60.0);

    bound.set_gateways(NonZeroU32::MAX);
    assert_eq!(bucket.available_tokens(), 1.0);

    bound.update(|s| s.window_sum = Some(u64::MAX));
    let expected =
        usize::try_from((u128::from(u64::MAX) * 9) / (10 * u128::from(u32::MAX))).unwrap();
    assert_eq!(bucket.available_tokens(), expected as f64);
}

#[tokio::test]
async fn auto_bound_keeps_host_fallback_on_multiple_models() {
    use openai_protocol::model_card::ModelCard;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let named = |url: &str, status: WorkerStatus, model: &str, window: u16| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .status(status)
                .model(ModelCard::new(model))
                .label("max_running_requests", window.to_string())
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    bound.watch_workers(Arc::clone(&registry));

    registry
        .register(named("http://a1:8000", WorkerStatus::Ready, "model-a", 100))
        .expect("register a1");
    wait_for_tokens(&bucket, 90.0).await;

    let id_b_draining = registry
        .register(named(
            "http://b0:8000",
            WorkerStatus::Draining,
            "model-b",
            100,
        ))
        .expect("register draining b0");
    wait_for_tokens(&bucket, 4096.0).await;

    registry.remove(&id_b_draining);
    wait_for_tokens(&bucket, 90.0).await;

    let id_b = registry
        .register(named("http://b1:8000", WorkerStatus::Ready, "model-b", 100))
        .expect("register b1");
    wait_for_tokens(&bucket, 4096.0).await;

    registry.remove(&id_b);
    wait_for_tokens(&bucket, 90.0).await;

    let id_u = registry
        .register(ready_window_worker("http://u1:8000", Some(100)))
        .expect("register unknown");
    wait_for_tokens(&bucket, 4096.0).await;

    registry.remove(&id_u);
    wait_for_tokens(&bucket, 90.0).await;

    let ext: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://ext:8000")
            .status(WorkerStatus::Ready)
            .model(ModelCard::new("model-a"))
            .build(),
    );
    let id_ext = registry
        .register(Arc::clone(&ext))
        .expect("register external model-a");
    wait_for_tokens(&bucket, 180.0).await;

    assert!(registry.refresh_models(
        &ext,
        vec![ModelCard::new("model-a"), ModelCard::new("model-b")],
    ));
    wait_for_tokens(&bucket, 4096.0).await;

    assert!(registry.refresh_models(&ext, vec![ModelCard::new("model-a")]));
    wait_for_tokens(&bucket, 180.0).await;

    assert!(registry.batch_membership_atomic(2, || {
        registry.refresh_models(
            &ext,
            vec![ModelCard::new("model-a"), ModelCard::new("model-b")],
        )
    }));
    wait_for_tokens(&bucket, 4096.0).await;

    assert!(registry.batch_membership_atomic(2, || {
        registry.refresh_models(&ext, vec![ModelCard::new("model-a")])
    }));
    wait_for_tokens(&bucket, 180.0).await;
    registry.remove(&id_ext);
    wait_for_tokens(&bucket, 90.0).await;

    let diverged: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://div:8000")
            .status(WorkerStatus::Ready)
            .model(ModelCard::new("model-b"))
            .build(),
    );
    diverged.set_models(vec![ModelCard::new("model-a")]);
    let id_div = registry
        .register(diverged)
        .expect("register primary-b active-a");
    wait_for_tokens(&bucket, 4096.0).await;

    registry.remove(&id_div);
    wait_for_tokens(&bucket, 90.0).await;
}

#[tokio::test]
async fn auto_bound_estimates_unreported_peer_and_falls_back_when_none_reports() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    let registry = Arc::new(WorkerRegistry::new());
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    bound.watch_workers(Arc::clone(&registry));

    let id1 = registry
        .register(ready_window_worker("http://w1:8000", Some(100)))
        .expect("register w1");
    wait_for_tokens(&bucket, 90.0).await;

    let w2 = ready_window_worker("http://w2:8000", None);
    let id2 = registry.register(Arc::clone(&w2)).expect("register w2");
    wait_for_tokens(&bucket, 180.0).await;

    registry.remove(&id1);
    wait_for_tokens(&bucket, 4096.0).await;

    registry
        .register(ready_window_worker("http://w3:8000", Some(100)))
        .expect("register w3");
    wait_for_tokens(&bucket, 180.0).await;

    w2.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: 200,
            ..Default::default()
        }],
        ..Default::default()
    });
    wait_for_tokens(&bucket, 270.0).await;

    registry.remove(&id2);
    wait_for_tokens(&bucket, 90.0).await;
}

/// Two bindings of one model: a request with `x-lane: long` takes the first, any other the second.
fn lanes_spec(long: &str, short: &str) -> String {
    let labels = |set: &str| match set {
        "" => String::new(),
        set => format!("    labels: {set}\n"),
    };
    format!(
        "\
apiVersion: smg.policy/v1
view:
  headers: [x-lane]
  labels: [lane=long, lane=short]
profiles:
  default:
    pick: round-robin
bindings:
  - match: {{ model: \"*\", header: {{ name: x-lane, values: [long] }} }}
    profile: default
{}  - match: {{ model: \"*\" }}
    profile: default
{}",
        labels(long),
        labels(short)
    )
}

/// A standalone gateway on `document` beside a `lane=long` and a `lane=short` worker whose windows
/// sum to 20, of which 90% is 18. The directory holds the watched file, `spec.yaml`.
async fn started_beside_two_lanes(document: &str) -> (AppContext, tempfile::TempDir) {
    use smg_grand_central::document::operator::Format;

    use crate::routers::{
        common::placement::hold::until, grpc::backend_client::BasicWorkerBuilder,
    };

    let dir = tempfile::tempdir().expect("spec dir");
    let path = dir.path().join("spec.yaml");
    std::fs::write(&path, document).expect("write spec");
    let spec = Format::of(&path).read(document.as_bytes());
    let mut config = RouterConfig {
        grand_central: true,
        policy_spec: Some(spec.expect("parse spec")),
        policy_spec_path: Some(path.display().to_string()),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = AppContext::from_config(config, 30, None, None)
        .await
        .expect("app context");
    for lane in ["long", "short"] {
        let worker = BasicWorkerBuilder::new(format!("http://{lane}:8000"))
            .status(WorkerStatus::Ready)
            .label("max_running_requests", "10")
            .label("lane", lane)
            .build();
        ctx.worker_registry
            .register(Arc::new(worker))
            .expect("register");
    }
    let bound = ctx.auto_bound.as_ref().expect("auto bound");
    until("both lanes' windows", || {
        bound.state.lock().window_sum == Some(20)
    })
    .await;
    (ctx, dir)
}

#[test]
fn labeled_pools_keep_a_full_pool_from_refusing_the_other() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (ctx, _dir) =
                started_beside_two_lanes(&lanes_spec("[lane=long]", "[lane=short]")).await;
            let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");
            let fallback = crate::app_context::effective_max_concurrent_requests(-1).unwrap();
            // The long lane's waiting requests hold what 90% of both lanes' windows admits.
            let held: Vec<_> = (0..18)
                .map(|_| TokenPermit::try_acquire(Arc::clone(bucket), 1.0).expect("a permit"))
                .collect();

            let response = echo_app(test_app_state(Arc::clone(bucket), None))
                .oneshot(echo_request(Body::from("short")))
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "a request of the idle short lane is refused behind the full long lane"
            );
            drop((response, held));
            assert_eq!(bucket.available_tokens(), fallback as f64);
            assert_metric_line(
                &handle.render(),
                "smg_admission_inflight_limit",
                &fallback.to_string(),
            );
        });
    });
}

#[tokio::test]
async fn a_reload_that_splits_or_joins_pools_moves_the_bound() {
    use crate::routers::common::placement::hold::until;

    let (ctx, dir) = started_beside_two_lanes(&lanes_spec("", "")).await;
    let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");
    assert_eq!(bucket.available_tokens(), 18.0, "one pool keeps 90%");
    let fallback = crate::app_context::effective_max_concurrent_requests(-1).unwrap() as f64;
    let (path, staged) = (dir.path().join("spec.yaml"), dir.path().join("staged"));

    // Hold every 90% slot and park one request, then split into labeled pools: widening wakes it.
    let held: Vec<_> = (0..18)
        .map(|_| TokenPermit::try_acquire(Arc::clone(bucket), 1.0).expect("a permit"))
        .collect();
    let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(30)));
    let app = echo_app(test_app_state(Arc::clone(bucket), Some(queue)));
    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter awaited before the test returns"
    )]
    let waiter = tokio::spawn(app.oneshot(echo_request(Body::from("short"))));
    wait_for_bucket_waiters(bucket, 1).await;

    std::fs::write(&staged, lanes_spec("[lane=long]", "[lane=short]")).expect("write split");
    std::fs::rename(&staged, &path).expect("swap split");
    let response = tokio::time::timeout(Duration::from_secs(20), waiter)
        .await
        .expect("widening to fallback wakes parked waiter")
        .expect("waiter task")
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    drop((response, held));
    assert_eq!(bucket.available_tokens(), fallback);

    for (long, short, expected) in [
        ("", "", 18.0),
        ("[lane=long]", "", fallback),
        ("", "", 18.0),
        ("[lane=short]", "[lane=short]", fallback),
        ("", "", 18.0),
    ] {
        std::fs::write(&staged, lanes_spec(long, short)).expect("write spec");
        std::fs::rename(&staged, &path).expect("swap spec");
        let what = format!("a bound of {expected} under `{long}` beside `{short}`");
        until(&what, || bucket.available_tokens() == expected).await;
    }
}

#[tokio::test]
async fn reloading_from_holding_to_labeled_pools_keeps_fallback() {
    use crate::routers::common::placement::hold::until;

    const HOLDING_UNLABELED: &str = "\
apiVersion: smg.policy/v1
view:
  headers: [x-lane]
  labels: [lane=long, lane=short]
profiles:
  default:
    pick: round-robin
admissions:
  gate:
    load_limits:
      single:
        - limit: 1
          metrics: [{ name: candidate.in_flight }]
    scheduler:
      retry_after_s: { min: 1, max: 5 }
      queues:
        - size: 4
          timeout_ms: 1000
bindings:
  - match: { model: \"*\" }
    profile: default
    admission: gate
";

    let (ctx, dir) = started_beside_two_lanes(HOLDING_UNLABELED).await;
    let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");
    let bound = ctx.auto_bound.as_ref().expect("auto bound");
    let fallback = crate::app_context::effective_max_concurrent_requests(-1).unwrap() as f64;
    assert!(bound.state.lock().spec_holds);
    assert_eq!(bucket.available_tokens(), fallback);

    let held: Vec<_> = (0..19)
        .map(|_| TokenPermit::try_acquire(Arc::clone(bucket), 1.0).expect("a permit"))
        .collect();
    let (path, staged) = (dir.path().join("spec.yaml"), dir.path().join("staged"));
    std::fs::write(&staged, lanes_spec("[lane=long]", "[lane=short]")).expect("write labeled");
    std::fs::rename(&staged, &path).expect("swap labeled");
    until("spec_holds cleared by reload", || {
        !bound.state.lock().spec_holds
    })
    .await;

    let response = echo_app(test_app_state(Arc::clone(bucket), None))
        .oneshot(echo_request(Body::from("short")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    drop((response, held));
    assert_eq!(bucket.available_tokens(), fallback);
}

#[test]
fn stated_max_concurrent_requests_stays_fixed_and_zero_disables() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut fixed = RouterConfig {
                max_concurrent_requests: 50,
                ..RouterConfig::default()
            };
            fixed.health_check.disable_health_check = true;
            let ctx = AppContext::from_config(fixed, 30, None, None)
                .await
                .expect("fixed context");
            assert!(ctx.auto_bound.is_none());
            ctx.worker_registry
                .register(ready_window_worker("http://w1:8000", Some(1000)))
                .expect("register");
            assert_eq!(ctx.rate_limiter.as_ref().unwrap().available_tokens(), 50.0);
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "50");

            let mut off = RouterConfig {
                max_concurrent_requests: 0,
                ..RouterConfig::default()
            };
            off.health_check.disable_health_check = true;
            let ctx = AppContext::from_config(off, 30, None, None)
                .await
                .expect("off context");
            assert!(ctx.rate_limiter.is_none() && ctx.auto_bound.is_none());
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "0");

            let remote = RouterConfig {
                grand_central: true,
                grand_central_address: Some("127.0.0.1:9".to_owned()),
                ..RouterConfig::default()
            };
            let ctx = AppContext::from_config(remote, 30, None, None)
                .await
                .expect("remote controller context");
            assert!(ctx.auto_bound.is_none());
        });
    });

    let priority_recorder = PrometheusBuilder::new().build_recorder();
    let priority_handle = priority_recorder.handle();
    metrics::with_local_recorder(&priority_recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let state_of = |context: Arc<AppContext>| {
                Arc::new(AppState {
                    secret_sources: Default::default(),
                    secrets: None,
                    router: Arc::new(Gateway::new(context.worker_registry.clone())),
                    probe_state: ProbeState::new(context.inflight_tracker.clone()),
                    context,
                    admission_queue: None,
                    gateway: None,
                    mesh_handler: None,
                    mesh_adapters: None,
                })
            };
            let mut priority = RouterConfig {
                priority_scheduler_enabled: true,
                ..RouterConfig::default()
            };
            priority.health_check.disable_health_check = true;
            let ctx = Arc::new(
                AppContext::from_config(priority, 30, None, None)
                    .await
                    .expect("priority scheduler context"),
            );
            assert!(ctx.auto_bound.is_none());
            let _ = crate::server::build_app(
                state_of(ctx),
                crate::middleware::AuthConfig::new(None),
                crate::middleware::AuthConfig::new(None),
                None,
                1024,
                vec![],
                vec![],
            )
            .expect("priority app");
            assert!(
                !priority_handle
                    .render()
                    .contains("smg_admission_inflight_limit"),
                "priority mode must leave smg_admission_inflight_limit untouched"
            );

            let mut fallback = RouterConfig {
                priority_scheduler_enabled: true,
                max_concurrent_requests: 37,
                priority_scheduler_config: Some("/nonexistent/priority-scheduler.yaml".to_owned()),
                ..RouterConfig::default()
            };
            fallback.health_check.disable_health_check = true;
            let ctx = Arc::new(
                AppContext::from_config(fallback, 30, None, None)
                    .await
                    .expect("fallback context"),
            );
            let _ = crate::server::build_app(
                state_of(ctx),
                crate::middleware::AuthConfig::new(None),
                crate::middleware::AuthConfig::new(None),
                None,
                1024,
                vec![],
                vec![],
            )
            .expect("fallback app");
            assert_metric_line(
                &priority_handle.render(),
                "smg_admission_inflight_limit",
                "37",
            );
        });
    });
}

#[tokio::test]
async fn auto_bound_keeps_host_fallback_while_spec_holds_requests() {
    use smg_grand_central::document::operator::Format;

    const HOLDING: &str = "\
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  gate:
    load_limits:
      single:
        - limit: 1
          metrics: [{ name: candidate.in_flight }]
    scheduler:
      retry_after_s: { min: 1, max: 5 }
      queues:
        - size: 4
          timeout_ms: 1000
bindings:
  - match: { model: \"*\" }
    profile: default
    admission: gate
";
    const UNBOUND_HOLD: &str = "\
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  gate:
    load_limits:
      single:
        - limit: 1
          metrics: [{ name: candidate.in_flight }]
    scheduler:
      retry_after_s: { min: 1, max: 5 }
      queues:
        - size: 4
          timeout_ms: 1000
bindings:
  - match: { model: \"*\" }
    profile: default
";

    let dir = tempfile::tempdir().expect("spec dir");
    let path = dir.path().join("spec.yaml");
    std::fs::write(&path, HOLDING).expect("write holding spec");
    let spec = Format::of(&path)
        .read(HOLDING.as_bytes())
        .expect("parse holding spec");

    let mut config = RouterConfig {
        grand_central: true,
        policy_spec: Some(spec),
        policy_spec_path: Some(path.display().to_string()),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = AppContext::from_config(config, 30, None, None)
        .await
        .expect("app context");
    let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");
    let bound = ctx.auto_bound.as_ref().expect("auto bound");
    let fallback = bucket.available_tokens();
    assert!(bound.state.lock().spec_holds);

    ctx.worker_registry
        .register(ready_window_worker("http://w1:8000", Some(20)))
        .expect("register");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while bound.state.lock().window_sum != Some(20) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(bound.state.lock().window_sum, Some(20));
    assert_eq!(bucket.available_tokens(), fallback);

    let staged = dir.path().join("staged.yaml");
    std::fs::write(&staged, UNBOUND_HOLD).expect("write unbound spec");
    std::fs::rename(&staged, &path).expect("swap spec");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
    while bucket.available_tokens() != 18.0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(bucket.available_tokens(), 18.0);
    assert!(!bound.state.lock().spec_holds);

    std::fs::write(&staged, HOLDING).expect("write holding spec again");
    std::fs::rename(&staged, &path).expect("swap back");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
    while bucket.available_tokens() != fallback && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(bucket.available_tokens(), fallback);
    assert!(bound.state.lock().spec_holds);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks a request in a background task and aborts it"
)]
async fn cancelled_parked_request_frees_queue_slot() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(5)));
    let app = echo_app(test_app_state(bucket.clone(), Some(queue.clone())));

    let held = TokenPermit::try_acquire(bucket, 1.0).unwrap();

    let parked = tokio::spawn(app.clone().oneshot(echo_request(Body::from("parked"))));
    wait_for_slots(&queue, 0).await;

    parked.abort();
    let _ = parked.await;
    wait_for_slots(&queue, 1).await;

    drop(held);
    let admitted = app.oneshot(echo_request(Body::from("next"))).await.unwrap();
    assert_eq!(admitted.status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives two concurrent requests through the real middleware stack"
)]
async fn queued_request_body_stays_unpolled_until_admitted() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let queue = Arc::new(AdmissionQueue::new(4, Duration::from_secs(5)));

    let hold_gate = Arc::new(Notify::new());
    let entered = Arc::new(Notify::new());
    let hold = {
        let hold_gate = hold_gate.clone();
        let entered = entered.clone();
        move || {
            let hold_gate = hold_gate.clone();
            let entered = entered.clone();
            async move {
                entered.notify_one();
                hold_gate.notified().await;
                "held"
            }
        }
    };
    let app = Router::new()
        .route("/hold", post(hold))
        .route(ECHO_PATH, echo_route())
        .layer(ConcurrencyLimitLayer::new(test_app_state(
            bucket,
            Some(queue),
        )))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

    let first = tokio::spawn(
        app.clone().oneshot(
            Request::builder()
                .method("POST")
                .uri("/hold")
                .body(Body::empty())
                .unwrap(),
        ),
    );
    entered.notified().await;

    let polled = Arc::new(AtomicBool::new(false));
    let second = tokio::spawn(
        app.clone()
            .oneshot(echo_request(Body::new(PollRecordingBody {
                polled: polled.clone(),
                payload: Some(Bytes::from_static(b"parked-payload")),
            }))),
    );

    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !second.is_finished(),
        "second request must be parked in the queue"
    );
    assert!(
        !polled.load(Ordering::SeqCst),
        "parked request body must not be polled"
    );

    hold_gate.notify_one();
    let first_response = first.await.unwrap().unwrap();
    assert_eq!(first_response.status(), StatusCode::OK);
    drop(first_response);

    let second_response = second.await.unwrap().unwrap();
    assert_eq!(second_response.status(), StatusCode::OK);
    let echoed = axum::body::to_bytes(second_response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(&echoed[..], b"parked-payload");
    assert!(polled.load(Ordering::SeqCst));
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks a request in the background while asserting gauge movement"
)]
fn admission_metrics_track_depth_inflight_and_full_queue() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let bucket = Arc::new(TokenBucket::new(1, 0));
            let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(5)));
            let app = echo_app(test_app_state(bucket.clone(), Some(queue.clone())));

            let held = TokenPermit::try_acquire(bucket, 1.0).unwrap();
            let parked = tokio::spawn(app.clone().oneshot(echo_request(Body::from("parked"))));
            wait_for_slots(&queue, 0).await;
            assert!(!parked.is_finished());

            let rejected = app
                .oneshot(echo_request(Body::from("rejected")))
                .await
                .unwrap();
            assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                rejected.headers().get(RETRY_AFTER).unwrap(),
                &HeaderValue::from(SHED_RETRY_AFTER_SECS)
            );
            let body = axum::body::to_bytes(rejected.into_body(), usize::MAX)
                .await
                .unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["error"]["code"], "admission_queue_full");

            let rendered = handle.render();
            assert_metric_line(&rendered, "smg_admission_queue_depth", "1");
            assert_metric_line(&rendered, "smg_admission_inflight", "1");
            assert_metric_line(
                &rendered,
                "smg_admission_queue_rejected_total{reason=\"full\"}",
                "1",
            );

            parked.abort();
            let _ = parked.await;
            drop(held);
        });
    });
}

#[test]
fn admission_metrics_record_timeout_rejections() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let bucket = Arc::new(TokenBucket::new(1, 0));
            let queue = Arc::new(AdmissionQueue::new(4, Duration::from_millis(100)));
            let app = echo_app(test_app_state(bucket.clone(), Some(queue)));

            let held = TokenPermit::try_acquire(bucket, 1.0).unwrap();
            let response = app.oneshot(echo_request(Body::from("late"))).await.unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                response.headers().get(RETRY_AFTER).unwrap(),
                &HeaderValue::from(SHED_RETRY_AFTER_SECS)
            );
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["error"]["code"], "admission_queue_timeout");
            drop(held);
        });
    });

    let rendered = handle.render();
    assert_metric_line(
        &rendered,
        "smg_admission_queue_rejected_total{reason=\"timeout\"}",
        "1",
    );
    assert_metric_line(&rendered, "smg_admission_queue_depth", "0");
    assert_metric_line(&rendered, "smg_admission_inflight", "0");
}

/// A client that writes its whole body before it reads, as most HTTP clients do.
async fn send_slowly(client: &mut TcpStream, body_len: usize) -> String {
    let head =
        format!("POST {ECHO_PATH} HTTP/1.1\r\nhost: x\r\ncontent-length: {body_len}\r\n\r\n");
    client.write_all(head.as_bytes()).await.unwrap();
    for part in vec![b'x'; body_len].chunks(64 * 1024) {
        client
            .write_all(part)
            .await
            .expect("the gateway closed the connection on the upload");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // The answer ends where its `content-length` says.
    let mut answer = String::new();
    loop {
        let mut part = [0; 4096];
        let read = tokio::time::timeout(Duration::from_secs(10), client.read(&mut part))
            .await
            .expect("the gateway did not answer")
            .unwrap();
        assert_ne!(read, 0, "the gateway closed the connection");
        answer.push_str(&String::from_utf8_lossy(&part[..read]));
        let Some((head, body)) = answer.split_once("\r\n\r\n") else {
            continue;
        };
        let length = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length: "))
            .expect("the refusal declares its length");
        if body.len() >= length.parse::<usize>().unwrap() {
            return answer;
        }
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test serves the real stack over a socket"
)]
async fn a_client_that_is_still_sending_gets_the_refusal_and_keeps_its_connection() {
    // Refused with no queue, then by a queue that is full.
    let full = Arc::new(AdmissionQueue::new(0, Duration::from_secs(5)));
    for queue in [None, Some(full)] {
        let bucket = Arc::new(TokenBucket::new(1, 0));
        let _held = TokenPermit::try_acquire(Arc::clone(&bucket), 1.0).unwrap();
        let app = echo_app(test_app_state(bucket, queue));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await });

        let mut client = TcpStream::connect(address).await.unwrap();
        for _ in 0..2 {
            let answer = send_slowly(&mut client, 1024 * 1024).await;
            assert!(answer.starts_with("HTTP/1.1 429"), "{answer}");
            assert!(answer.contains(ADMISSION_QUEUE_FULL_CODE), "{answer}");
        }
        server.abort();
    }
}

#[tokio::test(start_paused = true)]
#[expect(
    clippy::disallowed_methods,
    reason = "test looks at the queue while a refusal is under way"
)]
async fn a_request_refused_after_its_wait_leaves_the_queue_before_its_body_ends() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    let _held = TokenPermit::try_acquire(Arc::clone(&bucket), 1.0).unwrap();
    let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(1)));
    let app = echo_app(test_app_state(bucket, Some(queue.clone())));
    let endless = Body::from_stream(futures::stream::pending::<Result<Bytes, Infallible>>());

    let refused = tokio::spawn(app.oneshot(echo_request(endless)));
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(queue.slots.available_permits(), 1);
    assert!(!refused.is_finished());
    let response = refused.await.unwrap().unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[derive(Debug)]
struct GatedRouter {
    registry: Arc<WorkerRegistry>,
    entered: mpsc::UnboundedSender<(
        String,
        Option<std::time::Instant>,
        oneshot::Sender<Response>,
    )>,
}

#[async_trait::async_trait]
impl crate::routers::RouterTrait for GatedRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn router_type(&self) -> &'static str {
        "gated-test"
    }

    async fn route_chat(
        &self,
        _headers: Option<&http::HeaderMap>,
        tenant_meta: &crate::middleware::TenantRequestMeta,
        _body: Arc<openai_protocol::chat::ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        self.enter(tenant_meta, model_id, true).await
    }

    async fn route_embeddings(
        &self,
        _headers: Option<&http::HeaderMap>,
        tenant_meta: &crate::middleware::TenantRequestMeta,
        _body: openai_protocol::embedding::EmbeddingRequest,
        model_id: &str,
    ) -> Response {
        self.enter(tenant_meta, model_id, false).await
    }
}

impl GatedRouter {
    async fn enter(
        &self,
        tenant_meta: &crate::middleware::TenantRequestMeta,
        model_id: &str,
        allow_lora: bool,
    ) -> Response {
        use crate::{middleware::tenant_resolution::AcceptedAt, routers::error::model_not_found};

        let known = self.registry.contains_model(model_id)
            || self.registry.resolve_model_alias(model_id).is_some()
            || (allow_lora
                && model_id.rsplit_once(':').is_some_and(|(base, a)| {
                    !a.trim().is_empty() && self.registry.contains_model(base)
                }));
        if !known {
            return model_not_found(model_id);
        }
        let accepted = tenant_meta
            .extension::<AcceptedAt>()
            .map(AcceptedAt::instant);
        let (tx, rx) = oneshot::channel();
        let _ = self.entered.send((model_id.to_owned(), accepted, tx));
        rx.await.unwrap_or_else(|_| Response::new(Body::from("ok")))
    }
}

type EnteredRx = mpsc::UnboundedReceiver<(
    String,
    Option<std::time::Instant>,
    oneshot::Sender<Response>,
)>;

async fn send_expect_immediate(
    app: &Router,
    req: Request<Body>,
    entered: &mut EnteredRx,
) -> Response {
    let mut fut = std::pin::pin!(app.clone().oneshot(req));
    tokio::select! {
        resp = &mut fut => resp.expect("response"),
        item = entered.recv() => {
            if let Some((_, _, reply)) = item {
                let _ = reply.send(Response::new(Body::from("unexpected-admit")));
            }
            fut.await.expect("response")
        }
    }
}

fn chat_request(model: &str) -> Request<Body> {
    let payload = format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]}}"#);
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(payload))
        .unwrap()
}

fn named_window_worker(url: &str, model: &str, window: Option<u16>) -> Arc<dyn Worker> {
    use openai_protocol::model_card::ModelCard;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut b = BasicWorkerBuilder::new(url)
        .status(WorkerStatus::Ready)
        .model(ModelCard::new(model));
    if let Some(n) = window {
        b = b.label("max_running_requests", n.to_string());
    }
    Arc::new(b.build())
}

fn gated_app(
    context: Arc<AppContext>,
    admission_queue: Option<Arc<AdmissionQueue>>,
) -> (Router, EnteredRx) {
    let (entered_tx, entered_rx) = mpsc::unbounded_channel();
    let router: Arc<dyn crate::routers::RouterTrait> = Arc::new(GatedRouter {
        registry: Arc::clone(&context.worker_registry),
        entered: entered_tx,
    });
    let state = Arc::new(AppState {
        secret_sources: Default::default(),
        secrets: None,
        router,
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context,
        admission_queue,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
    });
    let app = crate::server::build_app(
        state,
        crate::middleware::AuthConfig::new(None),
        crate::middleware::AuthConfig::new(None),
        None,
        1024 * 64,
        vec![],
        vec![],
    )
    .expect("build app");
    (app, entered_rx)
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives concurrent HTTP requests against the real middleware stack"
)]
async fn per_model_auto_bound_isolates_models_and_preserves_unknown_model_404() {
    let mut config = RouterConfig {
        queue_size: 0,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");
    let fallback = bucket.available_tokens();

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    wait_for_tokens(bucket, 1.0).await;

    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(4)))
        .expect("register b1");
    wait_for_tokens(bucket, fallback).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (m, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("a1 enters")
        .expect("channel open");
    assert_eq!(m, "model-a");

    let a2 = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
    assert_eq!(
        a2.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "model-a must shed past its 90% bound (1) on a multi-model fleet"
    );
    assert_eq!(
        a2.headers().get(RETRY_AFTER).unwrap(),
        &HeaderValue::from(SHED_RETRY_AFTER_SECS)
    );

    let mut b_tasks = Vec::new();
    let mut b_replies = Vec::new();
    for _ in 0..3 {
        b_tasks.push(tokio::spawn(app.clone().oneshot(chat_request("model-b"))));
        let (m, _, reply) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
            .await
            .expect("b enters while model-a is saturated")
            .expect("channel open");
        assert_eq!(m, "model-b");
        b_replies.push(reply);
    }
    assert_eq!(
        bucket.available_tokens(),
        fallback,
        "in-flight per-model requests must hold zero outer fallback permits"
    );

    let b4 = send_expect_immediate(&app, chat_request("model-b"), &mut entered).await;
    assert_eq!(
        b4.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "model-b must shed past its own 90% bound (3)"
    );

    let ghost = send_expect_immediate(&app, chat_request("ghost-model"), &mut entered).await;
    assert_eq!(
        ghost.status(),
        StatusCode::NOT_FOUND,
        "unknown models must return 404 even when served models are saturated"
    );

    let (frame_tx, frame_rx) = mpsc::channel::<Result<Bytes, Infallible>>(2);
    let _ = reply_a1.send(Response::new(Body::from_stream(ReceiverStream::new(
        frame_rx,
    ))));
    let a1_resp = a1.await.unwrap().unwrap();
    assert_eq!(a1_resp.status(), StatusCode::OK);
    frame_tx
        .send(Ok(Bytes::from_static(b"chunk")))
        .await
        .unwrap();
    let mut a1_body = a1_resp.into_body();
    let _ = a1_body.frame().await.unwrap().unwrap();

    let a_mid = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
    assert_eq!(
        a_mid.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "streaming response must hold its per-model permit until stream ends"
    );

    drop(frame_tx);
    assert!(a1_body.frame().await.is_none());
    drop(a1_body);

    let a_next = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_next) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("model-a admits after stream drops")
        .expect("channel open");
    let _ = reply_next.send(Response::new(Body::from("ok")));
    assert_eq!(a_next.await.unwrap().unwrap().status(), StatusCode::OK);

    for reply in b_replies {
        let _ = reply.send(Response::new(Body::from("ok")));
    }
    for task in b_tasks {
        assert_eq!(task.await.unwrap().unwrap().status(), StatusCode::OK);
    }
}

fn embedding_request(model: &str) -> Request<Body> {
    let payload = format!(r#"{{"model":"{model}","input":"hi"}}"#);
    Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(payload))
        .unwrap()
}

async fn wait_for_model_gate(bound: &AutoAdmissionBound, model: &str, expected: Option<f64>) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let got = bound
            .per_model
            .load()
            .as_deref()
            .and_then(|m| m.get(model))
            .map(|g| g.0.available_tokens());
        if got == expected || tokio::time::Instant::now() >= deadline {
            assert_eq!(got, expected, "unexpected gate tokens for {model}");
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks concurrent requests on per-model queues under a local prometheus recorder"
)]
fn per_model_auto_bound_queues_independently_and_restamps_accepted_at() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut config = RouterConfig {
                queue_size: 1,
                queue_timeout_secs: 30,
                ..RouterConfig::default()
            };
            config.health_check.disable_health_check = true;
            let ctx = Arc::new(
                AppContext::from_config(config, 30, None, None)
                    .await
                    .expect("app context"),
            );
            let bound = ctx.auto_bound.as_ref().expect("auto bound");
            let outer = ctx.rate_limiter.as_ref().expect("rate limiter");
            let fallback = outer.available_tokens();

            ctx.worker_registry
                .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
                .expect("register a1");
            ctx.worker_registry
                .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
                .expect("register b1");
            wait_for_model_gate(bound, "model-a", Some(1.0)).await;
            wait_for_model_gate(bound, "model-b", Some(1.0)).await;

            let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
            let gate_a = Arc::clone(
                bound
                    .per_model
                    .load()
                    .as_deref()
                    .unwrap()
                    .get("model-a")
                    .unwrap(),
            );

            let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
            let (m, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(m, "model-a");

            let before_a2 = AcceptedAt::clock_now();
            let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
            wait_for_bucket_waiters(&gate_a.0, 1).await;

            assert_eq!(
                outer.available_tokens(),
                fallback,
                "queued model-a request must not hold an outer permit"
            );

            let a3 = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
            assert_eq!(a3.status(), StatusCode::TOO_MANY_REQUESTS);

            let b1 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
            let (m, _, reply_b1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
                .await
                .expect("model-b must pass while model-a queue is full")
                .unwrap();
            assert_eq!(m, "model-b");

            let rendered = handle.render();
            assert_metric_line(&rendered, "smg_admission_queue_depth", "1");
            assert_metric_line(&rendered, "smg_admission_inflight", "2");
            assert_metric_line(
                &rendered,
                "smg_admission_queue_rejected_total{reason=\"full\"}",
                "1",
            );

            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = reply_a1.send(Response::new(Body::from("a1")));
            assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);

            let (m, acc_a2, reply_a2) =
                tokio::time::timeout(Duration::from_secs(30), entered.recv())
                    .await
                    .expect("a2 wakes after a1 finishes")
                    .unwrap();
            assert_eq!(m, "model-a");
            assert!(
                acc_a2.unwrap() >= before_a2 + Duration::from_millis(15),
                "queued per-model waiter must restamp AcceptedAt on admission"
            );

            let a_cancel = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
            wait_for_bucket_waiters(&gate_a.0, 1).await;
            a_cancel.abort();
            let _ = a_cancel.await;
            wait_for_bucket_waiters(&gate_a.0, 0).await;

            let _ = reply_a2.send(Response::new(Body::from("a2")));
            let _ = reply_b1.send(Response::new(Body::from("b1")));
            assert_eq!(a2.await.unwrap().unwrap().status(), StatusCode::OK);
            assert_eq!(b1.await.unwrap().unwrap().status(), StatusCode::OK);
        });
    });
}

#[tokio::test(start_paused = true)]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks a request until paused-time queue timeout expires"
)]
async fn per_model_auto_bound_queue_timeout_returns_503() {
    let mut config = RouterConfig {
        queue_size: 1,
        queue_timeout_secs: 30,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = ctx.auto_bound.as_ref().expect("auto bound");
    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let gate_a = Arc::clone(
        bound
            .per_model
            .load()
            .as_deref()
            .unwrap()
            .get("model-a")
            .unwrap(),
    );

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = entered.recv().await.unwrap();

    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a.0, 1).await;

    tokio::time::advance(Duration::from_secs(31)).await;
    let resp = a2.await.unwrap().unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers().get(RETRY_AFTER).unwrap(),
        &HeaderValue::from(SHED_RETRY_AFTER_SECS)
    );
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], ADMISSION_QUEUE_TIMEOUT_CODE);

    let _ = reply_a1.send(Response::new(Body::from("ok")));
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks per-model waiters across live topology and spec_holds transitions"
)]
async fn per_model_auto_bound_tracks_live_joins_leaves_gateway_count_and_spec_holds() {
    let mut config = RouterConfig {
        queue_size: 2,
        queue_timeout_secs: 30,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = ctx.auto_bound.as_ref().expect("auto bound");
    let outer = ctx.rate_limiter.as_ref().expect("rate limiter");

    let id_a1 = ctx
        .worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    let id_b1 = ctx
        .worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(20)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(18.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let gate_a = Arc::clone(
        bound
            .per_model
            .load()
            .as_deref()
            .unwrap()
            .get("model-a")
            .unwrap(),
    );

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a.0, 1).await;

    let id_a2 = ctx
        .worker_registry
        .register(named_window_worker("http://a2:8000", "model-a", Some(2)))
        .expect("register a2");
    let (m, _, reply_a2) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("joining a2 must widen model-a and wake a2 waiter")
        .unwrap();
    assert_eq!(m, "model-a");

    let _ = reply_a1.send(Response::new(Body::from("ok")));
    let _ = reply_a2.send(Response::new(Body::from("ok")));
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);
    assert_eq!(a2.await.unwrap().unwrap().status(), StatusCode::OK);

    wait_for_model_gate(bound, "model-a", Some(3.0)).await;

    bound.set_gateways(NonZeroU32::new(2).unwrap());
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(9.0)).await;

    bound.set_gateways(NonZeroU32::MIN);
    ctx.worker_registry.remove(&id_a2);
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let a3 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a3) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    let a4 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a.0, 1).await;

    bound.set_spec(true, false);
    let (_, _, reply_a4) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("spec_holds=true must unpublish and wake parked per-model waiters")
        .unwrap();
    assert!(bound.per_model.load().is_none());
    let _ = reply_a3.send(Response::new(Body::from("ok")));
    let _ = reply_a4.send(Response::new(Body::from("ok")));
    assert_eq!(a3.await.unwrap().unwrap().status(), StatusCode::OK);
    assert_eq!(a4.await.unwrap().unwrap().status(), StatusCode::OK);

    bound.set_spec(false, true);
    assert!(
        bound.per_model.load().is_none(),
        "labeled_pools=true must keep per-model gates unpublished"
    );

    bound.set_spec(false, false);
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(18.0)).await;

    ctx.worker_registry.remove(&id_b1);
    wait_for_model_gate(bound, "model-a", None).await;
    wait_for_tokens(outer, 1.0).await;

    ctx.worker_registry.remove(&id_a1);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test verifies alias, LoRA, and explicit-flag parity through HTTP stack"
)]
async fn per_model_auto_bound_resolves_aliases_lora_and_respects_explicit_flags() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::worker::{ConnectionMode, RuntimeType};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = RouterConfig {
        queue_size: 0,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = ctx.auto_bound.as_ref().expect("auto bound");

    let a_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://a1:50051")
            .status(WorkerStatus::Ready)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("model-a").with_aliases(["alias-a"]))
            .label("max_running_requests", "2")
            .build(),
    );
    ctx.worker_registry.register(a_worker).expect("register a1");
    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(10)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();

    let via_alias = send_expect_immediate(&app, chat_request("alias-a"), &mut entered).await;
    assert_eq!(
        via_alias.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "alias must share canonical model-a bound"
    );

    let via_lora = send_expect_immediate(&app, chat_request("model-a:lora1"), &mut entered).await;
    assert_eq!(
        via_lora.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "SGLang gRPC base:adapter on chat must share base model-a bound"
    );

    let embed_lora =
        send_expect_immediate(&app, embedding_request("model-a:lora1"), &mut entered).await;
    assert_eq!(
        embed_lora.status(),
        StatusCode::NOT_FOUND,
        "embeddings must not strip :adapter into a 429"
    );

    let _ = reply_a1.send(Response::new(Body::from("ok")));
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);

    let mut fixed_cfg = RouterConfig {
        max_concurrent_requests: 50,
        queue_size: 0,
        ..RouterConfig::default()
    };
    fixed_cfg.health_check.disable_health_check = true;
    let fixed_ctx = Arc::new(
        AppContext::from_config(fixed_cfg, 30, None, None)
            .await
            .expect("fixed ctx"),
    );
    assert!(fixed_ctx.auto_bound.is_none());
    fixed_ctx
        .worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    fixed_ctx
        .worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    let (fixed_app, mut fixed_entered) = gated_app(fixed_ctx, None);
    let f1 = tokio::spawn(fixed_app.clone().oneshot(chat_request("model-a")));
    let (_, _, r1) = tokio::time::timeout(Duration::from_secs(30), fixed_entered.recv())
        .await
        .unwrap()
        .unwrap();
    let f2 = tokio::spawn(fixed_app.clone().oneshot(chat_request("model-a")));
    let (_, _, r2) = tokio::time::timeout(Duration::from_secs(30), fixed_entered.recv())
        .await
        .expect("explicit --max-concurrent-requests 50 must not apply per-model 90% bound (1)")
        .unwrap();
    let _ = r1.send(Response::new(Body::from("ok")));
    let _ = r2.send(Response::new(Body::from("ok")));
    assert_eq!(f1.await.unwrap().unwrap().status(), StatusCode::OK);
    assert_eq!(f2.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks waiters on retired per-model gates to verify unconditional wakeup"
)]
async fn per_model_auto_bound_retired_gate_wakes_waiters_when_bound_ge_fallback() {
    let registry = Arc::new(WorkerRegistry::new());
    let fallback = 2;
    let outer = Arc::new(TokenBucket::new(fallback, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&outer), fallback);
    bound.watch_workers(Arc::clone(&registry));

    let id_a = registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(4)))
        .expect("register a1");
    let id_b = registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(3)))
        .expect("register b1");
    let id_c = registry
        .register(named_window_worker("http://c1:8000", "model-c", Some(2)))
        .expect("register c1");
    wait_for_model_gate(&bound, "model-a", Some(3.0)).await;
    wait_for_model_gate(&bound, "model-b", Some(2.0)).await;
    wait_for_model_gate(&bound, "model-c", Some(1.0)).await;

    let gate_a = Arc::clone(
        bound
            .per_model
            .load()
            .as_deref()
            .unwrap()
            .get("model-a")
            .unwrap(),
    );
    let _held_a = TokenPermit::try_acquire(Arc::clone(&gate_a.0), 3.0).expect("fill model-a");
    let waiter_a = tokio::spawn({
        let b = Arc::clone(&gate_a.0);
        async move { b.acquire(1.0).await }
    });
    wait_for_bucket_waiters(&gate_a.0, 1).await;

    registry.remove(&id_a);
    tokio::time::timeout(Duration::from_secs(2), waiter_a)
        .await
        .expect("removing model-a (bound > fallback) while 2+ models remain must wake waiter")
        .expect("task ok")
        .expect("acquired");
    wait_for_model_gate(&bound, "model-a", None).await;
    wait_for_model_gate(&bound, "model-b", Some(2.0)).await;
    wait_for_model_gate(&bound, "model-c", Some(1.0)).await;

    let gate_b = Arc::clone(
        bound
            .per_model
            .load()
            .as_deref()
            .unwrap()
            .get("model-b")
            .unwrap(),
    );
    let gate_c = Arc::clone(
        bound
            .per_model
            .load()
            .as_deref()
            .unwrap()
            .get("model-c")
            .unwrap(),
    );
    let _held_b = TokenPermit::try_acquire(Arc::clone(&gate_b.0), 2.0).expect("fill model-b");
    let waiter_b = tokio::spawn({
        let b = Arc::clone(&gate_b.0);
        async move { b.acquire(1.0).await }
    });
    wait_for_bucket_waiters(&gate_b.0, 1).await;

    let _held_c = TokenPermit::try_acquire(Arc::clone(&gate_c.0), 1.0).expect("fill model-c");
    let mut waiters_c = Vec::new();
    for i in 1..=3 {
        let b = Arc::clone(&gate_c.0);
        waiters_c.push(tokio::spawn(async move { b.acquire(1.0).await }));
        wait_for_bucket_waiters(&gate_c.0, i).await;
    }

    bound.set_spec(true, false);
    tokio::time::timeout(Duration::from_secs(2), waiter_b)
        .await
        .expect("retiring gate with bound == fallback must wake waiter")
        .expect("task ok")
        .expect("acquired");
    for w in waiters_c {
        tokio::time::timeout(Duration::from_secs(2), w)
            .await
            .expect("retiring gate with inflight + waiters > fallback must wake all waiters")
            .expect("task ok")
            .expect("acquired");
    }

    registry.remove(&id_b);
    registry.remove(&id_c);
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "test cancels in-flight HTTP requests before headers under a local prometheus recorder"
)]
fn outer_rate_limit_allowed_recorded_on_admit_and_preserved_on_pre_header_cancel() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut fixed_cfg = RouterConfig {
                max_concurrent_requests: 4,
                queue_size: 0,
                ..RouterConfig::default()
            };
            fixed_cfg.health_check.disable_health_check = true;
            let fixed_ctx = Arc::new(
                AppContext::from_config(fixed_cfg, 30, None, None)
                    .await
                    .expect("fixed ctx"),
            );
            fixed_ctx
                .worker_registry
                .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
                .expect("register a1");
            let (fixed_app, mut fixed_entered) = gated_app(fixed_ctx, None);

            let req = tokio::spawn(fixed_app.clone().oneshot(chat_request("model-a")));
            let (_, _, _hold) = tokio::time::timeout(Duration::from_secs(30), fixed_entered.recv())
                .await
                .unwrap()
                .unwrap();
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "1",
            );
            req.abort();
            let _ = req.await;
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "1",
            );

            let mut auto_cfg = RouterConfig {
                queue_size: 0,
                ..RouterConfig::default()
            };
            auto_cfg.health_check.disable_health_check = true;
            let auto_ctx = Arc::new(
                AppContext::from_config(auto_cfg, 30, None, None)
                    .await
                    .expect("auto ctx"),
            );
            let bucket = auto_ctx.rate_limiter.as_ref().expect("rate limiter");
            auto_ctx
                .worker_registry
                .register(named_window_worker("http://a1:8000", "model-a", Some(4)))
                .expect("register a1");
            wait_for_tokens(bucket, 3.0).await;
            let (auto_app, mut auto_entered) = gated_app(Arc::clone(&auto_ctx), None);

            let single_cancel = tokio::spawn(auto_app.clone().oneshot(chat_request("model-a")));
            let (_, _, _hold_single) =
                tokio::time::timeout(Duration::from_secs(30), auto_entered.recv())
                    .await
                    .unwrap()
                    .unwrap();
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "2",
            );
            single_cancel.abort();
            let _ = single_cancel.await;
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "2",
            );

            let single_ok = tokio::spawn(auto_app.clone().oneshot(chat_request("model-a")));
            let (_, _, reply_ok) =
                tokio::time::timeout(Duration::from_secs(30), auto_entered.recv())
                    .await
                    .unwrap()
                    .unwrap();
            let _ = reply_ok.send(Response::new(Body::from("ok")));
            assert_eq!(single_ok.await.unwrap().unwrap().status(), StatusCode::OK);
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "3",
            );

            let bound = auto_ctx.auto_bound.as_ref().expect("auto bound");
            auto_ctx
                .worker_registry
                .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
                .expect("register b1");
            wait_for_model_gate(bound, "model-b", Some(1.0)).await;

            let b1 = tokio::spawn(auto_app.clone().oneshot(chat_request("model-b")));
            let (_, _, _hold_b1) =
                tokio::time::timeout(Duration::from_secs(30), auto_entered.recv())
                    .await
                    .unwrap()
                    .unwrap();
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "4",
            );
            let b2 =
                send_expect_immediate(&auto_app, chat_request("model-b"), &mut auto_entered).await;
            assert_eq!(b2.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "4",
            );
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"rejected\"}",
                "1",
            );
            b1.abort();
            let _ = b1.await;
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "4",
            );
        });
    });
}
