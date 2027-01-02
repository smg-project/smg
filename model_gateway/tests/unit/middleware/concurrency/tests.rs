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
        test_support::{echo_request, echo_route, json_of, ECHO_PATH},
        HttpMetricsLayer,
    },
    observability::{
        inflight_tracker::InFlightRequestTracker,
        logging::test_support::{test_subscriber, Capture, TestSubscriber},
    },
    routers::{
        common::{
            placement::hold::{holding_spec, placing_by},
            snapshot::WorkerRegistry,
        },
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
    bound.watch_workers(Arc::clone(&registry), None);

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
    bound.watch_workers(Arc::clone(&registry), None);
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
    bound.watch_workers(Arc::clone(&registry), None);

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
    bound.watch_workers(Arc::clone(&registry), None);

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
async fn auto_bound_bypasses_outer_gate_while_spec_holds_requests() {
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
    assert!(bound.state.lock().spec_holds);
    assert!(bucket.is_fully_bypassed());

    ctx.worker_registry
        .register(ready_window_worker("http://w1:8000", Some(20)))
        .expect("register");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while bound.state.lock().window_sum != Some(20) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(bound.state.lock().window_sum, Some(20));
    assert!(bucket.is_fully_bypassed());

    let staged = dir.path().join("staged.yaml");
    std::fs::write(&staged, UNBOUND_HOLD).expect("write unbound spec");
    std::fs::rename(&staged, &path).expect("swap spec");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
    while (bucket.is_fully_bypassed() || bucket.available_tokens() != 18.0)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!bucket.is_fully_bypassed());
    assert_eq!(bucket.available_tokens(), 18.0);
    assert!(!bound.state.lock().spec_holds);

    std::fs::write(&staged, HOLDING).expect("write holding spec again");
    std::fs::rename(&staged, &path).expect("swap back");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
    while !bucket.is_fully_bypassed() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(bucket.is_fully_bypassed());
    assert!(bound.state.lock().spec_holds);
}

#[test]
fn default_concurrency_disables_outer_gate_beside_gc_scheduler_and_restores_on_reload() {
    use smg_grand_central::document::operator::Format;

    const HOLDING_SMALL: &str = "\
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
        - size: 1
          timeout_ms: 30000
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
        - size: 1
          timeout_ms: 30000
bindings:
  - match: { model: \"*\" }
    profile: default
";

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().expect("spec dir");
            let path = dir.path().join("spec.yaml");
            std::fs::write(&path, HOLDING_SMALL).expect("write holding spec");
            let spec = Format::of(&path)
                .read(HOLDING_SMALL.as_bytes())
                .expect("parse holding spec");

            let mut config = RouterConfig {
                grand_central: true,
                policy_spec: Some(spec),
                policy_spec_path: Some(path.display().to_string()),
                ..RouterConfig::default()
            };
            config.health_check.disable_health_check = true;
            let ctx = Arc::new(
                AppContext::from_config(config, 30, None, None)
                    .await
                    .expect("holding context"),
            );
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "0");

            let bucket = Arc::clone(ctx.rate_limiter.as_ref().expect("rate limiter"));
            let drained = bucket.available_tokens();
            assert!(bucket.try_acquire(drained).is_ok());
            let app_state = Arc::new(AppState {
                secret_sources: Default::default(),
                secrets: None,
                router: Arc::new(Gateway::new(ctx.worker_registry.clone())),
                probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
                context: Arc::clone(&ctx),
                admission_queue: None,
                gateway: None,
                mesh_handler: None,
                mesh_adapters: None,
            });
            let app = echo_app(app_state);
            let resp = app
                .clone()
                .oneshot(echo_request(Body::from("interactive")))
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "outer gate must not block requests while default -1 runs beside a GC scheduler"
            );
            bucket.return_tokens_sync(drained);

            let mut explicit_cfg = RouterConfig {
                grand_central: true,
                max_concurrent_requests: 2,
                policy_spec: Some(
                    Format::of(&path)
                        .read(HOLDING_SMALL.as_bytes())
                        .expect("parse holding spec"),
                ),
                ..RouterConfig::default()
            };
            explicit_cfg.health_check.disable_health_check = true;
            let explicit_ctx = Arc::new(
                AppContext::from_config(explicit_cfg, 30, None, None)
                    .await
                    .expect("explicit context"),
            );
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "2");
            let explicit_bucket = Arc::clone(explicit_ctx.rate_limiter.as_ref().expect("limiter"));
            assert!(explicit_bucket.try_acquire(2.0).is_ok());
            let explicit_state = Arc::new(AppState {
                secret_sources: Default::default(),
                secrets: None,
                router: Arc::new(Gateway::new(explicit_ctx.worker_registry.clone())),
                probe_state: ProbeState::new(explicit_ctx.inflight_tracker.clone()),
                context: Arc::clone(&explicit_ctx),
                admission_queue: None,
                gateway: None,
                mesh_handler: None,
                mesh_adapters: None,
            });
            let explicit_resp = echo_app(explicit_state)
                .oneshot(echo_request(Body::from("third")))
                .await
                .unwrap();
            assert_eq!(explicit_resp.status(), StatusCode::TOO_MANY_REQUESTS);
            explicit_bucket.return_tokens_sync(2.0);

            let bound = ctx.auto_bound.as_ref().expect("auto bound");
            ctx.worker_registry
                .register(ready_window_worker("http://w1:8000", Some(2)))
                .expect("register");
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            while bound.state.lock().window_sum != Some(2) && tokio::time::Instant::now() < deadline
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(bound.state.lock().window_sum, Some(2));
            bound.set_spec(false, false);
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "1");
            bound.set_spec(true, false);
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "0");

            let staged = dir.path().join("staged.yaml");
            std::fs::write(&staged, UNBOUND_HOLD).expect("write unbound");
            std::fs::rename(&staged, &path).expect("swap unbound");
            let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
            while bound.state.lock().spec_holds && tokio::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert!(!bound.state.lock().spec_holds);
            assert_eq!(bucket.available_tokens(), 1.0);
            assert!(bucket.try_acquire(1.0).is_ok());
            let blocked = app
                .clone()
                .oneshot(echo_request(Body::from("second")))
                .await
                .unwrap();
            assert_eq!(blocked.status(), StatusCode::TOO_MANY_REQUESTS);

            let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
            let queued_state = Arc::new(AppState {
                secret_sources: Default::default(),
                secrets: None,
                router: Arc::new(Gateway::new(ctx.worker_registry.clone())),
                probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
                context: Arc::clone(&ctx),
                admission_queue: Some(Arc::clone(&queue)),
                gateway: None,
                mesh_handler: None,
                mesh_adapters: None,
            });
            let queued_app = echo_app(queued_state);
            let mut parked = Box::pin(queued_app.oneshot(echo_request(Body::from("queued"))));
            assert!(futures::poll!(parked.as_mut()).is_pending());
            wait_for_bucket_waiters(&bucket, 1).await;

            std::fs::write(&staged, HOLDING_SMALL).expect("write holding again");
            std::fs::rename(&staged, &path).expect("swap holding");
            let woken = tokio::time::timeout(Duration::from_secs(6), parked)
                .await
                .expect("adding scheduler on reload must wake parked outer-queue waiters")
                .unwrap();
            assert_eq!(woken.status(), StatusCode::OK);
            assert!(bucket.is_fully_bypassed());
            bucket.return_tokens_sync(1.0);

            let mut classic_cfg = RouterConfig {
                grand_central: false,
                ..RouterConfig::default()
            };
            classic_cfg.health_check.disable_health_check = true;
            let classic_ctx = AppContext::from_config(classic_cfg, 30, None, None)
                .await
                .expect("classic context");
            let classic_bucket = classic_ctx.rate_limiter.as_ref().expect("classic limiter");
            assert!(!classic_bucket.is_fully_bypassed());
            classic_ctx
                .worker_registry
                .register(ready_window_worker("http://cw1:8000", Some(20)))
                .expect("register classic worker");
            wait_for_tokens(classic_bucket, 18.0).await;

            let mut rated_cfg = RouterConfig {
                grand_central: true,
                rate_limit_tokens_per_second: Some(1),
                policy_spec: Some(
                    Format::of(&path)
                        .read(HOLDING_SMALL.as_bytes())
                        .expect("parse holding spec"),
                ),
                ..RouterConfig::default()
            };
            rated_cfg.health_check.disable_health_check = true;
            let rated_ctx = Arc::new(
                AppContext::from_config(rated_cfg, 30, None, None)
                    .await
                    .expect("rated holding context"),
            );
            let rated_bucket = Arc::clone(rated_ctx.rate_limiter.as_ref().expect("rated limiter"));
            assert!(rated_bucket.is_bypassed() && !rated_bucket.is_fully_bypassed());
            let burst = rated_bucket.available_tokens();
            assert!(rated_bucket.try_acquire(burst).is_ok());
            let rated_state = Arc::new(AppState {
                secret_sources: Default::default(),
                secrets: None,
                router: Arc::new(Gateway::new(rated_ctx.worker_registry.clone())),
                probe_state: ProbeState::new(rated_ctx.inflight_tracker.clone()),
                context: Arc::clone(&rated_ctx),
                admission_queue: None,
                gateway: None,
                mesh_handler: None,
                mesh_adapters: None,
            });
            let rated_resp = echo_app(rated_state)
                .oneshot(echo_request(Body::from("over-rate")))
                .await
                .unwrap();
            assert_eq!(
                rated_resp.status(),
                StatusCode::TOO_MANY_REQUESTS,
                "explicit rate limit must still apply in middleware while concurrency is bypassed"
            );
            rated_bucket.return_tokens_sync(burst);
        });
    });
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

struct TestKvRecord {
    running: i32,
    waiting: i32,
    token_usage: f64,
    active_token_usage: Option<f64>,
    max_running_requests: i32,
    max_total_num_tokens: i32,
    is_placeholder: bool,
}

impl smg_worker::worker::LoadRecord for TestKvRecord {
    fn age(&self) -> Duration {
        Duration::ZERO
    }

    fn telemetry(&self) -> smg_worker::worker::LoadTelemetry {
        use smg_worker::worker::LoadTelemetry;
        LoadTelemetry::TOTAL_TOKENS
    }

    fn fields(&self) -> smg_worker::worker::SchedulerLoadSnapshot {
        smg_worker::worker::SchedulerLoadSnapshot {
            is_placeholder: self.is_placeholder,
            num_running_reqs: self.running,
            num_waiting_reqs: self.waiting,
            num_total_reqs: self.running.saturating_add(self.waiting),
            max_total_num_tokens: self.max_total_num_tokens,
            token_usage: self.token_usage,
            active_token_usage: self.active_token_usage,
            max_running_requests: self.max_running_requests,
            ..Default::default()
        }
    }

    fn values_sent(&self) -> usize {
        0
    }

    fn engine_silence(&self) -> Option<Duration> {
        None
    }

    fn reports_every_step(&self) -> bool {
        true
    }

    fn prefill_pending(&self) -> Option<u64> {
        None
    }

    fn dp_rank_count(&self) -> Option<u32> {
        Some(if self.is_placeholder { 0 } else { 1 })
    }
}

fn ready_decode_worker(url: &str, window: u16) -> Arc<dyn Worker> {
    use smg_worker::worker::WorkerType;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    Arc::new(
        BasicWorkerBuilder::new(url)
            .status(WorkerStatus::Ready)
            .worker_type(WorkerType::Decode)
            .label("max_running_requests", window.to_string())
            .build(),
    )
}

#[test]
fn auto_bound_tightens_on_long_context_decode_kv_overload() {
    use std::time::Instant;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut config = RouterConfig {
                disable_load_monitoring: true,
                ..RouterConfig::default()
            };
            config.health_check.disable_health_check = true;
            let ctx = Arc::new(
                AppContext::from_config(config, 30, None, None)
                    .await
                    .expect("app context"),
            );
            let bucket = Arc::clone(ctx.rate_limiter.as_ref().expect("rate limiter"));
            let monitor = ctx.worker_monitor.as_ref().expect("worker monitor");

            let workers: Vec<Arc<dyn Worker>> = (0..16)
                .map(|i| {
                    let w = ready_decode_worker(&format!("http://d{i}:8000"), 320);
                    ctx.worker_registry.register(Arc::clone(&w)).expect("reg");
                    w
                })
                .collect();
            monitor.start_event_loop();

            wait_for_tokens(&bucket, 4608.0).await;
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "4608");

            let now = Instant::now();
            let overload = TestKvRecord {
                running: 5,
                waiting: 53,
                token_usage: 0.98,
                active_token_usage: Some(0.95),
                max_running_requests: 320,
                max_total_num_tokens: 100_000,
                is_placeholder: false,
            };
            for w in &workers {
                monitor.apply_pushed_load(w, 0, &overload, now);
            }
            monitor.flush_pushed_for_test();
            assert!(
                monitor
                    .load_snapshot()
                    .report_or_kept_for_worker(&workers[0])
                    .is_some(),
                "pushed load must reach LoadSnapshot"
            );

            wait_for_tokens(&bucket, 64.0).await;
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "64");

            let held: Vec<_> = (0..64)
                .map(|_| TokenPermit::try_acquire(Arc::clone(&bucket), 1.0).expect("permit"))
                .collect();
            let app = echo_app(test_app_state(Arc::clone(&bucket), None));
            let shed = app
                .oneshot(echo_request(Body::from("excess")))
                .await
                .unwrap();
            assert_eq!(shed.status(), StatusCode::TOO_MANY_REQUESTS);
            drop(held);
            monitor.stop().await;
        });
    });
}

async fn settle_tasks() {
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
}

fn kv_loads_map(
    count: usize,
    running: i32,
    token_usage: f64,
    active_token_usage: Option<f64>,
    is_placeholder: bool,
    max_total_num_tokens: i32,
) -> std::collections::HashMap<String, smg_worker::worker::WorkerLoadResponse> {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    (0..count)
        .map(|i| {
            (
                format!("http://d{i}:8000"),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        is_placeholder,
                        num_running_reqs: running,
                        max_total_num_tokens,
                        token_usage,
                        active_token_usage,
                        max_running_requests: 320,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            )
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn auto_bound_kv_hysteresis_holds_deadband_and_recovers_smoothly() {
    use smg_worker::load::state::TestFeed;

    let registry = Arc::new(WorkerRegistry::new());
    for i in 0..16 {
        registry
            .register(ready_decode_worker(&format!("http://d{i}:8000"), 320))
            .expect("register");
    }
    let bucket = Arc::new(TokenBucket::new(65_536, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 65_536);
    let feed = TestFeed::attached_to(|loads| {
        bound.watch_workers(Arc::clone(&registry), loads);
    });
    assert_eq!(bucket.available_tokens(), 4608.0);

    // First high-KV spike engages immediately with 0 ms delay: 160 * 750 / 950 = 126.
    feed.publish(&kv_loads_map(16, 10, 0.98, Some(0.95), false, 100_000));
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 126.0);

    // Deeper overload steps down smoothly via midpoint: target = 96 * 750 / 960 = 75 -> (126+75)/2 = 100.
    feed.publish(&kv_loads_map(16, 6, 0.98, Some(0.96), false, 100_000));
    tokio::time::advance(Duration::from_millis(500)).await;
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 100.0);

    // Deadband [0.65, 0.80) holds steady without oscillation.
    for kv in [0.78, 0.65, 0.79, 0.70] {
        feed.publish(&kv_loads_map(16, 6, kv, Some(kv), false, 100_000));
        tokio::time::advance(Duration::from_millis(500)).await;
        settle_tasks().await;
        assert_eq!(
            bucket.available_tokens(),
            100.0,
            "deadband kv={kv} must hold steady"
        );
    }

    // Below low-water (0.65) steps up smoothly by +20% per tick (100 -> 120 -> 144).
    feed.publish(&kv_loads_map(16, 4, 0.50, Some(0.50), false, 100_000));
    tokio::time::advance(Duration::from_millis(500)).await;
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 120.0);

    feed.publish(&kv_loads_map(16, 4, 0.50, Some(0.50), false, 100_000));
    tokio::time::advance(Duration::from_millis(500)).await;
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 144.0);

    // Silent idle recovery (one idle snapshot, no further pushes) ramps cleanly back to 4608.
    feed.publish(&kv_loads_map(16, 0, 0.90, Some(0.0), false, 100_000));
    let mut prev = 144.0;
    for _ in 0..30 {
        tokio::time::advance(Duration::from_millis(500)).await;
        settle_tasks().await;
        let cur = bucket.available_tokens();
        assert!(cur >= prev, "recovery must be monotonic: {cur} < {prev}");
        prev = cur;
        if cur == 4608.0 {
            break;
        }
    }
    assert_eq!(bucket.available_tokens(), 4608.0);
}

#[tokio::test(start_paused = true)]
async fn auto_bound_kv_floor_protects_zero_running_small_window_and_multi_gateway() {
    use smg_worker::load::state::TestFeed;

    let registry = Arc::new(WorkerRegistry::new());
    for i in 0..16 {
        registry
            .register(ready_decode_worker(&format!("http://d{i}:8000"), 320))
            .expect("register");
    }
    let bucket = Arc::new(TokenBucket::new(65_536, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 65_536);
    let feed = TestFeed::attached_to(|loads| {
        bound.watch_workers(Arc::clone(&registry), loads);
    });

    feed.publish(&kv_loads_map(16, 0, 1.0, Some(1.0), false, 100_000));
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 64.0, "floor must be workers * 4");

    bound.set_gateways(NonZeroU32::new(4).unwrap());
    assert_eq!(bucket.available_tokens(), 16.0);
    bound.set_gateways(NonZeroU32::new(100).unwrap());
    assert_eq!(bucket.available_tokens(), 1.0);

    let small_reg = Arc::new(WorkerRegistry::new());
    small_reg
        .register(ready_decode_worker("http://d0:8000", 2))
        .expect("register small");
    let small_bucket = Arc::new(TokenBucket::new(4096, 0));
    let small_bound = AutoAdmissionBound::new(Arc::clone(&small_bucket), 4096);
    let small_feed = TestFeed::attached_to(|loads| {
        small_bound.watch_workers(Arc::clone(&small_reg), loads);
    });
    assert_eq!(small_bucket.available_tokens(), 1.0);

    small_feed.publish(&kv_loads_map(1, 0, 1.0, Some(1.0), false, 100_000));
    settle_tasks().await;
    assert_eq!(
        small_bucket.available_tokens(),
        1.0,
        "KV floor must never widen above the static slot bound"
    );
}

#[tokio::test(start_paused = true)]
async fn auto_bound_preserves_slot_bound_on_missing_idle_prefix_or_low_kv() {
    use smg_worker::load::state::TestFeed;

    let registry = Arc::new(WorkerRegistry::new());
    for i in 0..16 {
        registry
            .register(ready_decode_worker(&format!("http://d{i}:8000"), 320))
            .expect("register");
    }
    let bucket = Arc::new(TokenBucket::new(65_536, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 65_536);
    let feed = TestFeed::attached_to(|loads| {
        bound.watch_workers(Arc::clone(&registry), loads);
    });
    assert_eq!(bucket.available_tokens(), 4608.0);

    // Unmeasured bare reports, placeholders, idle retained prefix cache, and sub-threshold KV
    // must all leave the exact #15141 slot bound untouched.
    for (label, loads) in [
        ("unmeasured", kv_loads_map(16, 0, 0.0, None, false, 0)),
        (
            "placeholder",
            kv_loads_map(16, 5, 0.99, Some(0.99), true, 100_000),
        ),
        (
            "idle_prefix_cache",
            kv_loads_map(16, 0, 0.95, None, false, 100_000),
        ),
        (
            "low_kv_0.64",
            kv_loads_map(16, 20, 0.64, Some(0.64), false, 100_000),
        ),
        (
            "sub_high_water_0.79",
            kv_loads_map(16, 20, 0.79, Some(0.79), false, 100_000),
        ),
    ] {
        feed.publish(&loads);
        tokio::time::advance(Duration::from_millis(500)).await;
        settle_tasks().await;
        assert_eq!(
            bucket.available_tokens(),
            4608.0,
            "case `{label}` must preserve slot bound"
        );
    }

    // Tightening then losing KV telemetry must revert cleanly to the slot bound.
    feed.publish(&kv_loads_map(16, 5, 0.98, Some(0.95), false, 100_000));
    tokio::time::advance(Duration::from_millis(500)).await;
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 64.0);

    feed.publish(&kv_loads_map(16, 0, 0.0, None, false, 0));
    tokio::time::advance(Duration::from_millis(500)).await;
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 4608.0);
}

#[test]
fn explicit_max_concurrent_requests_ignores_kv_overload() {
    use std::time::Instant;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut config = RouterConfig {
                max_concurrent_requests: 50,
                disable_load_monitoring: true,
                ..RouterConfig::default()
            };
            config.health_check.disable_health_check = true;
            let ctx = AppContext::from_config(config, 30, None, None)
                .await
                .expect("fixed context");
            assert!(ctx.auto_bound.is_none());
            let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");
            let monitor = ctx.worker_monitor.as_ref().expect("worker monitor");

            let workers: Vec<Arc<dyn Worker>> = (0..16)
                .map(|i| {
                    let w = ready_decode_worker(&format!("http://d{i}:8000"), 320);
                    ctx.worker_registry.register(Arc::clone(&w)).expect("reg");
                    w
                })
                .collect();
            monitor.start_event_loop();

            let now = Instant::now();
            let overload = TestKvRecord {
                running: 5,
                waiting: 53,
                token_usage: 0.98,
                active_token_usage: Some(0.95),
                max_running_requests: 320,
                max_total_num_tokens: 100_000,
                is_placeholder: false,
            };
            for w in &workers {
                monitor.apply_pushed_load(w, 0, &overload, now);
            }
            monitor.flush_pushed_for_test();
            assert!(monitor
                .load_snapshot()
                .report_or_kept_for_worker(&workers[0])
                .is_some());
            settle_tasks().await;

            assert_eq!(bucket.available_tokens(), 50.0);
            assert_metric_line(&handle.render(), "smg_admission_inflight_limit", "50");
            monitor.stop().await;
        });
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_bound_stale_kv_scan_does_not_overwrite_newer_multi_model_fallback() {
    use std::{any::Any, sync::mpsc as std_mpsc};

    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{BasicWorker, ConnectionMode, WorkerMetadata},
            error::WorkerResult,
        },
        load::state::TestFeed,
        worker::WorkerType,
    };

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    type WindowHook = Box<dyn FnOnce() + Send>;

    struct HookWorker {
        inner: BasicWorker,
        hook: Arc<Mutex<Option<WindowHook>>>,
    }

    impl std::fmt::Debug for HookWorker {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("HookWorker").finish_non_exhaustive()
        }
    }

    #[async_trait::async_trait]
    impl Worker for HookWorker {
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn max_running_requests(&self) -> Option<u16> {
            let f = self.hook.lock().take();
            if let Some(f) = f {
                f();
            }
            self.inner.max_running_requests()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    let hook: Arc<Mutex<Option<WindowHook>>> = Arc::new(Mutex::new(None));
    let a1: Arc<dyn Worker> = Arc::new(HookWorker {
        inner: BasicWorkerBuilder::new("http://d0:8000")
            .status(WorkerStatus::Ready)
            .worker_type(WorkerType::Decode)
            .model(ModelCard::new("model-a"))
            .label("max_running_requests", "100")
            .build(),
        hook: Arc::clone(&hook),
    });
    let b1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://b0:8000")
            .status(WorkerStatus::Ready)
            .worker_type(WorkerType::Decode)
            .model(ModelCard::new("model-b"))
            .label("max_running_requests", "100")
            .build(),
    );

    let registry = Arc::new(WorkerRegistry::new());
    registry.register(a1).expect("register a1");
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    let feed = TestFeed::attached_to(|loads| {
        bound.watch_workers(Arc::clone(&registry), loads);
    });
    assert_eq!(bucket.available_tokens(), 90.0);

    let (entered_tx, entered_rx) = oneshot::channel();
    let (proceed_tx, proceed_rx) = std_mpsc::channel();
    *hook.lock() = Some(Box::new(move || {
        let _ = entered_tx.send(());
        tokio::task::block_in_place(|| {
            let _ = proceed_rx.recv();
        });
    }));

    feed.publish(&kv_loads_map(1, 5, 0.98, Some(0.95), false, 100_000));
    entered_rx.await.expect("kv scan entered hook");
    registry.register(b1).expect("register b1");
    wait_for_tokens(&bucket, 4096.0).await;
    proceed_tx.send(()).expect("release kv scan");

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        bucket.available_tokens(),
        4096.0,
        "stale single-model KV scan must not overwrite newer multi-model host fallback"
    );
}

#[tokio::test(start_paused = true)]
async fn auto_bound_reenabling_after_pool_split_or_hold_reapplies_kv_overload() {
    use smg_worker::load::state::TestFeed;

    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(ready_decode_worker("http://d0:8000", 100))
        .expect("register d0");
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    let feed = TestFeed::attached_to(|loads| {
        bound.watch_workers(Arc::clone(&registry), loads);
    });
    assert_eq!(bucket.available_tokens(), 90.0);

    feed.publish(&kv_loads_map(1, 5, 0.98, Some(0.95), false, 100_000));
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 4.0);

    // Pool split -> rejoin without a second load report must keep KV bound (4), not slot (90).
    bound.set_spec(false, true);
    assert_eq!(bucket.available_tokens(), 4096.0);
    bound.set_spec(false, false);
    assert_eq!(
        bucket.available_tokens(),
        4.0,
        "rejoining single pool must re-evaluate current KV snapshot without a new report"
    );

    // Holding scheduler -> release without a second load report must also restore KV bound (4).
    bound.set_spec(true, false);
    assert!(bucket.is_bypassed());
    bound.set_spec(false, false);
    assert!(!bucket.is_bypassed());
    assert_eq!(
        bucket.available_tokens(),
        4.0,
        "leaving holding scheduler must re-evaluate current KV snapshot without a new report"
    );
}

#[test]
fn auto_bound_logs_kv_bound_and_uses_debug_for_per_tick_kv_steps() {
    use smg_worker::load::state::TestFeed;
    use tracing_subscriber::{filter::LevelFilter, Layer as _};

    let run = |level: LevelFilter| -> String {
        let cap = Capture::default();
        let _sub = test_subscriber(
            tracing_subscriber::fmt::layer()
                .without_time()
                .with_ansi(false)
                .with_target(false)
                .with_writer(cap.clone())
                .with_filter(level),
        );
        let rt = tokio::runtime::Builder::new_current_thread()
            .start_paused(true)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let registry = Arc::new(WorkerRegistry::new());
            for i in 0..16 {
                registry
                    .register(ready_decode_worker(&format!("http://d{i}:8000"), 320))
                    .expect("register");
            }
            let bucket = Arc::new(TokenBucket::new(65_536, 0));
            let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 65_536);
            let feed = TestFeed::attached_to(|loads| {
                bound.watch_workers(Arc::clone(&registry), loads);
            });

            feed.publish(&kv_loads_map(16, 10, 0.98, Some(0.95), false, 100_000));
            settle_tasks().await;
            assert_eq!(bucket.available_tokens(), 126.0);

            feed.publish(&kv_loads_map(16, 6, 0.98, Some(0.96), false, 100_000));
            tokio::time::advance(Duration::from_millis(500)).await;
            settle_tasks().await;
            assert_eq!(bucket.available_tokens(), 100.0);

            feed.publish(&kv_loads_map(16, 0, 0.90, Some(0.0), false, 100_000));
            for _ in 0..30 {
                tokio::time::advance(Duration::from_millis(500)).await;
                settle_tasks().await;
                if bucket.available_tokens() == 4608.0 {
                    break;
                }
            }
            assert_eq!(bucket.available_tokens(), 4608.0);
        });
        cap.text()
    };

    let info_text = run(LevelFilter::INFO);
    let debug_text = run(LevelFilter::DEBUG);
    let info_lines: Vec<&str> = info_text
        .lines()
        .filter(|l| l.contains("Admission bound updated"))
        .collect();
    assert!(
        info_lines
            .iter()
            .any(|l| l.contains("new=126") && l.contains("kv_bound=Some(126)")),
        "engage must log kv_bound at INFO; got:\n{info_text}"
    );
    assert!(
        info_lines
            .iter()
            .any(|l| l.contains("new=4608") && l.contains("kv_bound=None")),
        "release must log kv_bound=None at INFO; got:\n{info_text}"
    );
    assert!(
        !info_lines.iter().any(|l| l.contains("new=100")),
        "per-tick KV steps must not log at INFO; got:\n{info_text}"
    );
    assert!(
        debug_text
            .lines()
            .any(|l| l.contains("new=100") && l.contains("kv_bound=Some(100)")),
        "per-tick KV steps must log kv_bound at DEBUG; got:\n{debug_text}"
    );
}

#[tokio::test(start_paused = true)]
async fn auto_bound_mixed_fleet_hot_worker_and_idle_legacy_or_zero_scrape_preserves_slot_bound() {
    use std::collections::HashMap;

    use smg_worker::{
        load::state::TestFeed,
        worker::{LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    let registry = Arc::new(WorkerRegistry::new());
    for i in 0..16 {
        registry
            .register(ready_decode_worker(&format!("http://d{i}:8000"), 320))
            .expect("register");
    }
    let bucket = Arc::new(TokenBucket::new(65_536, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 65_536);
    let feed = TestFeed::attached_to(|loads| {
        bound.watch_workers(Arc::clone(&registry), loads);
    });
    assert_eq!(bucket.available_tokens(), 4608.0);

    let mixed_legacy = || -> HashMap<String, WorkerLoadResponse> {
        let mut m = kv_loads_map(16, 0, 0.95, None, false, 100_000);
        for rep in m.values_mut() {
            rep.loads[0].num_used_tokens = 95_000;
        }
        m.get_mut("http://d0:8000").unwrap().loads[0] = SchedulerLoadSnapshot {
            num_running_reqs: 10,
            num_used_tokens: 95_000,
            max_total_num_tokens: 100_000,
            token_usage: 0.98,
            active_token_usage: Some(0.95),
            max_running_requests: 320,
            ..Default::default()
        };
        m
    };
    feed.publish(&mixed_legacy());
    settle_tasks().await;
    assert_eq!(
        bucket.available_tokens(),
        4608.0,
        "1 hot worker with 15 idle legacy workers must not collapse to the KV floor"
    );

    // After tightening on full overload, 15 draining to idle legacy must trigger recovery.
    feed.publish(&kv_loads_map(16, 10, 0.95, None, false, 100_000));
    tokio::time::advance(Duration::from_millis(500)).await;
    settle_tasks().await;
    assert_eq!(bucket.available_tokens(), 126.0);

    feed.publish(&mixed_legacy());
    tokio::time::advance(Duration::from_millis(500)).await;
    settle_tasks().await;
    assert_eq!(
        bucket.available_tokens(),
        151.0,
        "draining 15 legacy workers to idle prefix cache must recover (+20%)"
    );

    // Two 100-slot scraped workers: (1 running, 0%) + (20 running, 90%) -> 45% mean, no tighten.
    let scrape_reg = Arc::new(WorkerRegistry::new());
    scrape_reg
        .register(ready_decode_worker("http://s0:8000", 100))
        .expect("s0");
    scrape_reg
        .register(ready_decode_worker("http://s1:8000", 100))
        .expect("s1");
    let scrape_bucket = Arc::new(TokenBucket::new(4096, 0));
    let scrape_bound = AutoAdmissionBound::new(Arc::clone(&scrape_bucket), 4096);
    let scrape_feed = TestFeed::attached_to(|loads| {
        scrape_bound.watch_workers(Arc::clone(&scrape_reg), loads);
    });
    assert_eq!(scrape_bucket.available_tokens(), 180.0);
    let scrapes = HashMap::from([
        (
            "http://s0:8000".to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                dp_rank_count_unverified: true,
                source: LoadReportSource::Scrape,
                loads: vec![SchedulerLoadSnapshot {
                    num_running_reqs: 1,
                    token_usage: 0.0,
                    ..Default::default()
                }],
                ..Default::default()
            },
        ),
        (
            "http://s1:8000".to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                dp_rank_count_unverified: true,
                source: LoadReportSource::Scrape,
                loads: vec![SchedulerLoadSnapshot {
                    num_running_reqs: 20,
                    token_usage: 0.90,
                    ..Default::default()
                }],
                ..Default::default()
            },
        ),
    ]);
    scrape_feed.publish(&scrapes);
    settle_tasks().await;
    assert_eq!(
        scrape_bucket.available_tokens(),
        180.0,
        "measured 0% scrape with running request must keep 45% mean and 180 permits"
    );
}

#[tokio::test]
async fn auto_bound_partial_dp_push_preserves_advertised_width_into_complete_report() {
    use std::time::Instant;

    use smg_worker::worker::{LoadRecord, LoadTelemetry, SchedulerLoadSnapshot};

    struct PartialDpRecord {
        running: i32,
        dp_rank_count: u32,
    }
    impl LoadRecord for PartialDpRecord {
        fn age(&self) -> Duration {
            Duration::ZERO
        }
        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::TOTAL_TOKENS
        }
        fn fields(&self) -> SchedulerLoadSnapshot {
            SchedulerLoadSnapshot {
                num_running_reqs: self.running,
                num_total_reqs: self.running,
                max_total_num_tokens: 100_000,
                token_usage: 0.98,
                active_token_usage: Some(0.95),
                max_running_requests: 100,
                ..Default::default()
            }
        }
        fn values_sent(&self) -> usize {
            0
        }
        fn engine_silence(&self) -> Option<Duration> {
            None
        }
        fn reports_every_step(&self) -> bool {
            true
        }
        fn prefill_pending(&self) -> Option<u64> {
            None
        }
        fn dp_rank_count(&self) -> Option<u32> {
            Some(self.dp_rank_count)
        }
    }

    let mut config = RouterConfig {
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = AppContext::from_config(config, 30, None, None)
        .await
        .expect("app context");
    let bucket = Arc::clone(ctx.rate_limiter.as_ref().expect("rate limiter"));
    let monitor = ctx.worker_monitor.as_ref().expect("worker monitor");
    let w = ready_decode_worker("grpc://dp2-gw.invalid:50051", 100);
    ctx.worker_registry.register(Arc::clone(&w)).expect("reg");
    monitor.start_event_loop();
    wait_for_tokens(&bucket, 90.0).await;

    let rec = PartialDpRecord {
        running: 19,
        dp_rank_count: 2,
    };
    let now = Instant::now();
    monitor.apply_pushed_load(&w, 0, &rec, now);
    monitor.flush_pushed_for_test();
    let deadline = Instant::now() + Duration::from_secs(2);
    while bucket.available_tokens() == 90.0 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        bucket.available_tokens(),
        30.0,
        "1/2 partial push advertising 2 ranks must extrapolate 38 running -> 30 permits"
    );

    monitor.apply_pushed_load(&w, 1, &rec, now);
    monitor.flush_pushed_for_test();
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(
        bucket.available_tokens(),
        30.0,
        "2/2 complete push must hold 30 permits without getting stuck at 15"
    );
    monitor.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_bound_stale_window_or_spec_scan_does_not_erase_newer_kv_overload() {
    use std::{
        any::Any,
        collections::HashMap,
        sync::{
            atomic::{AtomicUsize, Ordering as AtomicOrdering},
            mpsc as std_mpsc,
        },
    };

    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{BasicWorker, ConnectionMode, WorkerMetadata},
            error::WorkerResult,
        },
        load::state::TestFeed,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
    };

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    type WindowHook = Box<dyn FnOnce() + Send>;

    struct CountingHookWorker {
        inner: BasicWorker,
        calls: Arc<AtomicUsize>,
        skip: Arc<AtomicUsize>,
        hook: Arc<Mutex<Option<WindowHook>>>,
    }

    impl std::fmt::Debug for CountingHookWorker {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CountingHookWorker").finish_non_exhaustive()
        }
    }

    #[async_trait::async_trait]
    impl Worker for CountingHookWorker {
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn max_running_requests(&self) -> Option<u16> {
            self.calls.fetch_add(1, AtomicOrdering::SeqCst);
            let run = self
                .skip
                .try_update(AtomicOrdering::SeqCst, AtomicOrdering::SeqCst, |v| {
                    v.checked_sub(1)
                })
                .is_err();
            if run {
                let f = self.hook.lock().take();
                if let Some(f) = f {
                    f();
                }
            }
            self.inner.max_running_requests()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    let mk_hook_worker = |url: &str| {
        let calls = Arc::new(AtomicUsize::new(0));
        let skip = Arc::new(AtomicUsize::new(0));
        let hook: Arc<Mutex<Option<WindowHook>>> = Arc::new(Mutex::new(None));
        let worker: Arc<dyn Worker> = Arc::new(CountingHookWorker {
            inner: BasicWorkerBuilder::new(url)
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Decode)
                .model(ModelCard::new("model-a"))
                .label("max_running_requests", "100")
                .build(),
            calls: Arc::clone(&calls),
            skip: Arc::clone(&skip),
            hook: Arc::clone(&hook),
        });
        (worker, calls, skip, hook)
    };
    let overload_rep = || WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: 5,
            max_total_num_tokens: 100_000,
            token_usage: 0.98,
            active_token_usage: Some(0.95),
            max_running_requests: 100,
            ..Default::default()
        }],
        ..Default::default()
    };

    // Part A: stale on_windows callback must not erase a newer KV overload.
    let (d0, _calls, skip, hook) = mk_hook_worker("http://d0:8000");
    let d1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://d1:8000")
            .status(WorkerStatus::Ready)
            .worker_type(WorkerType::Decode)
            .model(ModelCard::new("model-a"))
            .label("max_running_requests", "100")
            .build(),
    );
    let reg = Arc::new(WorkerRegistry::new());
    reg.register(d0).expect("reg d0");
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    let feed = TestFeed::attached_to(|loads| {
        bound.watch_workers(Arc::clone(&reg), loads);
    });
    assert_eq!(bucket.available_tokens(), 90.0);

    let (entered_tx, entered_rx) = oneshot::channel();
    let (proceed_tx, proceed_rx) = std_mpsc::channel();
    skip.store(1, AtomicOrdering::SeqCst);
    *hook.lock() = Some(Box::new(move || {
        let _ = entered_tx.send(());
        tokio::task::block_in_place(|| {
            let _ = proceed_rx.recv();
        });
    }));
    reg.register(d1).expect("reg d1");
    entered_rx.await.expect("on_windows entered hook");
    feed.publish(&HashMap::from([
        ("http://d0:8000".to_owned(), overload_rep()),
        ("http://d1:8000".to_owned(), overload_rep()),
    ]));
    wait_for_tokens(&bucket, 8.0).await;
    proceed_tx.send(()).expect("release on_windows");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        bucket.available_tokens(),
        8.0,
        "stale on_windows scan must not erase newer KV overload"
    );

    // Part B: stale set_spec re-enable scan must not erase a newer KV overload.
    let (s0, s_calls, s_skip, s_hook) = mk_hook_worker("http://s0:8000");
    let s_reg = Arc::new(WorkerRegistry::new());
    s_reg.register(s0).expect("reg s0");
    let s_bucket = Arc::new(TokenBucket::new(4096, 0));
    let s_bound = AutoAdmissionBound::new(Arc::clone(&s_bucket), 4096);
    let s_feed = TestFeed::attached_to(|loads| {
        s_bound.watch_workers(Arc::clone(&s_reg), loads);
    });
    assert_eq!(s_bucket.available_tokens(), 90.0);
    s_bound.set_spec(false, true);
    assert_eq!(s_bucket.available_tokens(), 4096.0);

    let (s_entered_tx, s_entered_rx) = oneshot::channel();
    let (s_proceed_tx, s_proceed_rx) = std_mpsc::channel();
    s_calls.store(0, AtomicOrdering::SeqCst);
    s_skip.store(0, AtomicOrdering::SeqCst);
    *s_hook.lock() = Some(Box::new(move || {
        let _ = s_entered_tx.send(());
        let _ = s_proceed_rx.recv();
    }));
    let b_clone = Arc::clone(&s_bound);
    let spec_thread = std::thread::spawn(move || b_clone.set_spec(false, false));
    s_entered_rx.await.expect("set_spec entered hook");
    s_feed.publish(&HashMap::from([(
        "http://s0:8000".to_owned(),
        overload_rep(),
    )]));
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while s_calls.load(AtomicOrdering::SeqCst) < 2 && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    s_proceed_tx.send(()).expect("release set_spec");
    tokio::task::spawn_blocking(move || spec_thread.join().expect("spec thread"))
        .await
        .expect("join");
    assert_eq!(
        s_bucket.available_tokens(),
        4.0,
        "stale set_spec re-enable scan must not lose newer KV overload"
    );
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

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks queued requests in background tasks while asserting shedding"
)]
async fn auto_bound_default_queue_sheds_past_ten_waiters() {
    let app_state_for = |ctx: &Arc<AppContext>, queue: Option<Arc<AdmissionQueue>>| {
        Arc::new(AppState {
            secret_sources: Default::default(),
            secrets: None,
            router: Arc::new(Gateway::new(ctx.worker_registry.clone())),
            probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
            context: Arc::clone(ctx),
            admission_queue: queue,
            gateway: None,
            mesh_handler: None,
            mesh_adapters: None,
        })
    };

    let mut config = RouterConfig::default();
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    ctx.worker_registry
        .register(ready_window_worker("http://w1:8000", Some(10)))
        .expect("register");
    let bucket = ctx.rate_limiter.as_ref().expect("rate limiter");
    wait_for_tokens(bucket, 9.0).await;

    let queue = AdmissionQueue::for_config(&ctx.router_config, ctx.rate_limiter.is_some())
        .expect("auto-bound default queue");
    assert_eq!(queue.slots.available_permits(), 10);
    let app = echo_app(app_state_for(&ctx, Some(Arc::clone(&queue))));
    let held: Vec<_> = (0..9)
        .map(|_| TokenPermit::try_acquire(Arc::clone(bucket), 1.0).expect("auto-bound permit"))
        .collect();
    assert!(TokenPermit::try_acquire(Arc::clone(bucket), 1.0).is_err());

    let mut waiters = Vec::with_capacity(10);
    for i in 0..10 {
        let task = tokio::spawn(
            app.clone()
                .oneshot(echo_request(Body::from(format!("w{i}")))),
        );
        tokio::time::timeout(
            Duration::from_secs(1),
            wait_for_bucket_waiters(bucket, i + 1),
        )
        .await
        .unwrap_or_else(|_| panic!("waiter {i} did not enter the bucket wait queue"));
        waiters.push(task);
    }

    let overflow = tokio::time::timeout(
        Duration::from_millis(200),
        app.clone().oneshot(echo_request(Body::from("overflow"))),
    )
    .await
    .expect("11th waiter past auto-bound default queue must shed immediately, not park")
    .unwrap();
    assert_eq!(overflow.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        overflow.headers().get(RETRY_AFTER).unwrap(),
        &HeaderValue::from(SHED_RETRY_AFTER_SECS)
    );

    drop(held);
    for (i, waiter) in waiters.into_iter().enumerate() {
        let resp = waiter.await.unwrap().unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "waiter {i}");
    }
    wait_for_slots(&queue, 10).await;

    let mut zero_cfg = RouterConfig {
        queue_size: Some(0),
        ..RouterConfig::default()
    };
    zero_cfg.health_check.disable_health_check = true;
    let zero_ctx = Arc::new(
        AppContext::from_config(zero_cfg, 30, None, None)
            .await
            .expect("zero-queue context"),
    );
    zero_ctx
        .worker_registry
        .register(ready_window_worker("http://w1:8000", Some(10)))
        .expect("register");
    let zero_bucket = zero_ctx.rate_limiter.as_ref().expect("rate limiter");
    wait_for_tokens(zero_bucket, 9.0).await;
    let zero_held: Vec<_> = (0..9)
        .map(|_| TokenPermit::try_acquire(Arc::clone(zero_bucket), 1.0).expect("permit"))
        .collect();
    let zero_queue =
        AdmissionQueue::for_config(&zero_ctx.router_config, zero_ctx.rate_limiter.is_some());
    assert!(zero_queue.is_none());
    let zero_app = echo_app(app_state_for(&zero_ctx, zero_queue));
    let rejected = zero_app
        .oneshot(echo_request(Body::from("immediate-shed")))
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    drop(zero_held);

    let explicit_100 = RouterConfig {
        queue_size: Some(100),
        ..RouterConfig::default()
    };
    let q100 = AdmissionQueue::for_config(&explicit_100, true).expect("explicit 100 queue");
    assert_eq!(q100.slots.available_permits(), 100);

    let fixed_bound = RouterConfig {
        max_concurrent_requests: 500,
        ..RouterConfig::default()
    };
    let q_fixed = AdmissionQueue::for_config(&fixed_bound, true).expect("fixed-bound queue");
    assert_eq!(q_fixed.slots.available_permits(), 100);

    let disabled = RouterConfig {
        max_concurrent_requests: 0,
        ..RouterConfig::default()
    };
    assert!(AdmissionQueue::for_config(&disabled, false).is_none());
}

fn info_log_capture() -> (Capture, TestSubscriber) {
    use tracing_subscriber::{filter::LevelFilter, Layer as _};

    let capture = Capture::default();
    let subscriber = test_subscriber(
        tracing_subscriber::fmt::layer()
            .without_time()
            .with_ansi(false)
            .with_target(false)
            .with_writer(capture.clone())
            .with_filter(LevelFilter::INFO),
    );
    (capture, subscriber)
}

async fn start_logged(
    mut config: RouterConfig,
    capture: &Capture,
) -> (Arc<AppState>, Router, String) {
    use crate::{middleware::AuthConfig, server::build_app};

    config.health_check.disable_health_check = true;
    let start = capture.text().len();
    let context = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let admission_queue =
        AdmissionQueue::for_config(&context.router_config, context.rate_limiter.is_some());
    let state = Arc::new(AppState {
        secret_sources: Default::default(),
        secrets: None,
        router: Arc::new(Gateway::new(context.worker_registry.clone())),
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context,
        admission_queue,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
    });
    let app = build_app(
        Arc::clone(&state),
        AuthConfig::new(None),
        AuthConfig::new(None),
        None,
        1024,
        vec![],
        vec![],
    )
    .expect("app");
    (state, app, capture.text()[start..].to_owned())
}

async fn assert_chat_validation_rejection(response: Response) {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], "missing_required_parameter");
}

#[test]
fn admission_queue_log_emits_only_in_legacy_mode() {
    let (capture, _subscriber) = info_log_capture();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let (_, _, prio_zero) = start_logged(
            RouterConfig {
                priority_scheduler_enabled: true,
                queue_size: Some(0),
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        assert!(
            !prio_zero.contains("Admission queue"),
            "priority mode with queue_size=0 must not log legacy queue state; got:\n{prio_zero}"
        );

        let (_, _, prio_default) = start_logged(
            RouterConfig {
                priority_scheduler_enabled: true,
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        assert!(
            !prio_default.contains("Admission queue"),
            "priority mode must not log legacy queue state; got:\n{prio_default}"
        );

        let (_, _, fallback_default) = start_logged(
            RouterConfig {
                priority_scheduler_enabled: true,
                priority_scheduler_config: Some("/nonexistent/priority-scheduler.yaml".to_owned()),
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        assert!(
            fallback_default.contains("Admission queue enabled (size: 100, timeout: 60s)"),
            "scheduler fallback must log legacy queue size; got:\n{fallback_default}"
        );

        let (_, _, fallback_zero) = start_logged(
            RouterConfig {
                priority_scheduler_enabled: true,
                queue_size: Some(0),
                priority_scheduler_config: Some("/nonexistent/priority-scheduler.yaml".to_owned()),
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        assert!(
            fallback_zero.contains("Admission queue disabled (queue_size = 0)"),
            "scheduler fallback with queue_size=0 must log disabled queue; got:\n{fallback_zero}"
        );

        let (_, _, legacy_default) = start_logged(RouterConfig::default(), &capture).await;
        assert!(
            legacy_default.contains("Admission queue enabled (size: 10, timeout: 60s)"),
            "legacy auto-bound must log size 10; got:\n{legacy_default}"
        );

        let (_, _, legacy_zero) = start_logged(
            RouterConfig {
                queue_size: Some(0),
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        assert!(
            legacy_zero.contains("Admission queue disabled (queue_size = 0)"),
            "legacy queue_size=0 must log disabled queue; got:\n{legacy_zero}"
        );

        let (_, _, disabled) = start_logged(
            RouterConfig {
                max_concurrent_requests: 0,
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        assert!(
            !disabled.contains("Admission queue"),
            "disabled admission control must not log queue state; got:\n{disabled}"
        );
    });
}

#[test]
fn admission_queue_log_skips_when_scheduler_fully_bypasses_outer_gate() {
    let chat_request = || {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .expect("chat request")
    };

    let (capture, _subscriber) = info_log_capture();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let (bypassed_state, bypassed_app, bypassed_log) = start_logged(
            RouterConfig {
                grand_central: true,
                policy_spec: Some(holding_spec(30_000, false)),
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        let bucket = bypassed_state
            .context
            .rate_limiter
            .as_ref()
            .expect("rate limiter retained for reloads");
        assert!(bucket.is_fully_bypassed());
        let queue = bypassed_state
            .admission_queue
            .as_ref()
            .expect("admission queue retained for reloads");
        assert_eq!(queue.slots.available_permits(), 10);
        assert!(
            bypassed_log.contains(
                "Admission bound disabled for all traffic while a policy spec scheduler holds requests"
            ),
            "expected scheduler-bypass startup log; got:\n{bypassed_log}"
        );
        assert!(
            !bypassed_log.contains("Admission queue"),
            "fully bypassed outer gate must not log an active admission queue; got:\n{bypassed_log}"
        );

        let drained = bucket.available_tokens();
        let drained_permit =
            TokenPermit::try_acquire(Arc::clone(bucket), drained).expect("drain bucket");
        let passthrough = tokio::time::timeout(
            Duration::from_secs(2),
            bypassed_app.clone().oneshot(chat_request()),
        )
        .await
        .expect(
            "a fully bypassed gate must pass the request through, not park it in the retained queue",
        )
        .expect("bypassed response");
        assert_eq!(queue.slots.available_permits(), 10);
        drop(drained_permit);

        assert!(bucket.set_bound(1, Some(false)));
        let held = TokenPermit::try_acquire(Arc::clone(bucket), 1.0).expect("hold single permit");
        let mut parked = Box::pin(bypassed_app.clone().oneshot(chat_request()));
        assert!(futures::poll!(parked.as_mut()).is_pending());
        assert_eq!(
            queue.slots.available_permits(),
            9,
            "retained middleware and queue must engage once reload clears bypass"
        );
        drop(held);
        let resumed = tokio::time::timeout(Duration::from_secs(2), parked)
            .await
            .expect("parked request must wake after permit drop")
            .expect("resumed response");
        assert_eq!(queue.slots.available_permits(), 10);
        assert_chat_validation_rejection(passthrough).await;
        assert_chat_validation_rejection(resumed).await;

        let (bypassed_zero_state, bypassed_zero_app, bypassed_zero_log) = start_logged(
            RouterConfig {
                grand_central: true,
                queue_size: Some(0),
                policy_spec: Some(holding_spec(30_000, false)),
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        let zero_bucket = bypassed_zero_state
            .context
            .rate_limiter
            .as_ref()
            .expect("rate limiter retained for reloads");
        assert!(zero_bucket.is_fully_bypassed());
        assert!(bypassed_zero_state.admission_queue.is_none());
        assert!(
            !bypassed_zero_log.contains("Admission queue"),
            "fully bypassed outer gate with queue_size=0 must not log queue state; got:\n{bypassed_zero_log}"
        );
        assert!(zero_bucket.set_bound(1, Some(false)));
        let zero_held =
            TokenPermit::try_acquire(Arc::clone(zero_bucket), 1.0).expect("hold permit");
        let shed = bypassed_zero_app
            .oneshot(chat_request())
            .await
            .expect("shed response");
        assert_eq!(shed.status(), StatusCode::TOO_MANY_REQUESTS);
        drop(zero_held);

        let (rated_state, _, rated_log) = start_logged(
            RouterConfig {
                grand_central: true,
                rate_limit_tokens_per_second: Some(10),
                policy_spec: Some(holding_spec(30_000, false)),
                ..RouterConfig::default()
            },
            &capture,
        )
        .await;
        let rated_bucket = rated_state
            .context
            .rate_limiter
            .as_ref()
            .expect("rate limiter");
        assert!(rated_bucket.is_bypassed() && !rated_bucket.is_fully_bypassed());
        assert!(
            rated_log.contains("Admission queue enabled (size: 10, timeout: 60s)"),
            "rate-limited outer gate under holding spec must still log queue state; got:\n{rated_log}"
        );
    });
}
