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

    async fn route_generate(
        &self,
        _headers: Option<&http::HeaderMap>,
        tenant_meta: &crate::middleware::TenantRequestMeta,
        body: openai_protocol::generate::GenerateRequest,
        model_id: &str,
    ) -> Response {
        use crate::middleware::tenant_resolution::AcceptedAt;

        let accepted = tenant_meta
            .extension::<AcceptedAt>()
            .map(AcceptedAt::instant);
        let (tx, rx) = oneshot::channel();
        let _ = self.entered.send((
            format!("generate:{model_id}:wire={}", body.model),
            accepted,
            tx,
        ));
        rx.await.unwrap_or_else(|_| Response::new(Body::from("ok")))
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
        queue_size: Some(0),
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
            .map(|g| g.available_tokens());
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
                queue_size: Some(1),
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

            let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(30)));
            let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
            let gate_a = gate_bucket(bound, "model-a");

            let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
            let (m, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(m, "model-a");

            let before_a2 = AcceptedAt::clock_now();
            let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
            wait_for_bucket_waiters(&gate_a, 1).await;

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
            wait_for_bucket_waiters(&gate_a, 1).await;
            a_cancel.abort();
            let _ = a_cancel.await;
            wait_for_bucket_waiters(&gate_a, 0).await;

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
        queue_size: Some(1),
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

    let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(30)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
    let gate_a = gate_bucket(bound, "model-a");

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = entered.recv().await.unwrap();

    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a, 1).await;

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
        queue_size: Some(2),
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

    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
    let gate_a = gate_bucket(bound, "model-a");

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a, 1).await;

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
    wait_for_bucket_waiters(&gate_a, 1).await;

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
        queue_size: Some(0),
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
        queue_size: Some(0),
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

    let gate_a = gate_bucket(&bound, "model-a");
    let _held_a = TokenPermit::try_acquire(Arc::clone(&gate_a), 3.0).expect("fill model-a");
    let waiter_a = tokio::spawn({
        let b = Arc::clone(&gate_a);
        async move { b.acquire_with_rate(1.0, true).await }
    });
    wait_for_bucket_waiters(&gate_a, 1).await;

    registry.remove(&id_a);
    let granted_a = tokio::time::timeout(Duration::from_secs(2), waiter_a)
        .await
        .expect("removing model-a (bound > fallback) while 2+ models remain must wake waiter")
        .expect("task ok");
    assert!(
        !granted_a,
        "retired gate must wake waiters without granting an unbounded permit"
    );
    wait_for_model_gate(&bound, "model-a", None).await;
    wait_for_model_gate(&bound, "model-b", Some(2.0)).await;
    wait_for_model_gate(&bound, "model-c", Some(1.0)).await;

    let gate_b = gate_bucket(&bound, "model-b");
    let gate_c = gate_bucket(&bound, "model-c");
    let _held_b = TokenPermit::try_acquire(Arc::clone(&gate_b), 2.0).expect("fill model-b");
    let waiter_b = tokio::spawn({
        let b = Arc::clone(&gate_b);
        async move { b.acquire_with_rate(1.0, true).await }
    });
    wait_for_bucket_waiters(&gate_b, 1).await;

    let _held_c = TokenPermit::try_acquire(Arc::clone(&gate_c), 1.0).expect("fill model-c");
    let mut waiters_c = Vec::new();
    for i in 1..=3 {
        let b = Arc::clone(&gate_c);
        waiters_c.push(tokio::spawn(
            async move { b.acquire_with_rate(1.0, true).await },
        ));
        wait_for_bucket_waiters(&gate_c, i).await;
    }

    bound.set_spec(true, false);
    let granted_b = tokio::time::timeout(Duration::from_secs(2), waiter_b)
        .await
        .expect("retiring gate with bound == fallback must wake waiter")
        .expect("task ok");
    assert!(!granted_b);
    for w in waiters_c {
        let granted_c = tokio::time::timeout(Duration::from_secs(2), w)
            .await
            .expect("retiring gate with inflight + waiters > fallback must wake all waiters")
            .expect("task ok");
        assert!(!granted_c);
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
                queue_size: Some(0),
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
                queue_size: Some(0),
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

fn gate_bucket(bound: &AutoAdmissionBound, model: &str) -> Arc<TokenBucket> {
    Arc::clone(
        bound
            .per_model
            .load()
            .as_deref()
            .unwrap()
            .get(model)
            .unwrap(),
    )
}

async fn wait_for_bucket_waiters_or_enter(
    bucket: &TokenBucket,
    expected: usize,
    entered: &mut EnteredRx,
    msg: &str,
) {
    while bucket.waiter_count() != expected {
        if let Ok((model, _, reply)) = entered.try_recv() {
            let _ = reply.send(Response::new(Body::from("unexpected-admit")));
            panic!("{msg} (unexpectedly entered router for {model})");
        }
        tokio::task::yield_now().await;
    }
}

fn model_less_generate_request() -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/generate")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"text":"hi"}"#))
        .unwrap()
}

#[tokio::test(start_paused = true)]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks queued requests across gate retirement under paused time"
)]
async fn per_model_auto_bound_retired_gate_waiters_reacquire_restored_outer_bound_with_remaining_timeout(
) {
    let mut config = RouterConfig {
        queue_size: Some(2),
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

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    let id_b = ctx
        .worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
    let gate_a = gate_bucket(bound, "model-a");

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = entered.recv().await.unwrap();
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

    let t0 = tokio::time::Instant::now();
    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a, 1).await;

    tokio::time::advance(Duration::from_secs(20)).await;
    ctx.worker_registry.remove(&id_b);
    wait_for_model_gate(bound, "model-a", None).await;
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;

    assert!(
        entered.try_recv().is_err(),
        "retired-gate waiter must not dispatch past restored single-model outer bound while a1 streams"
    );

    tokio::time::advance(Duration::from_secs(10)).await;
    let a2_resp = a2.await.unwrap().unwrap();
    let elapsed = tokio::time::Instant::now() - t0;
    assert_eq!(a2_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        elapsed < Duration::from_secs(35),
        "retired-gate waiter must preserve remaining queue timeout (elapsed {elapsed:?})"
    );
    let body = axum::body::to_bytes(a2_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], ADMISSION_QUEUE_TIMEOUT_CODE);

    let a3 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(outer, 1).await;
    drop(frame_tx);
    assert!(a1_body.frame().await.is_none());
    drop(a1_body);

    let (m, _, reply_a3) = entered.recv().await.unwrap();
    assert_eq!(m, "model-a");
    let _ = reply_a3.send(Response::new(Body::from("ok")));
    assert_eq!(a3.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives streaming responses across single-model, multi-model, and recreated gates"
)]
async fn per_model_auto_bound_preserves_inflight_streams_across_single_multi_and_recreation() {
    let mut config = RouterConfig {
        queue_size: Some(0),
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

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    wait_for_tokens(outer, 1.0).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);

    // 1) Single-model -> multi-model: streaming request on outer must count against new model-a gate.
    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    let (tx1, rx1) = mpsc::channel::<Result<Bytes, Infallible>>(2);
    let _ = reply_a1.send(Response::new(Body::from_stream(ReceiverStream::new(rx1))));
    let a1_resp = a1.await.unwrap().unwrap();
    assert_eq!(a1_resp.status(), StatusCode::OK);
    tx1.send(Ok(Bytes::from_static(b"chunk"))).await.unwrap();
    let mut a1_body = a1_resp.into_body();
    let _ = a1_body.frame().await.unwrap().unwrap();

    let id_b = ctx
        .worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let a2 = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
    assert_eq!(
        a2.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "single-to-multi transition must preserve in-flight streaming request on model-a"
    );

    let b1 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
    let (m, _, reply_b1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("model-b must remain unaffected by model-a carryover")
        .unwrap();
    assert_eq!(m, "model-b");
    let _ = reply_b1.send(Response::new(Body::from("ok")));
    assert_eq!(b1.await.unwrap().unwrap().status(), StatusCode::OK);

    drop(tx1);
    assert!(a1_body.frame().await.is_none());
    drop(a1_body);

    // 2) Gate recreation (spec_holds toggle): in-flight model-a stream must stay counted.
    let a3 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a3) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("model-a admits after a1 stream ends")
        .unwrap();
    let (tx3, rx3) = mpsc::channel::<Result<Bytes, Infallible>>(2);
    let _ = reply_a3.send(Response::new(Body::from_stream(ReceiverStream::new(rx3))));
    let a3_resp = a3.await.unwrap().unwrap();
    assert_eq!(a3_resp.status(), StatusCode::OK);
    tx3.send(Ok(Bytes::from_static(b"chunk"))).await.unwrap();
    let mut a3_body = a3_resp.into_body();
    let _ = a3_body.frame().await.unwrap().unwrap();

    bound.set_spec(true, false);
    wait_for_model_gate(bound, "model-a", None).await;
    bound.set_spec(false, false);
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let a4 = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
    assert_eq!(
        a4.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "recreated model-a gate must preserve in-flight streaming request"
    );

    // 3) Multi-model -> single-model: in-flight model-a stream must count against restored outer bound.
    ctx.worker_registry.remove(&id_b);
    wait_for_model_gate(bound, "model-a", None).await;

    let a5 = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
    assert_eq!(
        a5.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "multi-to-single transition must preserve in-flight model-a stream on outer bound"
    );

    drop(tx3);
    assert!(a3_body.frame().await.is_none());
    drop(a3_body);

    let a6 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a6) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("outer bound admits after a3 stream ends")
        .unwrap();
    let _ = reply_a6.send(Response::new(Body::from("ok")));
    assert_eq!(a6.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives model-less /generate requests through the HTTP stack"
)]
async fn per_model_auto_bound_enforces_model_less_generate_and_igw_scoped_defaults() {
    use openai_protocol::{model_card::ModelCard, UNKNOWN_MODEL_ID};
    use smg_worker::worker::ConnectionMode;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = RouterConfig {
        connection_mode: ConnectionMode::Grpc,
        queue_size: Some(0),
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
    let untagged: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://u1:8000")
            .status(WorkerStatus::Ready)
            .model(ModelCard::new(UNKNOWN_MODEL_ID))
            .build(),
    );
    ctx.worker_registry
        .register(untagged)
        .expect("register untagged");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let g1 = tokio::spawn(app.clone().oneshot(model_less_generate_request()));
    let (tag, _, reply_g1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        tag,
        format!("generate:{UNKNOWN_MODEL_ID}:wire={UNKNOWN_MODEL_ID}"),
        "original wire body model must stay untouched"
    );

    let g2 = send_expect_immediate(&app, model_less_generate_request(), &mut entered).await;
    assert_eq!(
        g2.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "model-less /generate must charge sole named model-a gate"
    );

    let _ = reply_g1.send(Response::new(Body::from("ok")));
    assert_eq!(g1.await.unwrap().unwrap().status(), StatusCode::OK);

    #[cfg(feature = "gateway-api")]
    {
        use smg_worker::{
            inference_pool::{
                InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
            },
            labels::DISCOVERY_PROVIDER_LABEL,
        };

        let mut igw_cfg = RouterConfig {
            enable_igw: true,
            queue_size: Some(0),
            ..RouterConfig::default()
        };
        igw_cfg.health_check.disable_health_check = true;
        let igw_ctx = Arc::new(
            AppContext::from_config(igw_cfg, 30, None, None)
                .await
                .expect("igw ctx"),
        );
        let igw_bound = igw_ctx.auto_bound.as_ref().expect("auto bound");
        let w_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://pa:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-a"))
                .label("max_running_requests", "2")
                .label(INFERENCE_POOL_LABEL, "ml/pool-a")
                .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
                .build(),
        );
        let w_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://pb:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-b"))
                .label("max_running_requests", "2")
                .label(INFERENCE_POOL_LABEL, "ml/pool-b")
                .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
                .build(),
        );
        igw_ctx.worker_registry.register(w_a).expect("register pa");
        igw_ctx.worker_registry.register(w_b).expect("register pb");
        wait_for_model_gate(igw_bound, "model-a", Some(1.0)).await;
        wait_for_model_gate(igw_bound, "model-b", Some(1.0)).await;

        let (igw_app, mut igw_entered) = gated_app(Arc::clone(&igw_ctx), None);
        let a_sat = tokio::spawn(igw_app.clone().oneshot(chat_request("model-a")));
        let (_, _, reply_sat) = tokio::time::timeout(Duration::from_secs(30), igw_entered.recv())
            .await
            .unwrap()
            .unwrap();

        let scope_a = Arc::new(InferencePoolScope::new(
            InferencePoolKey::new("ml", "pool-a").unwrap(),
            None,
        ));
        let mut req_a = model_less_generate_request();
        req_a.extensions_mut().insert(scope_a);
        let resp_a = send_expect_immediate(&igw_app, req_a, &mut igw_entered).await;
        assert_eq!(
            resp_a.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "IGW scoped model-less /generate must enforce its pool's sole model gate"
        );

        let scope_b = Arc::new(InferencePoolScope::new(
            InferencePoolKey::new("ml", "pool-b").unwrap(),
            None,
        ));
        let mut req_b = model_less_generate_request();
        req_b.extensions_mut().insert(scope_b);
        let g_b = tokio::spawn(igw_app.clone().oneshot(req_b));
        let (tag_b, _, reply_gb) =
            tokio::time::timeout(Duration::from_secs(30), igw_entered.recv())
                .await
                .expect("pool-b scoped model-less /generate must use pool-b's idle model-b gate")
                .unwrap();
        assert_eq!(
            tag_b,
            format!("generate:{UNKNOWN_MODEL_ID}:wire={UNKNOWN_MODEL_ID}")
        );
        let _ = reply_gb.send(Response::new(Body::from("ok")));
        assert_eq!(g_b.await.unwrap().unwrap().status(), StatusCode::OK);

        let _ = reply_sat.send(Response::new(Body::from("ok")));
        assert_eq!(a_sat.await.unwrap().unwrap().status(), StatusCode::OK);
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives InferencePool-scoped LoRA requests through the HTTP stack"
)]
async fn per_model_auto_bound_scoped_lora_uses_pool_aware_exact_resolution() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
        worker::{ConnectionMode, RuntimeType},
    };

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = RouterConfig {
        enable_igw: true,
        queue_size: Some(0),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = ctx.auto_bound.as_ref().expect("auto bound");

    let w_x: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://px:50051")
            .status(WorkerStatus::Ready)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("base"))
            .label("max_running_requests", "2")
            .label(INFERENCE_POOL_LABEL, "ml/pool-x")
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
            .build(),
    );
    let w_y: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://py:8000")
            .status(WorkerStatus::Ready)
            .model(ModelCard::new("base:adapter"))
            .label("max_running_requests", "2")
            .label(INFERENCE_POOL_LABEL, "ml/pool-y")
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
            .build(),
    );
    ctx.worker_registry.register(w_x).expect("register px");
    ctx.worker_registry.register(w_y).expect("register py");
    wait_for_model_gate(bound, "base", Some(1.0)).await;
    wait_for_model_gate(bound, "base:adapter", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let scope_x = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-x").unwrap(),
        None,
    ));
    let scope_y = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-y").unwrap(),
        None,
    ));

    // Saturate pool Y's literal `base:adapter`.
    let mut y1_req = chat_request("base:adapter");
    y1_req.extensions_mut().insert(Arc::clone(&scope_y));
    let y1 = tokio::spawn(app.clone().oneshot(y1_req));
    let (_, _, reply_y1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();

    // Pool X serves SGLang gRPC `base` (not literal `base:adapter`), so X must charge `base`, not Y.
    let mut x1_req = chat_request("base:adapter");
    x1_req.extensions_mut().insert(Arc::clone(&scope_x));
    let x1 = tokio::spawn(app.clone().oneshot(x1_req));
    let (_, _, reply_x1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("pool-x base:adapter request must use pool-x's idle base gate, not pool-y's")
        .unwrap();

    // Pool X's `base` gate is now saturated by x1.
    let mut x2_req = chat_request("base");
    x2_req.extensions_mut().insert(Arc::clone(&scope_x));
    let x2 = send_expect_immediate(&app, x2_req, &mut entered).await;
    assert_eq!(
        x2.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "pool-x base:adapter request must have charged base's gate"
    );

    // Pool Y's exact `base:adapter` gate remains saturated.
    let mut y2_req = chat_request("base:adapter");
    y2_req.extensions_mut().insert(Arc::clone(&scope_y));
    let y2 = send_expect_immediate(&app, y2_req, &mut entered).await;
    assert_eq!(y2.status(), StatusCode::TOO_MANY_REQUESTS);

    let _ = reply_x1.send(Response::new(Body::from("ok")));
    let _ = reply_y1.send(Response::new(Body::from("ok")));
    assert_eq!(x1.await.unwrap().unwrap().status(), StatusCode::OK);
    assert_eq!(y1.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test parks an alias request and reassigns the alias while queued"
)]
async fn per_model_auto_bound_queued_alias_revalidates_after_reassignment() {
    use openai_protocol::model_card::ModelCard;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = RouterConfig {
        queue_size: Some(2),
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

    let a_alias: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://a1:8000")
            .status(WorkerStatus::Ready)
            .model(ModelCard::new("model-a").with_aliases(["shared-alias"]))
            .label("max_running_requests", "1")
            .build(),
    );
    let a_plain = named_window_worker("http://a2:8000", "model-a", Some(1));
    let b_alias: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://b1:8000")
            .status(WorkerStatus::Ready)
            .model(ModelCard::new("model-b").with_aliases(["shared-alias"]))
            .label("max_running_requests", "2")
            .build(),
    );
    let id_a_alias = ctx.worker_registry.register(a_alias).expect("register a1");
    ctx.worker_registry.register(a_plain).expect("register a2");
    ctx.worker_registry.register(b_alias).expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;
    assert_eq!(
        ctx.worker_registry
            .resolve_model_alias("shared-alias")
            .as_deref(),
        Some("model-a")
    );

    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
    let gate_a = gate_bucket(bound, "model-a");
    let gate_b = gate_bucket(bound, "model-b");

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    let b1 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
    let (_, _, reply_b1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();

    // Queue an alias request on model-a while both models are saturated.
    let aliased = tokio::spawn(app.clone().oneshot(chat_request("shared-alias")));
    wait_for_bucket_waiters(&gate_a, 1).await;

    // Reassign shared-alias from model-a to model-b while model-a remains alive.
    ctx.worker_registry.remove(&id_a_alias);
    assert_eq!(
        ctx.worker_registry
            .resolve_model_alias("shared-alias")
            .as_deref(),
        Some("model-b")
    );

    // Releasing model-a grants the waiter on gate_a, which must revalidate and park on gate_b.
    let _ = reply_a1.send(Response::new(Body::from("ok")));
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);
    wait_for_bucket_waiters_or_enter(
        &gate_b,
        1,
        &mut entered,
        "reassigned alias waiter must not dispatch to saturated model-b with model-a's permit",
    )
    .await;

    let _ = reply_b1.send(Response::new(Body::from("ok")));
    assert_eq!(b1.await.unwrap().unwrap().status(), StatusCode::OK);
    let (m, _, reply_aliased) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("aliased request dispatches once model-b frees")
        .unwrap();
    assert_eq!(m, "shared-alias");
    let _ = reply_aliased.send(Response::new(Body::from("ok")));
    assert_eq!(aliased.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test verifies aggregate queue_size enforcement across independent model FIFOs"
)]
async fn per_model_auto_bound_shares_aggregate_queue_size_budget_across_models() {
    let mut config = RouterConfig {
        queue_size: Some(1),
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
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(30)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
    let gate_a = gate_bucket(bound, "model-a");
    let gate_b = gate_bucket(bound, "model-b");

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    let b1 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
    let (_, _, reply_b1) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();

    // First waiter consumes the gateway's single aggregate queue slot on model-a.
    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a, 1).await;

    // Saturated model-b must shed immediately because aggregate queue_size=1 is already full.
    let b2 = tokio::time::timeout(
        Duration::from_secs(2),
        send_expect_immediate(&app, chat_request("model-b"), &mut entered),
    )
    .await
    .expect("model-b must shed immediately instead of queuing past aggregate queue_size=1");
    assert_eq!(b2.status(), StatusCode::TOO_MANY_REQUESTS);

    a2.abort();
    let _ = a2.await;
    wait_for_bucket_waiters(&gate_a, 0).await;

    let b3 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
    wait_for_bucket_waiters(&gate_b, 1).await;
    let _ = reply_b1.send(Response::new(Body::from("ok")));
    assert_eq!(b1.await.unwrap().unwrap().status(), StatusCode::OK);
    let (_, _, reply_b3) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .unwrap()
        .unwrap();
    let _ = reply_b3.send(Response::new(Body::from("ok")));
    let _ = reply_a1.send(Response::new(Body::from("ok")));
    assert_eq!(b3.await.unwrap().unwrap().status(), StatusCode::OK);
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test(start_paused = true)]
#[expect(
    clippy::disallowed_methods,
    reason = "test verifies remaining queue timeout budget carries from outer queue to per-model wait"
)]
async fn per_model_auto_bound_carries_remaining_queue_timeout_from_outer_to_model_wait() {
    let mut config = RouterConfig {
        queue_size: Some(2),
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

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
    let gate_a = gate_bucket(bound, "model-a");

    // Saturate model-a directly on its per-model gate.
    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (_, _, reply_a1) = entered.recv().await.unwrap();

    // Saturate outer briefly so a2 spends 20s in the outer queue first.
    outer.set_capacity(1);
    let outer_hold = TokenPermit::try_acquire(Arc::clone(outer), 1.0).expect("hold outer");

    let t0 = tokio::time::Instant::now();
    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(outer, 1).await;
    tokio::time::advance(Duration::from_secs(20)).await;

    // Release outer: a2 enters admit_watched with only 10s left and parks on saturated gate_a.
    drop(outer_hold);
    wait_for_bucket_waiters_or_enter(
        &gate_a,
        1,
        &mut entered,
        "outer-queued a2 must park on saturated gate_a",
    )
    .await;

    tokio::time::advance(Duration::from_secs(11)).await;
    let a2_resp = a2.await.unwrap().unwrap();
    let elapsed = tokio::time::Instant::now() - t0;
    assert_eq!(a2_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        elapsed < Duration::from_secs(35),
        "total admission wait must stay within one queue_timeout_secs (elapsed {elapsed:?})"
    );

    let _ = reply_a1.send(Response::new(Body::from("ok")));
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "test verifies immediate rate_limit allowed metric on single-model non-admit_watched path"
)]
fn single_model_auto_bound_records_rate_limit_allowed_on_admit_without_admit_watched() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut config = RouterConfig {
                queue_size: Some(0),
                ..RouterConfig::default()
            };
            config.health_check.disable_health_check = true;
            let ctx = Arc::new(
                AppContext::from_config(config, 30, None, None)
                    .await
                    .expect("app context"),
            );
            let outer = ctx.rate_limiter.as_ref().expect("rate limiter");
            ctx.worker_registry
                .register(named_window_worker("http://a1:8000", "model-a", Some(4)))
                .expect("register a1");
            wait_for_tokens(outer, 3.0).await;

            let (tx, mut rx) = mpsc::unbounded_channel::<oneshot::Sender<Response>>();
            let state = Arc::new(AppState {
                secret_sources: Default::default(),
                secrets: None,
                router: Arc::new(Gateway::new(Arc::clone(&ctx.worker_registry))),
                probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
                context: Arc::clone(&ctx),
                admission_queue: None,
                gateway: None,
                mesh_handler: None,
                mesh_adapters: None,
            });
            let app = Router::new()
                .route(
                    "/stream",
                    post(move || {
                        let tx = tx.clone();
                        async move {
                            let (reply_tx, reply_rx) = oneshot::channel();
                            let _ = tx.send(reply_tx);
                            reply_rx
                                .await
                                .unwrap_or_else(|_| Response::new(Body::from("ok")))
                        }
                    }),
                )
                .layer(ConcurrencyLimitLayer::new(state));

            let req = Request::builder()
                .method("POST")
                .uri("/stream")
                .body(Body::empty())
                .unwrap();
            let task = tokio::spawn(app.oneshot(req));
            let reply = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();

            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "1",
            );

            let _ = reply.send(Response::new(Body::from("ok")));
            assert_eq!(task.await.unwrap().unwrap().status(), StatusCode::OK);
            assert_metric_line(
                &handle.render(),
                "smg_http_rate_limit_total{result=\"allowed\"}",
                "1",
            );
        });
    });
}

#[test]
fn per_model_auto_bound_logs_gate_creation_resize_and_retirement() {
    use std::fmt;

    use crate::observability::logging::test_support::test_subscriber;

    #[derive(Clone, Default)]
    struct InfoLines(Arc<std::sync::Mutex<Vec<String>>>);

    struct Visitor(String);
    impl tracing::field::Visit for Visitor {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
            if !self.0.is_empty() {
                self.0.push(' ');
            }
            self.0.push_str(&format!("{}={value:?}", field.name()));
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for InfoLines {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if *event.metadata().level() == tracing::Level::INFO {
                let mut v = Visitor(String::new());
                event.record(&mut v);
                self.0.lock().unwrap().push(v.0);
            }
        }
    }

    let lines = InfoLines::default();
    let _subscriber = test_subscriber(lines.clone());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let registry = Arc::new(WorkerRegistry::new());
        let outer = Arc::new(TokenBucket::new(4096, 0));
        let bound = AutoAdmissionBound::new(outer, 4096);
        bound.watch_workers(Arc::clone(&registry));

        registry
            .register(named_window_worker(
                "http://a1:8000",
                "log-model-a",
                Some(2),
            ))
            .expect("register a1");
        let id_b = registry
            .register(named_window_worker(
                "http://b1:8000",
                "log-model-b",
                Some(4),
            ))
            .expect("register b1");
        wait_for_model_gate(&bound, "log-model-a", Some(1.0)).await;
        wait_for_model_gate(&bound, "log-model-b", Some(3.0)).await;

        registry
            .register(named_window_worker(
                "http://a2:8000",
                "log-model-a",
                Some(2),
            ))
            .expect("register a2");
        wait_for_model_gate(&bound, "log-model-a", Some(3.0)).await;

        registry.remove(&id_b);
        wait_for_model_gate(&bound, "log-model-a", None).await;
    });

    let captured = lines.0.lock().unwrap();
    assert!(
        captured
            .iter()
            .any(|l| l.contains("Per-model admission bound")
                && l.contains("log-model-a")
                && l.contains("new=1")),
        "expected per-model creation log for log-model-a, got: {captured:?}"
    );
    assert!(
        captured
            .iter()
            .any(|l| l.contains("Per-model admission bound")
                && l.contains("log-model-a")
                && l.contains("old=Some(1)")
                && l.contains("new=3")),
        "expected per-model resize log for log-model-a, got: {captured:?}"
    );
    assert!(
        captured
            .iter()
            .any(|l| l.contains("Per-model admission bound retired") && l.contains("log-model-a")),
        "expected per-model retirement log for log-model-a, got: {captured:?}"
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "test helper spawns streaming request task"
)]
async fn open_streaming_chat(
    app: &Router,
    entered: &mut EnteredRx,
    model: &str,
) -> (mpsc::Sender<Result<Bytes, Infallible>>, Body) {
    let req = tokio::spawn(app.clone().oneshot(chat_request(model)));
    let (got, _, reply) = tokio::time::timeout(Duration::from_secs(30), entered.recv())
        .await
        .expect("stream request enters router")
        .expect("channel open");
    assert_eq!(got, model);
    let (frame_tx, frame_rx) = mpsc::channel::<Result<Bytes, Infallible>>(2);
    let _ = reply.send(Response::new(Body::from_stream(ReceiverStream::new(
        frame_rx,
    ))));
    let resp = req.await.unwrap().unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    frame_tx
        .send(Ok(Bytes::from_static(b"chunk")))
        .await
        .unwrap();
    let mut body = resp.into_body();
    let _ = body.frame().await.unwrap().unwrap();
    (frame_tx, body)
}

async fn close_stream(frame_tx: mpsc::Sender<Result<Bytes, Infallible>>, mut body: Body) {
    drop(frame_tx);
    assert!(body.frame().await.is_none());
    drop(body);
}

#[tokio::test(start_paused = true)]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives rapid retire-then-reactivate while a waiter is parked"
)]
async fn per_model_auto_bound_rapid_retire_and_reactivate_does_not_strand_waiter() {
    let mut config = RouterConfig {
        queue_size: Some(2),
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
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(Arc::clone(&queue)));
    let gate_a = gate_bucket(bound, "model-a");

    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;
    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a, 1).await;

    // Retire and reactivate back-to-back before the evicted waiter task is polled.
    bound.set_spec(true, false);
    bound.set_spec(false, false);
    close_stream(tx_a1, body_a1).await;

    let (got, _, reply_a2) = tokio::time::timeout(Duration::from_secs(1), entered.recv())
        .await
        .expect("evicted waiter must reacquire reactivated gate instead of stranding until timeout")
        .expect("channel open");
    assert_eq!(got, "model-a");
    let _ = reply_a2.send(Response::new(Body::from("ok")));
    assert_eq!(a2.await.unwrap().unwrap().status(), StatusCode::OK);
    assert_eq!(queue.slots.available_permits(), 2);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives multi-model streams across a holding-spec fallback period"
)]
async fn per_model_auto_bound_fallback_traffic_charges_resolved_model_not_prior_singleton() {
    let mut config = RouterConfig {
        queue_size: Some(0),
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

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    wait_for_tokens(outer, 1.0).await;

    bound.set_spec(false, true);
    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let (tx_b1, body_b1) = open_streaming_chat(&app, &mut entered, "model-b").await;

    bound.set_spec(false, false);
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (got_a, _, reply_a1) = tokio::time::timeout(Duration::from_secs(5), entered.recv())
        .await
        .expect("idle model-a must not inherit model-b's fallback stream")
        .expect("channel open");
    assert_eq!(got_a, "model-a");
    let _ = reply_a1.send(Response::new(Body::from("ok")));
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);

    let b2 = send_expect_immediate(&app, chat_request("model-b"), &mut entered).await;
    assert_eq!(
        b2.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "model-b's new gate must inherit its fallback stream"
    );

    close_stream(tx_b1, body_b1).await;
    let b3 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
    let (got_b, _, reply_b3) = tokio::time::timeout(Duration::from_secs(5), entered.recv())
        .await
        .expect("model-b admits after fallback stream finishes")
        .expect("channel open");
    assert_eq!(got_b, "model-b");
    let _ = reply_b3.send(Response::new(Body::from("ok")));
    assert_eq!(b3.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives a stream admitted before the first window report across single-to-multi"
)]
async fn per_model_auto_bound_preserves_inflight_stream_admitted_before_first_window_report() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    let mut config = RouterConfig {
        queue_size: Some(0),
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

    let w_a = named_window_worker("http://a1:8000", "model-a", None);
    ctx.worker_registry
        .register(Arc::clone(&w_a))
        .expect("register unreported a1");

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;

    w_a.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: 2,
            ..Default::default()
        }],
        ..Default::default()
    });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while outer.capacity() != 1 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(outer.capacity(), 1, "outer shrinks to model-a single bound");

    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let a2 = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
    assert_eq!(
        a2.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "stream admitted before first window report must remain counted on model-a's new gate"
    );

    let b1 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
    let (got_b, _, reply_b1) = tokio::time::timeout(Duration::from_secs(5), entered.recv())
        .await
        .expect("idle model-b admits independently")
        .expect("channel open");
    assert_eq!(got_b, "model-b");
    let _ = reply_b1.send(Response::new(Body::from("ok")));
    assert_eq!(b1.await.unwrap().unwrap().status(), StatusCode::OK);

    close_stream(tx_a1, body_a1).await;
    let a3 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let (got_a, _, reply_a3) = tokio::time::timeout(Duration::from_secs(5), entered.recv())
        .await
        .expect("model-a admits after pre-report stream closes")
        .expect("channel open");
    assert_eq!(got_a, "model-a");
    let _ = reply_a3.send(Response::new(Body::from("ok")));
    assert_eq!(a3.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives multi-single-multi-single transitions with open model-a streams"
)]
async fn per_model_auto_bound_reactivating_model_gate_releases_outer_carry() {
    let mut config = RouterConfig {
        queue_size: Some(0),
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
        .register(named_window_worker("http://a1:8000", "model-a", Some(4)))
        .expect("register a1");
    let id_b = ctx
        .worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(3.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;
    let (tx_a2, body_a2) = open_streaming_chat(&app, &mut entered, "model-a").await;

    ctx.worker_registry.remove(&id_b);
    wait_for_model_gate(bound, "model-a", None).await;
    assert_eq!(
        outer.available_tokens(),
        1.0,
        "multi-to-single carries model-a's two open streams onto outer"
    );

    let id_b2 = ctx
        .worker_registry
        .register(named_window_worker("http://b2:8000", "model-b", Some(2)))
        .expect("re-register b2");
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;
    assert_eq!(
        outer.available_tokens(),
        fallback,
        "reactivating model-a must undo its outer carry"
    );

    let fill_outer = TokenPermit::try_acquire(Arc::clone(outer), fallback - 1.0)
        .expect("one outer slot remains for idle model-b");
    let b1 = tokio::spawn(app.clone().oneshot(chat_request("model-b")));
    let (got_b, _, reply_b1) = tokio::time::timeout(Duration::from_secs(5), entered.recv())
        .await
        .expect("idle model-b must not be blocked by model-a's released outer carry")
        .expect("channel open");
    assert_eq!(got_b, "model-b");
    let _ = reply_b1.send(Response::new(Body::from("ok")));
    assert_eq!(b1.await.unwrap().unwrap().status(), StatusCode::OK);
    drop(fill_outer);

    ctx.worker_registry.remove(&id_b2);
    wait_for_model_gate(bound, "model-a", None).await;
    assert_eq!(
        outer.available_tokens(),
        1.0,
        "second multi-to-single flip must still carry model-a's original open streams"
    );

    close_stream(tx_a1, body_a1).await;
    close_stream(tx_a2, body_a2).await;
    assert_eq!(outer.available_tokens(), 3.0);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives HTTP PD model-less /generate beside a saturated named model pair"
)]
async fn per_model_auto_bound_http_pd_model_less_generate_skips_named_gate_when_untagged_pair_exists(
) {
    use openai_protocol::{model_card::ModelCard, worker::WorkerType, UNKNOWN_MODEL_ID};
    use smg_worker::worker::ConnectionMode;

    use crate::{config::RoutingMode, routers::grpc::backend_client::BasicWorkerBuilder};

    let mut config = RouterConfig {
        enable_igw: false,
        connection_mode: ConnectionMode::Http,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        queue_size: Some(0),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = ctx.auto_bound.as_ref().expect("auto bound");

    let mk_pd = |url: &str, wt: WorkerType, model: &str, window: Option<u16>| -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(url)
            .status(WorkerStatus::Ready)
            .worker_type(wt)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(model));
        if let Some(n) = window {
            b = b.label("max_running_requests", n.to_string());
        }
        Arc::new(b.build())
    };
    ctx.worker_registry
        .register(mk_pd(
            "http://pa:8000",
            WorkerType::Prefill,
            "model-a",
            None,
        ))
        .expect("register prefill a");
    ctx.worker_registry
        .register(mk_pd(
            "http://da:8000",
            WorkerType::Decode,
            "model-a",
            Some(2),
        ))
        .expect("register decode a");
    ctx.worker_registry
        .register(mk_pd(
            "http://pu:8000",
            WorkerType::Prefill,
            UNKNOWN_MODEL_ID,
            None,
        ))
        .expect("register untagged prefill");
    ctx.worker_registry
        .register(mk_pd(
            "http://du:8000",
            WorkerType::Decode,
            UNKNOWN_MODEL_ID,
            Some(2),
        ))
        .expect("register untagged decode");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;

    let gen = tokio::spawn(app.clone().oneshot(model_less_generate_request()));
    let (tag, _, reply_gen) = tokio::time::timeout(Duration::from_secs(5), entered.recv())
        .await
        .expect("HTTP PD model-less /generate must not be blocked by saturated named model-a gate")
        .expect("channel open");
    assert_eq!(
        tag,
        format!("generate:{UNKNOWN_MODEL_ID}:wire={UNKNOWN_MODEL_ID}")
    );
    let _ = reply_gen.send(Response::new(Body::from("ok")));
    assert_eq!(gen.await.unwrap().unwrap().status(), StatusCode::OK);

    close_stream(tx_a1, body_a1).await;
}

#[tokio::test(start_paused = true)]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives retired-gate return to a rate-limited outer bucket under paused time"
)]
async fn per_model_auto_bound_retired_gate_return_to_outer_preserves_rate_budget() {
    let mut config = RouterConfig {
        queue_size: Some(4),
        queue_timeout_secs: 1,
        rate_limit_tokens_per_second: Some(1),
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

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    let id_b = ctx
        .worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let avail = outer.available_tokens();
    assert!(
        outer.try_take(avail - 2.0).is_ok(),
        "leave two rate tokens for a1 and a2"
    );

    let queue = Arc::new(AdmissionQueue::new(4, Duration::from_secs(1)));
    let (app, mut entered) = gated_app(Arc::clone(&ctx), Some(queue));
    let gate_a = gate_bucket(bound, "model-a");

    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;
    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a, 1).await;

    tokio::time::advance(Duration::from_millis(200)).await;
    let a3 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(outer, 1).await;

    ctx.worker_registry.remove(&id_b);
    wait_for_model_gate(bound, "model-a", None).await;
    close_stream(tx_a1, body_a1).await;

    let (got_a2, _, reply_a2) = tokio::time::timeout(Duration::from_millis(100), entered.recv())
        .await
        .expect("retired-gate waiter must reacquire outer concurrency without a second rate token")
        .expect("channel open");
    assert_eq!(got_a2, "model-a");
    let _ = reply_a2.send(Response::new(Body::from("ok")));
    assert_eq!(a2.await.unwrap().unwrap().status(), StatusCode::OK);
    assert!(
        outer.available_tokens() < 1.0,
        "returning to outer must not have waited for a rate refill"
    );

    tokio::time::advance(Duration::from_millis(900)).await;
    let (got_a3, _, reply_a3) = tokio::time::timeout(Duration::from_millis(100), entered.recv())
        .await
        .expect("rate-limited a3 enters once its single rate token refills")
        .expect("channel open");
    assert_eq!(got_a3, "model-a");
    let _ = reply_a3.send(Response::new(Body::from("ok")));
    assert_eq!(a3.await.unwrap().unwrap().status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[expect(
    clippy::disallowed_methods,
    reason = "test pauses request between gate_for and outer-permit registration across threads"
)]
async fn per_model_auto_bound_no_gate_race_retries_against_newly_published_gate() {
    use std::sync::mpsc as std_mpsc;

    let mut config = RouterConfig {
        queue_size: Some(0),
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

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    wait_for_tokens(outer, 1.0).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);

    let (reached_tx, reached_rx) = oneshot::channel();
    let (resume_tx, resume_rx) = std_mpsc::channel::<()>();
    bound.set_before_tag_ungated(move || {
        let _ = reached_tx.send(());
        let _ = resume_rx.recv_timeout(Duration::from_secs(5));
    });

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    tokio::time::timeout(Duration::from_secs(5), reached_rx)
        .await
        .expect("a1 reaches pause after seeing no model gate")
        .expect("channel open");

    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let (tx_a2, body_a2) = open_streaming_chat(&app, &mut entered, "model-a").await;
    let _ = resume_tx.send(());

    let resp_a1 = tokio::time::timeout(Duration::from_secs(5), a1)
        .await
        .expect("a1 finishes without hanging")
        .unwrap()
        .unwrap();
    assert_eq!(
        resp_a1.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "a1 must retry against model-a's newly published full gate instead of dispatching"
    );
    assert!(
        entered.try_recv().is_err(),
        "shed a1 must not dispatch to the router while a2 holds the sole slot"
    );

    close_stream(tx_a2, body_a2).await;
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
}

#[tokio::test]
async fn per_model_auto_bound_holding_spec_retains_retired_gate_outer_carry() {
    let mut config = RouterConfig {
        queue_size: Some(0),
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
        .register(named_window_worker("http://a1:8000", "model-a", Some(4)))
        .expect("register a1");
    let id_b = ctx
        .worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(3.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;
    let (tx_a2, body_a2) = open_streaming_chat(&app, &mut entered, "model-a").await;

    ctx.worker_registry.remove(&id_b);
    wait_for_model_gate(bound, "model-a", None).await;
    assert_eq!(outer.available_tokens(), 1.0);

    // Enabling a holding spec bypasses the outer gate while retaining retired carry so
    // switching to fallback (`labeled_pools`) or lifting the hold never forgets live streams.
    bound.set_spec(true, false);
    assert!(outer.is_fully_bypassed());
    assert_eq!(
        outer.available_tokens(),
        fallback - 2.0,
        "enabling a holding spec must retain retired model-a streams' outer carry"
    );

    bound.set_spec(false, true);
    assert!(!outer.is_fully_bypassed());
    assert_eq!(
        outer.available_tokens(),
        fallback - 2.0,
        "labeled-pool fallback must retain retired model-a streams' outer carry"
    );

    let fill = TokenPermit::try_acquire(Arc::clone(outer), fallback - 2.0)
        .expect("remaining fallback capacity stays available");
    let extra = send_expect_immediate(&app, chat_request("model-a"), &mut entered).await;
    assert_eq!(
        extra.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "fallback bound must not admit past fallback alongside retired live streams"
    );
    drop(fill);

    close_stream(tx_a1, body_a1).await;
    assert_eq!(outer.available_tokens(), fallback - 1.0);
    close_stream(tx_a2, body_a2).await;
    assert_eq!(outer.available_tokens(), fallback);
}

#[tokio::test]
async fn per_model_auto_bound_http_pd_model_less_generate_enforces_named_gate_when_untagged_worker_incompatible(
) {
    use openai_protocol::{model_card::ModelCard, worker::WorkerType, UNKNOWN_MODEL_ID};
    use smg_worker::worker::ConnectionMode;

    use crate::{config::RoutingMode, routers::grpc::backend_client::BasicWorkerBuilder};

    let mut config = RouterConfig {
        enable_igw: false,
        connection_mode: ConnectionMode::Http,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        queue_size: Some(0),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = ctx.auto_bound.as_ref().expect("auto bound");

    let mk_pd = |url: &str,
                 wt: WorkerType,
                 model: &str,
                 protocol: &str,
                 window: Option<u16>|
     -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(url)
            .status(WorkerStatus::Ready)
            .worker_type(wt)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(model))
            .label("pairing_protocol", protocol);
        if let Some(n) = window {
            b = b.label("max_running_requests", n.to_string());
        }
        Arc::new(b.build())
    };
    ctx.worker_registry
        .register(mk_pd(
            "http://pa:8000",
            WorkerType::Prefill,
            "model-a",
            "proto-x",
            None,
        ))
        .expect("register prefill a");
    ctx.worker_registry
        .register(mk_pd(
            "http://da:8000",
            WorkerType::Decode,
            "model-a",
            "proto-x",
            Some(2),
        ))
        .expect("register decode a");
    ctx.worker_registry
        .register(mk_pd(
            "http://du:8000",
            WorkerType::Decode,
            UNKNOWN_MODEL_ID,
            "proto-y",
            Some(2),
        ))
        .expect("register incompatible untagged decode");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;

    let gen = send_expect_immediate(&app, model_less_generate_request(), &mut entered).await;
    assert_eq!(
        gen.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "model-less /generate must charge model-a's gate when the untagged decode cannot pair"
    );

    close_stream(tx_a1, body_a1).await;
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives a real HTTP buffered /v1/rerank across single-to-multi transition"
)]
async fn per_model_auto_bound_buffered_wildcard_rerank_preserves_inflight_across_single_to_multi() {
    use crate::routers::{http::router::Router as HttpRouter, RouterTrait};

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (hit_tx, hit_rx) = oneshot::channel::<()>();
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let hit_tx = Arc::new(Mutex::new(Some(hit_tx)));
    let release_rx = Arc::new(tokio::sync::Mutex::new(Some(release_rx)));
    let backend = Router::new()
        .route(
            "/v1/rerank",
            post(move || {
                let hit_tx = Arc::clone(&hit_tx);
                let release_rx = Arc::clone(&release_rx);
                async move {
                    if let Some(tx) = hit_tx.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release_rx.lock().await.take() {
                        let _ = rx.await;
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"results":[{"index":0,"relevance_score":0.9}]}"#,
                        ))
                        .unwrap()
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async {
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"id":"ok","choices":[]}"#))
                    .unwrap()
            }),
        );
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, backend).await;
    });

    let mut config = RouterConfig {
        queue_size: Some(0),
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

    ctx.worker_registry
        .register(named_window_worker(
            &format!("http://{addr}"),
            "model-a",
            Some(2),
        ))
        .expect("register a1");
    wait_for_tokens(outer, 1.0).await;

    let router: Arc<dyn RouterTrait> = Arc::new(HttpRouter::new(&ctx).await.expect("http router"));
    let state = Arc::new(AppState {
        secret_sources: Default::default(),
        secrets: None,
        router,
        probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
        context: Arc::clone(&ctx),
        admission_queue: None,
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

    let rerank_req = Request::builder()
        .method("POST")
        .uri("/v1/rerank")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"query":"q","documents":["d1"]}"#))
        .unwrap();
    let rerank = tokio::spawn(app.clone().oneshot(rerank_req));
    tokio::time::timeout(Duration::from_secs(5), hit_rx)
        .await
        .expect("mock backend receives buffered model-less /v1/rerank")
        .expect("channel open");

    ctx.worker_registry
        .register(named_window_worker("http://b1:8000", "model-b", Some(2)))
        .expect("register b1");
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let a2 = app.clone().oneshot(chat_request("model-a")).await.unwrap();
    assert_eq!(
        a2.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "in-flight model-less /v1/rerank must count against model-a's new gate"
    );

    let _ = release_tx.send(());
    let rerank_resp = tokio::time::timeout(Duration::from_secs(5), rerank)
        .await
        .expect("rerank finishes")
        .unwrap()
        .unwrap();
    assert_eq!(rerank_resp.status(), StatusCode::OK);
    drop(rerank_resp);
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    let a3 = app.clone().oneshot(chat_request("model-a")).await.unwrap();
    assert_eq!(a3.status(), StatusCode::OK);

    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[expect(
    clippy::disallowed_methods,
    reason = "test verifies single-model request path does not acquire AutoAdmissionBound::state"
)]
#[expect(
    clippy::await_holding_lock,
    reason = "test intentionally holds AutoAdmissionBound::state across the request to prove it never locks state"
)]
async fn single_model_outer_tagging_does_not_lock_bound_state_or_evict_served_model_slot() {
    let mut config = RouterConfig {
        queue_size: Some(0),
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

    ctx.worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(4)))
        .expect("register a1");
    wait_for_tokens(outer, 3.0).await;

    let slot_before = Arc::clone(
        bound
            .outer_slots
            .load()
            .get("model-a")
            .expect("served model slot pre-populated by update"),
    );

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);

    let state_guard = bound.state.lock();
    for _ in 0..2 {
        let req = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
        let got = tokio::time::timeout(Duration::from_millis(500), entered.recv()).await;
        assert!(
            got.is_ok(),
            "single-model admission must not lock AutoAdmissionBound::state"
        );
        let (m, _, reply) = got.unwrap().expect("channel open");
        assert_eq!(m, "model-a");
        let _ = reply.send(Response::new(Body::from("ok")));
        let resp = tokio::time::timeout(Duration::from_millis(500), req).await;
        assert!(
            resp.is_ok(),
            "single-model permit release must not lock AutoAdmissionBound::state"
        );
        assert_eq!(resp.unwrap().unwrap().unwrap().status(), StatusCode::OK);
    }
    drop(state_guard);

    let slot_after = Arc::clone(
        bound
            .outer_slots
            .load()
            .get("model-a")
            .expect("served model slot retained at count 0"),
    );
    assert!(
        Arc::ptr_eq(&slot_before, &slot_after),
        "non-overlapping single-model requests must reuse the pre-populated slot without reallocation"
    );
    assert_eq!(slot_after.state.load(Ordering::Acquire), 0);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives real HTTP buffered wildcard /v1/rerank against a saturated model gate FIFO"
)]
async fn per_model_auto_bound_buffered_wildcard_rerank_respects_model_gate_fifo_and_capacity() {
    use openai_protocol::{model_card::ModelCard, worker::WorkerType};
    use smg_worker::worker::ConnectionMode;

    use crate::routers::{
        grpc::backend_client::BasicWorkerBuilder, http::router::Router as HttpRouter, RouterTrait,
    };

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (chat_tx, mut chat_rx) = mpsc::unbounded_channel::<oneshot::Sender<()>>();
    let (rerank_tx, mut rerank_rx) = mpsc::unbounded_channel::<oneshot::Sender<()>>();
    let backend = Router::new()
        .route(
            "/v1/chat/completions",
            post({
                let chat_tx = chat_tx.clone();
                move || {
                    let chat_tx = chat_tx.clone();
                    async move {
                        let (rel_tx, rel_rx) = oneshot::channel();
                        let _ = chat_tx.send(rel_tx);
                        let _ = rel_rx.await;
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(Body::from(r#"{"id":"ok","choices":[]}"#))
                            .unwrap()
                    }
                }
            }),
        )
        .route(
            "/v1/rerank",
            post(move || {
                let rerank_tx = rerank_tx.clone();
                async move {
                    let (rel_tx, rel_rx) = oneshot::channel();
                    let _ = rerank_tx.send(rel_tx);
                    let _ = rel_rx.await;
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"results":[{"index":0,"relevance_score":0.9}]}"#,
                        ))
                        .unwrap()
                }
            }),
        );
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, backend).await;
    });

    let mut config = RouterConfig {
        queue_size: Some(2),
        queue_timeout_secs: 30,
        disable_retries: true,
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
        .register(named_window_worker(
            &format!("http://{addr}"),
            "model-a",
            Some(2),
        ))
        .expect("register a1");
    let b_grpc: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://b1:8000")
            .status(WorkerStatus::Ready)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("model-b"))
            .label("max_running_requests", "2")
            .build(),
    );
    ctx.worker_registry.register(b_grpc).expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;
    let gate_a = gate_bucket(bound, "model-a");

    let router: Arc<dyn RouterTrait> = Arc::new(HttpRouter::new(&ctx).await.expect("http router"));
    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
    let state = Arc::new(AppState {
        secret_sources: Default::default(),
        secrets: None,
        router,
        probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
        context: Arc::clone(&ctx),
        admission_queue: Some(queue),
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

    let a1 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    let rel_a1 = tokio::time::timeout(Duration::from_secs(5), chat_rx.recv())
        .await
        .expect("a1 hits mock backend")
        .expect("chat channel open");

    let a2 = tokio::spawn(app.clone().oneshot(chat_request("model-a")));
    wait_for_bucket_waiters(&gate_a, 1).await;

    let rerank_req = Request::builder()
        .method("POST")
        .uri("/v1/rerank")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"query":"q","documents":["d1"]}"#))
        .unwrap();
    let rerank = tokio::spawn(app.clone().oneshot(rerank_req));

    tokio::time::timeout(Duration::from_secs(5), async {
        while gate_a.waiter_count() != 2 {
            if let Ok(rel) = rerank_rx.try_recv() {
                let _ = rel.send(());
                panic!("buffered wildcard /v1/rerank jumped model-a's saturated gate FIFO");
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("wildcard rerank waits behind named waiter in model-a FIFO");
    assert!(
        rerank_rx.try_recv().is_err(),
        "wildcard rerank must not dispatch before its FIFO turn"
    );

    let _ = rel_a1.send(());
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);
    let rel_a2 = tokio::time::timeout(Duration::from_secs(5), chat_rx.recv())
        .await
        .expect("named a2 waiter enters ahead of wildcard rerank")
        .expect("chat channel open");
    assert!(
        rerank_rx.try_recv().is_err(),
        "wildcard rerank must stay behind named a2 in FIFO order"
    );

    let _ = rel_a2.send(());
    assert_eq!(a2.await.unwrap().unwrap().status(), StatusCode::OK);
    let rel_rerank = tokio::time::timeout(Duration::from_secs(5), rerank_rx.recv())
        .await
        .expect("wildcard rerank dispatches once a2 finishes")
        .expect("rerank channel open");
    let _ = rel_rerank.send(());
    let rerank_resp = rerank.await.unwrap().unwrap();
    assert_eq!(rerank_resp.status(), StatusCode::OK);
    drop(rerank_resp);
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    server.abort();
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives real HTTP PD buffered wildcard /generate against a saturated model gate FIFO"
)]
async fn per_model_auto_bound_http_pd_buffered_wildcard_generate_respects_model_gate_fifo() {
    use openai_protocol::{
        model_card::ModelCard,
        worker::{RuntimeType, WorkerType},
    };
    use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, worker::ConnectionMode};

    use crate::{
        config::{PolicyConfig, RoutingMode},
        routers::{
            grpc::backend_client::BasicWorkerBuilder, http::pd_router::PDRouter, RouterTrait,
        },
    };

    let prefill_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let prefill_addr = prefill_listener.local_addr().unwrap();
    let prefill_srv = tokio::spawn(async move {
        let app = Router::new().route(
            "/generate",
            post(|| async {
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"prefill-ok"}"#))
                    .unwrap()
            }),
        );
        let _ = axum::serve(prefill_listener, app).await;
    });

    let decode_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let decode_addr = decode_listener.local_addr().unwrap();
    let (decode_tx, mut decode_rx) = mpsc::unbounded_channel::<(String, oneshot::Sender<()>)>();
    let decode_srv = tokio::spawn(async move {
        let app = Router::new().route(
            "/generate",
            post(move |body: String| {
                let decode_tx = decode_tx.clone();
                async move {
                    let (rel_tx, rel_rx) = oneshot::channel();
                    let _ = decode_tx.send((body, rel_tx));
                    let _ = rel_rx.await;
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"text":"decode-ok"}"#))
                        .unwrap()
                }
            }),
        );
        let _ = axum::serve(decode_listener, app).await;
    });

    let mut config = RouterConfig {
        enable_igw: false,
        connection_mode: ConnectionMode::Http,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        policy: PolicyConfig::RoundRobin,
        queue_size: Some(2),
        queue_timeout_secs: 30,
        disable_retries: true,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = ctx.auto_bound.as_ref().expect("auto bound");

    let mk_pd = |url: &str,
                 wt: WorkerType,
                 model: &str,
                 proto: &str,
                 window: Option<u16>,
                 trip: bool|
     -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(url)
            .status(WorkerStatus::Ready)
            .worker_type(wt)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new(model))
            .label("pairing_protocol", proto);
        if let Some(n) = window {
            b = b.label("max_running_requests", n.to_string());
        }
        if trip {
            b = b.circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(60),
                window_duration: Duration::from_secs(60),
            });
        }
        let w: Arc<dyn Worker> = Arc::new(b.build());
        if trip {
            w.record_outcome(503);
        }
        w
    };
    ctx.worker_registry
        .register(mk_pd(
            &format!("http://{prefill_addr}"),
            WorkerType::Prefill,
            "model-a",
            "proto-a",
            None,
            false,
        ))
        .expect("register pa");
    ctx.worker_registry
        .register(mk_pd(
            &format!("http://{decode_addr}"),
            WorkerType::Decode,
            "model-a",
            "proto-a",
            Some(2),
            false,
        ))
        .expect("register da");
    ctx.worker_registry
        .register(mk_pd(
            "http://pb:8000",
            WorkerType::Prefill,
            "model-b",
            "proto-b",
            None,
            true,
        ))
        .expect("register pb");
    ctx.worker_registry
        .register(mk_pd(
            "http://db:8000",
            WorkerType::Decode,
            "model-b",
            "proto-b",
            Some(2),
            false,
        ))
        .expect("register db");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;
    assert!(
        effective_generate_model(&ctx, None, UNKNOWN_MODEL_ID).is_none(),
        "multi-model HTTP PD fleet must leave model-less /generate as a wildcard"
    );
    let gate_a = gate_bucket(bound, "model-a");

    let router: Arc<dyn RouterTrait> = Arc::new(PDRouter::new(&ctx).await.expect("pd router"));
    let queue = Arc::new(AdmissionQueue::new(2, Duration::from_secs(30)));
    let state = Arc::new(AppState {
        secret_sources: Default::default(),
        secrets: None,
        router,
        probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
        context: Arc::clone(&ctx),
        admission_queue: Some(queue),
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

    let named_gen = |tag: &str| {
        Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .body(Body::from(format!(
                r#"{{"model":"model-a","text":"{tag}"}}"#
            )))
            .unwrap()
    };
    let a1 = tokio::spawn(app.clone().oneshot(named_gen("a1")));
    let (body_a1, rel_a1) = tokio::time::timeout(Duration::from_secs(5), decode_rx.recv())
        .await
        .expect("a1 hits decode")
        .expect("decode channel open");
    assert!(body_a1.contains("a1"));

    let a2 = tokio::spawn(app.clone().oneshot(named_gen("a2")));
    wait_for_bucket_waiters(&gate_a, 1).await;

    let wild_req = Request::builder()
        .method("POST")
        .uri("/generate")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"text":"wild"}"#))
        .unwrap();
    let wild = tokio::spawn(app.clone().oneshot(wild_req));

    tokio::time::timeout(Duration::from_secs(5), async {
        while gate_a.waiter_count() != 2 {
            if let Ok((body, rel)) = decode_rx.try_recv() {
                let _ = rel.send(());
                panic!(
                    "buffered HTTP PD wildcard /generate jumped model-a's saturated gate FIFO: {body}"
                );
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("wildcard PD /generate waits behind named waiter in model-a FIFO");
    assert!(decode_rx.try_recv().is_err());

    let _ = rel_a1.send(());
    assert_eq!(a1.await.unwrap().unwrap().status(), StatusCode::OK);
    let (body_a2, rel_a2) = tokio::time::timeout(Duration::from_secs(5), decode_rx.recv())
        .await
        .expect("named a2 enters ahead of wildcard PD /generate")
        .expect("decode channel open");
    assert!(body_a2.contains("a2"));
    assert!(decode_rx.try_recv().is_err());

    let _ = rel_a2.send(());
    assert_eq!(a2.await.unwrap().unwrap().status(), StatusCode::OK);
    let (body_wild, rel_wild) = tokio::time::timeout(Duration::from_secs(5), decode_rx.recv())
        .await
        .expect("wildcard PD /generate enters once a2 finishes")
        .expect("decode channel open");
    assert!(body_wild.contains("wild"));
    let _ = rel_wild.send(());
    let wild_resp = wild.await.unwrap().unwrap();
    assert_eq!(wild_resp.status(), StatusCode::OK);
    drop(wild_resp);
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    prefill_srv.abort();
    decode_srv.abort();
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives real HTTP wildcard retry across two models on separate mock backends"
)]
async fn per_model_auto_bound_wildcard_retry_releases_first_model_and_charges_retry_model() {
    use crate::{
        config::{PolicyConfig, RetryConfig},
        routers::{http::router::Router as HttpRouter, RouterTrait},
    };

    let failed_first = Arc::new(AtomicBool::new(false));
    let first_model = Arc::new(Mutex::new(None::<&'static str>));
    let second_model = Arc::new(Mutex::new(None::<&'static str>));
    let (second_hit_tx, second_hit_rx) = oneshot::channel::<()>();
    let (second_rel_tx, second_rel_rx) = oneshot::channel::<()>();
    let second_hit_tx = Arc::new(Mutex::new(Some(second_hit_tx)));
    let second_rel_rx = Arc::new(tokio::sync::Mutex::new(Some(second_rel_rx)));

    let spawn_backend = |name: &'static str| {
        let failed_first = Arc::clone(&failed_first);
        let first_model = Arc::clone(&first_model);
        let second_model = Arc::clone(&second_model);
        let second_hit_tx = Arc::clone(&second_hit_tx);
        let second_rel_rx = Arc::clone(&second_rel_rx);
        async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let app = Router::new()
                    .route(
                        "/v1/rerank",
                        post(move || {
                            let failed_first = Arc::clone(&failed_first);
                            let first_model = Arc::clone(&first_model);
                            let second_model = Arc::clone(&second_model);
                            let second_hit_tx = Arc::clone(&second_hit_tx);
                            let second_rel_rx = Arc::clone(&second_rel_rx);
                            async move {
                                if !failed_first.swap(true, Ordering::SeqCst) {
                                    *first_model.lock() = Some(name);
                                    return Response::builder()
                                        .status(StatusCode::SERVICE_UNAVAILABLE)
                                        .body(Body::from("retry"))
                                        .unwrap();
                                }
                                *second_model.lock() = Some(name);
                                if let Some(tx) = second_hit_tx.lock().take() {
                                    let _ = tx.send(());
                                }
                                if let Some(rx) = second_rel_rx.lock().await.take() {
                                    let _ = rx.await;
                                }
                                Response::builder()
                                    .status(StatusCode::OK)
                                    .header("content-type", "application/json")
                                    .body(Body::from(
                                        r#"{"results":[{"index":0,"relevance_score":0.9}]}"#,
                                    ))
                                    .unwrap()
                            }
                        }),
                    )
                    .route(
                        "/v1/chat/completions",
                        post(move || async move {
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "application/json")
                                .body(Body::from(format!(r#"{{"id":"{name}","choices":[]}}"#)))
                                .unwrap()
                        }),
                    );
                let _ = axum::serve(listener, app).await;
            });
            (addr, server)
        }
    };
    let (addr_a, server_a) = spawn_backend("model-a").await;
    let (addr_b, server_b) = spawn_backend("model-b").await;

    let mut config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        queue_size: Some(0),
        disable_retries: false,
        retry: RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            max_backoff_ms: 5,
            backoff_multiplier: 1.0,
            jitter_factor: 0.0,
        },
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
        .register(named_window_worker(
            &format!("http://{addr_a}"),
            "model-a",
            Some(2),
        ))
        .expect("register a1");
    ctx.worker_registry
        .register(named_window_worker(
            &format!("http://{addr_b}"),
            "model-b",
            Some(2),
        ))
        .expect("register b1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    wait_for_model_gate(bound, "model-b", Some(1.0)).await;

    let router: Arc<dyn RouterTrait> = Arc::new(HttpRouter::new(&ctx).await.expect("http router"));
    let state = Arc::new(AppState {
        secret_sources: Default::default(),
        secrets: None,
        router,
        probe_state: ProbeState::new(ctx.inflight_tracker.clone()),
        context: Arc::clone(&ctx),
        admission_queue: None,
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

    let rerank_req = Request::builder()
        .method("POST")
        .uri("/v1/rerank")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"query":"q","documents":["d1"]}"#))
        .unwrap();
    let rerank = tokio::spawn(app.clone().oneshot(rerank_req));
    tokio::time::timeout(Duration::from_secs(5), second_hit_rx)
        .await
        .expect("wildcard retry reaches second model after first returns 503")
        .expect("channel open");
    let first = first_model.lock().expect("first model recorded");
    let second = second_model.lock().expect("second model recorded");
    assert_ne!(first, second, "retry must move to the other model");
    let gate_first = gate_bucket(bound, first);
    let gate_second = gate_bucket(bound, second);

    assert_eq!(
        gate_first.available_tokens(),
        1.0,
        "first model must be released once retry moves to second model"
    );
    assert_eq!(
        gate_second.available_tokens(),
        0.0,
        "second model must be charged while serving the wildcard retry"
    );
    assert_eq!(
        app.clone()
            .oneshot(chat_request(first))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        app.clone()
            .oneshot(chat_request(second))
            .await
            .unwrap()
            .status(),
        StatusCode::TOO_MANY_REQUESTS
    );

    let _ = second_rel_tx.send(());
    let rerank_resp = rerank.await.unwrap().unwrap();
    assert_eq!(rerank_resp.status(), StatusCode::OK);
    drop(rerank_resp);
    wait_for_model_gate(bound, second, Some(1.0)).await;
    assert_eq!(
        app.clone()
            .oneshot(chat_request(second))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    server_a.abort();
    server_b.abort();
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test spawns an untagged request while a removed named model stream is open"
)]
async fn per_model_auto_bound_removing_named_model_does_not_charge_untagged_singleton() {
    let mut config = RouterConfig {
        queue_size: Some(0),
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

    let id_a = ctx
        .worker_registry
        .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
        .expect("register a1");
    ctx.worker_registry
        .register(named_window_worker(
            "http://u1:8000",
            UNKNOWN_MODEL_ID,
            Some(2),
        ))
        .expect("register untagged u1");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;

    let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
    let (tx_a1, body_a1) = open_streaming_chat(&app, &mut entered, "model-a").await;

    ctx.worker_registry.remove(&id_a);
    wait_for_model_gate(bound, "model-a", None).await;
    assert_eq!(
        outer.available_tokens(),
        1.0,
        "removing model-a must not charge its live stream against the untagged singleton's slot"
    );

    let untagged_req = tokio::spawn(app.clone().oneshot(model_less_generate_request()));
    let (_, _, reply_u) = tokio::time::timeout(Duration::from_secs(5), entered.recv())
        .await
        .expect("untagged singleton admits while removed model-a stream is still open")
        .expect("channel open");
    let _ = reply_u.send(Response::new(Body::from("ok")));
    assert_eq!(
        untagged_req.await.unwrap().unwrap().status(),
        StatusCode::OK
    );

    close_stream(tx_a1, body_a1).await;
    assert_eq!(outer.available_tokens(), 1.0);

    // A previously carried retired gate (from a holding spec) must also be uncarried when the
    // hold lifts onto a bounded untagged singleton.
    let id_a2 = ctx
        .worker_registry
        .register(named_window_worker("http://a2:8000", "model-a", Some(2)))
        .expect("register a2");
    wait_for_model_gate(bound, "model-a", Some(1.0)).await;
    let (tx_a2, body_a2) = open_streaming_chat(&app, &mut entered, "model-a").await;
    bound.set_spec(true, false);
    ctx.worker_registry.remove(&id_a2);
    tokio::time::timeout(Duration::from_secs(5), async {
        while bound.state.lock().window_sum != Some(2) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("capacity tracker observes untagged singleton after model-a removal");
    bound.set_spec(false, false);
    assert_eq!(
        outer.available_tokens(),
        1.0,
        "lifting a hold onto a bounded untagged singleton must uncarry unrelated retired streams"
    );
    close_stream(tx_a2, body_a2).await;
    assert_eq!(outer.available_tokens(), 1.0);
}

#[tokio::test]
async fn per_model_auto_bound_http_pd_effective_generate_model_reads_zero_workers() {
    use std::sync::atomic::AtomicUsize;

    use openai_protocol::{model_card::ModelCard, worker::WorkerType};
    use smg_worker::{test_support::counting_url_and_metadata_reads, worker::ConnectionMode};

    use crate::{config::RoutingMode, routers::grpc::backend_client::BasicWorkerBuilder};

    let mut config = RouterConfig {
        enable_igw: false,
        connection_mode: ConnectionMode::Http,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );

    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    let mk_pd = |url: &str, wt: WorkerType, model: &str, proto: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .status(WorkerStatus::Ready)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new(model))
                .label("pairing_protocol", proto)
                .build(),
        );
        counting_url_and_metadata_reads(w, Arc::clone(&url_reads), Arc::clone(&metadata_reads))
    };
    ctx.worker_registry
        .register(mk_pd(
            "http://pa:8000",
            WorkerType::Prefill,
            "model-a",
            "proto-x",
        ))
        .expect("register pa");
    ctx.worker_registry
        .register(mk_pd(
            "http://da:8000",
            WorkerType::Decode,
            "model-a",
            "proto-x",
        ))
        .expect("register da");
    ctx.worker_registry
        .register(mk_pd(
            "http://du:8000",
            WorkerType::Decode,
            UNKNOWN_MODEL_ID,
            "proto-y",
        ))
        .expect("register du");

    url_reads.store(0, Ordering::SeqCst);
    metadata_reads.store(0, Ordering::SeqCst);
    assert_eq!(
        effective_generate_model(&ctx, None, UNKNOWN_MODEL_ID).as_deref(),
        Some("model-a")
    );
    assert_eq!(
        metadata_reads.load(Ordering::SeqCst),
        0,
        "effective_generate_model must read a published O(1) summary without touching worker metadata"
    );
    assert_eq!(
        url_reads.load(Ordering::SeqCst),
        0,
        "effective_generate_model must read a published O(1) summary without touching worker urls"
    );
}

#[test]
fn per_model_auto_bound_no_gate_race_shed_records_only_rejected_not_allowed() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut config = RouterConfig {
                queue_size: Some(0),
                ..RouterConfig::default()
            };
            config.health_check.disable_health_check = true;
            let ctx = Arc::new(
                AppContext::from_config(config, 30, None, None)
                    .await
                    .expect("app context"),
            );
            let bound = Arc::clone(ctx.auto_bound.as_ref().expect("auto bound"));
            let outer = ctx.rate_limiter.as_ref().expect("rate limiter");

            ctx.worker_registry
                .register(named_window_worker("http://a1:8000", "model-a", Some(2)))
                .expect("register a1");
            wait_for_tokens(outer, 1.0).await;

            let (app, mut entered) = gated_app(Arc::clone(&ctx), None);
            let held_permit = Arc::new(Mutex::new(None::<TokenPermit>));
            bound.set_before_tag_ungated({
                let bound = Arc::clone(&bound);
                let held_permit = Arc::clone(&held_permit);
                move || {
                    bound.update(|s| {
                        s.window_sum = None;
                        s.model_sums = vec![(Arc::from("model-a"), 2), (Arc::from("model-b"), 2)];
                    });
                    let gate_a = gate_bucket(&bound, "model-a");
                    *held_permit.lock() = Some(
                        TokenPermit::try_acquire(gate_a, 1.0).expect("a2 takes model-a sole slot"),
                    );
                }
            });

            let resp = app.clone().oneshot(chat_request("model-a")).await.unwrap();
            assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
            assert!(entered.try_recv().is_err());

            let rendered = handle.render();
            assert_metric_line(
                &rendered,
                "smg_http_rate_limit_total{result=\"rejected\"}",
                "1",
            );
            assert!(
                !rendered.contains("smg_http_rate_limit_total{result=\"allowed\"}"),
                "shed gate-publication retry must not also count as allowed:\n{rendered}"
            );

            drop(held_permit.lock().take());
        });
    });
}

#[tokio::test(start_paused = true)]
async fn per_model_auto_bound_wildcard_selected_wait_honors_remaining_timeout_and_is_non_retryable()
{
    use smg_external_router::retry::is_retryable_response;

    let mut config = RouterConfig {
        queue_size: Some(1),
        queue_timeout_secs: 30,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let bound = Arc::clone(ctx.auto_bound.as_ref().expect("auto bound"));
    let outer = Arc::clone(ctx.rate_limiter.as_ref().expect("rate limiter"));
    let queue = Arc::new(AdmissionQueue::new(1, Duration::from_secs(30)));

    bound.update(|s| {
        s.window_sum = None;
        s.model_sums = vec![(Arc::from("model-a"), 2), (Arc::from("model-b"), 2)];
    });
    let gate_a = gate_bucket(&bound, "model-a");
    let _hold_a = TokenPermit::try_acquire(Arc::clone(&gate_a), 1.0).expect("saturate model-a");

    let outer_p = TokenPermit::try_acquire(Arc::clone(&outer), 1.0).expect("outer permit");
    let cell = OuterPermit::scope(
        outer_p,
        true,
        Some(Duration::from_secs(10)),
        Some(Arc::clone(&bound)),
        Some(Arc::clone(&queue)),
    );
    if let Some(mut o) = cell.take() {
        o.wildcard = true;
        cell.set(Some(o));
    }

    let resp = OUTER
        .scope(cell, async {
            match admit_selected_model("model-a", None) {
                SelectedAdmission::Wait(mut wait) => {
                    let mut cx = Context::from_waker(std::task::Waker::noop());
                    assert!(wait.as_mut().poll(&mut cx).is_pending());
                    assert_eq!(gate_a.waiter_count(), 1);
                    tokio::time::advance(Duration::from_secs(10)).await;
                    wait.await.expect_err("must time out at remaining 10s")
                }
                SelectedAdmission::Ready => panic!("saturated gate must not admit immediately"),
                SelectedAdmission::Shed(r) => panic!("expected wait, got shed {}", r.status()),
            }
        })
        .await;
    assert_eq!(resp.status(), ADMISSION_QUEUE_TIMEOUT_STATUS);
    assert!(
        !is_retryable_response(&resp),
        "selected-model admission shed must be marked non-retryable"
    );
}
