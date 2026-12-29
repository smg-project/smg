#![expect(
    clippy::disallowed_methods,
    reason = "unit tests spawn loopback mock tasks and assert on test setup"
)]

use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    },
};

use axum::http::StatusCode;
use mock_worker::{
    config::{Config, SchedulerWire},
    grpc::serve_with_realtime_until,
    realtime::MockRealtimeService,
};
use openai_protocol::{
    model_card::ModelCard,
    worker::{WorkerModels, WorkerStatus},
    UNKNOWN_MODEL_ID,
};
use smg_grand_central::document::PolicySpec;
use smg_grpc_client::{NoopTraceInjector, RealtimeOpenOutcome};
use smg_worker::{
    identity::basic::{RuntimeType, WorkerType},
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    realtime::{
        RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation, RealtimeSessionLimits,
        RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
    },
    runtime::StallReason,
    test_support::{counting_url_reads, no_health_check},
};
use tokio::sync::{oneshot, watch};

use super::*;
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    middleware::request_id::OWN_REQUEST_ID,
    routers::{
        common::{
            place_request::stated_facts,
            placement::{
                hold::{engine_under, holding_engine},
                tests::{engine_on, hearing_engine_on},
            },
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "Qwen/Qwen3-ASR-1.7B";
const A: &str = "grpc://a:50051";
const B: &str = "grpc://b:50052";

fn caps(model: &str, max_sessions: u32, dp_size: u32, ranks: Vec<u32>) -> String {
    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: model.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions,
        data_parallel_size: dp_size,
        available_dp_ranks: ranks,
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("valid native capabilities")
}

fn native_worker(url: &str, max_sessions: u32) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, max_sessions, 1, vec![0]),
        )
}

fn register(registry: &WorkerRegistry, builder: BasicWorkerBuilder) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    worker.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::clone(&worker));
    registry
        .get_by_url(worker.url())
        .expect("registered worker")
}

fn make_placer() -> (
    Arc<WorkerRegistry>,
    Arc<PolicyRegistry>,
    GatewayRealtimePlacer,
) {
    let workers = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let placer = GatewayRealtimePlacer::new(Arc::clone(&workers), Arc::clone(&policies));
    (workers, policies, placer)
}

fn native_req<'a>(model: &'a str, timeout: Duration) -> RealtimePlacementRequest<'a> {
    RealtimePlacementRequest {
        setup_timeout: timeout,
        ..RealtimePlacementRequest::native_grpc(model, RealtimeOperation::Transcription)
    }
}

fn noop_traces() -> BoxedTraceInjector {
    Arc::new(NoopTraceInjector)
}

async fn spawn_mock_realtime(max_sessions: u32) -> (SocketAddr, oneshot::Sender<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let mock_caps = MockRealtimeService::default_capabilities("vllm", MODEL, max_sessions);
    let mock = MockRealtimeService::supported(mock_caps);
    let cfg = Config {
        grpc_wire: SchedulerWire::Vllm,
        model_id: MODEL.to_owned(),
        ..Config::default()
    };
    let (tx, rx) = oneshot::channel();
    tokio::spawn(serve_with_realtime_until(
        Arc::new(cfg),
        listener,
        Some(mock),
        async move {
            let _ = rx.await;
        },
    ));
    (addr, tx)
}

#[test]
fn eligibility_filters_transport_version_caps_and_wildcard_model() {
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let valid = native_worker(A, 2).build();
    let (resolved, rank) =
        resolve_native_realtime_eligibility(&valid, MODEL, filter).expect("eligible");
    assert_eq!(resolved.max_sessions, 2);
    assert_eq!(rank, Some(0));
    assert!(!is_http_realtime_eligible(&valid));

    let http_relay = BasicWorkerBuilder::new("http://h:8000")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .label("realtime", "true")
        .health_config(no_health_check())
        .build();
    assert!(is_http_realtime_eligible(&http_relay));
    assert!(!is_native_realtime_eligible(&http_relay, MODEL, filter));

    let grpc_relay_only = BasicWorkerBuilder::new("grpc://r:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new(MODEL))
        .label("realtime", "true")
        .health_config(no_health_check())
        .build();
    assert!(!is_native_realtime_eligible(
        &grpc_relay_only,
        MODEL,
        filter
    ));

    let zmq = BasicWorkerBuilder::new("ipc://zmq")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Zmq)
        .model(ModelCard::new(MODEL))
        .label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 2, 1, vec![0]),
        )
        .health_config(no_health_check())
        .build();
    assert!(!is_native_realtime_eligible(&zmq, MODEL, filter));

    let raw_zero =
        caps(MODEL, 1, 1, vec![0]).replacen("\"max_sessions\":1", "\"max_sessions\":0", 1);
    assert!(NativeRealtimeCapabilities::decode_label(&raw_zero).is_err());
    let zero_cap = BasicWorkerBuilder::new("grpc://z:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .label(REALTIME_NATIVE_CAPABILITIES_LABEL, raw_zero)
        .build();
    assert!(!is_native_realtime_eligible(&zero_cap, MODEL, filter));

    let wrong_version = RealtimeRouteFilter {
        protocol_version: REALTIME_PROTOCOL_VERSION + 1,
        ..filter
    };
    assert!(!is_native_realtime_eligible(&valid, MODEL, wrong_version));

    let wildcard = BasicWorkerBuilder::new("grpc://w:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 1, 1, vec![0]),
        )
        .build();
    assert!(is_native_realtime_eligible(&wildcard, MODEL, filter));
    assert!(is_native_realtime_eligible(
        &wildcard,
        UNKNOWN_MODEL_ID,
        filter
    ));
    assert!(!is_native_realtime_eligible(
        &wildcard,
        "other-model",
        filter
    ));
}

#[tokio::test]
async fn connect_realtime_client_rejects_non_grpc_and_connects_to_grpc() {
    let http = BasicWorkerBuilder::new("http://127.0.0.1:9")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .build();
    let err = connect_realtime_client(&http, noop_traces())
        .await
        .err()
        .expect("HTTP worker cannot open native gRPC realtime client");
    assert!(matches!(err, RealtimePlacementError::ConnectFailed { .. }));

    let zmq = BasicWorkerBuilder::new("ipc:///tmp/smg-nonexistent-rt.sock")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Zmq)
        .health_config(no_health_check())
        .build();
    let err = connect_realtime_client(&zmq, noop_traces())
        .await
        .err()
        .expect("ZMQ worker cannot open native gRPC realtime client");
    assert!(matches!(err, RealtimePlacementError::ConnectFailed { .. }));

    let (addr, _stop) = spawn_mock_realtime(2).await;
    let grpc = native_worker(&format!("grpc://{addr}"), 2).build();
    let client = connect_realtime_client(&grpc, noop_traces())
        .await
        .expect("connect to mock gRPC worker");
    let probed = client
        .probe_capabilities()
        .await
        .expect("probe ok")
        .expect("supported");
    assert_eq!(probed.model_id, MODEL);

    let open = smg_grpc_client::realtime_proto::OpenSession {
        session_id: "sess-connect".to_owned(),
        protocol_version: REALTIME_PROTOCOL_VERSION,
        model_id: MODEL.to_owned(),
        operation: smg_grpc_client::realtime_proto::RealtimeOperation::Transcription as i32,
        input_format: Some(smg_grpc_client::realtime_proto::AudioFormat {
            encoding: smg_grpc_client::realtime_proto::AudioEncoding::PcmS16le as i32,
            sample_rate_hz: 16_000,
            channels: 1,
        }),
        turn_detection: smg_grpc_client::realtime_proto::TurnDetectionMode::Manual as i32,
        dp_rank: Some(0),
        language: None,
        prompt: None,
        include_provisional_partials: false,
    };
    let outcome = client.open_session(open, 8).await.expect("open RPC ok");
    assert!(matches!(outcome, RealtimeOpenOutcome::Opened { .. }));
}

#[tokio::test]
async fn slot_lifecycle_counts_pending_live_and_processing_separately() {
    let (workers, _, placer) = make_placer();
    let a = register(&workers, native_worker(A, 2));

    let mut placed = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("placed");
    assert_eq!(placed.lease.phase(), RealtimeLeasePhase::Pending);
    assert_eq!(a.load(), 1);
    assert_eq!(
        placer.worker_counts(a.as_ref()),
        RealtimeWorkerSlotCounts {
            pending: 1,
            live: 0,
            processing: 0,
        }
    );

    placed.lease.mark_dispatched().expect("dispatched");
    placed.lease.mark_dispatched().expect("idempotent");
    assert_eq!(placed.lease.phase(), RealtimeLeasePhase::Dispatched);
    assert_eq!(a.load(), 1);

    placed.lease.mark_live(0).expect("live");
    placed.lease.mark_live(0).expect("idempotent live");
    assert_eq!(placed.lease.phase(), RealtimeLeasePhase::Live);
    assert_eq!(placed.lease.dp_rank(), Some(0));
    assert_eq!(a.load(), 1);
    assert_eq!(
        placer.worker_counts(a.as_ref()),
        RealtimeWorkerSlotCounts {
            pending: 0,
            live: 1,
            processing: 0,
        }
    );

    let p1 = placed.lease.begin_processing();
    let p2 = placed.lease.begin_processing();
    assert_eq!(a.load(), 1, "processing must not increment load");
    assert_eq!(placer.worker_counts(a.as_ref()).processing, 2);
    drop(p1);
    assert_eq!(placer.worker_counts(a.as_ref()).processing, 1);

    // Drop lease before remaining processing guard to verify no underflow and delayed eviction.
    drop(placed);
    assert_eq!(a.load(), 0);
    assert_eq!(
        placer.worker_counts(a.as_ref()),
        RealtimeWorkerSlotCounts {
            pending: 0,
            live: 0,
            processing: 1,
        }
    );
    drop(p2);
    assert_eq!(
        placer.worker_counts(a.as_ref()),
        RealtimeWorkerSlotCounts::default()
    );
    assert_eq!(placer.totals(), RealtimeWorkerSlotCounts::default());
    assert_eq!(placer.tracker.entries.len(), 0);
}

#[test]
fn for_test_guard_fires_release_hook_once() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook_seen = Arc::clone(&seen);
    let mut guard = RealtimeLeaseGuard::for_test(
        MODEL,
        Some(1),
        None,
        Some(Box::new(move |phase| {
            hook_seen.lock().expect("lock").push(phase);
        })),
    );
    guard.mark_live(2).expect("promote");
    assert_eq!(guard.dp_rank(), Some(2));
    guard.release();
    assert_eq!(*seen.lock().expect("lock"), vec![RealtimeLeasePhase::Live]);
}

#[tokio::test]
async fn in_place_replacement_shares_runtime_counts_without_stale_release() {
    let (workers, _, placer) = make_placer();
    let first = register(&workers, native_worker(A, 1));
    let mut held = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("first slot");
    held.lease.mark_live(0).expect("live");

    let replaced = register(&workers, native_worker(A, 1).label("rev", "2"));
    assert_eq!(
        placer.worker_counts(replaced.as_ref()).live,
        1,
        "replacement shares runtime identity and live count"
    );
    let err = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect_err("cap remains enforced across replacement");
    assert!(matches!(
        err,
        RealtimePlacementError::CapacityExhausted { .. }
    ));

    // Drop stale first guard and verify counts stay balanced with no underflow.
    drop(held);
    assert_eq!(first.load(), 0);
    assert_eq!(replaced.load(), 0);
    assert_eq!(placer.worker_counts(replaced.as_ref()).reserved(), 0);
}

#[tokio::test]
async fn classic_mode_picks_least_loaded_and_resolves_alias() {
    let (workers, _, placer) = make_placer();
    let a = register(
        &workers,
        native_worker(A, 4).model(ModelCard::new(MODEL).with_alias("asr-alias")),
    );
    let b = register(
        &workers,
        native_worker(B, 4).model(ModelCard::new(MODEL).with_alias("asr-alias")),
    );
    let _busy = WorkerLoadGuard::with_key(Arc::clone(&a), None);

    let first = placer
        .place(&native_req("asr-alias", Duration::ZERO))
        .await
        .expect("placed");
    assert_eq!(first.canonical_model, MODEL);
    assert_eq!(first.worker.url(), B);
    assert_eq!((a.load(), b.load()), (1, 1));
}

#[tokio::test]
async fn classic_mode_concurrent_race_admits_one_for_single_slot() {
    let (workers, _, placer) = make_placer();
    let placer = Arc::new(placer);
    let a = register(&workers, native_worker(A, 1));

    let barrier = Arc::new(tokio::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let placer = Arc::clone(&placer);
        let barrier = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            placer.place(&native_req(MODEL, Duration::ZERO)).await
        }));
    }
    let mut winners = Vec::new();
    let mut exhausted = 0usize;
    for handle in handles {
        match handle.await.expect("join") {
            Ok(p) => winners.push(p),
            Err(RealtimePlacementError::CapacityExhausted { .. }) => exhausted += 1,
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert_eq!(winners.len(), 1);
    assert_eq!(exhausted, 7);
    assert_eq!(a.load(), 1);
    drop(winners);
    assert_eq!(a.load(), 0);
}

#[tokio::test(start_paused = true)]
async fn classic_mode_bounds_wait_waiter_cap_cancellation_and_drain() {
    let workers = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let placer = Arc::new(
        GatewayRealtimePlacer::new(Arc::clone(&workers), Arc::clone(&policies)).with_max_waiting(1),
    );
    let a = register(&workers, native_worker(A, 1));

    let mut live = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("slot 1");
    live.lease.mark_live(0).expect("live");

    // First waiter consumes the sole waiter permit; second fails fast with CapacityExhausted.
    let waiter = {
        let placer = Arc::clone(&placer);
        tokio::spawn(async move {
            placer
                .place(&native_req(MODEL, Duration::from_secs(5)))
                .await
        })
    };
    tokio::task::yield_now().await;
    let fast_fail = placer
        .place(&native_req(MODEL, Duration::from_secs(5)))
        .await
        .expect_err("waiter cap enforced");
    assert!(matches!(
        fast_fail,
        RealtimePlacementError::CapacityExhausted { .. }
    ));

    // Cancelling the waiter releases the permit so a new waiter can queue and hit SetupTimeout.
    waiter.abort();
    let _ = waiter.await;
    let timed_out = placer
        .place(&native_req(MODEL, Duration::from_millis(50)))
        .await
        .expect_err("bounded timeout");
    assert!(matches!(
        timed_out,
        RealtimePlacementError::SetupTimeout { .. }
    ));
    let resp = timed_out.into_http_response();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        resp.headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    assert_eq!(live.lease.phase(), RealtimeLeasePhase::Live);

    // Draining rejects new opens while keeping the live session untouched.
    a.set_status(WorkerStatus::Draining);
    let drained = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect_err("draining rejected");
    assert!(matches!(
        drained,
        RealtimePlacementError::WorkersUnavailable { .. }
    ));
    assert_eq!(live.lease.phase(), RealtimeLeasePhase::Live);
    assert_eq!(a.load(), 1);
    drop(live);
    assert_eq!(a.load(), 0);
}

#[tokio::test]
async fn embedded_gc_least_requests_ignores_load_report_and_reports_lifecycle() {
    let (workers, policies, placer) = make_placer();
    let a = register(&workers, native_worker(A, 4));
    let b = register(&workers, native_worker(B, 4));

    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    let engine = engine_under(&workers, &spec);
    policies.set_engine(engine);

    let mut heavy = one_rank_load_reqs_only(0, 0.0, 0.0);
    heavy.sampled_at = Some(Instant::now());
    heavy.loads[0].num_running_reqs = 9;
    let (_tx, rx) = watch::channel(LoadSnapshot::from_loads_for_test(vec![(
        A.to_owned(),
        heavy,
    )]));
    engine.set_loads(rx);
    tokio::time::sleep(Duration::from_millis(20)).await;

    // Give B one in-flight guard while A has reported running=9 but load()=0.
    let _busy_b = WorkerLoadGuard::with_key(Arc::clone(&b), None);
    let placed = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("placed");
    assert_eq!(
        placed.worker.url(),
        A,
        "least-requests uses in-flight load, not LoadRow.running"
    );
    assert_eq!(a.load(), 1, "no double-counting with LoadRow");
    drop(placed);

    // Verify Pending drop reports Released and Dispatched/Live drop reports Completed.
    let (workers, policies, placer) = make_placer();
    let a = register(&workers, native_worker(A, 2));
    let heard = hearing_engine_on(&policies);
    let pending = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("pending");
    assert_eq!(a.load(), 1);
    drop(pending);
    assert_eq!(a.load(), 0);
    let events = heard.lock().expect("lock").clone();
    assert_eq!(events.len(), 2, "{events:?}");
    assert_eq!(events[0], "issued");
    assert!(events[1].starts_with("released"), "{events:?}");

    heard.lock().expect("lock").clear();
    let mut live = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("live");
    live.lease.mark_live(0).expect("promote");
    drop(live);
    let events = heard.lock().expect("lock").clone();
    assert_eq!(
        events,
        ["issued", "dispatched Single", "completed Cancelled"]
    );
}

#[tokio::test(start_paused = true)]
async fn embedded_gc_admission_hold_counts_once_and_bounds_wait() {
    let (workers, policies, placer) = make_placer();
    let a = register(&workers, native_worker(A, 4));
    let engine = holding_engine(&workers, 60_000, false);
    policies.set_engine(engine);
    tokio::task::yield_now().await;

    let mut first = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("first admitted");
    assert_eq!(a.load(), 1);

    let timed_out = placer
        .place(&native_req(MODEL, Duration::from_millis(40)))
        .await
        .expect_err("setup_timeout bounds embedded turn wait");
    assert!(matches!(
        timed_out,
        RealtimePlacementError::SetupTimeout { .. }
    ));

    first.lease.mark_live(0).expect("promote");
    let mut lines = Vec::new();
    engine.admission_load_limits(|line| lines.push((line.used, line.ceiling)));
    assert_eq!(lines, [(1.0, 1.0)]);

    let wait_req = native_req(MODEL, Duration::from_secs(5));
    let waiting = placer.place(&wait_req);
    tokio::pin!(waiting);
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut waiting)
            .await
            .is_err()
    );
    drop(first);
    let second = waiting.await.expect("admitted after release");
    assert_eq!(second.worker.url(), A);
}

#[tokio::test]
async fn embedded_gc_never_pins_issued_session_id() {
    let (workers, policies, placer) = make_placer();
    let _a = register(&workers, native_worker(A, 8));
    let _b = register(&workers, native_worker(B, 8));
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"issue_session_id":true}},
        "bindings":[{"match":{"model":"*"},"profile":"p","sessions":"sticky"}]}"#,
    )
    .expect("spec");
    let stages = RouterConfig::default().stage_table(None);
    engine_on(
        &policies,
        smg_grand_central::document::AppliedSpec::validate_in(&spec, &stages, &[]).expect("valid"),
    );
    let mut headers = HeaderMap::new();
    headers.insert(&OWN_REQUEST_ID, HeaderValue::from_static("same-id"));

    let mut urls = Vec::new();
    for _ in 0..4 {
        let mut req = native_req(MODEL, Duration::ZERO);
        req.headers = Some(&headers);
        let placed = placer.place(&req).await.expect("placed");
        urls.push(placed.worker.url().to_owned());
    }
    assert!(urls.iter().any(|u| u != &urls[0]), "{urls:?}");
}

#[tokio::test]
async fn dp_rank_matching_and_partial_engine_exclusion() {
    let (workers, _, placer) = make_placer();
    let r0 = register(
        &workers,
        native_worker("grpc://dp:50051", 2).dp_config(0, 2).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 2, 2, vec![0, 1]),
        ),
    );
    let r1 = register(
        &workers,
        native_worker("grpc://dp:50051", 2).dp_config(1, 2).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 2, 2, vec![0, 1]),
        ),
    );
    let snapshot = workers.get_routing_snapshot(MODEL);
    let routing = snapshot.routing();
    assert_eq!(routing.native_realtime_worker_count(), 2);
    assert_eq!(routing.native_realtime_listener_count(), 1);

    let mut req = native_req(MODEL, Duration::ZERO);
    let excluded = [r0.url().to_owned()];
    req.exclude_workers = &excluded;
    let placed = placer.place(&req).await.expect("sibling rank");
    assert_eq!(placed.worker.url(), r1.url());
    assert_eq!(placed.dp_rank, Some(1));

    let excluded1 = [r1.url().to_owned()];
    let mut req0 = native_req(MODEL, Duration::ZERO);
    req0.exclude_workers = &excluded1;
    let placed0 = placer.place(&req0).await.expect("rank 0");
    assert_eq!(placed0.worker.url(), r0.url());
    assert_eq!(placed0.dp_rank, Some(0));

    let all_excluded = [r0.url().to_owned(), r1.url().to_owned()];
    let mut all_req = native_req(MODEL, Duration::ZERO);
    all_req.exclude_workers = &all_excluded;
    assert!(matches!(
        placer.place(&all_req).await,
        Err(RealtimePlacementError::AllEligibleExcluded { .. })
    ));

    // Unranked multi-rank worker leaves dp_rank unset so the worker chooses; empty ranks -> [0].
    let (workers2, _, placer2) = make_placer();
    let _multi = register(
        &workers2,
        native_worker("grpc://multi:50051", 2).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 2, 2, vec![0, 1]),
        ),
    );
    let picked = placer2
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("multi");
    assert_eq!(picked.dp_rank, None);

    let (workers3, _, placer3) = make_placer();
    let _empty = register(
        &workers3,
        native_worker("grpc://empty:50051", 2).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 2, 1, vec![]),
        ),
    );
    let picked = placer3
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("empty defaults to rank 0");
    assert_eq!(picked.dp_rank, Some(0));
}

#[test]
fn error_helpers_and_display_cover_all_variants() {
    let cases = [
        (
            RealtimePlacementError::ModelNotFound {
                model: MODEL.to_owned(),
            },
            StatusCode::NOT_FOUND,
            placement::MODEL_NOT_FOUND_CODE,
            None,
            false,
        ),
        (
            RealtimePlacementError::NoEligibleWorker {
                model: MODEL.to_owned(),
                reason: "none".to_owned(),
            },
            StatusCode::SERVICE_UNAVAILABLE,
            placement::NO_AVAILABLE_WORKERS_CODE,
            None,
            false,
        ),
        (
            RealtimePlacementError::WorkersUnavailable {
                model: MODEL.to_owned(),
                retry_after_secs: 2,
            },
            StatusCode::SERVICE_UNAVAILABLE,
            placement::NO_AVAILABLE_WORKERS_CODE,
            Some(2),
            true,
        ),
        (
            RealtimePlacementError::AllEligibleExcluded {
                model: MODEL.to_owned(),
                retry_after_secs: 1,
            },
            StatusCode::SERVICE_UNAVAILABLE,
            placement::NO_AVAILABLE_WORKERS_CODE,
            Some(1),
            false,
        ),
        (
            RealtimePlacementError::CapacityExhausted {
                model: MODEL.to_owned(),
                retry_after_secs: 1,
            },
            StatusCode::TOO_MANY_REQUESTS,
            REALTIME_CAPACITY_EXHAUSTED_CODE,
            Some(1),
            true,
        ),
        (
            RealtimePlacementError::SetupTimeout {
                model: MODEL.to_owned(),
                retry_after_secs: 3,
            },
            StatusCode::TOO_MANY_REQUESTS,
            placement::HOLD_TIMEOUT_CODE,
            Some(3),
            true,
        ),
        (
            RealtimePlacementError::ControllerUnavailable {
                model: MODEL.to_owned(),
                reason: "closed",
                retry_after_secs: 1,
            },
            StatusCode::SERVICE_UNAVAILABLE,
            REALTIME_CONTROLLER_UNAVAILABLE_CODE,
            Some(1),
            true,
        ),
        (
            RealtimePlacementError::LeaseExpired {
                model: MODEL.to_owned(),
            },
            StatusCode::SERVICE_UNAVAILABLE,
            REALTIME_LEASE_EXPIRED_CODE,
            Some(1),
            true,
        ),
        (
            RealtimePlacementError::ConnectFailed {
                worker_url: A.to_owned(),
                reason: "refused".to_owned(),
            },
            StatusCode::BAD_GATEWAY,
            REALTIME_CONNECT_FAILED_CODE,
            None,
            false,
        ),
    ];
    for (err, status, code, retry, retryable) in cases {
        assert!(!err.to_string().is_empty());
        assert_eq!(err.error_code(), code);
        assert_eq!(err.retry_after_secs(), retry);
        assert_eq!(err.is_retryable(), retryable);
        assert_eq!(err.into_http_response().status(), status);
    }

    let dropped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&dropped);
    let placement = RealtimePlacement {
        transport: RealtimeTransportKind::HttpRelay,
        canonical_model: MODEL.to_owned(),
        worker: Arc::new(native_worker(A, 1).build()),
        capabilities: None,
        dp_rank: None,
        lease: RealtimeLeaseGuard::for_test(
            MODEL,
            None,
            None,
            Some(Box::new(move |_| flag.store(true, Ordering::SeqCst))),
        )
        .with_transport(RealtimeTransportKind::HttpRelay),
    };
    let ext = placement
        .into_external_worker(None)
        .expect("http relay converts to external worker");
    assert_eq!(ext.url(), A);
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn try_reserve_pending_never_reserves_in_pruned_entry() {
    let tracker = Arc::new(RealtimeAdmissionTracker::new(4, Weak::new()));
    let worker: Arc<dyn Worker> = Arc::new(native_worker(A, 1).build());

    // Failing with max_sessions = 0 must not deadlock and must prune the empty entry.
    assert!(tracker.try_reserve_pending(worker.as_ref(), 0).is_none());
    assert_eq!(tracker.entries.len(), 0);

    let active = AtomicUsize::new(0);
    let max_active = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let tracker = Arc::clone(&tracker);
            let worker = Arc::clone(&worker);
            let active = &active;
            let max_active = &max_active;
            scope.spawn(move || {
                for _ in 0..2_000 {
                    if let Some(slot) = tracker.try_reserve_pending(worker.as_ref(), 1) {
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        max_active.fetch_max(now, Ordering::SeqCst);
                        assert_eq!(
                            tracker.worker_counts(worker.as_ref()).pending,
                            1,
                            "reservation must remain visible in the live map entry"
                        );
                        std::thread::yield_now();
                        active.fetch_sub(1, Ordering::SeqCst);
                        drop(slot);
                    }
                }
            });
        }
    });
    assert_eq!(max_active.load(Ordering::SeqCst), 1);
    assert_eq!(tracker.entries.len(), 0);
    assert_eq!(tracker.totals(), RealtimeWorkerSlotCounts::default());
}

#[tokio::test(start_paused = true)]
async fn classic_mode_wakes_waiter_when_new_worker_registers() {
    let workers = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let placer = Arc::new(
        GatewayRealtimePlacer::new(Arc::clone(&workers), Arc::clone(&policies)).with_max_waiting(1),
    );
    let _a = register(&workers, native_worker(A, 1));
    let _held = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("occupy A");

    let mut waiter = tokio::spawn({
        let placer = Arc::clone(&placer);
        async move {
            placer
                .place(&native_req(MODEL, Duration::from_secs(5)))
                .await
        }
    });
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;

    // Waiter permit is held while waiting for registry changes.
    let overflow = placer
        .place(&native_req(MODEL, Duration::from_secs(5)))
        .await
        .expect_err("waiter cap enforced");
    assert!(matches!(
        overflow,
        RealtimePlacementError::CapacityExhausted { .. }
    ));

    // Unrelated model registration must not wake the waiter into succeeding or extending deadline.
    let _other = register(
        &workers,
        BasicWorkerBuilder::new("grpc://other:50053")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("other-model"))
            .health_config(no_health_check())
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps("other-model", 1, 1, vec![0]),
            ),
    );
    assert!(tokio::time::timeout(Duration::from_millis(50), &mut waiter)
        .await
        .is_err());

    // Registering a free worker for MODEL wakes the waiter promptly without releasing A.
    let _b = register(&workers, native_worker(B, 1));
    let placed = tokio::time::timeout(Duration::from_millis(50), waiter)
        .await
        .expect("waiter woke promptly")
        .expect("join")
        .expect("placed on B");
    assert_eq!(placed.worker.url(), B);

    // Draining worker registration keeps the original deadline instead of resetting it.
    let start = TokioInstant::now();
    let draining_waiter = tokio::spawn({
        let placer = Arc::clone(&placer);
        async move {
            placer
                .place(&native_req(MODEL, Duration::from_millis(100)))
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    let draining: Arc<dyn Worker> = Arc::new(native_worker("grpc://c:50054", 1).build());
    draining.set_status(WorkerStatus::Draining);
    workers.register_or_replace(draining);
    let err = draining_waiter
        .await
        .expect("join")
        .expect_err("timed out on original deadline");
    assert!(matches!(err, RealtimePlacementError::SetupTimeout { .. }));
    assert!(start.elapsed() < Duration::from_millis(150));
}

#[tokio::test]
async fn with_max_waiting_zero_allows_immediate_placement() {
    let workers = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let placer = GatewayRealtimePlacer::new(Arc::clone(&workers), policies).with_max_waiting(0);
    let _a = register(&workers, native_worker(A, 1));

    let _held = placer
        .place(&native_req(MODEL, Duration::from_secs(5)))
        .await
        .expect("immediate placement is permit-free");
    let err = placer
        .place(&native_req(MODEL, Duration::from_secs(5)))
        .await
        .expect_err("max_waiting=0 refuses queued slot wait");
    assert!(matches!(
        err,
        RealtimePlacementError::CapacityExhausted { .. }
    ));
}

#[tokio::test(start_paused = true)]
async fn dp_sibling_ranks_share_single_listener_slot_budget() {
    let (workers, _, placer) = make_placer();
    let placer = Arc::new(placer);
    let r0 = register(
        &workers,
        native_worker("grpc://dp:50051", 1).dp_config(0, 2).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 1, 2, vec![0, 1]),
        ),
    );
    let r1 = register(
        &workers,
        native_worker("grpc://dp:50051", 1).dp_config(1, 2).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 1, 2, vec![0, 1]),
        ),
    );

    let excluded_r1 = [r1.url().to_owned()];
    let mut first = placer
        .place(&RealtimePlacementRequest {
            exclude_workers: &excluded_r1,
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        })
        .await
        .expect("rank 0");
    assert_eq!(placer.worker_counts(r0.as_ref()).pending, 1);
    assert_eq!(placer.worker_counts(r1.as_ref()).pending, 1);
    assert_eq!(placer.tracker.entries.len(), 1);
    first.lease.mark_live(0).expect("live rank 0");
    let proc_guard = first.lease.begin_processing();

    // Rank 1 shares the listener budget of 1 and must not over-admit.
    let excluded = [r0.url().to_owned()];
    let err = placer
        .place(&RealtimePlacementRequest {
            exclude_workers: &excluded,
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        })
        .await
        .expect_err("sibling rank shares listener cap");
    assert!(matches!(
        err,
        RealtimePlacementError::CapacityExhausted { .. }
    ));

    let waiter = tokio::spawn({
        let placer = Arc::clone(&placer);
        let excluded_r0 = vec![r0.url().to_owned()];
        async move {
            placer
                .place(&RealtimePlacementRequest {
                    exclude_workers: &excluded_r0,
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                })
                .await
        }
    });
    tokio::task::yield_now().await;
    drop(first);
    let second = tokio::time::timeout(Duration::from_millis(50), waiter)
        .await
        .expect("rank 1 waiter wakes when rank 0 drops")
        .expect("join")
        .expect("placed on rank 1");
    assert_eq!(second.worker.url(), r1.url());
    drop(second);

    // Entry stays tracked until `processing` also reaches zero.
    assert_eq!(placer.tracker.entries.len(), 1);
    assert_eq!(placer.worker_counts(r0.as_ref()).processing, 1);
    drop(proc_guard);
    assert_eq!(placer.tracker.entries.len(), 0);
}

#[tokio::test]
async fn per_model_notify_does_not_wake_unrelated_model_and_prunes() {
    let (workers, _, placer) = make_placer();
    assert!(!placer.has_native_realtime_worker());
    register(
        &workers,
        BasicWorkerBuilder::new("http://relay:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("model-a"))
            .label("realtime", "true")
            .health_config(no_health_check()),
    );
    register(
        &workers,
        BasicWorkerBuilder::new("ipc://zmq-only")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("model-a"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps("model-a", 1, 1, vec![0]),
            )
            .health_config(no_health_check()),
    );
    assert!(!placer.has_native_realtime_worker());

    let wa = register(
        &workers,
        native_worker(A, 1).model(ModelCard::new("model-a")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("model-a", 1, 1, vec![0]),
        ),
    );
    let wb = register(
        &workers,
        native_worker(B, 1).model(ModelCard::new("model-b")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("model-b", 1, 1, vec![0]),
        ),
    );
    assert!(placer.has_native_realtime_worker());

    let tracker = Arc::clone(&placer.tracker);
    let slot_a = tracker.try_reserve_pending(wa.as_ref(), 1).expect("slot a");
    let slot_b = tracker.try_reserve_pending(wb.as_ref(), 1).expect("slot b");
    let sig_a = tracker.acquire_model_signal("model-a");
    let sig_b = tracker.acquire_model_signal("model-b");
    let sig_c = tracker.acquire_model_signal("model-c");
    let gen_a0 = sig_a.release_gen();
    let gen_b0 = sig_b.release_gen();
    let gen_c0 = sig_c.release_gen();
    let mut wake_a = Box::pin(sig_a.signal.notify.notified());
    wake_a.as_mut().enable();
    let mut wake_b = Box::pin(sig_b.signal.notify.notified());
    wake_b.as_mut().enable();

    drop(slot_b);
    tokio::time::timeout(Duration::from_millis(50), &mut wake_b)
        .await
        .expect("release notifies model-b waiter");
    assert_eq!(sig_b.release_gen(), gen_b0 + 1);
    assert_eq!(sig_a.release_gen(), gen_a0);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), &mut wake_a)
            .await
            .is_err(),
        "model-b release must not wake model-a waiter"
    );

    // Replacing listener A with model-c notifies both the original model-a and new model-c.
    let _wc = register(
        &workers,
        native_worker(A, 1).model(ModelCard::new("model-c")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("model-c", 1, 1, vec![0]),
        ),
    );
    drop(slot_a);
    assert_eq!(sig_a.release_gen(), gen_a0 + 1);
    assert_eq!(sig_c.release_gen(), gen_c0 + 1);
    assert_eq!(sig_b.release_gen(), gen_b0 + 1);
    drop((wake_a, wake_b));
    drop((sig_a, sig_b, sig_c));
    assert!(tracker.model_signals.is_empty());
    assert_eq!(tracker.entries.len(), 0);
}

#[test]
fn compute_native_ask_wait_caps_to_configured_and_upper_bound() {
    let ms = Duration::from_millis;
    assert_eq!(compute_native_ask_wait(ms(5), Some(ms(10_000))), ms(5));
    assert_eq!(
        compute_native_ask_wait(ms(2_000), Some(ms(10_000))),
        NATIVE_CONTROLLER_ASK_WAIT
    );
    assert_eq!(compute_native_ask_wait(ms(50), Some(ms(12))), ms(12));
    assert_eq!(
        compute_native_ask_wait(Duration::ZERO, Some(ms(10))),
        Duration::from_nanos(1)
    );
    assert_eq!(
        compute_native_ask_wait(ms(5), Some(Duration::ZERO)),
        Duration::ZERO
    );
    assert_eq!(compute_native_ask_wait(ms(10), None), ms(10));
    assert_eq!(
        compute_native_ask_wait(ms(2_000), None),
        NATIVE_CONTROLLER_ASK_WAIT
    );
    assert_eq!(compute_native_ask_wait(Duration::ZERO, None), ms(1));
}

#[tokio::test]
async fn explicit_model_cards_still_enforce_caps_model_id_and_aliases() {
    let (workers, _, placer) = make_placer();
    let worker = register(
        &workers,
        native_worker(A, 2)
            .models(WorkerModels::Multi(vec![
                ModelCard::new("model-a").with_alias("alias-a"),
                ModelCard::new("model-b"),
            ]))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps("model-a", 2, 1, vec![0]),
            ),
    );
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    assert!(is_native_realtime_eligible(
        worker.as_ref(),
        "model-a",
        filter
    ));
    assert!(is_native_realtime_eligible(
        worker.as_ref(),
        "alias-a",
        filter
    ));
    assert!(!is_native_realtime_eligible(
        worker.as_ref(),
        "model-b",
        filter
    ));
    assert!(placer
        .place(&native_req("model-a", Duration::ZERO))
        .await
        .is_ok());
    assert!(placer
        .place(&native_req("alias-a", Duration::ZERO))
        .await
        .is_ok());
    let err = placer
        .place(&native_req("model-b", Duration::ZERO))
        .await
        .expect_err("unrelated model card rejected");
    assert!(
        matches!(err, RealtimePlacementError::NoEligibleWorker { .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn cross_transport_misuse_returns_error_without_leaking_or_dropping() {
    // Classic NativeGrpc -> into_external_worker releases slot and load guard.
    let (workers, _, placer) = make_placer();
    let a = register(&workers, native_worker(A, 1));
    let native = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("native");
    let err = native
        .into_external_worker(None)
        .expect_err("must reject NativeGrpc -> ExternalWorker");
    assert!(matches!(
        err,
        RealtimePlacementError::NoEligibleWorker { .. }
    ));
    assert_eq!(a.load(), 0);
    assert_eq!(
        placer.worker_counts(a.as_ref()),
        RealtimeWorkerSlotCounts::default()
    );
    assert_eq!(placer.tracker.entries.len(), 0);

    // Embedded NativeGrpc -> into_external_worker releases slot, load, and lease.
    let (workers, policies, placer) = make_placer();
    let a = register(&workers, native_worker(A, 1));
    let heard = hearing_engine_on(&policies);
    let native = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("embedded native");
    assert!(native.into_external_worker(None).is_err());
    assert_eq!(a.load(), 0);
    assert_eq!(placer.tracker.entries.len(), 0);
    assert!(heard
        .lock()
        .expect("lock")
        .iter()
        .any(|e| e.starts_with("released")));

    // Embedded HttpRelay -> mark_dispatched rejects without dropping `placed`.
    let (workers, policies, placer) = make_placer();
    let relay = register(
        &workers,
        BasicWorkerBuilder::new("http://relay:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .label("realtime", "true")
            .health_config(no_health_check()),
    );
    let heard = hearing_engine_on(&policies);
    let mut http = placer
        .place(&RealtimePlacementRequest::http_relay(MODEL))
        .await
        .expect("http relay");
    let err = http
        .lease
        .mark_dispatched()
        .expect_err("must reject mark_dispatched on HttpRelay");
    assert!(matches!(
        err,
        RealtimePlacementError::NoEligibleWorker { .. }
    ));
    assert_eq!(http.lease.phase(), RealtimeLeasePhase::Pending);
    assert_eq!(*heard.lock().expect("lock"), vec!["issued"]);
    let ext = http
        .into_external_worker(None)
        .expect("subsequent conversion still succeeds");
    assert_eq!(ext.url(), relay.url());
    drop(ext);
}

#[test]
fn shed_under_realtime_maps_to_retryable_workers_unavailable() {
    let (err, check_pool) = map_native_verdict(
        MODEL,
        MODEL,
        MissVerdict::Other(PlacementFailure::ShedUnder("realtime")),
    );
    assert!(!check_pool);
    assert!(
        matches!(
            err,
            RealtimePlacementError::WorkersUnavailable {
                retry_after_secs: 1,
                ..
            }
        ),
        "{err:?}"
    );
    assert!(err.is_retryable());
}

#[tokio::test(start_paused = true)]
async fn overflowing_setup_timeout_saturates_to_far_future_deadline() {
    let (workers, _, placer) = make_placer();
    let placer = Arc::new(placer);
    let _a = register(&workers, native_worker(A, 1));
    let held = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("occupy slot");

    let mut waiter = tokio::spawn({
        let placer = Arc::clone(&placer);
        async move { placer.place(&native_req(MODEL, Duration::MAX)).await }
    });
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut waiter)
            .await
            .is_err(),
        "Duration::MAX must park instead of expiring immediately"
    );
    drop(held);
    let placed = tokio::time::timeout(Duration::from_millis(50), waiter)
        .await
        .expect("wakes on release")
        .expect("join")
        .expect("placed");
    assert_eq!(placed.worker.url(), A);
}

#[tokio::test]
async fn embedded_retry_after_full_listener_does_not_double_charge_rpm() {
    let (workers, policies, placer) = make_placer();
    let a = register(&workers, native_worker(A, 1));
    let b = register(&workers, native_worker(B, 1));
    let base: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-overloaded","not-tried"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid base spec");
    let spec = placement::hold::limited_spec(
        base,
        serde_json::json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]),
    );
    let config = RouterConfig::default();
    let applied = config
        .hosted_policy(&spec, &config.stage_table(None))
        .expect("valid limited spec");
    engine_on(&policies, applied);

    // Give B one in-flight guard and fill A's tracker slot so the first pick MUST land on A.
    let _busy_b = WorkerLoadGuard::with_key(Arc::clone(&b), None);
    let _held_a = placer
        .tracker
        .try_reserve_pending(a.as_ref(), 1)
        .expect("occupy a");

    // Probe either A -> retry B (must share one RPM charge) or B directly.
    let placed = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("retry from full A to B must not double-charge RPM");
    assert_eq!(placed.worker.url(), b.url());
    drop(placed);

    // A second independent request must now be refused by the RPM=1 limit.
    let second = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect_err("RPM=1 exhausted");
    assert!(matches!(second, RealtimePlacementError::PolicyRefused(_)));
}

#[tokio::test]
async fn embedded_pre_open_retry_with_exclude_workers_is_not_double_charged_under_rpm() {
    let (workers, policies, placer) = make_placer();
    let a = register(&workers, native_worker(A, 2));
    let b = register(&workers, native_worker(B, 2));
    let base: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-overloaded","not-tried"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid base spec");
    let spec = placement::hold::limited_spec(
        base,
        serde_json::json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]),
    );
    let config = RouterConfig::default();
    let applied = config
        .hosted_policy(&spec, &config.stage_table(None))
        .expect("valid limited spec");
    engine_on(&policies, applied);

    // First attempt spends the single RPM token on A, then drops as a pre-open refusal.
    let _busy_b = WorkerLoadGuard::with_key(Arc::clone(&b), None);
    let first = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("first attempt succeeds");
    assert_eq!(first.worker.url(), a.url());
    drop(first);

    // Fresh pre-open retry excluding A must reuse the retry flag and land on B without 429.
    let excluded = [a.url().to_owned()];
    let retry = placer
        .place(&RealtimePlacementRequest {
            exclude_workers: &excluded,
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        })
        .await
        .expect("pre-open retry must not be double-charged");
    assert_eq!(retry.worker.url(), b.url());
    drop(retry);

    // A brand-new attempt with no exclusions is still refused by RPM=1.
    let fresh = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect_err("RPM=1 exhausted for new arrival");
    assert!(matches!(fresh, RealtimePlacementError::PolicyRefused(_)));
}

#[tokio::test(start_paused = true)]
async fn cross_model_waiter_wakes_when_replaced_listener_releases_prior_model_slot() {
    let (workers, _, placer) = make_placer();
    let placer = Arc::new(placer);

    let _la = register(
        &workers,
        native_worker(A, 1).model(ModelCard::new("model-a")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("model-a", 1, 1, vec![0]),
        ),
    );
    let _lc = register(
        &workers,
        native_worker(B, 1).model(ModelCard::new("model-c")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("model-c", 1, 1, vec![0]),
        ),
    );
    let mut held_a = placer
        .place(&native_req("model-a", Duration::ZERO))
        .await
        .expect("hold A for model-a");
    held_a.lease.mark_live(0).expect("live model-a");
    let _held_c = placer
        .place(&native_req("model-c", Duration::ZERO))
        .await
        .expect("hold B for model-c");

    // Re-register the same listener base URL for model-b while model-a still holds the slot.
    let _lb = register(
        &workers,
        native_worker(A, 1).model(ModelCard::new("model-b")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("model-b", 1, 1, vec![0]),
        ),
    );

    let waiter_b = tokio::spawn({
        let placer = Arc::clone(&placer);
        async move {
            placer
                .place(&native_req("model-b", Duration::from_secs(5)))
                .await
        }
    });
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;

    // Releasing model-a's reservation wakes model-b across the shared listener base URL.
    drop(held_a);
    let placed_b = tokio::time::timeout(Duration::from_millis(50), waiter_b)
        .await
        .expect("model-b waiter must wake across model replacement")
        .expect("join")
        .expect("placed on A for model-b");
    assert_eq!(placed_b.worker.url(), A);

    drop(placed_b);
    drop(_held_c);
    assert_eq!(placer.tracker.entries.len(), 0);
}

#[test]
fn classify_native_pool_uses_indexed_native_subset_and_short_circuits() {
    let (workers, _, placer) = make_placer();
    for i in 0..8 {
        register(
            &workers,
            BasicWorkerBuilder::new(format!("grpc://plain-{i}:50050"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check()),
        );
    }
    let free = register(&workers, native_worker(A, 1));
    let full = register(&workers, native_worker(B, 1));
    let _held = placer
        .tracker
        .try_reserve_pending(full.as_ref(), 1)
        .expect("occupy B");

    let snap = workers.get_routing_snapshot(MODEL);
    assert_eq!(snap.pool(RoutingPool::GrpcPipelineRegular).len(), 10);
    let indexed = snap.routing().native_realtime_workers();
    assert_eq!(indexed.len(), 2);

    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let ordered = RoutingSnapshot::of_model(MODEL, Arc::from([Arc::clone(&free), full]));
    let empty_local = LocalExclusions::default();
    assert!(
        classify_native_pool_slow(
            ordered.native_realtime_view(MODEL).expect("view"),
            MODEL,
            Some(filter),
            false,
            &[],
            &empty_local,
            &placer.tracker,
        )
        .is_none(),
        "first ready worker with room short-circuits to None (Proceed)"
    );
}

#[tokio::test]
async fn excluded_healthy_plus_unavailable_sibling_returns_retryable_unavailable() {
    let (workers, _, placer) = make_placer();
    let a = register(&workers, native_worker(A, 1));
    let b = register(&workers, native_worker(B, 1));
    b.set_status(WorkerStatus::NotReady);
    let excluded = [a.url().to_owned()];
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let snap = workers.get_routing_snapshot(MODEL);
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &excluded,
            &mut LocalExclusions::default(),
            false,
        ),
        Err(RealtimePlacementError::WorkersUnavailable { .. })
    ));
    let empty_local = LocalExclusions::default();
    let stats = classify_native_pool_slow(
        snap.routing().native_realtime_view(MODEL).expect("view"),
        MODEL,
        Some(filter),
        false,
        &excluded,
        &empty_local,
        &placer.tracker,
    )
    .expect("no ready unexcluded worker");
    assert_eq!(
        (
            stats.eligible_total,
            stats.eligible_caller_unexcluded,
            stats.eligible_available,
            stats.eligible_available_unexcluded,
        ),
        (2, 1, 1, 0)
    );
}

use std::cell::RefCell;

thread_local! {
    static CLASSIFY_HOOK: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

pub(super) fn after_classify_snapshot() {
    CLASSIFY_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook();
        }
    });
}

#[tokio::test]
async fn wildcard_waiter_wakes_when_cardless_listener_releases_slot() {
    let (workers, _, placer) = make_placer();
    let placer = Arc::new(placer);
    let cardless = || {
        BasicWorkerBuilder::new(A)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps(MODEL, 1, 1, vec![0]),
            )
    };
    register(&workers, cardless());
    let held = placer
        .place(&native_req(UNKNOWN_MODEL_ID, Duration::ZERO))
        .await
        .expect("reserve cardless worker");
    let waiter = tokio::spawn({
        let placer = Arc::clone(&placer);
        async move {
            placer
                .place(&native_req(UNKNOWN_MODEL_ID, Duration::from_secs(5)))
                .await
        }
    });
    for _ in 0..4 {
        tokio::task::yield_now().await;
    }
    drop(held);
    let placed = tokio::time::timeout(Duration::from_millis(200), waiter)
        .await
        .expect("wildcard waiter must wake on cardless release")
        .expect("join")
        .expect("placed on cardless worker");
    assert_eq!(placed.worker.url(), A);
    drop(placed);

    // Carded reservation replaced by a cardless listener still wakes wildcard via fleet index.
    register(&workers, native_worker(A, 1));
    let held_carded = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("reserve carded worker");
    register(&workers, cardless());
    let waiter2 = tokio::spawn({
        let placer = Arc::clone(&placer);
        async move {
            placer
                .place(&native_req(UNKNOWN_MODEL_ID, Duration::from_secs(5)))
                .await
        }
    });
    for _ in 0..4 {
        tokio::task::yield_now().await;
    }
    drop(held_carded);
    let placed2 = tokio::time::timeout(Duration::from_millis(200), waiter2)
        .await
        .expect("wildcard waiter must wake after carded-to-cardless replacement")
        .expect("join")
        .expect("placed on replaced cardless worker");
    assert_eq!(placed2.worker.url(), A);
}

#[test]
fn classify_retries_when_excluded_worker_recovers_after_snapshot() {
    struct ResetHook;
    impl Drop for ResetHook {
        fn drop(&mut self) {
            CLASSIFY_HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }

    let (workers, _, placer) = make_placer();
    let a = register(&workers, native_worker(A, 1));
    let _b = register(&workers, native_worker(B, 1));
    a.set_status(WorkerStatus::NotReady);
    let snap = workers.get_routing_snapshot(MODEL);
    let calls = Arc::new(AtomicUsize::new(0));
    let _reset = ResetHook;
    CLASSIFY_HOOK.with(|slot| {
        let a = Arc::clone(&a);
        let calls = Arc::clone(&calls);
        *slot.borrow_mut() = Some(Box::new(move || {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                a.set_status(WorkerStatus::Ready);
            }
        }));
    });
    let excluded = [A.to_owned(), "grpc://removed:50051".to_owned()];
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &excluded,
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::Proceed)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn classify_full_dp_listener_tracks_availability_and_capacity_transitions() {
    let (workers, _, placer) = make_placer();
    let all_ranks: Vec<u32> = (0..8).collect();
    let mut dp = Vec::new();
    for rank in 0..8 {
        dp.push(register(
            &workers,
            native_worker(A, 1).dp_config(rank, 8).label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps(MODEL, 1, 8, all_ranks.clone()),
            ),
        ));
    }
    let spare = register(&workers, native_worker(B, 1));
    let snap = workers.get_routing_snapshot(MODEL);
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let hold_a = placer
        .tracker
        .try_reserve_pending(dp[0].as_ref(), 1)
        .expect("occupy DP listener");
    let hold_b = placer
        .tracker
        .try_reserve_pending(spare.as_ref(), 1)
        .expect("occupy spare");
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &[],
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::WaitForSlot)
    ));
    drop(hold_b);
    let excl_a0 = [dp[0].url().to_owned()];
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &excl_a0,
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::Proceed)
    ));
    let excl_b = [spare.url().to_owned()];
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &excl_b,
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::WaitForSlot)
    ));
    for w in &dp {
        w.set_status(WorkerStatus::NotReady);
    }
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &excl_b,
            &mut LocalExclusions::default(),
            false,
        ),
        Err(RealtimePlacementError::WorkersUnavailable { .. })
    ));
    dp[0].set_status(WorkerStatus::Ready);
    drop(hold_a);
    let local_a = [A.to_owned()];
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &[],
            &mut LocalExclusions::from_slices(&local_a, &[]),
            false,
        ),
        Ok(PoolAction::ClearAndContinue)
    ));
}

#[test]
fn stale_release_owner_cannot_detach_replacement_gate_and_retired_models_evict() {
    let (workers, _, placer) = make_placer();
    let a = register(&workers, native_worker(A, 1));
    assert!(
        placer.tracker.model_capacities.contains_key(MODEL),
        "capacity aggregate initialized during publication before any request"
    );
    let snap = workers.get_routing_snapshot(MODEL);
    let mut h1 = placer
        .tracker
        .try_reserve_pending(a.as_ref(), 1)
        .expect("h1");
    let proc_guard = h1.begin_processing();
    let old_entry = Arc::clone(&h1.entry);
    assert!(old_entry.release_pending());
    h1.state = SlotState::Released;
    placer.tracker.total_pending.fetch_sub(1, Ordering::AcqRel);
    drop(proc_guard);
    assert!(!placer.tracker.entries.contains_key(A));

    let h2 = placer
        .tracker
        .try_reserve_pending(a.as_ref(), 1)
        .expect("h2");
    assert!(h2.entry.owner > old_entry.owner);
    old_entry.sync_existing_gates();
    let cap = placer
        .tracker
        .lookup_model_capacity(MODEL, snap.routing())
        .expect("cap");
    assert_eq!(
        cap.agg.try_read_with_sequence().map(|g| g.available),
        Some(1)
    );
    drop(h2);
    assert_eq!(
        cap.agg.try_read_with_sequence().map(|g| g.available),
        Some(0)
    );
    drop(cap);
    drop(snap);

    workers.remove_by_url(A);
    assert!(
        !placer.tracker.model_capacities.contains_key(MODEL),
        "retired model evicted without subsequent traffic"
    );
}

#[test]
fn registry_wildcard_lookup_uses_indexed_projection_excluding_carded_models() {
    let (workers, _, placer) = make_placer();
    register(
        &workers,
        native_worker(A, 1).model(ModelCard::new("other")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("other", 1, 1, vec![0]),
        ),
    );
    let wild = register(
        &workers,
        BasicWorkerBuilder::new(B)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps(MODEL, 1, 1, vec![0]),
            ),
    );
    let snap = workers.get_routing_snapshot(UNKNOWN_MODEL_ID);
    let view = snap
        .routing()
        .native_realtime_view(UNKNOWN_MODEL_ID)
        .expect("indexed wildcard view from registry fleet snapshot");
    assert_eq!(view.worker_count(), 1);
    assert_eq!(view.workers()[0].url(), B);
    assert!(view.member_index().is_some());
    assert!(view.listener_summary(B).is_some());
    assert!(placer
        .tracker
        .model_capacities
        .contains_key(UNKNOWN_MODEL_ID));

    let held = placer
        .tracker
        .try_reserve_pending(wild.as_ref(), 1)
        .expect("occupy wildcard listener");
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    assert!(matches!(
        placer.classify_native_pool_outcome(
            UNKNOWN_MODEL_ID,
            &snap,
            UNKNOWN_MODEL_ID,
            filter,
            &[],
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::WaitForSlot)
    ));
    drop(held);
    workers.remove_by_url(B);
    assert!(!placer
        .tracker
        .model_capacities
        .contains_key(UNKNOWN_MODEL_ID));
}

#[tokio::test]
async fn embedded_overloaded_sibling_evaluated_before_parking_and_clearing_overload_wakes_waiter() {
    let (workers, policies, placer) = make_placer();
    let a = register(&workers, native_worker(A, 1));
    let b = register(&workers, native_worker(B, 1));
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    let config = RouterConfig::default();
    let applied = config
        .hosted_policy(&spec, &config.stage_table(None))
        .expect("valid policy");
    engine_on(&policies, applied);
    let _busy_b = WorkerLoadGuard::with_key(Arc::clone(&b), None);
    let _held_a = placer
        .tracker
        .try_reserve_pending(a.as_ref(), 1)
        .expect("occupy a");
    b.set_overloaded(true);
    let snap = workers.get_routing_snapshot(MODEL);
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &[],
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::Proceed)
    ));
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &[],
            &mut LocalExclusions::default(),
            true,
        ),
        Ok(PoolAction::WaitForSlot)
    ));
    let placed = placer
        .place(&native_req(MODEL, Duration::ZERO))
        .await
        .expect("policy evaluates overloaded sibling instead of parking");
    assert_eq!(placed.worker.url(), B);
    drop(placed);

    // Clearing overload wakes a parked classic-mode waiter without any registry event.
    let (cw, _, classic) = make_placer();
    let classic = Arc::new(classic);
    let ca = register(&cw, native_worker(A, 1));
    let cb = register(&cw, native_worker(B, 1));
    let _held_ca = classic
        .tracker
        .try_reserve_pending(ca.as_ref(), 1)
        .expect("occupy ca");
    cb.set_overloaded(true);
    let waiter = tokio::spawn({
        let classic = Arc::clone(&classic);
        async move {
            classic
                .place(&native_req(MODEL, Duration::from_secs(5)))
                .await
        }
    });
    for _ in 0..4 {
        tokio::task::yield_now().await;
    }
    cb.set_overloaded(false);
    let woke = tokio::time::timeout(Duration::from_millis(200), waiter)
        .await
        .expect("clearing overload must wake parked waiter")
        .expect("join")
        .expect("placed on recovered cb");
    assert_eq!(woke.worker.url(), B);
}

#[test]
fn incremental_local_exclusions_advances_cursor_and_resets_on_release() {
    let (workers, _, placer) = make_placer();
    let mut held = Vec::new();
    for i in 0..16 {
        let w = register(&workers, native_worker(&format!("grpc://inc-{i}:50051"), 1));
        if i < 15 {
            held.push(
                placer
                    .tracker
                    .try_reserve_pending(w.as_ref(), 1)
                    .expect("occupy"),
            );
        }
    }
    let snap = workers.get_routing_snapshot(MODEL);
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let mut local = LocalExclusions::default();
    for i in 0..15 {
        assert!(local.insert_listener(format!("grpc://inc-{i}:50051")));
        assert!(!local.insert_listener(format!("grpc://inc-{i}:50051")));
        assert!(matches!(
            placer.classify_native_pool_outcome(
                MODEL,
                &snap,
                MODEL,
                filter,
                &[],
                &mut local,
                false
            ),
            Ok(PoolAction::Proceed)
        ));
        assert_eq!(local.checked_listener_count, i + 1);
        assert!(local.ungated_listeners.is_empty());
    }
    drop(held.remove(0));
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap, MODEL, filter, &[], &mut local, false),
        Ok(PoolAction::ClearAndContinue)
    ));
}

#[test]
fn fleet_swap_reconciles_mid_replacement_reservation_and_stale_overloaded_exclusion_recovers() {
    let (workers, policies, placer) = make_placer();
    let wa = register(
        &workers,
        native_worker(A, 1).model(ModelCard::new("model-a")).label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps("model-a", 1, 1, vec![0]),
        ),
    );
    let wb: Arc<dyn Worker> = Arc::new(
        native_worker(A, 1)
            .model(ModelCard::new("model-b"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps("model-b", 1, 1, vec![0]),
            )
            .build(),
    );
    wb.set_status(WorkerStatus::Ready);

    // Publish model-b's aggregate before the fleet swaps; reserve model-a in the gap.
    let snap_b = Arc::new(RoutingSnapshot::of_model(
        "model-b",
        Arc::from([Arc::clone(&wb)]),
    ));
    placer
        .tracker
        .on_generation(GenerationScope::Model("model-b"), Some(&snap_b));
    let held_a = placer
        .tracker
        .try_reserve_pending(wa.as_ref(), 1)
        .expect("reserve model-a before fleet swap");
    let cap_b = placer
        .tracker
        .lookup_model_capacity("model-b", &snap_b)
        .expect("cap_b");
    assert_eq!(
        cap_b.agg.try_read_with_sequence().map(|g| g.available),
        Some(0)
    );

    // Publishing the incoming fleet reconciles model-a's active reservation into model-b.
    let new_fleet = Arc::new(RoutingSnapshot::of_fleet(Arc::from([wb])));
    placer
        .tracker
        .on_generation(GenerationScope::Fleet, Some(&new_fleet));
    assert_eq!(
        cap_b.agg.try_read_with_sequence().map(|g| g.available),
        Some(1)
    );
    drop(held_a);
    assert_eq!(
        cap_b.agg.try_read_with_sequence().map(|g| g.available),
        Some(0)
    );

    // Sole overloaded listener: once excluded and then freed, classifier clears the exclusion.
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    let config = RouterConfig::default();
    engine_on(
        &policies,
        config
            .hosted_policy(&spec, &config.stage_table(None))
            .expect("policy"),
    );
    let solo = register(&workers, native_worker(B, 1));
    solo.set_overloaded(true);
    let snap_solo = workers.get_routing_snapshot(MODEL);
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let held_solo = placer
        .tracker
        .try_reserve_pending(solo.as_ref(), 1)
        .expect("occupy solo overloaded");
    let mut local = LocalExclusions::from_slices(&[B.to_owned()], &[]);
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap_solo,
            MODEL,
            filter,
            &[],
            &mut local,
            false
        ),
        Ok(PoolAction::WaitForSlot)
    ));
    drop(held_solo);
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap_solo,
            MODEL,
            filter,
            &[],
            &mut local,
            false
        ),
        Ok(PoolAction::ClearAndContinue)
    ));
}

#[test]
fn unavailable_to_overloaded_transition_wakes_available_waker() {
    #[derive(Debug, Default)]
    struct Counter(AtomicUsize);
    impl AvailableWaker for Counter {
        fn wake_available(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let (workers, _, _placer) = make_placer();
    let w = register(&workers, native_worker(A, 1));
    let snap = workers.get_routing_snapshot(MODEL);
    let summary = snap
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary)
        .expect("gated summary");
    let counter = Arc::new(Counter::default());
    let waker: Arc<dyn AvailableWaker> = Arc::clone(&counter) as _;
    assert!(summary.add_available_waker(&waker));

    w.set_overloaded(true);
    assert_eq!(counter.0.load(Ordering::SeqCst), 0);
    w.set_status(WorkerStatus::NotReady);
    assert_eq!(counter.0.load(Ordering::SeqCst), 0);
    w.set_status(WorkerStatus::Ready);
    assert_eq!(
        counter.0.load(Ordering::SeqCst),
        1,
        "Unavailable -> Overloaded must wake waiters"
    );
    w.set_overloaded(false);
    assert_eq!(
        counter.0.load(Ordering::SeqCst),
        2,
        "Overloaded -> Available must wake waiters"
    );
}

#[test]
fn stale_caller_exclusion_aggregate_race_and_stalled_pool_classification() {
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);

    // Stale caller exclusion on a sole full overloaded listener proceeds when `local` is empty.
    let (workers, policies, placer) = make_placer();
    let config = RouterConfig::default();
    engine_on(
        &policies,
        config
            .hosted_policy(&spec, &config.stage_table(None))
            .expect("policy"),
    );
    let solo = register(&workers, native_worker(A, 1));
    solo.set_overloaded(true);
    let held_solo = placer
        .tracker
        .try_reserve_pending(solo.as_ref(), 1)
        .expect("occupy solo");
    let snap = workers.get_routing_snapshot(MODEL);
    let mut empty_local = LocalExclusions::default();
    let stale = ["grpc://departed:50051".to_owned()];
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &stale,
            &mut empty_local,
            false,
        ),
        Ok(PoolAction::Proceed)
    ));
    let exact = [A.to_owned()];
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &exact,
            &mut empty_local,
            false,
        ),
        Err(RealtimePlacementError::AllEligibleExcluded { .. })
    ));
    drop(held_solo);

    // Exhausting all 4 fast-path retries on an overload-only pool preserves overload eligibility.
    let spare = register(&workers, native_worker(B, 1));
    spare.set_overloaded(true);
    let churner = register(&workers, native_worker("grpc://churn:50051", 1));
    churner.set_overloaded(true);
    let snap2 = workers.get_routing_snapshot(MODEL);
    let held_a = placer
        .tracker
        .try_reserve_pending(solo.as_ref(), 1)
        .expect("occupy A");
    let held_churn = placer
        .tracker
        .try_reserve_pending(churner.as_ref(), 1)
        .expect("occupy churner");
    let tracker_for_hook = Arc::clone(&placer.tracker);
    let churn_worker = Arc::clone(&churner);
    let churn_slot = RefCell::new(Some(held_churn));
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_calls_ref = Arc::clone(&hook_calls);
    CLASSIFY_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            hook_calls_ref.fetch_add(1, Ordering::SeqCst);
            let _ = churn_slot.borrow_mut().take();
            *churn_slot.borrow_mut() =
                tracker_for_hook.try_reserve_pending(churn_worker.as_ref(), 1);
        }));
    });
    let mut local_a = LocalExclusions::from_slices(&[A.to_owned()], &[]);
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap2, MODEL, filter, &[], &mut local_a, false),
        Ok(PoolAction::Proceed)
    ));
    assert_eq!(hook_calls.load(Ordering::SeqCst), 4);
    let held_b = placer
        .tracker
        .try_reserve_pending(spare.as_ref(), 1)
        .expect("occupy B");
    drop(held_a);
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap2, MODEL, filter, &[], &mut local_a, false),
        Ok(PoolAction::ClearAndContinue)
    ));
    CLASSIFY_HOOK.with(|slot| *slot.borrow_mut() = None);
    drop(held_b);

    // Stalled (unreachable/wedged) sibling stays on the O(1) fast path without scanning ranks.
    let (s_workers, _, s_placer) = make_placer();
    let live = register(&s_workers, native_worker(A, 1));
    let stalled = register(&s_workers, native_worker(B, 1));
    assert!(stalled.set_stall(Some(StallReason::Unreachable)));
    let held_live = s_placer
        .tracker
        .try_reserve_pending(live.as_ref(), 1)
        .expect("occupy live");
    let s_snap = s_workers.get_routing_snapshot(MODEL);
    let summary_snap = s_snap
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary)
        .and_then(PoolRoutingSummary::try_snapshot)
        .expect("summary snapshot");
    assert_eq!(summary_snap.count(PublishedRouting::Other), 1);
    assert!(!summary_snap.has_indeterminate());
    let mut s_local = LocalExclusions::default();
    assert!(matches!(
        s_placer.classify_native_pool_outcome(
            MODEL,
            &s_snap,
            MODEL,
            filter,
            &[],
            &mut s_local,
            false,
        ),
        Ok(PoolAction::WaitForSlot)
    ));
    assert!(
        s_local.checked_state.is_some(),
        "stalled sibling must stay on the indexed fast path"
    );
    drop(held_live);
}

#[test]
fn probe_cursor_stalled_lift_and_incremental_engine_exclusions() {
    #[derive(Debug, Default)]
    struct Counter(AtomicUsize);
    impl AvailableWaker for Counter {
        fn wake_available(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let (workers, policies, placer) = make_placer();
    let config = RouterConfig::default();
    engine_on(
        &policies,
        config
            .hosted_policy(&spec, &config.stage_table(None))
            .expect("policy"),
    );
    let a = register(&workers, native_worker(A, 1));
    let b = register(&workers, native_worker(B, 1));
    b.set_overloaded(true);
    let held_a = placer
        .tracker
        .try_reserve_pending(a.as_ref(), 1)
        .expect("occupy A");
    let held_b = placer
        .tracker
        .try_reserve_pending(b.as_ref(), 1)
        .expect("occupy B");
    let snap = workers.get_routing_snapshot(MODEL);
    let mut local = LocalExclusions::from_slices(&[A.to_owned(), B.to_owned()], &[]);

    // Probing approved full listeners ignores freed overloaded B and does not cache a cursor.
    drop(held_b);
    assert!(matches!(
        placer.probe_approved_full_listeners(&snap, MODEL, filter, &[], &local),
        PoolAction::WaitForSlot
    ));
    assert!(local.checked_state.is_none());
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap, MODEL, filter, &[], &mut local, false),
        Ok(PoolAction::ClearAndContinue)
    ));

    // Engine-backed classifier treats a free stalled spare as liftable until occupied or after_miss.
    let held_b = placer
        .tracker
        .try_reserve_pending(b.as_ref(), 1)
        .expect("re-occupy B");
    let c = register(&workers, native_worker("grpc://stalled-c:50051", 1));
    c.set_status(WorkerStatus::NotReady);
    let snap2 = workers.get_routing_snapshot(MODEL);
    let summary = snap2
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary)
        .expect("gated summary");
    let wakes = Arc::new(Counter::default());
    let waker: Arc<dyn AvailableWaker> = Arc::clone(&wakes) as _;
    assert!(summary.add_available_waker(&waker));
    assert!(c.set_stall(Some(StallReason::Unreachable)));
    c.set_status(WorkerStatus::Ready);
    assert_eq!(
        wakes.0.load(Ordering::SeqCst),
        1,
        "NotReady -> Stalled wakes"
    );
    let mut s_local = LocalExclusions::default();
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap2, MODEL, filter, &[], &mut s_local, false),
        Ok(PoolAction::Proceed)
    ));
    assert!(s_local.checked_state.is_some());
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap2, MODEL, filter, &[], &mut s_local, true),
        Ok(PoolAction::WaitForSlot)
    ));
    let held_c = placer
        .tracker
        .try_reserve_pending(c.as_ref(), 1)
        .expect("occupy C");
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap2, MODEL, filter, &[], &mut s_local, false),
        Ok(PoolAction::WaitForSlot)
    ));
    c.set_overloaded(true);
    assert_eq!(
        wakes.0.load(Ordering::SeqCst),
        2,
        "Stalled -> Overloaded wakes"
    );
    drop(held_c);
    drop(held_b);
    drop(held_a);

    // Compact whole-engine exclusions pick one representative ID per multi-rank listener.
    let mut ranked = Vec::new();
    for host in 0..5_usize {
        for rank in 0..4_usize {
            let w: Arc<dyn Worker> = Arc::new(
                native_worker(&format!("grpc://dp-{host}:50051"), 1)
                    .dp_config(rank, 4)
                    .label(
                        REALTIME_NATIVE_CAPABILITIES_LABEL,
                        caps(MODEL, 1, 4, vec![0, 1, 2, 3]),
                    )
                    .build(),
            );
            ranked.push(w);
        }
    }
    let routing = Arc::new(RoutingSnapshot::of_model(MODEL, Arc::from(ranked)));
    let mut excl = LocalExclusions::default();
    for host in 0..4_usize {
        assert!(excl.insert_listener(format!("grpc://dp-{host}:50051")));
    }
    excl.ensure_engine_ids(&routing, RoutingPool::GrpcPipelineRegular, None);
    assert_eq!(excl.cached_engine_ids.len(), 4);
    assert_eq!(excl.engine_listener_count, 4);
    assert!(excl.insert_listener("grpc://dp-4:50051".to_owned()));
    excl.ensure_engine_ids(&routing, RoutingPool::GrpcPipelineRegular, None);
    assert_eq!(excl.cached_engine_ids.len(), 5);
    assert_eq!(excl.engine_listener_count, 5);
    let ranks0 = routing.ranks_at(RoutingPool::GrpcPipelineRegular, "grpc://dp-0:50051");
    let alt_id = worker_id(ranks0[1].as_ref());
    assert!(excl.update_engine_representative("grpc://dp-0:50051", alt_id));
    assert!(!excl.update_engine_representative("grpc://dp-0:50051", alt_id));

    // When `native_view` is supplied, use its published per-listener representative (e.g. rank 3
    // when ranks 0..3 are not advertised) in O(1) without probing siblings.
    let sibling_reads = Arc::new(AtomicUsize::new(0));
    let sparse: Vec<Arc<dyn Worker>> = (0..4_usize)
        .map(|rank| {
            let built: Arc<dyn Worker> = Arc::new(
                native_worker("grpc://dp-sparse:50052", 1)
                    .dp_config(rank, 4)
                    .label(
                        REALTIME_NATIVE_CAPABILITIES_LABEL,
                        caps(MODEL, 1, 4, vec![3]),
                    )
                    .build(),
            );
            if rank < 3 {
                counting_url_reads(built, Arc::clone(&sibling_reads))
            } else {
                built
            }
        })
        .collect();
    let rank3_id = worker_id(sparse[3].as_ref());
    let sparse_routing = Arc::new(RoutingSnapshot::of_model(MODEL, Arc::from(sparse)));
    assert_eq!(
        sparse_routing
            .ranks_at(RoutingPool::GrpcPipelineRegular, "grpc://dp-sparse:50052")
            .len(),
        4
    );
    sibling_reads.store(0, Ordering::SeqCst);
    let mut sparse_excl = LocalExclusions::default();
    assert!(sparse_excl.insert_listener("grpc://dp-sparse:50052".to_owned()));
    sparse_excl.ensure_engine_ids(
        &sparse_routing,
        RoutingPool::GrpcPipelineRegular,
        sparse_routing.native_realtime_view(MODEL),
    );
    assert_eq!(sparse_excl.cached_engine_ids, vec![rank3_id]);
    assert_eq!(
        sibling_reads.load(Ordering::SeqCst),
        0,
        "ensure_engine_ids must not read unadvertised sibling ranks"
    );
}

#[test]
fn active_open_breaker_stays_on_fast_path_and_expired_breaker_advances_deadline() {
    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let (workers, _, placer) = make_placer();
    let live = register(&workers, native_worker(A, 1));
    let long_open = register(
        &workers,
        native_worker(B, 1).circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        }),
    );
    long_open.record_circuit_breaker_outcome(false);
    let held_live = placer
        .tracker
        .try_reserve_pending(live.as_ref(), 1)
        .expect("occupy live");

    let snap = workers.get_routing_snapshot(MODEL);
    let summary_snap = snap
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary)
        .and_then(PoolRoutingSummary::try_snapshot)
        .expect("summary snapshot");
    assert!(summary_snap.has_breaker_open());
    assert!(!summary_snap.has_indeterminate());
    assert!(summary_snap.breaker_probe_in().is_some());
    let mut local = LocalExclusions::default();
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap, MODEL, filter, &[], &mut local, false),
        Ok(PoolAction::WaitForSlot)
    ));
    assert!(
        local.checked_state.is_some(),
        "active open breaker must stay on the O(1) indexed fast path"
    );

    // Expired stalled+breaker-open and overloaded+breaker-open siblings are probed in O(1) via
    // `probe_due_breakers`, leaving `long_open`'s 60s window active on the fast path immediately.
    let expired = register(
        &workers,
        native_worker("grpc://expired-c:50053", 1).circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        }),
    );
    assert!(expired.set_stall(Some(StallReason::Unreachable)));
    expired.record_circuit_breaker_outcome(false);
    let expired_over = register(
        &workers,
        native_worker("grpc://expired-d:50054", 1).circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        }),
    );
    expired_over.set_overloaded(true);
    expired_over.record_circuit_breaker_outcome(false);
    let snap2 = workers.get_routing_snapshot(MODEL);
    assert!(snap2
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary)
        .and_then(PoolRoutingSummary::try_snapshot)
        .expect("snap2")
        .has_due_breaker_probe());
    let mut local2 = LocalExclusions::default();
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap2, MODEL, filter, &[], &mut local2, false),
        Ok(PoolAction::WaitForSlot)
    ));
    assert!(
        local2.checked_state.is_some(),
        "due-breaker probe must stay on the O(1) fast path without scanning the pool"
    );
    assert!(!expired
        .runtime_state()
        .expect("runtime")
        .is_published_breaker_open());
    assert!(!expired_over
        .runtime_state()
        .expect("runtime")
        .is_published_breaker_open());
    assert!(expired_over.is_published_overloaded());
    let after = snap2
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary)
        .and_then(PoolRoutingSummary::try_snapshot)
        .expect("after");
    assert!(after.has_breaker_open());
    assert!(!after.has_due_breaker_probe());
    assert!(!after.has_indeterminate());

    // Publishing an earlier breaker deadline wakes registered `AvailableWaker` subscribers.
    #[derive(Debug, Default)]
    struct Counter(AtomicUsize);
    impl AvailableWaker for Counter {
        fn wake_available(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let wakes = Arc::new(Counter::default());
    let waker: Arc<dyn AvailableWaker> = Arc::<Counter>::clone(&wakes);
    assert!(snap2
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary)
        .expect("summary")
        .add_available_waker(&waker));
    expired.record_circuit_breaker_outcome(false);
    assert!(
        wakes.0.load(Ordering::SeqCst) >= 1,
        "earlier open-breaker deadline must wake waiters"
    );
    drop(held_live);
}

#[tokio::test]
async fn placer_wakes_when_open_breaker_expires_including_overloaded_spare() {
    use std::time::Instant as WallInstant;

    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    let short_cb = || CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_millis(30),
        window_duration: Duration::from_secs(60),
    };

    let (workers, _, placer) = make_placer();
    let full = register(&workers, native_worker(A, 1));
    let spare = register(
        &workers,
        native_worker(B, 1).circuit_breaker_config(short_cb()),
    );
    let _held = placer
        .tracker
        .try_reserve_pending(full.as_ref(), 1)
        .expect("occupy full");
    spare.record_circuit_breaker_outcome(false);
    let start = WallInstant::now();
    let placed = placer
        .place(&native_req(MODEL, Duration::from_secs(5)))
        .await
        .expect("wakes when open breaker expires");
    assert_eq!(placed.worker.url(), B);
    assert!(start.elapsed() < Duration::from_secs(2));
    drop(placed);

    let (ow, policies, over_placer) = make_placer();
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    let config = RouterConfig::default();
    let applied = config
        .hosted_policy(&spec, &config.stage_table(None))
        .expect("valid policy");
    engine_on(&policies, applied);
    let ofull = register(&ow, native_worker(A, 1));
    let ospare = register(&ow, native_worker(B, 1).circuit_breaker_config(short_cb()));
    let _oheld = over_placer
        .tracker
        .try_reserve_pending(ofull.as_ref(), 1)
        .expect("occupy ofull");
    ospare.set_overloaded(true);
    ospare.record_circuit_breaker_outcome(false);
    let start = WallInstant::now();
    let placed = over_placer
        .place(&native_req(MODEL, Duration::from_secs(5)))
        .await
        .expect("wakes when overloaded open breaker expires");
    assert_eq!(placed.worker.url(), B);
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn bounded_breaker_probes_skip_when_healthy_and_drain_excess_asynchronously() {
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig, runtime::MAX_SYNC_BREAKER_PROBES,
    };

    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let (workers, _, placer) = make_placer();
    let healthy = register(&workers, native_worker(A, 1));
    let mut expired = Vec::new();
    for i in 0..20 {
        let w = register(
            &workers,
            native_worker(&format!("grpc://exp-{i}:50060"), 1).circuit_breaker_config(
                CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    window_duration: Duration::from_secs(60),
                },
            ),
        );
        assert!(w.set_stall(Some(StallReason::Unreachable)));
        w.record_circuit_breaker_outcome(false);
        expired.push(w);
    }
    let snap = workers.get_routing_snapshot(MODEL);
    let summary = snap
        .routing()
        .native_realtime_view(MODEL)
        .and_then(NativeRealtimeView::summary_arc)
        .expect("summary");
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &[],
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::Proceed)
    ));
    let cleared = || {
        expired
            .iter()
            .filter(|w| !w.runtime_state().expect("rt").is_published_breaker_open())
            .count()
    };
    assert_eq!(
        cleared(),
        0,
        "expired breakers must not be probed while a healthy listener has capacity"
    );

    let _held = placer
        .tracker
        .try_reserve_pending(healthy.as_ref(), 1)
        .expect("occupy healthy");
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &[],
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::WaitForSlot)
    ));
    assert_eq!(
        cleared(),
        MAX_SYNC_BREAKER_PROBES,
        "synchronous probe must stop at MAX_SYNC_BREAKER_PROBES"
    );
    assert!(summary.is_breaker_probe_in_progress());
    for _ in 0..100 {
        tokio::task::yield_now().await;
        if !summary.is_breaker_probe_in_progress()
            && !summary
                .try_snapshot()
                .expect("snap")
                .has_due_breaker_probe()
        {
            break;
        }
    }
    assert_eq!(
        cleared(),
        20,
        "background drain must clear remaining due breakers"
    );
    assert!(!summary.is_breaker_probe_in_progress());
}

#[tokio::test]
async fn unrelated_due_breaker_preserves_exclusion_cursor_and_churn_slow_path_probes_overloaded() {
    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let (workers, policies, placer) = make_placer();
    let healthy = register(&workers, native_worker(A, 1));
    let full = register(&workers, native_worker(B, 1));
    let overloaded_exp = register(
        &workers,
        native_worker("grpc://over-exp:50061", 1).circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        }),
    );
    overloaded_exp.set_overloaded(true);
    overloaded_exp.record_circuit_breaker_outcome(false);
    let _hold_full = placer
        .tracker
        .try_reserve_pending(full.as_ref(), 1)
        .expect("occupy full");
    let snap = workers.get_routing_snapshot(MODEL);
    let mut local = LocalExclusions::default();
    assert!(local.insert_listener(B.to_owned()));
    assert!(matches!(
        placer.classify_native_pool_outcome(MODEL, &snap, MODEL, filter, &[], &mut local, false),
        Ok(PoolAction::Proceed)
    ));
    assert!(
        local.checked_state.is_some(),
        "tracked due breaker behind healthy spare must still save cursor state"
    );
    assert_eq!(local.checked_listener_count, 1);
    drop(_hold_full);

    // Enable an engine so policy-liftable overloaded workers count, exclude healthy and full, and
    // force all 4 indexed retries to churn via `CLASSIFY_HOOK` into the slow fallback.
    let mut spec = PolicySpec::preset("round_robin").expect("preset");
    spec.generation = 1;
    policies.set_engine(engine_under(&workers, &spec));
    struct ClearHook;
    impl Drop for ClearHook {
        fn drop(&mut self) {
            CLASSIFY_HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }
    let _clear = ClearHook;
    let tracker = Arc::clone(&placer.tracker);
    let churn_worker = Arc::clone(&healthy);
    CLASSIFY_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let guard = tracker.try_reserve_pending(churn_worker.as_ref(), 1);
            drop(guard);
        }));
    });
    let excluded = [A.to_owned(), B.to_owned()];
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &excluded,
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::Proceed)
    ));
    assert!(
        !overloaded_exp
            .runtime_state()
            .expect("rt")
            .is_published_breaker_open(),
        "slow fallback under fast_filter churn must probe expired overloaded spare"
    );
}

#[tokio::test]
async fn embedded_round_robin_uses_indexed_demand_and_enforces_hard_exclusions() {
    let (workers, policies, placer) = make_placer();
    let mut native = Vec::new();
    for i in 0..40 {
        let w = register(&workers, native_worker(&format!("grpc://rr-{i}:50070"), 1));
        native.push(w);
    }
    // Register a non-realtime gRPC worker for the same model so mixed-pool demand is exercised.
    let plain = register(
        &workers,
        BasicWorkerBuilder::new("grpc://rr-plain:50071")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check()),
    );
    // Policy intentionally omits `not-tried` to confirm exclusions remain hard, not soft.
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    policies.set_engine(engine_under(&workers, &spec));

    // Ordinary pool `lent` must keep `native_realtime == false` so runtime demand kinds do not
    // split; `lent_native_realtime` exposes strictly the 40 native workers for bounded draws.
    let snap = workers.generation(MODEL);
    let regular = snap.lent(RoutingPool::GrpcPipelineRegular);
    assert_eq!(regular.workers.len(), 41);
    assert!(regular
        .facts
        .is_none_or(|facts| facts.iter().all(|f| !f.demands.support.native_realtime)));
    let native_list = snap.lent_native_realtime(MODEL).expect("native list");
    assert_eq!(native_list.workers.len(), 40);
    assert!(native_list
        .facts
        .expect("native facts")
        .iter()
        .all(|f| f.demands.support.native_realtime));

    let excluded = [native[0].url().to_owned()];
    let _hold_first = placer
        .tracker
        .try_reserve_pending(native[1].as_ref(), 1)
        .expect("occupy native[1]");
    let mut seen = HashSet::new();
    let mut held = Vec::new();
    for _ in 0..38 {
        let placed = placer
            .place(&RealtimePlacementRequest {
                exclude_workers: &excluded,
                setup_timeout: Duration::ZERO,
                ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
            })
            .await
            .expect("placed");
        assert_ne!(placed.worker.url(), plain.url());
        assert_ne!(placed.worker.url(), native[0].url());
        assert_ne!(placed.worker.url(), native[1].url());
        seen.insert(placed.worker.url().to_owned());
        held.push(placed);
    }
    assert_eq!(seen.len(), 38);
    let exhausted = placer
        .place(&RealtimePlacementRequest {
            exclude_workers: &excluded,
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        })
        .await;
    assert!(matches!(
        exhausted,
        Err(RealtimePlacementError::CapacityExhausted { .. })
    ));
}

#[tokio::test]
async fn embedded_target_worker_header_skips_excluded_and_full_listeners() {
    let (workers, policies, placer) = make_placer();
    let _plain = register(
        &workers,
        BasicWorkerBuilder::new("grpc://tgt-plain:50080")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check()),
    );
    let a = register(&workers, native_worker("grpc://tgt-a:50081", 1));
    let b = register(&workers, native_worker("grpc://tgt-b:50082", 1));
    let mut spec = PolicySpec::preset("consistent_hashing").expect("preset");
    spec.generation = 1;
    policies.set_engine(engine_under(&workers, &spec));

    let mut headers = HeaderMap::new();
    headers.insert("x-smg-target-worker", HeaderValue::from_static("0"));
    let first = placer
        .place(&RealtimePlacementRequest {
            headers: Some(&headers),
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        })
        .await
        .expect("first target");
    let (first_url, other_url, first_worker) = if first.worker.url() == a.url() {
        (a.url().to_owned(), b.url().to_owned(), Arc::clone(&a))
    } else {
        (b.url().to_owned(), a.url().to_owned(), Arc::clone(&b))
    };
    drop(first);

    // Caller exact-URL exclusion must be skipped when counting target index 0.
    let excluded = [first_url];
    let picked = placer
        .place(&RealtimePlacementRequest {
            headers: Some(&headers),
            exclude_workers: &excluded,
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        })
        .await
        .expect("skip excluded target");
    assert_eq!(picked.worker.url(), other_url);
    drop(picked);

    // Full listener excluded via `tried_engines` on retry must also be skipped when counting 0.
    let _hold = placer
        .tracker
        .try_reserve_pending(first_worker.as_ref(), 1)
        .expect("occupy first");
    let picked = placer
        .place(&RealtimePlacementRequest {
            headers: Some(&headers),
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        })
        .await
        .expect("skip full target");
    assert_eq!(picked.worker.url(), other_url);
}

#[tokio::test]
async fn slow_fallback_partial_breaker_recovery_returns_proceed_on_in_progress() {
    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let (workers, policies, placer) = make_placer();
    let healthy = register(&workers, native_worker("grpc://part-h:50090", 1));
    for i in 0..9_usize {
        let w = register(
            &workers,
            native_worker(&format!("grpc://part-o-{i}:50091"), 1).circuit_breaker_config(
                CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    window_duration: Duration::from_secs(60),
                },
            ),
        );
        w.set_overloaded(true);
        w.record_circuit_breaker_outcome(false);
    }
    let mut spec = PolicySpec::preset("round_robin").expect("preset");
    spec.generation = 1;
    policies.set_engine(engine_under(&workers, &spec));
    let snap = workers.get_routing_snapshot(MODEL);
    struct ClearHook;
    impl Drop for ClearHook {
        fn drop(&mut self) {
            CLASSIFY_HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }
    let _clear = ClearHook;
    let tracker = Arc::clone(&placer.tracker);
    let churn = Arc::clone(&healthy);
    CLASSIFY_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let guard = tracker.try_reserve_pending(churn.as_ref(), 1);
            drop(guard);
        }));
    });
    let excluded = [healthy.url().to_owned()];
    SLOW_POOL_SCANS.with(|count| count.set(0));
    assert!(matches!(
        placer.classify_native_pool_outcome(
            MODEL,
            &snap,
            MODEL,
            filter,
            &excluded,
            &mut LocalExclusions::default(),
            false,
        ),
        Ok(PoolAction::Proceed)
    ));
    assert_eq!(
        SLOW_POOL_SCANS.with(std::cell::Cell::get),
        1,
        "partial breaker recovery under churn must not repeat the full worker scan"
    );
}

#[test]
fn native_realtime_lent_preserves_stated_facts_and_shadows_aliases() {
    use smg_worker::labels::{MM_PROCESSOR_LABEL, SUPPORTS_VISION_LABEL};

    let (workers, _, _) = make_placer();
    register(
        &workers,
        native_worker("grpc://facts-v:50095", 1)
            .runtime_type(RuntimeType::Vllm)
            .label(SUPPORTS_VISION_LABEL, "true")
            .label(MM_PROCESSOR_LABEL, "smg"),
    );
    register(
        &workers,
        native_worker("grpc://facts-lm:50096", 1)
            .runtime_type(RuntimeType::Sglang)
            .label(SUPPORTS_VISION_LABEL, "false")
            .label(MM_PROCESSOR_LABEL, "smg"),
    );
    register(&workers, native_worker("grpc://facts-default:50097", 1));
    let snap = workers.get_routing_snapshot(MODEL);
    let native_list = snap.lent_native_realtime(MODEL).expect("native list");
    let mut expected = stated_facts(native_list.workers);
    for fact in &mut expected {
        fact.demands.support.native_realtime = true;
    }
    assert_eq!(native_list.facts.expect("facts"), &*expected);

    let card_a = ModelCard::new("model-a").with_alias("model-b");
    let card_b = ModelCard::new("model-b");
    let shadowed: Arc<dyn Worker> = Arc::new(
        native_worker("grpc://shadow-1:50098", 1)
            .models(WorkerModels::Multi(vec![card_a, card_b]))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps("model-a", 1, 1, vec![0]),
            )
            .build(),
    );
    assert!(shadowed.supports_native_realtime_model("model-a"));
    assert!(!shadowed.supports_native_realtime_model("model-b"));
    let snap_b = RoutingSnapshot::of_model("model-b", Arc::from([shadowed]));
    assert!(!snap_b.realtime_summary().has_native_realtime);

    let card_x = ModelCard::new("model-x").with_alias("shared-alias");
    let card_a2 = ModelCard::new("model-a").with_alias("shared-alias");
    let alias_shadowed: Arc<dyn Worker> = Arc::new(
        native_worker("grpc://shadow-2:50099", 1)
            .models(WorkerModels::Multi(vec![card_x, card_a2]))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps("model-a", 1, 1, vec![0]),
            )
            .build(),
    );
    assert!(alias_shadowed.supports_native_realtime_model("model-a"));
    assert!(!alias_shadowed.supports_native_realtime_model("shared-alias"));
}

#[tokio::test]
async fn embedded_has_capacity_limits_refused_sibling_waits_for_approved_full_listener() {
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy",{"has-capacity":{"refuse_when_all_overloaded":true,
        "limits":[{"limit":2,"metrics":[{"name":"candidate.in_flight"}]}]}},"not-tried"],
        "score":["least-requests"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid has-capacity.limits spec");
    let (workers, policies, placer) = make_placer();
    let placer = Arc::new(placer);
    let config = RouterConfig::default();
    engine_on(
        &policies,
        config
            .hosted_policy(&spec, &config.stage_table(None))
            .expect("policy"),
    );
    let _a = register(&workers, native_worker(A, 1));
    let b = register(&workers, native_worker(B, 1));
    // Push B above `candidate.in_flight` limit while keeping B non-overloaded with free realtime room.
    let _b_load = [
        WorkerLoadGuard::with_key(Arc::clone(&b), None),
        WorkerLoadGuard::with_key(Arc::clone(&b), None),
        WorkerLoadGuard::with_key(Arc::clone(&b), None),
    ];

    let mut req = RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription);
    req.setup_timeout = Duration::from_millis(500);
    let first = placer.place(&req).await.expect("first picks A");
    assert_eq!(first.worker.url(), A);

    let placer_bg = Arc::clone(&placer);
    let waiter = tokio::spawn(async move {
        let mut req2 =
            RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription);
        req2.setup_timeout = Duration::from_millis(500);
        placer_bg.place(&req2).await
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(
        !waiter.is_finished(),
        "second setup must wait for approved full A instead of shedding on limit-refused B"
    );
    drop(first);

    let second = waiter
        .await
        .expect("waiter join")
        .expect("second setup succeeds on A after slot release");
    assert_eq!(second.worker.url(), A);
}

#[test]
fn fleet_and_wildcard_model_capacity_slots_stay_isolated() {
    let (workers, _, placer) = make_placer();
    let w = register(
        &workers,
        native_worker("grpc://wild-iso:50090", 1)
            .model(ModelCard::new(UNKNOWN_MODEL_ID))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                caps(UNKNOWN_MODEL_ID, 1, 1, vec![0]),
            ),
    );
    let model_snap = Arc::new(RoutingSnapshot::of_model(
        UNKNOWN_MODEL_ID,
        Arc::from([Arc::clone(&w)]),
    ));
    let fleet_snap = Arc::new(RoutingSnapshot::of_fleet(Arc::from([Arc::clone(&w)])));
    placer
        .tracker
        .on_generation(GenerationScope::Model(UNKNOWN_MODEL_ID), Some(&model_snap));
    placer
        .tracker
        .on_generation(GenerationScope::Fleet, Some(&fleet_snap));
    let held = placer
        .tracker
        .try_reserve_pending(w.as_ref(), 1)
        .expect("reserve wildcard");
    let model_cap = placer
        .tracker
        .lookup_model_capacity(UNKNOWN_MODEL_ID, &model_snap)
        .expect("model slot kept");
    let fleet_cap = placer
        .tracker
        .lookup_model_capacity(UNKNOWN_MODEL_ID, &fleet_snap)
        .expect("fleet slot kept");
    assert_eq!(
        model_cap.agg.try_read_with_sequence().map(|g| g.available),
        Some(1)
    );
    assert_eq!(
        fleet_cap.agg.try_read_with_sequence().map(|g| g.available),
        Some(1)
    );
    placer
        .tracker
        .on_generation(GenerationScope::Model(UNKNOWN_MODEL_ID), None);
    assert!(placer
        .tracker
        .lookup_model_capacity(UNKNOWN_MODEL_ID, &model_snap)
        .is_none());
    assert!(placer
        .tracker
        .lookup_model_capacity(UNKNOWN_MODEL_ID, &fleet_snap)
        .is_some());
    drop(held);
    assert_eq!(
        fleet_cap.agg.try_read_with_sequence().map(|g| g.available),
        Some(0)
    );
}
