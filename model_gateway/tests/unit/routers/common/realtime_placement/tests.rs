#![expect(
    clippy::disallowed_methods,
    reason = "unit tests spawn loopback mock tasks and assert on test setup"
)]

use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};

use axum::http::StatusCode;
use mock_worker::{
    config::{Config, SchedulerWire},
    grpc::serve_with_realtime_until,
    realtime::MockRealtimeService,
};
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::document::PolicySpec;
use smg_grpc_client::{NoopTraceInjector, RealtimeOpenOutcome};
use smg_worker::{
    identity::basic::{RuntimeType, WorkerType},
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    realtime::{
        RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation, RealtimeSessionLimits,
        RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
    },
    test_support::no_health_check,
};
use tokio::sync::{oneshot, watch};

use super::*;
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    middleware::request_id::OWN_REQUEST_ID,
    routers::{
        common::placement::{
            hold::{engine_under, holding_engine},
            tests::{engine_on, hearing_engine_on},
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
        resolve_native_realtime_eligibility(&valid, MODEL, &filter).expect("eligible");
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
    assert!(!is_native_realtime_eligible(&http_relay, MODEL, &filter));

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
        &filter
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
    assert!(!is_native_realtime_eligible(&zmq, MODEL, &filter));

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
    assert!(!is_native_realtime_eligible(&zero_cap, MODEL, &filter));

    let wrong_version = RealtimeRouteFilter {
        protocol_version: REALTIME_PROTOCOL_VERSION + 1,
        ..filter
    };
    assert!(!is_native_realtime_eligible(&valid, MODEL, &wrong_version));

    let wildcard = BasicWorkerBuilder::new("grpc://w:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .label(
            REALTIME_NATIVE_CAPABILITIES_LABEL,
            caps(MODEL, 1, 1, vec![0]),
        )
        .build();
    assert!(is_native_realtime_eligible(&wildcard, MODEL, &filter));
    assert!(is_native_realtime_eligible(
        &wildcard,
        UNKNOWN_MODEL_ID,
        &filter
    ));
    assert!(!is_native_realtime_eligible(
        &wildcard,
        "other-model",
        &filter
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
    let filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    let pool = vec![Arc::clone(&r0), Arc::clone(&r1)];
    assert!(fully_excluded_engines(&pool, MODEL, &filter, &[r0.url().to_owned()], &[]).is_empty());
    assert_eq!(
        fully_excluded_engines(
            &pool,
            MODEL,
            &filter,
            &[r0.url().to_owned(), r1.url().to_owned()],
            &[]
        ),
        vec!["grpc://dp:50051".to_owned()]
    );

    let mut req = native_req(MODEL, Duration::ZERO);
    let excluded = [r0.url().to_owned()];
    req.exclude_workers = &excluded;
    let placed = placer.place(&req).await.expect("sibling rank");
    assert_eq!(placed.worker.url(), r1.url());
    assert_eq!(placed.dp_rank, Some(1));

    let mut pin0 = native_req(MODEL, Duration::ZERO);
    pin0.dp_rank = Some(0);
    let placed0 = placer.place(&pin0).await.expect("rank 0");
    assert_eq!(placed0.worker.url(), r0.url());
    assert_eq!(placed0.dp_rank, Some(0));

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
        ),
    };
    let ext = placement.into_external_worker(None);
    assert_eq!(ext.url(), A);
    assert!(dropped.load(Ordering::SeqCst));
}
