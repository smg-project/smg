//! Remote Grand Central placement, race, failover, and reconnect lease-restoration tests.
#![expect(
    clippy::disallowed_methods,
    clippy::expect_used,
    reason = "integration tests spawn loopback controllers and mock workers"
)]

use std::{future::Future, net::SocketAddr};

use bytes::Bytes;
use mock_worker::{
    config::{Config, SchedulerWire},
    grpc::serve_with_realtime_until,
    realtime::{MockRealtimeService, ScriptedPartial, UtteranceScript},
};
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::{
    engine::{Role, WireModes, WorkerId},
    service::controller::{Controller, Scope, State},
    store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};
use smg_grpc_client::{
    realtime::DEFAULT_OUTBOUND_CAPACITY,
    realtime_proto::{
        server_frame, AudioEncoding, AudioFormat, CloseReason, ErrorCode, OpenSession, PartialKind,
        RealtimeOperation as ProtoOp, TurnDetectionMode,
    },
    NoopTraceInjector, RealtimeOpenOutcome,
};
use smg_worker::{
    identity::basic::{RuntimeType, WorkerType},
    realtime::{
        RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation, RealtimeSessionLimits,
        RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
    },
    test_support::no_health_check,
};
use tokio::sync::{oneshot, Notify};

use super::*;
use crate::{
    app_context::{
        worker_follower_tests::{controller_config, front_that_ends, keeper_under, link, until},
        AppContext,
    },
    config::types::RouterConfig,
    routers::grpc::backend_client::BasicWorkerBuilder,
};

const MODEL: &str = "Qwen/Qwen3-ASR-1.7B";
const WITHIN: Duration = Duration::from_secs(20);

const LEAST_REQUESTS: &str = r#"apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy]
    score: [least-requests]
    pick: best
bindings:
- match: {model: "*"}
  profile: default
"#;

const ROUND_ROBIN: &str = r#"apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy]
    pick: round-robin
bindings:
- match: {model: "*"}
  profile: default
"#;

struct Served {
    address: SocketAddr,
    store: Arc<MemoryStore>,
    holder: Arc<Objects<Members>>,
}

async fn under_controller<F: Future<Output = ()>>(spec: &str, body: impl FnOnce(Served) -> F) {
    let file = tempfile::NamedTempFile::new().expect("spec file");
    std::fs::write(file.path(), spec).expect("write spec");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("bind controller");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller.spec_file(file.path()).await.expect("load spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway scope");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let stop = Arc::new(Notify::new());
    let serving = controller.serve(stop.notified());
    let run = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        body(Served {
            address,
            store,
            holder,
        })
        .await;
        stop.notify_one();
    };
    let (serving, ()) = tokio::join!(serving, run);
    serving.expect("controller stops cleanly");
}

fn native_label(max_sessions: u32, dp_size: u32, ranks: Vec<u32>) -> String {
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
        model_id: MODEL.to_owned(),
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
    .expect("valid capabilities")
}

fn upsert_and_connect(served: &Served, facts: WorkerFacts) -> WorkerId {
    let id = served
        .holder
        .upsert(&served.store, facts, Registrant::Control)
        .expect("upsert worker")
        .id();
    let rev = served.holder.read_row(id).expect("row stands").revision;
    served.holder.connect_row(&served.store, id, rev);
    id
}

fn tell_native(served: &Served, url: &str, max_sessions: u32) -> WorkerId {
    let mut facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        engine_kind: "vllm".to_owned(),
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    facts.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(max_sessions, 1, vec![0]),
    );
    upsert_and_connect(served, facts)
}

fn tell_plain_grpc(served: &Served, url: &str) -> WorkerId {
    upsert_and_connect(
        served,
        WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            engine_kind: "vllm".to_owned(),
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        },
    )
}

fn tell_http_relay(served: &Served, url: &str) -> WorkerId {
    let mut facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    facts
        .labels
        .insert("realtime".to_owned(), "true".to_owned());
    upsert_and_connect(served, facts)
}

fn booked(served: &Served, row: WorkerId) -> usize {
    let object = served.holder.object(row).expect("row object");
    served
        .holder
        .registry()
        .get(&object)
        .expect("worker")
        .load()
}

fn dispatched(served: &Served, row: WorkerId) -> usize {
    drop(
        served
            .store
            .expire(Instant::now() + Duration::from_secs(60)),
    );
    booked(served, row)
}

async fn gateway(address: SocketAddr, port: u16, expected_workers: usize) -> Arc<AppContext> {
    let config = RouterConfig {
        port,
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("followed workers ready", || {
        let workers = app.worker_registry.get_all();
        workers.len() == expected_workers && workers.iter().all(|w| w.is_healthy())
    })
    .await;
    until("controller link stands", || link(&app).stands()).await;
    app
}

async fn spawn_realtime_worker(
    max_sessions: u32,
) -> (String, MockRealtimeService, oneshot::Sender<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, max_sessions);
    let mock = MockRealtimeService::supported(caps).push_script(UtteranceScript {
        partials: vec![ScriptedPartial {
            kind: PartialKind::StableDelta,
            text: "ok".to_owned(),
            engine_request_id: "eng-1".to_owned(),
            submission_ordinal: 1,
            audio_end_ms: 20,
            token_count: 1,
        }],
        final_text: "ok".to_owned(),
        engine_request_id: "eng-1".to_owned(),
        submission_ordinal: 1,
        ..Default::default()
    });
    let cfg = Config {
        grpc_wire: SchedulerWire::Vllm,
        model_id: MODEL.to_owned(),
        ..Config::default()
    };
    let (tx, rx) = oneshot::channel();
    tokio::spawn(serve_with_realtime_until(
        Arc::new(cfg),
        listener,
        Some(mock.clone()),
        async move {
            let _ = rx.await;
        },
    ));
    (format!("grpc://{addr}"), mock, tx)
}

fn open_frame(session_id: &str, dp_rank: Option<u32>) -> OpenSession {
    OpenSession {
        session_id: session_id.to_owned(),
        protocol_version: REALTIME_PROTOCOL_VERSION,
        model_id: MODEL.to_owned(),
        operation: ProtoOp::Transcription as i32,
        input_format: Some(AudioFormat {
            encoding: AudioEncoding::PcmS16le as i32,
            sample_rate_hz: 16_000,
            channels: 1,
        }),
        turn_detection: TurnDetectionMode::Manual as i32,
        dp_rank,
        language: None,
        prompt: None,
        include_provisional_partials: false,
    }
}

fn traces() -> BoxedTraceInjector {
    Arc::new(NoopTraceInjector)
}

#[tokio::test]
async fn remote_single_counting_and_least_requests_balance() {
    under_controller(LEAST_REQUESTS, |served| async move {
        let r1 = tell_native(&served, "grpc://w1:50051", 4);
        let r2 = tell_native(&served, "grpc://w2:50052", 4);
        let app = gateway(served.address, 30_101, 2).await;
        assert!(link(&app).welcome().protocol >= LEASE_RESTORE_PROTOCOL);

        let req = RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription);
        let mut p1 = app.realtime_placer.place(&req).await.expect("first");
        let first_row = if p1.worker.url() == "grpc://w1:50051" {
            r1
        } else {
            r2
        };
        assert_eq!(booked(&served, first_row), 1);
        assert!(p1.lease.dispatch_deadline().is_some());

        p1.lease.mark_dispatched().expect("dispatch");
        until("dispatched lease sticks", || {
            dispatched(&served, first_row) == 1
        })
        .await;
        p1.lease.mark_live(0).expect("live");
        let _proc = p1.lease.begin_processing();
        assert_eq!(booked(&served, first_row), 1);
        assert_eq!(p1.worker.load(), 1);

        let p2 = app.realtime_placer.place(&req).await.expect("second");
        assert_ne!(
            p2.worker.url(),
            p1.worker.url(),
            "second open picks idle worker"
        );
        let second_row = if first_row == r1 { r2 } else { r1 };
        assert_eq!(booked(&served, second_row), 1);

        // Dropping p2 while Pending releases its lease cleanly.
        drop(p2);
        until("pending lease released", || {
            booked(&served, second_row) == 0
        })
        .await;

        drop(_proc);
        drop(p1);
        until("live lease completed", || booked(&served, first_row) == 0).await;
    })
    .await;
}

#[tokio::test]
async fn remote_mixed_transports_are_isolated_for_same_model() {
    under_controller(ROUND_ROBIN, |served| async move {
        let http_row = tell_http_relay(&served, "http://relay:8000");
        let plain_row = tell_plain_grpc(&served, "grpc://plain:50051");
        let native_row = tell_native(&served, "grpc://native:50052", 4);
        let app = gateway(served.address, 30_102, 3).await;

        for _ in 0..4 {
            let native = app
                .realtime_placer
                .place(&RealtimePlacementRequest::native_grpc(
                    MODEL,
                    RealtimeOperation::Transcription,
                ))
                .await
                .expect("native");
            assert_eq!(native.worker.url(), "grpc://native:50052");

            let relay = app
                .realtime_placer
                .place(&RealtimePlacementRequest::http_relay(MODEL))
                .await
                .expect("http relay");
            assert_eq!(relay.worker.url(), "http://relay:8000");
        }
        until("all leases freed", || {
            booked(&served, http_row) == 0
                && booked(&served, plain_row) == 0
                && booked(&served, native_row) == 0
        })
        .await;
    })
    .await;
}

#[tokio::test]
async fn two_gateways_race_for_last_slot_and_fail_over() {
    let (url1, mock1, _stop1) = spawn_realtime_worker(1).await;
    let (url2, mock2, _stop2) = spawn_realtime_worker(1).await;

    under_controller(ROUND_ROBIN, |served| async move {
        let r1 = tell_native(&served, &url1, 1);
        let gw1 = gateway(served.address, 30_103, 1).await;
        let gw2 = gateway(served.address, 30_104, 1).await;

        let req = RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription);
        let (p1, p2) = tokio::join!(
            gw1.realtime_placer.place(&req),
            gw2.realtime_placer.place(&req),
        );
        let mut p1 = p1.expect("gw1 placed");
        let mut p2 = p2.expect("gw2 placed");
        let c1 = p1.connect_client(traces()).await.expect("gw1 connect");
        let c2 = p2.connect_client(traces()).await.expect("gw2 connect");
        p1.lease.mark_dispatched().expect("gw1 dispatch");
        p2.lease.mark_dispatched().expect("gw2 dispatch");

        let (o1, o2) = tokio::join!(
            c1.open_session(open_frame("s-gw1", Some(0)), DEFAULT_OUTBOUND_CAPACITY),
            c2.open_session(open_frame("s-gw2", Some(0)), DEFAULT_OUTBOUND_CAPACITY),
        );
        let (o1, o2) = (o1.expect("rpc1"), o2.expect("rpc2"));
        let (_winner_session, mut winner, loser_gw, loser) = match (o1, o2) {
            (RealtimeOpenOutcome::Opened { session, .. }, RealtimeOpenOutcome::Rejected(err)) => {
                assert_eq!(err.code, ErrorCode::CapacityExhausted as i32);
                assert!(err.retryable);
                (session, p1, Arc::clone(&gw2), p2)
            }
            (RealtimeOpenOutcome::Rejected(err), RealtimeOpenOutcome::Opened { session, .. }) => {
                assert_eq!(err.code, ErrorCode::CapacityExhausted as i32);
                assert!(err.retryable);
                (session, p2, Arc::clone(&gw1), p1)
            }
            other => panic!("expected one Opened and one Rejected: {other:?}"),
        };
        winner.lease.mark_live(0).expect("winner live");
        let loser_worker = Arc::clone(&loser.worker);
        let excluded = [loser_worker.url().to_owned()];
        drop(loser);

        assert_eq!(loser_worker.load(), 0);
        assert_eq!(
            loser_gw
                .realtime_placer
                .worker_counts(loser_worker.as_ref()),
            RealtimeWorkerSlotCounts::default()
        );
        assert!(loser_worker.circuit_breaker_can_execute());
        until("only winner booked on controller", || {
            booked(&served, r1) == 1
        })
        .await;
        assert_eq!(mock1.active_sessions(), 1);

        // Add second worker and verify loser retries excluding url1 and lands on url2.
        let r2 = tell_native(&served, &url2, 1);
        until("loser sees second worker", || {
            loser_gw.worker_registry.get_all().len() == 2
                && loser_gw
                    .worker_registry
                    .get_all()
                    .iter()
                    .all(|w| w.is_healthy())
        })
        .await;
        let retry_req = RealtimePlacementRequest {
            exclude_workers: &excluded,
            ..req
        };
        let mut retry = loser_gw
            .realtime_placer
            .place(&retry_req)
            .await
            .expect("retry placed on w2");
        assert_eq!(retry.worker.url(), url2);
        let c_retry = retry.connect_client(traces()).await.expect("connect w2");
        retry.lease.mark_dispatched().expect("dispatch w2");
        let opened = c_retry
            .open_session(open_frame("s-retry", Some(0)), DEFAULT_OUTBOUND_CAPACITY)
            .await
            .expect("rpc w2");
        let RealtimeOpenOutcome::Opened { session: _s2, .. } = opened else {
            panic!("expected Opened on w2");
        };
        retry.lease.mark_live(0).expect("live w2");
        assert_eq!(mock2.active_sessions(), 1);
        until("w2 booked", || booked(&served, r2) == 1).await;
    })
    .await;
}

#[tokio::test]
async fn older_controller_uses_eligible_alternate_and_fails_closed_when_none() {
    under_controller(ROUND_ROBIN, |served| async move {
        let plain = tell_plain_grpc(&served, "grpc://plain:50051");
        let native = tell_native(&served, "grpc://native:50052", 4);
        let app = gateway(served.address, 30_105, 2).await;
        app.realtime_placer.set_omit_native_demand(true);

        let req = RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription);
        let mut saw_native = 0usize;
        for _ in 0..6 {
            match app.realtime_placer.place(&req).await {
                Ok(placed) => {
                    assert_eq!(placed.worker.url(), "grpc://native:50052");
                    saw_native += 1;
                }
                Err(RealtimePlacementError::ControllerUnavailable { .. }) => {}
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert!(saw_native > 0, "native alternate must be selectable");
        until("all leases cleared", || {
            booked(&served, plain) == 0 && booked(&served, native) == 0
        })
        .await;
    })
    .await;

    // When controller only knows plain gRPC, a local-only native worker must not be dispatched.
    under_controller(ROUND_ROBIN, |served| async move {
        let plain = tell_plain_grpc(&served, "grpc://plain:50051");
        let app = gateway(served.address, 30_106, 1).await;
        let local_native: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://local-only:50053")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check())
                .label(
                    REALTIME_NATIVE_CAPABILITIES_LABEL,
                    native_label(2, 1, vec![0]),
                )
                .build(),
        );
        local_native.set_status(WorkerStatus::Ready);
        app.worker_registry.register_or_replace(local_native);

        let req = RealtimePlacementRequest {
            setup_timeout: Duration::from_secs(2),
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        };
        app.realtime_placer.set_omit_native_demand(true);
        let err = app
            .realtime_placer
            .place(&req)
            .await
            .expect_err("must fail closed when controller returns only ineligible worker");
        assert!(
            matches!(err, RealtimePlacementError::ControllerUnavailable { .. }),
            "{err:?}"
        );
        until("ineligible lease released", || booked(&served, plain) == 0).await;

        app.realtime_placer.set_omit_native_demand(false);
        let err = app
            .realtime_placer
            .place(&req)
            .await
            .expect_err("controller sheds when no native worker is registered");
        assert!(
            matches!(err, RealtimePlacementError::NoEligibleWorker { .. }),
            "{err:?}"
        );
        assert_eq!(booked(&served, plain), 0);
    })
    .await;
}

#[tokio::test]
async fn controller_loss_preserves_live_stream_and_reconciles_on_reconnect() {
    let (url, _mock, _stop) = spawn_realtime_worker(4).await;

    under_controller(ROUND_ROBIN, |served| async move {
        let row = tell_native(&served, &url, 4);
        let (front, end) = front_that_ends(served.address).await;
        let app = gateway(front, 30_107, 1).await;
        let name = app.stated_name.clone().expect("stated name");
        let req = RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription);

        let mut keep = app.realtime_placer.place(&req).await.expect("keep");
        let c_keep = keep.connect_client(traces()).await.expect("connect keep");
        keep.lease.mark_dispatched().expect("dispatch keep");
        let RealtimeOpenOutcome::Opened {
            session: mut keep_stream,
            ..
        } = c_keep
            .open_session(open_frame("s-keep", Some(0)), DEFAULT_OUTBOUND_CAPACITY)
            .await
            .expect("open keep")
        else {
            panic!("expected keep Opened");
        };
        keep.lease.mark_live(0).expect("keep live");

        let mut drop_offline = app.realtime_placer.place(&req).await.expect("drop_offline");
        drop_offline.lease.mark_live(0).expect("drop_offline live");
        until("both dispatched leases recorded", || {
            dispatched(&served, row) == 2
        })
        .await;

        let mut pending_offline = app
            .realtime_placer
            .place(&req)
            .await
            .expect("pending_offline");
        assert_eq!(booked(&served, row), 3);

        // Drop proxy to simulate controller loss.
        end.send_replace(true);
        until("link closed", || !link(&app).stands()).await;

        // Active live stream stays usable while controller is unreachable.
        keep_stream
            .sender
            .append(1, Bytes::from(vec![0u8; 640]), 0)
            .await
            .expect("append");
        keep_stream
            .sender
            .commit(1, "item-1", 320)
            .await
            .expect("commit");
        let mut got_final = false;
        for _ in 0..3 {
            let frame = keep_stream
                .receiver
                .next_frame()
                .await
                .expect("frame")
                .expect("some");
            if matches!(frame.payload, Some(server_frame::Payload::Final(_))) {
                got_final = true;
            }
        }
        assert!(got_final, "active stream completed turn during outage");

        // New opens fail closed, and an unsent pending guard refuses mark_dispatched.
        let err = app
            .realtime_placer
            .place(&req)
            .await
            .expect_err("new open fails closed");
        assert!(matches!(
            err,
            RealtimePlacementError::ControllerUnavailable {
                reason: "controller_session_closed",
                ..
            }
        ));
        let dispatch_err = pending_offline
            .lease
            .mark_dispatched()
            .expect_err("pending dispatch fails closed offline");
        assert!(matches!(
            dispatch_err,
            RealtimePlacementError::ControllerUnavailable {
                reason: "controller_session_closed",
                ..
            }
        ));
        drop(drop_offline);

        // Reconnect: still-live lease stays restored, offline-dropped lease is released.
        end.send_replace(false);
        until("link restored", || link(&app).stands()).await;
        until("controller reconciled to single live lease", || {
            dispatched(&served, row) == 1
        })
        .await;

        // Simulate gateway crash/restart under the same identity: fresh keeper clears leases.
        end.send_replace(true);
        until("link closed again", || !link(&app).stands()).await;
        let again = keeper_under(served.address, name).await;
        until("stale lease released by inverse rule", || {
            booked(&served, row) == 0
        })
        .await;
        again.stop().await;

        // Stopped keeper fails closed as well.
        app.worker_follower
            .as_ref()
            .expect("worker follower")
            .stop()
            .await;
        let stopped_err = tokio::time::timeout(WITHIN, app.realtime_placer.place(&req))
            .await
            .expect("prompt refusal")
            .expect_err("stopped keeper fails closed");
        assert!(matches!(
            stopped_err,
            RealtimePlacementError::ControllerUnavailable {
                reason: "controller_keeper_stopped",
                ..
            }
        ));

        let _ = keep_stream
            .sender
            .close(CloseReason::ClientRequested, "done")
            .await;
        drop(keep);
    })
    .await;
}

#[tokio::test]
async fn remote_drain_and_dp_rank_isolation() {
    under_controller(ROUND_ROBIN, |served| async move {
        let base = "grpc://dp-host:50051";
        let make_rank = |rank: u16| {
            let mut facts = WorkerFacts {
                key: format!("{base}@{rank}"),
                engine: base.to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                engine_kind: "vllm".to_owned(),
                models: vec![MODEL.to_owned()],
                dp_rank: rank,
                dp_size: 2,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            };
            facts.labels.insert(
                REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
                native_label(2, 2, vec![0, 1]),
            );
            upsert_and_connect(&served, facts)
        };
        let r0 = make_rank(0);
        let r1 = make_rank(1);
        let app = gateway(served.address, 30_108, 2).await;

        let excluded = [format!("{base}@0")];
        let mut live = app
            .realtime_placer
            .place(&RealtimePlacementRequest {
                exclude_workers: &excluded,
                ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
            })
            .await
            .expect("placed on rank 1");
        assert_eq!(live.worker.url(), format!("{base}@1"));
        assert_eq!(live.dp_rank, Some(1));
        live.lease.mark_live(1).expect("live rank 1");

        // Drain rank 1 on the controller: live session continues, new opens route to rank 0.
        let rev = served.holder.read_row(r1).expect("r1").revision;
        assert!(served.holder.drain_row(&served.store, r1, rev));
        until("gateway observes rank 1 draining", || {
            app.worker_registry
                .get_by_url(&format!("{base}@1"))
                .is_some_and(|w| !w.is_available())
        })
        .await;
        assert_eq!(live.lease.phase(), RealtimeLeasePhase::Live);

        let next = app
            .realtime_placer
            .place(&RealtimePlacementRequest::native_grpc(
                MODEL,
                RealtimeOperation::Transcription,
            ))
            .await
            .expect("routes to healthy rank 0");
        assert_eq!(next.worker.url(), format!("{base}@0"));
        assert_eq!(next.dp_rank, Some(0));

        drop(next);
        drop(live);
        until("both rank leases freed", || {
            booked(&served, r0) == 0 && booked(&served, r1) == 0
        })
        .await;
    })
    .await;
}
