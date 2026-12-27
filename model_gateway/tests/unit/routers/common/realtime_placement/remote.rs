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
    document::PolicySpec,
    engine::{Role, WireModes, WorkerId},
    service::{
        controller::{Controller, Scope, State},
        proto,
    },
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
        worker_follower_tests::{
            controller_config, front_that_ends, keeper_under, link,
            unproven_list::scripted::ScriptedController, until,
        },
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
    filter: [healthy, not-overloaded, not-tried]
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
        Box::pin(placement::controller_answers_within(
            Duration::from_secs(1),
            body(Served {
                address,
                store,
                holder,
            }),
        ))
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

const ROUND_ROBIN_JSON: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"default":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"*"},"profile":"default"}]}"#;

#[tokio::test]
async fn remote_retry_after_enforces_waiter_permit_limit() {
    let mut ctrl = ScriptedController::start(8, Some(ROUND_ROBIN_JSON)).await;
    let config = RouterConfig {
        port: 30_109,
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("controller link stands", || link(&app).stands()).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://busy-target:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_label(4, 1, vec![0]),
            )
            .build(),
    );
    local.set_status(WorkerStatus::Ready);
    app.worker_registry.register_or_replace(local);

    // max_waiting = 0 rejects the first RetryAfter immediately without sleeping.
    let placer_zero = Arc::new(
        GatewayRealtimePlacer::new(
            Arc::clone(&app.worker_registry),
            Arc::clone(&app.policy_registry),
        )
        .with_max_waiting(0),
    );
    let started = Instant::now();
    let p0 = tokio::spawn({
        let placer = Arc::clone(&placer_zero);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let ask0 = ctrl.next_request().await;
    ctrl.send_busy_after(&ask0, 1, 500_000);
    let err0 = p0.await.expect("join").expect_err("max_waiting=0 rejects");
    assert!(matches!(
        err0,
        RealtimePlacementError::CapacityExhausted { .. }
    ));
    assert!(started.elapsed() < Duration::from_millis(400));

    // max_waiting = 1 retains one permit across consecutive Busy retries and rejects a 2nd waiter.
    let placer_one = Arc::new(
        GatewayRealtimePlacer::new(
            Arc::clone(&app.worker_registry),
            Arc::clone(&app.policy_registry),
        )
        .with_max_waiting(1),
    );
    let p1 = tokio::spawn({
        let placer = Arc::clone(&placer_one);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let ask1 = ctrl.next_request().await;
    ctrl.send_busy_after(&ask1, 1, 200_000);
    tokio::time::sleep(Duration::from_millis(30)).await;

    let p2 = tokio::spawn({
        let placer = Arc::clone(&placer_one);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let ask2 = ctrl.next_request().await;
    ctrl.send_busy_after(&ask2, 1, 200_000);
    let err2 = p2.await.expect("join").expect_err("second waiter rejected");
    assert!(matches!(
        err2,
        RealtimePlacementError::CapacityExhausted { .. }
    ));

    // First waiter survives a second Busy without consuming a second permit, then stops on shed.
    let ask1_second = ctrl.next_request().await;
    ctrl.send_busy_after(&ask1_second, 1, 50_000);
    let ask1_third = ctrl.next_request().await;
    ctrl.send_shed(&ask1_third, 1);
    let err1 = p1.await.expect("join").expect_err("shed ends retry loop");
    assert!(
        !matches!(err1, RealtimePlacementError::CapacityExhausted { .. }),
        "first waiter must retain its own permit across retries, got {err1:?}"
    );
}

fn scripted_native_row(id: u64, url: &str, dp_size: u32, ranks: Vec<u32>) -> proto::WorkerRow {
    let mut row = proto::WorkerRow::default();
    row.id = id;
    url.clone_into(&mut row.registration_key);
    row.incarnation = 1;
    url.clone_into(&mut row.url);
    url.clone_into(&mut row.engine);
    row.wire = i32::from(WireModes::GRPC.bits());
    row.role = proto::Role::Single.into();
    "vllm".clone_into(&mut row.runtime);
    row.models = vec![MODEL.to_owned()];
    row.dp_size = dp_size;
    row.dp_rank = 0;
    row.status = proto::WorkerStatus::Ready.into();
    row.revision = 1;
    row.health = proto::HealthFlag::Healthy as u32;
    row.overload = Some(proto::OverloadThresholds::default());
    row.signals = Some(proto::Signals::default());
    row.http_version = proto::HttpVersion::Http2.into();
    let mut health_policy = proto::HealthPolicy::default();
    health_policy.disabled = true;
    row.health_policy = Some(health_policy);
    let mut reachable = proto::Reachability::default();
    reachable.scope = Some(proto::reachability::Scope::Any(true));
    row.reachable = Some(reachable);
    row.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(4, dp_size, ranks),
    );
    row
}

#[tokio::test]
async fn remote_unranked_multi_rank_leaves_dp_rank_unset_and_enforces_exact_pins() {
    let make_worker = |served: &Served,
                       key: &str,
                       engine: &str,
                       dp_rank: u16,
                       dp_size: u16,
                       max_sessions: u32,
                       ranks: Vec<u32>| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: engine.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            engine_kind: "vllm".to_owned(),
            models: vec![MODEL.to_owned()],
            dp_rank,
            dp_size,
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        facts.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            native_label(max_sessions, u32::from(dp_size), ranks),
        );
        upsert_and_connect(served, facts)
    };

    // Unranked `[0, 1]` worker: unpinned leaves dp_rank = None; pin 1 succeeds despite target 0.
    Box::pin(under_controller(ROUND_ROBIN, |served| async move {
        let row = make_worker(
            &served,
            "grpc://multi:50051",
            "grpc://multi:50051",
            0,
            2,
            4,
            vec![0, 1],
        );
        let app = gateway(served.address, 30_110, 1).await;
        let followed = app
            .worker_registry
            .get_by_url("grpc://multi:50051")
            .expect("followed unranked worker");
        assert_eq!(followed.dp_rank(), None, "worker row must be unranked");

        let mut unpinned = app
            .realtime_placer
            .place(&RealtimePlacementRequest {
                setup_timeout: Duration::ZERO,
                ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
            })
            .await
            .expect("unpinned placed");
        assert_eq!(unpinned.worker.url(), "grpc://multi:50051");
        assert_eq!(unpinned.dp_rank, None);
        assert_eq!(unpinned.lease.dp_rank(), None);
        unpinned.lease.mark_live(1).expect("live rank 1 locked");
        assert_eq!(unpinned.lease.dp_rank(), Some(1));
        drop(unpinned);
        until("lease cleared", || booked(&served, row) == 0).await;
    }))
    .await;
}

#[tokio::test]
async fn pending_lease_refuses_dispatch_after_controller_reconnect() {
    under_controller(ROUND_ROBIN, |served| async move {
        let row = tell_native(&served, "grpc://reconnect:50051", 4);
        let (front, end) = front_that_ends(served.address).await;
        let app = gateway(front, 30_111, 1).await;
        let req = RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription);

        let before = link(&app).session().expect("initial session");
        let mut pending = app.realtime_placer.place(&req).await.expect("placed");
        assert_eq!(booked(&served, row), 1);

        end.send_replace(true);
        until("link closed", || !link(&app).stands()).await;
        end.send_replace(false);
        until("link reconnected with new session", || {
            link(&app).stands() && link(&app).session().is_some_and(|s| s != before)
        })
        .await;

        let err = pending
            .lease
            .mark_dispatched()
            .expect_err("must reject stale pending dispatch on new controller session");
        assert!(
            matches!(
                err,
                RealtimePlacementError::ControllerUnavailable {
                    reason: "controller_session_changed",
                    ..
                }
            ),
            "{err:?}"
        );
        assert_eq!(pending.worker.load(), 0);
        assert_eq!(
            app.realtime_placer.worker_counts(pending.worker.as_ref()),
            RealtimeWorkerSlotCounts::default()
        );
        drop(pending);
        until("controller lease cleared", || booked(&served, row) == 0).await;
    })
    .await;
}

#[tokio::test]
async fn relinquished_controller_pick_sets_attempt_nonzero_on_reask() {
    let row = scripted_native_row(42, "grpc://reask:50051", 1, vec![0]);

    let mut ctrl =
        ScriptedController::start_with_workers(8, Some(ROUND_ROBIN_JSON), vec![row]).await;
    let app = gateway(ctrl.address, 30_112, 1).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let placing = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let first = ctrl.next_request().await;
    let first_facts = first.facts.as_ref().expect("first facts");
    assert_eq!(first_facts.attempt, 0);
    assert!(first_facts.tried.is_empty());
    // Unknown worker 99 yields GivenUp::NoTargetHeld with empty `tried`.
    ctrl.send_pick(&first, 1, 99, 0, 1);

    let second = ctrl.next_request().await;
    let second_facts = second.facts.as_ref().expect("second facts");
    assert!(second_facts.tried.is_empty());
    assert!(
        second_facts.attempt >= 1,
        "re-ask after relinquished pick must carry attempt >= 1, got {}",
        second_facts.attempt
    );
    ctrl.send_pick(&second, 1, 42, 0, 2);

    let placed = placing.await.expect("join").expect("placed on retry");
    assert_eq!(placed.worker.url(), "grpc://reask:50051");
}

#[tokio::test]
async fn remote_five_rank_pin_and_partial_exclusion_filter_before_ranking() {
    under_controller(LEAST_REQUESTS, |served| async move {
        let base = "grpc://dp5:50051";
        let ranks: Vec<u32> = (0..5).collect();
        let mut rows = Vec::new();
        for rank in 0..5_u16 {
            let mut facts = WorkerFacts {
                key: format!("{base}@{rank}"),
                engine: base.to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                engine_kind: "vllm".to_owned(),
                models: vec![MODEL.to_owned()],
                dp_rank: rank,
                dp_size: 5,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            };
            facts.labels.insert(
                REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
                native_label(4, 5, ranks.clone()),
            );
            rows.push(upsert_and_connect(&served, facts));
        }
        let app = gateway(served.address, 30_113, 5).await;

        // Place one session on rank 4 so ranks 0..=3 have strictly lower load than rank 4.
        let excluded: Vec<String> = (0..4).map(|r| format!("{base}@{r}")).collect();
        let req4 = RealtimePlacementRequest {
            exclude_workers: &excluded,
            setup_timeout: Duration::ZERO,
            ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
        };
        let mut held = app
            .realtime_placer
            .place(&req4)
            .await
            .expect("first rank 4");
        assert_eq!(held.worker.url(), format!("{base}@4"));
        assert_eq!(held.dp_rank, Some(4));
        held.lease.mark_live(4).expect("live rank 4");
        until("rank 4 load recorded", || booked(&served, rows[4]) == 1).await;

        // Excluding ranks 0..=3 still selects rank 4 despite 4 less-loaded siblings.
        let partial = app
            .realtime_placer
            .place(&req4)
            .await
            .expect("partial exclusion selects rank 4");
        assert_eq!(partial.worker.url(), format!("{base}@4"));
        assert_eq!(partial.dp_rank, Some(4));

        drop(partial);
        drop(held);
        until("all rank leases freed", || {
            rows.iter().all(|&r| booked(&served, r) == 0)
        })
        .await;
    })
    .await;
}

#[tokio::test]
async fn remote_ask_wait_respects_configured_cap() {
    let ctrl = ScriptedController::start(8, Some(ROUND_ROBIN_JSON)).await;
    let config = RouterConfig {
        port: 30_114,
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        grand_central_answer_wait_ms: 10,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("controller link stands", || link(&app).stands()).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;
    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://silent:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_label(4, 1, vec![0]),
            )
            .build(),
    );
    local.set_status(WorkerStatus::Ready);
    app.worker_registry.register_or_replace(local);

    let started = Instant::now();
    let req = RealtimePlacementRequest {
        setup_timeout: Duration::ZERO,
        ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
    };
    let placing = app.realtime_placer.place(&req);
    let err = tokio::time::timeout(Duration::from_millis(400), placing)
        .await
        .expect("must not wait past configured cap")
        .expect_err("silent controller times out");
    assert!(
        matches!(
            err,
            RealtimePlacementError::ControllerUnavailable {
                reason: "controller_answer_late",
                ..
            }
        ),
        "{err:?}"
    );
    assert!(started.elapsed() < Duration::from_millis(250));
}

#[tokio::test]
async fn remote_first_ask_late_resumes_kept_ask_without_duplicate_frame() {
    let holding_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "tenants":{"*":{"max_priority":100}},
        "profiles":{"default":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"batch":{
            "load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"retry_after_s":{"min":1,"max":1},
                "queues":[{"priority":0,"size":4,"timeout_ms":1000}]}}},
        "bindings":[{"match":{"model":"*"},"profile":"default","admission":"batch"}]}"#;
    let row = scripted_native_row(42, "grpc://kept:50051", 1, vec![0]);
    let mut ctrl = ScriptedController::start_with_workers(8, Some(holding_spec), vec![row]).await;
    let config = RouterConfig {
        port: 30_117,
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        grand_central_answer_wait_ms: 20,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("followed worker ready", || {
        app.worker_registry.get_all().len() == 1
    })
    .await;
    until("controller link stands", || link(&app).stands()).await;
    let pushed = serde_json::from_str::<PolicySpec>(holding_spec)
        .expect("holding spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("holding spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let placing = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placer
                .place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                })
                .await
        }
    });
    let first = ctrl.next_request().await;
    // Wait well past the 20 ms ask wait: the retained ask must not send a second frame.
    assert!(
        tokio::time::timeout(Duration::from_millis(120), ctrl.next_request())
            .await
            .is_err(),
        "late first ask in a holding band must resume its KeptAsk without resending"
    );
    ctrl.send_pick(&first, 1, 42, 0, 9);
    let placed = tokio::time::timeout(Duration::from_secs(2), placing)
        .await
        .expect("join timeout")
        .expect("join")
        .expect("resumed kept ask succeeds");
    assert_eq!(placed.worker.url(), "grpc://kept:50051");
}

#[tokio::test]
async fn remote_full_primary_uses_available_alternate_without_reask() {
    let mut row_a = scripted_native_row(42, "grpc://primary:50051", 1, vec![0]);
    row_a.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 1, vec![0]),
    );
    let mut row_b = scripted_native_row(43, "grpc://alternate:50052", 1, vec![0]);
    row_b.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 1, vec![0]),
    );
    let mut ctrl =
        ScriptedController::start_with_workers(8, Some(ROUND_ROBIN_JSON), vec![row_a, row_b]).await;
    let app = gateway(ctrl.address, 30_118, 2).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let primary = app
        .worker_registry
        .get_by_url("grpc://primary:50051")
        .expect("primary");
    let _held = app
        .realtime_placer
        .tracker
        .try_reserve_pending(primary.as_ref(), 1)
        .expect("occupy primary");

    let placing = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::ZERO,
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let ask = ctrl.next_request().await;
    ctrl.send_pick_targets(&ask, 1, &[(42, 0), (43, 0)], 11);
    let placed = placing
        .await
        .expect("join")
        .expect("must select alternate when primary is full");
    assert_eq!(placed.worker.url(), "grpc://alternate:50052");
}

#[tokio::test]
async fn remote_full_targets_excluded_on_reask_to_reach_spare() {
    let mut rows = Vec::new();
    for id in 50..55_u64 {
        let mut row = scripted_native_row(id, &format!("grpc://pool-{id}:50051"), 1, vec![0]);
        row.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            native_label(1, 1, vec![0]),
        );
        rows.push(row);
    }
    let mut ctrl = ScriptedController::start_with_workers(8, Some(ROUND_ROBIN_JSON), rows).await;
    let app = gateway(ctrl.address, 30_119, 5).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let mut held = Vec::new();
    for id in 50..54_u64 {
        let w = app
            .worker_registry
            .get_by_url(&format!("grpc://pool-{id}:50051"))
            .expect("worker");
        held.push(
            app.realtime_placer
                .tracker
                .try_reserve_pending(w.as_ref(), 1)
                .expect("occupy full listener"),
        );
    }

    let placing = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::ZERO,
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let first = ctrl.next_request().await;
    ctrl.send_pick_targets(&first, 1, &[(50, 0), (51, 0), (52, 0), (53, 0)], 21);

    let second = ctrl.next_request().await;
    assert!(second
        .facts
        .as_ref()
        .expect("second facts")
        .tried
        .is_empty());
    for id in 50..54_u64 {
        assert!(
            second.tried_engines.contains(&id),
            "re-ask must exclude full worker {id}, got {:?}",
            second.tried_engines
        );
    }
    ctrl.send_pick(&second, 1, 54, 0, 22);
    let placed = placing
        .await
        .expect("join")
        .expect("spare listener picked on re-ask");
    assert_eq!(placed.worker.url(), "grpc://pool-54:50051");
    drop(held);
}

#[tokio::test]
async fn remote_http_relay_ask_respects_setup_timeout() {
    let ctrl = ScriptedController::start(8, Some(ROUND_ROBIN_JSON)).await;
    let config = RouterConfig {
        port: 30_120,
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        grand_central_answer_wait_ms: 50,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("controller link stands", || link(&app).stands()).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;
    let relay: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://relay-silent:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .label("realtime", "true")
            .build(),
    );
    relay.set_status(WorkerStatus::Ready);
    app.worker_registry.register_or_replace(relay);

    let err = app
        .realtime_placer
        .place(&RealtimePlacementRequest {
            setup_timeout: Duration::from_millis(10),
            ..RealtimePlacementRequest::http_relay(MODEL)
        })
        .await
        .expect_err("silent controller must honor setup_timeout");
    assert!(
        matches!(err, RealtimePlacementError::SetupTimeout { .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn remote_policy_without_not_tried_skips_full_listener_on_retry() {
    const NO_NOT_TRIED: &str = r#"apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded]
    score: [least-requests]
    pick: best
bindings:
- match: {model: "*"}
  profile: default
"#;
    under_controller(NO_NOT_TRIED, |served| async move {
        let mut full_rows = Vec::new();
        for i in 0..4 {
            full_rows.push(tell_native(
                &served,
                &format!("grpc://nnt-full-{i}:50051"),
                1,
            ));
        }
        let spare_row = tell_native(&served, "grpc://nnt-spare:50051", 2);
        let app = gateway(served.address, 30_121, 5).await;

        // Occupy 1 slot on spare first so the controller scores all 4 full listeners ahead of it.
        let skip_full: Vec<String> = (0..4)
            .map(|i| format!("grpc://nnt-full-{i}:50051"))
            .collect();
        let spare_held = app
            .realtime_placer
            .place(&RealtimePlacementRequest {
                exclude_workers: &skip_full,
                setup_timeout: Duration::ZERO,
                ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
            })
            .await
            .expect("spare placed via exclusion without not-tried");
        assert_eq!(spare_held.worker.url(), "grpc://nnt-spare:50051");
        until("spare booked", || booked(&served, spare_row) == 1).await;

        let mut local_full = Vec::new();
        for url in &skip_full {
            let w = app.worker_registry.get_by_url(url).expect("full worker");
            local_full.push(
                app.realtime_placer
                    .tracker
                    .try_reserve_pending(w.as_ref(), 1)
                    .expect("fill listener"),
            );
        }

        let picked = app
            .realtime_placer
            .place(&RealtimePlacementRequest {
                setup_timeout: Duration::ZERO,
                ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
            })
            .await
            .expect("retry skips full listeners without not-tried");
        assert_eq!(picked.worker.url(), "grpc://nnt-spare:50051");
        drop((picked, spare_held, local_full));
        until("all cleared", || {
            booked(&served, spare_row) == 0 && full_rows.iter().all(|&r| booked(&served, r) == 0)
        })
        .await;
    })
    .await;
}

#[tokio::test]
async fn remote_model_alias_requires_canonical_capability_model_id() {
    let label_for = |caps_model: &str| {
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
            model_id: caps_model.to_owned(),
            model_revision: String::new(),
            operations: vec![RealtimeOperation::Transcription],
            supported_input_formats: vec![pcm16k],
            native_input_format: pcm16k,
            supported_turn_detection: vec![RealtimeTurnDetection::Manual],
            max_sessions: 2,
            data_parallel_size: 1,
            available_dp_ranks: vec![0],
            limits: RealtimeSessionLimits::default(),
            emits_provisional_partials: false,
            supports_language_hint: false,
            supports_prompt_hint: false,
            emits_pre_commit_partials: false,
            segment_duration_ms: None,
        }
        .encode_label()
        .expect("encode label")
    };
    let gateway_with_alias = |address: SocketAddr, port: u16| async move {
        let config = RouterConfig {
            port,
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            model_aliases: HashMap::from([("public".to_owned(), "canonical".to_owned())]),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("gateway starts"),
        );
        until("followed worker ready", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers.iter().all(|w| w.is_healthy())
        })
        .await;
        until("controller link stands", || link(&app).stands()).await;
        app
    };

    // Matching canonical capability works when requested through gateway-only `--model-alias`.
    under_controller(ROUND_ROBIN, |served| async move {
        let mut facts = WorkerFacts {
            key: "grpc://alias-ok:50051".to_owned(),
            engine: "grpc://alias-ok:50051".to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            engine_kind: "vllm".to_owned(),
            models: vec!["canonical".to_owned()],
            dp_size: 1,
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        facts.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            label_for("canonical"),
        );
        upsert_and_connect(&served, facts);
        let app = gateway_with_alias(served.address, 30_122).await;
        let placed = app
            .realtime_placer
            .place(&RealtimePlacementRequest {
                setup_timeout: Duration::ZERO,
                ..RealtimePlacementRequest::native_grpc("public", RealtimeOperation::Transcription)
            })
            .await
            .expect("alias routes to canonical capability");
        assert_eq!(placed.canonical_model, "canonical");
    })
    .await;

    // Capability naming the gateway-only alias `public` is rejected consistently on both sides.
    under_controller(ROUND_ROBIN, |served| async move {
        let mut facts = WorkerFacts {
            key: "grpc://alias-bad:50051".to_owned(),
            engine: "grpc://alias-bad:50051".to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            engine_kind: "vllm".to_owned(),
            models: vec!["canonical".to_owned()],
            dp_size: 1,
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        facts.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            label_for("public"),
        );
        upsert_and_connect(&served, facts);
        let app = gateway_with_alias(served.address, 30_123).await;
        for name in ["public", "canonical"] {
            let err = app
                .realtime_placer
                .place(&RealtimePlacementRequest {
                    setup_timeout: Duration::ZERO,
                    ..RealtimePlacementRequest::native_grpc(name, RealtimeOperation::Transcription)
                })
                .await
                .expect_err("non-canonical capability model rejected");
            assert!(
                matches!(err, RealtimePlacementError::NoEligibleWorker { .. }),
                "{name}: {err:?}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn remote_all_twenty_five_full_listeners_wait_instead_of_returning_503() {
    let mut rows = Vec::new();
    for id in 60..85_u64 {
        let mut row = scripted_native_row(id, &format!("grpc://sat-{id}:50051"), 1, vec![0]);
        row.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            native_label(1, 1, vec![0]),
        );
        rows.push(row);
    }
    let mut ctrl = ScriptedController::start_with_workers(8, Some(ROUND_ROBIN_JSON), rows).await;
    let app = gateway(ctrl.address, 30_124, 25).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let mut held = Vec::new();
    for id in 60..85_u64 {
        let w = app
            .worker_registry
            .get_by_url(&format!("grpc://sat-{id}:50051"))
            .expect("worker");
        held.push(
            app.realtime_placer
                .tracker
                .try_reserve_pending(w.as_ref(), 1)
                .expect("occupy listener"),
        );
    }

    let placing = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let first = ctrl.next_request().await;
    ctrl.send_pick_targets(&first, 1, &[(60, 0), (61, 0), (62, 0), (63, 0)], 31);

    assert!(
        tokio::time::timeout(Duration::from_millis(50), ctrl.next_request())
            .await
            .is_err(),
        "saturated 25-listener pool must park in WaitForSlot instead of exhausting retries"
    );
    assert!(!placing.is_finished(), "waiter must stay parked");

    drop(held.remove(0));
    let third = tokio::time::timeout(Duration::from_millis(500), ctrl.next_request())
        .await
        .expect("release must wake parked waiter");
    ctrl.send_pick(&third, 1, 60, 0, 33);
    let placed = placing
        .await
        .expect("join")
        .expect("placed after slot release");
    assert_eq!(placed.worker.url(), "grpc://sat-60:50051");
    drop(placed);
    drop(held);
    assert_eq!(app.realtime_placer.tracker.entries.len(), 0);
}

#[tokio::test]
async fn remote_twenty_five_full_plus_overloaded_spare_waits_instead_of_returning_503() {
    let mut rows = Vec::new();
    for id in 60..86_u64 {
        let mut row = scripted_native_row(id, &format!("grpc://satov-{id}:50051"), 1, vec![0]);
        row.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            native_label(1, 1, vec![0]),
        );
        rows.push(row);
    }
    // Stub sends no Credit frames; 32 covers both retry sequences plus the post-wake ask.
    let mut ctrl = ScriptedController::start_with_workers(32, Some(ROUND_ROBIN_JSON), rows).await;
    let app = gateway(ctrl.address, 30_125, 26).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let mut held = Vec::new();
    for id in 60..85_u64 {
        let w = app
            .worker_registry
            .get_by_url(&format!("grpc://satov-{id}:50051"))
            .expect("worker");
        held.push(
            app.realtime_placer
                .tracker
                .try_reserve_pending(w.as_ref(), 1)
                .expect("occupy listener"),
        );
    }
    app.worker_registry
        .get_by_url("grpc://satov-85:50051")
        .expect("spare")
        .set_overloaded(true);

    let placing = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    for round in 0..6_u64 {
        let req = ctrl.next_request().await;
        let base = 60 + round * 4;
        ctrl.send_pick_targets(
            &req,
            1,
            &[(base, 0), (base + 1, 0), (base + 2, 0), (base + 3, 0)],
            40 + round,
        );
    }
    let seventh = ctrl.next_request().await;
    ctrl.send_pick_targets(&seventh, 1, &[(84, 0)], 46);

    // Explicit overload veto with all 25 full listeners excluded triggers WaitForSlot.
    let eighth = ctrl.next_request().await;
    assert!(eighth
        .facts
        .as_ref()
        .expect("eighth facts")
        .tried
        .is_empty());
    assert_eq!(eighth.tried_engines.len(), 25);
    for id in 60..85_u64 {
        assert!(
            eighth.tried_engines.contains(&id),
            "missing {id} in {:?}",
            eighth.tried_engines
        );
    }
    ctrl.send_saturated(&eighth, 1);

    // Post-subscribe recheck preserves exclusions so only one saturated re-ask precedes parking.
    let ninth = ctrl.next_request().await;
    assert_eq!(ninth.tried_engines.len(), 25);
    ctrl.send_saturated(&ninth, 1);

    assert!(
        tokio::time::timeout(Duration::from_millis(50), ctrl.next_request())
            .await
            .is_err(),
        "must park in WaitForSlot instead of returning 503"
    );
    assert!(!placing.is_finished(), "waiter must stay parked");

    drop(held.remove(0));
    let woke = tokio::time::timeout(Duration::from_millis(500), ctrl.next_request())
        .await
        .expect("release must wake parked waiter");
    assert!(woke.facts.as_ref().expect("woke facts").tried.is_empty());
    assert!(woke.tried_engines.is_empty());
    ctrl.send_pick(&woke, 1, 60, 0, 99);
    let placed = placing.await.expect("join").expect("placed after release");
    assert_eq!(placed.worker.url(), "grpc://satov-60:50051");

    // Without an overload veto, retries advance past 24 full listeners and reach spare 85.
    let placing_spare = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    for round in 0..6_u64 {
        let req = ctrl.next_request().await;
        let base = 60 + round * 4;
        ctrl.send_pick_targets(
            &req,
            1,
            &[(base, 0), (base + 1, 0), (base + 2, 0), (base + 3, 0)],
            60 + round,
        );
    }
    let seventh_spare = ctrl.next_request().await;
    ctrl.send_pick_targets(&seventh_spare, 1, &[(84, 0)], 66);
    let reach_spare = ctrl.next_request().await;
    assert_eq!(reach_spare.tried_engines.len(), 25);
    ctrl.send_pick(&reach_spare, 1, 85, 0, 67);
    let spare = placing_spare
        .await
        .expect("join")
        .expect("healthy-only policy reaches overloaded spare 85");
    assert_eq!(spare.worker.url(), "grpc://satov-85:50051");
    drop(spare);
    drop(placed);
    drop(held);
}

#[tokio::test]
async fn remote_policy_declined_compact_multirank_and_retry_cap() {
    let mut r0 = scripted_native_row(10, "grpc://mr:50051@0", 2, vec![0, 1]);
    r0.engine = "grpc://mr:50051".to_owned();
    r0.dp_rank = 0;
    r0.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 2, vec![0, 1]),
    );
    let mut r1 = scripted_native_row(11, "grpc://mr:50051@1", 2, vec![0, 1]);
    r1.engine = "grpc://mr:50051".to_owned();
    r1.dp_rank = 1;
    r1.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 2, vec![0, 1]),
    );
    let mut spare = scripted_native_row(12, "grpc://ov-spare:50051", 1, vec![0]);
    spare.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 1, vec![0]),
    );
    let mut ctrl =
        ScriptedController::start_with_workers(32, Some(ROUND_ROBIN_JSON), vec![r0, r1, spare])
            .await;
    let app = gateway(ctrl.address, 30_126, 3).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("scripted spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let w_mr = app
        .worker_registry
        .get_by_url("grpc://mr:50051@0")
        .expect("mr rank 0");
    let held_mr = app
        .realtime_placer
        .tracker
        .try_reserve_pending(w_mr.as_ref(), 1)
        .expect("occupy mr");
    app.worker_registry
        .get_by_url("grpc://ov-spare:50051")
        .expect("spare")
        .set_overloaded(true);

    // Compact encoding sends one ID for the 2-rank listener, and PolicyDeclined returns 503.
    let declined = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let ask1 = ctrl.next_request().await;
    ctrl.send_pick_targets(&ask1, 1, &[(10, 0), (11, 1)], 1);
    let ask2 = ctrl.next_request().await;
    assert!(ask2.facts.as_ref().expect("facts").tried.is_empty());
    assert_eq!(ask2.tried_engines.len(), 1);
    ctrl.send_policy_declined(&ask2, 1, "custom-picker");
    let err = declined
        .await
        .expect("join")
        .expect_err("PolicyDeclined must fail instead of waiting");
    assert!(
        matches!(err, RealtimePlacementError::WorkersUnavailable { .. }),
        "expected WorkersUnavailable, got {err:?}"
    );

    // With Duration::ZERO, alternating representative ranks stays capped at initial + 4 retries.
    let capped = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placement::controller_answers_within(
                Duration::from_secs(1),
                placer.place(&RealtimePlacementRequest {
                    setup_timeout: Duration::ZERO,
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                }),
            )
            .await
        }
    });
    let mut asks = 0usize;
    while let Ok(req) = tokio::time::timeout(Duration::from_millis(200), ctrl.next_request()).await
    {
        let target = if asks & 1 == 0 { (10, 0) } else { (11, 1) };
        ctrl.send_pick_targets(&req, 1, &[target], 10 + asks as u64);
        asks += 1;
        assert!(asks <= 10, "retry loop exceeded bounded cap");
    }
    let cap_err = capped
        .await
        .expect("join")
        .expect_err("capped retries return ControllerUnavailable");
    assert!(
        matches!(
            cap_err,
            RealtimePlacementError::ControllerUnavailable {
                reason: "controller_returned_ineligible_targets",
                ..
            }
        ),
        "unexpected error after {asks} asks: {cap_err:?}"
    );
    drop(held_mr);
}

#[tokio::test]
async fn remote_retry_rpm_legacy_protocol_and_no_healthy_compact_exclusions() {
    // (1) Fresh remote pre-open retry with `exclude_workers` is not double-charged under RPM=1.
    let rpm_spec = r#"apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-tried]
    pick: round-robin
admissions:
  tight:
    rate_limits:
      - { by: admission, requests_per_minute: 1, mode: enforce }
bindings:
  - match: { model: "*" }
    profile: default
    admission: tight
"#;
    under_controller(rpm_spec, |served| async move {
        tell_native(&served, "grpc://rpm-a:50051", 4);
        tell_native(&served, "grpc://rpm-b:50051", 4);
        let app = gateway(served.address, 30_127, 2).await;
        until("rpm workers synced", || {
            app.worker_registry
                .get_by_url("grpc://rpm-a:50051")
                .is_some()
                && app
                    .worker_registry
                    .get_by_url("grpc://rpm-b:50051")
                    .is_some()
        })
        .await;
        let first = app
            .realtime_placer
            .place(&RealtimePlacementRequest::native_grpc(
                MODEL,
                RealtimeOperation::Transcription,
            ))
            .await
            .expect("first setup admitted under RPM=1");
        let rejected_url = first.worker.url().to_owned();
        drop(first);
        let excluded = [rejected_url.clone()];
        let retry = app
            .realtime_placer
            .place(&RealtimePlacementRequest {
                exclude_workers: &excluded,
                ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
            })
            .await
            .expect("pre-open retry excluding rejected worker must not double-charge RPM=1");
        assert_ne!(retry.worker.url(), rejected_url);
        let third = app
            .realtime_placer
            .place(&RealtimePlacementRequest::native_grpc(
                MODEL,
                RealtimeOperation::Transcription,
            ))
            .await;
        assert!(third.is_err(), "fresh third request must hit RPM=1 limit");
        drop(retry);
    })
    .await;

    // (2) Protocol 3 without `supports_tried_engines` keeps expanded rank IDs in `facts.tried`.
    let mut r0 = scripted_native_row(20, "grpc://old-mr:50051@0", 2, vec![0, 1]);
    r0.engine = "grpc://old-mr:50051".to_owned();
    r0.dp_rank = 0;
    r0.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 2, vec![0, 1]),
    );
    let mut r1 = scripted_native_row(21, "grpc://old-mr:50051@1", 2, vec![0, 1]);
    r1.engine = "grpc://old-mr:50051".to_owned();
    r1.dp_rank = 1;
    r1.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 2, vec![0, 1]),
    );
    let mut spare = scripted_native_row(22, "grpc://old-spare:50051", 1, vec![0]);
    spare.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        native_label(1, 1, vec![0]),
    );
    let mut ctrl = ScriptedController::start_with_workers_and_compact(
        32,
        false,
        Some(ROUND_ROBIN_JSON),
        vec![r0, r1, spare],
    )
    .await;
    let app = gateway(ctrl.address, 30_128, 3).await;
    let pushed = serde_json::from_str::<PolicySpec>(ROUND_ROBIN_JSON)
        .expect("policy spec")
        .digest()
        .expect("digest");
    let engine = app.policy_registry.engine().expect("engine runs");
    until("legacy spec applied", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;
    let w_mr = app
        .worker_registry
        .get_by_url("grpc://old-mr:50051@0")
        .expect("legacy mr rank 0");
    let held_mr = app
        .realtime_placer
        .tracker
        .try_reserve_pending(w_mr.as_ref(), 1)
        .expect("occupy legacy mr");
    let legacy_task = tokio::spawn({
        let placer = Arc::clone(&app.realtime_placer);
        async move {
            placer
                .place(&RealtimePlacementRequest {
                    setup_timeout: Duration::from_secs(5),
                    ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
                })
                .await
        }
    });
    let ask1 = ctrl.next_request().await;
    ctrl.send_pick_targets(&ask1, 1, &[(20, 0), (21, 1)], 1);
    let ask2 = ctrl.next_request().await;
    assert!(ask2.tried_engines.is_empty());
    let tried2 = &ask2.facts.as_ref().expect("facts").tried;
    assert_eq!(tried2.len(), 2);
    assert!(tried2.contains(&20) && tried2.contains(&21));
    ctrl.send_pick(&ask2, 1, 22, 0, 2);
    let legacy_placed = legacy_task
        .await
        .expect("join")
        .expect("legacy retry lands on spare");
    assert_eq!(legacy_placed.worker.url(), "grpc://old-spare:50051");
    drop(legacy_placed);
    drop(held_mr);

    // (3) Real controller enforces compact `tried_engines` and exact `tried` without `healthy`.
    let no_healthy_spec = r#"apiVersion: smg.policy/v1
profiles:
  default:
    filter: [not-tried]
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: default
"#;
    under_controller(no_healthy_spec, |served| async move {
        for idx in 0..5 {
            let base = format!("grpc://nh-{idx}:50051");
            for rank in 0..2_u16 {
                let mut facts = WorkerFacts {
                    key: format!("{base}@{rank}"),
                    engine: base.clone(),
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
                    native_label(1, 2, vec![0, 1]),
                );
                upsert_and_connect(&served, facts);
            }
        }
        let app = gateway(served.address, 30_129, 10).await;
        until("all 10 ranks synced", || {
            app.worker_registry
                .get_by_url("grpc://nh-4:50051@1")
                .is_some()
        })
        .await;
        let mut guards = Vec::new();
        for idx in 0..4 {
            let w = app
                .worker_registry
                .get_by_url(&format!("grpc://nh-{idx}:50051@0"))
                .expect("full listener rank 0");
            guards.push(
                app.realtime_placer
                    .tracker
                    .try_reserve_pending(w.as_ref(), 1)
                    .expect("occupy listener"),
            );
        }
        let excl = ["grpc://nh-4:50051@0".to_owned()];
        let picked = app
            .realtime_placer
            .place(&RealtimePlacementRequest {
                exclude_workers: &excl,
                setup_timeout: Duration::from_secs(5),
                ..RealtimePlacementRequest::native_grpc(MODEL, RealtimeOperation::Transcription)
            })
            .await
            .expect("must skip 4 full 2-rank engines and exact rank 0 without healthy filter");
        assert_eq!(picked.worker.url(), "grpc://nh-4:50051@1");
        drop(picked);
        drop(guards);
    })
    .await;
}
