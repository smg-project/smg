use super::*;
use crate::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    worker::WorkerStatus,
};

fn open_unreachable_worker(script: Script) -> Arc<dyn Worker> {
    let engine = Arc::new(ScriptedEngine::new(script));
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .engine_connector(engine)
            .build(),
    );
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        worker.record_circuit_breaker_outcome(false);
    }
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    worker.set_stall(Some(StallReason::Unreachable));
    worker
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_connect_without_a_batch_leaves_unreachable_and_breaker_open() {
    let failed_first = open_unreachable_worker(first_message_fails());
    let sink = Arc::new(Said::default());
    let avail = parking_lot::Mutex::new(());
    let sub = said_subscription(&failed_first, &sink, &avail);
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let round = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert!(matches!(round, Round::Backoff));
    assert_eq!(
        failed_first.stall_reason(),
        Some(StallReason::Unreachable),
        "a stream that fails on its first message is not contact"
    );
    assert_eq!(
        failed_first.circuit_breaker_state(),
        CircuitState::Open,
        "a stream that fails on its first message must not close the breaker"
    );

    let empty_loads = open_unreachable_worker(Script::Stream(Vec::new()));
    let sub = WorkerSubscription::<Said> {
        stream_id: 0,
        worker: &empty_loads,
        worker_url: empty_loads.url(),
        roster: EngineRoster::single_cell(&empty_loads),
        role: Role::Loads,
        model_id: "m",
        load_sink: None,
        registry: None,
        wake: None,
        avail: &parking_lot::Mutex::new(()),
    };
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let round = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert!(matches!(round, Round::Backoff));
    assert_eq!(
        empty_loads.stall_reason(),
        Some(StallReason::Unreachable),
        "a loads-only stream that delivers no record is not contact"
    );
    assert_eq!(
        empty_loads.circuit_breaker_state(),
        CircuitState::Open,
        "a loads-only stream that delivers no record must not close the breaker"
    );

    let live_events = open_unreachable_worker(Script::Stream(vec![Ok(stored_batch(&[(1, 16)]))]));
    let sink = Arc::new(Said::default());
    let avail = parking_lot::Mutex::new(());
    let sub = said_subscription(&live_events, &sink, &avail);
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert_eq!(live_events.stall_reason(), None);
    assert_eq!(live_events.circuit_breaker_state(), CircuitState::Closed);

    let record = KvEventBatch {
        dp_rank: Some(0),
        load: Some(EngineLoad {
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let live_loads = open_unreachable_worker(Script::Stream(vec![Ok(record)]));
    let sub = WorkerSubscription::<Said> {
        stream_id: 0,
        worker: &live_loads,
        worker_url: live_loads.url(),
        roster: EngineRoster::single_cell(&live_loads),
        role: Role::Loads,
        model_id: "m",
        load_sink: None,
        registry: None,
        wake: None,
        avail: &parking_lot::Mutex::new(()),
    };
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert_eq!(live_loads.stall_reason(), None);
    assert_eq!(live_loads.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unadopted_predecessor_batch_before_registry_swap_keeps_successor_failure_and_unreachable()
{
    let build =
        |url: &str, api_key: &str, cb: CircuitBreakerConfig, script: Script| -> Arc<dyn Worker> {
            let engine = Arc::new(ScriptedEngine::new(script));
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .api_key(api_key)
                    .health_config(no_health_check())
                    .circuit_breaker_config(cb)
                    .engine_connector(engine)
                    .build(),
            )
        };
    let trip_unreachable = |worker: &Arc<dyn Worker>, failures: u32| {
        for _ in 0..failures {
            worker.record_circuit_breaker_outcome(false);
        }
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
        let rt = worker.runtime_state().expect("runtime");
        rt.note_transport_failure();
        worker.set_stall(Some(StallReason::Unreachable));
        rt
    };

    let registry = Arc::new(WorkerRegistry::new());
    let reg_cell: OnceLock<Weak<dyn WorkerLookup>> = OnceLock::new();
    let _ = reg_cell.set(Arc::downgrade(&registry) as Weak<dyn WorkerLookup>);
    let cb = CircuitBreakerConfig::default();

    // Events batch from an unadopted predecessor between attach_liveness_guard(true) and workers.insert.
    let old_events = build(
        "grpc://unadopted-events:9000",
        "key-a",
        cb.clone(),
        Script::Stream(vec![Ok(stored_batch(&[(1, 16)]))]),
    );
    registry
        .register(Arc::clone(&old_events))
        .expect("register old events");
    let new_events = build(
        "grpc://unadopted-events:9000",
        "key-b",
        cb.clone(),
        Script::Stream(vec![Ok(stored_batch(&[(2, 16)]))]),
    );
    assert!(new_events.inherit_shared_state_from(old_events.as_ref()));
    let rt_events = trip_unreachable(&new_events, cb.failure_threshold);
    let sink = Arc::new(Said::default());
    let avail = parking_lot::Mutex::new(());
    let mut sub = said_subscription(&old_events, &sink, &avail);
    sub.registry = Some(&reg_cell);
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert!(
        rt_events.transport_failure_pending(),
        "unadopted predecessor Events batch before registry swap must not clear successor failure bits"
    );
    assert_eq!(
        new_events.stall_reason(),
        Some(StallReason::Unreachable),
        "unadopted predecessor Events batch before registry swap must not clear successor Unreachable"
    );
    assert_eq!(
        new_events.circuit_breaker_state(),
        CircuitState::Open,
        "unadopted predecessor Events batch must not close successor circuit breaker"
    );

    // Positive control: after swap, live successor batch clears failure bits, Unreachable, and breaker.
    registry.register_or_replace(Arc::clone(&new_events));
    assert!(rt_events.transport_failure_pending());
    assert_eq!(new_events.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(new_events.circuit_breaker_state(), CircuitState::Open);
    let mut live_sub = said_subscription(&new_events, &sink, &avail);
    live_sub.registry = Some(&reg_cell);
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&live_sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert!(!rt_events.transport_failure_pending());
    assert_eq!(new_events.stall_reason(), None);
    assert_eq!(new_events.circuit_breaker_state(), CircuitState::Closed);

    // Loads record from an unadopted predecessor before registry swap must also be rejected.
    let load_record = KvEventBatch {
        dp_rank: Some(0),
        load: Some(EngineLoad {
            load_only: true,
            running_requests: 3,
            ..Default::default()
        }),
        ..Default::default()
    };
    let old_loads = build(
        "grpc://unadopted-loads:9000",
        "key-a",
        cb.clone(),
        Script::Stream(vec![Ok(load_record)]),
    );
    registry
        .register(Arc::clone(&old_loads))
        .expect("register old loads");
    let new_loads = build(
        "grpc://unadopted-loads:9000",
        "key-b",
        cb.clone(),
        Script::Open,
    );
    assert!(new_loads.inherit_shared_state_from(old_loads.as_ref()));
    let rt_loads = trip_unreachable(&new_loads, cb.failure_threshold);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let load_sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
    let loads_sub = WorkerSubscription::<Said> {
        stream_id: 1,
        worker: &old_loads,
        worker_url: old_loads.url(),
        roster: EngineRoster::single_cell(&old_loads),
        role: Role::Loads,
        model_id: "m",
        load_sink: Some(&load_sink),
        registry: Some(&reg_cell),
        wake: None,
        avail: &parking_lot::Mutex::new(()),
    };
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&loads_sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert!(
        rt_loads.transport_failure_pending(),
        "unadopted predecessor Loads record before registry swap must not clear successor failure bits"
    );
    assert_eq!(
        new_loads.stall_reason(),
        Some(StallReason::Unreachable),
        "unadopted predecessor Loads record before registry swap must not clear successor Unreachable"
    );
    assert_eq!(
        new_loads.circuit_breaker_state(),
        CircuitState::Open,
        "unadopted predecessor Loads record must not close successor circuit breaker"
    );
    assert!(
        !rt_loads.pushes_load_records(),
        "rejected unadopted predecessor Loads record must not forward to load monitor"
    );

    // Adopted predecessor with a different breaker config must reset the guard's successor breaker.
    let cb_old = CircuitBreakerConfig {
        failure_threshold: 2,
        ..CircuitBreakerConfig::default()
    };
    let cb_new = CircuitBreakerConfig {
        failure_threshold: 3,
        ..CircuitBreakerConfig::default()
    };
    let old_adopted = build(
        "grpc://adopted-breaker:9000",
        "key-same",
        cb_old,
        Script::Stream(vec![Ok(stored_batch(&[(3, 16)]))]),
    );
    registry
        .register(Arc::clone(&old_adopted))
        .expect("register old adopted");
    let new_adopted = build(
        "grpc://adopted-breaker:9000",
        "key-same",
        cb_new.clone(),
        Script::Open,
    );
    assert!(new_adopted.inherit_shared_state_from(old_adopted.as_ref()));
    let rt_adopted = trip_unreachable(&new_adopted, cb_new.failure_threshold);
    let mut adopted_sub = said_subscription(&old_adopted, &sink, &avail);
    adopted_sub.registry = Some(&reg_cell);
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&adopted_sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert!(!rt_adopted.transport_failure_pending());
    assert_eq!(new_adopted.stall_reason(), None);
    assert_eq!(
        new_adopted.circuit_breaker_state(),
        CircuitState::Closed,
        "adopted live transport recovery must reset the guard's successor circuit breaker"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zmq_to_grpc_replace_before_registry_swap_drops_zmq_contact_and_unreachable_clear() {
    let cb = CircuitBreakerConfig::default();
    let registry = Arc::new(WorkerRegistry::new());
    let reg_cell: OnceLock<Weak<dyn WorkerLookup>> = OnceLock::new();
    let _ = reg_cell.set(Arc::downgrade(&registry) as Weak<dyn WorkerLookup>);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let load_sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;

    let zmq_old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://zmq-to-grpc-replace:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .circuit_breaker_config(cb.clone())
            .build(),
    );
    registry
        .register(Arc::clone(&zmq_old))
        .expect("register zmq old");

    let grpc_next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://zmq-to-grpc-replace:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .circuit_breaker_config(cb.clone())
            .build(),
    );
    assert!(grpc_next.inherit_shared_state_from(zmq_old.as_ref()));

    let rt = grpc_next.runtime_state().expect("shared runtime");
    rt.set_last_contact_for_test(1);
    rt.note_transport_failure();
    for _ in 0..cb.failure_threshold {
        grpc_next.record_circuit_breaker_outcome(false);
    }
    grpc_next.set_stall(Some(StallReason::Unreachable));

    let load_record = KvEventBatch {
        dp_rank: Some(0),
        load: Some(EngineLoad {
            load_only: true,
            running_requests: 2,
            ..Default::default()
        }),
        ..Default::default()
    };
    let sub = WorkerSubscription::<Said> {
        stream_id: 1,
        worker: &zmq_old,
        worker_url: zmq_old.url(),
        roster: EngineRoster::single_cell(&zmq_old),
        role: Role::Loads,
        model_id: "m",
        load_sink: Some(&load_sink),
        registry: Some(&reg_cell),
        wake: None,
        avail: &parking_lot::Mutex::new(()),
    };
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let mut snapshot = None;
    let _ = Rounds::drain_stream(
        &sub,
        futures::stream::iter([Ok(load_record)]),
        Instant::now(),
        &mut snapshot,
        &mut shutdown_rx,
    )
    .await;

    assert!(
        rt.contact_age() >= Duration::from_secs(60),
        "ZMQ record between prepare and workers.insert must not refresh gRPC successor contact time"
    );
    assert!(rt.transport_failure_pending());
    assert_eq!(grpc_next.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(grpc_next.circuit_breaker_state(), CircuitState::Open);
    assert!(!rt.pushes_load_records());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zmq_group_upsert_sharing_engine_cache_keeps_rank_zero_pushed_loads_live() {
    use tokio::sync::OnceCell;

    use crate::{connection::engine::EngineConnectionCache, test_support::ScriptedAnswers};

    for rank1_connected in [false, true] {
        let base = format!("ipc:///tmp/zmq-group-upsert-{rank1_connected}");
        let registry = Arc::new(WorkerRegistry::new());
        let reg_cell: OnceLock<Weak<dyn WorkerLookup>> = OnceLock::new();
        let _ = reg_cell.set(Arc::downgrade(&registry) as Weak<dyn WorkerLookup>);
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let load_sink: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;

        let build_rank =
            |rank: usize, shared: Option<Arc<EngineConnectionCache>>| -> Arc<dyn Worker> {
                let mut b = BasicWorkerBuilder::new(&base)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Zmq)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .dp_config(rank, 2);
                if let Some(cache) = shared {
                    b = b.shared_engine_connection(cache);
                }
                Arc::new(b.build())
            };

        let old0 = build_rank(0, None);
        let old1_cache = rank1_connected.then(|| {
            let conn: Arc<dyn EngineConnection> =
                Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                    healthy: true,
                    message: String::new(),
                })));
            Arc::new(EngineConnectionCache::new(OnceCell::from(conn)))
        });
        let old1 = build_rank(1, old1_cache);
        registry.register(Arc::clone(&old0)).expect("register old0");
        registry.register(Arc::clone(&old1)).expect("register old1");

        let shared = Arc::new(EngineConnectionCache::new(OnceCell::new()));
        let new0 = build_rank(0, Some(Arc::clone(&shared)));
        let new1 = build_rank(1, Some(Arc::clone(&shared)));
        registry.register_or_replace(Arc::clone(&new0));
        registry.register_or_replace(Arc::clone(&new1));

        for (rank, worker) in [(0_i32, &new0), (1_i32, &new1)] {
            let rank_u32 = u32::try_from(rank).expect("non-negative rank");
            worker.set_stall(Some(StallReason::Unreachable));
            let record = KvEventBatch {
                dp_rank: Some(rank),
                load: Some(EngineLoad {
                    load_only: true,
                    running_requests: 4 + rank_u32,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let sub = WorkerSubscription::<Said> {
                stream_id: u64::from(rank_u32) + 1,
                worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(worker),
                role: Role::Loads,
                model_id: "m",
                load_sink: Some(&load_sink),
                registry: Some(&reg_cell),
                wake: None,
                avail: &parking_lot::Mutex::new(()),
            };
            let (_keep, mut shutdown_rx) = oneshot::channel();
            let mut snapshot = None;
            let _ = Rounds::drain_stream(
                &sub,
                futures::stream::iter([Ok(record)]),
                Instant::now(),
                &mut snapshot,
                &mut shutdown_rx,
            )
            .await;

            let rt = worker.runtime_state().expect("rank runtime");
            assert!(
                rt.pushes_load_records(),
                "rank1_connected={rank1_connected}: rank {rank} must keep receiving pushed loads after shared-cache group upsert"
            );
            assert_eq!(
                worker.stall_reason(),
                None,
                "rank1_connected={rank1_connected}: rank {rank} contact must lift Unreachable after shared-cache group upsert"
            );
        }
    }
}

#[test]
fn accepted_contact_paused_before_liveness_lock_lifts_unreachable_when_adopted_before_swap() {
    use std::sync::mpsc as std_mpsc;

    use crate::health::liveness::tests::{set_liveness_hook, LivenessHook};

    let build = |url: &str, api_key: &str, cb: CircuitBreakerConfig| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .api_key(api_key)
                .health_config(no_health_check())
                .circuit_breaker_config(cb)
                .build(),
        )
    };
    let cb_old = CircuitBreakerConfig {
        failure_threshold: 2,
        timeout_duration: Duration::from_secs(3600),
        ..Default::default()
    };
    let cb_new = CircuitBreakerConfig {
        failure_threshold: 3,
        timeout_duration: Duration::from_secs(3600),
        ..Default::default()
    };

    for case in [
        "adopted_before_swap",
        "unadopted_before_swap",
        "adopted_after_swap",
    ] {
        let url = format!("grpc://pause-contact-lock-{case}:9000");
        let registry = Arc::new(WorkerRegistry::new());
        let reg_cell = Arc::new(OnceLock::<Weak<dyn WorkerLookup>>::new());
        let _ = reg_cell.set(Arc::downgrade(&registry) as Weak<dyn WorkerLookup>);
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let load_sink: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;

        let worker_a = build(&url, "key-a", cb_old.clone());
        worker_a.set_status(WorkerStatus::Ready);
        registry
            .register(Arc::clone(&worker_a))
            .expect("register A");
        for _ in 0..cb_old.failure_threshold {
            worker_a.record_circuit_breaker_outcome(false);
        }
        worker_a.set_stall(Some(StallReason::Unreachable));

        let key_b = if case == "unadopted_before_swap" {
            "key-b"
        } else {
            "key-a"
        };
        let worker_b = build(&url, key_b, cb_new.clone());

        let (entered_tx, entered_rx) = std_mpsc::channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        let worker_a_bg = Arc::clone(&worker_a);
        let reg_cell_bg = Arc::clone(&reg_cell);
        let drain_thread = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build current_thread runtime");
            set_liveness_hook(Some(Box::new(move |point| {
                if point == LivenessHook::ContactBeforeLivenessLock {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv();
                }
            })));
            let load_record = KvEventBatch {
                dp_rank: Some(0),
                load: Some(EngineLoad {
                    load_only: true,
                    running_requests: 5,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription::<Said> {
                stream_id: 1,
                worker: &worker_a_bg,
                worker_url: worker_a_bg.url(),
                roster: EngineRoster::single_cell(&worker_a_bg),
                role: Role::Loads,
                model_id: "m",
                load_sink: Some(&load_sink),
                registry: Some(reg_cell_bg.as_ref()),
                wake: None,
                avail: &avail,
            };
            let (_keep, mut shutdown_rx) = oneshot::channel();
            let mut snapshot = None;
            rt.block_on(Rounds::drain_stream(
                &sub,
                futures::stream::iter([Ok(load_record)]),
                Instant::now(),
                &mut snapshot,
                &mut shutdown_rx,
            ));
            set_liveness_hook(None);
        });

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("contact paused before liveness_lock");

        if case == "adopted_after_swap" {
            registry.register_or_replace(Arc::clone(&worker_b));
        } else {
            assert!(worker_b.inherit_shared_state_from(worker_a.as_ref()));
        }
        for _ in 0..cb_new.failure_threshold {
            worker_b.record_circuit_breaker_outcome(false);
        }
        assert_eq!(worker_b.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(worker_b.stall_reason(), Some(StallReason::Unreachable));

        let _ = release_tx.send(());
        drain_thread.join().expect("drain thread");

        let rt = worker_b.runtime_state().expect("shared runtime");
        if case == "adopted_before_swap" {
            assert!(
                rt.pushes_load_records(),
                "{case}: adopted contact before registry swap should forward load"
            );
            assert_eq!(
                worker_b.stall_reason(),
                None,
                "{case}: accepted contact paused before liveness_lock must lift Unreachable on adopted replacement"
            );
            assert_eq!(
                worker_b.circuit_breaker_state(),
                CircuitState::Closed,
                "{case}: accepted contact must reset the adopted replacement's breaker"
            );
        } else {
            assert!(
                !rt.pushes_load_records(),
                "{case}: rejected contact must not forward load"
            );
            assert_eq!(
                worker_b.stall_reason(),
                Some(StallReason::Unreachable),
                "{case}: rejected contact must leave replacement Unreachable"
            );
            assert_eq!(
                worker_b.circuit_breaker_state(),
                CircuitState::Open,
                "{case}: rejected contact must leave replacement breaker open"
            );
        }
    }
}
