use super::*;
use crate::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};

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
