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
        worker: &empty_loads,
        worker_url: empty_loads.url(),
        roster: EngineRoster::single_cell(&empty_loads),
        role: Role::Loads,
        model_id: "m",
        load_sink: None,
        wake: None,
        avail: &parking_lot::Mutex::new(()),
        incarnation: AtomicU64::new(0),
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
        worker: &live_loads,
        worker_url: live_loads.url(),
        roster: EngineRoster::single_cell(&live_loads),
        role: Role::Loads,
        model_id: "m",
        load_sink: None,
        wake: None,
        avail: &parking_lot::Mutex::new(()),
        incarnation: AtomicU64::new(0),
    };
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert_eq!(live_loads.stall_reason(), None);
    assert_eq!(live_loads.circuit_breaker_state(), CircuitState::Closed);
}
