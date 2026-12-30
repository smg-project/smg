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
async fn a_ranks_own_failure_outlasts_its_records_on_another_ranks_stream() {
    let loads = |rank| KvEventBatch {
        dp_rank: Some(rank),
        load: Some(EngineLoad {
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let events = |rank| KvEventBatch {
        dp_rank: Some(rank),
        ..stored_batch(&[(i64::from(rank), 16)])
    };
    for (what, batches) in [
        ("load records", [Ok(loads(1)), Ok(loads(2))]),
        ("event batches", [Ok(events(1)), Ok(events(2))]),
    ] {
        let engine = Arc::new(ScriptedEngine::new(Script::Stream(batches.into())));
        let [carrier, failed, quiet] = [0, 1, 2].map(|rank| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new("grpc://dp-own-failure:9000")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .dp_config(rank, 3)
                    .engine_connector(Arc::clone(&engine) as Arc<dyn EngineConnector>)
                    .build(),
            )
        });
        liveness::on_contact_failed(&failed, "its own connection");
        failed.set_stall(Some(StallReason::Unreachable));
        quiet.set_stall(Some(StallReason::Unreachable));

        let sink = Arc::new(Said::default());
        let avail = parking_lot::Mutex::new(());
        let mut sub = said_subscription(&carrier, &sink, &avail);
        let roster = EngineRoster::from_workers([&carrier, &failed, &quiet]);
        sub.roster = Arc::new(ArcSwap::from_pointee(roster));
        let (_keep, mut shutdown_rx) = oneshot::channel();
        let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;

        let runtime = failed.runtime_state().expect("runtime");
        assert!(runtime.transport_failure_pending(), "{what}");
        assert_eq!(
            failed.stall_reason(),
            Some(StallReason::Unreachable),
            "{what} on the carrier's stream say nothing of the rank's own connection"
        );
        assert_eq!(
            quiet.stall_reason(),
            None,
            "{what} end a veto that no failure of the rank's own holds"
        );
    }
}

fn two_ranks(script: Script) -> [Arc<dyn Worker>; 2] {
    let engine = Arc::new(ScriptedEngine::new(script));
    [0, 1].map(|rank| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://dp-refused-stream:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .dp_config(rank, 2)
                .engine_connector(Arc::clone(&engine) as Arc<dyn EngineConnector>)
                .build(),
        )
    })
}

fn failing(worker: &Arc<dyn Worker>) -> (bool, Option<StallReason>) {
    let runtime = worker.runtime_state().expect("runtime");
    (runtime.transport_failure_pending(), worker.stall_reason())
}

fn sweep(worker: &Arc<dyn Worker>) {
    liveness::sweep_with(worker, STALL, Duration::ZERO, Duration::ZERO);
}

const STALL: Duration = Duration::from_secs(2);
const OUT: Option<StallReason> = Some(StallReason::Unreachable);

#[tokio::test(start_paused = true)]
async fn a_refused_stream_ends_with_the_next_record_and_a_ranks_own_failure_does_not() {
    let load = |rank| {
        Ok(KvEventBatch {
            dp_rank: Some(rank),
            load: Some(EngineLoad {
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    let short = Duration::from_millis(100);
    for (silence, own, swept, after) in [
        (short, false, None, (false, None)),
        (STALL, false, OUT, (false, None)),
        (short, true, OUT, (true, OUT)),
        (STALL, true, OUT, (true, OUT)),
    ] {
        let refusal = Err(Status::unavailable("servicer is warming up"));
        let ranks = two_ranks(Script::Sequence(vec![
            Script::Stream(vec![load(0), load(1), refusal]),
            Script::Stream(vec![load(0), load(1)]),
        ]));
        tokio::time::advance(Duration::from_secs(5)).await;
        let sink = Arc::new(Said::default());
        let avail = parking_lot::Mutex::new(());
        let mut sub = said_subscription(&ranks[0], &sink, &avail);
        sub.roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&ranks)));
        let (_keep, mut shutdown_rx) = oneshot::channel();

        let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
        assert_eq!(failing(&ranks[1]), (true, None), "heard just before");
        if own {
            liveness::on_contact_failed(&ranks[1], "its own connection");
        }
        tokio::time::advance(silence).await;
        ranks.iter().for_each(sweep);
        assert_eq!(ranks[1].stall_reason(), swept, "{silence:?}, own={own}");

        let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
        ranks.iter().for_each(sweep);
        assert_eq!(failing(&ranks[0]), (false, None), "the carrier");
        assert_eq!(failing(&ranks[1]), after, "{silence:?}, own={own}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_refused_rank_is_back_by_its_own_contact_or_thirty_seconds_after_the_last_refusal() {
    let [_, rank] = two_ranks(Script::Open);
    let refused = || async {
        liveness::on_sibling_refused(&rank);
        tokio::time::advance(STALL).await;
        sweep(&rank);
        failing(&rank)
    };
    assert_eq!(refused().await, (true, OUT));
    liveness::on_contact(&rank);
    assert_eq!(failing(&rank), (false, None), "its own contact");

    assert_eq!(refused().await, (true, OUT));
    tokio::time::advance(Duration::from_secs(29)).await;
    assert_eq!(refused().await, (true, OUT), "refused again after 31 s");
    tokio::time::advance(Duration::from_secs(28)).await;
    for sweeps in 1..=2 {
        sweep(&rank);
        assert_eq!(failing(&rank), (false, None), "the trial, {sweeps}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_subscription_without_an_answer_fails_its_carrier_alone() {
    let ranks = two_ranks(Script::Hang);
    let sink = Arc::new(Said::default());
    let avail = parking_lot::Mutex::new(());
    let mut sub = said_subscription(&ranks[0], &sink, &avail);
    sub.roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&ranks)));
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert_eq!(failing(&ranks[0]), (true, OUT));
    assert_eq!(failing(&ranks[1]), (false, None));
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn purged_roster_and_signalled_shutdown_suppress_contact_and_run_sink_cleanup() {
    // 1. Purged roster with a buffered batch must suppress carrier fallback on_contact.
    let purged_worker = open_unreachable_worker(Script::Stream(vec![Ok(stored_batch(&[(1, 16)]))]));
    let sink = Arc::new(Said::default());
    let avail = parking_lot::Mutex::new(());
    let sub = said_subscription(&purged_worker, &sink, &avail);
    let purged = sub.roster.load().purge_retained(None);
    sub.roster.store(Arc::new(purged));
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let _ = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    assert_eq!(
        purged_worker.stall_reason(),
        Some(StallReason::Unreachable),
        "purged roster must suppress carrier on_contact and preserve Unreachable"
    );
    assert_eq!(
        purged_worker.circuit_breaker_state(),
        CircuitState::Open,
        "purged roster must suppress carrier on_contact and keep circuit breaker open"
    );

    // 2. When both shutdown and a buffered batch are ready, drain_stream must prioritize shutdown.
    for iter in 0..32 {
        let worker = open_unreachable_worker(Script::Stream(vec![Ok(stored_batch(&[(1, 16)]))]));
        let sink = Arc::new(Said::default());
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
        let client = worker
            .engine_connection()
            .await
            .expect("connect")
            .expect("client");
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
        let Subscribed::Stream(stream) = subscribe_with_deadline(
            client.as_ref(),
            (0, 0),
            SubscriptionKind::Events,
            None,
            None,
            &mut shutdown_rx,
            Duration::from_secs(5),
        )
        .await
        else {
            panic!("expected stream on iteration {iter}");
        };
        let _ = shutdown_tx.send(());
        let mut snapshot = None;
        let drained = Rounds::drain_stream(
            &sub,
            stream,
            Instant::now(),
            &mut snapshot,
            &mut shutdown_rx,
        )
        .await;
        assert!(
            matches!(drained, Drained::Shutdown),
            "iteration {iter}: signalled shutdown must take priority over buffered batch"
        );
        assert!(
            !sink.calls().iter().any(|c| c.starts_with("admit ")),
            "iteration {iter}: signalled shutdown must not admit buffered batch"
        );
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "iteration {iter}: signalled shutdown must preserve Unreachable"
        );
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Open,
            "iteration {iter}: signalled shutdown must keep circuit breaker open"
        );
    }

    // 3. Subscription loop with purged roster + ready batch + signalled shutdown still runs
    //    sink.removed_count while preserving Unreachable and the open breaker.
    let worker = open_unreachable_worker(Script::Stream(vec![Ok(stored_batch(&[(1, 16)]))]));
    let sink = Arc::new(Said::default());
    let roster = EngineRoster::single_cell(&worker);
    roster.store(Arc::new(roster.load().purge_retained(None)));
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let _ = shutdown_tx.send(());
    let mut backoff = Backoff::new();
    let avail = parking_lot::Mutex::new(());
    let _ = Rounds::subscription_loop(
        Arc::clone(&worker),
        worker.url().to_string(),
        roster,
        Some((Arc::clone(&sink), 7)),
        "m".to_string(),
        &mut shutdown_rx,
        None,
        &mut backoff,
        |_| {},
        &avail,
    )
    .await;
    assert!(
        sink.calls().iter().any(|c| c == "removed 7"),
        "signalled Events task must still run sink.removed_count cleanup"
    );
    assert!(
        !sink.calls().iter().any(|c| c.starts_with("admit ")),
        "signalled Events task must not admit buffered batch before removed_count"
    );
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
}
