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

const FROZEN_MS: u32 = 120_000;
const UNREACHABLE: Option<StallReason> = Some(StallReason::Unreachable);
const WEDGED: Option<StallReason> = Some(StallReason::Wedged);

type Step = parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>;

/// Hands records to a monitor, with a step that a case puts ahead of one or behind it.
struct Midway {
    monitor: Arc<WorkerMonitor>,
    ahead: Step,
    behind: Step,
}

impl Midway {
    fn step(at: &Step) {
        if let Some(step) = at.lock().take() {
            step();
        }
    }
}

impl PushedLoadSink for Midway {
    fn push_load(self: Arc<Self>, w: &Arc<dyn Worker>, rank: i32, load: &EngineLoad, at: Instant) {
        Self::step(&self.ahead);
        self.monitor.apply_pushed_load(w, rank, load, at);
        Self::step(&self.behind);
    }

    fn stream_connected(&self, _: &Arc<dyn Worker>) {}
}

/// A registered worker, and a replacement of it with another breaker setting or the same.
fn replaced(threshold: u32) -> (Arc<Midway>, Arc<WorkerRegistry>, [Arc<dyn Worker>; 2]) {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    );
    let sink = Arc::new(Midway {
        monitor: Arc::new(monitor),
        ahead: Step::default(),
        behind: Step::default(),
    });
    let pair = [5, threshold].map(|failure_threshold| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(URL)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    ..Default::default()
                })
                .build(),
        )
    });
    registry.register(Arc::clone(&pair[0])).expect("register");
    (sink, registry, pair)
}

fn record_of(sink: &Arc<Midway>, worker: &Arc<dyn Worker>, silence_ms: u32) {
    let load_sink: Weak<dyn PushedLoadSink> = Arc::downgrade(sink) as Weak<dyn PushedLoadSink>;
    let sub = WorkerSubscription::<Said> {
        worker,
        worker_url: worker.url(),
        roster: EngineRoster::single_cell(worker),
        role: Role::Loads,
        model_id: "m",
        load_sink: Some(&load_sink),
        wake: None,
        avail: &parking_lot::Mutex::new(()),
        incarnation: AtomicU64::new(0),
    };
    let load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(silence_ms),
        engine_reports_steps: Some(true),
        ..Default::default()
    };
    let batch = KvEventBatch {
        dp_rank: Some(0),
        load: Some(load.clone()),
        ..Default::default()
    };
    let now = Instant::now();
    Rounds::forward_record(&sub, &batch, &load, now, now);
}

async fn events_of(worker: &Arc<dyn Worker>) {
    let (sink, avail) = (Arc::new(Said::default()), parking_lot::Mutex::new(()));
    let sub = said_subscription(worker, &sink, &avail);
    let batches = futures::stream::iter([Ok(stored_batch(&[(1, 16)]))]);
    let (_keep, mut shutdown_rx) = oneshot::channel();
    let now = Instant::now();
    let _ = Rounds::drain_stream(&sub, batches, now, &mut None, &mut shutdown_rx).await;
    assert!(sink.calls().iter().any(|c| c.starts_with("admit ")));
}

#[tokio::test(start_paused = true)]
async fn the_stream_of_a_replaced_worker_says_nothing_of_its_replacements_veto() {
    for threshold in [3, 5] {
        let (sink, registry, [old, new]) = replaced(threshold);
        record_of(&sink, &old, FROZEN_MS);
        assert_eq!(old.stall_reason(), WEDGED);

        // What `WorkerRegistry::replace` does ahead of the swap of the two workers.
        assert!(new.inherit_shared_state_from(&*old));
        record_of(&sink, &old, 0);
        assert_eq!(new.stall_reason(), WEDGED, "a report ahead of the swap");
        new.set_stall(UNREACHABLE);
        record_of(&sink, &old, FROZEN_MS);
        assert_eq!(new.stall_reason(), UNREACHABLE, "a contact not judged");

        registry.register_or_replace(Arc::clone(&new));
        tokio::time::advance(Duration::from_millis(20)).await;
        record_of(&sink, &old, FROZEN_MS);
        assert_eq!(new.stall_reason(), UNREACHABLE, "a record past the swap");
        let runtime = new.runtime_state().expect("runtime");
        assert!(
            runtime.latest_contact_age() < runtime.contact_age(),
            "it is a sign of life all the same"
        );
        events_of(&old).await;
        assert_eq!(new.stall_reason(), UNREACHABLE, "events past the swap");

        for _ in 0..threshold {
            new.record_circuit_breaker_outcome(false);
        }
        assert_eq!(new.circuit_breaker_state(), CircuitState::Open);
        record_of(&sink, &new, FROZEN_MS);
        assert_eq!(new.stall_reason(), WEDGED, "its own record is judged");
        assert_eq!(new.circuit_breaker_state(), CircuitState::Closed);
        record_of(&sink, &new, 0);
        assert!(new.is_available(), "its own record lets it in");
        new.set_stall(UNREACHABLE);
        events_of(&new).await;
        assert!(new.is_available(), "its own events let it in");
    }
}

#[tokio::test(start_paused = true)]
async fn a_replacement_in_the_middle_of_a_frozen_engines_record_is_not_let_in() {
    for threshold in [3, 5] {
        for judged in [false, true] {
            let (sink, _registry, [old, new]) = replaced(threshold);
            old.set_stall(UNREACHABLE);
            let (next, previous) = (Arc::clone(&new), Arc::clone(&old));
            let step = if judged { &sink.behind } else { &sink.ahead };
            *step.lock() = Some(Box::new(move || {
                assert!(next.inherit_shared_state_from(&*previous));
            }));
            record_of(&sink, &old, FROZEN_MS);
            assert_eq!(new.stall_reason(), UNREACHABLE, "{threshold}, {judged}");

            liveness::on_contact(&new);
            let left = if judged { WEDGED } else { None };
            assert_eq!(new.stall_reason(), left, "{threshold}, {judged}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_end_of_a_replaced_workers_stream_takes_no_verdict_from_its_replacement() {
    for threshold in [3, CircuitBreakerConfig::default().failure_threshold] {
        for script in [
            Script::Refuse(Status::cancelled("the stream of the replaced worker")),
            Script::Stream(vec![
                Ok(stored_batch(&[(1, 16)])),
                Err(Status::cancelled("the stream of the replaced worker")),
            ]),
        ] {
            let (sink, registry, [_, new]) = replaced(threshold);
            let old = open_unreachable_worker(script);
            old.set_stall(None);
            registry.register_or_replace(Arc::clone(&old));
            record_of(&sink, &old, FROZEN_MS);
            registry.register_or_replace(Arc::clone(&new));
            let runtime = new.runtime_state().expect("runtime");
            assert!(new.stall_reason() == WEDGED && runtime.engine_stalled());

            tokio::time::advance(Duration::from_secs(3)).await;
            let (said, avail) = (Arc::new(Said::default()), parking_lot::Mutex::new(()));
            let sub = said_subscription(&old, &said, &avail);
            let (_keep, mut shutdown_rx) = oneshot::channel();
            let mut backoff = Backoff::new();
            let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
            assert!(matches!(round, Round::Backoff));
            assert_eq!(new.stall_reason(), WEDGED, "{threshold}");
            assert!(runtime.engine_stalled(), "{threshold}");
        }
    }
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
