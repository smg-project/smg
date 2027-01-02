use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering::SeqCst},
};

use async_trait::async_trait;
use smg_worker::{
    common_proto::KvEventBatch,
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    health::overload::OverloadThresholds,
    load::monitor::poll_group_once_for_test,
    worker::{
        ConnectionMode, ProfileOptions, RuntimeType, SchedulerLoadSnapshot, WorkerGroupKey,
        WorkerLoadResponse, WorkerType,
    },
};
use tokio::{sync::Notify, task::JoinSet, time};

use super::*;
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::view::WireModes,
    service::{
        controller::{
            frame_loads::FrameLoads,
            principal::tests::told,
            workers::{membership::MembershipCalls, worker_objects::FoundDial, worker_wire},
            Config,
        },
        proto::{worker_event::Event, DeregisterWorkerRequest, HealthFlag},
        replication::Log,
    },
    store::{GatewayId, LeadWord, MemoryStore, Reachability, Registrant, WorkerFacts},
};

const A: &str = "grpc://a:9000";
const B: &str = "grpc://b:9000";
const C: &str = "grpc://c:9000";

/// How often the replica's monitor polls a worker.
const EVERY: Duration = Duration::from_secs(2);

#[derive(Debug, Default)]
struct Engine {
    polls: AtomicUsize,
    answers: AtomicUsize,
    asked: Notify,
    fail: AtomicBool,
    waiting: AtomicI32,
    max_running: AtomicI32,
    /// How long a poll's answer takes, in milliseconds.
    late: AtomicU64,
    at_cut: parking_lot::Mutex<Option<AtCut>>,
}

struct AtCut(Box<dyn Fn() + Send + Sync>);

impl std::fmt::Debug for AtCut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AtCut")
    }
}

struct InFlight<'a> {
    engine: &'a Engine,
    answered: bool,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if self.answered {
            return;
        }
        if let Some(step) = self.engine.at_cut.lock().as_ref() {
            (step.0)();
        }
    }
}

fn not_scripted<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unimplemented(
        "the case scripts no such call",
    ))
}

#[async_trait]
impl EngineConnection for Engine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        not_scripted()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        self.polls.fetch_add(1, SeqCst);
        self.asked.notify_one();
        let mut poll = InFlight {
            engine: self,
            answered: false,
        };
        time::sleep(Duration::from_millis(self.late.load(SeqCst))).await;
        poll.answered = true;
        self.answers.fetch_add(1, SeqCst);
        if self.fail.load(SeqCst) {
            return Err(tonic::Status::unavailable("no load report"));
        }
        Ok(WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                num_waiting_reqs: self.waiting.load(SeqCst),
                max_running_requests: self.max_running.load(SeqCst),
                ..Default::default()
            }],
            ..Default::default()
        })
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        not_scripted()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        not_scripted()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        not_scripted()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        not_scripted()
    }
}

/// A connector whose every gRPC connect is answered by the one engine.
#[derive(Debug)]
struct Dials(Arc<Engine>);

#[async_trait]
impl EngineConnector for Dials {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, smg_worker::worker::EngineConnectError> {
        Ok(self.0.clone())
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("the case scripts no such connect".to_owned())
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

/// A row of a gRPC worker under `key`.
fn facts(key: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec!["m".to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        ..WorkerFacts::default()
    }
}

/// [`facts`] of a worker that serves `model` alone: the monitor polls
/// each model's workers as a group of their own.
fn serving(key: &str, model: &str) -> WorkerFacts {
    WorkerFacts {
        models: vec![model.to_owned()],
        ..facts(key)
    }
}

struct Replica {
    store: Arc<MemoryStore>,
    log: Arc<Log>,
    writes: watch::Receiver<()>,
    workers: Arc<WorkerObjects>,
    engine: Arc<Engine>,
    loads: LoadReceiver,
    counts: Box<dyn Fn() -> LoadTotals>,
    pushed: Arc<PushedRecords>,
    role: watch::Sender<Option<u64>>,
    stop: watch::Sender<bool>,
    task: JoinSet<()>,
}

struct Role(watch::Receiver<Option<u64>>);

impl Lead for Role {
    fn term(&self) -> Option<u64> {
        *self.0.borrow()
    }
}

impl Replica {
    fn new() -> Self {
        Self::stating(Config::DEFAULT_WORKER_OVERLOAD)
    }

    /// [`Self::new`] of a start that states `overload`.
    fn stating(overload: OverloadThresholds) -> Self {
        let (wrote, writes) = watch::channel(());
        let log = Arc::new(Log::new(64).on_watched(move || wrote.send_replace(())));
        let store = Arc::new(MemoryStore::journaled(log.clone()));
        store.set_term(1);
        let engine = Arc::new(Engine::default());
        let dials: Arc<dyn EngineConnector> = Arc::new(Dials(Arc::clone(&engine)));
        let workers = Arc::new(WorkerObjects::with_connector(
            Arc::clone(&store),
            dials,
            overload,
            FoundDial::default(),
        ));
        let (role, led) = watch::channel(None);
        let monitor = LoadMonitor::new(&workers, EVERY, Arc::new(Role(led.clone())));
        let loads = monitor.loads();
        let counts = Box::new(monitor.counts());
        let pushed = Arc::clone(&monitor.pushed);
        let (stop, stopped) = watch::channel(false);
        let mut task = JoinSet::new();
        task.spawn(async move { monitor.run(stopped, led).await });
        Self {
            store,
            log,
            writes,
            workers,
            engine,
            loads,
            counts,
            pushed,
            role,
            stop,
            task,
        }
    }

    fn register(&self, facts: WorkerFacts) {
        let holder = self.workers.holder();
        let written = holder.upsert(&self.store, facts, Registrant::Control);
        let row = written.expect("the store takes the write").id();
        let standing = holder.read_row(row).expect("the row");
        holder.connect_row(&self.store, row, standing.revision);
    }

    fn apply_policy(&self) {
        let mut spec = PolicySpec::preset("round_robin").expect("a preset");
        spec.generation = 1;
        self.store
            .apply(AppliedSpec::validate(&spec).expect("valid"))
            .expect("applied");
    }

    fn polls(&self) -> usize {
        self.engine.polls.load(SeqCst)
    }

    async fn poll_queue(&mut self, waiting: Option<i32>) {
        self.engine.fail.store(waiting.is_none(), SeqCst);
        if let Some(count) = waiting {
            self.engine.waiting.store(count, SeqCst);
        }
        let published = self.loads.wait_for(|loads| {
            loads.get(A).map(WorkerLoadResponse::total_waiting_reqs) == waiting.map(i64::from)
        });
        time::timeout(EVERY * 2, published)
            .await
            .expect("the poll finished")
            .expect("the monitor is running");
    }

    fn waiting(&self, url: &str) -> Option<i64> {
        let snapshot = self.loads.borrow();
        snapshot
            .get(url)
            .map(WorkerLoadResponse::total_waiting_reqs)
    }

    fn ranks(&self, url: &str) -> Vec<i32> {
        let snapshot = self.loads.borrow();
        let ranks = snapshot.get(url).map(|report| &report.loads);
        ranks
            .into_iter()
            .flatten()
            .map(|rank| rank.dp_rank)
            .collect()
    }

    fn overloaded(&self, url: &str) -> bool {
        let registry = self.workers.objects().registry();
        let object = registry.get_by_url(url).expect("the row's object");
        object.is_overloaded()
    }

    fn push(&self, url: &str, waiting: u32, at: Instant) {
        self.push_rank(url, 0, waiting, at);
    }

    fn push_rank(&self, url: &str, rank: i32, waiting: u32, at: Instant) {
        let registry = self.workers.objects().registry();
        let object = registry.get_by_url(url).expect("the row's object");
        let record = EngineLoad {
            waiting_requests: waiting,
            ..EngineLoad::default()
        };
        Arc::clone(&self.pushed).push_load(&object, rank, &record, at);
    }

    fn pushes(&self, url: &str) -> bool {
        let registry = self.workers.objects().registry();
        let object = registry.get_by_url(url).expect("the row's object");
        let state = object.runtime_state();
        state.is_some_and(|state| state.pushes_load_records())
    }

    async fn stopped(&mut self) -> bool {
        self.stop.send_replace(true);
        matches!(self.task.join_next().await, Some(Ok(())))
    }
}

#[tokio::test(start_paused = true)]
async fn the_first_poll_tells_a_veto_and_only_two_clear_readings_lift_it() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    let start = replica.log.head();
    replica.role.send_replace(Some(1));
    replica.poll_queue(Some(9)).await;
    assert!(replica.overloaded(A));
    assert_eq!(replica.log.head().seq, start.seq + 1);

    replica.poll_queue(None).await;
    assert!(replica.overloaded(A), "a failed poll gives no reading");
    for _ in 0..100 {
        replica.poll_queue(Some(0)).await;
        assert!(!replica.overloaded(A), "the leader can use the worker");
        replica.poll_queue(Some(9)).await;
    }
    replica.poll_queue(Some(0)).await;
    assert_eq!(replica.log.head().seq, start.seq + 1, "one raise");
    let cut = replica.workers.holder().checkpoint(&replica.store);
    let row = worker_wire::row(&cut.rows[0]);
    let veto = HealthFlag::Overloaded as u32;
    assert_ne!(row.health & veto, 0, "a reconnect still sees the veto");

    replica.poll_queue(Some(1)).await;
    let mut changes = Vec::new();
    replica.log.read(start, 64, &mut changes).expect("the tail");
    assert_eq!(changes.len(), 2);
    for (entry, bit) in changes.iter().zip([veto, 0]) {
        let event = worker_wire::member(entry).expect("a watch event");
        let Some(Event::Status(status)) = event.event else {
            panic!("a verdict travels as a status");
        };
        assert_eq!(
            (status.worker_id, status.old, status.new),
            (row.id, row.status, row.status)
        );
        assert_eq!(status.health, HealthFlag::Healthy as u32 | bit);
    }
    let clear = replica.workers.holder().checkpoint(&replica.store);
    assert_eq!(clear.rows[0].revision, row.revision);
    assert_eq!(worker_wire::row(&clear.rows[0]).health & veto, 0);
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_poll_counts_only_if_a_polled_rank_survives_the_push() {
    for (rank, waiting, local, published) in [
        (0, 9, false, true),
        (0, 0, false, true),
        (1, 9, true, true),
        (1, 0, false, false),
    ] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        replica.engine.waiting.store(waiting, SeqCst);
        replica.engine.late.store(100, SeqCst);
        replica.role.send_replace(Some(1));
        time::timeout(EVERY, replica.engine.asked.notified())
            .await
            .expect("rank zero's poll started");
        replica.push_rank(A, rank, 9, time::Instant::now().into_std());
        assert!(replica.overloaded(A));
        replica.push_rank(A, rank, 0, time::Instant::now().into_std());
        assert!(!replica.overloaded(A));
        let raised = replica.log.head();
        // The paused clock moves on only once the poll's answer, due after 100 ms, is merged.
        time::sleep(EVERY / 2).await;
        let answers = replica.engine.answers.load(SeqCst);
        let counted = (replica.counts)().polls.rows > 0;
        let holder = replica.workers.holder();
        let veto = holder.checkpoint(&replica.store).rows[0].overloaded;
        assert_eq!(
            (answers, counted, replica.overloaded(A), veto),
            (1, rank == 1, local, published),
            "rank {rank} pushed during a poll reporting {waiting} waiting"
        );
        if rank == 0 {
            assert_eq!(replica.log.head(), raised);
            replica.push(A, 0, time::Instant::now().into_std());
            assert!(!holder.checkpoint(&replica.store).rows[0].overloaded);
        }
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_poll_can_publish_a_veto_only_under_the_term_and_generation_that_asked() {
    for (new_term, new_policy) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        replica.engine.late.store(100, SeqCst);
        replica.engine.waiting.store(9, SeqCst);
        replica.role.send_replace(Some(1));
        time::timeout(EVERY, replica.engine.asked.notified())
            .await
            .expect("the first poll started");
        let holder = replica.workers.holder();
        let worker = holder.registry().get_by_url(A).expect("the worker");
        let earlier = time::Instant::now().into_std() - EVERY;
        replica
            .pushed
            .monitor
            .apply_pushed_load(&worker, 0, &EngineLoad::default(), earlier);
        if new_term {
            replica.store.set_term(2);
            replica.role.send_replace(Some(2));
        }
        if new_policy {
            replica.apply_policy();
        }
        let before = replica.log.head();
        replica.poll_queue(Some(9)).await;
        let accepted = !new_term && !new_policy;
        assert_eq!(replica.overloaded(A), accepted);
        replica.push_rank(A, 1, 0, time::Instant::now().into_std());
        assert_eq!(
            holder.checkpoint(&replica.store).rows[0].overloaded,
            accepted,
            "a later push cannot reuse a rejected poll on rank zero"
        );
        assert_eq!(replica.overloaded(A), accepted);
        assert_eq!(replica.log.head().seq, before.seq + u64::from(accepted));
        replica.push(A, 9, time::Instant::now().into_std());
        assert!(holder.checkpoint(&replica.store).rows[0].overloaded);
        assert!(replica.stopped().await);
    }
}

fn push_during(replica: &Replica, waiting: i32, during: impl Fn()) {
    use smg_worker::worker::{LoadRecord, LoadTelemetry};

    struct Record<'a> {
        during: &'a dyn Fn(),
        waiting: i32,
    }

    impl LoadRecord for Record<'_> {
        fn fields(&self) -> SchedulerLoadSnapshot {
            SchedulerLoadSnapshot {
                num_waiting_reqs: self.waiting,
                ..Default::default()
            }
        }

        fn age(&self) -> Duration {
            // The monitor has the version but has yet to lock the rank cache.
            (self.during)();
            Duration::ZERO
        }

        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::empty()
        }

        fn values_sent(&self) -> usize {
            0
        }

        fn engine_silence(&self) -> Option<Duration> {
            None
        }

        fn reports_every_step(&self) -> bool {
            false
        }

        fn prefill_pending(&self) -> Option<u64> {
            None
        }
    }

    let holder = replica.workers.holder();
    let worker = holder.registry().get_by_url(A).expect("the worker");
    let now = time::Instant::now().into_std();
    let record = Record {
        during: &during,
        waiting,
    };
    replica
        .pushed
        .monitor
        .apply_pushed_load(&worker, 0, &record, now);
}

#[tokio::test(start_paused = true)]
async fn an_older_reading_cannot_erase_a_newer_push_of_the_same_rank() {
    for (poll, new_term, new_policy) in [
        (false, false, true),
        (false, true, false),
        (false, true, true),
        (true, false, true),
        (true, true, false),
        (true, true, true),
    ] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        if poll {
            replica.engine.late.store(100, SeqCst);
        }
        replica.role.send_replace(Some(1));
        if poll {
            time::timeout(EVERY, replica.engine.asked.notified())
                .await
                .expect("the first poll started");
        } else {
            replica.poll_queue(Some(0)).await;
        }
        let holder = replica.workers.holder();
        let worker = holder.registry().get_by_url(A).expect("the worker");
        let current = || {
            if new_term {
                replica.store.set_term(2);
                replica.role.send_replace(Some(2));
            }
            if new_policy {
                replica.apply_policy();
            }
            // A record can wait for delivery across the start of the poll.
            let receipt = time::Instant::now().into_std() - EVERY;
            let sample = EngineLoad {
                waiting_requests: 4,
                ..Default::default()
            };
            replica
                .pushed
                .monitor
                .apply_pushed_load(&worker, 0, &sample, receipt);
        };
        if poll {
            current();
            time::sleep(EVERY / 2).await;
            let (answers, rows) = (&replica.engine.answers, (replica.counts)().polls.rows);
            assert_eq!(
                (answers.load(SeqCst), rows),
                (1, 0),
                "the older reading came and published nothing"
            );
        } else {
            push_during(&replica, 0, current);
        }
        assert!(!replica.overloaded(A));
        replica.push_rank(A, 1, 4, time::Instant::now().into_std());
        assert!(
            replica.overloaded(A),
            "both current ranks have four waiting"
        );
        let cut = holder.checkpoint(&replica.store);
        assert!(cut.rows[0].overloaded);
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn only_ranks_from_the_same_term_and_policy_can_contribute_to_a_veto() {
    for (new_term, new_policy, first, second, pressure, expected) in [
        (false, false, 4, 4, 0.0, true),
        (true, false, 9, 0, 0.0, false),
        (false, true, 9, 0, 0.0, false),
        (true, true, 9, 0, 0.0, false),
        (false, true, 4, 4, 0.0, false),
        (false, true, 0, 9, 0.0, true),
        (false, false, 0, 0, 1.0, false),
        (false, true, 0, 0, 1.0, true),
    ] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        replica.role.send_replace(Some(1));
        replica.poll_queue(Some(0)).await;
        push_during(&replica, first, || {
            if new_term {
                replica.store.set_term(2);
                replica.role.send_replace(Some(2));
            }
            if new_policy {
                replica.apply_policy();
            }
        });
        assert!(!replica.overloaded(A));
        let start = replica.log.head();
        let holder = replica.workers.holder();
        let worker = holder.registry().get_by_url(A).expect("the worker");
        let current = EngineLoad {
            waiting_requests: second,
            active_token_usage: Some(pressure),
            ..Default::default()
        };
        let now = time::Instant::now().into_std();
        Arc::clone(&replica.pushed).push_load(&worker, 1, &current, now);
        let cut = holder.checkpoint(&replica.store);
        assert_eq!(
            (replica.overloaded(A), cut.rows[0].overloaded),
            (expected, expected),
            "new term {new_term}, new policy {new_policy}, queues {first} and {second}, pressure {pressure}"
        );
        assert_eq!(cut.at.seq, start.seq + u64::from(expected));
        replica.push_rank(A, 0, 9, time::Instant::now().into_std());
        assert!(holder.checkpoint(&replica.store).rows[0].overloaded);
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_clear_push_belongs_to_the_term_and_policy_that_received_it() {
    for (new_term, new_policy) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        replica.role.send_replace(Some(1));
        replica.poll_queue(Some(9)).await;
        let holder = replica.workers.holder();
        push_during(&replica, 0, || {
            if new_term {
                replica.store.set_term(2);
                replica.role.send_replace(Some(2));
            }
            if new_policy {
                replica.apply_policy();
            }
        });

        let changed = new_term || new_policy;
        assert_eq!(replica.overloaded(A), changed);
        let published = || holder.checkpoint(&replica.store).rows[0].overloaded;
        assert!(published());
        replica.push(A, 0, time::Instant::now().into_std());
        assert_eq!(published(), changed);
        replica.push(A, 0, time::Instant::now().into_std());
        assert!(!published());
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn direct_term_jump_fences_stale_poll_and_push_running_windows() {
    use smg_worker::load::capacity::serving_window_sum;

    // Case 1: in-flight term-1 poll completes after direct term 1 -> 2 takeover.
    let mut replica = Replica::new();
    replica.register(facts(A));
    let mut fixed = facts(B);
    fixed
        .labels
        .insert("max_running_requests".to_owned(), "80".to_owned());
    replica.register(fixed);
    replica.engine.late.store(100, SeqCst);
    replica.engine.max_running.store(120, SeqCst);
    replica.role.send_replace(Some(1));
    time::timeout(EVERY, replica.engine.asked.notified())
        .await
        .expect("term-1 poll started");

    // Direct term jump 1 -> 2 while monitor stays running.
    let holder = replica.workers.holder();
    replica.store.set_term(2);
    replica.role.send_replace(Some(2));
    time::sleep(Duration::from_millis(150)).await;
    assert_eq!(
        serving_window_sum(holder.registry(), 2),
        Some(160),
        "old term-1 poll must not restore stale window after direct term jump"
    );

    // Fresh term-2 poll updates window, and same-value term-3 poll advances term.
    replica.engine.late.store(0, SeqCst);
    replica.engine.max_running.store(140, SeqCst);
    replica.poll_queue(Some(1)).await;
    assert_eq!(serving_window_sum(holder.registry(), 2), Some(220));
    replica.store.set_term(3);
    replica.role.send_replace(Some(3));
    assert_eq!(serving_window_sum(holder.registry(), 3), Some(160));
    replica.poll_queue(Some(2)).await;
    assert_eq!(serving_window_sum(holder.registry(), 3), Some(220));
    assert!(replica.stopped().await);

    // Case 2: queued term-1 push flushes after direct term 1 -> 2 takeover.
    let mut replica2 = Replica::new();
    replica2.register(facts(A));
    let mut fixed2 = facts(B);
    fixed2
        .labels
        .insert("max_running_requests".to_owned(), "80".to_owned());
    replica2.register(fixed2);
    replica2.role.send_replace(Some(1));
    replica2.poll_queue(Some(0)).await;
    let holder2 = replica2.workers.holder();
    let worker2 = holder2.registry().get_by_url(A).expect("worker A");
    let term1_push = EngineLoad {
        max_running_requests: 120,
        ..Default::default()
    };
    let now = time::Instant::now().into_std();
    Arc::clone(&replica2.pushed).push_load(&worker2, 0, &term1_push, now);
    replica2.store.set_term(2);
    replica2.role.send_replace(Some(2));
    replica2.pushed.monitor.flush_pushed_for_test();
    assert_eq!(
        serving_window_sum(holder2.registry(), 2),
        Some(160),
        "queued term-1 push must not restore stale window after direct term jump"
    );
    let term2_push = EngineLoad {
        max_running_requests: 140,
        ..Default::default()
    };
    Arc::clone(&replica2.pushed).push_load(
        &worker2,
        0,
        &term2_push,
        time::Instant::now().into_std(),
    );
    replica2.pushed.monitor.flush_pushed_for_test();
    assert_eq!(serving_window_sum(holder2.registry(), 2), Some(220));
    assert!(replica2.stopped().await);

    // Case 3: queued term-1 push window inherited by a partial term-2 poll keeps term 1.
    let mut replica3 = Replica::new();
    replica3.register(facts(A));
    let mut fixed3 = facts(B);
    fixed3
        .labels
        .insert("max_running_requests".to_owned(), "80".to_owned());
    replica3.register(fixed3);
    let holder3 = replica3.workers.holder();
    let worker3 = holder3.registry().get_by_url(A).expect("worker A");
    let (role3, led3) = watch::channel(Some(1));
    let loads3 = LoadMonitor::new(&replica3.workers, EVERY, Arc::new(Role(led3)));
    let monitor3 = &loads3.monitor;
    let start3 = time::Instant::now().into_std();
    let rank_push = EngineLoad {
        max_running_requests: 16,
        dp_rank_count: Some(2),
        ..Default::default()
    };
    monitor3.apply_pushed_load(&worker3, 0, &rank_push, start3);
    monitor3.apply_pushed_load(&worker3, 1, &rank_push, start3 + Duration::from_millis(10));
    replica3.store.set_term(2);
    role3.send_replace(Some(2));
    replica3.engine.max_running.store(16, SeqCst);
    poll_group_once_for_test(
        monitor3,
        &group(),
        EVERY,
        start3 + EVERY + Duration::from_millis(20),
    )
    .await;
    assert_eq!(monitor3.poll_totals().fallbacks, 1);
    let snap3 = monitor3.load_snapshot();
    let sample3 = snap3.sample_for(&worker3).expect("partial poll published");
    let ranks3: Vec<(i32, bool)> = sample3
        .load
        .loads
        .iter()
        .map(|r| (r.dp_rank, r.verdict_excluded))
        .collect();
    assert_eq!(ranks3, [(0, false), (1, true)]);
    assert_eq!(
        serving_window_sum(holder3.registry(), 1),
        Some(112),
        "partial term-2 poll must still record inherited queued window under term 1"
    );
    assert_eq!(
        serving_window_sum(holder3.registry(), 2),
        Some(160),
        "partial term-2 poll must not promote queued term-1 window into term 2"
    );
    monitor3.stop().await;
    assert!(replica3.stopped().await);
}

fn group() -> WorkerGroupKey {
    WorkerGroupKey {
        model_id: "m".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    }
}

#[tokio::test(start_paused = true)]
async fn a_partial_poll_keeps_older_ranks_in_telemetry_only() {
    for (new_term, new_policy, pushed, polled, total, veto) in [
        (false, false, 1, 4, 8, true),
        (false, true, 1, 4, 8, false),
        (true, false, 1, 4, 8, false),
        (true, true, 1, 4, 8, false),
        (false, false, 0, 9, 4, false),
        (false, true, 0, 9, 9, true),
        (true, false, 0, 9, 9, true),
        (true, true, 0, 9, 9, true),
    ] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        let holder = replica.workers.holder();
        let worker = holder.registry().get_by_url(A).expect("the worker");
        let (role, led) = watch::channel(Some(1));
        let loads = LoadMonitor::new(&replica.workers, EVERY, Arc::new(Role(led)));
        let monitor = &loads.monitor;
        let now = time::Instant::now().into_std();
        let half = EngineLoad {
            waiting_requests: 4,
            ..Default::default()
        };
        // The quiet rank forces a poll. Only rank zero appears in the answer.
        monitor.apply_pushed_load(&worker, 1 - pushed, &EngineLoad::default(), now - EVERY);
        monitor.apply_pushed_load(&worker, pushed, &half, now);
        if new_term {
            replica.store.set_term(2);
            role.send_replace(Some(2));
        }
        if new_policy {
            replica.apply_policy();
        }
        let reports = loads.loads();
        replica.engine.waiting.store(polled, SeqCst);
        poll_group_once_for_test(monitor, &group(), EVERY, now).await;
        assert_eq!(monitor.poll_totals().fallbacks, 1);
        let waiting = reports
            .borrow()
            .get(A)
            .map(WorkerLoadResponse::total_waiting_reqs);
        assert_eq!(
            waiting,
            Some(total),
            "rank {pushed}, term {new_term}, policy {new_policy}"
        );
        assert_eq!(replica.overloaded(A), veto);
        assert_eq!(holder.checkpoint(&replica.store).rows[0].overloaded, veto);
        monitor.apply_pushed_load(&worker, 1, &half, now);
        assert!(holder.checkpoint(&replica.store).rows[0].overloaded);
        monitor.stop().await;
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_poll_never_takes_a_push_from_the_previous_worker_at_the_same_url() {
    let group = group();
    for (age, rank, pushed, polled, veto) in [
        (EVERY / 2, 0, 0, 9, true),
        (EVERY, 0, 0, 9, true),
        (EVERY, 1, 9, 0, false),
    ] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        let holder = replica.workers.holder();
        let old = holder.registry().get_by_url(A).expect("first worker");
        // Run one poll before the registry's replacement event evicts the old report.
        let (_role, led) = watch::channel(Some(1));
        let loads = LoadMonitor::new(&replica.workers, EVERY, Arc::new(Role(led)));
        let monitor = &loads.monitor;
        let start = time::Instant::now().into_std();
        monitor.apply_pushed_load(&old, 0, &EngineLoad::default(), start);
        replica.register(WorkerFacts {
            incarnation: 2,
            ..facts(A)
        });
        replica.engine.waiting.store(polled, SeqCst);
        replica.engine.late.store(100, SeqCst);
        let now = start + age;
        let poll = poll_group_once_for_test(monitor, &group, EVERY, now);
        let late = async {
            time::timeout(EVERY, replica.engine.asked.notified())
                .await
                .expect("the replacement's poll started");
            let record = EngineLoad {
                waiting_requests: pushed,
                ..EngineLoad::default()
            };
            monitor.apply_pushed_load(&old, rank, &record, now);
        };
        tokio::join!(poll, late);
        let row = &holder.checkpoint(&replica.store).rows[0];
        assert_eq!((replica.overloaded(A), row.overloaded), (veto, veto));
        let counts = monitor.poll_totals();
        assert_eq!(
            (counts.polls, counts.rows),
            (1, 1),
            "old rank {rank}, age {age:?}"
        );
        monitor.stop().await;
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn clear_readings_belong_to_one_policy_generation_and_worker_incarnation() {
    for (change_policy, replace, expected) in [
        (false, false, (false, false)),
        (true, false, (true, true)),
        (false, true, (true, false)),
        (true, true, (true, true)),
    ] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        replica.register(facts(B));
        replica.role.send_replace(Some(1));
        replica.poll_queue(Some(9)).await;
        replica.push(B, 9, time::Instant::now().into_std());
        let holder = replica.workers.holder();
        let before = holder.checkpoint(&replica.store);
        let old = holder
            .object_of(before.rows[0].id)
            .expect("the first worker");
        let published = || {
            let cut = holder.checkpoint(&replica.store);
            (cut.rows[0].overloaded, cut.rows[1].overloaded)
        };
        replica.push(A, 0, time::Instant::now().into_std());
        replica.push(B, 0, time::Instant::now().into_std());
        assert_eq!(published(), (true, true));
        if change_policy {
            replica.apply_policy();
        }
        if replace {
            replica.register(WorkerFacts {
                incarnation: 2,
                ..facts(A)
            });
            let replaced = holder.checkpoint(&replica.store);
            assert_ne!(replaced.rows[0].id, before.rows[0].id);
            assert!(!replaced.rows[0].overloaded);
            replica.push(A, 9, time::Instant::now().into_std());
            let record = EngineLoad::default();
            Arc::clone(&replica.pushed).push_load(
                &old,
                0,
                &record,
                time::Instant::now().into_std(),
            );
        }
        replica.push(A, 0, time::Instant::now().into_std());
        replica.register(WorkerFacts {
            priority: 1,
            ..facts(B)
        });
        assert!(!replica.overloaded(B), "a relabel restores no veto");
        replica.push(B, 0, time::Instant::now().into_std());
        assert_eq!(published(), expected);
        replica.push(A, 0, time::Instant::now().into_std());
        replica.push(B, 0, time::Instant::now().into_std());
        assert_eq!(published(), (false, false));
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_rejected_withdrawal_preserves_the_first_clear_across_a_relabel() {
    for reading in [Some(false), None] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        replica.role.send_replace(Some(1));
        replica.poll_queue(Some(9)).await;
        replica.push(A, 0, time::Instant::now().into_std());
        let holder = replica.workers.holder();
        let before = holder.checkpoint(&replica.store);
        let row = &before.rows[0];
        assert!(row.overloaded);
        let word = LeadWord {
            term: Some(1),
            ..LeadWord::FREE
        };
        let models = || {
            replica.register(WorkerFacts {
                priority: 1,
                ..facts(A)
            });
            row.facts.models.as_slice().into()
        };
        assert!(!replica
            .store
            .overload_told(row.id, row.revision, reading, word, models));
        let after = holder.checkpoint(&replica.store);
        assert_eq!(after.rows[0].revision, row.revision + 1);
        assert!(after.rows[0].overloaded);
        replica.push(A, 0, time::Instant::now().into_std());
        assert!(!holder.checkpoint(&replica.store).rows[0].overloaded);
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_relabel_moves_model_counts_without_lowering_a_live_veto() {
    for (incarnation, threshold, model, keep) in [
        (1, Some(8), "m", true),
        (1, Some(8), "n", true),
        (1, None, "n", false),
        (2, Some(8), "m", false),
        (2, Some(8), "n", false),
    ] {
        let mut replica = Replica::stating(OverloadThresholds::default());
        let mut worker = facts(A);
        worker.overload.waiting_requests = Some(8);
        replica.register(worker);
        replica.role.send_replace(Some(1));
        replica.poll_queue(Some(9)).await;
        let registry = replica.workers.objects().registry();
        assert_eq!(registry.overloaded_worker_count("m"), 1);
        let edges = registry.overload_edges();
        let mut next = serving(A, model);
        next.incarnation = incarnation;
        next.overload.waiting_requests = threshold;
        next.priority = 1;
        replica.register(next);
        assert_eq!(registry.overload_edges() - edges, u64::from(!keep));
        assert_eq!(replica.overloaded(A), keep);
        for name in ["m", "n"] {
            assert_eq!(
                registry.overloaded_worker_count(name),
                usize::from(keep && name == model)
            );
        }
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_relabel_is_no_clear_reading_and_disabling_the_last_threshold_lifts_the_veto() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    replica.poll_queue(Some(9)).await;
    let holder = replica.workers.holder();
    let published = || holder.checkpoint(&replica.store).rows[0].overloaded;
    assert!(published());

    for (clears, expected) in [(0, (true, true)), (1, (false, true)), (2, (false, false))] {
        replica.push(A, 9, time::Instant::now().into_std());
        for _ in 0..clears {
            replica.push(A, 0, time::Instant::now().into_std());
        }
        let before = replica.log.head();
        replica.register(WorkerFacts {
            priority: clears + 1,
            ..facts(A)
        });
        assert_eq!(
            (replica.overloaded(A), published()),
            expected,
            "{clears} clears"
        );
        assert_eq!(
            holder.registry().overloaded_worker_count("m"),
            usize::from(expected.0),
            "the model counts the leader's veto"
        );
        assert_eq!(replica.log.head().seq, before.seq + 1, "only the relabel");
        replica.push(A, 0, time::Instant::now().into_std());
        assert_eq!(published(), clears == 0, "the next clear after {clears}");
    }
    replica.push(A, 9, time::Instant::now().into_std());
    assert!(published());
    assert_eq!(
        holder.state_overload_switch(&replica.store, false, &|| true),
        1
    );
    assert!(!published(), "no later poll could lift the veto");
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_leader_keeps_vetoes_only_for_workers_it_can_judge() {
    let any = Reachability::Any;
    let local = Reachability::Gateway(GatewayId(1));
    let on = Config::DEFAULT_WORKER_OVERLOAD;
    let off = OverloadThresholds::default();
    for (reach, defaults, next_defaults, inherit) in [
        (any, on, on, true),
        (any, on, off, false),
        (any, off, on, true),
        (any, off, off, false),
        (local, on, on, false),
        (local, on, off, false),
        (local, off, on, false),
        (local, off, off, false),
    ] {
        let mut leader = Replica::stating(defaults);
        let mut standby = Replica::stating(next_defaults);
        leader.store.set_term(2);
        let mut worker = facts(A);
        worker.overload.waiting_requests = Some(8);
        leader.register(worker);
        leader.register(facts(B));
        leader.role.send_replace(Some(2));
        leader.poll_queue(Some(0)).await;
        leader.push(A, 9, time::Instant::now().into_std());
        let holder = leader.workers.holder();
        let cut = holder.checkpoint(&leader.store);
        assert!(cut.rows[0].overloaded);
        let start = cut.at;
        let follower = standby.workers.holder();
        assert!(follower.restore_from(&standby.store, cut));

        leader.register(WorkerFacts {
            reachable_from: reach,
            priority: 1,
            ..facts(A)
        });
        let keep = reach == any && defaults == on;
        let row = &holder.checkpoint(&leader.store).rows[0];
        assert_eq!(
            (leader.overloaded(A), row.overloaded),
            (keep, keep),
            "{reach:?} with defaults {defaults:?}"
        );
        assert_eq!(leader.log.head().seq, start.seq + 1 + u64::from(!keep));
        if !keep {
            let cleared = leader.log.head();
            leader.push(A, 9, time::Instant::now().into_std());
            assert!(!leader.overloaded(A));
            assert_eq!(leader.log.head(), cleared);
        }

        let mut tail = Vec::new();
        leader.log.read(start, 1, &mut tail).expect("the relabel");
        let entry = &tail[0];
        let event = worker_wire::member(entry).expect("the watch event");
        let now = time::Instant::now().into_std();
        let (epoch, change, row) = worker_wire::told_change(&event, now).expect("the row");
        let guard = standby.log.adopt(entry.at).expect("the relabel's place");
        assert!(follower.follow_at(&standby.store, entry.at, epoch, change, row));
        assert!(guard.landed());
        drop(guard);
        assert!(!standby.overloaded(A), "a standby's object takes no veto");

        standby.engine.late.store(100, SeqCst);
        standby.store.set_term(3);
        let taken = standby.log.head();
        standby.role.send_replace(Some(3));
        time::timeout(EVERY, standby.engine.asked.notified())
            .await
            .expect("the new leader started polling");
        let promoted = follower.checkpoint(&standby.store);
        assert_eq!(
            (standby.overloaded(A), promoted.rows[0].overloaded),
            (false, inherit),
            "{reach:?} with defaults {defaults:?} then {next_defaults:?}"
        );
        assert_eq!(promoted.at.seq, taken.seq + u64::from(!inherit));
        if !inherit {
            let mut changes = Vec::new();
            standby.log.read(taken, 2, &mut changes).expect("the clear");
            let cleared = worker_wire::member(&changes[0]).expect("the clear event");
            assert_eq!(cleared.term, 3);
            let Some(Event::Status(status)) = cleared.event else {
                panic!("a status event");
            };
            assert_eq!(status.worker_id, promoted.rows[0].id.0);
            assert_eq!(status.health, HealthFlag::Healthy as u32);
        }
        assert!(standby.stopped().await);
        assert!(leader.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_take_after_a_short_follow_clears_an_inherited_veto() {
    let mut first = Replica::new();
    first.store.set_term(2);
    first.register(facts(A));
    first.role.send_replace(Some(2));
    first.poll_queue(Some(9)).await;
    let cut = first.workers.holder().checkpoint(&first.store);
    let mut next = Replica::stating(OverloadThresholds::default());
    next.register(facts(A));
    next.role.send_replace(Some(1));
    next.poll_queue(Some(0)).await;

    // Both changes land before the monitor reads the role again.
    next.role.send_replace(None);
    let holder = next.workers.holder();
    assert!(holder.restore_from(&next.store, cut));
    assert!(holder.checkpoint(&next.store).rows[0].overloaded);
    next.store.set_term(3);
    let taken = next.log.head();
    next.writes.mark_unchanged();
    next.role.send_replace(Some(3));
    time::timeout(EVERY, next.writes.changed())
        .await
        .expect("the new term withdrew the veto")
        .expect("the log is live");
    assert_eq!(next.log.head().seq, taken.seq + 1);
    assert!(!next.overloaded(A));
    assert!(!holder.checkpoint(&next.store).rows[0].overloaded);
    assert!(next.stopped().await);
    assert!(first.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_new_term_needs_its_own_two_clear_readings() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    replica.poll_queue(Some(9)).await;
    for (term, relabel) in [(2, false), (3, true)] {
        replica.push(A, 9, time::Instant::now().into_std());
        replica.push(A, 0, time::Instant::now().into_std());
        assert!(!replica.overloaded(A));
        replica.store.set_term(term);
        replica.role.send_replace(Some(term));
        if relabel {
            replica.register(WorkerFacts {
                priority: 1,
                ..facts(A)
            });
            assert!(!replica.overloaded(A), "a relabel restores no veto");
        }
        let start = replica.log.head();
        replica.push(A, 0, time::Instant::now().into_std());
        assert_eq!(replica.log.head(), start);
        assert!(replica.workers.holder().checkpoint(&replica.store).rows[0].overloaded);
        replica.push(A, 0, time::Instant::now().into_std());
        assert_eq!(replica.log.head().seq, start.seq + 1);
    }
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn only_a_clear_in_the_new_term_overrides_an_inherited_veto() {
    for early_clear in [false, true] {
        let mut replica = Replica::new();
        replica.register(facts(A));
        replica.role.send_replace(Some(1));
        replica.poll_queue(Some(9)).await;
        let polls = replica.polls();
        replica.push(A, 0, time::Instant::now().into_std());
        assert!(!replica.overloaded(A));

        replica.store.set_term(2);
        let taken = replica.log.head();
        replica.role.send_replace(Some(2));
        if early_clear {
            replica.push(A, 0, time::Instant::now().into_std());
        }
        replica.poll_queue(Some(0)).await;
        assert_eq!(replica.polls(), polls, "only the queued push was published");
        assert!(!replica.overloaded(A), "early clear: {early_clear}");
        assert_eq!(replica.log.head(), taken);
        let holder = replica.workers.holder();
        assert!(holder.checkpoint(&replica.store).rows[0].overloaded);
        replica.push(A, 0, time::Instant::now().into_std());
        assert_eq!(
            holder.checkpoint(&replica.store).rows[0].overloaded,
            !early_clear
        );
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_standby_keeps_published_health_when_the_snapshot_changes_overload_defaults() {
    for (queue, veto) in [(9, true), (0, false)] {
        let (mut leader, mut standby) = (Replica::new(), Replica::new());
        leader.store.set_term(2);
        leader.register(facts(A));
        leader.role.send_replace(Some(2));
        leader.poll_queue(Some(queue)).await;
        let cut = leader.workers.holder().checkpoint(&leader.store);
        let at = cut.at;
        let holder = standby.workers.holder();
        assert!(holder.restore_from(&standby.store, cut));
        for on in [false, true] {
            assert_eq!(
                holder.state_overload_switch(&standby.store, on, &|| false),
                1
            );
            assert!(!standby.overloaded(A), "defaults on: {on}");
            assert_eq!(holder.checkpoint(&standby.store).rows[0].overloaded, veto);
            assert_eq!(standby.log.head(), at);
        }
        assert!(standby.stopped().await);
        assert!(leader.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_drain_keeps_the_published_veto_after_one_clear_reading() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    replica.poll_queue(Some(9)).await;
    replica.push(A, 0, time::Instant::now().into_std());
    let holder = replica.workers.holder();
    let worker = holder.read_row_under(A).expect("the worker");
    assert!(!worker.overloaded);
    let start = replica.log.head();
    let door = MembershipCalls::new(Arc::clone(&replica.store), Arc::clone(&replica.log), holder);
    let drain = DeregisterWorkerRequest {
        worker_id: worker.id.0,
        revision: worker.revision,
        drain: true,
    };
    let reply = door
        .deregister(&told("operator"), || Ok(1), &drain)
        .expect("drained");
    let mut tail = Vec::new();
    replica.log.read(start, 2, &mut tail).expect("the tail");
    assert_eq!(tail.len(), 1);
    let event = worker_wire::member(&tail[0]).expect("a drain");
    assert_eq!(reply, event);
    let Some(Event::Status(status)) = event.event else {
        panic!("a status");
    };
    assert_eq!(
        status.health,
        HealthFlag::Draining as u32 | HealthFlag::Overloaded as u32
    );
    let again = door
        .deregister(&told("operator"), || Ok(1), &drain)
        .expect("already draining");
    let Some(Event::Relabelled(row)) = again.event else {
        panic!("the unchanged row");
    };
    assert_eq!((again.seq, row.health), (reply.seq, status.health));
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_followed_veto_stays_on_the_row_until_the_new_leaders_two_clear_readings() {
    let (mut leader, mut standby) = (Replica::new(), Replica::new());
    leader.store.set_term(2);
    leader.register(facts(A));
    let cut = leader.workers.holder().checkpoint(&leader.store);
    let start = cut.at;
    let holder = standby.workers.holder();
    assert!(holder.restore_from(&standby.store, cut));
    leader.role.send_replace(Some(2));
    leader.poll_queue(Some(9)).await;

    let mut tail = Vec::new();
    leader.log.read(start, 2, &mut tail).expect("the tail");
    let [entry] = tail.as_slice() else {
        panic!("one overload event");
    };
    let event = worker_wire::member(entry).expect("a status");
    let now = time::Instant::now().into_std();
    let (epoch, change, row) = worker_wire::told_change(&event, now).expect("the status");
    let guard = standby.log.adopt(entry.at).expect("the next position");
    assert!(holder.follow_at(&standby.store, entry.at, epoch, change, row));
    assert!(guard.landed());
    drop(guard);
    assert!(!standby.overloaded(A));
    assert!(holder.checkpoint(&standby.store).rows[0].overloaded);
    assert_eq!(standby.polls(), 0);
    let mut replay = Vec::new();
    standby
        .log
        .read(start, 2, &mut replay)
        .expect("the standby's tail");
    assert_eq!(replay, tail);

    standby.engine.late.store(100, SeqCst);
    standby.store.set_term(3);
    standby.role.send_replace(Some(3));
    time::timeout(EVERY, standby.engine.asked.notified())
        .await
        .expect("the first poll started");
    standby.poll_queue(Some(0)).await;
    assert!(!standby.overloaded(A), "the new leader can use the worker");
    assert!(holder.checkpoint(&standby.store).rows[0].overloaded);
    standby.push(A, 0, time::Instant::now().into_std());
    assert!(!holder.checkpoint(&standby.store).rows[0].overloaded);
    assert!(standby.stopped().await);
    assert!(leader.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_veto_pushed_ahead_of_a_policy_rebuild_ends_with_the_thresholds_that_raised_it() {
    let mut replica = Replica::stating(OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: None,
    });
    let mut worker = facts(A);
    worker.overload.kv_usage_permille = Some(900);
    replica.register(worker);
    replica.role.send_replace(Some(1));
    replica.poll_queue(Some(0)).await;
    replica.apply_policy();
    replica.push(A, 9, time::Instant::now().into_std());
    let holder = replica.workers.holder();
    assert!(holder.checkpoint(&replica.store).rows[0].overloaded);
    assert_eq!(
        holder.state_overload_switch(&replica.store, false, &|| true),
        1
    );
    assert!(!replica.overloaded(A));
    assert!(!holder.checkpoint(&replica.store).rows[0].overloaded);
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_returning_leader_drops_a_veto_its_row_no_longer_holds() {
    let mut replica = Replica::new();
    replica.store.set_term(2);
    replica.register(facts(A));
    replica.role.send_replace(Some(2));
    replica.poll_queue(Some(9)).await;
    assert!(replica.overloaded(A));
    let holder = replica.workers.holder();
    let row = holder.read_row_under(A).expect("the worker");
    assert!(row.overloaded);

    replica.role.send_replace(None);
    let none = || Arc::from(Vec::<String>::new());
    let word = LeadWord::FREE;
    assert!(replica
        .store
        .overload_told(row.id, row.revision, None, word, none));
    assert!(
        replica.overloaded(A),
        "a followed row leaves the object alone"
    );
    replica.store.set_term(4);
    replica.role.send_replace(Some(4));
    assert!(
        comes(|| !replica.overloaded(A)).await,
        "the ended term's veto"
    );
    assert!(!holder.checkpoint(&replica.store).rows[0].overloaded);
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_veto_the_rebuilt_object_took_before_its_settle_stands() {
    let mut replica = Replica::stating(OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: None,
    });
    let mut worker = facts(A);
    worker.overload.kv_usage_permille = Some(900);
    replica.register(worker);
    replica.role.send_replace(Some(1));
    replica.poll_queue(Some(0)).await;
    let holder = replica.workers.holder();
    let row = holder.read_row_under(A).expect("the worker");
    assert!(!row.overloaded);
    let registry = replica.workers.objects().registry();
    let before = registry.get_by_url(A).expect("the object");
    // The settle asks its lead first under the new object's lock: the
    // report lands there, as one between the lay and the settle would.
    let reported = std::cell::Cell::new(false);
    let leads = || {
        if !reported.replace(true) {
            let object = registry.get_by_url(A).expect("the new object");
            assert!(!Arc::ptr_eq(&object, &before), "laid anew");
            let none = || Arc::from(Vec::<String>::new());
            let word = LeadWord::FREE;
            assert!(replica
                .store
                .overload_told(row.id, row.revision, Some(true), word, none));
            assert!(registry.set_worker_overloaded(&object, true));
        }
        true
    };
    assert_eq!(
        holder.state_overload_switch(&replica.store, false, &leads),
        1
    );
    assert!(replica.overloaded(A));
    assert!(holder.checkpoint(&replica.store).rows[0].overloaded);
    assert!(replica.stopped().await);
}

async fn comes(mut holds: impl FnMut() -> bool) -> bool {
    for _ in 0..200 {
        if holds() {
            return true;
        }
        time::sleep(Duration::from_millis(1)).await;
    }
    holds()
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_names_no_threshold_is_judged_by_its_starts() {
    let four = OverloadThresholds {
        waiting_requests: Some(4),
        ..Config::DEFAULT_WORKER_OVERLOAD
    };
    for (overload, vetoed) in [(four, true), (Config::DEFAULT_WORKER_OVERLOAD, false)] {
        let mut replica = Replica::stating(overload);
        replica.register(facts(A));
        replica.engine.waiting.store(5, SeqCst);
        replica.role.send_replace(Some(1));
        assert!(comes(|| replica.waiting(A) == Some(5)).await, "the report");
        time::sleep(Duration::from_millis(5)).await;
        assert_eq!(replica.overloaded(A), vetoed, "{overload:?}");
        assert!(replica.stopped().await, "the task ends at the stop");
    }
}

#[tokio::test(start_paused = true)]
async fn the_counts_read_a_leads_polls_and_each_verdict_that_changed() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    assert_eq!((replica.counts)(), LoadTotals::default(), "no lead yet");

    // Nine wait: over the eight of the program's default.
    replica.engine.waiting.store(9, SeqCst);
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.overloaded(A)).await);
    let led = (replica.counts)();
    assert_eq!((led.polls.polls, led.polls.rows), (1, 1));
    assert_eq!(led.overload_flips, 1, "the poll's verdict");

    replica.role.send_replace(None);
    assert!(comes(|| !replica.overloaded(A)).await);
    let behind = (replica.counts)();
    assert_eq!(behind.polls, led.polls, "the counts stand through the stop");
    assert_eq!(behind.overload_flips, 2, "the lead's end took it off");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_standby_polls_nothing() {
    let mut replica = Replica::new();
    replica.register(facts(A));

    time::sleep(EVERY * 3).await;
    assert_eq!(replica.polls(), 0, "a standby polled");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_standby_drops_a_pushed_load_record() {
    let mut replica = Replica::new();
    replica.register(facts(A));

    // Nine wait: over the eight of the program's default.
    replica.push(A, 9, time::Instant::now().into_std());
    time::sleep(EVERY).await;
    assert_eq!(replica.waiting(A), None, "a standby published a report");
    assert!(!replica.overloaded(A), "a standby wrote a verdict");
    assert!(!replica.pushes(A), "a standby marked the worker");
    assert_eq!(replica.polls(), 0, "a standby polled");
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// A load record that comes while the replica leads reaches the monitor
/// as a poll does: its report is published and judged at once, and its
/// worker, whose records are fresh, is left to its stream at the next
/// tick.
#[tokio::test(start_paused = true)]
async fn a_leader_takes_a_pushed_load_record_as_a_poll() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    assert!(
        comes(|| replica.waiting(A) == Some(0)).await,
        "the take's poll"
    );

    // Nine wait: over the eight of the program's default. The engine
    // still answers a poll with none.
    replica.push(A, 9, time::Instant::now().into_std());
    assert!(replica.overloaded(A), "the record is judged at once");
    assert!(replica.pushes(A), "the monitor took the record");
    assert!(
        comes(|| replica.waiting(A) == Some(9)).await,
        "the record's report is published"
    );

    let (polled, left) = (replica.polls(), (replica.counts)().polls.suppressed);
    time::sleep(EVERY).await;
    assert!(
        comes(|| (replica.counts)().polls.suppressed == left + 1).await,
        "the tick left the worker to its stream"
    );
    assert_eq!(
        replica.polls(),
        polled,
        "a worker of fresh records was polled"
    );
    assert_eq!(replica.waiting(A), Some(9), "the record's report stands");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_pushed_load_record_lands_behind_no_stop() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    assert!(
        comes(|| replica.waiting(A) == Some(0)).await,
        "the take's poll"
    );

    // The word turns, and a record comes at every turn the stopping
    // task yields: nine wait, over the eight of the program's default.
    replica.role.send_replace(None);
    for _ in 0..64 {
        replica.push(A, 9, time::Instant::now().into_std());
        tokio::task::yield_now().await;
    }
    time::sleep(EVERY).await;
    assert_eq!(replica.waiting(A), None, "a record landed behind the stop");
    assert!(!replica.overloaded(A), "a verdict stands behind the stop");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_load_record_inside_the_stop_is_dropped() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    assert!(
        comes(|| replica.waiting(A) == Some(0)).await,
        "the take's poll"
    );

    // The period's poll is answered late, and the lead ends while it
    // is in flight: nine wait in the record that comes at its drop,
    // over the eight of the program's default.
    replica.engine.late.store(60_000, SeqCst);
    let polled = replica.polls();
    time::sleep(EVERY).await;
    assert!(
        comes(|| replica.polls() == polled + 1).await,
        "the period's poll is in flight"
    );
    let pushed = Arc::clone(&replica.pushed);
    let registry = replica.workers.objects().registry();
    let object = registry.get_by_url(A).expect("the row's object");
    let marked = Arc::new(parking_lot::Mutex::new(None));
    let at_record = Arc::clone(&marked);
    *replica.engine.at_cut.lock() = Some(AtCut(Box::new(move || {
        let record = EngineLoad {
            waiting_requests: 9,
            ..EngineLoad::default()
        };
        Arc::clone(&pushed).push_load(&object, 0, &record, time::Instant::now().into_std());
        let state = object.runtime_state();
        *at_record.lock() = Some(state.is_some_and(|state| state.pushes_load_records()));
    })));
    replica.role.send_replace(None);
    time::sleep(EVERY).await;
    assert_eq!(replica.waiting(A), None, "a record landed inside the stop");
    assert!(!replica.overloaded(A), "a verdict stands behind the stop");
    assert_eq!(
        *marked.lock(),
        Some(false),
        "the monitor took a record inside the stop"
    );
    // The step holds the sink, and the engine holds the step.
    replica.engine.at_cut.lock().take();
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_report_filed_under_one_lead_is_published_under_no_later_one() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.register(facts(B));
    replica.register(facts(C));
    replica.role.send_replace(Some(1));
    assert!(
        comes(|| replica.waiting(A) == Some(0) && replica.waiting(B) == Some(0)).await,
        "the take's poll"
    );

    replica.push_rank(B, 1, 5, time::Instant::now().into_std());
    assert!(
        comes(|| replica.waiting(B) == Some(5)).await,
        "the window publishes B's rank 1"
    );
    assert_eq!(replica.ranks(B), vec![1], "the record's rank");
    replica.push(A, 9, time::Instant::now().into_std());
    replica.role.send_replace(None);
    assert!(
        comes(|| replica.waiting(A).is_none() && replica.waiting(B).is_none()).await,
        "the lead's end empties the snapshot"
    );
    assert!(
        !replica.pushes(A) && !replica.pushes(B),
        "an object is marked behind the lead's end"
    );

    replica.engine.late.store(60_000, SeqCst);
    let polled = replica.polls();
    replica.role.send_replace(Some(2));
    assert!(
        comes(|| replica.polls() > polled).await,
        "the take's poll is in flight"
    );
    replica.push(B, 1, time::Instant::now().into_std());
    assert!(
        comes(|| replica.waiting(B).is_some()).await,
        "the window publishes B's record"
    );
    assert_eq!(
        replica.waiting(B),
        Some(1),
        "a rank of the earlier lead is published"
    );
    assert_eq!(
        replica.waiting(A),
        None,
        "a report of the earlier lead is published"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_leader_polls_its_workers_and_publishes_their_reports() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.engine.waiting.store(3, SeqCst);
    replica.role.send_replace(Some(1));
    assert!(
        comes(|| replica.waiting(A) == Some(3)).await,
        "the term's first poll is published"
    );

    time::sleep(EVERY / 2).await;
    let polled = replica.polls();
    replica.engine.waiting.store(5, SeqCst);
    replica.register(facts(B));
    assert!(
        comes(|| replica.waiting(B) == Some(5)).await,
        "a worker that comes during the term is asked at once"
    );
    time::sleep(EVERY / 2 - Duration::from_millis(100)).await;
    assert_eq!(
        replica.polls(),
        polled + 1,
        "the worker that came is asked once inside the period, and no other"
    );
    assert_eq!(
        replica.waiting(A),
        Some(3),
        "the report of the worker that stood is left to the period's poll"
    );

    replica.engine.waiting.store(7, SeqCst);
    assert!(
        comes(|| replica.waiting(A) == Some(7) && replica.waiting(B) == Some(7)).await,
        "the period's poll comes on its beat and takes both workers"
    );
    assert_eq!(replica.polls(), polled + 3, "one poll a worker on the beat");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_row_one_gateway_alone_reaches_is_asked_for_no_load() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.register(WorkerFacts {
        reachable_from: Reachability::Gateway(GatewayId(1)),
        ..facts(B)
    });
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.waiting(A) == Some(0)).await);

    time::sleep(EVERY * 3).await;
    assert_eq!(
        replica.waiting(B),
        None,
        "the replica asked a row it cannot dial"
    );
    assert_eq!(replica.polls(), 4, "one poll a period, of the one worker");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_leads_end_stops_the_monitor_and_the_next_lead_starts_it_again() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    // Nine wait: over the eight of the program's default.
    replica.engine.waiting.store(9, SeqCst);
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.waiting(A) == Some(9)).await);
    assert!(replica.overloaded(A), "judged by the default thresholds");

    replica.role.send_replace(None);
    assert!(
        comes(|| !replica.overloaded(A)).await,
        "the verdict is taken off at the lead's end"
    );
    assert_eq!(replica.waiting(A), None, "the snapshot is published empty");
    let polled = replica.polls();
    time::sleep(EVERY * 3).await;
    assert_eq!(replica.polls(), polled, "a poll went out after the lead");

    replica.engine.waiting.store(1, SeqCst);
    replica.role.send_replace(Some(2));
    assert!(
        comes(|| replica.waiting(A) == Some(1)).await,
        "the next lead polls at once, on the one channel"
    );
    assert!(!replica.overloaded(A));

    let polled = replica.polls();
    replica.role.send_replace(Some(3));
    assert!(
        !comes(|| replica.polls() > polled).await,
        "a term's change started the monitor again"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_take_behind_a_follow_reads_no_report_of_the_lead_before() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    let mut thread = FrameLoads::of(replica.loads.clone());
    let read = |thread: &mut FrameLoads| {
        let report = thread.newest().get(A);
        report.map(WorkerLoadResponse::total_waiting_reqs)
    };
    replica.engine.waiting.store(3, SeqCst);
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.waiting(A) == Some(3)).await);
    assert_eq!(read(&mut thread), Some(3), "the lead's own report");

    replica.role.send_replace(None);
    assert!(
        comes(|| replica.waiting(A).is_none()).await,
        "the snapshot is published empty at the loss"
    );
    assert_eq!(read(&mut thread), None, "a report was read behind the loss");

    replica.engine.waiting.store(7, SeqCst);
    time::sleep(EVERY * 3).await;
    assert_eq!(read(&mut thread), None, "a follower read a report");

    let polled = replica.polls();
    replica.engine.late.store(500, SeqCst);
    replica.role.send_replace(Some(2));
    assert!(
        comes(|| replica.polls() == polled + 1).await,
        "the take's poll is out"
    );
    assert_eq!(
        read(&mut thread),
        None,
        "the take read the report of the lead before"
    );
    time::sleep(Duration::from_millis(500)).await;
    assert!(comes(|| replica.waiting(A) == Some(7)).await);
    assert_eq!(read(&mut thread), Some(7), "the take's own first report");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn the_stop_ends_the_monitor() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    // Nine wait: over the eight of the program's default.
    replica.engine.waiting.store(9, SeqCst);
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.overloaded(A)).await);

    assert!(replica.stopped().await, "the task ends at the stop");
    assert!(!replica.overloaded(A), "a verdict stands behind the stop");
    let polled = replica.polls();
    time::sleep(EVERY * 3).await;
    assert_eq!(replica.polls(), polled, "a poll went out after the stop");
}

#[tokio::test(start_paused = true)]
async fn a_word_with_no_teller_stops_the_monitor() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    // Nine wait: over the eight of the program's default.
    replica.engine.waiting.store(9, SeqCst);
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.overloaded(A)).await);

    let (gone, _) = watch::channel(None);
    drop(std::mem::replace(&mut replica.role, gone));
    time::sleep(EVERY).await;
    assert!(!replica.overloaded(A), "a verdict stands with no teller");
    let polled = replica.polls();
    time::sleep(EVERY * 3).await;
    assert_eq!(replica.polls(), polled, "a poll went out with no teller");
    assert_eq!(replica.task.len(), 1, "the task waits for the stop");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_poll_in_flight_at_the_leads_end_lands_nothing() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.waiting(A) == Some(0)).await);

    // The next poll answers a second late, with nine waiting: over the
    // eight of the program's default.
    replica.engine.waiting.store(9, SeqCst);
    replica.engine.late.store(1_000, SeqCst);
    time::sleep(EVERY).await;
    assert!(comes(|| replica.polls() == 2).await, "the next poll is out");
    replica.role.send_replace(None);
    assert!(
        comes(|| replica.waiting(A).is_none()).await,
        "the stop publishes the snapshot empty"
    );

    time::sleep(Duration::from_secs(2)).await;
    assert_eq!(replica.waiting(A), None, "the poll in flight landed");
    assert!(!replica.overloaded(A), "the poll in flight wrote a verdict");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_monitor_its_own_polls_would_keep_is_stopped_at_the_leads_end() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.register(serving(B, "n"));
    replica.engine.late.store(2_500, SeqCst);
    replica.role.send_replace(Some(1));
    assert!(
        comes(|| replica.polls() == 2).await,
        "each group's first poll is out"
    );

    replica.role.send_replace(None);
    time::sleep(Duration::from_millis(1)).await;
    let polled = replica.polls();
    time::sleep(EVERY * 4).await;
    assert_eq!(replica.polls(), polled, "a poll went out after the lead");

    replica.role.send_replace(Some(2));
    assert!(
        comes(|| replica.polls() == polled + 2).await,
        "the next lead polls each group at once"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn pushed_records_forwards_stream_connected_to_clear_verification() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.polls() == 1).await);

    let worker = replica
        .workers
        .holder()
        .registry()
        .get_by_url(A)
        .expect("worker");
    let width2 = EngineLoad {
        running_requests: 1,
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let now = time::Instant::now().into_std();
    Arc::clone(&replica.pushed).push_load(&worker, 2, &width2, now);
    replica.pushed.stream_connected(&worker);
    Arc::clone(&replica.pushed).push_load(&worker, 0, &width2, now);
    replica.pushed.monitor.flush_pushed_for_test();

    let loads = replica.loads.borrow().clone();
    let (report, _) = loads.report(A).expect("pushed report");
    assert_eq!(report.loads.len(), 2);
    assert!(report.dp_rank_count_unverified);
    assert_eq!(report.verified_dp_rank_count(), None);
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn pushed_records_forwards_stream_retired_to_withdraw_pushed_load() {
    let mut replica = Replica::new();
    replica.register(facts(A));
    replica.role.send_replace(Some(1));
    assert!(comes(|| replica.polls() == 1).await);

    let worker = replica
        .workers
        .holder()
        .registry()
        .get_by_url(A)
        .expect("worker");
    let pushed = EngineLoad {
        running_requests: 3,
        load_only: true,
        ..Default::default()
    };
    let now = time::Instant::now().into_std();
    Arc::clone(&replica.pushed).push_load(&worker, 0, &pushed, now);
    replica.pushed.monitor.flush_pushed_for_test();
    assert!(replica.loads.borrow().report(A).is_some());

    replica.pushed.stream_retired(&worker);
    assert!(
        replica.loads.borrow().report(A).is_none(),
        "PushedRecords must forward stream_retired while leading"
    );

    assert!(replica.stopped().await);
    replica.pushed.stream_retired(&worker);
}
