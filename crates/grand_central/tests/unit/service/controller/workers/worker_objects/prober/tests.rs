use std::time::{Duration, Instant};

use smg_worker::{
    connection::engine::{EngineConnector, HealthAnswer},
    health::port::{HealthSink, ProbeAnswer},
    identity::basic::Worker,
    registry::WorkerId as ObjectId,
    test_support::{ScriptedAnswers, ScriptedConnector},
    worker::{RuntimeType, WorkerStatus as ObjectStatus},
};
use tokio::{
    task::{yield_now, JoinSet},
    time,
};

use super::{super::lead::tests::lasting, *};
use crate::{
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::{replication::standby::LagWriter, workers::worker_objects::FoundDial, Config},
        elector::{ElectError, Elector},
    },
    store::{
        GatewayId, HealthPolicy, MemoryStore, Reachability, Registrant, WorkerFacts, WorkerStatus,
    },
};

const A: &str = "grpc://a:9000";
const B: &str = "grpc://b:9000";
const C: &str = "grpc://c:9000";

/// The default interval in `facts` is the shortest the object supports.
const INTERVAL: Duration = Duration::from_secs(1);

const MINUTE: Duration = Duration::from_secs(60);

/// One success makes the row ready. `failures` consecutive failures take it out of service.
fn facts(key: &str, failures: u32) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec!["m".to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        health: HealthPolicy {
            failure_threshold: failures,
            success_threshold: 1,
            check_interval_ms: 1_000,
            timeout_ms: 1_000,
            probes: true,
        },
        ..WorkerFacts::default()
    }
}

fn probed_each(key: &str, interval: Duration) -> WorkerFacts {
    let mut facts = facts(key, 1);
    facts.health.check_interval_ms = u32::try_from(interval.as_millis()).expect("a short interval");
    facts
}

fn says(healthy: bool) -> HealthAnswer {
    HealthAnswer {
        healthy,
        message: String::new(),
    }
}

/// The scripted engine answers in process under the paused runtime clock.
struct Replica {
    store: Arc<MemoryStore>,
    workers: Arc<WorkerObjects>,
    engine: Arc<ScriptedAnswers>,
    connector: Arc<ScriptedConnector>,
    elector: Elector,
    prober: Arc<Prober>,
    /// The standby's sole writer for the lag the prober reads.
    heard: LagWriter,
    role: watch::Sender<Option<u64>>,
    stop: watch::Sender<bool>,
    task: JoinSet<()>,
}

impl Replica {
    fn new() -> Result<Self, ElectError> {
        Self::over(ScriptedAnswers::answering_health(Ok(says(true))))
    }

    /// Start the prober before taking the lease.
    fn over(engine: ScriptedAnswers) -> Result<Self, ElectError> {
        let store = Arc::new(MemoryStore::new());
        let engine = Arc::new(engine);
        let connector = Arc::new(
            ScriptedConnector::default().with_engine(RuntimeType::default(), Arc::clone(&engine)),
        );
        let dials: Arc<dyn EngineConnector> = connector.clone();
        let workers = Arc::new(WorkerObjects::with_connector(
            Arc::clone(&store),
            dials,
            Config::DEFAULT_WORKER_OVERLOAD,
            FoundDial::default(),
        ));
        let elector = Elector::alone("replica", lasting())?;
        let (heard, lag) = Lag::new(INTERVAL);
        let prober = Arc::new(Prober::new(Arc::clone(&workers), elector.fence(), lag));
        let (role, led) = watch::channel(None);
        let (stop, stopped) = watch::channel(false);
        let mut task = JoinSet::new();
        task.spawn({
            let prober = Arc::clone(&prober);
            async move { prober.run(stopped, led).await }
        });
        Ok(Self {
            store,
            workers,
            engine,
            connector,
            elector,
            prober,
            heard,
            role,
            stop,
            task,
        })
    }

    /// For the standby restore, the test marks each row ready and sets its admission time.
    fn restored_from(&self, told: &Self, admitted: impl Fn(&str) -> Instant) -> bool {
        let mut cut = told.workers.holder().checkpoint(&told.store);
        for row in &mut cut.rows {
            row.status = WorkerStatus::Ready;
            row.admitted_at = admitted(&row.facts.key);
        }
        self.workers.holder().restore_from(&self.store, cut)
    }

    fn register(&self, facts: WorkerFacts) -> WorkerId {
        let holder = self.workers.holder();
        let written = holder.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    fn take(&mut self) -> Result<u64, ElectError> {
        self.elector.tick(Instant::now())?;
        Ok(self.elector.fence().term())
    }

    /// Publish the term after the take, as the service does.
    fn lead(&mut self) -> Result<u64, ElectError> {
        let term = self.take()?;
        self.role.send_replace(Some(term));
        Ok(term)
    }

    fn status(&self, row: WorkerId) -> Option<WorkerStatus> {
        self.workers
            .holder()
            .told_row(&self.store, row)
            .map(|row| row.status)
    }

    fn object(&self, row: WorkerId) -> Option<(ObjectId, Arc<dyn Worker>)> {
        let holder = self.workers.holder();
        let id = holder.object(row)?;
        let worker = holder.registry().get(&id)?;
        Some((id, worker))
    }

    fn object_status(&self, row: WorkerId) -> Option<ObjectStatus> {
        self.object(row).map(|(_, worker)| worker.status())
    }

    fn judged(
        &self,
        adapter: &HealthAdapter<Members>,
        row: WorkerId,
        passed: bool,
    ) -> Option<ProbeAnswer> {
        let (id, worker) = self.object(row)?;
        Some(adapter.probe_outcome(&id, passed, worker.revision(), worker.status()))
    }

    /// Probe totals by worker type, failures then successes.
    fn counted(&self, worker_type: WorkerType) -> [u64; 2] {
        (self.prober.counts())().counts[ProbeTotals::slot(worker_type)]
    }

    async fn stopped(mut self) -> bool {
        self.stop.send_replace(true);
        matches!(self.task.join_next().await, Some(Ok(())))
    }
}

/// Give tasks a bounded number of turns without advancing the paused clock.
async fn comes(mut holds: impl FnMut() -> bool) -> bool {
    for _ in 0..64 {
        if holds() {
            return true;
        }
        yield_now().await;
    }
    holds()
}

#[tokio::test(start_paused = true)]
async fn a_leaders_probe_readies_a_pending_row() {
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let row = replica.register(facts(A, 1));
    assert_eq!(replica.status(row), Some(WorkerStatus::Pending));

    assert!(
        comes(|| replica.status(row) == Some(WorkerStatus::Ready)).await,
        "the row's first passed probe readies it"
    );
    assert_eq!(replica.object_status(row), Some(ObjectStatus::Ready));
    assert_eq!(replica.connector.connects(), 1);
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_failed_probe_moves_the_row_by_its_policys_threshold() {
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let row = replica.register(facts(A, 3));
    assert!(comes(|| replica.status(row) == Some(WorkerStatus::Ready)).await);

    replica.engine.set_health(Ok(says(false)));
    time::sleep(INTERVAL * 2 + INTERVAL / 2).await;
    assert_eq!(
        replica.status(row),
        Some(WorkerStatus::Ready),
        "two failed probes under a threshold of three"
    );
    time::sleep(INTERVAL).await;
    assert_eq!(replica.status(row), Some(WorkerStatus::NotReady));
    assert_eq!(replica.object_status(row), Some(ObjectStatus::NotReady));
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_failed_row_is_probed_in_place_and_returns_when_its_engine_answers() {
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let row = replica.register(facts(A, 1));
    assert!(comes(|| replica.status(row) == Some(WorkerStatus::Ready)).await);

    // One failed probe takes the row out, and three more fail it.
    replica.engine.set_health(Ok(says(false)));
    time::sleep(INTERVAL * 4 + INTERVAL / 2).await;
    assert_eq!(replica.status(row), Some(WorkerStatus::Failed));
    assert!(
        replica.object(row).is_some(),
        "the failed row keeps its object"
    );

    replica.engine.set_health(Ok(says(true)));
    time::sleep(INTERVAL).await;
    assert_eq!(replica.status(row), Some(WorkerStatus::Ready));
    assert_eq!(replica.object_status(row), Some(ObjectStatus::Ready));
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_standby_probes_nothing() {
    let replica = Replica::new().expect("a replica");
    let row = replica.register(facts(A, 1));

    time::sleep(INTERVAL * 3).await;
    assert_eq!(replica.connector.connects(), 0, "a standby dialed");
    assert_eq!(replica.status(row), Some(WorkerStatus::Pending));
    assert_eq!(
        (replica.prober.counts())(),
        ProbeTotals::default(),
        "a standby counted a probe"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// Count once per completed probe with a registered object, as in the worker crate's series.
#[tokio::test(start_paused = true)]
async fn a_probe_counts_under_its_objects_type_and_its_result() {
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let regular = replica.register(facts(A, 3));
    let decode = replica.register(WorkerFacts {
        role: Role::Decode,
        ..facts(B, 3)
    });
    let ready = |row| replica.status(row) == Some(WorkerStatus::Ready);
    assert!(comes(|| ready(regular) && ready(decode)).await);
    assert_eq!(replica.counted(WorkerType::Regular), [0, 1]);
    assert_eq!(replica.counted(WorkerType::Decode), [0, 1]);
    assert_eq!(replica.counted(WorkerType::Prefill), [0, 0]);

    replica.engine.set_health(Ok(says(false)));
    time::sleep(INTERVAL + INTERVAL / 2).await;
    assert_eq!(replica.counted(WorkerType::Regular), [1, 1]);
    assert_eq!(replica.counted(WorkerType::Decode), [1, 1]);
    assert_eq!(
        replica.counted(WorkerType::Prefill),
        [0, 0],
        "a type with no object counts nothing"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// Counting precedes the sink's verdict, so even a stale result can count.
#[tokio::test(start_paused = true)]
async fn an_outcome_behind_its_terms_end_is_counted() {
    let mut replica = Replica::new().expect("a replica");
    let row = replica.register(facts(A, 1));
    let term = replica.take().expect("a term");
    // Use a separate role channel so the replica's loop stays idle during manual outcomes.
    let (word, led) = watch::channel(Some(term));
    let lead: Arc<dyn Lead> = Arc::new(ElectedLead::new(replica.elector.fence(), led));
    let sink = replica.prober.counted(lead, term);
    let (id, worker) = replica.object(row).expect("the row's object");

    word.send_replace(None);
    assert_eq!(
        sink.probe_outcome(&id, false, worker.revision(), worker.status()),
        ProbeAnswer::Stale
    );
    assert_eq!(replica.status(row), Some(WorkerStatus::Pending));
    assert_eq!(
        replica.counted(WorkerType::Regular),
        [1, 0],
        "a stale outcome counts"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// A pending row registered between terms is due immediately in the next term.
#[tokio::test(start_paused = true)]
async fn a_terms_end_stops_the_probes_and_the_next_term_starts_them() {
    let mut replica = Replica::new().expect("a replica");
    let first = replica.lead().expect("the first term");
    let a = replica.register(facts(A, 1));
    assert!(comes(|| replica.status(a) == Some(WorkerStatus::Ready)).await);

    assert!(replica.elector.release().expect("a release"));
    replica.role.send_replace(None);
    time::sleep(INTERVAL).await;
    let b = replica.register(facts(B, 1));
    time::sleep(INTERVAL * 3).await;
    assert_eq!(
        replica.connector.connects(),
        1,
        "a row was dialed after the term's end"
    );
    assert_eq!(replica.status(b), Some(WorkerStatus::Pending));

    let second = replica.lead().expect("the second term");
    assert!(second > first);
    assert!(
        comes(|| replica.status(b) == Some(WorkerStatus::Ready)).await,
        "the next term's loop probes the row and writes under its term"
    );

    // A direct term change must start a new loop even without an intervening `None`.
    assert!(replica.elector.release().expect("a release"));
    assert!(replica.lead().expect("the third term") > second);
    let c = replica.register(facts(C, 1));
    assert!(
        comes(|| replica.status(c) == Some(WorkerStatus::Ready)).await,
        "a word that names another term starts that term's loop"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// Once the role or fence ends the term, a late result must leave status and revision unchanged.
#[tokio::test(start_paused = true)]
async fn an_outcome_behind_its_terms_end_is_not_written() {
    let mut replica = Replica::new().expect("a replica");
    let row = replica.register(facts(A, 1));
    let term = replica.take().expect("a term");
    let (word, led) = watch::channel(Some(term));
    let lead: Arc<dyn Lead> = Arc::new(ElectedLead::new(replica.elector.fence(), led));
    let adapter = replica.prober.adapter(lead, term);

    assert_eq!(
        replica.judged(&adapter, row, true),
        Some(ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready
        }),
        "under its term the adapter writes"
    );
    let stood = replica
        .workers
        .holder()
        .told_row(&replica.store, row)
        .expect("the row");
    let stands = |replica: &Replica| {
        let told = replica.store.told_status(row, stood.revision);
        told == Some(stood.status)
    };

    word.send_replace(None);
    assert_eq!(
        replica.judged(&adapter, row, false),
        Some(ProbeAnswer::Stale)
    );
    assert!(stands(&replica), "an outcome behind the word's turn");

    word.send_replace(Some(term));
    assert!(replica.elector.release().expect("a release"));
    assert_eq!(
        replica.judged(&adapter, row, false),
        Some(ProbeAnswer::Stale)
    );
    assert!(stands(&replica), "an outcome behind the fence's close");
    assert!(replica.stopped().await, "the task ends at the stop");
}

#[tokio::test(start_paused = true)]
async fn a_row_whose_policy_turns_probes_off_is_not_probed() {
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let mut unprobed = facts(A, 1);
    unprobed.health.probes = false;
    let off = replica.register(unprobed);
    let on = replica.register(facts(B, 1));

    time::sleep(INTERVAL * 3).await;
    assert_eq!(
        replica.status(on),
        Some(WorkerStatus::Ready),
        "the row beside it is probed"
    );
    assert_eq!(replica.connector.connects(), 1, "one row was dialed");
    assert_eq!(replica.status(off), Some(WorkerStatus::Pending));
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// A gateway-only row stays unchecked by the replica even when its policy enables probes.
#[tokio::test(start_paused = true)]
async fn a_row_one_gateway_alone_reaches_is_not_probed() {
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let local = replica.register(WorkerFacts {
        reachable_from: Reachability::Gateway(GatewayId(1)),
        ..facts(A, 1)
    });
    let dialed = replica.register(facts(B, 1));

    time::sleep(INTERVAL * 3).await;
    assert_eq!(
        replica.status(dialed),
        Some(WorkerStatus::Ready),
        "the row beside it is probed"
    );
    assert_eq!(replica.connector.connects(), 1, "one row was dialed");
    assert_eq!(replica.status(local), Some(WorkerStatus::Pending));
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// Probe the replacement immediately and judge the result under the new revision.
#[tokio::test(start_paused = true)]
async fn a_replaced_object_is_probed_in_the_place_of_the_old_one() {
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let row = replica.register(facts(A, 1));
    assert!(comes(|| replica.status(row) == Some(WorkerStatus::Ready)).await);
    let (place, old) = replica.object(row).expect("the row's object");

    replica.engine.set_health(Ok(says(false)));
    let mut moved = facts(A, 1);
    moved.labels.insert("pool".to_owned(), "b".to_owned());
    assert_eq!(replica.register(moved), row, "the same row, other facts");
    assert!(
        comes(|| replica.status(row) == Some(WorkerStatus::NotReady)).await,
        "the new object's probe is judged"
    );
    let (stands, new) = replica.object(row).expect("the row's object");
    assert_eq!(stands, place, "the replacement keeps its place");
    assert!(!Arc::ptr_eq(&old, &new), "another object stands there");
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// The service expects the task to outlive the probe loop until shutdown.
#[tokio::test(start_paused = true)]
async fn a_closed_word_ends_the_probes_and_the_task_stays_until_the_stop() {
    for leads in [true, false] {
        let mut replica = Replica::new().expect("a replica");
        if leads {
            replica.lead().expect("a term");
            let a = replica.register(facts(A, 1));
            assert!(comes(|| replica.status(a) == Some(WorkerStatus::Ready)).await);
        }

        let (gone, _) = watch::channel(None);
        drop(std::mem::replace(&mut replica.role, gone));
        time::sleep(INTERVAL).await;
        let b = replica.register(facts(B, 1));
        let early = time::timeout(INTERVAL * 3, replica.task.join_next()).await;
        assert!(early.is_err(), "the task ended before the stop");
        assert_eq!(
            replica.connector.connects(),
            usize::from(leads),
            "a row was dialed behind the closed word"
        );
        assert_eq!(replica.status(b), Some(WorkerStatus::Pending));
        assert!(replica.stopped().await, "the task ends at the stop");
    }
}

fn ready(replica: &Replica, row: WorkerId) -> bool {
    replica.status(row) == Some(WorkerStatus::Ready)
}

/// Forgetting lag before seeding must preserve the last frame time for scheduling.
#[tokio::test(start_paused = true)]
async fn a_take_probes_at_once_a_row_whose_point_found_no_loop_and_each_other_at_its_next() {
    let start = clock();
    let at = |secs| start + Duration::from_secs(secs);
    let leader = Replica::new().expect("a leader");
    let mut replica = Replica::new().expect("a replica");
    let missed = leader.register(probed_each(A, MINUTE));
    let served = leader.register(probed_each(B, MINUTE));
    // A's points stand at 38 s and 98 s, B's at 10 s and 70 s.
    let admitted = |key: &str| if key == A { at(38) } else { at(10) };
    assert!(replica.restored_from(&leader, admitted));
    replica.engine.set_health(Ok(says(false)));

    time::sleep(Duration::from_secs(100)).await;
    assert_eq!(replica.connector.connects(), 0, "a standby dialed");
    replica.heard.of_one_take();
    replica.heard.applied(at(97));
    replica.heard.forget();
    replica.lead().expect("a term");

    assert!(
        comes(|| replica.status(missed) == Some(WorkerStatus::NotReady)).await,
        "the row whose point fell behind its leader's last frame is probed at the take"
    );
    assert!(ready(&replica, served));
    time::sleep(Duration::from_secs(29)).await;
    assert!(
        ready(&replica, served),
        "a row whose last point was served is probed ahead of its next point"
    );
    time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        replica.status(served),
        Some(WorkerStatus::NotReady),
        "a row is probed at its next point, 30 s behind the take"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// With no intervening leader heard, only the 60 s row missed a point between terms.
#[tokio::test(start_paused = true)]
async fn a_replica_that_leads_again_reads_the_grid_from_its_last_loops_end() {
    let mut replica = Replica::new().expect("a replica");
    let first = replica.lead().expect("the first term");
    let minute = replica.register(probed_each(A, MINUTE));
    let longer = replica.register(probed_each(B, Duration::from_secs(110)));
    assert!(comes(|| ready(&replica, minute) && ready(&replica, longer)).await);

    time::sleep(Duration::from_secs(50)).await;
    assert!(replica.elector.release().expect("a release"));
    replica.role.send_replace(None);
    replica.engine.set_health(Ok(says(false)));
    time::sleep(Duration::from_secs(50)).await;
    assert!(
        ready(&replica, minute) && ready(&replica, longer),
        "a row was probed behind the term's end"
    );

    assert!(replica.lead().expect("the second term") > first);
    assert!(
        comes(|| replica.status(minute) == Some(WorkerStatus::NotReady)).await,
        "the row whose point fell between the two terms is probed at the take"
    );
    assert!(ready(&replica, longer));
    time::sleep(Duration::from_secs(9)).await;
    assert!(
        ready(&replica, longer),
        "a row with no point between the terms is probed ahead of its next point"
    );
    time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        replica.status(longer),
        Some(WorkerStatus::NotReady),
        "a row is probed at its next point, 10 s behind the take"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// With no known prior loop, the ready row waits 60 s even though its next point is 58 s away.
#[tokio::test(start_paused = true)]
async fn a_first_take_that_heard_no_leader_probes_a_ready_row_one_interval_out() {
    let start = clock();
    let leader = Replica::new().expect("a leader");
    let mut replica = Replica::new().expect("a replica");
    let row = leader.register(probed_each(A, MINUTE));
    // The row's points stand at 38 s, 98 s and 158 s.
    assert!(replica.restored_from(&leader, |_| start + Duration::from_secs(38)));
    replica.engine.set_health(Ok(says(false)));
    time::sleep(Duration::from_secs(100)).await;
    replica.lead().expect("a term");

    time::sleep(Duration::from_secs(59)).await;
    assert!(
        ready(&replica, row),
        "a replica that knows of no loop before its own read the row's grid"
    );
    time::sleep(Duration::from_secs(2)).await;
    assert_eq!(replica.status(row), Some(WorkerStatus::NotReady));
    assert!(replica.stopped().await, "the task ends at the stop");
}

const ENGINE_ID: &str = "kv_engine_id";

/// On takeover, only gRPC prefill or decode workers with a KV connector need an ID refresh.
/// A standby inherits the ID from the row. Confirmation is local, and the engine may restart.
fn kv_worker(key: &str, engine_id: &str) -> WorkerFacts {
    let mut facts = facts(key, 1);
    facts.role = Role::Prefill;
    let labels = [("kv_connector", "Custom"), (ENGINE_ID, engine_id)];
    let owned = |(name, value): (&str, &str)| (name.to_owned(), value.to_owned());
    facts.labels = labels.into_iter().map(owned).collect();
    facts
}

/// The first passing probe of this ready KV worker must try to refresh the ID on takeover.
#[tokio::test(start_paused = true)]
async fn a_take_reads_again_the_engine_id_a_kv_workers_row_states() {
    let leader = Replica::new().expect("a leader");
    let engine = ScriptedAnswers::reporting(Ok(&[(ENGINE_ID, "engine-2")]));
    engine.set_health(Ok(says(true)));
    let mut replica = Replica::over(engine).expect("a replica");
    let row = leader.register(kv_worker(A, "engine-1"));
    let mut single = kv_worker(B, "engine-1");
    single.role = Role::Single;
    // A row off gRPC states no probes: no case here dials over HTTP.
    let mut off_grpc = kv_worker("http://d:9000", "engine-1");
    off_grpc.wire_modes = WireModes::HTTP;
    off_grpc.health.probes = false;
    let mut names_none = kv_worker(C, "engine-1");
    names_none.labels.remove("kv_connector");
    let owed_none = [single, off_grpc, names_none].map(|facts| leader.register(facts));
    let start = clock();
    assert!(replica.restored_from(&leader, |_| start));
    let built_with = |replica: &Replica| {
        let (_, worker) = replica.object(row)?;
        worker.metadata().spec.kv_engine_id.clone()
    };
    assert_eq!(built_with(&replica).as_deref(), Some("engine-1"));

    replica.lead().expect("a term");
    time::sleep(INTERVAL + INTERVAL / 2).await;
    assert_eq!(
        built_with(&replica).as_deref(),
        Some("engine-2"),
        "the new leader read the engine again"
    );
    assert_eq!(replica.status(row), Some(WorkerStatus::Ready));
    for other in owed_none {
        let confirmed = replica
            .object(other)
            .map(|(_, worker)| worker.kv_engine_id_confirmed());
        assert_eq!(
            confirmed,
            Some(true),
            "a row that misses a test is owed no read"
        );
    }
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// With a nonzero interval, the row is due now if its last grid point is at or after `served`.
#[test]
fn a_rows_first_probe_waits_for_its_next_point_or_is_due_where_its_last_found_no_loop() {
    let start = Instant::now();
    let at = |millis| start + Duration::from_millis(millis);
    let wait = |millis| Some(Duration::from_millis(millis));
    // Admitted at 50 s: the row's points stand at 110 s and 170 s.
    let due = |now, served| first_due(at(now), at(served), at(50_000), MINUTE);
    assert_eq!(due(150_000, 120_000), wait(20_000), "a point a loop served");
    assert_eq!(due(150_000, 110_001), wait(20_000));
    assert_eq!(due(150_000, 110_000), wait(0), "a point at that instant");
    assert_eq!(
        due(150_000, 109_999),
        wait(0),
        "a point behind that instant"
    );
    assert_eq!(due(170_000, 169_000), wait(0), "a point that falls now");
    assert_eq!(due(80_000, 40_000), wait(0), "a row admitted behind it");
    assert_eq!(
        due(40_000, 30_000),
        wait(0),
        "a row admitted ahead of the clock"
    );
    assert_eq!(
        first_due(at(150_000), at(120_000), at(50_000), Duration::ZERO),
        None
    );
}

/// Stagger admissions by one second so each missed second accounts for one row.
#[test]
fn three_seconds_with_no_loop_make_up_one_row_in_twenty_of_a_minutes_grid() {
    let start = Instant::now();
    let at = |millis| start + Duration::from_millis(millis);
    let (now, served) = (at(600_000), at(597_000));
    let at_once = |second: &u64| {
        let admitted = at(second * 1_000 + 500);
        first_due(now, served, admitted, MINUTE) == Some(Duration::ZERO)
    };
    assert_eq!((0..60).filter(at_once).count(), 3);
}

/// Initial admission readies on the first pass; recovery from NotReady still needs `success_threshold`.
#[tokio::test(start_paused = true)]
async fn a_default_policy_pending_row_readies_on_its_first_pass_while_recovery_keeps_its_threshold()
{
    let mut replica = Replica::new().expect("a replica");
    replica.lead().expect("a term");
    let stated = WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        models: vec!["m".to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        health: HealthPolicy::default(),
        ..WorkerFacts::default()
    };
    let row = replica.register(stated);
    assert_eq!(replica.status(row), Some(WorkerStatus::Pending));

    assert!(
        comes(|| replica.status(row) == Some(WorkerStatus::Ready)).await,
        "a default-policy pending row readies on its first passing probe without waiting 60 s"
    );
    assert_eq!(replica.counted(WorkerType::Regular), [0, 1]);

    replica.engine.set_health(Ok(says(false)));
    time::sleep(MINUTE * 3 + Duration::from_secs(1)).await;
    assert_eq!(replica.status(row), Some(WorkerStatus::NotReady));

    replica.engine.set_health(Ok(says(true)));
    time::sleep(MINUTE).await;
    assert_eq!(
        replica.status(row),
        Some(WorkerStatus::NotReady),
        "first passing probe of a demoted worker is short of success_threshold"
    );
    time::sleep(Duration::from_secs(5)).await;
    assert_eq!(replica.status(row), Some(WorkerStatus::Ready));
    assert!(replica.stopped().await, "the task ends at the stop");
}
