use std::time::{Duration, Instant};

use smg_worker::{
    common_proto::EngineLoad,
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
    worker_host::{load_monitor, WindowSource},
};

const A: &str = "grpc://a:9000";
const B: &str = "grpc://b:9000";
const C: &str = "grpc://c:9000";

/// The check interval of every row here, the shortest an object counts.
const INTERVAL: Duration = Duration::from_secs(1);

/// The check interval of a row whose grid a case reads.
const MINUTE: Duration = Duration::from_secs(60);

/// A row of a gRPC worker under `key`: probed once an interval, readied
/// by one passed probe and taken out by `failures` failed ones.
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

/// [`facts`] of a row probed once in `interval` and taken out by one failed
/// probe.
fn probed_each(key: &str, interval: Duration) -> WorkerFacts {
    let mut facts = facts(key, 1);
    facts.health.check_interval_ms = u32::try_from(interval.as_millis()).expect("a short interval");
    facts
}

/// What the engine answers a health call.
fn says(healthy: bool) -> HealthAnswer {
    HealthAnswer {
        healthy,
        message: String::new(),
    }
}

/// A replica: its store, its worker objects over one engine the case
/// scripts, its election of one, the role's word and its prober's task.
/// No socket and no clock of the host: the engine answers in process.
struct Replica {
    store: Arc<MemoryStore>,
    workers: Arc<WorkerObjects>,
    engine: Arc<ScriptedAnswers>,
    connector: Arc<ScriptedConnector>,
    elector: Elector,
    prober: Arc<Prober>,
    /// The one writer of the lag the prober reads, as the replica's standby
    /// holds it.
    heard: LagWriter,
    role: watch::Sender<Option<u64>>,
    stop: watch::Sender<bool>,
    task: JoinSet<()>,
}

impl Replica {
    /// A replica that does not lead yet, its engine healthy and its
    /// prober's task started.
    fn new() -> Result<Self, ElectError> {
        Self::over(ScriptedAnswers::answering_health(Ok(says(true))))
    }

    /// A replica that does not lead yet over `engine`, its prober's task
    /// started.
    fn over(engine: ScriptedAnswers) -> Result<Self, ElectError> {
        let store = Arc::new(MemoryStore::new());
        let engine = Arc::new(engine);
        let connector = Arc::new(
            ScriptedConnector::default()
                .with_engine(RuntimeType::default(), Arc::clone(&engine))
                .with_engine(RuntimeType::Sglang, Arc::clone(&engine)),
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

    /// Lays the rows of `told`, another replica, as a standby holds them
    /// behind its leader's snapshot: each ready, and admitted at the
    /// instant `admitted` says of its key.
    fn restored_from(&self, told: &Self, admitted: impl Fn(&str) -> Instant) -> bool {
        let mut cut = told.workers.holder().checkpoint(&told.store);
        for row in &mut cut.rows {
            row.status = WorkerStatus::Ready;
            row.admitted_at = admitted(&row.facts.key);
        }
        self.workers.holder().restore_from(&self.store, cut)
    }

    /// Writes the row of `facts` through the holder, as a registration
    /// call does.
    fn register(&self, facts: WorkerFacts) -> WorkerId {
        let holder = self.workers.holder();
        let written = holder.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    /// Takes the lease: the term the fence opens under.
    fn take(&mut self) -> Result<u64, ElectError> {
        self.elector.tick(Instant::now())?;
        Ok(self.elector.fence().term())
    }

    /// Takes the lease and tells its term, as the serve's teller does
    /// at the step behind a take.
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

    /// The object of `row` with its id in the registry.
    fn object(&self, row: WorkerId) -> Option<(ObjectId, Arc<dyn Worker>)> {
        let holder = self.workers.holder();
        let id = holder.object(row)?;
        let worker = holder.registry().get(&id)?;
        Some((id, worker))
    }

    fn object_status(&self, row: WorkerId) -> Option<ObjectStatus> {
        self.object(row).map(|(_, worker)| worker.status())
    }

    /// One outcome through `adapter`, as a loop says it of the object of
    /// `row` as it stands.
    fn judged(
        &self,
        adapter: &HealthAdapter<Members>,
        row: WorkerId,
        passed: bool,
    ) -> Option<ProbeAnswer> {
        let (id, worker) = self.object(row)?;
        Some(adapter.probe_outcome(&id, passed, worker.revision(), worker.status()))
    }

    /// The probes counted under `worker_type`, as the prober's reader
    /// gives them: failed, then passed.
    fn counted(&self, worker_type: WorkerType) -> [u64; 2] {
        (self.prober.counts())().counts[ProbeTotals::slot(worker_type)]
    }

    /// Tells the stop: whether the prober's task ended clean.
    async fn stopped(mut self) -> bool {
        self.stop.send_replace(true);
        matches!(self.task.join_next().await, Some(Ok(())))
    }
}

/// Lets the replica's tasks run, the clock standing still, until
/// `holds`: whether it came to hold.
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

/// A ready row leaves by its policy's count of failed probes, one an
/// interval, and not before.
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

/// A probe removes no row and gives up on none: a row that failed keeps
/// its probes and returns by the first one its engine passes.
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

/// A replica that does not lead dials no engine for its health.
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

/// Each completed probe counts once, under the worker type of the object
/// probed and by its result, as the worker crate's own series counts it.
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

/// An outcome that comes back behind its term's end is counted and not
/// written: the worker crate counts a probe whatever its sink answers.
#[tokio::test(start_paused = true)]
async fn an_outcome_behind_its_terms_end_is_counted() {
    let mut replica = Replica::new().expect("a replica");
    let row = replica.register(facts(A, 1));
    let term = replica.take().expect("a term");
    // The term's sink with a word of the case's own: the replica's word
    // names no term, so no loop probes beside the outcome below.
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

/// A row that arrives while nobody leads here waits for the next term,
/// whose loop probes it at once and writes under that term. A word that
/// goes from one term to the next is another lead.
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

    // A release and the take behind it, told as one: the word goes
    // from the last term to the next, and none between them says that
    // nobody leads here.
    assert!(replica.elector.release().expect("a release"));
    assert!(replica.lead().expect("the third term") > second);
    let c = replica.register(facts(C, 1));
    assert!(
        comes(|| replica.status(c) == Some(WorkerStatus::Ready)).await,
        "a word that names another term starts that term's loop"
    );
    assert!(replica.stopped().await, "the task ends at the stop");
}

/// The term ends by the role's word, and by the fence where the word
/// still stands: an outcome behind either leaves the row's status and
/// revision as they were.
#[tokio::test(start_paused = true)]
async fn an_outcome_behind_its_terms_end_is_not_written() {
    let mut replica = Replica::new().expect("a replica");
    let row = replica.register(facts(A, 1));
    let term = replica.take().expect("a term");
    // The term's adapter with a word of the case's own: the replica's
    // word names no term, so no loop probes beside the outcomes below.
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
async fn an_early_window_keeps_the_revision_an_unchecked_registration_connects() {
    use std::num::NonZeroU32;

    let mut replica = Replica::new().expect("a replica");
    let mut unchecked = facts(A, 1);
    unchecked.health.probes = false;
    let id = replica.register(unchecked);
    let holder = replica.workers.holder();
    let row = || holder.read_row(id).expect("registered row");
    let registered = row();
    let (object, worker) = replica.object(id).expect("worker");
    let state = worker.runtime_state().expect("runtime");
    let term = replica.lead().expect("a term");
    assert!(comes(|| state.reads_engine_window()).await);

    state.report_window_for_test(NonZeroU32::new(4).expect("positive"));
    holder
        .publish_window(&replica.store, &object, worker.revision(), term)
        .expect("current worker");
    assert_eq!(row().revision, registered.revision);
    holder.connect_row(&replica.store, id, registered.revision);
    assert_eq!(row().status, WorkerStatus::Ready);
    assert!(comes(|| row().facts.max_running == Some(4)).await);
    assert_eq!(row().revision, registered.revision + 1);
    assert_eq!(replica.counted(WorkerType::Regular), [0, 0]);
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn an_unchecked_ready_worker_supplies_a_window_without_a_health_verdict() {
    use std::num::NonZeroU32;

    let engine = ScriptedAnswers::reporting(Ok(&[("max_num_seqs", "12")]));
    engine.set_health(Ok(says(false)));
    let mut replica = Replica::over(engine).expect("a replica");
    let mut unchecked = facts(A, 1);
    unchecked.health.probes = false;
    let id = replica.register(unchecked);
    let holder = replica.workers.holder();
    let row = || holder.read_row(id).expect("the row");
    holder.connect_row(&replica.store, id, row().revision);
    assert_eq!(row().status, WorkerStatus::Ready);
    let term = replica.lead().expect("a term");
    assert!(comes(|| row().facts.max_running == Some(12)).await);
    let (_, worker) = replica.object(id).expect("worker");
    let state = worker.runtime_state().expect("runtime");
    state.report_window_for_test(NonZeroU32::new(8).expect("positive"));
    let mut changed = row().facts;
    changed.labels.insert("tier".into(), "fast".into());
    holder
        .upsert_under(
            &replica.store,
            changed,
            Registrant::Control,
            Some(term),
            WindowSource::Engine,
        )
        .expect("same worker with a new label");
    assert!(comes(|| row().facts.max_running == Some(8)).await);
    assert_eq!(replica.counted(WorkerType::Regular), [0, 0]);
    assert_eq!(row().status, WorkerStatus::Ready);
    assert!(replica.stopped().await);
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

/// A row one gateway alone reaches is not the replica's to dial: its
/// object stands unchecked, so the loop sends it no probe and no
/// verdict moves its row, whatever its policy says.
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

/// A row whose facts move has its object replaced in its place. The
/// loop probes the new object at once, with no interval passed, and
/// its outcome is judged under the row's new revision.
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

/// With the word's teller gone nothing leads here: a loop that runs
/// ends, and the task stays until the stop, as the serve expects of
/// each of its tasks.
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

/// Whether `row` stands ready at `replica`.
fn ready(replica: &Replica, row: WorkerId) -> bool {
    replica.status(row) == Some(WorkerStatus::Ready)
}

/// A standby's take keeps each row's probe times. The standby heard its
/// leader's last frame 3 s ahead of its take, and that take's forget ran
/// ahead of the seed. A row whose point fell in those 3 s was probed by no
/// loop, and is probed at the take. A row whose last point its leader
/// served is probed at its next point, 30 s behind the take and not a
/// minute.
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

/// A replica that leads again under a new term reads the grid as a new
/// leader does, from its own last loop's end: it heard no leader between
/// its two terms. Its rows were admitted at its first term's start. The
/// row probed once a minute has a point between the two terms, and is
/// probed at the take. The row probed once in 110 s has none, and is
/// probed at its next point.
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

/// A replica that takes having heard no leader and led no term knows of
/// no loop before its own. It arms a row that carries a verdict one
/// interval behind the take, as before: the row's own next point, two
/// seconds sooner, is not read.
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

/// The label a row states its engine's KV transfer id under.
const ENGINE_ID: &str = "kv_engine_id";

/// [`facts`] of a KV worker: a prefill worker on gRPC that names a KV
/// connector, the kind whose engine id a health loop reads. Its row states
/// `engine_id`, as a probe's read wrote it.
fn kv_worker(key: &str, engine_id: &str) -> WorkerFacts {
    let mut facts = facts(key, 1);
    facts.role = Role::Prefill;
    let labels = [("kv_connector", "Custom"), (ENGINE_ID, engine_id)];
    let owned = |(name, value): (&str, &str)| (name.to_owned(), value.to_owned());
    facts.labels = labels.into_iter().map(owned).collect();
    facts
}

/// A replica that takes the lead reads again the engine id a KV worker's
/// row states. The worker's engine came back as another process, and its
/// last leader had not read the new id yet: the mark of that read is on no
/// wire. As a standby this replica laid the object from its row and read
/// no engine, so it holds the earlier id. Its first probe that passes
/// under its own term reads the engine, and the row is written again with
/// the id the engine reports: the object that write laid is built with it.
///
/// A row that misses one of a KV worker's three tests is owed no read by
/// the take: a single worker, one off gRPC, and one that names no KV
/// connector. No loop reads the engine id of any of the three.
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
    // The id the row's object was built with: what the row states.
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

fn engine_with_window() -> ScriptedAnswers {
    let engine = ScriptedAnswers::reporting(Ok(&[("max_running_requests", "8")]));
    engine.set_health(Ok(says(true)));
    engine
}

#[tokio::test(start_paused = true)]
async fn a_running_leader_reads_new_and_replaced_workers_but_leaves_discovery_alone() {
    let mut replica = Replica::over(engine_with_window()).expect("a replica");
    let holder = replica.workers.holder();
    let provider = Registrant::provider("discovery", A).expect("a provider");
    let mut discovered = facts(A, 1);
    discovered
        .labels
        .insert("max_num_seqs".to_owned(), "4".to_owned());
    let found = holder
        .upsert(&replica.store, discovered, provider)
        .expect("discovery")
        .id();
    let term = replica.lead().expect("a term");
    assert!(comes(|| replica.status(found) == Some(WorkerStatus::Ready)).await);
    let row = |id| holder.told_row(&replica.store, id).expect("the worker");
    assert_eq!(row(found).facts.max_running, None);
    let (_, worker) = replica.object(found).expect("the discovered worker");
    assert_eq!(worker.max_running_requests(), Some(4));

    let register = |facts, window| {
        holder
            .upsert_under(
                &replica.store,
                facts,
                Registrant::Control,
                Some(term),
                window,
            )
            .expect("registration")
            .id()
    };
    for (key, source, expected) in [
        (B, WindowSource::Engine, 8),
        (C, WindowSource::Registration, 12),
    ] {
        let mut stated = facts(key, 1);
        stated.max_running = Some(12);
        let first = register(stated, source);
        assert!(comes(|| replica.status(first) == Some(WorkerStatus::Ready)).await);
        let mut next = row(first).facts;
        assert_eq!(next.max_running, Some(expected));
        next.incarnation += 1;
        let second = register(next, WindowSource::Engine);
        assert_ne!(first, second);
        assert_eq!(row(second).facts.max_running, None);
        assert_eq!(replica.status(second), Some(WorkerStatus::Ready));
        assert!(comes(|| row(second).facts.max_running == Some(8)).await);
    }
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn publishing_the_window_does_not_skip_the_interval_between_successes() {
    let mut replica = Replica::over(engine_with_window()).expect("a replica");
    let term = replica.lead().expect("a term");
    let holder = replica.workers.holder();
    let mut registered = facts(A, 1);
    registered.health.success_threshold = 2;
    let row = holder
        .upsert_under(
            &replica.store,
            registered,
            Registrant::Control,
            Some(term),
            WindowSource::Engine,
        )
        .expect("registration")
        .id();

    assert!(comes(|| replica.counted(WorkerType::Regular) == [0, 1]).await);
    time::advance(INTERVAL / 2).await;
    assert_eq!(replica.counted(WorkerType::Regular), [0, 1]);
    let pending = holder.told_row(&replica.store, row).expect("the row");
    assert_eq!(pending.status, WorkerStatus::Pending);
    assert_eq!(pending.facts.max_running, Some(8));
    assert!(pending.facts.labels.is_empty());
    let (_, worker) = replica.object(row).expect("the worker");
    assert_eq!(worker.max_running_requests(), Some(8));

    time::advance(INTERVAL).await;
    assert!(comes(|| replica.status(row) == Some(WorkerStatus::Ready)).await);
    assert_eq!(replica.counted(WorkerType::Regular), [0, 2]);
    let ready = holder.told_row(&replica.store, row).expect("the row");
    assert_eq!(ready.revision, pending.revision);
    assert_eq!(ready.facts.max_running, Some(8));
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_new_leader_reads_pending_and_ready_workers_windows() {
    let leader = Replica::new().expect("a leader");
    let mut replica = Replica::over(engine_with_window()).expect("a replica");
    let pending = leader.register(facts(A, 1));
    let mut stale = facts(B, 1);
    stale.max_running = Some(4);
    let ready = leader.register(stale);
    let mut explicit = facts(C, 1);
    explicit.labels.insert("max_num_seqs".into(), "3".into());
    let labelled = leader.register(explicit);
    let mut snapshot = leader.workers.holder().checkpoint(&leader.store);
    for row in &mut snapshot.rows {
        if row.id == ready {
            row.status = WorkerStatus::Ready;
        }
    }
    let holder = replica.workers.holder();
    assert!(holder.restore_from(&replica.store, snapshot));
    let store = Arc::clone(&replica.store);
    let window = |id| {
        holder
            .told_row(&store, id)
            .and_then(|row| row.facts.max_running)
    };
    assert_eq!(replica.status(pending), Some(WorkerStatus::Pending));
    assert_eq!(replica.status(ready), Some(WorkerStatus::Ready));
    assert_eq!(window(pending), None);
    assert_eq!(window(ready), Some(4));

    replica.lead().expect("a term");
    assert!(comes(|| replica.status(pending) == Some(WorkerStatus::Ready)).await);
    assert_eq!(window(pending), Some(8));
    time::advance(INTERVAL + INTERVAL / 2).await;
    assert!(comes(|| window(ready) == Some(8)).await);
    assert_eq!(replica.status(ready), Some(WorkerStatus::Ready));
    assert!(comes(|| replica.status(labelled) == Some(WorkerStatus::Ready)).await);
    let (_, worker) = replica.object(labelled).expect("labelled worker");
    assert_eq!(worker.max_running_requests(), Some(3));
    assert_eq!(window(labelled), None);
    assert!(replica.stopped().await);
    assert!(leader.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_former_leader_follows_the_new_leaders_window_on_the_same_worker() {
    let mut replica = Replica::over(engine_with_window()).expect("replica");
    let id = replica.register(facts(A, 1));
    replica.lead().expect("first term");
    assert!(comes(|| ready(&replica, id)).await);
    let (_, old) = replica.object(id).expect("worker");
    let state = old.runtime_state().expect("runtime");
    assert_eq!(old.max_running_requests(), Some(8));

    assert!(replica.elector.release().expect("release"));
    replica.role.send_replace(None);
    let holder = replica.workers.holder();
    let mut snapshot = holder.checkpoint(&replica.store);
    let row = snapshot.rows.first_mut().expect("one row");
    row.revision += 1;
    row.facts.max_running = Some(3);
    assert!(holder.restore_from(&replica.store, snapshot));
    assert!(comes(|| !state.reads_engine_window()).await);
    let (_, current) = replica.object(id).expect("same worker");
    assert_eq!(current.max_running_requests(), Some(3));
    assert_eq!(old.max_running_requests(), Some(3));
    assert!(replica.stopped().await);
}

#[tokio::test(start_paused = true)]
async fn a_pending_or_failed_read_keeps_the_last_window_of_the_same_engine() {
    let malformed = [("max_running_requests", "unknown")];
    for (runtime, answer, expected) in [
        ("", Ok(&[][..]), Some(8)),
        ("", Err(tonic::Code::Unavailable), Some(8)),
        ("", Ok(&malformed[..]), Some(8)),
        ("sglang", Ok(&[][..]), Some(8)),
    ] {
        let engine = ScriptedAnswers::reporting(answer);
        engine.set_health(Ok(says(true)));
        let mut replica = Replica::over(engine).expect("a replica");
        let mut stale = facts(A, 1);
        stale.engine_kind = runtime.to_owned();
        stale.max_running = Some(8);
        let id = replica.register(stale);
        replica.lead().expect("a term");

        assert!(comes(|| replica.status(id) == Some(WorkerStatus::Ready)).await);
        let (_, worker) = replica.object(id).expect("the worker");
        assert_eq!(worker.max_running_requests(), expected);
        let holder = replica.workers.holder();
        let row = holder.told_row(&replica.store, id).expect("the row");
        assert_eq!(row.facts.max_running, expected.map(u32::from));
        assert!(row.facts.labels.is_empty());
        assert!(replica.stopped().await);
    }
}

#[tokio::test(start_paused = true)]
async fn the_last_rank_corrects_the_provisional_window_on_the_row_and_every_handle() {
    let engine =
        ScriptedAnswers::reporting(Ok(&[("max_running_requests", "2048"), ("dp_size", "2")]));
    engine.set_health(Ok(says(true)));
    let mut replica = Replica::over(engine).expect("a replica");
    let mut facts = facts(A, 1);
    facts.engine_kind = "sglang".to_owned();
    let id = replica.register(facts);
    let (_, subscribed) = replica.object(id).expect("worker on standby");
    let revision = subscribed.revision();
    replica.lead().expect("a term");
    assert!(comes(|| replica.status(id) == Some(WorkerStatus::Ready)).await);
    let holder = replica.workers.holder();
    let row = || holder.told_row(&replica.store, id).expect("a row");
    let before = row();
    assert_eq!(before.facts.max_running, Some(2048));
    let (_, worker) = replica.object(id).expect("a worker");
    assert!(Arc::ptr_eq(&subscribed, &worker));
    let monitor = load_monitor(&holder, INTERVAL);
    let push = |rank, max_running_requests| {
        let sample = EngineLoad {
            max_running_requests,
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, rank, &sample, time::Instant::now().into_std());
    };
    push(0, 2048);
    assert_eq!(worker.max_running_requests(), Some(2048));
    push(1, 1024);
    assert!(comes(|| row().facts.max_running == Some(1024)).await);
    assert_eq!(row().revision, before.revision + 1);
    assert!(row().facts.labels.is_empty());
    assert_eq!(worker.max_running_requests(), Some(1024));
    let (_, current) = replica.object(id).expect("the worker after both reports");
    assert!(Arc::ptr_eq(&subscribed, &current));
    assert_eq!(current.revision(), revision);
    assert_eq!(current.max_running_requests(), Some(1024));
    assert!(replica.stopped().await);
}

/// The grid's arithmetic, a row probed once a minute. A row waits for its
/// next point. It is due at once where its last point fell at or behind
/// the last instant a loop served, and so is a row admitted behind that
/// instant. An interval of nothing has no grid.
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

/// How many rows a change of leader probes at once: the rows whose point
/// fell while no loop served. Sixty rows probed once a minute, admitted a
/// second apart, and 3 s behind the last served instant: three of them.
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
