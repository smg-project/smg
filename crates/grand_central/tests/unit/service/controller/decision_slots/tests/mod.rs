use std::{
    collections::{BTreeSet, VecDeque},
    io, mem,
    panic::resume_unwind,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc as std_mpsc, Arc, OnceLock, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    kv_events::port::BatchOutcome,
    load::state::{one_rank_load, LoadReceiver, LoadSnapshot},
    model_card::ModelCard,
    worker::WorkerStatus as ObjStatus,
};
use tokio::{
    sync::{mpsc, watch},
    task::JoinSet,
    time::timeout,
};

use super::{
    decode_call, watched, Clock, DecideCounter, DecideStats, Deciding, DecisionCall, DecisionSlots,
    FiledBeside, FrameBlockSizes, Hand, Job, Part, Reads, Refused, LOOK_CAP, LOOK_FLOOR, PARTS,
    TERM_MARK,
};
use crate::{
    document::spec::{self, AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, Targets},
        decision_engine::Decided,
        decision_slot::DecisionSlot,
        framework::{
            admission::booked::tests::booked as booked_entries, DecisionScope, Filter, Picker,
            Scorer, TieBand,
        },
        in_process::WorkerLists,
        view::{
            self, fingerprint, Candidate, Constraints, PoolFacts, RequestFacts, Role, WireModes,
            WorkerId,
        },
        InProcess, PlaceRequest, PublishedList,
    },
    policies::{power_of_two::PowerOfTwoMetric, random::Random},
    service::{
        controller::{
            frame_loads::{self, FrameLoads},
            frame_request::FrameRequest,
            gateways::{
                tests::{GRACE, PATIENT},
                Gateways, Vetoed,
            },
            lifecycle,
            replication::{
                election::{ElectionObservation, Leadership, LeasePlace},
                journaled_at,
                standby::{self, Lag, LagWriter},
            },
            wire::{self, Checked},
            workers::{watch_workers::Feed, worker_objects::WorkerObjects},
        },
        elector::{Elector, TickOutcome, TERM_CEILING},
        proto::{self, busy::Reason, decide_answer::Answer, decision::Outcome},
        replication::Log,
    },
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    store::{
        DecodeIssue, DecodeMark, GatewayId, LeaseState, MembershipChange, MemoryStore, Registrant,
        Signals, WorkerFacts, WorkerPatch, WorkerStatus,
    },
    tracking::lease::{
        Dispatch, EventKind, EventSet, Lease, LeaseId, ReleaseReason, Said, Side, DISPATCH_TTL,
    },
    worker_host::{
        tests::{stand, stored_chain},
        KvTables, Members, Objects,
    },
};

impl DecideStats {
    pub(in crate::service::controller) fn count(&self, key: DecideCounter) -> u64 {
        let mut found = None;
        self.observe(|counter, value| {
            if counter == key {
                found = Some(value);
            }
        });
        found.expect("the scrape includes this counter")
    }

    pub(in crate::service::controller) fn set_distinct_counts(&self) {
        let all = self.busy.iter().chain([
            &self.faults,
            &self.pair_sides,
            &self.texts,
            &self.gone,
            &self.dropped_full,
            &self.dropped_gone,
            &self.outlasted,
            &self.unleased,
            &self.awaited,
            &self.again[0],
            &self.again[1],
            &self.no_member,
        ]);
        for (count, value) in all.zip(1..) {
            count.store(value, Ordering::Relaxed);
        }
        let (first, fourth) = (self.part(0), self.part(3));
        first.undialed.store(14, Ordering::Relaxed);
        fourth.undialed.store(17, Ordering::Relaxed);
        first.hashes_cut.store(20, Ordering::Relaxed);
        fourth.hashes_cut.store(22, Ordering::Relaxed);
    }
}

impl DecisionSlots {
    pub(in crate::service::controller) fn tell_unwound(&self) {
        self.told.send_replace(true);
    }
}

pub(crate) mod admitted;
mod answer_times;
mod block_sizes;
#[path = "deciders/busy.rs"]
mod busy;
mod canary_holders;
mod each_worker;
pub(crate) mod encode;
#[path = "deciders/faults.rs"]
mod faults;
mod fence;
mod gateway;
mod leases;
mod match_ratio;
#[path = "deciders/measured.rs"]
mod measured;
mod named;
mod pair;
mod records;
mod reports;
mod ring;
mod sessions;
mod trees;
#[path = "deciders/watches.rs"]
mod watches;
pub(crate) mod would_refuse;

pub(crate) const PATIENCE: Duration = Duration::from_secs(20);
pub(crate) const MODEL: &str = "model-a";
pub(crate) const GATEWAY: GatewayId = GatewayId(11);
const OTHER: GatewayId = GatewayId(12);
pub(crate) const BUDGET: Duration = Duration::from_secs(5);
const FENCED: Duration = Duration::from_secs(1_801);

pub(crate) async fn settled(mut shows: impl FnMut() -> bool) {
    let since = Instant::now();
    while !shows() {
        assert!(
            since.elapsed() < PATIENCE,
            "what the case waits for shows within a decider's look"
        );
        tokio::task::yield_now().await;
    }
}

pub(crate) enum Step {
    At(Duration),
    /// The test must send `go` after receiving `reached`.
    Hold {
        reached: std_mpsc::SyncSender<()>,
        go: std_mpsc::Receiver<()>,
    },
    Panic,
    Bomb,
}

struct Bomb;

impl Drop for Bomb {
    fn drop(&mut self) {
        panic!("the case's own panic, at a payload's drop");
    }
}

pub(crate) struct Script {
    pub(crate) taken: Instant,
    pub(crate) steps: Mutex<VecDeque<Step>>,
    pub(crate) shown: Mutex<Duration>,
    pub(crate) readers: Mutex<Vec<String>>,
}

impl Script {
    pub(crate) fn read(&self) -> Instant {
        let reader = thread::current().name().unwrap_or_default().to_owned();
        self.readers.lock().push(reader);
        let step = self.steps.lock().pop_front();
        match step {
            Some(Step::At(offset)) => *self.shown.lock() = offset,
            Some(Step::Hold { reached, go }) => {
                reached.send(()).expect("the case waits for this read");
                go.recv_timeout(PATIENCE)
                    .expect("the case lets the read go on");
            }
            Some(Step::Panic) => panic!("the case's own panic, inside a decision"),
            Some(Step::Bomb) => resume_unwind(Box::new(Bomb)),
            None => {}
        }
        self.taken + *self.shown.lock()
    }
}

pub(crate) fn holder(store: &Arc<MemoryStore>) -> Arc<Objects<Members>> {
    WorkerObjects::new(Arc::clone(store)).holder()
}

pub(crate) fn followed(
    (store, log, feed): (Arc<MemoryStore>, Arc<Log>, Feed),
) -> (
    Arc<MemoryStore>,
    Arc<Log>,
    Feed,
    Arc<Objects<Members>>,
    LoadReceiver,
) {
    let objects = holder(&store);
    (store, log, feed, objects, frame_loads::tests::silent())
}

pub(crate) type RunSide = (
    watch::Receiver<ElectionObservation>,
    watch::Receiver<bool>,
    watch::Receiver<Option<u64>>,
    Arc<Lag>,
);

pub(crate) fn unserved(standing: watch::Receiver<ElectionObservation>) -> RunSide {
    written(standing).0
}

/// Static senders keep the stop and role channels silent and open for the process lifetime.
/// The lag bound assumes a zero load poll interval.
pub(crate) fn written(standing: watch::Receiver<ElectionObservation>) -> (RunSide, LagWriter) {
    static UNTOLD: OnceLock<(watch::Sender<bool>, watch::Sender<Option<u64>>)> = OnceLock::new();
    let (stop, role) = UNTOLD.get_or_init(|| (watch::Sender::new(false), watch::Sender::new(None)));
    let (writer, lag) = Lag::new(standby::synced_within(Duration::ZERO));
    writer.of_one_take();
    ((standing, stop.subscribe(), role.subscribe(), lag), writer)
}

struct Bed {
    elector: Elector,
    standing: watch::Sender<ElectionObservation>,
    store: Arc<MemoryStore>,
    script: Arc<Script>,
    reads: Reads,
    counts: Arc<DecideStats>,
    deciders: DecisionSlots,
    workers: Vec<WorkerId>,
    loads: watch::Sender<Arc<LoadSnapshot>>,
    sender: mpsc::Sender<wire::Decided>,
    answers: mpsc::Receiver<wire::Decided>,
}

fn applied(document: &PolicySpec) -> AppliedSpec {
    AppliedSpec::validate(document).expect("the document validates")
}

pub(crate) fn preset(name: &str, generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a preset of this build");
    document.generation = generation;
    applied(&document)
}

pub(crate) fn holding_requests(generation: u64) -> AppliedSpec {
    holding_under("round_robin", generation)
}

pub(crate) fn holding_under(name: &str, generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a preset of this build");
    document.generation = generation;
    let load_limits =
        serde_json::json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    holding_with(document, load_limits, StageRegistry::builtin())
}

pub(crate) fn holding_with(
    document: PolicySpec,
    load_limits: serde_json::Value,
    catalog: StageRegistry,
) -> AppliedSpec {
    holding_at(1.0, document, load_limits, catalog)
}

pub(crate) fn holding_at(
    share: f64,
    mut document: PolicySpec,
    load_limits: serde_json::Value,
    catalog: StageRegistry,
) -> AppliedSpec {
    let written = serde_json::json!({
        "share": share,
        "load_limits": load_limits,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = catalog.holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates for a host that holds requests")
}

/// With supplied rows, a hash index with boundaries at every block up to the view's limit lets
/// decisions read and write the sent-prefix record. The preset's tree index bypasses that record
/// for supplied rows.
pub(crate) fn keyed_cache_aware(generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a preset of this build");
    document.generation = generation;
    let (block, deepest) = (
        applied(&document).block_size(),
        document.view.max_block_hashes,
    );
    document.view.boundaries = (1..=deepest).map(|blocks| blocks * block).collect();
    document.index.entry("*".into()).or_default();
    for index in document.index.values_mut() {
        index.kind = spec::IndexKind::Hash;
    }
    applied(&document)
}

fn picking(
    name: &'static str,
    picker: impl Fn() -> Box<dyn Picker> + Send + Sync + 'static,
) -> AppliedSpec {
    let mut catalog = StageRegistry::builtin();
    catalog.picker(name, picker).expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = name.into();
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage")
}

/// The connect signal makes new and replacement rows ready. In-place updates preserve status.
pub(crate) fn written_ready(
    store: &MemoryStore,
    objects: &Objects<Members>,
    facts: WorkerFacts,
) -> WorkerId {
    let written = objects.upsert(store, facts, Registrant::Control);
    let written = written.expect("the store takes the write");
    let id = written.id();
    if matches!(
        written,
        MembershipChange::Registered { .. } | MembershipChange::Replaced { .. }
    ) {
        let row = objects.read_row(id).expect("the row the write laid");
        objects.connect_row(store, id, row.revision);
    }
    id
}

pub(crate) fn ready(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    model: &str,
    role: Role,
    wires: WireModes,
) -> WorkerId {
    serving(store, objects, name, &[model], role, wires)
}

fn serving(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    models: &[&str],
    role: Role,
    wires: WireModes,
) -> WorkerId {
    let key = format!("http://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: wires,
        models: models.iter().map(|&model| model.to_owned()).collect(),
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

pub(crate) fn fleet(
    store: &MemoryStore,
    objects: &Objects<Members>,
) -> (Vec<WorkerId>, [(proto::Phase, WorkerId); 3]) {
    let member = |name: &str, role: Role| ready(store, objects, name, MODEL, role, WireModes::NONE);
    let singles = ["w0", "w1", "w2"].map(|name| member(name, Role::Single));
    let sides = [
        (proto::Phase::Prefill, member("p0", Role::Prefill)),
        (proto::Phase::Decode, member("d0", Role::Decode)),
        (proto::Phase::Encode, member("e0", Role::Encode)),
    ];
    (singles.to_vec(), sides)
}

pub(crate) fn hearing_events(
    spec: AppliedSpec,
    model: &str,
    chain: &[u64],
) -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    Arc<KvTables>,
    WorkerId,
) {
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(spec).expect("above the unbound start");
    let key = "http://events:8000".to_owned();
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        wire_modes: WireModes::HTTP,
        models: vec![model.to_owned()],
        dp_size: 1,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    };
    let worker = written_ready(&store, &objects, facts);
    let stored = stored_chain(&tables, worker, 1, chain);
    assert_eq!(stored, BatchOutcome::Applied);
    store.set_term(1);
    (store, objects, tables, worker)
}

fn bed(
    spec: Option<AppliedSpec>,
    leads: bool,
    slots: (usize, usize),
    steps: impl IntoIterator<Item = Step>,
) -> Bed {
    let journaled = journaled_at(&LeasePlace::Process, 0, slots.0);
    bed_over(journaled, spec, leads, slots, steps)
}

fn bed_over(
    (store, log, _): (Arc<MemoryStore>, Arc<Log>, Feed),
    spec: Option<AppliedSpec>,
    leads: bool,
    (deciders, depth): (usize, usize),
    steps: impl IntoIterator<Item = Step>,
) -> Bed {
    let objects = holder(&store);
    let (workers, _sides) = fleet(&store, &objects);
    if let Some(spec) = spec {
        store.apply(spec).expect("above the unbound start");
    }
    let mut elector =
        Elector::alone("controller-0@10.0.0.7:30100", PATIENT).expect("the settings are in order");
    let taken = Instant::now();
    if leads {
        let tick = elector.tick(taken).expect("the take");
        assert_eq!(tick, TickOutcome::Acquired { term: 1 });
        // The store mints leases under its own term, which must match the election.
        store.set_term(1);
    }
    let script = Arc::new(Script {
        taken,
        steps: Mutex::new(steps.into_iter().collect()),
        shown: Mutex::new(Duration::ZERO),
        readers: Mutex::default(),
    });
    let clock: Clock = {
        let script = Arc::clone(&script);
        Arc::new(move || script.read())
    };
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (loads, published) = watch::channel(Arc::new(LoadSnapshot::default()));
    let reads = Reads {
        store: Arc::clone(&store),
        objects,
        loads: published,
        lead: Leadership::new(
            "controller-0".to_owned(),
            "10.0.0.7:30100".to_owned(),
            &elector,
            stood,
            log,
        ),
        clock,
        counts: Arc::default(),
    };
    let deciders = DecisionSlots::start(deciders, depth, &reads).expect("the threads start");
    let (sender, answers) = mpsc::channel(64);
    Bed {
        counts: Arc::clone(&reads.counts),
        reads,
        elector,
        standing,
        store,
        script,
        deciders,
        workers,
        loads,
        sender,
        answers,
    }
}

fn deciding(bed: &Bed) -> Deciding {
    Deciding {
        reads: bed.reads.clone(),
        frames: Default::default(),
        loads: FrameLoads::of(bed.reads.loads.clone()),
        block_sizes: FrameBlockSizes::of(bed.reads.objects.kv_tables()),
        sample_count: Default::default(),
        faulted: false,
        caught: false,
        working: None,
        name: None,
        index: 0,
        marked: None,
        shared: Arc::default(),
    }
}

#[tokio::test]
async fn the_deciders_do_not_start_over_a_store_made_for_another_count() {
    let bed = bed(Some(preset("random", 1)), true, (2, 8), []);
    assert_eq!(bed.store.decision_slots(), 2);
    let refused = DecisionSlots::start(3, 8, &bed.reads).err();
    let refused = refused.expect("two files of leases, three deciders");
    assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
}

fn leading(steps: impl IntoIterator<Item = Step>) -> Bed {
    bed(Some(preset("random", 1)), true, (1, 8), steps)
}

pub(crate) fn frame_for(model: &str, id: u8, seed: u64) -> proto::DecideRequest {
    proto::DecideRequest {
        request_id: vec![id],
        facts: Some(proto::RequestFacts {
            model: model.to_owned(),
            seed,
            budget_micros: u32::try_from(BUDGET.as_micros()).expect("five seconds"),
            ..proto::RequestFacts::default()
        }),
        constraints: None,
        again: false,
        ..Default::default()
    }
}

pub(crate) fn frame(id: u8, seed: u64) -> proto::DecideRequest {
    frame_for(MODEL, id, seed)
}

pub(crate) fn hashed(id: u8, seed: u64) -> proto::DecideRequest {
    let mut frame = frame(id, seed);
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.block_hashes = (1..=8).collect();
    facts.prompt_tokens = 8 * 16;
    frame
}

fn budgeted(mut frame: proto::DecideRequest, budget: Duration) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.budget_micros = u32::try_from(budget.as_micros()).expect("a budget of seconds");
    frame
}

fn phased(mut frame: proto::DecideRequest, phase: proto::Phase) -> proto::DecideRequest {
    frame
        .facts
        .as_mut()
        .expect("the case's frame has facts")
        .phase = phase.into();
    frame
}

fn checked(frame: proto::DecideRequest) -> Box<Checked> {
    Checked::new(frame).expect("a frame the record holds")
}

pub(crate) fn taken_at<'a>(
    request: &'a Checked,
    gateway: GatewayId,
    (received, now): (Instant, Instant),
    place: Option<&'a crate::store::AtWork>,
) -> DecisionCall<'a, Checked> {
    let taken = DecisionCall::at(request, gateway, 1, received, now);
    taken.expect("budget is left").placed(place)
}

pub(crate) fn taken_under(
    request: &Checked,
    gateway: GatewayId,
    term: u64,
    now: Instant,
) -> DecisionCall<'_, Checked> {
    let taken = DecisionCall::at(request, gateway, term, now, now);
    taken.expect("budget is left").placed(None)
}

pub(crate) fn lent_pick(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
) -> Option<WorkerId> {
    let request = checked(frame);
    store.deciding(|world| {
        let mut lists = wire::Lists::default();
        let read = lists.of(&request);
        let generation = objects.registry().model_generation(request.model());
        let list = generation
            .as_deref()
            .map_or(WorkerLists::None, |generation| {
                WorkerLists::Single(objects.lent(generation, Role::Single))
            });
        let maker = FrameRequest::new(&request, &read, BUDGET, list);
        let decided = world.front().decide_without_lease(&maker, Instant::now());
        let (decision, _) = decided.expect("the engine decides");
        decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .map(|target| target.id)
    })
}

impl Bed {
    fn submit_at(
        &self,
        frame: proto::DecideRequest,
        gateway: GatewayId,
        received: Duration,
    ) -> Option<Refused> {
        let job = Job {
            request: checked(frame),
            gateway,
            received: self.script.taken + received,
            answers: self.sender.clone(),
        };
        self.deciders.submit(job).map(|(refused, _job)| refused)
    }

    fn submit(&self, frame: proto::DecideRequest) -> Option<Refused> {
        self.submit_at(frame, GATEWAY, Duration::ZERO)
    }

    async fn answer(&mut self) -> proto::DecideAnswer {
        timeout(PATIENCE, self.answers.recv())
            .await
            .expect("an answer within the case's patience")
            .expect("the bed holds a sender")
            .frame()
    }

    async fn ask(&mut self, frame: proto::DecideRequest) -> proto::DecideAnswer {
        assert_eq!(self.submit(frame), None);
        self.answer().await
    }

    fn engines(&self, frame: &proto::DecideRequest, term: u64) -> proto::DecideAnswer {
        let request = checked(frame.clone());
        let wire = frame.facts.as_ref().expect("the case's frame has facts");
        let left = Duration::from_micros(u64::from(wire.budget_micros));
        let objects = &self.reads.objects;
        let decision = self.store.deciding(|world| {
            let front = world.front();
            let mut lists = wire::Lists::default();
            let read = lists.of(&request);
            let generation = objects.registry().model_generation(request.model());
            let list = generation
                .as_deref()
                .map_or(WorkerLists::None, |generation| {
                    let lent = objects.lent(generation, Role::Single);
                    WorkerLists::Single(lent)
                });
            let maker = FrameRequest::new(&request, &read, left, list);
            let decided = front.decide_without_lease(&maker, self.script.taken);
            decided.expect("the engine decides").0
        });
        wire::decided(frame.request_id.clone(), term, &decision, None, None, None)
    }
}

pub(crate) fn busy(answer: &proto::DecideAnswer) -> Reason {
    match &answer.answer {
        Some(Answer::Busy(busy)) => busy.reason(),
        other => panic!("a Busy: {other:?}"),
    }
}

pub(crate) fn outcome(answer: &proto::DecideAnswer) -> &Outcome {
    match &answer.answer {
        Some(Answer::Decision(proto::Decision {
            outcome: Some(outcome),
            ..
        })) => outcome,
        other => panic!("a decision: {other:?}"),
    }
}

pub(crate) fn picked(answer: &proto::DecideAnswer) -> WorkerId {
    match outcome(answer) {
        Outcome::Pick(pick) => WorkerId(pick.targets.first().expect("a target").id),
        other => panic!("a pick: {other:?}"),
    }
}

pub(crate) fn lease_of(answer: &proto::DecideAnswer) -> &proto::Lease {
    match &answer.answer {
        Some(Answer::Decision(decision)) => match decision.leases.as_slice() {
            [lease] => lease,
            other => panic!("one lease: {other:?}"),
        },
        other => panic!("a decision: {other:?}"),
    }
}

fn unleased(mut answer: proto::DecideAnswer) -> proto::DecideAnswer {
    if let Some(Answer::Decision(decision)) = &mut answer.answer {
        decision.leases.clear();
    }
    answer
}

fn declined(reason: proto::ShedReason, stage: &str) -> Outcome {
    Outcome::Shed(proto::Shed {
        reason: reason.into(),
        emptied_by: stage.to_owned(),
        retry_after_secs: 1,
        wait_allowed: false,
        amount: proto::LimitAmount::Unspecified.into(),
    })
}

pub(crate) fn sheds(store: &MemoryStore) -> Vec<String> {
    let mut page = String::new();
    store.deciding(|world| world.applied().render_series(&mut page));
    let family = |row: &&str| row.starts_with("smg_policy_sheds_total{");
    page.lines().filter(family).map(str::to_owned).collect()
}

#[tokio::test]
async fn a_decision_names_a_registered_worker_under_the_leaders_term() {
    let mut bed = leading([]);
    for (id, seed) in (1..=16).zip(100..) {
        let frame = frame(id, seed);
        let answer = bed.ask(frame.clone()).await;
        assert_eq!((answer.request_id.as_slice(), answer.term), (&[id][..], 1));
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
        assert_eq!(unleased(answer), bed.engines(&frame, 1));
    }
}

#[derive(Debug)]
pub(crate) struct KeepsReports;

impl Lifecycle for KeepsReports {
    fn keeps_loads(&self) -> bool {
        true
    }
}

impl Scorer for KeepsReports {
    fn name(&self) -> &'static str {
        "keeps-reports"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

#[tokio::test]
async fn a_worker_whose_object_leaves_ready_is_passed_by_at_the_next_decision() {
    let mut bed = leading([]);
    let (store, objects) = (Arc::clone(&bed.store), Arc::clone(&bed.reads.objects));
    let set = |worker: WorkerId, status: WorkerStatus| {
        if status == WorkerStatus::Draining {
            let row = objects.read_row(worker).expect("the row");
            assert!(objects.drain_row(&store, worker, row.revision));
        } else {
            stand(&objects, &store, worker, status);
        }
    };
    let (draining, unready, kept) = (bed.workers[0], bed.workers[1], bed.workers[2]);
    let mut named = BTreeSet::new();
    for (id, seed) in (1..=48).zip(1..) {
        named.insert(picked(&bed.ask(frame(id, seed)).await));
    }
    assert_eq!(named, BTreeSet::from([draining, unready, kept]));
    set(draining, WorkerStatus::Draining);
    set(unready, WorkerStatus::NotReady);
    for (id, seed) in (49..=96).zip(1..) {
        let answer = bed.ask(frame(id, seed)).await;
        assert_eq!(picked(&answer), kept, "seed {seed}");
    }
    set(unready, WorkerStatus::Ready);
    let mut named = BTreeSet::new();
    for (id, seed) in (97..=144).zip(1..) {
        named.insert(picked(&bed.ask(frame(id, seed)).await));
    }
    assert_eq!(named, BTreeSet::from([unready, kept]));
}

#[tokio::test]
async fn the_in_process_front_and_the_served_path_decide_alike() {
    const WIRED: GatewayId = GatewayId(21);
    const VETOING: GatewayId = GatewayId(22);
    let asked = |id: u8| {
        let mut frame = keyed(u64::from(id % 5) + 1, 500 + u64::from(id));
        frame.request_id = vec![id];
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.client_key = u64::from(id % 7).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        facts.block_hashes = (0..8).map(|block| u64::from(id % 3) << 8 | block).collect();
        facts.prompt_tokens = 8 * 16;
        frame
    };
    let said = |answer: &proto::DecideAnswer| match outcome(answer) {
        Outcome::Pick(pick) => Ok(pick.targets.iter().map(|to| to.id).collect::<Vec<_>>()),
        Outcome::Shed(shed) => Err((shed.reason(), shed.emptied_by.clone())),
        other @ Outcome::Queue(_) => panic!("a pick or a shed: {other:?}"),
    };
    for name in spec::PRESETS {
        let mut bed = bed(Some(preset(name, 1)), true, (1, 8), []);
        let beside = Arc::new(MemoryStore::new().with_decision_slots(1));
        let objects = holder(&beside);
        fleet(&beside, &objects);
        let applied = beside.apply(preset(name, 1));
        applied.expect("above the unbound start");
        let both = WireModes::HTTP.union(WireModes::GRPC);
        let stating = [
            ("h0", WireModes::HTTP),
            ("g0", WireModes::GRPC),
            ("b0", both),
        ];
        let mut dialed = Vec::new();
        for (store, objects) in [(&bed.store, &bed.reads.objects), (&beside, &objects)] {
            let more = stating
                .map(|(worker, wires)| ready(store, objects, worker, MODEL, Role::Single, wires));
            dialed = more[1..].to_vec();
        }
        let vetoed = bed.workers[1];
        let until = bed.script.taken + Duration::from_secs(60);
        bed.store.gateway_veto(VETOING, vetoed, Some(until));
        let at = bed.script.taken;
        for id in 1..=30u8 {
            let (gateway, wires) = match id % 3 {
                0 => (GATEWAY, 0),
                1 => (WIRED, 0b010),
                _ => (VETOING, 0),
            };
            let frame = constrained(asked(id), wires, None);
            assert_eq!(bed.submit_at(frame.clone(), gateway, Duration::ZERO), None);
            let served = bed.answer().await;
            let request = checked(frame);
            let made = beside.deciding(|world| {
                let front = world.front();
                let generation = objects.registry().model_generation(MODEL);
                let generation = generation.expect("the fleet serves the model");
                let lent = objects.lent(&generation, Role::Single);
                let members = front.members_of(lent);
                let ids = members.records(front.standing_spec(), front.clock()).ids();
                let place = |worker: &WorkerId| {
                    let at = ids.iter().position(|id| id == worker);
                    u32::try_from(at.expect("a worker of the list")).expect("a short list")
                };
                // Mirror the gateway's wire restrictions and its veto, which no rule can lift here.
                let mut left: Vec<u32> = dialed.iter().map(place).collect();
                left.sort_unstable();
                let held_back = [place(&vetoed)];
                let (places, stalled): (Option<&[u32]>, &[u32]) = match gateway {
                    WIRED => (Some(left.as_slice()), &[]),
                    VETOING => (None, held_back.as_slice()),
                    _ => (None, &[]),
                };
                let mut lists = wire::Lists::default();
                let read = lists.of(&request);
                let list = WorkerLists::Single(lent);
                let maker = FrameRequest::new(&request, &read, BUDGET, list);
                let maker = maker.held_to(places, stalled, stalled);
                let decision = match front.decide_at(&maker, || at) {
                    Ok(Decided::Whole(decided, _)) => decided.decision,
                    other => panic!("{name}, request {id}: a whole decision: {other:?}"),
                };
                // Mirror the in-process load guard. The served path counts the filed lease instead.
                let pick = decision.pick();
                if let Some(first) = pick.and_then(|pick| pick.targets.first()) {
                    let sent = usize::try_from(first.position).expect("a place of the list");
                    members.workers()[sent].increment_load();
                }
                decision
            });
            let made = wire::decided(vec![id], 1, &made, None, None, None);
            assert_eq!(said(&served), said(&made), "{name}, request {id}");
        }
    }
}

#[tokio::test]
async fn a_served_request_lands_where_its_prefix_was_sent() {
    let mut bed = bed(Some(keyed_cache_aware(1)), true, (1, 8), []);
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    for (id, seed) in (2..=4).zip(101..) {
        let returned = picked(&bed.ask(hashed(id, seed)).await);
        assert_eq!(returned, sent, "request {id}");
    }
}

#[tokio::test]
async fn a_served_request_named_its_rows_goes_by_load() {
    let mut bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    assert_eq!(sent_prefixes(&bed).unwrap_or_default(), Vec::new());
    let next = picked(&bed.ask(hashed(2, 101)).await);
    assert_ne!(next, sent, "the lease on file books the first worker");
    assert_eq!(sent_prefixes(&bed).unwrap_or_default(), Vec::new());
}

#[tokio::test]
async fn a_decision_that_leaves_as_busy_keeps_its_prefix_for_the_next_request() {
    let fresh = |steps: Vec<Step>| bed(Some(keyed_cache_aware(1)), true, (1, 8), steps);
    let late = picked(&fresh(Vec::new()).ask(hashed(1, 100)).await);
    let mut elsewhere = None;
    for seed in 101..=132 {
        if picked(&fresh(Vec::new()).ask(hashed(2, seed)).await) != late {
            elsewhere = Some(seed);
            break;
        }
    }
    let seed = elsewhere.expect("a seed that lands on another worker");
    let steps = [Duration::ZERO, BUDGET, Duration::ZERO].map(Step::At);
    let mut bed = fresh(steps.into());
    let answer = bed.ask(hashed(1, 100)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.store.live(GATEWAY), 0);
    let next = picked(&bed.ask(hashed(2, seed)).await);
    assert_eq!(next, late, "the late decision's entry is followed");
}

/// `None` means the engine has no sent-prefix record for `MODEL`.
fn sent_prefixes(bed: &Bed) -> Option<Vec<WorkerId>> {
    let held = bed.store.deciding(|world| world.front().affinity().held());
    let of_model = |(model, _): &(Box<str>, _)| **model == *MODEL;
    held.into_iter().find(of_model).map(|(_, workers)| workers)
}

async fn sent_one_prefix() -> (Bed, WorkerId, WorkerFacts) {
    let mut bed = bed(Some(keyed_cache_aware(1)), true, (1, 8), []);
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    assert_eq!(sent_prefixes(&bed), Some(vec![sent]));
    let row = bed.reads.objects.read_row(sent).expect("the row");
    (bed, sent, row.facts)
}

#[tokio::test]
async fn a_request_lands_where_its_prefix_was_sent_under_the_generation_before() {
    let (mut bed, sent, _) = sent_one_prefix().await;
    let next = keyed_cache_aware(2);
    bed.store.apply(next).expect("a later generation");
    assert_eq!(sent_prefixes(&bed), Some(vec![sent]));
    for (id, seed) in (2..=4).zip(101..) {
        let returned = picked(&bed.ask(hashed(id, seed)).await);
        assert_eq!(returned, sent, "request {id}");
    }
}

#[tokio::test]
async fn a_worker_that_left_behind_an_apply_is_named_for_no_prefix_it_held_before() {
    let (bed, sent, facts) = sent_one_prefix().await;
    let next = keyed_cache_aware(2);
    bed.store.apply(next).expect("a later generation");
    assert_eq!(sent_prefixes(&bed), Some(vec![sent]));
    let row = bed.reads.objects.read_row(sent).expect("the row");
    bed.store.remove_handed(row).expect("removed");
    assert_eq!(
        sent_prefixes(&bed),
        Some(Vec::new()),
        "the record forgot it"
    );
    assert_eq!(bed.store.upsert(facts).id(), sent, "its id again");
    assert_eq!(sent_prefixes(&bed), Some(Vec::new()));
}

fn rewritten(bed: &Bed, facts: WorkerFacts) -> WorkerId {
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let written = objects.upsert(store, facts, Registrant::Control);
    written.expect("the store takes the write").id()
}

#[tokio::test]
async fn the_sent_prefixes_of_a_replaced_incarnation_are_forgotten() {
    let (bed, sent, facts) = sent_one_prefix().await;
    let next = WorkerFacts {
        incarnation: facts.incarnation + 1,
        ..facts
    };
    let replaced = rewritten(&bed, next);
    assert_ne!(replaced, sent, "a new incarnation is a new id");
    assert_eq!(sent_prefixes(&bed), Some(Vec::new()));
}

#[tokio::test]
async fn the_sent_prefixes_of_a_worker_that_left_its_model_are_forgotten() {
    let (bed, sent, facts) = sent_one_prefix().await;
    let relabelled = WorkerFacts {
        max_running: Some(8),
        ..facts.clone()
    };
    let resized = WorkerFacts {
        dp_size: 2,
        ..facts.clone()
    };
    for kept in [relabelled, resized] {
        assert_eq!(rewritten(&bed, kept), sent);
        assert_eq!(sent_prefixes(&bed), Some(vec![sent]));
    }
    let elsewhere = WorkerFacts {
        models: vec!["model-b".to_owned()],
        ..facts
    };
    assert_eq!(rewritten(&bed, elsewhere), sent, "the id stands");
    assert_eq!(sent_prefixes(&bed), Some(Vec::new()));
}

pub(crate) async fn burst(
    deciders: &DecisionSlots,
    sender: &mpsc::Sender<wire::Decided>,
    answers: &mut mpsc::Receiver<wire::Decided>,
) -> Vec<Result<u64, Reason>> {
    burst_of(deciders, sender, answers, frame).await
}

pub(crate) async fn burst_of(
    deciders: &DecisionSlots,
    sender: &mpsc::Sender<wire::Decided>,
    answers: &mut mpsc::Receiver<wire::Decided>,
    framed: fn(u8, u64) -> proto::DecideRequest,
) -> Vec<Result<u64, Reason>> {
    for id in 0..16 {
        let job = Job {
            request: checked(framed(id, u64::from(id))),
            gateway: GATEWAY,
            received: Instant::now(),
            answers: sender.clone(),
        };
        assert!(deciders.submit(job).is_none(), "the queue takes sixteen");
    }
    let mut read = Vec::new();
    for _ in 0..16 {
        let answer = timeout(PATIENCE, answers.recv())
            .await
            .expect("an answer within the case's patience")
            .expect("the case holds a sender")
            .frame();
        read.push(match &answer.answer {
            Some(Answer::Decision(decision)) => match decision.leases.as_slice() {
                [lease] => Ok(lease.id),
                other => panic!("one lease a pick: {other:?}"),
            },
            _ => Err(busy(&answer)),
        });
    }
    read
}

fn heard(bed: &Bed) -> (std_mpsc::Receiver<()>, std_mpsc::SyncSender<()>) {
    let (reached, words) = std_mpsc::sync_channel(8);
    let (go, held) = std_mpsc::sync_channel::<()>(8);
    let held = Mutex::new(held);
    bed.deciders.leave_through(move |_term| {
        reached.send(()).expect("the case hears the word");
        held.lock().recv().expect("the case lets the decider go");
    });
    (words, go)
}

/// `None` marks issue and `Some(reason)` marks release for the lease ID.
pub(crate) type Calls = Vec<(u64, Option<ReleaseReason>)>;

#[derive(Debug)]
struct Told(Arc<Mutex<Calls>>);

impl Lifecycle for Told {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push((lease.id.0, None));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.0.lock().push((lease.id.0, Some(reason)));
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued, EventKind::Released])
    }
}

impl Picker for Told {
    fn name(&self) -> &'static str {
        "told"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

pub(crate) fn hearing(told: &Arc<Mutex<Calls>>, generation: u64) -> AppliedSpec {
    let kept = Arc::clone(told);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("told", move || Box::new(Told(Arc::clone(&kept))))
        .expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = generation;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "told".into();
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage")
}

fn again(mut frame: proto::DecideRequest) -> proto::DecideRequest {
    frame.again = true;
    frame
}

fn asked_again(bed: &Bed) -> [u64; 2] {
    let again = bed.counts.again.each_ref();
    again.map(|count| count.load(Ordering::Relaxed))
}

#[derive(Debug)]
struct Counted(Seen);

impl Lifecycle for Counted {}

impl Picker for Counted {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        self.0.pick(facts, candidates, kept, scores, band, out);
    }

    fn refuses_by_reports(&self) -> bool {
        true
    }
}

fn seeing<P: Picker + 'static>(
    rows: &Arc<Mutex<Vec<SeenRows>>>,
    stage: impl Fn(Seen) -> P + Send + Sync + 'static,
) -> AppliedSpec {
    let kept = Arc::clone(rows);
    picking("seen", move || {
        let rows = Arc::clone(&kept);
        Box::new(stage(Seen { rows }))
    })
}

/// The test owns the second file's watch, so no background look drains the first release. On the
/// next look, `Fed` means the release was still queued and `Quiet` means it was already applied.
pub(crate) fn a_frame_under_the_second_files_watch(
    store: &Arc<MemoryStore>,
    member: WorkerId,
) -> crate::store::AtWork {
    use crate::{
        engine::decision_slot::DecisionSlot,
        store::{Hand, LookOutcome},
        tracking::lease::{ReleaseReason, Said},
    };

    let now = Instant::now();
    let _acting = DecisionSlot::new(1).enter();
    let mut place = store.at_work();
    let issue = |request| {
        let record = crate::store::LeaseRecord {
            lease: Lease::default(),
            gateway: GATEWAY,
            request,
            target: member,
            picked: crate::store::PickRecord::default(),
            decode: None,
            untold: false,
            term: 1,
            issued_at: now,
            dispatch_deadline: now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        };
        let issued = store.issue_decided(record, |_| ());
        issued.expect("minted under the store's term").id
    };
    let first = issue(1);
    issue(2);
    assert_eq!(
        place.look(),
        LookOutcome::Quiet,
        "two leases stand on its file"
    );
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    store.hand(&Hand::new(GATEWAY), first, gone);
    place
}

fn a_model_each(deciders: &DecisionSlots, count: usize) -> Vec<String> {
    let mut models: Vec<Option<String>> = vec![None; count];
    for name in (0_u32..).map(|at| format!("model-{at}")) {
        if models.iter().all(Option::is_some) {
            break;
        }
        let taker = &mut models[deciders.of(&name)];
        if taker.is_none() {
            *taker = Some(name);
        }
    }
    models.into_iter().flatten().collect()
}

fn a_request_each(deciders: &DecisionSlots, gateway: GatewayId, count: usize) -> Vec<u8> {
    (0..count)
        .map(|s| {
            (1..=u8::MAX)
                .find(|&id| deciders.shard_of(gateway, &[id]) == s)
                .expect("id")
        })
        .collect()
}

type SeenRows = Vec<(u32, u32)>;

#[derive(Debug)]
struct Seen {
    rows: Arc<Mutex<Vec<SeenRows>>>,
}

impl Lifecycle for Seen {}

impl Picker for Seen {
    fn name(&self) -> &'static str {
        "seen"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let counts = candidates
            .iter()
            .map(|row| (facts.in_flight(row), row.in_flight));
        self.rows.lock().push(counts.collect());
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

pub(crate) fn gone(reads: &Reads) -> DecisionSlots {
    let (queue, jobs) = std_mpsc::sync_channel(1);
    drop(jobs);
    DecisionSlots {
        queues: Box::new([queue]),
        told: Arc::new(watch::Sender::new(false)),
        reads: reads.clone(),
        shared: Arc::default(),
    }
}

#[test]
fn a_request_for_a_decider_whose_thread_ended_comes_back_as_gone() {
    let deciders = gone(&leading([]).reads);
    let (answers, _unread) = mpsc::channel(1);
    let job = Job {
        request: checked(frame(1, 1)),
        gateway: GATEWAY,
        received: Instant::now(),
        answers,
    };
    let back = deciders
        .submit(job)
        .map(|(refused, job)| (refused, job.request.into_id()));
    assert_eq!(back, Some((Refused::Gone, vec![1])));
}

#[test]
fn a_job_holds_its_frame_by_one_pointer() {
    let (job, frame) = (size_of::<Job>(), size_of::<Checked>());
    assert!(job <= 64, "a job of {job} bytes beside a frame of {frame}");
}

fn booked_count(store: &MemoryStore) -> usize {
    store.deciding(|w| booked_entries(w.spec().engine().admitted().expect("admission")))
}

fn held_frame(model: &str, id: u8, seed: u64, holds: bool) -> proto::DecideRequest {
    let mut req = frame_for(model, id, seed);
    req.facts.as_mut().expect("facts").priority = -100;
    req.holds_requests = holds;
    req
}

fn assert_all_readers(bed: &Bed, slot: usize) {
    let home = format!("decide-{slot}");
    let r = mem::take(&mut *bed.script.readers.lock());
    assert!(!r.is_empty() && r.iter().all(|t| *t == home), "{r:?}");
}

struct HookPicker(Arc<dyn Fn(bool) + Send + Sync>);
impl std::fmt::Debug for HookPicker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HookPicker")
    }
}
impl Lifecycle for HookPicker {
    fn hears(&self) -> EventSet {
        EventSet::NONE.with(EventKind::Issued)
    }
    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        (self.0)(true);
    }
}
impl Picker for HookPicker {
    fn name(&self) -> &'static str {
        "hook"
    }
    fn refuses_by_reports(&self) -> bool {
        false
    }
    fn pick(
        &self,
        f: &RequestFacts<'_>,
        c: &[Candidate],
        k: &[u32],
        s: &[f32],
        b: TieBand,
        o: &mut Targets,
    ) {
        (self.0)(false);
        Random.pick(f, c, k, s, b, o);
    }
}

fn holding_hook(limit: u32, hook: Arc<dyn Fn(bool) + Send + Sync>) -> AppliedSpec {
    let mut cat = StageRegistry::builtin();
    cat.picker("hook", move || Box::new(HookPicker(Arc::clone(&hook))))
        .expect("p");
    let mut doc = PolicySpec::preset("round_robin").expect("preset");
    doc.generation = 1;
    doc.profiles.get_mut("round_robin").expect("profile").pick = "hook".into();
    let lim = serde_json::json!({ "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }] });
    holding_with(doc, lim, cat)
}

fn serve_both(b: &Bed, m: &[String]) -> WorkerId {
    let (s, o, ms) = (&b.store, &b.reads.objects, [&m[0][..], &m[1][..]]);
    serving(s, o, "s0", &ms, Role::Single, WireModes::NONE)
}

fn hold_active(bed: &Bed, req: proto::DecideRequest, gw: GatewayId) -> std_mpsc::SyncSender<()> {
    let ((reached, held), (go, word)) = (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
    let s = [Step::At(Duration::ZERO), Step::Hold { reached, go: word }];
    bed.script.steps.lock().extend(s);
    assert_eq!(bed.submit_at(req, gw, Duration::ZERO), None);
    held.recv_timeout(PATIENCE).expect("held active");
    go
}

fn waiting_lease(
    gw: GatewayId,
    request: u64,
    now: Instant,
    untold: bool,
) -> crate::store::LeaseRecord {
    crate::store::LeaseRecord {
        lease: Lease::default(),
        gateway: gw,
        request,
        target: WorkerId(1),
        picked: crate::store::PickRecord::default(),
        decode: None,
        untold,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + Duration::from_secs(5),
        state: LeaseState::ISSUED,
    }
}

type LockArgs = (GatewayId, u64, Instant, bool);
type LockedFile = (std_mpsc::SyncSender<()>, thread::JoinHandle<LeaseId>);
fn lock_file(store: &Arc<MemoryStore>, slot: u8, (gw, req, now, clean): LockArgs) -> LockedFile {
    let ((tx, rx), (go_tx, go_rx)) = (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
    let held = Arc::clone(store);
    let h = thread::spawn(move || {
        let _s = DecisionSlot::new(slot).enter();
        let rec = waiting_lease(gw, req, now, clean);
        let id = held
            .issue_decided(rec, |_| {
                tx.send(()).expect("locked");
                go_rx.recv().expect("release");
            })
            .expect("filed")
            .id;
        if clean {
            let hand = Hand::new(gw);
            held.hand(&hand, id, Said::Released(None, ReleaseReason::ClientGone));
            held.hand_back(hand);
        }
        id
    });
    rx.recv_timeout(PATIENCE).expect("file locked");
    (go_tx, h)
}

#[tokio::test]
async fn a_models_requests_shard_across_deciders_with_retry_affinity() {
    let sh = super::shard_of;
    assert_eq!((sh(GATEWAY, &[1], 0), sh(GATEWAY, &[1], 1)), (0, 0));
    let spread = |v: Vec<usize>| v.into_iter().collect::<BTreeSet<_>>().len() > 1;
    let gws: Vec<_> = (0_u64..64).map(|g| sh(GatewayId(g), &[1], 8)).collect();
    assert!(spread(gws));
    for gw in [GatewayId(0), GatewayId(u64::MAX)] {
        assert!(spread((0_u8..64).map(|id| sh(gw, &[id], 8)).collect()));
    }
    let mut b = bed(Some(preset("random", 1)), true, (4, 64), []);
    for id in 1..=48 {
        assert_eq!(b.submit(frame(id, u64::from(id))), None);
    }
    let mut seen = BTreeSet::new();
    for _ in 1..=48 {
        seen.insert(b.answer().await.request_id[0]);
    }
    let r = mem::take(&mut *b.script.readers.lock());
    assert_eq!((seen.len(), r.len()), (48, 96));
    assert_eq!(r.into_iter().collect::<BTreeSet<_>>().len(), 4);
    let target = b.deciders.shard_of(GATEWAY, &[99]);
    let first = lease_of(&b.ask(frame(99, 99)).await).id;
    assert_eq!(b.store.file_of(LeaseId(first)), target);
    assert_ne!(lease_of(&b.ask(again(frame(99, 99))).await).id, first);
    assert_eq!(b.store.get(GATEWAY, LeaseId(first)), None);
    assert_eq!(asked_again(&b), [0, 1]);
    assert_all_readers(&b, target);
    let mut doc = PolicySpec::pair_presets("random", "random").expect("pair");
    doc.generation = 1;
    let mut pbed = bed(Some(applied(&doc)), true, (4, 16), []);
    let id = sides_of(&pbed.ask(pair_frame(1, true)).await)[0].0;
    let d = pbed
        .store
        .dispatched(GATEWAY, LeaseId(id), sent(Side::Prefill), pbed.script.taken);
    assert!(d);
    let file = pbed.store.file_of(LeaseId(id));
    let req = (2..=u8::MAX)
        .find(|&r| pbed.deciders.shard_of(GATEWAY, &[r]) != file)
        .expect("diff");
    pbed.script.readers.lock().clear();
    let ans = pbed.ask(call(req, id)).await;
    assert_eq!(sides_of(&ans), [(id, proto::Side::Decode, 0)]);
    assert_all_readers(&pbed, file);
}

#[tokio::test]
async fn concurrent_equal_seed_decisions_keep_unique_pending_bookings_through_filing_and_rollback()
{
    type Gate = (std_mpsc::SyncSender<()>, std_mpsc::Receiver<()>);
    let pauses: Arc<Mutex<VecDeque<Gate>>> = Arc::new(Mutex::new(VecDeque::new()));
    let kept = Arc::clone(&pauses);
    let on_pick = Arc::new(move |issued: bool| {
        if !issued {
            if let Some((reached, go)) = kept.lock().pop_front() {
                reached.send(()).expect("signal");
                go.recv().expect("resume");
            }
        }
    });
    let mut bed = bed(Some(holding_hook(1, on_pick)), true, (2, 8), []);
    let m = a_model_each(&bed.deciders, 2);
    let solo = serve_both(&bed, &m);
    let taken = bed.script.taken;
    let pause_pick = |bed: &Bed, req: proto::DecideRequest| {
        let ((r_tx, r_rx), (g_tx, g_rx)) = (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
        pauses.lock().push_back((r_tx, g_rx));
        assert_eq!(bed.submit(req), None);
        r_rx.recv_timeout(PATIENCE).expect("paused");
        g_tx
    };
    let mut held = Vec::new();
    for (slot, id) in [(0_u8, 1_u8), (1, 2)] {
        let go = pause_pick(&bed, held_frame(&m[usize::from(slot)], id, 0, true));
        held.push(lock_file(
            &bed.store,
            slot,
            (OTHER, 9_000 + u64::from(slot), taken, true),
        ));
        go.send(()).expect("go");
        settled(|| booked_count(&bed.store) == usize::from(slot) + 1).await;
    }
    for (rel, h) in held {
        rel.send(()).expect("rel");
        h.join().expect("join");
    }
    let l0 = lease_of(&bed.answer().await).id;
    let l1 = lease_of(&bed.answer().await).id;
    assert_ne!(l0, l1);
    assert_eq!(booked_count(&bed.store), 2);
    let third = bed.ask(held_frame(&m[1], 3, 0, true)).await;
    let Outcome::Queue(q) = outcome(&third) else {
        panic!("must queue: {third:?}");
    };
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    lifecycle::ticket_given_up(&bed.store, GATEWAY, q.ticket, ReleaseReason::ClientGone);
    let hand = Hand::new(GATEWAY);
    for l in [l0, l1] {
        bed.store.hand(&hand, LeaseId(l), gone);
    }
    settled(|| booked_count(&bed.store) == 0 && bed.store.watches() == 0).await;
    let go_peer = pause_pick(&bed, held_frame(&m[1], 4, 0, true));
    let (rel_peer, h_peer) = lock_file(&bed.store, 1, (OTHER, 9_003, taken, true));
    go_peer.send(()).expect("go peer");
    settled(|| booked_count(&bed.store) == 1).await;
    row_taken_out(&bed, solo);
    let failed = bed.ask(held_frame(&m[0], 5, 0, true)).await;
    assert_eq!(busy(&failed), Reason::Unspecified);
    assert_eq!(booked_count(&bed.store), 1);
    rel_peer.send(()).expect("rel");
    h_peer.join().expect("peer");
    let peer = lease_of(&bed.answer().await).id;
    assert_eq!(booked_count(&bed.store), 1);
    bed.store.hand(&hand, LeaseId(peer), gone);
    settled(|| booked_count(&bed.store) == 0).await;
}

#[tokio::test]
async fn a_report_sensitive_stage_waits_for_its_models_active_decider_before_deciding() {
    use crate::service::controller::lifecycle::tests::{a_completed, a_dispatched};
    let rows = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(seeing(&rows, Counted)), true, (2, 8), []);
    let owner = bed.deciders.of(MODEL);
    let blk = (0_u32..)
        .map(|i| format!("b-{i}"))
        .find(|m| bed.deciders.of(m) == owner)
        .expect("m");
    let other = (2..=u8::MAX)
        .find(|&id| bed.deciders.shard_of(GATEWAY, &[id]) != owner)
        .expect("id");
    let first = bed.ask(frame(1, 1)).await;
    let lease = lease_of(&first).id;
    assert_eq!(bed.store.file_of(LeaseId(lease)), owner);
    let go = hold_active(&bed, frame_for(&blk, 9, 1), GATEWAY);
    assert_eq!(bed.store.working(), 1);
    let hand = Hand::new(GATEWAY);
    lifecycle::dispatched(&bed.store, &hand, &a_dispatched(lease), bed.script.taken).expect("d");
    lifecycle::tests::completed(&bed.store, &hand, &a_completed(lease, picked(&first))).expect("c");
    bed.script.readers.lock().clear();
    assert_eq!(bed.submit(frame(other, 1)), None);
    for _ in 0..32 {
        tokio::task::yield_now().await;
    }
    assert!(bed.answers.try_recv().is_err());
    go.send(()).expect("go");
    assert_eq!(bed.answer().await.request_id, [9]);
    assert_eq!(bed.answer().await.request_id, [other]);
    assert_all_readers(&bed, owner);
    assert_eq!(rows.lock()[1].iter().map(|(c, _)| c).sum::<u32>(), 0);
}

#[test]
fn asked_again_tracks_waiting_owners_and_coordinates_busy_or_locked_cleanup() {
    use crate::store::memory::AskedAgain::{Ended, Missing, Pending};
    let store = Arc::new(MemoryStore::new().with_decision_slots(4));
    let notified = Arc::new(Mutex::new(Vec::new()));
    let heard = Arc::clone(&notified);
    store.tell_through(move |_, _, f, _, by| heard.lock().push((f.record.lease.id, by)));
    MemoryStore::set_term(&store, 1);
    let (now, gw) = (bed(None, false, (1, 1), []).script.taken, GatewayId(7));
    let slot = |n| Some(DecisionSlot::new(n));
    let get = |id| MemoryStore::get(&store, gw, id);
    let ask = |r| store.asked_again(gw, r);
    let issue = |s: u8, r: u64| {
        let _a = DecisionSlot::new(s).enter();
        let rec = waiting_lease(gw, r, now, false);
        store.issue_decided(rec, |_| {}).expect("f").id
    };
    let (cross, own, disp, busy) = (issue(2, 101), issue(0, 102), issue(3, 103), issue(1, 104));
    assert!(store.dispatched(gw, disp, Dispatch::default(), now));
    let _a = DecisionSlot::new(0).enter();
    assert_eq!([ask(101), ask(102)], [Ended, Ended]);
    assert_eq!([ask(103), ask(999)], [Missing, Missing]);
    assert!(get(cross).is_none() && get(own).is_none() && get(disp).is_some());
    assert_eq!(*notified.lock(), [(cross, slot(2)), (own, slot(0))]);
    let ((r_tx, r_rx), (d_tx, d_rx)) = (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
    let s1 = Arc::clone(&store);
    let w = thread::spawn(move || {
        let (_s, _w) = (DecisionSlot::new(1).enter(), s1.at_work());
        r_tx.send(()).expect("active");
        d_rx.recv().expect("release");
    });
    r_rx.recv().expect("entered");
    assert_eq!([ask(104), ask(999)], [Pending, Missing]);
    d_tx.send(()).expect("release");
    w.join().expect("exit");
    assert!(get(busy).is_none() && ask(104) == Missing);
    assert_eq!(notified.lock().last(), Some(&(busy, slot(1))));
    let (rel, peer) = lock_file(&store, 2, (gw, 105, now, false));
    assert_eq!([ask(105), ask(999)], [Pending, Missing]);
    rel.send(()).expect("release");
    let locked = peer.join().expect("exit");
    assert_eq!(ask(105), Ended);
    assert!(get(locked).is_none());
    assert_eq!(notified.lock().last(), Some(&(locked, slot(2))));
}

#[tokio::test]
async fn policy_apply_enabling_model_affinity_guards_queued_jobs_and_busy_owner_retries() {
    let mut bed = bed(Some(preset("round_robin", 1)), true, (2, 8), []);
    let (owner, other) = (bed.deciders.of(MODEL), 1 - bed.deciders.of(MODEL));
    let mut ids = (1..=u8::MAX).filter(|&id| bed.deciders.shard_of(GATEWAY, &[id]) == other);
    let (req_id, q_id) = (ids.next().expect("req"), ids.next().expect("queued"));
    let blk = (1..=u8::MAX)
        .find(|&id| bed.deciders.shard_of(OTHER, &[id]) == other)
        .expect("b");
    let first = lease_of(&bed.ask(frame(req_id, 1)).await).id;
    assert_eq!(bed.store.file_of(LeaseId(first)), other);
    let go = hold_active(&bed, frame(blk, 2), OTHER);
    assert_eq!(bed.submit(frame(q_id, 3)), None);
    let rows = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&rows);
    let mut cat = StageRegistry::builtin();
    cat.picker("seen", move || {
        Box::new(Counted(Seen {
            rows: Arc::clone(&kept),
        }))
    })
    .expect("p");
    let mut doc = PolicySpec::preset("random").expect("preset");
    doc.generation = 2;
    doc.profiles.get_mut("random").expect("profile").pick = "seen".into();
    let d = doc.digest().expect("d");
    let gen2 = AppliedSpec::validate_digested(&doc, d, &cat, &[]).expect("g2");
    bed.store.apply(gen2).expect("g2");
    let pending = bed.ask(again(frame(req_id, 1))).await;
    assert_eq!(busy(&pending), Reason::Unspecified);
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 1);
    assert!(MemoryStore::get(&bed.store, GATEWAY, LeaseId(first)).is_some());
    go.send(()).expect("release");
    assert_eq!(bed.answer().await.request_id, [blk]);
    let queued = bed.answer().await;
    assert_eq!(queued.request_id, [q_id]);
    assert_eq!(busy(&queued), Reason::Unspecified);
    assert!(rows.lock().is_empty());
    settled(|| MemoryStore::get(&bed.store, GATEWAY, LeaseId(first)).is_none()).await;
    bed.script.readers.lock().clear();
    let second = lease_of(&bed.ask(again(frame(req_id, 1))).await).id;
    assert_ne!(second, first);
    assert_eq!(bed.store.file_of(LeaseId(second)), owner);
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 1);
    assert_eq!(rows.lock().len(), 1);
    assert_all_readers(&bed, owner);
}

#[tokio::test]
async fn lease_dependent_admission_sees_released_capacity_across_shards_immediately() {
    let mut bed = bed(Some(holding_under("round_robin", 1)), true, (2, 8), []);
    let m = a_model_each(&bed.deciders, 2);
    serve_both(&bed, &m);
    let ids = a_request_each(&bed.deciders, GATEWAY, 2);
    let hand = Hand::new(GATEWAY);
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    let f = |mi: usize, ii: usize| held_frame(&m[mi], ids[ii], 1, false);
    let l1 = lease_of(&bed.ask(f(0, 0)).await).id;
    assert!(matches!(outcome(&bed.ask(f(0, 1)).await), Outcome::Shed(_)));
    settled(|| bed.store.watches() == 1).await;
    bed.store.hand(&hand, LeaseId(l1), gone);
    let l2 = lease_of(&bed.ask(f(0, 1)).await).id;
    assert_ne!(l2, l1);
    assert_eq!(MemoryStore::get(&bed.store, GATEWAY, LeaseId(l1)), None);
    settled(|| bed.store.watches() == 1).await;
    bed.store.hand(&hand, LeaseId(l2), gone);
    let l3 = lease_of(&bed.ask(f(1, 1)).await).id;
    assert_eq!(bed.store.file_of(LeaseId(l3)), 1);
    assert_eq!(MemoryStore::get(&bed.store, GATEWAY, LeaseId(l2)), None);
    assert_eq!(booked_count(&bed.store), 1);
    bed.store.hand(&hand, LeaseId(l3), gone);
    settled(|| booked_count(&bed.store) == 0).await;
}

#[tokio::test]
async fn pending_booking_does_not_remap_nested_in_process_placement_and_release() {
    let nested_spec = holding_hook(2, Arc::new(|_| {}));
    let nested_admitted = Arc::clone(nested_spec.engine().admitted().expect("admission"));
    let nested: &'static InProcess = Box::leak(Box::new(InProcess::new(nested_spec)));
    let b = <BasicWorkerBuilder>::new("http://nested:8000")
        .model(ModelCard::new(MODEL))
        .connection_mode(ConnectionMode::Grpc)
        .status(ObjStatus::Ready);
    let w: Arc<dyn Worker> = Arc::new(b.build());
    let members = Arc::new(PublishedList::new(Arc::from([w])));
    let kept = Arc::new(Mutex::new(Vec::new()));
    let (m, k) = (Arc::clone(&members), Arc::clone(&kept));
    let hook = Arc::new(move |issued| {
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(m.lent()));
        req.request_id = Some(if issued { "ni" } else { "np" });
        req.priority = -100;
        k.lock().push(nested.place(&req).expect("nested").kept());
    });
    let mut bed = bed(Some(holding_hook(2, hook)), true, (2, 8), []);
    let ctrl = lease_of(&bed.ask(held_frame(MODEL, 1, 42, false)).await).id;
    assert_eq!(booked_entries(&nested_admitted), 2);
    kept.lock().clear();
    assert_eq!(booked_entries(&nested_admitted), 0);
    let mut after = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    after.request_id = Some("na");
    after.priority = -100;
    drop(nested.place(&after).expect("freed"));
    assert_eq!(booked_entries(&nested_admitted), 0);
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    bed.store.hand(&Hand::new(GATEWAY), LeaseId(ctrl), gone);
    settled(|| booked_count(&bed.store) == 0).await;
}

/// Bypass the holder to reproduce the interval after store removal but before the worker
/// object disappears. Neither the published world nor the store table lists the worker.
fn row_taken_out(bed: &Bed, worker: WorkerId) {
    let row = bed.reads.objects.read_row(worker).expect("the row");
    bed.store.remove_handed(row).expect("removed");
    let listed = bed.store.snapshot().lists(worker);
    assert!(!listed, "the world lists it");
    assert!(!bed.store.lists(worker), "the table lists it");
    let stands = bed.reads.objects.object(worker);
    assert!(stands.is_some(), "the worker's object left");
}

fn side_of(bed: &Bed, role: Role) -> WorkerId {
    let (_, rows) = bed.reads.objects.all_rows(&bed.store);
    let row = rows.iter().find(|row| row.facts.role == role);
    row.expect("the fleet holds one worker a side").id
}

type SideCalls = Vec<(Side, WorkerId, Option<ReleaseReason>)>;

fn pair_frame(id: u8, later: bool) -> proto::DecideRequest {
    let mut frame = phased(frame(id, 77), proto::Phase::Prefill);
    frame.decode_later = later;
    frame
}

fn call(id: u8, lease: u64) -> proto::DecideRequest {
    let mut frame = pair_frame(id, false);
    frame.decode_of = Some(lease);
    frame
}

fn sent(side: Side) -> Dispatch {
    Dispatch {
        side,
        target_index: 0,
        since_decision_micros: 0,
    }
}

type PairAnswer = (Vec<(u64, Option<u64>)>, Vec<(u64, proto::Side, u32)>);

fn pair_of(answer: &proto::DecideAnswer) -> PairAnswer {
    let Outcome::Pick(pick) = outcome(answer) else {
        panic!("a pick: {answer:?}");
    };
    let decode = |target: &proto::Target| target.pair.as_ref().map(|pair| pair.decode_id);
    let targets = pick
        .targets
        .iter()
        .map(|target| (target.id, decode(target)));
    (targets.collect(), sides_of(answer))
}

fn sides_of(answer: &proto::DecideAnswer) -> Vec<(u64, proto::Side, u32)> {
    let Some(Answer::Decision(decision)) = &answer.answer else {
        panic!("a decision: {answer:?}");
    };
    let side = |lease: &proto::Lease| (lease.id, lease.side(), lease.target_index);
    decision.leases.iter().map(side).collect()
}

fn booked<const N: usize>(bed: &Bed, workers: [WorkerId; N]) -> [usize; N] {
    workers.map(|id| {
        let row = bed.reads.objects.read_row(id).expect("the row");
        let object = bed.reads.objects.registry().get_by_url(&row.facts.key);
        object.expect("its object").load()
    })
}

fn decode_on_file(bed: &Bed, lease: u64) -> (LeaseState, WorkerId) {
    let sides = bed.store.sides(GATEWAY, LeaseId(lease));
    let decode = sides.and_then(|sides| sides.decode);
    let decode = decode.expect("the decode side on file");
    (decode.state, decode.target)
}

#[tokio::test]
async fn the_engine_answers_where_no_member_serves_the_model() {
    let none = declined(proto::ShedReason::NoEndpoints, "none");
    let mut bed = leading([]);
    let frame = frame_for("model-nobody-serves", 2, 2);
    let answer = bed.ask(frame.clone()).await;
    assert_eq!(*outcome(&answer), none);
    assert_eq!(answer, bed.engines(&frame, 1));
    assert_eq!(bed.counts.awaited.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn a_request_under_no_document_is_no_decision() {
    // No source, an empty spec store or a startup spec awaiting first leadership
    // can leave the controller unbound. A policy shed would imply a spec decided.
    let mut bed = bed(None, true, (2, 8), []);
    let counted = |count: &AtomicU64| count.load(Ordering::Relaxed);
    let frames = [frame(1, 1), frame_for("model-nobody-serves", 3, 3)];
    for (asked, frame) in (1..).zip(frames) {
        let id = frame.request_id.clone();
        let answer = bed.ask(frame).await;
        assert_eq!(
            (busy(&answer), &answer.request_id, answer.term),
            (Reason::Unspecified, &id, 1)
        );
        let counts = (
            counted(&bed.counts.awaited),
            counted(&bed.counts.pair_sides),
        );
        assert_eq!(counts, (asked, 0));
    }
    assert_eq!(bed.store.live(GATEWAY), 0, "no lease is filed");
    bed.store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let answer = bed.ask(frame(2, 1)).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    assert_eq!(counted(&bed.counts.awaited), 2);
}

fn constrained(
    mut frame: proto::DecideRequest,
    wires: u32,
    hint: Option<u32>,
) -> proto::DecideRequest {
    frame.constraints = Some(proto::Constraints {
        wire_modes: wires,
        subset_hint: hint,
        ..proto::Constraints::default()
    });
    frame
}

#[tokio::test]
async fn a_decider_counts_what_its_decisions_move_in_its_own_part() {
    let mut bed = bed(Some(preset("random", 1)), true, (2, 8), []);
    let store = Arc::clone(&bed.store);
    let part = |counts: &DecideStats, index| {
        let part = counts.part(index);
        let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
        (read(&part.undialed), read(&part.hashes_cut))
    };
    let cap = store.deciding(|world| world.spec().max_block_hashes());
    let ids = a_request_each(&bed.deciders, GATEWAY, 2);
    ready(
        &store,
        &bed.reads.objects,
        "m0",
        "wired",
        Role::Single,
        WireModes::HTTP,
    );
    for (decider, &id) in ids.iter().enumerate() {
        for seed in 0..=decider {
            let mut frame = constrained(frame_for("wired", id, seed as u64), 0b010, None);
            if seed == 0 {
                frame
                    .facts
                    .as_mut()
                    .expect("the case's frame has facts")
                    .block_hashes = (0..=cap as u64).collect();
            }
            let answer = bed.ask(frame).await;
            let shed = declined(proto::ShedReason::NoEndpoints, "wires");
            assert_eq!(outcome(&answer), &shed);
        }
    }
    assert_eq!(
        (part(&bed.counts, 0), part(&bed.counts, 1)),
        ((1, 1), (2, 1))
    );
    assert_eq!((bed.counts.undialed(), bed.counts.hashes_cut()), (3, 2));
    let (buckets, nanos) = bed.counts.answer_times(0);
    assert_eq!((buckets[0], nanos), (3, 0), "all three sheds");
    assert_eq!((size_of::<Part>(), align_of::<Part>()), (896, 128));
    let counts = DecideStats::default();
    for index in 0..PARTS + 2 {
        let part = counts.part(index);
        part.undialed.fetch_add(1 << index, Ordering::Relaxed);
        part.hashes_cut.fetch_add(3 << index, Ordering::Relaxed);
    }
    let whole = (1 << (PARTS + 2)) - 1;
    assert_eq!(part(&counts, 0), (1 + (1 << PARTS), 3 + (3 << PARTS)));
    assert_eq!(
        part(&counts, PARTS + 1),
        (2 + (2 << PARTS), 6 + (6 << PARTS))
    );
    assert_eq!((counts.undialed(), counts.hashes_cut()), (whole, 3 * whole));
}

fn keyed(key: u64, seed: u64) -> proto::DecideRequest {
    let mut frame = frame(u8::try_from(seed % 251).expect("under 251"), seed);
    frame
        .facts
        .as_mut()
        .expect("the case's frame has facts")
        .session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(key)),
    });
    frame
}

pub(crate) fn pins_of(store: &MemoryStore, session: view::Session) -> Option<[WorkerId; 2]> {
    store.with_snapshot(|world| world.spec().engine().sessions().pins(session))
}

fn set_status(bed: &Bed, worker: WorkerId, status: WorkerStatus) {
    stand(&bed.reads.objects, &bed.store, worker, status);
}

#[tokio::test]
async fn a_worker_told_out_of_rotation_is_passed_over_with_no_publication() {
    for out in [WorkerStatus::NotReady, WorkerStatus::Draining] {
        let mut bed = bed(Some(preset("round_robin", 1)), true, (1, 8), []);
        let stays = bed.workers[0];
        let published = bed.store.publications();
        for other in [bed.workers[1], bed.workers[2]] {
            set_status(&bed, other, out);
        }
        let told = bed.store.publications();
        assert_eq!(told, published, "{out:?}: a status published a world");
        for request in 1..=6 {
            let answer = bed.ask(frame(request, 1_000 + u64::from(request))).await;
            assert_eq!(picked(&answer), stays, "{out:?}: request {request}");
        }
        assert_eq!(bed.store.publications(), published, "{out:?}");
    }
}
