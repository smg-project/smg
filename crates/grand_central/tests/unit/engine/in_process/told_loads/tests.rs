//! Reports a picker hears from the engine's task on a paused clock.

use std::{
    collections::HashMap,
    future::{poll_fn, Future},
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, OnceLock, Weak,
    },
    task::Poll,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::{
    common_proto::EngineLoad,
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::{
        port::{LoadSink, PollMode, PolledMember, PolledRanks},
        state::{one_rank_load, LoadSnapshot},
    },
    model_card::ModelCard,
    registry::{event::WorkerEvent, WorkerId as ObjectId},
    test_support::{no_health_check, ready_worker, LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::{
        LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot, WorkerLoadResponse,
        WorkerSpec, WorkerStatus, WorkerType,
    },
};
use tokio::{
    sync::broadcast::{self, Receiver},
    time::sleep,
};

use crate::{
    document::spec::{AcrossRanks, AppliedSpec, Needs, PolicySpec, ShadowSpec, SignalSpec},
    engine::{
        decision::Targets,
        framework::{Picker, Scorer, TieBand},
        in_process::{
            lists::{LentList, ModelLists, PublishedList},
            membership::{
                tests::{fills::Program, handed},
                Members,
            },
            task::tests::{asks, monitor, running, settle, stock},
            InProcess,
        },
        records::{worker_id, Live},
        view::{Candidate, FixedFacts, LoadRow, RequestFacts, WorkerId},
    },
    load::{load_report::tests::poll_steps, ReportSignals, SignalCell, SignalCells, SignalColumn},
    policies::random::Random,
    stages::{registry::StageRegistry, Lifecycle},
    tracking::lease::{Membership, Signal},
};

const MODEL: &str = "model-a";

/// `at_hand` is the decision snapshot's address during the callback, or zero for none.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Told {
    worker: WorkerId,
    dp_rank: u16,
    row: LoadRow,
    sampled_at_micros: u64,
    at_hand: usize,
    joined: bool,
    unnamed: bool,
}

/// `joined` tracks membership per stage. `ahead` counts reports that `panics` handled
/// without panicking. A zero `panics_at` selects no worker in these cases.
#[derive(Debug, Default)]
struct Kept {
    told: Mutex<Vec<Told>>,
    joined: Mutex<Vec<(&'static str, WorkerId)>>,
    panics_at: AtomicU64,
    ahead: AtomicUsize,
}

type Heard = Arc<Kept>;

#[derive(Debug)]
struct Keeps {
    name: &'static str,
    heard: Heard,
    engine: Arc<OnceLock<Weak<InProcess>>>,
}

impl Lifecycle for Keeps {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_membership(&self, change: &Membership<'_>) {
        let mut joined = self.heard.joined.lock();
        match *change {
            Membership::Added(id) => joined.push((self.name, id)),
            Membership::Removed(id) => joined.retain(|held| *held != (self.name, id)),
            _ => {}
        }
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        let Signal::Load {
            worker,
            dp_rank,
            row,
            sampled_at_micros,
            signals,
        } = *signal
        else {
            return;
        };
        if self.name == "panics" {
            let panics = worker.0 == self.heard.panics_at.load(Ordering::Relaxed);
            assert!(!panics, "the case's own panic, at a report");
            self.heard.ahead.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let engine = self.engine.get().and_then(Weak::upgrade);
        let kept = engine.and_then(|engine| at_hand(&engine));
        let joined = self.heard.joined.lock().contains(&(self.name, worker));
        self.heard.told.lock().push(Told {
            worker,
            dp_rank,
            row,
            sampled_at_micros,
            at_hand: kept.map_or(0, |kept| Arc::as_ptr(&kept) as usize),
            joined,
            unnamed: signals == ReportSignals::NONE,
        });
    }
}

impl Picker for Keeps {
    fn name(&self) -> &'static str {
        self.name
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

/// The snapshot a decision reads under the current spec when the request supplies none.
fn at_hand(engine: &InProcess) -> Option<Arc<LoadSnapshot>> {
    let none = PublishedList::new(Arc::from(Vec::new()));
    let gives_none = asks(0, &none, None);
    let document = engine.in_force();
    let read = engine.under(&document).loads_read(&gives_none);
    read.snapshot().cloned()
}

/// Decisions under `least_load` read reports. Those under `random` do not.
fn keeping(preset: &str, behind_a_panic: bool) -> (Arc<InProcess>, Heard) {
    keeping_under(preset, behind_a_panic, false)
}

/// The 1 ms age limit on `queue` applies at decision time.
fn declare(document: &mut PolicySpec) {
    let signal = |unit: &str, max_age_ms| SignalSpec {
        unit: unit.into(),
        max_age_ms,
        across_ranks: AcrossRanks::default(),
    };
    let signals = &mut document.signals;
    signals.insert("held".into(), signal("tokens", None));
    signals.insert("queue".into(), signal("ms", Some(1)));
}

/// Even with signals declared, neither picker resolves a column.
fn keeping_under(preset: &str, behind_a_panic: bool, declared: bool) -> (Arc<InProcess>, Heard) {
    let (spec, heard, own) = keeping_spec(preset, 1, behind_a_panic, declared);
    let engine = Arc::new(InProcess::new(spec));
    own.set(Arc::downgrade(&engine)).expect("set once");
    (engine, heard)
}

type Own = Arc<OnceLock<Weak<InProcess>>>;

/// Set `Own` to the deciding engine so callbacks can inspect its snapshot.
/// With `behind_a_panic`, the engine calls `panics` before the shadow picker `keeps`.
fn keeping_spec(
    preset: &str,
    number: u64,
    behind_a_panic: bool,
    declared: bool,
) -> (AppliedSpec, Heard, Own) {
    let heard = Heard::default();
    let own = Arc::new(OnceLock::new());
    let mut stages = StageRegistry::builtin();
    for name in ["keeps", "panics"] {
        let (heard, own) = (Arc::clone(&heard), Arc::clone(&own));
        let added = stages.picker(name, move || -> Box<dyn Picker> {
            Box::new(Keeps {
                name,
                heard: Arc::clone(&heard),
                engine: Arc::clone(&own),
            })
        });
        added.expect("a free name");
    }
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    document.generation = number;
    if declared {
        declare(&mut document);
    }
    let profile = document.profiles.get_mut(preset);
    let profile = profile.expect("the preset's profile");
    if behind_a_panic {
        profile.pick = "panics".into();
        let mut twin = profile.clone();
        twin.pick = "keeps".into();
        document.profiles.insert("twin".into(), twin);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    } else {
        profile.pick = "keeps".into();
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    (spec.expect("the stages hold the pickers"), heard, own)
}

fn url(at: usize) -> String {
    format!("http://worker-{at}:8000")
}

/// Without a host override, list records use the worker's address fingerprint.
fn id(at: usize) -> WorkerId {
    worker_id(ready_worker(&url(at), MODEL).as_ref())
}

fn registry(workers: usize) -> Arc<WorkerRegistry> {
    let registry = Arc::new(WorkerRegistry::new());
    for at in 0..workers {
        let registered = registry.register(ready_worker(&url(at), MODEL));
        registered.expect("a free address");
    }
    registry
}

/// One registration covers all `ranks` without naming a rank of its own.
fn wide(at: usize, ranks: usize) -> Arc<dyn Worker> {
    let mut spec = WorkerSpec::new(url(at));
    spec.dp_size = Some(ranks);
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// Steps count milliseconds from the same origin across publications.
fn sample(step: u64) -> Instant {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    *ORIGIN.get_or_init(Instant::now) + Duration::from_millis(step)
}

/// `queued` counts waiting uncached tokens per worker.
fn reports(steps: &[u64], queued: i32) -> HashMap<String, WorkerLoadResponse> {
    let report = |step: u64| WorkerLoadResponse {
        sampled_at: Some(sample(step)),
        ..one_rank_load(queued, 0.1, 1_000.0)
    };
    let stated = steps.iter().enumerate();
    stated.map(|(at, &step)| (url(at), report(step))).collect()
}

/// Sample order here need not be delivery order. These pickers hold no signal columns.
fn told_since(heard: &Heard) -> Vec<Told> {
    let mut told = std::mem::take(&mut *heard.told.lock());
    assert!(told.iter().all(|word| word.joined), "behind its join");
    assert!(told.iter().all(|word| word.unnamed), "no column, no value");
    told.sort_by_key(|word| word.sampled_at_micros);
    told
}

fn steps_of(engine: &InProcess, told: &[Told]) -> Vec<(WorkerId, u64)> {
    let origin = engine.clock().micros(sample(0));
    let step = |word: &Told| (word.sampled_at_micros - origin) / 1_000;
    told.iter().map(|word| (word.worker, step(word))).collect()
}

/// From startup, reports must match list records except for age, computed at decision time.
#[tokio::test(start_paused = true)]
async fn a_stage_that_keeps_reports_is_told_each_report_as_a_record_states_it() {
    let (engine, heard) = keeping("least_load", false);
    let registry = registry(2);
    let prefill = <BasicWorkerBuilder>::new(url(2))
        .worker_type(WorkerType::Prefill)
        .model(ModelCard::new(MODEL))
        .dp_config(1, 2)
        .health_config(no_health_check())
        .build();
    prefill.set_status(WorkerStatus::Ready);
    let prefill: Arc<dyn Worker> = Arc::new(prefill);
    let registered = registry.register(Arc::clone(&prefill));
    registered.expect("a free address");
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    // A rank's report stands under the rank's own address.
    let mut stated = reports(&[1, 2, 3], 4_096);
    let third = stated.remove(&url(2)).expect("the third report");
    stated.insert(prefill.url().to_string(), third);
    let second = stated.get_mut(&url(1)).expect("the second report");
    let mut rank = second.loads[0].clone();
    rank.dp_rank = 1;
    second.loads.push(rank);
    second.dp_rank_count = 2;
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;

    let told = told_since(&heard);
    assert_eq!(told.len(), 3, "one report a standing worker");
    let worker = |at: usize| registry.get_by_url(&url(at)).expect("a worker");
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(worker).chain([prefill]).collect();
    let snapshot = at_hand(&engine).expect("the snapshot at hand");
    let (spec, clock) = (engine.standing_spec(), engine.clock());
    let live = Live::at(spec.engine(), clock, Instant::now(), Some(&snapshot), None);
    let members = engine.pool_members(&list);
    for (position, word) in (0..).zip(&told) {
        let record = members.records(spec, clock).read(&list, &live, position);
        let record = record.expect("the worker's record");
        let at_rest = LoadRow {
            report_age_ms: 0,
            ..record.load.expect("its report")
        };
        let stated = (record.id, record.dp_rank, at_rest);
        assert_eq!((word.worker, word.dp_rank, word.row), stated, "{position}");
        assert_eq!(word.sampled_at_micros, record.load_sampled_at_micros);
        let waiting = if position == 1 { 8_192 } else { 4_096 };
        assert_eq!(word.row.waiting_uncached_tokens, waiting, "{position}");
    }
    let rates = (told[0].row.live_rate, told[2].row.live_rate);
    assert_eq!(rates, (1_000, 0), "a prefill states no such rate");
    let ranks: Vec<u16> = told.iter().map(|word| word.dp_rank).collect();
    assert_eq!(ranks, [0, 0, 1], "each under its rank");
    task.abort();
}

/// With no load or signal reads, decisions get no fallback snapshot even if a stage gets reports.
#[tokio::test(start_paused = true)]
async fn a_document_that_reads_no_report_reads_the_channel_for_its_stage_alone() {
    let (engine, heard) = keeping("random", false);
    let needs = engine.spec().needs();
    assert!(!needs.loads && !needs.signal_cells, "the preset reads none");
    engine.set_registry(registry(2) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 2)]);

    feed.publish(&reports(&[1, 3], 0));
    settle().await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(1), 3)]);
    assert!(
        at_hand(&engine).is_none(),
        "none stands for a decision to read"
    );
    task.abort();
}

/// On a spec change, upkeep rereads the registry before taking the same channel again.
#[tokio::test(start_paused = true)]
async fn a_new_documents_stage_is_told_each_report_at_the_next_upkeep() {
    let engine = Arc::new(InProcess::new(stock("random", 1)));
    engine.set_registry(registry(2) as Arc<dyn Members>);
    let (_feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;

    let (next, heard, own) = keeping_spec("least_load", 2, false, false);
    own.set(Arc::downgrade(&engine)).expect("set once");
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");
    assert!(told_since(&heard).is_empty(), "none ahead of the upkeep");
    sleep(Duration::from_secs(1)).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 2)]);
    task.abort();
}

/// Here a registry read panic leaves the handover with old records that kept no reports.
#[tokio::test(start_paused = true)]
async fn a_whole_read_made_again_tells_each_report_at_its_upkeep() {
    let engine = Arc::new(InProcess::new(stock("random", 1)));
    let host = Counted::over(registry(2), false);
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let (_feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;

    let (next, heard, own) = keeping_spec("least_load", 2, false, false);
    own.set(Arc::downgrade(&engine)).expect("set once");
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");
    host.panics.store(true, Ordering::Relaxed);
    sleep(Duration::from_secs(1)).await;
    assert_eq!(engine.upkeep_faults(), 1, "the whole read panicked");
    assert!(told_since(&heard).is_empty(), "none behind a read not made");

    host.panics.store(false, Ordering::Relaxed);
    sleep(Duration::from_secs(1)).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(stated(0), 1), (stated(1), 2)]);
    task.abort();
}

/// At startup the failed read leaves no joined workers. The retry replays the kept snapshot.
#[tokio::test(start_paused = true)]
async fn a_first_whole_read_made_again_tells_each_report_at_its_upkeep() {
    let (engine, heard) = keeping("least_load", false);
    let host = Counted::over(registry(2), false);
    host.panics.store(true, Ordering::Relaxed);
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let (_feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(engine.upkeep_faults(), 1, "the first whole read panicked");
    assert!(told_since(&heard).is_empty(), "none behind a read not made");

    host.panics.store(false, Ordering::Relaxed);
    sleep(Duration::from_secs(1)).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(stated(0), 1), (stated(1), 2)]);
    task.abort();
}

/// The first list fill applies the spec after the task has read the registry.
#[derive(Debug)]
struct AppliesAtAFill {
    program: Arc<Program>,
    engine: Own,
    next: Mutex<Option<AppliedSpec>>,
}

impl ModelLists for AppliesAtAFill {
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
        let next = self.next.lock().take();
        let engine = self.engine.get().and_then(Weak::upgrade);
        if let (Some(next), Some(engine)) = (next, engine) {
            let applied = engine.apply(next);
            applied.expect("a number above the standing one");
        }
        self.program.lists_of(model, hand);
    }
}

/// The old records keep no reports. Rebuild them before taking the channel again.
#[tokio::test(start_paused = true)]
async fn a_document_put_in_force_inside_a_step_is_told_each_report_at_the_next() {
    let engine = Arc::new(InProcess::new(stock("random", 1)));
    let program = Program::of(2);
    engine.set_registry(handed(&program.registry));
    let (next, heard, own) = keeping_spec("least_load", 2, false, false);
    own.set(Arc::downgrade(&engine)).expect("set once");
    engine.set_lists(Arc::new(AppliesAtAFill {
        program,
        engine: Arc::clone(&own),
        next: Mutex::new(Some(next)),
    }));
    let (_feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(engine.spec().generation(), 2, "in force inside the step");
    assert!(told_since(&heard).is_empty(), "none at the step it came in");
    sleep(Duration::from_secs(1)).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 2)]);
    task.abort();
}

/// During delivery here, `at_hand` sees the previous snapshot or none on the first publication.
#[tokio::test(start_paused = true)]
async fn a_report_is_told_ahead_of_the_snapshot_a_decision_reads() {
    let (engine, heard) = keeping("least_load", false);
    engine.set_registry(registry(2) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let kept = |told: Vec<Told>| -> Vec<usize> { told.iter().map(|word| word.at_hand).collect() };
    assert_eq!(kept(told_since(&heard)), [0, 0], "no snapshot at hand yet");

    let first = at_hand(&engine).expect("the first snapshot");
    feed.publish(&reports(&[3, 4], 0));
    settle().await;
    let first = Arc::as_ptr(&first) as usize;
    assert_eq!(kept(told_since(&heard)), [first, first]);
    let second = at_hand(&engine).expect("the second snapshot");
    assert_ne!(
        Arc::as_ptr(&second) as usize,
        first,
        "kept behind the telling"
    );
    task.abort();
}

/// A missing row preserves the last sample for comparison. Returning to an earlier sample counts.
#[tokio::test(start_paused = true)]
async fn a_report_is_told_once_and_a_new_sample_of_the_same_counts_again() {
    let (engine, heard) = keeping("least_load", false);
    engine.set_registry(registry(3) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2, 3], 512));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 2), (id(2), 3)]);

    feed.publish(&reports(&[1, 2, 4], 512));
    settle().await;
    let told = told_since(&heard);
    assert_eq!(steps_of(&engine, &told), [(id(2), 4)]);
    assert_eq!(told[0].row.waiting_uncached_tokens, 512);

    feed.publish(&reports(&[1, 2, 4], 512));
    settle().await;
    assert_eq!(told_since(&heard), [], "no report is new");

    let mut lacking = reports(&[1, 2, 4], 512);
    lacking.remove(&url(2)).expect("the third report");
    for stated in [lacking, reports(&[1, 2, 4], 512)] {
        feed.publish(&stated);
        settle().await;
        assert_eq!(told_since(&heard), [], "told once");
    }
    feed.publish(&reports(&[1, 2, 3], 512));
    settle().await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(2), 3)]);
    task.abort();
}

/// The channel retains one snapshot and gives the stage no indication of a skipped report.
#[tokio::test(start_paused = true)]
async fn of_two_publications_between_two_turns_the_later_report_is_told() {
    let (engine, heard) = keeping("least_load", false);
    engine.set_registry(registry(1) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1], 100));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 1)]);

    feed.publish(&reports(&[2], 200));
    feed.publish(&reports(&[3], 300));
    settle().await;
    let told = told_since(&heard);
    assert_eq!(steps_of(&engine, &told), [(id(0), 3)], "the later one");
    assert_eq!(told[0].row.waiting_uncached_tokens, 300);
    task.abort();
}

/// A join or replacement makes the same report new here. Removal stops delivery for that worker.
#[tokio::test(start_paused = true)]
async fn the_workers_the_task_told_as_joined_are_told_their_reports() {
    let (engine, heard) = keeping("least_load", false);
    let registry = registry(2);
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2, 3], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 2)], "the third does not stand");

    let joined = registry.register(ready_worker(&url(2), MODEL));
    joined.expect("a free address");
    feed.publish(&reports(&[1, 2, 3], 0));
    settle().await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(2), 3)]);

    let mut lacking = reports(&[5, 0, 6], 0);
    lacking.remove(&url(1)).expect("the second report");
    feed.publish(&lacking);
    settle().await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 5), (id(2), 6)], "none of the second");

    let first = registry.get_id_by_url(&url(0)).expect("a worker there");
    registry.remove(&first).expect("the worker was removed");
    feed.publish(&reports(&[7, 8, 9], 0));
    settle().await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(1), 8), (id(2), 9)], "the first is gone");

    let second = registry.get_id_by_url(&url(1)).expect("a worker there");
    let replacement = ready_worker(&url(1), MODEL);
    assert!(registry.replace(&second, replacement), "it stands");
    feed.publish(&reports(&[7, 8, 9], 0));
    settle().await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(1), 8)], "once more behind its replacement");
    task.abort();

    let (alone, heard) = keeping("least_load", false);
    let (feed, channel) = monitor(&reports(&[1, 2], 0));
    alone.set_loads(channel);
    let task = running(&alone).await;
    assert!(at_hand(&alone).is_some(), "the snapshot is kept");
    assert_eq!(told_since(&heard), [], "no registry, no report told");

    // The task starts following a late registry at the next upkeep.
    alone.set_registry(self::registry(2) as Arc<dyn Members>);
    feed.publish(&reports(&[1, 3], 0));
    settle().await;
    assert_eq!(told_since(&heard), [], "no worker is told as joined yet");
    // No previous upkeep missed a full read, so this one does not replay the snapshot at hand.
    sleep(Duration::from_secs(1)).await;
    assert_eq!(told_since(&heard), [], "a first read tells no snapshot");
    feed.publish(&reports(&[1, 3], 0));
    settle().await;
    let told = steps_of(&alone, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 3)], "the first one too");
    task.abort();
}

/// Counts subscriptions, full reads and worker ID queries. On an open channel, `own_words`
/// substitutes a two-event feed so the test can force lag without announcing new workers.
struct Counted {
    registry: Arc<WorkerRegistry>,
    asks: AtomicUsize,
    one_id: bool,
    closed: AtomicBool,
    panics: AtomicBool,
    words: broadcast::Sender<WorkerEvent>,
    own_words: AtomicBool,
}

impl Counted {
    fn over(registry: Arc<WorkerRegistry>, one_id: bool) -> Arc<Self> {
        Arc::new(Self {
            registry,
            asks: AtomicUsize::new(0),
            one_id,
            closed: AtomicBool::new(false),
            panics: AtomicBool::new(false),
            words: broadcast::channel(2).0,
            own_words: AtomicBool::new(false),
        })
    }

    fn asks(&self) -> usize {
        self.asks.load(Ordering::Relaxed)
    }
}

const ONE: WorkerId = WorkerId(77);

fn stated(at: usize) -> WorkerId {
    WorkerId(id(at).0.wrapping_add(7))
}

impl Members for Counted {
    fn events(&self) -> Receiver<WorkerEvent> {
        self.asks.fetch_add(1, Ordering::Relaxed);
        if self.closed.load(Ordering::Relaxed) {
            // Its sender is dropped here.
            return broadcast::channel(1).1;
        }
        if self.own_words.load(Ordering::Relaxed) {
            return self.words.subscribe();
        }
        Members::events(&*self.registry)
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        self.asks.fetch_add(1, Ordering::Relaxed);
        assert!(!self.panics.load(Ordering::Relaxed), "the host's own code");
        Members::standing(&*self.registry)
    }

    fn facts_of(&self, worker: &Arc<dyn Worker>) -> FixedFacts {
        self.asks.fetch_add(1, Ordering::Relaxed);
        let own = WorkerId(worker_id(worker.as_ref()).0.wrapping_add(7));
        FixedFacts {
            id: Some(if self.one_id { ONE } else { own }),
            ..FixedFacts::default()
        }
    }
}

/// With no registry events ready, delivery uses the IDs the host supplied at join.
#[tokio::test(start_paused = true)]
async fn a_telling_asks_the_registry_nothing() {
    let (engine, heard) = keeping("least_load", false);
    let counted = Counted::over(registry(2), false);
    engine.set_registry(Arc::clone(&counted) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(stated(0), 1), (stated(1), 2)]);
    let started = counted.asks();
    for step in [3, 5, 7] {
        feed.publish(&reports(&[step, step + 1], 0));
        settle().await;
        let told = steps_of(&engine, &told_since(&heard));
        assert_eq!(told, [(stated(0), step), (stated(1), step + 1)]);
    }
    assert_eq!(counted.asks(), started, "no ask of the host at a snapshot");
    task.abort();
}

/// Reports continue while a closed subscription or failed read awaits the next one-second upkeep.
#[tokio::test(start_paused = true)]
async fn a_telling_leaves_what_the_follow_owes_to_the_upkeep() {
    let (engine, heard) = keeping("least_load", false);
    let counted = Counted::over(registry(2), false);
    counted.closed.store(true, Ordering::Relaxed);
    engine.set_registry(Arc::clone(&counted) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let both = |step: u64| [(stated(0), step), (stated(1), step + 1)];
    assert_eq!(steps_of(&engine, &told_since(&heard)), both(1));
    // One subscription, one full read and two worker IDs.
    assert_eq!(counted.asks(), 4, "the follow's start");

    for step in [3, 5, 7] {
        feed.publish(&reports(&[step, step + 1], 0));
        settle().await;
        assert_eq!(steps_of(&engine, &told_since(&heard)), both(step));
    }
    assert_eq!(counted.asks(), 4, "no subscription, no read at a snapshot");
    sleep(Duration::from_secs(1)).await;
    assert_eq!(counted.asks(), 8, "both at the next upkeep");

    counted.closed.store(false, Ordering::Relaxed);
    counted.panics.store(true, Ordering::Relaxed);
    sleep(Duration::from_secs(1)).await;
    assert_eq!((counted.asks(), engine.upkeep_faults()), (10, 1));
    for step in [9, 11, 13] {
        feed.publish(&reports(&[step, step + 1], 0));
        settle().await;
        assert_eq!(steps_of(&engine, &told_since(&heard)), both(step));
    }
    let owed = (counted.asks(), engine.upkeep_faults());
    assert_eq!(owed, (10, 1), "the read is tried again at no snapshot");
    sleep(Duration::from_secs(1)).await;
    let tried = (counted.asks(), engine.upkeep_faults());
    assert_eq!(tried, (11, 2), "at the next upkeep alone");
    task.abort();
}

/// Even if the task handles the snapshot first, lag calls for a full read before delivery.
#[tokio::test(start_paused = true)]
async fn a_telling_that_hears_of_dropped_words_reads_the_registry_whole() {
    let (engine, heard) = keeping("least_load", false);
    let counted = Counted::over(registry(1), false);
    counted.own_words.store(true, Ordering::Relaxed);
    engine.set_registry(Arc::clone(&counted) as Arc<dyn Members>);
    let mut steps = vec![1];
    let (feed, channel) = monitor(&reports(&steps, 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(stated(0), 1)]);

    let standing = Members::standing(&*counted.registry);
    let (first_id, first) = standing.into_iter().next().expect("the first worker");
    let mut every = vec![(stated(0), 1)];
    for at in 1..=16 {
        let joined = counted.registry.register(ready_worker(&url(at), MODEL));
        joined.expect("a free address");
        // Only the full read reveals the join. Rebuilding all records also resets deduplication.
        for _ in 0..3 {
            let word = WorkerEvent::Registered {
                worker_id: first_id.clone(),
                worker: Arc::clone(&first),
            };
            assert!(counted.words.send(word).is_ok(), "a subscription stands");
        }
        steps.push(10 + at as u64);
        every.push((stated(at), 10 + at as u64));
        feed.publish(&reports(&steps, 0));
        settle().await;
        let told = steps_of(&engine, &told_since(&heard));
        assert_eq!(told, every, "the worker {at}, behind a whole read");
    }
    task.abort();
}

/// While `left` is positive, each `facts_of` call tries to resend the first worker's registration.
/// `at_hand` records the decision snapshot's address at each call, or zero for none.
struct Echoing {
    registry: Arc<WorkerRegistry>,
    words: broadcast::Sender<WorkerEvent>,
    left: AtomicUsize,
    engine: Weak<InProcess>,
    at_hand: Mutex<Vec<usize>>,
}

impl Echoing {
    /// Repeating this registration with the same object and ID sends no join to stages.
    fn say(&self) {
        let standing = Members::standing(&*self.registry);
        let first = standing.into_iter().next();
        let (worker_id, worker) = first.expect("a standing worker");
        drop(
            self.words
                .send(WorkerEvent::Registered { worker_id, worker }),
        );
    }
}

impl Members for Echoing {
    fn events(&self) -> Receiver<WorkerEvent> {
        self.words.subscribe()
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        Members::standing(&*self.registry)
    }

    fn facts_of(&self, _worker: &Arc<dyn Worker>) -> FixedFacts {
        let kept = self.engine.upgrade().and_then(|engine| at_hand(&engine));
        let kept = kept.map_or(0, |kept| Arc::as_ptr(&kept) as usize);
        self.at_hand.lock().push(kept);
        // One thread runs the task and this answer.
        let left = self.left.load(Ordering::Relaxed);
        if left > 0 {
            self.left.store(left - 1, Ordering::Relaxed);
            self.say();
        }
        FixedFacts::default()
    }
}

/// The task must make the snapshot available before the chain of new registrations runs out.
#[tokio::test(start_paused = true)]
async fn a_telling_hears_no_more_words_than_stood_ready_at_its_start() {
    let (engine, heard) = keeping("least_load", false);
    let host = Arc::new(Echoing {
        registry: registry(1),
        words: broadcast::channel(8).0,
        left: AtomicUsize::new(0),
        engine: Arc::downgrade(&engine),
        at_hand: Mutex::default(),
    });
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 1)]);

    host.left.store(40, Ordering::Relaxed);
    host.say();
    feed.publish(&reports(&[2], 0));
    settle().await;
    assert_eq!(host.left.load(Ordering::Relaxed), 0, "every word was heard");
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 2)]);
    let second = at_hand(&engine).expect("the second snapshot");
    let last = host.at_hand.lock().last().copied();
    let second = Arc::as_ptr(&second) as usize;
    assert_eq!(last, Some(second), "kept ahead of the last word");
    task.abort();
}

/// Ready joins must precede report delivery on both publication and channel handover.
#[tokio::test(start_paused = true)]
async fn a_worker_registered_beside_a_publication_is_told_its_report() {
    let (engine, heard) = keeping("least_load", false);
    let registry = registry(1);
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let mut steps = vec![1];
    let (feed, channel) = monitor(&reports(&steps, 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 1)]);

    for at in 1..=32 {
        let joined = registry.register(ready_worker(&url(at), MODEL));
        joined.expect("a free address");
        steps.push(10 + at as u64);
        feed.publish(&reports(&steps, 0));
        settle().await;
        let told = steps_of(&engine, &told_since(&heard));
        assert_eq!(told, [(id(at), 10 + at as u64)], "the worker {at}");
    }

    let mut monitors = Vec::new();
    for at in 33..=48 {
        let joined = registry.register(ready_worker(&url(at), MODEL));
        joined.expect("a free address");
        steps.push(10 + at as u64);
        let (next, channel) = monitor(&reports(&steps, 0));
        engine.set_loads(channel);
        monitors.push(next);
        sleep(Duration::from_secs(1)).await;
        let told = steps_of(&engine, &told_since(&heard));
        assert_eq!(told, [(id(at), 10 + at as u64)], "the worker {at}");
    }
    task.abort();
}

/// Overlapping registrations make the shared ID ambiguous until one worker leaves.
#[tokio::test(start_paused = true)]
async fn of_two_workers_under_one_id_neither_is_told_until_one_stands_alone() {
    let (engine, heard) = keeping("least_load", false);
    let counted = Counted::over(registry(1), true);
    engine.set_registry(Arc::clone(&counted) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(ONE, 1)]);

    let next = counted.registry.register(ready_worker(&url(1), MODEL));
    next.expect("a free address");
    feed.publish(&reports(&[3, 4], 0));
    settle().await;
    assert_eq!(told_since(&heard), [], "two workers under one id");

    let first = counted.registry.get_id_by_url(&url(0));
    let removed = counted.registry.remove(&first.expect("a worker there"));
    removed.expect("the worker was removed");
    feed.publish(&reports(&[5, 6], 0));
    settle().await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(ONE, 6)], "the one that stands alone");
    task.abort();
}

/// Even a complete report's resident count can overflow `i64`. Clamp the row in every build.
#[tokio::test(start_paused = true)]
async fn a_report_past_what_one_sum_holds_is_told_as_the_rows_most() {
    let (engine, heard) = keeping("least_load", false);
    engine.set_registry(registry(2) as Arc<dyn Members>);
    let mut stated = reports(&[1, 2], 0);
    let rank = |resident: i64| SchedulerLoadSnapshot {
        num_resident_tokens: Some(resident),
        ..SchedulerLoadSnapshot::default()
    };
    let second = stated.get_mut(&url(1)).expect("the second report");
    second.loads = vec![rank(i64::MAX), rank(1)];
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = told_since(&heard);
    assert_eq!(steps_of(&engine, &told), [(id(0), 1), (id(1), 2)]);
    let most = told[1].row;
    assert_eq!(
        (most.resident_tokens, most.resident_counted),
        (u32::MAX, true)
    );
    assert_eq!(engine.upkeep_faults(), 0, "no conversion panics");
    assert!(!task.is_finished(), "the task goes on");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn each_push_of_one_rank_is_told_at_the_silent_ranks_sample() {
    let (engine, heard) = keeping("least_load", false);
    let worker = wide(0, 2);
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(&worker))
        .expect("a free address");
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        readers,
        1,
        false,
        false,
    ));
    engine.set_registry(registry as Arc<dyn Members>);
    let published = monitor.subscribe();
    engine.set_loads(monitor.subscribe());
    let task = running(&engine).await;
    let waiting = |waiting_requests| EngineLoad {
        waiting_requests,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load(&worker, 1, &waiting(1), sample(0));
    for queued in 1..4 {
        let at = sample(1_000 * u64::from(queued));
        monitor.apply_pushed_load(&worker, 0, &waiting(queued), at);
        monitor.flush_pushed_for_test();
        settle().await;
        let snapshot = Arc::clone(&published.borrow());
        let (report, _) = snapshot.report(&url(0)).expect("the pushed report");
        let silent = report.loads[1].sampled_at.expect("rank 1's sample");
        let told = told_since(&heard);
        let words: Vec<_> = told
            .iter()
            .map(|word| (word.row.queued, word.sampled_at_micros))
            .collect();
        let silent = engine.clock().micros(silent);
        assert_eq!(words, [(queued + 1, silent)], "push {queued}");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_poll_at_the_last_push_instant_tells_each_change_of_ranks_once() {
    let (engine, heard) = keeping("least_load", false);
    let workers = registry(0);
    workers.register(wide(0, 2)).expect("a free address");
    engine.set_registry(workers as Arc<dyn Members>);
    let (feed, channel) = monitor(&HashMap::new());
    engine.set_loads(channel.clone());
    let mut task = pin!(engine.run());
    let origin = engine.clock().micros(sample(0));
    for (step, (report, expected)) in poll_steps(sample(20)).enumerate() {
        let reports = report.into_iter().map(|row| (url(0), row)).collect();
        feed.publish(&reports);
        let pending = poll_fn(|cx| Poll::Ready(task.as_mut().poll(cx).is_pending()));
        assert!(pending.await);
        let kept = at_hand(&engine).expect("the task kept this snapshot");
        assert!(Arc::ptr_eq(&kept, &channel.borrow()));
        let told = told_since(&heard);
        let words: Vec<_> = told
            .iter()
            .map(|word| (word.row.queued, word.sampled_at_micros - origin))
            .collect();
        let expected = expected.map(|(sum, at)| (sum, engine.clock().micros(at) - origin));
        assert_eq!(words, expected.as_slice(), "publication {step}");
    }
}

/// Catch and count each stage panic per report. The failed report still counts as told.
#[tokio::test(start_paused = true)]
async fn a_stage_that_panics_at_a_report_takes_none_from_the_stage_behind_it() {
    let (engine, heard) = keeping("least_load", true);
    engine.set_registry(registry(3) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2, 3], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 2), (id(2), 3)]);
    let ahead = || (heard.ahead.load(Ordering::Relaxed), engine.upkeep_faults());
    assert_eq!(ahead(), (3, 0), "both stages, whole");

    // Vary which report triggers the stage panic so delivery order cannot hide a missed report.
    for (round, at) in (1..).zip(0..3) {
        heard.panics_at.store(id(at).0, Ordering::Relaxed);
        let step = 10 * round;
        feed.publish(&reports(&[step, step + 1, step + 2], 0));
        settle().await;
        let told = steps_of(&engine, &told_since(&heard));
        let whole = [(id(0), step), (id(1), step + 1), (id(2), step + 2)];
        assert_eq!(told, whole, "the stage behind is told every report");
        let heard = 3 + 2 * round as usize;
        assert_eq!(ahead(), (heard, round), "it misses that report alone");
    }
    let kept = at_hand(&engine).expect("the snapshot is kept");
    let second = kept.report(&url(1)).map(|(_, at)| at);
    assert_eq!(second, Some(sample(31)), "the newest one");

    feed.publish(&reports(&[30, 31, 32], 0));
    settle().await;
    assert_eq!(told_since(&heard), [], "nothing is told twice");
    assert_eq!(ahead(), (9, 3), "the report is not tried again");

    feed.publish(&reports(&[30, 31, 40], 0));
    settle().await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(2), 40)]);
    assert_eq!(ahead(), (9, 4), "its next sample");
    task.abort();
}

/// Without a stage that keeps reports, the follow stores no worker details for report delivery.
#[test]
fn a_document_with_no_stage_that_keeps_reports_reads_nothing_of_a_worker_for_a_telling() {
    let read = |engine: &InProcess| {
        engine.set_registry(registry(3) as Arc<dyn Members>);
        let mut members = None;
        engine.follow_registry(&mut members);
        let follow = members.as_ref().expect("the follow of the registry");
        follow.joined().count()
    };
    let plain = InProcess::new(stock("random", 1));
    assert_eq!(read(&plain), 0, "nothing is read for a telling");
    let (keeps, _heard) = keeping("random", false);
    assert_eq!(read(&keeps), 3, "each worker's, for the stage that keeps");
}

/// Each `standing` call lends fresh objects under the same IDs without retaining them.
struct Lends {
    registry: Arc<WorkerRegistry>,
    lent: Mutex<Vec<Weak<dyn Worker>>>,
}

impl Members for Lends {
    fn events(&self) -> Receiver<WorkerEvent> {
        Members::events(&*self.registry)
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        let anew = |(id, worker): (ObjectId, Arc<dyn Worker>)| {
            let lent = ready_worker(worker.url(), MODEL);
            self.lent.lock().push(Arc::downgrade(&lent));
            (id, lent)
        };
        let standing = Members::standing(&*self.registry);
        standing.into_iter().map(anew).collect()
    }

    fn facts_of(&self, _worker: &Arc<dyn Worker>) -> FixedFacts {
        FixedFacts::default()
    }
}

/// Delivery relies on facts read at join, so the worker object need not survive the call.
#[tokio::test(start_paused = true)]
async fn a_worker_object_its_host_keeps_no_longer_than_a_call_is_still_told() {
    let (engine, heard) = keeping("least_load", false);
    let host = Arc::new(Lends {
        registry: registry(2),
        lent: Mutex::default(),
    });
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let lent = std::mem::take(&mut *host.lent.lock());
    let gone = lent.iter().all(|worker| worker.upgrade().is_none());
    assert!(!lent.is_empty() && gone, "no object outlives its answer");
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 2)], "by what the follow read");
    feed.publish(&reports(&[3, 4], 0));
    settle().await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(
        told,
        [(id(0), 3), (id(1), 4)],
        "and at each snapshot behind"
    );
    task.abort();
}

/// Repeat because the task may select membership or publication first.
#[tokio::test(start_paused = true)]
async fn a_telling_hears_every_word_that_stood_ready_and_not_the_first_alone() {
    let (engine, heard) = keeping("least_load", false);
    let registry = registry(1);
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let mut steps = vec![1];
    let (feed, channel) = monitor(&reports(&steps, 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 1)]);

    for round in 0..16 {
        let three = [1, 2, 3].map(|nth| 3 * round + nth);
        for at in three {
            let joined = registry.register(ready_worker(&url(at), MODEL));
            joined.expect("a free address");
            steps.push(10 + at as u64);
        }
        feed.publish(&reports(&steps, 0));
        settle().await;
        let told = steps_of(&engine, &told_since(&heard));
        let each = three.map(|at| (id(at), 10 + at as u64));
        assert_eq!(told, each, "the three of round {round}");
    }
    task.abort();
}

/// Compare the original instants even when the engine clock reports the same microsecond.
#[tokio::test(start_paused = true)]
async fn two_sample_instants_inside_one_microsecond_are_two_reports() {
    let (engine, heard) = keeping("least_load", false);
    engine.set_registry(registry(1) as Arc<dyn Members>);
    let (clock, nanosecond) = (engine.clock(), Duration::from_nanos(1));
    let mut first = sample(1);
    if clock.micros(first) != clock.micros(first + nanosecond) {
        first += nanosecond;
    }
    let second = first + nanosecond;
    assert_eq!(clock.micros(first), clock.micros(second));
    let sampled = |at: Instant| {
        let mut stated = reports(&[1], 0);
        let report = stated.get_mut(&url(0)).expect("the worker's report");
        report.sampled_at = Some(at);
        stated
    };
    let (feed, channel) = monitor(&sampled(first));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let earlier = told_since(&heard);
    feed.publish(&sampled(second));
    settle().await;
    let later = told_since(&heard);
    assert_eq!((earlier.len(), later.len()), (1, 1), "each is told");
    let micros = [earlier[0], later[0]].map(|told| told.sampled_at_micros);
    assert_eq!(micros[0], micros[1], "inside one microsecond");

    feed.publish(&sampled(second));
    settle().await;
    assert_eq!(told_since(&heard), [], "the one told last");
    task.abort();
}

/// Worker ID, whether signals equal `ReportSignals::NONE`, then `held` and `queue` with sample
/// times in microseconds. Missing names, wrong units and out-of-range values leave cells empty
/// even if the previous report filled them. Two empty cells alone do not imply `NONE`.
type Named = Arc<Mutex<Vec<(WorkerId, bool, [Option<(f64, u64)>; 2])>>>;

#[derive(Debug)]
struct KeepsNamed {
    columns: [SignalColumn; 2],
    heard: Named,
}

impl Lifecycle for KeepsNamed {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        let Signal::Load {
            worker, signals, ..
        } = *signal
        else {
            return;
        };
        let told = |column: &SignalColumn| {
            let cell = column.told(signals)?;
            Some((cell.value, cell.sampled_at_micros))
        };
        let stated = self.columns.each_ref().map(told);
        let none = signals == ReportSignals::NONE;
        self.heard.lock().push((worker, none, stated));
    }
}

impl Picker for KeepsNamed {
    fn name(&self) -> &'static str {
        "keeps-named"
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

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..Needs::default()
        }
    }
}

fn keeping_named() -> (Arc<InProcess>, Named) {
    let heard = Named::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker_with("keeps-named", move |build| {
        Ok(Box::new(KeepsNamed {
            columns: [build.signal_column("held")?, build.signal_column("queue")?],
            heard: Arc::clone(&kept),
        }))
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "keeps-named".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (Arc::new(engine), heard)
}

/// A value's age in milliseconds is relative to its rank's sample, here the report time.
fn named(name: &str, unit: &str, value: f64, age_ms: Option<u32>) -> NamedValue {
    NamedValue {
        name: name.into(),
        unit: unit.into(),
        value,
        age_ms,
    }
}

/// Values and sample times must match list cells. Delivery ignores the decision's age limit.
#[tokio::test(start_paused = true)]
async fn a_stage_that_keeps_a_column_is_told_what_each_report_states_under_it() {
    let (engine, heard) = keeping_named();
    // Worker 4 declares width two. Its values sum by default. Both lack ages and use report time.
    // Worker 5 lists one rank but counts two. Worker 6 lists two without a declared width.
    // Workers 5 and 6 state `held`, but neither report is whole, so each is told as
    // `ReportSignals::NONE`.
    let registry = registry(4);
    for worker in [
        wide(4, 2),
        ready_worker(&url(5), MODEL),
        ready_worker(&url(6), MODEL),
    ] {
        registry.register(worker).expect("a free address");
    }
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let mut stated = reports(&[1, 2, 3, 4, 5, 6, 7], 0);
    let mut state = |at: usize, values: Vec<NamedValue>| {
        let report = stated.get_mut(&url(at)).expect("the worker's report");
        report.loads[0].values = values;
    };
    let aged = named("queue", "ms", 3.0, Some(5_000));
    state(0, vec![named("held", "tokens", 7.0, None), aged]);
    state(1, vec![named("queue", "ms", 9.0, None)]);
    state(2, vec![named("held", "tokens", 11.0, None)]);
    let far = named("queue", "ms", 1e16, None);
    state(3, vec![named("held", "bytes", 1.0, None), far]);
    state(4, vec![named("held", "tokens", 2.0, None)]);
    state(5, vec![named("held", "tokens", 6.0, None)]);
    state(6, vec![named("held", "tokens", 8.0, None)]);
    for at in [4, 6] {
        let report = stated.get_mut(&url(at)).expect("the worker's report");
        let mut rank = report.loads[0].clone();
        rank.dp_rank = 1;
        report.loads.push(rank);
        report.dp_rank_count = 2;
    }
    stated
        .get_mut(&url(5))
        .expect("the sixth report")
        .dp_rank_count = 2;
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;

    let ids: Vec<WorkerId> = (0..7).map(id).collect();
    let place = |worker: WorkerId| ids.iter().position(|id| *id == worker);
    let mut told = std::mem::take(&mut *heard.lock());
    told.sort_by_key(|word| place(word.0));
    let at = |step: u64| engine.clock().micros(sample(step));
    let whole = [
        (
            ids[0],
            false,
            // No underflow where the sample stands before the clock's origin.
            [
                Some((7.0, at(1))),
                Some((3.0, at(1).saturating_sub(5_000_000))),
            ],
        ),
        (ids[1], false, [None, Some((9.0, at(2)))]),
        (ids[2], false, [Some((11.0, at(3))), None]),
        (ids[3], false, [None, None]),
        (ids[4], false, [Some((4.0, at(5))), None]),
        (ids[5], true, [None, None]),
        (ids[6], true, [None, None]),
    ];
    assert_eq!(told, whole, "each report's own values, by their columns");

    let worker = |at: usize| registry.get_by_url(&url(at)).expect("a worker");
    let list: Arc<[Arc<dyn Worker>]> = (0..7).map(worker).collect();
    let snapshot = at_hand(&engine).expect("the snapshot at hand");
    let (spec, clock) = (engine.standing_spec(), engine.clock());
    let live = Live::at(spec.engine(), clock, Instant::now(), Some(&snapshot), None);
    let members = engine.pool_members(&list);
    let lent = members.records(spec, clock).cells(&list, &live);
    let lent = lent.expect("the list's cells");
    let cells = lent.cells().expect("the cells of the snapshot");
    let read =
        |cell: &SignalCell| (!cell.is_none()).then_some((cell.value, cell.sampled_at_micros));
    for (position, (_, _, stated)) in (0..).zip(&told) {
        let row = cells.row(position).expect("the worker's row");
        assert_eq!(*stated, [read(&row[0]), read(&row[1])], "{position}");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_document_whose_stages_keep_no_column_is_told_no_named_value() {
    let (engine, heard) = keeping_under("random", false, true);
    engine.set_registry(registry(1) as Arc<dyn Members>);
    let mut stated = reports(&[1], 0);
    let report = stated.get_mut(&url(0)).expect("the worker's report");
    let both = [
        named("held", "tokens", 7.0, None),
        named("queue", "ms", 3.0, None),
    ];
    report.loads[0].values = both.into();
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1)], "the report is told");
    task.abort();
}

/// The scorer resolves both columns at build time. Only `keeps` opts it into report delivery.
#[derive(Debug)]
struct ReadsNamed {
    keeps: bool,
}

impl Lifecycle for ReadsNamed {
    fn keeps_loads(&self) -> bool {
        self.keeps
    }
}

impl Scorer for ReadsNamed {
    fn name(&self) -> &'static str {
        "reads-named"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..Needs::default()
        }
    }
}

fn reading_named(stages: &mut StageRegistry, keeps: bool) {
    let added = stages.scorer_with("reads-named", move |build| {
        drop(build.signal_column("held")?);
        drop(build.signal_column("queue")?);
        Ok(Box::new(ReadsNamed { keeps }))
    });
    added.expect("a free name");
}

/// Only the scorer resolves columns. The picker always keeps reports.
fn keeping_beside_a_reader(scorer_keeps: bool) -> (Arc<InProcess>, Heard) {
    let heard = Heard::default();
    let own: Own = Arc::new(OnceLock::new());
    let mut stages = StageRegistry::builtin();
    let (kept, engine) = (Arc::clone(&heard), Arc::clone(&own));
    let added = stages.picker("keeps", move || -> Box<dyn Picker> {
        Box::new(Keeps {
            name: "keeps",
            heard: Arc::clone(&kept),
            engine: Arc::clone(&engine),
        })
    });
    added.expect("a free name");
    reading_named(&mut stages, scorer_keeps);
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "keeps".into();
    profile.score.push("reads-named".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = Arc::new(InProcess::new(spec.expect("the stages hold both")));
    own.set(Arc::downgrade(&engine)).expect("set once");
    (engine, heard)
}

/// Delivery converts named values only if a stage that keeps reports also needs signal cells.
#[tokio::test(start_paused = true)]
async fn a_column_held_by_a_stage_that_keeps_no_report_states_a_told_report_no_value() {
    let (engine, heard) = keeping_beside_a_reader(false);
    engine.set_registry(registry(1) as Arc<dyn Members>);
    let mut stated = reports(&[1], 0);
    let report = stated.get_mut(&url(0)).expect("the worker's report");
    let both = [
        named("held", "tokens", 7.0, None),
        named("queue", "ms", 3.0, None),
    ];
    report.loads[0].values = both.into();
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1)], "the report is told");
    task.abort();

    let needs = engine.standing_spec().needs();
    assert!(needs.signal_cells, "a decision reads the values");
    let states = |engine: &InProcess| {
        let spec = engine.standing_spec();
        spec.engine().keepers_read_signals()
    };
    assert!(!states(&engine), "a column, held by no stage that keeps");
    assert!(states(&keeping_named().0), "a pick that keeps holds one");
    let (scorer_keeps, _heard) = keeping_beside_a_reader(true);
    assert!(states(&scorer_keeps), "a scorer that keeps holds one");
    let (plain, _heard) = keeping_under("random", false, true);
    assert!(!states(&plain), "two signals declared and no column held");
}

type Handed = Arc<Mutex<Vec<Option<f64>>>>;

/// The host supplies `held` after the build, so the picker never requests `signal_cells`.
#[derive(Debug)]
struct KeepsHanded {
    column: Arc<OnceLock<SignalColumn>>,
    heard: Handed,
}

impl Lifecycle for KeepsHanded {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        let Signal::Load { signals, .. } = *signal else {
            return;
        };
        let column = self.column.get().expect("handed ahead of the task");
        let told = column.told(signals).map(|cell| cell.value);
        self.heard.lock().push(told);
    }
}

impl Picker for KeepsHanded {
    fn name(&self) -> &'static str {
        "keeps-handed"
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

fn keeping_handed(scorer_keeps: bool) -> (Arc<InProcess>, Handed) {
    let heard = Handed::default();
    let column = Arc::new(OnceLock::new());
    let mut stages = StageRegistry::builtin();
    let (kept, handed) = (Arc::clone(&heard), Arc::clone(&column));
    let added = stages.picker("keeps-handed", move || -> Box<dyn Picker> {
        Box::new(KeepsHanded {
            column: Arc::clone(&handed),
            heard: Arc::clone(&kept),
        })
    });
    added.expect("a free name");
    reading_named(&mut stages, scorer_keeps);
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "keeps-handed".into();
    profile.score.push("reads-named".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let spec = spec.expect("the stages hold both");
    let held = spec
        .signal_columns()
        .iter()
        .find(|held| held.name() == "held");
    let held = held.expect("the declared signal's column").clone();
    column.set(held).expect("handed once");
    (Arc::new(InProcess::new(spec)), heard)
}

/// A column handed to the picker works here only if the scorer also keeps reports.
#[tokio::test(start_paused = true)]
async fn a_stage_handed_a_column_reads_no_told_value_where_no_keeper_resolved_one() {
    for (scorer_keeps, read) in [(false, None), (true, Some(7.0))] {
        let (engine, heard) = keeping_handed(scorer_keeps);
        engine.set_registry(registry(1) as Arc<dyn Members>);
        let mut stated = reports(&[1], 0);
        let report = stated.get_mut(&url(0)).expect("the worker's report");
        report.loads[0].values = vec![named("held", "tokens", 7.0, None)];
        let (_feed, channel) = monitor(&stated);
        engine.set_loads(channel);
        let task = running(&engine).await;
        let heard = std::mem::take(&mut *heard.lock());
        assert_eq!(heard, [read], "the scorer keeps reports: {scorer_keeps}");
        task.abort();
    }
}

/// Only `ReadsNamed` both keeps reports and resolves columns. With `second`, it runs in the
/// shadow profile and the primary has no scorer. `behind` puts `least-load` ahead of it.
fn a_keeping_reader_states(second: bool, behind: bool) -> bool {
    let mut stages = StageRegistry::builtin();
    reading_named(&mut stages, true);
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get("random");
    let mut keeper = profile.expect("the preset's profile").clone();
    if behind {
        keeper.score.push("least-load".into());
    }
    keeper.score.push("reads-named".into());
    if second {
        document.profiles.insert("twin".into(), keeper);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    } else {
        document.profiles.insert("random".into(), keeper);
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the scorer"));
    let spec = engine.standing_spec();
    spec.engine().keepers_read_signals()
}

#[test]
fn a_keeper_that_resolved_a_column_is_found_in_a_second_profile() {
    assert!(a_keeping_reader_states(true, false));
}

#[test]
fn a_keeper_that_resolved_a_column_is_found_behind_another_scorer() {
    assert!(a_keeping_reader_states(false, true));
}

/// `Sums` counts waiting tokens without reading either signal, even when it holds both columns.
#[derive(Debug)]
struct Sums {
    columns: Option<[SignalColumn; 2]>,
    sum: Arc<AtomicU64>,
}

impl Lifecycle for Sums {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        if let Signal::Load { row, .. } = signal {
            let waiting = u64::from(row.waiting_uncached_tokens);
            self.sum.fetch_add(waiting, Ordering::Relaxed);
        }
    }
}

impl Picker for Sums {
    fn name(&self) -> &'static str {
        "sums"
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

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: self.columns.is_some(),
            ..Needs::default()
        }
    }
}

/// Vary `TOLD_ROUNDS` (default 2). Divide extra instructions by extra rounds, then by 64 reports.
#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn tellings_for_the_numbers_table() {
    const WORKERS: usize = 64;
    // `TOLD_NAMED` adds signals. With `beside`, only a scorer that skips reports resolves them.
    let rounds = std::env::var("TOLD_ROUNDS").ok();
    let rounds: usize = rounds.and_then(|rounds| rounds.parse().ok()).unwrap_or(2);
    let named_by = std::env::var("TOLD_NAMED").ok();
    let declared = named_by.is_some();
    let beside = named_by.as_deref() == Some("beside");
    let sum = Arc::new(AtomicU64::new(0));
    let kept = Arc::clone(&sum);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker_with("sums", move |build| {
        let columns = if declared && !beside {
            Some([build.signal_column("held")?, build.signal_column("queue")?])
        } else {
            None
        };
        let sum = Arc::clone(&kept);
        Ok(Box::new(Sums { columns, sum }))
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    if declared {
        declare(&mut document);
    }
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "sums".into();
    if beside {
        reading_named(&mut stages, false);
        profile.score.push("reads-named".into());
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    engine.set_registry(registry(WORKERS) as Arc<dyn Members>);
    // Two snapshots, told in turn: each report's sample instant is new.
    let snapshot = |step: u64| {
        let mut stated = reports(&[step; WORKERS], 4);
        for report in stated.values_mut().filter(|_| declared) {
            let both = [
                named("held", "tokens", 7.0, None),
                named("queue", "ms", 3.0, None),
            ];
            report.loads[0].values = both.into();
        }
        LoadSnapshot::from_loads_for_test(stated.into_iter().collect())
    };
    let snapshots = [snapshot(1), snapshot(2)];
    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();
    for round in 0..rounds {
        engine.tell_loads(&mut members, &mut cells, &snapshots[round % 2]);
    }
    let told = sum.load(Ordering::Relaxed);
    assert_eq!(
        told,
        (rounds * WORKERS * 4) as u64,
        "each report, each time"
    );
    assert_eq!(engine.upkeep_faults(), 0, "no step panicked");
}

struct IncrementalSink;

impl LoadSink for IncrementalSink {
    fn record(&self, _: &Arc<dyn Worker>, _: i32, _: &WorkerLoadResponse, _: Instant, _: Instant) {}
    fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
        PollMode::Suppressed
    }
    fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
        PolledRanks::default()
    }
    fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
        Vec::new()
    }
    fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}
    fn forget(&self, _: &Arc<dyn Worker>) {}
    fn reset(&self) {}
}

struct WaitingSample(i32);

impl LoadRecord for WaitingSample {
    fn age(&self) -> Duration {
        Duration::ZERO
    }
    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }
    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_uncached_tokens: self.0,
            ..Default::default()
        }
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

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn tell_loads_applies_incremental_deltas_coalescing_gaps_and_new_joins() {
    let (engine, heard) = keeping("random", false);
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers: Vec<Arc<dyn Worker>> = (0..12)
        .map(|i| ready_worker(&format!("http://inc-{i}:8000"), MODEL))
        .collect();
    for worker in &workers[..11] {
        assert!(registry.register(Arc::clone(worker)).is_some());
    }
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();

    let t0 = Instant::now();
    for worker in &workers[..11] {
        monitor.apply_pushed_load(worker, 0, &WaitingSample(10), t0);
    }
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    assert_eq!(heard.told.lock().len(), 11);
    heard.told.lock().clear();

    // Single-worker publish tells only that worker.
    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &WaitingSample(20), t1);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    let seen: Vec<_> = heard.told.lock().drain(..).collect();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].worker, worker_id(&*workers[0]));
    assert_eq!(seen[0].row.waiting_uncached_tokens, 20);

    // Coalesced publishes tell every changed worker.
    let t2 = t1 + Duration::from_millis(10);
    for idx in [1, 2, 3] {
        monitor.apply_pushed_load(&workers[idx], 0, &WaitingSample(30 + idx as i32), t2);
        monitor.flush_pushed_for_test();
    }
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    let mut seen_ids: Vec<_> = heard.told.lock().drain(..).map(|t| t.worker).collect();
    seen_ids.sort_unstable();
    let mut want_ids = vec![
        worker_id(&*workers[1]),
        worker_id(&*workers[2]),
        worker_id(&*workers[3]),
    ];
    want_ids.sort_unstable();
    assert_eq!(seen_ids, want_ids);

    // A replacement whose URL did not change in the next snapshot is still told via `untold`.
    let id4 = registry
        .get_by_url(workers[4].url())
        .and_then(|_| {
            registry
                .get_all_with_ids()
                .into_iter()
                .find(|(_, w)| Arc::ptr_eq(w, &workers[4]))
                .map(|(id, _)| id)
        })
        .expect("worker 4 registered");
    let replacement = ready_worker(workers[4].url(), MODEL);
    assert!(registry.replace(&id4, Arc::clone(&replacement)));
    let t3 = t2 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[5], 0, &WaitingSample(55), t3);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    let mut seen_ids: Vec<_> = heard.told.lock().drain(..).map(|t| t.worker).collect();
    seen_ids.sort_unstable();
    let mut want_ids = vec![worker_id(&*replacement), worker_id(&*workers[5])];
    want_ids.sort_unstable();
    assert_eq!(seen_ids, want_ids);
    workers[4] = replacement;

    // Skipping past DELTA_HISTORY falls back to a full scan and tells all changed workers.
    let t4 = t3 + Duration::from_millis(10);
    for (idx, worker) in workers.iter().enumerate().take(10) {
        monitor.apply_pushed_load(worker, 0, &WaitingSample(100 + idx as i32), t4);
        monitor.flush_pushed_for_test();
    }
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    assert_eq!(heard.told.lock().drain(..).count(), 10);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_worker_that_becomes_alone_under_its_id_is_told_at_the_next_unrelated_publish() {
    struct ManualEvents {
        registry: Arc<WorkerRegistry>,
        events: broadcast::Sender<WorkerEvent>,
    }

    impl Members for ManualEvents {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.events.subscribe()
        }
        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            Members::standing(&*self.registry)
        }
        fn facts_of(&self, _: &Arc<dyn Worker>) -> FixedFacts {
            FixedFacts::default()
        }
    }

    let (engine, heard) = keeping("random", false);
    let registry = Arc::new(WorkerRegistry::new());
    let w0 = ready_worker("http://overlap:8000", MODEL);
    let other = ready_worker("http://other:8000", MODEL);
    let obj_w0 = registry.register(Arc::clone(&w0)).expect("w0");
    assert!(registry.register(Arc::clone(&other)).is_some());
    let (events, _) = broadcast::channel(8);
    let source = Arc::new(ManualEvents {
        registry: Arc::clone(&registry),
        events: events.clone(),
    });
    engine.set_registry(source as Arc<dyn Members>);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();

    let t0 = Instant::now();
    monitor.apply_pushed_load(&w0, 0, &WaitingSample(10), t0);
    monitor.apply_pushed_load(&other, 0, &WaitingSample(11), t0);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    heard.told.lock().clear();

    // Register w1 at the same URL under a new ObjectId before w0's removal arrives.
    assert!(registry.remove(&obj_w0).is_some());
    let w1 = ready_worker("http://overlap:8000", MODEL);
    let obj_w1 = registry.register(Arc::clone(&w1)).expect("w1");
    assert!(events
        .send(WorkerEvent::Registered {
            worker_id: obj_w1,
            worker: Arc::clone(&w1),
        })
        .is_ok());
    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&w1, 0, &WaitingSample(42), t1);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    assert!(heard.told.lock().is_empty(), "two workers share the id");

    // Once w0 leaves, w1 stands alone and must be told on the next unrelated publish.
    assert!(events
        .send(WorkerEvent::Removed {
            worker_id: obj_w0,
            worker: Arc::clone(&w0),
        })
        .is_ok());
    let t2 = t1 + Duration::from_millis(10);
    monitor.apply_pushed_load(&other, 0, &WaitingSample(99), t2);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    let seen: Vec<_> = heard
        .told
        .lock()
        .drain(..)
        .map(|t| (t.worker, t.row.waiting_uncached_tokens))
        .collect();
    assert!(
        seen.contains(&(worker_id(&*w1), 42)),
        "surviving worker must be told after 2->1 transition, got {seen:?}"
    );
    assert!(seen.contains(&(worker_id(&*other), 99)));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn untold_stays_bounded_by_live_workers_under_registry_churn_without_publishes() {
    let (engine, _heard) = keeping("random", false);
    let registry = Arc::new(WorkerRegistry::new());
    let anchor = ready_worker("http://anchor:8000", MODEL);
    assert!(registry.register(Arc::clone(&anchor)).is_some());
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();

    let t0 = Instant::now();
    monitor.apply_pushed_load(&anchor, 0, &WaitingSample(1), t0);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());

    for i in 0..50 {
        let url = format!("http://churn-{i}:8000");
        let w = ready_worker(&url, MODEL);
        let id = registry.register(w).expect("registered");
        assert!(registry.replace(&id, ready_worker(&url, MODEL)));
        assert!(registry.remove(&id).is_some());
        engine.follow_so_far(&mut members);
    }

    let pending = members.as_ref().expect("follow").untold.len();
    assert_eq!(
        pending, 0,
        "departed workers must not accumulate in untold without load publishes"
    );
}
