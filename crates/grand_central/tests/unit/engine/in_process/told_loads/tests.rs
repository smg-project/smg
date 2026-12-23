use std::{
    collections::HashMap,
    future::{poll_fn, Future},
    pin::pin,
    ptr,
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
        state::{one_rank_load, LoadReceiver, LoadSnapshot},
    },
    model_card::ModelCard,
    registry::{event::WorkerEvent, WorkerId as ObjectId},
    test_support::{
        counting_url_reads, no_health_check, ready_worker, LoadReaders, WorkerMonitor,
        WorkerRegistry,
    },
    worker::{
        LoadRecord, LoadTelemetry, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerSpec,
        WorkerStatus, WorkerType,
    },
};
use tokio::{
    sync::{
        broadcast::{self, Receiver},
        watch,
    },
    time::sleep,
};

use crate::{
    document::spec::{AcrossRanks, AppliedSpec, PolicySpec, ShadowSpec, SignalSpec},
    engine::{
        decision::Targets,
        framework::{Picker, TieBand},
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
    load::{load_report::tests::poll_steps, ReportSignals, SignalCells},
    policies::random::Random,
    stages::{registry::StageRegistry, Lifecycle},
    tracking::lease::{Membership, Signal},
};

mod named_columns;

const MODEL: &str = "model-a";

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

fn at_hand(engine: &InProcess) -> Option<Arc<LoadSnapshot>> {
    let none = PublishedList::new(Arc::from(Vec::new()));
    let gives_none = asks(0, &none, None);
    let document = engine.in_force();
    let read = engine.under(&document).loads_read(&gives_none);
    read.snapshot().cloned()
}

fn keeping(preset: &str, behind_a_panic: bool) -> (Arc<InProcess>, Heard) {
    keeping_under(preset, behind_a_panic, false)
}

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

fn keeping_under(preset: &str, behind_a_panic: bool, declared: bool) -> (Arc<InProcess>, Heard) {
    let (spec, heard, own) = keeping_spec(preset, 1, behind_a_panic, declared);
    let engine = Arc::new(InProcess::new(spec));
    own.set(Arc::downgrade(&engine)).expect("set once");
    (engine, heard)
}

type Own = Arc<OnceLock<Weak<InProcess>>>;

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

fn reports(steps: &[u64], queued: i32) -> HashMap<String, WorkerLoadResponse> {
    let report = |step: u64| WorkerLoadResponse {
        sampled_at: Some(sample(step)),
        ..one_rank_load(queued, 0.1, 1_000.0)
    };
    let stated = steps.iter().enumerate();
    stated.map(|(at, &step)| (url(at), report(step))).collect()
}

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

    alone.set_registry(self::registry(2) as Arc<dyn Members>);
    feed.publish(&reports(&[1, 3], 0));
    settle().await;
    assert_eq!(told_since(&heard), [], "no worker is told as joined yet");
    sleep(Duration::from_secs(1)).await;
    assert_eq!(told_since(&heard), [], "a first read tells no snapshot");
    feed.publish(&reports(&[1, 3], 0));
    settle().await;
    let told = steps_of(&alone, &told_since(&heard));
    assert_eq!(told, [(id(0), 1), (id(1), 3)], "the first one too");
    task.abort();
}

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

    fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
        self.asks.fetch_add(1, Ordering::Relaxed);
        Members::id_by_url(&*self.registry, url)
    }

    fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
        self.asks.fetch_add(1, Ordering::Relaxed);
        Members::worker(&*self.registry, id)
    }
}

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

fn sourced_snapshot(
    registry: &WorkerRegistry,
    loads: &HashMap<String, WorkerLoadResponse>,
) -> Arc<LoadSnapshot> {
    let rows = loads
        .iter()
        .map(|(url, load)| (url.clone(), load.clone()))
        .collect();
    LoadSnapshot::from_loads_with_sources_for_test(rows, |url| registry.get_by_url(url))
}

fn sourced_monitor(
    registry: &WorkerRegistry,
    loads: &HashMap<String, WorkerLoadResponse>,
) -> (watch::Sender<Arc<LoadSnapshot>>, LoadReceiver) {
    let (tx, mut rx) = watch::channel(sourced_snapshot(registry, loads));
    rx.mark_unchanged();
    (tx, rx)
}

type LentPair = (Weak<dyn Worker>, Weak<dyn Worker>);

struct Lends {
    registry: Arc<WorkerRegistry>,
    lent: Mutex<Vec<LentPair>>,
    indexed: bool,
    standing_calls: AtomicUsize,
}

impl Lends {
    fn lend(&self, worker: &Arc<dyn Worker>) -> Arc<dyn Worker> {
        let lent = counting_url_reads(Arc::clone(worker), Arc::new(AtomicUsize::new(0)));
        self.lent
            .lock()
            .push((Arc::downgrade(&lent), Arc::downgrade(worker)));
        lent
    }
}

impl Members for Lends {
    fn events(&self) -> Receiver<WorkerEvent> {
        Members::events(&*self.registry)
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        self.standing_calls.fetch_add(1, Ordering::Relaxed);
        let standing = Members::standing(&*self.registry);
        standing
            .into_iter()
            .map(|(id, worker)| (id, self.lend(&worker)))
            .collect()
    }

    fn facts_of(&self, _worker: &Arc<dyn Worker>) -> FixedFacts {
        FixedFacts::default()
    }

    fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
        self.indexed
            .then(|| self.registry.get(id).map(|worker| self.lend(&worker)))
    }

    fn load_source(
        &self,
        _id: &ObjectId,
        worker: &Arc<dyn Worker>,
    ) -> Option<Option<Arc<dyn Worker>>> {
        self.lent
            .lock()
            .iter()
            .rev()
            .find(|(wrapped, _)| ptr::addr_eq(wrapped.as_ptr(), Arc::as_ptr(worker)))
            .map(|(_, canonical)| canonical.upgrade())
    }
}

#[tokio::test(start_paused = true)]
async fn a_worker_object_its_host_keeps_no_longer_than_a_call_is_still_told() {
    for indexed in [false, true] {
        let (engine, heard) = keeping("least_load", false);
        let host = Arc::new(Lends {
            registry: registry(2),
            lent: Mutex::default(),
            indexed,
            standing_calls: AtomicUsize::new(0),
        });
        engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
        let (feed, channel) = sourced_monitor(&host.registry, &reports(&[1, 2], 0));
        engine.set_loads(channel);
        let task = running(&engine).await;
        let lent = std::mem::take(&mut *host.lent.lock());
        let gone = lent.iter().all(|(worker, _)| worker.upgrade().is_none());
        assert!(!lent.is_empty() && gone, "no object outlives its answer");
        let told = steps_of(&engine, &told_since(&heard));
        assert_eq!(told, [(id(0), 1), (id(1), 2)], "standing workers are told");
        let standing_after_start = host.standing_calls.load(Ordering::Relaxed);
        feed.send_replace(sourced_snapshot(&host.registry, &reports(&[3, 4], 0)));
        settle().await;
        let lent = std::mem::take(&mut *host.lent.lock());
        let gone = lent.iter().all(|(worker, _)| worker.upgrade().is_none());
        assert!(
            !lent.is_empty() && gone,
            "reacquired handles do not outlive the telling"
        );
        let told = steps_of(&engine, &told_since(&heard));
        assert_eq!(
            told,
            [(id(0), 3), (id(1), 4)],
            "temporary handles still standing receive later source-backed reports"
        );
        if indexed {
            assert_eq!(
                host.standing_calls.load(Ordering::Relaxed),
                standing_after_start,
                "indexed worker lookup avoids standing scans during tell_loads"
            );
        } else {
            assert_eq!(
                host.standing_calls.load(Ordering::Relaxed),
                standing_after_start + 1,
                "fallback scans standing once per snapshot across expired handles"
            );
        }
        // Re-publishing the exact same sample instants must still be deduplicated.
        feed.send_replace(sourced_snapshot(&host.registry, &reports(&[3, 4], 0)));
        settle().await;
        assert!(
            told_since(&heard).is_empty(),
            "unchanged samples are not delivered twice"
        );
        let removed = host
            .registry
            .get_id_by_url(&url(0))
            .expect("worker 0 registered");
        assert!(host.registry.remove(&removed).is_some());
        feed.send_replace(sourced_snapshot(&host.registry, &reports(&[5, 6], 0)));
        settle().await;
        let told = steps_of(&engine, &told_since(&heard));
        assert_eq!(
            told,
            [(id(1), 6)],
            "a removed worker receives no report while the standing one still does"
        );
        task.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn a_worker_registered_or_replaced_after_startup_under_lends_is_still_told() {
    let (engine, heard) = keeping("least_load", false);
    let host = Arc::new(Lends {
        registry: registry(1),
        lent: Mutex::default(),
        indexed: true,
        standing_calls: AtomicUsize::new(0),
    });
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let (feed, channel) = sourced_monitor(&host.registry, &reports(&[1], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 1)]);

    let obj1 = host
        .registry
        .register(ready_worker(&url(1), MODEL))
        .expect("worker 1 registered");
    settle().await;
    feed.send_replace(sourced_snapshot(&host.registry, &reports(&[1, 2], 0)));
    settle().await;
    assert_eq!(
        steps_of(&engine, &told_since(&heard)),
        [(id(1), 2)],
        "a worker registered via events() after startup must be told"
    );

    assert!(host.registry.replace(&obj1, ready_worker(&url(1), MODEL)));
    settle().await;
    feed.send_replace(sourced_snapshot(&host.registry, &reports(&[1, 3], 0)));
    settle().await;
    assert_eq!(
        steps_of(&engine, &told_since(&heard)),
        [(id(1), 3)],
        "a worker replaced via events() after startup must be told"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn reacquisition_reconcile_asks_load_source_once() {
    struct CountingLends {
        registry: Arc<WorkerRegistry>,
        events: broadcast::Sender<WorkerEvent>,
        lent: Mutex<Vec<LentPair>>,
        asks: AtomicUsize,
    }

    impl CountingLends {
        fn lend(&self, worker: &Arc<dyn Worker>) -> Arc<dyn Worker> {
            let lent = counting_url_reads(Arc::clone(worker), Arc::new(AtomicUsize::new(0)));
            self.lent
                .lock()
                .push((Arc::downgrade(&lent), Arc::downgrade(worker)));
            lent
        }
    }

    impl Members for CountingLends {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.events.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            Members::standing(&*self.registry)
                .into_iter()
                .map(|(id, worker)| (id, self.lend(&worker)))
                .collect()
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            Some(self.registry.get(id).map(|worker| self.lend(&worker)))
        }

        fn load_source(
            &self,
            _id: &ObjectId,
            worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            self.asks.fetch_add(1, Ordering::Relaxed);
            self.lent
                .lock()
                .iter()
                .rev()
                .find(|(wrapped, _)| ptr::addr_eq(wrapped.as_ptr(), Arc::as_ptr(worker)))
                .map(|(_, canonical)| canonical.upgrade())
        }
    }

    let (engine, heard) = keeping("least_load", false);
    let workers = registry(1);
    let obj0 = workers.get_id_by_url(&url(0)).expect("worker 0");
    let host = Arc::new(CountingLends {
        registry: Arc::clone(&workers),
        events: broadcast::channel(4).0,
        lent: Mutex::default(),
        asks: AtomicUsize::new(0),
    });
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let (feed, channel) = sourced_monitor(&workers, &reports(&[1], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 1)]);

    host.asks.store(0, Ordering::Relaxed);
    let replacement = ready_worker(&url(0), MODEL);
    assert!(workers.replace(&obj0, Arc::clone(&replacement)));
    feed.send_replace(sourced_snapshot(&workers, &reports(&[2], 0)));
    settle().await;
    assert_eq!(steps_of(&engine, &told_since(&heard)), [(id(0), 2)]);
    assert_eq!(
        host.asks.load(Ordering::Relaxed),
        1,
        "reconcile must reuse the load_source already resolved by joined_object"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_persistent_worker_wrapper_is_told_source_backed_reports_and_rejects_predecessor() {
    type KeptWrap = (ObjectId, Arc<dyn Worker>, Arc<dyn Worker>);

    struct PersistentWrap {
        registry: Arc<WorkerRegistry>,
        kept: Mutex<Vec<KeptWrap>>,
        worker_calls: AtomicUsize,
    }

    impl PersistentWrap {
        fn sync_from_registry(&self) {
            let entries = Members::standing(&*self.registry)
                .into_iter()
                .map(|(id, canonical)| {
                    let wrapped =
                        counting_url_reads(Arc::clone(&canonical), Arc::new(AtomicUsize::new(0)));
                    (id, wrapped, canonical)
                })
                .collect();
            *self.kept.lock() = entries;
        }
    }

    impl Members for PersistentWrap {
        fn events(&self) -> Receiver<WorkerEvent> {
            Members::events(&*self.registry)
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.kept
                .lock()
                .iter()
                .map(|(id, wrapped, _)| (id.clone(), Arc::clone(wrapped)))
                .collect()
        }

        fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
            Members::id_by_url(&*self.registry, url)
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            self.worker_calls.fetch_add(1, Ordering::Relaxed);
            Some(
                self.kept
                    .lock()
                    .iter()
                    .find(|(standing_id, _, _)| standing_id == id)
                    .map(|(_, wrapped, _)| Arc::clone(wrapped)),
            )
        }

        fn load_source(
            &self,
            _id: &ObjectId,
            worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            let found = self
                .kept
                .lock()
                .iter()
                .find(|(_, wrapped, _)| Arc::ptr_eq(wrapped, worker))
                .map(|(_, _, canonical)| Arc::clone(canonical));
            found.map(Some)
        }
    }

    let (engine, heard) = keeping("least_load", false);
    let workers = registry(2);
    let host = Arc::new(PersistentWrap {
        registry: Arc::clone(&workers),
        kept: Mutex::default(),
        worker_calls: AtomicUsize::new(0),
    });
    host.sync_from_registry();
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let (feed, channel) = sourced_monitor(&workers, &reports(&[1, 2], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(
        steps_of(&engine, &told_since(&heard)),
        [(id(0), 1), (id(1), 2)],
        "persistent wrappers whose weak handles still upgrade receive source-backed reports"
    );
    assert_eq!(
        host.worker_calls.load(Ordering::Relaxed),
        0,
        "persistent wrappers upgrade directly without reacquiring"
    );

    // Replace worker 0 with a new registration; a snapshot still sourced by its predecessor must
    // be rejected for worker 0 while worker 1 still gets its own update.
    let stale_snap = sourced_snapshot(&workers, &reports(&[3, 4], 0));
    let obj0 = workers.get_id_by_url(&url(0)).expect("worker 0");
    let replacement = ready_worker(&url(0), MODEL);
    assert!(workers.replace(&obj0, Arc::clone(&replacement)));
    host.sync_from_registry();
    feed.send_replace(stale_snap);
    settle().await;
    assert_eq!(
        steps_of(&engine, &told_since(&heard)),
        [(id(1), 4)],
        "replacement wrapper must reject predecessor's source-backed sample"
    );

    // Once the replacement itself publishes, its wrapper receives the report.
    feed.send_replace(sourced_snapshot(&workers, &reports(&[5, 4], 0)));
    settle().await;
    assert_eq!(
        steps_of(&engine, &told_since(&heard)),
        [(id(0), 5)],
        "replacement wrapper receives its own source-backed sample"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn reacquisition_reconciles_replaced_worker_policy_id_and_resets_sample_history() {
    struct StatedLends {
        registry: Arc<WorkerRegistry>,
        events: broadcast::Sender<WorkerEvent>,
        lent: Mutex<Vec<LentPair>>,
        indexed: bool,
    }

    impl StatedLends {
        fn lend(&self, worker: &Arc<dyn Worker>) -> Arc<dyn Worker> {
            let lent = counting_url_reads(Arc::clone(worker), Arc::new(AtomicUsize::new(0)));
            self.lent
                .lock()
                .push((Arc::downgrade(&lent), Arc::downgrade(worker)));
            lent
        }
    }

    impl Members for StatedLends {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.events.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            Members::standing(&*self.registry)
                .into_iter()
                .map(|(id, worker)| (id, self.lend(&worker)))
                .collect()
        }

        fn facts_of(&self, worker: &Arc<dyn Worker>) -> FixedFacts {
            let id = match worker.metadata().spec.dp_rank {
                Some(2) => WorkerId(202),
                _ => WorkerId(101),
            };
            FixedFacts {
                id: Some(id),
                ..FixedFacts::default()
            }
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            self.indexed
                .then(|| self.registry.get(id).map(|worker| self.lend(&worker)))
        }

        fn load_source(
            &self,
            _id: &ObjectId,
            worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            self.lent
                .lock()
                .iter()
                .rev()
                .find(|(wrapped, _)| ptr::addr_eq(wrapped.as_ptr(), Arc::as_ptr(worker)))
                .map(|(_, canonical)| canonical.upgrade())
        }
    }

    let make_worker = |dp_rank: usize| -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new(url(0));
        spec.dp_rank = Some(dp_rank);
        spec.dp_size = Some(4);
        let w = Arc::new(
            <BasicWorkerBuilder>::from_spec(spec)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    for indexed in [false, true] {
        let (engine, heard) = keeping("least_load", false);
        let workers = Arc::new(WorkerRegistry::new());
        let first = make_worker(0);
        let obj0 = workers.register(Arc::clone(&first)).expect("registered");
        let host = Arc::new(StatedLends {
            registry: Arc::clone(&workers),
            events: broadcast::channel(4).0,
            lent: Mutex::default(),
            indexed,
        });
        engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
        let (feed, channel) = sourced_monitor(&workers, &reports(&[1], 0));
        engine.set_loads(channel);
        let task = running(&engine).await;
        assert_eq!(
            steps_of(&engine, &told_since(&heard)),
            [(WorkerId(101), 1)],
            "initial worker is told under its initial policy id"
        );

        // Replace in place under the same ObjectId without delivering Replaced; reacquisition must
        // reject the predecessor's sample and deliver the replacement's sample under WorkerId(202).
        let stale_snap = sourced_snapshot(&workers, &reports(&[2], 0));
        let second = make_worker(2);
        assert!(workers.replace(&obj0, Arc::clone(&second)));
        feed.send_replace(stale_snap);
        settle().await;
        assert!(
            told_since(&heard).is_empty(),
            "reacquired replacement must reject its predecessor's source-backed sample"
        );

        feed.send_replace(sourced_snapshot(&workers, &reports(&[3], 0)));
        settle().await;
        let after = told_since(&heard);
        assert_eq!(
            steps_of(&engine, &after),
            [(WorkerId(202), 3)],
            "replacement report must be attributed to replacement policy id, not predecessor"
        );
        assert_eq!(after[0].dp_rank, 2);

        // Replace again with the same policy id (WorkerId(202)) and publish the same sample
        // timestamp (step 3): sample history must have been reset on replacement.
        let third = make_worker(2);
        assert!(workers.replace(&obj0, Arc::clone(&third)));
        feed.send_replace(sourced_snapshot(&workers, &reports(&[3], 0)));
        settle().await;
        assert_eq!(
            steps_of(&engine, &told_since(&heard)),
            [(WorkerId(202), 3)],
            "sample history must reset on replacement even when the policy id is unchanged"
        );
        assert!(
            host.load_source(&obj0, &third).is_none(),
            "unwrapped registry handle must fall back to itself"
        );
        task.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn a_transient_lookup_panic_during_tell_loads_retries_at_next_upkeep() {
    struct PanickingLends {
        registry: Arc<WorkerRegistry>,
        lent: Mutex<Vec<LentPair>>,
        indexed: bool,
        panic_object: ObjectId,
        panics: AtomicBool,
    }

    impl PanickingLends {
        fn lend(&self, worker: &Arc<dyn Worker>) -> Arc<dyn Worker> {
            let lent = counting_url_reads(Arc::clone(worker), Arc::new(AtomicUsize::new(0)));
            self.lent
                .lock()
                .push((Arc::downgrade(&lent), Arc::downgrade(worker)));
            lent
        }
    }

    impl Members for PanickingLends {
        fn events(&self) -> Receiver<WorkerEvent> {
            Members::events(&*self.registry)
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            assert!(
                !(!self.indexed && self.panics.load(Ordering::Relaxed)),
                "transient standing() lookup panic"
            );
            Members::standing(&*self.registry)
                .into_iter()
                .map(|(id, worker)| (id, self.lend(&worker)))
                .collect()
        }

        fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
            Members::id_by_url(&*self.registry, url)
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            self.indexed.then(|| {
                assert!(
                    !(*id == self.panic_object && self.panics.load(Ordering::Relaxed)),
                    "transient worker() lookup panic"
                );
                self.registry.get(id).map(|worker| self.lend(&worker))
            })
        }

        fn load_source(
            &self,
            _id: &ObjectId,
            worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            self.lent
                .lock()
                .iter()
                .rev()
                .find(|(wrapped, _)| ptr::addr_eq(wrapped.as_ptr(), Arc::as_ptr(worker)))
                .map(|(_, canonical)| canonical.upgrade())
        }
    }

    for indexed in [false, true] {
        let (engine, heard) = keeping("least_load", false);
        let workers = Arc::new(WorkerRegistry::new());
        let w0 = ready_worker(&url(0), MODEL);
        let w1 = ready_worker(&url(1), MODEL);
        let obj0 = workers.register(Arc::clone(&w0)).expect("w0");
        assert!(workers.register(Arc::clone(&w1)).is_some());
        let host = Arc::new(PanickingLends {
            registry: Arc::clone(&workers),
            lent: Mutex::default(),
            indexed,
            panic_object: obj0,
            panics: AtomicBool::new(false),
        });
        engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
        let monitor = Arc::new(WorkerMonitor::with_sink(
            Arc::clone(&workers),
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let t0 = Instant::now();
        monitor.apply_pushed_load(&w0, 0, &WaitingSample(10), t0);
        monitor.apply_pushed_load(&w1, 0, &WaitingSample(11), t0);
        monitor.flush_pushed_for_test();
        engine.set_loads(monitor.subscribe());
        let task = running(&engine).await;
        let seen = |heard: &Heard| -> Vec<(WorkerId, u32)> {
            let mut rows: Vec<_> = told_since(heard)
                .into_iter()
                .map(|t| (t.worker, t.row.waiting_uncached_tokens))
                .collect();
            rows.sort_unstable();
            rows
        };
        let mut expected_initial = [(id(0), 10), (id(1), 11)];
        expected_initial.sort_unstable();
        assert_eq!(seen(&heard), expected_initial);
        assert_eq!(engine.upkeep_faults(), 0);

        // Arm a transient lookup panic, publish worker 0 and worker 1, then an unrelated delta for
        // worker 1 only while still panicking.
        host.panics.store(true, Ordering::Relaxed);
        let t1 = t0 + Duration::from_millis(10);
        monitor.apply_pushed_load(&w0, 0, &WaitingSample(20), t1);
        monitor.apply_pushed_load(&w1, 0, &WaitingSample(21), t1);
        monitor.flush_pushed_for_test();
        settle().await;
        assert_eq!(
            engine.upkeep_faults(),
            1,
            "single fault recorded for snapshot (indexed={indexed})"
        );
        let during_fault = seen(&heard);
        assert!(
            !during_fault.iter().any(|&(w, _)| w == id(0)),
            "panicking lookup must not deliver worker 0"
        );

        let t2 = t1 + Duration::from_millis(10);
        monitor.apply_pushed_load(&w1, 0, &WaitingSample(31), t2);
        monitor.flush_pushed_for_test();
        settle().await;
        let _ = seen(&heard);

        // Clear the panic with no new load publication: next upkeep must retry against the
        // retained snapshot and deliver worker 0's missed update.
        host.panics.store(false, Ordering::Relaxed);
        sleep(Duration::from_secs(1)).await;
        let recovered = seen(&heard);
        assert!(
            recovered.contains(&(id(0), 20)),
            "next upkeep must retry against retained snapshot (indexed={indexed}), got {recovered:?}"
        );

        // Also verify direct recovery when no unrelated delta arrives before upkeep.
        let faults_before = engine.upkeep_faults();
        host.panics.store(true, Ordering::Relaxed);
        let t3 = t2 + Duration::from_millis(10);
        monitor.apply_pushed_load(&w0, 0, &WaitingSample(40), t3);
        monitor.flush_pushed_for_test();
        settle().await;
        assert_eq!(engine.upkeep_faults(), faults_before + 1);
        assert!(seen(&heard).is_empty());

        host.panics.store(false, Ordering::Relaxed);
        sleep(Duration::from_secs(1)).await;
        let direct = seen(&heard);
        assert!(
            direct.contains(&(id(0), 40)),
            "direct upkeep retry must deliver worker 0's missed report (indexed={indexed}), got {direct:?}"
        );

        let w2 = ready_worker(&url(2), MODEL);
        assert!(workers.register(Arc::clone(&w2)).is_some());
        let t4 = t3 + Duration::from_millis(10);
        monitor.apply_pushed_load(&w2, 0, &WaitingSample(50), t4);
        monitor.flush_pushed_for_test();
        settle().await;
        let joined = seen(&heard);
        assert!(
            joined.contains(&(id(2), 50)),
            "post-startup join via events() must be told under PanickingLends (indexed={indexed}), got {joined:?}"
        );
        task.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn a_load_source_panic_during_lag_recovery_replays_retained_load_for_surviving_worker() {
    struct LagPanickingSource {
        registry: Arc<WorkerRegistry>,
        events: broadcast::Sender<WorkerEvent>,
        panics: AtomicBool,
    }

    impl Members for LagPanickingSource {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.events.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            Members::standing(&*self.registry)
        }

        fn facts_of(&self, _worker: &Arc<dyn Worker>) -> FixedFacts {
            FixedFacts {
                id: Some(WorkerId(101)),
                ..FixedFacts::default()
            }
        }

        fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
            Members::id_by_url(&*self.registry, url)
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            Members::worker(&*self.registry, id)
        }

        fn load_source(
            &self,
            _id: &ObjectId,
            _worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            assert!(
                !self.panics.load(Ordering::Relaxed),
                "transient load_source panic during lag recovery"
            );
            None
        }
    }

    let (engine, heard) = keeping("least_load", false);
    let workers = Arc::new(WorkerRegistry::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    let obj0 = workers.register(Arc::clone(&w0)).expect("w0");
    let obj1 = workers.register(Arc::clone(&w1)).expect("w1");
    let (events, _) = broadcast::channel(1);
    let host = Arc::new(LagPanickingSource {
        registry: Arc::clone(&workers),
        events: events.clone(),
        panics: AtomicBool::new(false),
    });
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&workers),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let t0 = Instant::now();
    monitor.apply_pushed_load(&w0, 0, &WaitingSample(10), t0);
    monitor.apply_pushed_load(&w1, 0, &WaitingSample(11), t0);
    monitor.flush_pushed_for_test();
    engine.set_loads(monitor.subscribe());
    let task = running(&engine).await;
    assert!(
        told_since(&heard).is_empty(),
        "shared policy id suppresses reports while both workers stand"
    );
    assert_eq!(engine.upkeep_faults(), 0);

    assert!(workers.remove(&obj0).is_some());
    host.panics.store(true, Ordering::Relaxed);
    assert!(events
        .send(WorkerEvent::Removed {
            worker_id: obj0,
            worker: Arc::clone(&w0),
        })
        .is_ok());
    assert!(events
        .send(WorkerEvent::StatusChanged {
            worker_id: obj1,
            worker: Arc::clone(&w1),
            old_status: WorkerStatus::Ready,
            new_status: WorkerStatus::Ready,
        })
        .is_ok());
    settle().await;
    assert_eq!(
        engine.upkeep_faults(),
        1,
        "lag recovery must catch the transient load_source panic"
    );

    host.panics.store(false, Ordering::Relaxed);
    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&w1, 0, &WaitingSample(42), t1);
    monitor.flush_pushed_for_test();
    settle().await;
    assert!(
        told_since(&heard).is_empty(),
        "both registrations remain counted until the retried read succeeds"
    );
    assert_eq!(engine.upkeep_faults(), 1);

    sleep(Duration::from_secs(1)).await;
    let recovered: Vec<_> = told_since(&heard)
        .into_iter()
        .map(|t| (t.worker, t.row.waiting_uncached_tokens))
        .collect();
    assert_eq!(
        recovered,
        vec![(WorkerId(101), 42)],
        "surviving worker must receive its retained load report without another publication"
    );
    assert_eq!(engine.upkeep_faults(), 1);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_worker_its_host_let_go_is_told_no_report() {
    struct SilentDrop {
        words: broadcast::Sender<WorkerEvent>,
        standing: Mutex<Vec<(ObjectId, Arc<dyn Worker>)>>,
        indexed: bool,
        standing_calls: AtomicUsize,
    }
    impl Members for SilentDrop {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.words.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.standing_calls.fetch_add(1, Ordering::Relaxed);
            self.standing.lock().clone()
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            self.indexed.then(|| {
                self.standing
                    .lock()
                    .iter()
                    .find(|(standing_id, _)| standing_id == id)
                    .map(|(_, worker)| Arc::clone(worker))
            })
        }
    }
    for indexed in [false, true] {
        let (engine, heard) = keeping("least_load", false);
        let w0 = ready_worker(&url(0), MODEL);
        let w1 = ready_worker(&url(1), MODEL);
        let weak0 = Arc::downgrade(&w0);
        let host = Arc::new(SilentDrop {
            words: broadcast::channel(4).0,
            standing: Mutex::new(vec![(ObjectId::new(), w0), (ObjectId::new(), w1)]),
            indexed,
            standing_calls: AtomicUsize::new(0),
        });
        engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
        let (feed, channel) = monitor(&reports(&[1, 2], 0));
        engine.set_loads(channel);
        let task = running(&engine).await;
        assert_eq!(
            steps_of(&engine, &told_since(&heard)),
            [(id(0), 1), (id(1), 2)]
        );
        let standing_after_start = host.standing_calls.load(Ordering::Relaxed);

        host.standing.lock().remove(0);
        assert!(
            weak0.upgrade().is_none(),
            "dropping from standing releases the worker handle"
        );
        feed.publish(&reports(&[3, 4], 0));
        settle().await;
        assert_eq!(
            steps_of(&engine, &told_since(&heard)),
            [(id(1), 4)],
            "only the standing worker is told after the other is let go"
        );
        if indexed {
            assert_eq!(
                host.standing_calls.load(Ordering::Relaxed),
                standing_after_start,
                "indexed worker lookup avoids standing scans on dropped handle"
            );
        }
        task.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn a_replaced_worker_is_told_under_its_new_role_and_dp_rank() {
    let (engine, heard) = keeping("least_load", false);
    let workers = registry(1);
    engine.set_registry(Arc::clone(&workers) as Arc<dyn Members>);
    let (feed, channel) = monitor(&reports(&[1], 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let first = told_since(&heard);
    assert_eq!(first.len(), 1);
    assert_eq!((first[0].dp_rank, first[0].row.live_rate), (0, 1_000));

    let obj = workers.get_id_by_url(&url(0)).expect("worker 0");
    let mut spec = WorkerSpec::new(url(0));
    spec.dp_rank = Some(2);
    spec.dp_size = Some(4);
    let next = Arc::new(
        <BasicWorkerBuilder>::from_spec(spec)
            .worker_type(WorkerType::Prefill)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .build(),
    );
    next.set_status(WorkerStatus::Ready);
    assert!(workers.replace(&obj, next));
    feed.publish(&reports(&[2], 0));
    settle().await;
    let after = told_since(&heard);
    assert_eq!(after.len(), 1);
    assert_eq!(
        (after[0].dp_rank, after[0].row.live_rate),
        (2, 0),
        "told under the replacement's role and dp_rank"
    );
    task.abort();
}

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

    // Repeat: select! takes the membership word or the publication first at random.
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

    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &WaitingSample(20), t1);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    let seen: Vec<_> = heard.told.lock().drain(..).collect();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].worker, worker_id(&*workers[0]));
    assert_eq!(seen[0].row.waiting_uncached_tokens, 20);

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
    let seen_ids: Vec<_> = heard.told.lock().drain(..).map(|t| t.worker).collect();
    assert_eq!(
        seen_ids,
        vec![worker_id(&*workers[5])],
        "replacement must not receive its predecessor's load sample"
    );
    let t3b = t3 + Duration::from_millis(5);
    monitor.apply_pushed_load(&replacement, 0, &WaitingSample(44), t3b);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());
    let seen: Vec<_> = heard.told.lock().drain(..).collect();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].worker, worker_id(&*replacement));
    assert_eq!(seen[0].row.waiting_uncached_tokens, 44);
    workers[4] = replacement;

    let t4 = t3b + Duration::from_millis(10);
    // Ten publishes outrun the worker crate's DELTA_HISTORY (8), forcing a full scan.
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
        fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
            Members::id_by_url(&*self.registry, url)
        }
        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            Members::worker(&*self.registry, id)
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

#[tokio::test]
async fn two_rank_receipt_freshness_agrees_across_scored_admission_and_told_loads() {
    use smg_worker::worker::{ConnectionMode, RuntimeType};

    use crate::{
        engine::{
            framework::admission::{Admitted, Hold, LoadLimitRule, RequestTerms},
            records::{DecisionClock, PoolRecords},
        },
        stages::cost_terms::{Coefficients, CostTerm, LoadField},
    };

    let (engine, heard) = keeping("random", false);
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("zmq://fresh-two-rank:5555")
            .model(ModelCard::new(MODEL))
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).expect("registered");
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
    let r0 = EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(10_000.0),
        estimated_prefill_token_rate: Some(10_000.0),
        dp_rank_count: Some(2),
        load_only: true,
        ..EngineLoad::default()
    };
    let r1 = EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(5_000.0),
        estimated_prefill_token_rate: Some(2_000.0),
        dp_rank_count: Some(2),
        load_only: true,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &r0, t0 + Duration::from_millis(800), t0);
    monitor.apply_pushed_load_sent_by(
        &worker,
        1,
        &r1,
        t0 + Duration::from_secs(1),
        t0 + Duration::from_secs(1),
    );
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let sample = snap.sample_for(&worker).expect("two-rank sample");
    let sampled_at = sample.sampled_at;
    assert_eq!(sampled_at, t0 + Duration::from_secs(1));
    // Rank 0 is fresh at t0 + 800ms (200ms decay -> 8,000); rank 1 at t0 + 1s (5,000) -> 13,000.
    assert_eq!(
        sample
            .running_prefill
            .expect("precomputed running prefill")
            .tokens_at(sampled_at),
        13_000,
    );

    let spec = AppliedSpec::validate_in(
        &PolicySpec::preset("least_load").expect("preset"),
        &StageRegistry::builtin(),
        &[],
    )
    .expect("applied");
    let clock = DecisionClock::new();
    let workers: Arc<[Arc<dyn Worker>]> = [Arc::clone(&worker)].into();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let live = Live::at(spec.engine(), &clock, sampled_at, Some(&snap), None);
    let (scored, _) = pool.write(&workers, &live, &mut rows);
    let scored_load = scored[0].load.expect("scored load");
    assert!(scored_load.running_prefill_reported);
    assert_eq!(scored_load.running_prefill_tokens, 13_000);

    let mut admitted = Admitted::new(1);
    let rule = LoadLimitRule {
        role: "single",
        index: 0,
        pool: 0,
        terms: Coefficients::of(&[(CostTerm::Load(LoadField::RunningPrefillTokens), 1.0)]),
        loads: true,
        bound: 20_000.0,
        rest: 100,
        reopen: 50,
        sent: None,
        untold: None,
        uncached: 0.0,
        left: None,
        signals: Box::default(),
        capacity: None,
        request_terms: RequestTerms::default(),
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], Hold::NONE, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("load limits");
    let ids = [worker_id(worker.as_ref())];
    admitted.staffed(
        &limits,
        0,
        (&workers, &ids, None),
        Some(&snap),
        &clock,
        sampled_at,
    );
    let mut admission_used = None;
    admitted.uses(|u| admission_used = admission_used.or(Some(u.used)));
    assert_eq!(admission_used, Some(13_000.0));

    engine.tell_loads(&mut members, &mut cells, &snap);
    let told = heard.told.lock();
    assert_eq!(told.len(), 1);
    assert!(told[0].row.running_prefill_reported);
    assert_eq!(told[0].row.running_prefill_tokens, 13_000);
}
