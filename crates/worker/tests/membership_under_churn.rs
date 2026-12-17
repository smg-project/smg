//! The membership promises under churn: writers register, upsert, replace
//! and remove workers over a pool of URLs that outlives them, while readers
//! read and a subscriber follows the events, at 1,024 workers over 16
//! models, a seventeenth that comes and goes and an eighteenth that one
//! writer lays and removes. Every round holds the
//! writers still and checks the promises; a promise counts a round only
//! where what it claims occurred in that round. A run fails where a check
//! breaks, or where what a check claims occurred in none of its rounds.
//!
//! The seed fixes each thread's choices, not the interleaving. `CHURN_SEED`
//! (hex after `0x`, as a run prints it) repeats the first run's choices;
//! `CHURN_RUNS` (2) and `CHURN_SECS` (5 a run) set the runs. A value set
//! that does not read fails the test. The last line, `RESULT metric=...`,
//! gives the promises held in every round of every run, and their spread
//! over the runs.

#![cfg(feature = "test-util")]
#![expect(
    clippy::print_stderr,
    reason = "report the rounds, the promises and the interleavings"
)]

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use parking_lot::{Mutex, RwLock};
use smg_worker::{
    health::{circuit_breaker::CircuitBreakerConfig, resilience::resolve_resilience},
    identity::basic::{ConnectionMode, Worker},
    model_card::ModelCard,
    registry::{event::WorkerEvent, Generation, WorkerId},
    settings::RetryConfig,
    test_support::{no_health_check, BasicWorkerBuilder, WorkerRegistry},
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};
use tokio::sync::broadcast::{error::TryRecvError, Receiver};

const WORKERS: usize = 1_024;
const MODELS: usize = 16;
/// The model that comes and goes: one write in `RARE_ONE_IN` lays a worker
/// of it on a hot URL, where a later write soon ends it, so the model is
/// often left without workers (promise 4's retry settings).
const RARE: usize = MODELS;
const RARE_ONE_IN: usize = 128;
/// URLs a worker can take: more than the workers that stand at once, fewer
/// than the workers that come and go, so every URL is taken by several lives.
const URLS: usize = 1_280;
/// URLs three writes in four go to, so that writers meet on one URL.
const HOT_URLS: usize = 64;
/// Two URLs past the others, that no other write takes. Writer 0 moves one
/// worker of `PAIR_MODEL` between them, one write in `PAIR_ONE_IN` of its
/// own: its removal from one returns before its registration at the other
/// starts, so no membership holds workers at both (promise 1).
const PAIR: [usize; 2] = [URLS, URLS + 1];
const PAIR_MODEL: usize = 0;
const PAIR_ONE_IN: u64 = 2;
/// A model of its own at a URL of its own: writer 1 lays a worker of it and
/// removes it, one write in `EMPTIED_ONE_IN` of its own, so every round
/// leaves a model without workers (promise 4's retry settings).
const EMPTIED: usize = MODELS + 1;
const EMPTIED_URL: usize = URLS + PAIR.len();
const EMPTIED_ONE_IN: u64 = 8;
/// The retry count every worker carries (promise 4).
const RETRIES: u32 = 3;
/// The port of the first URL. The URLs are names only: nothing listens.
const PORT_BASE: usize = 30_000;
const WRITERS: usize = 6;
const READERS: usize = 3;
const ROUND: Duration = Duration::from_millis(250);
/// What one call may take (promise 6).
const CALL_BOUND: Duration = Duration::from_secs(2);
/// What the writers may take to park, the subscriber to read a round's
/// events and every thread to stop (promise 6).
const WAIT_BOUND: Duration = Duration::from_secs(10);
/// The label that tells one life of a URL from the next.
const LIFE: &str = "life";
/// The breaks of each check that a run prints.
const NOTES_A_CHECK: u64 = 4;

/// The checks, by index: the six promises of the goal, and at 0 one more,
/// that a worker an upsert hands in enters.
const CHECKS: [&str; 7] = [
    "U  a worker an upsert hands in enters (a Registered or Replaced event carries it)",
    "P1 a generation is a membership that existed: it holds every worker that stood through \
     the read, none gone before the round, no URL twice, none of another model, not both \
     workers of the pair",
    "P2 one live worker a URL, found by that URL",
    "P3 a worker returned by its removal is not routable",
    "P4 a removed worker is in no model's entry, a live one in its model's; a model left \
     without workers has no retry settings, one with workers the retry count they carry",
    "P5 a worker's events start with Registered, nothing follows Removed, a Replaced or Removed \
     starts from the life the last event left, they tell the membership",
    "P6 every call returns within its bound, nothing panics, every thread parks and stops",
];

/// What each check claims occurred in a round it counts.
const CLAIMS: [&str; 7] = [
    "an upsert ran and every event was read",
    "a read saw its model change and the pair moved",
    "two writes met on a URL",
    "a removal returned a worker",
    "a model was emptied",
    "an event came and every event was read",
    "a call ran",
];

/// What occurs in a round: the checks' claims are read from these.
#[derive(Clone, Copy)]
enum Occurrence {
    Write,
    Upsert,
    /// A removal that returned a worker.
    Removal,
    /// A write that started while another was on its URL.
    Meeting,
    /// A move of the pair's worker.
    Move,
    /// The model `EMPTIED` laid and emptied.
    Emptied,
    Read,
    /// A read that saw its model change.
    ChangedRead,
    Event,
}

const OCCURRENCES: usize = 9;

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// What the subscriber learned from the events.
#[derive(Default)]
struct Events {
    /// Lives a `Registered` or `Replaced` event carried this round.
    installed: HashSet<u64>,
    /// Ids registered and not removed, each with the life its last event
    /// left it at.
    live: HashMap<WorkerId, Option<u64>>,
    /// Ids removed in the run: no event registers one again.
    removed: HashSet<WorkerId>,
    /// Whether the subscriber fell behind this round.
    lagged_round: bool,
    lagged: u64,
}

/// The membership a check found and the round it opened: a reader holds
/// each generation it takes against the view it loaded before the read.
#[derive(Default)]
struct View {
    round: usize,
    /// The first life laid after the check. A life below it that is not in
    /// `lives` was gone before the round, and comes back nowhere.
    floor: u64,
    lives: HashSet<u64>,
    /// The life and URL of each worker the check found, by model and in all.
    by_model: Vec<Vec<(u64, usize)>>,
    all: Vec<(u64, usize)>,
}

struct Shared {
    registry: WorkerRegistry,
    urls: Vec<String>,
    models: Vec<String>,
    stop: AtomicBool,
    /// Writers park at their next write while set.
    hold: AtomicBool,
    parked: AtomicUsize,
    /// Set by the coordinator to the round whose writers are parked; the
    /// subscriber answers in `drained_round` once it read every event.
    quiet_round: AtomicUsize,
    drained_round: AtomicUsize,
    /// The round the writers write in; 0 is the setup.
    round: AtomicUsize,
    view: RwLock<Arc<View>>,
    next_life: AtomicU64,
    /// Writers on a URL.
    on_url: Vec<AtomicUsize>,
    /// What occurred, by round and kind.
    occurred: Vec<[AtomicU64; OCCURRENCES]>,
    slowest_call_us: AtomicU64,
    failed: [AtomicU64; 7],
    notes: Mutex<Vec<String>>,
    /// The lives each writer's upserts handed in this round.
    upserted: Vec<Mutex<Vec<u64>>>,
    events: Mutex<Events>,
}

impl Shared {
    /// Counts occurrences up to round `last_round`.
    fn new(last_round: usize) -> Self {
        Self {
            registry: WorkerRegistry::new(),
            urls: (0..=EMPTIED_URL)
                .map(|url| format!("http://127.0.0.1:{}", PORT_BASE + url))
                .collect(),
            models: (0..=EMPTIED)
                .map(|model| format!("model-{model:02}"))
                .collect(),
            stop: AtomicBool::new(false),
            hold: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            quiet_round: AtomicUsize::new(0),
            drained_round: AtomicUsize::new(0),
            round: AtomicUsize::new(0),
            view: RwLock::new(Arc::new(View::default())),
            next_life: AtomicU64::new(0),
            on_url: (0..=EMPTIED_URL).map(|_| AtomicUsize::new(0)).collect(),
            occurred: (0..=last_round).map(|_| Default::default()).collect(),
            slowest_call_us: AtomicU64::new(0),
            failed: Default::default(),
            notes: Mutex::new(Vec::new()),
            upserted: (0..WRITERS).map(|_| Mutex::new(Vec::new())).collect(),
            events: Mutex::new(Events::default()),
        }
    }

    fn broke(&self, check: usize, what: String) {
        if self.failed[check].fetch_add(1, Ordering::SeqCst) < NOTES_A_CHECK {
            self.notes
                .lock()
                .push(format!("{}: {what}", &CHECKS[check][..2]));
        }
    }

    /// Counts `what` to `round`, the round it occurred in: a write's round,
    /// or the round of the view a read was held against. A count that lands
    /// after its round was checked counts to no round's claims.
    fn count(&self, what: Occurrence, round: usize) {
        self.occurred[round][what as usize].fetch_add(1, Ordering::SeqCst);
    }

    fn counts_of(&self, round: usize) -> Counts {
        Counts(
            self.occurred[round]
                .each_ref()
                .map(|n| n.load(Ordering::SeqCst)),
        )
    }

    fn failures(&self) -> [u64; 7] {
        self.failed.each_ref().map(|n| n.load(Ordering::SeqCst))
    }

    fn total(&self, what: Occurrence) -> u64 {
        (0..self.occurred.len())
            .map(|round| self.counts_of(round).of(what))
            .sum()
    }

    fn timed<T>(&self, call: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let answer = call();
        let took = start.elapsed();
        self.slowest_call_us
            .fetch_max(took.as_micros() as u64, Ordering::Relaxed);
        if took > CALL_BOUND {
            self.broke(6, format!("a call took {took:?}"));
        }
        answer
    }

    /// Every registry write a writer makes, and nothing else, runs through
    /// here: it is timed, counts as a write of `round`, and as a meeting
    /// where another write is on its URL.
    fn write_at<T>(&self, url: usize, round: usize, call: impl FnOnce() -> T) -> T {
        if self.on_url[url].fetch_add(1, Ordering::SeqCst) > 0 {
            self.count(Occurrence::Meeting, round);
        }
        let answer = self.timed(call);
        self.on_url[url].fetch_sub(1, Ordering::SeqCst);
        self.count(Occurrence::Write, round);
        answer
    }

    fn worker(&self, url: usize, model: usize) -> Arc<dyn Worker> {
        let life = self.next_life.fetch_add(1, Ordering::Relaxed);
        // Every worker carries a retry override, resolved as a registration
        // resolves it, so a model with workers has their retry count, and
        // one left without workers must lose its settings.
        let mut spec = WorkerSpec::new(self.urls[url].as_str());
        spec.resilience.max_retries = Some(RETRIES);
        let (resilience, _breaker) = resolve_resilience(
            &RetryConfig::default(),
            &CircuitBreakerConfig::default(),
            true,
            true,
            &spec.resilience,
        );
        let worker = BasicWorkerBuilder::from_spec(spec)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(self.models[model].as_str()))
            .health_config(no_health_check())
            .resilience(resilience)
            .label(LIFE, life.to_string())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    }

    /// Waits until `done`, within `WAIT_BOUND`; past it, promise 6 breaks.
    fn wait_for(&self, stalled: &str, done: impl Fn() -> bool) -> bool {
        let start = Instant::now();
        while !done() {
            if start.elapsed() > WAIT_BOUND {
                self.broke(6, format!("{stalled} within {WAIT_BOUND:?}"));
                return false;
            }
            thread::yield_now();
        }
        true
    }
}

fn life_of(worker: &Arc<dyn Worker>) -> Option<u64> {
    worker.metadata().spec.labels.get(LIFE)?.parse().ok()
}

fn model_of(worker: &Arc<dyn Worker>) -> Option<usize> {
    worker.model_id().strip_prefix("model-")?.parse().ok()
}

fn url_of(worker: &Arc<dyn Worker>) -> Option<usize> {
    let port: usize = worker.url().rsplit(':').next()?.parse().ok()?;
    port.checked_sub(PORT_BASE)
}

/// Promise 3 on what a removal returned; whether it returned a worker.
fn removed(shared: &Shared, round: usize, gone: Option<Arc<dyn Worker>>) -> bool {
    let Some(gone) = gone else {
        return false;
    };
    shared.count(Occurrence::Removal, round);
    if shared.timed(|| gone.is_available()) {
        shared.broke(3, format!("{} is routable after its removal", gone.url()));
    }
    true
}

/// A write a writer makes at a URL.
#[derive(Clone, Copy, Debug)]
enum Form {
    Register,
    /// One of the four upserts, by index.
    Upsert(usize),
    Replace,
    Remove,
    /// A removal of the worker found at the URL, where it still stands.
    RemoveIf,
    RemoveByUrl,
}

fn write(shared: &Shared, me: usize, rng: &mut Rng) {
    let rare = rng.below(RARE_ONE_IN) == 0;
    let url = if rare || rng.below(4) < 3 {
        rng.below(HOT_URLS)
    } else {
        rng.below(URLS)
    };
    let model = if rare { RARE } else { rng.below(MODELS) };
    let form = match rng.below(32) {
        0..=3 => Form::Register,
        4..=15 => Form::Upsert(rng.below(4)),
        16..=27 => Form::Replace,
        28 => Form::Remove,
        29 | 30 => Form::RemoveIf,
        _ => Form::RemoveByUrl,
    };
    write_as(shared, me, url, model, form);
}

fn write_as(shared: &Shared, me: usize, url: usize, model: usize, form: Form) {
    let round = shared.round.load(Ordering::SeqCst);
    let registry = &shared.registry;
    let address = shared.urls[url].as_str();
    let id_at_url = || shared.timed(|| registry.get_id_by_url(address));
    match form {
        Form::Register => {
            let worker = shared.worker(url, model);
            shared.write_at(url, round, || registry.register(worker));
        }
        Form::Upsert(upsert) => {
            let worker = shared.worker(url, model);
            let life = life_of(&worker);
            shared.write_at(url, round, || match upsert {
                0 => registry.register_or_replace(worker),
                1 => registry.register_or_replace_clearing_drain(worker),
                2 => registry.register_or_replace_starting_anew(worker, false),
                _ => registry.register_or_replace_starting_anew(worker, true),
            });
            shared.count(Occurrence::Upsert, round);
            if let Some(life) = life {
                shared.upserted[me].lock().push(life);
            }
        }
        Form::Replace => {
            if let Some(id) = id_at_url() {
                let worker = shared.worker(url, model);
                shared.write_at(url, round, || registry.replace(&id, worker));
            }
        }
        Form::Remove => {
            if let Some(id) = id_at_url() {
                let gone = shared.write_at(url, round, || registry.remove(&id));
                removed(shared, round, gone);
            }
        }
        Form::RemoveIf => {
            let standing = shared.timed(|| registry.get_by_url(address));
            if let (Some(victim), Some(id)) = (standing, id_at_url()) {
                let gone = shared.write_at(url, round, || {
                    registry.remove_if(&id, |w| Arc::ptr_eq(w, &victim))
                });
                removed(shared, round, gone);
            }
        }
        Form::RemoveByUrl => {
            let gone = shared.write_at(url, round, || registry.remove_by_url(address));
            removed(shared, round, gone);
        }
    }
}

/// Moves the worker of the pair from the URL of the pair at `at` to the
/// other: the removal returns before the registration starts, so no
/// membership holds workers at both. The first call only lays the worker at
/// the first URL. The new worker is built first, so that its registration
/// follows the removal at once. A move that does not take place breaks
/// promise 1, whose pair check it leaves empty; one that does is counted.
fn move_pair(shared: &Shared, at: &mut Option<usize>) {
    let to = at.map_or(0, |at| 1 - at);
    let worker = shared.worker(PAIR[to], PAIR_MODEL);
    let round = shared.round.load(Ordering::SeqCst);
    let registry = &shared.registry;
    let left = at.map(|from| {
        let address = shared.urls[PAIR[from]].as_str();
        let gone = shared.write_at(PAIR[from], round, || registry.remove_by_url(address));
        let left = removed(shared, round, gone);
        if !left {
            shared.broke(1, format!("the worker of the pair did not leave {address}"));
        }
        left
    });
    let entered = shared.write_at(PAIR[to], round, || registry.register(worker));
    if left == Some(true) && entered.is_some() {
        shared.count(Occurrence::Move, round);
    }
    if entered.is_none() {
        shared.broke(
            1,
            format!(
                "the worker of the pair did not enter {}",
                shared.urls[PAIR[to]]
            ),
        );
    }
    *at = Some(to);
}

/// Lays a worker of `EMPTIED` at its URL and removes it, so that the model
/// holds no worker when the writers park. Either write failing breaks
/// promise 4.
fn empty_model(shared: &Shared) {
    let worker = shared.worker(EMPTIED_URL, EMPTIED);
    let round = shared.round.load(Ordering::SeqCst);
    let registry = &shared.registry;
    let address = shared.urls[EMPTIED_URL].as_str();
    let laid = shared.write_at(EMPTIED_URL, round, || registry.register(worker));
    let gone = shared.write_at(EMPTIED_URL, round, || registry.remove_by_url(address));
    let gone = removed(shared, round, gone);
    if laid.is_some() && gone {
        shared.count(Occurrence::Emptied, round);
    } else {
        shared.broke(
            4,
            format!("{address} did not take and give back a worker of model-{EMPTIED:02}"),
        );
    }
}

fn writer(shared: &Shared, me: usize, seed: u64) {
    let mut rng = Rng(seed);
    let mut written = 0_u64;
    let mut pair_at = None;
    while !shared.stop.load(Ordering::SeqCst) {
        if shared.hold.load(Ordering::SeqCst) {
            shared.parked.fetch_add(1, Ordering::SeqCst);
            while shared.hold.load(Ordering::SeqCst) && !shared.stop.load(Ordering::SeqCst) {
                thread::yield_now();
            }
            shared.parked.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        if me == 0 && written.is_multiple_of(PAIR_ONE_IN) {
            move_pair(shared, &mut pair_at);
        } else if me == 1 && written.is_multiple_of(EMPTIED_ONE_IN) {
            empty_model(shared);
        } else {
            write(shared, me, &mut rng);
        }
        written += 1;
    }
}

fn whose(model: Option<usize>) -> String {
    model.map_or_else(
        || "the global generation".to_owned(),
        |model| format!("the generation of model-{model:02}"),
    )
}

/// Promise 1 on one generation a reader took for `model` (`None`: the
/// global generation), against `view`, loaded before the read; the lives
/// it holds.
fn check_members(
    shared: &Shared,
    view: &View,
    members: &[Arc<dyn Worker>],
    model: Option<usize>,
) -> HashSet<u64> {
    let mut urls = HashSet::with_capacity(members.len());
    let mut lives = HashSet::with_capacity(members.len());
    let mut pair = [false; 2];
    for member in members {
        if !urls.insert(member.url()) {
            shared.broke(1, format!("{} is twice in {}", member.url(), whose(model)));
        }
        if let Some(side) = PAIR
            .iter()
            .position(|&end| shared.urls[end] == member.url())
        {
            pair[side] = true;
        }
        if model.is_some() && model_of(member) != model {
            shared.broke(1, format!("{} in {}", member.model_id(), whose(model)));
        }
        let Some(life) = life_of(member) else {
            shared.broke(
                1,
                format!("{} without a life in {}", member.url(), whose(model)),
            );
            continue;
        };
        if life < view.floor && !view.lives.contains(&life) {
            shared.broke(
                1,
                format!(
                    "{} life {life}, gone before round {}, in {}",
                    member.url(),
                    view.round,
                    whose(model)
                ),
            );
        }
        lives.insert(life);
    }
    if pair == [true; 2] {
        shared.broke(
            1,
            format!(
                "the workers at {} and {}, that never stood together, are both in {}",
                shared.urls[PAIR[0]],
                shared.urls[PAIR[1]],
                whose(model)
            ),
        );
    }
    // Read after the generation, and no life is laid twice: a worker of the
    // view that its URL still holds stood through the read.
    let stood = match model {
        Some(model) => view.by_model.get(model).map_or(&[][..], Vec::as_slice),
        None => view.all.as_slice(),
    };
    for &(life, url) in stood {
        if lives.contains(&life) {
            continue;
        }
        let holds = shared.timed(|| shared.registry.get_by_url(&shared.urls[url]));
        if holds.as_ref().and_then(life_of) == Some(life) {
            shared.broke(
                1,
                format!(
                    "{} life {life} stood through the read and is not in {}",
                    shared.urls[url],
                    whose(model)
                ),
            );
        }
    }
    lives
}

/// Promise 1 on a read of `model`'s entry: its generation, then the list
/// `list` takes, whose first member is asked if it is routable. Where their
/// lives differ, a write that changed the model landed between the two
/// snapshots, during the read: it counts a changed read to the round of
/// `view`, the round the read was held against.
fn read_model(
    shared: &Shared,
    view: &View,
    model: usize,
    list: impl FnOnce() -> Arc<[Arc<dyn Worker>]>,
) {
    let name = shared.models[model].as_str();
    let generation = shared.timed(|| shared.registry.generation(name));
    let before = check_members(shared, view, generation.members(), Some(model));
    let list = shared.timed(list);
    let after = check_members(shared, view, &list, Some(model));
    if let Some(member) = list.first() {
        shared.timed(|| member.is_available());
    }
    if before != after {
        shared.count(Occurrence::ChangedRead, view.round);
    }
}

fn reader(shared: &Shared, seed: u64) {
    let mut rng = Rng(seed);
    let registry = &shared.registry;
    let mut read = 0_u64;
    while !shared.stop.load(Ordering::SeqCst) {
        let view = Arc::clone(&shared.view.read());
        let model = if rng.below(RARE_ONE_IN) == 0 {
            RARE
        } else {
            rng.below(MODELS)
        };
        let name = shared.models[model].as_str();
        read_model(shared, &view, model, || registry.get_by_model(name));
        if read.is_multiple_of(32) {
            let global = shared.timed(|| registry.global_generation());
            check_members(shared, &view, global.members(), None);
        }
        let url = shared.urls[rng.below(URLS)].as_str();
        if let Some(found) = shared.timed(|| registry.get_by_url(url)) {
            if found.url() != url {
                shared.broke(2, format!("{url} found {}", found.url()));
            }
        }
        read += 1;
        shared.count(Occurrence::Read, view.round);
    }
}

fn take_event(shared: &Shared, state: &mut Events, event: WorkerEvent) {
    match event {
        WorkerEvent::Registered { worker_id, worker } => {
            if state.removed.contains(&worker_id) {
                shared.broke(
                    5,
                    format!("{} registered again after its Removed", worker_id.as_str()),
                );
            }
            let life = life_of(&worker);
            if state.live.insert(worker_id.clone(), life).is_some() && !state.lagged_round {
                shared.broke(5, format!("{} registered twice", worker_id.as_str()));
            }
            if let Some(life) = life {
                state.installed.insert(life);
            }
        }
        WorkerEvent::Replaced {
            worker_id,
            old,
            new,
        } => {
            let life = life_of(&new);
            match state.live.insert(worker_id.clone(), life) {
                _ if state.lagged_round => {}
                None => shared.broke(
                    5,
                    format!("{} replaced outside its life", worker_id.as_str()),
                ),
                Some(left) if left != life_of(&old) => shared.broke(
                    5,
                    format!(
                        "{} replaced from life {:?}, its events left it at {left:?}",
                        worker_id.as_str(),
                        life_of(&old)
                    ),
                ),
                Some(_) => {}
            }
            if let Some(life) = life {
                state.installed.insert(life);
            }
        }
        WorkerEvent::StatusChanged { worker_id, .. } => {
            if !state.lagged_round && !state.live.contains_key(&worker_id) {
                shared.broke(
                    5,
                    format!("{} changed status outside its life", worker_id.as_str()),
                );
            }
        }
        WorkerEvent::Removed { worker_id, worker } => {
            match state.live.remove(&worker_id) {
                _ if state.lagged_round => {}
                None => shared.broke(
                    5,
                    format!("{} removed outside its life", worker_id.as_str()),
                ),
                Some(left) if left != life_of(&worker) => shared.broke(
                    5,
                    format!(
                        "{} removed at life {:?}, its events left it at {left:?}",
                        worker_id.as_str(),
                        life_of(&worker)
                    ),
                ),
                Some(_) => {}
            }
            state.removed.insert(worker_id);
        }
    }
}

fn subscriber(shared: &Shared, mut events: Receiver<WorkerEvent>) {
    loop {
        let quiet = shared.quiet_round.load(Ordering::SeqCst);
        match events.try_recv() {
            Ok(event) => {
                // The round's events are read before the next round opens.
                shared.count(Occurrence::Event, shared.round.load(Ordering::SeqCst));
                take_event(shared, &mut shared.events.lock(), event);
            }
            Err(TryRecvError::Lagged(missed)) => {
                let mut state = shared.events.lock();
                state.lagged += missed;
                state.lagged_round = true;
            }
            Err(TryRecvError::Empty) => {
                if quiet > shared.drained_round.load(Ordering::SeqCst) {
                    shared.drained_round.store(quiet, Ordering::SeqCst);
                }
                if shared.stop.load(Ordering::SeqCst) {
                    return;
                }
                thread::yield_now();
            }
            Err(TryRecvError::Closed) => return,
        }
    }
}

/// The view a reader holds its generations against from `round` on.
fn view_of(shared: &Shared, live: &[(WorkerId, Arc<dyn Worker>)], round: usize) -> View {
    let mut view = View {
        round,
        floor: shared.next_life.load(Ordering::SeqCst),
        lives: HashSet::with_capacity(live.len()),
        by_model: vec![Vec::new(); shared.models.len()],
        all: Vec::with_capacity(live.len()),
    };
    for (_, worker) in live {
        if let (Some(life), Some(url), Some(model)) =
            (life_of(worker), url_of(worker), model_of(worker))
        {
            view.lives.insert(life);
            view.all.push((life, url));
            if let Some(entry) = view.by_model.get_mut(model) {
                entry.push((life, url));
            }
        }
    }
    view
}

/// What a check found beside the breaks it counted.
struct Checked {
    /// Whether every event of the round was read (U and P5 count the round
    /// only then).
    complete: bool,
    live: usize,
    /// The view of the round the check opens.
    view: View,
}

/// The checks of a round, with every writer parked and every event read.
fn check_round(shared: &Shared, next_round: usize) -> Checked {
    let registry = &shared.registry;
    let live = registry.get_all_with_ids();

    // P2: one live worker a URL, and the URL reaches it.
    let mut by_url: HashMap<&str, &WorkerId> = HashMap::with_capacity(live.len());
    for (id, worker) in &live {
        if let Some(other) = by_url.insert(worker.url(), id) {
            shared.broke(
                2,
                format!(
                    "{} holds two live workers, {} and {}",
                    worker.url(),
                    other.as_str(),
                    id.as_str()
                ),
            );
        }
        let bound = registry.get_id_by_url(worker.url());
        if bound.as_ref() != Some(id) {
            shared.broke(
                2,
                format!(
                    "live worker {} at {}: the URL reaches {:?}",
                    id.as_str(),
                    worker.url(),
                    bound.map(|bound| bound.as_str().to_owned())
                ),
            );
        }
    }

    // P4: every member of a model's entry stands at its URL, and every live
    // worker is a member of its model's entry.
    let mut members = 0;
    for name in &shared.models {
        for member in registry.get_by_model(name).iter() {
            members += 1;
            let standing = registry.get_by_url(member.url());
            if !standing.is_some_and(|standing| Arc::ptr_eq(&standing, member)) {
                shared.broke(
                    4,
                    format!("{name} lists a worker at {} that is not live", member.url()),
                );
            }
        }
    }
    for (id, worker) in &live {
        if !registry
            .get_by_model(worker.model_id())
            .iter()
            .any(|member| Arc::ptr_eq(member, worker))
        {
            shared.broke(
                4,
                format!("live worker {} is not in its model's entry", id.as_str()),
            );
        }
    }
    if members != live.len() {
        shared.broke(
            4,
            format!(
                "{members} members of model entries, {} live workers",
                live.len()
            ),
        );
    }

    // P4: a model left without workers has no retry settings, and one with
    // workers has the retry count they carry.
    let mut by_model = vec![0_usize; shared.models.len()];
    for (_, worker) in &live {
        if let Some(count) = model_of(worker).and_then(|model| by_model.get_mut(model)) {
            *count += 1;
        }
    }
    for (name, &workers) in shared.models.iter().zip(&by_model) {
        let retries = registry
            .get_retry_config(name)
            .map(|retry| retry.max_retries);
        if workers == 0 && retries.is_some() {
            shared.broke(
                4,
                format!("{name} has no worker and keeps its retry settings"),
            );
        } else if workers > 0 && retries != Some(RETRIES) {
            shared.broke(
                4,
                format!("{name} has {workers} workers and retry count {retries:?}, not {RETRIES}"),
            );
        }
    }

    // U and P5 from the events.
    let lives: HashMap<WorkerId, Option<u64>> = live
        .iter()
        .map(|(id, worker)| (id.clone(), life_of(worker)))
        .collect();
    let mut state = shared.events.lock();
    let complete = !state.lagged_round;
    if complete {
        let differ = state
            .live
            .iter()
            .filter(|&(id, life)| lives.get(id) != Some(life))
            .count()
            + lives
                .keys()
                .filter(|&id| !state.live.contains_key(id))
                .count();
        if differ > 0 {
            shared.broke(
                5,
                format!(
                    "the events leave {} workers live, the registry holds {}, {differ} differ \
                     by id or life",
                    state.live.len(),
                    lives.len()
                ),
            );
        }
        let mut lost = 0;
        for log in &shared.upserted {
            for life in log.lock().iter() {
                if !state.installed.contains(life) {
                    lost += 1;
                }
            }
        }
        if lost > 0 {
            shared.broke(
                0,
                format!("{lost} workers handed to an upsert entered by no event"),
            );
        }
    }
    state.live = lives;
    state.installed.clear();
    state.lagged_round = false;
    drop(state);
    for log in &shared.upserted {
        log.lock().clear();
    }
    Checked {
        complete,
        live: live.len(),
        view: view_of(shared, &live, next_round),
    }
}

/// How a round's check went.
#[derive(Clone, Copy, PartialEq)]
enum Checkpoint {
    /// The writers did not park or the subscriber did not read the events:
    /// no check ran.
    Unsettled,
    /// The check ran, and the subscriber fell behind in the round.
    Lagged,
    /// The check ran, and every event of the round was read.
    Complete,
}

/// What occurred in one round, by kind.
#[derive(Clone, Copy)]
struct Counts([u64; OCCURRENCES]);

impl Counts {
    fn of(self, what: Occurrence) -> u64 {
        self.0[what as usize]
    }

    /// Whether each check counts the round: its check ran and all it claims
    /// occurred in it. The one place a round is counted to a check.
    fn claims(self, checkpoint: Checkpoint) -> [bool; 7] {
        if checkpoint == Checkpoint::Unsettled {
            return [false; 7];
        }
        let complete = checkpoint == Checkpoint::Complete;
        let occurred = |what| self.of(what) > 0;
        [
            complete && occurred(Occurrence::Upsert),
            occurred(Occurrence::ChangedRead) && occurred(Occurrence::Move),
            occurred(Occurrence::Meeting),
            occurred(Occurrence::Removal),
            occurred(Occurrence::Emptied),
            complete && occurred(Occurrence::Event),
            occurred(Occurrence::Write) || occurred(Occurrence::Read),
        ]
    }
}

/// What one run found.
struct Run {
    seed: u64,
    rounds: usize,
    /// Promises of the six that broke in no round, with what they claim
    /// occurring in at least one.
    kept: usize,
    /// The checks, U among them, that the run did not exercise: what they
    /// claim occurred in no round.
    uncovered: Vec<&'static str>,
    breaks: u64,
    interleaved: bool,
}

fn churn(seed: u64, run_for: Duration, run: usize, runs: usize) -> Run {
    eprintln!(
        "run {run} of {runs}: seed {seed:#018x}, {WORKERS} workers at the start over {MODELS} \
         models, one that comes and goes and one emptied, {URLS} URLs ({HOT_URLS} hot), the \
         pair's two and the emptied model's one, \
         {WRITERS} writers, {READERS} readers, {run_for:?}"
    );
    // Every round sleeps a whole `ROUND`, and the writers go on into the
    // round after the last.
    let last_round = run_for.as_nanos().div_ceil(ROUND.as_nanos()) as usize + 1;
    let shared = Arc::new(Shared::new(last_round));

    for url in 0..WORKERS {
        let worker = shared.worker(url, url % MODELS);
        assert!(
            shared.registry.register(worker).is_some(),
            "worker {url} registers"
        );
    }
    let start = shared.registry.get_all_with_ids();
    // Subscribed once the setup stands, which the subscriber starts from: the
    // setup's events need not fit the event channel.
    let events = shared.registry.subscribe_events();
    shared.events.lock().live = start
        .iter()
        .map(|(id, worker)| (id.clone(), life_of(worker)))
        .collect();
    let mut live_at_last_check = start.len();
    *shared.view.write() = Arc::new(view_of(&shared, &start, 1));
    drop(start);

    let mut handles = Vec::new();
    {
        let shared = Arc::clone(&shared);
        handles.push(thread::spawn(move || subscriber(&shared, events)));
    }
    let mut failed_before = shared.failures();
    shared.round.store(1, Ordering::SeqCst);
    let mut seeds = Rng(seed);
    for me in 0..WRITERS {
        let shared = Arc::clone(&shared);
        let seed = seeds.next_u64();
        handles.push(thread::spawn(move || writer(&shared, me, seed)));
    }
    for _ in 0..READERS {
        let shared = Arc::clone(&shared);
        let seed = seeds.next_u64();
        handles.push(thread::spawn(move || reader(&shared, seed)));
    }

    let mut rounds = 0;
    let mut held = [0_usize; 7];
    let mut counted = [0_usize; 7];
    let mut first_broken = [None; 7];
    let mut complete_rounds = 0;
    let deadline = Instant::now() + run_for;
    while Instant::now() < deadline {
        thread::sleep(ROUND);
        rounds += 1;
        shared.hold.store(true, Ordering::SeqCst);
        let settled = shared.wait_for("the writers did not park", || {
            shared.parked.load(Ordering::SeqCst) >= WRITERS
        }) && {
            shared.quiet_round.store(rounds, Ordering::SeqCst);
            shared.wait_for("the subscriber did not read the round's events", || {
                shared.drained_round.load(Ordering::SeqCst) >= rounds
            })
        };
        let mut checkpoint = Checkpoint::Unsettled;
        if settled {
            let checked = check_round(&shared, rounds + 1);
            checkpoint = if checked.complete {
                complete_rounds += 1;
                Checkpoint::Complete
            } else {
                Checkpoint::Lagged
            };
            live_at_last_check = checked.live;
            *shared.view.write() = Arc::new(checked.view);
        }
        let claims = shared.counts_of(rounds).claims(checkpoint);
        // One reading serves this round and is the next round's baseline:
        // a reader's break between two readings would count to neither.
        let failed = shared.failures();
        for (check, (now, before)) in failed.iter().zip(failed_before).enumerate() {
            if claims[check] {
                counted[check] += 1;
            }
            if *now != before {
                first_broken[check].get_or_insert(rounds);
            } else if claims[check] {
                held[check] += 1;
            }
        }
        if !settled {
            break;
        }
        // Taken with the writers parked, so that a write's break of the next
        // round is never in its baseline.
        failed_before = failed;
        shared.round.store(rounds + 1, Ordering::SeqCst);
        shared.hold.store(false, Ordering::SeqCst);
    }
    shared.stop.store(true, Ordering::SeqCst);
    let stopping = Instant::now();
    while handles.iter().any(|handle| !handle.is_finished()) && stopping.elapsed() < WAIT_BOUND {
        thread::sleep(Duration::from_millis(1));
    }
    let (mut panicked, mut stuck) = (0, 0);
    for handle in handles {
        if !handle.is_finished() {
            stuck += 1;
        } else if handle.join().is_err() {
            panicked += 1;
        }
    }
    if panicked > 0 {
        shared.broke(6, format!("{panicked} threads panicked"));
    }
    if stuck > 0 {
        shared.broke(
            6,
            format!("{stuck} threads did not stop within {WAIT_BOUND:?}"),
        );
    }

    // The live workers come from the last check, not from the registry: a
    // thread that did not stop may hold a shard a count would wait on.
    let state = shared.events.lock();
    eprintln!(
        "rounds {rounds}; writes {}, of them {} upserts and {} removals; reads {}; \
         writes that met another on their URL {}; reads that saw their model change {}; moves \
         of the pair {}; models emptied {}; events read {}, missed {} (rounds with every event \
         read: {complete_rounds}); slowest call {} us; live workers at the last check \
         {live_at_last_check}",
        shared.total(Occurrence::Write),
        shared.total(Occurrence::Upsert),
        shared.total(Occurrence::Removal),
        shared.total(Occurrence::Read),
        shared.total(Occurrence::Meeting),
        shared.total(Occurrence::ChangedRead),
        shared.total(Occurrence::Move),
        shared.total(Occurrence::Emptied),
        shared.total(Occurrence::Event),
        state.lagged,
        shared.slowest_call_us.load(Ordering::SeqCst),
    );
    drop(state);
    let mut kept = 0;
    let mut uncovered = Vec::new();
    for (check, name) in CHECKS.iter().enumerate() {
        let failed = shared.failed[check].load(Ordering::SeqCst);
        let covered = if counted[check] == 0 {
            format!("; not covered: never {}", CLAIMS[check])
        } else {
            String::new()
        };
        if !covered.is_empty() {
            uncovered.push(CHECKS[check][..2].trim_end());
        } else if check > 0 && failed == 0 {
            kept += 1;
        }
        eprintln!(
            "{name}: held in {} of the {} rounds where {}, {failed} breaks{}{covered}",
            held[check],
            counted[check],
            CLAIMS[check],
            first_broken[check]
                .map(|round| format!(", first in round {round} (seed {seed:#018x})"))
                .unwrap_or_default()
        );
    }
    for note in shared.notes.lock().iter() {
        eprintln!("  {note}");
    }
    eprintln!("promises held in run {run}: {kept} of 6");

    Run {
        seed,
        rounds,
        kept,
        uncovered,
        breaks: shared
            .failed
            .iter()
            .map(|failed| failed.load(Ordering::SeqCst))
            .sum(),
        interleaved: shared.total(Occurrence::Meeting) > 0
            && shared.total(Occurrence::ChangedRead) > 0,
    }
}

/// The value of `name` where it is set, as `read` reads it. A value set
/// that does not read fails the test: the variables are there to repeat a
/// run.
fn from_env<T>(name: &str, read: impl FnOnce(&str) -> Option<T>) -> Option<T> {
    let value = std::env::var_os(name)?;
    let read = value.to_str().and_then(|value| read(value.trim()));
    assert!(read.is_some(), "{name}={value:?} does not read");
    read
}

#[test]
fn membership_promises_hold_under_churn() {
    let first_seed = from_env("CHURN_SEED", |seed| {
        u64::from_str_radix(seed.strip_prefix("0x")?, 16).ok()
    })
    .unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos() as u64)
    });
    let runs = from_env("CHURN_RUNS", |runs| runs.parse::<usize>().ok())
        .unwrap_or(2)
        .max(1);
    let run_for =
        Duration::from_secs(from_env("CHURN_SECS", |secs| secs.parse::<u64>().ok()).unwrap_or(5));

    let mut seeds = Rng(!first_seed);
    let outcomes: Vec<Run> = (1..=runs)
        .map(|run| {
            let seed = if run == 1 {
                first_seed
            } else {
                seeds.next_u64()
            };
            churn(seed, run_for, run, runs)
        })
        .collect();
    let least = outcomes.iter().map(|run| run.kept).min().unwrap_or(0);
    let most = outcomes.iter().map(|run| run.kept).max().unwrap_or(0);
    let rounds: usize = outcomes.iter().map(|run| run.rounds).sum();
    eprintln!(
        "RESULT metric=membership_promises_held value={least} unit=of_6 spread={} runs={runs} \
         rounds={rounds} seed={first_seed:#018x}",
        most - least
    );

    for run in &outcomes {
        assert!(run.rounds > 0, "no round ran (seed {:#018x})", run.seed);
        assert!(
            run.interleaved,
            "no interleaving occurred (seed {:#018x})",
            run.seed
        );
        assert_eq!(
            run.breaks, 0,
            "a check broke under churn (seed {:#018x})",
            run.seed
        );
        assert!(
            run.uncovered.is_empty(),
            "what a check claims occurred in no round (seed {:#018x}): {}",
            run.seed,
            run.uncovered.join(", ")
        );
    }
}

/// A read sees a change only where a write between its snapshots changed its model.
#[test]
fn a_read_sees_a_change_only_where_its_model_changed_during_it() {
    // (the URL written between the read's snapshots of model 3 and the model
    // upserted there, `None` for a removal; whether the read saw a change)
    let rows = [
        (None, false),
        (Some((5, Some(3))), true),
        (Some((5, Some(4))), false),
        (Some((3, None)), true),
        (Some((3, Some(3))), true),
        (Some((3, Some(4))), true),
        (Some((4, Some(4))), false),
    ];
    for (write, saw) in rows {
        let shared = Shared::new(0);
        for url in [3, 4] {
            assert!(shared.registry.register(shared.worker(url, url)).is_some());
        }
        read_model(&shared, &View::default(), 3, || {
            match write {
                Some((url, Some(model))) => {
                    shared
                        .registry
                        .register_or_replace(shared.worker(url, model));
                }
                Some((url, None)) => {
                    shared.registry.remove_by_url(&shared.urls[url]);
                }
                None => {}
            }
            shared.registry.get_by_model(&shared.models[3])
        });
        let changed = shared.counts_of(0).of(Occurrence::ChangedRead) > 0;
        assert_eq!(changed, saw, "{write:?}");
    }
}

/// A check counts a round only where its check ran and all it claims occurred in it.
#[test]
fn a_check_counts_a_round_only_where_its_check_ran_and_all_it_claims_occurred() {
    let all = Counts([1; OCCURRENCES]);
    assert_eq!(all.claims(Checkpoint::Complete), [true; 7]);
    let lagged = [false, true, true, true, true, false, true];
    assert_eq!(all.claims(Checkpoint::Lagged), lagged);
    assert_eq!(all.claims(Checkpoint::Unsettled), [false; 7]);
    // (what did not occur in the round, the checks that then do not count it)
    let rows: [(&[Occurrence], &[usize]); 9] = [
        (&[Occurrence::Upsert], &[0]),
        (&[Occurrence::ChangedRead], &[1]),
        (&[Occurrence::Move], &[1]),
        (&[Occurrence::Meeting], &[2]),
        (&[Occurrence::Removal], &[3]),
        (&[Occurrence::Emptied], &[4]),
        (&[Occurrence::Event], &[5]),
        (&[Occurrence::Write], &[]),
        (&[Occurrence::Write, Occurrence::Read], &[6]),
    ];
    for (row, (absent, uncounted)) in rows.into_iter().enumerate() {
        let mut round = all;
        for &what in absent {
            round.0[what as usize] = 0;
        }
        let meant: Vec<bool> = (0..CHECKS.len())
            .map(|check| !uncounted.contains(&check))
            .collect();
        assert_eq!(
            round.claims(Checkpoint::Complete).to_vec(),
            meant,
            "row {row}"
        );
    }
}

/// A read counts to the round of its view, also where it ends in the next.
#[test]
fn a_changed_read_counts_to_the_round_of_its_view() {
    let shared = Shared::new(2);
    for url in [3, 4] {
        assert!(shared.registry.register(shared.worker(url, url)).is_some());
    }
    let view = View {
        round: 1,
        ..View::default()
    };
    read_model(&shared, &view, 3, || {
        // Round 2 opens during the read, and its writers move the pair.
        shared.round.store(2, Ordering::SeqCst);
        shared.count(Occurrence::Move, 2);
        shared.registry.register_or_replace(shared.worker(5, 3));
        shared.registry.get_by_model(&shared.models[3])
    });
    assert_eq!(shared.counts_of(1).of(Occurrence::ChangedRead), 1);
    assert_eq!(shared.counts_of(2).of(Occurrence::ChangedRead), 0);
    assert!(!shared.counts_of(2).claims(Checkpoint::Complete)[1]);
}

/// A write counts, and meets one on its URL, only where it calls the registry.
#[test]
fn a_write_counts_and_meets_only_where_it_calls_a_registry_write() {
    // (the write, whether its URL holds a worker, whether it calls a write)
    let rows = [
        (Form::Register, false, true),
        (Form::Register, true, true),
        (Form::Upsert(0), false, true),
        (Form::Upsert(3), true, true),
        (Form::Replace, false, false),
        (Form::Replace, true, true),
        (Form::Remove, false, false),
        (Form::Remove, true, true),
        (Form::RemoveIf, false, false),
        (Form::RemoveIf, true, true),
        (Form::RemoveByUrl, false, true),
        (Form::RemoveByUrl, true, true),
    ];
    for (form, taken, calls) in rows {
        let shared = Shared::new(1);
        shared.round.store(1, Ordering::SeqCst);
        if taken {
            assert!(shared.registry.register(shared.worker(3, 3)).is_some());
        }
        // Another write is on the URL.
        shared.on_url[3].store(1, Ordering::SeqCst);
        write_as(&shared, 0, 3, 3, form);
        let round = shared.counts_of(1);
        assert_eq!(
            (round.of(Occurrence::Write), round.of(Occurrence::Meeting)),
            (u64::from(calls), u64::from(calls)),
            "{form:?} at a URL taken: {taken}"
        );
    }
}

/// Writes meet only where another is on their URL: two in turn at an idle one
/// meet no one, and each leaves the URL idle.
#[test]
fn writes_in_turn_at_an_idle_url_meet_no_one() {
    let shared = Shared::new(1);
    shared.round.store(1, Ordering::SeqCst);
    write_as(&shared, 0, 3, 3, Form::Register);
    write_as(&shared, 0, 3, 3, Form::RemoveByUrl);
    let round = shared.counts_of(1);
    assert_eq!(
        (round.of(Occurrence::Write), round.of(Occurrence::Meeting)),
        (2, 0)
    );
    assert_eq!(shared.on_url[3].load(Ordering::SeqCst), 0);
}

/// A worker its URL still holds after a read stood through the read.
#[test]
fn a_read_missing_a_worker_breaks_promise_1_only_where_its_url_still_holds_it() {
    // (the write of the round at the worker's URL; whether a read that
    // misses the worker breaks promise 1)
    let rows = [
        (Form::Register, true),
        (Form::Replace, false),
        (Form::RemoveByUrl, false),
    ];
    for (form, breaks) in rows {
        let shared = Shared::new(1);
        assert!(shared.registry.register(shared.worker(3, 3)).is_some());
        let view = view_of(&shared, &shared.registry.get_all_with_ids(), 1);
        shared.round.store(1, Ordering::SeqCst);
        // The write moves the URL to model 4, so an empty model 3 is valid.
        write_as(&shared, 0, 3, 4, form);
        check_members(&shared, &view, &[], Some(3));
        assert_eq!(shared.failures()[1] > 0, breaks, "{form:?}");
    }
}
