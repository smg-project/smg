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
    "a read overlapped a write that changed its model",
    "two writes met on a URL",
    "a removal returned a worker",
    "a write ran",
    "an event came and every event was read",
    "a call ran",
];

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
    /// Models a `Registered` or `Replaced` event laid a worker in this round.
    models_entered: HashSet<usize>,
    /// Ids registered and not removed, each with the life its last event
    /// left it at.
    live: HashMap<WorkerId, Option<u64>>,
    /// Ids removed in the run: no event registers one again.
    removed: HashSet<WorkerId>,
    /// Whether the subscriber fell behind this round.
    lagged_round: bool,
    lagged: u64,
    seen: u64,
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
    /// The round the writers write in.
    round: AtomicUsize,
    /// The last round a write of each URL started in.
    touched: Vec<AtomicUsize>,
    view: RwLock<Arc<View>>,
    next_life: AtomicU64,
    /// The writes of each model's entry in flight, by ticket, with the reads
    /// of the model each was in flight across.
    flights: Vec<Mutex<HashMap<u64, u64>>>,
    next_ticket: AtomicU64,
    /// Times writer 1 laid and removed the worker of `EMPTIED`.
    emptied: AtomicU64,
    /// Writers on a URL.
    on_url: Vec<AtomicUsize>,
    meetings: AtomicU64,
    overlapped_reads: AtomicU64,
    reads: AtomicU64,
    writes: AtomicU64,
    removals: AtomicU64,
    upserts: AtomicU64,
    slowest_call_us: AtomicU64,
    failed: [AtomicU64; 7],
    notes: Mutex<Vec<String>>,
    /// The lives each writer's upserts handed in this round.
    upserted: Vec<Mutex<Vec<u64>>>,
    events: Mutex<Events>,
}

impl Shared {
    fn new() -> Self {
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
            round: AtomicUsize::new(1),
            touched: (0..=EMPTIED_URL).map(|_| AtomicUsize::new(0)).collect(),
            view: RwLock::new(Arc::new(View::default())),
            next_life: AtomicU64::new(0),
            flights: (0..=EMPTIED).map(|_| Mutex::new(HashMap::new())).collect(),
            next_ticket: AtomicU64::new(0),
            emptied: AtomicU64::new(0),
            on_url: (0..URLS).map(|_| AtomicUsize::new(0)).collect(),
            meetings: AtomicU64::new(0),
            overlapped_reads: AtomicU64::new(0),
            reads: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            removals: AtomicU64::new(0),
            upserts: AtomicU64::new(0),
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

    /// Runs `call`, a write meant to change `model`'s entry, that answers the
    /// model whose entry it changed.
    fn changing(
        &self,
        model: Option<usize>,
        call: impl FnOnce() -> Option<usize>,
    ) -> Option<usize> {
        let write = self.write_starts(model);
        let changed = call();
        self.write_ends(write, changed);
        changed
    }

    /// Starts a write meant to change `model`'s entry: its model and ticket.
    fn write_starts(&self, model: Option<usize>) -> Option<(usize, u64)> {
        let model = model?;
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        self.flights[model].lock().insert(ticket, 0);
        Some((model, ticket))
    }

    /// Ends `write`, that changed `changed`'s entry. The reads it spanned
    /// overlap a write only where it changed the model it was meant to.
    fn write_ends(&self, write: Option<(usize, u64)>, changed: Option<usize>) {
        let Some((model, ticket)) = write else {
            return;
        };
        let reads = self.flights[model].lock().remove(&ticket).unwrap_or(0);
        if changed == Some(model) {
            self.overlapped_reads.fetch_add(reads, Ordering::Relaxed);
        }
    }

    /// Starts a read of `model`'s entry: the writes of the model in flight.
    fn read_starts(&self, model: usize) -> Vec<u64> {
        self.flights[model].lock().keys().copied().collect()
    }

    /// Ends a read begun with `in_flight`: a write still in flight spanned it.
    fn read_ends(&self, model: usize, in_flight: &[u64]) {
        let mut flights = self.flights[model].lock();
        for ticket in in_flight {
            if let Some(across) = flights.get_mut(ticket) {
                *across += 1;
            }
        }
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

/// Promise 3 on what a removal returned; the model of the worker it
/// returned, whose entry it changed.
fn removed(shared: &Shared, gone: Option<Arc<dyn Worker>>) -> Option<usize> {
    let gone = gone?;
    shared.removals.fetch_add(1, Ordering::Relaxed);
    if gone.is_available() {
        shared.broke(3, format!("{} is routable after its removal", gone.url()));
    }
    model_of(&gone)
}

fn write(shared: &Shared, me: usize, rng: &mut Rng) {
    let rare = rng.below(RARE_ONE_IN) == 0;
    let url = if rare || rng.below(4) < 3 {
        rng.below(HOT_URLS)
    } else {
        rng.below(URLS)
    };
    let model = if rare { RARE } else { rng.below(MODELS) };
    // Before any write: a reader that finds the URL untouched after its
    // read knows the URL's worker stood through it.
    shared.touched[url].store(shared.round.load(Ordering::SeqCst), Ordering::SeqCst);
    let standing = shared.registry.get_by_url(&shared.urls[url]);
    if shared.on_url[url].fetch_add(1, Ordering::SeqCst) > 0 {
        shared.meetings.fetch_add(1, Ordering::Relaxed);
    }
    let registry = &shared.registry;
    let address = shared.urls[url].as_str();
    // A removal is meant to change the model of the worker that stood.
    let standing_model = standing.as_ref().and_then(model_of);
    match rng.below(32) {
        0..=3 => {
            let worker = shared.worker(url, model);
            shared.changing(Some(model), || {
                shared.timed(|| registry.register(worker)).map(|_| model)
            });
        }
        4..=15 => {
            let worker = shared.worker(url, model);
            let life = life_of(&worker);
            let form = rng.below(4);
            shared.changing(Some(model), || {
                shared.timed(|| match form {
                    0 => registry.register_or_replace(worker),
                    1 => registry.register_or_replace_clearing_drain(worker),
                    2 => registry.register_or_replace_starting_anew(worker, false),
                    _ => registry.register_or_replace_starting_anew(worker, true),
                });
                Some(model)
            });
            shared.upserts.fetch_add(1, Ordering::Relaxed);
            if let Some(life) = life {
                shared.upserted[me].lock().push(life);
            }
        }
        16..=27 => {
            if let Some(id) = registry.get_id_by_url(address) {
                let worker = shared.worker(url, model);
                shared.changing(Some(model), || {
                    shared
                        .timed(|| registry.replace(&id, worker))
                        .then_some(model)
                });
            }
        }
        28 => {
            if let Some(id) = registry.get_id_by_url(address) {
                shared.changing(standing_model, || {
                    removed(shared, shared.timed(|| registry.remove(&id)))
                });
            }
        }
        29 | 30 => {
            if let (Some(victim), Some(id)) = (&standing, registry.get_id_by_url(address)) {
                shared.changing(standing_model, || {
                    removed(
                        shared,
                        shared.timed(|| registry.remove_if(&id, |w| Arc::ptr_eq(w, victim))),
                    )
                });
            }
        }
        _ => {
            shared.changing(standing_model, || {
                removed(shared, shared.timed(|| registry.remove_by_url(address)))
            });
        }
    }
    shared.on_url[url].fetch_sub(1, Ordering::SeqCst);
    shared.writes.fetch_add(1, Ordering::Relaxed);
}

/// Moves the worker of the pair from the URL of the pair at `at` to the
/// other: the removal returns before the registration starts, so no
/// membership holds workers at both. The first call only lays the worker at
/// the first URL. The new worker is built first, so that its registration
/// follows the removal at once. A move that does not take place breaks
/// promise 1, whose pair check it leaves empty.
fn move_pair(shared: &Shared, at: &mut Option<usize>) {
    let to = at.map_or(0, |at| 1 - at);
    let worker = shared.worker(PAIR[to], PAIR_MODEL);
    let round = shared.round.load(Ordering::SeqCst);
    for end in PAIR {
        shared.touched[end].store(round, Ordering::SeqCst);
    }
    let registry = &shared.registry;
    if let Some(from) = *at {
        let address = shared.urls[PAIR[from]].as_str();
        let left = shared.changing(Some(PAIR_MODEL), || {
            removed(shared, shared.timed(|| registry.remove_by_url(address)))
        });
        if left.is_none() {
            shared.broke(1, format!("the worker of the pair did not leave {address}"));
        }
        shared.writes.fetch_add(1, Ordering::Relaxed);
    }
    let entered = shared.changing(Some(PAIR_MODEL), || {
        shared
            .timed(|| registry.register(worker))
            .map(|_| PAIR_MODEL)
    });
    if entered.is_none() {
        shared.broke(
            1,
            format!(
                "the worker of the pair did not enter {}",
                shared.urls[PAIR[to]]
            ),
        );
    }
    shared.writes.fetch_add(1, Ordering::Relaxed);
    *at = Some(to);
}

/// Lays a worker of `EMPTIED` at its URL and removes it, so that the model
/// holds no worker when the writers park. Either write failing breaks
/// promise 4.
fn empty_model(shared: &Shared) {
    let worker = shared.worker(EMPTIED_URL, EMPTIED);
    shared.touched[EMPTIED_URL].store(shared.round.load(Ordering::SeqCst), Ordering::SeqCst);
    let registry = &shared.registry;
    let address = shared.urls[EMPTIED_URL].as_str();
    let laid = shared.changing(Some(EMPTIED), || {
        shared.timed(|| registry.register(worker)).map(|_| EMPTIED)
    });
    let gone = shared.changing(Some(EMPTIED), || {
        removed(shared, shared.timed(|| registry.remove_by_url(address)))
    });
    if laid.is_some() && gone.is_some() {
        shared.emptied.fetch_add(1, Ordering::SeqCst);
    } else {
        shared.broke(
            4,
            format!("{address} did not take and give back a worker of model-{EMPTIED:02}"),
        );
    }
    shared.writes.fetch_add(2, Ordering::Relaxed);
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
/// global generation), against `view`, loaded before the read.
fn check_members(shared: &Shared, view: &View, members: &[Arc<dyn Worker>], model: Option<usize>) {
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
    // Read after the generation: a URL that no write touched since the
    // view's check kept its worker through the read.
    let stood = match model {
        Some(model) => view.by_model.get(model).map_or(&[][..], Vec::as_slice),
        None => view.all.as_slice(),
    };
    for &(life, url) in stood {
        if shared.touched[url].load(Ordering::SeqCst) < view.round && !lives.contains(&life) {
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
        let in_flight = shared.read_starts(model);
        let generation = shared.timed(|| registry.generation(name));
        let by_model = shared.timed(|| registry.get_by_model(name));
        shared.read_ends(model, &in_flight);
        check_members(shared, &view, generation.members(), Some(model));
        check_members(shared, &view, &by_model, Some(model));
        if let Some(member) = by_model.first() {
            shared.timed(|| member.is_available());
        }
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
        shared.reads.fetch_add(1, Ordering::Relaxed);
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
            if let Some(model) = model_of(&worker) {
                state.models_entered.insert(model);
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
            if let Some(model) = model_of(&new) {
                state.models_entered.insert(model);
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
                let mut state = shared.events.lock();
                state.seen += 1;
                take_event(shared, &mut state, event);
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
    /// Live workers a model.
    by_model: Vec<usize>,
    /// Whether a model that held a worker in the round, at the last check
    /// or by an event of the round, holds none now.
    left_empty: bool,
    /// The view of the round the check opens.
    view: View,
}

/// The checks of a round, with every writer parked and every event read;
/// `by_model_before` is the live workers a model at the last check.
fn check_round(shared: &Shared, by_model_before: &[usize], next_round: usize) -> Checked {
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
    let left_empty = by_model.iter().enumerate().any(|(model, &workers)| {
        workers == 0
            && (by_model_before.get(model).is_some_and(|&before| before > 0)
                || state.models_entered.contains(&model))
    });
    state.live = lives;
    state.installed.clear();
    state.models_entered.clear();
    state.lagged_round = false;
    drop(state);
    for log in &shared.upserted {
        log.lock().clear();
    }
    Checked {
        complete,
        by_model,
        left_empty,
        view: view_of(shared, &live, next_round),
    }
}

/// The counters a round's claims are read from.
#[derive(Clone, Copy)]
struct Counts {
    meetings: u64,
    overlapped: u64,
    removals: u64,
    writes: u64,
    upserts: u64,
    reads: u64,
    seen: u64,
}

impl Counts {
    fn of(shared: &Shared) -> Self {
        Self {
            meetings: shared.meetings.load(Ordering::SeqCst),
            overlapped: shared.overlapped_reads.load(Ordering::SeqCst),
            removals: shared.removals.load(Ordering::SeqCst),
            writes: shared.writes.load(Ordering::SeqCst),
            upserts: shared.upserts.load(Ordering::SeqCst),
            reads: shared.reads.load(Ordering::SeqCst),
            seen: shared.events.lock().seen,
        }
    }

    /// Whether what each check claims occurred between `self` and `now`.
    fn claims(self, now: Self, complete: bool) -> [bool; 7] {
        [
            complete && now.upserts > self.upserts,
            now.overlapped > self.overlapped,
            now.meetings > self.meetings,
            now.removals > self.removals,
            now.writes > self.writes,
            complete && now.seen > self.seen,
            now.writes + now.reads > self.writes + self.reads,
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
    /// claim occurred in no round, or for P4 no model was left without
    /// workers.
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
    let shared = Arc::new(Shared::new());

    let events = shared.registry.subscribe_events();
    for url in 0..WORKERS {
        let worker = shared.worker(url, url % MODELS);
        assert!(
            shared.registry.register(worker).is_some(),
            "worker {url} registers"
        );
    }
    let start = shared.registry.get_all_with_ids();
    let mut by_model_before = vec![0_usize; shared.models.len()];
    for (_, worker) in &start {
        if let Some(count) = model_of(worker).and_then(|model| by_model_before.get_mut(model)) {
            *count += 1;
        }
    }
    *shared.view.write() = Arc::new(view_of(&shared, &start, 1));
    drop(start);

    let mut handles = Vec::new();
    {
        let shared = Arc::clone(&shared);
        handles.push(thread::spawn(move || subscriber(&shared, events)));
    }
    // The registrations' events fill the subscriber's buffer: the writers
    // start once it read them all, so that the first round does not start
    // behind.
    shared.wait_for("the subscriber did not read the registrations", || {
        shared.events.lock().seen >= WORKERS as u64
    });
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
    let mut emptied_rounds = 0;
    let mut emptied_before = 0;
    let mut counts = Counts::of(&shared);
    let deadline = Instant::now() + run_for;
    while Instant::now() < deadline {
        let failed_before: Vec<u64> = shared
            .failed
            .iter()
            .map(|failed| failed.load(Ordering::SeqCst))
            .collect();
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
        let mut complete = false;
        if settled {
            let checked = check_round(&shared, &by_model_before, rounds + 1);
            complete = checked.complete;
            let emptied = shared.emptied.load(Ordering::SeqCst);
            if checked.left_empty || emptied > emptied_before {
                emptied_rounds += 1;
            }
            emptied_before = emptied;
            by_model_before = checked.by_model;
            *shared.view.write() = Arc::new(checked.view);
        }
        if complete {
            complete_rounds += 1;
        }
        let now = Counts::of(&shared);
        let claims = counts.claims(now, complete);
        counts = now;
        for (check, failed) in shared.failed.iter().enumerate() {
            if claims[check] {
                counted[check] += 1;
            }
            if failed.load(Ordering::SeqCst) != failed_before[check] {
                first_broken[check].get_or_insert(rounds);
            } else if claims[check] {
                held[check] += 1;
            }
        }
        if !settled {
            break;
        }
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
    let live_at_last_check: usize = by_model_before.iter().sum();
    let state = shared.events.lock();
    eprintln!(
        "rounds {rounds}; writes {}, of them {} upserts and {} removals; reads {}; \
         writes that met another on their URL {}; reads that overlapped a write that changed \
         their model {}; events read {}, missed {} (rounds with every event read: \
         {complete_rounds}); rounds that left a model without workers {emptied_rounds}; \
         slowest call {} us; live workers at the last check {live_at_last_check}",
        shared.writes.load(Ordering::SeqCst),
        shared.upserts.load(Ordering::SeqCst),
        shared.removals.load(Ordering::SeqCst),
        shared.reads.load(Ordering::SeqCst),
        shared.meetings.load(Ordering::SeqCst),
        shared.overlapped_reads.load(Ordering::SeqCst),
        state.seen,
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
        } else if check == 4 && emptied_rounds == 0 {
            "; not covered: no model was left without workers".to_owned()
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
        interleaved: shared.meetings.load(Ordering::SeqCst) > 0
            && shared.overlapped_reads.load(Ordering::SeqCst) > 0,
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

/// A step of the overlap tables: write `n`, or the read, starts or ends.
#[derive(Clone, Copy, Debug)]
enum Step {
    WriteStarts(usize),
    WriteEnds(usize),
    ReadStarts,
    ReadEnds,
}

/// The overlaps the read of model 3 counts over `steps`.
fn overlaps_counted(steps: &[Step], meant: Option<usize>, changed: Option<usize>) -> u64 {
    let shared = Shared::new();
    let mut writes = [None; 2];
    let mut in_flight = Vec::new();
    for &step in steps {
        match step {
            Step::WriteStarts(n) => writes[n] = shared.write_starts(meant),
            Step::WriteEnds(n) => shared.write_ends(writes[n].take(), changed),
            Step::ReadStarts => in_flight = shared.read_starts(3),
            Step::ReadEnds => shared.read_ends(3, &in_flight),
        }
    }
    shared.overlapped_reads.load(Ordering::SeqCst)
}

/// A read overlaps a write in flight at both its ends that changed its model.
#[test]
fn a_read_overlaps_only_a_write_across_it_that_changed_its_model() {
    use Step::{ReadEnds, ReadStarts, WriteEnds, WriteStarts};
    const ACROSS: &[Step] = &[WriteStarts(0), ReadStarts, ReadEnds, WriteEnds(0)];
    // One write ends during the read and the next starts during it.
    const HANDED_ON: &[Step] = &[
        WriteStarts(0),
        ReadStarts,
        WriteEnds(0),
        WriteStarts(1),
        ReadEnds,
        WriteEnds(1),
    ];
    // (the model the write is meant to change, the model it changed, overlaps)
    let by_model = [
        (Some(3), Some(3), 1),
        (Some(3), None, 0),
        (Some(3), Some(4), 0),
        (Some(4), Some(4), 0),
        (None, Some(3), 0),
    ];
    for (meant, changed, overlaps) in by_model {
        assert_eq!(
            overlaps_counted(ACROSS, meant, changed),
            overlaps,
            "a write meant for model {meant:?} that changed model {changed:?}"
        );
    }
    // Every order of the steps of one read and one write, and `HANDED_ON`.
    let by_order: [(&[Step], u64); 7] = [
        (ACROSS, 1),
        (&[ReadStarts, WriteStarts(0), WriteEnds(0), ReadEnds], 0),
        (&[WriteStarts(0), ReadStarts, WriteEnds(0), ReadEnds], 0),
        (&[ReadStarts, WriteStarts(0), ReadEnds, WriteEnds(0)], 0),
        (&[ReadStarts, ReadEnds, WriteStarts(0), WriteEnds(0)], 0),
        (&[WriteStarts(0), WriteEnds(0), ReadStarts, ReadEnds], 0),
        (HANDED_ON, 0),
    ];
    for (steps, overlaps) in by_order {
        assert_eq!(
            overlaps_counted(steps, Some(3), Some(3)),
            overlaps,
            "{steps:?}"
        );
    }
}
