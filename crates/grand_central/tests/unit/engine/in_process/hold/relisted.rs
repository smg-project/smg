//! A host that hands its worker lists: the engine's upkeep joins them, and no waiting request
//! has to bring one.

use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        mpsc,
    },
    task::{Context, Poll, Waker},
    thread,
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::{
    load::state::one_rank_load_reqs_only,
    model_card::ModelCard,
    registry::{Generation, WorkerRegistry},
};

use super::*;
use crate::{
    engine::{
        framework::EncodeItems,
        in_process::{membership::tests::handed, task::tests::publish_reports},
        view::Identity,
        EncodeLists, EncoderFacts, LentList, ModelLists, Phase,
    },
    store::EncodeHandoff,
    tracking::Placement,
};

const OTHER: &str = "model-b";

/// A generation's workers by role: singles, prefills, decodes and encoders.
#[derive(Debug)]
struct Fleet {
    all: Arc<[Arc<dyn Worker>]>,
    roles: [PublishedList; 4],
}

impl Generation for Fleet {
    fn of(all: Arc<[Arc<dyn Worker>]>) -> Self {
        use WorkerType::{Decode, Encode, Prefill, Regular};
        let roles = [Regular, Prefill, Decode, Encode].map(|role| {
            let of_role = all.iter().filter(|worker| *worker.worker_type() == role);
            PublishedList::new(of_role.cloned().collect())
        });
        Self { all, roles }
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.all
    }
}

/// What a gateway does: its registry publishes each model's lists, and it hands them. Unlike a
/// gateway it hands the empty ones too, which the engine leaves alone.
#[derive(Debug)]
struct Host {
    registry: Arc<WorkerRegistry<Fleet>>,
    asked: AtomicUsize,
    panics_for: Mutex<Option<&'static str>>,
    hands: AtomicBool,
    behind: Behind,
}

/// What happens once, right behind the hand-over of a model's lists.
#[derive(Default)]
struct Behind(Mutex<Option<Box<dyn FnOnce() + Send>>>);

impl std::fmt::Debug for Behind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Behind")
    }
}

impl ModelLists for Host {
    fn lists_of(&self, _: &str, _: &mut dyn FnMut(LentList<'_>)) {}

    fn hands_pools(&self) -> bool {
        self.hands.load(Relaxed)
    }

    fn pools_of(&self, model: &str, hand: &mut dyn FnMut(Phase, &[LentList<'_>])) {
        self.asked.fetch_add(1, Relaxed);
        assert_ne!(*self.panics_for.lock(), Some(model), "the host's own panic");
        let fleet = self.registry.generation(model);
        if self.hands.load(Relaxed) {
            let [single, prefill, decode, encode] = &fleet.roles;
            let stands = |list: &PublishedList| !list.workers().is_empty();
            hand(Phase::Single, &[single.lent()]);
            let pools = [prefill.lent(), decode.lent(), encode.lent()];
            hand(Phase::Prefill, &pools[..2 + usize::from(stands(encode))]);
        }
        drop(fleet);
        if let Some(change) = self.behind.0.lock().take() {
            change();
        }
    }
}

fn worker(at: usize, role: WorkerType, models: &[&str]) -> Arc<dyn Worker> {
    let spec = WorkerSpec {
        worker_type: role,
        ..WorkerSpec::new(url(at))
    };
    let cards: Vec<_> = models.iter().map(|model| ModelCard::new(*model)).collect();
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .models(cards)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// An engine whose host hands its lists, with the reports of its workers.
struct Bed {
    engine: &'static InProcess,
    host: Arc<Host>,
    queued: HashMap<usize, i32>,
}

impl Bed {
    fn of(document: &PolicySpec) -> Self {
        let engine = hosted(document);
        let host = Arc::new(Host {
            registry: Arc::new(WorkerRegistry::new()),
            asked: AtomicUsize::new(0),
            panics_for: Mutex::new(None),
            hands: AtomicBool::new(true),
            behind: Behind::default(),
        });
        engine.set_lists(Arc::clone(&host) as Arc<dyn ModelLists>);
        Self {
            engine,
            host,
            queued: HashMap::new(),
        }
    }

    fn joins(&self, at: usize, role: WorkerType, models: &[&str]) {
        let registered = self.host.registry.register(worker(at, role, models));
        registered.expect("a free address");
    }

    fn single(&self, at: usize) {
        self.joins(at, WorkerType::Regular, &[MODEL]);
    }

    fn leaves(&self, at: usize) {
        let removed = self.host.registry.remove_by_url(&url(at));
        removed.expect("it was registered");
    }

    fn reports(&mut self, queued: &[(usize, i32)]) {
        self.queued.extend(queued.iter().copied());
        let report =
            |(&at, &queued): (&usize, &i32)| (url(at), one_rank_load_reqs_only(queued, 0.0, 0.0));
        publish_reports(self.engine, &self.queued.iter().map(report).collect());
    }

    fn place(&self, ticket: Option<Ticket>) -> Answer {
        self.place_on(MODEL, ticket)
    }

    fn place_on(&self, model: &'static str, ticket: Option<Ticket>) -> Answer {
        let fleet = self.host.registry.generation(model);
        // As a gateway does, which keeps no list of a model that nobody serves.
        let none = PublishedList::new(Arc::from([]));
        let list = if fleet.all.is_empty() {
            &none
        } else {
            &fleet.roles[0]
        };
        let asked = PlaceRequest {
            model,
            ..request(-100, 0, ticket, WorkerLists::Single(list.lent()))
        };
        self.engine.place(&asked).map(|placed| placed.kept())
    }

    fn upkeep(&self) {
        self.engine.sweep(Instant::now());
    }

    fn waits(&self, count: usize) -> Waits {
        Waits::of(self.engine, count, &|| self.place(None))
    }

    /// How many workers each load limit counts, by the model.
    fn workers(&self, model: &str) -> Vec<u32> {
        let mut workers = Vec::new();
        self.engine.admission_load_limits(|row| {
            if row.model == model {
                workers.push(row.workers);
            }
        });
        workers
    }
}

type Answer = Result<Placement<'static>, Unplaced>;
type Waiting = Pin<Box<dyn Future<Output = Turn>>>;

/// Requests that wait, each by its place in the queue.
struct Waits(Vec<(usize, Ticket, Waiting)>);

impl Waits {
    fn of(engine: &'static InProcess, count: usize, place: &dyn Fn() -> Answer) -> Self {
        let turns = (0..count).map(|at| {
            let Err(Unplaced::Held(ticket)) = place() else {
                panic!("no worker has room");
            };
            (at, ticket, Box::pin(engine.turn(ticket)) as Waiting)
        });
        Self(turns.collect())
    }

    fn turned(&mut self) -> Vec<(usize, Ticket)> {
        let mut cx = Context::from_waker(Waker::noop());
        let mut turned = Vec::new();
        self.0
            .retain_mut(|(at, ticket, turn)| match turn.as_mut().poll(&mut cx) {
                Poll::Pending => true,
                Poll::Ready(turn) => {
                    assert_eq!(turn, Turn::Now);
                    turned.push((*at, *ticket));
                    false
                }
            });
        turned
    }

    #[track_caller]
    fn first_turned(&mut self) -> Ticket {
        let turned = self.turned();
        assert_eq!(turned.len(), 1, "one turn of those that wait: {turned:?}");
        assert_eq!(turned[0].0, 0, "by arrival");
        turned[0].1
    }
}

fn queue(document: PolicySpec, generation: u64, load_limits: Value) -> PolicySpec {
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
    queued(holding(document, generation, load_limits, 8), queues)
}

fn one_each(role: &str) -> Value {
    json!({ role: [{
        "limit": 1,
        "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
    }] })
}

fn singles(generation: u64) -> PolicySpec {
    queue(stock("round_robin"), generation, one_each("single"))
}

#[tokio::test]
async fn a_leave_turns_no_waiting_request_until_a_worker_has_room() {
    let mut bed = Bed::of(&singles(1));
    (0..4).for_each(|at| bed.single(at));
    bed.reports(&[(0, 1), (1, 1), (2, 1), (3, 1)]);
    let mut waits = bed.waits(3);
    for left in [3, 2, 1] {
        bed.leaves(left);
        bed.upkeep();
        assert_eq!(waits.turned(), [], "every worker that stays is full");
        assert_eq!(bed.workers(MODEL), [left as u32]);
    }
    bed.reports(&[(0, 0)]);
    let ticket = waits.first_turned();
    drop(bed.place(Some(ticket)).expect("the turn booked its room"));
}

#[tokio::test]
async fn a_worker_that_joins_with_room_turns_the_first_request_at_its_event() {
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.engine.set_registry(handed(&bed.host.registry));
    bed.reports(&[(0, 1), (1, 0)]);
    let mut follow = None;
    bed.engine.follow_registry(&mut follow);
    let mut waits = bed.waits(2);
    bed.single(1);
    bed.engine.follow_so_far(&mut follow);
    let ticket = waits.first_turned();
    drop(bed.place(Some(ticket)).expect("the turn booked its room"));
}

/// The registry publishes the next list between the join and its pass, or a spec lands there.
#[tokio::test]
async fn a_change_between_the_join_and_its_pass_turns_no_waiting_request() {
    for pushed in [false, true] {
        let mut bed = Bed::of(&singles(1));
        (0..3).for_each(|at| bed.single(at));
        bed.reports(&[(0, 1), (1, 1), (2, 1)]);
        let mut waits = bed.waits(2);
        bed.leaves(2);
        let (engine, registry) = (bed.engine, Arc::clone(&bed.host.registry));
        *bed.host.behind.0.lock() = Some(Box::new(move || {
            if pushed {
                let applied = engine.apply(validated(&singles(2)));
                applied.expect("a later spec");
                registry.publish_again();
            } else {
                registry.remove_by_url(&url(1)).expect("it stands");
            }
        }));
        bed.upkeep();
        assert_eq!(waits.turned(), [], "pushed: {pushed}");
        bed.upkeep();
        assert_eq!(waits.turned(), [], "pushed: {pushed}");
        assert_eq!(bed.workers(MODEL), [1 + u32::from(pushed)]);
    }
}

/// The list has joined, and no pass has judged its idle worker yet.
#[test]
fn a_request_between_the_join_and_its_pass_finds_the_new_workers_room() {
    static PLACED: AtomicUsize = AtomicUsize::new(0);
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.reports(&[(0, 0), (1, 0)]);
    let full = bed.place(None).expect("room");
    bed.single(1);
    let (engine, registry) = (bed.engine, Arc::clone(&bed.host.registry));
    *bed.host.behind.0.lock() = Some(Box::new(move || {
        let fleet = registry.generation(MODEL);
        let lists = WorkerLists::Single(fleet.roles[0].lent());
        let placed = engine.place(&request(-100, 0, None, lists));
        PLACED.store(1 + usize::from(placed.is_ok()), Relaxed);
    }));
    bed.upkeep();
    assert_eq!(PLACED.load(Relaxed), 2, "asked, and placed");
    assert_eq!(bed.workers(MODEL), [2]);
    drop(full);
}

#[tokio::test]
async fn a_hundred_joins_that_stand_together_are_joined_once() {
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.engine.set_registry(handed(&bed.host.registry));
    let reports: Vec<_> = (0..=100).map(|at| (at, 1)).collect();
    bed.reports(&reports);
    let mut follow = None;
    bed.engine.follow_registry(&mut follow);
    let mut waits = bed.waits(1);
    let asked = bed.host.asked.load(Relaxed);
    (1..=100).for_each(|at| bed.single(at));
    bed.engine.follow_so_far(&mut follow);
    assert_eq!(bed.host.asked.load(Relaxed) - asked, 1);
    assert_eq!(bed.workers(MODEL), [101]);
    assert_eq!(waits.turned(), [], "every worker is full");
}

/// A worker that turns ready or unready is no new list: the early check reads it.
#[tokio::test]
async fn a_change_of_a_workers_state_asks_the_host_for_no_list() {
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.engine.set_registry(handed(&bed.host.registry));
    bed.reports(&[(0, 1), (1, 1)]);
    let mut follow = None;
    bed.engine.follow_registry(&mut follow);
    let _waits = bed.waits(1);
    let id = bed.host.registry.get_id_by_url(&url(0)).expect("it stands");
    let asked = || bed.host.asked.load(Relaxed);
    let before = asked();
    for status in [WorkerStatus::NotReady, WorkerStatus::Ready].repeat(5) {
        let changed = bed.host.registry.transition_status(&id, status);
        assert!(changed.is_some(), "an event");
        bed.engine.follow_so_far(&mut follow);
    }
    assert_eq!(asked(), before);
    // The last event of a burst is a worker's state, behind a join.
    bed.single(1);
    let _changed = bed
        .host
        .registry
        .transition_status(&id, WorkerStatus::NotReady);
    bed.engine.follow_so_far(&mut follow);
    assert_eq!(asked(), before + 1);
}

/// The first of each two workers of a pair, beside the regular worker 0.
const BESIDE: [(usize, WorkerType); 3] = [
    (0, WorkerType::Regular),
    (1, WorkerType::Prefill),
    (2, WorkerType::Decode),
];

#[tokio::test]
async fn a_pair_that_the_document_does_not_place_gives_no_room_to_a_single_request() {
    let mut bed = Bed::of(&singles(1));
    for (at, role) in BESIDE {
        bed.joins(at, role, &[MODEL]);
    }
    bed.reports(&[(0, 1), (1, 0), (2, 0)]);
    let mut waits = bed.waits(3);
    for _ in 0..3 {
        bed.upkeep();
        assert_eq!(waits.turned(), [], "the one regular worker is full");
        assert_eq!(bed.workers(MODEL), [1]);
    }
    assert!(matches!(bed.place(None), Err(Unplaced::Held(_))));
}

#[tokio::test]
async fn where_the_last_single_worker_left_a_full_pair_holds_no_single_request() {
    let mut bed = Bed::of(&singles(1));
    for (at, role) in BESIDE {
        bed.joins(at, role, &[MODEL]);
    }
    bed.reports(&[(0, 1), (1, 1), (2, 1)]);
    let mut waits = bed.waits(3);
    bed.leaves(0);
    bed.upkeep();
    let answer = bed.place(Some(waits.first_turned()));
    assert!(matches!(answer, Err(Unplaced::Shed { .. })), "{answer:?}");
    assert_eq!(waits.turned().len(), 2, "its empty list tells the others");
}

#[tokio::test]
async fn a_single_worker_gives_no_room_to_a_pair_of_a_document_that_places_no_single() {
    let mut of = Sided::full(false);
    of.bed.joins(6, WorkerType::Regular, &[MODEL]);
    of.bed.reports(&[(6, 0)]);
    let mut waits = Waits::of(of.bed.engine, 2, &|| of.place(None));
    of.bed.leaves(1);
    of.bed.upkeep();
    assert_eq!(waits.turned(), [], "every prefill and decode is full");
    assert_eq!(of.bed.workers(MODEL), [1, 2]);
}

/// The quiet half of a pair is no list that a request lends, so it is no news either.
#[test]
fn a_quiet_pair_whose_last_decode_left_says_nothing_and_shows_no_row() {
    let mut of = Sided::full(false);
    of.bed.reports(&[(0, 0), (1, 0), (2, 0), (3, 0)]);
    drop(of.place(None).expect("room"));
    let said = logged(|| {
        for left in [3, 2] {
            of.bed.leaves(left);
            of.bed.upkeep();
        }
        of.bed.upkeep();
    });
    assert!(!said.contains("counts no worker"), "{said}");
    assert!(of.bed.workers(MODEL).is_empty());
}

#[tokio::test]
async fn a_pushed_spec_has_the_lists_at_the_next_upkeep_with_no_request() {
    for ready in [true, false] {
        let mut bed = Bed::of(&singles(1));
        bed.single(0);
        bed.reports(&[(0, 1)]);
        let mut waits = bed.waits(1);
        let applied = bed.engine.apply(validated(&singles(2)));
        applied.expect("a later spec");
        bed.host.registry.publish_again();
        let fleet = bed.host.registry.generation(MODEL);
        if !ready {
            fleet.all[0].set_status(WorkerStatus::NotReady);
        }
        bed.upkeep();
        assert_eq!(waits.turned(), [], "ready: {ready}");
        assert_eq!(bed.workers(MODEL), [u32::from(ready)]);
        fleet.all[0].set_status(WorkerStatus::Ready);
        bed.reports(&[(0, 0)]);
        bed.upkeep();
        let ticket = waits.first_turned();
        drop(bed.place(Some(ticket)).expect("the turn booked its room"));
    }
}

/// A pair's binding ahead of a single one, each with load limits and a queue of its own.
fn pairs_and_singles() -> PolicySpec {
    let admission = |roles: &[&str]| {
        let limits = roles
            .iter()
            .map(|role| (*role, one_each(role)[role].clone()));
        json!({
            "load_limits": limits.collect::<HashMap<_, _>>(),
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
            },
        })
    };
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "one": admission(&["single"]), "two": admission(&["prefill", "decode"]) },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
                "admission": "two",
            },
            { "match": { "model": "*" }, "profile": "p", "admission": "one" },
        ],
    });
    serde_json::from_value(written).expect("a policy document")
}

/// A scrape can fall between the hand-over of a model's lists and the pass behind it.
#[tokio::test]
async fn a_check_makes_no_load_limits_for_a_pair_that_nobody_serves() {
    let mut bed = Bed::of(&pairs_and_singles());
    bed.single(0);
    bed.reports(&[(0, 1)]);
    let mut waits = bed.waits(1);
    let scraped = Arc::new(Mutex::new(Vec::new()));
    for upkeep in [true, false, true, false] {
        let (engine, scraped) = (bed.engine, Arc::clone(&scraped));
        *bed.host.behind.0.lock() = Some(Box::new(move || {
            engine.admission_load_limits(|row| scraped.lock().push(row.role.to_owned()));
        }));
        if upkeep {
            bed.upkeep();
        } else {
            bed.engine.recheck();
        }
    }
    assert_eq!(*scraped.lock(), ["single"; 4], "one row at each check");
    assert_eq!(waits.turned(), []);
}

/// It joins behind the event of the leave and ahead of the next check once a second.
#[tokio::test]
async fn a_worker_that_replaces_the_last_one_keeps_every_waiting_request() {
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.engine.set_registry(handed(&bed.host.registry));
    bed.reports(&[(0, 1), (1, 0)]);
    let mut follow = None;
    bed.engine.follow_registry(&mut follow);
    let mut waits = bed.waits(3);
    bed.leaves(0);
    bed.engine.follow_so_far(&mut follow);
    bed.engine.recheck();
    assert_eq!(waits.turned(), [], "nobody is told yet");
    bed.single(1);
    bed.engine.follow_so_far(&mut follow);
    let ticket = waits.first_turned();
    let _sent = bed.place(Some(ticket)).expect("the turn booked its room");
    bed.upkeep();
    assert_eq!(waits.turned(), [], "the others wait for its room");
}

/// The host has no list with a worker, so the queue ends as where none is ever handed.
#[tokio::test]
async fn where_the_last_worker_left_one_waiting_request_is_told_and_by_its_ask_the_others() {
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.reports(&[(0, 1)]);
    let mut waits = bed.waits(3);
    bed.leaves(0);
    bed.upkeep();
    let mut told = vec![waits.first_turned()];
    for _ in 0..3 {
        let answer = bed.place(told.pop());
        assert!(matches!(answer, Err(Unplaced::Shed { .. })), "{answer:?}");
        told.extend(waits.turned().into_iter().map(|(_, ticket)| ticket));
    }
    assert!(told.is_empty(), "each was told once");
    bed.upkeep();
    assert!(bed.workers(MODEL).is_empty(), "its load limits retire");
}

#[tokio::test]
async fn a_request_with_a_list_that_the_upkeep_joined_runs_no_pass_of_its_own() {
    let mut bed = Bed::of(&singles(1));
    (0..2).for_each(|at| bed.single(at));
    bed.reports(&[(0, 0), (1, 0)]);
    drop(bed.place(None).expect("room"));
    bed.leaves(1);
    bed.upkeep();
    // A pass would read it, and count it no more.
    let fleet = bed.host.registry.generation(MODEL);
    fleet.all[0].set_status(WorkerStatus::NotReady);
    let _ = bed.place(None);
    assert_eq!(bed.workers(MODEL), [1]);
    bed.upkeep();
    assert_eq!(bed.workers(MODEL), [0]);
}

#[test]
fn each_model_of_a_worker_keeps_its_load_limits_over_a_change_with_no_line_of_the_log() {
    let mut bed = Bed::of(&singles(1));
    let joins = |bed: &Bed, at| bed.joins(at, WorkerType::Regular, &[MODEL, OTHER]);
    (0..2).for_each(|at| joins(&bed, at));
    bed.reports(&[(0, 0), (1, 0), (2, 0)]);
    for model in [MODEL, OTHER] {
        drop(bed.place_on(model, None).expect("room"));
    }
    for (change, stand) in [("a leave", 1), ("a join", 2)] {
        if stand == 1 {
            bed.leaves(1);
        } else {
            joins(&bed, 2);
        }
        let said = logged(|| (0..2).for_each(|_| bed.upkeep()));
        assert_eq!(said, "", "{change}: ready workers stand");
        for model in [MODEL, OTHER] {
            assert_eq!(bed.workers(model), [stand], "{change}, {model}");
        }
    }
}

#[test]
fn a_quiet_model_survives_another_models_join_and_keeps_its_gauges_at_the_sweep() {
    let mut bed = Bed::of(&singles(1));
    bed.joins(0, WorkerType::Regular, &[MODEL]);
    bed.joins(1, WorkerType::Regular, &[MODEL]);
    bed.joins(2, WorkerType::Regular, &[OTHER]);
    bed.joins(3, WorkerType::Regular, &["third"]);
    bed.reports(&[(0, 0), (1, 0), (2, 0), (3, 0)]);

    drop(bed.place_on(MODEL, None).expect("warm model A"));
    assert_eq!(bed.workers(MODEL), [2]);

    bed.leaves(1);
    let said = logged(|| {
        drop(bed.place_on(OTHER, None).expect("model B joins"));
        bed.upkeep();
    });
    assert_eq!(said, "", "no false warning across B's join and sweep");
    assert_eq!(
        bed.workers(MODEL),
        [1],
        "quiet model A is relisted by sweep"
    );
    assert_eq!(bed.workers(OTHER), [1]);

    let admitted = Arc::clone(
        bed.engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    bed.leaves(0);
    drop(bed.place_on("third", None).expect("third model joins"));
    assert_eq!(
        admitted.retained_rooms(),
        (3, 3, 3),
        "third's join leaves departed model A's room for the sweep"
    );
    bed.upkeep();
    assert!(
        bed.workers(MODEL).is_empty(),
        "departed model A retires at the sweep"
    );
    assert_eq!(
        admitted.retained_rooms(),
        (2, 2, 2),
        "OTHER and third remain"
    );
}

#[test]
fn an_unknown_model_flood_stays_bounded_with_lists_attached() {
    let bed = Bed::of(&singles(1));
    for at in 0..200_u64 {
        let model = format!("unknown-model-{at}");
        let empty = PublishedList::new(Arc::from([]));
        let request = PlaceRequest::of(&model, WorkerLists::Single(empty.lent()));
        let answer = bed.engine.place(&request);
        assert!(
            matches!(answer, Err(Unplaced::Shed { .. })),
            "{model}: {answer:?}"
        );
    }
    let admitted = Arc::clone(
        bed.engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    assert!(
        admitted.retained_rooms().0 <= 1,
        "unknown-model flood must bound retained rooms: {:?}",
        admitted.retained_rooms()
    );
    bed.upkeep();
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
}

#[test]
fn a_hosts_panic_for_one_model_costs_that_models_lists_alone() {
    let mut bed = Bed::of(&singles(1));
    (0..2).for_each(|at| bed.joins(at, WorkerType::Regular, &[MODEL, OTHER]));
    bed.reports(&[(0, 0), (1, 0)]);
    for model in [MODEL, OTHER] {
        drop(bed.place_on(model, None).expect("room"));
    }
    for (fails, other) in [(MODEL, OTHER), (OTHER, MODEL)] {
        *bed.host.panics_for.lock() = Some(fails);
        bed.host.registry.publish_again();
        let before = bed.engine.upkeep_faults();
        bed.upkeep();
        assert_eq!(bed.engine.upkeep_faults(), before + 1);
        assert_eq!(bed.workers(other), [2], "{fails} fails");
        *bed.host.panics_for.lock() = None;
        drop(bed.place_on(fails, None).expect("room"));
    }
}

#[tokio::test]
async fn a_waiting_request_of_a_host_that_hands_none_brings_the_next_list() {
    let mut bed = Bed::of(&singles(1));
    (0..2).for_each(|at| bed.single(at));
    bed.reports(&[(0, 1), (1, 1)]);
    let mut waits = bed.waits(2);
    bed.host.hands.store(false, Relaxed);
    bed.leaves(1);
    bed.upkeep();
    waits.first_turned();
}

/// A pair, or an encode request, over the workers 0 and 1 as prefills, 2 and 3 as decodes and 4
/// and 5 as encoders. Every prefill and decode is full.
struct Sided {
    bed: Bed,
    encodes: bool,
}

impl Sided {
    fn full(encodes: bool) -> Self {
        use WorkerType::{Decode, Encode, Prefill};
        let side = "round_robin";
        let mut limits = json!({
            "prefill": one_each("prefill")["prefill"],
            "decode": one_each("decode")["decode"],
        });
        let document = if encodes {
            limits["encode"] = json!([{ "limit": 4, "metrics": [{ "name": "load.queued" }] }]);
            PolicySpec::epd_presets(side, side, side)
        } else {
            PolicySpec::pair_presets(side, side)
        };
        let mut bed = Bed::of(&queue(document.expect("presets"), 1, limits));
        for (at, role) in (0..).zip([Prefill, Prefill, Decode, Decode, Encode, Encode]) {
            if encodes || role != Encode {
                bed.joins(at, role, &[MODEL]);
            }
        }
        bed.reports(&[(0, 1), (1, 1), (2, 1), (3, 1), (4, 0), (5, 0)]);
        Self { bed, encodes }
    }

    fn place(&self, ticket: Option<Ticket>) -> Answer {
        const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];
        const PLAIN: EncoderFacts = EncoderFacts {
            class: 1,
            handoff: EncodeHandoff::Rendezvous,
            references: false,
        };
        let fleet = self.bed.host.registry.generation(MODEL);
        let [_, prefills, decodes, encoders] = &fleet.roles;
        let all: Vec<u32> = (0..decodes.workers().len() as u32).collect();
        let partners = prefills.workers().iter().map(|_| &all[..]);
        let classes = PartnerClasses::number(all.len(), partners);
        let pair = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Open);
        let facts = vec![PLAIN; encoders.workers().len()];
        let prefill_classes = vec![1; prefills.workers().len()];
        let three = EncodeLists::of(pair, encoders.lent(), &facts, &prefill_classes);
        let item = EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        };
        let lists = if self.encodes {
            WorkerLists::Encode(three)
        } else {
            WorkerLists::Pair(pair)
        };
        let asked = PlaceRequest {
            encode: self.encodes.then_some(item),
            ..request(-100, 0, ticket, lists)
        };
        self.bed.engine.place(&asked).map(|placed| placed.kept())
    }
}

#[tokio::test]
async fn a_leave_of_any_pool_turns_no_waiting_pair_and_no_waiting_encode_request() {
    for (encodes, left) in [(false, 1), (false, 3), (true, 1), (true, 3), (true, 5)] {
        let case = format!("encodes: {encodes}, worker {left} leaves");
        let mut of = Sided::full(encodes);
        let mut waits = Waits::of(of.bed.engine, 2, &|| of.place(None));
        of.bed.leaves(left);
        of.bed.upkeep();
        assert_eq!(waits.turned(), [], "{case}");
        let mut stand = [2, 2, 2];
        stand[left / 2] = 1;
        let pools = 2 + usize::from(encodes);
        assert_eq!(of.bed.workers(MODEL), stand[..pools], "{case}");

        of.bed.reports(&[(0, 0), (1, 0), (2, 0), (3, 0)]);
        let turned = waits.turned();
        assert!(!turned.is_empty(), "{case}: room on both sides");
        of.place(Some(turned[0].1))
            .expect("the turn booked its room");
    }
}

#[tokio::test]
async fn a_decode_that_replaces_a_pairs_last_one_keeps_every_waiting_pair() {
    let mut of = Sided::full(false);
    let engine = of.bed.engine;
    engine.set_registry(handed(&of.bed.host.registry));
    let mut follow = None;
    engine.follow_registry(&mut follow);
    let mut waits = Waits::of(engine, 3, &|| of.place(None));
    for left in [3, 2] {
        of.bed.leaves(left);
        engine.follow_so_far(&mut follow);
    }
    engine.recheck();
    assert_eq!(waits.turned(), [], "nobody is told yet");
    of.bed.joins(6, WorkerType::Decode, &[MODEL]);
    engine.follow_so_far(&mut follow);
    of.bed.upkeep();
    assert_eq!(waits.turned(), [], "both prefills are full");
    of.bed.reports(&[(0, 0), (6, 0)]);
    let ticket = waits.first_turned();
    of.place(Some(ticket)).expect("the turn booked its room");
}

/// The gateway refuses it ahead of the engine, so its ask tells no other.
#[tokio::test]
async fn where_a_pairs_last_decode_left_one_waiting_pair_is_told_at_each_upkeep() {
    let of = Sided::full(false);
    let mut waits = Waits::of(of.bed.engine, 3, &|| of.place(None));
    of.bed.leaves(3);
    of.bed.upkeep();
    assert_eq!(waits.turned(), [], "one decode stands");
    of.bed.leaves(2);
    for _ in 0..3 {
        of.bed.engine.recheck();
        assert_eq!(waits.turned(), []);
        of.bed.upkeep();
        assert_eq!(waits.turned().len(), 1);
    }
}

fn staff_and_drop_gen(
    engine: &'static InProcess,
    registry: &WorkerRegistry<Fleet>,
    model: &'static str,
    drop_worker: usize,
) {
    let fleet = registry.generation(model);
    let list = &fleet.roles[0];
    let asked = PlaceRequest {
        model,
        ..request(-100, 0, None, WorkerLists::Single(list.lent()))
    };
    drop(engine.place(&asked).expect("newly staffed model places"));
    drop(fleet);
    registry
        .remove_by_url(&url(drop_worker))
        .expect("worker stood");
}

#[tokio::test]
async fn a_newly_staffed_model_between_snapshot_and_sweep_survives_upkeep_and_recheck() {
    for early in [false, true] {
        let mut bed = Bed::of(&singles(1));
        bed.single(0);
        bed.joins(1, WorkerType::Regular, &[OTHER]);
        bed.joins(2, WorkerType::Regular, &[OTHER]);
        bed.reports(&[(0, i32::from(early)), (1, 0), (2, 0)]);
        let _waits = if early {
            Some(bed.waits(1))
        } else {
            drop(bed.place(None).expect("warm MODEL"));
            None
        };
        let admitted = Arc::clone(
            bed.engine
                .in_force()
                .spec
                .engine()
                .admitted()
                .expect("admission active"),
        );
        let (enter_tx, enter_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let (engine, registry) = (bed.engine, Arc::clone(&bed.host.registry));
        *bed.host.behind.0.lock() = Some(Box::new(move || {
            enter_tx.send(()).expect("signal concurrent staffer");
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("concurrent staffer finished");
        }));
        thread::scope(|scope| {
            let staffer = scope.spawn(move || {
                enter_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("entered pools_of");
                staff_and_drop_gen(engine, &registry, OTHER, 2);
                done_tx.send(()).expect("ack concurrent staff");
            });
            if early {
                bed.engine.recheck();
            } else {
                bed.upkeep();
            }
            staffer.join().expect("staffer thread");
        });
        assert_eq!(bed.engine.upkeep_faults(), 0, "early: {early}");
        assert!(bed.host.behind.0.lock().is_none(), "early: {early}");
        assert_eq!(
            admitted.retained_rooms(),
            (2, 2, 2),
            "early: {early}: newly staffed model must survive sweep"
        );
        let said = logged(|| bed.upkeep());
        assert_eq!(bed.engine.upkeep_faults(), 0, "early: {early}");
        assert_eq!(said, "", "early: {early}: no false stale warning");
        assert_eq!(
            bed.workers(OTHER),
            [1],
            "early: {early}: surviving worker relisted on next upkeep"
        );
        assert_eq!(admitted.retained_rooms(), (2, 2, 2), "early: {early}");
    }
}

#[test]
fn an_unstaffed_room_or_second_admission_staffed_after_pools_of_survives_sweep() {
    let mut bed = Bed::of(&singles(1));
    bed.reports(&[(1, 0), (2, 0)]);
    assert!(matches!(
        bed.place_on(OTHER, None),
        Err(Unplaced::Shed { .. })
    ));
    let admitted = Arc::clone(
        bed.engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    assert_eq!(admitted.retained_rooms(), (1, 1, 1));
    let (engine, registry) = (bed.engine, Arc::clone(&bed.host.registry));
    *bed.host.behind.0.lock() = Some(Box::new(move || {
        registry
            .register(worker(1, WorkerType::Regular, &[OTHER]))
            .expect("w1");
        registry
            .register(worker(2, WorkerType::Regular, &[OTHER]))
            .expect("w2");
        staff_and_drop_gen(engine, &registry, OTHER, 2);
    }));
    bed.upkeep();
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert!(bed.host.behind.0.lock().is_none());
    assert_eq!(
        admitted.retained_rooms(),
        (1, 1, 1),
        "unstaffed room newly staffed after pools_of must survive sweep"
    );
    let said = logged(|| bed.upkeep());
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert_eq!(said, "");
    assert_eq!(bed.workers(OTHER), [1]);

    let mut pair_bed = Bed::of(&pairs_and_singles());
    pair_bed.single(0);
    pair_bed.reports(&[(0, 0), (1, 0), (2, 0), (3, 0)]);
    drop(pair_bed.place(None).expect("warm single room"));
    let pair_admitted = Arc::clone(
        pair_bed
            .engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    assert_eq!(pair_admitted.retained_rooms(), (1, 1, 1));
    let (engine, registry) = (pair_bed.engine, Arc::clone(&pair_bed.host.registry));
    *pair_bed.host.behind.0.lock() = Some(Box::new(move || {
        registry
            .register(worker(1, WorkerType::Prefill, &[MODEL]))
            .expect("p1");
        registry
            .register(worker(2, WorkerType::Decode, &[MODEL]))
            .expect("d2");
        registry
            .register(worker(3, WorkerType::Decode, &[MODEL]))
            .expect("d3");
        let fleet = registry.generation(MODEL);
        let [_, prefills, decodes, _] = &fleet.roles;
        let all: Vec<u32> = (0..decodes.workers().len() as u32).collect();
        let partners = prefills.workers().iter().map(|_| &all[..]);
        let classes = PartnerClasses::number(all.len(), partners);
        let pair = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Open);
        let asked = request(-100, 0, None, WorkerLists::Pair(pair));
        drop(engine.place(&asked).expect("pd room staffed"));
        drop(fleet);
        registry.remove_by_url(&url(3)).expect("d3 leaves");
    }));
    pair_bed.upkeep();
    assert_eq!(pair_bed.engine.upkeep_faults(), 0);
    assert!(pair_bed.host.behind.0.lock().is_none());
    assert_eq!(
        pair_admitted.retained_rooms(),
        (2, 2, 2),
        "second admission newly staffed for known model must survive sweep"
    );
    let said = logged(|| pair_bed.upkeep());
    assert_eq!(pair_bed.engine.upkeep_faults(), 0);
    assert_eq!(said, "");
    assert_eq!(pair_bed.workers(MODEL), [1, 1, 1]);
}

#[test]
fn a_newly_staffed_model_unstaffed_before_sweep_retires_cleanly() {
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.joins(1, WorkerType::Regular, &[OTHER]);
    bed.reports(&[(0, 0), (1, 0)]);
    drop(bed.place(None).expect("warm MODEL"));
    let admitted = Arc::clone(
        bed.engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    let observed = Arc::new(Mutex::new(None));
    let (engine, registry, adm_hook, obs_hook) = (
        bed.engine,
        Arc::clone(&bed.host.registry),
        Arc::clone(&admitted),
        Arc::clone(&observed),
    );
    *bed.host.behind.0.lock() = Some(Box::new(move || {
        staff_and_drop_gen(engine, &registry, OTHER, 1);
        let after_staff = adm_hook.retained_rooms();
        let empty = PublishedList::new(Arc::from([]));
        let asked = PlaceRequest {
            model: OTHER,
            ..request(-100, 0, None, WorkerLists::Single(empty.lent()))
        };
        let shed = matches!(engine.place(&asked), Err(Unplaced::Shed { .. }));
        drop(empty);
        let after_empty = adm_hook.retained_rooms();
        *obs_hook.lock() = Some((after_staff, shed, after_empty));
    }));
    bed.upkeep();
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert_eq!(
        observed.lock().take(),
        Some(((2, 2, 2), true, (2, 2, 2))),
        "hook must staff OTHER then unstaff it with an empty list before sweep"
    );
    assert_eq!(
        admitted.retained_rooms(),
        (1, 1, 1),
        "explicit empty-list unstaffing retires on the same sweep"
    );
    assert!(bed.workers(OTHER).is_empty());

    bed.joins(2, WorkerType::Regular, &[OTHER]);
    bed.reports(&[(2, 0)]);
    let (engine, registry) = (bed.engine, Arc::clone(&bed.host.registry));
    *bed.host.behind.0.lock() = Some(Box::new(move || {
        staff_and_drop_gen(engine, &registry, OTHER, 2);
    }));
    let said = logged(|| bed.upkeep());
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert!(bed.host.behind.0.lock().is_none());
    assert_eq!(said, "");
    assert_eq!(
        admitted.retained_rooms(),
        (2, 2, 2),
        "dropped sole worker survives one sweep until pools_of checks it"
    );
    let said = logged(|| bed.upkeep());
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert_eq!(said, "");
    assert_eq!(
        admitted.retained_rooms(),
        (1, 1, 1),
        "departed model retires cleanly on the next sweep"
    );
    assert!(bed.workers(OTHER).is_empty());

    bed.leaves(0);
    let unknown_obs = Arc::new(Mutex::new(None));
    let (engine, adm_hook, obs_hook) =
        (bed.engine, Arc::clone(&admitted), Arc::clone(&unknown_obs));
    *bed.host.behind.0.lock() = Some(Box::new(move || {
        let empty = PublishedList::new(Arc::from([]));
        let asked = PlaceRequest::of("unknown-mid-sweep", WorkerLists::Single(empty.lent()));
        let shed = matches!(engine.place(&asked), Err(Unplaced::Shed { .. }));
        drop(empty);
        let rooms = adm_hook.retained_rooms();
        let present = adm_hook.published_room(0, "unknown-mid-sweep").is_some();
        *obs_hook.lock() = Some((shed, rooms, present));
    }));
    bed.upkeep();
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert_eq!(
        unknown_obs.lock().take(),
        Some((true, (2, 2, 2), true)),
        "unknown-mid-sweep room must exist before sweep retires it"
    );
    assert_eq!(
        admitted.retained_rooms(),
        (0, 0, 0),
        "departed asked model and mid-sweep unstaffed model both retire immediately"
    );
}

#[tokio::test]
async fn a_newly_staffed_model_after_reload_survives_sweep() {
    let mut bed = Bed::of(&singles(1));
    bed.single(0);
    bed.joins(1, WorkerType::Regular, &[OTHER]);
    bed.joins(2, WorkerType::Regular, &[OTHER]);
    bed.reports(&[(0, 1), (1, 0), (2, 0)]);
    let mut waits = bed.waits(1);
    bed.engine.apply(validated(&singles(2))).expect("reload");
    bed.host.registry.publish_again();
    let admitted = Arc::clone(
        bed.engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    let (engine, registry) = (bed.engine, Arc::clone(&bed.host.registry));
    *bed.host.behind.0.lock() = Some(Box::new(move || {
        staff_and_drop_gen(engine, &registry, OTHER, 2);
    }));
    bed.upkeep();
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert!(bed.host.behind.0.lock().is_none());
    assert_eq!(waits.turned(), []);
    assert_eq!(
        admitted.retained_rooms(),
        (2, 2, 2),
        "newly staffed model after reload must survive sweep"
    );
    let said = logged(|| bed.upkeep());
    assert_eq!(bed.engine.upkeep_faults(), 0);
    assert_eq!(said, "");
    assert_eq!(bed.workers(OTHER), [1]);

    let mut bed2 = Bed::of(&singles(1));
    bed2.single(0);
    bed2.reports(&[(0, 1), (1, 0), (2, 0)]);
    let Err(Unplaced::Held(ticket)) = bed2.place(None) else {
        panic!("worker 0 is full");
    };
    bed2.leaves(0);
    bed2.engine.apply(validated(&singles(2))).expect("reload");
    let admitted2 = Arc::clone(
        bed2.engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    let (engine, registry) = (bed2.engine, Arc::clone(&bed2.host.registry));
    *bed2.host.behind.0.lock() = Some(Box::new(move || {
        engine.give_up(ticket, ReleaseReason::Abandoned);
        registry
            .register(worker(1, WorkerType::Regular, &[MODEL]))
            .expect("w1");
        registry
            .register(worker(2, WorkerType::Regular, &[MODEL]))
            .expect("w2");
        staff_and_drop_gen(engine, &registry, MODEL, 2);
    }));
    bed2.upkeep();
    assert_eq!(bed2.engine.upkeep_faults(), 0);
    assert!(bed2.host.behind.0.lock().is_none());
    assert_eq!(
        admitted2.retained_rooms(),
        (1, 1, 1),
        "reloaded unstaffed room newly staffed after pools_of must survive sweep"
    );
    let said = logged(|| bed2.upkeep());
    assert_eq!(bed2.engine.upkeep_faults(), 0);
    assert_eq!(said, "");
    assert_eq!(bed2.workers(MODEL), [1]);
}

#[test]
fn hands_pools_controls_sweep_deferral_for_newly_staffed_models() {
    for (before, after, survives) in [
        (false, false, false),
        (true, false, false),
        (false, true, true),
    ] {
        let mut bed = Bed::of(&singles(1));
        bed.single(0);
        bed.joins(1, WorkerType::Regular, &[OTHER]);
        bed.joins(2, WorkerType::Regular, &[OTHER]);
        bed.reports(&[(0, 0), (1, 0), (2, 0)]);
        drop(bed.place(None).expect("warm MODEL"));
        bed.host.hands.store(before, Relaxed);
        let admitted = Arc::clone(
            bed.engine
                .in_force()
                .spec
                .engine()
                .admitted()
                .expect("admission active"),
        );
        let before_sweep = Arc::new(Mutex::new(None));
        let (engine, host, adm_hook, obs_hook) = (
            bed.engine,
            Arc::clone(&bed.host),
            Arc::clone(&admitted),
            Arc::clone(&before_sweep),
        );
        *bed.host.behind.0.lock() = Some(Box::new(move || {
            host.hands.store(after, Relaxed);
            staff_and_drop_gen(engine, &host.registry, OTHER, 2);
            *obs_hook.lock() = Some(adm_hook.retained_rooms());
        }));
        bed.upkeep();
        assert_eq!(
            bed.engine.upkeep_faults(),
            0,
            "hands_pools {before} -> {after}"
        );
        assert_eq!(
            before_sweep.lock().take(),
            Some((2, 2, 2)),
            "hands_pools {before} -> {after}: hook must staff OTHER before sweep"
        );
        let expected = 1 + usize::from(survives);
        assert_eq!(
            admitted.retained_rooms(),
            (expected, expected, expected),
            "hands_pools {before} -> {after}"
        );
        if survives {
            bed.upkeep();
            assert_eq!(
                bed.engine.upkeep_faults(),
                0,
                "hands_pools {before} -> {after}"
            );
            assert_eq!(bed.workers(OTHER), [1], "hands_pools {before} -> {after}");
        }
    }

    let mut bed = Bed::of(&singles(1));
    bed.joins(0, WorkerType::Regular, &["keep"]);
    bed.single(1);
    bed.joins(2, WorkerType::Regular, &[OTHER]);
    bed.joins(3, WorkerType::Regular, &[OTHER]);
    bed.reports(&[(0, 0), (1, 0), (2, 0), (3, 0)]);
    drop(bed.place_on("keep", None).expect("warm keep"));
    drop(bed.place(None).expect("warm MODEL"));
    bed.leaves(1);
    *bed.host.panics_for.lock() = Some(MODEL);
    let admitted = Arc::clone(
        bed.engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    let (engine, registry) = (bed.engine, Arc::clone(&bed.host.registry));
    *bed.host.behind.0.lock() = Some(Box::new(move || {
        staff_and_drop_gen(engine, &registry, OTHER, 3);
    }));
    let faults_before = bed.engine.upkeep_faults();
    bed.upkeep();
    assert_eq!(bed.engine.upkeep_faults(), faults_before + 1);
    assert!(bed.host.behind.0.lock().is_none());
    assert_eq!(
        admitted.retained_rooms(),
        (2, 2, 2),
        "panicking model retires while concurrently staffed model survives"
    );
    *bed.host.panics_for.lock() = None;
    bed.upkeep();
    assert_eq!(bed.workers(OTHER), [1]);
    assert!(bed.workers(MODEL).is_empty());

    #[derive(Debug)]
    struct PanickingHands(Arc<AtomicBool>);

    impl ModelLists for PanickingHands {
        fn lists_of(&self, _: &str, _: &mut dyn FnMut(LentList<'_>)) {}

        fn hands_pools(&self) -> bool {
            assert!(!self.0.load(Relaxed), "host hands_pools fault");
            false
        }
    }

    let armed = Arc::new(AtomicBool::new(false));
    let panic_engine = hosted(&singles(1));
    panic_engine.set_lists(Arc::new(PanickingHands(Arc::clone(&armed))));
    let list = PublishedList::new(Arc::from([worker(0, WorkerType::Regular, &[MODEL])]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
    drop(panic_engine.place(&req).expect("places before hands panic"));
    drop(list);
    let panic_admitted = Arc::clone(
        panic_engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    armed.store(true, Relaxed);
    let before = panic_engine.upkeep_faults();
    panic_engine.sweep(Instant::now());
    assert_eq!(
        panic_engine.upkeep_faults(),
        before + 1,
        "panicking hands_pools is caught once per sweep"
    );
    assert_eq!(panic_admitted.retained_rooms(), (0, 0, 0));
}
