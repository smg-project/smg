use std::{
    collections::HashMap,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier, Weak,
    },
    thread,
    time::Instant,
};

use parking_lot::Mutex;
use smg_worker::{
    load::state::one_rank_load,
    registry::{event::WorkerEvent, Generation, WorkerId as ObjectId, WorkerRegistry},
    runtime::published_word,
    test_support::{
        count_worker_reads, ready_worker, without_runtime_state, worker_with_model_aliases,
    },
    worker::{WorkerLoadResponse, WorkerType},
};
use tokio::sync::broadcast;

use super::*;
#[cfg(all(debug_assertions, not(feature = "follower")))]
use crate::engine::view::WorkerId;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision_engine::Decided,
        framework::{admission::edges::tests::logged, DRAW_FROM},
        in_process::{
            membership::Members,
            task::tests::{asks, publish_reports, stock},
        },
        records::{decide, Live},
        view::{Constraints, Phase, RequestFacts},
    },
    stages::registry::StageRegistry,
};

impl PublishedList {
    pub(crate) fn filled(&self) -> bool {
        self.cell.0.get().is_some()
    }
}

/// A registry and its lists over one published list of `MODEL`.
#[derive(Debug)]
pub(in crate::engine::in_process) struct PublishedHost {
    list: Mutex<Weak<PublishedList>>,
    events: broadcast::Sender<WorkerEvent>,
}

impl PublishedHost {
    pub(in crate::engine::in_process) fn new(list: &Arc<PublishedList>) -> Arc<Self> {
        let (events, _) = broadcast::channel(4);
        Arc::new(Self {
            list: Mutex::new(Arc::downgrade(list)),
            events,
        })
    }

    pub(in crate::engine::in_process) fn publish(&self, list: &Arc<PublishedList>) {
        *self.list.lock() = Arc::downgrade(list);
    }
}

impl Members for PublishedHost {
    fn events(&self) -> broadcast::Receiver<WorkerEvent> {
        self.events.subscribe()
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        let Some(list) = self.list.lock().upgrade() else {
            return Vec::new();
        };
        let named = |(at, worker): (usize, &Arc<dyn Worker>)| {
            (ObjectId::from_string(format!("w-{at}")), Arc::clone(worker))
        };
        list.workers().iter().enumerate().map(named).collect()
    }
}

impl ModelLists for PublishedHost {
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
        let list = self.list.lock().upgrade();
        if let Some(list) = list.filter(|_| model == MODEL) {
            hand(list.lent());
        }
    }
}

const MODEL: &str = "model-a";

const TAKE_IMAGES: [&str; 2] = ["http://worker-1:8000", "http://worker-2:8000"];

fn stated(worker: &Arc<dyn Worker>) -> FixedFacts {
    FixedFacts {
        vision: TAKE_IMAGES.contains(&worker.url()),
        ..FixedFacts::default()
    }
}

type Stated = (Arc<[Arc<dyn Worker>]>, Box<[FixedFacts]>);

fn stated_list(workers: Arc<[Arc<dyn Worker>]>) -> Stated {
    let facts = workers.iter().map(stated).collect();
    (workers, facts)
}

#[derive(Debug)]
struct Lists {
    all: Arc<[Arc<dyn Worker>]>,
    all_facts: OnceLock<Box<[FixedFacts]>>,
    all_cell: ListCell,
    decode: OnceLock<Stated>,
    decode_cell: ListCell,
}

impl Generation for Lists {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self {
            all: members,
            all_facts: OnceLock::new(),
            all_cell: ListCell::default(),
            decode: OnceLock::new(),
            decode_cell: ListCell::default(),
        }
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.all
    }
}

impl Lists {
    fn all(&self) -> LentList<'_> {
        let facts = || self.all.iter().map(stated).collect();
        LentList {
            workers: &self.all,
            cell: &self.all_cell,
            facts: Some(self.all_facts.get_or_init(facts)),
        }
    }

    fn decode(&self) -> LentList<'_> {
        let (workers, facts) = self.decode.get_or_init(|| {
            let all = self.all.iter();
            let decode = all.filter(|worker| *worker.worker_type() == WorkerType::Decode);
            stated_list(decode.cloned().collect())
        });
        LentList {
            workers,
            cell: &self.decode_cell,
            facts: Some(facts),
        }
    }
}

#[derive(Debug)]
struct Program {
    registry: WorkerRegistry<Lists>,
}

impl Program {
    fn of(workers: &[Arc<dyn Worker>]) -> Self {
        let registry = WorkerRegistry::new();
        for worker in workers {
            let registered = registry.register(Arc::clone(worker));
            assert!(registered.is_some(), "a new worker registers");
        }
        Self { registry }
    }

    fn published(&self) -> Arc<Lists> {
        let published = self.registry.model_generation(MODEL);
        published.expect("the model has workers")
    }
}

impl ModelLists for Program {
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
        let Some(lists) = self.registry.model_generation(model) else {
            return;
        };
        hand(lists.all());
        if lists.decode.get().is_some() {
            hand(lists.decode());
        }
    }
}

fn engine() -> InProcess {
    let document = PolicySpec::preset("round_robin").expect("a built-in preset");
    InProcess::new(AppliedSpec::validate(&document).expect("the preset validates"))
}

fn regular(at: usize) -> Arc<dyn Worker> {
    ready_worker(&format!("http://worker-{at}:8000"), MODEL)
}

fn first_of(cell: &ListCell) -> Option<&PoolMembers> {
    cell.0.get().map(|made| &made.members)
}

/// Two words for engine values, two for the tagged summary or membership, and two for follower places.
const CELL_WORDS: usize = if cfg!(feature = "follower") { 6 } else { 4 };

fn take_images(engine: &InProcess, members: &PoolMembers) -> Vec<bool> {
    let records = members.records(engine.standing_spec(), engine.clock());
    records.fixed().iter().map(|row| row.vision).collect()
}

#[test]
fn a_cell_is_filled_once_beside_its_own_list() {
    let (engine, program) = (engine(), Program::of(&[regular(0), regular(1), regular(2)]));
    let lists = program.published();
    assert!(first_of(&lists.all_cell).is_none(), "empty at the publish");
    assert!(size_of::<ListCell>() <= CELL_WORDS * size_of::<usize>());

    let together = Barrier::new(4);
    let asked: Vec<&PoolMembers> = thread::scope(|scope| {
        let ask = || {
            together.wait();
            engine.members_of(lists.all())
        };
        let asks: Vec<_> = (0..4).map(|_| scope.spawn(ask)).collect();
        let joined = asks.into_iter().map(|ask| ask.join());
        joined.map(|ask| ask.expect("an ask ends")).collect()
    });
    let first = asked[0];
    assert_eq!(engine.values_made(), 1, "one ask fills, the others wait");
    assert!(Arc::ptr_eq(first.workers(), &lists.all), "over the list");
    assert!(asked.iter().all(|members| ptr::eq(*members, first)));
    assert!(ptr::eq(engine.members_of(lists.all()), first));
    let filled = first_of(&lists.all_cell).expect("a filled cell");
    assert!(ptr::eq(filled, first), "the cell's value");
}

#[test]
fn a_membership_change_publishes_a_list_with_an_empty_cell() {
    let (engine, program) = (engine(), Program::of(&[regular(0), regular(1)]));
    let old = program.published();
    let old_list = Arc::downgrade(&old.all);
    assert_eq!(engine.members_of(old.all()).workers().len(), 2);

    let registered = program.registry.register(regular(2));
    assert!(registered.is_some(), "a new worker registers");
    let new = program.published();
    assert_eq!(new.all.len(), 3);
    assert!(
        first_of(&new.all_cell).is_none(),
        "the new list's cell is empty"
    );
    assert!(first_of(&old.all_cell).is_some(), "the old value stands");
    let members = engine.members_of(new.all());
    assert!(Arc::ptr_eq(members.workers(), &new.all));

    drop(old);
    assert!(old_list.upgrade().is_none(), "the old list fell whole");
}

#[test]
fn each_list_of_a_model_is_handed_with_its_own_cell() {
    let decode = worker_with_model_aliases("http://decode-0:8000", MODEL, &[], WorkerType::Decode);
    let (engine, program) = (engine(), Program::of(&[regular(0), regular(1), decode]));
    let lists = program.published();
    let handed = |model: &str| {
        let mut seen = Vec::new();
        program.lists_of(model, &mut |lent| {
            let facts = lent.facts.expect("the program states facts").len();
            assert_eq!(facts, lent.workers.len(), "one fact a worker");
            seen.push((Arc::clone(lent.workers), ptr::from_ref(lent.cell)));
        });
        seen
    };
    assert!(handed("another-model").is_empty());
    assert_eq!(handed(MODEL).len(), 1, "the decode list is not built yet");

    assert_eq!(lists.decode().workers.len(), 1);
    let both = handed(MODEL);
    assert_eq!(both.len(), 2);
    assert!(Arc::ptr_eq(&both[0].0, &lists.all));
    assert!(ptr::eq(both[0].1, &lists.all_cell));
    assert!(Arc::ptr_eq(&both[1].0, lists.decode().workers));
    assert!(ptr::eq(both[1].1, &lists.decode_cell));

    program.lists_of(MODEL, &mut |lent| {
        let members = engine.members_of(lent);
        assert!(Arc::ptr_eq(members.workers(), lent.workers));
    });
    let filled = |cell| Arc::clone(first_of(cell).expect("a filled cell").workers());
    assert!(Arc::ptr_eq(&filled(&lists.all_cell), &lists.all));
    assert!(Arc::ptr_eq(
        &filled(&lists.decode_cell),
        lists.decode().workers
    ));
}

#[test]
fn the_facts_lent_with_a_list_are_in_its_records_by_place() {
    let (engine, (list, facts)) = (engine(), stated_list((0..5).map(regular).collect()));
    let named = [false, true, true, false, false];
    let stated: Vec<bool> = facts.iter().map(|fact| fact.vision).collect();
    assert_eq!(stated, named, "the program names two workers of five");

    let (told_cell, silent_cell) = (ListCell::default(), ListCell::default());
    let told = LentList {
        workers: &list,
        cell: &told_cell,
        facts: Some(&facts),
    };
    let silent = LentList {
        cell: &silent_cell,
        facts: None,
        ..told
    };
    assert_eq!(take_images(&engine, engine.members_of(told)), named);
    assert_eq!(take_images(&engine, engine.members_of(silent)), [false; 5]);
    let again = engine.members_of(told);
    assert_eq!(take_images(&engine, again), named, "each cell its own");
    let unsaid = LentList {
        facts: None,
        ..told
    };
    let filled = engine.members_of(unsaid);
    assert_eq!(
        take_images(&engine, filled),
        named,
        "read at the fill alone"
    );
}

#[test]
fn a_cell_holds_a_value_for_each_engine_that_asks_its_list() {
    let (one, two) = (engine(), engine());
    assert_ne!(one.applied(), two.applied(), "a number of its own");
    let (list, facts) = stated_list((0..5).map(regular).collect());
    let cell = ListCell::default();
    let lent = LentList {
        workers: &list,
        cell: &cell,
        facts: Some(&facts),
    };
    let (ones, twos) = (one.members_of(lent), two.members_of(lent));
    assert!(!ptr::eq(ones, twos), "a value for each engine");
    assert!(ptr::eq(first_of(&cell).expect("a filled cell"), ones));
    assert!(ptr::eq(one.members_of(lent), ones), "where it stood");
    assert!(ptr::eq(two.members_of(lent), twos));
    assert!(Arc::ptr_eq(ones.workers(), &list) && Arc::ptr_eq(twos.workers(), &list));
    assert_eq!(take_images(&one, ones), take_images(&two, twos));
    assert_eq!(take_images(&two, twos), [false, true, true, false, false]);
    assert!(size_of::<ListCell>() <= CELL_WORDS * size_of::<usize>());
}

#[test]
fn engines_that_ask_an_empty_cell_at_once_each_get_one_value() {
    let engines = [engine(), engine(), engine()];
    let (list, _) = stated_list((0..3).map(regular).collect());
    let cell = ListCell::default();
    let lent = LentList {
        workers: &list,
        cell: &cell,
        facts: None,
    };
    let together = Barrier::new(6);
    let asked: Vec<&PoolMembers> = thread::scope(|scope| {
        let ask = |engine: &'_ InProcess| {
            together.wait();
            engine.members_of(lent)
        };
        let twice = engines.iter().chain(&engines);
        let asks = twice.map(|engine| scope.spawn(move || ask(engine)));
        let asks: Vec<_> = asks.collect();
        let joined = asks.into_iter().map(|ask| ask.join());
        joined.map(|ask| ask.expect("an ask ends")).collect()
    });
    for (at, engine) in engines.iter().enumerate() {
        assert!(ptr::eq(asked[at], asked[at + 3]), "one value an engine");
        assert!(ptr::eq(engine.members_of(lent), asked[at]));
        assert_eq!(engine.values_made(), 1, "made once by its engine");
    }
    assert!(!ptr::eq(asked[0], asked[1]) && !ptr::eq(asked[1], asked[2]));
    assert!(!ptr::eq(asked[0], asked[2]), "no two engines share one");
}

#[test]
fn a_cell_of_many_values_falls_on_a_small_stack() {
    let (engine, list): (_, Arc<[Arc<dyn Worker>]>) = (engine(), Arc::new([]));
    let mut cell = ListCell::default();
    for under in 0..20_000 {
        let made = Box::new(Made {
            under,
            warned: false,
            members: engine.pool_members(&list),
            next: cell,
        });
        cell = ListCell(
            OnceLock::from(made),
            None,
            #[cfg(feature = "follower")]
            OnceLock::new(),
        );
    }
    let small = thread::Builder::new().stack_size(64 * 1024);
    let fall = small.spawn(move || drop(cell)).expect("a thread starts");
    fall.join().expect("the values fall");
}

fn refused(engine: &InProcess, lent: LentList<'_>) -> &'static str {
    let asked = catch_unwind(AssertUnwindSafe(|| {
        let _ = engine.members_of(lent);
    }));
    let said = asked.expect_err("the ask is refused");
    said.downcast_ref::<&str>().copied().unwrap_or_default()
}

#[test]
fn facts_of_another_count_than_the_list_are_refused() {
    let (engine, (list, facts)) = (engine(), stated_list((0..3).map(regular).collect()));
    let more: Vec<FixedFacts> = facts.iter().chain(&facts[..1]).copied().collect();
    let cell = ListCell::default();
    let lent = |facts| LentList {
        workers: &list,
        cell: &cell,
        facts: Some(facts),
    };
    for wrong in [&facts[..0], &facts[..2], &more[..]] {
        assert!(refused(&engine, lent(wrong)).contains("one fact a worker"));
        assert!(first_of(&cell).is_none(), "the cell stays empty");
    }
    let members = engine.members_of(lent(&facts[..]));
    assert_eq!(take_images(&engine, members), [false, true, true]);
}

#[cfg(debug_assertions)]
#[test]
fn a_cell_lent_with_another_list_is_refused() {
    let (engine, second) = (engine(), engine());
    let (list, _) = stated_list((0..2).map(regular).collect());
    let (other, _) = stated_list((2..4).map(regular).collect());
    let cell = ListCell::default();
    let lent = LentList {
        workers: &list,
        cell: &cell,
        facts: None,
    };
    assert!(Arc::ptr_eq(engine.members_of(lent).workers(), &list));
    let wrong = LentList {
        workers: &other,
        ..lent
    };
    for asker in [&engine, &second] {
        assert!(refused(asker, wrong).contains("the list it stands beside"));
    }
    assert_eq!(second.values_made(), 0, "no value of the other list");
    assert!(Arc::ptr_eq(second.members_of(lent).workers(), &list));
}

#[test]
fn the_values_behind_the_first_fall_with_their_cell() {
    let engines = [engine(), engine(), engine()];
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(regular).collect();
    let cell = ListCell::default();
    for engine in &engines {
        let lent = LentList {
            workers: &list,
            cell: &cell,
            facts: None,
        };
        assert!(Arc::ptr_eq(engine.members_of(lent).workers(), &list));
    }
    let fallen = Arc::downgrade(&list);
    drop(list);
    assert!(fallen.upgrade().is_some(), "the cell's values hold it");
    drop(cell);
    assert!(fallen.upgrade().is_none(), "every value fell");
}

#[test]
fn a_cell_is_formatted_as_the_numbers_of_its_values() {
    let (one, two) = (engine(), engine());
    let list = PublishedList::new((0..4).map(regular).collect());
    let shown = |list: &PublishedList| format!("{:?}", list.lent().cell);
    assert_eq!(shown(&list), "ListCell { values: 0, under: [] }");
    let _ = (one.members_of(list.lent()), two.members_of(list.lent()));
    let (first, second) = (one.applied(), two.applied());
    let numbers = format!("ListCell {{ values: 2, under: [{first}, {second}] }}");
    assert_eq!(shown(&list), numbers);
}

#[test]
fn a_published_list_lends_its_cell_and_its_facts_with_it() {
    let engine = engine();
    let workers: Arc<[Arc<dyn Worker>]> = (0..5).map(regular).collect();
    let silent = PublishedList::new(Arc::clone(&workers));
    assert!(silent.lent().facts.is_none() && !silent.filled());
    assert!(Arc::ptr_eq(silent.workers(), &workers));
    let mut asked = Vec::new();
    let told = PublishedList::with_facts(Arc::clone(&workers), |worker| {
        asked.push(worker.url().to_owned());
        stated(worker)
    });
    let urls = workers.iter().map(|worker| worker.url().to_owned());
    assert_eq!(asked, urls.collect::<Vec<_>>(), "once a worker, in order");
    let facts = workers.iter().map(stated).collect();
    let made = PublishedList::stating(Arc::clone(&workers), facts);
    let named = [false, true, true, false, false];
    for list in [&told, &made] {
        let (first, again) = (list.lent(), list.lent());
        assert!(ptr::eq(first.cell, again.cell), "one cell");
        assert!(Arc::ptr_eq(first.workers, &workers));
        let at = |lent: LentList<'_>| lent.facts.map(<[FixedFacts]>::as_ptr);
        assert!(at(first).is_some() && at(first) == at(again));
        let members = engine.members_of(first);
        assert_eq!(take_images(&engine, members), named);
        assert!(list.filled() && ptr::eq(engine.members_of(again), members));
    }
    let unsaid = engine.members_of(silent.lent());
    assert_eq!(take_images(&engine, unsaid), [false; 5]);
}

#[test]
#[should_panic(expected = "one fact a worker")]
fn a_list_published_with_facts_of_another_count_is_refused() {
    let workers: Arc<[Arc<dyn Worker>]> = (0..3).map(regular).collect();
    let facts = workers.iter().take(2).map(stated).collect();
    let _ = PublishedList::stating(workers, facts);
}

/// Reordering runtimes or transports must preserve host numbers. Zero means no number.
/// The controller supplies its own numbers with its rows, starting at 16,777,216.
#[test]
fn a_hosts_wire_number_is_each_pairs_own() {
    let runtimes = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ];
    let wires = [
        ConnectionMode::Http,
        ConnectionMode::Grpc,
        ConnectionMode::Zmq,
    ];
    let numbers = runtimes.map(|runtime| wires.map(|wire| wire_number(runtime, wire)));
    assert_eq!(
        numbers,
        [
            [0x001, 0x002, 0x003],
            [0x101, 0x102, 0x103],
            [0x201, 0x202, 0x203],
            [0x301, 0x302, 0x303],
            [0x401, 0x402, 0x403],
            [0x501, 0x502, 0x503],
            [0x601, 0x602, 0x603],
            [0x701, 0x702, 0x703],
        ]
    );
    let mut stated = numbers.iter().flatten();
    assert!(stated.all(|&number| number != 0 && number < 16_777_216));
}

#[cfg(debug_assertions)]
fn with_ids(ids: &[u64]) -> Vec<FixedFacts> {
    let stated = |id: &u64| FixedFacts {
        id: Some(WorkerId(*id)),
        ..FixedFacts::default()
    };
    ids.iter().map(stated).collect()
}

#[cfg(debug_assertions)]
fn refused_ids(wrong: &[Vec<FixedFacts>]) {
    let (engine, list): (_, Arc<[Arc<dyn Worker>]>) = (engine(), (0..3).map(regular).collect());
    for facts in wrong {
        let cell = ListCell::default();
        let lent = LentList {
            workers: &list,
            cell: &cell,
            facts: Some(facts.as_slice()),
        };
        let said = refused(&engine, lent);
        assert!(said.contains("for every worker or for none"), "{said}");
        assert!(first_of(&cell).is_none(), "the cell stays empty");
    }
}

#[cfg(debug_assertions)]
#[test]
fn ids_stated_for_some_workers_of_a_list_are_refused() {
    let mut absent = with_ids(&[7, 5, 9]);
    absent[1].id = None;
    refused_ids(&[absent, with_ids(&[7, 0, 9])]);

    let engine = engine();
    let ids_of = |stated: &[u64]| {
        let workers = (0..3).map(regular).collect();
        let list = PublishedList::stating(workers, with_ids(stated).into());
        let members = engine.members_of(list.lent());
        let records = members.records(engine.standing_spec(), engine.clock());
        records.ids().to_vec()
    };
    assert_eq!(ids_of(&[7, 5, 9]), [WorkerId(7), WorkerId(5), WorkerId(9)]);
    assert!(ids_of(&[0, 0, 0]).iter().all(|id| *id != WorkerId(0)));
}

#[cfg(debug_assertions)]
#[test]
fn an_id_stated_twice_in_a_list_is_refused() {
    refused_ids(&[with_ids(&[7, 5, 7]), with_ids(&[4, 4, 4])]);
}

#[cfg(feature = "follower")]
fn walked(workers: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>) -> Option<usize> {
    workers.iter().position(|held| Arc::ptr_eq(held, worker))
}

#[cfg(feature = "follower")]
#[test]
fn a_cell_answers_a_workers_first_place_as_a_walk_does() {
    let outsider = regular(99);
    for count in [2, WALKED, WALKED + 1, 40] {
        let mut workers: Vec<Arc<dyn Worker>> = (0..count - 1).map(regular).collect();
        workers.push(Arc::clone(&workers[0]));
        let turned: Vec<Arc<dyn Worker>> = workers.iter().rev().cloned().collect();
        for workers in [workers, turned] {
            let (list, cell): (Arc<[Arc<dyn Worker>]>, _) = (workers.into(), ListCell::default());
            for worker in list.iter() {
                assert_eq!(cell.place_of(&list, worker), walked(&list, worker));
            }
            let twice = &list[count - 1];
            assert_eq!(cell.place_of(&list, twice), Some(0), "the first of two");
            assert_eq!(cell.place_of(&list, &outsider), None, "not of the list");
            assert_eq!(cell.2.get().is_some(), count > WALKED, "{count} workers");
        }
    }
}

#[cfg(feature = "follower")]
#[test]
fn places_made_of_another_list_answer_no_wrong_place() {
    let list: Arc<[Arc<dyn Worker>]> = (0..WALKED + 3).map(regular).collect();
    let other: Arc<[Arc<dyn Worker>]> = list[1..].iter().chain(&list[..1]).cloned().collect();
    let places = PoolMemberIndex::lazy(&list);
    for (place, worker) in list.iter().enumerate() {
        assert_eq!(places.position_of(&list, worker), Some(place));
        assert_eq!(places.position_of(&other, worker), None, "no wrong place");
    }

    let cell = ListCell::default();
    assert_eq!(cell.place_of(&list, &list[3]), Some(3));
    let asked = catch_unwind(AssertUnwindSafe(|| cell.place_of(&other, &list[3])));
    if cfg!(debug_assertions) {
        let said = asked.expect_err("the ask is refused");
        let said = said.downcast_ref::<&str>().copied().unwrap_or_default();
        assert!(said.contains("the list it stands beside"), "{said}");
    } else {
        assert_eq!(asked.ok(), Some(None), "no wrong place");
    }
    let fallen = Arc::downgrade(&list);
    drop((places, list));
    assert!(fallen.upgrade().is_some(), "the cell's places hold it");
    drop(cell);
    assert!(fallen.upgrade().is_none(), "and fall with the cell");
}

#[cfg(feature = "follower")]
#[test]
fn a_cell_resolves_workers_by_id_without_matching_another_list() {
    use smg_worker::{registry::url_fingerprint, test_support::counting_url_reads};

    use crate::engine::records::worker_id;

    for url in ["", "http://worker-0:8000", "grpc://w1:8000@0"] {
        assert_eq!(url_fingerprint(url), WorkerId::from_address(url).0);
    }

    let url_reads = Arc::new(AtomicUsize::new(0));
    let list: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|i| counting_url_reads(regular(i), Arc::clone(&url_reads)))
        .collect();
    let other: Arc<[Arc<dyn Worker>]> = list[1..].iter().chain(&list[..1]).cloned().collect();
    let outsider = worker_id(regular(99).as_ref());
    let index = PoolMemberIndex::from_workers(&list);
    url_reads.store(0, Ordering::Relaxed);
    let lent_list = PublishedList::with_facts(Arc::clone(&list), |_| FixedFacts::default())
        .with_member_index(Some(Arc::clone(&index)));
    assert!(Arc::ptr_eq(
        lent_list.member_index().expect("member index lent"),
        &index,
    ));
    assert!(Arc::ptr_eq(
        lent_list
            .lent()
            .member_index()
            .expect("lent list carries index"),
        &index,
    ));
    for (at, worker) in list.iter().enumerate() {
        let id = WorkerId::from_address(&format!("http://worker-{at}:8000"));
        let found = lent_list
            .lent()
            .cell
            .worker_by_id(&list, id)
            .expect("listed worker resolved by id");
        assert!(Arc::ptr_eq(found, worker));
    }
    assert!(lent_list
        .lent()
        .cell
        .worker_by_id(&list, outsider)
        .is_none());
    assert_eq!(
        url_reads.load(Ordering::Relaxed),
        0,
        "pre-built member index resolves without reading worker URLs"
    );

    let stated = PublishedList::with_facts(Arc::clone(&list), |_| FixedFacts::default());
    assert!(
        stated.member_index().is_none(),
        "stating list without lent index fills lazily"
    );
    let found = stated
        .lent()
        .cell
        .worker_by_id(&list, worker_id(list[0].as_ref()))
        .expect("lazy fallback resolves worker by id");
    assert!(Arc::ptr_eq(found, &list[0]));

    url_reads.store(0, Ordering::Relaxed);
    let large: Arc<[Arc<dyn Worker>]> = (0..WALKED + 1)
        .map(|i| counting_url_reads(regular(i), Arc::clone(&url_reads)))
        .collect();
    let large_cell = ListCell::default();
    assert_eq!(large_cell.place_of(&large, &large[0]), Some(0));
    assert_eq!(
        url_reads.load(Ordering::Relaxed),
        0,
        "place_of does not hash worker URLs into by_url_fingerprint"
    );

    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    let empty_cell = ListCell::default();
    assert!(empty_cell.worker_by_id(&empty, outsider).is_none());
    assert!(empty_cell.member_index().is_none());

    assert!(index
        .worker_by_url_fingerprint(&other, WorkerId::from_address("http://worker-0:8000").0)
        .is_none());
}

#[test]
fn published_list_summary_keeps_new_lock_free_and_cold_fill_takes_no_summary_lock() {
    use std::{sync::mpsc, time::Duration};

    let workers: Arc<[Arc<dyn Worker>]> = (0..4).map(regular).collect();
    let runtimes: Vec<_> = workers
        .iter()
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect();

    // PublishedList::new stays lock-free even when every worker's routing_summaries mutex is held.
    let summary = PoolRoutingSummary::from_workers(&workers).expect("summary from basic workers");
    let guards: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.lock_routing_summaries_for_test())
        .collect();
    let (tx, rx) = mpsc::channel();
    let workers_for_thread = Arc::clone(&workers);
    let summary_for_thread = Arc::clone(&summary);
    let handle = thread::spawn(move || {
        let engine = engine();
        let plain = PublishedList::new(Arc::clone(&workers_for_thread));
        assert!(plain.summary().is_none() && plain.lent().summary().is_none());
        assert_eq!(size_of::<LentList<'_>>(), 4 * size_of::<usize>());

        let with_sum = PublishedList::with_summary(
            Arc::clone(&workers_for_thread),
            Some(Arc::clone(&summary_for_thread)),
        );
        let facts = workers_for_thread.iter().map(stated).collect();
        let stated_sum = PublishedList::stating_with_summary(
            workers_for_thread,
            facts,
            Some(Arc::clone(&summary_for_thread)),
        );
        let lent_plain_sum = with_sum.lent();
        let lent_stated_sum = stated_sum.lent();
        assert!(Arc::ptr_eq(
            lent_plain_sum
                .summary()
                .expect("with_summary lends summary"),
            &summary_for_thread,
        ));
        assert!(Arc::ptr_eq(
            lent_stated_sum
                .summary()
                .expect("stating_with_summary lends summary"),
            &summary_for_thread,
        ));
        let members = engine.members_of(lent_stated_sum);
        assert!(Arc::ptr_eq(members.workers(), stated_sum.workers()));
        assert!(Arc::ptr_eq(
            stated_sum.summary().expect("published list keeps summary"),
            &summary_for_thread,
        ));
        tx.send(()).expect("send completion");
    });
    let completed = rx.recv_timeout(Duration::from_secs(2));
    drop(guards);
    handle.join().expect("cold fill thread panicked");
    completed.expect("cold list fill must not acquire worker routing_summaries lock");
    for rt in &runtimes {
        assert_eq!(rt.live_routing_summary_count(), 1);
        assert_eq!(rt.routing_summary_overflow_len(), 0);
    }
}

#[test]
fn repeated_spec_reloads_on_unchanged_list_reuse_one_summary_per_worker() {
    let workers: Arc<[Arc<dyn Worker>]> = (0..4).map(regular).collect();
    let runtimes: Vec<_> = workers
        .iter()
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect();
    let summary = PoolRoutingSummary::from_workers(&workers).expect("summary from basic workers");
    let list = PublishedList::with_summary(Arc::clone(&workers), Some(Arc::clone(&summary)));
    let engine = engine();

    let first = engine.members_of(list.lent());
    assert!(Arc::ptr_eq(first.workers(), list.workers()));
    assert!(Arc::ptr_eq(
        list.lent()
            .summary()
            .expect("first generation holds summary"),
        &summary,
    ));
    let tracks = |members: &PoolMembers, gen: u64| {
        let records = members.records(engine.standing_spec(), engine.clock());
        assert!(records.stands(), "generation {gen}: every worker available");
        assert!(workers[0].set_overloaded(true));
        assert!(!records.stands(), "generation {gen}: a worker overloaded");
        assert!(workers[0].set_overloaded(false));
        assert!(records.stands(), "generation {gen}: the worker recovered");
    };
    tracks(first, 1);

    // Apply 8 reloads (past the 4 inline RoutingSummaries slots) on the unchanged list.
    for gen in 2..=9u64 {
        let mut next = PolicySpec::preset("round_robin").expect("preset");
        next.generation = gen;
        let applied = AppliedSpec::validate(&next).expect("validates");
        engine.apply(applied).expect("apply higher generation");
        let lent = list.lent();
        let members = engine.members_of(lent);
        assert!(Arc::ptr_eq(members.workers(), list.workers()));
        assert!(Arc::ptr_eq(
            lent.summary()
                .expect("reloaded generation reuses one summary"),
            &summary,
        ));
        tracks(members, gen);
    }

    for rt in &runtimes {
        assert_eq!(rt.live_routing_summary_count(), 1);
        assert_eq!(rt.routing_summary_overflow_len(), 0);
    }
}

fn counted(workers: &[Arc<dyn Worker>]) -> (Arc<AtomicUsize>, Vec<Arc<dyn Worker>>) {
    let reads = Arc::new(AtomicUsize::new(0));
    let behind = |worker| count_worker_reads(Arc::clone(worker), Arc::clone(&reads));
    let counted = workers.iter().map(behind).collect();
    (reads, counted)
}

fn of_another_pool() -> Arc<dyn Worker> {
    ready_worker("http://another-pool:8000", "model-b")
}

#[test]
fn a_list_published_with_a_summary_stands_with_no_worker_asked() {
    let workers: Arc<[Arc<dyn Worker>]> = (0..64).map(regular).collect();
    let summary = PoolRoutingSummary::from_workers(&workers);
    let list = PublishedList::with_summary(Arc::clone(&workers), summary);
    let engine = engine();
    let (spec, clock) = (engine.standing_spec(), engine.clock());
    let members = engine.members_of(list.lent());
    let records = members.records(spec, clock);
    let (asked, counted) = counted(&workers);
    let ask = |seed: u64| {
        let live = Live::at(spec.engine(), clock, Instant::now(), None, None);
        let mut facts = RequestFacts {
            model: MODEL,
            phase: Phase::Single,
            seed,
            ..RequestFacts::default()
        };
        let cx = Constraints::default();
        let decision = decide(spec.engine(), records, &counted, &live, &mut facts, &cx);
        assert!(decision.pick().is_some(), "seed {seed}: a pick");
    };

    assert!(records.stands(), "every worker available");
    ask(1);
    assert_eq!(asked.load(Ordering::Relaxed), 0, "the first decision");

    let (another, before) = (of_another_pool(), published_word());
    assert!(another.set_overloaded(true));
    assert!(published_word() > before, "the word moved");
    assert!(records.stands(), "a worker of another pool overloaded");
    ask(2);
    assert_eq!(
        asked.load(Ordering::Relaxed),
        0,
        "a decision under a moved word"
    );

    assert!(workers[63].set_overloaded(true));
    assert!(!records.stands(), "a worker of the list overloaded");
    ask(3);
    let when_overloaded = asked.load(Ordering::Relaxed);
    assert!(
        when_overloaded > 0,
        "a non-standing decision reads counted workers"
    );

    assert!(workers[63].set_overloaded(false));
    assert!(records.stands(), "the worker recovered");
    ask(4);
    assert_eq!(
        asked.load(Ordering::Relaxed),
        when_overloaded,
        "recovery asks no worker"
    );
}

#[test]
fn a_list_published_with_no_summary_never_stands_and_reads_workers() {
    let workers: Arc<[Arc<dyn Worker>]> = (0..64).map(regular).collect();
    let list = PublishedList::new(Arc::clone(&workers));
    let engine = engine();
    let (spec, clock) = (engine.standing_spec(), engine.clock());
    let members = engine.members_of(list.lent());
    let records = members.records(spec, clock);
    let (asked, counted) = counted(&workers);

    assert!(
        !records.stands(),
        "a nonempty list with no summary never stands"
    );
    let live = Live::at(spec.engine(), clock, Instant::now(), None, None);
    let mut facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        seed: 1,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();
    let decision = decide(spec.engine(), records, &counted, &live, &mut facts, &cx);
    assert!(decision.pick().is_some(), "the unsummarized list picks");
    assert!(
        asked.load(Ordering::Relaxed) > 0,
        "without a summary, a decision falls back to reading workers"
    );
}

#[test]
fn a_summary_in_flight_answers_no_and_keeps_no_answer() {
    use std::{sync::mpsc, time::Duration};

    let workers: Arc<[Arc<dyn Worker>]> = (0..4).map(regular).collect();
    let state = workers[0].runtime_state().expect("the worker's state");
    let (held, holds) = mpsc::channel();
    let (lands, landed) = mpsc::channel::<()>();
    let holder = thread::spawn(move || {
        let pending = state.lock_routing_summaries_for_test();
        held.send(()).expect("the case waits");
        // The lock falls by itself too: a case that waits for it fails, and does not hang.
        let _ = landed.recv_timeout(Duration::from_secs(30));
        drop(pending);
    });
    holds.recv().expect("the first worker's summaries are held");
    let summary = PoolRoutingSummary::from_workers(&workers);
    let list = PublishedList::with_summary(Arc::clone(&workers), summary);
    let engine = engine();
    let members = engine.members_of(list.lent());
    let records = members.records(engine.standing_spec(), engine.clock());

    assert!(!records.stands(), "an attachment is pending");
    lands.send(()).expect("the holder waits");
    holder.join().expect("the holder ended");
    assert!(records.stands(), "the attachment landed");
}

#[test]
fn a_list_of_a_hosts_own_workers_never_stands_though_published_with_a_summary() {
    let inner: Vec<Arc<dyn Worker>> = (0..4).map(regular).collect();
    let states: Vec<_> = inner
        .iter()
        .map(|worker| worker.runtime_state().expect("the worker's state"))
        .collect();
    let summary = PoolRoutingSummary::from_runtimes(&states);
    assert!(summary.all_available(), "every state published available");
    let workers: Arc<[Arc<dyn Worker>]> = inner.into_iter().map(without_runtime_state).collect();
    let list = PublishedList::with_summary(Arc::clone(&workers), Some(summary));
    let engine = engine();
    let members = engine.members_of(list.lent());
    let records = members.records(engine.standing_spec(), engine.clock());
    assert!(
        !records.stands(),
        "an object of the host's type publishes no state"
    );
}

#[test]
fn draws_over_a_list_published_with_a_summary_read_no_worker_after_another_pool_publishes() {
    let document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("the preset validates"));
    let (spec, clock) = (engine.standing_spec(), engine.clock());
    let another = of_another_pool();
    for size in [64, DRAW_FROM - 1] {
        let workers: Arc<[Arc<dyn Worker>]> = (0..size).map(regular).collect();
        let summary = PoolRoutingSummary::from_workers(&workers);
        let list = PublishedList::with_summary(Arc::clone(&workers), summary);
        let records = engine.members_of(list.lent()).records(spec, clock);
        let (read, counted) = counted(&workers);
        for seed in 1..=4 {
            assert!(another.set_overloaded(seed % 2 == 1));
            let live = Live::at(spec.engine(), clock, Instant::now(), None, None);
            let mut facts = RequestFacts {
                model: MODEL,
                phase: Phase::Single,
                seed,
                ..RequestFacts::default()
            };
            let cx = Constraints::default();
            let decision = decide(spec.engine(), records, &counted, &live, &mut facts, &cx);
            assert!(decision.trace().drew_first(), "{size} workers, seed {seed}");
            assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
            let read = read.load(Ordering::Relaxed);
            assert_eq!(read, 0, "{size} workers, seed {seed}: workers read");
        }
    }
}

fn cell_values(cell: &ListCell) -> usize {
    let shown = format!("{cell:?}");
    let after = shown.split("values: ").nth(1).expect("formatted count");
    let digits = after.split(',').next().expect("count before comma");
    digits.parse().expect("numeric value count")
}

fn picked_place(engine: &InProcess, list: &PublishedList, seed: u64) -> (u32, u64) {
    let ask = asks(seed, list, None);
    match engine.decide_at(&ask, Instant::now).expect("a decision") {
        Decided::Alone(pick) => (pick.place, pick.generation),
        Decided::Whole(outcome, _) => {
            let pick = outcome.decision.pick().expect("a pick");
            let position = pick.targets.first().expect("a target").position;
            (position, pick.trace.generation)
        }
    }
}

#[test]
fn picks_after_applies_and_republish_match_a_freshly_published_list() {
    for preset in ["round_robin", "power_of_two"] {
        let workers: Arc<[Arc<dyn Worker>]> = (0..8).map(regular).collect();
        let reused_engine = InProcess::new(stock(preset, 1));
        let republished_engine = InProcess::new(stock(preset, 1));
        let fresh_engine = InProcess::new(stock(preset, 1));
        let reused_list = PublishedList::new(Arc::clone(&workers));
        let mut republished_list = PublishedList::new(Arc::clone(&workers));
        let _ = reused_engine.members_of(reused_list.lent());
        let _ = republished_engine.members_of(republished_list.lent());
        let _ = fresh_engine.members_of(PublishedList::new(Arc::clone(&workers)).lent());

        for generation in 2..=100 {
            reused_engine
                .apply(stock(preset, generation))
                .expect("applies");
            republished_engine
                .apply(stock(preset, generation))
                .expect("applies");
            fresh_engine
                .apply(stock(preset, generation))
                .expect("applies");
            republished_list = PublishedList::new(Arc::clone(&workers));
            let _ = reused_engine.members_of(reused_list.lent());
            let _ = republished_engine.members_of(republished_list.lent());
            let _ = fresh_engine.members_of(PublishedList::new(Arc::clone(&workers)).lent());
        }
        reused_engine.apply(stock(preset, 101)).expect("applies");
        republished_engine
            .apply(stock(preset, 101))
            .expect("applies");
        fresh_engine.apply(stock(preset, 101)).expect("applies");
        republished_list = PublishedList::new(Arc::clone(&workers));
        let fresh_list = PublishedList::new(Arc::clone(&workers));

        let loads = [500, 500, 500, 2000, 2000, 0, 0, 0];
        let reports: HashMap<String, WorkerLoadResponse> = loads
            .iter()
            .enumerate()
            .map(|(at, &queued)| {
                (
                    format!("http://worker-{at}:8000"),
                    one_rank_load(queued, 0.1, 1_000.0),
                )
            })
            .collect();
        publish_reports(&reused_engine, &reports);
        publish_reports(&republished_engine, &reports);
        publish_reports(&fresh_engine, &reports);

        for seed in 1..=128 {
            let reused = picked_place(&reused_engine, &reused_list, seed);
            let republished = picked_place(&republished_engine, &republished_list, seed);
            let fresh = picked_place(&fresh_engine, &fresh_list, seed);
            assert_eq!(reused, fresh, "{preset} reused seed {seed}");
            assert_eq!(republished, fresh, "{preset} republished seed {seed}");
        }
        assert_eq!(
            reused_engine.values_made(),
            fresh_engine.values_made(),
            "{preset}: reused pools-made count"
        );
        assert_eq!(
            republished_engine.values_made(),
            fresh_engine.values_made(),
            "{preset}: republished pools-made count"
        );
        assert_eq!(
            reused_engine.conversions(reused_list.lent()),
            fresh_engine.conversions(fresh_list.lent()),
            "{preset}: reused conversions count"
        );
        assert_eq!(
            republished_engine.conversions(republished_list.lent()),
            fresh_engine.conversions(fresh_list.lent()),
            "{preset}: republished conversions count"
        );
        assert_eq!(
            cell_values(reused_list.lent().cell),
            101,
            "{preset}: reused cell walked 100 earlier values before gen 101"
        );
        assert_eq!(
            cell_values(republished_list.lent().cell),
            1,
            "{preset}: republished cell holds only the standing document's value"
        );
    }
}

#[test]
fn a_borrowed_value_survives_republish_and_newer_applies_until_dropped() {
    let engine = InProcess::new(stock("round_robin", 1));
    let workers: Arc<[Arc<dyn Worker>]> = (0..4).map(regular).collect();
    let old_list = PublishedList::new(Arc::clone(&workers));
    let _ = engine.members_of(old_list.lent());

    engine.apply(stock("round_robin", 2)).expect("applies");
    let doc2 = engine.in_force();
    let loaded2 = engine.under(&doc2);
    let borrowed = loaded2.members_of(old_list.lent());
    let borrowed_ptr = ptr::from_ref(borrowed);

    for generation in 3..=102 {
        engine
            .apply(stock("round_robin", generation))
            .expect("applies");
        let fresh = PublishedList::new(Arc::clone(&workers));
        let (_, decided_gen) = picked_place(&engine, &fresh, generation);
        assert_eq!(decided_gen, generation);
        assert_eq!(cell_values(fresh.lent().cell), 1);
    }

    assert!(Arc::ptr_eq(borrowed.workers(), old_list.workers()));
    let made_before_recheck = engine.values_made();
    let again = loaded2.members_of(old_list.lent());
    assert!(
        ptr::eq(again, borrowed_ptr),
        "in-flight decision keeps its borrowed value"
    );
    assert_eq!(
        engine.values_made(),
        made_before_recheck,
        "re-reading a live borrowed value does not remake it"
    );

    let before_drop = Arc::strong_count(&workers);
    assert_eq!(
        before_drop, 4,
        "local handle, superseded list, and both cached values hold the worker slice"
    );
    drop(doc2);
    drop(old_list);
    assert_eq!(
        Arc::strong_count(&workers),
        1,
        "dropping the superseded list frees the old cell's cached values"
    );
    let fallen = Arc::downgrade(&workers);
    drop(workers);
    assert!(
        fallen.upgrade().is_none(),
        "no cached pool keeps the worker slice alive"
    );
}

fn count_republish_warnings(said: &str) -> usize {
    said.lines()
        .filter(|line| line.contains("worker list cell chain holds"))
        .count()
}

fn spec_with_overrides(generation: u64, overrides: usize) -> AppliedSpec {
    let mut profiles =
        vec![r#""base": { "filter": ["healthy"], "pick": "round-robin" }"#.to_owned()];
    for i in 0..overrides {
        profiles.push(format!(
            r#""p{i}": {{ "filter": ["healthy"], "pick": "round-robin" }}"#
        ));
    }
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": {generation},
            "profiles": {{ {} }},
            "bindings": [{{ "profile": "base", "override": "allowed" }}]
        }}"#,
        profiles.join(", ")
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("spec parses");
    let catalog = StageRegistry::builtin().naming_profiles();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates")
}

#[test]
fn an_unrepublished_cell_warns_once_past_the_chain_bound() {
    let workers: Arc<[Arc<dyn Worker>]> = (0..4).map(regular).collect();

    let republished = logged(|| {
        let engine = InProcess::new(stock("round_robin", 1));
        for generation in 2..=22 {
            engine
                .apply(stock("round_robin", generation))
                .expect("applies");
            let fresh = PublishedList::new(Arc::clone(&workers));
            let _ = engine.members_of(fresh.lent());
        }
    });
    assert_eq!(
        count_republish_warnings(&republished),
        0,
        "republishing after each apply emits no warning: {republished}"
    );

    let unrepublished = logged(|| {
        let engine = InProcess::new(stock("round_robin", 1));
        let reused = PublishedList::new(Arc::clone(&workers));
        let _ = engine.members_of(reused.lent());
        for generation in 2..=22 {
            engine
                .apply(stock("round_robin", generation))
                .expect("applies");
            let _ = engine.members_of(reused.lent());
        }
    });
    assert_eq!(
        count_republish_warnings(&unrepublished),
        1,
        "reusing one cell across many applies warns once: {unrepublished}"
    );
    assert!(
        unrepublished.contains("if a host reuses lists across InProcess::apply")
            && !unrepublished.contains("stale"),
        "chain-growth warning makes republish advice conditional without claiming staleness: {unrepublished}"
    );
}

#[test]
fn named_profiles_under_one_publication_do_not_warn_of_chain_growth() {
    let workers: Arc<[Arc<dyn Worker>]> = (0..4).map(regular).collect();

    let single_publication = logged(|| {
        let engine = InProcess::new(spec_with_overrides(1, 18));
        let list = PublishedList::new(Arc::clone(&workers));
        let doc = engine.in_force();
        let _ = engine.under(&doc).members_of(list.lent());
        let mut names: Vec<String> = (0..18).map(|i| format!("p{i}")).collect();
        names.sort();
        let mut prev_applied = doc.applied;
        for (i, name) in names.iter().enumerate() {
            let named = doc
                .named(0, name.as_bytes())
                .expect("allowed")
                .and_then(|(named, _)| named)
                .expect("named profile");
            assert!(
                named.applied > prev_applied,
                "sorted override names must visit applied numbers in ascending order"
            );
            prev_applied = named.applied;
            if i % 2 == 0 {
                let _ = engine.members_under(&named.spec, list.lent());
            } else {
                let _ = engine.under(named).members_of(list.lent());
            }
        }
        assert_eq!(cell_values(list.lent().cell), 19);
    });
    assert_eq!(
        count_republish_warnings(&single_publication),
        0,
        "named overrides in one publication must not trigger republish warning: {single_publication}"
    );

    let reused_with_overrides = logged(|| {
        let engine = InProcess::new(spec_with_overrides(1, 2));
        let reused = PublishedList::new(Arc::clone(&workers));
        for generation in 1..=8 {
            if generation > 1 {
                engine
                    .apply(spec_with_overrides(generation, 2))
                    .expect("applies");
            }
            let doc = engine.in_force();
            let _ = engine.under(&doc).members_of(reused.lent());
            for name in ["p0", "p1"] {
                let named = doc
                    .named(0, name.as_bytes())
                    .expect("allowed")
                    .and_then(|(named, _)| named)
                    .expect("named profile");
                let _ = engine.under(named).members_of(reused.lent());
            }
        }
    });
    assert_eq!(
        count_republish_warnings(&reused_with_overrides),
        1,
        "un-republished applies with overrides warn once even when jumping past threshold: {reused_with_overrides}"
    );
}

#[test]
fn a_failed_fill_at_the_chain_bound_stays_silent_and_retry_warns_once() {
    let workers: Arc<[Arc<dyn Worker>]> = (0..4).map(regular).collect();
    let engine = InProcess::new(stock("round_robin", 1));
    let reused = PublishedList::new(Arc::clone(&workers));
    let _ = engine.members_of(reused.lent());
    for generation in 2..=16 {
        engine
            .apply(stock("round_robin", generation))
            .expect("applies");
        let _ = engine.members_of(reused.lent());
    }
    assert_eq!(cell_values(reused.lent().cell), 16);

    engine.apply(stock("round_robin", 17)).expect("applies");
    let bad_facts = [FixedFacts::default(); 3];
    let bad_lent = LentList {
        workers: reused.workers(),
        cell: reused.lent().cell,
        facts: Some(&bad_facts),
    };
    let failed = logged(|| {
        for _ in 0..2 {
            let panicked = catch_unwind(AssertUnwindSafe(|| {
                let _ = engine.members_of(bad_lent);
            }));
            assert!(panicked.is_err(), "mismatched facts must panic");
        }
    });
    assert_eq!(
        count_republish_warnings(&failed),
        0,
        "failed fills must not emit chain-growth warnings: {failed}"
    );

    let retried = logged(|| {
        let _ = engine.members_of(reused.lent());
        engine.apply(stock("round_robin", 18)).expect("applies");
        let _ = engine.members_of(reused.lent());
    });
    assert_eq!(
        count_republish_warnings(&retried),
        1,
        "successful retry after failed fill warns once: {retried}"
    );
}

#[test]
fn live_token_is_lazy_and_shared_across_cell_chain() {
    use crate::engine::{PlaceRequest, WorkerLists};

    let workers: Arc<[Arc<dyn Worker>]> = (0..2).map(regular).collect();

    // Non-admission single and chained entries never allocate a liveness token.
    let (plain_a, plain_b) = (engine(), engine());
    let plain_list = PublishedList::new(Arc::clone(&workers));
    let m1 = plain_a.members_of(plain_list.lent());
    let m2 = plain_b.members_of(plain_list.lent());
    assert!(m1.live.get().is_none(), "unadmitted head skips token");
    assert!(
        m2.live.get().is_none(),
        "unadmitted chain entry skips token"
    );

    let admitted_engine = || -> &'static InProcess {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        let admission = serde_json::from_str(
            r#"{"load_limits":{"single":[{"limit":4,"metrics":[{"name":"sent.requests"}]}]}}"#,
        )
        .expect("admission");
        doc.admissions.insert("batch".to_owned(), admission);
        doc.bindings[0].admission = Some("batch".to_owned());
        let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[])
            .expect("admitted spec validates");
        Box::leak(Box::new(InProcess::new(spec)))
    };

    // Order 1: head joins admission first, then a second admitting entry chains onto the cell.
    let (adm_a, adm_b) = (admitted_engine(), admitted_engine());
    let list_a = PublishedList::new(Arc::clone(&workers));
    let head_a = adm_a.members_of(list_a.lent());
    assert!(
        head_a.live.get().is_none(),
        "token stays unallocated until first admission join"
    );
    let req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    assert!(adm_a.place(&req_a).is_ok());
    let tok_a1 = head_a.live.get().expect("join initialized token");
    let chained_a = adm_b.members_of(list_a.lent());
    let tok_a2 = chained_a.live.get().expect("chained entry inherited token");
    assert!(Arc::ptr_eq(tok_a1, tok_a2), "chain shares one token");
    let weak_a = Arc::downgrade(tok_a1);
    drop(list_a);
    assert_eq!(weak_a.strong_count(), 0, "dropping list expires token");

    // Order 2: second admitting entry chains before head joins admission; both still share one token.
    let (adm_c, adm_d) = (admitted_engine(), admitted_engine());
    let list_b = PublishedList::new(Arc::clone(&workers));
    let head_b = adm_c.members_of(list_b.lent());
    assert!(head_b.live.get().is_none());
    let chained_b = adm_d.members_of(list_b.lent());
    let tok_b2 = chained_b
        .live
        .get()
        .expect("chained entry initialized head");
    let req_b = PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()));
    assert!(adm_c.place(&req_b).is_ok());
    let tok_b1 = head_b.live.get().expect("head sees shared token");
    assert!(
        Arc::ptr_eq(tok_b1, tok_b2),
        "head and chained entry share one token regardless of join order"
    );
    let weak_b = Arc::downgrade(tok_b1);
    drop(list_b);
    assert_eq!(weak_b.strong_count(), 0, "dropping list expires token");
}
