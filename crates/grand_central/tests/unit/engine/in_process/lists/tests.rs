use std::{
    collections::HashMap,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    sync::Barrier,
    thread,
    time::Instant,
};

use smg_worker::{
    load::state::one_rank_load,
    registry::{Generation, WorkerRegistry},
    test_support::{ready_worker, worker_with_model_aliases},
    worker::{WorkerLoadResponse, WorkerType},
};

use super::*;
#[cfg(debug_assertions)]
use crate::engine::view::WorkerId;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision_engine::Decided,
        in_process::task::tests::{asks, publish_reports, stock},
    },
};

impl PublishedList {
    /// Only a decision or the engine's task asks for a value. The program lends the list.
    pub(crate) fn filled(&self) -> bool {
        self.cell.0.get().is_some()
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

/// The registry builds each generation under its guard without reading members.
/// Defer shared facts until first lending and the decode list until first use.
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

/// Allow two words for engine values and, in follower builds, two more for worker places.
const CELL_WORDS: usize = if cfg!(feature = "follower") { 4 } else { 2 };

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
    let asked: Vec<Members<'_>> = thread::scope(|scope| {
        let ask = || {
            together.wait();
            engine.members_of(lists.all())
        };
        let asks: Vec<_> = (0..4).map(|_| scope.spawn(ask)).collect();
        let joined = asks.into_iter().map(|ask| ask.join());
        joined.map(|ask| ask.expect("an ask ends")).collect()
    });
    let first: &PoolMembers = &asked[0];
    assert_eq!(engine.values_made(), 1, "one ask fills, the others wait");
    assert!(Arc::ptr_eq(first.workers(), &lists.all), "over the list");
    assert!(asked.iter().all(|members| ptr::eq(&**members, first)));
    assert!(ptr::eq(&*engine.members_of(lists.all()), first));
    let filled = first_of(&lists.all_cell).expect("a filled cell");
    assert!(ptr::eq(filled, first), "the cell's value");
}

/// The old value lives with its generation. The engine must not retain the old list.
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

/// Hand out the decode list only once built. A model without workers has no list to lend.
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

/// Facts are read only when filling an engine's value. Omitting them then defaults vision
/// to false here. Omitting them later leaves that value intact.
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
    assert_eq!(take_images(&engine, &engine.members_of(told)), named);
    assert_eq!(take_images(&engine, &engine.members_of(silent)), [false; 5]);
    let again = engine.members_of(told);
    assert_eq!(take_images(&engine, &again), named, "each cell its own");
    let unsaid = LentList {
        facts: None,
        ..told
    };
    let filled = engine.members_of(unsaid);
    assert_eq!(
        take_images(&engine, &filled),
        named,
        "read at the fill alone"
    );
}

/// Distinct applied numbers keep engines' values separate without moving the first value.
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
    assert!(!ptr::eq(&*ones, &*twos), "a value for each engine");
    assert!(ptr::eq(first_of(&cell).expect("a filled cell"), &*ones));
    assert!(ptr::eq(&*one.members_of(lent), &*ones), "where it stood");
    assert!(ptr::eq(&*two.members_of(lent), &*twos));
    assert!(Arc::ptr_eq(ones.workers(), &list) && Arc::ptr_eq(twos.workers(), &list));
    assert_eq!(take_images(&one, &ones), take_images(&two, &twos));
    assert_eq!(take_images(&two, &twos), [false, true, true, false, false]);
    assert!(size_of::<ListCell>() <= CELL_WORDS * size_of::<usize>());
}

/// Concurrent asks share a value only within the same engine.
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
    let asked: Vec<Members<'_>> = thread::scope(|scope| {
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
        assert!(ptr::eq(&*asked[at], &*asked[at + 3]), "one value an engine");
        assert!(ptr::eq(&*engine.members_of(lent), &*asked[at]));
        assert_eq!(engine.values_made(), 1, "made once by its engine");
    }
    assert!(!ptr::eq(&*asked[0], &*asked[1]) && !ptr::eq(&*asked[1], &*asked[2]));
    assert!(!ptr::eq(&*asked[0], &*asked[2]), "no two engines share one");
}

#[test]
fn a_cell_of_many_values_falls_on_a_small_stack() {
    let (engine, list): (_, Arc<[Arc<dyn Worker>]>) = (engine(), Arc::new([]));
    let mut entries = Vec::with_capacity(20_000);
    for under in 1..=20_000 {
        entries.push(Arc::new(Entry {
            under,
            alive: Weak::new(),
            members: engine.pool_members(&list),
        }));
    }
    let later = Later::default();
    later.slot.store(Some(Arc::new(entries)));
    let made = Box::new(Made {
        under: 0,
        members: engine.pool_members(&list),
        later: OnceLock::from(Box::new(later)),
    });
    let cell = ListCell(
        OnceLock::from(made),
        #[cfg(feature = "follower")]
        OnceLock::new(),
    );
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

/// At fill, even an empty facts slice must match the worker count in every build.
/// Refusal leaves the cell available for a valid fill.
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
    assert_eq!(take_images(&engine, &members), [false, true, true]);
}

/// Debug assertions check list identity even for a second engine adding its own value.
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

/// Formatting preserves creation order and omits worker records regardless of list size.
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

/// A function supplying facts must be called once per worker in list order.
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
        assert_eq!(take_images(&engine, &members), named);
        assert!(list.filled() && ptr::eq(&*engine.members_of(again), &*members));
    }
    let unsaid = engine.members_of(silent.lent());
    assert_eq!(take_images(&engine, &unsaid), [false; 5]);
}

/// Publication checks the facts count even without debug assertions.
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

/// Zero means no id. At fill, debug assertions check that ids cover all workers or none.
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

/// Debug assertions check uniqueness of stated ids within each list at fill.
#[cfg(debug_assertions)]
#[test]
fn an_id_stated_twice_in_a_list_is_refused() {
    refused_ids(&[with_ids(&[7, 5, 7]), with_ids(&[4, 4, 4])]);
}

#[cfg(feature = "follower")]
fn walked(workers: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>) -> Option<usize> {
    workers.iter().position(|held| Arc::ptr_eq(held, worker))
}

/// Only lists longer than `WALKED` build an index on first lookup. It must agree with a
/// linear search, including the first occurrence of a repeated object.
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
            assert_eq!(cell.1.get().is_some(), count > WALKED, "{count} workers");
        }
    }
}

/// Check the indexed place against the supplied list. Here rotation moves every worker.
/// Using this cell with the rotated list panics with debug assertions and misses without them.
#[cfg(feature = "follower")]
#[test]
fn places_made_of_another_list_answer_no_wrong_place() {
    let list: Arc<[Arc<dyn Worker>]> = (0..WALKED + 3).map(regular).collect();
    let other: Arc<[Arc<dyn Worker>]> = list[1..].iter().chain(&list[..1]).cloned().collect();
    let places = Places::of(&list);
    for (place, worker) in list.iter().enumerate() {
        assert_eq!(places.place_of(&list, worker), Some(place));
        assert_eq!(places.place_of(&other, worker), None, "no wrong place");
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

/// Repeated spec applies without republishing the list must not grow the cell unboundedly.
#[test]
fn a_cell_stays_bounded_across_many_spec_applies_without_republish() {
    let engine = InProcess::new(stock("round_robin", 1));
    let list = PublishedList::new((0..4).map(regular).collect());
    let _ = picked_place(&engine, &list, 1);

    for generation in 2..=1_001 {
        engine
            .apply(stock("round_robin", generation))
            .expect("the next generation applies");
        let (_, decided_gen) = picked_place(&engine, &list, generation);
        assert_eq!(decided_gen, generation);
    }

    let values = cell_values(list.lent().cell);
    assert!(
        values <= 2,
        "cell chain grew across applies without republish: {values} values"
    );
}

/// Decisions after many applies without republishing must follow the newest spec.
#[test]
fn decisions_after_many_applies_read_the_newest_spec() {
    let engine = InProcess::new(stock("round_robin", 1));
    let list = PublishedList::new((0..4).map(regular).collect());
    let _ = picked_place(&engine, &list, 1);

    for generation in 2..=1_000 {
        engine
            .apply(stock("round_robin", generation))
            .expect("applies");
        let _ = picked_place(&engine, &list, generation);
    }

    let mut newest = PolicySpec::preset("power_of_two").expect("power_of_two preset");
    newest.generation = 1_001;
    let profile = newest
        .profiles
        .remove("power_of_two")
        .expect("preset profile");
    newest.profiles.insert("newest".into(), profile);
    for binding in &mut newest.bindings {
        binding.profile = Some("newest".into());
    }
    engine
        .apply(AppliedSpec::validate(&newest).expect("newest validates"))
        .expect("newest applies");

    let reports: HashMap<String, WorkerLoadResponse> = (0..4)
        .map(|at| {
            let queued = if at == 2 { 0 } else { 90_000 };
            (
                format!("http://worker-{at}:8000"),
                one_rank_load(queued, 0.1, 1_000.0),
            )
        })
        .collect();
    publish_reports(&engine, &reports);

    let mut seen_two = false;
    for seed in 1..=64 {
        let (place, generation) = picked_place(&engine, &list, seed);
        assert_eq!(generation, 1_001);
        if place == 2 {
            seen_two = true;
        }
    }
    assert!(
        seen_two,
        "newest power_of_two spec prefers unloaded worker 2"
    );
    assert!(engine.conversions(list.lent()) >= 1);
}

/// Picks after N applies on one list must match picks over a freshly published list:
/// order, ties, random stream, pools-made and conversions counts.
#[test]
fn picks_after_many_applies_match_a_freshly_published_list() {
    for preset in ["round_robin", "power_of_two"] {
        let workers: Arc<[Arc<dyn Worker>]> = (0..8).map(regular).collect();
        let reused_engine = InProcess::new(stock(preset, 1));
        let fresh_engine = InProcess::new(stock(preset, 1));
        let reused_list = PublishedList::new(Arc::clone(&workers));
        let _ = reused_engine.members_of(reused_list.lent());
        let _ = fresh_engine.members_of(PublishedList::new(Arc::clone(&workers)).lent());
        for generation in 2..=100 {
            reused_engine
                .apply(stock(preset, generation))
                .expect("applies");
            fresh_engine
                .apply(stock(preset, generation))
                .expect("applies");
            let _ = reused_engine.members_of(reused_list.lent());
            let _ = fresh_engine.members_of(PublishedList::new(Arc::clone(&workers)).lent());
        }
        reused_engine.apply(stock(preset, 101)).expect("applies");
        fresh_engine.apply(stock(preset, 101)).expect("applies");
        let fresh_list = PublishedList::new(Arc::clone(&workers));

        // Publish loads with ties (workers 0,1,2 tied at 500; 3,4 tied at 2000; 5,6,7 tied at 0).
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
        publish_reports(&fresh_engine, &reports);

        for seed in 1..=128 {
            let reused = picked_place(&reused_engine, &reused_list, seed);
            let fresh = picked_place(&fresh_engine, &fresh_list, seed);
            assert_eq!(reused, fresh, "{preset} seed {seed}");
        }
        assert_eq!(
            reused_engine.values_made(),
            fresh_engine.values_made(),
            "{preset}: pools-made count"
        );
        assert_eq!(
            reused_engine.conversions(reused_list.lent()),
            fresh_engine.conversions(fresh_list.lent()),
            "{preset}: conversions count"
        );
        assert!(
            cell_values(reused_list.lent().cell) <= 2,
            "{preset}: reused cell stays bounded"
        );
    }
}

/// A value still borrowed by an in-flight decision must stay intact across later applies,
/// and be reclaimed once no decision holds its document.
#[test]
fn a_borrowed_value_survives_later_applies_until_released() {
    let engine = InProcess::new(stock("round_robin", 1));
    let list = PublishedList::new((0..4).map(regular).collect());
    let _ = engine.members_of(list.lent());

    engine.apply(stock("round_robin", 2)).expect("applies");
    let doc2 = engine.in_force();
    let loaded2 = engine.under(&doc2);
    let borrowed = loaded2.members_of(list.lent());
    let borrowed_ptr = ptr::from_ref(borrowed);
    let made_after_two = engine.values_made();

    for generation in 3..=102 {
        engine
            .apply(stock("round_robin", generation))
            .expect("applies");
        let _ = picked_place(&engine, &list, generation);
    }

    assert!(Arc::ptr_eq(borrowed.workers(), list.workers()));
    let made_before_recheck = engine.values_made();
    let again = loaded2.members_of(list.lent());
    assert!(
        ptr::eq(again, borrowed_ptr),
        "in-flight decision keeps its value"
    );
    assert_eq!(
        engine.values_made(),
        made_before_recheck,
        "re-reading a live borrowed value does not remake it"
    );
    assert!(made_before_recheck > made_after_two);
    assert!(
        cell_values(list.lent().cell) <= 3,
        "only first, borrowed, and newest remain: {}",
        cell_values(list.lent().cell)
    );

    drop(doc2);
    engine.apply(stock("round_robin", 103)).expect("applies");
    let _ = picked_place(&engine, &list, 103);
    assert!(
        cell_values(list.lent().cell) <= 2,
        "released value is reclaimed on next fill: {}",
        cell_values(list.lent().cell)
    );
}
