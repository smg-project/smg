//! The cases of the joins a deciding thread remembers: a gateway's vetoes
//! joined to a list, kept from decision to decision.
//!
//! Every answer a case reads through the table is held against the answer
//! of the join made for that ask alone ([`asked`]).

use std::{ptr, sync::Weak};

use smg_worker::{registry::Generation, test_support::ready_worker};

use super::{
    super::{Hold, Join, Joins, Listed, Most, Named, JOINS},
    *,
};
use crate::store::StoreSnapshot;

/// A store that holds a row for each of `count` workers of [`MODEL`], and
/// their ids.
fn fleet(count: usize) -> (MemoryStore, Vec<WorkerId>) {
    let store = MemoryStore::new();
    let row = |n: usize| {
        let key = format!("http://worker-{n}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        store.upsert(facts).id()
    };
    let ids = (0..count).map(row).collect();
    (store, ids)
}

/// One list as a decision hands it: its generation, its ids in rising
/// order beside their places, and its workers' reach.
struct List {
    of: Arc<Members>,
    ids: Vec<(WorkerId, u32)>,
    reach: ListReach,
}

impl List {
    /// A list of `workers` in that order, of a generation of its own, every
    /// worker dialed by every gateway.
    fn of(workers: &[WorkerId]) -> Self {
        let mut ids: Vec<(WorkerId, u32)> = workers.iter().copied().zip(0..).collect();
        ids.sort_unstable();
        Self {
            of: Arc::new(Members::of(Arc::new([]))),
            ids,
            reach: ListReach::new(workers.iter().map(|_| any(HTTP))),
        }
    }

    fn listed(&self) -> Listed<'_> {
        Listed {
            of: &self.of,
            ids: &self.ids,
        }
    }
}

/// What the thread whose joins are `table` answers `gateway` over `list`
/// under `world` at `now`: read through its table, and equal to the answer
/// of the join made for this ask alone.
fn asked(
    table: &mut Joins,
    world: &StoreSnapshot,
    gateway: GatewayId,
    list: &List,
    now: Instant,
) -> Answer {
    let vetoes = world.gateway_vetoes(gateway);
    let asking = plain(gateway);
    let read: Answer = GatewayPlaces::default()
        .taken_under(table, &list.reach, asking, vetoes, list.listed(), now)
        .into();
    let standing = vetoes.standing_among(&list.ids, now);
    let joined: Answer = GatewayPlaces::default()
        .taken(&list.reach, asking, standing)
        .into();
    assert_eq!(read, joined, "the table answers as the join does");
    counts_hold(table);
    read
}

/// The table's counts are what its entries hold, and it stands within its
/// bound. A table of a few joins is held to its names too ([`names_hold`]).
fn counts_hold(table: &Joins) {
    let kept: usize = table.joins.values().map(|join| join.kept.len()).sum();
    let runs: usize = table.runs.values().map(|hold| hold.run.len()).sum();
    assert_eq!(table.vetoes, runs + kept, "the vetoes");
    let counted: u32 = table.runs.values().map(|hold| hold.joins).sum();
    assert_eq!(u32::try_from(table.joins.len()), Ok(counted), "the joins");
    let Most(most_joins, most_vetoes) = table.most;
    assert!(table.joins.len() <= most_joins && table.vetoes <= most_vetoes);
    if table.joins.len() <= 64 {
        names_hold(table);
    }
}

/// Each join is named once, and each hold counts the joins made under its
/// run: a run with no join is not held.
fn names_hold(table: &Joins) {
    let mut names = table.names.clone();
    names.sort_unstable();
    let mut joins: Vec<Named> = table.joins.keys().copied().collect();
    joins.sort_unstable();
    assert_eq!(names, joins, "the names");
    for (run, hold) in &table.runs {
        let under = table.joins.values().filter(|join| join.run == *run);
        assert_eq!(u32::try_from(under.count()), Ok(hold.joins), "its joins");
        assert!(hold.joins > 0, "a run with no join is not held");
    }
}

/// A join is made at the first decision under a run over a list, and read
/// by each decision after it. The table keeps a veto's two ends, never
/// whether it stands: each decision reads them at its own instant. A
/// gateway that holds no veto reads no table.
#[test]
fn a_join_is_made_once_and_read_at_each_decisions_instant() {
    let (store, ids) = fleet(6);
    let t0 = Instant::now();
    let at = |seconds: u64| t0 + Duration::from_secs(seconds);
    store.gateway_veto(ASKER, ids[1], Some(at(60)));
    store.gateway_veto(ASKER, ids[4], Some(at(60)));
    let first = List::of(&ids[..4]);
    let second = List::of(&[ids[4], ids[5], ids[1]]);
    let mut table = Joins::default();
    let world = store.snapshot();
    assert_eq!(
        asked(&mut table, &world, ASKER, &first, t0),
        held(None, &[1], &[1])
    );
    assert_eq!(table.made, 1);
    asked(&mut table, &world, ASKER, &first, t0);
    assert_eq!(table.made, 1, "the second decision reads the join");
    // Another list of the same run: a join of its own, beside the first.
    assert_eq!(
        asked(&mut table, &world, ASKER, &second, t0),
        held(None, &[0, 2], &[0, 2])
    );
    asked(&mut table, &world, ASKER, &first, t0);
    assert_eq!(table.made, 2);
    // Past the vetoes' end nothing stands, and nothing is joined again.
    assert_eq!(asked(&mut table, &world, ASKER, &first, at(61)), whole());
    assert_eq!(asked(&mut table, &world, ASKER, &second, at(61)), whole());
    assert_eq!(table.made, 2);
    // A veto whose hold ends ahead of it: held, then doubted alone.
    let written = store.gateway_veto_noted(ASKER, ids[2], Some(at(60)), Some(at(10)), false, t0);
    assert_eq!(written, VetoWrite::Written);
    let world = store.snapshot();
    assert_eq!(
        asked(&mut table, &world, ASKER, &first, t0),
        held(None, &[1, 2], &[1, 2])
    );
    assert_eq!(table.made, 3, "a new run is joined again");
    assert_eq!(
        asked(&mut table, &world, ASKER, &first, at(11)),
        held(None, &[1, 2], &[1])
    );
    assert_eq!(table.made, 3);
    // A gateway with no veto in the world reads no table. The earlier run
    // stays held for the second list's join, which was made under it.
    assert_eq!(asked(&mut table, &world, OTHER, &first, t0), whole());
    assert_eq!((table.made, table.runs.len()), (3, 2));
}

/// Over a script of veto writes by three gateways, each decision of each
/// gateway over each of three lists, at four instants, reads through one
/// thread's table what the join of that ask answers.
#[test]
fn a_script_of_writes_is_answered_as_the_join_answers_it() {
    let (store, ids) = fleet(12);
    let t0 = Instant::now();
    let at = |seconds: u64| t0 + Duration::from_secs(seconds);
    let gateways = [ASKER, OTHER, GatewayId(3)];
    let lists = [
        List::of(&ids[..5]),
        List::of(&ids[4..9]),
        List::of(&[ids[11], ids[0], ids[7], ids[9]]),
    ];
    let mut table = Joins::default();
    // A fixed sequence of draws.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = |under: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((state >> 33) % under).expect("a small draw")
    };
    let mut asks = 0_u64;
    for _ in 0..200 {
        let (gateway, worker) = (gateways[draw(3)], ids[draw(12)]);
        let until = [None, Some(at(30)), Some(at(60))][draw(3)];
        let hold = [None, Some(at(10)), until][draw(3)];
        store.gateway_veto_noted(gateway, worker, until, hold, false, t0);
        let world = store.snapshot();
        for _ in 0..4 {
            let (gateway, list) = (gateways[draw(3)], &lists[draw(3)]);
            let now = at([0, 20, 40, 70][draw(4)]);
            asked(&mut table, &world, gateway, list, now);
            asks += 1;
        }
    }
    let made = table.made;
    assert!(made > 0 && made < asks, "{made} joins for {asks} asks");
}

/// A decision in flight holds the world it took. Beside decisions under
/// the next world it is answered by its own world's run, and so are they.
#[test]
fn a_decision_under_an_older_world_is_answered_by_its_own_run() {
    let (store, ids) = fleet(3);
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let list = List::of(&ids);
    store.gateway_veto(ASKER, ids[2], until);
    store.gateway_veto(ASKER, ids[0], until);
    let older = store.snapshot();
    store.gateway_veto(ASKER, ids[0], None);
    store.gateway_veto(ASKER, ids[1], until);
    let newer = store.snapshot();
    let mut table = Joins::default();
    for (world, place) in [(&newer, 1), (&older, 0), (&newer, 1), (&newer, 1)] {
        assert_eq!(
            asked(&mut table, world, ASKER, &list, t0),
            held(None, &[place, 2], &[place, 2])
        );
    }
    assert_eq!(table.made, 3, "each change of run is joined again");
    // One join stands, the last, and the one run it was made under.
    assert_eq!((table.joins.len(), table.runs.len()), (1, 1));
}

/// A decision takes its world at its door and its list from the registry
/// later: a decision in flight across a join reads a list of a later
/// membership. Through the table it reads that list under its own world's
/// run, never under the run a later decision joined to the list.
#[test]
fn a_list_of_a_later_membership_is_read_under_the_decisions_own_run() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let row = |n: u32| {
        let key = format!("http://worker-{n}:8000");
        let stated = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: HTTP,
            ..WorkerFacts::default()
        };
        let written = objects.upsert(&store, stated, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    let engine = engine("round_robin");
    // The list the holder lends now, as a decision reads it.
    let lent = || {
        let generation = objects.registry().model_generation(MODEL);
        let generation = generation.expect("a generation");
        let list = objects.lent(&generation, Role::Single);
        let members = engine.members_of(list);
        let records = members.records(engine.standing_spec(), engine.clock());
        let reach = objects.reach(&generation, Role::Single);
        let list = List {
            ids: records.by_id().to_vec(),
            reach: ListReach::new(reach.workers().iter().copied()),
            of: Arc::clone(&generation),
        };
        (list, records.ids().to_vec())
    };
    let stalled = |listed: &[WorkerId], vetoed: &[WorkerId]| -> Vec<u32> {
        let places = (0_u32..).zip(listed);
        let stalled = places.filter(|(_, id)| vetoed.contains(id));
        stalled.map(|(place, _)| place).collect()
    };
    let (first, second) = (row(0), row(1));
    store.gateway_veto(ASKER, first, until);
    store.gateway_veto(ASKER, second, until);
    // The world a decision in flight holds, and the list of its hour.
    let older = store.snapshot();
    let (before, listed_before) = lent();
    // A worker joins, and the gateway vetoes it too.
    let third = row(2);
    store.gateway_veto(ASKER, third, until);
    let newer = store.snapshot();
    let (after, listed_after) = lent();
    assert_eq!(listed_after.len(), listed_before.len() + 1, "the joiner");
    assert!(!Arc::ptr_eq(&before.of, &after.of), "another generation");
    let mut table = Joins::default();
    // A decision under the later world joins its run to the later list.
    let all = stalled(&listed_after, &[first, second, third]);
    assert_eq!(all.len(), 3);
    assert_eq!(
        asked(&mut table, &newer, ASKER, &after, t0),
        held(None, &all, &all)
    );
    // The decision in flight reads the later list under its own run: the
    // joiner's veto is no part of its world.
    let two = stalled(&listed_after, &[first, second]);
    assert_eq!(
        asked(&mut table, &older, ASKER, &after, t0),
        held(None, &two, &two)
    );
    // And a later decision that still holds the earlier list reads it
    // under the later run.
    let two = stalled(&listed_before, &[first, second]);
    assert_eq!(
        asked(&mut table, &newer, ASKER, &before, t0),
        held(None, &two, &two)
    );
    assert_eq!((table.made, two.len()), (3, 2));
}

/// The table names a list by the address of its ids, and holds the list's
/// generation weakly beside it. Ids that stand at an address the table
/// knows, under another generation, are another list: the join is made
/// again. And while the table names a generation, no later generation
/// stands at its address.
#[test]
fn an_address_given_again_is_another_list() {
    let (store, ids) = fleet(5);
    let t0 = Instant::now();
    for id in [ids[0], ids[4]] {
        store.gateway_veto(ASKER, id, Some(t0 + Duration::from_secs(60)));
    }
    let world = store.snapshot();
    let mut table = Joins::default();
    let mut list = List::of(&[ids[0], ids[1]]);
    let address = list.ids.as_ptr();
    assert_eq!(
        asked(&mut table, &world, ASKER, &list, t0),
        held(None, &[0], &[0])
    );
    // The generation falls. Other ids are written where its ids stood, for
    // a list of another generation.
    for (id, place) in &mut list.ids {
        if *place < 2 {
            *id = ids[2 + *place as usize];
        }
    }
    list.ids.sort_unstable();
    assert_eq!(list.ids.as_ptr(), address, "the same address");
    list.of = Arc::new(Members::of(Arc::new([])));
    assert_eq!(asked(&mut table, &world, ASKER, &list, t0), whole());
    assert_eq!(table.made, 2, "joined again");
    assert_eq!(table.joins.len(), 1, "in the place of the list that fell");
    // That generation falls too. The table names it still: no generation
    // made behind its fall stands at its address.
    let fallen = Arc::as_ptr(&list.of);
    drop(list);
    let later: Vec<Arc<Members>> = (0..64)
        .map(|_| Arc::new(Members::of(Arc::new([]))))
        .collect();
    let given_again = later.iter().any(|made| ptr::eq(Arc::as_ptr(made), fallen));
    assert!(!given_again, "the table's hold keeps the address");
}

/// A list that holds no worker reads no table: no veto is on a worker of
/// it. Every empty list's ids read one address, so two empty lists of one
/// gateway would share a name, and each ask would make its join again.
#[test]
fn a_list_with_no_worker_reads_no_table() {
    let (store, ids) = fleet(2);
    let t0 = Instant::now();
    store.gateway_veto(ASKER, ids[0], Some(t0 + Duration::from_secs(60)));
    let world = store.snapshot();
    let (first, second) = (List::of(&[]), List::of(&[]));
    assert_eq!(first.ids.as_ptr(), second.ids.as_ptr(), "one address");
    let mut table = Joins::default();
    for list in [&first, &second, &first] {
        asked(&mut table, &world, ASKER, list, t0);
    }
    assert_eq!((table.made, table.joins.len()), (0, 0));
}

/// A generation that falls while the table holds a join of its list takes
/// its workers with it: the table's hold of it is weak.
#[test]
fn a_dropped_generation_keeps_no_worker_alive_through_the_table() {
    let (store, ids) = fleet(2);
    let t0 = Instant::now();
    for id in &ids {
        store.gateway_veto(ASKER, *id, Some(t0 + Duration::from_secs(60)));
    }
    let world = store.snapshot();
    let worker = ready_worker("http://worker-0:8000", MODEL);
    let mut list = List::of(&ids[..1]);
    list.of = Arc::new(Members::of(Arc::new([Arc::clone(&worker)])));
    let mut table = Joins::default();
    asked(&mut table, &world, ASKER, &list, t0);
    assert_eq!(Arc::strong_count(&worker), 2, "the generation holds it");
    let generation: Weak<Members> = Arc::downgrade(&list.of);
    drop(list);
    assert_eq!(table.joins.len(), 1, "the join stands");
    assert_eq!(Arc::strong_count(&worker), 1, "and holds no worker");
    assert!(generation.upgrade().is_none());
}

/// A veto past its end leaves the store's lists at the next leave. The
/// run of every other gateway is the same list behind that leave, at the
/// same address: a thread reads its joins of those runs and makes none
/// again.
#[test]
fn a_veto_that_ends_leaves_the_other_gateways_runs_and_joins_as_they_stood() {
    let (store, ids) = fleet(4);
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let ended = t0 + Duration::from_millis(1);
    let third = GatewayId(3);
    store.gateway_veto(ASKER, ids[0], Some(ended));
    store.gateway_veto(OTHER, ids[1], until);
    store.gateway_veto(third, ids[2], until);
    store.gateway_veto(third, ids[0], until);
    let list = List::of(&ids[..3]);
    let mut table = Joins::default();
    let before = store.snapshot();
    assert_eq!(
        asked(&mut table, &before, OTHER, &list, t0),
        held(None, &[1], &[1])
    );
    assert_eq!(
        asked(&mut table, &before, third, &list, t0),
        held(None, &[0, 2], &[0, 2])
    );
    let made = table.made;
    while Instant::now() <= ended {
        std::thread::yield_now();
    }
    // A worker no gateway vetoes leaves: the ended veto goes with it.
    let revision = store.row(ids[3]).expect("the row").revision;
    store.remove(ids[3], revision).expect("removed");
    let after = store.snapshot();
    assert!(after.gateway_vetoes(ASKER).is_none(), "the ended veto left");
    for gateway in [OTHER, third] {
        let (was, is) = (
            before.gateway_vetoes(gateway),
            after.gateway_vetoes(gateway),
        );
        assert_eq!(was.address(), is.address(), "the same run");
        asked(&mut table, &after, gateway, &list, t0);
    }
    assert_eq!(table.made, made, "read, not made again");
}

/// At its bound of joins the table holds every one of them, and each is
/// read. One more is made, kept, and lets one other go: the table turns
/// over by a join, never whole. A round of asks one past the bound makes
/// a few joins, never a join an ask: the join that goes is not the one
/// the round comes to next.
#[test]
fn at_its_bound_the_table_reads_every_join_and_one_more_lets_one_go() {
    let (store, ids) = fleet(3);
    let t0 = Instant::now();
    for id in [ids[0], ids[2]] {
        store.gateway_veto(ASKER, id, Some(t0 + Duration::from_secs(60)));
    }
    let world = store.snapshot();
    // One list over the bound, each of a generation of its own.
    let lists: Vec<List> = (0..=JOINS).map(|n| List::of(&ids[..1 + n % 2])).collect();
    let (within, past) = lists.split_at(JOINS);
    let mut table = Joins::default();
    let joins = u64::try_from(JOINS).expect("the bound");
    for round in 0..2 {
        for list in within {
            asked(&mut table, &world, ASKER, list, t0);
        }
        assert_eq!(table.made, joins, "round {round}");
    }
    assert_eq!(table.joins.len(), JOINS);
    for _ in 0..2 {
        assert_eq!(
            asked(&mut table, &world, ASKER, &past[0], t0),
            held(None, &[0], &[0])
        );
        assert_eq!((table.made, table.joins.len()), (joins + 1, JOINS));
    }
    // Rounds over them all, one past the bound: the one that went is
    // joined again, and the table stays at its bound.
    for _ in 0..3 {
        let made = table.made;
        for list in &lists {
            asked(&mut table, &world, ASKER, list, t0);
        }
        let again = table.made - made;
        assert!((1..64).contains(&again), "{again} joins in a round");
        assert_eq!(table.joins.len(), JOINS);
    }
    names_hold(&table);
}

/// The table counts the vetoes it holds, in the runs it holds and in its
/// joins. A join past that bound lets one other go first. A join that
/// finds no room behind that is answered and not kept, and its next
/// decision lets one more go. The table does not ask whether a join could
/// ever fit: under its own bound every one does, for a run and its join
/// hold 8,192 vetoes at the most. Here, under a bound of eight, a run of
/// nine is joined at each decision and never kept.
#[test]
fn past_its_vetoes_the_table_lets_a_join_go_or_keeps_none() {
    let (store, ids) = fleet(12);
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let (third, fourth, wide) = (GatewayId(3), GatewayId(4), GatewayId(5));
    for (gateway, vetoes) in [(ASKER, 3), (OTHER, 3), (third, 3), (fourth, 4), (wide, 9)] {
        for id in &ids[..vetoes] {
            store.gateway_veto(gateway, *id, until);
        }
    }
    let world = store.snapshot();
    let (vetoed, free) = (List::of(&ids[..3]), List::of(&ids[9..]));
    let four = List::of(&ids[..4]);
    let all = held(None, &[0, 1, 2], &[0, 1, 2]);
    // At most eight vetoes: a run of three and a join that keeps three.
    let mut table = Joins {
        most: Most(64, 8),
        ..Joins::default()
    };
    let counts = |table: &Joins| (table.joins.len(), table.vetoes);
    assert_eq!(asked(&mut table, &world, ASKER, &vetoed, t0), all);
    assert_eq!(counts(&table), (1, 6));
    // One more run of three is past the bound: the first join goes, and
    // its run with it.
    assert_eq!(asked(&mut table, &world, OTHER, &free, t0), whole());
    assert_eq!(counts(&table), (1, 3));
    assert_eq!(table.runs.len(), 1);
    // A third run of three fits beside it, and both are read.
    assert_eq!(asked(&mut table, &world, third, &free, t0), whole());
    assert_eq!(counts(&table), (2, 6));
    let made = table.made;
    asked(&mut table, &world, OTHER, &free, t0);
    asked(&mut table, &world, third, &free, t0);
    assert_eq!(table.made, made);
    // A run of four whose join keeps four fills the bound alone. One
    // eviction leaves no room for it: it is answered and not kept. Its
    // next decision lets the other join go, and it is kept.
    let every = held(None, &[0, 1, 2, 3], &[0, 1, 2, 3]);
    assert_eq!(asked(&mut table, &world, fourth, &four, t0), every);
    assert_eq!(counts(&table), (1, 3));
    assert_eq!(asked(&mut table, &world, fourth, &four, t0), every);
    assert_eq!(counts(&table), (1, 8));
    assert_eq!(table.made, made + 2);
    asked(&mut table, &world, fourth, &four, t0);
    assert_eq!(table.made, made + 2, "and read from there on");
    // A run of nine is past this bound alone: joined at each decision and
    // never kept.
    for _ in 0..2 {
        assert_eq!(asked(&mut table, &world, wide, &vetoed, t0), all);
    }
    assert_eq!(table.made, made + 4);
    assert_eq!(counts(&table), (0, 0));
}

/// A gateway's run that moves under its joins: each join is written
/// where its name stood, and the old run goes with the last join made
/// under it. The table grows by no join, and holds no run without one.
#[test]
fn a_new_run_takes_the_place_of_the_old_under_each_name() {
    let (store, ids) = fleet(6);
    let t0 = Instant::now();
    let at = |seconds: u64| Some(t0 + Duration::from_secs(seconds));
    let lists = [
        List::of(&ids[..2]),
        List::of(&ids[2..4]),
        List::of(&ids[..4]),
    ];
    for id in &ids[..5] {
        store.gateway_veto(ASKER, *id, at(60));
    }
    let mut table = Joins::default();
    let mut made = 0;
    for round in 0..4_u64 {
        // One veto's end moves: another run of the same vetoes.
        store.gateway_veto(ASKER, ids[4], at(120 + round));
        let world = store.snapshot();
        for _ in 0..2 {
            for list in &lists {
                asked(&mut table, &world, ASKER, list, t0);
            }
        }
        made += 3;
        assert_eq!(table.made, made, "round {round}");
        // Five vetoes of the one run, and two, two and four in its joins.
        assert_eq!((table.runs.len(), table.vetoes), (1, 5 + 2 + 2 + 4));
        assert_eq!(table.joins.len(), 3);
    }
    // A join made under an earlier run is read by no decision under a
    // later one: one list asked under the next run leaves the two others
    // as they stood, under their run, and each is made again at its next
    // ask. The earlier run goes with the last of them.
    store.gateway_veto(ASKER, ids[5], at(60));
    let world = store.snapshot();
    asked(&mut table, &world, ASKER, &lists[0], t0);
    assert_eq!((table.made, table.joins.len()), (made + 1, 3));
    assert_eq!((table.runs.len(), table.vetoes), (2, 5 + 6 + 2 + 2 + 4));
    for list in &lists {
        asked(&mut table, &world, ASKER, list, t0);
    }
    assert_eq!((table.made, table.joins.len()), (made + 3, 3));
    assert_eq!((table.runs.len(), table.vetoes), (1, 6 + 2 + 2 + 4));
}

/// What the table's bound states of its bytes: an entry a run, an entry
/// and a name a join, under 1 MiB at the bound, and the value of a
/// generation, which a join's weak hold keeps in memory once the
/// generation fell.
#[test]
fn an_entry_and_a_fallen_generation_weigh_what_the_bound_states() {
    let (hold, join) = (size_of::<(usize, Hold)>(), size_of::<(Named, Join)>());
    assert!(hold <= 40 && join <= 48, "{hold} and {join}");
    // A table of 4,096 entries stands in 8,192 places, a byte beside each:
    // a run a join at the most.
    let entries = 2 * JOINS * (hold + 1 + join + 1) + JOINS * size_of::<Named>();
    assert!(entries < 1 << 20, "the entries: {entries}");
    // Each join may name a generation of its own that fell: its weak hold
    // keeps the allocation, the two counts and the value. Where the build
    // follows a controller too, each of the value's four cells keeps two
    // words for its list's places. The cell of the generation's hash ring
    // is two words more: the generations then weigh the bound's 3 MiB and
    // 64 KiB to the byte.
    let fallen = JOINS * (2 * size_of::<usize>() + size_of::<Members>());
    let bound = (3 << 20) + (64 << 10);
    assert!(fallen <= bound, "the fallen generations: {fallen}");
}
