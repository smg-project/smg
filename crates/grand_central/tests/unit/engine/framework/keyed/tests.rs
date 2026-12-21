//! Compare keyed picks with whole decisions, including trace scores and session state.
//! Count row reads separately from lookups by worker ID.

use std::{
    cell::{Cell, RefCell},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

use super::{
    super::{
        Binding, Engine, Filter, Marks, Picker, Plan, Profile, Scorer, TieBand, WeightedScorer,
    },
    PoolRows,
};
use crate::{
    document::spec::{
        AppliedSpec, Assignment, Needs, OverloadSpec, PolicySpec, Recovery, RulePlaced,
    },
    engine::{
        decision::{Decision, Overlap, Targets, MAX_TARGETS},
        sticky_sessions::{SessionRule, SessionVerdict},
        view::{
            AffinityFacts, Candidate, Constraints, Health, Identity, PoolFacts, RequestFacts,
            Session, WorkerId,
        },
        Scratch, DRAW_BOUND,
    },
    policies::consistent_hashing::{tests::InOrder, ConsistentHash, Ring, WalkStep},
    stages::{filters::Healthy, lifecycle::Lifecycle, pickers::Best},
    tracking::lease::{Lease, Membership, Side},
    Draw,
};

struct Listed<'a> {
    rows: &'a [Candidate],
    read: Cell<u32>,
}

impl<'a> Listed<'a> {
    fn of(rows: &'a [Candidate]) -> Self {
        Self {
            rows,
            read: Cell::new(0),
        }
    }

    fn read(&self) -> u32 {
        self.read.take()
    }
}

impl PoolRows for Listed<'_> {
    fn len(&self) -> usize {
        self.rows.len()
    }

    fn read(&self, place: u32) -> Option<Candidate> {
        self.read.set(self.read.get() + 1);
        self.rows.get(place as usize).copied()
    }

    fn place_of(&self, id: WorkerId) -> Option<u32> {
        let at = self.rows.iter().position(|row| row.id == id)?;
        Some(at as u32)
    }

    fn generation(&self) -> u64 {
        1
    }
}

fn pool(count: u32, shape: u64, down: usize, over: usize) -> Vec<Candidate> {
    let mut draw = Draw::new(shape);
    (0..count)
        .map(|position| {
            let id = draw.next_u64() | 1;
            Candidate {
                position,
                id: WorkerId(id),
                key: id as u32,
                health: Health {
                    healthy: down == 0 || draw.below(down) != 0,
                    overloaded: over != 0 && draw.below(over) == 0,
                    ..Health::default()
                },
                in_flight: draw.below(4) as u32,
                has_capacity: true,
                has_room: true,
                ..Candidate::default()
            }
        })
        .collect()
}

fn ringed(rows: &mut [Candidate], shape: u64) -> InOrder {
    let mut order: Vec<String> = rows
        .iter_mut()
        .map(|row| {
            let address = format!("w{}", row.position);
            row.id = WorkerId::from_address(&address);
            address
        })
        .collect();
    let mut draw = Draw::new(shape ^ 0x0a11);
    for at in (1..order.len()).rev() {
        order.swap(at, draw.below(at + 1));
    }
    InOrder(order)
}

fn stock(name: &str) -> AppliedSpec {
    let document = PolicySpec::preset(name).expect("a preset");
    AppliedSpec::validate(&document).expect("a preset validates")
}

fn shedding_ring() -> AppliedSpec {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    AppliedSpec::validate(&document).expect("the document validates")
}

#[derive(Debug)]
struct Ready;

impl Filter for Ready {
    fn name(&self) -> &'static str {
        "ready"
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        row.health.healthy && !facts.tried.contains(&row.id)
    }
}

fn hand_built_ring(weight: f32) -> Engine {
    let profile = Profile {
        name: "ring".into(),
        filters: vec![Box::new(Ready)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None)),
            weight,
        }],
        picker: Box::new(Best),
    };
    Engine::new(vec![profile], vec![single(None)], 1, Needs::default())
}

fn single(sessions: Option<SessionRule>) -> Binding {
    Binding {
        model: "*".into(),
        plan: Plan::Single,
        profile: 0,
        decode_profile: None,
        shadow: None,
        decode_shadow: None,
        sessions,
    }
}

fn facts_of(pool: &[Candidate]) -> PoolFacts<'static> {
    PoolFacts {
        pool_size: pool.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    }
}

type Answer = (Vec<(u32, WorkerId)>, SessionVerdict, u8, u16, Overlap);

fn answer(decision: &Decision) -> Option<Answer> {
    let pick = decision.pick()?;
    let targets = pick
        .targets
        .iter()
        .map(|target| (target.position, target.id))
        .collect();
    Some((
        targets,
        pick.session_verdict,
        pick.trace.lifted as u8,
        pick.trace.profile,
        pick.overlap(),
    ))
}

fn best(decision: &Decision) -> Vec<(WorkerId, u32)> {
    let trace = decision.trace();
    trace.top[..usize::from(trace.top_len)]
        .iter()
        .map(|&(id, score)| (id, score.to_bits()))
        .collect()
}

#[test]
fn a_rings_walk_over_rows_read_one_at_a_time_is_the_whole_decisions_answer() {
    let (stock_ring, shedding) = (stock("consistent_hashing"), shedding_ring());
    let engines: [(&Engine, &str); 3] = [
        (stock_ring.engine(), "stock"),
        (shedding.engine(), "shedding"),
        (&hand_built_ring(41.0), "by hand"),
    ];
    for (engine, name) in engines {
        let (mut decided, mut asked) = (0, 0);
        for (count, shape, down, over) in [
            (1, 1, 0, 0),
            (2, 2, 3, 0),
            (5, 3, 4, 3),
            (8, 4, 7, 4),
            (64, 5, 7, 4),
            (64, 6, 2, 2),
            (64, 7, 0, 1),
            (200, 8, 9, 5),
        ] {
            let mut rows = pool(count, shape, down, over);
            let ring = ringed(&mut rows, shape);
            let listed = Listed::of(&rows);
            let pool_facts = facts_of(&rows);
            let mut draw = Draw::new(shape ^ 0x5eed);
            let mut scratch = Scratch::new();
            for turn in 0..400_u64 {
                let key = draw.next_u64() | 1;
                let tried: Vec<WorkerId> = (0..turn % 3)
                    .map(|_| rows[draw.below(rows.len())].id)
                    .collect();
                let excluded = [rows[draw.below(rows.len())].id];
                let stalled = [draw.below(rows.len()) as u32];
                let cx = Constraints {
                    excluded: if turn % 5 == 0 { &excluded } else { &[] },
                    stalled: if turn % 7 == 0 { &stalled } else { &[] },
                    ..Constraints::default()
                };
                let at = [key];
                let facts = RequestFacts {
                    model: "m",
                    session_key: if turn % 4 == 3 {
                        Identity::NONE
                    } else {
                        Identity::hashed(key)
                    },
                    client_key: if turn % 4 >= 2 { key ^ 1 } else { 0 },
                    tried: &tried,
                    seed: turn,
                    ring: Some(&ring),
                    ring_positions: &at,
                    ..RequestFacts::default()
                };
                listed.read();
                let keyed = engine.decide_keyed(&facts, &listed, &cx);
                let read = listed.read();
                let whole = engine.decide(&facts, &pool_facts, &rows, &cx, &mut scratch);
                asked += 1;
                if let Some(keyed) = keyed {
                    assert_eq!(
                        answer(&keyed),
                        answer(&whole),
                        "{name}, turn {turn} over {count} rows"
                    );
                    assert_eq!(best(&keyed), best(&whole), "{name}, turn {turn}: best");
                    assert!(keyed.pick().is_some(), "nothing is shed here");
                    assert!(read < (MAX_TARGETS as u32) + DRAW_BOUND, "{read} rows read");
                    assert_eq!(keyed.trace().survivors.get(), None, "no survivor counted");
                    decided += 1;
                }
                let unlent = RequestFacts {
                    ring: None,
                    ..facts
                };
                assert!(engine.decide_keyed(&unlent, &listed, &cx).is_none());
                assert_eq!(listed.read(), 0, "{name}: a row read with no ring lent");
                // Only the whole decision initializes its candidate set from the host's places.
                let places = [(turn % u64::from(count)) as u32];
                let held = Constraints {
                    places: Some(&places),
                    ..cx
                };
                assert!(engine.decide_keyed(&facts, &listed, &held).is_none());
                assert_eq!(listed.read(), 0, "{name}: a row read by its place");
            }
        }
        assert!(
            decided * 2 > asked,
            "{name}: {decided} of {asked} decided by the walk"
        );
    }
}

#[test]
fn a_walk_for_a_caller_that_reads_one_target_hands_out_the_first_alone() {
    let (stock_ring, shedding) = (stock("consistent_hashing"), shedding_ring());
    let engines: [(&Engine, &str); 3] = [
        (stock_ring.engine(), "stock"),
        (shedding.engine(), "shedding"),
        (&hand_built_ring(41.0), "by hand"),
    ];
    for (engine, name) in engines {
        let (mut alone, mut by_one_row, mut by_four) = (0, 0, 0);
        for (count, shape, down, over) in [
            (1, 1, 0, 0),
            (2, 2, 3, 0),
            (5, 3, 4, 3),
            (8, 4, 7, 4),
            (64, 5, 7, 4),
            (64, 6, 2, 2),
            (64, 7, 0, 1),
            (200, 8, 9, 5),
        ] {
            let mut rows = pool(count, shape, down, over);
            let ring = ringed(&mut rows, shape);
            let listed = Listed::of(&rows);
            let pool_facts = facts_of(&rows);
            let mut draw = Draw::new(shape ^ 0x5eed);
            let mut scratch = Scratch::new();
            for turn in 0..200_u64 {
                let key = draw.next_u64() | 1;
                let at = [key];
                let facts = RequestFacts {
                    model: "m",
                    session_key: Identity::hashed(key),
                    seed: turn,
                    ring: Some(&ring),
                    ring_positions: &at,
                    ..RequestFacts::default()
                };
                let cx = Constraints::default();
                let said = format!("{name}, turn {turn} over {count} rows");
                listed.read();
                let four = engine.decide_keyed(&facts, &listed, &cx);
                let read_by_four = listed.read();
                let first = engine.decide_keyed_among(&facts, &listed, &cx, None, true, || true);
                let read = listed.read();
                let whole = engine.decide(&facts, &pool_facts, &rows, &cx, &mut scratch);
                if let Some(four) = &four {
                    assert_eq!(answer(four), answer(&whole), "{said}: four");
                    by_four += usize::from(four.pick().is_some_and(|pick| pick.targets.len() > 1));
                    let owner = &rows[places_of(four)[0] as usize];
                    let beside = name == "stock" && owner.health.overloaded;
                    assert!(
                        first.is_some() || beside,
                        "{said}: the walk of four decided"
                    );
                    assert!(read <= read_by_four || beside, "{said}: {read} rows read");
                }
                let Some(first) = first else { continue };
                let (targets, verdict, lifted, profile, overlap) =
                    answer(&whole).expect("nothing is shed here");
                let one = (targets[..1].to_vec(), verdict, lifted, profile, overlap);
                assert_eq!(answer(&first), Some(one), "{said}");
                assert_eq!(best(&first), best(&whole)[..1], "{said}: best");
                alone += 1;
                by_one_row += usize::from(read == 1);
            }
        }
        assert!(by_four > 0, "{name}: no decision of four targets");
        assert!(
            by_one_row * 2 > alone,
            "{name}: {by_one_row} of {alone} read one row"
        );
    }
}

struct Found<'a> {
    listed: Listed<'a>,
    found: Cell<u32>,
}

impl<'a> Found<'a> {
    fn of(rows: &'a [Candidate]) -> Self {
        Self {
            listed: Listed::of(rows),
            found: Cell::new(0),
        }
    }

    fn asked(&self) -> (u32, u32) {
        (self.found.take(), self.listed.read())
    }
}

impl PoolRows for Found<'_> {
    fn len(&self) -> usize {
        self.listed.len()
    }

    fn read(&self, place: u32) -> Option<Candidate> {
        PoolRows::read(&self.listed, place)
    }

    fn place_of(&self, id: WorkerId) -> Option<u32> {
        self.found.set(self.found.get() + 1);
        self.listed.place_of(id)
    }

    fn generation(&self) -> u64 {
        self.listed.generation()
    }
}

fn named(count: u32, places: &[u32]) -> (Vec<Candidate>, InOrder) {
    let mut rows = pool(count, 71, 0, 0);
    for row in &mut rows {
        row.id = WorkerId::from_address(&format!("w{}", row.position));
    }
    let ring = InOrder(places.iter().map(|place| format!("w{place}")).collect());
    (rows, ring)
}

fn at_first(ring: &InOrder) -> RequestFacts<'_> {
    RequestFacts {
        model: "m",
        session_key: Identity::hashed(9),
        ring: Some(ring),
        ring_positions: &[0],
        ..RequestFacts::default()
    }
}

fn places_of(decision: &Decision) -> Vec<u32> {
    let pick = decision.pick().expect("a pick");
    pick.targets.iter().map(|target| target.position).collect()
}

#[test]
fn a_walk_for_one_target_finds_one_place_where_the_rings_first_worker_is_kept() {
    let (rows, ring) = named(16, &(0..16).collect::<Vec<u32>>());
    let found = Found::of(&rows);
    let facts = at_first(&ring);
    let cx = Constraints::default();
    for (engine, name) in [
        (stock("consistent_hashing").engine(), "stock"),
        (&hand_built_ring(1.0), "by hand"),
    ] {
        let four = engine.decide_keyed(&facts, &found, &cx).expect("four");
        assert_eq!(places_of(&four), [0, 1, 2, 3], "{name}");
        assert_eq!(found.asked(), (4, 4), "{name}: the walk of four");
        let first = engine
            .decide_keyed_among(&facts, &found, &cx, None, true, || true)
            .expect("the first alone");
        assert_eq!(places_of(&first), [0], "{name}");
        assert_eq!(found.asked(), (1, 1), "{name}: the walk for one target");
    }
}

#[test]
fn rows_refused_behind_the_first_row_kept_end_no_walk_for_one_target() {
    let (mut rows, ring) = named(16, &(0..16).collect::<Vec<u32>>());
    for row in &mut rows[1..9] {
        row.health.healthy = false;
    }
    let listed = Listed::of(&rows);
    let facts = at_first(&ring);
    let cx = Constraints::default();
    for (engine, name) in [
        (stock("consistent_hashing").engine(), "stock"),
        (&hand_built_ring(1.0), "by hand"),
    ] {
        let first = engine
            .decide_keyed_among(&facts, &listed, &cx, None, true, || true)
            .expect("the first alone");
        assert_eq!(places_of(&first), [0], "{name}");
        assert_eq!(listed.read(), 1, "{name}: rows read for one target");
        assert_eq!(first.trace().survivors.get(), None, "{name}");
        let whole = engine.decide(&facts, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
        assert_eq!(places_of(&whole)[0], 0, "{name}: the whole decision");
        assert!(
            engine.decide_keyed(&facts, &listed, &cx).is_none(),
            "{name}"
        );
        assert_eq!(listed.read(), DRAW_BOUND + 1, "{name}: rows read for four");
    }
}

#[test]
fn a_walk_for_one_target_decides_on_a_ring_that_runs_out_behind_its_first_row() {
    let (rows, ring) = named(8, &[3, 5]);
    let listed = Listed::of(&rows);
    let facts = at_first(&ring);
    let cx = Constraints::default();
    for (engine, name) in [
        (stock("consistent_hashing").engine(), "stock"),
        (&hand_built_ring(1.0), "by hand"),
    ] {
        let whole = engine.decide(&facts, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
        assert_eq!(places_of(&whole)[..2], [3, 5], "{name}: the whole decision");
        assert_eq!(whole.trace().survivors.get(), Some(8), "{name}");
        assert!(
            engine.decide_keyed(&facts, &listed, &cx).is_none(),
            "{name}"
        );
        assert_eq!(listed.read(), 2, "{name}: rows read for four");
        let first = engine
            .decide_keyed_among(&facts, &listed, &cx, None, true, || true)
            .expect("the walk for one target decides");
        assert_eq!(places_of(&first), [3], "{name}");
        assert_eq!(listed.read(), 1, "{name}: rows read for one target");
        assert_eq!(first.trace().survivors.get(), None, "{name}");
        assert_eq!(best(&first), best(&whole)[..1], "{name}: best");
    }
}

#[test]
fn a_kept_keys_walk_for_one_target_reads_the_places_beside_its_worker_for_the_veto() {
    let (mut rows, ring) = named(16, &(0..16).collect::<Vec<u32>>());
    rows[0].health.healthy = false;
    rows[1].health.overloaded = true;
    let document = stock("consistent_hashing");
    let engine = document.engine();
    let facts = at_first(&ring);
    let cx = Constraints::default();
    {
        let found = Found::of(&rows);
        let first = engine
            .decide_keyed_among(&facts, &found, &cx, None, true, || true)
            .expect("the first alone");
        assert_eq!(places_of(&first), [1], "the key keeps its worker");
        assert_eq!(found.asked(), (2, 3), "places found, rows read");
        let whole = engine.decide(&facts, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
        assert_eq!(answer(&first).map(|said| said.2), Some(0), "no mark");
        assert_eq!(places_of(&whole)[0], 1, "the whole decision");
        assert_eq!(answer(&whole).map(|said| said.2), Some(0));
    }
    for row in &mut rows[2..] {
        row.health.overloaded = true;
    }
    let found = Found::of(&rows);
    let first = engine.decide_keyed_among(&facts, &found, &cx, None, true, || true);
    assert!(first.is_none(), "the whole decision's, for its mark");
    assert_eq!(found.asked(), (2, 2 + 3), "places found, rows read");
}

struct Traced<'a> {
    listed: Listed<'a>,
    places: RefCell<Vec<u32>>,
}

impl<'a> Traced<'a> {
    fn of(rows: &'a [Candidate]) -> Self {
        Self {
            listed: Listed::of(rows),
            places: RefCell::new(Vec::new()),
        }
    }

    fn read(&self) -> Vec<u32> {
        self.places.take()
    }
}

impl PoolRows for Traced<'_> {
    fn len(&self) -> usize {
        self.listed.len()
    }

    fn read(&self, place: u32) -> Option<Candidate> {
        self.places.borrow_mut().push(place);
        PoolRows::read(&self.listed, place)
    }

    fn place_of(&self, id: WorkerId) -> Option<u32> {
        self.listed.place_of(id)
    }

    fn generation(&self) -> u64 {
        self.listed.generation()
    }
}

#[test]
fn the_read_beside_a_kept_keys_worker_reads_each_place_once_round_the_lists_end() {
    let document = stock("consistent_hashing");
    let engine = document.engine();
    let cx = Constraints::default();
    let pools: [(u32, u32, &[u32]); 4] = [
        (1, 0, &[]),
        (2, 1, &[0]),
        (3, 1, &[2, 0]),
        (5, 3, &[4, 0, 1]),
    ];
    for (count, owner, beside) in pools {
        let (mut rows, ring) = named(count, &[owner]);
        for row in &mut rows {
            row.health.overloaded = true;
        }
        let facts = at_first(&ring);
        let reads: Vec<u32> = [owner].iter().chain(beside).copied().collect();
        {
            let traced = Traced::of(&rows);
            let first = engine.decide_keyed_among(&facts, &traced, &cx, None, true, || true);
            assert!(first.is_none(), "{count} rows: the whole decision's");
            assert_eq!(traced.read(), reads, "{count} rows: places read");
        }
        let Some(&last) = beside.last() else { continue };
        rows[last as usize].health.overloaded = false;
        let traced = Traced::of(&rows);
        let first = engine
            .decide_keyed_among(&facts, &traced, &cx, None, true, || true)
            .expect("a place beside the worker stands");
        assert_eq!(places_of(&first), [owner], "{count} rows");
        assert_eq!(answer(&first).map(|said| said.2), Some(0), "{count} rows");
        assert_eq!(traced.read(), reads, "{count} rows: places read");
    }
}

/// A refused place counts toward the three if probed again as a neighbour.
/// Such rereads can make one target cost more reads than four.
#[test]
fn a_place_the_walk_refused_counts_among_the_places_beside_a_kept_keys_worker() {
    let (mut rows, ring) = named(8, &[3, 2]);
    for row in &mut rows {
        row.health.overloaded = true;
    }
    rows[3].health.healthy = false;
    let document = stock("consistent_hashing");
    let engine = document.engine();
    let facts = at_first(&ring);
    let cx = Constraints::default();
    let traced = Traced::of(&rows);
    let first = engine.decide_keyed_among(&facts, &traced, &cx, None, true, || true);
    assert!(first.is_none(), "no place beside the worker stands");
    assert_eq!(traced.read(), [3, 2, 3, 4, 5], "the walk, then the three");
    rows[5].health.overloaded = false;
    let traced = Traced::of(&rows);
    let first = engine
        .decide_keyed_among(&facts, &traced, &cx, None, true, || true)
        .expect("the place read last stands");
    assert_eq!(places_of(&first), [2]);
    assert_eq!(answer(&first).map(|said| said.2), Some(0), "no mark");
    assert_eq!(traced.read(), [3, 2, 3, 4, 5], "the walk, then the three");
    let (mut rows, ring) = named(4, &[1, 2, 0, 3]);
    rows[1].health.healthy = false;
    rows[2].health.healthy = false;
    rows[0].health.overloaded = true;
    let facts = at_first(&ring);
    let traced = Traced::of(&rows);
    let first = engine
        .decide_keyed_among(&facts, &traced, &cx, None, true, || true)
        .expect("the worker at place 3 stands");
    assert_eq!(places_of(&first), [0]);
    assert_eq!(answer(&first).map(|said| said.2), Some(0), "no mark");
    assert_eq!(traced.read(), [1, 2, 0, 1, 2, 3], "two places twice");
    let four = engine
        .decide_keyed(&facts, &traced, &cx)
        .expect("the ring's rows decide");
    assert_eq!(places_of(&four), [0, 3]);
    assert_eq!(traced.read(), [1, 2, 0, 3], "each row once");
}

fn neighbours_in_trouble() -> (Vec<Candidate>, InOrder) {
    let (mut rows, ring) = named(8, &[2, 6, 7, 0, 1, 3, 4, 5]);
    rows[3].health.healthy = false;
    for place in [2, 4, 5] {
        rows[place].health.overloaded = true;
    }
    (rows, ring)
}

fn ring_in_trouble() -> (Vec<Candidate>, InOrder) {
    let (mut rows, ring) = named(8, &[2, 5, 6, 7, 3, 4, 0, 1]);
    for place in [2, 5, 6, 7] {
        rows[place].health.overloaded = true;
    }
    (rows, ring)
}

#[test]
fn three_neighbours_in_trouble_leave_a_kept_key_to_the_whole_decision() {
    let (rows, ring) = neighbours_in_trouble();
    let document = stock("consistent_hashing");
    let engine = document.engine();
    let facts = at_first(&ring);
    let cx = Constraints::default();
    let whole = engine.decide(&facts, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
    assert_eq!(places_of(&whole)[0], 2, "the key keeps its worker");
    assert_eq!(
        answer(&whole).map(|said| said.2),
        Some(0),
        "a worker stands"
    );
    assert_eq!(whole.trace().survivors.get(), Some(7), "survivors counted");
    let traced = Traced::of(&rows);
    let first = engine.decide_keyed_among(&facts, &traced, &cx, None, true, || true);
    let walked = first
        .as_ref()
        .map(|walk| (places_of(walk), answer(walk).map(|said| said.2)));
    assert_eq!(walked, None, "three neighbours say nothing of the veto");
    assert_eq!(traced.read(), [2, 3, 4, 5], "the worker and its neighbours");
}

#[test]
fn a_neighbour_under_its_thresholds_decides_a_kept_key_by_the_walk() {
    let (rows, ring) = ring_in_trouble();
    let document = stock("consistent_hashing");
    let engine = document.engine();
    let facts = at_first(&ring);
    let cx = Constraints::default();
    let whole = engine.decide(&facts, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
    assert_eq!(places_of(&whole)[0], 2, "the key keeps its worker");
    assert_eq!(
        answer(&whole).map(|said| said.2),
        Some(0),
        "a worker stands"
    );
    assert_eq!(whole.trace().survivors.get(), Some(8), "survivors counted");
    let traced = Traced::of(&rows);
    let first = engine
        .decide_keyed_among(&facts, &traced, &cx, None, true, || true)
        .expect("the neighbour says the veto's word");
    assert_eq!(places_of(&first), [2], "the same first target");
    assert_eq!(answer(&first).map(|said| said.2), Some(0), "the same mark");
    assert_eq!(traced.read(), [2, 3], "the worker and one neighbour");
    assert_eq!(first.trace().survivors.get(), None, "no survivor counted");
}

#[test]
fn a_caller_of_every_target_reads_no_place_beside_a_kept_keys_worker() {
    let document = stock("consistent_hashing");
    let engine = document.engine();
    let cx = Constraints::default();
    {
        let (rows, ring) = neighbours_in_trouble();
        let facts = at_first(&ring);
        let traced = Traced::of(&rows);
        let four = engine
            .decide_keyed(&facts, &traced, &cx)
            .expect("a row of the walk stands");
        assert_eq!(places_of(&four), [2, 6, 7, 0]);
        assert_eq!(traced.read(), [2, 6, 7, 0], "the ring's rows alone");
        let whole = engine.decide(&facts, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
        assert_eq!(answer(&four), answer(&whole), "the whole decision's answer");
    }
    let (rows, ring) = ring_in_trouble();
    let facts = at_first(&ring);
    let traced = Traced::of(&rows);
    assert!(
        engine.decide_keyed(&facts, &traced, &cx).is_none(),
        "no row of the walk stands"
    );
    assert_eq!(traced.read(), [2, 5, 6, 7], "the ring's rows alone");
}

#[derive(Debug, Default)]
struct FirstFour {
    asked: Arc<AtomicU32>,
}

impl Lifecycle for FirstFour {}

impl Scorer for FirstFour {
    fn name(&self) -> &'static str {
        "first-four"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }

    fn owns(&self) -> bool {
        true
    }

    fn own_by_place(
        &self,
        _: &RequestFacts<'_>,
        _: usize,
        _: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        let mut kept = 0;
        for place in 0..MAX_TARGETS as u32 {
            self.asked.fetch_add(1, Ordering::Relaxed);
            kept += usize::from(keep(place));
        }
        kept
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: true,
            ..Needs::default()
        }
    }
}

#[test]
fn a_scorer_that_writes_the_walk_with_no_bound_alone_is_walked_as_it_was() {
    let (rows, ring) = named(16, &(0..16).collect::<Vec<u32>>());
    let listed = Listed::of(&rows);
    let facts = at_first(&ring);
    let cx = Constraints::default();
    let asked = Arc::new(AtomicU32::new(0));
    let stage = FirstFour {
        asked: Arc::clone(&asked),
    };
    let profile = profile_of("first-four", Box::new(stage));
    let engine = Engine::new(vec![profile], vec![single(None)], 1, Needs::default());
    let first = engine
        .decide_keyed_among(&facts, &listed, &cx, None, true, || true)
        .expect("the first alone");
    assert_eq!(places_of(&first), [0]);
    let counts = (asked.swap(0, Ordering::Relaxed), listed.read());
    assert_eq!(counts, (4, 1), "one target");
    let four = engine.decide_keyed(&facts, &listed, &cx).expect("four");
    assert_eq!(places_of(&four), [0, 1, 2, 3]);
    let counts = (asked.swap(0, Ordering::Relaxed), listed.read());
    assert_eq!(counts, (4, 4), "four targets");
}

/// Both engines see the same requests and dispatches, a keyed miss falling back to the whole
/// decision, so final pins and expiry times must agree. A keyed lookup can renew a pin even during
/// a total outage.
fn pins_followed(whole: &Engine, keyed: &Engine, capped: bool) -> (u32, u32) {
    let mut rows = pool(16, 31, 0, 0);
    let mut draw = Draw::new(33);
    let keys: Vec<u64> = (0..40).map(|_| draw.next_u64() | 1).collect();
    let (mut scratch, mut keyed_scratch) = (Scratch::new(), Scratch::new());
    let (mut followed, mut asked) = (0, 0);
    let mut now = 1_000_000;
    for turn in 0..3_000_u64 {
        now += if turn % 211 == 210 {
            // Past the manual preset's 4 h idle time and its sweep, so pins expire.
            15_000_000_000
        } else {
            1_000_000 * draw.below(90) as u64
        };
        let flipped = draw.below(rows.len());
        rows[flipped].health.healthy = draw.below(4) != 0;
        rows[flipped].health.overloaded = draw.below(5) == 0;
        let outage = (1_200..1_240).contains(&turn);
        let seen: Vec<Candidate> = rows
            .iter()
            .map(|row| Candidate {
                health: Health {
                    healthy: row.health.healthy && !outage,
                    ..row.health
                },
                session_in_flight: if capped { draw.below(4) as u16 } else { 0 },
                ..*row
            })
            .collect();
        let listed = Listed::of(&seen);
        let key = keys[draw.below(keys.len())];
        let tried: Vec<WorkerId> = (0..turn % 2)
            .map(|_| seen[draw.below(seen.len())].id)
            .collect();
        let request = RequestFacts {
            model: "m",
            session_key: Identity::hashed(key),
            session_counted: true,
            tried: &tried,
            seed: turn,
            now_micros: now,
            ..RequestFacts::default()
        };
        let cx = Constraints::default();
        let pool_facts = facts_of(&seen);
        let by_pass = whole.decide(&request, &pool_facts, &seen, &cx, &mut scratch);
        let by_pin = keyed.decide_keyed(&request, &listed, &cx);
        asked += 1;
        if by_pin.is_some() {
            followed += 1;
            assert!(listed.read() <= 2, "a pin is one row, its failover another");
        }
        let by_key = match by_pin {
            Some(decision) => decision,
            None => keyed.decide(&request, &pool_facts, &seen, &cx, &mut keyed_scratch),
        };
        assert_eq!(answer(&by_key), answer(&by_pass), "turn {turn}");
        if let Some(pick) = by_pass.pick() {
            let at = usize::from(turn % 9 == 8).min(pick.targets.len() - 1);
            let target = pick.targets.as_slice()[at];
            let lease = Lease {
                session: request.session(),
                session_verdict: pick.session_verdict,
                issued_micros: now,
                ..Lease::default()
            };
            whole.on_dispatched(&lease, &target, Side::Single, 0);
            keyed.on_dispatched(&lease, &target, Side::Single, 0);
        }
    }
    for key in keys {
        let session: Session = RequestFacts {
            model: "m",
            session_key: Identity::hashed(key),
            ..RequestFacts::default()
        }
        .session();
        assert_eq!(
            keyed.sessions().held(session),
            whole.sessions().held(session),
            "key {key:#x}"
        );
    }
    (followed, asked)
}

#[test]
fn a_sessions_pin_is_followed_as_the_whole_decision_follows_it() {
    let (whole, keyed) = (stock("manual"), stock("manual"));
    let (followed, asked) = pins_followed(whole.engine(), keyed.engine(), false);
    assert!(
        followed * 2 > asked,
        "{followed} of {asked} requests followed their pin by one row"
    );
}

#[test]
fn a_pin_at_its_rules_cap_is_the_whole_decisions_to_hand_on() {
    let capped = || {
        let mut document = PolicySpec::preset("manual").expect("a preset");
        let rule = document.rule_mut(0).expect("a rule");
        rule.inflight_cap = 2;
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let (whole, keyed) = (capped(), capped());
    let (followed, asked) = pins_followed(whole.engine(), keyed.engine(), true);
    assert!(
        followed * 5 > asked && followed * 10 < asked * 9,
        "{followed} of {asked} requests followed their pin: the rest were at the cap or held none"
    );
}

#[test]
fn a_kept_keys_pin_is_followed_with_the_veto_as_it_stands() {
    let kept = || {
        let mut document = PolicySpec::preset("manual").expect("a preset");
        let ring = PolicySpec::preset("consistent_hashing").expect("a preset");
        document.profiles = ring.profiles;
        document.bindings[0].profile = Some("consistent_hashing".into());
        let rule = document.rule_mut(0).expect("a rule");
        rule.assignment = Assignment::Delegate;
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let (whole, keyed) = (kept(), kept());
    let (followed, asked) = pins_followed(whole.engine(), keyed.engine(), false);
    assert!(
        followed * 3 > asked,
        "{followed} of {asked} requests followed their pin by one row"
    );
}

#[test]
fn a_request_the_key_does_not_decide_is_left_whole_to_the_whole_decision() {
    let rows = pool(16, 41, 0, 0);
    let listed = Listed::of(&rows);
    let cx = Constraints::default();
    let keyed = RequestFacts {
        model: "m",
        session_key: Identity::hashed(7),
        now_micros: 5,
        ..RequestFacts::default()
    };
    let manual = stock("manual");
    let engine = manual.engine();
    assert!(engine.decide_keyed(&keyed, &listed, &cx).is_none());
    assert!(engine.sessions().is_empty(), "no key was written");
    let placed = engine.decide(&keyed, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
    let pick = placed.pick().expect("a pick");
    let lease = Lease {
        session: keyed.session(),
        session_verdict: pick.session_verdict,
        issued_micros: 5,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &pick.targets.as_slice()[0], Side::Single, 0);
    assert!(engine.decide_keyed(&keyed, &listed, &cx).is_some());
    let column = vec![AffinityFacts::default(); rows.len()];
    for left in [
        RequestFacts {
            session_key: Identity::NONE,
            ..keyed
        },
        RequestFacts {
            affinity: &column,
            ..keyed
        },
    ] {
        listed.read();
        assert!(engine.decide_keyed(&left, &listed, &cx).is_none());
        assert_eq!(listed.read(), 0, "no row is read for it");
    }
    for (name, answered) in [
        ("round_robin", false),
        ("least_load", false),
        ("random", false),
        ("power_of_two", false),
        ("consistent_hashing", true),
        ("prefix_hash", false),
    ] {
        let plain = stock(name);
        let engine = plain.engine();
        assert_eq!(engine.keyed.contains(&true), answered, "{name}");
        assert!(engine.decide_keyed(&keyed, &listed, &cx).is_none());
        assert_eq!(listed.read(), 0, "{name}");
    }
    // At zero weight the picker breaks a tie. A subnormal weight can still order rows
    // if its reciprocal is finite. Otherwise its share gives the whole pass no ordering.
    for (weight, answered) in [
        (1.0, true),
        (0.0, false),
        (f32::INFINITY, false),
        (1e-39, false),
        (4e-39, true),
    ] {
        let ring = hand_built_ring(weight);
        assert_eq!(ring.keyed.contains(&true), answered, "weight {weight}");
    }
    assert!((1.0f32 / 1e-39).is_infinite() && (1.0f32 / 4e-39).is_finite());
}

#[derive(Debug)]
struct Alike {
    states: bool,
    owns: bool,
    scoped: bool,
}

impl Lifecycle for Alike {}

impl super::super::DecisionScope for Alike {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
    fn close(&self) {}
}

impl Scorer for Alike {
    fn name(&self) -> &'static str {
        "alike"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }

    fn owns(&self) -> bool {
        self.owns
    }

    fn own_by_place(
        &self,
        _: &RequestFacts<'_>,
        _: usize,
        _: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        usize::from(self.owns && keep(0))
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: self.owns,
            ..Needs::default()
        }
    }

    fn states_overlap(&self) -> bool {
        self.states
    }

    fn scope(&self) -> Option<&dyn super::super::DecisionScope> {
        self.scoped.then_some(self as _)
    }
}

fn profile_of(name: &str, scorer: Box<dyn Scorer>) -> Profile {
    Profile {
        name: name.into(),
        filters: vec![Box::new(Ready)],
        scorers: vec![WeightedScorer {
            scorer,
            weight: 1.0,
        }],
        picker: Box::new(Best),
    }
}

#[test]
fn a_pin_is_followed_under_a_scorer_that_states_its_picks_holding() {
    let rows = pool(16, 61, 0, 0);
    let listed = Listed::of(&rows);
    let cx = Constraints::default();
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: Some(60_000_000),
        sweep_micros: 60_000_000,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    for states in [true, false] {
        let stage = Alike {
            states,
            owns: false,
            scoped: false,
        };
        let profile = profile_of("alike", Box::new(stage));
        let engine = Engine::new(vec![profile], vec![single(Some(rule))], 1, Needs::default());
        let request = RequestFacts {
            model: "m",
            session_key: Identity::hashed(9),
            now_micros: 1_000,
            ..RequestFacts::default()
        };
        assert!(engine.decide_keyed(&request, &listed, &cx).is_none());
        let placed = engine.decide(&request, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
        let pick = placed.pick().expect("a pick");
        let lease = Lease {
            session: request.session(),
            session_verdict: pick.session_verdict,
            issued_micros: 1_000,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &pick.targets.as_slice()[0], Side::Single, 0);
        listed.read();
        let followed = engine
            .decide_keyed(&request, &listed, &cx)
            .expect("the pin is followed");
        let whole = engine.decide(&request, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
        assert_eq!(answer(&followed), answer(&whole), "states: {states}");
        assert_eq!(listed.read(), 1, "a pin is one row");
        let stated = followed.pick().map(|pick| pick.overlap());
        assert_eq!(stated, Some(Overlap::NONE), "no holding is stated");
    }
}

#[test]
fn a_walk_under_a_scorer_that_states_its_picks_holding_reads_its_one_row() {
    let mut rows = pool(16, 61, 0, 0);
    let ring = ringed(&mut rows, 61);
    let listed = Listed::of(&rows);
    let cx = Constraints::default();
    for states in [true, false] {
        let stage = Alike {
            states,
            owns: true,
            scoped: false,
        };
        let profile = profile_of("alike", Box::new(stage));
        let engine = Engine::new(vec![profile], vec![single(None)], 1, Needs::default());
        let request = RequestFacts {
            model: "m",
            session_key: Identity::hashed(9),
            ring: Some(&ring),
            ring_positions: &[0],
            ..RequestFacts::default()
        };
        let walked = engine.decide_keyed(&request, &listed, &cx);
        let places: Option<Vec<u32>> = walked
            .as_ref()
            .and_then(Decision::pick)
            .map(|pick| pick.targets.iter().map(|target| target.position).collect());
        assert_eq!(places, Some(vec![0]), "states: {states}");
        assert_eq!(listed.read(), 1, "states: {states}");
    }
}

#[derive(Debug)]
struct Miscounts;

impl Lifecycle for Miscounts {}

impl Scorer for Miscounts {
    fn name(&self) -> &'static str {
        "miscounts"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }

    fn owns(&self) -> bool {
        true
    }

    fn own_by_place(
        &self,
        _: &RequestFacts<'_>,
        _: usize,
        _: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        keep(0);
        1
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: true,
            ..Needs::default()
        }
    }
}

#[test]
fn a_walk_that_counts_a_row_it_did_not_keep_is_left_to_the_whole_decision() {
    let mut rows = pool(16, 61, 0, 0);
    let ring = ringed(&mut rows, 61);
    rows[0].health.healthy = false;
    let listed = Listed::of(&rows);
    let cx = Constraints::default();
    let profile = profile_of("miscounts", Box::new(Miscounts));
    let engine = Engine::new(vec![profile], vec![single(None)], 1, Needs::default());
    let request = RequestFacts {
        model: "m",
        session_key: Identity::hashed(9),
        ring: Some(&ring),
        ring_positions: &[0],
        ..RequestFacts::default()
    };
    for first_alone in [false, true] {
        let walked = engine.decide_keyed_among(&request, &listed, &cx, None, true, || first_alone);
        assert!(walked.is_none(), "first alone: {first_alone}");
        assert_eq!(listed.read(), 1, "first alone: {first_alone}");
    }
}

#[derive(Debug)]
struct OwnsAndWeighs(bool);

impl Lifecycle for OwnsAndWeighs {}

impl Scorer for OwnsAndWeighs {
    fn name(&self) -> &'static str {
        "owns-and-weighs"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn weighs_every_holder(&self) -> bool {
        self.0
    }

    fn owns(&self) -> bool {
        true
    }

    fn own_by_place(
        &self,
        _: &RequestFacts<'_>,
        _: usize,
        _: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        usize::from(keep(0))
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: true,
            ..Needs::default()
        }
    }
}

#[derive(Debug)]
struct BestJoined;

impl Lifecycle for BestJoined {}

impl Picker for BestJoined {
    fn name(&self) -> &'static str {
        "best-joined"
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
        Best.pick(facts, candidates, kept, scores, band, out);
    }

    fn draws_first(&self) -> bool {
        true
    }

    fn joined_by_named(&self) -> bool {
        true
    }

    fn takes_best(&self) -> bool {
        true
    }
}

#[test]
fn a_profile_that_may_draw_is_not_walked_whatever_its_scorer_says_of_every_holder() {
    let mut rows = pool(16, 61, 0, 0);
    let ring = ringed(&mut rows, 61);
    let listed = Listed::of(&rows);
    let cx = Constraints::default();
    let request = RequestFacts {
        model: "m",
        session_key: Identity::hashed(9),
        ring: Some(&ring),
        ring_positions: &[0],
        ..RequestFacts::default()
    };
    for every in [false, true] {
        let mut profile = profile_of("drawn", Box::new(OwnsAndWeighs(every)));
        profile.picker = Box::new(BestJoined);
        let engine = Engine::new(vec![profile], vec![single(None)], 1, Needs::default());
        let draws = if every {
            Marks::EVERY_HOLDER
        } else {
            Marks::DRAWS_FIRST | Marks::JOINED
        };
        assert_eq!(engine.marks[0].first(), draws | Marks::OWNS, "{every}");
        listed.read();
        let left = engine.decide_keyed(&request, &listed, &cx);
        assert!(left.is_none(), "the word {every}: the whole decision's");
        assert_eq!(listed.read(), 0, "the word {every}: no row is read");

        let walked = profile_of("walked", Box::new(OwnsAndWeighs(every)));
        let engine = Engine::new(vec![walked], vec![single(None)], 1, Needs::default());
        assert_eq!(engine.marks[0].first(), Marks::OWNS, "{every}");
        let walk = engine.decide_keyed(&request, &listed, &cx);
        assert!(
            walk.is_some(),
            "the word {every}: under `best` the ring walks"
        );
        assert_eq!(listed.read(), 1, "the word {every}: one row");
    }
}

#[test]
fn a_sessions_rules_key_with_no_pin_is_not_walked_on_a_lent_ring() {
    let mut rows = pool(16, 71, 0, 0);
    let ring = ringed(&mut rows, 71);
    let listed = Listed::of(&rows);
    let cx = Constraints::default();
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: Some(60_000_000),
        sweep_micros: 60_000_000,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let profile = profile_of("ring", Box::new(ConsistentHash::new(None)));
    let engine = Engine::new(vec![profile], vec![single(Some(rule))], 1, Needs::default());
    let fresh = RequestFacts {
        model: "m",
        session_key: Identity::hashed(9),
        now_micros: 1_000,
        ring: Some(&ring),
        ring_positions: &[0],
        ..RequestFacts::default()
    };
    assert!(engine.decide_keyed(&fresh, &listed, &cx).is_none());
    assert_eq!(listed.read(), 0, "a row read for a key with no pin");
    let mut scratch = Scratch::new();
    let claimed = engine.decide(&fresh, &facts_of(&rows), &rows, &cx, &mut scratch);
    let verdict = claimed.pick().map(|pick| pick.session_verdict);
    assert!(
        matches!(verdict, Some(SessionVerdict::Claimed(_))),
        "{verdict:?}"
    );
    let unkeyed = RequestFacts {
        session_key: Identity::NONE,
        client_key: 9,
        ..fresh
    };
    let walked = engine.decide_keyed(&unkeyed, &listed, &cx);
    let walked = walked.expect("the ring's walk decides it");
    let whole = engine.decide(&unkeyed, &facts_of(&rows), &rows, &cx, &mut scratch);
    assert_eq!(answer(&walked), answer(&whole));
    assert_eq!(listed.read(), MAX_TARGETS as u32, "the walk's rows alone");
}

#[test]
fn a_pin_under_a_scope_or_a_shadow_is_left_to_the_whole_decision() {
    let rows = pool(16, 61, 0, 0);
    let listed = Listed::of(&rows);
    let cx = Constraints::default();
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: Some(60_000_000),
        sweep_micros: 60_000_000,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    for (scoped, shadow) in [(false, None), (true, None), (false, Some(1))] {
        let alike = || {
            let stage = Alike {
                states: false,
                owns: false,
                scoped,
            };
            let mut profile = profile_of("alike", Box::new(stage));
            profile.filters = vec![Box::new(Healthy)];
            profile
        };
        let binding = Binding {
            shadow,
            ..single(Some(rule))
        };
        let engine = Engine::new(vec![alike(), alike()], vec![binding], 1, Needs::default());
        let request = RequestFacts {
            model: "m",
            session_key: Identity::hashed(9),
            now_micros: 1_000,
            ..RequestFacts::default()
        };
        let table = engine.sessions();
        table.lookup(request.session(), 1_000, &rule);
        table.dispatched(request.session(), SessionVerdict::Pinned, rows[0].id, 0);
        let followed = engine.decide_keyed(&request, &listed, &cx);
        let left = scoped || shadow.is_some();
        assert_eq!(followed.is_none(), left, "{scoped} {shadow:?}");
        assert_eq!(listed.read(), u32::from(!left), "{scoped} {shadow:?}");
    }
}

/// The keyed lookup renews an unexpired pin even if every row fails the filters.
/// In that case the whole decision makes no further change to that key.
#[test]
fn a_pinned_keys_idle_time_starts_over_where_every_filter_refuses_its_pool() {
    let rows = pool(16, 41, 0, 0);
    let cx = Constraints::default();
    let keyed = RequestFacts {
        model: "m",
        session_key: Identity::hashed(7),
        now_micros: 5,
        ..RequestFacts::default()
    };
    let manual = stock("manual");
    let engine = manual.engine();
    let placed = engine.decide(&keyed, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
    let pick = placed.pick().expect("a pick");
    let lease = Lease {
        session: keyed.session(),
        session_verdict: pick.session_verdict,
        issued_micros: 5,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &pick.targets.as_slice()[0], Side::Single, 0);
    let made = engine.sessions().held(keyed.session()).expect("a pin");
    let down: Vec<Candidate> = rows
        .iter()
        .map(|row| Candidate {
            health: Health {
                healthy: false,
                ..row.health
            },
            ..*row
        })
        .collect();
    let later = RequestFacts {
        now_micros: 3_600_000_000,
        ..keyed
    };
    assert!(engine
        .decide_keyed(&later, &Listed::of(&down), &cx)
        .is_none());
    let renewed = engine.sessions().held(keyed.session()).expect("a pin");
    assert_eq!(renewed.0, made.0, "the pins stand");
    assert_ne!(renewed.1, made.1, "the key's idle time starts over");
}

fn ring_of_rows(rows: &[Candidate]) -> Ring {
    let mut ring = Ring::new();
    ring.add_many(rows.iter().map(|row| (row.id, row.key)));
    ring
}

fn key_for(ring: &Ring, want: WorkerId) -> u64 {
    (1u64..10_000)
        .find(|&key| {
            ring.walk(key, |member| WalkStep::Take(ring.member_id(member))) == Some(Some(want))
        })
        .expect("a key owned by the target worker")
}

#[test]
fn snapshot_fences_known_worker_on_cold_ring_and_under_stated_places() {
    let rows = pool(4, 17, 0, 0);
    let ring = ring_of_rows(&rows);
    let gone = rows[0].id;
    let key = key_for(&ring, gone);
    let request = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        ..RequestFacts::default()
    };
    let spec = stock("consistent_hashing");
    let engine = spec.engine();
    for row in &rows {
        engine.on_membership(&Membership::Added(row.id));
    }
    let kept: Vec<WorkerId> = rows[1..].iter().map(|row| row.id).collect();
    engine.on_membership(&Membership::Snapshot(&kept));

    let full = engine.decide(
        &request,
        &facts_of(&rows),
        &rows,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_ne!(
        full.pick().expect("a pick").targets.as_slice()[0].id,
        gone,
        "snapshot-retired worker must not be picked on cold ring"
    );

    let stated_places = [0u32, 1, 2, 3];
    let stated = engine.decide(
        &request,
        &facts_of(&rows),
        &rows,
        &Constraints {
            places: Some(&stated_places),
            ..Constraints::default()
        },
        &mut Scratch::new(),
    );
    assert_ne!(
        stated.pick().expect("a pick").targets.as_slice()[0].id,
        gone,
        "snapshot-retired worker must not be picked when places are stated"
    );
}

#[test]
fn readmitted_worker_dropped_by_second_snapshot_is_fenced_on_cold_ring() {
    let rows = pool(4, 29, 0, 0);
    let ring = ring_of_rows(&rows);
    let gone = rows[0].id;
    let key = key_for(&ring, gone);
    let request = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        ..RequestFacts::default()
    };
    let spec = stock("consistent_hashing");
    let engine = spec.engine();
    for row in &rows {
        engine.on_membership(&Membership::Added(row.id));
    }
    engine.on_membership(&Membership::Removed(gone));
    engine.on_membership(&Membership::Added(gone));
    let kept: Vec<WorkerId> = rows[1..].iter().map(|row| row.id).collect();
    engine.on_membership(&Membership::Snapshot(&kept));

    let decision = engine.decide(
        &request,
        &facts_of(&rows),
        &rows,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_ne!(
        decision.pick().expect("a pick").targets.as_slice()[0].id,
        gone,
        "readmitted worker dropped by second snapshot must stay fenced"
    );
}

#[test]
fn own_ring_walk_matches_whole_decision_for_session_and_client_keys() {
    let spec = stock("consistent_hashing");
    let engine = spec.engine();
    for (shape, down, over) in [(11, 0, 0), (19, 3, 0), (23, 0, 2), (31, 4, 3)] {
        let rows = pool(16, shape, down, over);
        let ring = ring_of_rows(&rows);
        let cx = Constraints::default();
        for (client_only, first_alone) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            for key in 1u64..=24 {
                let request = if client_only {
                    RequestFacts {
                        model: "m",
                        seed: key,
                        client_key: key,
                        ..RequestFacts::default()
                    }
                } else {
                    RequestFacts {
                        model: "m",
                        seed: key,
                        session_key: Identity::hashed(key),
                        ..RequestFacts::default()
                    }
                };
                assert!(engine.may_key(&request), "keyed request must pass may_key");
                let listed = Listed::of(&rows);
                let walked =
                    engine.decide_keyed_among(&request, &listed, &cx, Some(&ring), true, || {
                        first_alone
                    });
                let whole =
                    engine.decide(&request, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
                if let Some(walked) = walked {
                    let want = answer(&whole).expect("whole decision picks");
                    let got = answer(&walked).expect("walk decision picks");
                    if first_alone {
                        assert_eq!(got.0.len(), 1);
                        assert_eq!(got.0[0], want.0[0]);
                        assert_eq!(best(&walked)[0], best(&whole)[0]);
                    } else {
                        assert_eq!(got, want);
                        assert_eq!(best(&walked), best(&whole));
                    }
                    assert!(
                        (listed.read() as usize) <= MAX_TARGETS + DRAW_BOUND as usize,
                        "walk reads O(1) rows"
                    );
                }
            }
        }
    }

    // Declines when ring size mismatches pool, key is zero, or profile is bounded/prefixed.
    let rows = pool(4, 7, 0, 0);
    let short_ring = ring_of_rows(&rows[..3]);
    let request = RequestFacts {
        model: "m",
        session_key: Identity::hashed(5),
        ..RequestFacts::default()
    };
    assert!(engine
        .decide_keyed_among(
            &request,
            &Listed::of(&rows),
            &Constraints::default(),
            Some(&short_ring),
            true,
            || false,
        )
        .is_none());

    let ring = ring_of_rows(&rows);
    let keyless = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    assert!(engine
        .decide_keyed_among(
            &keyless,
            &Listed::of(&rows),
            &Constraints::default(),
            Some(&ring),
            true,
            || false,
        )
        .is_none());

    let prefix = stock("prefix_hash");
    assert!(prefix
        .engine()
        .decide_keyed_among(
            &request,
            &Listed::of(&rows),
            &Constraints::default(),
            Some(&ring),
            true,
            || false,
        )
        .is_none());
}

#[test]
fn own_ring_walk_beside_probing_rejects_retired_neighbor_and_accepts_live_neighbor() {
    let mut rows = pool(6, 43, 0, 0);
    let ring = ring_of_rows(&rows);
    let owner = rows[0].id;
    let retired_neighbor = rows[1].id;
    let live_neighbor = rows[2].id;
    let key = key_for(&ring, owner);
    let request = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        ..RequestFacts::default()
    };

    // Owner is overloaded, retired_neighbor is not overloaded, live_neighbor is not overloaded,
    // and remaining rows are overloaded.
    for row in &mut rows {
        row.health.overloaded = row.id != retired_neighbor && row.id != live_neighbor;
    }

    let spec = stock("consistent_hashing");
    let engine = spec.engine();
    for row in &rows {
        engine.on_membership(&Membership::Added(row.id));
    }
    let kept: Vec<WorkerId> = rows
        .iter()
        .map(|row| row.id)
        .filter(|&id| id != retired_neighbor)
        .collect();
    engine.on_membership(&Membership::Snapshot(&kept));

    // BESIDE skips retired_neighbor at place 1 and finds live_neighbor at place 2.
    let listed = Listed::of(&rows);
    let picked = engine.decide_keyed_among(
        &request,
        &listed,
        &Constraints::default(),
        Some(&ring),
        true,
        || true,
    );
    let pick = picked.expect("live neighbor at step 2 satisfies stands");
    assert_eq!(pick.pick().expect("a pick").targets.as_slice()[0].id, owner);
    assert_eq!(
        listed.read(),
        3,
        "read owner + retired neighbor + live neighbor"
    );

    // Once live_neighbor is also overloaded, retired_neighbor alone must NOT satisfy stands.
    rows[2].health.overloaded = true;
    let declined = engine.decide_keyed_among(
        &request,
        &Listed::of(&rows),
        &Constraints::default(),
        Some(&ring),
        true,
        || true,
    );
    assert!(
        declined.is_none(),
        "retired neighbor must not clear overload veto during BESIDE probing"
    );
}

#[test]
fn own_ring_walk_never_selects_retired_worker_across_all_membership_deltas() {
    let rows = pool(8, 61, 0, 0);
    let ring = ring_of_rows(&rows);
    let gone = rows[0].id;
    let other = rows[1].id;
    let key_gone = key_for(&ring, gone);
    let key_other = key_for(&ring, other);
    let req_gone = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key_gone),
        ..RequestFacts::default()
    };
    let req_other = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key_other),
        ..RequestFacts::default()
    };
    let cx = Constraints::default();

    for mode in 0u8..4 {
        let spec = stock("consistent_hashing");
        let engine = spec.engine();
        for row in &rows {
            engine.on_membership(&Membership::Added(row.id));
        }
        let kept: Vec<WorkerId> = rows[1..].iter().map(|row| row.id).collect();
        match mode {
            0 => engine.on_membership(&Membership::Removed(gone)),
            1 => engine.on_membership(&Membership::replaced(gone, WorkerId(999_999))),
            2 => engine.on_membership(&Membership::Snapshot(&kept)),
            _ => {
                engine.on_membership(&Membership::Removed(gone));
                engine.on_membership(&Membership::Added(gone));
                engine.on_membership(&Membership::Snapshot(&kept));
            }
        }

        // Walk targeting retired worker declines for both FIRST=true and FIRST=false, and full-pass
        // fallback never picks the retired worker.
        for first_alone in [true, false] {
            let walked = engine.decide_keyed_among(
                &req_gone,
                &Listed::of(&rows),
                &cx,
                Some(&ring),
                true,
                || first_alone,
            );
            assert!(
                walked.is_none(),
                "{mode}, first_alone={first_alone}: walk must decline retired worker"
            );
            let fallback =
                engine.decide(&req_gone, &facts_of(&rows), &rows, &cx, &mut Scratch::new());
            assert_ne!(
                fallback.pick().expect("a pick").targets.as_slice()[0].id,
                gone,
                "{mode}: fallback must never select retired worker"
            );
        }

        // Walk targeting a live owner still succeeds in O(1) for FIRST=true even while `gone` is fenced.
        let listed = Listed::of(&rows);
        let fast = engine.decide_keyed_among(&req_other, &listed, &cx, Some(&ring), true, || true);
        assert_eq!(
            fast.expect("live owner walks fast")
                .pick()
                .expect("a pick")
                .targets
                .as_slice()[0]
                .id,
            other,
            "{mode}: live owner stays fast"
        );
        assert_eq!(listed.read(), 1, "{mode}: single row read on live owner");
    }
}

#[test]
fn rolling_restarts_across_disjoint_models_stay_one_by_w_with_zero_retired_picks() {
    use crate::stages::retired_workers::tests::{fenced_len, known_len};

    const MODELS: usize = 8;
    const PER_MODEL: usize = 4;
    let mut doc = PolicySpec::preset("consistent_hashing").expect("preset");
    let profile_spec = doc.profiles["consistent_hashing"].clone();
    let template_binding = doc.bindings[0].clone();
    doc.profiles.clear();
    doc.bindings.clear();
    for m in 0..MODELS {
        let pname = format!("ring-{m}");
        doc.profiles.insert(pname.clone(), profile_spec.clone());
        let mut binding = template_binding.clone();
        binding.matcher.model = format!("model-{m}");
        binding.profile = Some(pname.as_str().into());
        doc.bindings.push(binding);
    }
    let spec = AppliedSpec::validate(&doc).expect("multi-model spec validates");
    let engine = spec.engine();

    let mut next_id = 100u64;
    let make_row = |pos: u32, id: u64| Candidate {
        position: pos,
        id: WorkerId(id),
        key: id as u32,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        has_capacity: true,
        has_room: true,
        ..Candidate::default()
    };

    let mut fleets: Vec<Vec<Candidate>> = (0..MODELS)
        .map(|_| {
            (0..PER_MODEL as u32)
                .map(|pos| {
                    let id = next_id;
                    next_id += 1;
                    engine.on_membership(&Membership::Added(WorkerId(id)));
                    make_row(pos, id)
                })
                .collect()
        })
        .collect();

    let fence = engine.retired.as_ref().expect("fence");
    assert_eq!(known_len(fence), MODELS * PER_MODEL);

    // 5 rolling-restart rounds across all 8 disjoint models (40 retired workers total).
    for round in 0..5usize {
        for m in 0..MODELS {
            let stale_rows = fleets[m].clone();
            let stale_ring = ring_of_rows(&stale_rows);
            let slot = round % PER_MODEL;
            let old = fleets[m][slot].id;
            let fresh = WorkerId(next_id);
            next_id += 1;
            fleets[m][slot] = make_row(slot as u32, fresh.0);

            match (round + m) % 3 {
                0 => {
                    engine.on_membership(&Membership::Removed(old));
                    engine.on_membership(&Membership::Added(fresh));
                }
                1 => engine.on_membership(&Membership::replaced(old, fresh)),
                _ => {
                    let all: Vec<WorkerId> =
                        fleets.iter().flat_map(|f| f.iter().map(|r| r.id)).collect();
                    engine.on_membership(&Membership::Snapshot(&all));
                }
            }

            // Single engine known-member set stays strictly 1 x W (32), never P x W (256).
            assert_eq!(known_len(fence), MODELS * PER_MODEL);
            assert!(
                fenced_len(fence) <= (round + 1) * MODELS,
                "fence tracks only distinct retired workers"
            );

            // Stale walk and fallback never select the retired worker `old`.
            let model_name = format!("model-{m}");
            let key = key_for(&stale_ring, old);
            let req = RequestFacts {
                model: &model_name,
                session_key: Identity::hashed(key),
                ..RequestFacts::default()
            };
            assert!(engine
                .decide_keyed_among(
                    &req,
                    &Listed::of(&stale_rows),
                    &Constraints::default(),
                    Some(&stale_ring),
                    true,
                    || true,
                )
                .is_none());
            let fallback = engine.decide(
                &req,
                &facts_of(&stale_rows),
                &stale_rows,
                &Constraints::default(),
                &mut Scratch::new(),
            );
            assert_ne!(
                fallback.pick().expect("a pick").targets.as_slice()[0].id,
                old,
                "round {round} model {m}: retired worker must never be picked"
            );
        }
    }

    // Engine::succeed copies the retirement fence into the next generation.
    let next = AppliedSpec::validate(&doc).expect("next spec validates");
    next.engine().succeed(engine);
    let next_fence = next.engine().retired.as_ref().expect("fence");
    assert_eq!(known_len(next_fence), MODELS * PER_MODEL);
    assert!(next_fence.is_fenced());
}
