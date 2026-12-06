//! The cases of the keyed decision over rows read one at a time: each of
//! its answers held to the whole decision's over the same rows, the rows it
//! reads counted, and the session table left as the whole decision leaves
//! it.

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
    policies::consistent_hashing::{tests::InOrder, ConsistentHash},
    stages::{filters::Healthy, lifecycle::Lifecycle, pickers::Best},
    tracking::lease::{Lease, Side},
    Draw,
};

/// A pool as a host keeps it for a keyed decision: the rows a whole
/// decision is handed, read one at a time and counted.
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

    /// The rows read since the last call.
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

/// A pool of `count` rows in an order of its host's own: ids that rise and
/// fall along it, each row's stable key its id's low half. One row in
/// `down` is not ready and one in `over` is over its thresholds, by `shape`.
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

/// `rows` as a caller's own list holds them, the row at place `n`
/// registered at `w<n>` and its id that address's, and the caller's ring of
/// them, in an order of its own by `shape`.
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

/// The engine of a stock document, as a gateway's start builds it.
fn stock(name: &str) -> AppliedSpec {
    let document = PolicySpec::preset(name).expect("a preset");
    AppliedSpec::validate(&document).expect("a preset validates")
}

/// The stock ring document under a binding that sheds a pool the overload
/// veto empties: a key then keeps no worker over the veto.
fn shedding_ring() -> AppliedSpec {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    AppliedSpec::validate(&document).expect("the document validates")
}

/// A filter of a host's own, which the engine folds into no test of its
/// own: a row is kept where it is ready.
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

/// The plain ring under `best` behind a host's own filter, built by hand
/// at `weight`: no mark of a kept key, and no folded test.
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

/// A binding of every model to profile 0 under the single plan.
fn single(sessions: Option<SessionRule>) -> Binding {
    Binding {
        model: "*".into(),
        phases: vec![],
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

/// What two decisions must agree on: the targets in their order, what the
/// decision did with its key, the veto its trace says was lifted, the
/// profile that decided and the holding the pick states.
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

/// The rows a decision's trace names best, each with its score to the bit.
fn best(decision: &Decision) -> Vec<(WorkerId, u32)> {
    let trace = decision.trace();
    trace.top[..usize::from(trace.top_len)]
        .iter()
        .map(|&(id, score)| (id, score.to_bits()))
        .collect()
}

/// A ring's keyed request over rows read one at a time is the whole
/// decision's answer on the ring its caller lent: the same targets in the
/// same order, the same mark of a lifted veto and the same best rows in the
/// trace at the same scores, by the stock document, by one whose binding
/// sheds and by an engine built by hand at a weight whose share of itself
/// is not one, for a session's key and a client's, over pools with rows
/// down, over their thresholds, tried, excluded and masked. A decision made
/// here reads no more rows than its walk met. A kept key whose every row
/// the walk met is over its
/// thresholds is the whole decision's, which alone says whether the veto
/// left the pool nobody: in the pool where every row is over, an answer
/// given here would lack the mark of the lifted veto. A request that is
/// lent no ring is the whole decision's, and so is one its host holds to
/// places of the pool: no row is read for either.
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
                // A retry names the workers it tried, the host one it just
                // failed to reach and a row a standing veto of its masks.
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
                // A request held to places of the pool is the whole
                // decision's, which opens its set with them.
                let places = [(turn % u64::from(count)) as u32];
                let held = Constraints {
                    places: Some(&places),
                    ..cx
                };
                assert!(engine.decide_keyed(&facts, &listed, &held).is_none());
                assert_eq!(listed.read(), 0, "{name}: a row read by its place");
            }
        }
        // Most keyed requests are decided by the rows their walk met.
        assert!(
            decided * 2 > asked,
            "{name}: {decided} of {asked} decided by the walk"
        );
    }
}

/// A walk for a caller that reads the first target of its decision and no
/// other hands out that target alone: the first target of the whole
/// decision over the same rows, with the same mark of a lifted veto and
/// the same best row in the trace. It reads one row where the ring's first
/// worker is kept and no veto is read as lifted. It reads no more rows
/// than the walk of four reads, and decides wherever that walk decides,
/// but for a kept key whose worker is over its thresholds: the veto's word
/// is then read of the places beside that worker, a place the walk refused
/// among them, and neighbours that say nothing leave the request to the
/// whole decision.
/// A host's own entry ([`Engine::decide_keyed`]) hands out the whole
/// decision's targets, up to four.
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
                let first = engine.decide_keyed_among(&facts, &listed, &cx, true, || true);
                let read = listed.read();
                let whole = engine.decide(&facts, &pool_facts, &rows, &cx, &mut scratch);
                if let Some(four) = &four {
                    assert_eq!(answer(four), answer(&whole), "{said}: four");
                    by_four += usize::from(four.pick().is_some_and(|pick| pick.targets.len() > 1));
                    let owner = &rows[places_of(four)[0] as usize];
                    // A kept key whose worker is over its thresholds.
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

/// [`Listed`] with a count of the workers a walk asked the place of.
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

    /// The places asked for and the rows read since the last call.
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

/// `count` rows of a caller's list, each registered at `w<place>` and
/// ready, and a ring that names the workers at `places` in that order.
fn named(count: u32, places: &[u32]) -> (Vec<Candidate>, InOrder) {
    let mut rows = pool(count, 71, 0, 0);
    for row in &mut rows {
        row.id = WorkerId::from_address(&format!("w{}", row.position));
    }
    let ring = InOrder(places.iter().map(|place| format!("w{place}")).collect());
    (rows, ring)
}

/// A keyed request of the session `9` on `ring`, at the ring's first place.
fn at_first(ring: &InOrder) -> RequestFacts<'_> {
    RequestFacts {
        model: "m",
        session_key: Identity::hashed(9),
        ring: Some(ring),
        ring_positions: &[0],
        ..RequestFacts::default()
    }
}

/// The places of a decision's targets, in their order.
fn places_of(decision: &Decision) -> Vec<u32> {
    let pick = decision.pick().expect("a pick");
    pick.targets.iter().map(|target| target.position).collect()
}

/// A walk for a caller that reads one target asks the stock ring for one
/// worker where that worker is kept: one place is found and one row read.
/// The walk of four finds four places and reads four rows, for the same
/// first target.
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
            .decide_keyed_among(&facts, &found, &cx, true, || true)
            .expect("the first alone");
        assert_eq!(places_of(&first), [0], "{name}");
        assert_eq!(found.asked(), (1, 1), "{name}: the walk for one target");
    }
}

/// Rows the filters refuse behind the first row kept end no walk for a
/// caller that reads one target: nobody asks the filters about them. The
/// ring's first worker is kept and the eight behind it are down. The walk
/// for one target hands out the first by its one row read, the whole
/// decision's first target. The walk of four reads the eight, which say
/// nothing of the rows behind them, and leaves the request to the whole
/// decision.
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
            .decide_keyed_among(&facts, &listed, &cx, true, || true)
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

/// A ring that runs out behind its first row kept, short of four, over a
/// list that holds workers it does not name: two of eight here. The walk
/// for one target decides by the first row it keeps, the whole decision's
/// first target, with no survivor counted: the whole decision counts all
/// eight. The walk of four names no third row and leaves the request to
/// the whole decision, which says what stands behind the ring's two.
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
            .decide_keyed_among(&facts, &listed, &cx, true, || true)
            .expect("the walk for one target decides");
        assert_eq!(places_of(&first), [3], "{name}");
        assert_eq!(listed.read(), 1, "{name}: rows read for one target");
        assert_eq!(first.trace().survivors.get(), None, "{name}");
        assert_eq!(best(&first), best(&whole)[..1], "{name}: best");
    }
}

/// A kept key's walk for one target ends at a first row that stands under
/// the overload veto as it is. Where the lifted veto alone kept that row,
/// the veto's word is read of the places beside it, and the ring is asked
/// no second time. The ring's first worker is down and its second is over
/// its thresholds: the key keeps that second worker, as the whole decision
/// says, and the row at the next place, which stands under the veto, says
/// the pool was not emptied. The ring is asked for the places of two
/// workers and three rows are read, each once. Where every row behind is
/// over its thresholds too, three places beside the worker's are read, the
/// most the read takes, and the request is left to the whole decision,
/// which alone marks the lifted veto.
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
            .decide_keyed_among(&facts, &found, &cx, true, || true)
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
    let first = engine.decide_keyed_among(&facts, &found, &cx, true, || true);
    assert!(first.is_none(), "the whole decision's, for its mark");
    assert_eq!(found.asked(), (2, 2 + 3), "places found, rows read");
}

/// [`Listed`] with the places read, in the order they were asked for.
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

    /// The places read since the last call, in their order.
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

/// The read beside a kept key's worker reads each place once and never
/// the worker's own again: the lesser of three and the rest of the list,
/// from the place behind the worker's and round the list's end. In
/// pools of one, two, three and five rows whose every worker is over its
/// thresholds, the walk reads its one row and those places, and the
/// request is the whole decision's: in the pool of one row no place is
/// read beside it. Where the last place read stands under the veto, the
/// walk decides by the same reads, with no mark.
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
            let first = engine.decide_keyed_among(&facts, &traced, &cx, true, || true);
            assert!(first.is_none(), "{count} rows: the whole decision's");
            assert_eq!(traced.read(), reads, "{count} rows: places read");
        }
        let Some(&last) = beside.last() else { continue };
        rows[last as usize].health.overloaded = false;
        let traced = Traced::of(&rows);
        let first = engine
            .decide_keyed_among(&facts, &traced, &cx, true, || true)
            .expect("a place beside the worker stands");
        assert_eq!(places_of(&first), [owner], "{count} rows");
        assert_eq!(answer(&first).map(|said| said.2), Some(0), "{count} rows");
        assert_eq!(traced.read(), reads, "{count} rows: places read");
    }
}

/// A place the walk refused ahead of the row it handed out may be one of
/// the places beside that row: it is asked there as any other, and counts
/// among the three. The ring names the worker at place 3, which is down,
/// and then the key's worker at place 2: the places beside it are 3, 4
/// and 5, and each is read once there. The answer is the one the three
/// give: nothing where none stands, and the key's worker with no mark
/// where the last of them does.
///
/// Such a walk may read more rows than the walk of four. In a pool of
/// four whose ring names two workers that are down ahead of the key's, it
/// reads those two a second time beside the key's worker, six rows in
/// all, and the walk of four reads the ring's four rows once.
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
    let first = engine.decide_keyed_among(&facts, &traced, &cx, true, || true);
    assert!(first.is_none(), "no place beside the worker stands");
    assert_eq!(traced.read(), [3, 2, 3, 4, 5], "the walk, then the three");
    rows[5].health.overloaded = false;
    let traced = Traced::of(&rows);
    let first = engine
        .decide_keyed_among(&facts, &traced, &cx, true, || true)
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
        .decide_keyed_among(&facts, &traced, &cx, true, || true)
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

/// The key's worker at place 2 over its thresholds, in a list of eight
/// whose three next places are in trouble too, the first down and two over
/// their thresholds, and whose place 6 stands under the veto. The ring
/// names that standing worker next behind the key's.
fn neighbours_in_trouble() -> (Vec<Candidate>, InOrder) {
    let (mut rows, ring) = named(8, &[2, 6, 7, 0, 1, 3, 4, 5]);
    rows[3].health.healthy = false;
    for place in [2, 4, 5] {
        rows[place].health.overloaded = true;
    }
    (rows, ring)
}

/// The key's worker at place 2 over its thresholds, in a list of eight
/// whose next place stands under the veto. The ring names three workers
/// behind the key's that are all over their thresholds.
fn ring_in_trouble() -> (Vec<Candidate>, InOrder) {
    let (mut rows, ring) = named(8, &[2, 5, 6, 7, 3, 4, 0, 1]);
    for place in [2, 5, 6, 7] {
        rows[place].health.overloaded = true;
    }
    (rows, ring)
}

/// The limit of the read beside a kept key's worker: its places are that
/// worker's neighbours in the host's list. Where they are down or over
/// their thresholds too, the request is left to the whole decision, though
/// a worker further along the list stands under the veto. The whole
/// decision keeps the key on its worker with no mark, and counts its
/// survivors. The ring's own next worker stands: a walk that read the
/// ring's rows for the word decided here, by the same first target and
/// with no mark, and counted no survivor.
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
    let first = engine.decide_keyed_among(&facts, &traced, &cx, true, || true);
    let walked = first
        .as_ref()
        .map(|walk| (places_of(walk), answer(walk).map(|said| said.2)));
    assert_eq!(walked, None, "three neighbours say nothing of the veto");
    assert_eq!(traced.read(), [2, 3, 4, 5], "the worker and its neighbours");
}

/// A worker under its thresholds among the places beside a kept key's
/// worker decides the request by the walk, with no mark and no survivor
/// counted, though the ring's own next workers are all over theirs: a walk
/// that read those for the word left the request to the whole decision,
/// which counts its survivors. The first target and the mark of a lifted
/// veto are the same on both roads.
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
        .decide_keyed_among(&facts, &traced, &cx, true, || true)
        .expect("the neighbour says the veto's word");
    assert_eq!(places_of(&first), [2], "the same first target");
    assert_eq!(answer(&first).map(|said| said.2), Some(0), "the same mark");
    assert_eq!(traced.read(), [2, 3], "the worker and one neighbour");
    assert_eq!(first.trace().survivors.get(), None, "no survivor counted");
}

/// A caller that reads every target, and so a host's own entry
/// ([`Engine::decide_keyed`]), reads no place beside a kept key's worker:
/// the rows its walk hands out say the veto's word. Over the two pools
/// above it reads the ring's four rows and no other. It decides where one
/// of them stands, by the whole decision's answer, and leaves the request
/// to the whole decision where none does.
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

/// A host's scorer that writes the walk with no bound
/// ([`Scorer::own_by_place`]) and not the one held to its most: it names
/// the list's first four places, and counts what it asked.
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

/// A scorer that writes the walk with no bound alone is walked as it was,
/// under either word of the caller: the engine reaches it through the
/// walk held to its most, which is that walk as provided. It asks about
/// its four places both times. A caller that reads one target is handed
/// the first by one row read, and the three behind it are counted, unread.
/// A caller that reads four is handed the four.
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
        .decide_keyed_among(&facts, &listed, &cx, true, || true)
        .expect("the first alone");
    assert_eq!(places_of(&first), [0]);
    let counts = (asked.swap(0, Ordering::Relaxed), listed.read());
    assert_eq!(counts, (4, 1), "one target");
    let four = engine.decide_keyed(&facts, &listed, &cx).expect("four");
    assert_eq!(places_of(&four), [0, 1, 2, 3]);
    let counts = (asked.swap(0, Ordering::Relaxed), listed.read());
    assert_eq!(counts, (4, 4), "four targets");
}

/// A sessions rule's request over rows read one at a time: two engines of
/// one document are sent the same requests, one decides each by its whole
/// pass and the other by the key's pin where the pin stands, and by its
/// whole pass where it does not. Every answer is the same, each commit moves
/// the pins alike, and at the end the two session tables hold every key
/// alike: its pins and the instant it is forgotten. Rows go down and come
/// back, a whole pool goes down for a while, and the clock runs past the
/// rule's idle time. A pin is followed by reading one row or two.
///
/// A key asked while every filter refuses its pool is renewed by the pin's
/// read alone
/// ([`a_pinned_keys_idle_time_starts_over_where_every_filter_refuses_its_pool`]):
/// the two tables then part in the instant that key is forgotten, until it
/// is asked again. Every key is, behind the outage.
fn pins_followed(whole: &Engine, keyed: &Engine, capped: bool) -> (u32, u32) {
    let mut rows = pool(16, 31, 0, 0);
    let mut draw = Draw::new(33);
    let keys: Vec<u64> = (0..40).map(|_| draw.next_u64() | 1).collect();
    let (mut scratch, mut keyed_scratch) = (Scratch::new(), Scratch::new());
    let (mut followed, mut asked) = (0, 0);
    let mut now = 1_000_000;
    for turn in 0..3_000_u64 {
        // The clock: seconds mostly, and now and then past four hours.
        now += if turn % 211 == 210 {
            15_000_000_000
        } else {
            1_000_000 * draw.below(90) as u64
        };
        // A row changes its health, and for one stretch every row is down.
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
                // The key's requests on the row, as a host counts them.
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
        // The commit: on the first target, or on its alternate now and then.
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

/// The stock document's rule with an in-flight cap of two, its key's
/// requests counted on each row: a pin at its cap is the whole decision's
/// to hand on, and a pin under it is followed here.
#[test]
fn a_pin_at_its_rules_cap_is_the_whole_decisions_to_hand_on() {
    let capped = || {
        let mut document = PolicySpec::preset("manual").expect("a preset");
        let rule = document.bindings[0].sessions.as_mut().expect("a rule");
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

/// The stock ring under a sessions rule that leaves a key no pin takes to
/// the ring: such a request keeps its key's worker over the overload veto.
/// Its pin is read with the veto as it stands, and a pin over its
/// thresholds yields to the placement with the veto lifted, which the whole
/// decision makes. A pin that stands is followed here as there.
#[test]
fn a_kept_keys_pin_is_followed_with_the_veto_as_it_stands() {
    let kept = || {
        let mut document = PolicySpec::preset("manual").expect("a preset");
        let ring = PolicySpec::preset("consistent_hashing").expect("a preset");
        document.profiles = ring.profiles;
        let binding = &mut document.bindings[0];
        binding.profile = Some("consistent_hashing".into());
        let rule = binding.sessions.as_mut().expect("a rule");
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

/// What is not decided here is left to the whole decision, and nothing is
/// read or written for it: a key with no pin, a request with no key, a
/// request that carries an affinity column, a document none of whose
/// bindings pins a key or walks a ring.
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
    // A key the table holds no pin of: the rule's whole decision places
    // and claims it, and nothing is written for it here.
    let manual = stock("manual");
    let engine = manual.engine();
    assert!(engine.decide_keyed(&keyed, &listed, &cx).is_none());
    assert!(engine.sessions().is_empty(), "no key was written");
    // Its commit makes the pin, and the key's next request follows it
    // here. The same request with no key, or with an affinity column, is
    // left, and no row is read for it.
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
    // A document that pins no key and walks no ring is one test: no phase
    // of it is answered here. The plain ring's phases are, and its request
    // that is lent no ring is left with no row read. The stock prefix
    // document ranks its ring beside a second scorer, over the whole pool:
    // it is one test too.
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
    // A ring at a weight that orders nothing places no request by itself:
    // its whole pass scores every row alike and the picker draws. Nor
    // does one at a weight too small to invert: its share of the sum is
    // not finite, and the whole pass has no score to order by. A weight
    // under the least normal one still places where it inverts.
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

/// A scorer that scores every row alike. Where it is told to, it states
/// what its pick holds of the request, it places a keyed request by
/// itself, on the list's first row, and it holds a scope.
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

/// A profile of one scorer under `best`, behind a host's own filter.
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

/// A session's pin is followed by one row whatever the profile's scorers
/// are: under a scorer that states what its pick holds of the request, and
/// under one that states nothing. The whole decision takes a standing pin
/// behind its filters and asks no scorer, and the pick made here is its
/// answer, with no holding stated.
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
        // The key's first request: no pin stands, and nothing is decided
        // here. The whole decision places and claims it, and its commit
        // makes the pin.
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

/// A scorer that could state what its pick holds of the request walks like
/// any other: no entry of the engine asks that word now, so the whole
/// decision would read no row more for it. A keyed request no rule pins is
/// placed here by the one row it reads, whether its scorer states or not.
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

/// A scorer that places a keyed request by itself and counts a row its
/// caller did not keep: it says one row handed out, whatever `keep`
/// answered of the list's first.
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

/// A walk that counts a row and kept none hands out no pick of no target:
/// the request is left to the whole decision, for a caller that reads the
/// first target alone as for one that reads four.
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
        let walked = engine.decide_keyed_among(&request, &listed, &cx, true, || first_alone);
        assert!(walked.is_none(), "first alone: {first_alone}");
        assert_eq!(listed.read(), 1, "first alone: {first_alone}");
    }
}

/// A scorer that places a keyed request by itself, on the list's first
/// row, and answers row by row. It weighs every holder where it is told to
/// ([`Scorer::weighs_every_holder`]).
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

/// A host's picker that takes the best scores of every row, as `best`
/// does, and says that it draws first and that the rows named join it.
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

/// A profile that may draw is the whole decision's, and no row is read for
/// it here: under a picker that draws first and the rows named join,
/// whether its scorer weighs every holder or not. Either way the profile
/// draws for some of its requests, by tests the whole decision makes.
/// Under `best`, which draws nothing, the same scorer's request is walked.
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

/// A session key under a sessions rule is the rule's on a ring too. With no
/// pin that stands nothing is decided here, though the request's caller
/// lent a ring and says where the key stands on it, and no row is read: the
/// whole decision places the request and claims its key. The same request
/// with no session key is no rule's, and the ring's walk decides it as the
/// whole decision does.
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

/// A standing pin is the whole decision's under a profile one of whose
/// stages opens a scope, and under a binding with a shadow: no row is read
/// here for it. Under neither, the same pin is followed by its one row.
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
            // A filter the engine holds itself: a row is asked under a scope too.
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

/// A key that holds a pin is renewed by the one read that follows it, also
/// where every filter refuses its pool: no pin is followed then, and the
/// whole decision the request is left to writes nothing more.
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
    // An hour on, every row is down.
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
