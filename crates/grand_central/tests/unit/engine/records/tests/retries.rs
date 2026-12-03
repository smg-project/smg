//! A retry's decision over a list's records ([`decide_retried`]): its
//! decisions beside the ones [`decide`] makes, the records it writes, and
//! the turns the rotation takes for it over a list at rest.

use super::*;
use crate::engine::{decision::MAX_TARGETS, framework::RetryDraw, Identity};

/// What a fleet of the differential case is while its retries are
/// decided.
#[derive(Clone, Copy, Debug)]
enum Fleet {
    /// Every worker ready, from the first retry to the last: the list
    /// rests.
    Rests,
    /// One worker in five not ready, and one in seven overloaded.
    Differs,
    /// Every worker ready, but for a stretch of the retries in which one
    /// worker is overloaded: the list rests, moves and rests again.
    Moves,
}

/// The retries a differential run decides.
const RETRIES: u64 = 40;

/// Asserts that retries that name `tried` are decided over a fleet of
/// `size` workers as [`decide`] decides them, decision for decision:
/// [`decide_retried`] beside [`decide`], under two engines of `document`
/// asked the same retries in the same order, over one list of workers.
/// The targets, the trace and the kind of each decision are compared.
/// `shape` is what the fleet is and how many of its first workers carry a
/// load report. `unread` is the word of a caller that reads no best row
/// of a trace.
fn assert_retried_as_decided(
    document: &PolicySpec,
    size: usize,
    shape: (Fleet, usize),
    tried: &[WorkerId],
    cx: &Constraints<'_>,
    unread: bool,
    at: &str,
) {
    assert_retried_over(document, &fleet(size), shape, tried, cx, unread, at);
}

/// [`assert_retried_as_decided`] over `workers`, a fleet its caller made:
/// one whose engines hold several workers each, for one.
fn assert_retried_over(
    document: &PolicySpec,
    workers: &[Arc<dyn Worker>],
    shape: (Fleet, usize),
    tried: &[WorkerId],
    cx: &Constraints<'_>,
    unread: bool,
    at: &str,
) {
    let (state, reported) = shape;
    let size = workers.len();
    let queued: Vec<i32> = (0..reported)
        .map(|place| ((place * 37 + 11) % 97) as i32 * 40)
        .collect();
    let loads = (reported > 0).then(|| reports(&queued, Duration::from_millis(5)).0);
    let loads = loads.as_ref();
    if matches!(state, Fleet::Differs) {
        for (place, worker) in workers.iter().enumerate() {
            if place % 5 == 2 {
                worker.set_status(WorkerStatus::NotReady);
            }
            if place % 7 == 4 {
                worker.set_overloaded(true);
            }
        }
    }
    let (turning, drawing) = (applied_of(document.clone()), applied_of(document.clone()));
    let clock = DecisionClock::new();
    let turned_pool = PoolRecords::new(workers, &turning, &clock);
    let drawn_pool = PoolRecords::new(workers, &drawing, &clock);
    let moved = &workers[size / 2];
    for retry in 0..RETRIES {
        if matches!(state, Fleet::Moves) {
            moved.set_overloaded((13..27).contains(&retry));
        }
        let now = Instant::now();
        let request = RequestFacts {
            seed: retry.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            attempt: 1,
            tried,
            ..single()
        };

        let live = Live::at(turning.engine(), &clock, now, loads, None).unread(unread);
        let mut facts = request;
        let retried = decide_retried(
            turning.engine(),
            &turned_pool,
            workers,
            &live,
            &mut facts,
            cx,
        );

        let live = Live::at(drawing.engine(), &clock, now, loads, None).unread(unread);
        let mut facts = request;
        let decided = decide(
            drawing.engine(),
            &drawn_pool,
            workers,
            &live,
            &mut facts,
            cx,
        );

        assert_eq!(retried, decided, "{at}, retry {retry}");
    }
}

/// The round-robin preset with a scorer behind its filters: its picker is
/// the crate's own rotation, and its pass scores every row it keeps.
fn rotation_behind_a_scorer() -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    for profile in document.profiles.values_mut() {
        profile.score.push("least-load".into());
    }
    document
}

/// The round-robin preset less the filter `filter`, or less every filter
/// where none is named: its picker is the crate's own rotation, over the
/// rows the filters left keep.
fn rotation_without(filter: Option<&str>) -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .retain(|entry| filter.is_some_and(|name| entry.name() != name));
    }
    document
}

/// The preset `preset` with the one profile of the preset `other` beside
/// it, bound to another model ahead of the preset's own binding: a request
/// of [`MODEL`] is the preset's, under a document of two kinds of profile.
fn beside(preset: &str, other: &str) -> PolicySpec {
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    let lent = PolicySpec::preset(other).expect("a built-in preset");
    let profile = lent.profiles.into_values().next().expect("its profile");
    document.profiles.insert("beside".to_owned(), profile);
    let mut binding = document.bindings[0].clone();
    binding.profile = Some("beside".to_owned());
    "another-model".clone_into(&mut binding.matcher.model);
    document.bindings.insert(0, binding);
    document
}

/// A retry is decided as [`decide`] decides it, to its targets and its
/// trace, at every size of its list: under the rotation, whose retry is
/// asked no draw, under the rotation behind a scorer, under each other
/// preset that draws first, and under a document that holds the rotation
/// beside a pick of two, for a request of either. So is a retry under a
/// rotation whose profile a host wrote: one that lists no test of the
/// workers tried, and so keeps them, one that lists no test of a row's
/// health, and one that lists no filter. The retries name the first worker
/// tried, the last, two workers, a worker that left the list, and every
/// worker. The fleets rest, differ worker by worker, and move between two
/// rests, with a load report of no worker, of every worker and of the
/// first half.
#[test]
fn a_retry_is_decided_as_before_at_every_size() {
    let presets = ["round_robin", "passthrough", "random", "power_of_two"];
    let mut documents: Vec<(&str, PolicySpec)> = presets
        .into_iter()
        .map(|name| (name, PolicySpec::preset(name).expect("a built-in preset")))
        .collect();
    documents.push(("round-robin behind a scorer", rotation_behind_a_scorer()));
    documents.push((
        "round-robin that keeps the workers tried",
        rotation_without(Some("not-tried")),
    ));
    documents.push((
        "round-robin with no test of health",
        rotation_without(Some("healthy")),
    ));
    documents.push(("round-robin with no filter", rotation_without(None)));
    documents.push((
        "round-robin beside a pick of two",
        beside("round_robin", "power_of_two"),
    ));
    documents.push((
        "a pick of two beside round-robin",
        beside("power_of_two", "round_robin"),
    ));
    let id = |at: usize| WorkerId::from_address(&url(at));
    let free = Constraints::default();
    for size in [3, 8, DRAW_FROM - 1, DRAW_FROM, DRAW_FROM + 1, 4 * DRAW_FROM] {
        let every: Vec<WorkerId> = (0..size).map(id).collect();
        let tried = [
            ("the first worker", vec![id(0)]),
            ("the last worker", vec![id(size - 1)]),
            ("two workers", vec![id(1), id(size - 2)]),
            ("a worker that left the list", vec![id(size + 3)]),
            ("every worker", every),
        ];
        let shapes = [Fleet::Rests, Fleet::Differs, Fleet::Moves]
            .into_iter()
            .flat_map(|state| [0, size, size / 2].map(|reported| (state, reported)));
        for shape in shapes {
            for (name, document) in &documents {
                for (named, tried) in &tried {
                    for unread in [false, true] {
                        let at = format!(
                            "{name}, {size} workers, {shape:?}, tried {named}, unread {unread}"
                        );
                        assert_retried_as_decided(document, size, shape, tried, &free, unread, &at);
                    }
                }
            }
        }
    }
}

/// A retry its host holds to places, one that stands under an exclusion
/// and one under a veto beside the records are decided as [`decide`]
/// decides them under the rotation: none takes the set's turn off the
/// fixed rows, at rest or not.
#[test]
fn a_retry_under_a_word_of_its_host_is_decided_as_before() {
    let document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let id = |at: usize| WorkerId::from_address(&url(at));
    for size in [8, DRAW_FROM, 4 * DRAW_FROM] {
        let tried = [id(0)];
        let last = size as u32 - 1;
        let places = [1, 2, last];
        let excluded = [id(size - 1)];
        let stalled = [3];
        let words = [
            (
                "held to places",
                Constraints {
                    places: Some(&places),
                    ..Constraints::default()
                },
            ),
            (
                "a worker excluded",
                Constraints {
                    excluded: &excluded,
                    ..Constraints::default()
                },
            ),
            (
                "a veto beside the records",
                Constraints {
                    stalled: &stalled,
                    ..Constraints::default()
                },
            ),
        ];
        for (word, cx) in &words {
            for state in [Fleet::Rests, Fleet::Differs] {
                let at = format!("{size} workers, {state:?}, {word}");
                assert_retried_as_decided(&document, size, (state, 0), &tried, cx, false, &at);
            }
        }
    }
}

/// The `manual` preset with the crate's own rotation as each profile's
/// picker, under its sessions rule, which assigns a new key as
/// `assignment` says where one is named: a request that names no key is
/// the rotation's.
fn rotation_under_a_sessions_rule(assignment: Option<Assignment>) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    for profile in document.profiles.values_mut() {
        profile.pick = PickSpec::from("round-robin");
    }
    if let Some(assignment) = assignment {
        for binding in &mut document.bindings {
            let rule = binding.sessions.as_mut().expect("the preset's rule");
            rule.assignment = assignment;
        }
    }
    document
}

/// A retry that names no session key is decided as [`decide`] decides it
/// under a sessions rule too, on both roads, the retry's form beside the
/// plain decision: under a document whose binding states a sessions rule
/// and whose picker is the rotation, with a new key assigned as the preset
/// says, to the fewest requests, to the fewest keys and by the profile's
/// stages. The fleets rest, differ worker by worker, and move between two
/// rests, under and over the size a draw is asked from.
#[test]
fn a_keyless_retry_under_a_sessions_rule_is_decided_as_before() {
    let assignments = [
        None,
        Some(Assignment::MinLoad),
        Some(Assignment::MinGroup),
        Some(Assignment::Delegate),
    ];
    let id = |at: usize| WorkerId::from_address(&url(at));
    let free = Constraints::default();
    for size in [3, 8, DRAW_FROM, 4 * DRAW_FROM] {
        let tried = [vec![id(0)], vec![id(1), id(size - 2)]];
        for assignment in assignments {
            let document = rotation_under_a_sessions_rule(assignment);
            for state in [Fleet::Rests, Fleet::Differs, Fleet::Moves] {
                for tried in &tried {
                    for unread in [false, true] {
                        let at = format!(
                            "{assignment:?}, {size} workers, {state:?}, tried {}, unread {unread}",
                            tried.len()
                        );
                        let shape = (state, 0);
                        assert_retried_as_decided(
                            &document, size, shape, tried, &free, unread, &at,
                        );
                    }
                }
            }
        }
    }
}

/// A fleet of `engines` engines that hold `ranks` workers each, an
/// engine's ranks side by side.
fn ranked_fleet(engines: usize, ranks: usize) -> Vec<Arc<dyn Worker>> {
    let rank = |engine: usize, rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(format!("grpc://engine-{engine}:9000"))
                .dp_config(rank, ranks)
                .health_config(no_health_check())
                .build(),
        )
    };
    (0..engines)
        .flat_map(|engine| (0..ranks).map(move |at| rank(engine, at)))
        .collect()
}

/// A retry over a list where an engine holds several workers takes the
/// retry's form under every document, and is decided as [`decide`]
/// decides it under a document of another kind than the rotation's too:
/// under each preset that draws first, under the one that reads loads and
/// under the rotation behind a scorer, beside the rotation itself. The
/// fleets hold engines of two ranks and of three, under and over the size
/// a draw is asked from, and a retry names one rank of an engine or every
/// rank of one.
#[test]
fn a_retry_over_ranks_is_decided_as_before_under_every_kind_of_document() {
    let presets = [
        "random",
        "power_of_two",
        "passthrough",
        "least_load",
        "round_robin",
    ];
    let mut documents: Vec<(&str, PolicySpec)> = presets
        .into_iter()
        .map(|name| (name, PolicySpec::preset(name).expect("a built-in preset")))
        .collect();
    documents.push(("round-robin behind a scorer", rotation_behind_a_scorer()));
    let free = Constraints::default();
    for (engines, ranks) in [(2, 2), (3, 3), (DRAW_FROM, 2), (DRAW_FROM, 3)] {
        let listed = ranked_fleet(engines, ranks);
        let spec = applied("round_robin");
        let pool = PoolRecords::new(&listed, &spec, &DecisionClock::new());
        assert!(pool.has_ranks(), "{engines} engines of {ranks}: ranks");
        for state in [Fleet::Rests, Fleet::Differs, Fleet::Moves] {
            for (name, document) in &documents {
                let workers = ranked_fleet(engines, ranks);
                let id = |place: usize| worker_id(workers[place].as_ref());
                let tried = [
                    ("one rank", vec![id(1)]),
                    ("an engine's ranks", (0..ranks).map(id).collect()),
                ];
                for (named, tried) in &tried {
                    let at =
                        format!("{name}, {engines} engines of {ranks}, {state:?}, tried {named}");
                    assert_retried_over(document, &workers, (state, 0), tried, &free, false, &at);
                }
            }
        }
    }
}

/// How many records `decide` writes from worker objects, and its decision.
fn written(decide: impl FnOnce() -> Decision) -> (u32, Decision) {
    RECORDS_WRITTEN.with(|written| written.set(0));
    let decision = decide();
    (RECORDS_WRITTEN.with(Cell::get), decision)
}

/// Under the rotation a retry over a list at rest writes no record and
/// reads no worker object, at every size: the set of the workers not
/// tried takes its turn off the list's fixed rows. Its pick is no draw's,
/// its trace counts that set, and no target is the worker tried. Once a
/// worker of the list moved, every record is written once and the whole
/// pass decides, and the list rests again when the worker does.
#[test]
fn a_retry_at_rest_under_the_rotation_writes_no_record() {
    for size in [3, DRAW_FROM - 1, DRAW_FROM, 4 * DRAW_FROM] {
        let (spec, clock) = (applied("round_robin"), DecisionClock::new());
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let (tried, cx) = ([WorkerId::from_address(&url(1))], Constraints::default());
        let retried = || {
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let mut facts = RequestFacts {
                attempt: 1,
                tried: &tried,
                ..single()
            };
            written(|| decide_retried(spec.engine(), &pool, &workers, &live, &mut facts, &cx))
        };
        for turn in 0..2 * size {
            let (records, decision) = retried();
            let pick = decision.pick().expect("a pick");
            assert_eq!(records, 0, "{size} workers, turn {turn}: no record");
            assert!(!pick.trace.drew_first(), "{size} workers: no draw's");
            assert_eq!(pick.trace.survivors.get(), Some(size as u32 - 1));
            assert_eq!(pick.targets.len(), MAX_TARGETS.min(size - 1));
            assert!(pick.targets.iter().all(|target| target.id != tried[0]));
        }
        assert!(workers[0].set_overloaded(true));
        let (records, decision) = retried();
        assert_eq!(records, size as u32, "{size} workers: every record, once");
        let pick = decision.pick().expect("a pick");
        assert_eq!(pick.trace.survivors.get(), Some(size as u32 - 2));
        assert!(workers[0].set_overloaded(false));
        assert_eq!(retried().0, 0, "{size} workers: the list rests again");
    }
}

/// Over a list at rest the retries that name one worker go round the
/// other workers of the list, one turn each: a whole number of rounds
/// gives each of them the same count of leads, at every size.
#[test]
fn retries_at_rest_go_round_the_workers_not_tried() {
    const ROUNDS: usize = 3;
    for size in [3, DRAW_FROM, 4 * DRAW_FROM] {
        let (spec, clock) = (applied("round_robin"), DecisionClock::new());
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let (tried, cx) = ([WorkerId::from_address(&url(0))], Constraints::default());
        let mut leads = vec![0; size];
        let mut before = None;
        for _ in 0..ROUNDS * (size - 1) {
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let mut facts = RequestFacts {
                attempt: 1,
                tried: &tried,
                ..single()
            };
            let decision = decide_retried(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
            let (lead, _) = picked(&decision);
            // The next turn is the next worker not tried, in the list's
            // order.
            if let Some(before) = before {
                let next = if before as usize + 1 == size {
                    1
                } else {
                    before + 1
                };
                assert_eq!(lead, next, "{size} workers: the turn behind {before}");
            }
            before = Some(lead);
            leads[lead as usize] += 1;
        }
        let mut even = vec![ROUNDS; size];
        even[0] = 0;
        assert_eq!(leads, even, "{size} workers");
    }
}

/// A rotation whose profile lists no test of the workers tried keeps
/// them: its retries go round every worker of the list, the worker tried
/// among them, as the whole pass turns the whole list. So the set's turn
/// off the fixed rows, which leaves the workers tried, is asked of no
/// such profile ([`Engine::every_retry_turns`]), at rest or not.
#[test]
fn a_rotation_that_keeps_the_workers_tried_turns_them_too() {
    const ROUNDS: usize = 3;
    for size in [3, DRAW_FROM, 4 * DRAW_FROM] {
        let spec = applied_of(rotation_without(Some("not-tried")));
        let clock = DecisionClock::new();
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let (tried, cx) = ([WorkerId::from_address(&url(0))], Constraints::default());
        let mut leads = vec![0; size];
        for _ in 0..ROUNDS * size {
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let mut facts = RequestFacts {
                attempt: 1,
                tried: &tried,
                ..single()
            };
            let decision = decide_retried(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
            let (lead, _) = picked(&decision);
            leads[lead as usize] += 1;
        }
        assert_eq!(leads, vec![ROUNDS; size], "{size} workers");
    }
}

/// The engine's word on a retry's draw ([`Engine::drawn_retried`]). The
/// crate's own rotation's draw leaves a retry at every size of its pool
/// ([`RetryDraw::Turns`]), and no other picker's does. A picker that draws
/// first is handed its draw from its own floor up, and a profile that
/// scores every row is handed none. A request under a sessions rule that
/// carries a key is not left either: its draw claims.
#[test]
fn the_rotations_draw_alone_leaves_a_retry_to_its_sets_turn() {
    let clock = DecisionClock::new();
    let workers = fleet(DRAW_FROM);
    let tried = [WorkerId::from_address(&url(0))];
    let retry = RequestFacts {
        attempt: 1,
        tried: &tried,
        ..single()
    };
    let drawn = |spec: &AppliedSpec, facts: &RequestFacts<'_>, rows: usize| {
        let pool = PoolRecords::new(&workers, spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        spec.engine()
            .drawn_retried(facts, &pool.facts(&live, false), rows)
    };
    let left = |spec: &AppliedSpec, facts: &RequestFacts<'_>| {
        [3, DRAW_FROM, 4 * DRAW_FROM]
            .into_iter()
            .all(|rows| matches!(drawn(spec, facts, rows), RetryDraw::Turns(_)))
    };
    assert!(left(&applied("round_robin"), &retry));
    assert!(left(&applied_of(rotation_behind_a_scorer()), &retry));
    assert!(left(
        &applied_of(beside("round_robin", "power_of_two")),
        &retry
    ));
    for other in ["passthrough", "random", "power_of_two"] {
        let spec = applied(other);
        let at_floor = drawn(&spec, &retry, DRAW_FROM);
        assert!(
            matches!(at_floor, RetryDraw::Draws(Some(_))),
            "{other}: {at_floor:?}"
        );
        let under = drawn(&spec, &retry, 3);
        assert!(
            matches!(under, RetryDraw::Draws(None)),
            "{other}: {under:?}"
        );
    }
    let scored = drawn(&applied("least_load"), &retry, DRAW_FROM);
    assert!(matches!(scored, RetryDraw::Draws(None)), "{scored:?}");
    let two = applied_of(beside("power_of_two", "round_robin"));
    let beside_it = drawn(&two, &retry, DRAW_FROM);
    assert!(
        matches!(beside_it, RetryDraw::Draws(Some(_))),
        "{beside_it:?}"
    );
    let mut keyed = PolicySpec::preset("manual").expect("a built-in preset");
    for profile in keyed.profiles.values_mut() {
        profile.pick = PickSpec::from("round-robin");
    }
    let keyed = applied_of(keyed);
    let with_key = RequestFacts {
        session_key: Identity::hashed(7),
        ..retry
    };
    assert!(!left(&keyed, &with_key), "a key under a sessions rule");
    assert!(left(&keyed, &retry), "no key under that rule");
}

/// Under the floor of every profile's draw a retry's binding is resolved
/// for its set's turn where every profile of the document answers a retry
/// at rest so ([`Engine::every_retry_turns`]): the rotation alone. Under a
/// document that holds another kind of profile beside the rotation, a
/// retry under that floor is written whole, as before, at rest too. From
/// the floor up the rotation's retry takes its set's turn under either
/// document, and a retry under the other profile is written as its draw
/// asks.
#[test]
fn under_the_draws_floor_the_turn_is_asked_under_rotations_alone() {
    let rotation = applied("round_robin");
    let mixed = applied_of(beside("round_robin", "power_of_two"));
    let two = applied_of(beside("power_of_two", "round_robin"));
    assert!(rotation.engine().every_retry_turns());
    assert!(!mixed.engine().every_retry_turns());
    assert!(!two.engine().every_retry_turns());
    assert!(!applied_of(rotation_behind_a_scorer())
        .engine()
        .every_retry_turns());
    assert!(!applied("power_of_two").engine().every_retry_turns());
    // The turn leaves the workers tried, as the filter of that name does:
    // a rotation whose profile does not list it keeps them, and is asked
    // no such turn. A test of a row's health may be left out: every row
    // of a list at rest passes it.
    assert!(!applied_of(rotation_without(Some("not-tried")))
        .engine()
        .every_retry_turns());
    assert!(!applied_of(rotation_without(None))
        .engine()
        .every_retry_turns());
    assert!(applied_of(rotation_without(Some("healthy")))
        .engine()
        .every_retry_turns());

    let under = DRAW_FROM - 1;
    let cases = [
        ("the rotation alone", &rotation, under, 0),
        ("the rotation beside a pick of two", &mixed, under, under),
        ("the rotation alone", &rotation, DRAW_FROM, 0),
        ("the rotation beside a pick of two", &mixed, DRAW_FROM, 0),
        ("a pick of two beside the rotation", &two, under, under),
    ];
    for (name, spec, size, records) in cases {
        let clock = DecisionClock::new();
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, spec, &clock);
        let (tried, cx) = ([WorkerId::from_address(&url(1))], Constraints::default());
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts {
            attempt: 1,
            tried: &tried,
            ..single()
        };
        let (wrote, decision) =
            written(|| decide_retried(spec.engine(), &pool, &workers, &live, &mut facts, &cx));
        assert_eq!(wrote, records as u32, "{name}, {size} workers");
        let pick = decision.pick().expect("a pick");
        assert!(pick.targets.iter().all(|target| target.id != tried[0]));
    }
}

/// The list's word on which retries the form for one decides
/// ([`PoolRecords::turns_a_retry`]). Under a document of rotations alone
/// it is every retry from the draw's floor up, and under that floor a
/// retry over a list at rest that stands under no word of its host. It is
/// no retry under any other document: one under a profile of another kind
/// runs the code a first attempt runs.
#[test]
fn the_list_says_which_retries_take_the_form_for_one() {
    let clock = DecisionClock::new();
    let free = Constraints::default();
    let excluded = [WorkerId::from_address(&url(2))];
    let held = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    let rotation = applied("round_robin");
    let under = DRAW_FROM - 1;
    let cases = [
        (under, false, &free, true),
        (under, true, &free, false),
        (under, false, &held, false),
        (DRAW_FROM, false, &free, true),
        (DRAW_FROM, true, &free, true),
        (DRAW_FROM, false, &held, true),
    ];
    for (size, moved, cx, turns) in cases {
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, &rotation, &clock);
        if moved {
            assert!(workers[0].set_overloaded(true));
        }
        let said = pool.turns_a_retry(rotation.engine(), &workers, cx);
        assert_eq!(said, turns, "{size} workers, a worker moved: {moved}");
    }
    let others = [
        applied("power_of_two"),
        applied_of(beside("round_robin", "power_of_two")),
        applied_of(rotation_behind_a_scorer()),
    ];
    for other in &others {
        for size in [under, DRAW_FROM, 4 * DRAW_FROM] {
            let workers = fleet(size);
            let pool = PoolRecords::new(&workers, other, &clock);
            let said = pool.turns_a_retry(other.engine(), &workers, &free);
            assert!(!said, "{size} workers");
        }
    }
}
