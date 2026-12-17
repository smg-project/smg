//! `decide_retried` must match `decide` in decision kind, targets and trace.
//! The comparison uses separate engines with the same spec, workers and retry order
//! so both rotations advance alike.

use super::*;
use crate::engine::{decision::MAX_TARGETS, framework::RetryDraw, Identity};

#[derive(Clone, Copy, Debug)]
enum Fleet {
    /// All workers stay ready throughout the retries.
    Rests,
    /// One worker in five not ready, and one in seven overloaded.
    Differs,
    /// All workers stay ready. One is overloaded for part of the run.
    Moves,
}

const RETRIES: u64 = 40;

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

/// The first `shape.1` workers have reports. With `unread`, the caller skips the trace's best row.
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

/// The scorer forces a full pass over survivors while keeping the built-in rotation.
fn rotation_behind_a_scorer() -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    for profile in document.profiles.values_mut() {
        profile.score.push("least-load".into());
    }
    document
}

/// `None` removes all filters, leaving the built-in rotation.
fn rotation_without(filter: Option<&str>) -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .retain(|entry| filter.is_some_and(|name| entry.name() != name));
    }
    document
}

/// The earlier binding matches another model so `MODEL` still selects `preset`.
fn beside(preset: &str, other: &str) -> PolicySpec {
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    let lent = PolicySpec::preset(other).expect("a built-in preset");
    let profile = lent.profiles.into_values().next().expect("its profile");
    document.profiles.insert("beside".to_owned(), profile);
    let mut binding = document.bindings[0].clone();
    binding.profile = Some("beside".into());
    "another-model".clone_into(&mut binding.matcher.model);
    document.bindings.insert(0, binding);
    document
}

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

/// Held places, an exclusion or a veto beside the rows rule out a turn over fixed rows.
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

/// `None` keeps the preset's random assignment for new keys. Keyless requests use the rotation.
fn rotation_under_a_sessions_rule(assignment: Option<Assignment>) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    for profile in document.profiles.values_mut() {
        profile.pick = PickSpec::from("round-robin");
    }
    if let Some(assignment) = assignment {
        document.rule_mut(0).expect("the preset's rule").assignment = assignment;
    }
    document
}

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

/// Keep each engine's ranks adjacent.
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

/// Multiple ranks per engine require the retry path even for profiles without a rotation.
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

/// With one worker tried, the preset can rotate at rest on fixed rows without reading objects.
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

/// At rest, retries naming the same worker give each other worker one lead per round.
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

/// The fixed-row turn skips tried workers, so omitting `not-tried` requires the whole pass.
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

/// With a key, the manual preset's sessions rule prevents `RetryDraw::Turns` here.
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

/// Below `DRAW_FROM`, adding a power-of-two profile forces a whole write even at rest.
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
    // At rest every row passes `healthy`, so that filter is optional.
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

/// `turns_a_retry` requires `every_retry_turns`. Below the draw floor the list must rest too.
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
