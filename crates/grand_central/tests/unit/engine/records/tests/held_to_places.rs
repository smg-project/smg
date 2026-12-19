//! A request held to places, which is asked no draw: its decision is the
//! whole write's over the rows at its places.

use smg_worker::runtime::StallReason;

use super::{
    draws::{mixed_fleet, pair_filtered_by, targets},
    *,
};
use crate::{
    document::spec::{OverloadSpec, ProfileNames},
    engine::decision::{LiftedVeto, ShedReason},
};

/// The presets whose profile draws first.
const DRAWING: [&str; 4] = ["round_robin", "passthrough", "random", "power_of_two"];

/// Asserts that requests held to the places of `cx` are decided over
/// `workers` as the whole write decides them, target for target: the
/// decision of the host that asks a draw first ([`decide`]) beside the
/// decision over every record written first, under two engines of
/// `document` asked the same requests in the same order. `shaped` makes
/// each request of its seed. No decision of the host is a draw's.
fn assert_held_as_written<'a>(
    document: &PolicySpec,
    workers: &[Arc<dyn Worker>],
    loads: Option<&Arc<LoadSnapshot>>,
    cx: &Constraints<'_>,
    shaped: impl Fn(u64) -> RequestFacts<'a>,
    at: &str,
) {
    let (drawing, writing) = (applied_of(document.clone()), applied_of(document.clone()));
    let clock = DecisionClock::new();
    let drawn_pool = PoolRecords::new(workers, &drawing, &clock);
    let written_pool = PoolRecords::new(workers, &writing, &clock);
    let mut rows = Vec::new();
    let mut scratch = Scratch::default();
    for seed in 0..32u64 {
        let now = Instant::now();
        let request = shaped(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);

        let live = Live::at(drawing.engine(), &clock, now, loads, None);
        let mut facts = request;
        let held = decide(
            drawing.engine(),
            &drawn_pool,
            workers,
            &live,
            &mut facts,
            cx,
        );

        let live = Live::at(writing.engine(), &clock, now, loads, None);
        let mut facts = request;
        facts.now_micros = live.now_micros();
        let (written, pool_facts) = written_pool.write(workers, &live, &mut rows);
        let whole = writing
            .engine()
            .decide(&facts, &pool_facts, written, cx, &mut scratch);

        assert!(!held.trace().drew_first(), "{at}, seed {seed}: no draw's");
        assert_eq!(
            targets(&held),
            targets(&whole),
            "{at}, seed {seed}: the whole write's targets"
        );
        assert_eq!(
            matches!(held, Decision::Shed(_)),
            matches!(whole, Decision::Shed(_)),
            "{at}, seed {seed}"
        );
    }
}

/// A request held to places is decided as the whole write decides it, at
/// every size of its list, under each preset that draws: a first attempt,
/// and a retry that names the first worker tried. Under 16 workers such a
/// request is written whole, as every request that refuses a row is. From
/// 16 its host asks no draw of it either, and writes the list whole. The
/// fleets: every worker ready, and one whose states differ, with a report
/// of every worker, of the first half and of none.
#[test]
fn a_request_held_to_places_is_the_whole_writes_at_every_size() {
    /// A fleet of the case: its name, its workers and their reports.
    type Fleet<'a> = (
        &'a str,
        &'a [Arc<dyn Worker>],
        Option<&'a Arc<LoadSnapshot>>,
    );
    for size in [DRAW_FROM - 1, DRAW_FROM, DRAW_FROM + 1, 4 * DRAW_FROM] {
        let tried = [WorkerId::from_address(&url(0))];
        let last = size as u32 - 1;
        let (few, alone) = ([1, 2, 5, last - 1], [last]);
        let but_first: Vec<u32> = (1..=last).collect();
        let ready = fleet(size);
        let (mixed, all) = mixed_fleet(size);
        let queued: Vec<i32> = (0..size / 2).map(|at| (at as i32 % 9) * 300).collect();
        let (half, _) = reports(&queued, Duration::from_millis(5));
        let fleets: [Fleet<'_>; 4] = [
            ("every worker ready, no report", &ready[..], None),
            ("states that differ, a report each", &mixed[..], Some(&all)),
            ("states that differ, half reported", &mixed[..], Some(&half)),
            ("states that differ, no report", &mixed[..], None),
        ];
        let fresh = |seed| RequestFacts { seed, ..single() };
        let retry = |seed| RequestFacts {
            seed,
            attempt: 1,
            tried: &tried,
            ..single()
        };
        for (fleet, workers, loads) in fleets {
            for name in DRAWING {
                let document = PolicySpec::preset(name).expect("a built-in preset");
                let held = [
                    ("a few places", &few[..]),
                    ("every place but the first", &but_first[..]),
                    ("one place", &alone[..]),
                ];
                for (held, places) in held {
                    let cx = Constraints {
                        places: Some(places),
                        ..Constraints::default()
                    };
                    let at = format!("{name}, {size} workers, {fleet}, {held}");
                    assert_held_as_written(&document, workers, loads, &cx, fresh, &at);
                    let at = format!("{at}, a retry");
                    assert_held_as_written(&document, workers, loads, &cx, retry, &at);
                }
            }
        }
    }
}

/// From the draw's floor up a request held to places is asked no draw. A
/// thread that has decided such requests alone never made the rows a draw
/// asks about, and its targets stand among the places. The same thread's
/// next request, held to nothing, is its draw's and makes them.
#[test]
fn a_request_held_to_places_is_asked_no_draw() {
    const PLACES: [u32; 3] = [1, 2, 5];
    for name in DRAWING {
        for size in [DRAW_FROM, 4 * DRAW_FROM] {
            // The rows are the calling thread's own: each list is decided
            // by a thread that has decided nothing.
            let decided = std::thread::spawn(move || {
                let (spec, clock) = (applied(name), DecisionClock::new());
                let workers = fleet(size);
                let pool = PoolRecords::new(&workers, &spec, &clock);
                let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
                let held = Constraints {
                    places: Some(&PLACES),
                    ..Constraints::default()
                };
                let drawn_rows = || with_buffers(|buffers| buffers.rows.len());
                for seed in 0..8u64 {
                    let mut facts = RequestFacts { seed, ..single() };
                    let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &held);
                    let named = targets(&decision);
                    assert!(!decision.trace().drew_first(), "seed {seed}: no draw's");
                    assert!(!named.is_empty(), "seed {seed}: a pick");
                    assert!(
                        named.iter().all(|(place, _)| PLACES.contains(place)),
                        "seed {seed}: {named:?}"
                    );
                }
                assert_eq!(drawn_rows(), 0, "no row of a draw is made");
                let free = Constraints::default();
                let drew = decide(spec.engine(), &pool, &workers, &live, &mut single(), &free);
                assert!(drew.trace().drew_first(), "held to nothing: a draw");
                assert_eq!(drawn_rows(), size, "the draw's rows");
            });
            assert!(decided.join().is_ok(), "{name}, {size} workers");
        }
    }
}

/// From the draw's floor up, a request held to places under a preset that
/// draws has the records at its places written and no other, behind its
/// thread's first whole write of the list. Its pass opens with the places
/// and its stages read no row outside them: every other row of the
/// thread's buffer is overwritten here ahead of each decision, with a
/// record every filter of a row's health refuses, and each decision names
/// the targets of the decision over every record written first.
#[test]
fn a_request_held_to_places_reads_the_rows_at_its_places_alone() {
    const PLACES: [u32; 4] = [1, 2, 5, 9];
    for name in DRAWING {
        for size in [DRAW_FROM, 4 * DRAW_FROM] {
            // The rows are the calling thread's own: each list is decided
            // by a thread that has decided nothing.
            let decided = std::thread::spawn(move || {
                let document = PolicySpec::preset(name).expect("a built-in preset");
                let (holding, writing) = (applied_of(document.clone()), applied_of(document));
                let clock = DecisionClock::new();
                let (workers, loads) = mixed_fleet(size);
                let held_pool = PoolRecords::new(&workers, &holding, &clock);
                let written_pool = PoolRecords::new(&workers, &writing, &clock);
                let cx = Constraints {
                    places: Some(&PLACES),
                    ..Constraints::default()
                };
                let refused = Health {
                    healthy: false,
                    breaker_open: true,
                    stalled: true,
                    draining: true,
                    overloaded: true,
                };
                let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
                for seed in 0..32u64 {
                    let now = Instant::now();
                    let request = RequestFacts {
                        seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                        ..single()
                    };
                    with_buffers(|buffers| {
                        for (at, row) in (0u32..).zip(buffers.whole.iter_mut()) {
                            if !PLACES.contains(&at) {
                                row.health = refused;
                                row.in_flight = u32::MAX;
                            }
                        }
                    });

                    let live = Live::at(holding.engine(), &clock, now, Some(&loads), None);
                    let mut facts = request;
                    RECORDS_WRITTEN.with(|written| written.set(0));
                    let held = decide(
                        holding.engine(),
                        &held_pool,
                        &workers,
                        &live,
                        &mut facts,
                        &cx,
                    );
                    let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                    // The thread's first decision finds no rows standing.
                    let places = if seed == 0 { size } else { PLACES.len() };
                    assert_eq!(read, places, "seed {seed}: the records written");

                    let live = Live::at(writing.engine(), &clock, now, Some(&loads), None);
                    let mut facts = request;
                    facts.now_micros = live.now_micros();
                    let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
                    let whole =
                        writing
                            .engine()
                            .decide(&facts, &pool_facts, written, &cx, &mut scratch);

                    assert!(!held.trace().drew_first(), "seed {seed}: no draw's");
                    assert!(!targets(&whole).is_empty(), "seed {seed}: a pick");
                    assert_eq!(
                        targets(&held),
                        targets(&whole),
                        "seed {seed}: the whole write's targets"
                    );
                }
            });
            assert!(decided.join().is_ok(), "{name}, {size} workers");
        }
    }
}

/// A request held to places is written whole on every other road: under
/// the draw's floor, under a preset whose profile does not draw, a stage
/// of which may read another row, held to more than a third of its list,
/// where the whole write is the cheaper one, and under a profile that
/// holds a filter the engine does not fold into its one test of a row.
#[test]
fn a_request_held_to_places_is_written_whole_on_every_other_road() {
    const FEW: [u32; 3] = [1, 2, 5];
    const MANY: [u32; 6] = [1, 2, 5, 9, 11, 14];
    for (name, size, places) in [
        ("round_robin", DRAW_FROM - 1, &FEW[..]),
        ("power_of_two", DRAW_FROM - 1, &FEW[..]),
        ("least_load", 4 * DRAW_FROM, &FEW[..]),
        ("round_robin", DRAW_FROM, &MANY[..]),
        ("power_of_two", DRAW_FROM, &MANY[..]),
    ] {
        let decided = std::thread::spawn(move || {
            let (spec, clock) = (applied(name), DecisionClock::new());
            let workers = fleet(size);
            let pool = PoolRecords::new(&workers, &spec, &clock);
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let held = Constraints {
                places: Some(places),
                ..Constraints::default()
            };
            for seed in 0..4u64 {
                let mut facts = RequestFacts { seed, ..single() };
                RECORDS_WRITTEN.with(|written| written.set(0));
                let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &held);
                let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                assert_eq!(read, size, "seed {seed}: every record");
                let named = targets(&decision);
                assert!(
                    !named.is_empty() && named.iter().all(|(place, _)| places.contains(place)),
                    "seed {seed}: {named:?}"
                );
            }
        });
        assert!(decided.join().is_ok(), "{name}, {size} workers");
    }

    // A profile that holds a filter the engine does not fold into its one
    // test of a row, here the room rule, draws from the floor on: the
    // request below is its draw's but for the places. Such a filter may be
    // a host's own, which is handed the whole list and may read any row of
    // it, so every record is written.
    let decided = std::thread::spawn(|| {
        let rule = FilterSpec::Params(FilterStage::HasRoom(HasRoomParams {
            used: [("load.waiting_uncached_tokens".to_owned(), 1.0)].into(),
            capacity_per_worker: Some(Capacity::Fixed(1_000.0)),
            headroom: 0.0,
            capacity: None,
        }));
        let ((spec, _), clock) = (pair_filtered_by(Some(rule)), DecisionClock::new());
        let size = 4 * DRAW_FROM;
        let workers = fleet(size);
        let (loads, _) = reports(&vec![50; size], Duration::from_millis(5));
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let held = Constraints {
            places: Some(&FEW),
            ..Constraints::default()
        };
        let unsaid = pool.facts(&live, false);
        let drawn = spec.engine().drawn_for(&single(), &unsaid, size);
        assert!(drawn.is_some(), "a draw's but for the places");
        for seed in 0..4u64 {
            let mut facts = RequestFacts { seed, ..single() };
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &held);
            let read = RECORDS_WRITTEN.with(Cell::get) as usize;
            assert_eq!(read, size, "seed {seed}: every record");
            let named = targets(&decision);
            assert!(
                !named.is_empty() && named.iter().all(|(place, _)| FEW.contains(place)),
                "seed {seed}: {named:?}"
            );
        }
    });
    assert!(decided.join().is_ok(), "the room rule");
}

/// How the workers at a request's places are refused
/// ([`decide_over_older_rows`]).
#[derive(Clone, Copy, Debug)]
enum Refused {
    NotReady,
    Over,
    Doubted,
}

/// What a case reads of a decision ([`answer`]): its kind, a shed's reason
/// and the stage that emptied the list, its targets and the veto lifted
/// for them.
type Answer = (
    u8,
    Option<ShedReason>,
    &'static str,
    Vec<(u32, WorkerId)>,
    LiftedVeto,
);

/// What a case reads of `decision`.
fn answer(decision: &Decision) -> Answer {
    let (kind, reason, stage) = match decision {
        Decision::Pick(_) => (0, None, ""),
        Decision::Shed(shed) => (1, Some(shed.reason), shed.emptied_by),
        Decision::Queue(_) => (2, None, ""),
    };
    (
        kind,
        reason,
        stage,
        targets(decision),
        decision.trace().lifted,
    )
}

/// Eight requests held to three places of sixteen workers under the preset
/// `name`, each place refused as `refused` says, under a binding that sheds
/// (`shed`) or steers. Two rows at no place are older than their workers:
/// with `older`, the rows say one is over its thresholds and one doubted
/// where the workers say neither; without it the workers say so, behind
/// the thread's whole write, and the rows do not. Asserts that each
/// decision is the one over every record written first ([`answer`]), and
/// that the records at the places alone were written for it.
fn decide_over_older_rows(name: &str, shed: bool, refused: Refused, older: bool) {
    const PLACES: [u32; 3] = [1, 2, 5];
    const OVER: usize = 8;
    const DOUBTED: usize = 11;
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    if shed {
        let binding = document.bindings.first_mut();
        binding.expect("the preset's binding").overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    let (holding, writing) = (applied_of(document.clone()), applied_of(document));
    let clock = DecisionClock::new();
    let workers = fleet(DRAW_FROM);
    for place in PLACES {
        let worker = &workers[place as usize];
        match refused {
            Refused::NotReady => worker.set_status(WorkerStatus::NotReady),
            Refused::Over => {
                worker.set_overloaded(true);
            }
            Refused::Doubted => {
                worker.set_stall(Some(StallReason::Wedged));
            }
        }
    }
    let held_pool = PoolRecords::new(&workers, &holding, &clock);
    let written_pool = PoolRecords::new(&workers, &writing, &clock);
    let cx = Constraints {
        places: Some(&PLACES),
        ..Constraints::default()
    };
    let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
    for seed in 0..8u64 {
        let now = Instant::now();
        let request = RequestFacts {
            seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            ..single()
        };
        if seed == 1 && !older {
            // The thread's whole write is behind it: the two workers turn.
            workers[OVER].set_overloaded(true);
            workers[DOUBTED].set_stall(Some(StallReason::Wedged));
        }
        if seed > 0 && older {
            with_buffers(|buffers| {
                buffers.whole[OVER].health.overloaded = true;
                buffers.whole[DOUBTED].health.stalled = true;
            });
        }

        let live = Live::at(holding.engine(), &clock, now, None, None);
        let mut facts = request;
        RECORDS_WRITTEN.with(|written| written.set(0));
        let held = decide(
            holding.engine(),
            &held_pool,
            &workers,
            &live,
            &mut facts,
            &cx,
        );
        let read = RECORDS_WRITTEN.with(Cell::get) as usize;
        // The thread's first decision finds no rows standing.
        let places = if seed == 0 { DRAW_FROM } else { PLACES.len() };
        assert_eq!(read, places, "seed {seed}: the records written");

        let live = Live::at(writing.engine(), &clock, now, None, None);
        let mut facts = request;
        facts.now_micros = live.now_micros();
        let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
        let whole = writing
            .engine()
            .decide(&facts, &pool_facts, written, &cx, &mut scratch);
        assert_eq!(answer(&held), answer(&whole), "seed {seed}");
    }
}

/// Where a hard filter refuses every place, the engine's rule for such a
/// list reads the rows at its places: whether one is over its thresholds,
/// and whether one is doubted. On this road a row at no place holds what the
/// thread's last whole write left on it. Here one such row reads over its
/// thresholds and one doubted where their workers say neither now, and
/// then the other way about. Under a binding that steers and one that
/// sheds, over places that are not ready, over their thresholds and
/// doubted, each decision is the one over every record written first: its
/// kind, the stage that emptied the list, its targets and the veto lifted
/// for them.
#[test]
fn a_request_whose_every_place_is_refused_is_the_whole_writes_over_older_rows() {
    for name in ["round_robin", "power_of_two"] {
        for shed in [false, true] {
            for refused in [Refused::NotReady, Refused::Over, Refused::Doubted] {
                for older in [true, false] {
                    // The rows are the calling thread's own: each list is
                    // decided by a thread that has decided nothing.
                    let decided = std::thread::spawn(move || {
                        decide_over_older_rows(name, shed, refused, older);
                    });
                    assert!(
                        decided.join().is_ok(),
                        "{name}, a binding that sheds: {shed}, places {refused:?}, the rows say \
                         it: {older}"
                    );
                }
            }
        }
    }
}

/// The cache-aware preset draws for a request that names rows, so such a
/// request held to places has the records at its places written and no
/// other, as under a preset that draws for every request. A holder and a
/// warming row named at no place have no record written for them: every
/// row outside the places is overwritten here ahead of each decision, its
/// report with it, and each decision names the targets of the decision
/// over every record written first. So no stage of the preset reads a row
/// its pass did not keep, a row the request names either.
#[test]
fn a_request_that_names_rows_held_to_places_reads_the_rows_at_its_places_alone() {
    const PLACES: [u32; 4] = [1, 2, 5, 9];
    // A holder and a warming row at no place, by the list's size.
    for (size, away, warm) in [(DRAW_FROM, 12, 14), (4 * DRAW_FROM, 40, 17)] {
        // The rows are the calling thread's own: each list is decided by a
        // thread that has decided nothing.
        let decided = std::thread::spawn(move || {
            let holders = [
                AffinityHolder {
                    row: 9,
                    overlap_blocks: 12,
                    predicted_blocks: 0,
                },
                AffinityHolder {
                    row: away,
                    overlap_blocks: 30,
                    predicted_blocks: 0,
                },
            ];
            let warming = [warm];
            let named = AffinityRows {
                holders: &holders,
                warming: &warming,
                ..AffinityRows::default()
            };
            let document = PolicySpec::preset("cache_aware").expect("a built-in preset");
            let (holding, writing) = (applied_of(document.clone()), applied_of(document));
            let clock = DecisionClock::new();
            let (workers, loads) = mixed_fleet(size);
            let held_pool = PoolRecords::new(&workers, &holding, &clock);
            let written_pool = PoolRecords::new(&workers, &writing, &clock);
            let cx = Constraints {
                places: Some(&PLACES),
                ..Constraints::default()
            };
            let refused = Health {
                healthy: false,
                breaker_open: true,
                stalled: true,
                draining: true,
                overloaded: true,
            };
            let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
            for seed in 0..32u64 {
                let now = Instant::now();
                let request = RequestFacts {
                    seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                    named: Some(named),
                    ..single()
                };
                with_buffers(|buffers| {
                    for (at, row) in (0u32..).zip(buffers.whole.iter_mut()) {
                        if !PLACES.contains(&at) {
                            row.health = refused;
                            row.in_flight = u32::MAX;
                            row.load = None;
                        }
                    }
                });

                let live = Live::at(holding.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                let unsaid = held_pool.facts(&live, false);
                let drawn = holding.engine().drawn_for(&facts, &unsaid, held_pool.len());
                assert!(drawn.is_some(), "seed {seed}: a draw's but for the places");
                RECORDS_WRITTEN.with(|written| written.set(0));
                let held = decide(
                    holding.engine(),
                    &held_pool,
                    &workers,
                    &live,
                    &mut facts,
                    &cx,
                );
                let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                // The thread's first decision finds no rows standing.
                let places = if seed == 0 { size } else { PLACES.len() };
                assert_eq!(read, places, "seed {seed}: the records written");

                let live = Live::at(writing.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                facts.now_micros = live.now_micros();
                let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
                let whole =
                    writing
                        .engine()
                        .decide(&facts, &pool_facts, written, &cx, &mut scratch);

                assert!(!held.trace().drew_first(), "seed {seed}: no draw's");
                assert!(!targets(&whole).is_empty(), "seed {seed}: a pick");
                assert_eq!(
                    targets(&held),
                    targets(&whole),
                    "seed {seed}: the whole write's targets"
                );
            }
        });
        assert!(decided.join().is_ok(), "{size} workers");
    }
}

/// A request its binding's canary leaves is its binding's own profile's
/// draw, by the form that asks the canary where the decision finds the
/// binding ([`decide_by_request`]). Held to places, such a request has the
/// records at its places written and no other, and names the targets of
/// the engine's decision by that form over every record written first. A
/// request the canary takes is written whole, and so is the thread's first.
#[test]
fn a_request_a_canary_leaves_held_to_places_reads_the_rows_at_its_places_alone() {
    use crate::document::spec::CanarySpec;

    const PLACES: [u32; 4] = [1, 2, 5, 9];
    for size in [DRAW_FROM, 4 * DRAW_FROM] {
        // The rows are the calling thread's own: each list is decided by a
        // thread that has decided nothing.
        let decided = std::thread::spawn(move || {
            // The canary's profile is a copy of the binding's own: half
            // the requests that carry no key are the canary's.
            let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
            let own = document.bindings[0]
                .profile
                .as_ref()
                .and_then(ProfileNames::one);
            let own = own.expect("a binding of one profile");
            let copy = document.profiles.get(own).expect("the profile it names");
            let copy = copy.clone();
            document.profiles.insert("next".into(), copy);
            let share = r#"{ "profile": "next", "percent": 50 }"#;
            let share: CanarySpec = serde_json::from_str(share).expect("a canary");
            document.bindings[0].canary = Some(share);
            let (holding, writing) = (applied_of(document.clone()), applied_of(document));
            let clock = DecisionClock::new();
            let (workers, loads) = mixed_fleet(size);
            let held_pool = PoolRecords::new(&workers, &holding, &clock);
            let written_pool = PoolRecords::new(&workers, &writing, &clock);
            let cx = Constraints {
                places: Some(&PLACES),
                ..Constraints::default()
            };
            let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
            let (mut left, mut taken) = (0, 0);
            for seed in 0..32u64 {
                let now = Instant::now();
                let request = RequestFacts {
                    seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                    ..single()
                };

                let live = Live::at(holding.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                let unsaid = held_pool.facts(&live, false);
                let leaves = holding
                    .engine()
                    .drawn_by_request(&facts, &unsaid, held_pool.len())
                    .is_some();
                RECORDS_WRITTEN.with(|written| written.set(0));
                let held = decide_by_request(
                    holding.engine(),
                    &held_pool,
                    &workers,
                    &live,
                    &mut facts,
                    &cx,
                );
                let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                // The thread's first decision finds no rows standing.
                let places = if leaves && seed > 0 {
                    PLACES.len()
                } else {
                    size
                };
                assert_eq!(read, places, "seed {seed}: the records written");
                left += usize::from(leaves);
                taken += usize::from(!leaves);

                let live = Live::at(writing.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                facts.now_micros = live.now_micros();
                let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
                let whole = writing.engine().decide_by_request(
                    &facts,
                    &pool_facts,
                    written,
                    &cx,
                    &mut scratch,
                );

                assert!(!held.trace().drew_first(), "seed {seed}: no draw's");
                assert!(!targets(&whole).is_empty(), "seed {seed}: a pick");
                assert_eq!(
                    targets(&held),
                    targets(&whole),
                    "seed {seed}: the whole write's targets"
                );
            }
            assert!(
                left > 0 && taken > 0,
                "the canary leaves {left} requests and takes {taken}"
            );
        });
        assert!(decided.join().is_ok(), "{size} workers");
    }
}
