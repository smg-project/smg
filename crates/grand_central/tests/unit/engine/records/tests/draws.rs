//! The draw, which writes a worker's record when it asks about the worker:
//! the floor it draws from, and its targets beside the whole write's.

use smg_worker::runtime::StallReason;

use super::*;
use crate::{
    document::spec::{OverloadSpec, ProfileNames, ShadowSpec},
    engine::decision::{LiftedVeto, ShedReason},
};

/// Every target of a decision, by position and id; none for a shed.
fn targets(decision: &Decision) -> Vec<(u32, WorkerId)> {
    decision.pick().map_or_else(Vec::new, |pick| {
        pick.targets
            .iter()
            .map(|target| (target.position, target.id))
            .collect()
    })
}

/// A fleet of `workers` whose reports and states differ worker by worker:
/// queued work that falls and rises over the list, one worker in seven not
/// ready, one in eleven overloaded, and a few requests in flight.
fn mixed_fleet(workers: usize) -> (Vec<Arc<dyn Worker>>, Arc<LoadSnapshot>) {
    let fleet = fleet(workers);
    for (at, worker) in fleet.iter().enumerate() {
        if at % 7 == 3 {
            worker.set_status(WorkerStatus::NotReady);
        }
        if at % 11 == 5 {
            worker.set_overloaded(true);
        }
        for _ in 0..at % 4 {
            worker.increment_load();
        }
    }
    let queued: Vec<i32> = (0..workers)
        .map(|at| ((at * 37 + 11) % 97) as i32 * 40)
        .collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    (fleet, loads)
}

/// Asserts that, for `seeds` seeds, the decision that writes a worker's
/// record when its draw asks about the worker ([`decide`]) hands out the
/// targets of the decision over every worker's record written first, under
/// two engines of `document` asked the same requests in the same order.
/// `converted` says whether the drawing side's list holds its snapshot's
/// rows before the draws: a draw then copies a worker's report from them,
/// and looks the report up itself where the list holds none. Returns how
/// many of the decisions were a draw's.
fn assert_drawn_as_written(
    document: &PolicySpec,
    workers: &[Arc<dyn Worker>],
    loads: &Arc<LoadSnapshot>,
    named: Option<AffinityRows<'_>>,
    seeds: u64,
    converted: bool,
) -> usize {
    let (drawing, writing) = (applied_of(document.clone()), applied_of(document.clone()));
    let clock = DecisionClock::new();
    let drawn_pool = PoolRecords::new(workers, &drawing, &clock);
    let written_pool = PoolRecords::new(workers, &writing, &clock);
    let cx = Constraints::default();
    let mut rows = Vec::new();
    if converted {
        let live = Live::at(drawing.engine(), &clock, Instant::now(), Some(loads), None);
        let _ = drawn_pool.write(workers, &live, &mut rows);
    }
    assert_eq!(held(&drawn_pool).is_some(), converted);
    let mut scratch = Scratch::default();
    let mut draws = 0;
    for seed in 0..seeds {
        let now = Instant::now();
        let request = RequestFacts {
            seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            named,
            ..single()
        };

        let live = Live::at(drawing.engine(), &clock, now, Some(loads), None);
        let mut facts = request;
        let unsaid = drawn_pool.facts(&live, false);
        draws += usize::from(
            drawing
                .engine()
                .drawn_for(&facts, &unsaid, drawn_pool.len())
                .is_some(),
        );
        let drawn = decide(
            drawing.engine(),
            &drawn_pool,
            workers,
            &live,
            &mut facts,
            &cx,
        );

        let live = Live::at(writing.engine(), &clock, now, Some(loads), None);
        let mut facts = request;
        facts.now_micros = live.now_micros();
        let (written, pool_facts) = written_pool.write(workers, &live, &mut rows);
        let whole = writing
            .engine()
            .decide(&facts, &pool_facts, written, &cx, &mut scratch);

        assert_eq!(
            targets(&drawn),
            targets(&whole),
            "seed {seed}: the draw before the records and the whole write hand out the same targets"
        );
        assert_eq!(
            matches!(drawn, Decision::Shed(_)),
            matches!(whole, Decision::Shed(_))
        );
    }
    // Where every decision was a draw's, the list was converted one time, ahead
    // of them or by them: the targets above are the whole write's either side.
    if draws as u64 == seeds {
        assert_eq!(drawn_pool.conversions(), 1);
    }
    draws
}

#[test]
fn a_draw_before_the_records_hands_out_the_whole_writes_targets() {
    let (workers, loads) = mixed_fleet(64);
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    let mut count_first = preset("power_of_two");
    for profile in count_first.profiles.values_mut() {
        profile.pick = PickSpec::from("power-of-two-count-first");
    }
    for (name, document) in [
        ("power_of_two", preset("power_of_two")),
        ("power-of-two-count-first", count_first),
        ("random", preset("random")),
        ("passthrough", preset("passthrough")),
        ("round_robin", preset("round_robin")),
    ] {
        for converted in [false, true] {
            let draws = assert_drawn_as_written(&document, &workers, &loads, None, 400, converted);
            assert_eq!(draws, 400, "{name}: every decision is its draw's");
        }
    }

    // The sampled best draws for a request that names rows, and the rows
    // named join the rows drawn: their records are written too.
    let holders = [
        AffinityHolder {
            row: 9,
            overlap_blocks: 12,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 40,
            overlap_blocks: 3,
            predicted_blocks: 0,
        },
    ];
    let named = AffinityRows {
        holders: &holders,
        warming: &[17],
        ..AffinityRows::default()
    };
    let document = preset("cache_aware");
    for converted in [false, true] {
        let draws =
            assert_drawn_as_written(&document, &workers, &loads, Some(named), 400, converted);
        assert_eq!(
            draws, 400,
            "cache_aware: a request that names rows is drawn for"
        );
    }
    // A request that names none is the whole pass's, and decides the same.
    assert_eq!(
        assert_drawn_as_written(&document, &workers, &loads, None, 50, false),
        0
    );
}

/// Under a temperature or a decay the cache-aware preset weighs every
/// holder: its lists are named whole beside its sample of sixteen. A
/// request named no more rows than the sample in each list is its draw's,
/// before the records as behind them, and each row named has its record
/// written beside the rows drawn. A request named one row more in either
/// list is no draw's: every record is written first, and the decision is
/// the one the engine makes over them.
#[test]
fn a_profile_that_weighs_every_holder_draws_before_the_records_within_its_sample() {
    use crate::document::spec::{ScoreSpec, ScoreStage};

    let (workers, loads) = mixed_fleet(64);
    let holders: Vec<AffinityHolder> = (0..17)
        .map(|at| AffinityHolder {
            row: at * 3 + 1,
            overlap_blocks: if at < 8 { 12 } else { 6 },
            predicted_blocks: 0,
        })
        .collect();
    let warming: Vec<u32> = (0..17).map(|at| at * 3 + 2).collect();
    let named = |held: usize, warm: usize| AffinityRows {
        holders: &holders[..held],
        warming: &warming[..warm],
        ..AffinityRows::default()
    };
    for (temperature, decay) in [(Some(1.0), None), (None, Some(0.5))] {
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        for profile in document.profiles.values_mut() {
            for stage in &mut profile.score {
                if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                    (prefix.temperature, prefix.decay) = (temperature, decay);
                }
            }
        }
        let sample = applied_of(document.clone())
            .engine()
            .sample_for(MODEL, Phase::Single);
        assert_eq!(sample, 16, "{temperature:?} {decay:?}: the sample stands");
        for converted in [false, true] {
            let within = Some(named(16, 16));
            let draws =
                assert_drawn_as_written(&document, &workers, &loads, within, 400, converted);
            assert_eq!(draws, 400, "{temperature:?} {decay:?}: within the sample");
        }
        for past in [named(17, 1), named(2, 17)] {
            let draws =
                assert_drawn_as_written(&document, &workers, &loads, Some(past), 100, false);
            assert_eq!(draws, 0, "{temperature:?} {decay:?}: past the sample");
        }
    }
}

#[test]
fn a_draw_that_keeps_nobody_widens_to_every_record() {
    // One worker in sixty-four is ready: nearly every draw of two lands on
    // refused workers alone, and the whole pass finds the one.
    let (workers, loads) = mixed_fleet(64);
    for (at, worker) in workers.iter().enumerate() {
        if at != 29 {
            worker.set_status(WorkerStatus::NotReady);
        }
    }
    let document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    assert_drawn_as_written(&document, &workers, &loads, None, 200, false);
    assert_drawn_as_written(&document, &workers, &loads, None, 200, true);

    let spec = applied_of(document);
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let mut facts = single();
    let decision = decide(
        spec.engine(),
        &pool,
        &workers,
        &live,
        &mut facts,
        &Constraints::default(),
    );
    assert_eq!(picked(&decision).0, 29);
}

/// Under the floor every profile draws from, a pick of two draws only over
/// a list whose every worker publishes its routing state available. A list
/// with a worker that does not is written whole, as every list of that size
/// was before a pick of two drew there: no refused row costs it a draw, and
/// the decision reads the routing state of every worker. From that floor on
/// a draw is asked of every list, as it was.
#[test]
fn a_pick_of_two_draws_under_the_floor_only_over_a_list_that_stands() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let decided = |workers: &Vec<Arc<dyn Worker>>| {
        let pool = PoolRecords::new(workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        decide(
            spec.engine(),
            &pool,
            workers,
            &live,
            &mut single(),
            &Constraints::default(),
        )
    };
    for size in [WRITTEN_PAIR_FROM, DRAW_FROM - 1, DRAW_FROM] {
        let workers = fleet(size);
        let all = decided(&workers);
        assert!(all.trace().drew_first(), "{size} workers, each available");
        assert_eq!(all.pick().expect("a pick").targets.len(), 2);

        workers[size - 1].set_status(WorkerStatus::NotReady);
        let one_out = decided(&workers);
        assert_eq!(
            one_out.trace().drew_first(),
            size >= DRAW_FROM,
            "{size} workers, one not available"
        );
        assert_eq!(one_out.pick().expect("a pick").targets.len(), 2);
    }
}

/// The floor a pick of two draws from, by its number: seven workers are
/// written whole and read by the pass, and of eight the two drawn alone
/// are written.
#[test]
fn a_pick_of_two_draws_over_eight_workers_and_not_over_seven() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let engine = spec.engine();
    let live = Live::at(engine, &clock, Instant::now(), None, None);
    let cx = Constraints::default();
    let mut facts = single();
    facts.now_micros = live.now_micros();

    let seven = fleet(7);
    let pool = PoolRecords::new(&seven, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(engine.drawn_for(&facts, &unsaid, pool.len()).is_none());
    let whole = decide(engine, &pool, &seven, &live, &mut single(), &cx);
    assert!(!whole.trace().drew_first(), "seven workers: the pass");
    assert_eq!(whole.pick().expect("a pick").targets.len(), 2);

    let eight = fleet(8);
    let pool = PoolRecords::new(&eight, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    let drawn = engine.drawn_for(&facts, &unsaid, pool.len());
    let written = Cell::new(0);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        written.set(written.get() + 1);
        *row = *fixed;
        live.write::<false>(eight[fixed.position as usize].as_ref(), row);
    };
    let mut rows = vec![Candidate::default(); pool.len()];
    let decision = engine.decide_drawn::<false>(
        drawn.expect("a pick of two over eight workers is its draw's"),
        &facts,
        &unsaid,
        pool.fixed(),
        &mut rows,
        &mut write,
        &cx,
        &mut Scratch::default(),
    );
    assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
    assert_eq!(written.get(), 2, "two records of 8");
    let drew = decide(engine, &pool, &eight, &live, &mut single(), &cx);
    assert!(drew.trace().drew_first(), "eight workers: a draw");
}

/// The model the pick-of-two profile is bound to beside another profile
/// ([`pair_alone_and_beside`]).
const PAIR_MODEL: &str = "pair-model";

/// The pick-of-two preset alone, and its profile bound to [`PAIR_MODEL`]
/// beside the least-load preset: under the draw's floor of every profile
/// the second document asks no draw, so its decision is the whole pass's.
fn pair_alone_and_beside() -> (AppliedSpec, AppliedSpec) {
    pair_filtered_by(None)
}

/// [`pair_alone_and_beside`] with `filter` behind the pick-of-two profile's
/// own filters, in both documents.
fn pair_filtered_by(filter: Option<FilterSpec>) -> (AppliedSpec, AppliedSpec) {
    let mut alone = PolicySpec::preset("power_of_two").expect("a built-in preset");
    let mut mixed = PolicySpec::preset("least_load").expect("a built-in preset");
    let mut bound = alone.bindings[0].clone();
    let named = bound.profile.replace("pair".into());
    let named = named.as_ref().and_then(ProfileNames::one);
    let pair = alone
        .profiles
        .get_mut(named.expect("a binding of one profile"))
        .expect("the profile it names");
    pair.filter.extend(filter);
    mixed.profiles.insert("pair".to_owned(), pair.clone());
    PAIR_MODEL.clone_into(&mut bound.matcher.model);
    mixed.bindings.insert(0, bound);
    (applied_of(alone), applied_of(mixed))
}

/// Under the draw's floor of every profile a pick of two is its draw's only
/// where no filter refuses a row. A request that names a worker tried or
/// excluded, carries a session key, is held to places or stands under a
/// veto of its host is written whole, and its targets are the whole pass's
/// for that seed: the ones the same profile hands out beside another kind,
/// where no draw is asked. A request that refuses nothing draws, and hands
/// out the same.
#[test]
fn a_request_that_refuses_a_row_is_the_whole_pass_under_the_floor_to_the_seed() {
    let (alone, mixed) = pair_alone_and_beside();
    let clock = DecisionClock::new();
    for size in [WRITTEN_PAIR_FROM, WRITTEN_PAIR_FROM + 1, DRAW_FROM - 1] {
        let workers = fleet(size);
        let ids: Vec<WorkerId> = (0..2).map(|at| WorkerId::from_address(&url(at))).collect();
        let decided = |spec: &AppliedSpec, facts: RequestFacts<'_>, cx: &Constraints<'_>| {
            let pool = PoolRecords::new(&workers, spec, &clock);
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let mut facts = facts;
            decide(spec.engine(), &pool, &workers, &live, &mut facts, cx)
        };
        let plain = Constraints::default();
        let excluded = Constraints {
            excluded: &ids[..1],
            ..Constraints::default()
        };
        let places = Constraints {
            places: Some(&[1, 2, 5]),
            ..Constraints::default()
        };
        let vetoed = Constraints {
            stalled: &[0],
            ..Constraints::default()
        };
        for seed in 0..64u64 {
            let fresh = RequestFacts { seed, ..single() };
            let retry = |tried: usize| RequestFacts {
                attempt: 1,
                tried: &ids[..tried],
                ..fresh
            };
            let keyed = RequestFacts {
                session_key: crate::engine::Identity::hashed(seed | 1),
                ..fresh
            };
            let cases = [
                ("nothing refused", fresh, &plain, true),
                ("one tried", retry(1), &plain, false),
                ("two tried", retry(2), &plain, false),
                ("a session key", keyed, &plain, false),
                ("one excluded", fresh, &excluded, false),
                ("held to places", fresh, &places, false),
                ("a veto of the host", fresh, &vetoed, false),
            ];
            for (case, facts, cx, draws) in cases {
                let at = format!("{size} workers, seed {seed}, {case}");
                let got = decided(&alone, facts, cx);
                let beside = RequestFacts {
                    model: PAIR_MODEL,
                    ..facts
                };
                let want = decided(&mixed, beside, cx);
                assert_eq!(got.trace().drew_first(), draws, "{at}: the road");
                assert!(!want.trace().drew_first(), "{at}: the pass alone");
                assert_eq!(targets(&got), targets(&want), "{at}: the pass's pick");
                assert_eq!(targets(&got).len(), 2, "{at}: a pick and its alternate");
            }
        }
    }
}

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

/// A retry over nine workers that names one of them tried leads evenly
/// among the other eight: the whole pass decides it, by its own law. The
/// case holds that law alone: it passes with the floor of the draw and
/// without it. The road and the pick of such a retry are held by the case
/// of a request that refuses a row.
#[test]
fn a_retry_under_the_floor_leads_evenly_among_the_workers_not_tried() {
    const SEEDS: u32 = 16_384;
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(WRITTEN_PAIR_FROM + 1);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let (tried, cx) = ([WorkerId::from_address(&url(0))], Constraints::default());
    let mut leads = [0u32; WRITTEN_PAIR_FROM + 1];
    for seed in 0..u64::from(SEEDS) {
        let mut facts = RequestFacts {
            seed,
            attempt: 1,
            tried: &tried,
            ..single()
        };
        let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        leads[picked(&decision).0 as usize] += 1;
    }
    assert_eq!(leads[0], 0, "the tried worker leads no decision");
    // An even lead is one in eight: 12.5 percent, here within 0.8.
    let band = SEEDS * 117 / 1000..=SEEDS * 133 / 1000;
    for (at, count) in leads.iter().enumerate().skip(1) {
        assert!(band.contains(count), "worker {at} leads {count} of {SEEDS}");
    }
}

/// Beside a profile of another kind a pick of two keeps the floor every
/// profile draws from: eight workers are written whole and read by the pass
/// under either profile, as before a pick of two drew there, and no list of
/// that size is asked whether it stands. A document of pick-of-two profiles
/// alone draws over them.
#[test]
fn a_pick_of_two_beside_another_profile_draws_from_the_floor_of_every_profile() {
    let ((alone, mixed), clock) = (pair_alone_and_beside(), DecisionClock::new());
    let decided = |spec: &AppliedSpec, model: &'static str, size: usize| {
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts { model, ..single() };
        let cx = Constraints::default();
        decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx)
    };
    assert!(decided(&alone, MODEL, 8).trace().drew_first());
    assert!(alone.engine().asks_standing(8));
    for model in [PAIR_MODEL, MODEL] {
        let whole = decided(&mixed, model, 8);
        assert!(!whole.trace().drew_first(), "{model}: the pass");
        assert!(whole.pick().is_some(), "{model}: a pick");
    }
    assert!(!mixed.engine().asks_standing(8));
    assert!(decided(&mixed, PAIR_MODEL, DRAW_FROM).trace().drew_first());
}

/// A pick of two whose profile holds a filter the engine does not fold into
/// its one test of a row, here the room rule, keeps the floor every profile
/// draws from, though every profile of its document draws two. Such a
/// filter may refuse a row of a list that stands under a request that
/// refuses none: the pass draws among the rows it keeps and a draw among
/// all of them, so a draw whose two rows miss the refused one would hand
/// out another pick than the pass. Under that floor the decision is written
/// whole and its targets are the whole pass's for every seed, the ones the
/// same profile hands out beside another kind, and no list of that size is
/// asked whether it stands. From the floor on the profile draws, as before.
#[test]
fn a_pick_of_two_with_a_filter_of_another_kind_draws_from_the_floor_of_every_profile() {
    let rule = FilterSpec::Params(FilterStage::HasRoom(HasRoomParams {
        used: [("load.waiting_uncached_tokens".to_owned(), 1.0)].into(),
        capacity_per_worker: Some(Capacity::Fixed(1_000.0)),
        headroom: 0.0,
        capacity: None,
    }));
    let ((alone, mixed), clock) = (pair_filtered_by(Some(rule)), DecisionClock::new());
    let decided = |spec: &AppliedSpec,
                   model: &'static str,
                   seed: u64,
                   workers: &Vec<Arc<dyn Worker>>,
                   loads: &Arc<LoadSnapshot>| {
        let pool = PoolRecords::new(workers, spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(loads), None);
        let mut facts = RequestFacts {
            model,
            seed,
            ..single()
        };
        let cx = Constraints::default();
        decide(spec.engine(), &pool, workers, &live, &mut facts, &cx)
    };
    for size in [WRITTEN_PAIR_FROM, WRITTEN_PAIR_FROM + 1, DRAW_FROM - 1] {
        let workers = fleet(size);
        // The first worker holds more than the rule's capacity: the one row
        // the rule refuses, of a list whose every worker is available.
        let mut queued = vec![50; size];
        queued[0] = 9_000;
        let (loads, _) = reports(&queued, Duration::from_millis(5));
        let (mut drew, mut differ, mut no_room) = (0, 0, 0);
        for seed in 0..64 {
            let got = decided(&alone, MODEL, seed, &workers, &loads);
            let want = decided(&mixed, PAIR_MODEL, seed, &workers, &loads);
            assert!(!want.trace().drew_first(), "{size} workers: the pass");
            assert_eq!(targets(&want).len(), 2, "{size} workers: two targets");
            drew += usize::from(got.trace().drew_first());
            differ += usize::from(targets(&got) != targets(&want));
            no_room += targets(&got).iter().filter(|target| target.0 == 0).count();
        }
        assert_eq!(
            (drew, differ, no_room),
            (0, 0, 0),
            "{size} workers, of 64 seeds: decisions drawn first, decisions whose targets are \
             not the whole pass's, targets with no room"
        );
    }
    assert!(!alone.engine().asks_standing(WRITTEN_PAIR_FROM));
    let workers = fleet(DRAW_FROM);
    let (loads, _) = reports(&[50; DRAW_FROM], Duration::from_millis(5));
    let from_the_floor = decided(&alone, MODEL, 7, &workers, &loads);
    assert!(from_the_floor.trace().drew_first(), "{DRAW_FROM} workers");
}

/// Under the draw's floor of every profile a pick of two over a list that
/// stands is its draw's whatever its workers report and hold in flight, and
/// the draw hands out the targets of the whole write for every seed: the
/// two rows drawn are compared as the pass compares them.
#[test]
fn a_pick_of_two_under_the_floor_hands_out_the_whole_writes_targets_over_loads_that_differ() {
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    let mut count_first = preset("power_of_two");
    for profile in count_first.profiles.values_mut() {
        profile.pick = PickSpec::from("power-of-two-count-first");
    }
    for size in [WRITTEN_PAIR_FROM, WRITTEN_PAIR_FROM + 1, DRAW_FROM - 1] {
        let workers = fleet(size);
        for (at, worker) in workers.iter().enumerate() {
            for _ in 0..at % 4 {
                worker.increment_load();
            }
        }
        let queued: Vec<i32> = (0..size)
            .map(|at| ((at * 37 + 11) % 97) as i32 * 40)
            .collect();
        let (loads, _) = reports(&queued, Duration::from_millis(5));
        for (name, document) in [
            ("power_of_two", preset("power_of_two")),
            ("power-of-two-count-first", count_first.clone()),
        ] {
            for converted in [false, true] {
                let draws =
                    assert_drawn_as_written(&document, &workers, &loads, None, 400, converted);
                assert_eq!(draws, 400, "{name}, {size} workers, each available");
            }
        }
    }
}

#[test]
fn a_pick_of_two_writes_the_records_of_the_two_workers_it_draws() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(512);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let cx = Constraints::default();
    let mut facts = single();
    facts.now_micros = live.now_micros();
    let unsaid = pool.facts(&live, false);
    let drawn = spec
        .engine()
        .drawn_for(&facts, &unsaid, pool.len())
        .expect("a pick of two over a large pool is its draw's");
    let written = Cell::new(0);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        written.set(written.get() + 1);
        *row = *fixed;
        live.write::<false>(workers[fixed.position as usize].as_ref(), row);
    };
    let mut rows = vec![Candidate::default(); pool.len()];
    let decision = spec.engine().decide_drawn::<false>(
        drawn,
        &facts,
        &unsaid,
        pool.fixed(),
        &mut rows,
        &mut write,
        &cx,
        &mut Scratch::default(),
    );
    assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
    assert_eq!(written.get(), 2, "two records of 512");

    // A pick of two draws under the draw's size too, from its own floor
    // on: such a pool's records are written as they are drawn.
    let few = fleet(DRAW_FROM - 1);
    let pool = PoolRecords::new(&few, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(spec
        .engine()
        .drawn_for(&facts, &unsaid, pool.len())
        .is_some());

    // Under that floor every record is written: the pool is small.
    let fewer = fleet(WRITTEN_PAIR_FROM - 1);
    let pool = PoolRecords::new(&fewer, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(spec
        .engine()
        .drawn_for(&facts, &unsaid, pool.len())
        .is_none());

    // A profile that scores every worker is no draw's.
    let scores = applied("least_load");
    let pool = PoolRecords::new(&workers, &scores, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(scores
        .engine()
        .drawn_for(&facts, &unsaid, pool.len())
        .is_none());
}

/// A pick of two by the fewest session keys is its draw's before the
/// records are written, as it is behind them, under the plain picker and
/// under the one that compares the requests in flight first. The record a
/// draw writes of a worker carries the worker's count of session keys,
/// read off the worker's object. So over workers whose counts differ the
/// draw hands out the whole write's targets for every seed. Of 512 ready
/// workers a decision writes two records under either picker, whatever
/// the list holds of the workers' reports, and counts no other worker's
/// keys. Of the two workers drawn the one that holds fewer keys leads.
#[test]
fn a_pick_of_two_by_sessions_counts_the_keys_of_the_two_workers_it_draws() {
    let by_sessions = |pick: &'static str| {
        let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
        for profile in document.profiles.values_mut() {
            profile.score = vec!["fewest-sessions".into()];
            profile.pick = PickSpec::from(pick);
        }
        document
    };
    // A worker holds as many keys as its place leaves over five.
    let keyed = |workers: &[Arc<dyn Worker>]| {
        for (at, worker) in workers.iter().enumerate() {
            for key in 0..at % 5 {
                worker.increment_routing_key_load(&format!("talk-{at}-{key}"));
            }
        }
    };
    let (workers, loads) = mixed_fleet(64);
    keyed(&workers);
    for pick in ["power-of-two", "power-of-two-count-first"] {
        let document = by_sessions(pick);
        for converted in [false, true] {
            let draws = assert_drawn_as_written(&document, &workers, &loads, None, 400, converted);
            assert_eq!(draws, 400, "{pick}: every decision is its draw's");
        }
    }

    // Of 512 workers that are all ready, each decision writes the two
    // records of its draw and no other, under either picker: with no
    // report, with reports the list holds no rows of, and with reports
    // whose rows it holds before the draws. No worker holds a request in
    // flight, so the counts of the picker that compares them first are
    // equal, and the scores decide there too: the fewer keys lead.
    let workers = fleet(512);
    keyed(&workers);
    let queued: Vec<i32> = (0..512).map(|at| (at * 37 + 11) % 97 * 40).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    let cx = Constraints::default();
    for pick in ["power-of-two", "power-of-two-count-first"] {
        let (spec, clock) = (applied_of(by_sessions(pick)), DecisionClock::new());
        assert!(spec.engine().needs().active_sessions);
        for (reported, converted) in [(false, false), (true, false), (true, true)] {
            let state = format!("{pick}, reported {reported}, rows held {converted}");
            let loads = reported.then_some(&loads);
            let pool = PoolRecords::new(&workers, &spec, &clock);
            if converted {
                let live = Live::at(spec.engine(), &clock, Instant::now(), loads, None);
                let _ = pool.write(&workers, &live, &mut Vec::new());
            }
            assert_eq!(held(&pool).is_some(), converted, "{state}");
            let mut apart = 0;
            for seed in 0..64u64 {
                let live = Live::at(spec.engine(), &clock, Instant::now(), loads, None);
                let mut facts = RequestFacts {
                    seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                    ..single()
                };
                RECORDS_WRITTEN.with(|written| written.set(0));
                let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
                let records = RECORDS_WRITTEN.with(Cell::get);
                assert_eq!(records, 2, "{state}, seed {seed}: of 512 workers");
                assert!(decision.trace().drew_first(), "{state}, seed {seed}");
                let keys: Vec<usize> = targets(&decision)
                    .iter()
                    .map(|&(at, _)| workers[at as usize].routing_key_load())
                    .collect();
                assert_eq!(keys.len(), 2, "{state}, seed {seed}: two targets");
                assert!(
                    keys[0] <= keys[1],
                    "{state}, seed {seed}: the fewer of {keys:?} lead"
                );
                apart += u32::from(keys[0] != keys[1]);
            }
            assert!(apart > 0, "{state}: no two workers drawn held other counts");
        }
    }
}

/// A draw that falls back to the whole pass writes each worker once, without rereading drawn rows.
#[test]
fn a_refused_draw_fallback_writes_each_worker_once() {
    use crate::{
        document::spec::{BestParams, PickStage},
        engine::{framework::DRAWN_FALLBACK_SCANS, view::Cap},
    };

    let clock = DecisionClock::new();
    let cx = Constraints::default();

    for size in [DRAW_FROM, 33] {
        for (label, overload) in [("not-ready", false), ("overloaded", true)] {
            let workers = fleet(size);
            for worker in &workers {
                if overload {
                    worker.set_overloaded(true);
                } else {
                    worker.set_status(WorkerStatus::NotReady);
                }
            }
            let queued: Vec<i32> = (0..size)
                .map(|at| ((at * 19 + 7) % 53) as i32 * 20)
                .collect();
            let (loads, _) = reports(&queued, Duration::from_millis(5));
            for preset in ["power_of_two", "passthrough", "random", "round_robin"] {
                let spec = applied(preset);
                let pool = PoolRecords::new(&workers, &spec, &clock);
                let whole_spec = applied(preset);
                let whole_pool = PoolRecords::new(&workers, &whole_spec, &clock);
                let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
                let load_opt = (size == DRAW_FROM && overload).then_some(&loads);
                for seed in 0..16u64 {
                    let now = Instant::now();
                    let live = Live::at(spec.engine(), &clock, now, load_opt, None);
                    let mut facts = RequestFacts { seed, ..single() };
                    RECORDS_WRITTEN.with(|written| written.set(0));
                    let got = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
                    let written = RECORDS_WRITTEN.with(Cell::get);
                    assert!(
                        !got.trace().drew_first(),
                        "{preset} {size} {label} seed {seed}"
                    );
                    assert_eq!(
                        written, size as u32,
                        "{preset} {size} {label} seed {seed}: wrote {written} records for {size} workers"
                    );

                    let live = Live::at(whole_spec.engine(), &clock, now, load_opt, None);
                    let mut facts = RequestFacts { seed, ..single() };
                    facts.now_micros = live.now_micros();
                    let (buf, pool_facts) = whole_pool.write(&workers, &live, &mut rows);
                    let expected =
                        whole_spec
                            .engine()
                            .decide(&facts, &pool_facts, buf, &cx, &mut scratch);
                    assert_eq!(
                        answer(&got),
                        answer(&expected),
                        "{preset} {size} {label} seed {seed}"
                    );
                }
            }
        }
    }

    // Masked and retried fallback arms also write each worker once.
    let masked_workers = fleet(DRAW_FROM);
    let stalled_all: Vec<u32> = (0..DRAW_FROM as u32).collect();
    let masked_cx = Constraints {
        stalled: &stalled_all,
        ..Constraints::default()
    };
    let spec = applied("power_of_two");
    let pool = PoolRecords::new(&masked_workers, &spec, &clock);
    for seed in 0..8u64 {
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts { seed, ..single() };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let got = decide(
            spec.engine(),
            &pool,
            &masked_workers,
            &live,
            &mut facts,
            &masked_cx,
        );
        let written = RECORDS_WRITTEN.with(Cell::get);
        assert!(!got.trace().drew_first(), "masked seed {seed}");
        assert_eq!(written, DRAW_FROM as u32, "masked seed {seed}");
    }
    let excluded: Vec<WorkerId> = pool.fixed().iter().map(|c| c.id).collect();
    let excluded_cx = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    for seed in 0..8u64 {
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts { seed, ..single() };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let got = decide(
            spec.engine(),
            &pool,
            &masked_workers,
            &live,
            &mut facts,
            &excluded_cx,
        );
        let written = RECORDS_WRITTEN.with(Cell::get);
        assert!(!got.trace().drew_first(), "excluded seed {seed}");
        assert_eq!(written, DRAW_FROM as u32, "excluded seed {seed}");
    }

    // One ready worker in 16: `power_of_two` keeps worker 0 as first, then falls back on second.
    let sparse = fleet(DRAW_FROM);
    for worker in &sparse[1..] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let pool = PoolRecords::new(&sparse, &spec, &clock);
    let mut widened = 0u32;
    for seed in 0..64u64 {
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts { seed, ..single() };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let got = decide(spec.engine(), &pool, &sparse, &live, &mut facts, &cx);
        let written = RECORDS_WRITTEN.with(Cell::get);
        assert!(!got.trace().drew_first(), "sparse seed {seed}");
        assert_eq!(
            written, DRAW_FROM as u32,
            "sparse seed {seed}: wrote {written} records for {DRAW_FROM} workers"
        );
        assert_eq!(targets(&got).first().map(|&(pos, _)| pos), Some(0));
        widened += 1;
    }
    assert_eq!(widened, 64);

    // Sampled `best` draws up to `2 * sample` rows and falls back when none pass.
    let best_doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"filter":["healthy"],"pick":{"best":{"sample":2}}}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid policy json");
    let best_spec = applied_of(best_doc);
    let best_pool = PoolRecords::new(&sparse, &best_spec, &clock);
    let mut best_fallbacks = 0u32;
    for seed in 0..32u64 {
        let live = Live::at(best_spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts { seed, ..single() };
        RECORDS_WRITTEN.with(|written| written.set(0));
        DRAWN_FALLBACK_SCANS.with(|scans| scans.set(0));
        let got = decide(
            best_spec.engine(),
            &best_pool,
            &sparse,
            &live,
            &mut facts,
            &cx,
        );
        let written = RECORDS_WRITTEN.with(Cell::get);
        let scans = DRAWN_FALLBACK_SCANS.with(Cell::get);
        assert_eq!(targets(&got).first().map(|&(pos, _)| pos), Some(0));
        if seed == 0 {
            assert!(!got.trace().drew_first(), "sampled best sparse seed 0");
            assert_eq!(
                scans, 1,
                "sampled best sparse seed 0 must take draw fallback"
            );
        }
        if scans == 1 {
            assert!(!got.trace().drew_first(), "sampled best sparse seed {seed}");
            assert_eq!(
                written, DRAW_FROM as u32,
                "sampled best sparse seed {seed}: wrote {written} records for {DRAW_FROM} workers"
            );
            best_fallbacks += 1;
        } else {
            assert_eq!(scans, 0, "sampled best sparse seed {seed}");
            assert!(got.trace().drew_first(), "sampled best sparse seed {seed}");
            assert!(
                written <= 4,
                "sampled best sparse seed {seed}: wrote {written} records for sample 2"
            );
        }
    }
    assert!(best_fallbacks > 0, "expected sampled best draw fallbacks");

    // Taken-up `decide_or_again` draw writes each worker at most once across both asks.
    let mut cache_doc = PolicySpec::preset("cache_aware").expect("a built-in preset");
    cache_doc
        .profiles
        .get_mut("cache_aware")
        .expect("preset profile")
        .pick = PickStage::Best(BestParams { sample: 2 }).into();
    let cache_spec = applied_of(cache_doc);
    let overloaded = fleet(24);
    for worker in &overloaded {
        worker.set_overloaded(true);
    }
    let cache_pool = PoolRecords::new(&overloaded, &cache_spec, &clock);
    let full = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 4,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 1,
            overlap_blocks: 4,
            predicted_blocks: 0,
        },
    ];
    let behind = [AffinityHolder {
        row: 5,
        overlap_blocks: 2,
        predicted_blocks: 0,
    }];
    for seed in 0..16u64 {
        let now = Instant::now();
        let live = Live::at(cache_spec.engine(), &clock, now, None, None);
        let mut first_facts = RequestFacts {
            seed,
            named: Some(AffinityRows {
                holders: &full,
                cap: Cap::Filled,
                ..AffinityRows::default()
            }),
            ..single()
        };
        let mut second_facts = RequestFacts {
            seed,
            named: Some(AffinityRows {
                holders: &behind,
                cap: Cap::ReadPast,
                ..AffinityRows::default()
            }),
            ..single()
        };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let first = decide_or_again(
            cache_spec.engine(),
            &cache_pool,
            &overloaded,
            &live,
            &mut first_facts,
            &cx,
        );
        assert_eq!(first.asks_again(), Some(true), "again seed {seed}");
        let second = decide_or_again(
            cache_spec.engine(),
            &cache_pool,
            &overloaded,
            &live,
            &mut second_facts,
            &cx,
        );
        let written = RECORDS_WRITTEN.with(Cell::get);
        assert!(!second.trace().drew_first(), "again seed {seed}");
        assert_eq!(
            written, 24,
            "again seed {seed}: wrote {written} records across both asks of 24 workers"
        );
    }
}

/// A worker whose state flips after the draw is still observed once in the decision.
#[test]
fn a_row_written_during_a_refused_draw_is_observed_once_in_the_decision() {
    let clock = DecisionClock::new();
    let workers = fleet(DRAW_FROM);
    let cx = Constraints::default();

    for preset in ["power_of_two", "passthrough", "random", "round_robin"] {
        let spec = applied(preset);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let unsaid = pool.facts(&live, false);
        for seed in 0..16u64 {
            let mut facts = RequestFacts { seed, ..single() };
            facts.now_micros = live.now_micros();
            let drawn = spec
                .engine()
                .drawn_for(&facts, &unsaid, pool.len())
                .expect("a draw's decision");
            let mut seen = [0u32; DRAW_FROM];
            let mut rows = vec![Candidate::default(); DRAW_FROM];
            let mut write = |fixed: &Candidate, row: &mut Candidate| {
                let at = fixed.position as usize;
                seen[at] += 1;
                *row = *fixed;
                row.health = Health {
                    healthy: true,
                    // A reread would clear overload and bypass the all-overloaded lift.
                    overloaded: seen[at] == 1,
                    ..Health::default()
                };
            };
            let decision = spec.engine().decide_drawn::<false>(
                drawn,
                &facts,
                &unsaid,
                pool.fixed(),
                &mut rows,
                &mut write,
                &cx,
                &mut Scratch::default(),
            );
            assert!(!decision.trace().drew_first(), "{preset} seed {seed}");
            assert_eq!(
                seen, [1; DRAW_FROM],
                "{preset} seed {seed}: each row observed once"
            );
            assert_eq!(
                decision.trace().lifted,
                LiftedVeto::Overload,
                "{preset} seed {seed}: fallback kept the draw's observation"
            );
        }
    }

    // Sparse pool: worker 0 passes on first write and would flip NotReady if reread on fallback.
    let spec = applied("power_of_two");
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let unsaid = pool.facts(&live, false);
    for seed in 0..64u64 {
        let mut facts = RequestFacts { seed, ..single() };
        facts.now_micros = live.now_micros();
        let drawn = spec
            .engine()
            .drawn_for(&facts, &unsaid, pool.len())
            .expect("a draw's decision");
        let mut seen = [0u32; DRAW_FROM];
        let mut rows = vec![Candidate::default(); DRAW_FROM];
        let mut write = |fixed: &Candidate, row: &mut Candidate| {
            let at = fixed.position as usize;
            seen[at] += 1;
            *row = *fixed;
            row.health = Health {
                healthy: at == 0 && seen[at] == 1,
                overloaded: at != 0,
                ..Health::default()
            };
        };
        let decision = spec.engine().decide_drawn::<false>(
            drawn,
            &facts,
            &unsaid,
            pool.fixed(),
            &mut rows,
            &mut write,
            &cx,
            &mut Scratch::default(),
        );
        assert!(!decision.trace().drew_first(), "sparse seed {seed}");
        assert_eq!(
            seen, [1; DRAW_FROM],
            "sparse seed {seed}: each row observed once"
        );
        assert_eq!(decision.trace().lifted, LiftedVeto::None);
        assert_eq!(targets(&decision).first().map(|&(pos, _)| pos), Some(0));
    }
}

/// Adds a second profile `next` to `document` and wires it as binding 0's canary (`percent`)
/// or single shadow (`None`).
fn with_second(
    mut document: PolicySpec,
    next: ProfileSpec,
    canary_percent: Option<u8>,
) -> PolicySpec {
    document.profiles.insert("next".into(), next);
    match canary_percent {
        Some(percent) => {
            let text = format!(r#"{{ "profile": "next", "percent": {percent} }}"#);
            document.bindings[0].canary = Some(serde_json::from_str(&text).expect("a canary"));
        }
        None => {
            document.bindings[0].shadow = Some(ShadowSpec::Profile("next".into()));
        }
    }
    document
}

/// Two identical `power_of_two` profiles, wired as a 100% canary or as a twin shadow.
fn twin_power_of_two(canary_percent: Option<u8>) -> PolicySpec {
    let document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    let own = document
        .profiles
        .get("power_of_two")
        .expect("preset profile")
        .clone();
    with_second(document, own, canary_percent)
}

/// Under a draw-first canary, a decision over a ready fleet from [`DRAW_FROM`] up writes only
/// the drawn workers' records across 16, 64 and 512 workers.
#[test]
fn canary_draw_writes_only_the_drawn_workers_records() {
    let canary_spec = applied_of(twin_power_of_two(Some(100)));
    let clock = DecisionClock::new();
    let cx = Constraints::default();

    for size in [DRAW_FROM, 64, 512] {
        let workers = fleet(size);
        let canary_pool = PoolRecords::new(&workers, &canary_spec, &clock);
        for seed in 1..=8u64 {
            let live = Live::at(canary_spec.engine(), &clock, Instant::now(), None, None);
            let mut facts = RequestFacts { seed, ..single() };
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decision = decide_by_canary(
                canary_spec.engine(),
                &canary_pool,
                &workers,
                &live,
                &mut facts,
                &cx,
            );
            let written = RECORDS_WRITTEN.with(Cell::get);
            assert_eq!(
                written, 2,
                "canary size {size} seed {seed}: wrote {written} of {size}"
            );
            assert!(
                decision.trace().drew_first(),
                "canary size {size} seed {seed}"
            );
        }
    }
}

/// Under a draw-first shadow, a decision over a ready fleet from [`DRAW_FROM`] up writes only
/// the drawn workers' records across 16, 64 and 512 workers, and never reads a worker twice.
#[test]
fn shadow_draw_writes_only_the_drawn_workers_records() {
    use crate::engine::{decision::ShadowKind, explain::shadow::Shadow};

    let shadow_spec = applied_of(twin_power_of_two(None));
    let clock = DecisionClock::new();
    let cx = Constraints::default();

    for size in [DRAW_FROM, 64, 512] {
        let workers = fleet(size);
        let shadow_pool = PoolRecords::new(&workers, &shadow_spec, &clock);
        let (binding, rows) = shadow_spec
            .engine()
            .shadow_for(MODEL, Phase::Single)
            .expect("the binding names a shadow");
        let lends: with_shadow::Lends<'_> = &|_| None;

        for seed in 1..=8u64 {
            let live = Live::at(shadow_spec.engine(), &clock, Instant::now(), None, None);
            let mut facts = RequestFacts { seed, ..single() };
            RECORDS_WRITTEN.with(|written| written.set(0));
            let (decided, outcome) = with_shadow::decide(
                shadow_spec.engine(),
                &shadow_pool,
                &workers,
                &live,
                &mut facts,
                &cx,
                (binding, rows, lends),
            );
            let written = RECORDS_WRITTEN.with(Cell::get);
            assert_eq!(
                written, 2,
                "shadow size {size} seed {seed}: wrote {written} of {size}"
            );
            assert!(
                decided.trace().drew_first(),
                "shadow size {size} seed {seed}"
            );
            let Shadow::Said(said) = outcome else {
                panic!("shadow size {size} seed {seed}: expected Shadow::Said, got {outcome:?}");
            };
            assert_eq!(
                said.kind,
                ShadowKind::Agreed,
                "shadow size {size} seed {seed}"
            );
            assert_eq!(
                said.first,
                decided
                    .pick()
                    .and_then(|pick| pick.targets.first())
                    .map(|t| t.id),
                "shadow size {size} seed {seed}"
            );
        }
    }

    // Distinct draw-first shadow (`power_of_two` live + `random` shadow) writes only the union
    // of the rows the two draws touch (at most 2 + 4 = 6 of 64).
    let random_profile = PolicySpec::preset("random")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    let mixed_spec = applied_of(with_second(
        PolicySpec::preset("power_of_two").expect("preset"),
        random_profile,
        None,
    ));
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &mixed_spec, &clock);
    let (binding, rows) = mixed_spec
        .engine()
        .shadow_for(MODEL, Phase::Single)
        .expect("binding names a shadow");
    let lends: with_shadow::Lends<'_> = &|_| None;
    for seed in 1..=16u64 {
        let live = Live::at(mixed_spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts { seed, ..single() };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let _ = with_shadow::decide(
            mixed_spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &cx,
            (binding, rows, lends),
        );
        let written = RECORDS_WRITTEN.with(Cell::get);
        assert!(
            written <= 6,
            "distinct draw-first shadow seed {seed}: wrote {written} of 64"
        );
    }
}

/// Seed-for-seed parity of `decide_by_canary` and `with_shadow::decide` against whole writes,
/// including ties, `DRAW_BOUND` refusal fallbacks, `first_alone` takeback, `ShadowRows::Unnamed`,
/// `ShadowKind::Skipped`, and non-draw-first shadows (best/ranked, assignment, session rule).
#[test]
fn canary_and_shadow_draws_match_the_whole_write_seed_for_seed() {
    use crate::engine::{
        decision::ShadowKind,
        explain::shadow::{budget_left, Shadow, SHADOW_FLOOR},
        framework::ShadowRows,
        view::Identity,
    };

    let shadow_pair = |outcome: Shadow| match outcome {
        Shadow::Said(said) => (Some(said.kind), said.first),
        Shadow::NotDue => (None, None),
        Shadow::Faulted => panic!("unexpected shadow fault"),
    };

    let check_canary = |label: &str,
                        document: PolicySpec,
                        workers: &[Arc<dyn Worker>],
                        loads: Option<&Arc<LoadSnapshot>>,
                        named: Option<AffinityRows<'_>>,
                        first_alone: bool,
                        cx: &Constraints<'_>,
                        seeds: u64| {
        let (drawing, writing) = (applied_of(document.clone()), applied_of(document));
        let clock = DecisionClock::new();
        let draw_pool = PoolRecords::new(workers, &drawing, &clock);
        let whole_pool = PoolRecords::new(workers, &writing, &clock);
        let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
        for seed in 0..seeds {
            let now = Instant::now();
            let base = RequestFacts {
                seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                named,
                ..single()
            };
            let live =
                Live::at(drawing.engine(), &clock, now, loads, None).first_alone(first_alone);
            let mut facts = base;
            let got =
                decide_by_canary(drawing.engine(), &draw_pool, workers, &live, &mut facts, cx);

            let live = Live::at(writing.engine(), &clock, now, loads, None);
            let mut facts = base;
            facts.now_micros = live.now_micros();
            let (written, pool_facts) = whole_pool.write(workers, &live, &mut rows);
            let expected =
                writing
                    .engine()
                    .decide_by_canary(&facts, &pool_facts, written, cx, &mut scratch);

            assert_eq!(targets(&got), targets(&expected), "{label} seed {seed}");
            assert_eq!(
                matches!(got, Decision::Shed(_)),
                matches!(expected, Decision::Shed(_)),
                "{label} seed {seed}"
            );
        }
    };

    let check_shadow = |label: &str,
                        document: PolicySpec,
                        workers: &[Arc<dyn Worker>],
                        loads: Option<&Arc<LoadSnapshot>>,
                        named: Option<AffinityRows<'_>>,
                        session_key: Option<&str>,
                        budget_micros: u32,
                        expect_whole: bool,
                        seeds: u64| {
        let (drawing, writing) = (applied_of(document.clone()), applied_of(document));
        let clock = DecisionClock::new();
        let draw_pool = PoolRecords::new(workers, &drawing, &clock);
        let whole_pool = PoolRecords::new(workers, &writing, &clock);
        let (binding, reads) = drawing
            .engine()
            .shadow_for(MODEL, Phase::Single)
            .expect("binding names a shadow");
        let lends: with_shadow::Lends<'_> = &|_| None;
        let cx = Constraints::default();
        let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
        let mut saw_fallback = false;
        let mut saw_differ = false;
        for seed in 0..seeds {
            let now = Instant::now();
            let base = RequestFacts {
                seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                named,
                budget_micros,
                session_key: session_key.map_or(Identity::NONE, Identity::plain),
                ..single()
            };
            let live = Live::at(drawing.engine(), &clock, now, loads, session_key);
            let mut facts = base;
            RECORDS_WRITTEN.with(|w| w.set(0));
            let (got, got_shadow) = with_shadow::decide(
                drawing.engine(),
                &draw_pool,
                workers,
                &live,
                &mut facts,
                &cx,
                (binding, reads, lends),
            );
            let written_count = RECORDS_WRITTEN.with(Cell::get) as usize;
            if expect_whole {
                assert_eq!(
                    written_count,
                    workers.len(),
                    "{label} seed {seed}: must keep whole write"
                );
            }
            if !got.trace().drew_first() {
                saw_fallback = true;
            }

            let live = Live::at(writing.engine(), &clock, now, loads, session_key);
            let mut facts = base;
            facts.now_micros = live.now_micros();
            let (written, pool_facts) = whole_pool.write(workers, &live, &mut rows);
            let expected =
                writing
                    .engine()
                    .decide_keeping(&facts, &pool_facts, written, &cx, &mut scratch);
            let expected_shadow = if budget_left(&facts) < SHADOW_FLOOR
                || matches!(reads, ShadowRows::Own | ShadowRows::Apart)
            {
                (Some(ShadowKind::Skipped), None)
            } else {
                let s_facts = if reads == ShadowRows::Unnamed {
                    RequestFacts {
                        named: None,
                        ..facts
                    }
                } else {
                    facts
                };
                match writing
                    .engine()
                    .shadow(&s_facts, &pool_facts, written, &cx, &mut scratch)
                {
                    Some(decision) => (
                        Some(ShadowKind::of(&expected, &decision)),
                        decision
                            .pick()
                            .and_then(|p| p.targets.first())
                            .map(|t| t.id),
                    ),
                    None => (None, None),
                }
            };

            let got_pair = shadow_pair(got_shadow);
            if matches!(got_pair.0, Some(ShadowKind::OtherTarget)) {
                saw_differ = true;
            }
            assert_eq!(
                targets(&got),
                targets(&expected),
                "{label} live seed {seed}"
            );
            assert_eq!(got_pair, expected_shadow, "{label} shadow seed {seed}");
        }
        (saw_fallback, saw_differ)
    };

    // 1. Mixed fleets across pool sizes (below and above DRAW_FROM), including ties.
    for size in [7, 8, 16, 64] {
        let (workers, loads) = mixed_fleet(size);
        let cx = Constraints::default();
        check_canary(
            &format!("canary-mixed-{size}"),
            twin_power_of_two(Some(100)),
            &workers,
            Some(&loads),
            None,
            false,
            &cx,
            64,
        );
        check_shadow(
            &format!("shadow-twin-mixed-{size}"),
            twin_power_of_two(None),
            &workers,
            Some(&loads),
            None,
            None,
            0,
            size < DRAW_FROM,
            64,
        );
    }

    // 2. Heavy refusal fleet: 56 of 64 workers NotReady forces DRAW_BOUND (8) fallbacks and ties.
    let sparse = fleet(64);
    for (at, worker) in sparse.iter().enumerate() {
        if at % 8 != 0 {
            worker.set_status(WorkerStatus::NotReady);
        }
    }
    let cx = Constraints::default();
    check_canary(
        "canary-draw-bound-fallback",
        twin_power_of_two(Some(100)),
        &sparse,
        None,
        None,
        false,
        &cx,
        128,
    );
    let (saw_fallback, _) = check_shadow(
        "shadow-twin-draw-bound-fallback",
        twin_power_of_two(None),
        &sparse,
        None,
        None,
        None,
        0,
        false,
        128,
    );
    assert!(
        saw_fallback,
        "sparse fleet must exercise DRAW_BOUND fallback"
    );

    // 3. Distinct draw-first shadow (power-of-two live + random shadow): writes few rows, produces Agree & Differ.
    let random_profile = PolicySpec::preset("random")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    let p2_with_random = with_second(
        PolicySpec::preset("power_of_two").expect("preset"),
        random_profile.clone(),
        None,
    );
    let (workers64, loads64) = mixed_fleet(64);
    let (_, saw_differ) = check_shadow(
        "shadow-random",
        p2_with_random.clone(),
        &workers64,
        Some(&loads64),
        None,
        None,
        0,
        false,
        64,
    );
    assert!(
        saw_differ,
        "distinct draw-first shadow must exercise AnotherTarget"
    );
    // Same distinct shadow on the sparse fleet (both live and shadow hit DRAW_BOUND fallback).
    let (saw_fallback, _) = check_shadow(
        "shadow-random-fallback",
        p2_with_random,
        &sparse,
        None,
        None,
        None,
        0,
        false,
        64,
    );
    assert!(
        saw_fallback,
        "sparse fleet under distinct shadow must exercise fallback"
    );

    // 4. Canary with first_alone = true still returns up to 4 targets (round-robin canary).
    let rr_profile = PolicySpec::preset("round_robin")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    let p2_rr_canary = with_second(
        PolicySpec::preset("power_of_two").expect("preset"),
        rr_profile.clone(),
        Some(100),
    );
    let ready32 = fleet(32);
    check_canary(
        "canary-rr-first-alone",
        p2_rr_canary.clone(),
        &ready32,
        None,
        None,
        true,
        &cx,
        16,
    );
    let spec = applied_of(p2_rr_canary);
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&ready32, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None).first_alone(true);
    let got = decide_by_canary(spec.engine(), &pool, &ready32, &live, &mut single(), &cx);
    assert_eq!(
        got.pick().expect("pick").targets.len(),
        4,
        "canary takes back first_alone"
    );

    // 5. Round-robin shadow does not advance the pool's turn word and matches whole write.
    let p2_rr_shadow = with_second(
        PolicySpec::preset("power_of_two").expect("preset"),
        rr_profile,
        None,
    );
    check_shadow(
        "shadow-round-robin",
        p2_rr_shadow,
        &workers64,
        Some(&loads64),
        None,
        None,
        0,
        false,
        32,
    );

    // 6. Whole-pass shadows (best/ranked, assignment, session rule) and skipped budget keep whole write.
    let best_profile = PolicySpec::preset("least_load")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    check_shadow(
        "shadow-best-ranked",
        with_second(
            PolicySpec::preset("power_of_two").expect("preset"),
            best_profile,
            None,
        ),
        &workers64,
        Some(&loads64),
        None,
        None,
        0,
        true,
        32,
    );

    let manual_profile = PolicySpec::preset("manual")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    check_shadow(
        "shadow-assignment",
        with_second(
            PolicySpec::preset("power_of_two").expect("preset"),
            manual_profile,
            None,
        ),
        &workers64,
        Some(&loads64),
        None,
        None,
        0,
        true,
        32,
    );

    let mut sessions_doc = PolicySpec::preset("manual").expect("preset");
    let p2_profile = PolicySpec::preset("power_of_two")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    sessions_doc
        .profiles
        .insert("power_of_two".into(), p2_profile.clone());
    sessions_doc.profiles.insert("next".into(), p2_profile);
    sessions_doc.bindings[0].profile = Some(ProfileNames::One("power_of_two".into()));
    sessions_doc.bindings[0].shadow = Some(ShadowSpec::Profile("next".into()));
    check_shadow(
        "shadow-sessions-keyed",
        sessions_doc,
        &workers64,
        Some(&loads64),
        None,
        Some("talk-1"),
        0,
        true,
        32,
    );

    check_shadow(
        "shadow-skipped-budget",
        twin_power_of_two(None),
        &workers64,
        Some(&loads64),
        None,
        None,
        (SHADOW_FLOOR.as_micros() as u32).saturating_sub(1),
        true,
        16,
    );

    // 7. Unnamed canary and shadow (`named` rows present for live profile that reads affinity,
    // while canary/shadow profile reads none).
    let cache_doc = PolicySpec::preset("cache_aware").expect("preset");
    let p2_profile = PolicySpec::preset("power_of_two")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    let holders = [AffinityHolder {
        row: 3,
        overlap_blocks: 8,
        predicted_blocks: 0,
    }];
    let named = Some(AffinityRows {
        holders: &holders,
        warming: &[],
        ..AffinityRows::default()
    });
    check_canary(
        "canary-unnamed",
        with_second(cache_doc.clone(), p2_profile.clone(), Some(100)),
        &workers64,
        Some(&loads64),
        named,
        false,
        &cx,
        32,
    );
    // With `named` rows within sample, `cache_aware` draws too: both live and shadow draw.
    check_shadow(
        "shadow-unnamed-drawn",
        with_second(cache_doc.clone(), p2_profile.clone(), None),
        &workers64,
        Some(&loads64),
        named,
        None,
        0,
        false,
        32,
    );
    // Without `named` rows, `cache_aware` takes the whole pass: shadow must keep whole write.
    check_shadow(
        "shadow-unnamed-whole",
        with_second(cache_doc, p2_profile, None),
        &workers64,
        Some(&loads64),
        None,
        None,
        0,
        true,
        16,
    );

    // 8. Canary held to places (`cx.places`) matches whole write seed-for-seed.
    let places = [1u32, 3, 7, 15];
    let held_cx = Constraints {
        places: Some(&places),
        ..Constraints::default()
    };
    check_canary(
        "canary-held-places",
        twin_power_of_two(Some(100)),
        &workers64,
        Some(&loads64),
        None,
        false,
        &held_cx,
        32,
    );
}

/// Round-robin retries (`attempt != 0` or nonempty `tried`) must not enter the canary or shadow
/// draw-first path: `RoundRobin::draw_first` declines retries, which would otherwise fall back
/// without `PoolRecords::say_whole`.
#[test]
fn round_robin_retries_skip_canary_and_shadow_draws() {
    use crate::engine::{decision::ShadowKind, explain::shadow::Shadow};

    let rr_doc = PolicySpec::preset("round_robin").expect("preset");
    let rr_profile = rr_doc.profiles.get("round_robin").expect("profile").clone();
    let p2_doc = PolicySpec::preset("power_of_two").expect("preset");

    let canary_spec = applied_of(with_second(rr_doc.clone(), rr_profile.clone(), Some(100)));
    let shadow_twin_spec = applied_of(with_second(rr_doc, rr_profile.clone(), None));
    let shadow_rr_only_spec = applied_of(with_second(p2_doc, rr_profile, None));

    let workers = fleet(32);
    let clock = DecisionClock::new();
    let cx = Constraints::default();
    let departed = [WorkerId(999)];

    let canary_pool = PoolRecords::new(&workers, &canary_spec, &clock);
    let live = Live::at(canary_spec.engine(), &clock, Instant::now(), None, None);
    let unsaid = canary_pool.facts(&live, false);
    assert!(
        canary_spec
            .engine()
            .drawn_for_canary(&single(), &unsaid, workers.len())
            .is_some(),
        "first attempt on round_robin canary should draw"
    );

    let retry_attempt = RequestFacts {
        attempt: 1,
        ..single()
    };
    let retry_tried = RequestFacts {
        tried: &departed,
        ..single()
    };
    for (label, retry) in [("attempt=1", retry_attempt), ("tried=[999]", retry_tried)] {
        assert!(
            canary_spec
                .engine()
                .drawn_for_canary(&retry, &unsaid, workers.len())
                .is_none(),
            "canary round_robin retry ({label}) must skip draw-first"
        );
        let mut facts = retry;
        let decision = decide_by_canary(
            canary_spec.engine(),
            &canary_pool,
            &workers,
            &live,
            &mut facts,
            &cx,
        );
        assert!(decision.pick().is_some(), "canary retry ({label}) picks");
    }

    for (name, spec) in [
        ("twin-rr", &shadow_twin_spec),
        ("p2-live-rr-shadow", &shadow_rr_only_spec),
    ] {
        let pool = PoolRecords::new(&workers, spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let unsaid = pool.facts(&live, false);
        let (binding, rows) = spec
            .engine()
            .shadow_for(MODEL, Phase::Single)
            .expect("shadow");
        let lends: with_shadow::Lends<'_> = &|_| None;
        assert!(
            spec.engine()
                .drawn_for_shadow(binding, false, &single(), &unsaid, workers.len())
                .is_some(),
            "{name}: first attempt should draw"
        );
        for (label, retry) in [("attempt=1", retry_attempt), ("tried=[999]", retry_tried)] {
            assert!(
                spec.engine()
                    .drawn_for_shadow(binding, false, &retry, &unsaid, workers.len())
                    .is_none(),
                "{name}: round_robin retry ({label}) must skip draw-first"
            );
            let mut facts = retry;
            let (decided, outcome) = with_shadow::decide(
                spec.engine(),
                &pool,
                &workers,
                &live,
                &mut facts,
                &cx,
                (binding, rows, lends),
            );
            assert!(decided.pick().is_some(), "{name} retry ({label}) picks");
            assert!(
                matches!(
                    outcome,
                    Shadow::Said(said) if said.kind != ShadowKind::Skipped && said.first.is_some()
                ),
                "{name} retry ({label}) shadow picked: {outcome:?}"
            );
        }
    }
}

/// A delegated round-robin canary with a session key and pool rotation word claims its worker on
/// the first request via `PoolRecords::claim` and follows that pin on the next without advancing
/// the rotation again.
#[test]
fn canary_round_robin_session_claim_pins_and_follows() {
    use std::sync::atomic::Ordering;

    use crate::engine::view::Identity;

    let delegated_rr_canary = || {
        let mut document = PolicySpec::preset("manual").expect("preset");
        let p2 = PolicySpec::preset("power_of_two")
            .expect("preset")
            .profiles
            .into_values()
            .next()
            .expect("profile");
        let rr = PolicySpec::preset("round_robin")
            .expect("preset")
            .profiles
            .into_values()
            .next()
            .expect("profile");
        document.profiles.insert("power_of_two".into(), p2);
        document.bindings[0].profile = Some(ProfileNames::One("power_of_two".into()));
        document.rule_mut(0).expect("sessions rule").assignment = Assignment::Delegate;
        with_second(document, rr, Some(100))
    };

    let (drawing, writing) = (
        applied_of(delegated_rr_canary()),
        applied_of(delegated_rr_canary()),
    );
    let workers = fleet(DRAW_FROM);
    let clock = DecisionClock::new();
    let draw_pool = PoolRecords::new(&workers, &drawing, &clock);
    let whole_pool = PoolRecords::new(&workers, &writing, &clock);
    let draw_word = AtomicU64::new(0);
    let whole_word = AtomicU64::new(0);
    let cx = Constraints::default();

    let now = Instant::now();
    let live = Live::at(drawing.engine(), &clock, now, None, None).turning(&draw_word);
    let unsaid = draw_pool.facts(&live, false);
    let first_facts = RequestFacts {
        seed: 7,
        session_key: Identity::hashed(7),
        ..single()
    };
    let (drawn, unnamed) = drawing
        .engine()
        .drawn_for_canary(&first_facts, &unsaid, workers.len())
        .expect("delegated round-robin canary claims");
    assert!(drawn.claims() && !unnamed);

    // First request claims its worker via PoolRecords::claim and advances the rotation word once.
    RECORDS_WRITTEN.with(|w| w.set(0));
    let mut facts = first_facts;
    let first = decide_by_canary(
        drawing.engine(),
        &draw_pool,
        &workers,
        &live,
        &mut facts,
        &cx,
    );
    let first_written = RECORDS_WRITTEN.with(Cell::get);
    let first_pick = first.pick().expect("first request picks");
    let claimed_id = first_pick.targets.first().expect("first target").id;
    assert!(first_pick.trace.drew_first(), "first claim draws first");
    assert_eq!(first_written, 4, "round-robin claim writes only 4 targets");
    assert_eq!(
        first_pick.session_verdict,
        SessionVerdict::Claimed(claimed_id)
    );
    assert_eq!(draw_word.load(Ordering::Relaxed), 1);

    // Second request with the same key follows the standing pin without advancing the rotation.
    let mut facts = first_facts;
    let second = decide_by_canary(
        drawing.engine(),
        &draw_pool,
        &workers,
        &live,
        &mut facts,
        &cx,
    );
    let second_pick = second.pick().expect("second request picks");
    assert_eq!(
        second_pick.targets.first().expect("first target").id,
        claimed_id
    );
    assert_eq!(second_pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(
        draw_word.load(Ordering::Relaxed),
        1,
        "following the pin must not advance rotation"
    );

    // Parity against the whole-write canary path for both requests.
    let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
    let live = Live::at(writing.engine(), &clock, now, None, None).turning(&whole_word);
    for (label, got) in [("first", &first), ("second", &second)] {
        let mut facts = first_facts;
        facts.now_micros = live.now_micros();
        let (written, pool_facts) = whole_pool.write(&workers, &live, &mut rows);
        let expected =
            writing
                .engine()
                .decide_by_canary(&facts, &pool_facts, written, &cx, &mut scratch);
        assert_eq!(targets(got), targets(&expected), "{label} targets");
        assert_eq!(
            got.pick().expect("pick").session_verdict,
            expected.pick().expect("pick").session_verdict,
            "{label} session verdict"
        );
    }
    assert_eq!(
        draw_word.load(Ordering::Relaxed),
        whole_word.load(Ordering::Relaxed),
        "rotation word matches whole write"
    );
}

/// When live's draw falls back to the whole pass, the shadow reuses live's populated rows and
/// `reported` flag instead of running the candidate-list fallback scan a second time.
#[test]
fn shadow_fallback_reuses_live_written_rows_without_rescanning() {
    use crate::engine::{
        decision::ShadowKind, explain::shadow::Shadow, framework::DRAWN_FALLBACK_SCANS,
    };

    let workers = fleet(DRAW_FROM);
    for worker in &workers {
        worker.set_status(WorkerStatus::NotReady);
    }
    let (loads, _) = reports(&[0; DRAW_FROM], Duration::from_millis(5));
    let clock = DecisionClock::new();
    let cx = Constraints::default();

    for (label, load_opt) in [("no-loads", None), ("with-loads", Some(&loads))] {
        let drawing = applied_of(twin_power_of_two(None));
        let writing = applied_of(twin_power_of_two(None));
        let draw_pool = PoolRecords::new(&workers, &drawing, &clock);
        let whole_pool = PoolRecords::new(&workers, &writing, &clock);
        let (binding, reads) = drawing
            .engine()
            .shadow_for(MODEL, Phase::Single)
            .expect("binding names a shadow");
        let lends: with_shadow::Lends<'_> = &|_| None;
        let (mut rows, mut scratch) = (Vec::new(), Scratch::default());

        for seed in 1..=8u64 {
            let now = Instant::now();
            let base = RequestFacts { seed, ..single() };
            let live = Live::at(drawing.engine(), &clock, now, load_opt, None);
            let mut facts = base;
            RECORDS_WRITTEN.with(|w| w.set(0));
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            let (got, got_shadow) = with_shadow::decide(
                drawing.engine(),
                &draw_pool,
                &workers,
                &live,
                &mut facts,
                &cx,
                (binding, reads, lends),
            );
            let written_count = RECORDS_WRITTEN.with(Cell::get);
            let scans = DRAWN_FALLBACK_SCANS.with(Cell::get);
            assert!(
                !got.trace().drew_first(),
                "{label} seed {seed}: live fell back"
            );
            assert_eq!(
                written_count, DRAW_FROM as u32,
                "{label} seed {seed}: each worker written once"
            );
            assert_eq!(
                scans, 1,
                "{label} seed {seed}: shadow must reuse live fallback rows without rescanning"
            );

            let live = Live::at(writing.engine(), &clock, now, load_opt, None);
            let mut facts = base;
            facts.now_micros = live.now_micros();
            let (written, pool_facts) = whole_pool.write(&workers, &live, &mut rows);
            let expected =
                writing
                    .engine()
                    .decide_keeping(&facts, &pool_facts, written, &cx, &mut scratch);
            let expected_shadow = writing
                .engine()
                .shadow(&facts, &pool_facts, written, &cx, &mut scratch)
                .expect("shadow ran");
            let Shadow::Said(said) = got_shadow else {
                panic!("{label} seed {seed}: expected Shadow::Said, got {got_shadow:?}");
            };
            assert_eq!(targets(&got), targets(&expected), "{label} seed {seed}");
            assert_eq!(
                said.kind,
                ShadowKind::of(&expected, &expected_shadow),
                "{label} seed {seed}"
            );
        }
    }
}

/// A canary draw that exhausts `DRAW_BOUND` over unavailable workers writes each worker once,
/// without rereading workers already drawn before widening to the whole pass.
#[test]
fn canary_draw_fallback_writes_each_worker_once() {
    let spec = applied_of(twin_power_of_two(Some(100)));
    let workers = fleet(DRAW_FROM);
    for worker in &workers {
        worker.set_status(WorkerStatus::NotReady);
    }
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let cx = Constraints::default();

    for seed in 1..=8u64 {
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let mut facts = RequestFacts { seed, ..single() };
        RECORDS_WRITTEN.with(|w| w.set(0));
        let decision = decide_by_canary(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        let written = RECORDS_WRITTEN.with(Cell::get);
        assert!(
            !decision.trace().drew_first(),
            "seed {seed}: must fall back"
        );
        assert_eq!(
            written, DRAW_FROM as u32,
            "canary fallback seed {seed}: expected {DRAW_FROM} writes, got {written}"
        );
    }
}
