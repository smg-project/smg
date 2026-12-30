use super::*;
use crate::{
    document::spec::{ProfileNames, ShadowSpec},
    engine::decision::{LiftedVeto, ShedReason},
};

pub(super) fn targets(decision: &Decision) -> Vec<(u32, WorkerId)> {
    decision.pick().map_or_else(Vec::new, |pick| {
        pick.targets
            .iter()
            .map(|target| (target.position, target.id))
            .collect()
    })
}

type Answer = (
    u8,
    Option<ShedReason>,
    &'static str,
    Vec<(u32, WorkerId)>,
    LiftedVeto,
);

pub(super) fn answer(decision: &Decision) -> Answer {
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

pub(super) fn mixed_fleet(workers: usize) -> (Vec<Arc<dyn Worker>>, Arc<LoadSnapshot>) {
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

fn assert_drawn_as_written(
    document: &PolicySpec,
    workers: &[Arc<dyn Worker>],
    loads: &Arc<LoadSnapshot>,
    named: Option<AffinityRows<'_>>,
    seeds: u64,
    converted: bool,
) -> (usize, usize) {
    let (drawing, writing) = (applied_of(document.clone()), applied_of(document.clone()));
    let clock = DecisionClock::new();
    let drawn_pool = pool_records(workers, &drawing, &clock);
    let written_pool = PoolRecords::new(workers, &writing, &clock);
    let cx = Constraints::default();
    let mut rows = Vec::new();
    if converted {
        let live = Live::at(drawing.engine(), &clock, Instant::now(), Some(loads), None);
        let _ = drawn_pool.write(workers, &live, &mut rows);
    }
    assert_eq!(held(&drawn_pool).is_some(), converted);
    let mut scratch = Scratch::default();
    let (mut draws, mut drew) = (0, 0);
    let mut widened = false;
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
        let drew_first = drawn.trace().drew_first();
        drew += usize::from(drew_first);
        widened |= !drew_first;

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
    if draws as u64 == seeds {
        assert_eq!(drawn_pool.conversions(), u64::from(converted || widened));
    }
    (draws, drew)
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
            let (draws, _) =
                assert_drawn_as_written(&document, &workers, &loads, None, 400, converted);
            assert_eq!(draws, 400, "{name}: every decision is its draw's");
        }
    }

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
        let (draws, _) =
            assert_drawn_as_written(&document, &workers, &loads, Some(named), 400, converted);
        assert_eq!(
            draws, 400,
            "cache_aware: a request that names rows is drawn for"
        );
    }
    assert_eq!(
        assert_drawn_as_written(&document, &workers, &loads, None, 50, false),
        (0, 0)
    );
}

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
            let (draws, _) =
                assert_drawn_as_written(&document, &workers, &loads, within, 400, converted);
            assert_eq!(draws, 400, "{temperature:?} {decay:?}: within the sample");
        }
        for past in [named(17, 1), named(2, 17)] {
            let (draws, drew) =
                assert_drawn_as_written(&document, &workers, &loads, Some(past), 100, false);
            assert_eq!(
                (draws, drew),
                (0, 0),
                "{temperature:?} {decay:?}: past the sample"
            );
        }
    }
}

#[test]
fn a_draw_that_keeps_nobody_widens_to_every_record() {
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

#[test]
fn a_pick_of_two_draws_under_the_floor_only_over_a_list_that_stands() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let decided = |workers: &Vec<Arc<dyn Worker>>| {
        let pool = pool_records(workers, &spec, &clock);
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

#[test]
fn a_pick_of_two_draws_over_eight_workers_and_not_over_seven() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let engine = spec.engine();
    let live = Live::at(engine, &clock, Instant::now(), None, None);
    let cx = Constraints::default();
    let mut facts = single();
    facts.now_micros = live.now_micros();

    let seven = fleet(7);
    let pool = pool_records(&seven, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(engine.drawn_for(&facts, &unsaid, pool.len()).is_none());
    let whole = decide(engine, &pool, &seven, &live, &mut single(), &cx);
    assert!(!whole.trace().drew_first(), "seven workers: the pass");
    assert_eq!(whole.pick().expect("a pick").targets.len(), 2);

    let eight = fleet(8);
    let pool = pool_records(&eight, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    let drawn = engine.drawn_for(&facts, &unsaid, pool.len());
    let written = Cell::new(0);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        written.set(written.get() + 1);
        *row = *fixed;
        live.write::<false>(&eight[fixed.position as usize], row);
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

const PAIR_MODEL: &str = "pair-model";

fn pair_alone_and_beside() -> (AppliedSpec, AppliedSpec) {
    pair_filtered_by(None)
}

pub(super) fn pair_filtered_by(filter: Option<FilterSpec>) -> (AppliedSpec, AppliedSpec) {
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

#[test]
fn a_request_that_refuses_a_row_is_the_whole_pass_under_the_floor_to_the_seed() {
    let (alone, mixed) = pair_alone_and_beside();
    let clock = DecisionClock::new();
    for size in [WRITTEN_PAIR_FROM, WRITTEN_PAIR_FROM + 1, DRAW_FROM - 1] {
        let workers = fleet(size);
        let ids: Vec<WorkerId> = (0..2).map(|at| WorkerId::from_address(&url(at))).collect();
        let decided = |spec: &AppliedSpec, facts: RequestFacts<'_>, cx: &Constraints<'_>| {
            let pool = pool_records(&workers, spec, &clock);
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
    let band = SEEDS * 117 / 1000..=SEEDS * 133 / 1000;
    for (at, count) in leads.iter().enumerate().skip(1) {
        assert!(band.contains(count), "worker {at} leads {count} of {SEEDS}");
    }
}

#[test]
fn a_pick_of_two_beside_another_profile_draws_from_the_floor_of_every_profile() {
    let ((alone, mixed), clock) = (pair_alone_and_beside(), DecisionClock::new());
    let decided = |spec: &AppliedSpec, model: &'static str, size: usize| {
        let workers = fleet(size);
        let pool = pool_records(&workers, spec, &clock);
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
        let pool = pool_records(workers, spec, &clock);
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
                let (draws, drew) =
                    assert_drawn_as_written(&document, &workers, &loads, None, 400, converted);
                assert_eq!(
                    (draws, drew),
                    (400, 400),
                    "{name}, {size} workers, each available"
                );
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
        live.write::<false>(&workers[fixed.position as usize], row);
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

    // Hard exclusions keep bounded power-of-two probes on a warm 512-worker pool.
    use crate::engine::view::HardExclusions;
    let first_pos = decision
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("t")
        .position;
    let first_engine = pool.fixed()[first_pos as usize].engine;
    let excl_places = [first_pos];
    let excl_engines = [first_engine];
    for hard in [
        HardExclusions {
            places: &excl_places,
            engines: &[],
            list_digest: None,
            engine_slots: None,
            excluded_digest: None,
            stalled_digest: None,
            written_stalled: false,
        },
        HardExclusions {
            places: &[],
            engines: &excl_engines,
            list_digest: None,
            engine_slots: None,
            excluded_digest: None,
            stalled_digest: None,
            written_stalled: false,
        },
    ] {
        let excluded_cx = Constraints {
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        // Warm thread-local buffer once.
        let mut warm_facts = single();
        warm_facts.now_micros = live.now_micros();
        let _ = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut warm_facts,
            &Constraints::default(),
        );
        for seed in 0_u64..16 {
            let mut retry_facts = single();
            retry_facts.seed = seed;
            retry_facts.now_micros = live.now_micros();
            RECORDS_WRITTEN.with(|w| w.set(0));
            let picked = decide(
                spec.engine(),
                &pool,
                &workers,
                &live,
                &mut retry_facts,
                &excluded_cx,
            );
            let reads = RECORDS_WRITTEN.with(Cell::get);
            assert_eq!(
                reads, 2,
                "bounded probe with hard exclusion read {reads} of 512"
            );
            let chosen = picked.pick().expect("a pick");
            assert_eq!(chosen.targets.len(), 2);
            assert!(
                chosen.targets.iter().all(|t| t.position != first_pos),
                "excluded worker must never be returned"
            );
        }
    }

    let few = fleet(DRAW_FROM - 1);
    let pool = PoolRecords::new(&few, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(spec
        .engine()
        .drawn_for(&facts, &unsaid, pool.len())
        .is_some());

    let fewer = fleet(WRITTEN_PAIR_FROM - 1);
    let pool = PoolRecords::new(&fewer, &spec, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(spec
        .engine()
        .drawn_for(&facts, &unsaid, pool.len())
        .is_none());

    let scores = applied("least_load");
    let pool = PoolRecords::new(&workers, &scores, &clock);
    let unsaid = pool.facts(&live, false);
    assert!(scores
        .engine()
        .drawn_for(&facts, &unsaid, pool.len())
        .is_none());
}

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
            let (draws, _) =
                assert_drawn_as_written(&document, &workers, &loads, None, 400, converted);
            assert_eq!(draws, 400, "{pick}: every decision is its draw's");
        }
    }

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
            document.bindings[0].compare = Some(ShadowSpec::Profile("next".into()));
        }
    }
    document
}

fn twin_power_of_two(canary_percent: Option<u8>) -> PolicySpec {
    let document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    let own = document
        .profiles
        .get("power_of_two")
        .expect("preset profile")
        .clone();
    with_second(document, own, canary_percent)
}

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
    sessions_doc.bindings[0].compare = Some(ShadowSpec::Profile("next".into()));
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

#[test]
fn plain_draw_through_pool_records_writes_an_overlapping_holder_and_warming_row_once() {
    use crate::engine::view::Cap;

    let spec = applied("cache_aware");
    let workers = fleet(64);
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let cx = Constraints::default();

    let single_holder = [AffinityHolder {
        row: 0,
        overlap_blocks: 8,
        predicted_blocks: 0,
    }];
    let mixed_holders = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 12,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 3,
            overlap_blocks: 8,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 7,
            overlap_blocks: 4,
            predicted_blocks: 0,
        },
    ];
    struct Case<'a> {
        label: &'a str,
        holders: &'a [AffinityHolder],
        overlapping_warming: &'a [u32],
        disjoint_warming: &'a [u32],
    }
    let cases = [
        Case {
            label: "same-row",
            holders: &single_holder,
            overlapping_warming: &[0],
            disjoint_warming: &[],
        },
        Case {
            label: "mixed-overlap",
            holders: &mixed_holders,
            overlapping_warming: &[0, 2, 7, 12],
            disjoint_warming: &[2, 12],
        },
    ];

    let mut rows = Vec::new();
    let mut scratch = Scratch::default();
    for Case {
        label,
        holders,
        overlapping_warming,
        disjoint_warming,
    } in cases
    {
        for seed in [7u64, 0, 1, 2, 3, 4, 5, 6] {
            let now = Instant::now();
            let live = Live::at(spec.engine(), &clock, now, None, None);
            for (again, cap) in [
                (false, Cap::Unsaid),
                (true, Cap::Filled),
                (true, Cap::ReadPast),
            ] {
                let mut overlap_facts = RequestFacts {
                    seed,
                    named: Some(AffinityRows {
                        holders,
                        warming: overlapping_warming,
                        cap,
                        ..AffinityRows::default()
                    }),
                    ..single()
                };
                RECORDS_WRITTEN.with(|w| w.set(0));
                let overlap = if again {
                    decide_or_again(
                        spec.engine(),
                        &pool,
                        &workers,
                        &live,
                        &mut overlap_facts,
                        &cx,
                    )
                } else {
                    decide(
                        spec.engine(),
                        &pool,
                        &workers,
                        &live,
                        &mut overlap_facts,
                        &cx,
                    )
                };
                let overlap_writes = RECORDS_WRITTEN.with(Cell::get);

                let mut disjoint_facts = RequestFacts {
                    seed,
                    named: Some(AffinityRows {
                        holders,
                        warming: disjoint_warming,
                        cap,
                        ..AffinityRows::default()
                    }),
                    ..single()
                };
                RECORDS_WRITTEN.with(|w| w.set(0));
                let disjoint = if again {
                    decide_or_again(
                        spec.engine(),
                        &pool,
                        &workers,
                        &live,
                        &mut disjoint_facts,
                        &cx,
                    )
                } else {
                    decide(
                        spec.engine(),
                        &pool,
                        &workers,
                        &live,
                        &mut disjoint_facts,
                        &cx,
                    )
                };
                let disjoint_writes = RECORDS_WRITTEN.with(Cell::get);

                assert!(
                    overlap.trace().drew_first() && disjoint.trace().drew_first(),
                    "{label} again={again} cap={cap:?} seed {seed}: must draw"
                );
                assert_eq!(
                    overlap_writes, disjoint_writes,
                    "{label} again={again} cap={cap:?} seed {seed}: overlapping row wrote twice"
                );

                let whole_facts = RequestFacts {
                    named: Some(AffinityRows {
                        holders,
                        warming: overlapping_warming,
                        cap: Cap::Unsaid,
                        ..AffinityRows::default()
                    }),
                    ..overlap_facts
                };
                let (whole_rows, pool_facts) = pool.write(&workers, &live, &mut rows);
                let whole =
                    spec.engine()
                        .decide(&whole_facts, &pool_facts, whole_rows, &cx, &mut scratch);
                assert_eq!(
                    targets(&overlap),
                    targets(&whole),
                    "{label} again={again} cap={cap:?} seed {seed}: drawn targets match whole pass"
                );
            }
        }
    }
}

#[test]
fn scoped_plugin_sees_fresh_excluded_row_on_consecutive_decision() {
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::{
        document::spec::Needs,
        engine::{
            framework::{Binding, DecisionScope, Filter, Plan, Profile},
            view::HardExclusions,
        },
        stages::{lifecycle::Lifecycle, pickers::Best},
    };

    #[derive(Debug)]
    struct Observed(Arc<AtomicU32>);

    impl Lifecycle for Observed {}

    impl DecisionScope for Observed {
        fn open(&self, _: &RequestFacts<'_>, candidates: &[Candidate], _: &PoolFacts<'_>) {
            self.0.store(candidates[0].in_flight, Ordering::SeqCst);
        }

        fn close(&self) {}
    }

    impl Filter for Observed {
        fn name(&self) -> &'static str {
            "observed"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    let seen = Arc::new(AtomicU32::new(u32::MAX));
    let engine = Engine::new(
        vec![
            Profile {
                name: "scoped".to_owned(),
                filters: vec![Box::new(Observed(Arc::clone(&seen)))],
                scorers: Vec::new(),
                picker: Box::new(Best),
            },
            Profile {
                name: "plain".to_owned(),
                filters: Vec::new(),
                scorers: Vec::new(),
                picker: Box::new(Best),
            },
        ],
        vec![
            Binding {
                model: "other".into(),
                plan: Plan::Single,
                profile: 0,
                decode_profile: None,
                shadow: None,
                decode_shadow: None,
                sessions: None,
            },
            Binding {
                model: "*".into(),
                plan: Plan::Single,
                profile: 1,
                decode_profile: None,
                shadow: None,
                decode_shadow: None,
                sessions: None,
            },
        ],
        1,
        Needs::default(),
    );
    let (spec, clock) = (applied("least_load"), DecisionClock::new());
    let workers = fleet(4);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    for _ in 0..5 {
        workers[0].increment_load();
    }
    let live = Live::at(&engine, &clock, Instant::now(), None, None);
    let mut facts = single();
    facts.model = "other";
    facts.now_micros = live.now_micros();
    let _ = decide(
        &engine,
        &pool,
        &workers,
        &live,
        &mut facts,
        &Constraints::default(),
    );
    assert_eq!(seen.load(Ordering::SeqCst), 5);

    for _ in 0..5 {
        workers[0].decrement_load();
    }
    let hard = HardExclusions {
        places: &[0],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let picked = decide(&engine, &pool, &workers, &live, &mut facts, &cx);
    assert_eq!(
        seen.load(Ordering::SeqCst),
        0,
        "scoped plugin must not observe stale in_flight on excluded row"
    );
    assert!(
        picked
            .pick()
            .expect("a pick")
            .targets
            .iter()
            .all(|t| t.position != 0),
        "excluded worker 0 must not be picked"
    );

    // Narrowed `places` on a scoped hard-excluded retry must still refresh rows outside `places`.
    for _ in 0..3 {
        workers[0].increment_load();
    }
    let _ = decide(
        &engine,
        &pool,
        &workers,
        &live,
        &mut facts,
        &Constraints::default(),
    );
    assert_eq!(seen.load(Ordering::SeqCst), 3);
    for _ in 0..3 {
        workers[0].decrement_load();
    }
    let narrowed_cx = Constraints {
        places: Some(&[1]),
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let narrowed_pick = decide(&engine, &pool, &workers, &live, &mut facts, &narrowed_cx);
    assert_eq!(
        seen.load(Ordering::SeqCst),
        0,
        "scoped plugin must not observe stale in_flight outside narrowed places"
    );
    assert_eq!(
        narrowed_pick
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("t")
            .position,
        1
    );

    // An unscoped model on the same engine stays on `write_held` and skips rows outside `places`.
    let mut unscoped = single();
    unscoped.model = "plain";
    unscoped.now_micros = live.now_micros();
    let held_cx = Constraints {
        places: Some(&[1]),
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    RECORDS_WRITTEN.with(|w| w.set(0));
    let plain_pick = decide(&engine, &pool, &workers, &live, &mut unscoped, &held_cx);
    assert_eq!(
        plain_pick
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("t")
            .position,
        1
    );
    assert_eq!(
        RECORDS_WRITTEN.with(Cell::get),
        1,
        "unrelated scoped model must not force full refresh on held unscoped retries"
    );
}

#[test]
fn power_of_two_hard_exclusion_exhaustion_reads_sole_survivor_once() {
    use crate::{
        document::spec::Needs,
        engine::{
            framework::{Binding, DecisionScope, Filter, Plan, Profile},
            view::HardExclusions,
        },
        policies::power_of_two::PowerOfTwo,
        stages::lifecycle::Lifecycle,
    };

    #[derive(Debug)]
    struct NoopScope;
    impl Lifecycle for NoopScope {}
    impl DecisionScope for NoopScope {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }
    impl Filter for NoopScope {
        fn name(&self) -> &'static str {
            "noop-scope"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(16);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let excluded: Vec<u32> = (0..15).collect();
    let hard = HardExclusions {
        places: &excluded,
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    for seed in 0..8 {
        let mut facts = single();
        facts.seed = seed;
        facts.now_micros = live.now_micros();
        RECORDS_WRITTEN.with(|w| w.set(0));
        let picked = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(
            picked
                .pick()
                .expect("a pick")
                .targets
                .first()
                .expect("t")
                .position,
            15,
            "seed {seed}"
        );
        assert_eq!(
            RECORDS_WRITTEN.with(Cell::get),
            1,
            "seed {seed}: must read only the sole surviving worker once"
        );
    }

    // A drawable power-of-two primary with a scoped shadow enters fallback refreshing excluded rows
    // for the shadow scope without rereading the sole survivor.
    use crate::stages::pickers::Best;
    let scoped = Engine::new(
        vec![
            Profile {
                name: "p".to_owned(),
                filters: Vec::new(),
                scorers: Vec::new(),
                picker: Box::new(PowerOfTwo),
            },
            Profile {
                name: "shadow".to_owned(),
                filters: vec![Box::new(NoopScope)],
                scorers: Vec::new(),
                picker: Box::new(Best),
            },
        ],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: Some(1),
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let scoped_live = Live::at(&scoped, &clock, Instant::now(), None, None);
    let mut facts = single();
    facts.seed = 0;
    facts.now_micros = scoped_live.now_micros();
    assert!(
        scoped.reads_for(facts.model, facts.phase).1,
        "scoped shadow must mark the primary model scoped"
    );
    let unsaid = pool.facts(&scoped_live, false);
    let drawn = scoped
        .drawn_for(&facts, &unsaid, pool.len())
        .expect("power-of-two primary draws with a scoped shadow");
    let reads = Cell::new(0_usize);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        reads.set(reads.get() + 1);
        *row = *fixed;
        scoped_live.write::<false>(&workers[fixed.position as usize], row);
    };
    let mut rows = vec![Candidate::default(); pool.len()];
    let picked = scoped.decide_drawn::<false>(
        drawn,
        &facts,
        &unsaid,
        pool.fixed(),
        &mut rows,
        &mut write,
        &cx,
        &mut Scratch::default(),
    );
    assert_eq!(
        picked
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("t")
            .position,
        15
    );
    assert_eq!(reads.get(), 16, "each worker written at most once");
}

#[test]
fn round_robin_hard_exclusion_preserves_pool_turn_and_bounds_reads() {
    use crate::engine::{decision::MAX_TARGETS, view::HardExclusions};

    for canary in [false, true] {
        for size in [4, DRAW_FROM, 64] {
            for by_engine in [false, true] {
                for attempt in [0, 1] {
                    let spec = if canary {
                        let doc = PolicySpec::preset("round_robin").expect("a built-in preset");
                        let own = doc
                            .profiles
                            .get("round_robin")
                            .expect("preset profile")
                            .clone();
                        applied_of(with_second(doc, own, Some(100)))
                    } else {
                        applied("round_robin")
                    };
                    let clock = DecisionClock::new();
                    let workers = fleet(size);
                    let pool = PoolRecords::new(&workers, &spec, &clock);
                    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
                    let engine_id = [pool.fixed()[0].engine];
                    let hard = if by_engine {
                        HardExclusions {
                            places: &[],
                            engines: &engine_id,
                            list_digest: None,
                            engine_slots: None,
                            excluded_digest: None,
                            stalled_digest: None,
                            written_stalled: false,
                        }
                    } else {
                        HardExclusions {
                            places: &[0],
                            engines: &[],
                            list_digest: None,
                            engine_slots: None,
                            excluded_digest: None,
                            stalled_digest: None,
                            written_stalled: false,
                        }
                    };
                    let excl_cx = Constraints {
                        hard_excluded: Some(&hard),
                        ..Constraints::default()
                    };
                    let run = |facts: &mut RequestFacts<'_>, cx: &Constraints<'_>| {
                        if canary {
                            decide_by_canary(spec.engine(), &pool, &workers, &live, facts, cx)
                        } else {
                            decide(spec.engine(), &pool, &workers, &live, facts, cx)
                        }
                    };
                    let iters = size - 1;
                    let mut firsts = Vec::with_capacity(iters);
                    let mut counts = vec![0_usize; size];
                    for i in 0..iters {
                        let mut plain = single();
                        plain.attempt = 0;
                        plain.seed = i as u64 + 1;
                        plain.now_micros = live.now_micros();
                        let pick = run(&mut plain, &Constraints::default());
                        firsts.push(
                            pick.pick()
                                .expect("a pick")
                                .targets
                                .first()
                                .expect("t")
                                .position as usize,
                        );

                        let mut retry = single();
                        retry.attempt = attempt;
                        retry.seed = i as u64 + 1;
                        retry.now_micros = live.now_micros();
                        RECORDS_WRITTEN.with(|w| w.set(0));
                        let rpick = run(&mut retry, &excl_cx);
                        let written = RECORDS_WRITTEN.with(Cell::get);
                        let label = format!(
                            "canary={canary} size={size} by_engine={by_engine} attempt={attempt} iter={i}"
                        );
                        if size >= DRAW_FROM {
                            assert!(
                                rpick.trace().drew_first(),
                                "{label}: must stay on draw path"
                            );
                            assert!(
                                written as usize <= MAX_TARGETS,
                                "{label}: read {written} workers, expected <= {MAX_TARGETS}"
                            );
                        }
                        let pos = rpick
                            .pick()
                            .expect("a pick")
                            .targets
                            .first()
                            .expect("t")
                            .position as usize;
                        assert_ne!(pos, 0, "{label}: excluded worker 0 picked");
                        counts[pos] += 1;
                    }
                    for w in firsts.windows(2) {
                        assert_eq!(
                            w[1],
                            (w[0] + 1) % size,
                            "canary={canary} size={size} by_engine={by_engine} attempt={attempt}: retry moved pool turn"
                        );
                    }
                    assert_eq!(counts[0], 0);
                    assert!(
                        counts[1..].iter().all(|&c| c == 1),
                        "canary={canary} size={size} by_engine={by_engine} attempt={attempt}: retries must rotate evenly: {counts:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn round_robin_hard_exclusion_wraparound_shares_one_cursor() {
    use crate::engine::view::HardExclusions;

    let size = 16;
    for canary in [false, true] {
        for excluded_end in [9, 12] {
            for by_engine in [false, true] {
                let spec = if canary {
                    let doc = PolicySpec::preset("round_robin").expect("a built-in preset");
                    let own = doc
                        .profiles
                        .get("round_robin")
                        .expect("preset profile")
                        .clone();
                    applied_of(with_second(doc, own, Some(100)))
                } else {
                    applied("round_robin")
                };
                let clock = DecisionClock::new();
                let workers = fleet(size);
                let pool = PoolRecords::new(&workers, &spec, &clock);
                let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
                let places: Vec<u32> = (0..excluded_end as u32).collect();
                let mut engines: Vec<u32> =
                    (0..excluded_end).map(|i| pool.fixed()[i].engine).collect();
                engines.sort_unstable();
                engines.dedup();
                let hard = if by_engine {
                    HardExclusions {
                        places: &[],
                        engines: &engines,
                        list_digest: None,
                        engine_slots: None,
                        excluded_digest: None,
                        stalled_digest: None,
                        written_stalled: false,
                    }
                } else {
                    HardExclusions {
                        places: &places,
                        engines: &[],
                        list_digest: None,
                        engine_slots: None,
                        excluded_digest: None,
                        stalled_digest: None,
                        written_stalled: false,
                    }
                };
                let excl_cx = Constraints {
                    hard_excluded: Some(&hard),
                    ..Constraints::default()
                };
                let survivors = size - excluded_end;
                let mut picks = Vec::with_capacity(survivors * 3);
                let mut firsts = Vec::with_capacity(survivors * 3);
                for i in 0..(survivors * 3) {
                    let mut plain = single();
                    plain.seed = i as u64 + 1;
                    plain.now_micros = live.now_micros();
                    let pp = if canary {
                        decide_by_canary(
                            spec.engine(),
                            &pool,
                            &workers,
                            &live,
                            &mut plain,
                            &Constraints::default(),
                        )
                    } else {
                        decide(
                            spec.engine(),
                            &pool,
                            &workers,
                            &live,
                            &mut plain,
                            &Constraints::default(),
                        )
                    };
                    firsts.push(
                        pp.pick()
                            .expect("a pick")
                            .targets
                            .first()
                            .expect("t")
                            .position as usize,
                    );

                    let mut retry = single();
                    retry.seed = i as u64 + 1;
                    retry.now_micros = live.now_micros();
                    let rp = if canary {
                        decide_by_canary(
                            spec.engine(),
                            &pool,
                            &workers,
                            &live,
                            &mut retry,
                            &excl_cx,
                        )
                    } else {
                        decide(spec.engine(), &pool, &workers, &live, &mut retry, &excl_cx)
                    };
                    let pos = rp
                        .pick()
                        .expect("a pick")
                        .targets
                        .first()
                        .expect("t")
                        .position as usize;
                    assert!(
                        (excluded_end..size).contains(&pos),
                        "canary={canary} excluded_end={excluded_end} by_engine={by_engine}: bad pick {pos}"
                    );
                    picks.push(pos);
                }
                for w in firsts.windows(2) {
                    assert_eq!(w[1], (w[0] + 1) % size);
                }
                for w in picks.windows(2) {
                    let expected = excluded_end + ((w[0] - excluded_end + 1) % survivors);
                    assert_eq!(
                        w[1], expected,
                        "canary={canary} excluded_end={excluded_end} by_engine={by_engine}: picks={picks:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn custom_turn_taking_picker_keeps_whole_pass_under_hard_exclusions() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::{
        document::spec::Needs,
        engine::{
            decision::{Target, Targets},
            framework::{Binding, Picker, Plan, Profile, TieBand},
            view::HardExclusions,
        },
        stages::lifecycle::Lifecycle,
    };

    #[derive(Debug)]
    struct LastSurvivor(Arc<AtomicUsize>);

    impl Lifecycle for LastSurvivor {}

    impl Picker for LastSurvivor {
        fn name(&self) -> &'static str {
            "round-robin"
        }

        fn draws_first(&self) -> bool {
            true
        }

        fn takes_turns(&self) -> bool {
            true
        }

        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            self.0.store(kept.len(), Ordering::SeqCst);
            if let Some(&last) = kept.last() {
                out.push(Target::of(&candidates[last as usize]));
            }
        }
    }

    let seen_len = Arc::new(AtomicUsize::new(0));
    let engine = Engine::new(
        vec![Profile {
            name: "p".to_owned(),
            filters: Vec::new(),
            scorers: Vec::new(),
            picker: Box::new(LastSurvivor(Arc::clone(&seen_len))),
        }],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let (spec, clock) = (applied("least_load"), DecisionClock::new());
    let workers = fleet(16);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(&engine, &clock, Instant::now(), None, None);
    let hard = HardExclusions {
        places: &[15],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };

    let mut facts = single();
    facts.now_micros = live.now_micros();
    let unsaid = pool.facts(&live, false);
    assert!(
        engine.drawn_for(&facts, &unsaid, workers.len()).is_some(),
        "non-catalog round-robin must enter the written draw path"
    );
    let pick = decide(&engine, &pool, &workers, &live, &mut facts, &cx);
    assert_eq!(seen_len.load(Ordering::SeqCst), 15);
    assert_eq!(
        pick.pick()
            .expect("a pick")
            .targets
            .first()
            .expect("t")
            .position,
        14
    );

    seen_len.store(0, Ordering::SeqCst);
    let mut rows = vec![Candidate::default(); workers.len()];
    let (whole_rows, pool_facts) = pool.write(&workers, &live, &mut rows);
    let direct = engine.decide_hard(
        &facts,
        &pool_facts,
        whole_rows,
        &cx,
        &mut Scratch::default(),
    );
    assert_eq!(seen_len.load(Ordering::SeqCst), 15);
    assert_eq!(
        direct
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("t")
            .position,
        14
    );
}

#[test]
fn round_robin_hard_exclusion_soft_filter_fallback_visits_every_survivor() {
    use crate::engine::view::HardExclusions;

    let size = 16;
    let doc_json = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": {
                "filter": [
                    "healthy",
                    { "has-room": { "used": { "candidate.in_flight": 1 }, "capacity_per_worker": 1 } }
                ],
                "pick": "round-robin"
            }
        },
        "bindings": [{ "profile": "rr" }]
    }"#;
    for canary in [false, true] {
        let doc: PolicySpec = serde_json::from_str(doc_json).expect("valid policy");
        let spec = if canary {
            let own = doc.profiles.get("rr").expect("profile").clone();
            applied_of(with_second(doc, own, Some(100)))
        } else {
            applied_of(doc)
        };
        let clock = DecisionClock::new();
        let workers = fleet(size);
        for worker in &workers {
            worker.increment_load();
            worker.increment_load();
        }
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let hard = HardExclusions {
            places: &[0, 1],
            engines: &[],
            list_digest: None,
            engine_slots: None,
            excluded_digest: None,
            stalled_digest: None,
            written_stalled: false,
        };
        let cx = Constraints {
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let survivors = size - 2;
        let mut picks = Vec::with_capacity(survivors * 2);
        for i in 0..(survivors * 2) {
            let mut facts = single();
            facts.seed = i as u64 + 1;
            facts.now_micros = live.now_micros();
            let decision = if canary {
                decide_by_canary(spec.engine(), &pool, &workers, &live, &mut facts, &cx)
            } else {
                decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx)
            };
            picks.push(
                decision
                    .pick()
                    .expect("a pick")
                    .targets
                    .first()
                    .expect("t")
                    .position as usize,
            );
        }
        for w in picks.windows(2) {
            let expected = 2 + ((w[0] - 2 + 1) % survivors);
            assert_eq!(w[1], expected, "canary={canary}: picks={picks:?}");
        }
    }
}

#[test]
fn round_robin_hard_exclusion_separates_gateway_veto_sets() {
    use crate::engine::view::HardExclusions;

    let (spec, clock) = (applied("round_robin"), DecisionClock::new());
    let workers = fleet(16);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let hard = HardExclusions {
        places: &[0],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let stalled_a: Vec<u32> = (1..16).filter(|p| !matches!(p, 1 | 5)).collect();
    let stalled_b: Vec<u32> = (1..16).filter(|p| !matches!(p, 7 | 11)).collect();
    let mut stalled_c = vec![0];
    stalled_c.extend_from_slice(&stalled_a);
    let cx_a = Constraints {
        stalled: &stalled_a,
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let cx_b = Constraints {
        stalled: &stalled_b,
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let cx_c = Constraints {
        stalled: &stalled_c,
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let mut picks_a = Vec::new();
    let mut picks_b = Vec::new();
    for _ in 0..8 {
        let mut fa = single();
        fa.now_micros = live.now_micros();
        picks_a.push(
            decide(spec.engine(), &pool, &workers, &live, &mut fa, &cx_a)
                .pick()
                .expect("a")
                .targets
                .first()
                .expect("t")
                .position,
        );
        let mut fb = single();
        fb.now_micros = live.now_micros();
        picks_b.push(
            decide(spec.engine(), &pool, &workers, &live, &mut fb, &cx_b)
                .pick()
                .expect("b")
                .targets
                .first()
                .expect("t")
                .position,
        );
    }
    assert!(picks_a.iter().all(|&p| p == 1 || p == 5), "{picks_a:?}");
    assert!(picks_b.iter().all(|&p| p == 7 || p == 11), "{picks_b:?}");
    assert!(picks_a.windows(2).all(|w| w[0] != w[1]), "{picks_a:?}");
    assert!(picks_b.windows(2).all(|w| w[0] != w[1]), "{picks_b:?}");

    // Identical effective veto sets (differing only on already hard-excluded row 0) share a cursor.
    let mut picks_ac = Vec::new();
    for _ in 0..4 {
        for cx in [&cx_a, &cx_c] {
            let mut f = single();
            f.now_micros = live.now_micros();
            picks_ac.push(
                decide(spec.engine(), &pool, &workers, &live, &mut f, cx)
                    .pick()
                    .expect("ac")
                    .targets
                    .first()
                    .expect("t")
                    .position,
            );
        }
    }
    assert!(picks_ac.windows(2).all(|w| w[0] != w[1]), "{picks_ac:?}");

    // Differing `held` with identical `stalled` leaves the same survivors and must share a cursor.
    let cx_held = Constraints {
        stalled: &stalled_a,
        held: &[2],
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let mut picks_held = Vec::new();
    for _ in 0..4 {
        for cx in [&cx_a, &cx_held] {
            let mut f = single();
            f.now_micros = live.now_micros();
            picks_held.push(
                decide(spec.engine(), &pool, &workers, &live, &mut f, cx)
                    .pick()
                    .expect("held")
                    .targets
                    .first()
                    .expect("t")
                    .position,
            );
        }
    }
    assert!(
        picks_held.iter().all(|&p| p == 1 || p == 5) && picks_held.windows(2).all(|w| w[0] != w[1]),
        "differing held with identical stalled must share cursor: {picks_held:?}"
    );
}

#[test]
fn round_robin_hard_exclusion_shares_cursor_across_keep_from_variants() {
    use crate::engine::view::HardExclusions;

    let base = applied("round_robin");
    let mut a = applied("round_robin");
    let mut b = applied("round_robin");
    a.keep_from(&base);
    b.keep_from(&base);
    let clock = DecisionClock::new();
    let workers = fleet(16);
    let pool = PoolRecords::new(&workers, &base, &clock);
    let live = Live::at(base.engine(), &clock, Instant::now(), None, None);
    let hard = HardExclusions {
        places: &[0],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let mut picks = Vec::new();
    for _ in 0..4 {
        for spec in [&a, &b] {
            let mut f = single();
            f.now_micros = live.now_micros();
            picks.push(
                decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
                    .pick()
                    .expect("pick")
                    .targets
                    .first()
                    .expect("t")
                    .position as usize,
            );
        }
    }
    for w in picks.windows(2) {
        let expected = 1 + ((w[0] - 1 + 1) % 15);
        assert_eq!(w[1], expected, "variants must share cursor: {picks:?}");
    }
}

#[test]
fn round_robin_hard_exclusion_separates_request_dependent_capacity_limits() {
    use std::collections::BTreeSet;

    use crate::{
        document::{PolicySpec, API_VERSION},
        engine::view::HardExclusions,
    };

    let yaml = format!(
        "apiVersion: {API_VERSION}
profiles:
  rr_limits:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: 10
              metrics:
                - name: candidate.in_flight
                - name: request.max_output_tokens
    pick: round-robin
bindings:
  - match: {{ model: \"*\" }}
    profile: rr_limits
"
    );
    let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("limits spec parses");
    let spec = applied_of(doc);
    let clock = DecisionClock::new();
    let workers = fleet(16);
    for worker in &workers[8..16] {
        for _ in 0..5 {
            worker.increment_load();
        }
    }
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let hard = HardExclusions {
        places: &[0],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let mut small_picks = BTreeSet::new();
    for _ in 0..16 {
        for max_out in [1u32, 6] {
            let mut f = single();
            f.now_micros = live.now_micros();
            f.max_output_tokens = max_out;
            let pos = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("t")
                .position as usize;
            if max_out == 1 {
                small_picks.insert(pos);
            } else {
                assert!(
                    (1..8).contains(&pos),
                    "large output ask must avoid loaded rows 8..16, got {pos}"
                );
            }
        }
    }
    for row in 1..16 {
        assert!(
            small_picks.contains(&row),
            "small output ask starved row {row}; visited {small_picks:?}"
        );
    }
}

#[test]
fn round_robin_hard_exclusion_with_capacity_limits_skips_stalled_without_fallback() {
    use std::cell::Cell;

    use crate::{
        document::{PolicySpec, API_VERSION},
        engine::{
            framework::DRAWN_FALLBACK_SCANS,
            view::{HardExclusions, Phase},
        },
    };

    let make = |with_healthy: bool| {
        let healthy = if with_healthy {
            "      - healthy\n"
        } else {
            ""
        };
        let yaml = format!(
            "apiVersion: {API_VERSION}
profiles:
  rr_limits:
    filter:
{healthy}      - has-capacity:
          limits:
            - limit: 10
              metrics:
                - name: candidate.in_flight
                - name: request.max_output_tokens
    pick: round-robin
bindings:
  - match: {{ model: \"*\" }}
    profile: rr_limits
"
        );
        let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("limits spec parses");
        applied_of(doc)
    };

    let spec = make(true);
    let no_healthy = make(false);
    assert!(spec
        .engine()
        .needs_hard_retry_digest_for("m", Phase::Single, single, |_| 0));
    assert!(!no_healthy
        .engine()
        .needs_hard_retry_digest_for("m", Phase::Single, single, |_| 0));

    let clock = DecisionClock::new();
    let workers = fleet(512);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let hard = HardExclusions {
        places: &[0],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        hard_excluded: Some(&hard),
        stalled: &[57],
        ..Constraints::default()
    };
    DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
    for _ in 0..512 {
        let mut f = single();
        f.now_micros = live.now_micros();
        f.max_output_tokens = 1;
        let picked = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("t")
            .position;
        assert!(
            picked != 0 && picked != 57,
            "must skip excluded 0 and stalled 57, got {picked}"
        );
    }
    assert_eq!(
        DRAWN_FALLBACK_SCANS.with(Cell::get),
        0,
        "stalled row 57 must be skipped in draw_turns_hard without triggering fallback scans"
    );
}

#[test]
fn hard_retry_turn_key_ignores_unrelated_pool_builds_and_separates_equal_sized_lists() {
    use crate::engine::view::HardExclusions;

    let (spec, clock) = (applied("round_robin"), DecisionClock::new());
    let list_a = fleet(20);
    let pool_a = PoolRecords::new(&list_a, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let hard = HardExclusions {
        places: &[0],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let pick_on = |pool: &PoolRecords, workers: &[Arc<dyn Worker>]| {
        let mut f = single();
        f.now_micros = live.now_micros();
        decide(spec.engine(), pool, workers, &live, &mut f, &cx)
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("t")
            .position
    };

    let p1 = pick_on(&pool_a, &list_a);
    // Building an unrelated pool bumps `DecisionClock::pools`, which must not reset `pool_a`.
    let unrelated = fleet(16);
    let _unrelated_pool = PoolRecords::new(&unrelated, &spec, &clock);
    let p2 = pick_on(&pool_a, &list_a);
    let expected_p2 = if p1 + 1 == 20 { 1 } else { p1 + 1 };
    assert_eq!(
        p2, expected_p2,
        "unrelated pool build must not reset hard-retry rotation"
    );

    // A distinct equal-sized list for the same model must not share `pool_a`'s retry cursor.
    let list_b: Vec<Arc<dyn Worker>> = (0..20)
        .map(|i| {
            let w: Arc<dyn Worker> = Arc::new(
                smg_worker::test_support::BasicWorkerBuilder::new(format!(
                    "grpc://other-list-{i:02}:50051"
                ))
                .status(WorkerStatus::Ready)
                .build(),
            );
            w
        })
        .collect();
    let pool_b = PoolRecords::new(&list_b, &spec, &clock);
    let _ = pick_on(&pool_b, &list_b);
    let _ = pick_on(&pool_b, &list_b);
    let p3 = pick_on(&pool_a, &list_a);
    let expected_p3 = if p2 + 1 == 20 { 1 } else { p2 + 1 };
    assert_eq!(
        p3, expected_p3,
        "distinct equal-sized list must not advance pool_a's hard-retry cursor"
    );
}

#[test]
fn hard_excluded_retries_stay_o1_as_fleet_grows_for_whole_and_mixed_places() {
    use std::cell::Cell;

    use crate::{
        engine::{
            demands::Demands,
            framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS},
            view::{FixedFacts, HardExclusions},
        },
        policies::round_robin::SET_KEY_READS,
    };

    for (preset_name, max_reads, max_cand_reads) in [
        ("round_robin", 4u32, 10u32),
        ("random", 4u32, 10u32),
        ("power_of_two", 2u32, 10u32),
    ] {
        let (spec, clock) = (applied(preset_name), DecisionClock::new());
        for size in [16usize, 64, 256] {
            let workers = fleet(size);
            let pool = PoolRecords::new(&workers, &spec, &clock);
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let hard = HardExclusions {
                places: &[0],
                ..HardExclusions::default()
            };
            let cx = Constraints {
                hard_excluded: Some(&hard),
                ..Constraints::default()
            };
            let mut f = single();
            f.seed = 42;
            f.now_micros = live.now_micros();
            RECORDS_WRITTEN.with(|w| w.set(0));
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            SET_KEY_READS.with(|r| r.set(0));
            HARD_CANDIDATE_READS.with(|r| r.set(0));
            let picked = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("t")
                .position;
            assert_ne!(picked, 0, "{preset_name} size={size} must exclude row 0");
            let reads = RECORDS_WRITTEN.with(Cell::get);
            assert!(
                reads <= max_reads,
                "{preset_name} size={size} read {reads} workers (limit {max_reads})"
            );
            assert_eq!(SET_KEY_READS.with(Cell::get), 0);
            let cand_reads = HARD_CANDIDATE_READS.with(Cell::get);
            assert!(
                cand_reads <= max_cand_reads,
                "{preset_name} size={size} inspected {cand_reads} candidates (limit {max_cand_reads})"
            );
            assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);
        }
    }

    // Multi-kind demand cuts (2 of 3 kinds meeting `native_realtime`) reuse cached subset keys.
    let (spec, clock) = (applied("round_robin"), DecisionClock::new());
    let rt_demand = Demands {
        native_realtime: true,
        ..Demands::default()
    };
    for size in [18usize, 66, 258] {
        let workers = fleet(size);
        let mut idx = 0usize;
        let pool = PoolRecords::with_fixed_facts(&workers, &spec, &clock, |_| {
            let kind = idx % 3;
            idx += 1;
            let mut fact = FixedFacts::default();
            match kind {
                0 => {
                    fact.vision = true;
                    fact.demands.support.native_realtime = true;
                }
                1 => {
                    fact.vision = false;
                    fact.demands.support.native_realtime = true;
                }
                _ => {}
            }
            fact
        });
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        // Prime the multi-kind cut once per membership, then assert warm retries stay O(1).
        let (_, primed) = pool.held_to_cached(rt_demand);
        let _ = primed;
        let hard = HardExclusions {
            places: &[0],
            ..HardExclusions::default()
        };
        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let (_, cut) = pool.held_to_cached(rt_demand);
        let (cut, _, _) = cut.expect("two kinds satisfy native_realtime");
        let cx = Constraints {
            places: Some(&cut),
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let mut f = single();
        f.now_micros = live.now_micros();
        let picked = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("t")
            .position;
        assert_ne!(picked, 0);
        assert_ne!(picked % 3, 2);
        assert_eq!(SET_KEY_READS.with(Cell::get), 0);
        assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 10);
        assert!(RECORDS_WRITTEN.with(Cell::get) <= 4);
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);
    }
}

#[test]
fn hard_retry_projected_key_framing_does_not_collide_singleton_vs_off_projection_dp() {
    use std::collections::BTreeSet;

    use crate::engine::view::HardExclusions;

    let (spec, clock) = (applied("round_robin"), DecisionClock::new());
    let mk = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            smg_worker::test_support::BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let (a, b, c, d) = (
        mk("http://frame-a:8000"),
        mk("http://frame-b:8000"),
        mk("http://frame-c:8000"),
        mk("http://frame-d:8000"),
    );

    // Pool 1: singleton workers `[A, B, C, D, pad...]`, projection `[0, 1, 2, 3]`,
    // excludes exact slot 0 (`A`) and engine 2 (`C`) -> survivors `{B, D}`.
    let mut pool1_workers = vec![
        Arc::clone(&a),
        Arc::clone(&b),
        Arc::clone(&c),
        Arc::clone(&d),
    ];
    for i in 0..12 {
        pool1_workers.push(mk(&format!("http://frame-p1-pad-{i}:8000")));
    }
    let pool1 = PoolRecords::new(&pool1_workers, &spec, &clock);

    // Pool 2: same projected `[A, B, C, D]` plus an off-projection DP group so `engines` is
    // non-empty; excludes exact slots 0, 1 (`A, B`) and engine 2 (`C`) -> survivor `{D}`.
    let mut pool2_workers = vec![
        Arc::clone(&a),
        Arc::clone(&b),
        Arc::clone(&c),
        Arc::clone(&d),
    ];
    for rank in 0..4usize {
        let w: Arc<dyn Worker> = Arc::new(
            smg_worker::test_support::BasicWorkerBuilder::new("http://frame-p2-dp:8000")
                .worker_type(WorkerType::Regular)
                .dp_config(rank, 4)
                .status(WorkerStatus::Ready)
                .build(),
        );
        pool2_workers.push(w);
    }
    for i in 0..8 {
        pool2_workers.push(mk(&format!("http://frame-p2-pad-{i}:8000")));
    }
    let pool2 = PoolRecords::new(&pool2_workers, &spec, &clock);
    assert!(pool1.fixed()[2].engine == 2 && !pool1.has_ranks());
    assert!(pool2.fixed()[2].engine == 2 && pool2.has_ranks());

    let proj = [0u32, 1, 2, 3];
    let hard1 = HardExclusions {
        places: &[0],
        engines: &[2],
        ..HardExclusions::default()
    };
    let hard2 = HardExclusions {
        places: &[0, 1],
        engines: &[2],
        ..HardExclusions::default()
    };
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let mut seen1 = BTreeSet::new();
    for _ in 0..6 {
        let cx1 = Constraints {
            places: Some(&proj),
            hard_excluded: Some(&hard1),
            ..Constraints::default()
        };
        let mut f1 = single();
        f1.now_micros = live.now_micros();
        let p1 = decide(spec.engine(), &pool1, &pool1_workers, &live, &mut f1, &cx1)
            .pick()
            .expect("pick 1")
            .targets
            .first()
            .expect("t")
            .position;
        seen1.insert(p1);

        let cx2 = Constraints {
            places: Some(&proj),
            hard_excluded: Some(&hard2),
            ..Constraints::default()
        };
        let mut f2 = single();
        f2.now_micros = live.now_micros();
        let p2 = decide(spec.engine(), &pool2, &pool2_workers, &live, &mut f2, &cx2)
            .pick()
            .expect("pick 2")
            .targets
            .first()
            .expect("t")
            .position;
        assert_eq!(p2, 3);
    }
    assert_eq!(
        seen1,
        BTreeSet::from([1, 3]),
        "pool 1 must rotate across both B and D without colliding with pool 2"
    );
}

#[test]
fn hard_retry_projected_dp_engine_exclusion_stays_o1_as_dp_size_grows() {
    use std::cell::Cell;

    use crate::{
        engine::{
            demands::Demands,
            framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS},
            view::{FixedFacts, HardExclusions},
        },
        policies::round_robin::SET_KEY_READS,
    };

    let (spec, clock) = (applied("round_robin"), DecisionClock::new());
    let rt_demand = Demands {
        native_realtime: true,
        ..Demands::default()
    };
    for dp_size in [8usize, 64, 256] {
        let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
        for group in 0..3usize {
            let base = format!("http://dp-scale-{dp_size}-g{group}:8000");
            for rank in 0..dp_size {
                let w: Arc<dyn Worker> = Arc::new(
                    smg_worker::test_support::BasicWorkerBuilder::new(base.clone())
                        .worker_type(WorkerType::Regular)
                        .dp_config(rank, dp_size)
                        .status(WorkerStatus::Ready)
                        .build(),
                );
                workers.push(w);
            }
        }
        // Group 0 and Group 1 satisfy native_realtime (2 distinct kinds); Group 2 is off-projection.
        let mut idx = 0usize;
        let pool = PoolRecords::with_fixed_facts(&workers, &spec, &clock, |_| {
            let group = idx / dp_size;
            idx += 1;
            let mut fact = FixedFacts::default();
            match group {
                0 => {
                    fact.vision = true;
                    fact.demands.support.native_realtime = true;
                }
                1 => {
                    fact.vision = false;
                    fact.demands.support.native_realtime = true;
                }
                _ => {}
            }
            fact
        });
        let (_, primed) = pool.held_to_cached(rt_demand);
        let _ = primed;
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        // Exclude the off-projection DP engine (group 2) AND verify O(1) candidate reads.
        let off_engine = pool.fixed()[2 * dp_size].engine;
        let hard = HardExclusions {
            engines: &[off_engine],
            ..HardExclusions::default()
        };
        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let (_, cut) = pool.held_to_cached(rt_demand);
        let (cut, _, _) = cut.expect("groups 0 and 1 satisfy native_realtime");
        let cx = Constraints {
            places: Some(&cut),
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let mut f = single();
        f.now_micros = live.now_micros();
        let picked = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("t")
            .position;
        assert!((picked as usize) < 2 * dp_size);
        assert_eq!(SET_KEY_READS.with(Cell::get), 0);
        assert!(
            HARD_CANDIDATE_READS.with(Cell::get) <= 10,
            "dp_size={dp_size} inspected {} candidates",
            HARD_CANDIDATE_READS.with(Cell::get)
        );
        assert!(RECORDS_WRITTEN.with(Cell::get) <= 4);
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);
    }
}

#[test]
fn hard_retry_projected_exclusions_do_not_collide_across_reindexed_pools() {
    use std::collections::BTreeSet;

    use crate::engine::view::HardExclusions;

    let (spec, clock) = (applied("round_robin"), DecisionClock::new());
    let mk = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            smg_worker::test_support::BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let (x, a, b, c) = (
        mk("http://reidx-x:8000"),
        mk("http://reidx-a:8000"),
        mk("http://reidx-b:8000"),
        mk("http://reidx-c:8000"),
    );
    let mut pool_a_workers = vec![
        Arc::clone(&x),
        Arc::clone(&a),
        Arc::clone(&b),
        Arc::clone(&c),
    ];
    let mut pool_b_workers = vec![
        Arc::clone(&a),
        Arc::clone(&b),
        Arc::clone(&c),
        Arc::clone(&x),
    ];
    for i in 0..12 {
        let pad = mk(&format!("http://reidx-pad-{i}:8000"));
        pool_a_workers.push(Arc::clone(&pad));
        pool_b_workers.push(pad);
    }
    let pool_a = PoolRecords::new(&pool_a_workers, &spec, &clock);
    let pool_b = PoolRecords::new(&pool_b_workers, &spec, &clock);
    let places_a = [1u32, 2, 3];
    let places_b = [0u32, 1, 2];
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);

    // Same projected membership `[A, B, C]` and same absolute index `1` exclude `A` vs `B`.
    for by_engine in [false, true] {
        let hard = if by_engine {
            HardExclusions {
                places: &[],
                engines: &[1],
                list_digest: None,
                engine_slots: None,
                excluded_digest: None,
                stalled_digest: None,
                written_stalled: false,
            }
        } else {
            HardExclusions {
                places: &[1],
                engines: &[],
                list_digest: None,
                engine_slots: None,
                excluded_digest: None,
                stalled_digest: None,
                written_stalled: false,
            }
        };
        let mut seen_a = BTreeSet::new();
        let mut seen_b = BTreeSet::new();
        for _ in 0..6 {
            let cx_a = Constraints {
                places: Some(places_a.as_slice()),
                hard_excluded: Some(&hard),
                ..Constraints::default()
            };
            let mut f = single();
            f.now_micros = live.now_micros();
            let pa = decide(
                spec.engine(),
                &pool_a,
                &pool_a_workers,
                &live,
                &mut f,
                &cx_a,
            )
            .pick()
            .expect("pick A")
            .targets
            .first()
            .expect("t")
            .position;
            assert_ne!(pa, 1, "pool A excludes A (pos 1)");
            seen_a.insert(pool_a_workers[pa as usize].url().to_owned());

            let cx_b = Constraints {
                places: Some(places_b.as_slice()),
                hard_excluded: Some(&hard),
                ..Constraints::default()
            };
            let mut f = single();
            f.now_micros = live.now_micros();
            let pb = decide(
                spec.engine(),
                &pool_b,
                &pool_b_workers,
                &live,
                &mut f,
                &cx_b,
            )
            .pick()
            .expect("pick B")
            .targets
            .first()
            .expect("t")
            .position;
            assert_ne!(pb, 1, "pool B excludes B (pos 1)");
            seen_b.insert(pool_b_workers[pb as usize].url().to_owned());
        }
        assert_eq!(
            seen_a,
            BTreeSet::from([b.url().to_owned(), c.url().to_owned()]),
            "by_engine={by_engine}: pool A must rotate across both B and C"
        );
        assert_eq!(
            seen_b,
            BTreeSet::from([a.url().to_owned(), c.url().to_owned()]),
            "by_engine={by_engine}: pool B must rotate across both A and C"
        );
    }
}

#[test]
fn hard_retry_small_subset_power_of_two_draws_uniformly() {
    use std::collections::BTreeMap;

    use crate::engine::view::HardExclusions;

    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(16);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let subset = [0u32, 1, 2, 3, 4, 5];
    let hard = HardExclusions {
        places: &[0, 2],
        engines: &[],
        list_digest: None,
        engine_slots: None,
        excluded_digest: None,
        stalled_digest: None,
        written_stalled: false,
    };
    let cx = Constraints {
        places: Some(subset.as_slice()),
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let mut pair_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for seed in 0..120_000u64 {
        let mut f = single();
        f.seed = seed;
        f.now_micros = live.now_micros();
        let targets = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
            .pick()
            .expect("pick")
            .targets;
        assert_eq!(targets.len(), 2);
        let mut it = targets.iter();
        let (a, b) = (
            it.next().expect("a").position,
            it.next().expect("b").position,
        );
        assert_ne!(a, 0);
        assert_ne!(a, 2);
        assert_ne!(b, 0);
        assert_ne!(b, 2);
        let pair = if a < b { (a, b) } else { (b, a) };
        *pair_counts.entry(pair).or_default() += 1;
    }
    assert_eq!(pair_counts.len(), 6);
    for (pair, count) in pair_counts {
        assert!(
            (19_200..=20_800).contains(&count),
            "pair {pair:?} biased at {count} (expected ~20,000)"
        );
    }
}

#[test]
fn hard_retry_stale_out_of_bounds_place_does_not_panic() {
    use crate::engine::view::HardExclusions;

    for preset in ["round_robin", "random", "power_of_two"] {
        let (spec, clock) = (applied(preset), DecisionClock::new());
        let workers = fleet(16);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let hard = HardExclusions {
            places: &[1],
            engines: &[],
            list_digest: None,
            engine_slots: None,
            excluded_digest: None,
            stalled_digest: None,
            written_stalled: false,
        };
        let cx = Constraints {
            places: Some(&[1, 6, 99]),
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let mut f = single();
        f.seed = 7;
        f.now_micros = live.now_micros();
        let picked = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("t")
            .position;
        assert_eq!(
            picked, 6,
            "{preset} must ignore stale out-of-bounds place 99"
        );
    }
}

#[test]
fn session_keyed_hard_excluded_retries_stay_o1_as_fleet_grows() {
    use std::cell::Cell;

    use crate::{
        document::spec::PolicySpec,
        engine::{
            framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS},
            view::{HardExclusions, Identity},
        },
        policies::round_robin::SET_KEY_READS,
    };

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "sessions": {
            "sticky": { "ttl_s": 10, "sweep_s": 10 }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "rr",
            "sessions": "sticky"
        }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("policy");
    let spec = AppliedSpec::validate(&doc).expect("valid");
    let clock = DecisionClock::new();
    for size in [16usize, 64, 256] {
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        let hard = HardExclusions {
            places: &[0],
            ..HardExclusions::default()
        };
        let cx = Constraints {
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let mut f = single();
        f.session_key = Identity::plain("sess-1");
        f.now_micros = live.now_micros();
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        let picked = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx)
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("t")
            .position;
        assert_ne!(picked, 0, "size={size} must exclude row 0");
        assert!(
            RECORDS_WRITTEN.with(Cell::get) <= 4,
            "session-keyed hard retry size={size} must not scan the pool"
        );
        assert_eq!(SET_KEY_READS.with(Cell::get), 0);
        assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 10);
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);
    }
}

#[test]
fn session_keyed_hard_retries_honor_implicit_healthy_pins_and_canary() {
    use std::cell::Cell;

    use crate::{
        document::spec::PolicySpec,
        engine::{
            framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS},
            sticky_sessions::SessionVerdict,
            view::{HardExclusions, Identity},
        },
        policies::round_robin::SET_KEY_READS,
    };

    // Part A: sessions binding with empty filter list still enforces implicit Healthy and stalls.
    let implicit_json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "routing_key": { "sources": [{ "header": "x-session-id" }] } },
        "profiles": { "rr": { "filter": [], "pick": "round-robin" } },
        "sessions": { "sticky": { "ttl_s": 10, "sweep_s": 10 } },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "rr",
            "sessions": "sticky"
        }]
    });
    let implicit_doc: PolicySpec = serde_json::from_value(implicit_json).expect("policy");
    let implicit_spec = AppliedSpec::validate(&implicit_doc).expect("valid");
    let clock = DecisionClock::new();
    let workers = fleet(16);
    for worker in &workers[1..] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let pool = PoolRecords::new(&workers, &implicit_spec, &clock);
    let live = Live::at(implicit_spec.engine(), &clock, Instant::now(), None, None);
    let hard0 = HardExclusions {
        places: &[0],
        ..HardExclusions::default()
    };
    let mut f = single();
    f.session_key = Identity::plain("sess-implicit");
    f.now_micros = live.now_micros();
    let cx = Constraints {
        hard_excluded: Some(&hard0),
        ..Constraints::default()
    };
    assert!(
        matches!(
            decide(implicit_spec.engine(), &pool, &workers, &live, &mut f, &cx),
            Decision::Shed(_)
        ),
        "sessions binding with filter: [] must still reject NotReady rows on hard retry"
    );
    workers[14].set_status(WorkerStatus::Ready);
    workers[15].set_status(WorkerStatus::Ready);
    let cx_stalled = Constraints {
        stalled: &[14],
        hard_excluded: Some(&hard0),
        ..Constraints::default()
    };
    let clear_row = decide(
        implicit_spec.engine(),
        &pool,
        &workers,
        &live,
        &mut f,
        &cx_stalled,
    );
    let clear_pick = clear_row.pick().expect("clear ready row 15");
    assert_eq!(
        clear_pick.targets.first().expect("t").position,
        15,
        "sessions binding with filter: [] must skip stalled row 14 on hard retry"
    );
    assert!(matches!(
        clear_pick.session_verdict,
        SessionVerdict::Claimed(_)
    ));
    let cx_held = Constraints {
        stalled: &[14, 15],
        held: &[14, 15],
        hard_excluded: Some(&hard0),
        ..Constraints::default()
    };
    assert!(
        matches!(
            decide(
                implicit_spec.engine(),
                &pool,
                &workers,
                &live,
                &mut f,
                &cx_held
            ),
            Decision::Shed(_)
        ),
        "sessions binding with filter: [] must shed when all remaining ready rows are held"
    );

    // Part B: sticky pin preservation, re-pinning on excluded pin, overload steering, and O(1) cost.
    let sticky_json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "routing_key": { "sources": [{ "header": "x-session-id" }] } },
        "profiles": {
            "rr": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "sessions": { "sticky": { "ttl_s": 10, "sweep_s": 10, "inflight_cap": 4 } },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "rr",
            "sessions": "sticky"
        }]
    });
    let sticky_doc: PolicySpec = serde_json::from_value(sticky_json).expect("policy");
    for size in [16usize, 64, 256] {
        let spec = AppliedSpec::validate(&sticky_doc).expect("valid");
        let workers = fleet(size);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);

        let mut f = single();
        f.session_key = Identity::plain("sess-pin");
        f.now_micros = live.now_micros();
        let first = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f,
            &Constraints::default(),
        );
        let first_pick = first.pick().expect("initial claim");
        assert!(matches!(
            first_pick.session_verdict,
            SessionVerdict::Claimed(_)
        ));
        let first_pos = first_pick.targets.first().expect("t").position;

        // Excluding a different worker preserves the existing sticky pin in O(1).
        let other_pos = (first_pos + 1) % size as u32;
        let hard_other = HardExclusions {
            places: &[other_pos],
            ..HardExclusions::default()
        };
        let cx_other = Constraints {
            hard_excluded: Some(&hard_other),
            ..Constraints::default()
        };
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        let kept = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx_other);
        let kept_pick = kept.pick().expect("pinned retry");
        assert_eq!(kept_pick.targets.first().expect("t").position, first_pos);
        assert_eq!(kept_pick.session_verdict, SessionVerdict::Pinned);
        assert!(RECORDS_WRITTEN.with(Cell::get) <= 4);
        assert_eq!(SET_KEY_READS.with(Cell::get), 0);
        assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 10);
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);

        // Excluding the pinned worker draws a survivor in O(1) and updates the session pin.
        let hard_pin = HardExclusions {
            places: &[first_pos],
            ..HardExclusions::default()
        };
        let cx_pin = Constraints {
            hard_excluded: Some(&hard_pin),
            ..Constraints::default()
        };
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let repinned = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx_pin);
        let repinned_pick = repinned.pick().expect("repinned retry");
        let second_pos = repinned_pick.targets.first().expect("t").position;
        assert_ne!(second_pos, first_pos);
        assert!(matches!(
            repinned_pick.session_verdict,
            SessionVerdict::Claimed(_)
        ));
        assert!(RECORDS_WRITTEN.with(Cell::get) <= 4);
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);

        // A repeat retry excluding first_pos (and an unexcluded call while first_pos is NotReady)
        // follows the newly claimed secondary pin second_pos.
        let repeat_pin = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx_pin);
        let repeat_pick = repeat_pin.pick().expect("repeat retry pinned to second");
        assert_eq!(repeat_pick.targets.first().expect("t").position, second_pos);
        assert_eq!(repeat_pick.session_verdict, SessionVerdict::Pinned);
        workers[first_pos as usize].set_status(WorkerStatus::NotReady);
        let follow = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f,
            &Constraints::default(),
        );
        let follow_pick = follow.pick().expect("follow-up");
        assert_eq!(follow_pick.targets.first().expect("t").position, second_pos);
        assert_eq!(follow_pick.session_verdict, SessionVerdict::Pinned);
        workers[first_pos as usize].set_status(WorkerStatus::Ready);

        // Soft-stalled or overloaded pin with healthy alternatives stays O(1) via bounded draw.
        let stalled_pin = [second_pos];
        let cx_stalled_pin = Constraints {
            stalled: &stalled_pin,
            hard_excluded: Some(&hard_pin),
            ..Constraints::default()
        };
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let off_stalled = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f,
            &cx_stalled_pin,
        );
        let off_stalled_pick = off_stalled.pick().expect("bounded draw off stalled pin");
        let stalled_alt = off_stalled_pick.targets.first().expect("t").position;
        assert_ne!(stalled_alt, first_pos);
        assert_ne!(stalled_alt, second_pos);
        assert!(matches!(
            off_stalled_pick.session_verdict,
            SessionVerdict::Claimed(_)
        ));
        let stalled_reads = RECORDS_WRITTEN.with(Cell::get);
        assert!(
            stalled_reads <= 4,
            "size={size}: soft-stalled pin replacement must not scan pool (reads={stalled_reads})"
        );
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);

        workers[stalled_alt as usize].set_overloaded(true);
        workers[second_pos as usize].set_overloaded(true);
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let steered = decide(spec.engine(), &pool, &workers, &live, &mut f, &cx_pin);
        let steered_pick = steered.pick().expect("bounded draw off overloaded pin");
        let third_pos = steered_pick.targets.first().expect("t").position;
        assert_ne!(third_pos, first_pos);
        assert_ne!(third_pos, second_pos);
        assert_ne!(third_pos, stalled_alt);
        assert!(matches!(
            steered_pick.session_verdict,
            SessionVerdict::Claimed(_)
        ));
        let overloaded_reads = RECORDS_WRITTEN.with(Cell::get);
        assert!(
            overloaded_reads <= 6,
            "size={size}: overloaded pin replacement must stay bounded (reads={overloaded_reads})"
        );
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);

        // Fresh key with all non-excluded rows overloaded steers to least-in-flight without claiming.
        let target_pos = (first_pos + 2) % size as u32;
        for (idx, worker) in workers.iter().enumerate() {
            worker.set_overloaded(true);
            if idx != target_pos as usize {
                worker.increment_load();
                worker.increment_load();
            }
        }
        let mut f_fresh = single();
        f_fresh.session_key = Identity::plain("sess-fresh-overloaded");
        f_fresh.now_micros = live.now_micros();
        RECORDS_WRITTEN.with(|n| n.set(0));
        let all_overloaded = decide(spec.engine(), &pool, &workers, &live, &mut f_fresh, &cx_pin);
        let ov_writes = RECORDS_WRITTEN.with(Cell::get);
        assert!(
            ov_writes <= size as u32,
            "lifted overload session fallback must reuse populated rows without a second scan (wrote {ov_writes})"
        );
        let ov_pick = all_overloaded
            .pick()
            .expect("AllVetoed::Steer picks least-in-flight non-excluded row");
        assert_eq!(ov_pick.targets.first().expect("t").position, target_pos);
        assert_eq!(
            ov_pick.session_verdict,
            SessionVerdict::None,
            "lifted overload pick must not claim session ownership"
        );
        for worker in &workers {
            worker.set_overloaded(false);
        }
        let after_lift = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f_fresh,
            &Constraints::default(),
        );
        assert!(
            matches!(
                after_lift.pick().expect("post-lift").session_verdict,
                SessionVerdict::Claimed(_)
            ),
            "fresh key must remain unpinned after lifted overload pick"
        );

        // All non-excluded workers NotReady sheds in a single pool scan.
        for (idx, worker) in workers.iter().enumerate() {
            if idx as u32 != first_pos {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        let mut f_shed = single();
        f_shed.session_key = Identity::plain("sess-fresh-shed");
        f_shed.now_micros = live.now_micros();
        RECORDS_WRITTEN.with(|n| n.set(0));
        let shed_dec = decide(spec.engine(), &pool, &workers, &live, &mut f_shed, &cx_pin);
        let shed_writes = RECORDS_WRITTEN.with(Cell::get);
        assert!(
            matches!(shed_dec, Decision::Shed(_)),
            "all non-excluded NotReady must shed"
        );
        assert!(
            shed_writes <= size as u32,
            "shedding session hard retry must scan once, not twice (wrote {shed_writes})"
        );
        for worker in &workers {
            worker.set_status(WorkerStatus::Ready);
        }

        // Sparse ready hard-retry pool keeps fallback round-robin turn across distinct fresh keys.
        {
            let workers = fleet(16);
            for worker in &workers[3..] {
                worker.set_status(WorkerStatus::NotReady);
            }
            let pool = PoolRecords::new(&workers, &spec, &clock);
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let hard0 = HardExclusions {
                places: &[0],
                ..HardExclusions::default()
            };
            let cx0 = Constraints {
                hard_excluded: Some(&hard0),
                ..Constraints::default()
            };
            let mut f1 = single();
            f1.session_key = Identity::plain("sess-sparse-1");
            f1.now_micros = live.now_micros();
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            RECORDS_WRITTEN.with(|n| n.set(0));
            let d1 = decide(spec.engine(), &pool, &workers, &live, &mut f1, &cx0);
            let p1 = d1.pick().expect("first sparse pick");
            assert_eq!(p1.targets.first().expect("t").position, 1);
            assert!(matches!(p1.session_verdict, SessionVerdict::Claimed(_)));
            assert!(
                DRAWN_FALLBACK_SCANS.with(Cell::get) <= 1,
                "first sparse pick must scan at most once"
            );
            assert!(
                RECORDS_WRITTEN.with(Cell::get) <= 16,
                "first sparse fallback must not scan the pool twice"
            );

            let mut f2 = single();
            f2.session_key = Identity::plain("sess-sparse-2");
            f2.now_micros = live.now_micros();
            RECORDS_WRITTEN.with(|n| n.set(0));
            let d2 = decide(spec.engine(), &pool, &workers, &live, &mut f2, &cx0);
            let p2 = d2.pick().expect("second sparse pick");
            assert_eq!(
                p2.targets.first().expect("t").position,
                2,
                "fresh keyed hard retry must advance to row 2 instead of repeating row 1"
            );
            assert!(matches!(p2.session_verdict, SessionVerdict::Claimed(_)));
            assert!(
                RECORDS_WRITTEN.with(Cell::get) <= 16,
                "second sparse pick must not scan the pool twice"
            );

            // Cursor now stands at slot 3 ahead of NotReady slots 3..15, forcing a whole-pool
            // fallback that must run once, stay within 16 writes, and resume alternating 1 -> 2.
            let mut f3 = single();
            f3.session_key = Identity::plain("sess-sparse-3");
            f3.now_micros = live.now_micros();
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            RECORDS_WRITTEN.with(|n| n.set(0));
            let d3 = decide(spec.engine(), &pool, &workers, &live, &mut f3, &cx0);
            let p3 = d3.pick().expect("third sparse pick");
            assert_eq!(p3.targets.first().expect("t").position, 1);
            assert!(matches!(p3.session_verdict, SessionVerdict::Claimed(_)));
            assert_eq!(
                DRAWN_FALLBACK_SCANS.with(Cell::get),
                1,
                "fallback across NotReady slots 3..15 must run exactly once"
            );
            assert!(
                RECORDS_WRITTEN.with(Cell::get) <= 16,
                "fallback sparse pick must not scan the pool twice"
            );

            let mut f4 = single();
            f4.session_key = Identity::plain("sess-sparse-4");
            f4.now_micros = live.now_micros();
            let d4 = decide(spec.engine(), &pool, &workers, &live, &mut f4, &cx0);
            let p4 = d4.pick().expect("fourth sparse pick");
            assert_eq!(p4.targets.first().expect("t").position, 2);
        }
    }

    // Soft `not-tried` restoring `cx.excluded` resolves existing pin A before claiming B.
    {
        let latest_json = serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": { "routing_key": { "sources": [{ "header": "x-session-id" }] } },
            "profiles": {
                "rr": { "filter": ["healthy", "not-tried"], "pick": "round-robin" }
            },
            "sessions": {
                "sticky": { "ttl_s": 10, "sweep_s": 10, "recovery": "latest" }
            },
            "bindings": [{
                "match": { "model": "*" },
                "profile": "rr",
                "sessions": "sticky"
            }]
        });
        let latest_doc: PolicySpec = serde_json::from_value(latest_json).expect("latest policy");
        let latest_spec = AppliedSpec::validate(&latest_doc).expect("valid latest");
        let workers = fleet(16);
        for worker in &workers[3..] {
            worker.set_status(WorkerStatus::NotReady);
        }
        let pool = PoolRecords::new(&workers, &latest_spec, &clock);
        let live = Live::at(latest_spec.engine(), &clock, Instant::now(), None, None);
        let hard0 = HardExclusions {
            places: &[0],
            ..HardExclusions::default()
        };
        let mut f = single();
        f.session_key = Identity::plain("sess-soft-restore");
        f.now_micros = live.now_micros();
        // Pin row 1 while row 2 is NotReady.
        workers[2].set_status(WorkerStatus::NotReady);
        let pin_a_dec = decide(
            latest_spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f,
            &Constraints {
                hard_excluded: Some(&hard0),
                ..Constraints::default()
            },
        );
        let pin_a = pin_a_dec.pick().expect("claim A");
        assert_eq!(pin_a.targets.first().expect("t").position, 1);
        workers[2].set_status(WorkerStatus::Ready);

        // Both surviving rows 1 (pin A) and 2 (B) are in soft `cx.excluded`; repeating the
        // identical restoration must keep pin A (`Pinned`) on every turn while interleaved fresh
        // keys alternate cleanly between rows 1 and 2 without losing turns to pinned requests.
        let soft_excl = [pool.fixed()[1].id, pool.fixed()[2].id];
        let soft_cx = Constraints {
            excluded: &soft_excl,
            hard_excluded: Some(&hard0),
            ..Constraints::default()
        };
        let mut fresh_positions = Vec::new();
        for turn in 0..2 {
            let restored_dec = decide(
                latest_spec.engine(),
                &pool,
                &workers,
                &live,
                &mut f,
                &soft_cx,
            );
            let restored = restored_dec.pick().expect("restored pick");
            assert_eq!(
                restored.targets.first().expect("t").position,
                1,
                "turn {turn} must stay pinned to A"
            );
            assert_eq!(
                restored.session_verdict,
                SessionVerdict::Pinned,
                "soft not-tried restoration turn {turn} must preserve pin A without claiming B"
            );
            let mut f_interleaved = single();
            let key_name = format!("sess-soft-interleaved-{turn}");
            f_interleaved.session_key = Identity::plain(&key_name);
            f_interleaved.now_micros = live.now_micros();
            let fresh_dec = decide(
                latest_spec.engine(),
                &pool,
                &workers,
                &live,
                &mut f_interleaved,
                &soft_cx,
            );
            let fresh_pick = fresh_dec.pick().expect("interleaved fresh pick");
            fresh_positions.push(fresh_pick.targets.first().expect("t").position);
        }
        assert!(
            matches!(fresh_positions.as_slice(), [1, 2] | [2, 1]),
            "interleaved fresh keys must alternate across rows 1 and 2, got {fresh_positions:?}"
        );

        // When non-excluded workers are ready, a soft-excluded pinned retry must draw its
        // replacement in O(1) on the shared cursor without scanning the pool or repeating primary.
        for worker in &workers {
            worker.set_status(WorkerStatus::Ready);
        }
        let mut f_pin12 = single();
        f_pin12.session_key = Identity::plain("sess-soft-replace-o1");
        f_pin12.now_micros = live.now_micros();
        for (idx, worker) in workers.iter().enumerate() {
            if idx != 12 {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        let claim12 = decide(
            latest_spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f_pin12,
            &Constraints {
                hard_excluded: Some(&hard0),
                ..Constraints::default()
            },
        );
        assert_eq!(
            claim12
                .pick()
                .expect("claim 12")
                .targets
                .first()
                .expect("t")
                .position,
            12
        );
        for worker in &workers {
            worker.set_status(WorkerStatus::Ready);
        }
        let excl12 = [pool.fixed()[12].id];
        let replace_cx = Constraints {
            excluded: &excl12,
            hard_excluded: Some(&hard0),
            ..Constraints::default()
        };
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        RECORDS_WRITTEN.with(|w| w.set(0));
        let replace_dec = decide(
            latest_spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f_pin12,
            &replace_cx,
        );
        let replace_pos = replace_dec
            .pick()
            .expect("o1 replacement pick")
            .targets
            .first()
            .expect("t")
            .position;
        assert_ne!(replace_pos, 0);
        assert_ne!(replace_pos, 12);
        assert_eq!(
            DRAWN_FALLBACK_SCANS.with(Cell::get),
            0,
            "soft-excluded pinned retry with ready peers must not scan the whole pool"
        );
        assert!(
            RECORDS_WRITTEN.with(Cell::get) <= 6,
            "soft-excluded pinned retry must stay O(1), wrote {}",
            RECORDS_WRITTEN.with(Cell::get)
        );
        let mut f_next = single();
        f_next.session_key = Identity::plain("sess-soft-replace-fresh");
        f_next.now_micros = live.now_micros();
        let next_pos = decide(
            latest_spec.engine(),
            &pool,
            &workers,
            &live,
            &mut f_next,
            &replace_cx,
        )
        .pick()
        .expect("fresh pick after o1 replacement")
        .targets
        .first()
        .expect("t")
        .position;
        assert_ne!(
            next_pos, replace_pos,
            "fresh key after soft-excluded replacement must advance the shared retry cursor"
        );

        // Nine forced cursor commit losses on a healthy pool must reserve turns atomically
        // without falling back to a full live-row pool scan or exceeding bounded candidate reads.
        use crate::{
            engine::framework::HARD_CANDIDATE_READS, policies::round_robin::FORCE_COMMIT_LOSSES,
        };

        FORCE_COMMIT_LOSSES.with(|n| n.set(9));
        let mut contended_picks = Vec::new();
        for i in 0..5 {
            let mut f_contend = single();
            let key_name = format!("sess-contend-{i}");
            f_contend.session_key = Identity::plain(&key_name);
            f_contend.now_micros = live.now_micros();
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            RECORDS_WRITTEN.with(|w| w.set(0));
            HARD_CANDIDATE_READS.with(|r| r.set(0));
            let pos = decide(
                latest_spec.engine(),
                &pool,
                &workers,
                &live,
                &mut f_contend,
                &replace_cx,
            )
            .pick()
            .expect("contended draw")
            .targets
            .first()
            .expect("t")
            .position;
            assert_eq!(
                DRAWN_FALLBACK_SCANS.with(Cell::get),
                0,
                "cursor contention on draw {i} must not fall back to a full scan"
            );
            assert!(
                RECORDS_WRITTEN.with(Cell::get) <= 11,
                "contended healthy draw {i} must stay bounded, wrote {}",
                RECORDS_WRITTEN.with(Cell::get)
            );
            assert!(
                HARD_CANDIDATE_READS.with(Cell::get) <= 20,
                "contended healthy draw {i} must bound candidate reads, read {}",
                HARD_CANDIDATE_READS.with(Cell::get)
            );
            contended_picks.push(pos);
        }
        assert_eq!(
            FORCE_COMMIT_LOSSES.with(Cell::get),
            0,
            "all nine forced commit losses must be exercised"
        );
        for pair in contended_picks.windows(2) {
            assert_ne!(
                pair[0], pair[1],
                "consecutive contended draws must advance to distinct primaries: {contended_picks:?}"
            );
        }
    }

    // Part C: canary session-keyed hard retries honor implicit Healthy and session pins.
    let canary_json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "routing_key": { "sources": [{ "header": "x-session-id" }] } },
        "profiles": {
            "base": { "filter": ["healthy"], "pick": "round-robin" },
            "next": { "filter": [], "pick": "round-robin" }
        },
        "sessions": { "sticky": { "ttl_s": 10, "sweep_s": 10 } },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "base",
            "sessions": "sticky",
            "canary": { "profile": "next", "percent": 100 }
        }]
    });
    let canary_doc: PolicySpec = serde_json::from_value(canary_json).expect("policy");
    let canary_spec = AppliedSpec::validate(&canary_doc).expect("valid");
    let workers = fleet(16);
    for worker in &workers[1..] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let pool = PoolRecords::new(&workers, &canary_spec, &clock);
    let live = Live::at(canary_spec.engine(), &clock, Instant::now(), None, None);
    let mut f = single();
    f.session_key = Identity::plain("sess-canary");
    f.now_micros = live.now_micros();
    assert!(
        matches!(
            decide_by_canary(canary_spec.engine(), &pool, &workers, &live, &mut f, &cx),
            Decision::Shed(_)
        ),
        "canary sessions binding with filter: [] must reject NotReady rows on hard retry"
    );
    for worker in &workers {
        worker.set_status(WorkerStatus::Ready);
    }
    let c0_pick = decide_by_canary(
        canary_spec.engine(),
        &pool,
        &workers,
        &live,
        &mut f,
        &Constraints::default(),
    );
    let c0 = c0_pick
        .pick()
        .expect("canary initial")
        .targets
        .first()
        .expect("t")
        .position;
    let other_c = (c0 + 1) % 16;
    let hard_other_c = HardExclusions {
        places: &[other_c],
        ..HardExclusions::default()
    };
    let kept_c = decide_by_canary(
        canary_spec.engine(),
        &pool,
        &workers,
        &live,
        &mut f,
        &Constraints {
            hard_excluded: Some(&hard_other_c),
            ..Constraints::default()
        },
    );
    let kept_c_pick = kept_c.pick().expect("canary pinned");
    assert_eq!(kept_c_pick.targets.first().expect("t").position, c0);
    assert_eq!(kept_c_pick.session_verdict, SessionVerdict::Pinned);
    let hard_c0 = HardExclusions {
        places: &[c0],
        ..HardExclusions::default()
    };
    let repinned_c = decide_by_canary(
        canary_spec.engine(),
        &pool,
        &workers,
        &live,
        &mut f,
        &Constraints {
            hard_excluded: Some(&hard_c0),
            ..Constraints::default()
        },
    );
    let repinned_c_pick = repinned_c.pick().expect("canary repinned");
    let c1 = repinned_c_pick.targets.first().expect("t").position;
    assert_ne!(c1, c0);
    assert!(matches!(
        repinned_c_pick.session_verdict,
        SessionVerdict::Claimed(_)
    ));
    let repeat_c = decide_by_canary(
        canary_spec.engine(),
        &pool,
        &workers,
        &live,
        &mut f,
        &Constraints {
            hard_excluded: Some(&hard_c0),
            ..Constraints::default()
        },
    );
    let repeat_c_pick = repeat_c.pick().expect("canary repeat pinned");
    assert_eq!(repeat_c_pick.targets.first().expect("t").position, c1);
    assert_eq!(repeat_c_pick.session_verdict, SessionVerdict::Pinned);
    workers[c0 as usize].set_status(WorkerStatus::NotReady);
    let follow_c = decide_by_canary(
        canary_spec.engine(),
        &pool,
        &workers,
        &live,
        &mut f,
        &Constraints::default(),
    );
    let follow_c_pick = follow_c.pick().expect("canary follow-up");
    assert_eq!(follow_c_pick.targets.first().expect("t").position, c1);
    assert_eq!(follow_c_pick.session_verdict, SessionVerdict::Pinned);
}
