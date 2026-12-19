//! A draw that is refused and falls back to the whole pass: each worker's
//! record is written at most once, and the decision reads it as written.

use super::{
    draws::{answer, targets},
    *,
};
use crate::engine::decision::LiftedVeto;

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
