//! A draw the rows a host named join: the join and its mean, a pool read
//! whole, the stages a sampled `best` draws under, and the cap of those rows.

use super::*;

/// Behind the draw of a `best` that takes a sample, the rows a host
/// named join the rows drawn: the deepest named holder leads whether the
/// draw reached it or not, one a filter refuses leaves the lead to the
/// next, and a named row the draw reached too is handed out once.
#[test]
fn the_rows_a_host_named_join_the_rows_a_sampled_best_drew() {
    use crate::engine::affinity_feed::LOOKS_BEHIND;
    let engine = preset("cache_aware");
    assert_eq!(engine.needs().sample, 16);
    let holders = [holding(20, 8), holding(40, 12)];
    LOOKS_BEHIND.with(|looks| looks.set(0));
    for (down, lead) in [(64u32, 40u32), (40, 20)] {
        let pool = pool_of(64, |i| i == down);
        for seed in 0..200u64 {
            let got = drawn(&engine, &naming(seed, &holders), &pool);
            assert!(got.trace().drew_first(), "seed {seed}: the decision drew");
            let rows = positions(&got);
            assert_eq!(rows.first(), Some(&lead), "seed {seed}, row {down} down");
            let mut once = rows.clone();
            once.sort_unstable();
            once.dedup();
            assert_eq!(once.len(), rows.len(), "seed {seed}: {rows:?}, a row twice");
        }
    }
    // Behind the draw the stages search the rows named: no walk looked
    // behind its cursor in any of the decisions.
    assert_eq!(LOOKS_BEHIND.with(std::cell::Cell::get), 0);
}

/// The resident-work stage answers row by row, as the least-load stage
/// does, so a `best` that takes a sample draws under it: for a request
/// whose host names rows, over a pool of more than twice the sample and
/// of sixteen rows or more, the decision draws, and the stage costs the
/// rows drawn and the rows named among themselves. The row of least work
/// among the rows handed leads, so the pool's least row leads where the
/// sample reached it and not otherwise. A request that names no row
/// reads the pool whole, and there that row leads.
#[test]
fn a_sampled_best_draws_under_the_resident_work_stage() {
    let engine = Engine::new(
        vec![Profile {
            name: "sampled".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(scorers::ResidentWork::new(0)),
                weight: 1.0,
            }],
            picker: Box::new(pickers::SampledBest::new(4)),
        }],
        vec![Binding {
            model: "m".into(),
            profile: 0,
            ..single_binding()
        }],
        1,
        Needs::default(),
    );
    // Every row holds one request and reports its resident tokens, fewer
    // the further its place: no two rows hold the same work, and the
    // last row holds the least of the pool.
    let pool: Vec<Candidate> = pool_of(64, |_| false)
        .into_iter()
        .map(|row| Candidate {
            in_flight: 1,
            load: Some(view::LoadRow {
                running: 1,
                resident_tokens: 1_000 * (64 - row.position),
                resident_counted: true,
                ..view::LoadRow::default()
            }),
            ..row
        })
        .collect();
    let holders = [holding(20, 8)];
    let mut led = 0;
    for seed in 0..64u64 {
        let got = drawn(&engine, &naming(seed, &holders), &pool);
        assert!(got.trace().drew_first(), "seed {seed}: the decision drew");
        let handed = positions(&got);
        assert_eq!(
            handed.first(),
            handed.iter().max(),
            "seed {seed}: the furthest of the rows handed leads"
        );
        led += u32::from(handed.first() == Some(&63));
    }
    assert!(
        led < 32,
        "the pool's least row led {led} of 64 decisions over a sample of four"
    );
    let whole = drawn(&engine, &request(1), &pool);
    assert!(!whole.trace().drew_first(), "no row named: the pool whole");
    assert_eq!(positions(&whole).first(), Some(&63));
}

/// A host caps each list of rows it names at the picker's sample. Past
/// it a decision reads dearer and is never wrong, so a debug build
/// alone stops, by the assertion's own words.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "at or under the profile's sample")]
fn rows_named_past_the_sample_stop_a_debug_build_where_the_picker_draws() {
    let engine = preset("cache_aware");
    let holders: Vec<crate::engine::AffinityHolder> = (0..17).map(|row| holding(row, 12)).collect();
    let decision = drawn(&engine, &naming(1, &holders), &pool_of(64, |_| false));
    panic!("seventeen rows named answered {decision:?}");
}

/// A pool of at most twice the sample is read whole, rows named or not,
/// and so is a larger pool whose host names none: the draw is for the
/// pools a host names rows in.
#[test]
fn a_sampled_best_reads_a_small_pool_and_a_pool_with_no_rows_named_whole() {
    let (engine, twin) = (preset("cache_aware"), preset("cache_aware"));
    let holders = [holding(3, 12)];
    for seed in 0..40u64 {
        // Twice the sample, rows named: the whole pass, row for row.
        let pool = pool_of(32, |i| i % 17 == 5);
        let facts = naming(seed, &holders);
        let got = drawn(&engine, &facts, &pool);
        assert!(!got.trace().drew_first(), "seed {seed}");
        assert_eq!(got, whole_pass(&twin, &facts, &pool), "seed {seed}");
        // One row more: the decision draws.
        let pool = pool_of(33, |i| i % 17 == 5);
        let got = drawn(&engine, &facts, &pool);
        assert!(got.trace().drew_first(), "seed {seed}");
        // No rows named: the whole pass, whatever the pool's size.
        let pool = pool_of(257, |i| i % 17 == 5);
        let facts = request(seed);
        let got = drawn(&engine, &facts, &pool);
        assert!(!got.trace().drew_first(), "seed {seed}");
        assert_eq!(got, whole_pass(&twin, &facts, &pool), "seed {seed}");
    }
}

/// The joined mark stands only beside the draw's: under a filter that is
/// not row-wise a `best` that takes a sample reads its pool whole,
/// whatever rows the host names.
#[test]
fn a_joined_picker_under_a_stage_that_is_not_row_wise_never_draws() {
    /// Keeps every row, and its word on one row is not its whole word.
    #[derive(Debug)]
    struct Whole;
    impl Filter for Whole {
        fn name(&self) -> &'static str {
            "whole"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }
    let engine = Engine::new(
        vec![Profile {
            name: "whole".into(),
            filters: vec![Box::new(Healthy), Box::new(Whole)],
            scorers: Vec::new(),
            picker: Box::new(pickers::SampledBest::new(16)),
        }],
        vec![single_binding()],
        1,
        Needs::default(),
    );
    // It says no sample: a stage that is not row-wise reads the pool whole.
    assert_eq!(engine.needs().sample, 0);
    let holders = [holding(3, 12)];
    let pool = pool_of(64, |_| false);
    for seed in 0..20u64 {
        let got = drawn(&engine, &naming(seed, &holders), &pool);
        assert!(!got.trace().drew_first(), "seed {seed}");
        assert_eq!(got.trace().survivors.get(), Some(64), "seed {seed}");
    }
}

/// The mean the spill gate reads behind a draw is the drawn rows': four
/// named holders with seven in flight spill against rows drawn at two,
/// where the mean of the rows handed, the holders among them, would
/// keep each of them in the lead.
#[test]
fn the_rows_named_do_not_move_the_mean_they_are_judged_against() {
    let engine = preset("cache_aware");
    let holders = [
        holding(8, 12),
        holding(24, 12),
        holding(40, 12),
        holding(56, 12),
    ];
    let pool: Vec<Candidate> = (0..64u32)
        .map(|i| candidate(i, if i % 16 == 8 { 7 } else { 2 }))
        .collect();
    let mut led = 0u32;
    for seed in 0..200u64 {
        let got = drawn(&engine, &naming(seed, &holders), &pool);
        assert!(got.trace().drew_first(), "seed {seed}");
        led += u32::from(positions(&got).first().is_some_and(|row| row % 16 == 8));
    }
    // A draw that takes all four holders reads a mean they pass: rare.
    assert!(led < 20, "{led} of 200 decisions were led by a busy holder");
}

/// The mean the join hands on is of the drawn rows' own counts.
#[test]
fn the_join_hands_on_the_mean_of_the_drawn_rows_counts() {
    let pool: Vec<Candidate> = (0..)
        .zip([6, 2, 9, 9])
        .map(|(position, in_flight)| Candidate {
            position,
            in_flight,
            ..Candidate::default()
        })
        .collect();
    let facts = RequestFacts::default();
    let mut kept = vec![0, 1];
    let mean = join_named(
        &facts,
        &AffinityRows::default(),
        &pool,
        &mut |_: &Candidate| true,
        &mut kept,
    );
    assert_eq!(mean, 4.0);
}

/// A named row past the pool names no candidate: the join passes over
/// it in every build and asks no filter about it. A decision of a debug
/// build stops before the join ([`debug_assert_named`]).
#[test]
fn the_join_passes_over_a_row_named_past_the_pool() {
    let pool = pool_of(4, |i| i == 2);
    let holders = [holding(1, 12), holding(2, 12), holding(9, 12)];
    let named = AffinityRows {
        holders: &holders,
        warming: &[3, 4, u32::MAX],
        ..AffinityRows::default()
    };
    let mut asked = Vec::new();
    let mut keep = |row: &Candidate| {
        asked.push(row.position);
        row.health.healthy
    };
    let mut kept = vec![0];
    join_named(
        &RequestFacts::default(),
        &named,
        &pool,
        &mut keep,
        &mut kept,
    );
    assert_eq!(kept, [0, 1, 3], "the pool's rows a filter keeps join");
    assert_eq!(
        asked,
        [1, 2, 3],
        "a filter is asked of the pool's rows alone"
    );
}

/// A host caps the rows it names by the sample of the profile that
/// decides, which [`Engine::sample_for`] says; the engine's summary
/// holds the largest sample of every profile. The cache-aware preset
/// says sixteen for a model's single decision.
#[test]
fn a_host_reads_the_cap_of_the_rows_it_names_from_the_profile_that_decides() {
    let engine = two_samples();
    assert_eq!(engine.needs().sample, 16);
    let pool = pool_of(64, |_| false);
    let holders: Vec<crate::engine::AffinityHolder> = (0..16).map(|row| holding(row, 12)).collect();
    for (model, sample) in [("narrow", 4usize), ("wide", 16)] {
        let cap = engine.sample_for(model, Phase::Single) as usize;
        assert_eq!(cap, sample, "{model}");
        let facts = RequestFacts {
            model,
            ..naming(1, &holders[..cap])
        };
        let got = drawn(&engine, &facts, &pool);
        assert!(got.trace().drew_first(), "{model}: capped so, it draws");
    }
    let cache_aware = preset("cache_aware");
    assert_eq!(cache_aware.sample_for("m", Phase::Single), 16);
}

/// Capped by the engine's summary instead, the rows a host names under
/// the narrower profile stand past its picker's sample: a debug build
/// stops, by the assertion's own words.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "at or under the profile's sample")]
fn rows_capped_by_the_engines_summary_stop_a_debug_build_under_a_narrower_profile() {
    let engine = two_samples();
    let holders: Vec<crate::engine::AffinityHolder> = (0..engine.needs().sample)
        .map(|row| holding(row, 12))
        .collect();
    let facts = RequestFacts {
        model: "narrow",
        ..naming(1, &holders)
    };
    let decision = drawn(&engine, &facts, &pool_of(64, |_| false));
    panic!("sixteen rows named under a sample of four answered {decision:?}");
}
