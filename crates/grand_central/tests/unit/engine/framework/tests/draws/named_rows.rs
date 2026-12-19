//! A draw the rows a host named join: the join and its mean, a pool read
//! whole, the stages a sampled `best` draws under, and the cap of those rows.

use super::*;

/// Behind the draw of a `best` that takes a sample, the rows a host
/// named join the rows drawn: the deepest named holder leads whether the
/// draw reached it or not, one a filter refuses leaves the lead to the
/// next, and a named row the draw reached too is handed out once.
#[test]
fn the_rows_a_host_named_join_the_rows_a_sampled_best_drew() {
    let engine = preset("cache_aware");
    assert_eq!(engine.needs().sample, 16);
    let holders = [holding(20, 8), holding(40, 12)];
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
}

/// The resident-work stage answers row by row, as the least-load stage
/// does, so a `best` that takes a sample draws under it: over a pool of
/// more than twice the sample and of sixteen rows or more, the decision
/// draws whether or not the host names rows, and the stage costs the
/// drawn (and any named) rows among themselves. The row of least work
/// among the rows handed leads, so the pool's least row leads where the
/// sample reached it and not otherwise.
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
    let unnamed = drawn(&engine, &request(1), &pool);
    assert!(
        unnamed.trace().drew_first(),
        "no affinity stage: draws without named rows"
    );
    let handed = positions(&unnamed);
    assert_eq!(handed.first(), handed.iter().max());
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
        LoadReportCutoff::ANY_AGE,
    );
    assert_eq!(mean, (4.0, false));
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
        LoadReportCutoff::ANY_AGE,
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

fn sampled_doc(profile: &str) -> Engine {
    let json = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{profile}}},"bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    );
    serde_json::from_str::<PolicySpec>(&json)
        .expect("valid policy json")
        .validate()
        .expect("policy validates")
}

/// Without an affinity stage, `best{sample}` draws its sample on every request once the pool
/// holds at least `DRAW_FROM` rows and more than twice the sample, keeping record writes flat.
#[test]
fn non_affinity_sampled_best_draws_sample_without_named_rows_and_stays_flat() {
    let profiles = [
        (r#"{"pick":{"best":{"sample":16}}}"#, 16usize, true),
        (
            r#"{"filter":["healthy","not-overloaded"],"score":["least-load"],"pick":{"best":{"sample":16}}}"#,
            16,
            false,
        ),
        (
            r#"{"filter":["healthy"],"score":["least-load"],"pick":{"best":{"sample":4}}}"#,
            4,
            false,
        ),
    ];
    for (profile_json, sample, matches_pass) in profiles {
        let engine = sampled_doc(profile_json);
        let floor = DRAW_FROM.max(2 * sample + 1);
        for rows in [8u32, 15, 16, 32, 33, 64, 512] {
            let pool: Vec<Candidate> = pool_of(rows, |_| false)
                .into_iter()
                .map(|c| Candidate {
                    in_flight: (rows - c.position) % 19,
                    ..c
                })
                .collect();
            let expects_draw = pool.len() >= floor;
            let seeds = if rows == 512 { 8u64 } else { 32 };
            for seed in 0..seeds {
                let facts = request(seed ^ u64::from(rows) << 32);
                let got = drawn(&engine, &facts, &pool);
                assert_eq!(
                    got.trace().drew_first(),
                    expects_draw,
                    "{profile_json} {rows} rows, seed {seed}"
                );
                if !expects_draw || matches_pass {
                    let pass = whole_pass(&engine, &facts, &pool);
                    assert_eq!(
                        positions(&got),
                        positions(&pass),
                        "{profile_json} {rows} rows, seed {seed}: matches whole pass"
                    );
                }
                if !expects_draw {
                    #[cfg(feature = "in-process")]
                    assert!(
                        engine
                            .drawn_for(&facts, &PoolFacts::default(), pool.len())
                            .is_none(),
                        "{profile_json} {rows} rows, seed {seed}: drawn_for must be None at or under 2*sample"
                    );
                    continue;
                }
                if !matches_pass {
                    let empty_named = RequestFacts {
                        named: Some(AffinityRows::default()),
                        ..facts
                    };
                    let with_named = drawn(&engine, &empty_named, &pool);
                    assert_eq!(
                        positions(&got),
                        positions(&with_named),
                        "{profile_json} {rows} rows, seed {seed}: matches empty named draw"
                    );
                }
                #[cfg(feature = "in-process")]
                {
                    let expected_writes = if matches_pass { MAX_TARGETS } else { sample };
                    let d = engine
                        .drawn_for(&facts, &PoolFacts::default(), pool.len())
                        .expect("non-affinity sampled best draws over unwritten rows");
                    let mut buf = vec![Candidate::default(); pool.len()];
                    let mut writes = 0usize;
                    let decided = engine.decide_drawn::<false>(
                        d,
                        &facts,
                        &PoolFacts::default(),
                        &pool,
                        &mut buf,
                        &mut |fixed, dst| {
                            writes += 1;
                            *dst = *fixed;
                        },
                        &Constraints::default(),
                        &mut Scratch::new(),
                    );
                    assert_eq!(
                        writes, expected_writes,
                        "{profile_json} {rows} rows, seed {seed}: writes stay flat"
                    );
                    assert_eq!(
                        positions(&decided),
                        positions(&got),
                        "{profile_json} {rows} rows, seed {seed}: decide_drawn matches decide"
                    );
                }
            }
        }
    }
}

/// Every non-affinity sampled pick is a row the whole pass keeps, an empty draw widens to the
/// whole pass, and a scorerless sample stays uniform over open rows.
#[test]
fn non_affinity_sampled_best_keeps_whole_pass_rows_and_falls_back_when_empty() {
    let scored = sampled_doc(
        r#"{"filter":["healthy","not-overloaded"],"score":["least-load"],"pick":{"best":{"sample":16}}}"#,
    );
    let mixed: Vec<Candidate> = (0..64u32)
        .map(|i| Candidate {
            health: Health {
                healthy: i % 5 != 0,
                overloaded: i % 7 == 1,
                ..Health::default()
            },
            in_flight: (64 - i) % 13,
            ..candidate(i, 0)
        })
        .collect();
    let kept: Vec<u32> = mixed
        .iter()
        .filter(|c| c.health.healthy && !c.health.overloaded)
        .map(|c| c.position)
        .collect();
    for seed in 0..64u64 {
        let facts = request(seed);
        let got = drawn(&scored, &facts, &mixed);
        let rows = positions(&got);
        assert!(
            !rows.is_empty() && rows.iter().all(|r| kept.contains(r)),
            "seed {seed}: {rows:?} outside {kept:?}"
        );
        let mut once = rows.clone();
        once.sort_unstable();
        once.dedup();
        assert_eq!(once.len(), rows.len(), "seed {seed}: duplicate target");
        #[cfg(feature = "in-process")]
        {
            let d = scored
                .drawn_for(&facts, &PoolFacts::default(), mixed.len())
                .expect("draws over mixed pool");
            let mut buf = vec![Candidate::default(); mixed.len()];
            let mut writes = 0usize;
            let decided = scored.decide_drawn::<false>(
                d,
                &facts,
                &PoolFacts::default(),
                &mixed,
                &mut buf,
                &mut |fixed, dst| {
                    writes += 1;
                    *dst = *fixed;
                },
                &Constraints::default(),
                &mut Scratch::new(),
            );
            assert!(writes <= 32, "seed {seed}: drew {writes} rows (> 2*sample)");
            assert_eq!(positions(&decided), rows, "seed {seed}");
        }
    }

    // One ready worker in 64: many draws keep nobody and widen to the whole pass.
    let sparse = pool_of(64, |i| i != 29);
    let mut widened = 0u32;
    for seed in 0..64u64 {
        let facts = request(seed);
        let got = drawn(&scored, &facts, &sparse);
        assert_eq!(positions(&got), [29], "seed {seed}");
        assert_eq!(got.trace().seed, facts.seed, "seed {seed}");
        widened += u32::from(!got.trace().drew_first());
    }
    assert!(widened > 0, "at least one empty draw must widen");

    // All overloaded or all unhealthy widen to the whole pass (lift overload or shed).
    let overloaded: Vec<Candidate> = (0..64u32)
        .map(|i| Candidate {
            health: Health {
                healthy: true,
                overloaded: true,
                ..Health::default()
            },
            ..candidate(i, i % 7)
        })
        .collect();
    let got_ov = drawn(&scored, &request(3), &overloaded);
    assert!(!got_ov.trace().drew_first());
    assert_eq!(got_ov.trace().lifted, LiftedVeto::Overload);

    let down = pool_of(64, |_| true);
    let got_down = drawn(&scored, &request(3), &down);
    assert!(matches!(got_down, Decision::Shed(_)));

    // Scorerless sampled best over 64 rows with 16 refused (48 open): uniform over open rows.
    let plain = sampled_doc(r#"{"filter":["healthy"],"pick":{"best":{"sample":16}}}"#);
    let open_pool = pool_of(64, |i| i % 4 == 0);
    const TRIALS: u32 = 19_200;
    let mut leads = [0u32; 64];
    for seed in 0..u64::from(TRIALS) {
        let got = drawn(&plain, &request(seed), &open_pool);
        leads[positions(&got)[0] as usize] += 1;
    }
    let mean = f64::from(TRIALS) / 48.0;
    let band = 6.0 * mean.sqrt();
    for (row, &count) in leads.iter().enumerate() {
        if row % 4 == 0 {
            assert_eq!(count, 0, "refused row {row} was picked");
        } else {
            assert!(
                (f64::from(count) - mean).abs() < band,
                "row {row}: {count} outside {mean:.0} +/- {band:.0}"
            );
        }
    }
}

/// A profile with an affinity stage keeps its whole-pass fallback when the host names no rows.
#[test]
fn affinity_sampled_best_keeps_whole_pass_when_host_names_no_rows() {
    let engines = [
        preset("cache_aware"),
        sampled_doc(
            r#"{"filter":["healthy","not-overloaded"],"score":[{"prefix-affinity":{"weight":4}},"least-load"],"pick":{"best":{"sample":16}}}"#,
        ),
    ];
    let holders = [holding(20, 8), holding(40, 12)];
    for engine in &engines {
        for rows in [64u32, 512] {
            let pool = pool_of(rows, |_| false);
            for seed in 0..8u64 {
                let unnamed = request(seed);
                let got = drawn(engine, &unnamed, &pool);
                let pass = whole_pass(engine, &unnamed, &pool);
                assert!(!got.trace().drew_first(), "{rows} rows, seed {seed}");
                assert_eq!(got, pass, "{rows} rows, seed {seed}: unnamed parity");
                #[cfg(feature = "in-process")]
                assert!(
                    engine
                        .drawn_for(&unnamed, &PoolFacts::default(), pool.len())
                        .is_none(),
                    "{rows} rows, seed {seed}: unnamed must not draw"
                );

                let named = naming(seed, &holders);
                let got_named = drawn(engine, &named, &pool);
                assert!(got_named.trace().drew_first(), "{rows} rows, seed {seed}");
                assert_eq!(positions(&got_named).first(), Some(&40));
                #[cfg(feature = "in-process")]
                {
                    let d = engine
                        .drawn_for(&named, &PoolFacts::default(), pool.len())
                        .expect("named affinity profile draws");
                    let mut buf = vec![Candidate::default(); pool.len()];
                    let decided = engine.decide_drawn::<false>(
                        d,
                        &named,
                        &PoolFacts::default(),
                        &pool,
                        &mut buf,
                        &mut |fixed, dst| *dst = *fixed,
                        &Constraints::default(),
                        &mut Scratch::new(),
                    );
                    assert_eq!(
                        positions(&decided),
                        positions(&got_named),
                        "{rows} rows, seed {seed}: named decide_drawn parity"
                    );
                }
            }
        }
    }
}

/// Samples under `MAX_TARGETS` stay on the bounded sampler on both decision paths.
#[test]
fn non_affinity_sampled_best_under_max_targets_bounds_targets_and_writes() {
    for sample in [1usize, 2, 3] {
        let profile = format!(r#"{{"pick":{{"best":{{"sample":{sample}}}}}}}"#);
        let engine = sampled_doc(&profile);
        for rows in [16u32, 64] {
            let pool = pool_of(rows, |_| false);
            for seed in 0..32u64 {
                let facts = request(seed ^ u64::from(rows) << 32);
                let got = drawn(&engine, &facts, &pool);
                assert!(got.trace().drew_first(), "sample {sample}, {rows} rows");
                let targets = positions(&got);
                assert!(
                    !targets.is_empty() && targets.len() <= sample,
                    "sample {sample}, {rows} rows, seed {seed}: got {} targets ({targets:?})",
                    targets.len()
                );
                #[cfg(feature = "in-process")]
                {
                    let d = engine
                        .drawn_for(&facts, &PoolFacts::default(), pool.len())
                        .expect("small sample draws over unwritten rows");
                    let mut buf = vec![Candidate::default(); pool.len()];
                    let mut writes = 0usize;
                    let decided = engine.decide_drawn::<false>(
                        d,
                        &facts,
                        &PoolFacts::default(),
                        &pool,
                        &mut buf,
                        &mut |fixed, dst| {
                            writes += 1;
                            *dst = *fixed;
                        },
                        &Constraints::default(),
                        &mut Scratch::new(),
                    );
                    assert!(
                        writes <= sample,
                        "sample {sample}, {rows} rows, seed {seed}: wrote {writes} rows"
                    );
                    assert_eq!(
                        positions(&decided),
                        targets,
                        "sample {sample}, {rows} rows, seed {seed}: decide_drawn matches decide"
                    );
                }
            }
        }
    }
}

/// A custom `joined_by_named` picker with default `Needs` draws only when the request names rows.
#[test]
fn a_custom_joined_picker_without_affinity_draws_only_for_named_rows() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Debug)]
    struct CustomJoined(Arc<AtomicUsize>);

    impl Lifecycle for CustomJoined {}

    impl Picker for CustomJoined {
        fn name(&self) -> &'static str {
            "custom-joined"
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

        fn draw_first(
            &self,
            facts: &RequestFacts<'_>,
            _: &PoolFacts<'_>,
            candidates: &[Candidate],
            keep: &mut dyn FnMut(&Candidate) -> bool,
            kept: &mut Vec<u32>,
            _: &mut Draw,
        ) -> bool {
            assert!(
                facts.named.is_some(),
                "custom joined picker asked to draw with facts.named == None"
            );
            self.0.fetch_add(1, Ordering::Relaxed);
            if let Some(first) = candidates.first().filter(|c| keep(c)) {
                kept.push(first.position);
                true
            } else {
                false
            }
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let engine = Engine::new(
        vec![Profile {
            name: "custom".into(),
            filters: vec![Box::new(Healthy)],
            scorers: Vec::new(),
            picker: Box::new(CustomJoined(Arc::clone(&calls))),
        }],
        vec![Binding::of("*".into(), 0)],
        1,
        Needs::default(),
    );
    let pool = pool_of(32, |_| false);
    let unnamed = drawn(&engine, &request(7), &pool);
    assert!(!unnamed.trace().drew_first(), "unnamed must take full pass");
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    let holders = [holding(5, 4)];
    let named = drawn(&engine, &naming(7, &holders), &pool);
    assert!(named.trace().drew_first(), "named request must draw");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}
