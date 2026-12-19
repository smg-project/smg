use super::*;

#[derive(Debug)]
struct CountingFilter {
    name: &'static str,
    soft: bool,
    keep_mod: u32,
    drop_all: bool,
}

impl CountingFilter {
    fn new(name: &'static str, soft: bool) -> Self {
        Self {
            name,
            soft,
            keep_mod: 0,
            drop_all: false,
        }
    }
}

impl Filter for CountingFilter {
    fn name(&self) -> &'static str {
        self.name
    }

    fn soft(&self) -> bool {
        self.soft
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        if self.drop_all {
            return false;
        }
        self.keep_mod == 0 || !c.position.is_multiple_of(self.keep_mod)
    }
}

#[derive(Debug)]
struct PatternScorer {
    name: &'static str,
    band: f32,
    values: Vec<Option<f32>>,
}

impl Lifecycle for PatternScorer {}

impl Scorer for PatternScorer {
    fn name(&self) -> &'static str {
        self.name
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (slot, &row) in out.iter_mut().zip(kept) {
            let pos = candidates[row as usize].position as usize;
            if let Some(value) = self.values[pos % self.values.len()] {
                *slot = value;
            }
        }
        TieBand(self.band)
    }
}

fn pool_of(n: usize) -> Vec<Candidate> {
    (0..n as u32).map(|i| candidate(i, i % 7)).collect()
}

fn single_engine(profile: Profile) -> Engine {
    Engine::new(
        vec![profile],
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
    )
}

/// Reference implementation of main's exact filter/combine/pick/trace arithmetic.
fn reference_decide(
    profile: &Profile,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
) -> Decision {
    let mut kept: Vec<u32> = (0..candidates.len() as u32).collect();
    if kept.is_empty() {
        return shed(
            reason_of(NO_STAGE),
            NO_STAGE,
            trace_of(0, facts, pool, candidates, &[], &[]),
        );
    }
    for hard in profile.filters.iter().filter(|f| !f.soft()) {
        kept.retain(|&i| hard.keep(facts, &candidates[i as usize], cx));
        if kept.is_empty() {
            let stage = hard.name();
            return shed(
                reason_of(stage),
                stage,
                trace_of(0, facts, pool, candidates, &[], &[]),
            );
        }
    }
    for soft in profile.filters.iter().filter(|f| f.soft()) {
        let backup = kept.clone();
        kept.retain(|&i| soft.keep(facts, &candidates[i as usize], cx));
        if kept.is_empty() {
            kept = backup;
        }
    }
    let mut scores = vec![0.0f32; kept.len()];
    let band = if profile.scorers.is_empty() {
        TieBand::NORMALIZED
    } else if let [w] = profile.scorers.as_slice() {
        if w.weight > 0.0 && w.weight * (1.0 / w.weight) == 1.0 {
            let stage_band = w.scorer.score(facts, candidates, &kept, &mut scores);
            for sum in &mut scores {
                *sum = 0.0 + sum.clamp(0.0, 1.0);
            }
            TieBand(0.0 + stage_band.0.clamp(0.0, 1.0))
        } else {
            reference_combine_multi(profile, facts, candidates, &kept, &mut scores)
        }
    } else {
        reference_combine_multi(profile, facts, candidates, &kept, &mut scores)
    };
    let mut targets = Targets::new();
    profile
        .picker
        .pick(facts, candidates, &kept, &scores, band, &mut targets);
    let trace = trace_of(0, facts, pool, candidates, &kept, &scores);
    if targets.is_empty() {
        return shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
    }
    Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    })
}

fn reference_combine_multi(
    profile: &Profile,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &mut [f32],
) -> TieBand {
    let total: f32 = profile.scorers.iter().map(|w| w.weight).sum();
    let norm = if total > 0.0 { 1.0 / total } else { 1.0 };
    let mut band = 0.0f32;
    let mut stage = vec![0.0f32; kept.len()];
    for weighted in &profile.scorers {
        stage.fill(0.0);
        let stage_band = weighted.scorer.score(facts, candidates, kept, &mut stage);
        let share = weighted.weight * norm;
        band += share * stage_band.0.clamp(0.0, 1.0);
        for (sum, s) in scores.iter_mut().zip(stage.iter()) {
            *sum += share * s.clamp(0.0, 1.0);
        }
    }
    TieBand(band)
}

fn assert_decisions_bit_identical(actual: &Decision, expected: &Decision, label: &str) {
    match (actual, expected) {
        (Decision::Pick(a), Decision::Pick(e)) => {
            assert_eq!(a.targets, e.targets, "{label}: targets differ");
            assert_eq!(
                a.trace.survivors, e.trace.survivors,
                "{label}: survivors differ"
            );
            assert_eq!(a.trace.seed, e.trace.seed, "{label}: seed differs");
            assert_eq!(a.trace.top_len, e.trace.top_len, "{label}: top_len differs");
            for slot in 0..usize::from(a.trace.top_len) {
                assert_eq!(
                    a.trace.top[slot].0, e.trace.top[slot].0,
                    "{label}: top[{slot}] worker differs"
                );
                assert_eq!(
                    a.trace.top[slot].1.to_bits(),
                    e.trace.top[slot].1.to_bits(),
                    "{label}: top[{slot}] score bits differ ({} vs {})",
                    a.trace.top[slot].1,
                    e.trace.top[slot].1,
                );
            }
        }
        (Decision::Shed(a), Decision::Shed(e)) => {
            assert_eq!(a.reason, e.reason, "{label}: shed reason differs");
            assert_eq!(
                a.emptied_by, e.emptied_by,
                "{label}: shed emptied_by differs"
            );
            assert_eq!(
                a.trace.survivors, e.trace.survivors,
                "{label}: shed survivors differ"
            );
        }
        _ => panic!("{label}: decision kinds differ ({actual:?} vs {expected:?})"),
    }
}

/// Soft filters over an intact pool copy no rows, and a non-unit lone scorer leaves `stage` empty.
#[test]
fn soft_filter_over_intact_pool_copies_no_rows_as_pool_grows() {
    let mut filters: Vec<Box<dyn Filter>> = Vec::new();
    for (name, soft) in [
        ("h1", false),
        ("s1", true),
        ("h2", false),
        ("s2", true),
        ("h3", false),
        ("s3", true),
    ] {
        filters.push(Box::new(CountingFilter::new(name, soft)));
    }
    let profile = Profile {
        name: "mixed".into(),
        filters,
        scorers: vec![WeightedScorer {
            scorer: Box::new(PatternScorer {
                name: "non-unit-sole",
                band: 1e-6,
                values: vec![Some(0.75), None, Some(-0.0)],
            }),
            // 41.0 * (1.0 / 41.0) rounds to 0.99999994 in f32, so the one-scorer path scales.
            weight: 41.0,
        }],
        picker: Box::new(Best),
    };
    assert_ne!(
        profile.scorers[0].sole_share(),
        1.0,
        "fixture must exercise non-unit lone-scorer scaling"
    );
    let engine = single_engine(profile);

    let facts = RequestFacts {
        model: "m",
        seed: 42,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();

    let mut copied_rows = Vec::new();
    let mut stage_rows = Vec::new();
    for size in [8usize, 64, 512] {
        let candidates = pool_of(size);
        let pool = PoolFacts {
            pool_size: size as u32,
            generation: 1,
            ..PoolFacts::default()
        };
        let mut scratch = Scratch::new();
        let decision = engine.decide(&facts, &pool, &candidates, &cx, &mut scratch);
        assert!(decision.pick().is_some(), "size {size} picks");
        copied_rows.push(scratch.single.before_soft.len());
        stage_rows.push(scratch.single.stage.len());
    }
    assert_eq!(
        copied_rows,
        vec![0, 0, 0],
        "soft filters over an intact pool must not copy rows as the pool grows"
    );
    assert_eq!(
        stage_rows,
        vec![0, 0, 0],
        "a lone scorer must write directly into scores without filling stage"
    );
}

/// Corpus parity: mixed weights, soft/hard filters, sparse scorers, edge floats and ties.
#[test]
fn profile_corpus_matches_reference_decisions_traces_sheds_and_draws() {
    let make_scorer =
        |name: &'static str, band: f32, values: Vec<Option<f32>>, weight: f32| WeightedScorer {
            scorer: Box::new(PatternScorer { name, band, values }),
            weight,
        };
    let filter_of = |name: &'static str, soft: bool, keep_mod: u32, drop_all: bool| {
        Box::new(CountingFilter {
            name,
            soft,
            keep_mod,
            drop_all,
        }) as Box<dyn Filter>
    };

    let cases: Vec<(&str, Profile)> = vec![
        (
            "sole-unit-edge-floats",
            Profile {
                name: "p".into(),
                filters: vec![filter_of("h1", false, 0, false)],
                scorers: vec![make_scorer(
                    "s1",
                    1e-6,
                    vec![
                        Some(-0.0),
                        Some(-2.5),
                        Some(0.5),
                        Some(1.5),
                        None,
                        Some(0.5 + 5e-7),
                    ],
                    1.0,
                )],
                picker: Box::new(Best),
            },
        ),
        (
            "sole-non-unit-weight",
            Profile {
                name: "p".into(),
                filters: vec![],
                scorers: vec![make_scorer(
                    "s1",
                    2e-6,
                    vec![Some(-0.0), Some(0.25), Some(1.2), None, Some(0.25 + 1e-6)],
                    41.0,
                )],
                picker: Box::new(Best),
            },
        ),
        (
            "zero-weight-mix",
            Profile {
                name: "p".into(),
                filters: vec![filter_of("s1", true, 0, false)],
                scorers: vec![
                    make_scorer("z1", 1e-6, vec![Some(0.9), Some(0.1)], 0.0),
                    make_scorer("z2", 1e-6, vec![None, Some(0.4), Some(0.4)], 0.0),
                ],
                picker: Box::new(Best),
            },
        ),
        (
            "two-scorers-sparse-and-soft-fallback",
            Profile {
                name: "p".into(),
                filters: vec![
                    filter_of("soft-empties", true, 0, true),
                    filter_of("hard-all", false, 0, false),
                    filter_of("soft-mod3", true, 3, false),
                ],
                scorers: vec![
                    make_scorer(
                        "a",
                        1e-5,
                        vec![Some(0.8), None, Some(0.8 - 1e-6), None],
                        4.0,
                    ),
                    make_scorer("b", 1e-6, vec![None, Some(0.3), Some(0.7), Some(-0.0)], 1.0),
                ],
                picker: Box::new(Best),
            },
        ),
        (
            "five-scorers-batched-mixed-weights",
            Profile {
                name: "p".into(),
                filters: vec![
                    filter_of("s1", true, 5, false),
                    filter_of("h1", false, 7, false),
                    filter_of("s2", true, 0, true),
                    filter_of("h2", false, 0, false),
                ],
                scorers: vec![
                    make_scorer(
                        "w0",
                        1e-6,
                        vec![Some(0.3), None, Some(0.9), Some(-0.1)],
                        0.7,
                    ),
                    make_scorer("w1", 2e-6, vec![None, Some(0.6), Some(0.2), Some(1.4)], 1.3),
                    make_scorer(
                        "w2",
                        1e-6,
                        vec![Some(0.5), Some(0.5), None, Some(-0.0)],
                        2.9,
                    ),
                    make_scorer("w3", 0.0, vec![Some(0.1), Some(0.9), Some(0.4)], 0.0),
                    make_scorer("w4", 3e-6, vec![Some(0.8), None, Some(0.8 + 1e-7)], 5.1),
                ],
                picker: Box::new(Best),
            },
        ),
        (
            "seven-scorers-batch-plus-two",
            Profile {
                name: "p".into(),
                filters: vec![filter_of("h1", false, 0, false)],
                scorers: (0..7)
                    .map(|k| {
                        make_scorer(
                            "s",
                            1e-6,
                            vec![
                                Some((k as f32 + 1.0) / 11.0),
                                None,
                                Some(1.0 - (k as f32) / 9.0),
                                Some(-0.0),
                            ],
                            (k as f32) * 0.37 + 0.13,
                        )
                    })
                    .collect(),
                picker: Box::new(Best),
            },
        ),
        (
            "sixteen-scorers-and-filters-with-ties",
            Profile {
                name: "p".into(),
                filters: (0..16)
                    .map(|k| filter_of("f", k % 4 == 0, 0, false))
                    .collect(),
                scorers: (0..16)
                    .map(|k| {
                        make_scorer(
                            "s",
                            1e-6,
                            vec![
                                Some(((k * 7) % 13) as f32 / 12.0),
                                None,
                                Some(((k * 3) % 11) as f32 / 10.0),
                                Some(0.5),
                                Some(0.5),
                            ],
                            (k as f32) * 0.19 + 0.25,
                        )
                    })
                    .collect(),
                picker: Box::new(Best),
            },
        ),
        (
            "nan-and-inf-edge-floats-batched",
            Profile {
                name: "p".into(),
                filters: vec![filter_of("h1", false, 0, false)],
                scorers: vec![
                    make_scorer(
                        "s0",
                        1e-6,
                        vec![
                            Some(f32::NEG_INFINITY),
                            Some(f32::INFINITY),
                            Some(-0.0),
                            None,
                        ],
                        1.0,
                    ),
                    make_scorer(
                        "s1",
                        1e-6,
                        vec![Some(0.25), Some(f32::NAN), Some(0.5), Some(2.0)],
                        2.0,
                    ),
                    make_scorer("s2", 1e-6, vec![Some(0.5), None, Some(-1.0)], 3.0),
                    make_scorer("s3", 1e-6, vec![None, Some(0.75), Some(0.25)], 4.0),
                    make_scorer("s4", 1e-6, vec![Some(1.0), Some(0.0), Some(0.5)], 5.0),
                ],
                picker: Box::new(Best),
            },
        ),
        (
            "hard-filter-shed-order-preserved",
            Profile {
                name: "p".into(),
                filters: vec![
                    filter_of("soft-first", true, 0, true),
                    filter_of("hard-keep", false, 0, false),
                    filter_of("hard-empties-first", false, 0, true),
                    filter_of("hard-empties-second", false, 0, true),
                ],
                scorers: vec![make_scorer("s", 1e-6, vec![Some(1.0)], 1.0)],
                picker: Box::new(Best),
            },
        ),
    ];

    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    for (label, profile) in cases {
        let engine = single_engine(profile);
        let built = &engine.profiles()[0];
        if label == "sole-non-unit-weight" {
            assert_ne!(
                built.scorers[0].sole_share(),
                1.0,
                "{label} must exercise non-unit lone-scorer scaling"
            );
        }
        for size in [1usize, 5, 8, 17, 64] {
            let candidates = pool_of(size);
            let pool = PoolFacts {
                pool_size: size as u32,
                generation: 1,
                ..PoolFacts::default()
            };
            for seed in [1u64, 7, 99, 12_345] {
                let facts = RequestFacts {
                    model: "m",
                    seed,
                    ..RequestFacts::default()
                };
                let expected = reference_decide(built, &facts, &pool, &candidates, &cx);
                let actual = engine.decide(&facts, &pool, &candidates, &cx, &mut scratch);
                assert_decisions_bit_identical(
                    &actual,
                    &expected,
                    &format!("{label}/size={size}/seed={seed}"),
                );
            }
        }
    }
}

/// Default `Filter::retain` matches `keep` for iota, subset, reordered, duplicate and empty lists.
#[test]
fn default_filter_retain_matches_keep_across_kept_shapes() {
    let candidates = pool_of(32);
    let facts = RequestFacts::default();
    let cx = Constraints::default();
    let keep_all = CountingFilter::new("all", false);
    let drop_evens = CountingFilter {
        name: "odds",
        soft: false,
        keep_mod: 2,
        drop_all: false,
    };
    let drop_all = CountingFilter {
        name: "none",
        soft: false,
        keep_mod: 0,
        drop_all: true,
    };

    let shapes: Vec<Vec<u32>> = vec![
        vec![],
        (0..32).collect(),
        vec![0, 2, 4, 6, 8],
        vec![1, 3, 5, 7, 9],
        (0..32).rev().collect(),
        vec![5, 5, 4, 4, 1, 1],
    ];
    for filter in [&keep_all, &drop_evens, &drop_all] {
        for shape in &shapes {
            let mut got = shape.clone();
            filter.retain(&facts, &candidates, &cx, &mut got);
            let mut want = shape.clone();
            want.retain(|&i| filter.keep(&facts, &candidates[i as usize], &cx));
            assert_eq!(got, want, "filter {} on shape {shape:?}", filter.name());
        }
    }
}

/// Out-of-bounds indices in `kept` still panic in default `Filter::retain`.
#[test]
#[should_panic(expected = "index out of bounds")]
fn default_filter_retain_panics_on_out_of_bounds_kept_index() {
    let candidates = pool_of(4);
    let filter = CountingFilter::new("all", false);
    let mut kept = vec![0, 1, 9, 3];
    filter.retain(
        &RequestFacts::default(),
        &candidates,
        &Constraints::default(),
        &mut kept,
    );
}

/// Pools crossing chunked-zeroing and batching thresholds match reference bitwise with reused nonzero scratch.
#[test]
fn large_pool_above_batch_ceiling_matches_reference() {
    let profile = Profile {
        name: "large".into(),
        filters: vec![Box::new(CountingFilter::new("h1", false))],
        scorers: (0..6)
            .map(|k| {
                // Rotate the skipped slot so every position is written by other scorers and skipped by one.
                let values = (0..6)
                    .map(|slot| {
                        if slot == k {
                            None
                        } else if (slot + 1) % 6 == k {
                            Some(-0.0)
                        } else if (slot + 2) % 6 == k {
                            Some(1.2)
                        } else {
                            Some(((k + slot) as f32 + 1.0) / 11.0)
                        }
                    })
                    .collect();
                WeightedScorer {
                    scorer: Box::new(PatternScorer {
                        name: "s",
                        band: (k as f32 + 1.0) * 1e-6,
                        values,
                    }),
                    weight: (k as f32) * 0.3 + 0.5,
                }
            })
            .collect(),
        picker: Box::new(Best),
    };
    let engine = single_engine(profile);
    let built = &engine.profiles()[0];
    let cx = Constraints::default();

    // Exercise both batched (> ZERO_CHUNK, <= STAGE_BATCH_MAX_ROWS) and one-column (> STAGE_BATCH_MAX_ROWS).
    for size in [529usize, STAGE_BATCH_MAX_ROWS + 7] {
        let candidates = pool_of(size);
        let kept: Vec<u32> = (0..size as u32).collect();
        let pool = PoolFacts {
            pool_size: size as u32,
            generation: 1,
            ..PoolFacts::default()
        };
        let facts = RequestFacts {
            model: "m",
            seed: 77,
            ..RequestFacts::default()
        };

        let mut expected_scores = vec![0.0f32; size];
        let expected_band =
            reference_combine_multi(built, &facts, &candidates, &kept, &mut expected_scores);
        let mut scores = vec![0.875f32; size];
        let stage_len = size.max(size.min(STAGE_BATCH_MAX_ROWS) * STAGE_BATCH);
        let mut stage = vec![0.625f32; stage_len];
        let got_band = combine(
            engine.planned_at(0),
            &facts,
            &candidates,
            &kept,
            &mut scores,
            &mut stage,
        );
        assert_eq!(
            got_band.0.to_bits(),
            expected_band.0.to_bits(),
            "size={size}: tie band bits differ ({} vs {})",
            got_band.0,
            expected_band.0,
        );
        assert_eq!(
            scores.len(),
            expected_scores.len(),
            "size={size}: score len differs"
        );
        for (idx, (&got, &want)) in scores.iter().zip(&expected_scores).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "size={size}: score[{idx}] bits differ ({got} vs {want})",
            );
        }

        let mut scratch = Scratch::new();
        scratch.single.scores = vec![0.875f32; size];
        scratch.single.stage = vec![0.625f32; stage_len];
        for seed in [77u64, 78] {
            let run_facts = RequestFacts { seed, ..facts };
            let expected = reference_decide(built, &run_facts, &pool, &candidates, &cx);
            let actual = engine.decide(&run_facts, &pool, &candidates, &cx, &mut scratch);
            assert_decisions_bit_identical(
                &actual,
                &expected,
                &format!("large/{size}/seed={seed}"),
            );
            assert_eq!(
                scratch.single.scores.len(),
                expected_scores.len(),
                "size={size}/seed={seed}: scratch score len differs",
            );
            for (idx, (&got, &want)) in scratch
                .single
                .scores
                .iter()
                .zip(&expected_scores)
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "size={size}/seed={seed}: scratch score[{idx}] bits differ ({got} vs {want})",
                );
            }
        }
    }
}
