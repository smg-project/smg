//! Build-time stage plans: zero `Filter::soft()` calls on decisions, stable hard/soft
//! partitioning across every decision path, and bit-identical scorer weight shares.

use std::sync::{
    atomic::{AtomicUsize, Ordering::Relaxed},
    Arc, Mutex,
};

use super::*;
use crate::{
    engine::{
        framework::{
            EncodeItems, EncodePlaced, EncodePool, EncoderFacts, FirstPartners, PairTable,
        },
        view::MediaCounts,
    },
    stages::HasCapacity,
    store::EncodeHandoff,
};

/// Wraps a filter and counts every call to [`Filter::soft`] plus optional invocation log.
#[derive(Debug)]
struct CountedFilter {
    inner: Box<dyn Filter>,
    soft_calls: Arc<AtomicUsize>,
    seen: Option<Arc<Mutex<Vec<&'static str>>>>,
}

impl CountedFilter {
    fn wrap(inner: Box<dyn Filter>, soft_calls: Arc<AtomicUsize>) -> Box<dyn Filter> {
        Box::new(Self {
            inner,
            soft_calls,
            seen: None,
        })
    }

    fn logged(
        inner: Box<dyn Filter>,
        soft_calls: Arc<AtomicUsize>,
        seen: Arc<Mutex<Vec<&'static str>>>,
    ) -> Box<dyn Filter> {
        Box::new(Self {
            inner,
            soft_calls,
            seen: Some(seen),
        })
    }
}

impl Filter for CountedFilter {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn soft(&self) -> bool {
        self.soft_calls.fetch_add(1, Relaxed);
        self.inner.soft()
    }

    fn row_wise(&self) -> bool {
        self.inner.row_wise()
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        if let Some(seen) = &self.seen {
            seen.lock().expect("log").push(self.inner.name());
        }
        self.inner.keep(facts, c, cx)
    }
}

/// Custom row-wise filter with explicit name, softness and position predicate.
#[derive(Debug)]
struct CustomFilter {
    name: &'static str,
    soft: bool,
    drop_even: bool,
    drop_all: bool,
}

impl Filter for CustomFilter {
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
        !(self.drop_even && c.position.is_multiple_of(2))
    }
}

fn interleaved_filters(soft_calls: &Arc<AtomicUsize>) -> Vec<Box<dyn Filter>> {
    vec![
        CountedFilter::wrap(Box::new(NotTried), Arc::clone(soft_calls)),
        CountedFilter::wrap(Box::new(Healthy), Arc::clone(soft_calls)),
        CountedFilter::wrap(
            Box::new(CustomFilter {
                name: "soft-even",
                soft: true,
                drop_even: true,
                drop_all: false,
            }),
            Arc::clone(soft_calls),
        ),
        CountedFilter::wrap(Box::new(NotOverloaded), Arc::clone(soft_calls)),
        CountedFilter::wrap(
            Box::new(CustomFilter {
                name: "soft-all",
                soft: true,
                drop_even: false,
                drop_all: true,
            }),
            Arc::clone(soft_calls),
        ),
    ]
}

/// Once `Engine::new` completes, no decision path may call `Filter::soft()`:
/// single filter/veto, pair open-decode & default & shadow, decode-again, EPD encode
/// & saturation, and `RowTest::keeps_hard`.
#[test]
fn decisions_call_filter_soft_zero_times_after_build() {
    let soft_calls = Arc::new(AtomicUsize::new(0));
    let single_profile = Profile {
        name: "single".into(),
        filters: interleaved_filters(&soft_calls),
        scorers: vec![WeightedScorer::of(Box::new(LeastRequests), 1.0)],
        picker: Box::new(Best),
    };
    let pair_prefill = Profile {
        name: "prefill".into(),
        filters: vec![
            CountedFilter::wrap(Box::new(NotTried), Arc::clone(&soft_calls)),
            CountedFilter::wrap(Box::new(Healthy), Arc::clone(&soft_calls)),
            CountedFilter::wrap(Box::new(NotOverloaded), Arc::clone(&soft_calls)),
            CountedFilter::wrap(Box::new(HasCapacity), Arc::clone(&soft_calls)),
        ],
        scorers: vec![],
        picker: Box::new(Best),
    };
    let pair_prefill_drop = Profile {
        name: "prefill-drop".into(),
        filters: vec![
            CountedFilter::wrap(Box::new(NotTried), Arc::clone(&soft_calls)),
            CountedFilter::wrap(Box::new(Healthy), Arc::clone(&soft_calls)),
            CountedFilter::wrap(Box::new(NotOverloaded), Arc::clone(&soft_calls)),
            CountedFilter::wrap(Box::new(HasCapacity), Arc::clone(&soft_calls)),
            CountedFilter::wrap(
                Box::new(CustomFilter {
                    name: "prefill-drop",
                    soft: false,
                    drop_even: false,
                    drop_all: true,
                }),
                Arc::clone(&soft_calls),
            ),
        ],
        scorers: vec![],
        picker: Box::new(Best),
    };
    let pair_decode = Profile {
        name: "decode".into(),
        filters: interleaved_filters(&soft_calls),
        scorers: vec![],
        picker: Box::new(Best),
    };
    let shadow_prefill = Profile {
        name: "shadow-p".into(),
        filters: interleaved_filters(&soft_calls),
        scorers: vec![],
        picker: Box::new(Best),
    };
    let shadow_decode = Profile {
        name: "shadow-d".into(),
        filters: interleaved_filters(&soft_calls),
        scorers: vec![],
        picker: Box::new(Best),
    };
    let encode_profile = Profile {
        name: "encode".into(),
        filters: interleaved_filters(&soft_calls),
        scorers: vec![],
        picker: Box::new(Best),
    };

    let mut engine = Engine::new(
        vec![
            single_profile,
            pair_prefill,
            pair_decode,
            shadow_prefill,
            shadow_decode,
            encode_profile,
            pair_prefill_drop,
        ],
        vec![
            Binding {
                model: "s".into(),
                plan: Plan::Single,
                profile: 0,
                decode_profile: None,
                shadow: None,
                decode_shadow: None,
                sessions: None,
            },
            Binding {
                model: "p".into(),
                plan: Plan::PdPair,
                profile: 1,
                decode_profile: Some(2),
                shadow: Some(3),
                decode_shadow: Some(4),
                sessions: None,
            },
            Binding {
                model: "e".into(),
                plan: Plan::Epd { encode: 5 },
                profile: 1,
                decode_profile: Some(2),
                shadow: None,
                decode_shadow: None,
                sessions: None,
            },
            Binding {
                model: "p-drop".into(),
                plan: Plan::PdPair,
                profile: 6,
                decode_profile: Some(2),
                shadow: None,
                decode_shadow: None,
                sessions: None,
            },
        ],
        1,
        Needs::default(),
    );
    // Reset counter after build: every decision below must incur 0 `soft()` calls.
    soft_calls.store(0, Relaxed);

    let mut scratch = Scratch::new();
    let pool_facts = PoolFacts::default();
    let cx = Constraints::default();

    // 1. Single plan: normal pick, soft fallback, all-vetoed steer, all-vetoed shed.
    let single_facts = RequestFacts {
        model: "s",
        ..RequestFacts::default()
    };
    let normal_pool = [candidate(0, 1), candidate(1, 2)];
    let single_pick = engine.decide(&single_facts, &pool_facts, &normal_pool, &cx, &mut scratch);
    assert_eq!(lead(&single_pick), Some(1));

    let mut over_pool = [candidate(0, 1), candidate(1, 2)];
    for row in &mut over_pool {
        row.health.overloaded = true;
    }
    let steered_pick = engine.decide(&single_facts, &pool_facts, &over_pool, &cx, &mut scratch);
    assert_eq!(lead(&steered_pick), Some(1));
    engine.shed_when_all_vetoed(0);
    let single_shed = engine.decide(&single_facts, &pool_facts, &over_pool, &cx, &mut scratch);
    assert_eq!(
        shed_of(&single_shed),
        Some((ShedReason::Saturated, "not-overloaded"))
    );

    // 2. RowTest::keeps_hard on an unfolded profile with interleaved hard/soft filters.
    let test = engine
        .row_test_at(0, &single_facts, &cx)
        .expect("unfolded single profile must build RowTest");
    assert!(test.keeps_hard(&normal_pool[0]));
    assert!(!test.keeps_hard(&over_pool[0]));

    // 3. Pair plan: normal pair, overloaded decode lift, pair default, pair shadow, decode-again.
    let pair_facts = RequestFacts {
        model: "p",
        ..RequestFacts::default()
    };
    let (ends, classes) = table_of(&[&[1]]);
    let table = PairTable::new(&ends, &classes);
    let mut prefills = paired(2);
    let mut decodes = paired(2);
    for row in &mut prefills {
        row.has_capacity = true;
    }
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table,
        ..PairPools::default()
    };
    let live = engine.decide_pair(&pair_facts, &pool_facts, pools, &cx, &cx, &mut scratch);
    let pick = live.pick().expect("normal pair must pick");
    let prefill_shadow = engine
        .shadow_side(
            1,
            PairSide::Prefill,
            &pair_facts,
            &pool_facts,
            pools,
            &cx,
            &cx,
            pick,
            &mut scratch,
            &|_| None,
        )
        .expect("normal prefill shadow must decide");
    assert!(prefill_shadow.pick().is_some());
    let decode_shadow = engine
        .shadow_side(
            1,
            PairSide::Decode,
            &pair_facts,
            &pool_facts,
            pools,
            &cx,
            &cx,
            pick,
            &mut scratch,
            &|_| None,
        )
        .expect("normal decode shadow must decide");
    assert!(decode_shadow.pick().is_some());

    // Steering pair with overloaded prefills, a subsequent hard drop filter, and free decodes
    // reaches `Half::waits_among`, `Half::emptied_limit_aside`, and `Half::refused_room`.
    let mut over_prefills_free_decodes = paired(2);
    for row in &mut over_prefills_free_decodes {
        row.has_capacity = true;
        row.health.overloaded = true;
    }
    let drop_pools = PairPools {
        prefills: &over_prefills_free_decodes,
        decodes: &decodes,
        table,
        ..PairPools::default()
    };
    let drop_facts = RequestFacts {
        model: "p-drop",
        ..RequestFacts::default()
    };
    let drop_shed =
        engine.decide_pair(&drop_facts, &pool_facts, drop_pools, &cx, &cx, &mut scratch);
    assert_eq!(
        shed_of(&drop_shed),
        Some((ShedReason::NoEndpoints, "prefill-drop"))
    );

    // Force decode overload lift and pair default + shadow_prefill (`reads_rows_alone`).
    for row in &mut prefills {
        row.health.overloaded = true;
    }
    for row in &mut decodes {
        row.health.overloaded = true;
    }
    let over_pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table,
        ..PairPools::default()
    };
    let defaulted =
        engine.decide_pair(&pair_facts, &pool_facts, over_pools, &cx, &cx, &mut scratch);
    let pick = defaulted
        .pick()
        .expect("steered overloaded pair must default-pick");
    let def_prefill_shadow = engine
        .shadow_side(
            1,
            PairSide::Prefill,
            &pair_facts,
            &pool_facts,
            over_pools,
            &cx,
            &cx,
            pick,
            &mut scratch,
            &|_| None,
        )
        .expect("defaulted prefill shadow must decide");
    assert!(def_prefill_shadow.pick().is_some());
    let def_decode_shadow = engine
        .shadow_side(
            1,
            PairSide::Decode,
            &pair_facts,
            &pool_facts,
            over_pools,
            &cx,
            &cx,
            pick,
            &mut scratch,
            &|_| None,
        )
        .expect("defaulted decode shadow must decide");
    assert!(def_decode_shadow.pick().is_some());

    // Pair shed path (`Count::WhollyOver`).
    engine.shed_when_all_vetoed(1);
    let pair_shed =
        engine.decide_pair(&pair_facts, &pool_facts, over_pools, &cx, &cx, &mut scratch);
    assert_eq!(
        shed_of(&pair_shed),
        Some((ShedReason::Saturated, "not-overloaded"))
    );

    // Decode-again with first partners (`pair/mod.rs` hard-filter open check).
    let (f_ends, f_classes) = table_of(&[&[1]]);
    let first_pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table,
        first: FirstPartners::new(&f_ends, &f_classes),
        ..PairPools::default()
    };
    let decode_again = engine.decide_decode(
        &pair_facts,
        &pool_facts,
        first_pools,
        (prefills[0].id, 0),
        None,
        &cx,
        &mut scratch,
    );
    assert_eq!(
        shed_of(&decode_again),
        Some((ShedReason::Saturated, "not-overloaded"))
    );

    // 4. EPD encode: open-encoder scan + `encode::saturation` shed path.
    let enc_facts = RequestFacts {
        model: "e",
        media: MediaCounts {
            images: 1,
            ..MediaCounts::default()
        },
        ..RequestFacts::default()
    };
    let mut enc_prefills = paired(1);
    enc_prefills[0].has_capacity = true;
    enc_prefills[0].vision = true;
    let mut enc_decodes = paired(1);
    enc_decodes[0].vision = true;
    let mut encoders = vec![Candidate {
        vision: true,
        ec_compatible: true,
        ..candidate(0, 0)
    }];
    let enc_row_facts = [EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Push,
        references: false,
    }];
    let prefill_classes = [1u32];
    let keys = [Identity::hashed(42)];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::default();
    let enc_pools = PairPools {
        prefills: &enc_prefills,
        decodes: &enc_decodes,
        table,
        ..PairPools::default()
    };
    let enc_pick = engine.decide_encode_pair(
        &enc_facts,
        &pool_facts,
        enc_pools,
        EncodePool {
            encoders: &encoders,
            facts: &enc_row_facts,
            prefill_classes: &prefill_classes,
            ..EncodePool::default()
        },
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    assert!(enc_pick.pick().is_some());
    // Overloaded encoder triggers `encode::saturation`.
    encoders[0].health.overloaded = true;
    engine.shed_when_all_vetoed(2);
    let enc_shed = engine.decide_encode_pair(
        &enc_facts,
        &pool_facts,
        enc_pools,
        EncodePool {
            encoders: &encoders,
            facts: &enc_row_facts,
            prefill_classes: &prefill_classes,
            ..EncodePool::default()
        },
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    assert_eq!(
        shed_of(&enc_shed),
        Some((ShedReason::Saturated, "not-overloaded"))
    );

    assert_eq!(
        soft_calls.load(Relaxed),
        0,
        "Filter::soft() must not be called during decisions once StagePlan is built"
    );
}

type CapturedScores = Arc<Mutex<Option<(Vec<u32>, Vec<u32>, u32)>>>;
type ScorerCase = (&'static str, Vec<(f32, Vec<Option<f32>>, f32)>);

/// Captures exact `scores` and `band` bits handed to the picker.
#[derive(Debug)]
struct CapturePicker(CapturedScores);

impl Lifecycle for CapturePicker {}

impl Picker for CapturePicker {
    fn name(&self) -> &'static str {
        "capture"
    }

    fn front_wise(&self) -> bool {
        true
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
        *self.0.lock().expect("capture") = Some((
            kept.to_vec(),
            scores.iter().map(|s| s.to_bits()).collect(),
            band.0.to_bits(),
        ));
        Best.pick(facts, candidates, kept, scores, band, out);
    }
}

/// Scorer writing explicit per-position values (optionally skipping rows) and an explicit band.
#[derive(Debug)]
struct FixedScorer {
    name: &'static str,
    values: Vec<Option<f32>>,
    band: f32,
    spread: ScoreSpread,
    front_wise: bool,
}

impl Lifecycle for FixedScorer {}

impl Scorer for FixedScorer {
    fn name(&self) -> &'static str {
        self.name
    }

    fn spread(&self) -> ScoreSpread {
        self.spread
    }

    fn front_wise(&self) -> bool {
        self.front_wise
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (slot, &at) in out.iter_mut().zip(kept) {
            let pos = candidates[at as usize].position as usize;
            if let Some(v) = self.values[pos % self.values.len()] {
                *slot = v;
            }
        }
        TieBand(self.band)
    }

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        let band = self.score(facts, candidates, asked, out);
        match self.spread {
            ScoreSpread::Alike => (band, ScoreFront::Alike),
            ScoreSpread::Levels(_) => {
                let top = out.iter().filter(|&&v| v >= 1.0).count() as u32;
                (band, ScoreFront::At(top))
            }
            ScoreSpread::Any => (band, ScoreFront::Unsaid),
        }
    }
}

/// Reference implementation of the exact pre-change `combine` `f32` arithmetic.
fn reference_combine(stages: &[(f32, &[Option<f32>], f32)], rows: usize) -> (Vec<u32>, u32) {
    let mut scores = vec![0.0f32; rows];
    if stages.is_empty() {
        return (
            scores.iter().map(|s| s.to_bits()).collect(),
            TieBand::NORMALIZED.0.to_bits(),
        );
    }
    if let [(weight, values, stage_band)] = stages {
        let sole = *weight * (1.0 / *weight);
        if *weight > 0.0 && sole == 1.0 {
            for (pos, sum) in scores.iter_mut().enumerate() {
                if let Some(v) = values[pos % values.len()] {
                    *sum = v;
                }
                *sum = 0.0 + sum.clamp(0.0, 1.0);
            }
            return (
                scores.iter().map(|s| s.to_bits()).collect(),
                (0.0 + stage_band.clamp(0.0, 1.0)).to_bits(),
            );
        }
    }
    let total: f32 = stages.iter().map(|(w, _, _)| *w).sum();
    let norm = if total > 0.0 { 1.0 / total } else { 1.0 };
    let mut band = 0.0f32;
    for &(weight, values, stage_band) in stages {
        let share = weight * norm;
        band += share * stage_band.clamp(0.0, 1.0);
        for (pos, sum) in scores.iter_mut().enumerate() {
            let v = values[pos % values.len()].unwrap_or(0.0);
            *sum += share * v.clamp(0.0, 1.0);
        }
    }
    (scores.iter().map(|s| s.to_bits()).collect(), band.to_bits())
}

/// Precomputed shares produce bit-identical scores and bands across 0, 1 (unit and non-unit),
/// 2, 4, and 16 scorers, plus `combine_ranked` and `combine_few` paths.
#[test]
fn precomputed_shares_are_bit_identical_across_combine_and_ranked_paths() {
    let cases: Vec<ScorerCase> = vec![
        ("empty", vec![]),
        (
            "sole-unit-1",
            vec![(
                1.0,
                vec![Some(-0.0), Some(1.5), Some(-2.0), Some(0.25), None],
                0.1,
            )],
        ),
        (
            "sole-unit-3",
            vec![(
                3.0,
                vec![Some(-0.0), Some(0.333_333_34), Some(1.0), None],
                2.0,
            )],
        ),
        (
            "sole-nonunit-41",
            vec![(41.0, vec![Some(-0.0), Some(0.75), Some(1.2), None], 0.05)],
        ),
        (
            "sole-zero-weight",
            vec![(0.0, vec![Some(0.5), Some(1.0)], 0.1)],
        ),
        (
            "sole-neg-zero",
            vec![(-0.0, vec![Some(0.5), Some(1.0)], 0.1)],
        ),
        (
            "sole-min-positive",
            vec![(f32::MIN_POSITIVE, vec![Some(0.5), Some(0.0)], 0.0)],
        ),
        (
            "two-non-pow2",
            vec![
                (0.1, vec![Some(0.3), None, Some(1.0), Some(-0.0)], 0.02),
                (0.2, vec![Some(0.7), Some(0.5), None, Some(0.9)], 0.03),
            ],
        ),
        (
            "four-mixed",
            vec![
                (41.0, vec![Some(0.1), Some(0.9), Some(0.5), None], 0.01),
                (1.0, vec![None, Some(0.2), Some(0.8), Some(1.2)], 0.02),
                (7.0, vec![Some(0.6), Some(-0.0), Some(0.4), Some(0.3)], 0.0),
                (0.333, vec![Some(0.95), Some(0.15), None, Some(0.55)], 0.04),
            ],
        ),
        (
            "sixteen-scorers",
            (0..16)
                .map(|k| {
                    let w = (k as f32) * 0.37 + 0.13;
                    let vals = (0..6)
                        .map(|r| {
                            if (k + r) % 5 == 0 {
                                None
                            } else {
                                Some(((k * 7 + r * 11) % 13) as f32 / 12.0)
                            }
                        })
                        .collect();
                    (w, vals, (k % 3) as f32 * 0.01)
                })
                .collect(),
        ),
    ];

    let pool: Vec<Candidate> = (0..6).map(|p| candidate(p, p)).collect();
    let facts = RequestFacts {
        model: "m",
        seed: 99,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();
    let pool_facts = PoolFacts::default();

    for (label, spec) in &cases {
        let captured = Arc::new(Mutex::new(None));
        let scorers = spec
            .iter()
            .enumerate()
            .map(|(idx, (weight, vals, band))| {
                WeightedScorer::of(
                    Box::new(FixedScorer {
                        name: if idx == 0 { "s0" } else { "s" },
                        values: vals.clone(),
                        band: *band,
                        spread: ScoreSpread::Any,
                        front_wise: false,
                    }),
                    *weight,
                )
            })
            .collect();
        let engine = Engine::new(
            vec![Profile {
                name: (*label).into(),
                filters: vec![],
                scorers,
                picker: Box::new(CapturePicker(Arc::clone(&captured))),
            }],
            vec![single_binding()],
            1,
            Needs::default(),
        );
        let mut scratch = Scratch::new();
        let _ = engine.decide(&facts, &pool_facts, &pool, &cx, &mut scratch);
        let (_, got_scores, got_band) = captured
            .lock()
            .expect("capture")
            .take()
            .expect("picker ran");
        let ref_spec: Vec<(f32, &[Option<f32>], f32)> = spec
            .iter()
            .map(|(w, v, b)| (*w, v.as_slice(), *b))
            .collect();
        let (want_scores, want_band) = reference_combine(&ref_spec, pool.len());
        assert_eq!(got_scores, want_scores, "{label}: scores differ in bits");
        assert_eq!(got_band, want_band, "{label}: band differs in bits");
    }

    // Ranked path (`combine_ranked` + `combine_few` front AND whole-pool fallback):
    // 20 rows (>= DRAW_FROM), 4 rows at ceiling of rank 0 (4 * 2 <= 20), so `combine_few` runs.
    let ranked_pool: Vec<Candidate> = (0..20).map(|p| candidate(p, p)).collect();
    let rank_vals: Vec<Option<f32>> = (0..20)
        .map(|p| Some(if p < 4 { 1.0 } else { 0.0 }))
        .collect();
    let tail_vals: Vec<Option<f32>> = (0..20)
        .map(|p| Some(((p * 5 + 3) % 11) as f32 / 10.0))
        .collect();
    let alike_vals: Vec<Option<f32>> = vec![Some(1.0); 20];

    // Weight [0.333, 41.0, tail_weight] exercises non-power-of-two shares in `combine_ranked` & `combine_few`.
    let make_ranked_engine = |tail_weight: f32, band: f32, captured: CapturedScores| {
        Engine::new(
            vec![Profile {
                name: "ranked".into(),
                filters: vec![],
                scorers: vec![
                    WeightedScorer::of(
                        Box::new(FixedScorer {
                            name: "alike",
                            values: alike_vals.clone(),
                            band: 0.0,
                            spread: ScoreSpread::Alike,
                            front_wise: true,
                        }),
                        0.333,
                    ),
                    WeightedScorer::of(
                        Box::new(FixedScorer {
                            name: "rank",
                            values: rank_vals.clone(),
                            band: 0.0,
                            spread: ScoreSpread::Levels(1.0),
                            front_wise: true,
                        }),
                        41.0,
                    ),
                    WeightedScorer::of(
                        Box::new(FixedScorer {
                            name: "tail",
                            values: tail_vals.clone(),
                            band,
                            spread: ScoreSpread::Any,
                            front_wise: true,
                        }),
                        tail_weight,
                    ),
                ],
                picker: Box::new(CapturePicker(captured)),
            }],
            vec![single_binding()],
            1,
            Needs::default(),
        )
    };

    let reported_pool = PoolFacts {
        reported: true,
        ..PoolFacts::default()
    };
    let ref_stages: Vec<(f32, &[Option<f32>], f32)> = vec![
        (0.333, alike_vals.as_slice(), 0.0),
        (41.0, rank_vals.as_slice(), 0.0),
        (7.0, tail_vals.as_slice(), 0.01),
    ];
    let (want_all_scores, want_band) = reference_combine(&ref_stages, ranked_pool.len());

    // Case A: narrow band -> `combine_few` decides the 4 front rows alone.
    let cap_few = Arc::new(Mutex::new(None));
    let eng_few = make_ranked_engine(7.0, 0.01, Arc::clone(&cap_few));
    assert!(eng_few.orders[0].gains(), "profile must enter ranked path");
    let _ = eng_few.decide(
        &facts,
        &reported_pool,
        &ranked_pool,
        &cx,
        &mut Scratch::new(),
    );
    let (asked, got_scores, got_band) = cap_few.lock().expect("cap").take().expect("picked");
    assert_eq!(
        asked,
        vec![0, 1, 2, 3],
        "combine_few must narrow to front 4"
    );
    assert_eq!(
        got_scores,
        want_all_scores[..4],
        "combine_few scores must match reference bits"
    );
    assert_eq!(
        got_band, want_band,
        "combine_few band must match reference bits"
    );

    // Case B: wide band > rank room -> `combine_few` returns None and `combine_ranked` falls back to whole pool.
    let cap_whole = Arc::new(Mutex::new(None));
    let eng_whole = make_ranked_engine(35.0, 1.0, Arc::clone(&cap_whole));
    assert!(
        eng_whole.orders[0].gains(),
        "wide-band profile must enter ranked path"
    );
    let _ = eng_whole.decide(
        &facts,
        &reported_pool,
        &ranked_pool,
        &cx,
        &mut Scratch::new(),
    );
    let (asked, got_scores, got_band) = cap_whole.lock().expect("cap").take().expect("picked");
    let ref_wide: Vec<(f32, &[Option<f32>], f32)> = vec![
        (0.333, alike_vals.as_slice(), 0.0),
        (41.0, rank_vals.as_slice(), 0.0),
        (35.0, tail_vals.as_slice(), 1.0),
    ];
    let (want_wide_scores, want_wide_band) = reference_combine(&ref_wide, ranked_pool.len());
    assert_eq!(asked.len(), 20, "wide band falls back to all 20 rows");
    assert_eq!(
        got_scores, want_wide_scores,
        "combine_ranked fallback scores must match bits"
    );
    assert_eq!(
        got_band, want_wide_band,
        "combine_ranked fallback band must match bits"
    );
}

/// Stable hard/soft partition preserves spec order on `Engine::profiles()`, runs a leading hard
/// prefix followed by soft runs in spec order through the boxed index layout, and names the
/// rejecting hard filter on a single-plan shed even when soft filters precede it.
#[test]
fn interleaved_hard_and_soft_partition_preserves_order_and_sheds() {
    let soft_calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut filters: Vec<Box<dyn Filter>> = Vec::new();
    let mut expected_spec_order: Vec<&'static str> = Vec::new();
    let mut expected_hard: Vec<&'static str> = Vec::new();
    let mut expected_soft: Vec<&'static str> = Vec::new();

    const NAMES: [&str; 19] = [
        "f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08", "f09", "f10", "f11", "f12",
        "f13", "f14", "f15", "f16", "f17", "f18",
    ];
    for (i, &name) in NAMES.iter().enumerate() {
        let is_soft = matches!(i % 6, 2 | 3);
        expected_spec_order.push(name);
        if is_soft {
            expected_soft.push(name);
        } else {
            expected_hard.push(name);
        }
        filters.push(CountedFilter::logged(
            Box::new(CustomFilter {
                name,
                soft: is_soft,
                drop_even: false,
                drop_all: false,
            }),
            Arc::clone(&soft_calls),
            Arc::clone(&seen),
        ));
    }

    let engine = Engine::new(
        vec![Profile {
            name: "many".into(),
            filters,
            scorers: vec![],
            picker: Box::new(Best),
        }],
        vec![single_binding()],
        1,
        Needs::default(),
    );
    soft_calls.store(0, Relaxed);

    // `Engine::profiles()` stays in exact spec order.
    let actual_spec: Vec<&str> = engine.profiles()[0]
        .filters
        .iter()
        .map(|f| f.name())
        .collect();
    assert_eq!(actual_spec, expected_spec_order);

    let pool = [candidate(0, 0)];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(decision.pick().is_some());
    assert_eq!(soft_calls.load(Relaxed), 0);

    let expected_run: Vec<&str> = expected_hard
        .iter()
        .chain(expected_soft.iter())
        .copied()
        .collect();
    assert_eq!(*seen.lock().expect("log"), expected_run);

    // All-vetoed shed names the exact hard filter even when preceded by soft filters.
    let mut shed_engine = Engine::new(
        vec![Profile {
            name: "shed-interleaved".into(),
            filters: vec![
                Box::new(NotTried),
                Box::new(Healthy),
                Box::new(CustomFilter {
                    name: "soft-before-overload",
                    soft: true,
                    drop_even: true,
                    drop_all: false,
                }),
                Box::new(NotOverloaded),
                Box::new(CustomFilter {
                    name: "hard-after-overload",
                    soft: false,
                    drop_even: false,
                    drop_all: true,
                }),
            ],
            scorers: vec![],
            picker: Box::new(Best),
        }],
        vec![single_binding()],
        1,
        Needs::default(),
    );
    shed_engine.shed_when_all_vetoed(0);
    let mut over = [candidate(0, 0)];
    over[0].health.overloaded = true;
    // Lifting overload still leaves `hard-after-overload` refusing everyone, so shed names it.
    let decision = shed_engine.decide(
        &facts,
        &PoolFacts::default(),
        &over,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(
        shed_of(&decision),
        Some((ShedReason::NoEndpoints, "hard-after-overload"))
    );
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn planned_at_panics_when_plans_is_shorter_than_profiles() {
    let mut engine = strict_engine();
    engine.plans.pop();
    let _ = engine.planned_at(0);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "stale StagePlan")]
fn planned_new_rejects_stale_plan_after_filter_added() {
    let mut profile = strict_profile();
    let plan = StagePlan::of(&profile);
    profile.filters.push(Box::new(HasCapacity));
    let _ = Planned::new(&profile, &plan);
}

/// `Half::hard` must not scan filter names for `NotOverloaded` on rows rejected before `HasCapacity`.
#[test]
fn half_hard_skips_overload_name_scan_when_not_reaching_has_capacity() {
    #[derive(Debug)]
    struct NameCountFilter(Arc<AtomicUsize>);
    impl Filter for NameCountFilter {
        fn name(&self) -> &'static str {
            self.0.fetch_add(1, Relaxed);
            "name-count"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    let name_calls = Arc::new(AtomicUsize::new(0));
    let profile = Profile {
        name: "half-scan".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NameCountFilter(Arc::clone(&name_calls))),
            Box::new(HasCapacity),
        ],
        scorers: vec![],
        picker: Box::new(Best),
    };
    let plan = StagePlan::of(&profile);
    let planned = Planned::new(&profile, &plan);
    let mut unhealthy = candidate(0, 0);
    unhealthy.health.healthy = false;
    let rows = [unhealthy];
    let facts = RequestFacts::default();
    let cx = Constraints::default();

    name_calls.store(0, Relaxed);
    assert!(!Half::new(planned, 0, &facts, &rows, &cx).but_for_the_limit(&rows[0]));
    assert_eq!(
        name_calls.load(Relaxed),
        0,
        "Half::hard must not scan filter names before reaching HasCapacity"
    );
}
