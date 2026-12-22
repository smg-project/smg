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
    soft_calls.store(0, Relaxed);

    let mut scratch = Scratch::new();
    let pool_facts = PoolFacts::default();
    let cx = Constraints::default();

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

    let test = engine
        .row_test_at(0, &single_facts, &cx)
        .expect("unfolded single profile must build RowTest");
    assert!(test.keeps_hard(&normal_pool[0]));
    assert!(!test.keeps_hard(&over_pool[0]));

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

    engine.shed_when_all_vetoed(1);
    let pair_shed =
        engine.decide_pair(&pair_facts, &pool_facts, over_pools, &cx, &cx, &mut scratch);
    assert_eq!(
        shed_of(&pair_shed),
        Some((ShedReason::Saturated, "not-overloaded"))
    );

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

    let ranked_pool: Vec<Candidate> = (0..20).map(|p| candidate(p, p)).collect();
    let rank_vals: Vec<Option<f32>> = (0..20)
        .map(|p| Some(if p < 4 { 1.0 } else { 0.0 }))
        .collect();
    let tail_vals: Vec<Option<f32>> = (0..20)
        .map(|p| Some(((p * 5 + 3) % 11) as f32 / 10.0))
        .collect();
    let alike_vals: Vec<Option<f32>> = vec![Some(1.0); 20];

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
    let fences = planned.active_fences();
    let retired = fences.resolve(None, &rows);
    assert!(!Half::new(planned, 0, &facts, &rows, &cx).but_for_the_limit(retired, &rows[0]));
    assert_eq!(
        name_calls.load(Relaxed),
        0,
        "Half::hard must not scan filter names before reaching HasCapacity"
    );
}

#[test]
fn mixed_age_bits_seed_plain_caches_eligible_rows_across_expiry_boundaries() {
    use std::{
        sync::atomic::{AtomicUsize, Ordering::Relaxed},
        time::Instant,
    };

    use crate::stages::retired_workers::{
        tests::{take_bit_checks, take_time_reads, take_window_builds},
        PoolPlaces, RetiredFence, RETIRED_WORKER_TTL,
    };

    let rows: Vec<Candidate> = (0..16).map(|i| candidate(i, i + 1)).collect();
    let places = PoolPlaces::of_candidates(&rows);
    let rows12: Vec<Candidate> = (0..12).map(|i| candidate(i, i + 1)).collect();
    let places12 = PoolPlaces::of_candidates(&rows12);
    let fence = Arc::new(RetiredFence::default());
    fence.register_pool(&places);
    fence.register_pool(&places12);

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(3);
    let t2 = t0 + Duration::from_secs(6);
    let t3 = t0 + Duration::from_secs(8);
    let _ = take_window_builds();
    fence.edit(true, |w| {
        for r in &rows[0..4] {
            w.retire(r.id, t0);
        }
        for r in &rows[4..8] {
            w.retire(r.id, t1);
        }
        for r in &rows[8..12] {
            w.retire(r.id, t2);
        }
        w.retire(WorkerId(999_999), t3);
    });
    assert_eq!(
        take_window_builds(),
        2,
        "membership write builds one initial active mask per registered pool"
    );

    let active_of = |live| {
        let mut active = ActiveFences::default();
        active.0 = Some(("consistent_hashing", live));
        active
    };

    let seed_at = |at: Instant,
                   pool_places: &PoolPlaces,
                   pool_rows: &[Candidate]|
     -> (Option<&'static str>, Vec<u32>, usize, usize) {
        let _ = (take_window_builds(), take_bit_checks(), take_time_reads());
        let live = fence
            .load_live_with(|| {}, || at)
            .expect("fence remains live");
        let active = active_of(live);
        let retired = active.resolve(Some(pool_places), pool_rows);
        assert!(retired.seeds_omitted(), "expected Bits mask");
        let mut buf = Buffers::default();
        let veto = retired.seed_plain(pool_rows.len() as u32, &mut buf);
        assert_eq!(
            take_bit_checks(),
            0,
            "seed_plain derives eligible rows from words without per-row contains checks"
        );
        (veto, buf.kept, take_window_builds(), take_time_reads())
    };

    // Wave 0 (all 12 pool retirements live): zero rebuilds, zero time reads.
    let (veto, kept, builds, time_reads) = seed_at(t3, &places, &rows);
    assert_eq!(veto, None);
    assert_eq!(kept, vec![12, 13, 14, 15]);
    assert_eq!(builds, 0);
    assert_eq!(time_reads, 0);

    // Wave 0 on 12-row all-retired pool empties cleanly with zero rebuilds.
    let (veto, kept, builds, time_reads) = seed_at(t3, &places12, &rows12);
    assert_eq!(veto, Some("consistent_hashing"));
    assert!(kept.is_empty());
    assert_eq!(builds, 0);
    assert_eq!(time_reads, 0);

    // Wave 1 (0..4 expired, 4..12 live): published outside placement, then zero rebuilds/reads.
    let _ = (take_window_builds(), take_time_reads());
    fence.sweep(t0 + RETIRED_WORKER_TTL);
    assert_eq!(
        take_window_builds(),
        2,
        "sweep publishes Wave 1 once per registered pool"
    );
    assert_eq!(take_time_reads(), 2 * 5);

    let w1_expected = vec![0, 1, 2, 3, 12, 13, 14, 15];
    for delta_ms in [0, 50, 250, 500] {
        let (veto, kept, builds, time_reads) = seed_at(
            t0 + RETIRED_WORKER_TTL + Duration::from_millis(delta_ms),
            &places,
            &rows,
        );
        assert_eq!(veto, None);
        assert_eq!(kept, w1_expected);
        assert_eq!(
            builds, 0,
            "mixed-age Wave 1 seed_plain (+{delta_ms}ms) must reuse published active mask"
        );
        assert_eq!(time_reads, 0);
    }

    // Concurrent Wave 2 sweeps publish once while Wave 1 and Wave 2 readers never rebuild.
    let w2_expected = vec![0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15];
    let concurrent_builds = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for i in 0..8u64 {
            let fence = Arc::clone(&fence);
            let places = &places;
            let rows = &rows;
            let expected = if i % 2 == 0 {
                &w1_expected
            } else {
                &w2_expected
            };
            let base = if i % 2 == 0 { t0 } else { t1 };
            let concurrent_builds = &concurrent_builds;
            s.spawn(move || {
                let at = base + RETIRED_WORKER_TTL + Duration::from_millis(100 + i * 10);
                if i % 2 == 1 {
                    let _ = (take_window_builds(), take_time_reads());
                    fence.sweep(at);
                    concurrent_builds.fetch_add(take_window_builds(), Relaxed);
                }
                let _ = (take_window_builds(), take_time_reads());
                let live = fence.load_live_with(|| {}, || at).expect("live");
                let active = active_of(live);
                let retired = active.resolve(Some(places), rows);
                let mut buf = Buffers::default();
                assert_eq!(retired.seed_plain(rows.len() as u32, &mut buf), None);
                assert_eq!(&buf.kept, expected);
                assert_eq!(take_window_builds(), 0, "seed_plain must never rebuild");
                assert_eq!(take_time_reads(), 0);
            });
        }
    });
    assert_eq!(
        concurrent_builds.load(Relaxed),
        2,
        "Wave 2 sweep must publish exactly one active mask per pool across concurrent sweepers"
    );

    // Large prune (> INDEX_CAP) in Wave 1 uses the retained previous mask with zero rebuilds.
    {
        let at = t0 + RETIRED_WORKER_TTL + Duration::from_millis(200);
        let _ = (take_window_builds(), take_bit_checks(), take_time_reads());
        let live = fence.load_live_with(|| {}, || at).expect("live");
        let active = active_of(live);
        let retired = active.resolve(Some(&places), &rows);
        let mut buf = Buffers::default();
        buf.keep_rows(0..rows.len() as u32);
        assert_eq!(retired.prune(&rows, &mut buf), None);
        assert_eq!(buf.kept, w1_expected);
        assert_eq!(take_window_builds(), 0);
        assert_eq!(take_time_reads(), 0);
        assert_eq!(take_bit_checks(), rows.len());
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(retired.contains_row(row), (4..12).contains(&i));
        }
    }

    // Wave 1 on 12-row pool: served from retained `prev` with zero rebuilds and zero time reads.
    for delta_ms in [0, 50] {
        let (veto, kept, builds, time_reads) = seed_at(
            t0 + RETIRED_WORKER_TTL + Duration::from_millis(delta_ms),
            &places12,
            &rows12,
        );
        assert_eq!(veto, None);
        assert_eq!(kept, vec![0, 1, 2, 3]);
        assert_eq!(builds, 0);
        assert_eq!(time_reads, 0);
    }

    // Wave 1 prune on 12-row pool: live-retired trailing rows 4..12 dropped after eligible 0..4.
    {
        let live = fence
            .load_live_with(|| {}, || t0 + RETIRED_WORKER_TTL)
            .expect("live");
        let active = active_of(live);
        let retired = active.resolve(Some(&places12), &rows12);
        let mut buf = Buffers::default();
        buf.keep_rows(0..12);
        let _ = (take_window_builds(), take_bit_checks(), take_time_reads());
        assert_eq!(retired.prune(&rows12, &mut buf), None);
        assert_eq!(buf.kept, [0, 1, 2, 3]);
        assert_eq!(take_window_builds(), 0);
        assert_eq!(take_time_reads(), 0);
        assert_eq!(take_bit_checks(), 12);
    }

    // Wave 0 (not aged) prune on 12-row pool: all rows retired and still live -> zero bit checks.
    {
        let live = fence.load_live_with(|| {}, || t3).expect("live");
        let active = active_of(live);
        let retired = active.resolve(Some(&places12), &rows12);
        let mut buf = Buffers::default();
        buf.keep_rows(0..12);
        let _ = (take_window_builds(), take_bit_checks(), take_time_reads());
        assert_eq!(retired.prune(&rows12, &mut buf), Some("consistent_hashing"));
        assert!(buf.kept.is_empty());
        assert_eq!(take_window_builds(), 0);
        assert_eq!(take_time_reads(), 0);
        assert_eq!(take_bit_checks(), 0);
    }

    // Wave 2 (0..8 expired, 8..12 live): zero rebuilds (already published by concurrent readers).
    for delta_ms in [0, 100] {
        let (veto, kept, builds, time_reads) = seed_at(
            t1 + RETIRED_WORKER_TTL + Duration::from_millis(delta_ms),
            &places,
            &rows,
        );
        assert_eq!(veto, None);
        assert_eq!(kept, w2_expected);
        assert_eq!(
            builds, 0,
            "Wave 2 seed_plain (+{delta_ms}ms) must reuse published active mask"
        );
        assert_eq!(time_reads, 0);
    }

    // Repeated out-of-order delayed Wave 1 reads after Wave 2 perform zero rebuilds and never
    // perturb Wave 2 reads.
    for delta_ms in [300, 350] {
        let (veto, kept, builds, time_reads) = seed_at(
            t0 + RETIRED_WORKER_TTL + Duration::from_millis(delta_ms),
            &places,
            &rows,
        );
        assert_eq!(veto, None);
        assert_eq!(kept, w1_expected);
        assert_eq!(
            builds, 0,
            "delayed Wave 1 read (+{delta_ms}ms) must not rebuild expiry window"
        );
        assert_eq!(time_reads, 0);
    }
    let (veto, kept, builds, time_reads) = seed_at(
        t1 + RETIRED_WORKER_TTL + Duration::from_millis(200),
        &places,
        &rows,
    );
    assert_eq!(veto, None);
    assert_eq!(kept, w2_expected);
    assert_eq!(
        builds, 0,
        "earlier out-of-order timestamp must not affect newer expiry window"
    );
    assert_eq!(time_reads, 0);

    // Wave 3 (all 12 pool retirements expired while t3 keeps fence live): resolves to None.
    let _ = take_window_builds();
    let live = fence
        .load_live_with(|| {}, || t2 + RETIRED_WORKER_TTL)
        .expect("unrelated t3 retirement keeps fence live");
    let active = active_of(live);
    assert!(active.resolve(Some(&places), &rows).is_empty());
    assert_eq!(take_window_builds(), 0);
}

#[test]
fn bits_prune_with_nine_held_places_examines_only_held_positions() {
    use std::time::Instant;

    use crate::stages::retired_workers::{
        tests::{take_bit_checks, take_probes, take_time_reads, take_window_builds},
        PoolPlaces, RetiredFence, RETIRED_WORKER_TTL,
    };

    let rows: Vec<Candidate> = (0..1024).map(|i| candidate(i, i + 1)).collect();
    let places = PoolPlaces::of_candidates(&rows);
    let fence = Arc::new(RetiredFence::default());
    fence.register_pool(&places);

    let active_of = |live| {
        let mut active = ActiveFences::default();
        active.0 = Some(("consistent_hashing", live));
        active
    };

    let t0 = Instant::now();
    // Unaged: 9 simultaneous retirements at positions 0..9, 9 held places at the tail 1015..1024.
    fence.edit(true, |w| {
        for r in &rows[0..9] {
            w.retire(r.id, t0);
        }
    });
    let live = fence.load_live_with(|| {}, || t0).expect("live");
    let active = active_of(live);
    let retired = active.resolve(Some(&places), &rows);

    let mut buf = Buffers::default();
    buf.keep_rows(1015..1024);
    let _ = (
        take_probes(),
        take_window_builds(),
        take_bit_checks(),
        take_time_reads(),
    );
    assert_eq!(retired.prune(&rows, &mut buf), None);
    assert_eq!(buf.kept, (1015..1024).collect::<Vec<u32>>());
    assert_eq!(take_probes(), 0);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_time_reads(), 0);
    assert_eq!(
        take_bit_checks(),
        9,
        "unaged Bits prune of 9 held places must check only the 9 held positions"
    );

    // Unaged: 9 held places mixing retired and unretired, then all 9 retired.
    buf.keep_none();
    buf.keep_rows([0, 1, 8, 1018, 1019, 1020, 1021, 1022, 1023]);
    let _ = (take_bit_checks(), take_time_reads());
    assert_eq!(retired.prune(&rows, &mut buf), None);
    assert_eq!(buf.kept, vec![1018, 1019, 1020, 1021, 1022, 1023]);
    assert_eq!(take_time_reads(), 0);
    assert_eq!(take_bit_checks(), 9);

    buf.keep_none();
    buf.keep_rows(0..9);
    let _ = (take_bit_checks(), take_time_reads());
    assert_eq!(retired.prune(&rows, &mut buf), Some("consistent_hashing"));
    assert!(buf.kept.is_empty());
    assert_eq!(take_time_reads(), 0);
    assert_eq!(take_bit_checks(), 9);

    // Mixed-age: 0..5 retired at t0, 5..9 retired at t1; at t0 + TTL, 0..5 expired and 5..9 live.
    let t1 = t0 + RETIRED_WORKER_TTL / 2;
    fence.edit(true, |w| {
        for r in &rows[5..9] {
            w.retire(r.id, t1);
        }
    });
    let live = fence
        .load_live_with(|| {}, || t0 + RETIRED_WORKER_TTL)
        .expect("live");
    let active = active_of(live);
    let retired = active.resolve(Some(&places), &rows);

    buf.keep_none();
    buf.keep_rows(1015..1024);
    let _ = (
        take_probes(),
        take_window_builds(),
        take_bit_checks(),
        take_time_reads(),
    );
    assert_eq!(retired.prune(&rows, &mut buf), None);
    assert_eq!(buf.kept, (1015..1024).collect::<Vec<u32>>());
    assert_eq!(take_probes(), 0);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_time_reads(), 0);
    assert_eq!(
        take_bit_checks(),
        9,
        "mixed-age Bits prune of 9 held places must check only the 9 held positions"
    );

    buf.keep_none();
    buf.keep_rows([0, 1, 5, 6, 1019, 1020, 1021, 1022, 1023]);
    let _ = (take_probes(), take_window_builds(), take_bit_checks());
    assert_eq!(retired.prune(&rows, &mut buf), None);
    assert_eq!(buf.kept, vec![0, 1, 1019, 1020, 1021, 1022, 1023]);
    assert_eq!(take_probes(), 0);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_bit_checks(), 9);

    buf.keep_none();
    buf.keep_rows([5, 6, 7, 8]);
    let _ = (take_window_builds(), take_bit_checks());
    assert_eq!(retired.prune(&rows, &mut buf), Some("consistent_hashing"));
    assert!(buf.kept.is_empty());
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_bit_checks(), 4);
}

#[test]
fn bits_prune_completely_retired_512_row_pool_performs_zero_bit_checks() {
    use std::time::Instant;

    use crate::stages::retired_workers::{
        tests::{take_bit_checks, take_probes, take_window_builds},
        PoolPlaces, RetiredFence, RETIRED_WORKER_TTL,
    };

    let rows: Vec<Candidate> = (0..512).map(|i| candidate(i, i + 1)).collect();
    let places = PoolPlaces::of_candidates(&rows);
    let fence = Arc::new(RetiredFence::default());
    fence.register_pool(&places);

    let active_of = |live| {
        let mut active = ActiveFences::default();
        active.0 = Some(("consistent_hashing", live));
        active
    };

    let t0 = Instant::now();
    // Simultaneous retirement of all 512 rows: empty-eligibility fast path clears with 0 checks.
    fence.edit(true, |w| {
        for r in &rows {
            w.retire(r.id, t0);
        }
    });
    let live = fence.load_live_with(|| {}, || t0).expect("live");
    let active = active_of(live);
    let retired = active.resolve(Some(&places), &rows);
    let mut buf = Buffers::default();
    buf.keep_rows(0..512);
    let _ = (take_probes(), take_window_builds(), take_bit_checks());
    assert_eq!(retired.prune(&rows, &mut buf), Some("consistent_hashing"));
    assert!(buf.kept.is_empty());
    assert_eq!(take_probes(), 0);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(
        take_bit_checks(),
        0,
        "pruning a completely retired 512-row pool must clear without bit checks"
    );

    // Staggered retirements still all live (Wave 0): empty-eligibility fast path also clears with 0 checks.
    let t1 = t0 + RETIRED_WORKER_TTL / 4;
    fence.edit(true, |w| {
        for r in &rows[256..512] {
            w.retire(r.id, t1);
        }
    });
    let live = fence.load_live_with(|| {}, || t1).expect("live");
    let active = active_of(live);
    let retired = active.resolve(Some(&places), &rows);
    buf.keep_rows(0..512);
    let _ = (take_probes(), take_window_builds(), take_bit_checks());
    assert_eq!(retired.prune(&rows, &mut buf), Some("consistent_hashing"));
    assert!(buf.kept.is_empty());
    assert_eq!(take_probes(), 0);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(
        take_bit_checks(),
        0,
        "pruning a completely retired staggered 512-row pool before first expiry must clear without bit checks"
    );
}

#[test]
fn bits_prune_nine_held_positions_does_not_rebuild_or_read_unrelated_timestamps() {
    use std::time::Instant;

    use crate::stages::retired_workers::{
        tests::{take_bit_checks, take_probes, take_time_reads, take_window_builds},
        PoolPlaces, RetiredFence, RETIRED_WORKER_TTL,
    };

    let rows: Vec<Candidate> = (0..512).map(|i| candidate(i, i + 1)).collect();
    let places = PoolPlaces::of_candidates(&rows);
    let fence = Arc::new(RetiredFence::default());
    fence.register_pool(&places);

    let active_of = |live| {
        let mut active = ActiveFences::default();
        active.0 = Some(("consistent_hashing", live));
        active
    };

    let t0 = Instant::now();
    let t1 = t0 + RETIRED_WORKER_TTL / 2;
    fence.edit(true, |w| {
        for r in &rows[0..503] {
            w.retire(r.id, t0);
        }
        w.retire(rows[503].id, t1);
    });

    let at = t0 + RETIRED_WORKER_TTL;
    let live = fence.load_live_with(|| {}, || at).expect("live");
    let active = active_of(live);
    let retired = active.resolve(Some(&places), &rows);

    let mut buf = Buffers::default();
    buf.keep_rows(503..512);
    let _ = (
        take_probes(),
        take_window_builds(),
        take_bit_checks(),
        take_time_reads(),
    );
    assert_eq!(retired.prune(&rows, &mut buf), None);
    assert_eq!(buf.kept, (504..512).collect::<Vec<u32>>());
    assert_eq!(take_probes(), 0);
    assert_eq!(
        take_window_builds(),
        0,
        "pruning 9 held positions must not trigger a pool-wide expiry rebuild"
    );
    assert_eq!(take_bit_checks(), 9);
    assert_eq!(
        take_time_reads(),
        1,
        "pruning 503..512 must read only held retired position 503, not unrelated 0..503"
    );

    // Publishing expiry outside placement lets subsequent prunes run with zero time reads.
    let _ = (take_window_builds(), take_time_reads());
    fence.sweep(at);
    assert_eq!(take_window_builds(), 1);
    assert_eq!(take_time_reads(), 503);

    buf.keep_none();
    buf.keep_rows(503..512);
    let _ = (take_window_builds(), take_bit_checks(), take_time_reads());
    assert_eq!(retired.prune(&rows, &mut buf), None);
    assert_eq!(buf.kept, (504..512).collect::<Vec<u32>>());
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_bit_checks(), 9);
    assert_eq!(take_time_reads(), 0);
}

#[test]
fn bits_seed_plain_with_one_eligible_of_8192_reads_only_non_full_word() {
    use std::time::Instant;

    use crate::stages::retired_workers::{
        tests::{
            take_bit_checks, take_probes, take_time_reads, take_window_builds, take_word_reads,
        },
        PoolPlaces, RetiredFence, RETIRED_WORKER_TTL,
    };

    let rows: Vec<Candidate> = (0..8192).map(|i| candidate(i, i + 1)).collect();
    let places = PoolPlaces::of_candidates(&rows);
    let fence = Arc::new(RetiredFence::default());
    fence.register_pool(&places);

    let active_of = |live| {
        let mut active = ActiveFences::default();
        active.0 = Some(("consistent_hashing", live));
        active
    };

    let t0 = Instant::now();
    fence.edit(true, |w| {
        for r in &rows[0..8191] {
            w.retire(r.id, t0);
        }
    });

    let live = fence.load_live_with(|| {}, || t0).expect("live");
    let active = active_of(live);
    let retired = active.resolve(Some(&places), &rows);

    let mut buf = Buffers::default();
    let _ = (
        take_probes(),
        take_window_builds(),
        take_bit_checks(),
        take_time_reads(),
        take_word_reads(),
    );
    assert_eq!(retired.seed_plain(8192, &mut buf), None);
    assert_eq!(buf.kept, vec![8191]);
    assert_eq!(take_probes(), 0);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_bit_checks(), 0);
    assert_eq!(take_time_reads(), 0);
    assert_eq!(
        take_word_reads(),
        1,
        "seed_plain with 1 eligible row in 8,192-row pool must read only 1 non-full word"
    );

    // Mixed-age: retire all 8,192 rows with only row 4096 at t0 and the rest at t1.
    let t1 = t0 + RETIRED_WORKER_TTL / 2;
    let fence_mixed = Arc::new(RetiredFence::default());
    let places_mixed = PoolPlaces::of_candidates(&rows);
    fence_mixed.register_pool(&places_mixed);
    fence_mixed.edit(true, |w| {
        w.retire(rows[4096].id, t0);
        for (i, r) in rows.iter().enumerate() {
            if i != 4096 {
                w.retire(r.id, t1);
            }
        }
    });
    let exp = t0 + RETIRED_WORKER_TTL;
    let _ = (take_window_builds(), take_time_reads());
    fence_mixed.sweep(exp);
    assert_eq!(take_window_builds(), 1);
    assert_eq!(take_time_reads(), 1);

    let live = fence_mixed.load_live_with(|| {}, || exp).expect("live");
    let active = active_of(live);
    let retired = active.resolve(Some(&places_mixed), &rows);
    buf.keep_none();
    let _ = (
        take_window_builds(),
        take_bit_checks(),
        take_time_reads(),
        take_word_reads(),
    );
    assert_eq!(retired.seed_plain(8192, &mut buf), None);
    assert_eq!(buf.kept, vec![4096]);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_bit_checks(), 0);
    assert_eq!(take_time_reads(), 0);
    assert_eq!(take_word_reads(), 1);
}
