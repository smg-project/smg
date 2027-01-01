use super::*;
use crate::engine::AffinityHolder;

fn first_asked(engine: &Engine, facts: &RequestFacts<'_>, pool: &[Candidate]) -> Decision {
    let mut scratch = Scratch::new();
    scratch.unread(true);
    scratch.first_alone(true);
    let said = PoolFacts {
        reported: true,
        ..PoolFacts::default()
    };
    engine.decide(facts, &said, pool, &Constraints::default(), &mut scratch)
}

fn small_pool(rows: u32) -> Vec<Candidate> {
    (0..rows).map(|at| candidate(at, 0)).collect()
}

fn probe(handed: &Arc<Mutex<Vec<u32>>>) -> WeightedScorer {
    WeightedScorer {
        scorer: Box::new(Asked(Arc::clone(handed))),
        weight: 1.0,
    }
}

#[derive(Debug)]
struct Silent(Vec<f32>);

impl Lifecycle for Silent {}

impl Scorer for Silent {
    fn name(&self) -> &'static str {
        "silent"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (o, &row) in out.iter_mut().zip(kept) {
            *o = self.0[candidates[row as usize].position as usize];
        }
        TieBand(0.0)
    }

    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Levels(0.5)
    }
}

#[test]
fn a_first_ask_is_named_the_rows_a_rank_left_in_front_however_few() {
    let handed = Arc::new(Mutex::new(Vec::new()));
    let pool = small_pool(8);
    let rows = || handed.lock().expect("the probe's rows").clone();
    let asked = |levels: &[f32]| {
        let engine = staged(
            vec![rank(levels, 4.0, true), probe(&handed)],
            Box::new(Best),
        );
        handed.lock().expect("the probe's rows").clear();
        let first = positions(&first_asked(&engine, &request(7), &pool));
        let front = rows();
        let four = positions(&reported(&engine, &request(7), &pool));
        (first, front, four, rows())
    };
    let every: Vec<u32> = (0..8).collect();
    let (first, front, four, whole) = asked(&[0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 0.5, 0.0]);
    assert_eq!((first, front), (vec![2], Vec::new()));
    assert_eq!((four, whole), (vec![2, 6, 5, 4], every.clone()));
    let (first, front, four, _) = asked(&[0.5, 1.0, 0.5, 0.0, 0.5, 1.0, 0.5, 0.0]);
    assert_eq!((first, front), (vec![5, 1], vec![1, 5]));
    assert_eq!(four, vec![5, 1, 6, 4]);
    let (first, front, four, _) = asked(&[1.0, 1.0, 0.5, 0.0, 0.5, 1.0, 0.5, 0.0]);
    assert_eq!((first, front), (vec![5, 1, 0], vec![0, 1, 5]));
    assert_eq!(four, vec![5, 1, 0, 6]);
    let (first, front, four, _) = asked(&[1.0, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 0.0]);
    assert_eq!((first, front), (vec![5, 3, 1, 0], vec![0, 1, 3, 5]));
    assert_eq!(four, vec![5, 3, 1, 0]);
    let (first, front, four, _) = asked(&[1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.5, 0.0]);
    assert_eq!((first, front), (vec![5, 3, 2, 1], every.clone()));
    assert_eq!(four, vec![5, 3, 2, 1]);
    let (first, front, four, _) = asked(&[0.5; 8]);
    assert_eq!((first, front), (vec![7, 6, 5, 4], every));
    assert_eq!(four, vec![7, 6, 5, 4]);
}

#[test]
fn a_rank_that_says_nothing_has_its_word_read_off_its_scores_on_a_first_ask() {
    let handed = Arc::new(Mutex::new(Vec::new()));
    let rows = || handed.lock().expect("the probe's rows").clone();
    let silent = |levels: &[f32]| WeightedScorer {
        scorer: Box::new(Silent(levels.to_vec())),
        weight: 4.0,
    };
    let levels = [0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 0.5, 0.0];
    let engine = staged(vec![silent(&levels), probe(&handed)], Box::new(Best));
    assert_eq!(
        (engine.orders[0].ranks, engine.orders[0].fronts),
        (1, 0b1),
        "the build reads the stage as a rank by its spread"
    );
    let every: Vec<u32> = (0..8).collect();
    for pool in [small_pool(8), ranked_pool(8)] {
        handed.lock().expect("the probe's rows").clear();
        let first = positions(&first_asked(&engine, &request(7), &pool));
        assert_eq!(
            (first, rows()),
            (vec![2], Vec::new()),
            "{} rows",
            pool.len()
        );
        let four = positions(&reported(&engine, &request(7), &pool));
        assert_eq!(
            (four, rows()),
            (vec![2, 6, 5, 4], every.clone()),
            "{} rows",
            pool.len()
        );
    }
    let off = [0.5, 0.75, 1.0, 0.0, 0.5, 0.5, 0.5, 0.0];
    let engine = staged(vec![silent(&off), probe(&handed)], Box::new(Best));
    let pool = small_pool(8);
    let first = positions(&first_asked(&engine, &request(7), &pool));
    assert_eq!(rows(), every);
    assert_eq!(first, positions(&reported(&engine, &request(7), &pool)));
    assert_eq!(first.len(), 4);
}

#[test]
fn the_first_asks_front_stands_under_the_ranked_passs_own_conditions() {
    let handed = Arc::new(Mutex::new(Vec::new()));
    let rows = || handed.lock().expect("the probe's rows").clone();
    let levels = [0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 0.5, 0.0];
    let pool = small_pool(8);
    let every: Vec<u32> = (0..8).collect();
    let four = vec![2, 6, 5, 4];
    let decided = |engine: &Engine, said: &PoolFacts<'_>, first_alone: bool| {
        handed.lock().expect("the probe's rows").clear();
        let mut scratch = Scratch::new();
        scratch.unread(true);
        scratch.first_alone(first_alone);
        let decision = engine.decide(
            &request(7),
            said,
            &pool,
            &Constraints::default(),
            &mut scratch,
        );
        (positions(&decision), rows())
    };
    let reports = PoolFacts {
        reported: true,
        ..PoolFacts::default()
    };
    let engine = staged(
        vec![rank(&levels, 4.0, true), probe(&handed)],
        Box::new(Best),
    );
    assert_eq!(decided(&engine, &reports, true), (vec![2], Vec::new()));
    let unsaid = PoolFacts::default();
    assert_eq!(
        decided(&engine, &unsaid, true),
        (four.clone(), every.clone())
    );
    assert_eq!(
        decided(&engine, &reports, false),
        (four.clone(), every.clone())
    );
    let lowest = staged(
        vec![rank(&levels, 4.0, true), probe(&handed)],
        Box::new(Lowest),
    );
    assert_eq!(lowest.marks[0].0 & Marks::RANKED, 0);
    assert_eq!(decided(&lowest, &reports, true), (vec![3, 7, 0, 1], every));
}

#[test]
fn a_stage_that_answers_for_no_front_is_asked_of_every_row_on_a_first_ask() {
    let handed = Arc::new(Mutex::new(Vec::new()));
    let levels = [0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 0.5, 0.0];
    let pool = small_pool(8);
    let whole = WeightedScorer {
        scorer: Box::new(Handed(Arc::clone(&handed))),
        weight: 1.0,
    };
    let engine = staged(vec![rank(&levels, 4.0, true), whole], Box::new(Best));
    assert_eq!(engine.orders[0].fronts, 0);
    let first = positions(&first_asked(&engine, &request(7), &pool));
    let every: Vec<u32> = (0..8).collect();
    assert_eq!(*handed.lock().expect("the probe's rows"), every);
    assert_eq!(first, vec![2, 6, 5, 4]);
    assert_eq!(first, positions(&reported(&engine, &request(7), &pool)));
}

#[derive(Debug)]
struct Counting(Arc<Mutex<u32>>);

impl Lifecycle for Counting {}

impl Picker for Counting {
    fn name(&self) -> &'static str {
        "counting"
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
        *self.0.lock().expect("the picks") += 1;
        Best.pick(facts, candidates, kept, scores, band, out);
    }

    fn front_wise(&self) -> bool {
        true
    }
}

#[test]
fn one_row_in_front_of_a_first_ask_is_asked_of_no_stage_and_no_picker() {
    let pool = small_pool(8);
    let levels = [0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 0.5, 0.0];
    let asks = Arc::new(Mutex::new(Vec::new()));
    let picks = Arc::new(Mutex::new(0));
    let whole = WeightedScorer {
        scorer: Box::new(Wholly(Arc::clone(&asks), 8)),
        weight: 1.0,
    };
    let engine = staged(
        vec![rank(&levels, 4.0, true), whole],
        Box::new(Counting(Arc::clone(&picks))),
    );
    assert_eq!(engine.orders[0].fronts, 0b1);
    let first = positions(&first_asked(&engine, &request(7), &pool));
    assert_eq!(first, vec![2]);
    assert!(asks.lock().expect("the asks").is_empty());
    assert_eq!(*picks.lock().expect("the picks"), 0);
    let four = positions(&reported(&engine, &request(7), &pool));
    assert_eq!((four.len(), four[0]), (4, 2));
    assert_eq!(*asks.lock().expect("the asks"), vec![8]);
    assert_eq!(*picks.lock().expect("the picks"), 1);
    // The band's 1/4 share exceeds the rank's 1/16 room. Scores of 0.75 and 0.625
    // can tie in the whole pass.
    let values = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let stages = vec![rank(&levels, 3.0, true), valued(&values, 1.0)];
    let engine = staged(stages, Box::new(Best));
    assert_eq!(
        engine.orders[0],
        Order {
            ranks: 1,
            alike: 0,
            fronts: 0b1,
            room: 0.0625
        }
    );
    let (mut by_first, mut by_sum) = (Vec::new(), Vec::new());
    for seed in 0..64u64 {
        by_first.push(positions(&first_asked(&engine, &request(seed), &pool)));
        by_sum.push(positions(&reported(&engine, &request(seed), &pool))[0]);
    }
    by_first.dedup();
    by_sum.sort_unstable();
    by_sum.dedup();
    assert_eq!(by_first, [vec![2]]);
    assert_eq!(by_sum, [2, 4], "the whole pass's draw");
}

fn reporting_pool(in_flight: &[u32; 8]) -> Vec<Candidate> {
    (0..8u32)
        .map(|at| {
            let mut row = candidate(at, in_flight[at as usize]);
            row.load = Some(view::LoadRow {
                running: 1 + at % 3,
                live_rate: 2_000 + 100 * at,
                ..Default::default()
            });
            row
        })
        .collect()
}

#[test]
fn one_holder_under_its_gate_is_the_first_asks_one_target() {
    let engine = preset("cache_aware");
    let idle = reporting_pool(&[0; 8]);
    let loaded = reporting_pool(&[0, 0, 0, 0, 0, 1_000, 0, 0]);
    let held_by_one = held(&[0, 0, 0, 0, 0, 4, 0, 0]);
    let held_by_none = held(&[0; 8]);
    for seed in 0..64u64 {
        let of = |column| RequestFacts {
            prompt_tokens: 512,
            now_micros: 1_000_000,
            affinity: column,
            ..request(seed)
        };
        let facts = of(&held_by_one);
        let first = positions(&first_asked(&engine, &facts, &idle));
        let four = positions(&reported(&engine, &facts, &idle));
        assert_eq!(first, vec![5], "seed {seed}");
        assert_eq!((four.len(), four[0]), (4, 5), "seed {seed}");
        let first = positions(&first_asked(&engine, &facts, &loaded));
        let four = positions(&reported(&engine, &facts, &loaded));
        assert_eq!(first, four, "seed {seed}: a holder over its gate");
        assert_eq!(first.len(), 4, "seed {seed}");
        assert_ne!(first[0], 5, "seed {seed}");
        let facts = of(&held_by_none);
        let first = positions(&first_asked(&engine, &facts, &idle));
        let four = positions(&reported(&engine, &facts, &idle));
        assert_eq!(first, four, "seed {seed}: nobody holds it");
        assert_eq!(first.len(), 4, "seed {seed}");
    }
}

#[test]
fn of_the_presets_cache_aware_alone_fronts_by_rank() {
    for name in crate::document::PRESETS {
        assert_eq!(
            preset(name).fronts_by_rank(),
            name == "cache_aware",
            "{name}"
        );
    }
}

#[test]
fn a_holder_a_trees_match_named_is_the_first_asks_one_target() {
    let engine = preset("cache_aware");
    let pool = reporting_pool(&[0; 8]);
    let holders = [AffinityHolder {
        row: 3,
        overlap_blocks: 0,
        predicted_blocks: 0,
    }];
    for seed in 0..64u64 {
        let facts = RequestFacts {
            prompt_tokens: 512,
            now_micros: 1_000_000,
            named: Some(AffinityRows {
                holders: &holders,
                tree: Some(view::TreeMatch::new(31, 100)),
                ..AffinityRows::default()
            }),
            ..request(seed)
        };
        let first = positions(&first_asked(&engine, &facts, &pool));
        let four = positions(&reported(&engine, &facts, &pool));
        assert_eq!(first, vec![3], "seed {seed}");
        assert_eq!((four.len(), four[0]), (4, 3), "seed {seed}");
    }
}

#[test]
fn a_caller_of_every_target_is_asked_of_every_row_behind_named_holders() {
    use crate::{
        document::spec::PrefixAffinityParams,
        policies::cache_aware::{Gates, PrefixAffinity},
    };
    let handed = Arc::new(Mutex::new(Vec::new()));
    let rows = || handed.lock().expect("the probe's rows").clone();
    let params = PrefixAffinityParams::default();
    let holders = WeightedScorer {
        scorer: Box::new(PrefixAffinity::new(
            &params,
            Gates::of(Some(&params), None, Some(16)),
        )),
        weight: 4.0,
    };
    let engine = staged(vec![holders, probe(&handed)], Box::new(Best));
    assert_eq!(
        (engine.orders[0].ranks, engine.orders[0].fronts),
        (1, 0b1),
        "the holders' stage is a rank that may put rows in front"
    );
    let every: Vec<u32> = (0..8).collect();
    let named: Vec<AffinityHolder> = (0..4)
        .map(|at| AffinityHolder {
            row: 2 * at + 1,
            overlap_blocks: 8,
            predicted_blocks: 0,
        })
        .collect();
    for pool in [small_pool(8), ranked_pool(8)] {
        for count in 1..=4 {
            let facts = RequestFacts {
                named: Some(AffinityRows {
                    holders: &named[..count],
                    ..AffinityRows::default()
                }),
                ..request(7)
            };
            let held: Vec<u32> = named[..count].iter().map(|holder| holder.row).collect();
            let by_probe: Vec<u32> = held.iter().rev().copied().collect();
            let front = if count == 1 { Vec::new() } else { held };
            handed.lock().expect("the probe's rows").clear();
            let first = positions(&first_asked(&engine, &facts, &pool));
            assert_eq!(
                (first, rows()),
                (by_probe.clone(), front),
                "{count} holders of {} rows",
                pool.len()
            );
            let four = positions(&reported(&engine, &facts, &pool));
            assert_eq!(rows(), every, "{count} holders of {} rows", pool.len());
            assert_eq!(
                (four.len(), &four[..count]),
                (4, &by_probe[..]),
                "{count} holders of {} rows",
                pool.len()
            );
        }
    }
}

#[test]
fn two_holders_are_ordered_by_the_first_ask_where_the_whole_pass_draws() {
    let engine = preset("cache_aware");
    let pool: Vec<Candidate> = (0..8u32)
        .map(|at| {
            let mut row = candidate(at, 0);
            row.role = Role::Prefill;
            row.load = Some(view::LoadRow {
                running: 1,
                queued: if at == 7 { 200 } else { 0 },
                live_rate: if at < 2 { 20_000 + at } else { 2_000 },
                ..Default::default()
            });
            row
        })
        .collect();
    let column = held(&[4, 4, 0, 0, 0, 0, 0, 0]);
    let (mut by_first, mut by_sum) = (Vec::new(), Vec::new());
    for seed in 0..64u64 {
        let facts = RequestFacts {
            prompt_tokens: 512,
            now_micros: 1_000_000,
            affinity: &column,
            ..request(seed)
        };
        by_first.push(positions(&first_asked(&engine, &facts, &pool)));
        let four = positions(&reported(&engine, &facts, &pool));
        by_sum.push(four[..2].to_vec());
    }
    by_first.sort_unstable();
    by_first.dedup();
    by_sum.sort_unstable();
    by_sum.dedup();
    assert_eq!(by_first, [vec![1, 0]]);
    assert_eq!(by_sum, [vec![0, 1], vec![1, 0]]);
}

#[test]
fn a_holder_of_the_longest_wait_within_the_loads_tie_is_named_by_the_first_ask() {
    let engine = preset("cache_aware");
    let pool: Vec<Candidate> = (0..8u32)
        .map(|at| {
            let mut row = candidate(at, 0);
            row.role = Role::Prefill;
            row.load = Some(view::LoadRow {
                waiting_uncached_tokens: u32::from(at == 5),
                live_rate: 4_000_000,
                ..Default::default()
            });
            row
        })
        .collect();
    let column = held(&[0, 0, 0, 0, 0, 4, 0, 0]);
    let (mut by_first, mut by_sum) = (Vec::new(), Vec::new());
    for seed in 0..64u64 {
        let facts = RequestFacts {
            prompt_tokens: 512,
            now_micros: 1_000_000,
            affinity: &column,
            ..request(seed)
        };
        by_first.push(positions(&first_asked(&engine, &facts, &pool)));
        by_sum.push(positions(&reported(&engine, &facts, &pool))[0]);
    }
    by_first.sort_unstable();
    by_first.dedup();
    by_sum.sort_unstable();
    by_sum.dedup();
    assert_eq!(by_first, [vec![5]]);
    assert_eq!(by_sum, [0, 1, 2, 3, 4, 5, 6, 7], "the whole pass's draw");
}

#[test]
fn a_diverted_hit_is_answered_as_the_whole_pass_answers_it() {
    let warmed = || {
        use crate::document::spec::{PolicySpec, ScoreStage, WarmupSliceParams};
        let mut doc = PolicySpec::preset("cache_aware").expect("a preset");
        doc.profiles
            .get_mut("cache_aware")
            .expect("profile")
            .score
            .insert(
                0,
                ScoreStage::WarmupSlice(WarmupSliceParams {
                    weight: 8.0,
                    ..WarmupSliceParams::default()
                })
                .into(),
            );
        doc.validate().expect("validates")
    };
    let (asked_first, asked_whole) = (warmed(), warmed());
    let pool = reporting_pool(&[2, 0, 0, 0, 0, 0, 0, 0]);
    let column: Vec<AffinityFacts> = (0..8u32)
        .map(|at| AffinityFacts {
            overlap_blocks: if at == 0 { 24 } else { 0 },
            indexed_blocks: if at == 7 { 0 } else { 4_096 },
            indexed_growth: if at == 7 { 0 } else { 4_096 },
            ..AffinityFacts::default()
        })
        .collect();
    let mut diverted = 0;
    for seed in 0..64u64 {
        let facts = RequestFacts {
            prompt_tokens: 512,
            now_micros: 1_000_000,
            affinity: &column,
            ..request(seed)
        };
        let first = positions(&first_asked(&asked_first, &facts, &pool));
        let four = positions(&reported(&asked_whole, &facts, &pool));
        assert_eq!(first[0], four[0], "turn {seed}");
        if four[0] == 0 {
            assert_eq!(first, vec![0], "turn {seed}");
        } else {
            assert_eq!((first, four[0]), (four.clone(), 7), "turn {seed}");
            diverted += 1;
        }
    }
    assert_eq!(diverted, 8, "one hit in eight is diverted");
}
