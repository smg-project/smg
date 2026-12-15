//! On `ScoreFront::Whole`, retry a stage behind the rank on every row. The leading rank
//! already saw every row, so retry its plain scorer. Both cases here must agree with the
//! weighted sum.

use super::*;

#[test]
fn a_stage_that_must_be_asked_whole_is_asked_of_every_row() {
    let pool: Vec<Candidate> = (0..16).map(|i| candidate(i, 0)).collect();
    let levels: Vec<f32> = (0..16).map(|i| if i < 8 { 1.0 } else { 0.5 }).collect();
    let decided = |least: usize| {
        let asks = Arc::new(Mutex::new(Vec::new()));
        let stage = WeightedScorer {
            scorer: Box::new(Wholly(Arc::clone(&asks), least)),
            weight: 1.0,
        };
        let engine = staged(vec![rank(&levels, 4.0, true), stage], Box::new(Best));
        assert_ne!(engine.marks[0].0 & Marks::RANKED, 0);
        let decision = reported(&engine, &request(3), &pool);
        let asks = asks.lock().expect("the asks").clone();
        (positions(&decision), asks)
    };
    let (alone, asks) = decided(8);
    assert_eq!(asks, vec![8]);
    let (whole, asks) = decided(16);
    assert_eq!(asks, vec![8, 16]);
    assert_eq!(whole, alone);
    assert_eq!(whole, vec![7, 6, 5, 4]);
}

/// Leaves the front buffer untouched, unlike [`Begun`].
#[derive(Debug)]
struct Shy(Vec<f32>);

impl Lifecycle for Shy {}

impl Scorer for Shy {
    fn name(&self) -> &'static str {
        "shy"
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

    fn score_front(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[u32],
        _: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        (TieBand(0.0), ScoreFront::Whole)
    }
}

#[test]
fn a_leading_rank_that_must_be_asked_whole_is_asked_plainly() {
    let levels = [1.0, 0.5, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 1.0, 0.5];
    let values = [0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.4, 0.6, 0.5, 0.0];
    let shy = WeightedScorer {
        scorer: Box::new(Shy(levels.to_vec())),
        weight: 3.0,
    };
    let ranked = staged(vec![shy, valued(&values, 0.0)], Box::new(Best));
    assert_ne!(ranked.marks[0].0 & Marks::RANKED, 0);
    let stages = vec![rank(&levels, 3.0, false), valued(&values, 0.0)];
    let summed = staged(stages, Box::new(Best));
    let pool = ranked_pool(10);
    for seed in 0..16 {
        let facts = request(seed);
        assert_eq!(
            positions(&reported(&ranked, &facts, &pool)),
            positions(&reported(&summed, &facts, &pool)),
            "seed {seed}"
        );
    }
    let led = positions(&reported(&ranked, &request(0), &pool));
    assert_eq!(led, vec![5, 8, 6, 2]);
}

/// Fills the front buffer from a nonempty pattern before requesting a plain retry.
/// The plain scorer leaves zero levels unwritten to expose stale scores.
#[derive(Debug)]
struct Begun {
    levels: Vec<f32>,
    front: Vec<f32>,
}

impl Lifecycle for Begun {}

impl Scorer for Begun {
    fn name(&self) -> &'static str {
        "begun"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (o, &row) in out.iter_mut().zip(kept) {
            let level = self.levels[candidates[row as usize].position as usize];
            if level > 0.0 {
                *o = level;
            }
        }
        TieBand(0.0)
    }

    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Levels(0.5)
    }

    fn score_front(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        assert!(!self.front.is_empty(), "a front ask writes every row");
        for (o, &begun) in out.iter_mut().zip(self.front.iter().cycle()) {
            *o = begun;
        }
        (TieBand(0.0), ScoreFront::Whole)
    }
}

/// The retry needs a zeroed buffer or an unwritten row can beat the half-level row.
/// Trace scores must also match the whole pass.
#[test]
fn a_row_a_leading_rank_leaves_unwritten_reads_nothing_of_its_front_ask() {
    let engines = |levels: &[f32], values: &[f32], front: &[f32]| {
        let begun = WeightedScorer {
            scorer: Box::new(Begun {
                levels: levels.to_vec(),
                front: front.to_vec(),
            }),
            weight: 3.0,
        };
        let ranked = staged(vec![begun, valued(values, 0.0)], Box::new(Best));
        assert_ne!(ranked.marks[0].0 & Marks::RANKED, 0);
        let stages = vec![rank(levels, 3.0, false), valued(values, 0.0)];
        (ranked, staged(stages, Box::new(Best)))
    };
    let pool = ranked_pool(10);
    let facts = request(0);
    for front in [[1.0, 0.5], [1.0, 1.0]] {
        for unwritten in 0..10 {
            let half = (unwritten + 1) % 10;
            let mut levels = [0.0; 10];
            levels[half] = 0.5;
            let mut values = [0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.4, 0.6, 0.5, 0.0];
            values[unwritten] = 1.0;
            let (ranked, summed) = engines(&levels, &values, &front);
            let by_rank = reported(&ranked, &facts, &pool);
            assert_eq!(
                positions(&by_rank)[..2],
                [half as u32, unwritten as u32],
                "front {front:?}, row {unwritten}"
            );
            assert_eq!(
                by_rank,
                reported(&summed, &facts, &pool),
                "front {front:?}, row {unwritten}"
            );
        }
    }
    let mut draw = Draw::new(0x5eed);
    for round in 0..300 {
        let rows = 1 + draw.below(24) as u32;
        let levels: Vec<f32> = (0..rows)
            .map(|_| [0.0, 0.0, 0.5, 1.0][draw.below(4)])
            .collect();
        let values: Vec<f32> = (0..rows).map(|_| draw.below(9) as f32 / 8.0).collect();
        let front: Vec<f32> = (0..1 + draw.below(3))
            .map(|_| draw.below(9) as f32 / 8.0)
            .collect();
        let (ranked, summed) = engines(&levels, &values, &front);
        let pool = ranked_pool(rows);
        let facts = request(round);
        assert_eq!(
            reported(&ranked, &facts, &pool),
            reported(&summed, &facts, &pool),
            "round {round}: levels {levels:?}, values {values:?}, front {front:?}"
        );
    }
}
