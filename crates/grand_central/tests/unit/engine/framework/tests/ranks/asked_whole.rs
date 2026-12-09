//! The cases of a stage or a rank that says it must be asked whole: a
//! stage behind a rank is asked again of every row, and a leading rank is
//! asked again plainly. A row that its plain answer leaves unwritten
//! reads nothing.

use super::*;

/// A stage behind a rank that says it must be asked whole is asked
/// again of every row, and the decision is the weighted sum's: the rows
/// in front decide alone only where the stage answers for them alone.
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
    // It answers for the eight in front alone: asked once, of them.
    let (alone, asks) = decided(8);
    assert_eq!(asks, vec![8]);
    // It must be asked whole: asked of the eight, then of every row,
    // and the targets are the same four.
    let (whole, asks) = decided(16);
    assert_eq!(asks, vec![8, 16]);
    assert_eq!(whole, alone);
    assert_eq!(whole, vec![7, 6, 5, 4]);
}

/// A rank of the tests that says it must be asked whole and writes
/// nothing then: its plain answer is the level named for a row's
/// position.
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

/// A leading rank that says it must be asked whole was handed every
/// row: it is asked again plainly, and the decision is the weighted
/// sum's.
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
    // The five at the ceiling in the order of the stage behind.
    let led = positions(&reported(&ranked, &request(0), &pool));
    assert_eq!(led, vec![5, 8, 6, 2]);
}

/// A rank of the tests that has written a score for every row asked by
/// the time it says that it must be asked whole: its `front` scores, one
/// at the least, in the buffer's order and over again. Its plain answer
/// writes a row's level where that level is above zero, and leaves a row
/// of level zero unwritten.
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

/// A row that a leading rank's plain answer leaves unwritten reads
/// nothing, as in the zeroed buffer the whole pass hands, where the rank
/// wrote scores before it said that it must be asked whole: the decision
/// is the weighted sum's, and so are its trace's scores.
///
/// First a walk, under a front ask that wrote the ceiling and a half
/// turn about and under one that wrote the ceiling alone. One row stands
/// at the rank's half and the plain answer leaves every other row
/// unwritten. Each row in turn is the unwritten one the stage behind
/// values most: the row at the half leads and that row follows it. There
/// a second ask over the first one's scores would stand an unwritten row
/// in front. Then drawn pools: the rows, the scores the front ask wrote,
/// the levels and the values.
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
