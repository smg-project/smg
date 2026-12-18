//! The parent gates these scorer contract checks on `debug_assertions`.

use super::*;

#[derive(Debug)]
struct Says(Vec<f32>, ScoreFront);

impl Lifecycle for Says {}

impl Scorer for Says {
    fn name(&self) -> &'static str {
        "says"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_front(facts, candidates, kept, kept, out).0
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
        out.fill(0.0);
        out[..self.0.len()].copy_from_slice(&self.0);
        (TieBand(0.0), self.1)
    }
}

/// The following stage accepts a front so the engine checks the rank's declared count.
fn told(scores: &[f32], said: ScoreFront) {
    let stages = vec![
        WeightedScorer {
            scorer: Box::new(Says(scores.to_vec(), said)),
            weight: 4.0,
        },
        valued(&[0.5; 12], 0.0),
    ];
    let engine = staged(stages, Box::new(Best));
    let pool = ranked_pool(12);
    reported(&engine, &request(1), &pool);
}

#[test]
#[should_panic(expected = "says said At(5) of scores that read otherwise")]
fn a_rank_that_miscounts_its_front_fails_a_debug_build() {
    told(&[1.0, 1.0, 1.0, 1.0], ScoreFront::At(5));
}

/// Rows behind the front must be at least one spread step below the ceiling.
#[test]
#[should_panic(expected = "says said At(4) of scores that read otherwise")]
fn a_rank_with_a_row_within_a_step_of_its_ceiling_fails_a_debug_build() {
    told(&[1.0, 1.0, 1.0, 1.0, 0.75], ScoreFront::At(4));
}

#[derive(Debug)]
struct Banded;

impl Lifecycle for Banded {}

impl Scorer for Banded {
    fn name(&self) -> &'static str {
        "banded"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand(0.5)
    }

    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Alike
    }
}

/// A ranked pass can skip a leading [`ScoreSpread::Alike`] stage. A nonzero band there
/// would widen ties only in the whole pass.
#[test]
#[should_panic(expected = "banded orders nothing and returned a band")]
fn a_stage_that_orders_nothing_and_returns_a_band_fails_a_debug_build() {
    let lead: Vec<f32> = (0..16).map(|i| if i < 8 { 1.0 } else { 0.5 }).collect();
    let stages = vec![
        rank(&lead, 4.0, true),
        WeightedScorer {
            scorer: Box::new(Banded),
            weight: 1.0,
        },
    ];
    let engine = staged(stages, Box::new(Best));
    let pool: Vec<Candidate> = (0..16).map(|i| candidate(i, 0)).collect();
    whole_pass(&engine, &request(17), &pool);
}

/// After an ordering stage, the ranked pass asks `Banded` too.
fn banded_behind(levels: &[f32]) {
    let stages = vec![
        rank(levels, 8.0, true),
        WeightedScorer {
            scorer: Box::new(Asked(Arc::default())),
            weight: 1.0,
        },
        WeightedScorer {
            scorer: Box::new(Banded),
            weight: 1.0,
        },
    ];
    let engine = staged(stages, Box::new(Best));
    assert_eq!(engine.orders[0].ranks, 1);
    reported(&engine, &request(7), &ranked_pool(9));
}

/// Four of nine rows at the ceiling fill the targets and let later stages score just the front.
#[test]
#[should_panic(expected = "banded orders nothing and returned a band")]
fn a_band_from_a_stage_that_orders_nothing_fails_a_debug_build_behind_a_front() {
    banded_behind(&[1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.5]);
}

/// Three of nine cannot fill the targets, so later stages score every row.
#[test]
#[should_panic(expected = "banded orders nothing and returned a band")]
fn a_band_from_a_stage_that_orders_nothing_fails_a_debug_build_where_every_row_is_asked_on() {
    banded_behind(&[1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5]);
}

#[derive(Debug)]
struct BandedWhole;

impl Lifecycle for BandedWhole {}

impl Scorer for BandedWhole {
    fn name(&self) -> &'static str {
        "banded-whole"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand(0.0)
    }

    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Alike
    }

    fn score_front(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        out.fill(1.0);
        (TieBand(0.5), ScoreFront::Whole)
    }
}

/// Check the band before discarding the front answer. The plain retry returns zero
/// and would hide the violation.
#[test]
#[should_panic(expected = "banded-whole orders nothing and returned a band")]
fn a_band_beside_the_word_to_be_asked_whole_fails_a_debug_build() {
    let stages = vec![
        rank(&[1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.5], 8.0, true),
        WeightedScorer {
            scorer: Box::new(Asked(Arc::default())),
            weight: 1.0,
        },
        WeightedScorer {
            scorer: Box::new(BandedWhole),
            weight: 1.0,
        },
    ];
    let engine = staged(stages, Box::new(Best));
    assert_eq!(engine.orders[0].ranks, 1);
    reported(&engine, &request(7), &ranked_pool(9));
}
