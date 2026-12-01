//! A debug build stops where a rank's scores are not what it said of
//! them ([`ScoreFront`]), and where a stage that says it orders nothing
//! returns a band other than zero ([`ScoreSpread::Alike`]): the cases of
//! those two stops. The parent names this module under `debug_assertions`
//! alone, so no item here carries that gate.

use super::*;

/// A rank of the tests that says `1` of the scores `0`, which its
/// first rows read; every other row reads nothing.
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

/// A decision over twelve rows under a rank that says `said` of
/// `scores`, ahead of a stage that answers for a front alone: the
/// profile is decided by rank, so the engine reads the word.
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

/// A rank that says a count of ceilings its scores do not hold fails a
/// debug build at the engine's check of the word: its author's case,
/// never a wrong decision in the field.
#[test]
#[should_panic(expected = "says said At(5) of scores that read otherwise")]
fn a_rank_that_miscounts_its_front_fails_a_debug_build() {
    told(&[1.0, 1.0, 1.0, 1.0], ScoreFront::At(5));
}

/// And so does one whose row stands within a step of the ceiling: the
/// rows behind a front lie a step of the spread under it.
#[test]
#[should_panic(expected = "says said At(4) of scores that read otherwise")]
fn a_rank_with_a_row_within_a_step_of_its_ceiling_fails_a_debug_build() {
    told(&[1.0, 1.0, 1.0, 1.0, 0.75], ScoreFront::At(4));
}

/// A stage of the tests that says it orders nothing and returns a band.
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

/// A stage that says it orders nothing returns no band
/// ([`ScoreSpread::Alike`]): a decision by rank does not ask it, so a band
/// of its own would widen the whole pass's ties and no other's. One that
/// returns a band fails a debug build where it is asked: its author's case,
/// never two decisions in the field.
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

/// The stage of the case above behind a stage that orders the rows: by
/// rank it is asked, and the decision ends at its band.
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

/// Behind a stage that orders the rows, a stage that says it orders
/// nothing is asked by rank: of the rows in front where four of nine
/// stand at the rank's ceiling. A band of its own fails a debug build
/// there too.
#[test]
#[should_panic(expected = "banded orders nothing and returned a band")]
fn a_band_from_a_stage_that_orders_nothing_fails_a_debug_build_behind_a_front() {
    banded_behind(&[1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.5]);
}

/// And of every row where three of nine stand at the rank's ceiling,
/// fewer than a decision's targets.
#[test]
#[should_panic(expected = "banded orders nothing and returned a band")]
fn a_band_from_a_stage_that_orders_nothing_fails_a_debug_build_where_every_row_is_asked_on() {
    banded_behind(&[1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5]);
}

/// A stage of the tests that says it orders nothing and returns no band
/// where every row is asked. Handed a front, it returns a band beside
/// the word that it must be asked whole.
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

/// The check stands ahead of the way out of the rows in front. A stage
/// that says it orders nothing and answers that it must be asked whole
/// fails a debug build for the band beside that word, although that
/// band is not read and its answer where every row is asked holds none.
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
