//! The `random` picker also serves random session assignment.

use crate::{
    document::spec::ProfileSpec,
    engine::{
        decision::{Targets, MAX_TARGETS},
        framework::{Picker, PoolWord, TieBand},
        view::{Candidate, PoolFacts, RequestFacts},
    },
    policies::standard_filters,
    stages::{
        lifecycle::Lifecycle,
        pickers::{draw_alone, draw_among, draw_kept, push_drawn, target_of},
    },
    Draw,
};

pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec![],
        pick: "random".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// [`Picker::pick`] uses the decision seed to draw a pick and alternates uniformly
/// without replacement from survivors.
/// [`Picker::pick_alone`] uses the calling thread's draws and returns no alternate.
#[derive(Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct Random;

impl Lifecycle for Random {}

impl Picker for Random {
    fn name(&self) -> &'static str {
        "random"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn draws_first(&self) -> bool {
        true
    }

    fn picks_alone(&self) -> bool {
        true
    }

    /// Retry uniform pool draws on refusal, up to `DRAW_BOUND` draws in all. The picker
    /// needs only `keep`'s verdict. Leave the fallback to the caller, whose pass draws
    /// uniformly among survivors via [`Self::pick_among`].
    /// Inline the first draw so a first hit skips the retry loop.
    #[inline]
    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        draw_alone(pool, keep)
    }

    fn pick_among(&self, _: u64, passed: usize) -> usize {
        draw_among(passed)
    }

    /// Retry uniform pool draws up to `DRAW_BOUND` refusals for the primary pick alone.
    /// Each alternate draw excludes the pick and all earlier alternate draws, even refusals.
    /// Dropping refused alternates preserves uniformity but may yield fewer than a full pass.
    fn draw_first(
        &self,
        _: &RequestFacts<'_>,
        _: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
        draw: &mut Draw,
    ) -> bool {
        let Some(pick) = draw_kept(draw, candidates, None, keep, &mut 0) else {
            return false;
        };
        kept.push(pick as u32);
        let mut drawn = [pick; MAX_TARGETS];
        for len in 1..MAX_TARGETS.min(candidates.len()) {
            let row = step_over(&mut drawn, len, draw.below(candidates.len() - len));
            if keep(&candidates[row]) {
                kept.push(row as u32);
            }
        }
        true
    }

    fn order_drawn(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        push_drawn(candidates, kept, out);
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        let mut draw = Draw::new(facts.seed);
        let n = kept.len();
        let mut taken = [usize::MAX; MAX_TARGETS];
        for slot in 0..MAX_TARGETS.min(n) {
            // Partial Fisher-Yates avoids copying the survivor list.
            let chosen = step_over(&mut taken, slot, draw.below(n - slot));
            out.push(target_of(&candidates[kept[chosen] as usize]));
        }
    }
}

/// Return the `j`-th untaken position and insert it in ascending order. `taken[..len]`
/// must already be sorted. Both steps avoid costly branches on the unpredictable draw.
#[inline]
fn step_over(taken: &mut [usize; MAX_TARGETS], len: usize, j: usize) -> usize {
    let mut row = j;
    for &at in &taken[..len] {
        row += usize::from(row >= at);
    }
    let mut held = row;
    for at in &mut taken[..len] {
        let (least, greatest) = ((*at).min(held), (*at).max(held));
        *at = least;
        held = greatest;
    }
    taken[len] = held;
    row
}

#[cfg(test)]
#[path = "../../tests/unit/policies/random/tests.rs"]
mod tests;
