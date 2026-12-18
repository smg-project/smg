//! `power_of_two` offers both two-draw and whole-pool metrics.

use crate::{
    document::spec::{PolicySpec, ProfileSpec, ResidentWorkParams, ScoreStage, SpecError},
    engine::{
        decision::Targets,
        framework::{DrawUnit, Picker, Shortlist, TieBand, DRAW_BOUND, DRAW_FROM},
        view::{Candidate, PoolFacts, RequestFacts},
        RefusedPlaces,
    },
    policies::standard_filters,
    stages::{
        lifecycle::Lifecycle,
        pickers::{below_band, draw_kept, target_of},
    },
    Draw,
};

pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec!["least-load".into()],
        pick: "power-of-two".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// The `power_of_two` preset's load metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PowerOfTwoMetric {
    /// Default for `power_of_two`. Of two draws, prefer lower expected wait (`least-load`).
    ExpectedWait,
    /// Of two draws, prefer fewer requests in flight, then lower expected wait.
    Requests,
    /// Across all candidates, prefer fewer requests in flight, then lower expected wait.
    LeastRequests,
    /// Least resident work across all candidates at `request_tokens` context tokens per request.
    ResidentTokens { request_tokens: u32 },
}

impl PolicySpec {
    /// Bind the [`PowerOfTwoMetric`] form of `power_of_two` to every model and phase
    /// under the `single` plan.
    pub fn power_of_two(metric: PowerOfTwoMetric) -> Result<Self, SpecError> {
        const NAME: &str = "power_of_two";
        let mut spec = Self::preset(NAME)?;
        let profile = spec.profiles.get_mut(NAME).ok_or(SpecError::Empty)?;
        match metric {
            PowerOfTwoMetric::ExpectedWait => {}
            PowerOfTwoMetric::Requests => profile.pick = "power-of-two-count-first".into(),
            PowerOfTwoMetric::LeastRequests => profile.pick = "count-first".into(),
            PowerOfTwoMetric::ResidentTokens { request_tokens } => {
                profile.score = vec![ScoreStage::ResidentWork(ResidentWorkParams {
                    weight: 1.0,
                    request_tokens,
                })
                .into()];
                profile.pick = "best".into();
            }
        }
        Ok(spec)
    }
}

/// Below [`DRAW_FROM`], fall back on the first refusal. Even with the same seed, drawing
/// from all rows can then disagree with the full pass's draw from survivors.
const SMALL_POOL_BOUND: u32 = 1;

const _: () = assert!(SMALL_POOL_BOUND <= DRAW_BOUND);

/// Return retries including lost ranks, or `None` for a full pass. Below [`DRAW_FROM`],
/// the host asks for a draw only when it expects every row to pass. Drawing from a copy
/// then preserves the tie stream on success without retries and on a single's fallback.
/// After a refusal or lost rank on either side, a pair's fallback masks the seed
/// (see [`Draw::new`]).
fn draw_two_kept(
    draw: &mut Draw,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
    held: Option<(&dyn RefusedPlaces, usize)>,
) -> Option<u32> {
    // Offset the shared refusal counter to enforce the smaller bound.
    let mut own = *draw;
    let (stream, start) = if candidates.len() < DRAW_FROM {
        (&mut own, DRAW_BOUND - SMALL_POOL_BOUND)
    } else {
        (&mut *draw, 0)
    };
    let mut refused = start;
    let misses = if let Some((held, open)) = held {
        draw_two_open(stream, candidates, keep, kept, &mut refused, held, open)?
    } else {
        let first = draw_kept(stream, candidates, None, keep, &mut refused)?;
        let second = draw_kept(stream, candidates, Some(first), keep, &mut refused)?;
        kept.extend([first as u32, second as u32]);
        0
    };
    if misses != 0 && start != 0 {
        *draw = own;
    }
    Some(refused - start + misses)
}

/// An exact hint uses the same ranks as [`two_below`] in the pass.
/// A refused position spends the budget once, even if it disappears from the hint.
/// An empty range or the rank miss bound switches the draw to live positions.
#[inline(never)]
fn draw_two_open(
    draw: &mut Draw,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
    refused: &mut u32,
    held: &dyn RefusedPlaces,
    open: usize,
) -> Option<u32> {
    let mut misses = 0;
    let mut open = (1..candidates.len()).contains(&open).then_some(open);
    let mut rejected = [0; DRAW_BOUND as usize];
    let mut rejected_len = 0;
    let mut next = |except, open: &mut Option<usize>| {
        while *refused < DRAW_BOUND {
            let seen = &rejected[..rejected_len];
            let at = if let Some(places) = *open {
                match held.open_at(except, draw.below(places)) {
                    Ok(at)
                        if at < candidates.len() && Some(at) != except && !seen.contains(&at) =>
                    {
                        at
                    }
                    unusable => {
                        misses += 1;
                        let available = unusable.err().unwrap_or(places);
                        *open = (available != 0 && misses < DRAW_BOUND).then_some(available);
                        continue;
                    }
                }
            } else {
                let places = candidates.len() - usize::from(except.is_some());
                if places == seen.len() {
                    return None;
                }
                let rank = draw.below(places);
                let at = rank + usize::from(except.is_some_and(|first| first <= rank));
                if seen.contains(&at) {
                    misses += 1;
                    // A fresh uniform rank distributes repeats evenly over untried places.
                    let mut rank = draw.below(places - seen.len());
                    let (before, after) = seen.split_at(
                        except.map_or(seen.len(), |first| seen.partition_point(|&at| at < first)),
                    );
                    for &skip in before.iter().chain(except.as_slice()).chain(after) {
                        if rank < skip {
                            break;
                        }
                        rank += 1;
                    }
                    rank
                } else {
                    at
                }
            };
            if keep(&candidates[at]) {
                return Some(at);
            }
            rejected[rejected_len] = at;
            rejected_len += 1;
            rejected[..rejected_len].sort_unstable();
            *refused += 1;
        }
        None
    };
    let first = next(None, &mut open)?;
    if open == Some(1) || candidates.len() == 1 {
        kept.push(first as u32);
        return Some(misses);
    }
    let mut remaining = open.map(|places| places - 1);
    let second = next(Some(first), &mut remaining)?;
    // The pass hands out two rows in place order.
    if open == Some(2) && remaining == Some(1) {
        kept.extend([first.min(second) as u32, first.max(second) as u32]);
    } else {
        kept.extend([first as u32, second as u32]);
    }
    Some(misses)
}

/// Draw two distinct uniform positions from the next two values. Requires `n >= 2`.
fn two_below(draw: &mut Draw, n: usize) -> (usize, usize) {
    let a = draw.below(n);
    let mut b = draw.below(n - 1);
    if b >= a {
        b += 1;
    }
    (a, b)
}

/// Return the number to score. Move the seed's pair to the front unless there are at most
/// two rows, in which case score all rows without drawing.
fn draw_two(seed: u64, kept: &mut [u32]) -> usize {
    let n = kept.len();
    if n <= 2 {
        return n;
    }
    let (a, b) = two_below(&mut Draw::new(seed), n);
    kept.swap(0, a);
    // The second draw's row moved with the swap if it led the list.
    let b = if b == 0 { a } else { b };
    kept.swap(1, b);
    2
}

/// Rank the higher score first in a pair. Scores within the scorers' band of the higher score tie.
/// Comparing against a running best can chain ties in traversal order. For larger sets,
/// `draw_in_band` draws within the best score's band.
fn score_order(scores: &[f32], band: TieBand, a: usize, b: usize) -> std::cmp::Ordering {
    let order = scores[b].total_cmp(&scores[a]);
    let (high, low) = if order.is_gt() {
        (scores[b], scores[a])
    } else {
        (scores[a], scores[b])
    };
    if below_band(low, high, band) {
        order
    } else {
        std::cmp::Ordering::Equal
    }
}

/// Consume two values even for a fixed pair. A plugin picker's fallback draws from all
/// survivors, and both paths must break ties uniformly in host row order with the third value.
fn push_two(
    seed: u64,
    candidates: &[Candidate],
    kept: &[u32],
    order: impl Fn(usize, usize) -> std::cmp::Ordering,
    out: &mut Targets,
) {
    let (first, second) = match kept.len() {
        0 => return,
        1 => return out.push(target_of(&candidates[kept[0] as usize])),
        2 => match order(0, 1) {
            std::cmp::Ordering::Less => (0, 1),
            std::cmp::Ordering::Greater => (1, 0),
            std::cmp::Ordering::Equal => {
                let (low, high) = if kept[0] < kept[1] { (0, 1) } else { (1, 0) };
                if Draw::new(seed).skip(2).below(2) == 0 {
                    (low, high)
                } else {
                    (high, low)
                }
            }
        },
        n => {
            let mut draw = Draw::new(seed);
            let (a, b) = two_below(&mut draw, n);
            match order(a, b) {
                std::cmp::Ordering::Less => (a, b),
                std::cmp::Ordering::Greater => (b, a),
                std::cmp::Ordering::Equal => {
                    let (low, high) = if kept[a] < kept[b] { (a, b) } else { (b, a) };
                    if draw.below(2) == 0 {
                        (low, high)
                    } else {
                        (high, low)
                    }
                }
            }
        }
    };
    out.push(target_of(&candidates[kept[first] as usize]));
    out.push(target_of(&candidates[kept[second] as usize]));
}

/// A row draw samples two distinct survivors uniformly when possible. When drawing two
/// host-listed engines, compare their representative rows (see [`Picker::unit`]).
/// Prefer the higher score, draw within the profile's tie band and keep the other as alternate.
/// The profile needs at least one [`Scorer`](crate::engine::Scorer). When narrowed to a
/// pair, scorers see only those two rows, so undrawn rows cannot affect built-in estimates.
/// Normalizing over two rows gives each weighted scorer an all-or-nothing vote.
/// For a blend, use one combined scorer here or the `best` picker over the pool.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct PowerOfTwo;

impl Lifecycle for PowerOfTwo {}

impl Picker for PowerOfTwo {
    fn name(&self) -> &'static str {
        "power-of-two"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    // The seed is the only request fact this picker needs.
    fn reads_request(&self) -> bool {
        false
    }

    fn draws_first(&self) -> bool {
        true
    }

    fn unit(&self) -> DrawUnit {
        DrawUnit::Engine
    }

    fn draw_first(
        &self,
        _: &RequestFacts<'_>,
        _: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
        draw: &mut Draw,
    ) -> bool {
        draw_two_kept(draw, candidates, keep, kept, None).is_some()
    }

    #[cfg(feature = "in-process")]
    fn draw_first_open(
        &self,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
        draw: &mut Draw,
        refused: &dyn RefusedPlaces,
        open: usize,
    ) -> Option<u32> {
        draw_two_kept(draw, candidates, keep, kept, Some((refused, open)))
    }

    fn narrow(&self, facts: &RequestFacts<'_>, _: &[Candidate], kept: &mut [u32]) -> Shortlist {
        Shortlist {
            compared: draw_two(facts.seed, kept),
            alternates: 0,
        }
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
        let by_score = |a: usize, b: usize| score_order(scores, band, a, b);
        push_two(facts.seed, candidates, kept, by_score, out);
    }
}

/// Use [`PowerOfTwo`]'s draw and alternate rules with rows as the draw unit. Prefer fewer
/// requests in flight, so a late count can change the pick. On equal counts, apply the
/// same scoring, weighted votes and tie break as `PowerOfTwo`.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct PowerOfTwoCountFirst;

impl Lifecycle for PowerOfTwoCountFirst {}

impl Picker for PowerOfTwoCountFirst {
    fn name(&self) -> &'static str {
        "power-of-two-count-first"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn draws_first(&self) -> bool {
        true
    }

    fn draw_first(
        &self,
        _: &RequestFacts<'_>,
        _: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
        draw: &mut Draw,
    ) -> bool {
        draw_two_kept(draw, candidates, keep, kept, None).is_some()
    }

    #[cfg(feature = "in-process")]
    fn draw_first_open(
        &self,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
        draw: &mut Draw,
        refused: &dyn RefusedPlaces,
        open: usize,
    ) -> Option<u32> {
        draw_two_kept(draw, candidates, keep, kept, Some((refused, open)))
    }

    fn narrow(&self, facts: &RequestFacts<'_>, _: &[Candidate], kept: &mut [u32]) -> Shortlist {
        Shortlist {
            compared: draw_two(facts.seed, kept),
            alternates: 0,
        }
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
        let count = |i: usize| facts.in_flight(&candidates[kept[i] as usize]);
        let by_count = |a: usize, b: usize| {
            count(a)
                .cmp(&count(b))
                .then_with(|| score_order(scores, band, a, b))
        };
        push_two(facts.seed, candidates, kept, by_count, out);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/power_of_two/tests.rs"]
mod tests;
