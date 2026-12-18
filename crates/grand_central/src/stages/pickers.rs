//! General-purpose pickers choose among filtered rows without allocating per decision.
//! Named policies share the draw helpers.

use crate::{
    document::spec::Needs,
    engine::{
        decision::{Target, Targets, MAX_TARGETS},
        framework::{top_drawn, top_pass, Picker, PoolWord, Shortlist, TieBand, DRAW_BOUND},
        view::{Candidate, PoolFacts, RequestFacts},
    },
    fresh_seed,
    stages::lifecycle::Lifecycle,
    Draw,
};

/// Ranks the pick and alternates by score, drawing ties in the best remaining score's band
/// uniformly from the decision seed. When no stage orders the rows, all tie. In that case
/// [`Picker::pick_alone`] uses the same thread-local draw as `random` and names no alternate.
#[derive(Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct Best;

impl Lifecycle for Best {}

/// A score ties with the best (`top`) unless it falls strictly below the band.
pub(crate) fn below_band(score: f32, top: f32, band: TieBand) -> bool {
    score < top - band.0
}

/// Draw uniformly among open rows in the best remaining score's band. Anchoring the band
/// to that score makes membership independent of scan order. Count from the last tied row
/// in scan order, consuming one draw for a tie of two or more and none for a lone row.
fn draw_in_band(
    scores: &[f32],
    band: TieBand,
    draw: &mut Draw,
    open: impl Fn(usize) -> bool,
) -> Option<usize> {
    let mut top = f32::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        if open(i) && s > top {
            top = s;
        }
    }
    let tied = |&(i, &s): &(usize, &f32)| open(i) && !below_band(s, top, band);
    let rows = scores.iter().enumerate().filter(tied).count();
    let back = if rows > 1 { draw.below(rows) } else { 0 };
    let at = rows.checked_sub(1 + back)?;
    scores
        .iter()
        .enumerate()
        .filter(tied)
        .nth(at)
        .map(|(i, _)| i)
}

/// Only previously taken rows may score above `top`, the best remaining score.
/// Return the number of slots filled in order, or zero if scores differ within the band.
/// When all rows in the band score `top`, the band stays fixed until exhausted, so
/// drawing by rank must match repeated calls to [`draw_in_band`].
#[inline(always)]
fn draw_flat(
    draw: &mut Draw,
    scores: &[f32],
    top: f32,
    band: TieBand,
    picks: &mut [usize],
) -> usize {
    let mut rows = 0usize;
    for &s in scores {
        if s > top || below_band(s, top, band) {
            continue;
        }
        if s != top {
            return 0;
        }
        rows += 1;
    }
    let fills = picks.len().min(rows);
    let mut ranks = [usize::MAX; MAX_TARGETS];
    let mut slots = [0usize; MAX_TARGETS];
    for slot in 0..fills {
        draw_rank(draw, rows, slot, &mut ranks, &mut slots);
    }
    if rows == scores.len() {
        for (&rank, &slot) in ranks.iter().zip(&slots).take(fills) {
            picks[slot] = rank;
        }
        return fills;
    }
    let (mut next, mut seen) = (0usize, 0usize);
    for (i, &s) in scores.iter().enumerate() {
        if next == fills {
            break;
        }
        if s == top {
            if seen == ranks[next] {
                picks[slots[next]] = i;
                next += 1;
            }
            seen += 1;
        }
    }
    fills
}

/// Draw as in [`draw_in_band`] and return the row's rank in the original flat band.
/// The first `slot` entries of `ranks` must hold earlier picks in ascending rank order,
/// with their slot numbers in `slots`. Insert the new pair in that order.
#[inline(always)]
fn draw_rank(
    draw: &mut Draw,
    rows: usize,
    slot: usize,
    ranks: &mut [usize; MAX_TARGETS],
    slots: &mut [usize; MAX_TARGETS],
) -> usize {
    let left = rows - slot;
    let back = if left > 1 { draw.below(left) } else { 0 };
    let rank = left - 1 - back;
    // With `at` earlier picks before this row, its original rank is `rank + at`.
    // Distinct ascending ranks let us stop at the first fit. Shifting at most three
    // pairs during the search avoids a separate pass or a range move.
    let mut at = slot;
    while at > 0 && ranks[at - 1] > rank + (at - 1) {
        ranks[at] = ranks[at - 1];
        slots[at] = slots[at - 1];
        at -= 1;
    }
    let rank = rank + at;
    ranks[at] = rank;
    slots[at] = slot;
    rank
}

fn alone(
    best_five: &[(usize, f32); MAX_TARGETS + 1],
    len: usize,
    at: usize,
    band: TieBand,
) -> bool {
    at + 1 >= len || below_band(best_five[at + 1].1, best_five[at].1, band)
}

/// A NaN ties in every band but may be missing from the top five. A negative width
/// can put a row below its own band. Either makes the five unreliable for ties.
fn five_stand(scores: &[f32], band: TieBand) -> bool {
    band.0 >= 0.0 && !scores.iter().fold(false, |nan, s| nan | s.is_nan())
}

/// Pass up to `slots` row indices to `pick` in slot order. The caller must bound `slots`
/// by both `MAX_TARGETS` and the score count. `DRAWN` selects [`top_drawn`] for draw order.
/// Drawing a flat tie from the top five must match [`draw_in_band`] in both row order
/// and draw count. If tied scores differ, removing the last maximum can shift the band.
#[inline(always)]
fn draw_ranked<const DRAWN: bool>(
    draw: &mut Draw,
    scores: &[f32],
    band: TieBand,
    slots: usize,
    mut pick: impl FnMut(usize),
) {
    debug_assert!(
        slots <= MAX_TARGETS.min(scores.len()),
        "a ranked draw fills no more slots than its list and its scores hold"
    );
    let mut best_five = [(usize::MAX, f32::NEG_INFINITY); MAX_TARGETS + 1];
    let len = if DRAWN {
        top_drawn(scores, &mut best_five)
    } else {
        top_pass(scores, &mut best_five)
    };
    let mut taken = [usize::MAX; MAX_TARGETS];
    let mut filled = 0usize;
    while filled < slots && alone(&best_five, len, filled, band) {
        let (row, _) = best_five[filled];
        taken[filled] = row;
        pick(row);
        filled += 1;
    }
    let mut sound = None;
    while filled < slots {
        let top = best_five[filled].1;
        // A tie reaching the fifth row may extend beyond the five.
        if len > MAX_TARGETS && !below_band(best_five[MAX_TARGETS].1, top, band) {
            break;
        }
        let mut end = filled + 2;
        while end < len && !below_band(best_five[end].1, top, band) {
            end += 1;
        }
        if best_five[filled + 1..end]
            .iter()
            .any(|&(_, score)| score != top)
        {
            break;
        }
        if sound.is_none() {
            let stands = five_stand(scores, band);
            sound = Some(stands);
            if !stands {
                break;
            }
        }
        let mut rows = [usize::MAX; MAX_TARGETS];
        for (row, &(i, _)) in rows.iter_mut().zip(&best_five[filled..end]) {
            *row = i;
        }
        let mut left = end - filled;
        while left > 0 && filled < slots {
            let back = if left > 1 { draw.below(left) } else { 0 };
            let at = left - 1 - back;
            taken[filled] = rows[at];
            pick(rows[at]);
            for gap in at..MAX_TARGETS - 1 {
                rows[gap] = rows[gap + 1];
            }
            filled += 1;
            left -= 1;
        }
        while filled < slots && alone(&best_five, len, filled, band) {
            let (row, _) = best_five[filled];
            taken[filled] = row;
            pick(row);
            filled += 1;
        }
    }
    if filled < slots {
        let top = best_five[filled].1;
        let fills = draw_flat(draw, scores, top, band, &mut taken[filled..slots]);
        for &row in &taken[filled..filled + fills] {
            pick(row);
        }
        filled += fills;
    }
    if filled < slots {
        let end = draw_left(
            draw,
            scores,
            band,
            &best_five[..len],
            sound,
            &mut taken[..slots],
            filled,
        );
        for &row in &taken[filled..end] {
            pick(row);
        }
    }
}

/// `taken[..filled]` holds earlier picks. Fill the remaining slots in order and return
/// the end of the filled slots. Each new pick must match [`draw_in_band`] for the same
/// draws. If supplied, `sound` must be the result of [`five_stand`] for these scores and band.
#[inline(never)]
fn draw_left(
    draw: &mut Draw,
    scores: &[f32],
    band: TieBand,
    best: &[(usize, f32)],
    sound: Option<bool>,
    taken: &mut [usize],
    filled: usize,
) -> usize {
    let sound = sound.unwrap_or_else(|| five_stand(scores, band));
    let mut counted = (f32::NAN, 0usize);
    for slot in filled..taken.len() {
        let open = |i: usize| !taken[..slot].contains(&i);
        let row = if sound {
            // The top five still hold the best open row since fewer than five rows are taken.
            let Some(&(_, top)) = best.iter().find(|&&(row, _)| open(row)) else {
                return slot;
            };
            if counted.0 != top {
                let within = scores.iter().filter(|&&s| !below_band(s, top, band));
                counted = (top, within.count());
            }
            // The band's lower edge can only fall, so the count includes every prior pick.
            let rows = counted.1.saturating_sub(slot);
            let back = if rows > 1 { draw.below(rows) } else { 0 };
            let Some(at) = rows.checked_sub(1 + back) else {
                return slot;
            };
            let tied = |&(i, &s): &(usize, &f32)| !below_band(s, top, band) && open(i);
            scores
                .iter()
                .enumerate()
                .filter(tied)
                .nth(at)
                .map(|(i, _)| i)
        } else {
            draw_in_band(scores, band, draw, open)
        };
        let Some(row) = row else {
            return slot;
        };
        taken[slot] = row;
    }
    taken.len()
}

/// NaN never compares equal. A negative band can make even equal scores rank
/// without a draw, so leave those pools to the ranked path.
#[inline(always)]
fn alike(scores: &[f32], band: TieBand) -> bool {
    match scores {
        [first, second, behind @ ..] => {
            first == second && band.0 >= 0.0 && all_score(behind, *first)
        }
        _ => false,
    }
}

/// Short-circuit between chunks so comparisons within each chunk can vectorize.
#[inline(always)]
fn all_score(rows: &[f32], level: f32) -> bool {
    let whole = |chunk: &[f32]| {
        chunk
            .iter()
            .fold(true, |all, &score| all & (score == level))
    };
    let (wide, rest) = rows.as_chunks::<16>();
    let (narrow, last) = rest.as_chunks::<4>();
    wide.iter().all(|chunk| whole(chunk))
        && narrow.iter().all(|chunk| whole(chunk))
        && last.iter().all(|&score| score == level)
}

/// For [`alike`] pools each rank is a row index. Targets must match [`push_ranked`]
/// for the same seed.
fn push_alike(
    mut draw: Draw,
    candidates: &[Candidate],
    kept: &[u32],
    rows: usize,
    out: &mut Targets,
) {
    let (mut ranks, mut order) = ([usize::MAX; MAX_TARGETS], [0usize; MAX_TARGETS]);
    for slot in 0..MAX_TARGETS.min(kept.len()).min(rows) {
        let row = draw_rank(&mut draw, rows, slot, &mut ranks, &mut order);
        out.push(target_of(&candidates[kept[row] as usize]));
    }
}

fn push_ranked<const DRAWN: bool>(
    mut draw: Draw,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &[f32],
    band: TieBand,
    out: &mut Targets,
) {
    let slots = MAX_TARGETS.min(kept.len());
    draw_ranked::<DRAWN>(&mut draw, scores, band, slots, |row| {
        out.push(target_of(&candidates[kept[row] as usize]));
    });
}

/// For [`DrawUnit::Engine`](crate::engine::DrawUnit::Engine), rank the selected engine's
/// unordered rows by [`draw_in_band`] on the rows left at each slot. Write up to
/// `min(out.len(), scores.len())` indices into `out` and return the number filled.
pub(crate) fn draw_best(mut draw: Draw, scores: &[f32], band: TieBand, out: &mut [usize]) -> usize {
    let slots = out.len().min(scores.len());
    let word = u32::try_from(scores.len())
        .ok()
        .and_then(|rows| u64::BITS.checked_sub(rows))
        .and_then(|spare| u64::MAX.checked_shr(spare));
    let Some(mut open) = word else {
        for slot in 0..slots {
            let (taken, _) = out.split_at(slot);
            let Some(row) = draw_in_band(scores, band, &mut draw, |i| !taken.contains(&i)) else {
                return slot;
            };
            out[slot] = row;
        }
        return slots;
    };
    // The tie can be reused while an open row still scores the exact maximum.
    let (mut tied, mut at_best) = (0u64, 0u64);
    let mut filled = 0;
    let all = open;
    for (n, slot) in out[..slots].iter_mut().enumerate() {
        if at_best & open == 0 {
            let mut top = f32::NEG_INFINITY;
            if open == all {
                for &score in scores {
                    if score > top {
                        top = score;
                    }
                }
            } else {
                for (row, &score) in scores.iter().enumerate() {
                    if (open >> row) & 1 != 0 && score > top {
                        top = score;
                    }
                }
            }
            (tied, at_best) = (0, 0);
            for (row, &score) in scores.iter().enumerate() {
                tied |= u64::from(!below_band(score, top, band)) << row;
            }
            if n + 1 < slots {
                for (row, &score) in scores.iter().enumerate() {
                    at_best |= u64::from(score == top) << row;
                }
            }
        }
        tied &= open;
        let rows = tied.count_ones() as usize;
        let back = if rows > 1 { draw.below(rows) } else { 0 };
        let Some(at) = rows.checked_sub(1 + back) else {
            return filled;
        };
        let mut from = tied;
        for _ in 0..at {
            from &= from - 1;
        }
        let row = from.trailing_zeros() as usize;
        open &= !(1 << row);
        *slot = row;
        filled += 1;
    }
    filled
}

pub(crate) fn target_of(c: &Candidate) -> Target {
    Target::of(c)
}

pub(crate) fn push_drawn(candidates: &[Candidate], kept: &[u32], out: &mut Targets) {
    for &i in kept {
        out.push(target_of(&candidates[i as usize]));
    }
}

/// Draw up to `MAX_TARGETS` distinct row indices by [`draw_rank`], matching [`push_alike`] seed for seed.
pub(crate) fn draw_four_alike(
    rows: usize,
    kept: &mut Vec<u32>,
    draw: &mut Draw,
    mut visit: impl FnMut(usize),
) {
    let (mut ranks, mut order) = ([usize::MAX; MAX_TARGETS], [0usize; MAX_TARGETS]);
    for slot in 0..MAX_TARGETS.min(rows) {
        let row = draw_rank(draw, rows, slot, &mut ranks, &mut order);
        visit(row);
        kept.push(row as u32);
    }
}

/// `kept` must be nonempty. Start at `turn` modulo its length and wrap in kept order.
pub(crate) fn push_turn(candidates: &[Candidate], kept: &[u32], turn: usize, out: &mut Targets) {
    for k in 0..MAX_TARGETS.min(kept.len()) {
        out.push(target_of(
            &candidates[kept[(turn + k) % kept.len()] as usize],
        ));
    }
}

/// Draw uniformly among rows passing `keep`, excluding `except`. Share `refused`
/// across the decision. Return `None` if no rows remain to draw or refusals reach [`DRAW_BOUND`].
pub(crate) fn draw_kept(
    draw: &mut Draw,
    candidates: &[Candidate],
    except: Option<usize>,
    keep: &mut dyn FnMut(&Candidate) -> bool,
    refused: &mut u32,
) -> Option<usize> {
    let rows = candidates.len() - usize::from(except.is_some());
    if rows == 0 {
        return None;
    }
    while *refused < DRAW_BOUND {
        let mut row = draw.below(rows);
        if except.is_some_and(|taken| row >= taken) {
            row += 1;
        }
        if keep(&candidates[row]) {
            return Some(row);
        }
        *refused += 1;
    }
    None
}

/// For an unordered pool, draw uniformly among workers passing `keep`. As for an unseeded
/// request, [`fresh_seed`] keeps draw state local to the thread and can vary across runs.
/// After [`DRAW_BOUND`] failed draws, the caller can run a pass and use [`draw_among`].
#[inline(always)]
pub(crate) fn draw_alone_by(rows: usize, mut keep: impl FnMut(usize) -> bool) -> Option<usize> {
    if rows == 0 {
        return None;
    }
    let mut draw = Draw::new(fresh_seed());
    let first = draw.below(rows);
    if keep(first) {
        return Some(first);
    }
    drawn_again(draw, rows, keep)
}

/// Trait-object entry for [`draw_alone_by`].
#[inline]
pub(crate) fn draw_alone(
    pool: &PoolWord<'_>,
    keep: &mut dyn FnMut(usize) -> bool,
) -> Option<usize> {
    draw_alone_by(pool.rows, keep)
}

/// Continue [`draw_alone_by`]'s stream after its first refusal, counting that draw toward the bound.
#[inline(never)]
fn drawn_again(mut draw: Draw, rows: usize, mut keep: impl FnMut(usize) -> bool) -> Option<usize> {
    (1..DRAW_BOUND)
        .map(|_| draw.below(rows))
        .find(|&at| keep(at))
}

/// Draw uniformly among the workers a pass kept, using the calling thread's seed.
#[inline]
pub(crate) fn draw_among(passed: usize) -> usize {
    Draw::new(fresh_seed()).below(passed)
}

impl Picker for Best {
    fn name(&self) -> &'static str {
        "best"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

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

    fn front_wise(&self) -> bool {
        true
    }

    fn takes_best(&self) -> bool {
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
        let (mut ranks, mut order) = ([usize::MAX; MAX_TARGETS], [0usize; MAX_TARGETS]);
        for slot in 0..MAX_TARGETS.min(candidates.len()) {
            let row = draw_rank(draw, candidates.len(), slot, &mut ranks, &mut order);
            if !keep(&candidates[row]) {
                return false;
            }
            kept.push(row as u32);
        }
        !kept.is_empty()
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
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let draw = Draw::new(facts.seed);
        // A scorer that imposes no order in the request's phase leaves all rows tied.
        if alike(scores, band) {
            return push_alike(draw, candidates, kept, scores.len(), out);
        }
        push_ranked::<false>(draw, candidates, kept, scores, band, out);
    }
}

/// Ranks a sample by combined score with [`Best`]. Sampling requires at least 16 rows
/// and more than twice the sample size. When a stage reads affinity, the engine checks
/// that the host named holders and warming rows ([`AffinityRows`](crate::engine::AffinityRows));
/// otherwise every request draws. Draw uniformly with replacement until `sample` distinct
/// rows pass the filters or `2 * sample` draws are spent. Repeats and refusals each cost a
/// draw. Named rows that pass join a nonempty sample ([`Picker::joined_by_named`]). An
/// empty sample or ineligible pool gets a full pass with `Best`.
#[derive(Debug)]
pub struct SampledBest {
    sample: u32,
}

impl SampledBest {
    /// The picker over a sample of `sample` rows, at least one.
    pub fn new(sample: u32) -> Self {
        Self {
            sample: sample.max(1),
        }
    }
}

impl Lifecycle for SampledBest {}

impl Picker for SampledBest {
    fn name(&self) -> &'static str {
        "best"
    }

    fn refuses_by_reports(&self) -> bool {
        false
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
        Best.pick(facts, candidates, kept, scores, band, out);
    }

    fn order_drawn(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let draw = Draw::new(facts.seed);
        if alike(scores, band) {
            return push_alike(draw, candidates, kept, scores.len(), out);
        }
        push_ranked::<true>(draw, candidates, kept, scores, band, out);
    }

    fn draws_first(&self) -> bool {
        true
    }

    fn joined_by_named(&self) -> bool {
        true
    }

    fn draws_without_named(&self) -> bool {
        true
    }

    /// The sample has its own budget. Refusals do not count against [`DRAW_BOUND`],
    /// which is sized for draws of one or two rows.
    fn draw_first(
        &self,
        _: &RequestFacts<'_>,
        _: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
        draw: &mut Draw,
    ) -> bool {
        let sample = self.sample as usize;
        if candidates.len() <= 2 * sample {
            return false;
        }
        for _ in 0..2 * sample {
            if kept.len() == sample {
                break;
            }
            let row = draw.below(candidates.len()) as u32;
            if !kept.contains(&row) && keep(&candidates[row as usize]) {
                kept.push(row);
            }
        }
        !kept.is_empty()
    }

    fn needs(&self) -> Needs {
        Needs {
            sample: self.sample,
            ..Needs::default()
        }
    }
}

/// At zero, ranks like [`Best`] and accepts the same rows. Even when one pick suffices,
/// it skips the [`Picker::picks_alone`] shortcut and runs a full pass with the decision
/// seed and alternates. At positive temperature, draw by weight without replacement from
/// that seed. Weights are equal if the spread (best minus lowest score) fits the tie band.
/// Otherwise ignore the band and weight each row by `exp((score - best) / (spread * temperature))`.
/// Lower temperatures favor score order and higher ones approach uniform draws. Combined scores
/// can select a nonholder even with prefix affinity. The gateway sets the classic policy's
/// temperature on the prefix stage, which applies the formula to holders' match lengths only.
#[derive(Debug)]
pub struct BestWithTemperature {
    temperature: f32,
}

impl BestWithTemperature {
    /// Negative temperatures and NaN count as zero.
    pub fn new(temperature: f32) -> Self {
        Self {
            temperature: temperature.max(0.0),
        }
    }
}

impl Lifecycle for BestWithTemperature {}

const UNIT_STEP: f64 = 1.0 / (1u64 << 52) as f64;

/// `term` is the nonpositive log weight. Use a separate draw per row. Centering the
/// high 52 bits in their intervals keeps `u` strictly between zero and one. The highest
/// key selects a row with probability proportional to `exp(term)`.
#[inline]
pub(crate) fn tempered_key(term: f64, value: u64) -> f64 {
    let u = ((value >> 12) as f64 + 0.5) * UNIT_STEP;
    term - (-u.ln()).ln()
}

/// For positive temperature, use one draw per row. Pass the indices of the top
/// `min(MAX_TARGETS, scores.len())` rows to `pick` in descending key order. NaN scores
/// tie with the best. At very low temperatures the random term can round away, leaving
/// equal scores below the best in scan order.
fn draw_tempered(
    draw: &mut Draw,
    scores: &[f32],
    band: TieBand,
    temperature: f32,
    pick: impl FnMut(usize),
) {
    let (mut low, mut top) = (f32::INFINITY, f32::NEG_INFINITY);
    for &score in scores {
        low = low.min(score);
        top = top.max(score);
    }
    let top = f64::from(top);
    let spread = top - f64::from(low);
    let scale = if spread > f64::from(band.0.max(0.0)) {
        (spread * f64::from(temperature)).recip()
    } else {
        0.0
    };
    let slots = MAX_TARGETS.min(scores.len());
    // With equal weights, keys increase strictly with the high 52 bits.
    if scale == 0.0 {
        let keys = scores.iter().map(|_| (draw.next_u64() >> 12) as f64);
        return take_highest(keys, slots, pick);
    }
    let keys = scores.iter().map(|&score| {
        let term = (f64::from(score) - top) * scale;
        let term = if term.is_nan() { 0.0 } else { term };
        tempered_key(term, draw.next_u64())
    });
    take_highest(keys, slots, pick);
}

/// Keys must be finite. Equal keys keep scan order.
fn take_highest(keys: impl Iterator<Item = f64>, slots: usize, mut pick: impl FnMut(usize)) {
    let mut highest = [f64::NEG_INFINITY; MAX_TARGETS];
    let mut rows = [usize::MAX; MAX_TARGETS];
    for (row, key) in keys.enumerate() {
        if key > highest[slots - 1] {
            let mut at = slots - 1;
            while at > 0 && key > highest[at - 1] {
                highest[at] = highest[at - 1];
                rows[at] = rows[at - 1];
                at -= 1;
            }
            highest[at] = key;
            rows[at] = row;
        }
    }
    for &row in &rows[..slots] {
        pick(row);
    }
}

impl Picker for BestWithTemperature {
    fn name(&self) -> &'static str {
        "best-with-temperature"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    /// Above zero any row handed to the picker may win, so ranks must pass all rows.
    fn front_wise(&self) -> bool {
        self.temperature <= 0.0
    }

    fn takes_best(&self) -> bool {
        self.temperature <= 0.0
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
        let mut draw = Draw::new(facts.seed);
        if self.temperature <= 0.0 {
            return push_ranked::<false>(draw, candidates, kept, scores, band, out);
        }
        draw_tempered(&mut draw, scores, band, self.temperature, |row| {
            out.push(target_of(&candidates[kept[row] as usize]));
        });
    }
}

/// Unscored alternates use the warming-row mask (see [`Draw`]) to avoid reusing the
/// pick's stream or the pair's decode stream, seeded by the pick stream's first value.
const ALTERNATES_STREAM: u64 = 0xa54f_f53a_5f1d_36f1;

/// Workers with fewer requests in flight on the host win regardless of score. Narrowing
/// lets scorers see only workers with the lowest count, so higher counts cannot affect
/// built-in estimates. [`Best`] ranks that group. Higher counts fill spare slots in
/// increasing count order, with unscored ties drawn separately. Without narrowing, each
/// slot uses the best score's tie band among the remaining workers with the fewest requests,
/// even for alternates. For a fresh estimate after dispatch failure, decide again with
/// the tried list so `not-tried` leaves only the remaining rows.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct CountFirst;

impl Lifecycle for CountFirst {}

impl Picker for CountFirst {
    fn name(&self) -> &'static str {
        "count-first"
    }

    // Picks the fewest in flight: a late count moves the pick.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn front_wise(&self) -> bool {
        true
    }

    fn narrow(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut [u32],
    ) -> Shortlist {
        let count = |row: u32| facts.in_flight(&candidates[row as usize]);
        let Some(&first) = kept.first() else {
            return Shortlist::all(0);
        };
        let lead = count(first);
        let (mut fewest, mut most, mut first_fewest) = (lead, lead, 0);
        for (i, &row) in kept.iter().enumerate().skip(1) {
            let n = count(row);
            if n < fewest {
                (fewest, first_fewest) = (n, i);
            }
            most = most.max(n);
        }
        if fewest == most {
            return Shortlist::all(kept.len());
        }
        let mut compared = 0usize;
        for i in first_fewest..kept.len() {
            if count(kept[i]) == fewest {
                kept.swap(compared, i);
                compared += 1;
            }
        }
        let alternates = MAX_TARGETS
            .saturating_sub(compared)
            .min(kept.len() - compared);
        let mut draw = Draw::new(facts.seed ^ ALTERNATES_STREAM);
        for slot in compared..compared + alternates {
            let (mut next, mut least) = (slot, count(kept[slot]));
            let mut tied = 1usize;
            for (i, &row) in kept.iter().enumerate().skip(slot + 1) {
                let n = count(row);
                match n.cmp(&least) {
                    std::cmp::Ordering::Less => {
                        (next, least) = (i, n);
                        tied = 1;
                    }
                    std::cmp::Ordering::Equal => {
                        tied += 1;
                        if draw.below(tied) == 0 {
                            next = i;
                        }
                    }
                    std::cmp::Ordering::Greater => {}
                }
            }
            kept.swap(slot, next);
        }
        Shortlist {
            compared,
            alternates,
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
        let count = |row: u32| facts.in_flight(&candidates[row as usize]);
        let mut draw = Draw::new(facts.seed);
        let lead = kept.first().map_or(0, |&row| count(row));
        if kept.iter().all(|&row| count(row) == lead) {
            return Best.pick(facts, candidates, kept, scores, band, out);
        }
        let mut taken = [usize::MAX; MAX_TARGETS];
        for slot in 0..MAX_TARGETS.min(kept.len()) {
            let left = |i: usize| !taken[..slot].contains(&i);
            let rows = kept.iter().enumerate();
            let fewest = rows
                .filter(|&(i, _)| left(i))
                .map(|(_, &row)| count(row))
                .min();
            let open = |i: usize| left(i) && Some(count(kept[i])) == fewest;
            let Some(b) = draw_in_band(scores, band, &mut draw, open) else {
                break;
            };
            taken[slot] = b;
            out.push(target_of(&candidates[kept[b] as usize]));
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/pickers/tests.rs"]
mod tests;
