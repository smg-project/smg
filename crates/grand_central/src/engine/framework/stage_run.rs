//! Per-stage runners for filters and scorers: iota-aware default `Filter::retain`,
//! intact-pool soft-filter passes, slice-written folded filters, and batched `combine`.

use std::ops::Deref;

use super::{
    bandless, needs_index, AscendingMask, Buffers, Candidate, Constraints, Filter, Planned,
    RequestFacts, TieBand, WeightedScorer, WorkerId,
};
use crate::stages::filters::RowTests;

/// Scorer columns batched per accumulation pass in [`combine_stages`].
pub(super) const STAGE_BATCH: usize = 4;
const _: () = assert!(STAGE_BATCH == 4, "combine_rest splits exactly four columns");

/// Pool size ceiling for multi-column scorer batching; larger pools accumulate one column at a time.
pub(super) const STAGE_BATCH_MAX_ROWS: usize = 2048;

/// Cap per `fill(0.0)` call so glibc stays on vector `memset` instead of byte-wise `rep stosb`.
const ZERO_CHUNK: usize = 512;

/// Smallest pool where SIMD iota verification beats the scalar bounds-checked scan.
const IOTA_MIN_ROWS: usize = 16;

/// Default [`Filter::retain`] body: scans `candidates` directly when `kept` is `0..candidates.len()`.
#[inline(always)]
pub(super) fn retain_rows(
    kept: &mut Vec<u32>,
    candidates: &[Candidate],
    mut keep: impl FnMut(&Candidate) -> bool,
) {
    if kept.len() >= IOTA_MIN_ROWS
        && kept.len() == candidates.len()
        && u32::try_from(candidates.len()).is_ok()
        && is_iota(kept)
    {
        if let Some(first) = candidates.iter().position(|c| !keep(c)) {
            retain_all_from(kept, first, candidates, keep);
        }
        return;
    }
    if let Some(first) = kept.iter().position(|&i| !keep(&candidates[i as usize])) {
        retain_kept_from(kept, first, candidates, keep);
    }
}

#[inline]
fn is_iota(kept: &[u32]) -> bool {
    let (Some(&first), Some(&last)) = (kept.first(), kept.last()) else {
        return true;
    };
    if first != 0 || last != (kept.len() - 1) as u32 {
        return false;
    }
    let mut diff = 0u32;
    for (i, &v) in kept.iter().enumerate() {
        diff |= v ^ (i as u32);
    }
    diff == 0
}

#[cold]
fn retain_all_from(
    kept: &mut Vec<u32>,
    first: usize,
    candidates: &[Candidate],
    mut keep: impl FnMut(&Candidate) -> bool,
) {
    let out = &mut kept[first..];
    let mut len = 0usize;
    for (i, c) in ((first as u32 + 1)..).zip(&candidates[first + 1..]) {
        if keep(c) {
            if let Some(slot) = out.get_mut(len) {
                *slot = i;
                len += 1;
            }
        }
    }
    kept.truncate(first + len);
}

#[cold]
fn retain_kept_from(
    kept: &mut Vec<u32>,
    first: usize,
    candidates: &[Candidate],
    mut keep: impl FnMut(&Candidate) -> bool,
) {
    let mut write = first;
    for read in (first + 1)..kept.len() {
        let i = kept[read];
        if keep(&candidates[i as usize]) {
            kept[write] = i;
            write += 1;
        }
    }
    kept.truncate(write);
}

/// Runs one soft filter without copying `kept` into `before_soft` while all rows remain intact.
#[inline(always)]
pub(super) fn retain_soft_stage<H>(
    buf: &mut Buffers,
    soft: &H,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    intact: &mut bool,
) where
    H: Deref<Target = dyn Filter>,
{
    if *intact {
        if needs_index(facts.tried, cx.excluded) {
            buf.retain_soft_indexed(soft, facts, candidates, cx);
        } else {
            buf.retain_by(&**soft, facts, candidates, cx);
        }
        if buf.is_empty() {
            buf.keep_rows(0..candidates.len() as u32);
        } else {
            *intact = buf.kept_all(candidates.len());
        }
    } else {
        buf.retain_soft(soft, facts, candidates, cx);
    }
}

/// Folded whole-pool filter pass writing directly into a pre-sized slice.
#[inline(always)]
pub(super) fn keep_folded_rows<const INDEXED: bool>(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    kept: &mut Vec<u32>,
    not_excluded: impl Fn(WorkerId) -> bool,
) -> bool {
    if !INDEXED && tests == RowTests::none() {
        kept.clear();
        kept.extend(0..candidates.len() as u32);
        return !kept.is_empty();
    }
    let masked = tests.masked(cx);
    if masked && cx.stalled.len() >= candidates.len() {
        kept.clear();
        return false;
    }
    kept.resize(candidates.len(), 0);
    let room = kept.as_mut_slice();
    let mut len = 0usize;
    let mut keep_row = |i: u32| {
        if let Some(slot) = room.get_mut(len) {
            *slot = i;
            len += 1;
        }
    };
    if masked {
        let mut stalled = AscendingMask::new(cx.stalled);
        for (i, c) in (0u32..).zip(candidates) {
            if !stalled.contains(i) && tests.keeps(facts, c, cx) && not_excluded(c.id) {
                keep_row(i);
            }
        }
    } else {
        for (i, c) in (0u32..).zip(candidates) {
            if tests.keeps(facts, c, cx) && not_excluded(c.id) {
                keep_row(i);
            }
        }
    }
    kept.truncate(len);
    len != 0
}

#[inline(always)]
fn zero_slice(slice: &mut [f32]) {
    if slice.len() <= ZERO_CHUNK {
        slice.fill(0.0);
    } else {
        zero_chunks(slice);
    }
}

#[inline(never)]
fn zero_chunks(slice: &mut [f32]) {
    for chunk in slice.chunks_mut(ZERO_CHUNK) {
        chunk.fill(0.0);
    }
}

#[inline(always)]
fn zero_scores(scores: &mut Vec<f32>, len: usize) {
    if scores.len() >= len {
        scores.truncate(len);
        zero_slice(scores);
    } else {
        grow_zero(scores, len);
    }
}

#[inline(always)]
fn zero_stage(stage: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if stage.len() < len {
        grow_zero(stage, len);
    } else {
        zero_slice(&mut stage[..len]);
    }
    &mut stage[..len]
}

#[cold]
#[inline(never)]
fn grow_zero(buf: &mut Vec<f32>, len: usize) {
    buf.clear();
    buf.resize(len, 0.0);
}

#[inline(always)]
fn run_scorer(
    weighted: &WeightedScorer,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
) -> TieBand {
    let stage_band = weighted.scorer.score(facts, candidates, kept, out);
    debug_assert!(
        bandless(weighted, stage_band),
        "{} orders nothing and returned a band",
        weighted.scorer.name()
    );
    stage_band
}

/// Combines scorer outputs in profile order, keeping bit-identical `f32` arithmetic:
/// `0.0 + clamp` for a sole unit-share scorer, ordered `sum += share * clamp` otherwise.
#[inline(always)]
pub(super) fn combine_stages(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &mut Vec<f32>,
    stage: &mut Vec<f32>,
) -> TieBand {
    let len = kept.len();
    zero_scores(scores, len);
    let stages = profile.scorers.as_slice();
    if stages.is_empty() {
        return TieBand::NORMALIZED;
    }
    let first = &stages[0];
    let first_band = run_scorer(first, facts, candidates, kept, scores);
    if stages.len() == 1 && profile.sole_unit() {
        for sum in scores.iter_mut() {
            *sum = 0.0 + sum.clamp(0.0, 1.0);
        }
        return TieBand(0.0 + first_band.0.clamp(0.0, 1.0));
    }
    let shares = profile.shares();
    let share0 = shares[0];
    let mut band = 0.0f32;
    band += share0 * first_band.0.clamp(0.0, 1.0);
    for sum in scores.iter_mut() {
        *sum = 0.0 + share0 * sum.clamp(0.0, 1.0);
    }
    if stages.len() == 1 {
        return TieBand(band);
    }
    combine_rest(
        &stages[1..],
        &shares[1..],
        facts,
        candidates,
        kept,
        scores,
        stage,
        band,
    )
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "remaining scorers, precomputed shares, decision view and scratch buffers"
)]
fn combine_rest(
    rest: &[WeightedScorer],
    shares: &[f32],
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &mut [f32],
    stage: &mut Vec<f32>,
    mut band: f32,
) -> TieBand {
    let len = kept.len();
    let scores = &mut scores[..len];
    let call = |weighted: &WeightedScorer, share: f32, out: &mut [f32], band: &mut f32| {
        let stage_band = run_scorer(weighted, facts, candidates, kept, out);
        *band += share * stage_band.0.clamp(0.0, 1.0);
    };
    if len > STAGE_BATCH_MAX_ROWS {
        for (weighted, &share) in rest.iter().zip(shares) {
            let out = zero_stage(stage, len);
            call(weighted, share, out, &mut band);
            add_one(scores, out, share);
        }
        return TieBand(band);
    }
    let mut at = 0usize;
    while at + STAGE_BATCH <= rest.len() {
        let cols = zero_stage(stage, STAGE_BATCH * len);
        let (c0, tail) = cols.split_at_mut(len);
        let (c1, tail) = tail.split_at_mut(len);
        let (c2, c3) = tail.split_at_mut(len);
        let (k0, k1, k2, k3) = (shares[at], shares[at + 1], shares[at + 2], shares[at + 3]);
        call(&rest[at], k0, c0, &mut band);
        call(&rest[at + 1], k1, c1, &mut band);
        call(&rest[at + 2], k2, c2, &mut band);
        call(&rest[at + 3], k3, c3, &mut band);
        add_four(scores, c0, c1, c2, c3, [k0, k1, k2, k3]);
        at += STAGE_BATCH;
    }
    match rest.len() - at {
        1 => {
            let (c0, k0) = (zero_stage(stage, len), shares[at]);
            call(&rest[at], k0, c0, &mut band);
            add_one(scores, c0, k0);
        }
        2 => {
            let (c0, c1) = zero_stage(stage, 2 * len).split_at_mut(len);
            let (k0, k1) = (shares[at], shares[at + 1]);
            call(&rest[at], k0, c0, &mut band);
            call(&rest[at + 1], k1, c1, &mut band);
            add_two(scores, c0, c1, [k0, k1]);
        }
        3 => {
            let (c0, tail) = zero_stage(stage, 3 * len).split_at_mut(len);
            let (c1, c2) = tail.split_at_mut(len);
            let (k0, k1, k2) = (shares[at], shares[at + 1], shares[at + 2]);
            call(&rest[at], k0, c0, &mut band);
            call(&rest[at + 1], k1, c1, &mut band);
            call(&rest[at + 2], k2, c2, &mut band);
            add_three(scores, c0, c1, c2, [k0, k1, k2]);
        }
        _ => {}
    }
    TieBand(band)
}

#[inline(always)]
fn add_one(scores: &mut [f32], c0: &[f32], k0: f32) {
    for (sum, &s0) in scores.iter_mut().zip(c0) {
        *sum += k0 * s0.clamp(0.0, 1.0);
    }
}

#[inline(always)]
fn add_two(scores: &mut [f32], c0: &[f32], c1: &[f32], k: [f32; 2]) {
    for (sum, (&s0, &s1)) in scores.iter_mut().zip(c0.iter().zip(c1)) {
        let mut acc = *sum;
        acc += k[0] * s0.clamp(0.0, 1.0);
        acc += k[1] * s1.clamp(0.0, 1.0);
        *sum = acc;
    }
}

#[inline(always)]
fn add_three(scores: &mut [f32], c0: &[f32], c1: &[f32], c2: &[f32], k: [f32; 3]) {
    for ((sum, &s0), (&s1, &s2)) in scores.iter_mut().zip(c0).zip(c1.iter().zip(c2)) {
        let mut acc = *sum;
        acc += k[0] * s0.clamp(0.0, 1.0);
        acc += k[1] * s1.clamp(0.0, 1.0);
        acc += k[2] * s2.clamp(0.0, 1.0);
        *sum = acc;
    }
}

#[inline(always)]
fn add_four(scores: &mut [f32], c0: &[f32], c1: &[f32], c2: &[f32], c3: &[f32], k: [f32; 4]) {
    let pairs = c0.iter().zip(c1).zip(c2.iter().zip(c3));
    for (sum, ((&s0, &s1), (&s2, &s3))) in scores.iter_mut().zip(pairs) {
        let mut acc = *sum;
        acc += k[0] * s0.clamp(0.0, 1.0);
        acc += k[1] * s1.clamp(0.0, 1.0);
        acc += k[2] * s2.clamp(0.0, 1.0);
        acc += k[3] * s3.clamp(0.0, 1.0);
        *sum = acc;
    }
}
