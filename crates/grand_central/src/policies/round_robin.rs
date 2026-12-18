//! A lent pool word belongs to one list and is shared by `pick_alone` and `draw_first`.

use std::{
    hash::Hasher,
    sync::atomic::{AtomicU64, Ordering},
};

use rustc_hash::FxHasher;

use crate::{
    document::spec::ProfileSpec,
    engine::{
        decision::{Targets, MAX_TARGETS},
        framework::{Picker, PoolWord, TieBand, DRAW_BOUND},
        view::{Candidate, ModelFingerprint, PoolFacts, RequestFacts},
    },
    policies::standard_filters,
    stages::{
        lifecycle::Lifecycle,
        pickers::{push_drawn, push_turn},
    },
    Draw,
};

pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec![],
        pick: "round-robin".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// Whole decisions key survivor rotations by worker ID and DP rank in list order so
/// sets differing only in which ranks survived can rotate independently.
/// A fixed table of 512 buckets needs no locks or allocation on the pick path.
/// A new set claims an empty word when possible. Only a full bucket evicts a set, which
/// draws a fresh start when it returns. Cycling through more than eight sets in one bucket
/// can force a fresh start on every visit.
/// Two sets racing for a word may take one position from each other's rotation.
#[derive(Debug)]
pub struct RoundRobin {
    buckets: Box<[RotationBucket]>,
    /// Shared counter for starting positions and, in full buckets, eviction slots.
    claims: AtomicU64,
}

/// One cache line. A set occupies the word matching its tag.
#[derive(Debug)]
#[repr(align(64))]
struct RotationBucket {
    ways: [AtomicU64; WAYS],
}

const WAYS: usize = 8;

/// The mixed key's top bits select the bucket and the next 31 form the tag.
const BUCKET_BITS: u32 = 9;

const ROTATION_BUCKETS: usize = 1 << BUCKET_BITS;

/// An odd multiplier spreads sets across buckets even when only a row's DP rank differs.
const KEY_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// A word no set has claimed: its tag has bit 31 set, which no key's tag has.
const EMPTY_SLOT: u64 = u64::MAX;

/// The tag sits above the next position. A carry into the tag forces a fresh start
/// on the set's next claim.
const POSITION_BITS: u32 = 32;

const POSITION_MASK: u64 = (1 << POSITION_BITS) - 1;

impl Default for RotationBucket {
    fn default() -> Self {
        Self {
            ways: [const { AtomicU64::new(EMPTY_SLOT) }; WAYS],
        }
    }
}

impl Default for RoundRobin {
    fn default() -> Self {
        Self::new()
    }
}

impl RoundRobin {
    pub fn new() -> Self {
        Self {
            buckets: (0..ROTATION_BUCKETS)
                .map(|_| RotationBucket::default())
                .collect(),
            claims: AtomicU64::new(0),
        }
    }

    pub(crate) fn set_key(candidates: &[Candidate], kept: &[u32]) -> u64 {
        Self::key_of(kept.iter().map(|&i| &candidates[i as usize]))
    }

    /// The list caches this whole-list [`Self::set_key`] once. When every row passes,
    /// [`Picker::pick_among`] can reuse it without reading rows.
    #[cfg(feature = "in-process")]
    pub(crate) fn whole_key(rows: &[Candidate]) -> u64 {
        Self::key_of(rows.iter())
    }

    pub(crate) const KEY_OF_NONE: u64 = 0xcbf2_9ce4_8422_2325;

    /// Mixing rank into the ID's high bits keeps [`Self::key_with`] to one multiply per row.
    #[inline(always)]
    pub(crate) fn name_of(row: &Candidate) -> u64 {
        row.id.0 ^ (u64::from(row.dp_rank) << 48)
    }

    /// For lists the engine tracks, whole decisions and in-process passes must fold each
    /// survivor's [`Self::name_of`] in list order from [`Self::KEY_OF_NONE`] to share a rotation.
    #[inline(always)]
    pub(crate) fn key_with(key: u64, name: u64) -> u64 {
        (key ^ name).wrapping_mul(0x0000_0100_0000_01b3)
    }

    #[inline(always)]
    fn key_of<'a>(rows: impl Iterator<Item = &'a Candidate>) -> u64 {
        rows.fold(Self::KEY_OF_NONE, |key, row| {
            Self::key_with(key, Self::name_of(row))
        })
    }

    fn bucket_of(key: u64) -> (usize, u64) {
        let mixed = key.wrapping_mul(KEY_MIX);
        let bucket = (mixed >> (64 - BUCKET_BITS)) as usize;
        let tag = (mixed >> (64 - BUCKET_BITS - 31)) & 0x7FFF_FFFF;
        (bucket, tag << POSITION_BITS)
    }

    /// The SplitMix64 finalizer spreads new sets and repeated claims after eviction across
    /// rows. With one multiply, a claim cycle sharing a factor with the row count can
    /// leave rows unvisited.
    fn start_of(claim: u64) -> u64 {
        let mut z = claim.wrapping_add(KEY_MIX);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) >> 32
    }

    /// Without a lent [`PoolFacts::word`], the key identifies a list without reading rows.
    /// The host must keep one list per key until membership changes (see [`PoolFacts::reach`]).
    /// If alternating lists share a rotation, a row may always land on the turn of the
    /// only caller that refuses it. Supplying the model fingerprint on only some requests
    /// splits the pool into independent rotations by fingerprint and by name.
    fn pool_key(facts: &RequestFacts<'_>, pool: &PoolFacts<'_>, rows: usize) -> u64 {
        let mut key = FxHasher::default();
        if facts.model_fingerprint == ModelFingerprint::NONE {
            key.write(facts.model.as_bytes());
        } else {
            key.write_u64(facts.model_fingerprint.get());
        }
        key.write_u8(facts.phase as u8);
        key.write_u64(pool.membership_epoch);
        key.write_u64(pool.reach);
        key.write_usize(rows);
        key.finish()
    }

    fn advance(&self, key: u64) -> u64 {
        let (index, tag) = Self::bucket_of(key);
        let ways = &self.buckets[index].ways;
        loop {
            let mut empty = None;
            for way in ways {
                let word = way.load(Ordering::Relaxed);
                if word & !POSITION_MASK == tag {
                    return way.fetch_add(1, Ordering::Relaxed) & POSITION_MASK;
                }
                if word == EMPTY_SLOT && empty.is_none() {
                    empty = Some((way, word));
                }
            }
            // A failed claim means the word changed. Recheck the bucket for the set's tag.
            let claim = self.claims.fetch_add(1, Ordering::Relaxed);
            let start = Self::start_of(claim);
            let (way, word) = empty.unwrap_or_else(|| {
                let way = &ways[(claim as usize) % WAYS];
                (way, way.load(Ordering::Relaxed))
            });
            if way
                .compare_exchange(
                    word,
                    tag | ((start + 1) & POSITION_MASK),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return start;
            }
        }
    }
}

impl Lifecycle for RoundRobin {}

impl Picker for RoundRobin {
    fn name(&self) -> &'static str {
        "round-robin"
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

    fn takes_turns(&self) -> bool {
        true
    }

    /// On a nonempty pool, advance the word once and test one worker without a table lookup.
    /// Leave a refusal to the caller. Its pass rotates survivors via [`Self::pick_among`].
    /// If the caller also finds no worker, it must undo the turn before a full decision
    /// that draws pool turns. Otherwise the turn stands (see [`Picker::pick_alone`]).
    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        turn_alone_by(pool, keep)
    }

    fn pick_among(&self, set: u64, passed: usize) -> usize {
        self.advance(set) as usize % passed.max(1)
    }

    /// Without a lent word, use `pool_key`. With no refusals an uninterrupted cycle visits
    /// each row once. The full pass rotates survivors on a refused pick to avoid favoring
    /// the next row. Alternates follow a kept pick in cyclic order, up to [`DRAW_BOUND`] refusals.
    /// A nonzero attempt (even if the worker left) or a tried worker (even without a number)
    /// marks a retry. Retries rotate among untried survivors without taking a pool turn.
    fn draw_first(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
        _: &mut Draw,
    ) -> bool {
        let rows = candidates.len();
        if rows == 0 || facts.attempt != 0 || !facts.tried.is_empty() {
            return false;
        }
        let turn = match pool.word {
            Some(word) => word.fetch_add(1, Ordering::Relaxed),
            None => self.advance(Self::pool_key(facts, pool, rows)),
        };
        let pick = turn as usize % rows;
        if !keep(&candidates[pick]) {
            return false;
        }
        kept.push(pick as u32);
        let mut refused = 0;
        for step in 1..rows {
            if kept.len() == MAX_TARGETS || refused == DRAW_BOUND {
                break;
            }
            let row = (pick + step) % rows;
            if keep(&candidates[row]) {
                kept.push(row as u32);
            } else {
                refused += 1;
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
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        if kept.is_empty() {
            return;
        }
        let turn = self.advance(Self::set_key(candidates, kept)) as usize;
        push_turn(candidates, kept, turn, out);
    }
}

/// Advance `pool`'s rotation word once on a nonempty pool and test that single worker.
#[inline(always)]
pub(crate) fn turn_alone_by(
    pool: &PoolWord<'_>,
    mut keep: impl FnMut(usize) -> bool,
) -> Option<usize> {
    let rows = pool.rows;
    if rows == 0 {
        return None;
    }
    let turn = pool.word.fetch_add(1, Ordering::Relaxed) as usize % rows;
    keep(turn).then_some(turn)
}

#[cfg(test)]
#[path = "../../tests/unit/policies/round_robin/tests.rs"]
mod tests;
