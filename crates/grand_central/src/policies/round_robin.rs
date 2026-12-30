#[cfg(test)]
use std::cell::Cell;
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
        view::{Candidate, MaskDigest, ModelFingerprint, PoolFacts, RequestFacts},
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

/// Two sets racing for a word may take one position from each other's rotation.
#[derive(Debug)]
pub struct RoundRobin {
    buckets: Box<[RotationBucket]>,
    claims: AtomicU64,
}

#[derive(Debug)]
#[repr(align(64))]
struct RotationBucket {
    ways: [AtomicU64; WAYS],
}

const WAYS: usize = 8;

/// The mixed key's top bits select the bucket and the next 31 form the tag.
const BUCKET_BITS: u32 = 9;

const ROTATION_BUCKETS: usize = 1 << BUCKET_BITS;

const KEY_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// A word no set has claimed: its tag has bit 31 set, which no key's tag has.
const EMPTY_SLOT: u64 = u64::MAX;

/// A carry from the position into the tag forces a fresh start on the set's next claim.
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

#[cfg(test)]
thread_local! {
    pub(crate) static SET_KEY_READS: Cell<u32> = const { Cell::new(0) };
    pub(crate) static FORCE_COMMIT_LOSSES: Cell<u32> = const { Cell::new(0) };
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
        Self::key_of(kept.iter().filter_map(|&i| candidates.get(i as usize)))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn snapshot_whole_key(rows: &[Candidate]) -> u64 {
        rows.iter().fold(Self::KEY_OF_NONE, |key, row| {
            Self::key_with(key, Self::name_of(row))
        })
    }

    pub(crate) const KEY_OF_NONE: u64 = 0xcbf2_9ce4_8422_2325;

    #[inline(always)]
    pub(crate) fn name_of(row: &Candidate) -> u64 {
        MaskDigest::member_key(row.id, row.dp_rank)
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
            #[cfg(test)]
            SET_KEY_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
            Self::key_with(key, Self::name_of(row))
        })
    }

    fn bucket_of(key: u64) -> (usize, u64) {
        let mixed = key.wrapping_mul(KEY_MIX);
        let bucket = (mixed >> (64 - BUCKET_BITS)) as usize;
        let tag = (mixed >> (64 - BUCKET_BITS - 31)) & 0x7FFF_FFFF;
        (bucket, tag << POSITION_BITS)
    }

    /// One multiply is not enough: a claim cycle sharing a factor with the row count can leave rows
    /// unvisited.
    fn start_of(claim: u64) -> u64 {
        let mut z = claim.wrapping_add(KEY_MIX);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) >> 32
    }

    /// Without a lent word the host must keep one list per key until membership changes; if
    /// alternating lists share a rotation, a row may always land on the one caller that refuses it.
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

    pub(crate) fn advance(&self, key: u64) -> u64 {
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

    /// Wait-free advances `key`'s rotation cursor by `step` when its slot is present.
    pub(crate) fn advance_by(&self, key: u64, step: u64) {
        let (index, tag) = Self::bucket_of(key);
        for way in &self.buckets[index].ways {
            let word = way.load(Ordering::Relaxed);
            if word & !POSITION_MASK == tag {
                let _ = way.fetch_add(step & POSITION_MASK, Ordering::Relaxed);
                return;
            }
        }
    }

    /// Reads `key`'s rotation cursor, seeding an empty slot without advancing it.
    pub(crate) fn peek(&self, key: u64) -> u64 {
        let (index, tag) = Self::bucket_of(key);
        let ways = &self.buckets[index].ways;
        loop {
            let mut empty = None;
            for way in ways {
                let word = way.load(Ordering::Relaxed);
                if word & !POSITION_MASK == tag {
                    return word & POSITION_MASK;
                }
                if word == EMPTY_SLOT && empty.is_none() {
                    empty = Some((way, word));
                }
            }
            let claim = self.claims.fetch_add(1, Ordering::Relaxed);
            let start = Self::start_of(claim) & POSITION_MASK;
            let (way, word) = empty.unwrap_or_else(|| {
                let way = &ways[(claim as usize) % WAYS];
                (way, way.load(Ordering::Relaxed))
            });
            if way
                .compare_exchange(word, tag | start, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return start;
            }
        }
    }

    /// Advances `key`'s rotation cursor by `step` when it still stands at `expected`.
    pub(crate) fn commit_step(&self, key: u64, expected: u64, step: u64) -> bool {
        #[cfg(test)]
        if FORCE_COMMIT_LOSSES.with(|left| {
            let n = left.get();
            if n > 0 {
                left.set(n - 1);
                true
            } else {
                false
            }
        }) {
            return false;
        }
        let (index, tag) = Self::bucket_of(key);
        let expected_word = tag | (expected & POSITION_MASK);
        let next_word = tag | (expected.wrapping_add(step) & POSITION_MASK);
        for way in &self.buckets[index].ways {
            if way.load(Ordering::Relaxed) == expected_word {
                return way
                    .compare_exchange(
                        expected_word,
                        next_word,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok();
            }
        }
        false
    }

    /// Atomically reads `key`'s cursor, runs `next(cur) -> (value, step)`, and advances by `step`
    /// so bounded draws and fallback scans share one rotation cursor.
    pub(crate) fn advance_to<T>(&self, key: u64, next: impl Fn(u64) -> (T, u64)) -> T {
        let (index, tag) = Self::bucket_of(key);
        let ways = &self.buckets[index].ways;
        loop {
            let mut empty = None;
            for way in ways {
                let mut word = way.load(Ordering::Relaxed);
                while word & !POSITION_MASK == tag {
                    let cur = word & POSITION_MASK;
                    let (value, step) = next(cur);
                    match way.compare_exchange_weak(
                        word,
                        tag | (cur.wrapping_add(step) & POSITION_MASK),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => return value,
                        Err(actual) => word = actual,
                    }
                }
                if word == EMPTY_SLOT && empty.is_none() {
                    empty = Some((way, word));
                }
            }
            let claim = self.claims.fetch_add(1, Ordering::Relaxed);
            let start = Self::start_of(claim);
            let (value, step) = next(start);
            let (way, word) = empty.unwrap_or_else(|| {
                let way = &ways[(claim as usize) % WAYS];
                (way, way.load(Ordering::Relaxed))
            });
            if way
                .compare_exchange(
                    word,
                    tag | (start.wrapping_add(step) & POSITION_MASK),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return value;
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

    /// If the caller also finds no worker, it must undo the turn before a full decision that draws
    /// pool turns.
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

    /// A nonzero attempt (even if the worker left) or a tried worker marks a retry; retries rotate
    /// among untried survivors without taking a pool turn.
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
