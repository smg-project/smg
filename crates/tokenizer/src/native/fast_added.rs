//! Lead-byte prefilter and exact flat-table lookup for unstripped added tokens.

use std::{hash::BuildHasher, ops::Range};

use rustc_hash::FxBuildHasher;

use super::Added;

pub(super) const MAX_FAST_FIRST_BYTES: usize = 3;
/// Minimum byte length of an added token on the fast path so a second-byte filter always applies.
pub(super) const MIN_FAST_TOKEN_BYTES: usize = 2;
/// Consecutive failed candidates before handing the remaining slice to the automaton.
pub(super) const HANDOVER_MISS_LIMIT: u8 = 16;
/// Failed-candidate work budget divisor: failed hashing and probe comparisons are bounded by
/// `max(text.len() / 2, HANDOVER_WORK_FLOOR)` bytes once any prior work has failed (or one first
/// candidate of at most `2 * len` bytes), plus non-overlapping matched bytes (`<= 2 * text.len()`),
/// so a scan touches at most `3 * text.len()` bytes for `text.len() >= 64`.
pub(super) const HANDOVER_WORK_DIVISOR: usize = 2;
/// Minimum failed-candidate budget in bytes so short single-tag inputs finish a short probe chain.
pub(super) const HANDOVER_WORK_FLOOR: usize = 32;

/// Flat open-addressed table mapping exact token bytes to their first index in `AddedTokens::ids`.
pub(super) struct FlatTokenTable {
    bytes: Box<[u8]>,
    entries: Box<[(u32, u16, u16)]>,
    pub(super) buckets: Box<[u16]>,
}

impl FlatTokenTable {
    const EMPTY: u16 = u16::MAX;
    const MIN_BUCKETS: usize = 4;

    fn build(items: &[(&[u8], usize)]) -> Option<Self> {
        let total_bytes: usize = items.iter().map(|(token, _)| token.len()).sum();
        if items.len() >= usize::from(Self::EMPTY) || u32::try_from(total_bytes).is_err() {
            return None;
        }
        let capacity = (items.len() + items.len() / 2 + 1)
            .next_power_of_two()
            .max(Self::MIN_BUCKETS);
        let mut bytes = Vec::with_capacity(total_bytes);
        let mut entries = Vec::with_capacity(items.len());
        let mut buckets = vec![Self::EMPTY; capacity];
        'item: for &(token, index) in items {
            let mut slot = FxBuildHasher.hash_one(token) as usize & (capacity - 1);
            while buckets[slot] != Self::EMPTY {
                let (start, len, _) = entries[usize::from(buckets[slot])];
                if &bytes[start as usize..start as usize + usize::from(len)] == token {
                    continue 'item;
                }
                slot = (slot + 1) & (capacity - 1);
            }
            buckets[slot] = entries.len() as u16;
            let len = u16::try_from(token.len()).ok()?;
            let pattern = u16::try_from(index).ok()?;
            entries.push((bytes.len() as u32, len, pattern));
            bytes.extend_from_slice(token);
        }
        Some(Self {
            bytes: bytes.into(),
            entries: entries.into(),
            buckets: buckets.into(),
        })
    }

    #[inline(always)]
    fn get_bounded(
        &self,
        key: &[u8],
        start: usize,
        budget: usize,
        state: &mut FastState,
    ) -> Option<usize> {
        let len = key.len();
        if !state.begin_work(len, start, budget) {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut slot = FxBuildHasher.hash_one(key) as usize & mask;
        let mut failed = state.failed_work_bytes.saturating_add(len);
        loop {
            let bucket = self.buckets[slot];
            if bucket == Self::EMPTY {
                state.failed_work_bytes = failed;
                return None;
            }
            let (entry_start, entry_len, index) = self.entries[usize::from(bucket)];
            let same_len = usize::from(entry_len) == len;
            let step = if same_len { len } else { 1 };
            if failed > len && failed.saturating_add(step) > budget {
                state.failed_work_bytes = failed;
                state.at = start;
                state.handed_over = true;
                return None;
            }
            if same_len {
                let entry_start = entry_start as usize;
                if &self.bytes[entry_start..entry_start + len] == key {
                    state.failed_work_bytes = failed.saturating_sub(len);
                    return Some(usize::from(index));
                }
            }
            failed = failed.saturating_add(step);
            slot = (slot + 1) & mask;
        }
    }
}

pub(super) enum FastBucketKind {
    Single(Box<[u8]>, usize),
    /// Every token ends in one of the two closers and none holds either at bytes `1..len - 1`,
    /// so the first closer after a lead byte is the only end a match there can have.
    Closed(u8, u8, usize, FlatTokenTable),
}

pub(super) struct FastBucket(pub(super) [u64; 4], pub(super) FastBucketKind);

/// Lead-byte prefilter and exact lookup when every bucket is `Single` or internal-free `Closed`.
pub(super) struct FastAdded {
    pub(super) n_firsts: u8,
    pub(super) firsts: [u8; MAX_FAST_FIRST_BYTES],
    pub(super) buckets: Box<[FastBucket]>,
}

#[derive(Default)]
pub(super) struct FastState {
    pub(super) at: usize,
    close_pos: [usize; MAX_FAST_FIRST_BYTES],
    misses: u8,
    /// Cumulative bytes hashed or compared on failed candidates; never reset by matches.
    pub(super) failed_work_bytes: usize,
    pub(super) handed_over: bool,
}

impl FastState {
    #[inline(always)]
    fn begin_work(&mut self, len: usize, start: usize, budget: usize) -> bool {
        if self.failed_work_bytes > 0 && self.failed_work_bytes.saturating_add(len) > budget {
            self.at = start;
            self.handed_over = true;
            return false;
        }
        true
    }
}

fn sorted_unique(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes.sort_unstable();
    bytes.dedup();
    bytes
}

impl FastAdded {
    pub(super) fn of(tokens: &[Added]) -> Option<Self> {
        let ineligible = |token: &Added| {
            token.lstrip || token.rstrip || token.content.len() < MIN_FAST_TOKEN_BYTES
        };
        if tokens.is_empty() || tokens.iter().any(ineligible) {
            return None;
        }
        let first_list = sorted_unique(
            tokens
                .iter()
                .map(|token| token.content.as_bytes()[0])
                .collect(),
        );
        if first_list.len() > MAX_FAST_FIRST_BYTES {
            return None;
        }
        let firsts = std::array::from_fn(|index| *first_list.get(index).unwrap_or(&first_list[0]));
        let mut per_bucket: [Vec<(&[u8], usize)>; MAX_FAST_FIRST_BYTES] = Default::default();
        let mut seconds = [[0u64; 4]; MAX_FAST_FIRST_BYTES];
        for (index, token) in tokens.iter().enumerate() {
            let bytes = token.content.as_bytes();
            let bucket_index = first_list.iter().position(|&lead| lead == bytes[0])?;
            seconds[bucket_index][usize::from(bytes[1] >> 6)] |= 1u64 << (bytes[1] & 63);
            per_bucket[bucket_index].push((bytes, index));
        }
        let mut buckets = Vec::with_capacity(first_list.len());
        for (bucket_index, items) in per_bucket[..first_list.len()].iter().enumerate() {
            let kind = if items.iter().all(|(bytes, _)| *bytes == items[0].0) {
                FastBucketKind::Single(items[0].0.into(), items[0].1)
            } else {
                let closers = sorted_unique(
                    items
                        .iter()
                        .filter_map(|(bytes, _)| bytes.last().copied())
                        .collect(),
                );
                let (&[first_closer, _] | &[first_closer]) = closers.as_slice() else {
                    return None;
                };
                let second_closer = *closers.last()?;
                let is_closer = |&byte: &u8| byte == first_closer || byte == second_closer;
                if !items.iter().all(|(bytes, _)| {
                    bytes.last().is_some_and(is_closer)
                        && !bytes[1..bytes.len() - 1].iter().any(is_closer)
                }) {
                    return None;
                }
                let max_len = items.iter().map(|(bytes, _)| bytes.len()).max()?;
                FastBucketKind::Closed(
                    first_closer,
                    second_closer,
                    max_len,
                    FlatTokenTable::build(items)?,
                )
            };
            buckets.push(FastBucket(seconds[bucket_index], kind));
        }
        Some(Self {
            n_firsts: first_list.len() as u8,
            firsts,
            buckets: buckets.into(),
        })
    }

    pub(super) fn next_match(
        &self,
        text: &str,
        state: &mut FastState,
    ) -> Option<(Range<usize>, usize)> {
        let bytes = text.as_bytes();
        let work_budget = (bytes.len() / HANDOVER_WORK_DIVISOR).max(HANDOVER_WORK_FLOOR);
        let [first_a, first_b, first_c] = self.firsts;
        loop {
            let rest = bytes.get(state.at..)?;
            let start = state.at
                + match self.n_firsts {
                    1 => memchr::memchr(first_a, rest)?,
                    2 => memchr::memchr2(first_a, first_b, rest)?,
                    _ => memchr::memchr3(first_a, first_b, first_c, rest)?,
                };
            let lead = bytes[start];
            let bucket_index =
                usize::from(lead != first_a) + usize::from(lead != first_a && lead != first_b);
            let Some(&second) = bytes.get(start + 1) else {
                state.at = bytes.len();
                return None;
            };
            let FastBucket(seconds, kind) = &self.buckets[bucket_index];
            let mut matched = None;
            if (seconds[usize::from(second >> 6)] >> (second & 63)) & 1 != 0 {
                matched = match kind {
                    FastBucketKind::Single(token, index) => {
                        bytes.get(start..start + token.len()).and_then(|candidate| {
                            if !state.begin_work(token.len(), start, work_budget) {
                                return None;
                            }
                            if candidate == token.as_ref() {
                                Some((start..start + token.len(), *index))
                            } else {
                                state.failed_work_bytes += token.len();
                                None
                            }
                        })
                    }
                    FastBucketKind::Closed(first_closer, second_closer, max_len, table) => {
                        if state.close_pos[bucket_index] <= start {
                            let tail = &bytes[start + 1..];
                            let found = if first_closer == second_closer {
                                memchr::memchr(*first_closer, tail)
                            } else {
                                memchr::memchr2(*first_closer, *second_closer, tail)
                            };
                            state.close_pos[bucket_index] =
                                found.map_or(usize::MAX, |offset| start + 1 + offset);
                        }
                        let close_pos = state.close_pos[bucket_index];
                        (close_pos != usize::MAX && close_pos - start < *max_len)
                            .then(|| {
                                table
                                    .get_bounded(
                                        &bytes[start..=close_pos],
                                        start,
                                        work_budget,
                                        state,
                                    )
                                    .map(|index| (start..close_pos + 1, index))
                            })
                            .flatten()
                    }
                };
                if state.handed_over {
                    return None;
                }
            }
            if let Some((range, index)) = matched {
                state.at = range.end;
                state.misses = 0;
                return Some((range, index));
            }
            state.at = start + 1;
            state.misses = state.misses.saturating_add(1);
            if state.misses >= HANDOVER_MISS_LIMIT {
                state.handed_over = true;
                return None;
            }
        }
    }
}
