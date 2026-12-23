//! The lane map: one worker's blocks by engine hash, as the event lane that owns the worker
//! keeps them for the chain index, and the place a block lives ([`BlockRef`]).
//!
//! Parallel `keys: Box<[u64]>` (`0` = vacant; `zero` holds `mixed == 0`) and `vals` packing
//! `(run, offset)` into `u32` (widening to `BlockRef` past compact bounds), linear probing,
//! doubling at 3/4 load, backward-shift deletion, and prefetching in batches.

use std::collections::hash_map::Entry as HashMapEntry;

use rustc_hash::FxHashMap;

use crate::{block::SequenceHash, keyed, prefetch::prefetch_read};

/// Where one of a worker's blocks lives: the run and the offset of the block within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockRef {
    pub run: u32,
    pub offset: u32,
}

/// Split- and append-invariant bucket key for a worker's twinned places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TwinKey {
    pub(crate) pos: u32,
    pub(crate) content: u64,
    pub(crate) engine: u64,
}

enum Bucket {
    One(BlockRef, u32),
    Many(Vec<(BlockRef, u32)>),
}

impl Bucket {
    fn bump(&mut self, target: BlockRef) -> bool {
        match self {
            Self::One(p, c) if *p == target => *c += 1,
            Self::Many(v) => match v.iter_mut().find(|(p, _)| *p == target) {
                Some((_, c)) => *c += 1,
                None => return false,
            },
            Self::One(..) => return false,
        }
        true
    }

    fn push(&mut self, target: BlockRef) {
        match self {
            Self::One(place, count) => *self = Self::Many(vec![(*place, *count), (target, 1)]),
            Self::Many(entries) => entries.push((target, 1)),
        }
    }

    fn take(&mut self, target: BlockRef) -> Option<bool> {
        match self {
            Self::One(place, count) if *place == target => {
                *count -= 1;
                Some(*count == 0)
            }
            Self::One(..) => None,
            Self::Many(entries) => {
                let idx = entries.iter().position(|(p, _)| *p == target)?;
                if entries[idx].1 > 1 {
                    entries[idx].1 -= 1;
                } else {
                    entries.swap_remove(idx);
                    if entries.len() == 1 {
                        *self = Self::One(entries[0].0, entries[0].1);
                    }
                }
                Some(false)
            }
        }
    }

    fn refresh(&mut self, resolve_ref: &impl Fn(BlockRef) -> Option<BlockRef>) -> bool {
        let step = |p: &mut BlockRef| {
            resolve_ref(*p).is_some_and(|r| {
                *p = r;
                true
            })
        };
        match self {
            Self::One(p, _) => step(p),
            Self::Many(v) => {
                v.retain_mut(|(p, _)| step(p));
                if v.len() == 1 {
                    *self = Self::One(v[0].0, v[0].1);
                    return true;
                }
                !v.is_empty()
            }
        }
    }
}

type TwinBuckets = FxHashMap<TwinKey, Bucket>;

const MIN_SLOTS: usize = 16;
const AHEAD: usize = 8;
const OFFSET_BITS: u32 = 12;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;

enum Vals {
    Compact(Box<[u32]>),
    Wide(Box<[BlockRef]>),
}

trait Val: Copy + Eq {
    fn unpack(self) -> BlockRef;
    fn step(self, i: u32) -> Self;
}

impl Val for u32 {
    fn unpack(self) -> BlockRef {
        let (run, offset) = (self >> OFFSET_BITS, self & OFFSET_MASK);
        BlockRef { run, offset }
    }
    fn step(self, i: u32) -> Self {
        self + i
    }
}

impl Val for BlockRef {
    fn unpack(self) -> BlockRef {
        self
    }
    fn step(self, i: u32) -> Self {
        let (run, offset) = (self.run, self.offset + i);
        BlockRef { run, offset }
    }
}

type Slots<'a, V> = (&'a mut [u64], &'a mut [V]);
type State<'a> = (&'a mut Option<BlockRef>, &'a mut usize, u32, u64);

#[cold]
#[inline(never)]
fn cold<R>(f: impl FnOnce() -> R) -> R {
    f()
}

fn fits_compact(run: u32, offset: u64) -> bool {
    ((u64::from(run) >> (32 - OFFSET_BITS)) | (offset >> OFFSET_BITS)) == 0
}

const fn pack_ref(at: BlockRef) -> u32 {
    (at.run << OFFSET_BITS) + at.offset
}

/// One worker's blocks by engine hash: where each lives in the chain index.
pub struct ChainBlockMap {
    /// Mixed words ([`Self::mixed`]), `0` when vacant; the mix is a bijection, so [`Self::key`]
    /// recovers keys and only the key in `zero` mixes to `0`.
    keys: Box<[u64]>,
    vals: Vals,
    zero: Option<BlockRef>,
    len: usize,
    shift: u32,
    /// Drawn once for each map and mixed into every key ([`Self::mixed`]), so the home slot of a
    /// key does not follow from the key alone.
    key_xor: u64,
    /// `None` while every held place has one engine hash (no heap allocation on the common path).
    twins: Option<Box<TwinBuckets>>,
}

impl Default for ChainBlockMap {
    fn default() -> Self {
        Self {
            keys: Box::default(),
            vals: Vals::Compact(Box::default()),
            zero: None,
            len: 0,
            shift: 64,
            key_xor: keyed::drawn_word(),
            twins: None,
        }
    }
}

struct LenGuard<'a> {
    slot: &'a mut usize,
    len: usize,
}

impl Drop for LenGuard<'_> {
    fn drop(&mut self) {
        *self.slot = self.len;
    }
}

impl ChainBlockMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Entries held.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Slots allocated (12 bytes compact, 16 bytes wide).
    pub fn capacity(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub(crate) fn has_twins(&self) -> bool {
        self.twins.is_some()
    }

    /// Count an extra engine hash for `at`.
    pub(crate) fn add_twin(
        &mut self,
        at: BlockRef,
        resolve_place: impl Fn(BlockRef) -> Option<(BlockRef, TwinKey)>,
        resolve_ref: impl Fn(BlockRef) -> Option<BlockRef>,
    ) {
        let Some((mut canonical, key)) = resolve_place(at) else {
            return;
        };
        let buckets = self.twins.get_or_insert_with(Box::default);
        let HashMapEntry::Occupied(mut entry) = buckets.entry(key) else {
            buckets.insert(key, Bucket::One(canonical, 1));
            return;
        };
        let bucket = entry.get_mut();
        loop {
            if bucket.bump(canonical) {
                return;
            }
            if !bucket.refresh(&resolve_ref) {
                *bucket = Bucket::One(canonical, 1);
                return;
            }
            if bucket.bump(canonical) {
                return;
            }
            let Some(after) = resolve_ref(canonical) else {
                return;
            };
            if after == canonical {
                bucket.push(canonical);
                return;
            }
            canonical = after;
        }
    }

    /// Drop one engine hash for `at`; returns `Some(canonical)` when it was its last name.
    pub(crate) fn release_name(
        &mut self,
        at: BlockRef,
        resolve_place: impl Fn(BlockRef) -> Option<(BlockRef, TwinKey)>,
        resolve_ref: impl Fn(BlockRef) -> Option<BlockRef>,
    ) -> Option<BlockRef> {
        let Some(buckets) = self.twins.as_mut() else {
            return resolve_ref(at);
        };
        let (mut canonical, key) = resolve_place(at)?;
        let HashMapEntry::Occupied(mut entry) = buckets.entry(key) else {
            return Some(canonical);
        };
        let result = loop {
            let bucket = entry.get_mut();
            let taken = match bucket.take(canonical) {
                Some(empty) => Some(empty),
                None if !bucket.refresh(&resolve_ref) => {
                    entry.remove();
                    break Some(canonical);
                }
                None => bucket.take(canonical),
            };
            if let Some(empty) = taken {
                if empty {
                    entry.remove();
                }
                break None;
            }
            let Some(after) = resolve_ref(canonical) else {
                break None;
            };
            if after == canonical {
                break Some(canonical);
            }
            canonical = after;
        };
        if buckets.is_empty() {
            self.twins = None;
        }
        result
    }

    #[cfg(test)]
    pub(crate) fn twin_bucket_counts(&self) -> (usize, usize) {
        let Some(buckets) = self.twins.as_ref() else {
            return (0, 0);
        };
        let (mut one, mut many) = (0, 0);
        for bucket in buckets.values() {
            match bucket {
                Bucket::One(..) => one += 1,
                Bucket::Many(..) => many += 1,
            }
        }
        (one, many)
    }

    #[inline]
    fn mixed(&self, key: u64) -> u64 {
        keyed::finalize(key ^ self.key_xor)
    }

    #[inline]
    fn key(&self, mixed: u64) -> u64 {
        keyed::unfinalize(mixed) ^ self.key_xor
    }

    #[cfg(test)]
    #[inline]
    fn home(&self, mixed: u64) -> usize {
        (mixed >> self.shift) as usize
    }

    #[cfg(test)]
    #[inline]
    fn mask(&self) -> usize {
        self.keys.len() - 1
    }

    #[cfg(test)]
    #[inline]
    fn probe(&self, key: u64) -> Result<usize, usize> {
        Self::probe_keys(&self.keys, self.shift, self.mixed(key))
    }

    /// Requires `mixed != 0`: `0` marks a vacant slot (that key lives in `zero`).
    #[inline]
    fn probe_keys(keys: &[u64], shift: u32, mixed: u64) -> Result<usize, usize> {
        debug_assert_ne!(mixed, 0, "the key that mixes to 0 lives in `zero`");
        let mask = keys.len() - 1;
        let mut index = (mixed >> shift) as usize & mask;
        loop {
            let key = keys[index];
            if key == 0 {
                return Err(index);
            }
            if key == mixed {
                return Ok(index);
            }
            index = (index + 1) & mask;
        }
    }

    pub fn contains_key(&self, key: SequenceHash) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    pub fn get(&self, key: SequenceHash) -> Option<BlockRef> {
        if self.len == 0 {
            return None;
        }
        match self.mixed(key.0) {
            0 => self.zero,
            mixed => Some(self.val_at(Self::probe_keys(&self.keys, self.shift, mixed).ok()?)),
        }
    }

    fn val_at(&self, index: usize) -> BlockRef {
        match &self.vals {
            Vals::Compact(vals) => vals[index].unpack(),
            Vals::Wide(vals) => vals[index],
        }
    }

    #[cold]
    #[inline(never)]
    fn widen(&mut self) {
        if let Vals::Compact(old) = &self.vals {
            self.vals = Vals::Wide(old.iter().map(|&p| p.unpack()).collect());
        }
    }

    fn reserve(&mut self, additional: usize) {
        let needed = self.len + additional;
        if needed * 4 <= self.keys.len() * 3 {
            return;
        }
        self.grow(needed);
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, needed: usize) {
        let mut capacity = self.keys.len().max(MIN_SLOTS);
        while needed * 4 > capacity * 3 {
            capacity *= 2;
        }
        let old_k = std::mem::replace(&mut self.keys, vec![0; capacity].into_boxed_slice());
        self.shift = 64 - capacity.trailing_zeros();
        match &mut self.vals {
            Vals::Compact(v) => Self::rehash(&old_k, v, 0, &mut self.keys, self.shift),
            Vals::Wide(v) => Self::rehash(&old_k, v, 0u32.unpack(), &mut self.keys, self.shift),
        }
    }

    fn rehash<V: Copy>(old_k: &[u64], vals: &mut Box<[V]>, blank: V, keys: &mut [u64], shift: u32) {
        let old_v = std::mem::replace(vals, vec![blank; keys.len()].into_boxed_slice());
        let mask = keys.len() - 1;
        for (&key, &val) in old_k.iter().zip(&old_v).filter(|&(&k, _)| k != 0) {
            let mut index = (key >> shift) as usize & mask;
            while keys[index] != 0 {
                index = (index + 1) & mask;
            }
            keys[index] = key;
            vals[index] = val;
        }
    }

    /// Insert or replace; the previous location when the key was present.
    #[inline]
    pub fn insert(&mut self, key: SequenceHash, at: BlockRef) -> Option<BlockRef> {
        if !fits_compact(at.run, u64::from(at.offset)) {
            self.widen();
        }
        self.reserve(1);
        let mixed = self.mixed(key.0);
        if mixed == 0 {
            self.len += usize::from(self.zero.is_none());
            return self.zero.replace(at);
        }
        let (k, s, n) = (&mut self.keys, self.shift, &mut self.len);
        match &mut self.vals {
            Vals::Compact(v) => {
                Self::put(k, &mut v[..k.len()], s, mixed, pack_ref(at), n).map(Val::unpack)
            }
            Vals::Wide(v) => cold(|| Self::put(k, &mut v[..k.len()], s, mixed, at, n)),
        }
    }

    /// Requires `m != 0`: `0` marks a vacant slot (that key lives in `zero`).
    #[inline(always)]
    fn put<V: Copy>(k: &mut [u64], v: &mut [V], s: u32, m: u64, x: V, n: &mut usize) -> Option<V> {
        debug_assert_ne!(m, 0, "the key that mixes to 0 lives in `zero`");
        match Self::probe_keys(k, s, m) {
            Ok(i) => Some(std::mem::replace(&mut v[i], x)),
            Err(empty) => {
                k[empty] = m;
                v[empty] = x;
                *n += 1;
                None
            }
        }
    }

    /// Remove `key`; its location when it was present.
    #[inline]
    pub fn remove(&mut self, key: SequenceHash) -> Option<BlockRef> {
        if self.len == 0 {
            return None;
        }
        let mixed = self.mixed(key.0);
        if mixed == 0 {
            return self.zero.take().inspect(|_| self.len -= 1);
        }
        let hole = Self::probe_keys(&self.keys, self.shift, mixed).ok()?;
        self.len -= 1;
        let (k, s) = (&mut self.keys, self.shift);
        match &mut self.vals {
            Vals::Compact(v) => Some(Self::remove_at(k, &mut v[..k.len()], s, hole).unpack()),
            Vals::Wide(v) => Some(cold(|| Self::remove_at(k, &mut v[..k.len()], s, hole))),
        }
    }

    /// Vacate `hole` with backward-shift deletion; the caller updates `len`.
    #[inline(always)]
    fn remove_at<V: Copy>(keys: &mut [u64], vals: &mut [V], shift: u32, mut hole: usize) -> V {
        let removed = vals[hole];
        // Backward-shift deletion: pull later entries of the probe run into the hole whenever
        // the hole lies between their home slot and their current slot.
        let mask = keys.len() - 1;
        let first = (hole + 1) & mask;
        let first_key = keys[first];
        if first_key == 0 {
            keys[hole] = 0;
            return removed;
        }
        if (first_key >> shift) as usize != first {
            keys[hole] = first_key;
            vals[hole] = vals[first];
            hole = first;
        }
        let mut next = first;
        loop {
            next = (next + 1) & mask;
            let key = keys[next];
            if key == 0 {
                break;
            }
            let home = (key >> shift) as usize;
            if (next.wrapping_sub(home) & mask) >= (next.wrapping_sub(hole) & mask) {
                keys[hole] = key;
                vals[hole] = vals[next];
                hole = next;
            }
        }
        keys[hole] = 0;
        removed
    }

    #[inline(always)]
    fn mix_prefetch<V>(k: &[u64], v: &[V], shift: u32, xor: u64, key: u64) -> u64 {
        let mixed = keyed::finalize(key ^ xor);
        let home = (mixed >> shift) as usize;
        prefetch_read(&k[home]);
        prefetch_read(&v[home]);
        mixed
    }

    pub(crate) fn remove_all(&mut self, keys: &[SequenceHash], on_removed: impl FnMut(BlockRef)) {
        if self.len == 0 {
            return;
        }
        let k = &mut self.keys;
        let st = (&mut self.zero, &mut self.len, self.shift, self.key_xor);
        match &mut self.vals {
            Vals::Compact(v) => Self::remove_all_in((k, v), st, keys, on_removed),
            Vals::Wide(v) => cold(|| Self::remove_all_in((k, v), st, keys, on_removed)),
        }
    }

    #[inline(always)]
    fn remove_all_in<V: Val>(
        (k, vals): Slots<'_, V>,
        (zero, len, s, xor): State<'_>,
        keys: &[SequenceHash],
        mut on_removed: impl FnMut(BlockRef),
    ) {
        let v = &mut vals[..k.len()];
        let mut ring = [0u64; AHEAD];
        for (index, key) in keys.iter().take(AHEAD).enumerate() {
            ring[index] = Self::mix_prefetch(k, v, s, xor, key.0);
        }
        let mut guard = LenGuard {
            len: *len,
            slot: len,
        };
        for index in 0..keys.len() {
            let pos = index % AHEAD;
            let mixed = ring[pos];
            if let Some(next) = keys.get(index + AHEAD) {
                ring[pos] = Self::mix_prefetch(k, v, s, xor, next.0);
            }
            if let Some(at) = if mixed == 0 {
                zero.take()
            } else {
                Self::probe_keys(k, s, mixed)
                    .ok()
                    .map(|h| Self::remove_at(k, v, s, h).unpack())
            } {
                guard.len -= 1;
                on_removed(at);
                if guard.len == 0 {
                    break;
                }
            }
        }
    }

    /// A changed `BlockRef` need not be a move (a split forwards places), so the caller filters
    /// with `forwards_to`; `on_placed` sees `(index, old, new)` for absent and moved keys.
    pub(crate) fn insert_run(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash>,
        first: BlockRef,
        on_placed: impl FnMut(usize, Option<BlockRef>, BlockRef),
    ) {
        let count = keys.len();
        if count == 0 {
            return;
        }
        if !fits_compact(first.run, u64::from(first.offset) + (count - 1) as u64) {
            self.widen();
        }
        self.reserve(count);
        let k = &mut self.keys;
        let st = (&mut self.zero, &mut self.len, self.shift, self.key_xor);
        match &mut self.vals {
            Vals::Compact(v) => Self::insert_run_in((k, v), st, keys, pack_ref(first), on_placed),
            Vals::Wide(v) => cold(|| Self::insert_run_in((k, v), st, keys, first, on_placed)),
        }
    }

    #[inline(always)]
    fn insert_run_in<V: Val>(
        (k, vals): Slots<'_, V>,
        (zero, len, s, xor): State<'_>,
        mut ahead: impl ExactSizeIterator<Item = SequenceHash>,
        base: V,
        mut on_placed: impl FnMut(usize, Option<BlockRef>, BlockRef),
    ) {
        let count = ahead.len();
        let v = &mut vals[..k.len()];
        let mut ring = [0u64; AHEAD];
        for (index, key) in ahead.by_ref().take(AHEAD).enumerate() {
            ring[index] = Self::mix_prefetch(k, v, s, xor, key.0);
        }
        let mut guard = LenGuard {
            len: *len,
            slot: len,
        };
        for index in 0..count {
            let pos = index % AHEAD;
            let mixed = ring[pos];
            if let Some(next) = ahead.next() {
                ring[pos] = Self::mix_prefetch(k, v, s, xor, next.0);
            }
            let val = base.step(index as u32);
            if mixed == 0 {
                let at = val.unpack();
                match zero.replace(at) {
                    None => {
                        guard.len += 1;
                        on_placed(index, None, at);
                    }
                    Some(old) if old != at => on_placed(index, Some(old), at),
                    Some(_) => {}
                }
            } else {
                match Self::put(k, v, s, mixed, val, &mut guard.len) {
                    None => on_placed(index, None, val.unpack()),
                    Some(old) if old != val => on_placed(index, Some(old.unpack()), val.unpack()),
                    Some(_) => {}
                }
            }
        }
    }

    /// Every entry, in table order.
    pub fn iter(&self) -> impl Iterator<Item = (SequenceHash, BlockRef)> + '_ {
        let slot = self.keys.iter().enumerate().filter(|&(_, &k)| k != 0);
        self.zero
            .into_iter()
            .map(|v| (0u64, v))
            .chain(slot.map(|(i, &k)| (k, self.val_at(i))))
            .map(|(k, v)| (SequenceHash(self.key(k)), v))
    }

    pub(crate) fn places(&self) -> impl Iterator<Item = BlockRef> + '_ {
        self.iter().map(|(_, v)| v)
    }
}

impl IntoIterator for ChainBlockMap {
    type Item = (SequenceHash, BlockRef);
    type IntoIter = std::vec::IntoIter<(SequenceHash, BlockRef)>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter().collect::<Vec<_>>().into_iter()
    }
}

impl std::fmt::Debug for ChainBlockMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChainBlockMap")
            .field("len", &self.len)
            .field("slots", &self.keys.len())
            .finish()
    }
}

#[cfg(test)]
#[path = "../tests/unit/lane_map/tests.rs"]
mod tests;
