//! The lane map: one worker's blocks by engine hash, as the event lane that owns the worker
//! keeps them for the chain index, and the place a block lives ([`BlockRef`]).
//!
//! Parallel `keys: Box<[u64]>` (`0` = vacant; `zero` holds `mixed == 0`) and `vals` packing
//! `(run, offset)` into `u32` (`u64` with non-zero generation, wide past compact bounds), linear
//! probing, doubling at 3/4 load, backward-shift deletion, and prefetching in batches.

use crate::{block::SequenceHash, keyed, prefetch::prefetch_read};

/// Where one of a worker's blocks lives: the run and the offset of the block within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockRef {
    pub run: u32,
    pub offset: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrackedRef {
    pub(crate) at: BlockRef,
    pub(crate) generation: u32,
}

const MIN_SLOTS: usize = 16;
const AHEAD: usize = 8;
const OFFSET_BITS: u32 = 12;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;

enum Vals {
    Compact(Box<[u32]>),
    CompactGen(Box<[u64]>),
    Wide(Box<[TrackedRef]>),
}

trait Val: Copy + Eq {
    fn unpack(self) -> TrackedRef;
    fn step(self, i: u32) -> Self;
}

impl Val for u32 {
    fn unpack(self) -> TrackedRef {
        let (run, offset) = (self >> OFFSET_BITS, self & OFFSET_MASK);
        TrackedRef {
            at: BlockRef { run, offset },
            generation: 0,
        }
    }
    fn step(self, i: u32) -> Self {
        self + i
    }
}

impl Val for u64 {
    fn unpack(self) -> TrackedRef {
        let low = self as u32;
        TrackedRef {
            at: BlockRef {
                run: low >> OFFSET_BITS,
                offset: low & OFFSET_MASK,
            },
            generation: (self >> 32) as u32,
        }
    }
    fn step(self, i: u32) -> Self {
        self + u64::from(i)
    }
}

impl Val for TrackedRef {
    fn unpack(self) -> TrackedRef {
        self
    }
    fn step(self, i: u32) -> Self {
        Self {
            at: BlockRef {
                run: self.at.run,
                offset: self.at.offset + i,
            },
            generation: self.generation,
        }
    }
}

type Slots<'a, V> = (&'a mut [u64], &'a mut [V]);
type State<'a> = (&'a mut Option<TrackedRef>, &'a mut usize, u32, u64);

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

fn pack_gen(entry: TrackedRef) -> u64 {
    (u64::from(entry.generation) << 32) + u64::from(pack_ref(entry.at))
}

#[cold]
#[inline(never)]
fn widen_gen(old: &[u32]) -> Vals {
    Vals::CompactGen(old.iter().map(|&p| u64::from(p)).collect())
}

/// One worker's blocks by engine hash: where each lives in the chain index.
pub struct ChainBlockMap {
    /// Mixed words ([`Self::mixed`]), `0` when vacant; the mix is a bijection, so [`Self::key`]
    /// recovers keys and only the key in `zero` mixes to `0`.
    keys: Box<[u64]>,
    vals: Vals,
    zero: Option<TrackedRef>,
    len: usize,
    shift: u32,
    stale_parent_seen: bool,
    /// Drawn once for each map and mixed into every key ([`Self::mixed`]), so the home slot of a
    /// key does not follow from the key alone.
    key_xor: u64,
}

impl Default for ChainBlockMap {
    fn default() -> Self {
        Self {
            keys: Box::default(),
            vals: Vals::Compact(Box::default()),
            zero: None,
            len: 0,
            shift: 64,
            stale_parent_seen: false,
            key_xor: keyed::drawn_word(),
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

    /// Slots allocated (12 bytes compact, 16 with generations, 20 wide).
    pub fn capacity(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub(crate) fn mark_stale_parent(&mut self) {
        self.stale_parent_seen = true;
    }

    #[inline]
    pub(crate) fn saw_stale_parent(&self) -> bool {
        self.stale_parent_seen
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
        self.get_tracked(key).map(|entry| entry.at)
    }

    #[inline]
    pub(crate) fn get_tracked(&self, key: SequenceHash) -> Option<TrackedRef> {
        if self.len == 0 {
            return None;
        }
        match self.mixed(key.0) {
            0 => self.zero,
            mixed => Some(self.val_at(Self::probe_keys(&self.keys, self.shift, mixed).ok()?)),
        }
    }

    fn val_at(&self, index: usize) -> TrackedRef {
        match &self.vals {
            Vals::Compact(vals) => vals[index].unpack(),
            Vals::CompactGen(vals) => vals[index].unpack(),
            Vals::Wide(vals) => vals[index],
        }
    }

    #[inline]
    fn ensure_vals(&mut self, run: u32, max_offset: u64, generation: u32) {
        if !fits_compact(run, max_offset) {
            self.widen();
        } else if generation != 0 {
            if let Vals::Compact(old) = &self.vals {
                self.vals = widen_gen(old);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn widen(&mut self) {
        self.vals = match &self.vals {
            Vals::Compact(old) => Vals::Wide(old.iter().map(|&p| p.unpack()).collect()),
            Vals::CompactGen(old) => Vals::Wide(old.iter().map(|&p| p.unpack()).collect()),
            Vals::Wide(_) => return,
        };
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
            Vals::CompactGen(v) => Self::rehash(&old_k, v, 0, &mut self.keys, self.shift),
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
    #[cfg(test)]
    #[inline]
    pub(crate) fn insert(&mut self, key: SequenceHash, at: BlockRef) -> Option<BlockRef> {
        self.insert_tracked(key, TrackedRef { at, generation: 0 })
            .map(|entry| entry.at)
    }

    #[inline]
    pub(crate) fn insert_tracked(
        &mut self,
        key: SequenceHash,
        entry: TrackedRef,
    ) -> Option<TrackedRef> {
        self.ensure_vals(entry.at.run, u64::from(entry.at.offset), entry.generation);
        self.reserve(1);
        let mixed = self.mixed(key.0);
        if mixed == 0 {
            self.len += usize::from(self.zero.is_none());
            return self.zero.replace(entry);
        }
        let (k, s, n) = (&mut self.keys, self.shift, &mut self.len);
        match &mut self.vals {
            Vals::Compact(v) => {
                Self::put(k, &mut v[..k.len()], s, mixed, pack_ref(entry.at), n).map(Val::unpack)
            }
            Vals::CompactGen(v) => {
                Self::put(k, &mut v[..k.len()], s, mixed, pack_gen(entry), n).map(Val::unpack)
            }
            Vals::Wide(v) => cold(|| Self::put(k, &mut v[..k.len()], s, mixed, entry, n)),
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
        self.remove_tracked(key).map(|entry| entry.at)
    }

    #[inline]
    pub(crate) fn remove_tracked(&mut self, key: SequenceHash) -> Option<TrackedRef> {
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
            Vals::CompactGen(v) => Some(Self::remove_at(k, &mut v[..k.len()], s, hole).unpack()),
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

    #[cfg(test)]
    pub(crate) fn remove_all(
        &mut self,
        keys: &[SequenceHash],
        mut on_removed: impl FnMut(BlockRef),
    ) {
        self.remove_all_tracked(keys, |entry| on_removed(entry.at));
    }

    pub(crate) fn remove_all_tracked(
        &mut self,
        keys: &[SequenceHash],
        on_removed: impl FnMut(TrackedRef),
    ) {
        if self.len == 0 {
            return;
        }
        let k = &mut self.keys;
        let st = (&mut self.zero, &mut self.len, self.shift, self.key_xor);
        match &mut self.vals {
            Vals::Compact(v) => Self::remove_all_in((k, v), st, keys, on_removed),
            Vals::CompactGen(v) => Self::remove_all_in((k, v), st, keys, on_removed),
            Vals::Wide(v) => cold(|| Self::remove_all_in((k, v), st, keys, on_removed)),
        }
    }

    #[inline(always)]
    fn remove_all_in<V: Val>(
        (k, vals): Slots<'_, V>,
        (zero, len, s, xor): State<'_>,
        keys: &[SequenceHash],
        mut on_removed: impl FnMut(TrackedRef),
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

    #[cfg(test)]
    pub(crate) fn insert_run(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash>,
        first: BlockRef,
        mut on_moved: impl FnMut(BlockRef, BlockRef),
    ) {
        self.insert_run_tracked(
            keys,
            TrackedRef {
                at: first,
                generation: 0,
            },
            |old, new| on_moved(old.at, new.at),
        );
    }

    /// A changed place need not be a move (a split forwards places), so the caller filters with
    /// `forwards_to`.
    pub(crate) fn insert_run_tracked(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash>,
        first: TrackedRef,
        on_moved: impl FnMut(TrackedRef, TrackedRef),
    ) {
        let count = keys.len();
        if count == 0 {
            return;
        }
        self.ensure_vals(
            first.at.run,
            u64::from(first.at.offset) + (count - 1) as u64,
            first.generation,
        );
        self.reserve(count);
        let k = &mut self.keys;
        let st = (&mut self.zero, &mut self.len, self.shift, self.key_xor);
        match &mut self.vals {
            Vals::Compact(v) => Self::insert_run_in((k, v), st, keys, pack_ref(first.at), on_moved),
            Vals::CompactGen(v) => Self::insert_run_in((k, v), st, keys, pack_gen(first), on_moved),
            Vals::Wide(v) => cold(|| Self::insert_run_in((k, v), st, keys, first, on_moved)),
        }
    }

    #[inline(always)]
    fn insert_run_in<V: Val>(
        (k, vals): Slots<'_, V>,
        (zero, len, s, xor): State<'_>,
        mut ahead: impl ExactSizeIterator<Item = SequenceHash>,
        base: V,
        mut on_moved: impl FnMut(TrackedRef, TrackedRef),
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
                guard.len += usize::from(zero.is_none());
                if let Some(old) = zero.replace(at).filter(|&o| o != at) {
                    on_moved(old, at);
                }
            } else if let Some(old) =
                Self::put(k, v, s, mixed, val, &mut guard.len).filter(|&o| o != val)
            {
                on_moved(old.unpack(), val.unpack());
            }
        }
    }

    /// Every entry, in table order.
    pub fn iter(&self) -> impl Iterator<Item = (SequenceHash, BlockRef)> + '_ {
        let slot = self.keys.iter().enumerate().filter(|&(_, &k)| k != 0);
        self.zero
            .into_iter()
            .map(|v| (0u64, v.at))
            .chain(slot.map(|(i, &k)| (k, self.val_at(i).at)))
            .map(|(k, v)| (SequenceHash(self.key(k)), v))
    }

    #[cfg(test)]
    pub(crate) fn places(&self) -> impl Iterator<Item = BlockRef> + '_ {
        self.places_tracked().map(|entry| entry.at)
    }

    pub(crate) fn places_tracked(&self) -> impl Iterator<Item = TrackedRef> + '_ {
        let slot = self.keys.iter().enumerate().filter(|&(_, &k)| k != 0);
        self.zero
            .into_iter()
            .chain(slot.map(|(i, _)| self.val_at(i)))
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
