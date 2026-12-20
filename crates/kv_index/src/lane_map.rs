//! The lane map: one worker's blocks by engine hash, as the event lane that owns the worker
//! keeps them for the chain index, and the place a block lives ([`BlockRef`]).
//!
//! Parallel `keys: Box<[u64]>` (`0` = vacant; `zero` holds `mixed == 0`) and `vals` packing
//! `(run, offset)` into `u32` (widening to `BlockRef` past compact bounds), linear probing,
//! doubling at 3/4 load, backward-shift deletion, and prefetching in batches.

use crate::{block::SequenceHash, keyed, prefetch::prefetch_read};

/// Where one of a worker's blocks lives: the run and the offset of the block within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockRef {
    pub run: u32,
    pub offset: u32,
}

const MIN_SLOTS: usize = 16;
const AHEAD: usize = 8;
const OFFSET_BITS: u32 = 12;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;

enum Vals {
    Compact(Box<[u32]>),
    Wide(Box<[BlockRef]>),
}

#[inline]
fn fits_compact(run: u32, offset: u64) -> bool {
    ((u64::from(run) >> (32 - OFFSET_BITS)) | (offset >> OFFSET_BITS)) == 0
}

#[inline]
const fn pack_ref(at: BlockRef) -> u32 {
    (at.run << OFFSET_BITS) + at.offset
}

#[inline]
const fn unpack_ref(p: u32) -> BlockRef {
    let (run, offset) = (p >> OFFSET_BITS, p & OFFSET_MASK);
    BlockRef { run, offset }
}

#[cold]
#[inline(never)]
fn wide_put(
    k: &mut [u64],
    v: &mut [BlockRef],
    s: u32,
    m: u64,
    a: BlockRef,
    n: &mut usize,
) -> Option<BlockRef> {
    ChainBlockMap::put(k, &mut v[..k.len()], s, m, a, n)
}

/// One worker's blocks by engine hash: where each lives in the chain index.
pub struct ChainBlockMap {
    keys: Box<[u64]>,
    vals: Vals,
    zero: Option<BlockRef>,
    len: usize,
    shift: u32,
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
            key_xor: keyed::drawn_word(),
        }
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

    pub fn capacity(&self) -> usize {
        self.keys.len()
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

    #[inline]
    fn probe_keys(keys: &[u64], shift: u32, mixed: u64) -> Result<usize, usize> {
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
        if self.keys.is_empty() {
            return None;
        }
        match self.mixed(key.0) {
            0 => self.zero,
            mixed => Some(self.val_at(Self::probe_keys(&self.keys, self.shift, mixed).ok()?)),
        }
    }

    #[inline]
    fn val_at(&self, index: usize) -> BlockRef {
        match &self.vals {
            Vals::Compact(vals) => unpack_ref(vals[index]),
            Vals::Wide(vals) => vals[index],
        }
    }

    #[cold]
    #[inline(never)]
    fn widen(&mut self) {
        if let Vals::Compact(old) = &self.vals {
            self.vals = Vals::Wide(old.iter().map(|&p| unpack_ref(p)).collect());
        }
    }

    #[inline]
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
            Vals::Wide(v) => Self::rehash(&old_k, v, unpack_ref(0), &mut self.keys, self.shift),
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
        let m = self.keys.len().checked_sub(1)?;
        let mixed = self.mixed(key.0);
        if mixed == 0 {
            let prev = self.zero.replace(at);
            self.len += usize::from(prev.is_none());
            return prev;
        }
        let (k, s, n) = (&mut self.keys, self.shift, &mut self.len);
        match &mut self.vals {
            Vals::Compact(v) => {
                Self::put(k, &mut v[..=m], s, mixed, pack_ref(at), n).map(unpack_ref)
            }
            Vals::Wide(v) => wide_put(k, v, s, mixed, at, n),
        }
    }

    #[inline(always)]
    fn put<V: Copy>(k: &mut [u64], v: &mut [V], s: u32, m: u64, x: V, n: &mut usize) -> Option<V> {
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
        let mask = self.keys.len().checked_sub(1)?;
        let mixed = self.mixed(key.0);
        if mixed == 0 {
            let removed = self.zero.take();
            self.len -= usize::from(removed.is_some());
            return removed;
        }
        let hole = Self::probe_keys(&self.keys, self.shift, mixed).ok()?;
        self.len -= 1;
        let (k, s) = (&mut self.keys, self.shift);
        match &mut self.vals {
            Vals::Compact(v) => Some(unpack_ref(Self::shift_remove(k, &mut v[..=mask], s, hole))),
            Vals::Wide(v) => Some(Self::remove_wide(k, v, s, hole)),
        }
    }

    #[cold]
    #[inline(never)]
    fn remove_wide(k: &mut [u64], v: &mut [BlockRef], s: u32, hole: usize) -> BlockRef {
        Self::shift_remove(k, &mut v[..k.len()], s, hole)
    }

    #[inline(always)]
    fn shift_remove<V: Copy>(keys: &mut [u64], vals: &mut [V], shift: u32, mut hole: usize) -> V {
        let removed = vals[hole];
        keys[hole] = 0;
        // Backward-shift deletion: pull later entries of the probe run into the hole whenever
        // the hole lies between their home slot and their current slot.
        let mask = keys.len() - 1;
        let mut next = hole;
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
                keys[next] = 0;
                hole = next;
            }
        }
        removed
    }

    #[inline(always)]
    fn mix_prefetch(k: &[u64], v: &[u32], shift: u32, xor: u64, key: u64) -> u64 {
        let mixed = keyed::finalize(key ^ xor);
        let home = (mixed >> shift) as usize;
        prefetch_read(&k[home]);
        prefetch_read(&v[home]);
        mixed
    }

    #[cold]
    #[inline(never)]
    fn remove_all_wide(&mut self, keys: &[SequenceHash], mut on_removed: impl FnMut(BlockRef)) {
        for &key in keys {
            if let Some(at) = self.remove(key) {
                on_removed(at);
            }
        }
    }

    pub(crate) fn remove_all(
        &mut self,
        keys: &[SequenceHash],
        mut on_removed: impl FnMut(BlockRef),
    ) {
        if self.len == 0 {
            return;
        }
        let Some(m) = self.keys.len().checked_sub(1) else {
            return;
        };
        let Vals::Compact(vals) = &mut self.vals else {
            return self.remove_all_wide(keys, on_removed);
        };
        let (k, v, shift, xor) = (&mut self.keys, &mut vals[..=m], self.shift, self.key_xor);
        let mut ring = [0u64; AHEAD];
        for (index, key) in keys.iter().take(AHEAD).enumerate() {
            ring[index] = Self::mix_prefetch(k, v, shift, xor, key.0);
        }
        for index in 0..keys.len() {
            let mixed = ring[index % AHEAD];
            if let Some(next) = keys.get(index + AHEAD) {
                ring[index % AHEAD] = Self::mix_prefetch(k, v, shift, xor, next.0);
            }
            if mixed == 0 {
                if let Some(at) = self.zero.take() {
                    self.len -= 1;
                    on_removed(at);
                }
            } else if let Ok(hole) = Self::probe_keys(k, shift, mixed) {
                self.len -= 1;
                on_removed(unpack_ref(Self::shift_remove(k, v, shift, hole)));
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_run_wide(
        &mut self,
        keys: impl Iterator<Item = SequenceHash>,
        first: BlockRef,
        mut on_moved: impl FnMut(BlockRef, BlockRef),
    ) {
        let run = first.run;
        for (offset, key) in (first.offset..).zip(keys) {
            let at = BlockRef { run, offset };
            if let Some(old) = self.insert(key, at).filter(|&old| old != at) {
                on_moved(old, at);
            }
        }
    }

    /// A changed `BlockRef` need not be a move (a split forwards places), so the caller filters
    /// with `forwards_to`.
    pub(crate) fn insert_run(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash>,
        first: BlockRef,
        mut on_moved: impl FnMut(BlockRef, BlockRef),
    ) {
        let count = keys.len();
        if count == 0 {
            return;
        }
        if !fits_compact(first.run, u64::from(first.offset) + (count - 1) as u64) {
            self.widen();
        }
        self.reserve(count);
        let Some(m) = self.keys.len().checked_sub(1) else {
            return;
        };
        let Vals::Compact(vals) = &mut self.vals else {
            return self.insert_run_wide(keys, first, on_moved);
        };
        let (k, v, shift, xor) = (&mut self.keys, &mut vals[..=m], self.shift, self.key_xor);
        let mut ring = [0u64; AHEAD];
        let mut ahead = keys;
        for (index, key) in ahead.by_ref().take(AHEAD).enumerate() {
            ring[index] = Self::mix_prefetch(k, v, shift, xor, key.0);
        }
        let base = pack_ref(first);
        for index in 0..count {
            let mixed = ring[index % AHEAD];
            if let Some(next) = ahead.next() {
                ring[index % AHEAD] = Self::mix_prefetch(k, v, shift, xor, next.0);
            }
            let packed = base + index as u32;
            if mixed == 0 {
                let at = unpack_ref(packed);
                match self.zero.replace(at) {
                    Some(old) if old != at => on_moved(old, at),
                    Some(_) => {}
                    None => self.len += 1,
                }
            } else if let Some(old) = Self::put(k, v, shift, mixed, packed, &mut self.len) {
                if old != packed {
                    on_moved(unpack_ref(old), unpack_ref(packed));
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
