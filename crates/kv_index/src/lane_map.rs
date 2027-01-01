//! The lane map: one worker's blocks by engine hash, as the event lane that owns the worker
//! keeps them for the chain index, and the place a block lives ([`BlockRef`]).
//!
//! Parallel `keys: Box<[u64]>` (`0` = vacant; `zero` holds `mixed == 0`) and `vals` packing
//! `(run, offset)` into `u32` (widening to `BlockRef` past compact bounds), linear probing,
//! doubling at 3/4 load, backward-shift deletion, and prefetching in batches. The table has the
//! first name of each held block; a further one ([`Twin`]) stands in a side map.

use rustc_hash::FxHashMap;

use crate::{block::SequenceHash, keyed, prefetch::prefetch_read};

/// Where one of a worker's blocks lives: the run and the offset of the block within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockRef {
    pub run: u32,
    pub offset: u32,
}

/// Where a further name of a held block points, in one life of the run and one holding epoch.
pub(crate) type Twin = (BlockRef, u32, u64);
pub(crate) type Reborn = FxHashMap<(BlockRef, u32), u64>;

#[derive(Default)]
struct TwinState {
    map: FxHashMap<u64, Twin>,
    reborn: Reborn,
    epoch: u64,
    sweep_at: u32,
    evictions: u32,
}

const MIN_SLOTS: usize = 16;
const AHEAD: usize = 8;
const MIN_TWIN_SWEEP: u32 = 64;
const OFFSET_BITS: u32 = 12;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;

enum Vals {
    Compact(Box<[u32]>),
    Wide(Box<[BlockRef]>),
}

enum SlotIter<'a> {
    Compact(std::iter::Zip<std::slice::Iter<'a, u64>, std::slice::Iter<'a, u32>>),
    Wide(std::iter::Zip<std::slice::Iter<'a, u64>, std::slice::Iter<'a, BlockRef>>),
}

impl Iterator for SlotIter<'_> {
    type Item = (u64, BlockRef);

    #[inline]
    fn next(&mut self) -> Option<(u64, BlockRef)> {
        match self {
            Self::Compact(it) => it.find_map(|(&k, &v)| (k != 0).then(|| (k, v.unpack()))),
            Self::Wide(it) => it.find_map(|(&k, &v)| (k != 0).then_some((k, v))),
        }
    }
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
type TwinSlot<'a> = (&'a mut Option<Box<TwinState>>, u32);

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

#[inline(always)]
const fn slot_home(mixed: u64, shift: u32) -> usize {
    (mixed >> shift) as usize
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
    /// Cold side state for second names; `None` while no twins exist.
    twins: Option<Box<TwinState>>,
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
        self.len + self.twins.as_deref().map_or(0, |t| t.map.len())
    }

    pub(crate) fn first_name_count(&self) -> usize {
        self.len
    }

    pub(crate) fn reborn(&self) -> Option<&Reborn> {
        self.twins.as_deref().map(|t| &t.reborn)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Slots allocated (12 bytes compact, 16 bytes wide).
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

    /// Requires `mixed != 0`: `0` marks a vacant slot (that key lives in `zero`).
    #[inline]
    fn probe_keys(keys: &[u64], shift: u32, mixed: u64) -> Result<usize, usize> {
        debug_assert_ne!(mixed, 0, "the key that mixes to 0 lives in `zero`");
        let mask = keys.len() - 1;
        let mut index = slot_home(mixed, shift) & mask;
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
        self.find(key).map(|(at, _)| at)
    }

    /// The place of `key`, and the generation of its run where `key` is a twin.
    #[inline]
    pub(crate) fn find(&self, key: SequenceHash) -> Option<(BlockRef, Option<u32>)> {
        if let Some(at) = self.first_name(key) {
            return Some((at, None));
        }
        let &(at, g, _) = self.twins.as_deref()?.map.get(&self.mixed(key.0))?;
        Some((at, Some(g)))
    }

    #[inline(always)]
    fn first_name(&self, key: SequenceHash) -> Option<BlockRef> {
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
            let mut index = slot_home(key, shift) & mask;
            while keys[index] != 0 {
                index = (index + 1) & mask;
            }
            keys[index] = key;
            vals[index] = val;
        }
    }

    /// Insert or replace, as a first name; the previous location when the key was present.
    pub fn insert(&mut self, key: SequenceHash, at: BlockRef) -> Option<BlockRef> {
        let twin = self.take_twin(key);
        self.set_first_name(key, at).or_else(|| twin.map(|t| t.0))
    }

    /// [`Self::insert`] for a key that is no twin.
    #[inline(always)]
    pub(crate) fn set_first_name(&mut self, key: SequenceHash, at: BlockRef) -> Option<BlockRef> {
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
        if let Some((at, ..)) = self.take_twin(key) {
            return Some(at);
        }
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

    #[inline]
    pub(crate) fn take_twin(&mut self, key: SequenceHash) -> Option<Twin> {
        let mixed = self.mixed(key.0);
        self.twins.as_deref_mut()?.map.remove(&mixed)
    }

    #[cold]
    pub(crate) fn note_reborn(&mut self, places: impl IntoIterator<Item = (BlockRef, u32)>) {
        if let Some(ts) = self.twins.as_deref_mut() {
            ts.epoch += 1;
            let e = ts.epoch;
            ts.reborn.extend(places.into_iter().map(|key| (key, e)));
        }
    }

    #[inline]
    pub(crate) fn trim_twins(&mut self, evicted: usize, keep: impl FnMut(Twin, &Reborn) -> bool) {
        if self.twins.is_some() {
            self.trim_slow(evicted, keep);
        }
    }

    #[cold]
    fn trim_slow(&mut self, evicted: usize, keep: impl FnMut(Twin, &Reborn) -> bool) {
        let Some(ts) = self.twins.as_deref_mut() else {
            return;
        };
        ts.evictions = ts
            .evictions
            .saturating_add(evicted.min(u32::MAX as usize) as u32);
        let lim = ts.sweep_at.max(MIN_TWIN_SWEEP) as usize;
        let hit = evicted != 0 && ts.evictions >= (lim / 2).max(MIN_TWIN_SWEEP as usize) as u32;
        if self.len == 0 || ts.map.is_empty() || ts.map.len().max(ts.reborn.len()) >= lim || hit {
            self.retain_twins(keep);
        }
    }

    pub(crate) fn retain_twins(&mut self, mut keep: impl FnMut(Twin, &Reborn) -> bool) {
        let Some(ts) = self.twins.as_deref_mut() else {
            return;
        };
        if self.len != 0 {
            ts.map.retain(|_, &mut t| keep(t, &ts.reborn));
        }
        if self.len == 0 || ts.map.is_empty() {
            self.twins = None;
            return;
        }
        ts.reborn = FxHashMap::default();
        let next = ts.map.len().max(self.len).saturating_mul(2);
        let next = next.max(MIN_TWIN_SWEEP as usize);
        ts.map.shrink_to(next);
        ts.sweep_at = next.min(u32::MAX as usize) as u32;
        ts.evictions = 0;
    }

    /// Name blocks from `first` on that the worker held already; returns intra-span twin moves.
    #[inline(never)]
    pub(crate) fn name_again(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash>,
        (first, g): (BlockRef, u32),
        leaves: impl FnMut(BlockRef, BlockRef) -> bool,
    ) -> usize {
        let Some(last) = keys.len().checked_sub(1) else {
            return 0;
        };
        if self.keys.is_empty() {
            self.reserve(1);
        }
        if !fits_compact(first.run, u64::from(first.offset) + last as u64) {
            self.widen();
        }
        let st = (&mut self.zero, &mut self.len, self.shift, self.key_xor);
        let (k, tw) = (&mut self.keys, (&mut self.twins, g));
        match &mut self.vals {
            Vals::Compact(v) => Self::name_in((k, v), st, tw, (keys, pack_ref(first)), leaves),
            Vals::Wide(v) => cold(|| Self::name_in((k, v), st, tw, (keys, first), leaves)),
        }
    }

    #[inline(always)]
    fn name_in<V: Val>(
        (k, vals): Slots<'_, V>,
        (zero, len, s, xor): State<'_>,
        (tw, g): TwinSlot<'_>,
        (mut ahead, base): (impl ExactSizeIterator<Item = SequenceHash>, V),
        mut leaves: impl FnMut(BlockRef, BlockRef) -> bool,
    ) -> usize {
        assert!(!k.is_empty());
        let (count, v, mut ring, mut moved) = (ahead.len(), &mut vals[..k.len()], [0u64; AHEAD], 0);
        for (i, key) in ahead.by_ref().take(AHEAD).enumerate() {
            ring[i] = Self::mix_prefetch(k, v, s, xor, key.0);
        }
        for i in 0..count {
            let (pos, val) = (i % AHEAD, base.step(i as u32));
            let m = ring[pos];
            if let Some(next) = ahead.next() {
                ring[pos] = Self::mix_prefetch(k, v, s, xor, next.0);
            }
            if m != 0 && Self::probe_keys(k, s, m).is_ok_and(|j| v[j] == val) {
                continue;
            }
            let mv = Self::name_slow((k, v), (zero, len, s), (tw, g), (m, val), &mut leaves);
            moved += usize::from(mv);
        }
        moved
    }

    #[cold]
    fn name_slow<V: Val>(
        (k, v): Slots<'_, V>,
        (zero, len, s): (&mut Option<BlockRef>, &mut usize, u32),
        (tw, g): TwinSlot<'_>,
        (m, val): (u64, V),
        leaves: &mut impl FnMut(BlockRef, BlockRef) -> bool,
    ) -> bool {
        let at = val.unpack();
        if m == 0 {
            if let Some(old) = *zero {
                if old == at || !leaves(old, at) {
                    *zero = Some(at);
                    return false;
                }
                (*zero, *len) = (None, *len - 1);
            }
        } else if let Ok(i) = Self::probe_keys(k, s, m) {
            if !leaves(v[i].unpack(), at) {
                v[i] = val;
                return false;
            }
            Self::remove_at(k, v, s, i);
            *len -= 1;
        }
        let ts = tw.get_or_insert_with(Box::default);
        let prev = ts.map.insert(m, (at, g, ts.epoch));
        prev.is_some_and(|(old, ..)| old != at)
    }

    /// Vacate `hole` with backward-shift deletion; the caller updates `len`.
    #[inline(always)]
    fn remove_at<V: Copy>(keys: &mut [u64], vals: &mut [V], shift: u32, mut hole: usize) -> V {
        debug_assert_eq!(keys.len(), vals.len());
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
        if slot_home(first_key, shift) != first {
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
            let home = slot_home(key, shift);
            if (next.wrapping_sub(home) & mask) >= (next.wrapping_sub(hole) & mask) {
                let dst = hole & mask;
                keys[dst] = key;
                vals[dst] = vals[next];
                hole = next;
            }
        }
        keys[hole & mask] = 0;
        removed
    }

    #[inline(always)]
    fn mix_prefetch<V>(k: &[u64], v: &[V], shift: u32, xor: u64, key: u64) -> u64 {
        let mixed = keyed::finalize(key ^ xor);
        let home = slot_home(mixed, shift);
        prefetch_read(k.as_ptr().wrapping_add(home));
        prefetch_read(v.as_ptr().wrapping_add(home));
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
        if k.is_empty() {
            return;
        }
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
    /// with `forwards_to`.
    pub(crate) fn insert_run(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash>,
        first: BlockRef,
        on_moved: impl FnMut(BlockRef, BlockRef),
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
            Vals::Compact(v) => Self::insert_run_in((k, v), st, keys, pack_ref(first), on_moved),
            Vals::Wide(v) => cold(|| Self::insert_run_in((k, v), st, keys, first, on_moved)),
        }
    }

    #[inline(always)]
    fn insert_run_in<V: Val>(
        (k, vals): Slots<'_, V>,
        (zero, len, s, xor): State<'_>,
        mut ahead: impl ExactSizeIterator<Item = SequenceHash>,
        base: V,
        mut on_moved: impl FnMut(BlockRef, BlockRef),
    ) {
        assert!(!k.is_empty());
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

    /// Every entry: the first names in table order, then the twins.
    pub fn iter(&self) -> impl Iterator<Item = (SequenceHash, BlockRef)> + '_ {
        let map = self.twins.iter().flat_map(|t| &t.map);
        let twins = map.map(|(&k, &(a, ..))| (SequenceHash(self.key(k)), a));
        self.first_names().chain(twins)
    }

    fn first_names(&self) -> impl Iterator<Item = (SequenceHash, BlockRef)> + '_ {
        let slots = match &self.vals {
            Vals::Compact(v) => SlotIter::Compact(self.keys.iter().zip(v.iter())),
            Vals::Wide(v) => SlotIter::Wide(self.keys.iter().zip(v.iter())),
        };
        self.zero
            .into_iter()
            .map(|v| (0u64, v))
            .chain(slots)
            .map(|(k, v)| (SequenceHash(self.key(k)), v))
    }

    /// The place of every held block: each has a first name.
    pub(crate) fn places(&self) -> impl Iterator<Item = BlockRef> + '_ {
        self.first_names().map(|(_, v)| v)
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
            .field("len", &self.len())
            .field("slots", &self.keys.len())
            .finish()
    }
}

#[cfg(test)]
#[path = "../tests/unit/lane_map/tests.rs"]
mod tests;
