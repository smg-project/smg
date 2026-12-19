//! The lane map: one worker's blocks by engine hash, as the event lane that owns the worker
//! keeps them for the chain index, and the place a block lives ([`BlockRef`]).
//!
//! An open-addressing table of 16-byte slots (the engine hash's mixed word, run id, offset) with
//! a one-byte tag per slot beside them:
//! - a keyed home slot, then linear probing over the tags; the tags are dense, so a probe run of
//!   several slots reads one cache line and a slot is touched only when its tag matches;
//! - at most three quarters full, so every probe run ends at an empty tag; doubling growth;
//! - backward-shift deletion, so steady churn never accumulates tombstones;
//! - batches (an event's blocks) prefetch the home slots a few keys ahead, so misses overlap.
//!
//! Semantics match a hash map: a key maps to at most one place, `insert` replaces, `remove` of an
//! absent key is a no-op, iteration yields every entry once.

use crate::{block::SequenceHash, keyed, prefetch::prefetch_read};

/// Where one of a worker's blocks lives: the run and the offset of the block within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockRef {
    pub run: u32,
    pub offset: u32,
}

/// Smallest table a non-empty map allocates.
const MIN_SLOTS: usize = 16;
/// How many keys ahead a batch touches.
const AHEAD: usize = 8;
/// Run id that marks an empty slot (never a live location: run ids are below 2^26).
const EMPTY: u32 = u32::MAX;
/// Tag of an empty slot; a full slot's tag is seven bits of its mixed key with the top bit set.
const VACANT: u8 = 0;

#[derive(Clone, Copy)]
struct Slot {
    /// The key's mixed word ([`ChainBlockMap::mixed`]). The mix is a bijection, so equal words
    /// are equal keys, and [`ChainBlockMap::key`] gives the key back.
    mixed: u64,
    run: u32,
    offset: u32,
}

const EMPTY_SLOT: Slot = Slot {
    mixed: 0,
    run: EMPTY,
    offset: 0,
};

/// One worker's blocks by engine hash: where each lives in the chain index.
pub struct ChainBlockMap {
    /// Power-of-two length, or empty before the first insert.
    slots: Box<[Slot]>,
    /// One tag per slot: `VACANT`, or the key's fingerprint.
    tags: Box<[u8]>,
    len: usize,
    shift: u32,
    /// Drawn once for each map where it is built and mixed into every key ([`Self::mixed`]),
    /// so the home slot and the tag of a key do not follow from the key alone.
    key_xor: u64,
}

impl Default for ChainBlockMap {
    fn default() -> Self {
        Self {
            slots: Box::default(),
            tags: Box::default(),
            len: 0,
            shift: 64,
            key_xor: keyed::drawn_word(),
        }
    }
}

/// Seven bits of the mixed key the home slot does not use, with the top bit set so it is never
/// `VACANT`.
#[inline]
fn fingerprint(mixed: u64) -> u8 {
    ((mixed >> 25) as u8) | 0x80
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

    /// Slots allocated (16 bytes each, plus a tag byte).
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn mixed(&self, key: u64) -> u64 {
        keyed::finalize(key ^ self.key_xor)
    }

    /// The key that [`Self::mixed`] takes to `mixed`.
    #[inline]
    fn key(&self, mixed: u64) -> u64 {
        keyed::unfinalize(mixed) ^ self.key_xor
    }

    #[inline]
    fn home(&self, mixed: u64) -> usize {
        (mixed >> self.shift) as usize
    }

    #[inline]
    fn mask(&self) -> usize {
        self.slots.len() - 1
    }

    /// The slot holding `key`, or else the empty slot that ends its probe run. Requires slots.
    #[inline]
    fn probe(&self, key: u64) -> Result<usize, usize> {
        self.probe_mixed(self.mixed(key))
    }

    /// [`Self::probe`] given the mixed key, which an insert keeps for the slot it fills and
    /// that slot's tag.
    #[inline]
    fn probe_mixed(&self, mixed: u64) -> Result<usize, usize> {
        let mask = self.mask();
        let tag = fingerprint(mixed);
        let mut index = self.home(mixed);
        loop {
            let found = self.tags[index];
            if found == VACANT {
                return Err(index);
            }
            if found == tag && self.slots[index].mixed == mixed {
                return Ok(index);
            }
            index = (index + 1) & mask;
        }
    }

    fn find(&self, key: u64) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        self.probe(key).ok()
    }

    pub fn contains_key(&self, key: SequenceHash) -> bool {
        self.find(key.0).is_some()
    }

    pub fn get(&self, key: SequenceHash) -> Option<BlockRef> {
        self.find(key.0).map(|index| {
            let slot = &self.slots[index];
            BlockRef {
                run: slot.run,
                offset: slot.offset,
            }
        })
    }

    /// Room for `additional` more entries under three-quarters load.
    fn reserve(&mut self, additional: usize) {
        let needed = self.len + additional;
        if needed * 4 <= self.slots.len() * 3 {
            return;
        }
        let mut capacity = self.slots.len().max(MIN_SLOTS);
        while needed * 4 > capacity * 3 {
            capacity *= 2;
        }
        let old = std::mem::replace(&mut self.slots, (0..capacity).map(|_| EMPTY_SLOT).collect());
        self.tags = (0..capacity).map(|_| VACANT).collect();
        self.shift = 64 - capacity.trailing_zeros();
        let mask = capacity - 1;
        for slot in old.iter().filter(|slot| slot.run != EMPTY) {
            let mut index = self.home(slot.mixed);
            while self.tags[index] != VACANT {
                index = (index + 1) & mask;
            }
            self.slots[index] = *slot;
            self.tags[index] = fingerprint(slot.mixed);
        }
    }

    /// Insert or replace; the previous location when the key was present.
    pub fn insert(&mut self, key: SequenceHash, at: BlockRef) -> Option<BlockRef> {
        self.reserve(1);
        let mixed = self.mixed(key.0);
        match self.probe_mixed(mixed) {
            Ok(index) => {
                let slot = &mut self.slots[index];
                let previous = BlockRef {
                    run: slot.run,
                    offset: slot.offset,
                };
                slot.run = at.run;
                slot.offset = at.offset;
                Some(previous)
            }
            Err(empty) => {
                self.slots[empty] = Slot {
                    mixed,
                    run: at.run,
                    offset: at.offset,
                };
                self.tags[empty] = fingerprint(mixed);
                self.len += 1;
                None
            }
        }
    }

    /// Remove `key`; its location when it was present.
    pub fn remove(&mut self, key: SequenceHash) -> Option<BlockRef> {
        self.remove_mixed(self.mixed(key.0))
    }

    /// [`Self::remove`] given the mixed key, which a batch keeps from the key's touch.
    fn remove_mixed(&mut self, mixed: u64) -> Option<BlockRef> {
        if self.len == 0 {
            return None;
        }
        let mut hole = self.probe_mixed(mixed).ok()?;
        let removed = BlockRef {
            run: self.slots[hole].run,
            offset: self.slots[hole].offset,
        };
        self.slots[hole] = EMPTY_SLOT;
        self.tags[hole] = VACANT;
        self.len -= 1;
        // Backward-shift deletion: pull later entries of the probe run into the hole whenever
        // the hole lies between their home slot and their current slot.
        let mask = self.mask();
        let mut next = hole;
        loop {
            next = (next + 1) & mask;
            if self.tags[next] == VACANT {
                break;
            }
            let slot = self.slots[next];
            let home = self.home(slot.mixed);
            if (next.wrapping_sub(home) & mask) >= (next.wrapping_sub(hole) & mask) {
                self.slots[hole] = slot;
                self.tags[hole] = self.tags[next];
                self.slots[next] = EMPTY_SLOT;
                self.tags[next] = VACANT;
                hole = next;
            }
        }
        Some(removed)
    }

    /// Prefetch hint for the home slot of a mixed key, so the misses of a batch overlap.
    #[inline]
    fn touch(&self, mixed: u64) {
        if !self.slots.is_empty() {
            let home = self.home(mixed);
            prefetch_read(&self.tags[home]);
            prefetch_read(&self.slots[home]);
        }
    }

    /// Remove every key of a batch, reporting each present one's location. Home slots are touched
    /// `AHEAD` keys early; each key is mixed once, at its touch, and waits in a ring of `AHEAD`
    /// words.
    pub(crate) fn remove_all(
        &mut self,
        keys: &[SequenceHash],
        mut on_removed: impl FnMut(BlockRef),
    ) {
        if self.len == 0 {
            return;
        }
        let mut ring = [0u64; AHEAD];
        for (index, key) in keys.iter().take(AHEAD).enumerate() {
            ring[index] = self.mixed(key.0);
            self.touch(ring[index]);
        }
        for index in 0..keys.len() {
            let mixed = ring[index % AHEAD];
            if let Some(next) = keys.get(index + AHEAD) {
                ring[index % AHEAD] = self.mixed(next.0);
                self.touch(ring[index % AHEAD]);
            }
            if let Some(at) = self.remove_mixed(mixed) {
                on_removed(at);
            }
        }
    }

    /// Insert consecutive blocks starting at `first` for the keys given: the lane map writes of one
    /// store. Home slots and mixing are batched as in [`Self::remove_all`]. A key already present
    /// moves to its new place and `on_moved` sees its old and new places; a key stored again at
    /// the same `BlockRef` gets no call. A changed `BlockRef` need not be a move (a split forwards
    /// places), so the caller filters with `forwards_to`.
    pub(crate) fn insert_run(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash>,
        first: BlockRef,
        mut on_moved: impl FnMut(BlockRef, BlockRef),
    ) {
        let count = keys.len();
        self.reserve(count);
        let mut ring = [0u64; AHEAD];
        let mut ahead = keys;
        for (index, key) in ahead.by_ref().take(AHEAD).enumerate() {
            ring[index] = self.mixed(key.0);
            self.touch(ring[index]);
        }
        for index in 0..count {
            let mixed = ring[index % AHEAD];
            if let Some(next) = ahead.next() {
                ring[index % AHEAD] = self.mixed(next.0);
                self.touch(ring[index % AHEAD]);
            }
            let at = BlockRef {
                run: first.run,
                offset: first.offset + index as u32,
            };
            match self.probe_mixed(mixed) {
                Ok(slot) => {
                    let old = BlockRef {
                        run: self.slots[slot].run,
                        offset: self.slots[slot].offset,
                    };
                    if old != at {
                        on_moved(old, at);
                    }
                    self.slots[slot].run = at.run;
                    self.slots[slot].offset = at.offset;
                }
                Err(empty) => {
                    self.slots[empty] = Slot {
                        mixed,
                        run: at.run,
                        offset: at.offset,
                    };
                    self.tags[empty] = fingerprint(mixed);
                    self.len += 1;
                }
            }
        }
    }

    /// Every entry, in table order. Each key comes back through the inverse of the mix.
    pub fn iter(&self) -> impl Iterator<Item = (SequenceHash, BlockRef)> + '_ {
        self.slots
            .iter()
            .filter(|slot| slot.run != EMPTY)
            .map(|slot| {
                (
                    SequenceHash(self.key(slot.mixed)),
                    BlockRef {
                        run: slot.run,
                        offset: slot.offset,
                    },
                )
            })
    }

    /// Every entry's place, in table order, without its key.
    pub(crate) fn places(&self) -> impl Iterator<Item = BlockRef> + '_ {
        self.slots
            .iter()
            .filter(|slot| slot.run != EMPTY)
            .map(|slot| BlockRef {
                run: slot.run,
                offset: slot.offset,
            })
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
            .field("slots", &self.slots.len())
            .finish()
    }
}

#[cfg(test)]
#[path = "../tests/unit/lane_map/tests.rs"]
mod tests;
