//! The lane map: one worker's blocks by engine hash, as the event lane that owns the worker
//! keeps them for the chain index, and the place a block lives ([`BlockRef`]).
//!
//! An open-addressing table of 16-byte slots (engine hash, run id, offset) with a one-byte tag per
//! slot beside them: a keyed home slot, linear probing over the tags (dense, so a probe run of
//! several slots reads one cache line and touches a slot only when its tag matches), most three
//! quarters full so every probe run ends at an empty tag, doubling growth, and backward-shift
//! deletion so steady churn (an engine storing and evicting at the same rate for hours) never
//! accumulates tombstones. Removals and insertions come in batches of an event's blocks: the home
//! slots of the next keys are prefetched a few keys ahead so their cache misses overlap instead of
//! serialising. An optional generation side table (`gens`) stays unallocated (0 heap bytes) unless
//! an entry is inserted with an explicit run generation (when the external-tier lane is enabled).
//!
//! Semantics match a hash map: a key maps to at most one place, `insert` replaces, `remove` of an
//! absent key is a no-op, iteration yields every entry once. A differential test against a hash
//! map model under random operations keeps the backshift right.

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
    key: u64,
    run: u32,
    offset: u32,
}

const _: () = assert!(size_of::<Slot>() == 16);

const EMPTY_SLOT: Slot = Slot {
    key: 0,
    run: EMPTY,
    offset: 0,
};

/// One worker's blocks by engine hash: where each lives in the chain index.
pub struct ChainBlockMap {
    /// Power-of-two length, or empty before the first insert.
    slots: Box<[Slot]>,
    /// One tag per slot: `VACANT`, or the key's fingerprint.
    tags: Box<[u8]>,
    /// Optional parallel generation side table (`0` = unknown, `g + 1` = `Some(g)`). Remains empty
    /// (zero heap allocation) unless an entry is recorded with a generation (external lane active).
    gens: Box<[u32]>,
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
            gens: Box::default(),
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
        self.probe_mixed(key, self.mixed(key))
    }

    /// [`Self::probe`] given the mixed `key`, which an insert keeps for the tag of the slot it
    /// fills. Walks the tags; a slot is read only when its tag matches.
    #[inline]
    fn probe_mixed(&self, key: u64, mixed: u64) -> Result<usize, usize> {
        let mask = self.mask();
        let tag = fingerprint(mixed);
        let mut index = self.home(mixed);
        loop {
            let found = self.tags[index];
            if found == VACANT {
                return Err(index);
            }
            if found == tag && self.slots[index].key == key {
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

    /// Location of `key` along with the run generation recorded when `ChainIndex` placed it while
    /// the external lane was enabled (`None` for entries inserted without a generation).
    pub(crate) fn get_with_generation(&self, key: SequenceHash) -> Option<(BlockRef, Option<u32>)> {
        self.find(key.0).map(|index| {
            let slot = &self.slots[index];
            let generation = self
                .gens
                .get(index)
                .copied()
                .and_then(|encoded| encoded.checked_sub(1));
            (
                BlockRef {
                    run: slot.run,
                    offset: slot.offset,
                },
                generation,
            )
        })
    }

    /// Lazily allocate the parallel generation side table matching `self.slots.len()`.
    #[inline]
    fn ensure_gens(&mut self) {
        if self.gens.is_empty() && !self.slots.is_empty() {
            self.gens = vec![0u32; self.slots.len()].into_boxed_slice();
        }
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
        let old_gens = if self.gens.is_empty() {
            Box::default()
        } else {
            std::mem::replace(&mut self.gens, vec![0u32; capacity].into_boxed_slice())
        };
        self.tags = (0..capacity).map(|_| VACANT).collect();
        self.shift = 64 - capacity.trailing_zeros();
        let mask = capacity - 1;
        for (old_index, slot) in old.iter().enumerate() {
            if slot.run == EMPTY {
                continue;
            }
            let mixed = self.mixed(slot.key);
            let mut index = self.home(mixed);
            while self.tags[index] != VACANT {
                index = (index + 1) & mask;
            }
            self.slots[index] = *slot;
            self.tags[index] = fingerprint(mixed);
            if !old_gens.is_empty() {
                self.gens[index] = old_gens[old_index];
            }
        }
    }

    /// Insert or replace; the previous location when the key was present.
    pub fn insert(&mut self, key: SequenceHash, at: BlockRef) -> Option<BlockRef> {
        self.insert_with_gen(key, at, None)
    }

    pub(crate) fn insert_with_gen(
        &mut self,
        key: SequenceHash,
        at: BlockRef,
        generation: Option<u32>,
    ) -> Option<BlockRef> {
        self.reserve(1);
        let encoded = generation.map_or(0, |g| g.saturating_add(1));
        if generation.is_some() {
            self.ensure_gens();
        }
        let mixed = self.mixed(key.0);
        match self.probe_mixed(key.0, mixed) {
            Ok(index) => {
                let slot = &mut self.slots[index];
                let previous = BlockRef {
                    run: slot.run,
                    offset: slot.offset,
                };
                slot.run = at.run;
                slot.offset = at.offset;
                if !self.gens.is_empty() {
                    self.gens[index] = encoded;
                }
                Some(previous)
            }
            Err(empty) => {
                self.slots[empty] = Slot {
                    key: key.0,
                    run: at.run,
                    offset: at.offset,
                };
                self.tags[empty] = fingerprint(mixed);
                if !self.gens.is_empty() {
                    self.gens[empty] = encoded;
                }
                self.len += 1;
                None
            }
        }
    }

    /// Remove `key`; its location when it was present.
    pub fn remove(&mut self, key: SequenceHash) -> Option<BlockRef> {
        self.remove_mixed(key.0, self.mixed(key.0))
    }

    /// [`Self::remove`] given the mixed `key`, which a batch keeps from the key's touch.
    fn remove_mixed(&mut self, key: u64, mixed: u64) -> Option<BlockRef> {
        if self.len == 0 {
            return None;
        }
        let mut hole = self.probe_mixed(key, mixed).ok()?;
        let removed = BlockRef {
            run: self.slots[hole].run,
            offset: self.slots[hole].offset,
        };
        let has_gens = !self.gens.is_empty();
        self.slots[hole] = EMPTY_SLOT;
        self.tags[hole] = VACANT;
        if has_gens {
            self.gens[hole] = 0;
        }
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
            let home = self.home(self.mixed(slot.key));
            if (next.wrapping_sub(home) & mask) >= (next.wrapping_sub(hole) & mask) {
                self.slots[hole] = slot;
                self.tags[hole] = self.tags[next];
                self.slots[next] = EMPTY_SLOT;
                self.tags[next] = VACANT;
                if has_gens {
                    self.gens[hole] = self.gens[next];
                    self.gens[next] = 0;
                }
                hole = next;
            }
        }
        Some(removed)
    }

    /// Ask the cache for the home slot of a key, given its mixed form, before the key is used:
    /// a prefetch hint, so the misses of a batch overlap instead of serialising.
    #[inline]
    fn touch(&self, mixed: u64) {
        if !self.slots.is_empty() {
            let home = self.home(mixed);
            prefetch_read(&self.tags[home]);
            prefetch_read(&self.slots[home]);
        }
    }

    /// Remove every key of a batch, reporting each present one's location, with the home slots
    /// touched `AHEAD` keys early. Each key is mixed once, at its touch, and waits in a ring of
    /// `AHEAD` words until its turn.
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
        for (index, key) in keys.iter().enumerate() {
            let mixed = ring[index % AHEAD];
            if let Some(next) = keys.get(index + AHEAD) {
                ring[index % AHEAD] = self.mixed(next.0);
                self.touch(ring[index % AHEAD]);
            }
            if let Some(at) = self.remove_mixed(key.0, mixed) {
                on_removed(at);
            }
        }
    }

    /// Insert `count` consecutive blocks starting at `first` for the keys given, with the home
    /// slots touched `AHEAD` keys early and each key mixed once, as in [`Self::remove_all`]: the
    /// lane map writes of one store. A key already present moves to its new place and `on_moved`
    /// sees its old and new places (a block the engine stored again at the same place passes
    /// through here unchanged).
    #[cfg(test)]
    pub(crate) fn insert_run(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash> + Clone,
        first: BlockRef,
        on_moved: impl FnMut(BlockRef, BlockRef),
    ) {
        self.insert_run_with_gen(keys, first, None, on_moved);
    }

    pub(crate) fn insert_run_with_gen(
        &mut self,
        keys: impl ExactSizeIterator<Item = SequenceHash> + Clone,
        first: BlockRef,
        generation: Option<u32>,
        mut on_moved: impl FnMut(BlockRef, BlockRef),
    ) {
        self.reserve(keys.len());
        let encoded = generation.map_or(0, |g| g.saturating_add(1));
        if generation.is_some() {
            self.ensure_gens();
        }
        let has_gens = !self.gens.is_empty();
        let mut ring = [0u64; AHEAD];
        let mut ahead = keys.clone();
        for (index, key) in ahead.by_ref().take(AHEAD).enumerate() {
            ring[index] = self.mixed(key.0);
            self.touch(ring[index]);
        }
        for (index, key) in keys.enumerate() {
            let mixed = ring[index % AHEAD];
            if let Some(next) = ahead.next() {
                ring[index % AHEAD] = self.mixed(next.0);
                self.touch(ring[index % AHEAD]);
            }
            let at = BlockRef {
                run: first.run,
                offset: first.offset + index as u32,
            };
            match self.probe_mixed(key.0, mixed) {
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
                    if has_gens {
                        self.gens[slot] = encoded;
                    }
                }
                Err(empty) => {
                    self.slots[empty] = Slot {
                        key: key.0,
                        run: at.run,
                        offset: at.offset,
                    };
                    self.tags[empty] = fingerprint(mixed);
                    if has_gens {
                        self.gens[empty] = encoded;
                    }
                    self.len += 1;
                }
            }
        }
    }

    /// Every entry, in table order.
    pub fn iter(&self) -> impl Iterator<Item = (SequenceHash, BlockRef)> + '_ {
        self.slots
            .iter()
            .filter(|slot| slot.run != EMPTY)
            .map(|slot| {
                (
                    SequenceHash(slot.key),
                    BlockRef {
                        run: slot.run,
                        offset: slot.offset,
                    },
                )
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
