#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::run_fits;

pub(super) const SHORT_PIECE_MAX_BYTES: usize = 15;
pub(super) const INLINE_IDS: usize = 4;
const LENGTH_SHIFT: u32 = 120;
/// Bit of a stored key where the id count begins; a probe key has zeros there.
const COUNT_SHIFT: u32 = 124;
const KEY_MASK: u128 = (1u128 << COUNT_SHIFT) - 1;
/// The count has four bits.
const MAX_IDS: usize = 15;
pub(super) const MIN_SLOTS: usize = 64;
pub(super) const THREAD_BACKING_SLOTS: usize = 16_384;

const FIRST_GROWTH_SLOTS: usize = 1_024;
const GROW_BY_FOUR_UP_TO: usize = 4_096;
const EMPTY_TAG: u8 = 0;
/// Salts for the two halves of a key before they are multiplied, so a short piece, whose high
/// half is its length alone, still spreads over the slots.
const LOW_SALT: u64 = 0x2545_F491_4F6C_DD1D;
const HIGH_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
const KEEP_LOW: [u128; 16] = {
    let mut masks = [0u128; 16];
    let mut n = 1;
    while n < 16 {
        masks[n] = (1u128 << (8 * n)) - 1;
        n += 1;
    }
    masks
};

#[derive(Clone, Copy)]
pub(super) struct Vacancy {
    key: ShortPieceKey,
    slot: u32,
    mask: u32,
    tag: u8,
}

impl Vacancy {
    pub(super) fn key(&self) -> ShortPieceKey {
        self.key
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum WindowKey {
    Hit(ShortPieceKey),
    Long,
    Edge,
}

#[derive(Clone, Copy)]
pub(super) enum InlineMiss {
    Spill(usize),
    Vacant(Vacancy),
}

/// The bytes little-endian in the low 120 bits, the length above them, so two keys are equal
/// exactly when the pieces are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct ShortPieceKey(u128);

impl ShortPieceKey {
    /// The bytes are read as two overlapping words rather than copied: a `memcpy` of a length known
    /// only at run time is a call, and this runs per piece.
    #[inline(always)]
    pub(super) fn of(piece: &[u8]) -> Option<Self> {
        let len = piece.len();
        if len == 0 || len > SHORT_PIECE_MAX_BYTES {
            return None;
        }
        let bytes = if len >= 8 {
            let head = u64::from_le_bytes(*piece.split_first_chunk::<8>()?.0);
            let tail = u64::from_le_bytes(*piece.split_last_chunk::<8>()?.1);
            u128::from(head) | ((u128::from(tail) >> (8 * (16 - len))) << 64)
        } else if len >= 4 {
            let head = u32::from_le_bytes(*piece.split_first_chunk::<4>()?.0);
            let tail = u32::from_le_bytes(*piece.split_last_chunk::<4>()?.1);
            u128::from(u64::from(head) | ((u64::from(tail) >> (8 * (8 - len))) << 32))
        } else {
            piece
                .iter()
                .enumerate()
                .fold(0u128, |bytes, (i, &b)| bytes | (u128::from(b) << (8 * i)))
        };
        Some(Self(bytes | ((len as u128) << LENGTH_SHIFT)))
    }

    /// The length picks a mask from a table instead of taking a branch, since the branch predictor
    /// cannot learn the next piece's length.
    #[inline(always)]
    pub(super) fn at(text: &[u8], start: usize, end: usize) -> Option<Self> {
        let len = end.checked_sub(start)?;
        if len == 0 || len > SHORT_PIECE_MAX_BYTES {
            return None;
        }
        match text.get(start..).and_then(|rest| rest.first_chunk::<16>()) {
            Some(window) => Some(Self::of_window(window, len)),
            None => Self::of(text.get(start..end)?),
        }
    }

    #[inline(always)]
    pub(super) fn at_folded(text: &[u8], start: usize, end: usize) -> Option<Self> {
        #[cfg(test)]
        super::Walks::count_folded_read();
        let len = Self::len_between(start, end)?;
        match Self::window(text, start) {
            Some(window) => Some(Self::of_window(window, len)),
            None => {
                let piece = text.get(start..end)?;
                let bytes = match *piece {
                    [a] => u128::from(a),
                    [a, b] => u128::from(u16::from_le_bytes([a, b])),
                    [a, b, c] => u128::from(u32::from_le_bytes([a, b, c, 0])),
                    _ => return Self::of(piece),
                };
                Some(Self(bytes | ((len as u128) << LENGTH_SHIFT)))
            }
        }
    }

    #[inline(always)]
    pub(super) fn in_window_split(text: &[u8], start: usize, end: usize) -> WindowKey {
        #[cfg(test)]
        super::Walks::count_folded_read();
        let len = end.wrapping_sub(start);
        let out = if len.wrapping_sub(1) < SHORT_PIECE_MAX_BYTES {
            match text.get(start..).and_then(|rest| rest.first_chunk::<16>()) {
                Some(window) => WindowKey::Hit(Self::of_window(window, len)),
                None => WindowKey::Edge,
            }
        } else if end > start {
            WindowKey::Long
        } else {
            WindowKey::Edge
        };
        #[cfg(test)]
        super::Walks::count_split_arm(out);
        out
    }

    /// `None` also for a piece with fewer than sixteen bytes of the text from its start on, which
    /// [`Self::at`] reads on its own.
    #[inline(always)]
    pub(super) fn in_window(text: &[u8], start: usize, end: usize) -> Option<Self> {
        #[cfg(test)]
        super::Walks::count_in_window_read();
        let len = Self::len_between(start, end)?;
        let window = Self::window(text, start)?;
        Some(Self::of_window(window, len))
    }

    /// A start within 15 of `usize::MAX` wraps back into `1..=15`; the caller's `get` of the text
    /// refuses that.
    fn len_between(start: usize, end: usize) -> Option<usize> {
        let len = end.wrapping_sub(start);
        (len.wrapping_sub(1) < SHORT_PIECE_MAX_BYTES).then_some(len)
    }

    fn window(text: &[u8], start: usize) -> Option<&[u8; 16]> {
        text.get(start..)?.first_chunk::<16>()
    }

    #[inline(always)]
    fn of_window(window: &[u8; 16], len: usize) -> Self {
        let word = u128::from_le_bytes(*window);
        Self((word & KEEP_LOW[len]) | ((len as u128) << LENGTH_SHIFT))
    }

    pub(super) fn bytes(self) -> ([u8; 16], usize) {
        (
            self.0.to_le_bytes(),
            (self.0 >> LENGTH_SHIFT) as usize & 0xF,
        )
    }

    /// Uses hash bits that neither the slot nor the tag of a table reads (the low bits and the top
    /// seven), so the keys of one part spread like a whole table's.
    #[inline]
    pub(super) fn part(self, parts: usize) -> usize {
        let low = self.0 as u64 ^ LOW_SALT;
        let high = (self.0 >> 64) as u64 ^ HIGH_SALT;
        let product = u128::from(low) * u128::from(high);
        let hash = (product as u64) ^ ((product >> 64) as u64);
        (hash >> 36) as usize & (parts - 1)
    }

    #[cfg(test)]
    fn len(self) -> usize {
        (self.0 >> LENGTH_SHIFT) as usize & 0xF
    }
}

/// The top four bits of `key` hold the id count; with more than [`INLINE_IDS`] ids, `ids[0]` is the
/// offset in the spill. Key 0 is an empty slot; ids past the count are zero.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(super) struct Entry {
    key: u128,
    ids: [u32; INLINE_IDS],
}

impl Entry {
    const EMPTY: Self = Self {
        key: 0,
        ids: [0; INLINE_IDS],
    };

    fn holds(&self, key: ShortPieceKey) -> bool {
        #[cfg(test)]
        super::Walks::count_folded_compare();
        const {
            assert!(
                64 < COUNT_SHIFT && LENGTH_SHIFT + 4 <= COUNT_SHIFT,
                "the count must lie in the high half, above the length, to be shifted out"
            );
        }
        debug_assert_eq!(key.0 >> COUNT_SHIFT, 0, "a probe key has no count");
        let differ = self.key ^ key.0;
        (((differ >> 64) as u64) << (128 - COUNT_SHIFT)) | (differ as u64) == 0
    }

    /// False, with nothing appended, for an entry whose ids are in the spill.
    #[inline(always)]
    fn append_inline(&self, out: &mut Vec<u32>) -> bool {
        let count = (self.key >> COUNT_SHIFT) as usize;
        if count > INLINE_IDS {
            return false;
        }
        out.extend_from_slice(&self.ids);
        out.truncate(out.len() - (INLINE_IDS - count));
        true
    }
}

pub(super) struct ShortPieceTable {
    tags: Vec<u8>,
    entries: Vec<Entry>,
    spill: Vec<u32>,
    len: usize,
    mask: usize,
    #[cfg(test)]
    probes: AtomicUsize,
    #[cfg(test)]
    pub(super) probed_inserts: usize,
}

/// Valid only when no clear has occurred since the probe that produced the vacancy.
pub(super) enum VacancyState<'a> {
    Empty,
    Hit(&'a Entry),
    /// Table grew or another key collided into the slot: re-probe required.
    Other,
}

impl ShortPieceTable {
    pub(super) fn new() -> Self {
        Self::with_slots(MIN_SLOTS, THREAD_BACKING_SLOTS)
    }

    pub(super) fn for_entries(entries: usize) -> Self {
        let slots = Self::slots_for(entries);
        Self::with_slots(slots, slots)
    }

    pub(super) fn fitted(mut self) -> Self {
        let slots = Self::slots_for(self.len);
        if slots >= self.slots() {
            if slots > self.slots() {
                self.grow(slots);
            }
            self.tags.shrink_to_fit();
            self.entries.shrink_to_fit();
            return self;
        }
        let mut fitted = Self::for_entries(self.len);
        let mut ids = Vec::with_capacity(MAX_IDS);
        for (slot, entry) in self.entries.iter().enumerate() {
            if self.tags[slot] != EMPTY_TAG {
                ids.clear();
                self.append(entry, &mut ids);
                fitted.insert(ShortPieceKey(entry.key & KEY_MASK), &ids, self.len);
            }
        }
        fitted
    }

    pub(super) const fn slots_for(entries: usize) -> usize {
        let slots = (entries * 4 / 3 + 1).next_power_of_two();
        if slots < MIN_SLOTS {
            MIN_SLOTS
        } else {
            slots
        }
    }

    pub(super) fn with_slots(slots: usize, reserved: usize) -> Self {
        let mut tags = Vec::with_capacity(reserved.max(slots));
        tags.resize(slots, EMPTY_TAG);
        let mut entries = Vec::with_capacity(reserved.max(slots));
        entries.resize(slots, Entry::EMPTY);
        Self {
            tags,
            entries,
            spill: Vec::new(),
            len: 0,
            mask: slots - 1,
            #[cfg(test)]
            probes: AtomicUsize::new(0),
            #[cfg(test)]
            probed_inserts: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn probe_count(&self) -> usize {
        self.probes.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn reset_probe_counts(&mut self) {
        self.probes.store(0, Ordering::Relaxed);
        self.probed_inserts = 0;
    }

    fn backing(&self) -> usize {
        self.entries.capacity()
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn slots(&self) -> usize {
        self.entries.len()
    }

    #[inline(never)]
    pub(super) fn read_through(&self) {
        const LINE_STEP: usize = 64 / size_of::<Entry>();
        const _: () = assert!(LINE_STEP > 0, "an entry wider than a line reads none");
        let mut sum = 0u64;
        for tag in self.tags.iter().step_by(64) {
            sum = sum.wrapping_add(u64::from(*tag));
        }
        for entry in self.entries.iter().step_by(LINE_STEP) {
            sum = sum.wrapping_add(u64::from(entry.ids[0]));
        }
        std::hint::black_box(sum);
    }

    /// Three quarters of the slots, so a probe always ends on an empty slot.
    pub(super) fn fill_bound(&self) -> usize {
        self.entries.len() / 4 * 3
    }

    #[inline(always)]
    fn first_slot(&self, key: ShortPieceKey) -> (usize, u8) {
        self.home(Self::hash_of(key))
    }

    /// The one place that reads a slot and a tag out of a hash.
    #[inline(always)]
    fn home(&self, hash: u64) -> (usize, u8) {
        (hash as usize & self.mask, (hash >> 57) as u8 | 0x80)
    }

    #[inline(always)]
    pub(super) fn hash_of(key: ShortPieceKey) -> u64 {
        let low = key.0 as u64 ^ LOW_SALT;
        let high = (key.0 >> 64) as u64 ^ HIGH_SALT;
        let product = u128::from(low) * u128::from(high);
        (product as u64) ^ ((product >> 64) as u64)
    }

    #[inline(always)]
    pub(super) fn touch_hashed(&self, hash: u64) -> u8 {
        let (slot, _) = self.home(hash);
        self.tags[slot] ^ (self.entries[slot].key as u8)
    }

    /// The walk of [`Self::probe`] is written out: sharing one walk cost every loop that compiles
    /// the probe instructions.
    #[inline(always)]
    pub(super) fn lookup_hashed(
        &self,
        key: ShortPieceKey,
        hash: u64,
        out: &mut Vec<u32>,
    ) -> Option<Vacancy> {
        debug_assert_eq!(hash, Self::hash_of(key));
        let (mut slot, tag) = self.home(hash);
        loop {
            let found = self.tags[slot];
            if found == tag {
                let entry = &self.entries[slot];
                if entry.key & KEY_MASK == key.0 {
                    self.append(entry, out);
                    return None;
                }
            } else if found == EMPTY_TAG {
                return Some(Vacancy {
                    key,
                    slot: slot as u32,
                    mask: self.mask as u32,
                    tag,
                });
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[cfg(test)]
    pub(super) fn ids_into(&self, key: ShortPieceKey, out: &mut Vec<u32>) -> bool {
        self.lookup(key, out).is_none()
    }

    /// A hit appends the piece's ids and returns `None`; a miss returns where the probe ended, for
    /// the insert that follows it.
    #[inline(always)]
    pub(super) fn lookup(&self, key: ShortPieceKey, out: &mut Vec<u32>) -> Option<Vacancy> {
        match self.probe(key) {
            Ok(entry) => {
                self.append(entry, out);
                None
            }
            Err(vacancy) => Some(vacancy),
        }
    }

    #[inline(always)]
    pub(super) fn lookup_folded(&self, key: ShortPieceKey, out: &mut Vec<u32>) -> Option<Vacancy> {
        match self.probe_folded(key) {
            Ok(entry) => {
                self.append(entry, out);
                None
            }
            Err(vacancy) => Some(vacancy),
        }
    }

    /// `Err(None)` for an entry whose ids are in the spill, which [`Self::lookup`] appends off the
    /// loop.
    #[inline(always)]
    pub(super) fn lookup_inline(
        &self,
        key: ShortPieceKey,
        out: &mut Vec<u32>,
    ) -> Result<(), Option<Vacancy>> {
        match self.probe_folded(key) {
            Ok(entry) if entry.append_inline(out) => Ok(()),
            Ok(_) => Err(None),
            Err(vacancy) => Err(Some(vacancy)),
        }
    }

    /// Inline hit returning the matching slot on a spill (`> 4` ids) so the caller can append
    /// off the hot hit path without a second probe.
    #[inline(always)]
    pub(super) fn lookup_inline_slot(
        &self,
        key: ShortPieceKey,
        out: &mut Vec<u32>,
    ) -> Result<(), InlineMiss> {
        let (mut slot, tag) = self.first_slot(key);
        loop {
            let found = self.tags[slot];
            if found == tag {
                let entry = &self.entries[slot];
                if entry.holds(key) {
                    return if entry.append_inline(out) {
                        Ok(())
                    } else {
                        Err(InlineMiss::Spill(slot))
                    };
                }
            } else if found == EMPTY_TAG {
                return Err(InlineMiss::Vacant(Vacancy {
                    key,
                    slot: slot as u32,
                    mask: self.mask as u32,
                    tag,
                }));
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// `slot` is an [`InlineMiss::Spill`] of this table as it is: a grow or clear since the
    /// [`Self::lookup_inline_slot`] that returned it moves or drops the entry.
    pub(super) fn append_spill_at(&self, slot: usize, out: &mut Vec<u32>) {
        let entry = &self.entries[slot];
        let count = (entry.key >> COUNT_SHIFT) as usize;
        debug_assert!(
            self.tags[slot] != EMPTY_TAG && count > INLINE_IDS,
            "a spill slot holds more than INLINE_IDS ids"
        );
        let start = entry.ids[0] as usize;
        debug_assert!(
            start
                .checked_add(count)
                .is_some_and(|end| end <= self.spill.len()),
            "a spill slice lies inside the table as it is"
        );
        out.extend_from_slice(&self.spill[start..start + count]);
    }

    #[inline(always)]
    pub(super) fn probe(&self, key: ShortPieceKey) -> Result<&Entry, Vacancy> {
        self.probe_hashed(key, Self::hash_of(key))
    }

    #[inline(always)]
    pub(super) fn probe_hashed(&self, key: ShortPieceKey, hash: u64) -> Result<&Entry, Vacancy> {
        #[cfg(test)]
        self.probes.fetch_add(1, Ordering::Relaxed);
        debug_assert_eq!(hash, Self::hash_of(key));
        let (mut slot, tag) = self.home(hash);
        loop {
            let found = self.tags[slot];
            if found == tag {
                let entry = &self.entries[slot];
                if entry.key & KEY_MASK == key.0 {
                    return Ok(entry);
                }
            } else if found == EMPTY_TAG {
                return Err(Vacancy {
                    key,
                    slot: slot as u32,
                    mask: self.mask as u32,
                    tag,
                });
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// Valid only when no clear happened since the probe that created `vacancy`: entries are never
    /// removed without a clear or grow.
    #[inline(always)]
    pub(super) fn vacancy_state(&self, vacancy: &Vacancy) -> VacancyState<'_> {
        if vacancy.mask as usize != self.mask {
            return VacancyState::Other;
        }
        let slot = vacancy.slot as usize;
        let found = self.tags[slot];
        if found == EMPTY_TAG {
            VacancyState::Empty
        } else if found == vacancy.tag && self.entries[slot].key & KEY_MASK == vacancy.key.0 {
            VacancyState::Hit(&self.entries[slot])
        } else {
            VacancyState::Other
        }
    }

    /// A walk of its own beside [`Self::probe`]: one walk with the compare as a parameter cost the
    /// uncased block walk instructions.
    #[inline(always)]
    pub(super) fn probe_folded(&self, key: ShortPieceKey) -> Result<&Entry, Vacancy> {
        let (mut slot, tag) = self.first_slot(key);
        loop {
            let found = self.tags[slot];
            if found == tag {
                let entry = &self.entries[slot];
                if entry.holds(key) {
                    return Ok(entry);
                }
            } else if found == EMPTY_TAG {
                return Err(Vacancy {
                    key,
                    slot: slot as u32,
                    mask: self.mask as u32,
                    tag,
                });
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub(super) fn one_or_append(&self, entry: &Entry, out: &mut Vec<u32>) -> Option<u32> {
        if entry.key >> COUNT_SHIFT == 1 {
            return Some(entry.ids[0]);
        }
        self.append(entry, out);
        None
    }

    #[inline(always)]
    pub(super) fn touch(&self, key: ShortPieceKey) -> u8 {
        let (slot, _) = self.first_slot(key);
        self.tags[slot] ^ (self.entries[slot].key as u8)
    }

    #[inline(always)]
    pub(super) fn append(&self, entry: &Entry, out: &mut Vec<u32>) {
        if !entry.append_inline(out) {
            let count = (entry.key >> COUNT_SHIFT) as usize;
            let start = entry.ids[0] as usize;
            out.extend_from_slice(&self.spill[start..start + count]);
        }
    }

    /// The vacancy must be of this table as it is, with no [`Self::clear`] between the probe that
    /// made it and this call: a cleared table keeps its slots, and the copy would sit off its key's
    /// probe path.
    // Keep this body separate from `Self::keep_empty`: delegating reorders the checks and costs
    // instructions on short encodes. A refusal added to one body goes into the other and into
    // `keep_and_keep_empty_share_every_refusal_and_store`.
    #[inline(always)]
    pub(super) fn keep(&mut self, vacancy: Vacancy, entry: &Entry) -> bool {
        let slot = vacancy.slot as usize;
        if (entry.key >> COUNT_SHIFT) as usize > INLINE_IDS
            || vacancy.mask as usize != self.mask
            || self.len >= self.fill_bound()
            || self.tags[slot] != EMPTY_TAG
            || !run_fits(&self.tags, self.mask, slot, self.len)
        {
            return false;
        }
        debug_assert!(
            self.occupied_up_to(vacancy.key, slot),
            "a vacancy of the table as it is: no clear between the probe and the copy"
        );
        self.tags[slot] = vacancy.tag;
        self.entries[slot] = *entry;
        self.len += 1;
        true
    }

    /// [`Self::keep`] where the caller already verified `vacancy.mask == self.mask` and
    /// `self.tags[vacancy.slot] == EMPTY_TAG` via [`Self::vacancy_state`].
    #[inline(always)]
    pub(super) fn keep_empty(&mut self, vacancy: Vacancy, entry: &Entry) -> bool {
        let slot = vacancy.slot as usize;
        debug_assert_eq!(vacancy.mask as usize, self.mask);
        debug_assert_eq!(self.tags[slot], EMPTY_TAG);
        if (entry.key >> COUNT_SHIFT) as usize > INLINE_IDS
            || self.len >= self.fill_bound()
            || !run_fits(&self.tags, self.mask, slot, self.len)
        {
            return false;
        }
        debug_assert!(
            self.occupied_up_to(vacancy.key, slot),
            "a vacancy of the table as it is: no clear between the probe and the copy"
        );
        self.tags[slot] = vacancy.tag;
        self.entries[slot] = *entry;
        self.len += 1;
        true
    }

    pub(super) fn insert(&mut self, key: ShortPieceKey, ids: &[u32], bound: usize) -> bool {
        #[cfg(test)]
        {
            self.probed_inserts += 1;
        }
        if ids.is_empty() || ids.len() > MAX_IDS {
            return false;
        }
        if self.len >= self.fill_bound() {
            if self.slots() >= Self::slots_for(bound) {
                return false;
            }
            self.grow(Self::slots_for(bound));
        }
        let (mut slot, tag) = self.first_slot(key);
        while self.tags[slot] != EMPTY_TAG {
            if self.tags[slot] == tag && self.entries[slot].key & KEY_MASK == key.0 {
                return true;
            }
            slot = (slot + 1) & self.mask;
        }
        if !run_fits(&self.tags, self.mask, slot, self.len) {
            return false;
        }
        self.store(slot, tag, key, ids);
        true
    }

    /// The vacancy must be of this table as it is, with no [`Self::clear`] between the
    /// [`Self::lookup`] that made it and this call; a caller that cleared inserts by probing.
    pub(super) fn insert_at(&mut self, vacancy: Vacancy, ids: &[u32], bound: usize) -> bool {
        let slot = vacancy.slot as usize;
        if vacancy.mask as usize == self.mask
            && self.len < self.fill_bound()
            && self.tags[slot] == EMPTY_TAG
            && !ids.is_empty()
            && ids.len() <= MAX_IDS
        {
            if !run_fits(&self.tags, self.mask, slot, self.len) {
                return false;
            }
            debug_assert!(
                self.occupied_up_to(vacancy.key, slot),
                "a vacancy of the table as it is: no clear between the probe and the insert"
            );
            self.store(slot, vacancy.tag, vacancy.key, ids);
            return true;
        }
        self.insert(vacancy.key, ids, bound)
    }

    fn occupied_up_to(&self, key: ShortPieceKey, slot: usize) -> bool {
        let (mut at, _) = self.first_slot(key);
        while at != slot {
            if self.tags[at] == EMPTY_TAG {
                return false;
            }
            at = (at + 1) & self.mask;
        }
        true
    }

    #[inline(always)]
    fn store(&mut self, slot: usize, tag: u8, key: ShortPieceKey, ids: &[u32]) {
        let inline = match *ids {
            [a] => [a, 0, 0, 0],
            [a, b] => [a, b, 0, 0],
            [a, b, c] => [a, b, c, 0],
            [a, b, c, d] => [a, b, c, d],
            _ => {
                let at = self.spill.len() as u32;
                self.spill.extend_from_slice(ids);
                [at, 0, 0, 0]
            }
        };
        self.tags[slot] = tag;
        self.entries[slot] = Entry {
            key: key.0 | ((ids.len() as u128) << COUNT_SHIFT),
            ids: inline,
        };
        self.len += 1;
    }

    fn grow(&mut self, most: usize) {
        let old = self.entries.len();
        let slots = if old == MIN_SLOTS && self.backing() >= FIRST_GROWTH_SLOTS {
            FIRST_GROWTH_SLOTS
        } else if old < GROW_BY_FOUR_UP_TO {
            old * 4
        } else {
            old * 2
        }
        .min(most);
        self.tags.resize(slots, EMPTY_TAG);
        self.entries.resize(slots, Entry::EMPTY);
        self.mask = slots - 1;
        self.place_again(old);
    }

    /// The walk starts at an empty slot, so it cuts no run in two.
    fn place_again(&mut self, old: usize) {
        let start = self.tags[..old]
            .iter()
            .position(|&tag| tag == EMPTY_TAG)
            .unwrap_or(0);
        for step in 0..old {
            let slot = (start + step) & (old - 1);
            let tag = self.tags[slot];
            if tag == EMPTY_TAG {
                continue;
            }
            let entry = self.entries[slot];
            let (mut to, _) = self.first_slot(ShortPieceKey(entry.key & KEY_MASK));
            self.tags[slot] = EMPTY_TAG;
            while self.tags[to] != EMPTY_TAG {
                to = (to + 1) & self.mask;
            }
            self.tags[to] = tag;
            self.entries[to] = entry;
        }
    }

    /// Only the tags are cleared: an empty tag is an empty slot whatever its entry holds.
    pub(super) fn clear(&mut self, bound: usize) {
        let slots = Self::slots_for(bound);
        if self.slots() > slots {
            if self.entries.capacity() > THREAD_BACKING_SLOTS.max(slots) {
                *self = Self::with_slots(slots, THREAD_BACKING_SLOTS);
                return;
            }
            self.tags.truncate(slots);
            self.entries.truncate(slots);
            self.mask = slots - 1;
        }
        self.tags.fill(EMPTY_TAG);
        self.spill.clear();
        self.len = 0;
    }

    #[cfg(test)]
    fn mean_probes(&self) -> f64 {
        let mut probes = 0usize;
        for (slot, &tag) in self.tags.iter().enumerate() {
            if tag == EMPTY_TAG {
                continue;
            }
            let (first, _) = self.first_slot(ShortPieceKey(self.entries[slot].key & KEY_MASK));
            probes += (slot.wrapping_sub(first) & self.mask) + 1;
        }
        probes as f64 / self.len.max(1) as f64
    }
}

pub(crate) struct ShortVocab {
    table: ShortPieceTable,
    /// Whether the table took every piece of 1 to [`SHORT_PIECE_MAX_BYTES`] bytes the seed read.
    took_every: bool,
    /// Each at least [`SHORT_PIECE_MAX_BYTES`]: no longer text is a piece of that kind.
    longest: Longest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Longest {
    any: usize,
    prefixed: usize,
}

impl Longest {
    const SHORT: Self = Self {
        any: SHORT_PIECE_MAX_BYTES,
        prefixed: SHORT_PIECE_MAX_BYTES,
    };

    #[cold]
    #[inline(never)]
    fn measure(&mut self, piece: &str, prefix: &str) {
        self.any = self.any.max(piece.len());
        if piece.starts_with(prefix) {
            self.prefixed = self.prefixed.max(piece.len());
        }
    }
}

impl ShortVocab {
    pub(crate) fn of<'a>(
        vocab: impl Iterator<Item = (&'a str, u32)> + Clone,
        prefix: &str,
    ) -> Self {
        let short =
            |(piece, id): (&'a str, u32)| ShortPieceKey::of(piece.as_bytes()).map(|key| (key, id));
        let count = vocab.clone().filter_map(short).count();
        let mut table = ShortPieceTable::for_entries(count);
        let mut took_every = true;
        let mut longest = Longest::SHORT;
        for (piece, id) in vocab {
            match ShortPieceKey::of(piece.as_bytes()) {
                Some(key) => took_every &= table.insert(key, &[id], count),
                None => longest.measure(piece, prefix),
            }
        }
        Self {
            table,
            took_every,
            longest,
        }
    }

    /// `prefixed` must be set only for a text that starts with the seed's prefix; this function
    /// cannot test it.
    #[inline(always)]
    pub(crate) fn id_of_kind(
        &self,
        text: &str,
        prefixed: bool,
        map: impl FnOnce(&str) -> Option<u32>,
    ) -> Option<u32> {
        self.id(text, |text| self.map_within(text, prefixed, map))
    }

    #[inline(never)]
    fn map_within(
        &self,
        text: &str,
        prefixed: bool,
        map: impl FnOnce(&str) -> Option<u32>,
    ) -> Option<u32> {
        let longest = if prefixed {
            self.longest.prefixed
        } else {
            self.longest.any
        };
        if text.len() > longest {
            return None;
        }
        map(text)
    }

    #[inline(always)]
    pub(crate) fn id(&self, text: &str, map: impl FnOnce(&str) -> Option<u32>) -> Option<u32> {
        let Some(key) = ShortPieceKey::of(text.as_bytes()) else {
            return map(text);
        };
        match self.table.probe(key) {
            Ok(entry) => Some(entry.ids[0]),
            Err(_) if self.took_every => None,
            Err(_) => map(text),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(piece: &[u8]) -> ShortPieceKey {
        ShortPieceKey::of(piece).expect("a short piece")
    }

    fn ids_of(table: &ShortPieceTable, piece: &[u8]) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        table.ids_into(key(piece), &mut out).then_some(out)
    }

    fn homed(slots: usize, wanted: &[(usize, usize)]) -> Vec<Vec<[u8; 8]>> {
        let mut group = vec![usize::MAX; slots];
        for (i, &(home, _)) in wanted.iter().enumerate() {
            group[home] = i;
        }
        let mut found = vec![Vec::new(); wanted.len()];
        let mut left: usize = wanted.iter().map(|&(_, count)| count).sum();
        for piece in (0u64..).map(u64::to_le_bytes) {
            if left == 0 {
                break;
            }
            let i = group[ShortPieceTable::hash_of(key(&piece)) as usize & (slots - 1)];
            if i != usize::MAX && found[i].len() < wanted[i].1 {
                found[i].push(piece);
                left -= 1;
            }
        }
        found
    }

    #[test]
    fn a_probe_reads_no_more_slots_than_its_count() {
        use super::super::PROBE_SLOTS;
        const BOUND: usize = 1 << 20;
        let sharing = homed(4_096, &[(0, PROBE_SLOTS)]).remove(0);
        let (stored, past) = sharing.split_at(PROBE_SLOTS - 1);
        let mut table = ShortPieceTable::new();
        for (i, piece) in stored.iter().enumerate() {
            assert!(table.insert(key(piece), &[i as u32], BOUND));
        }
        assert_eq!(table.slots(), 4_096);
        let vacancy = table
            .lookup(key(&past[0]), &mut Vec::new())
            .expect("a miss");
        assert!(!table.insert_at(vacancy, &[7], BOUND));
        assert_eq!(table.len(), PROBE_SLOTS - 1);
        assert_eq!(ids_of(&table, &past[0]), None);
        let last = stored.last().expect("stored pieces");
        assert_eq!(ids_of(&table, last), Some(vec![PROBE_SLOTS as u32 - 2]));
    }

    #[test]
    fn a_store_between_two_runs_counts_the_run_it_would_join() {
        use super::super::PROBE_SLOTS;
        const BOUND: usize = 1 << 20;
        let half = PROBE_SLOTS / 2;
        let found = homed(
            4_096,
            &[
                (0, half),
                (half + 1, half - 1),
                (2_048, half),
                (2_048 + half + 1, half - 2),
                (half, 1),
                (2_048 + half, 1),
            ],
        );
        let mut table = ShortPieceTable::new();
        for (i, piece) in found[..4].iter().flatten().enumerate() {
            assert!(table.insert(key(piece), &[i as u32], BOUND));
        }
        assert_eq!(table.slots(), 4_096);
        let (joins, short_of) = (&found[4][0], &found[5][0]);
        let mut other = ShortPieceTable::new();
        assert!(other.insert(key(joins), &[7], BOUND));
        let Ok(entry) = other.probe(key(joins)) else {
            panic!("the other table holds the piece");
        };
        let vacancy = table.lookup(key(joins), &mut Vec::new()).expect("a miss");
        assert!(!table.keep(vacancy, entry));
        assert!(!table.insert(key(joins), &[7], BOUND));
        assert_eq!(ids_of(&table, joins), None);
        assert!(table.insert(key(short_of), &[8], BOUND));
        assert_eq!(ids_of(&table, short_of), Some(vec![8]));
        assert_eq!(table.len(), 2 * PROBE_SLOTS - 2);
    }

    #[test]
    fn a_run_across_the_end_of_the_table_counts_its_slots_on_both_sides() {
        use super::super::PROBE_SLOTS;
        const BOUND: usize = 1 << 20;
        let half = PROBE_SLOTS / 2;
        let found = homed(
            4_096,
            &[
                (4_096 - half, PROBE_SLOTS),
                (4_096 - half + 1, half - 2),
                (0, half + 1),
                (4_095, 1),
            ],
        );
        let (run, past) = found[0].split_at(PROBE_SLOTS - 1);
        let mut behind = ShortPieceTable::new();
        for (i, piece) in run.iter().enumerate() {
            assert!(behind.insert(key(piece), &[i as u32], BOUND));
        }
        assert_eq!(behind.slots(), 4_096);
        assert!(!behind.insert(key(&past[0]), &[7], BOUND));
        assert_eq!(ids_of(&behind, &past[0]), None);
        let mut ahead = ShortPieceTable::new();
        for (i, piece) in found[1].iter().chain(&found[2]).enumerate() {
            assert!(ahead.insert(key(piece), &[i as u32], BOUND));
        }
        assert_eq!(ahead.slots(), 4_096);
        assert!(!ahead.insert(key(&found[3][0]), &[7], BOUND));
        assert_eq!(ids_of(&ahead, &found[3][0]), None);
        assert_eq!(behind.len() + ahead.len(), 2 * PROBE_SLOTS - 2);
    }

    #[test]
    fn an_insert_that_grows_the_table_first_refuses_a_piece_past_the_count() {
        use super::super::PROBE_SLOTS;
        const BOUND: usize = 1 << 20;
        let sharing = homed(8_192, &[(0, PROBE_SLOTS)]).remove(0);
        let (run, past) = sharing.split_at(PROBE_SLOTS - 1);
        let mut homes: Vec<(usize, usize)> = (0..1_024)
            .flat_map(|i| [(1_024 + 3 * i, 1), (1_025 + 3 * i, 1)])
            .collect();
        homes.push((1_026, 1));
        let alone = homed(4_096, &homes);
        let mut table = ShortPieceTable::new();
        for (i, piece) in run.iter().chain(alone.iter().flatten()).enumerate() {
            assert!(table.insert(key(piece), &[i as u32], BOUND));
        }
        assert_eq!((table.slots(), table.len()), (4_096, table.fill_bound()));
        let vacancy = table
            .lookup(key(&past[0]), &mut Vec::new())
            .expect("a miss");
        assert!(!table.insert_at(vacancy, &[7], BOUND));
        assert_eq!(table.slots(), 8_192);
        assert_eq!(ids_of(&table, &past[0]), None);
        for (i, piece) in run.iter().chain(alone.iter().flatten()).enumerate() {
            assert_eq!(ids_of(&table, piece), Some(vec![i as u32]));
        }
    }

    #[test]
    fn an_empty_piece_and_one_past_the_bound_have_no_key() {
        assert_eq!(ShortPieceKey::of(b""), None);
        assert_eq!(ShortPieceKey::of(&[b'a'; 16]), None);
        assert_eq!(key(&[b'a'; 15]).len(), 15);
        assert_eq!(key(b"a").len(), 1);
    }

    #[test]
    fn keys_tell_pieces_apart_by_bytes_and_by_length() {
        assert_ne!(key(b"a"), key(b"b"));
        assert_ne!(key(b"a"), key(b"a\0"));
        assert_ne!(key(b"\0"), key(b"\0\0"));
        assert_eq!(key(b"hello"), key(b"hello"));
        assert_ne!(key(&[b'a'; 15]), key(&[b'a'; 14]));
    }

    #[test]
    fn a_key_is_the_pieces_bytes_and_its_length_for_every_length() {
        let piece: Vec<u8> = (1..=15).map(|b| b * 17).collect();
        for len in 1..=15 {
            let mut copied = [0u8; 16];
            copied[..len].copy_from_slice(&piece[..len]);
            let expected = u128::from_le_bytes(copied) | ((len as u128) << LENGTH_SHIFT);
            assert_eq!(key(&piece[..len]).0, expected, "{len}");
            let last = &piece[15 - len..];
            let mut copied = [0u8; 16];
            copied[..len].copy_from_slice(last);
            let expected = u128::from_le_bytes(copied) | ((len as u128) << LENGTH_SHIFT);
            assert_eq!(key(last).0, expected, "{len} from the end");
        }
    }

    #[test]
    fn a_key_read_from_the_text_equals_the_pieces_own_key() {
        let text: Vec<u8> = (0..40u8)
            .map(|b| b.wrapping_mul(37).wrapping_add(11))
            .collect();
        for start in 0..=text.len() {
            for len in 0..=17 {
                let end = (start + len).min(text.len());
                assert_eq!(
                    ShortPieceKey::at(&text, start, end),
                    ShortPieceKey::of(&text[start..end]),
                    "{start}+{len}"
                );
            }
        }
        assert_eq!(ShortPieceKey::at(&text, 5, 4), None);
    }

    #[test]
    fn a_key_by_the_one_read_is_the_texts_key_or_none_near_the_end() {
        let text: Vec<u8> = (0..40u8)
            .map(|b| b.wrapping_mul(37).wrapping_add(11))
            .collect();
        for start in 0..=text.len() {
            for len in 0..=17 {
                let end = (start + len).min(text.len());
                let expected = if text.len() - start >= 16 {
                    ShortPieceKey::at(&text, start, end)
                } else {
                    None
                };
                assert_eq!(
                    ShortPieceKey::in_window(&text, start, end),
                    expected,
                    "{start}+{len}"
                );
            }
        }
        assert_eq!(ShortPieceKey::in_window(&text, 5, 4), None);
    }

    #[test]
    fn the_folded_read_answers_as_the_read_of_the_other_walks() {
        let edges = [
            (0, usize::MAX),
            (usize::MAX, 0),
            (usize::MAX - 3, 5),
            (10, 10 + (1 << 16) + 3),
            (41, 42),
            (100, 101),
        ];
        for len in 0..=40usize {
            let text: Vec<u8> = (0..len)
                .map(|i| (i as u8).wrapping_mul(37) ^ 0xA5)
                .collect();
            for start in 0..=len + 2 {
                for end in 0..=len + 2 {
                    assert_eq!(
                        ShortPieceKey::at_folded(&text, start, end),
                        ShortPieceKey::at(&text, start, end),
                        "{len}: {start}..{end}"
                    );
                }
            }
            for (start, end) in edges {
                assert_eq!(
                    ShortPieceKey::at_folded(&text, start, end),
                    ShortPieceKey::at(&text, start, end),
                    "{len}: {start}..{end}"
                );
            }
        }
    }

    #[test]
    fn an_entry_is_its_keys_at_every_count_and_no_key_next_to_it() {
        let long = key(&[0xFF; 15]);
        let mut other = [0xFF; 15];
        other[14] = 0x7F;
        let short = key(&[0x41]);
        let nine = key(&[0x41, 0, 0, 0, 0, 0, 0, 0, 0]);
        let high_of_low = key(&[0x41, 0, 0, 0, 0, 0, 0, 0x80, 0]);
        let low_of_low = key(&[0x40, 0, 0, 0, 0, 0, 0, 0, 0]);
        for count in 1..=MAX_IDS as u128 {
            for (stored, same, near) in [
                (long, long, key(&other)),
                (short, short, nine),
                (nine, nine, short),
                (nine, nine, high_of_low),
                (high_of_low, high_of_low, nine),
                (nine, nine, low_of_low),
            ] {
                let entry = Entry {
                    key: stored.0 | (count << COUNT_SHIFT),
                    ids: [0; INLINE_IDS],
                };
                assert!(entry.holds(same), "{count}");
                assert!(!entry.holds(near), "{count}");
            }
        }
    }

    #[test]
    fn the_folded_probe_answers_as_the_probe() {
        const BOUND: usize = 1 << 20;
        const SLOTS: usize = 4_096;
        let mut groups = homed(SLOTS, &[(0, 300), (SLOTS - 1, 4), (700, 2), (701, 2)]);
        let mut table = ShortPieceTable::with_slots(SLOTS, SLOTS);
        let from_zero = groups.remove(0);
        let mut by_tag = vec![Vec::new(); 256];
        for piece in &from_zero {
            by_tag[usize::from(table.first_slot(key(piece)).1)].push(*piece);
        }
        let alike = by_tag
            .into_iter()
            .find(|pieces| pieces.len() >= 3)
            .expect("three of 300 pieces share a tag");
        let mut stored = vec![alike[0], alike[1]];
        let mut absent = vec![alike[2]];
        stored.extend(
            from_zero
                .iter()
                .copied()
                .filter(|piece| !alike[..3].contains(piece))
                .take(4),
        );
        for group in &groups {
            let (last, rest) = group.split_last().expect("a group of pieces");
            stored.extend_from_slice(rest);
            absent.push(*last);
        }
        for (i, piece) in stored.iter().enumerate() {
            let count = if i % 3 == 0 { INLINE_IDS + 2 } else { 1 };
            let ids: Vec<u32> = (0..count as u32).map(|n| i as u32 * 16 + n).collect();
            assert!(table.insert(key(piece), &ids, BOUND));
        }
        assert_eq!(table.slots(), SLOTS);
        for piece in &stored {
            match (table.probe_folded(key(piece)), table.probe(key(piece))) {
                (Ok(folded), Ok(masked)) => assert!(std::ptr::eq(folded, masked), "{piece:?}"),
                _ => panic!("a stored piece is found by both probes: {piece:?}"),
            }
        }
        for piece in &absent {
            match (table.probe_folded(key(piece)), table.probe(key(piece))) {
                (Err(folded), Err(masked)) => assert_eq!(
                    (folded.key, folded.slot, folded.mask, folded.tag),
                    (masked.key, masked.slot, masked.mask, masked.tag),
                    "{piece:?}"
                ),
                _ => panic!("an absent piece is missed by both probes: {piece:?}"),
            }
        }
    }

    #[test]
    fn a_fitted_table_stands_in_the_slots_for_its_pieces_and_reserves_none() {
        let small = || ShortPieceTable::with_slots(MIN_SLOTS, FIRST_GROWTH_SLOTS);
        let fitted = [
            (ShortPieceTable::for_entries(48), 1),
            (small(), 1),
            (small(), 48),
        ]
        .map(|(mut table, pieces)| {
            for i in 0..pieces {
                table.insert(key(&word(i)), &[1, 2, 3, 4, 5], 48);
            }
            let table = table.fitted();
            let ids = ids_of(&table, &word(0));
            (table.slots(), table.backing(), table.tags.capacity(), ids)
        });
        let ids = Some(vec![1, 2, 3, 4, 5]);
        let one = (MIN_SLOTS, MIN_SLOTS, MIN_SLOTS, ids.clone());
        assert_eq!(fitted, [one.clone(), one, (128, 128, 128, ids)]);
    }

    #[test]
    fn a_short_vocabulary_answers_its_pieces_and_sends_longer_texts_to_the_map() {
        let pieces: Vec<String> = (0..20_000)
            .map(|i| String::from_utf8(word(i)).expect("a word"))
            .collect();
        let vocab = ShortVocab::of(
            pieces.iter().zip(0u32..).map(|(p, id)| (p.as_str(), id)),
            "##",
        );
        for (id, piece) in (0u32..).zip(&pieces) {
            assert_eq!(vocab.id(piece, |_| panic!("the map asked")), Some(id));
        }
        assert_eq!(
            vocab.id("zzzzzzzzzzzzzz", |_| panic!("the map asked")),
            None
        );
        let long = "a piece of 16 bytes";
        assert_eq!(vocab.id(long, |text| (text == long).then_some(7)), Some(7));
    }

    #[test]
    fn a_short_vocabulary_asks_the_map_up_to_its_longest_piece_of_a_kind() {
        let pieces = ["ab", "##cd", "a piece of 20 bytes.", "##of 17 bytes now"];
        assert_eq!((pieces[2].len(), pieces[3].len()), (20, 17));
        let vocab = ShortVocab::of(pieces.iter().copied().zip(0u32..), "##");
        let asked = |len: usize, prefixed: bool| {
            let text = if prefixed {
                format!("##{}", "x".repeat(len - 2))
            } else {
                "x".repeat(len)
            };
            asks(&vocab, &text, prefixed)
        };
        for (len, any, prefixed) in [(16, 1, 1), (17, 1, 1), (18, 1, 0), (20, 1, 0), (21, 0, 0)] {
            assert_eq!(asked(len, false), any, "any text of {len} bytes");
            assert_eq!(asked(len, true), prefixed, "a prefixed text of {len} bytes");
        }
        for (id, piece) in (0u32..).zip(pieces) {
            let prefixed = piece.starts_with("##");
            let found = vocab.id_of_kind(piece, prefixed, |text| (text == piece).then_some(id));
            assert_eq!(found, Some(id), "{piece}");
        }
        let short = ShortVocab::of(["ab", "##cd"].into_iter().zip(0u32..), "##");
        assert_eq!(
            short.longest,
            Longest {
                any: SHORT_PIECE_MAX_BYTES,
                prefixed: SHORT_PIECE_MAX_BYTES,
            }
        );
        assert_eq!(
            short.id_of_kind(&"x".repeat(16), false, |_| panic!("the map asked")),
            None
        );
    }

    fn asks(vocab: &ShortVocab, text: &str, prefixed: bool) -> usize {
        let mut asks = 0;
        vocab.id_of_kind(text, prefixed, |_| {
            asks += 1;
            None
        });
        asks
    }

    #[test]
    fn a_short_vocabulary_bounds_the_map_by_bytes_of_pieces_beyond_ascii() {
        let wide = "\u{3b1}\u{3b2}\u{3b3}\u{3b4}\u{3b5}\u{3b6}\u{3b7}\u{3b8}\u{3b9}";
        let prefixed = "##\u{3b1}\u{3b2}\u{3b3}\u{3b4}\u{3b5}\u{3b6}\u{3b7}\u{3b8}";
        let pieces = ["ab", "##cd", "sixteen bytes ok", wide, prefixed];
        assert_eq!((pieces[2].len(), wide.len(), prefixed.len()), (16, 18, 18));
        assert!(wide.chars().count() < 16 && prefixed.chars().count() < 16);
        let vocab = ShortVocab::of(pieces.iter().copied().zip(0u32..), "##");
        for (id, piece) in (0u32..).zip(pieces) {
            let kind = piece.starts_with("##");
            let found = vocab.id_of_kind(piece, kind, |text| (text == piece).then_some(id));
            assert_eq!(found, Some(id), "{piece}");
        }
        assert_eq!(asks(&vocab, &"x".repeat(18), false), 1);
        assert_eq!(asks(&vocab, &"x".repeat(19), false), 0);
        assert_eq!(asks(&vocab, &format!("##{}", "x".repeat(16)), true), 1);
        assert_eq!(asks(&vocab, &format!("##{}", "x".repeat(17)), true), 0);
    }

    #[test]
    fn a_prefixed_piece_longer_than_every_other_bounds_any_text() {
        let longest = "##abcdefghijklmnopqrst";
        let pieces = ["ab", "a piece, 17 bytes", longest];
        assert_eq!((pieces[1].len(), longest.len()), (17, 22));
        let vocab = ShortVocab::of(pieces.iter().copied().zip(0u32..), "##");
        let found = vocab.id_of_kind(longest, false, |text| (text == longest).then_some(2));
        assert_eq!(found, Some(2));
        assert_eq!(asks(&vocab, &"x".repeat(22), false), 1);
        assert_eq!(asks(&vocab, &"x".repeat(23), false), 0);
    }

    #[test]
    fn a_short_vocabulary_that_refused_a_piece_asks_the_map_for_the_texts_it_lacks() {
        let mut table = ShortPieceTable::for_entries(1);
        assert!(table.insert(key(b"held"), &[3], 1));
        let vocab = ShortVocab {
            table,
            took_every: false,
            longest: Longest::SHORT,
        };
        assert_eq!(vocab.id("held", |_| panic!("the map asked")), Some(3));
        assert_eq!(
            vocab.id("refused", |text| (text == "refused").then_some(9)),
            Some(9)
        );
        assert_eq!(vocab.id("no piece", |_| None), None);
    }

    #[test]
    fn a_seed_past_the_probe_run_answers_the_pieces_it_refused_from_the_map() {
        use super::super::PROBE_SLOTS;
        let n = PROBE_SLOTS + 10;
        let slots = ShortPieceTable::slots_for(n);
        let pieces: Vec<String> = (0u64..)
            .map(|i| format!("p{i}"))
            .filter(|p| ShortPieceTable::hash_of(key(p.as_bytes())) as usize & (slots - 1) == 0)
            .take(n)
            .collect();
        let vocab = ShortVocab::of(
            pieces.iter().zip(0u32..).map(|(p, id)| (p.as_str(), id)),
            "##",
        );
        assert!(!vocab.took_every);
        assert_eq!(vocab.table.len(), PROBE_SLOTS - 1);
        let (taken, refused) = pieces.split_at(PROBE_SLOTS - 1);
        for (id, piece) in (0u32..).zip(taken) {
            assert_eq!(vocab.id(piece, |_| panic!("the map asked")), Some(id));
        }
        for (id, piece) in (PROBE_SLOTS as u32 - 1..).zip(refused) {
            assert_eq!(
                vocab.id(piece, |text| (text == piece.as_str()).then_some(id)),
                Some(id)
            );
        }
        assert_eq!(vocab.id("no piece", |_| None), None);
    }

    #[test]
    fn a_refused_short_piece_is_asked_of_the_map_past_a_piece_of_16_bytes() {
        use super::super::PROBE_SLOTS;
        let n = PROBE_SLOTS + 10;
        let slots = ShortPieceTable::slots_for(n);
        let mut pieces: Vec<String> = (0u64..)
            .map(|i| format!("##p{i}"))
            .filter(|p| ShortPieceTable::hash_of(key(p.as_bytes())) as usize & (slots - 1) == 0)
            .take(n)
            .collect();
        let sixteen = "sixteen bytes ok";
        assert_eq!(sixteen.len(), SHORT_PIECE_MAX_BYTES + 1);
        pieces.push(sixteen.to_owned());
        let vocab = ShortVocab::of(
            pieces.iter().zip(0u32..).map(|(p, id)| (p.as_str(), id)),
            "##",
        );
        assert!(!vocab.took_every);
        let refused = &pieces[PROBE_SLOTS - 1..n];
        for (id, piece) in (PROBE_SLOTS as u32 - 1..).zip(refused) {
            assert!(vocab.table.probe(key(piece.as_bytes())).is_err(), "{piece}");
            let found =
                vocab.id_of_kind(piece, true, |text| (text == piece.as_str()).then_some(id));
            assert_eq!(found, Some(id), "{piece}");
        }
        let found = vocab.id_of_kind(sixteen, false, |text| (text == sixteen).then_some(n as u32));
        assert_eq!(found, Some(n as u32));
        assert_eq!(asks(&vocab, &"x".repeat(17), false), 0);
        assert_eq!(asks(&vocab, &format!("##{}", "x".repeat(14)), true), 0);
    }

    #[test]
    fn a_table_starts_empty_and_answers_what_it_was_given() {
        let mut table = ShortPieceTable::new();
        assert_eq!(table.len(), 0);
        assert_eq!(table.slots(), MIN_SLOTS);
        assert_eq!(ids_of(&table, b"a"), None);
        assert!(table.insert(key(b"a"), &[7], 3));
        assert!(table.insert(key(&[b'z'; 15]), &[1, 2], 3));
        assert!(table.insert(key(&[0xFF; 15]), &[3, 4, 5, 6], 3));
        assert_eq!(table.len(), 3);
        assert_eq!(ids_of(&table, b"a"), Some(vec![7]));
        assert_eq!(ids_of(&table, &[b'z'; 15]), Some(vec![1, 2]));
        assert_eq!(ids_of(&table, &[0xFF; 15]), Some(vec![3, 4, 5, 6]));
        assert_eq!(ids_of(&table, b"b"), None);
        assert_eq!(ids_of(&table, &[b'z'; 14]), None);
        assert_eq!(ids_of(&table, b"a\0"), None);
    }

    #[test]
    fn an_entry_of_one_id_answers_it_and_one_of_more_appends_its_ids() {
        let mut table = ShortPieceTable::new();
        assert!(table.insert(key(b"a"), &[7], 3));
        assert!(table.insert(key(b"b"), &[1, 2], 3));
        let mut out = vec![9];
        let entry = table.probe(key(b"a")).ok().expect("stored");
        assert_eq!(table.one_or_append(entry, &mut out), Some(7));
        assert_eq!(out, [9]);
        let entry = table.probe(key(b"b")).ok().expect("stored");
        assert_eq!(table.one_or_append(entry, &mut out), None);
        assert_eq!(out, [9, 1, 2]);
    }

    #[test]
    fn a_key_gives_back_the_bytes_of_its_piece() {
        let piece: Vec<u8> = (1..=15u8).map(|b| b.wrapping_mul(37)).collect();
        for len in 1..=15 {
            let (bytes, length) = key(&piece[..len]).bytes();
            assert_eq!(&bytes[..length], &piece[..len], "{len}");
        }
    }

    #[test]
    fn five_ids_and_more_spill_and_read_back_whole() {
        let mut table = ShortPieceTable::for_entries(4);
        let fifteen: Vec<u32> = (100..115).collect();
        assert!(table.insert(key(&[0x80; 15]), &fifteen, 4));
        assert!(table.insert(key(b"abcde"), &[1, 2, 3, 4, 5], 4));
        assert!(table.insert(key(b"abcd"), &[1, 2, 3, 4], 4));
        assert_eq!(ids_of(&table, &[0x80; 15]), Some(fifteen));
        assert_eq!(ids_of(&table, b"abcde"), Some(vec![1, 2, 3, 4, 5]));
        assert_eq!(ids_of(&table, b"abcd"), Some(vec![1, 2, 3, 4]));
        assert_eq!(table.spill.len(), 20);
    }

    #[test]
    fn an_inline_lookup_appends_inline_ids_and_hands_the_other_pieces_back() {
        let mut table = ShortPieceTable::for_entries(4);
        assert!(table.insert(key(b"abcd"), &[1, 2, 3, 4], 4));
        assert!(table.insert(key(b"abcde"), &[1, 2, 3, 4, 5], 4));
        let mut out = vec![9];
        assert!(table.lookup_inline(key(b"abcd"), &mut out).is_ok());
        assert_eq!(out, [9, 1, 2, 3, 4]);
        assert!(matches!(
            table.lookup_inline(key(b"abcde"), &mut out),
            Err(None)
        ));
        assert_eq!(out, [9, 1, 2, 3, 4]);
        let Err(Some(vacancy)) = table.lookup_inline(key(b"new"), &mut out) else {
            panic!("a miss with its vacancy");
        };
        assert_eq!(out, [9, 1, 2, 3, 4]);
        assert!(table.insert_at(vacancy, &[7], 4));
        assert_eq!(ids_of(&table, b"new"), Some(vec![7]));
        assert!(table.lookup(key(b"abcde"), &mut out).is_none());
        assert_eq!(out, [9, 1, 2, 3, 4, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn ids_are_appended_after_what_the_buffer_held() {
        let mut table = ShortPieceTable::for_entries(1);
        table.insert(key(b"x"), &[9, 8], 1);
        let mut out = vec![1];
        assert!(table.ids_into(key(b"x"), &mut out));
        assert_eq!(out, [1, 9, 8]);
    }

    #[test]
    fn no_ids_or_too_many_are_refused() {
        let mut table = ShortPieceTable::for_entries(1);
        assert!(!table.insert(key(b"x"), &[], 1));
        assert!(!table.insert(key(b"y"), &[0; 16], 1));
        assert!(table.insert(key(b"z"), &[0; 15], 1));
        assert_eq!(table.len(), 1);
    }

    #[test]
    fn a_table_starts_small_grows_by_four_then_doubles_and_refuses_at_its_bound() {
        let mut table = ShortPieceTable::for_entries(0);
        let bound = 1000;
        let fifteen: Vec<u32> = (100..115).collect();
        assert!(table.insert(key(&[0x80; 15]), &fifteen, bound));
        assert!(table.insert(key(b"abcde"), &[1, 2, 3, 4, 5], bound));
        let mut sizes = vec![table.slots()];
        let mut stored: usize = 2;
        while table.insert(key(&stored.to_le_bytes()), &[stored as u32], bound) {
            stored += 1;
            if table.slots() != *sizes.last().expect("one size") {
                sizes.push(table.slots());
            }
        }
        assert_eq!(sizes, [64, 256, 1024, 2048]);
        assert_eq!(table.slots(), ShortPieceTable::slots_for(bound));
        assert_eq!(stored, table.fill_bound());
        assert_eq!(table.len(), stored);
        assert!(table.fill_bound() >= bound);
        assert!(!table.insert(key(b"one more"), &[1], bound));
        assert_eq!(ids_of(&table, b"one more"), None);
        assert_eq!(ids_of(&table, &[0x80; 15]), Some(fifteen));
        assert_eq!(ids_of(&table, b"abcde"), Some(vec![1, 2, 3, 4, 5]));
        for i in 2..stored {
            assert_eq!(
                ids_of(&table, &i.to_le_bytes()),
                Some(vec![i as u32]),
                "{i}"
            );
        }
        assert!(table.insert(key(b"one more"), &[1], bound * 2));
        assert_eq!(table.slots(), 4096);
        assert_eq!(ids_of(&table, b"one more"), Some(vec![1]));
    }

    #[test]
    fn a_miss_hands_its_vacancy_to_the_insert_and_the_piece_reads_back() {
        let mut table = ShortPieceTable::new();
        let mut out = Vec::new();
        let vacancy = table.lookup(key(b"piece"), &mut out).expect("a miss");
        assert!(out.is_empty());
        assert!(table.insert_at(vacancy, &[7, 8], 1000));
        assert_eq!(ids_of(&table, b"piece"), Some(vec![7, 8]));
        assert!(table.lookup(key(b"piece"), &mut out).is_none());
        assert_eq!(out, [7, 8]);
        let stale = table.lookup(key(b"other"), &mut out).expect("a miss");
        assert!(table.insert(key(b"other"), &[9], 1000));
        assert!(table.insert_at(stale, &[9], 1000));
        assert_eq!(ids_of(&table, b"other"), Some(vec![9]));
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn a_missed_piece_is_kept_as_a_copy_of_another_tables_entry() {
        let mut seed = ShortPieceTable::for_entries(8);
        assert!(seed.insert(key(b"word"), &[7, 8], 8));
        assert!(seed.insert(key(b"spilled"), &[1, 2, 3, 4, 5], 8));
        let mut table = ShortPieceTable::new();
        let mut out = vec![9];
        let vacancy = table.lookup(key(b"word"), &mut out).expect("a miss");
        let Ok(entry) = seed.probe(key(b"word")) else {
            panic!("the seed holds the piece");
        };
        assert!(table.keep(vacancy, entry));
        seed.append(entry, &mut out);
        assert_eq!(out, [9, 7, 8]);
        assert_eq!(table.len(), 1);
        assert_eq!(ids_of(&table, b"word"), Some(vec![7, 8]));
        let vacancy = table.lookup(key(b"spilled"), &mut out).expect("a miss");
        let Ok(spilled) = seed.probe(key(b"spilled")) else {
            panic!("the seed holds the piece");
        };
        assert!(!table.keep(vacancy, spilled));
        assert_eq!(table.len(), 1);
        assert_eq!(ids_of(&table, b"spilled"), None);
    }

    #[test]
    fn a_table_at_its_fill_bound_keeps_no_copy_and_the_insert_grows_it() {
        let mut seed = ShortPieceTable::for_entries(8);
        assert!(seed.insert(key(b"word"), &[7], 8));
        let mut table = ShortPieceTable::new();
        let bound = 1000;
        let mut stored = 0usize;
        while table.len() < table.fill_bound() {
            assert!(table.insert(key(&stored.to_le_bytes()), &[stored as u32], bound));
            stored += 1;
        }
        let slots = table.slots();
        let mut out = Vec::new();
        let vacancy = table.lookup(key(b"word"), &mut out).expect("a miss");
        let Ok(entry) = seed.probe(key(b"word")) else {
            panic!("the seed holds the piece");
        };
        assert!(!table.keep(vacancy, entry));
        assert_eq!(ids_of(&table, b"word"), None);
        assert!(table.insert_at(vacancy, &[7], bound));
        assert!(table.slots() > slots);
        assert_eq!(ids_of(&table, b"word"), Some(vec![7]));
    }

    #[test]
    fn a_vacancy_taken_at_the_fill_bound_inserts_by_probing_and_the_table_grows() {
        let mut table = ShortPieceTable::for_entries(0);
        let bound = 1000;
        let mut stored: usize = 0;
        while table.len() < table.fill_bound() {
            assert!(table.insert(key(&stored.to_le_bytes()), &[stored as u32], bound));
            stored += 1;
        }
        let slots = table.slots();
        let mut out = Vec::new();
        let vacancy = table
            .lookup(key(b"at the bound"), &mut out)
            .expect("a miss");
        assert!(table.insert_at(vacancy, &[1, 2, 3], bound));
        assert_eq!(table.slots(), 4 * slots);
        assert_eq!(ids_of(&table, b"at the bound"), Some(vec![1, 2, 3]));
        for i in 0..stored {
            assert_eq!(
                ids_of(&table, &i.to_le_bytes()),
                Some(vec![i as u32]),
                "{i}"
            );
        }
        assert_eq!(table.len(), stored + 1);
    }

    #[test]
    fn a_table_at_the_regime_boundary_doubles() {
        let mut table = ShortPieceTable::for_entries(3_000);
        assert_eq!(table.slots(), GROW_BY_FOUR_UP_TO);
        let bound = 100_000;
        let mut stored: usize = 0;
        while table.slots() == GROW_BY_FOUR_UP_TO {
            assert!(table.insert(key(&stored.to_le_bytes()), &[stored as u32], bound));
            stored += 1;
        }
        assert_eq!(table.slots(), 2 * GROW_BY_FOUR_UP_TO);
        assert_eq!(table.len(), stored);
        for i in 0..stored {
            assert_eq!(
                ids_of(&table, &i.to_le_bytes()),
                Some(vec![i as u32]),
                "{i}"
            );
        }
    }

    #[test]
    fn a_table_at_its_bound_from_the_start_refuses_at_the_fill_bound() {
        let mut table = ShortPieceTable::for_entries(0);
        let bound = table.fill_bound();
        assert!(bound < table.slots());
        for i in 0..bound {
            assert!(table.insert(key(&i.to_le_bytes()), &[i as u32], 0), "{i}");
        }
        assert!(!table.insert(key(b"one more"), &[1], 0));
        assert_eq!(table.len(), bound);
        assert_eq!(table.slots(), MIN_SLOTS);
        assert_eq!(ids_of(&table, b"one more"), None);
        for i in 0..bound {
            assert_eq!(ids_of(&table, &i.to_le_bytes()), Some(vec![i as u32]));
        }
    }

    #[test]
    fn a_stored_piece_keeps_its_ids_on_a_second_insert() {
        let mut table = ShortPieceTable::for_entries(2);
        assert!(table.insert(key(b"x"), &[1], 2));
        assert!(table.insert(key(b"x"), &[2], 2));
        assert_eq!(table.len(), 1);
        assert_eq!(ids_of(&table, b"x"), Some(vec![1]));
    }

    #[test]
    fn a_cleared_table_forgets_and_takes_pieces_again() {
        let mut table = ShortPieceTable::for_entries(8);
        table.insert(key(b"a"), &[1], 8);
        table.insert(key(b"abcdef"), &[1, 2, 3, 4, 5, 6], 8);
        table.clear(8);
        assert_eq!(table.len(), 0);
        assert_eq!(table.slots(), MIN_SLOTS);
        assert!(table.spill.is_empty());
        assert_eq!(ids_of(&table, b"a"), None);
        assert_eq!(ids_of(&table, b"abcdef"), None);
        assert!(table.insert(key(b"a"), &[2], 8));
        assert_eq!(ids_of(&table, b"a"), Some(vec![2]));
    }

    #[test]
    fn a_clear_for_a_smaller_bound_cuts_the_table_back() {
        let mut table = ShortPieceTable::new();
        for i in 0..1000u32 {
            assert!(table.insert(key(&i.to_le_bytes()), &[i], 1000));
        }
        assert_eq!(table.slots(), 2048);
        table.clear(1000);
        assert_eq!(table.slots(), 2048);
        assert_eq!(table.len(), 0);
        table.clear(1536);
        assert_eq!(table.slots(), 2048, "a bound the slots fit keeps them");
        table.clear(100);
        assert_eq!(table.slots(), ShortPieceTable::slots_for(100));
        assert_eq!(
            table.backing(),
            THREAD_BACKING_SLOTS,
            "the reservation stays"
        );
        assert_eq!(table.len(), 0);
        assert!(table.spill.is_empty());
        assert_eq!(ids_of(&table, &7u32.to_le_bytes()), None);
        assert!(table.insert(key(b"a"), &[2], 100));
        assert_eq!(ids_of(&table, b"a"), Some(vec![2]));
    }

    #[test]
    fn a_thread_table_grows_in_place_up_to_its_reservation_and_moves_past_it() {
        let mut table = ShortPieceTable::new();
        assert_eq!(table.backing(), THREAD_BACKING_SLOTS);
        let bound = 100_000;
        let mut stored = 0usize;
        let mut sizes = vec![table.slots()];
        while table.slots() <= THREAD_BACKING_SLOTS {
            let before = table.slots();
            assert!(table.insert(key(&stored.to_le_bytes()), &[stored as u32, 1], bound));
            stored += 1;
            if table.slots() != before {
                sizes.push(table.slots());
                if table.slots() <= THREAD_BACKING_SLOTS {
                    assert_eq!(table.backing(), THREAD_BACKING_SLOTS, "grown in place");
                }
                for i in 0..stored {
                    assert_eq!(
                        ids_of(&table, &i.to_le_bytes()),
                        Some(vec![i as u32, 1]),
                        "{i} after growing to {}",
                        table.slots()
                    );
                }
            }
        }
        assert_eq!(sizes, [64, 1024, 4096, 8192, 16_384, 32_768]);
        assert!(table.backing() >= 32_768);
        assert_eq!(table.len(), stored);
        table.clear(100);
        assert_eq!(
            table.backing(),
            THREAD_BACKING_SLOTS,
            "made anew inside the reservation"
        );
        assert_eq!(table.slots(), ShortPieceTable::slots_for(100));
    }

    #[test]
    fn a_run_wrapped_around_the_old_end_reads_back_after_growth() {
        for (slots, homes) in [
            (256, &[62, 63][..]),
            (256, &[254, 255]),
            (256, &[62, 63, 254, 255]),
            (FIRST_GROWTH_SLOTS, &[62, 63]),
            (FIRST_GROWTH_SLOTS, &[1022, 1023]),
            (FIRST_GROWTH_SLOTS, &[62, 63, 1022, 1023]),
        ] {
            let grown = ShortPieceTable::with_slots(slots, slots);
            let slot_of = |i: u32| grown.first_slot(key(&i.to_le_bytes())).0;
            let wrapped: Vec<u32> = (0..40_000)
                .filter(|&i| homes.contains(&slot_of(i)))
                .take(6)
                .collect();
            assert_eq!(wrapped.len(), 6);
            let mut table = if slots == FIRST_GROWTH_SLOTS {
                ShortPieceTable::new()
            } else {
                ShortPieceTable::for_entries(0)
            };
            for &i in &wrapped {
                assert!(table.insert(key(&i.to_le_bytes()), &[i], 1000));
            }
            assert_ne!(table.tags[3], EMPTY_TAG, "the run wrapped to the start");
            let mut stored = wrapped.clone();
            let mut rest = (0..40_000).filter(|&i| slot_of(i) % MIN_SLOTS < 62);
            while table.slots() == MIN_SLOTS {
                let i = rest.next().expect("pieces enough to grow the table");
                assert!(table.insert(key(&i.to_le_bytes()), &[i], 1000));
                stored.push(i);
            }
            assert_eq!(table.slots(), slots);
            for &i in &stored {
                assert_eq!(ids_of(&table, &i.to_le_bytes()), Some(vec![i]), "{i}");
            }
        }
    }

    #[test]
    fn sizing_keeps_the_entries_under_the_fill_bound() {
        for entries in [0, 1, 63, 64, 1000, 16_384, 126_000, 149_000, 200_000] {
            let table = ShortPieceTable::for_entries(entries);
            assert!(table.slots().is_power_of_two());
            assert!(
                table.fill_bound() >= entries,
                "{entries}: {}",
                table.slots()
            );
            assert!(
                entries < MIN_SLOTS || table.slots() < entries * 4,
                "{entries}: {}",
                table.slots()
            );
        }
        assert_eq!(ShortPieceTable::for_entries(149_000).slots(), 262_144);
    }

    fn word(mut i: usize) -> Vec<u8> {
        let mut word = Vec::new();
        if !i.is_multiple_of(3) {
            word.push(b' ');
        }
        loop {
            word.push(b'a' + (i % 26) as u8);
            i /= 26;
            if i == 0 {
                return word;
            }
        }
    }

    #[test]
    fn a_table_of_words_is_read_in_as_few_probes_as_a_random_hash_would_take() {
        let mut table = ShortPieceTable::for_entries(150_000);
        let bound = table.fill_bound();
        for i in 0..bound / 2 {
            assert!(table.insert(key(&word(i)), &[i as u32], 150_000));
        }
        let probes = table.mean_probes();
        assert!(probes < 1.6, "{probes} probes on average at three eighths");
        for i in bound / 2..bound {
            assert!(table.insert(key(&word(i)), &[i as u32], 150_000));
        }
        let probes = table.mean_probes();
        assert!(probes < 3.0, "{probes} probes on average at the fill bound");
        for i in (0..bound).step_by(997) {
            assert_eq!(ids_of(&table, &word(i)), Some(vec![i as u32]));
        }
    }

    #[test]
    fn keep_and_keep_empty_share_every_refusal_and_store() {
        use crate::native::PROBE_SLOTS;
        let mut source = ShortPieceTable::for_entries(16);
        let inline_k = key(b"inline");
        let spill_k = key(b"spill");
        assert!(source.insert(inline_k, &[11, 22, 33], 16));
        assert!(source.insert(spill_k, &[1, 2, 3, 4, 5], 16));
        let inline_entry = *source.probe(inline_k).ok().expect("inline");
        let spill_entry = *source.probe(spill_k).ok().expect("spill");

        let mut t1 = ShortPieceTable::for_entries(16);
        let mut t2 = ShortPieceTable::for_entries(16);
        let v1 = t1.probe(spill_k).err().expect("miss");
        let v2 = t2.probe(spill_k).err().expect("miss");
        assert!(!t1.keep(v1, &spill_entry));
        assert!(!t2.keep_empty(v2, &spill_entry));
        assert_eq!(t1.len(), 0);
        assert_eq!(t2.len(), 0);

        let mut f1 = ShortPieceTable::for_entries(16);
        let mut f2 = ShortPieceTable::for_entries(16);
        let fb = f1.fill_bound();
        for i in 0..fb {
            let k = key(&word(i));
            assert!(f1.insert(k, &[i as u32], 16));
            assert!(f2.insert(k, &[i as u32], 16));
        }
        let extra_k = key(b"extra");
        let mut src2 = ShortPieceTable::for_entries(16);
        assert!(src2.insert(extra_k, &[42], 16));
        let extra_entry = *src2.probe(extra_k).ok().expect("extra");
        let vf1 = f1.probe(extra_k).err().expect("miss");
        let vf2 = f2.probe(extra_k).err().expect("miss");
        assert!(!f1.keep(vf1, &extra_entry));
        assert!(!f2.keep_empty(vf2, &extra_entry));
        assert_eq!(f1.len(), fb);
        assert_eq!(f2.len(), fb);

        let run_slots = (PROBE_SLOTS * 2).next_power_of_two();
        let mut r1 = ShortPieceTable::with_slots(run_slots, run_slots);
        let mut r2 = ShortPieceTable::with_slots(run_slots, run_slots);
        let rk = key(b"runblock");
        let vr = r1.probe(rk).err().expect("miss");
        let home = vr.slot as usize;
        for off in 1..PROBE_SLOTS {
            let s = (home + off) & r1.mask;
            r1.tags[s] = 0x80;
            r2.tags[s] = 0x80;
        }
        r1.len = PROBE_SLOTS - 1;
        r2.len = PROBE_SLOTS - 1;
        let mut src_r = ShortPieceTable::for_entries(16);
        assert!(src_r.insert(rk, &[77], 16));
        let run_entry = *src_r.probe(rk).ok().expect("run");
        assert!(!r1.keep(vr, &run_entry));
        assert!(!r2.keep_empty(vr, &run_entry));
        assert_eq!(r1.tags[home], EMPTY_TAG);
        assert_eq!(r2.tags[home], EMPTY_TAG);

        let mut a1 = ShortPieceTable::for_entries(16);
        let mut a2 = ShortPieceTable::for_entries(16);
        let va1 = a1.probe(inline_k).err().expect("miss");
        let va2 = a2.probe(inline_k).err().expect("miss");
        assert!(a1.keep(va1, &inline_entry));
        assert!(a2.keep_empty(va2, &inline_entry));
        assert_eq!(a1.len(), 1);
        assert_eq!(a2.len(), 1);
        assert_eq!(ids_of(&a1, b"inline"), Some(vec![11, 22, 33]));
        assert_eq!(ids_of(&a2, b"inline"), Some(vec![11, 22, 33]));

        assert!(!a1.keep(va1, &inline_entry));
        let mut shrunk = ShortPieceTable::with_slots(MIN_SLOTS * 4, MIN_SLOTS * 4);
        let stale = Vacancy {
            key: inline_k,
            tag: va1.tag,
            slot: (MIN_SLOTS * 4 - 1) as u32,
            mask: (MIN_SLOTS * 4 - 1) as u32,
        };
        shrunk.clear(1);
        assert!(shrunk.slots() < stale.slot as usize);
        assert!(!shrunk.keep(stale, &inline_entry));
    }

    #[test]
    fn in_window_length_bounds_and_lookup_inline_folded_compare() {
        let mut buf = [0u8; 64];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = b'a' + (i % 26) as u8;
        }
        assert_eq!(ShortPieceKey::in_window(&buf, 5, 5), None);
        assert_eq!(ShortPieceKey::in_window(&buf, 5, 4), None);
        assert_eq!(ShortPieceKey::in_window(&buf, usize::MAX, 0), None);
        assert_eq!(ShortPieceKey::in_window(&buf, usize::MAX - 3, 2), None);
        for len in 0..=40usize {
            let got = ShortPieceKey::in_window(&buf, 4, 4 + len);
            if (1..=SHORT_PIECE_MAX_BYTES).contains(&len) {
                assert_eq!(
                    got,
                    ShortPieceKey::of(&buf[4..4 + len]),
                    "in_window len={len}"
                );
                let mut mutated = buf;
                mutated[4 + len] ^= 0x5A;
                assert_eq!(
                    ShortPieceKey::in_window(&mutated, 4, 4 + len),
                    got,
                    "masked past-end byte for len={len}"
                );
            } else {
                assert_eq!(got, None, "in_window out-of-range len={len}");
            }
        }
        assert_eq!(ShortPieceKey::in_window(&buf[..15], 0, 1), None);
        assert_eq!(
            ShortPieceKey::in_window(&buf[..16], 0, 1),
            ShortPieceKey::of(&buf[..1])
        );
        assert_eq!(
            ShortPieceKey::in_window(&buf[..16], 0, SHORT_PIECE_MAX_BYTES),
            ShortPieceKey::of(&buf[..SHORT_PIECE_MAX_BYTES])
        );
        assert_eq!(ShortPieceKey::in_window(&buf[..16], 0, 16), None);

        assert_eq!(ShortPieceKey::in_window_split(&buf, 5, 5), WindowKey::Edge);
        assert_eq!(ShortPieceKey::in_window_split(&buf, 5, 4), WindowKey::Edge);
        assert_eq!(
            ShortPieceKey::in_window_split(&buf, usize::MAX, 0),
            WindowKey::Edge
        );
        assert_eq!(
            ShortPieceKey::in_window_split(&buf, usize::MAX - 3, 2),
            WindowKey::Edge
        );
        for len in 0..=64usize {
            let start = 0;
            let got = ShortPieceKey::in_window_split(&buf, start, start + len);
            if len == 0 {
                assert_eq!(got, WindowKey::Edge, "split len=0");
            } else if len <= SHORT_PIECE_MAX_BYTES {
                assert_eq!(
                    got,
                    WindowKey::Hit(ShortPieceKey::of(&buf[start..start + len]).expect("key")),
                    "split Hit len={len}"
                );
                let mut mutated = buf;
                mutated[start + len] ^= 0x5A;
                assert_eq!(
                    ShortPieceKey::in_window_split(&mutated, start, start + len),
                    got,
                    "split masked past-end byte len={len}"
                );
            } else {
                assert_eq!(got, WindowKey::Long, "split Long len={len}");
            }
        }
        assert_eq!(
            ShortPieceKey::in_window_split(&buf[..15], 0, 1),
            WindowKey::Edge
        );
        assert_eq!(
            ShortPieceKey::in_window_split(&buf[..16], 0, 16),
            WindowKey::Long
        );
        assert_eq!(
            ShortPieceKey::in_window_split(&buf[..16], 0, SHORT_PIECE_MAX_BYTES),
            WindowKey::Hit(ShortPieceKey::of(&buf[..SHORT_PIECE_MAX_BYTES]).expect("key"))
        );

        let mut table = ShortPieceTable::for_entries(64);
        assert_eq!(table.slots(), 128);
        let spilled = b"spilled_piece";
        assert!(table.insert(key(b"one"), &[101], 64));
        assert!(table.insert(key(b"two2"), &[201, 202], 64));
        assert!(table.insert(key(b"tri"), &[301, 302, 303], 64));
        assert!(table.insert(key(b"quad"), &[401, 402, 403, 404], 64));
        assert!(table.insert(key(spilled), &[501, 502, 503, 504, 505], 64));

        for &(piece, expected) in &[
            (&b"one"[..], &[101u32][..]),
            (&b"two2"[..], &[201, 202][..]),
            (&b"tri"[..], &[301, 302, 303][..]),
            (&b"quad"[..], &[401, 402, 403, 404][..]),
        ] {
            let mut out = Vec::new();
            assert!(table.lookup_inline(key(piece), &mut out).is_ok());
            assert_eq!(out, expected);
            out.clear();
            assert!(table.lookup_inline_slot(key(piece), &mut out).is_ok());
            assert_eq!(out, expected);
        }

        let mut out = Vec::new();
        assert!(matches!(
            table.lookup_inline(key(spilled), &mut out),
            Err(None)
        ));
        assert!(out.is_empty());
        let spill_slot = match table.lookup_inline_slot(key(spilled), &mut out) {
            Err(InlineMiss::Spill(slot)) => slot,
            _ => panic!("spilled piece must return InlineMiss::Spill"),
        };
        assert!(out.is_empty());
        table.append_spill_at(spill_slot, &mut out);
        assert_eq!(out, [501, 502, 503, 504, 505]);

        type CollidingPair<'a> = (&'a str, &'a [u8], &'a [u8], (usize, u8));
        let colliding_pairs: &[CollidingPair<'_>] = &[
            (
                "15-byte last byte",
                b"yerspvovijklmnl",
                b"yerspvovijklmnu",
                (56, 183),
            ),
            ("8-byte last byte", b"q000003!", b"q000003C", (91, 140)),
            (
                "single-char ASCII case",
                b"b!b3Zp{5(~J+Rn1",
                b"b!b3ZP{5(~J+Rn1",
                (70, 158),
            ),
            (
                "length alone (trailing NUL)",
                b"\x1d]\xb6\x8b\xfa\xfc\xd8\xf5",
                b"\x1d]\xb6\x8b\xfa\xfc\xd8\xf5\x00",
                (13, 176),
            ),
            (
                "14-byte prefix",
                b"aivbfzhzszvedh",
                b"aivbfzhzszvedhz",
                (94, 241),
            ),
        ];

        for (i, &(label, stored, near, expected_home)) in colliding_pairs.iter().enumerate() {
            let stored_k = key(stored);
            let near_k = key(near);
            assert_eq!(
                table.first_slot(stored_k),
                expected_home,
                "{label}: stored home mismatch"
            );
            assert_eq!(
                table.first_slot(near_k),
                expected_home,
                "{label}: near-key must share slot and tag"
            );
            let stored_id = 1000 + (i as u32) * 2;
            let near_id = stored_id + 1;
            assert!(table.insert(stored_k, &[stored_id], 64));

            let mut out = Vec::new();
            assert!(
                matches!(table.lookup_inline(near_k, &mut out), Err(Some(_))),
                "{label}: same-(slot, tag) near-key must miss in lookup_inline"
            );
            assert!(out.is_empty());
            assert!(
                matches!(
                    table.lookup_inline_slot(near_k, &mut out),
                    Err(InlineMiss::Vacant(_))
                ),
                "{label}: same-(slot, tag) near-key must miss in lookup_inline_slot"
            );
            assert!(out.is_empty());

            let entry = table.entries[expected_home.0];
            assert!(entry.holds(stored_k), "{label}: entry must hold stored key");
            assert!(
                !entry.holds(near_k),
                "{label}: entry must reject near-key directly"
            );

            assert!(table.insert(near_k, &[near_id], 64));
            let mut o_stored = Vec::new();
            let mut o_near = Vec::new();
            assert!(table.lookup_inline(stored_k, &mut o_stored).is_ok());
            assert!(table.lookup_inline(near_k, &mut o_near).is_ok());
            assert_eq!(o_stored, [stored_id], "{label}: stored ids");
            assert_eq!(o_near, [near_id], "{label}: near-key ids");
            o_stored.clear();
            o_near.clear();
            assert!(table.lookup_inline_slot(stored_k, &mut o_stored).is_ok());
            assert!(table.lookup_inline_slot(near_k, &mut o_near).is_ok());
            assert_eq!(o_stored, [stored_id], "{label}: slot stored ids");
            assert_eq!(o_near, [near_id], "{label}: slot near-key ids");
        }
    }

    impl ShortPieceTable {
        pub(in super::super) fn spill_len(&self) -> usize {
            self.spill.len()
        }
    }
}
