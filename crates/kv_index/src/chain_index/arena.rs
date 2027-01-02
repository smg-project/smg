use std::sync::atomic::AtomicBool;

use super::*;

pub(super) fn array_class(capacity: usize) -> usize {
    if capacity <= 4 * (FINE_ARRAY_CLASSES + 1) {
        capacity.div_ceil(4).max(2) - 2
    } else if capacity <= 8 * (SMALL_ARRAY_CLASSES - FINE_ARRAY_CLASSES + 4) {
        FINE_ARRAY_CLASSES + capacity.div_ceil(8) - 5
    } else {
        let bits = usize::BITS - (capacity - 1).leading_zeros();
        let low = 1usize << (bits - 1);
        let quarter = (capacity - low).div_ceil(low / 4).max(1) - 1;
        SMALL_ARRAY_CLASSES + 4 * (bits as usize - 8) + quarter
    }
}

pub(super) fn capacity_for(len: usize) -> usize {
    len + (len / 8).max(2)
}

pub(super) fn table_class(slots: usize) -> usize {
    (slots.trailing_zeros() as usize).saturating_sub(MIN_TABLE_SLOTS.trailing_zeros() as usize)
}

pub(super) fn slots_for(needed: usize) -> usize {
    let mut slots = MIN_TABLE_SLOTS;
    while needed * 4 > slots * 3 {
        slots *= 2;
    }
    slots
}

/// An allocation never crosses a chunk, so any array is one slice.
#[repr(C)]
pub(super) struct WordArena {
    /// Single-array free lists `[..ARRAY_CLASSES]`, pair lists `[ARRAY_CLASSES..]` (`pair.rs`).
    pub(super) free_arrays: Box<[SegQueue<u32>]>,
    pub(super) free_tables: Box<[SegQueue<u32>]>,
    pub(super) free_partials: Box<[SegQueue<u32>]>,
    pub(super) dir: Box<[OnceLock<Box<[AtomicU64]>>]>,
    /// Words one allocation may take (a chunk); a larger table or array is refused, which the grow
    /// paths ask first (`largest_table_slots`, `array_fits`). Tests lower it to reach the caps.
    pub(super) cap_words: usize,
    pub(super) child_key_collision: AtomicBool,
    pub(super) next: CachePadded<AtomicU64>,
    #[cfg(test)]
    pub(super) compared: AtomicUsize,
    #[cfg(test)]
    pub(super) walk_restarts: AtomicUsize,
    #[cfg(test)]
    pub(super) claim_exists: AtomicUsize,
    #[cfg(test)]
    pub(super) take_probes: AtomicUsize,
    #[cfg(test)]
    pub(super) take_scans: AtomicUsize,
    #[cfg(test)]
    pub(super) record_reads: AtomicUsize,
}

impl WordArena {
    pub(super) fn new() -> Self {
        Self {
            free_arrays: (0..2 * ARRAY_CLASSES).map(|_| SegQueue::new()).collect(),
            free_tables: (0..TABLE_CLASSES).map(|_| SegQueue::new()).collect(),
            free_partials: (0..TABLE_CLASSES).map(|_| SegQueue::new()).collect(),
            dir: (0..WORD_DIR).map(|_| OnceLock::new()).collect(),
            cap_words: WORD_CHUNK,
            child_key_collision: AtomicBool::new(false),
            next: CachePadded::new(AtomicU64::new(1)),
            #[cfg(test)]
            compared: AtomicUsize::new(0),
            #[cfg(test)]
            walk_restarts: AtomicUsize::new(0),
            #[cfg(test)]
            claim_exists: AtomicUsize::new(0),
            #[cfg(test)]
            take_probes: AtomicUsize::new(0),
            #[cfg(test)]
            take_scans: AtomicUsize::new(0),
            #[cfg(test)]
            record_reads: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(super) fn chunk(&self, index: usize) -> &[AtomicU64] {
        self.dir[index].get_or_init(|| (0..WORD_CHUNK).map(|_| AtomicU64::new(0)).collect())
    }

    /// A lock-free reader may compute `count` from a header being recycled under it and discards
    /// the read after its version check, so the slice is clamped to the chunk.
    #[inline]
    pub(super) fn words(&self, start: u32, count: usize) -> &[AtomicU64] {
        let start = start as usize;
        let offset = start & (WORD_CHUNK - 1);
        let end = offset.saturating_add(count).min(WORD_CHUNK);
        &self.chunk(start >> WORD_CHUNK_BITS)[offset..end]
    }

    #[inline]
    pub(super) fn word(&self, at: u32) -> &AtomicU64 {
        &self.words(at, 1)[0]
    }

    /// A freed block of `list`, for its next life. A release fence ahead of the first store this
    /// thread makes in it: a reader that still holds the block from its last life, reads one of
    /// those stores and then passes its acquire fence reads, in its check of its run's version,
    /// the step that took the block off that run. That step stands ahead of the block's push: in
    /// its own thread, or through the count's decrement (acquire and release) where two runs shared
    /// an array. The list hands the block from its push to this pop in order.
    /// The fence covers only the taker's stores; any other holder must write the block by release,
    /// by a read-modify-write behind a store of the taker's, or behind a step's start.
    pub(super) fn freed(list: &SegQueue<u32>) -> Option<u32> {
        let block = list.pop()?;
        fence(Ordering::Release);
        Some(block)
    }

    /// `None`, with nothing taken, where the words would pass the 2^32 words of the arena.
    pub(super) fn bump(&self, count: usize) -> Option<u32> {
        self.bump_aligned::<0>(count)
    }

    /// Even-aligned bump so partial-table addresses keep bit 0 clear for inline tags.
    pub(super) fn bump_even(&self, count: usize) -> Option<u32> {
        self.bump_aligned::<1>(count)
    }

    #[inline(always)]
    fn bump_aligned<const ALIGN_MASK: usize>(&self, count: usize) -> Option<u32> {
        debug_assert!(0 < count && count <= WORD_CHUNK);
        loop {
            let current = self.next.load(Ordering::Relaxed);
            let mut start = current as usize;
            start = (start + ALIGN_MASK) & !ALIGN_MASK;
            if start >> WORD_CHUNK_BITS != (start + count - 1) >> WORD_CHUNK_BITS {
                start = ((start >> WORD_CHUNK_BITS) + 1) << WORD_CHUNK_BITS;
            }
            let end = start + count;
            if end > WORD_DIR * WORD_CHUNK {
                return None;
            }
            if self
                .next
                .compare_exchange_weak(current, end as u64, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                self.chunk(start >> WORD_CHUNK_BITS);
                return Some(start as u32);
            }
        }
    }

    pub(super) fn used(&self) -> u64 {
        self.next.load(Ordering::Relaxed)
    }

    pub(super) fn array_fits(&self, capacity: usize) -> bool {
        class_capacity(array_class(capacity.max(8))) < self.cap_words
    }

    #[inline]
    pub(super) fn largest_table_slots(&self) -> usize {
        let room = (self.cap_words - 2) / 2;
        1 << (usize::BITS - 1 - room.leading_zeros())
    }

    pub(super) fn chunk_bytes(&self) -> usize {
        let chunks = self
            .dir
            .iter()
            .filter(|chunk| chunk.get().is_some())
            .count();
        chunks * WORD_CHUNK * size_of::<AtomicU64>()
    }

    /// Words sitting in free lists.
    pub(super) fn free_words(&self) -> usize {
        let arrays: usize = self.free_arrays[..ARRAY_CLASSES]
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (class_capacity(class) + 1))
            .sum();
        let tables: usize = self
            .free_tables
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (2 + 2 * (MIN_TABLE_SLOTS << class)))
            .sum();
        let partials: usize = self
            .free_partials
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (2 + (MIN_TABLE_SLOTS << class)))
            .sum();
        arrays + self.free_pair_words() + tables + partials
    }

    pub(super) fn alloc_array(
        &self,
        contents: impl ExactSizeIterator<Item = u64>,
        capacity: usize,
    ) -> Option<u32> {
        let len = contents.len();
        let wanted = array_class(capacity.max(len).max(8));
        let (class, recycled) = (wanted..ARRAY_CLASSES.min(wanted + ARRAY_FIT_SPAN + 1))
            .find_map(|class| Self::freed(&self.free_arrays[class]).map(|start| (class, start)))
            .unwrap_or((wanted, 0));
        let capacity = class_capacity(class);
        let start = if recycled == 0 {
            self.bump(capacity + 1)?
        } else {
            recycled
        };
        let data = start + 1;
        for (slot, hash) in self.words(data, len).iter().zip(contents) {
            slot.store(hash, Ordering::Relaxed);
        }
        self.word(start)
            .store(pack_array(len as u32, class, 1), Ordering::Release);
        Some(data)
    }

    #[inline]
    pub(super) fn array_header(&self, data: u32) -> &AtomicU64 {
        self.word(data - 1)
    }

    pub(super) fn array_capacity(&self, data: u32) -> usize {
        class_capacity(unpack_array(self.array_header(data).load(Ordering::Relaxed)).1)
    }

    /// One more run shares this array (and its pair's engine array).
    pub(super) fn array_retain(&self, data: u32) {
        self.array_header(data)
            .fetch_add(ARRAY_REF_ONE, Ordering::Relaxed);
    }

    pub(super) fn array_release(&self, data: u32) {
        if data == NONE {
            return;
        }
        let prev = self
            .array_header(data)
            .fetch_sub(ARRAY_REF_ONE, Ordering::AcqRel);
        if prev >> ARRAY_REF_SHIFT == 1 {
            let (_, class) = unpack_array(prev);
            self.free_arrays[class].push(data - 1);
        }
    }

    pub(super) fn alloc_table(&self, slots: usize) -> Option<u32> {
        let class = table_class(slots);
        let table = match Self::freed(&self.free_tables[class]) {
            Some(table) => table,
            None => self.bump(2 + 2 * slots)?,
        };
        for word in self.words(table + 2, 2 * slots) {
            word.store(0, Ordering::Relaxed);
        }
        self.word(table + 1).store(0, Ordering::Relaxed);
        self.word(table).store(slots as u64, Ordering::Release);
        Some(table)
    }

    pub(super) fn free_table(&self, table: u32) {
        if table == NONE {
            return;
        }
        let slots = self.table_slots(table);
        self.free_tables[table_class(slots)].push(table);
    }

    #[inline]
    pub(super) fn table_slots(&self, table: u32) -> usize {
        self.word(table).load(Ordering::Relaxed) as u32 as usize
    }

    /// Live entries of a table (`NONE` has none): a window's child table and a run's partials
    /// table both keep the count in the word after the header, so both are read here.
    #[inline]
    pub(super) fn table_live(&self, table: u32) -> usize {
        if table == NONE {
            0
        } else {
            self.word(table + 1).load(Ordering::Relaxed) as usize
        }
    }

    pub(super) fn table_find(&self, table: u32, head: u64) -> Option<(u32, u32)> {
        self.table_find_if(table, head, |_, _| true)
    }

    #[inline(always)]
    pub(super) fn table_find_if(
        &self,
        table: u32,
        head: u64,
        mut matches: impl FnMut(u32, u32) -> bool,
    ) -> Option<(u32, u32)> {
        if table == NONE {
            return None;
        }
        let slots = self.table_slots(table);
        if slots == 0 || !slots.is_power_of_two() {
            // A header being recycled under a lock-free reader; the version check discards this.
            return None;
        }
        let words = self.words(table + 2, 2 * slots);
        let mask = slots - 1;
        let mut index = head as usize & mask;
        for _ in 0..slots {
            let run_word = words.get(2 * index + 1)?;
            let slot_head = words.get(2 * index)?.load(Ordering::Acquire);
            if slot_head == 0 {
                return None;
            }
            if slot_head == head {
                let entry = run_word.load(Ordering::Acquire);
                if entry != 0 && entry != TOMB && matches(entry as u32, (entry >> 32) as u32) {
                    return Some((entry as u32, (entry >> 32) as u32));
                }
            }
            index = (index + 1) & mask;
        }
        None
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn table_claim(&self, table: u32, key: u64, child: u32, generation: u32) -> Claim {
        self.table_claim_if(table, key, child, generation, |_, _| Some(true))
    }

    /// Head is CAS-claimed before run; probes skip in-flight slots, same-key writers wait.
    pub(super) fn table_claim_if(
        &self,
        table: u32,
        key: u64,
        child: u32,
        generation: u32,
        mut matches: impl FnMut(u32, u32) -> Option<bool>,
    ) -> Claim {
        if table == NONE {
            return Claim::Full;
        }
        let header = self.word(table).load(Ordering::Relaxed);
        let (slots, claimed) = (header as u32 as usize, (header >> 32) as usize);
        if slots == 0 || !slots.is_power_of_two() {
            return Claim::Full;
        }
        // From 8 slots up, claims stop at three-quarters live or seven-eighths claimed (tombstones
        // count); past that the locked path rebuilds. Counts are read once, before the probe.
        let at_load = slots >= 8
            && ((self.table_live(table) + 1) * 4 > slots * 3 || (claimed + 1) * 8 > slots * 7);
        let words = self.words(table + 2, 2 * slots);
        let mask = slots - 1;
        let mut index = key as usize & mask;
        for _ in 0..slots {
            let (Some(head_word), Some(run_word)) =
                (words.get(2 * index), words.get(2 * index + 1))
            else {
                return Claim::Full;
            };
            let mut head = head_word.load(Ordering::Acquire);
            if head == 0 {
                if at_load {
                    return Claim::Full;
                }
                match head_word.compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => {
                        run_word.store(
                            u64::from(child) | (u64::from(generation) << 32),
                            Ordering::Release,
                        );
                        self.word(table).fetch_add(1 << 32, Ordering::Relaxed);
                        self.word(table + 1).fetch_add(1, Ordering::Relaxed);
                        return Claim::Inserted;
                    }
                    Err(taken) => head = taken,
                }
            }
            if head == key {
                loop {
                    let run = run_word.load(Ordering::Acquire);
                    if run == 0 {
                        std::hint::spin_loop();
                        continue;
                    }
                    if run == TOMB {
                        break;
                    }
                    let (existing, existing_gen) = (run as u32, (run >> 32) as u32);
                    match matches(existing, existing_gen) {
                        Some(true) => return Claim::Exists(existing, existing_gen),
                        Some(false) => self.child_key_collision.store(true, Ordering::Release),
                        None => {}
                    }
                    break;
                }
            }
            index = (index + 1) & mask;
        }
        Claim::Full
    }

    pub(super) fn table_entries(&self, table: u32) -> Vec<(u64, u32, u32)> {
        if table == NONE {
            return Vec::new();
        }
        let slots = self.table_slots(table);
        let words = self.words(table + 2, 2 * slots);
        (0..slots)
            .filter_map(|index| {
                let entry = words[2 * index + 1].load(Ordering::Acquire);
                (entry != 0 && entry != TOMB).then(|| {
                    (
                        words[2 * index].load(Ordering::Relaxed),
                        entry as u32,
                        (entry >> 32) as u32,
                    )
                })
            })
            .collect()
    }

    /// Write an entry into a free or tombstoned slot of a table that has room (writer side).
    pub(super) fn table_put(&self, table: u32, head: u64, run: u32, generation: u32) {
        let slots = self.table_slots(table);
        let words = self.words(table + 2, 2 * slots);
        let mask = slots - 1;
        let mut index = head as usize & mask;
        loop {
            let entry = words[2 * index + 1].load(Ordering::Relaxed);
            if entry == 0 || entry == TOMB {
                words[2 * index].store(head, Ordering::Relaxed);
                words[2 * index + 1].store(
                    u64::from(run) | (u64::from(generation) << 32),
                    Ordering::Release,
                );
                let header = self.word(table);
                let used = (header.load(Ordering::Relaxed) >> 32) + u64::from(entry == 0);
                header.store(slots as u64 | (used << 32), Ordering::Relaxed);
                self.word(table + 1).fetch_add(1, Ordering::Relaxed);
                return;
            }
            if words[2 * index].load(Ordering::Relaxed) == head {
                self.child_key_collision.store(true, Ordering::Release);
            }
            index = (index + 1) & mask;
        }
    }

    /// The probe meets the entry before any empty slot, since the table is only rebuilt under the
    /// lock the caller holds; the full scan is a safety net.
    pub(super) fn table_take(&self, table: u32, key: u64, run: u32) -> u64 {
        let slots = self.table_slots(table);
        let words = self.words(table + 2, 2 * slots);
        let mask = slots - 1;
        let mut index = key as usize & mask;
        for _ in 0..slots {
            #[cfg(test)]
            self.take_probes.fetch_add(1, Ordering::Relaxed);
            let entry = words[2 * index + 1].load(Ordering::Acquire);
            if entry == 0 {
                if words[2 * index].load(Ordering::Acquire) == 0 {
                    break;
                }
            } else if entry != TOMB && entry as u32 == run {
                return self.table_tombstone(table, &words[2 * index + 1]);
            }
            index = (index + 1) & mask;
        }
        #[cfg(test)]
        self.take_scans.fetch_add(1, Ordering::Relaxed);
        for index in 0..slots {
            let entry = words[2 * index + 1].load(Ordering::Acquire);
            if entry != 0 && entry != TOMB && entry as u32 == run {
                return self.table_tombstone(table, &words[2 * index + 1]);
            }
        }
        self.word(table + 1).load(Ordering::Relaxed)
    }

    fn table_tombstone(&self, table: u32, run_word: &AtomicU64) -> u64 {
        run_word.store(TOMB, Ordering::Release);
        self.word(table + 1).fetch_sub(1, Ordering::Relaxed) - 1
    }

    pub(super) fn table_can_grow(&self, table: u32) -> bool {
        slots_for(self.table_live(table) + 1) <= self.largest_table_slots()
    }

    pub(super) fn table_grown(&self, table: u32) -> Option<u32> {
        if !self.table_can_grow(table) {
            return None;
        }
        let slots = slots_for(self.table_live(table) + 1);
        let grown = self.alloc_table(slots)?;
        for (head, run, generation) in self.table_entries(table) {
            self.table_put(grown, head, run, generation);
        }
        Some(grown)
    }

    /// For the largest table, whose tombstones no growth will ever take.
    pub(super) fn table_compacted(&self, table: u32) -> Option<u32> {
        let compacted = self.alloc_table(self.table_slots(table))?;
        for (head, run, generation) in self.table_entries(table) {
            self.table_put(compacted, head, run, generation);
        }
        Some(compacted)
    }

    pub(super) fn table_from(&self, entries: &[(u64, u32, u32)]) -> Option<u32> {
        if entries.is_empty() {
            return Some(NONE);
        }
        let table = self.table_for(entries.len())?;
        for &(key, run, generation) in entries {
            self.table_put(table, key, run, generation);
        }
        Some(table)
    }

    pub(super) fn table_for(&self, entries: usize) -> Option<u32> {
        self.alloc_table(slots_for(entries + 1).min(self.largest_table_slots()))
    }

    pub(super) fn table_dead(&self, table: u32) -> usize {
        let header = self.word(table).load(Ordering::Relaxed);
        ((header >> 32) as usize)
            .saturating_sub(self.word(table + 1).load(Ordering::Relaxed) as usize)
    }
}

const PARTIAL_INLINE: u32 = 1;
const PARTIAL_WORKER_SHIFT: u32 = 1;
const PARTIAL_WORKER_MASK: u32 = (1 << 10) - 1;
const PARTIAL_CUTOFF_SHIFT: u32 = 11;

const _: () = assert!(MAX_PARTIAL <= (PARTIAL_WORKER_MASK as usize) + 1);
const _: () = assert!(WORD_CHUNK <= (1usize << (u32::BITS - PARTIAL_CUTOFF_SHIFT)));

#[inline]
pub(super) const fn is_inline_partial(partials: u32) -> bool {
    partials & PARTIAL_INLINE != 0
}

#[inline]
pub(super) const fn encode_inline_partial(worker: u32, cutoff: u32) -> u32 {
    debug_assert!((worker as usize) < MAX_PARTIAL);
    debug_assert!(cutoff > 0 && (cutoff as usize) < WORD_CHUNK);
    (cutoff << PARTIAL_CUTOFF_SHIFT) + (worker << PARTIAL_WORKER_SHIFT) + PARTIAL_INLINE
}

#[inline]
pub(super) const fn decode_inline_partial(partials: u32) -> (u32, u32) {
    (
        (partials >> PARTIAL_WORKER_SHIFT) & PARTIAL_WORKER_MASK,
        partials >> PARTIAL_CUTOFF_SHIFT,
    )
}

impl WordArena {
    // A worker a partials word lists holds the run's blocks `[0, cutoff)` with `0 < cutoff < len`.

    pub(super) fn alloc_partials(&self, slots: usize) -> Option<u32> {
        let class = table_class(slots);
        let table = match Self::freed(&self.free_partials[class]) {
            Some(table) => table,
            None => self.bump_even(2 + slots)?,
        };
        debug_assert!(!is_inline_partial(table));
        for word in self.words(table + 2, slots) {
            word.store(0, Ordering::Relaxed);
        }
        self.word(table + 1).store(0, Ordering::Relaxed);
        self.word(table).store(slots as u64, Ordering::Release);
        Some(table)
    }

    pub(super) fn free_partials(&self, table: u32) {
        if table == NONE || is_inline_partial(table) {
            return;
        }
        let slots = self.word(table).load(Ordering::Relaxed) as u32 as usize;
        self.free_partials[table_class(slots)].push(table);
    }

    /// Pairs with `partial_put`'s release so lock-free readers see slots written before `used`.
    #[inline]
    pub(super) fn partials_shape(&self, table: u32) -> (usize, usize) {
        debug_assert!(!is_inline_partial(table));
        let header = self.word(table).load(Ordering::Acquire);
        (header as u32 as usize, (header >> 32) as usize)
    }

    #[inline]
    pub(super) fn partial_live(&self, partials: u32) -> usize {
        if partials == NONE {
            0
        } else if is_inline_partial(partials) {
            1
        } else {
            self.table_live(partials)
        }
    }

    #[cold]
    #[inline(always)]
    pub(super) fn read_partial_table(&self, table: u32, out: &mut [u64; MAX_PARTIAL]) -> usize {
        let mut count = 0usize;
        let (_, used) = self.partials_shape(table);
        for slot in self.words(table + 2, used) {
            // Acquire pairs with partial_remove's Release TOMB; re-read sees promotion.
            let entry = slot.load(Ordering::Acquire);
            if entry != 0 && entry != TOMB && count < MAX_PARTIAL {
                out[count] = entry;
                count += 1;
            }
        }
        count
    }

    #[inline(always)]
    pub(super) fn read_partial_table_into(&self, table: u32, out: &mut [u64]) -> Option<usize> {
        let mut count = 0usize;
        let (_, used) = self.partials_shape(table);
        for slot in self.words(table + 2, used) {
            // Acquire pairs with partial_remove's Release TOMB; re-read sees promotion.
            let entry = slot.load(Ordering::Acquire);
            if entry != 0 && entry != TOMB {
                let dst = out.get_mut(count)?;
                *dst = entry;
                count += 1;
            }
        }
        Some(count)
    }

    pub(super) fn partial_entries(&self, table: u32) -> Vec<(u32, u32)> {
        if table == NONE {
            return Vec::new();
        }
        if is_inline_partial(table) {
            return vec![decode_inline_partial(table)];
        }
        let (_, used) = self.partials_shape(table);
        self.words(table + 2, used)
            .iter()
            .map(|slot| slot.load(Ordering::Relaxed))
            .filter(|entry| *entry != 0 && *entry != TOMB)
            .map(|entry| (entry as u32, (entry >> 32) as u32))
            .collect()
    }

    #[inline]
    pub(super) fn partial_cutoff(&self, partials: u32, worker: u32) -> Option<u32> {
        if partials == NONE {
            return None;
        }
        if is_inline_partial(partials) {
            let (held, cutoff) = decode_inline_partial(partials);
            return (held == worker).then_some(cutoff);
        }
        self.partial_find(partials, worker)
            .map(|(_, cutoff)| cutoff)
    }

    pub(super) fn partial_find(&self, table: u32, worker: u32) -> Option<(usize, u32)> {
        debug_assert!(!is_inline_partial(table));
        if table == NONE {
            return None;
        }
        let (_, used) = self.partials_shape(table);
        self.words(table + 2, used)
            .iter()
            .enumerate()
            .find_map(|(index, slot)| {
                let entry = slot.load(Ordering::Relaxed);
                (entry != 0 && entry != TOMB && entry as u32 == worker)
                    .then_some((index, (entry >> 32) as u32))
            })
    }

    pub(super) fn partial_max(&self, table: u32) -> usize {
        if table == NONE {
            return 0;
        }
        if is_inline_partial(table) {
            return decode_inline_partial(table).1 as usize;
        }
        let (_, used) = self.partials_shape(table);
        self.words(table + 2, used)
            .iter()
            .map(|slot| slot.load(Ordering::Relaxed))
            .filter(|entry| *entry != 0 && *entry != TOMB)
            .map(|entry| (entry >> 32) as usize)
            .max()
            .unwrap_or(0)
    }

    pub(super) fn partial_set(&self, table: u32, slot: usize, worker: u32, cutoff: u32) {
        self.word(table + 2 + slot as u32).store(
            u64::from(worker) | (u64::from(cutoff) << 32),
            Ordering::Release,
        );
    }

    pub(super) fn partial_put(&self, table: u32, worker: u32, cutoff: u32) -> bool {
        if table == NONE {
            return false;
        }
        let (slots, used) = self.partials_shape(table);
        if used >= slots {
            return false;
        }
        self.partial_set(table, used, worker, cutoff);
        // A release store, as the entry's: a later holder puts into a table it did not take,
        // and a reader of the life before may read this word first.
        self.word(table)
            .store(slots as u64 | ((used as u64 + 1) << 32), Ordering::Release);
        self.word(table + 1).fetch_add(1, Ordering::Relaxed);
        true
    }

    pub(super) fn partial_remove(&self, table: u32, slot: usize) -> usize {
        self.word(table + 2 + slot as u32)
            .store(TOMB, Ordering::Release);
        self.word(table + 1).fetch_sub(1, Ordering::Relaxed) as usize - 1
    }

    // Forwards records are appended under the run's lock and read without it: `count` is published
    // by release after the record. Same word count as a child table, so the two share free lists.

    pub(super) fn alloc_forwards(&self, slots: usize) -> Option<u32> {
        let class = table_class(slots);
        let table = match Self::freed(&self.free_tables[class]) {
            Some(table) => table,
            None => self.bump(2 + 2 * slots)?,
        };
        self.word(table + 1).store(0, Ordering::Relaxed);
        self.word(table).store(slots as u64, Ordering::Release);
        Some(table)
    }

    #[inline]
    pub(super) fn forwards_shape(&self, table: u32) -> (usize, usize) {
        let header = self.word(table).load(Ordering::Acquire);
        (header as u32 as usize, (header >> 32) as usize)
    }

    pub(super) fn forward_records(&self, table: u32) -> Vec<(u32, u32, u32)> {
        if table == NONE {
            return Vec::new();
        }
        let (_, count) = self.forwards_shape(table);
        let words = self.words(table + 2, 2 * count);
        (0..count)
            .map(|index| {
                let first = words[2 * index].load(Ordering::Relaxed);
                (
                    first as u32,
                    (first >> 32) as u32,
                    words[2 * index + 1].load(Ordering::Relaxed) as u32,
                )
            })
            .collect()
    }

    /// Where a block at `offset` of the run went: the oldest record whose split point is at or
    /// before it (later splits cut the shorter prefix).
    #[inline]
    pub(super) fn forwards_find(&self, table: u32, offset: u32) -> Option<(BlockRef, u32)> {
        if table == NONE {
            return None;
        }
        let (_, count) = self.forwards_shape(table);
        let (records, _) = self.words(table + 2, 2 * count).as_chunks::<2>();
        let oldest = records.partition_point(|[first, _]| {
            #[cfg(test)]
            self.record_reads.fetch_add(1, Ordering::Relaxed);
            first.load(Ordering::Relaxed) as u32 > offset
        });
        let [first, generation] = records.get(oldest)?;
        let first = first.load(Ordering::Relaxed);
        Some((
            BlockRef {
                run: (first >> 32) as u32,
                // Read again since the search: without the lock the table may be in reuse by now.
                offset: offset.checked_sub(first as u32)?,
            },
            generation.load(Ordering::Relaxed) as u32,
        ))
    }

    pub(super) fn forwards_push(&self, table: u32, at: u32, suffix: u32, generation: u32) -> bool {
        if table == NONE {
            return false;
        }
        let (slots, count) = self.forwards_shape(table);
        if count >= slots {
            return false;
        }
        let words = self.words(table + 2, 2 * slots);
        words[2 * count].store(u64::from(at) | (u64::from(suffix) << 32), Ordering::Relaxed);
        words[2 * count + 1].store(u64::from(generation), Ordering::Relaxed);
        self.word(table)
            .store(slots as u64 | ((count as u64 + 1) << 32), Ordering::Release);
        true
    }

    pub(super) fn forwards_grown(&self, table: u32) -> Option<u32> {
        let count = if table == NONE {
            0
        } else {
            self.forwards_shape(table).1
        };
        let max_slots = self.largest_table_slots();
        if count >= max_slots {
            return None;
        }
        let mut slots = MIN_TABLE_SLOTS;
        while slots < 2 * (count + 1) && slots < max_slots {
            slots *= 2;
        }
        let grown = self.alloc_forwards(slots)?;
        for (at, suffix, generation) in self.forward_records(table) {
            self.forwards_push(grown, at, suffix, generation);
        }
        Some(grown)
    }

    pub(super) fn partials_from(&self, entries: &[(u32, u32)]) -> Option<u32> {
        if entries.is_empty() {
            return Some(NONE);
        }
        if let &[(worker, cutoff)] = entries {
            return Some(encode_inline_partial(worker, cutoff));
        }
        let mut slots = MIN_TABLE_SLOTS;
        while slots < 2 * entries.len() {
            slots *= 2;
        }
        let table = self.alloc_partials(slots)?;
        for &(worker, cutoff) in entries {
            self.partial_put(table, worker, cutoff);
        }
        Some(table)
    }

    pub(super) fn partials_grown(&self, table: u32, extra: usize) -> Option<u32> {
        let entries = self.partial_entries(table);
        let needed = entries.len() + extra;
        let mut slots = MIN_TABLE_SLOTS;
        while slots < 2 * needed {
            slots *= 2;
        }
        let grown = self.alloc_partials(slots)?;
        for (worker, cutoff) in entries {
            self.partial_put(grown, worker, cutoff);
        }
        Some(grown)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/chain_index/arena/tests.rs"]
mod tests;
