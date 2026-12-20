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

pub(super) fn class_capacity(class: usize) -> usize {
    if class < FINE_ARRAY_CLASSES {
        4 * (class + 2)
    } else if class < SMALL_ARRAY_CLASSES {
        8 * (class - FINE_ARRAY_CLASSES + 5)
    } else {
        let above = class - SMALL_ARRAY_CLASSES;
        let low = 1usize << (7 + above / 4);
        low + (above % 4 + 1) * (low / 4)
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

/// Reserves three full bump chunks below the arena cap against single-lane self-starvation after
/// an eager split; concurrent writers share the bump pointer and can still exhaust those chunks.
pub(super) const SPLIT_BUMP_LIMIT: u64 = ((WORD_DIR - 3) * WORD_CHUNK) as u64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableAlloc {
    Required,
    Optional,
}

/// An allocation never crosses a chunk, so any array is one slice.
pub(super) struct WordArena {
    pub(super) dir: Box<[OnceLock<Box<[AtomicU64]>>]>,
    pub(super) next: AtomicU64,
    /// Words one allocation may take (a chunk); a larger table or array is refused, which the grow
    /// paths ask first (`largest_table_slots`, `array_fits`). Tests lower it to reach the caps.
    pub(super) cap_words: usize,
    pub(super) free_arrays: Vec<SegQueue<u32>>,
    pub(super) free_tables: free_tables::FreeTables,
    pub(super) free_partials: Vec<SegQueue<u32>>,
    #[cfg(test)]
    pub(super) take_probes: AtomicUsize,
    #[cfg(test)]
    pub(super) take_scans: AtomicUsize,
}

impl WordArena {
    pub(super) fn new() -> Self {
        Self {
            dir: (0..WORD_DIR).map(|_| OnceLock::new()).collect(),
            next: AtomicU64::new(1),
            cap_words: WORD_CHUNK,
            free_arrays: (0..ARRAY_CLASSES).map(|_| SegQueue::new()).collect(),
            free_tables: free_tables::FreeTables::new(),
            free_partials: (0..TABLE_CLASSES).map(|_| SegQueue::new()).collect(),
            #[cfg(test)]
            take_probes: AtomicUsize::new(0),
            #[cfg(test)]
            take_scans: AtomicUsize::new(0),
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
        debug_assert!(0 < count && count <= WORD_CHUNK);
        loop {
            let current = self.next.load(Ordering::Relaxed);
            let mut start = current as usize;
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
        class_capacity(array_class(capacity.max(8))) + 2 <= self.cap_words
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
        let arrays: usize = self
            .free_arrays
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (class_capacity(class) + 2))
            .sum();
        let tables = self.free_tables.free_words();
        let partials: usize = self
            .free_partials
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (2 + (MIN_TABLE_SLOTS << class)))
            .sum();
        arrays + tables + partials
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
            self.bump(capacity + 2)?
        } else {
            recycled
        };
        let data = start + 2;
        for (slot, hash) in self.words(data, len).iter().zip(contents) {
            slot.store(hash, Ordering::Relaxed);
        }
        self.word(start + 1).store(1, Ordering::Relaxed);
        self.word(start)
            .store(pack(len as u32, capacity as u32), Ordering::Release);
        Some(data)
    }

    #[inline]
    pub(super) fn array_header(&self, data: u32) -> &AtomicU64 {
        self.word(data - 2)
    }

    pub(super) fn array_capacity(&self, data: u32) -> usize {
        unpack(self.array_header(data).load(Ordering::Relaxed)).1 as usize
    }

    /// One more run shares this array.
    pub(super) fn array_retain(&self, data: u32) {
        self.word(data - 1).fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn array_release(&self, data: u32) {
        if data == NONE {
            return;
        }
        if self.word(data - 1).fetch_sub(1, Ordering::AcqRel) == 1 {
            let (_, capacity) = unpack(self.array_header(data).load(Ordering::Relaxed));
            self.free_arrays[array_class(capacity as usize)].push(data - 2);
        }
    }

    #[inline(always)]
    fn take_table(&self, slots: usize, mode: TableAlloc) -> Option<u32> {
        let class = table_class(slots);
        if let Some(table) = self
            .free_tables
            .take(class, || self.used() < SPLIT_BUMP_LIMIT)
        {
            return Some(table);
        }
        if let Some(table) = self.bump(2 + 2 * slots) {
            return Some(table);
        }
        if mode == TableAlloc::Required {
            self.free_tables.take_unmasked(class)
        } else {
            None
        }
    }

    fn alloc_table_with(&self, slots: usize, mode: TableAlloc) -> Option<u32> {
        let table = self.take_table(slots, mode)?;
        for word in self.words(table + 2, 2 * slots) {
            word.store(0, Ordering::Relaxed);
        }
        self.word(table + 1).store(0, Ordering::Relaxed);
        self.word(table).store(slots as u64, Ordering::Release);
        Some(table)
    }

    pub(super) fn alloc_table(&self, slots: usize) -> Option<u32> {
        self.alloc_table_with(slots, TableAlloc::Required)
    }

    pub(super) fn free_table(&self, table: u32) {
        if table == NONE {
            return;
        }
        let slots = self.table_slots(table);
        self.free_tables.push(table_class(slots), table);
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
            let entry = words.get(2 * index + 1)?.load(Ordering::Acquire);
            if entry == 0 {
                return None;
            }
            if entry != TOMB && words.get(2 * index)?.load(Ordering::Relaxed) == head {
                return Some((entry as u32, (entry >> 32) as u32));
            }
            index = (index + 1) & mask;
        }
        None
    }

    /// The head word is taken by compare-and-swap, then the run word is published; a reader stops
    /// at an empty run word, and a writer meeting the same head in flight waits for it.
    pub(super) fn table_claim(&self, table: u32, key: u64, child: u32, generation: u32) -> Claim {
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
                    return Claim::Exists(run as u32, (run >> 32) as u32);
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
            let entry = words[2 * index + 1].load(Ordering::Relaxed);
            if entry == 0 {
                break;
            }
            if entry != TOMB && entry as u32 == run {
                return self.table_tombstone(table, &words[2 * index + 1]);
            }
            index = (index + 1) & mask;
        }
        #[cfg(test)]
        self.take_scans.fetch_add(1, Ordering::Relaxed);
        for index in 0..slots {
            let entry = words[2 * index + 1].load(Ordering::Relaxed);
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
        let compacted = self.alloc_table_with(self.table_slots(table), TableAlloc::Optional)?;
        for (head, run, generation) in self.table_entries(table) {
            self.table_put(compacted, head, run, generation);
        }
        Some(compacted)
    }

    pub(super) fn table_from(&self, entries: &[(u64, u32, u32)]) -> Option<u32> {
        self.table_from_with(entries, TableAlloc::Required)
    }

    pub(super) fn table_from_optional(&self, entries: &[(u64, u32, u32)]) -> Option<u32> {
        self.table_from_with(entries, TableAlloc::Optional)
    }

    fn table_from_with(&self, entries: &[(u64, u32, u32)], mode: TableAlloc) -> Option<u32> {
        if entries.is_empty() {
            return Some(NONE);
        }
        let table = self.table_for_with(entries.len(), mode)?;
        for &(key, run, generation) in entries {
            self.table_put(table, key, run, generation);
        }
        Some(table)
    }

    pub(super) fn table_for(&self, entries: usize) -> Option<u32> {
        self.table_for_with(entries, TableAlloc::Required)
    }

    fn table_for_with(&self, entries: usize, mode: TableAlloc) -> Option<u32> {
        self.alloc_table_with(slots_for(entries + 1).min(self.largest_table_slots()), mode)
    }

    pub(super) fn table_dead(&self, table: u32) -> usize {
        let header = self.word(table).load(Ordering::Relaxed);
        ((header >> 32) as usize)
            .saturating_sub(self.word(table + 1).load(Ordering::Relaxed) as usize)
    }
}

impl WordArena {
    // A worker a partials table lists holds the run's blocks `[0, cutoff)` with `0 < cutoff < len`.

    pub(super) fn alloc_partials(&self, slots: usize) -> Option<u32> {
        let class = table_class(slots);
        let table = match Self::freed(&self.free_partials[class]) {
            Some(table) => table,
            None => self.bump(2 + slots)?,
        };
        for word in self.words(table + 2, slots) {
            word.store(0, Ordering::Relaxed);
        }
        self.word(table + 1).store(0, Ordering::Relaxed);
        self.word(table).store(slots as u64, Ordering::Release);
        Some(table)
    }

    pub(super) fn free_partials(&self, table: u32) {
        if table == NONE {
            return;
        }
        let slots = self.word(table).load(Ordering::Relaxed) as u32 as usize;
        self.free_partials[table_class(slots)].push(table);
    }

    #[inline]
    pub(super) fn partials_shape(&self, table: u32) -> (usize, usize) {
        let header = self.word(table).load(Ordering::Relaxed);
        (header as u32 as usize, (header >> 32) as usize)
    }

    pub(super) fn partial_entries(&self, table: u32) -> Vec<(u32, u32)> {
        if table == NONE {
            return Vec::new();
        }
        let (_, used) = self.partials_shape(table);
        self.words(table + 2, used)
            .iter()
            .map(|slot| slot.load(Ordering::Relaxed))
            .filter(|entry| *entry != 0 && *entry != TOMB)
            .map(|entry| (entry as u32, (entry >> 32) as u32))
            .collect()
    }

    pub(super) fn partial_find(&self, table: u32, worker: u32) -> Option<(usize, u32)> {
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
        let table = self.take_table(slots, TableAlloc::Required)?;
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
        let words = self.words(table + 2, 2 * count);
        (0..count).find_map(|index| {
            let first = words.get(2 * index)?.load(Ordering::Relaxed);
            let at = first as u32;
            if at > offset {
                return None;
            }
            Some((
                BlockRef {
                    run: (first >> 32) as u32,
                    offset: offset - at,
                },
                words.get(2 * index + 1)?.load(Ordering::Relaxed) as u32,
            ))
        })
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
        let records = self.forward_records(table);
        let mut slots = MIN_TABLE_SLOTS;
        while slots < 2 * (records.len() + 1) {
            slots *= 2;
        }
        let grown = self.alloc_forwards(slots)?;
        for (at, suffix, generation) in records {
            self.forwards_push(grown, at, suffix, generation);
        }
        Some(grown)
    }

    pub(super) fn partials_from(&self, entries: &[(u32, u32)]) -> Option<u32> {
        if entries.is_empty() {
            return Some(NONE);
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

#[inline]
pub(super) fn pack(used: u32, capacity: u32) -> u64 {
    (u64::from(capacity) << 32) | u64::from(used)
}

#[inline]
pub(super) fn unpack(header: u64) -> (u32, u32) {
    (header as u32, (header >> 32) as u32)
}
