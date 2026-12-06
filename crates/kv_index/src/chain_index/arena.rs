//! The word arena behind the chain index: hash and engine-hash arrays, child tables,
//! partial-holder tables and forwarding records in one address space of 64-bit words, with
//! per-class free lists.

use super::*;

/// Hash array capacity class: `8, 12, .., 32` in steps of 4, `40, 48, .., 128` in steps of 8,
/// then four classes per octave (`160, 192, 224, 256, 320, ..`), so an array wastes at most a
/// quarter of its words to the class, not half; a run of 140 blocks with its slack lands in 160,
/// not 256, and a run of 10 (or one grown past 8 a block at a time) in 12, not 16.
pub(super) fn array_class(capacity: usize) -> usize {
    if capacity <= 4 * (FINE_ARRAY_CLASSES + 1) {
        capacity.div_ceil(4).max(2) - 2
    } else if capacity <= 8 * (SMALL_ARRAY_CLASSES - FINE_ARRAY_CLASSES + 4) {
        FINE_ARRAY_CLASSES + capacity.div_ceil(8) - 5
    } else {
        // `capacity` in `(low, 2 * low]` with `low` a power of two from 128 up.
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

/// Room for `len` hashes plus a little for decode extensions.
pub(super) fn capacity_for(len: usize) -> usize {
    len + (len / 8).max(2)
}

pub(super) fn table_class(slots: usize) -> usize {
    (slots.trailing_zeros() as usize).saturating_sub(MIN_TABLE_SLOTS.trailing_zeros() as usize)
}

/// Slots of a child table for `needed` entries at three-quarters load, from `MIN_TABLE_SLOTS`
/// up: the size every table is built or rebuilt at.
pub(super) fn slots_for(needed: usize) -> usize {
    let mut slots = MIN_TABLE_SLOTS;
    while needed * 4 > slots * 3 {
        slots *= 2;
    }
    slots
}

/// Append-only storage of 64-bit words in fixed chunks with free lists per size class. Holds
/// hash arrays (`used | capacity << 32`, `refs`, then the hashes) and child tables
/// (`slots | used << 32`, `live`, then `(head hash, run id | generation << 32)` slots). An
/// allocation never crosses a chunk, so any array is one slice.
pub(super) struct WordArena {
    pub(super) dir: Box<[OnceLock<Box<[AtomicU64]>>]>,
    pub(super) next: AtomicU64,
    /// Words one allocation may take: a chunk, since an allocation never crosses one. A table
    /// or array that would need more is refused (`largest_table_slots`, `array_fits`), which
    /// the grow paths ask before they allocate; tests lower it to reach the caps in a few stores.
    pub(super) cap_words: usize,
    pub(super) free_arrays: Vec<SegQueue<u32>>,
    pub(super) free_tables: Vec<SegQueue<u32>>,
    pub(super) free_partials: Vec<SegQueue<u32>>,
    /// Slots `table_take` probed and the scans it fell back to: a test shows an unlink lands on
    /// its slot instead of walking the table.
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
            free_tables: (0..TABLE_CLASSES).map(|_| SegQueue::new()).collect(),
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

    /// `count` consecutive words starting at `start` (all within one chunk, as allocated). A
    /// lock-free reader may compute `count` from a header that is being recycled under it; it
    /// confirms the run's version afterwards and discards what it read, so the slice is clamped
    /// to the chunk rather than trusted.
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
    /// the step that took the block off that run. That step stands ahead of the block's push:
    /// in its own thread, or through the count's decrement, which acquires and releases, where
    /// two runs shared an array. The list hands the block from its push to this pop in order.
    /// A later holder's stores are not this fence's. The rule for a holder that did not take
    /// the block: write it by release, by a read-modify-write behind a store of the taker's,
    /// or behind the start of a step.
    fn freed(list: &SegQueue<u32>) -> Option<u32> {
        let block = list.pop()?;
        fence(Ordering::Release);
        Some(block)
    }

    /// Fresh words inside one chunk; `None`, with nothing taken, where they would pass the
    /// 2^32 words of the arena.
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

    /// Whether a hash array of `capacity` words, rounded up to its class, fits one chunk with
    /// its two header words: the longest array is the largest class two words short of a chunk.
    pub(super) fn array_fits(&self, capacity: usize) -> bool {
        class_capacity(array_class(capacity.max(8))) + 2 <= self.cap_words
    }

    /// The largest child table that fits one chunk with its two header words (2^18 slots at the
    /// arena's chunk): the one table that cannot grow.
    #[inline]
    pub(super) fn largest_table_slots(&self) -> usize {
        let room = (self.cap_words - 2) / 2;
        1 << (usize::BITS - 1 - room.leading_zeros())
    }

    /// Bytes of chunks taken from the process allocator: what the arena costs in memory.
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
        arrays + tables + partials
    }

    // ---- hash arrays: [used | capacity << 32][refs][hash; capacity], data = start + 2 ----

    /// A hash array holding `contents` with room for at least `capacity`; returns the data start,
    /// or `None` where the arena is at its end. The words come off an iterator of known length,
    /// so a caller hands them where they lie and builds no list of its own.
    pub(super) fn alloc_array(
        &self,
        contents: impl ExactSizeIterator<Item = u64>,
        capacity: usize,
    ) -> Option<u32> {
        let len = contents.len();
        let wanted = array_class(capacity.max(len).max(8));
        // A freed array of the wanted class, else of one up to an octave larger: fresh words
        // are bumped only when nothing in that range is free, so the free lists of neighbouring
        // classes do not fill while others bump (churn moves arrays between classes as runs
        // grow and die).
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

    /// Words an array can hold: the class it was given, which may be larger than asked for.
    pub(super) fn array_capacity(&self, data: u32) -> usize {
        unpack(self.array_header(data).load(Ordering::Relaxed)).1 as usize
    }

    /// One more run shares this array.
    pub(super) fn array_retain(&self, data: u32) {
        if data == NONE {
            return;
        }
        self.word(data - 1).fetch_add(1, Ordering::Relaxed);
    }

    /// One run fewer uses this array; the last one frees it.
    pub(super) fn array_release(&self, data: u32) {
        if data == NONE {
            return;
        }
        if self.word(data - 1).fetch_sub(1, Ordering::AcqRel) == 1 {
            let (_, capacity) = unpack(self.array_header(data).load(Ordering::Relaxed));
            self.free_arrays[array_class(capacity as usize)].push(data - 2);
        }
    }

    // ---- child tables: [slots | used << 32][live][(head, run | gen << 32); slots] ----

    /// An empty child table of `slots` slots; `None` where the arena is at its end.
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

    /// Live entries of a table (`NONE` has none). Every table keeps its live
    /// count in the word after its header, a window's child table and a run's
    /// partials table alike, so both kinds are read here.
    #[inline]
    pub(super) fn table_live(&self, table: u32) -> usize {
        if table == NONE {
            0
        } else {
            self.word(table + 1).load(Ordering::Relaxed) as usize
        }
    }

    /// The child continuing with `head`, as `(run, generation)`.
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

    /// Claim a slot for `key` without a lock: the head word is taken by compare-and-swap, then the
    /// run word is published. A reader stops at an empty run word, so an entry in flight is simply
    /// not there yet for it; a writer that meets the same head in flight waits for it.
    pub(super) fn table_claim(&self, table: u32, key: u64, child: u32, generation: u32) -> Claim {
        if table == NONE {
            return Claim::Full;
        }
        let header = self.word(table).load(Ordering::Relaxed);
        let (slots, claimed) = (header as u32 as usize, (header >> 32) as usize);
        if slots == 0 || !slots.is_power_of_two() {
            return Claim::Full;
        }
        // From 8 slots up, a table takes live entries up to the three-quarters load every table
        // is built and rebuilt at, and claimed slots (live and tombstoned: a claim never takes a
        // tombstone back) up to seven eighths; a table of 2 or 4 slots takes claims until its
        // probe finds no empty slot, a full probe of it being a few words. A claim past a bound
        // is left to the locked path, which rebuilds the table from its live entries, or
        // declines the claim where the largest table holds its cap of live entries.
        // The counts are read once, before the probe, so each bound holds up to the claims in
        // flight on the table at once. Within that, from 8 slots up a probe for an absent child
        // ends at an empty slot and the eighth between the two bounds spaces two rebuilds of one
        // size by at least one store; a smaller table may fill, and a probe then reads its every
        // slot.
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

    /// Live `(head, run, generation)` entries of a table.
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

    /// Tombstone the entry of `run`, keyed `key` (its offset under the run and its first content
    /// hash, the key `table_find` probes by); returns the live count left. The probe meets the
    /// entry within the slots between the key's home and it: none of them is empty while the
    /// entry is live, and the table is only rebuilt under the lock the caller holds. The scan of
    /// every slot behind it is a safety net for an entry the probe does not meet, not the path.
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

    /// Tombstone one entry's run word; returns the live count left.
    fn table_tombstone(&self, table: u32, run_word: &AtomicU64) -> u64 {
        run_word.store(TOMB, Ordering::Release);
        self.word(table + 1).fetch_sub(1, Ordering::Relaxed) - 1
    }

    /// Whether `table` can take one more live entry in a table that fits a chunk: false at the
    /// fan-out cap, the largest table at the three-quarters load.
    pub(super) fn table_can_grow(&self, table: u32) -> bool {
        slots_for(self.table_live(table) + 1) <= self.largest_table_slots()
    }

    /// A new table holding the live entries of `table` plus room for one more; `None` when that
    /// table would not fit a chunk (the run is at the arena's fan-out cap) or the arena is at
    /// its end.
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

    /// A table of the same size holding only the live entries of `table`: for the largest
    /// table, whose tombstones no growth will ever take. `None` where the arena is at its end.
    pub(super) fn table_compacted(&self, table: u32) -> Option<u32> {
        let compacted = self.alloc_table(self.table_slots(table))?;
        for (head, run, generation) in self.table_entries(table) {
            self.table_put(compacted, head, run, generation);
        }
        Some(compacted)
    }

    /// A table holding `entries` (`(key, run, generation)`) with room for one more, the largest
    /// table when they are already at its load (a split moving the children of a run at the
    /// fan-out cap); `NONE` for none, `None` where the arena is at its end.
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

    /// An empty table with room for `entries` entries and one more, the largest table when they
    /// are already at its load; `None` where the arena is at its end.
    pub(super) fn table_for(&self, entries: usize) -> Option<u32> {
        self.alloc_table(slots_for(entries + 1).min(self.largest_table_slots()))
    }

    /// Tombstoned slots of a table: entries taken out since it was built.
    pub(super) fn table_dead(&self, table: u32) -> usize {
        let header = self.word(table).load(Ordering::Relaxed);
        ((header >> 32) as usize)
            .saturating_sub(self.word(table + 1).load(Ordering::Relaxed) as usize)
    }
}

impl WordArena {
    // ---- partial holders: [slots | used << 32][live][(worker | cutoff << 32); slots] ----
    // Entries are appended in slot order; a removed entry is a tombstone. A worker listed here
    // holds the run's blocks `[0, cutoff)` with `0 < cutoff < len`.

    /// An empty partial table of `slots` slots; `None` where the arena is at its end.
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

    /// `(slots, used)` of a partial table.
    #[inline]
    pub(super) fn partials_shape(&self, table: u32) -> (usize, usize) {
        let header = self.word(table).load(Ordering::Relaxed);
        (header as u32 as usize, (header >> 32) as usize)
    }

    /// Live `(worker, cutoff)` entries, in slot order.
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

    /// The slot and cutoff of `worker`, if it is a partial holder.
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

    /// The largest cutoff among the partial holders (0 when there are none).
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

    /// Append an entry; `false` when the table is full.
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

    /// Tombstone a slot; returns the live count left.
    pub(super) fn partial_remove(&self, table: u32, slot: usize) -> usize {
        self.word(table + 2 + slot as u32)
            .store(TOMB, Ordering::Release);
        self.word(table + 1).fetch_sub(1, Ordering::Relaxed) as usize - 1
    }

    // ---- forwarding records: [slots | count << 32][0][(at | suffix << 32), generation; slots] ----
    // Appended under the run's lock, read without it: `count` is published with a release store
    // after the record, and a reader checks the run's version around the read. Same word count as
    // a child table of the same slot count, so the two share free lists.

    /// An empty forward table of `slots` slots; `None` where the arena is at its end.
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

    /// The records of a table, oldest first.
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

    /// Append a record; `false` when the table is full.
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

    /// A new table with the records of `table` and room for more; `None` where the arena is at
    /// its end.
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

    /// A partial table holding `entries`; `NONE` for none, `None` where the arena is at its end.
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

    /// A new table with the live entries of `table` and room for `extra` more; `None` where the
    /// arena is at its end.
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
