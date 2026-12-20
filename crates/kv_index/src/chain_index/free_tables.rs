//! Free lists for child and forwarding tables with a donor-class bitmask and zero-loss splitting of
//! larger freed tables into smaller classes.

use super::*;

const _: () = assert!(MIN_TABLE_SLOTS == 2);

/// Smallest class (`8` slots, `18` words) that can be carved for a smaller class.
const FIRST_DONOR_CLASS: usize = 2;

/// Largest table class that fits in one arena chunk (`2 + 2 * slots <= WORD_CHUNK`).
const MAX_TABLE_CLASS: usize =
    WORD_CHUNK_BITS as usize - 2 - MIN_TABLE_SLOTS.trailing_zeros() as usize;
const _: () = assert!(MAX_TABLE_CLASS < TABLE_CLASSES);

/// Words occupied by one child or forwarding table of `class`: two header words plus two per slot.
const fn table_words(class: usize) -> usize {
    2 + 2 * (MIN_TABLE_SLOTS << class)
}

/// Whether an even word count `rem` can be tiled by valid table sizes.
const fn can_tile(rem: usize) -> bool {
    rem == 0 || rem == 6 || rem == 10 || rem == 12 || rem >= 16
}

#[inline(always)]
fn first_splittable(class: usize) -> usize {
    class + 1 + usize::from(class < 2)
}

/// Per-class table free lists paired with a bitmask of splittable donor classes (`>= 2`).
pub(super) struct FreeTables {
    lists: Vec<SegQueue<u32>>,
    bits: AtomicU32,
    #[cfg(test)]
    splits: AtomicUsize,
    #[cfg(test)]
    clears: AtomicUsize,
}

impl FreeTables {
    pub(super) fn new() -> Self {
        Self {
            lists: (0..TABLE_CLASSES).map(|_| SegQueue::new()).collect(),
            bits: AtomicU32::new(0),
            #[cfg(test)]
            splits: AtomicUsize::new(0),
            #[cfg(test)]
            clears: AtomicUsize::new(0),
        }
    }

    pub(super) fn free_words(&self) -> usize {
        self.lists
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * table_words(class))
            .sum()
    }

    pub(super) fn push(&self, class: usize, table: u32) {
        self.lists[class].push(table);
        if class >= FIRST_DONOR_CLASS {
            let bit = 1u32 << class;
            // SeqCst after the push's tail CAS: a racing `clear_empty_bit` sees the push or we see
            // its clear.
            if self.bits.load(Ordering::SeqCst) & bit == 0 {
                self.bits.fetch_or(bit, Ordering::SeqCst);
            }
        }
    }

    /// Take an exact freed table unmasked, else carve a larger donor when `allow_split`.
    #[inline(always)]
    pub(super) fn take(&self, class: usize, allow_split: impl FnOnce() -> bool) -> Option<u32> {
        if let Some(table) = WordArena::freed(&self.lists[class]) {
            return Some(table);
        }
        let bits = self.bits.load(Ordering::Relaxed);
        if bits & (1u32 << class) != 0 {
            self.clear_empty_bit(class);
        }
        let first_big = first_splittable(class);
        if bits >> first_big != 0 && allow_split() {
            return self.split_freed(class);
        }
        None
    }

    /// Exhaustion fallback: probe exact then splittable queues directly, ignoring any cleared bit.
    #[cold]
    #[inline(never)]
    pub(super) fn take_unmasked(&self, class: usize) -> Option<u32> {
        if let Some(table) = WordArena::freed(&self.lists[class]) {
            return Some(table);
        }
        let first_big = first_splittable(class);
        for big in first_big..=MAX_TABLE_CLASS {
            if let Some(base) = WordArena::freed(&self.lists[big]) {
                return Some(self.carve(base, class, big));
            }
        }
        None
    }

    /// Clear `class` after an empty pop, restoring it if a concurrent push landed.
    #[cold]
    #[inline(never)]
    fn clear_empty_bit(&self, class: usize) {
        #[cfg(test)]
        self.clears.fetch_add(1, Ordering::Relaxed);
        let bit = 1u32 << class;
        self.bits.fetch_and(!bit, Ordering::SeqCst);
        if !self.lists[class].is_empty() {
            self.bits.fetch_or(bit, Ordering::SeqCst);
        }
    }

    /// Carve `wanted` from the smallest larger freed table whose remainder can be tiled.
    #[cold]
    #[inline(never)]
    fn split_freed(&self, wanted: usize) -> Option<u32> {
        let first_big = first_splittable(wanted);
        if first_big > MAX_TABLE_CLASS {
            return None;
        }
        let mask = ((1u32 << (MAX_TABLE_CLASS + 1)) - 1) & !((1u32 << first_big) - 1);
        let mut candidates = self.bits.load(Ordering::Relaxed) & mask;
        while candidates != 0 {
            let big = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let Some(base) = WordArena::freed(&self.lists[big]) else {
                self.clear_empty_bit(big);
                continue;
            };
            return Some(self.carve(base, wanted, big));
        }
        None
    }

    fn carve(&self, base: u32, wanted: usize, big: usize) -> u32 {
        #[cfg(test)]
        self.splits.fetch_add(1, Ordering::Relaxed);
        let need = table_words(wanted);
        let mut rem = table_words(big) - need;
        debug_assert!(can_tile(rem));
        let mut pos = base as usize + need;
        let mut pushed_bits = 0u32;
        for k in (0..big).rev() {
            if rem == 0 {
                break;
            }
            let w = table_words(k);
            while w <= rem && can_tile(rem - w) {
                // Pushed after popping `base`, so `WordArena::freed`'s fence chain holds transitively.
                self.lists[k].push(pos as u32);
                if k >= FIRST_DONOR_CLASS {
                    pushed_bits |= 1u32 << k;
                }
                pos += w;
                rem -= w;
            }
        }
        if pushed_bits != 0 {
            self.bits.fetch_or(pushed_bits, Ordering::SeqCst);
        }
        base
    }

    #[cfg(test)]
    pub(super) fn lists(&self) -> &[SegQueue<u32>] {
        &self.lists
    }

    #[cfg(test)]
    pub(super) fn bits(&self) -> u32 {
        self.bits.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn splits(&self) -> usize {
        self.splits.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn clears(&self) -> usize {
        self.clears.load(Ordering::Relaxed)
    }
}
