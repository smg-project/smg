//! Free lists for child and forwarding tables with a class bitmask and zero-loss splitting of
//! larger freed tables into smaller classes.

use super::*;

const _: () = assert!(MIN_TABLE_SLOTS == 2);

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

fn pop_freed(list: &SegQueue<u32>) -> Option<u32> {
    let block = list.pop()?;
    fence(Ordering::Release);
    Some(block)
}

/// Per-class table free lists paired with a bitmask of classes that may be non-empty.
pub(super) struct FreeTables {
    lists: Vec<SegQueue<u32>>,
    bits: AtomicU32,
}

impl FreeTables {
    pub(super) fn new() -> Self {
        Self {
            lists: (0..TABLE_CLASSES).map(|_| SegQueue::new()).collect(),
            bits: AtomicU32::new(0),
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
        self.bits.fetch_or(1u32 << class, Ordering::SeqCst);
    }

    /// Take a freed table of `class`, else carve one from a larger freed table.
    #[inline(always)]
    pub(super) fn take(&self, class: usize) -> Option<u32> {
        let bits = self.bits.load(Ordering::Relaxed);
        if bits & (1u32 << class) != 0 {
            if let Some(table) = pop_freed(&self.lists[class]) {
                return Some(table);
            }
            self.clear_empty_bit(class);
        }
        let first_big = first_splittable(class);
        if bits >> first_big != 0 {
            return self.split_freed(class);
        }
        None
    }

    /// Clear `class` after an empty pop, restoring it if a concurrent push landed.
    #[cold]
    #[inline(never)]
    fn clear_empty_bit(&self, class: usize) {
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
        let need = table_words(wanted);
        let mask = ((1u32 << (MAX_TABLE_CLASS + 1)) - 1) & !((1u32 << first_big) - 1);
        let mut candidates = self.bits.load(Ordering::Relaxed) & mask;
        while candidates != 0 {
            let big = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let Some(base) = pop_freed(&self.lists[big]) else {
                self.clear_empty_bit(big);
                continue;
            };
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
                    self.lists[k].push(pos as u32);
                    pushed_bits |= 1u32 << k;
                    pos += w;
                    rem -= w;
                }
            }
            if pushed_bits != 0 {
                self.bits.fetch_or(pushed_bits, Ordering::SeqCst);
            }
            return Some(base);
        }
        None
    }

    #[cfg(test)]
    pub(super) fn lists(&self) -> &[SegQueue<u32>] {
        &self.lists
    }

    #[cfg(test)]
    pub(super) fn bits(&self) -> u32 {
        self.bits.load(Ordering::Relaxed)
    }
}
