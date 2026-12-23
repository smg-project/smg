use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

const BLOCK_BITS: u32 = 9;
const BLOCK: usize = 1 << BLOCK_BITS;

/// Counts trail the bits while a flip is in flight, and racing flips of one place can push them out
/// of bounds; reads clamp to bounds.
#[derive(Debug)]
pub struct RefusedSet {
    words: Box<[AtomicU64]>,
    places: u32,
    count: AtomicI64,
}

impl RefusedSet {
    /// Starts open. Panics if `places` exceeds `u32::MAX`.
    #[must_use]
    pub fn new(places: usize) -> Self {
        assert!(u32::try_from(places).is_ok(), "place count exceeds u32");
        let words = places.div_ceil(64) + places.saturating_sub(1) / BLOCK;
        Self {
            words: (0..words).map(|_| AtomicU64::new(0)).collect(),
            places: places as u32,
            count: AtomicI64::new(0),
        }
    }

    /// Returns whether `place` changed from open to refused.
    pub fn refuse(&self, place: usize) -> bool {
        self.set(place, true)
    }

    /// Returns whether `place` changed from refused to open.
    pub fn open(&self, place: usize) -> bool {
        self.set(place, false)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn is_refused(&self, place: usize) -> bool {
        place < self.places as usize
            && self.words[place / 64].load(Ordering::Acquire) & (1 << (place % 64)) != 0
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn first_word(&self) -> u64 {
        self.words
            .first()
            .map_or(0, |word| word.load(Ordering::Acquire))
    }

    fn set(&self, place: usize, refused: bool) -> bool {
        if place >= self.places as usize {
            return false;
        }
        let (word, bit) = (&self.words[place / 64], 1 << (place % 64));
        // AcqRel pairs caller writes before this flip with later Acquire/AcqRel reads of this word.
        let previous = if refused {
            word.fetch_or(bit, Ordering::AcqRel)
        } else {
            word.fetch_and(!bit, Ordering::AcqRel)
        };
        if (previous & bit != 0) == refused {
            return false;
        }
        let delta: i64 = if refused { 1 } else { -1 };
        if self.places as usize > BLOCK {
            let counts = &self.words[(self.places as usize).div_ceil(64)..];
            let mut block = place / BLOCK;
            // Fenwick counts for complete 512-place blocks follow the bit words as signed i64 values.
            // Release publishes the bit flip before readers observe the updated counts.
            while let Some(count) = counts.get(block) {
                count.fetch_add(delta.cast_unsigned(), Ordering::Release);
                block |= block + 1;
            }
        }
        self.count.fetch_add(delta, Ordering::Release);
        true
    }
}

impl super::RefusedPlaces for RefusedSet {
    fn list_size(&self) -> usize {
        self.places as usize
    }

    fn refused_count(&self) -> usize {
        self.count
            .load(Ordering::Acquire)
            .clamp(0, i64::from(self.places)) as usize
    }

    fn open_at(&self, except: Option<usize>, mut rank: usize) -> Result<usize, usize> {
        let drawn = rank;
        let places = self.places as usize;
        let (bits, counts) = self.words.split_at(places.div_ceil(64));
        let mut first = 0;
        if !counts.is_empty() {
            let skip = except.filter(|&p| {
                p < places && bits[p / 64].load(Ordering::Acquire) & (1 << (p % 64)) == 0
            });
            for bit in (BLOCK_BITS..u32::BITS).rev() {
                let width = 1 << bit;
                let middle = first + width;
                if let Some(count) = counts.get(middle / BLOCK - 1) {
                    let omitted = skip.is_some_and(|p| (first..middle).contains(&p));
                    let refused = count
                        .load(Ordering::Acquire)
                        .cast_signed()
                        .clamp(0, 1i64 << bit) as usize;
                    let open = (width - usize::from(omitted)).saturating_sub(refused);
                    if rank >= open {
                        rank -= open;
                        first = middle;
                    }
                }
            }
        }
        for (offset, word) in bits[first / 64..].iter().take(BLOCK / 64).enumerate() {
            let start = first + offset * 64;
            let mut open = !word.load(Ordering::Acquire);
            if places - start < 64 {
                open &= (1 << (places - start)) - 1;
            }
            if let Some(except) = except.filter(|&at| at / 64 == start / 64) {
                open &= !(1 << (except % 64));
            }
            let here = open.count_ones() as usize;
            if rank < here {
                return Ok(start + nth_set_bit(open, rank as u32));
            }
            rank -= here;
        }
        Err(drawn - rank)
    }
}

#[inline(always)]
pub(crate) fn nth_set_bit(mut word: u64, mut rank: u32) -> usize {
    let mut at = 0;
    for width in [32, 16, 8, 4, 2, 1] {
        let low = (word & ((1 << width) - 1)).count_ones();
        if rank >= low {
            rank -= low;
            word >>= width;
            at += width;
        }
    }
    at
}

#[cfg(test)]
#[path = "../../tests/unit/engine/refused_places/tests.rs"]
mod tests;
