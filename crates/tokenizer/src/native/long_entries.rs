//! A filter over long vocabulary entries: a piece with either of its two bits clear was never an
//! entry; one with both set is looked up as before.

use super::short_pieces::SHORT_PIECE_MAX_BYTES;

const BITS_PER_ENTRY: usize = 8;
const MIN_WORDS: usize = 64;
const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

pub(super) struct LongEntryFilter {
    words: Box<[u64]>,
    /// The filter holds `1 << (64 - shift)` words.
    shift: u32,
}

impl LongEntryFilter {
    pub(super) fn for_entries(entries: usize) -> Self {
        let words = (entries * BITS_PER_ENTRY)
            .div_ceil(u64::BITS as usize)
            .next_power_of_two()
            .max(MIN_WORDS);
        Self {
            words: vec![0; words].into_boxed_slice(),
            shift: u64::BITS - words.trailing_zeros(),
        }
    }

    fn slot(&self, piece: &[u8]) -> Option<(usize, u64)> {
        if piece.len() <= SHORT_PIECE_MAX_BYTES {
            return None;
        }
        let (head, _) = piece.split_first_chunk::<8>()?;
        let (_, tail) = piece.split_last_chunk::<8>()?;
        let head = u64::from_le_bytes(*head);
        let tail = u64::from_le_bytes(*tail);
        let hash = (head ^ tail.rotate_left(32) ^ piece.len() as u64).wrapping_mul(MULTIPLIER);
        // The word from the high bits, the two bits from the middle ones folded down (the
        // product's low bits know only the low bytes).
        let word = (hash >> self.shift) as usize;
        let folded = hash ^ (hash >> 32);
        let bits = (1u64 << (folded & 63)) | (1u64 << ((folded >> 6) & 63));
        Some((word, bits))
    }

    pub(super) fn insert(&mut self, piece: &[u8]) {
        if let Some((word, bits)) = self.slot(piece) {
            self.words[word] |= bits;
        }
    }

    /// Whether `piece` may be an entry: true for every piece inserted and for a piece the
    /// seed's keys cover (the seed answers for those); rarely for any other.
    pub(super) fn may_hold(&self, piece: &[u8]) -> bool {
        match self.slot(piece) {
            Some((word, bits)) => (self.words[word] & bits) == bits,
            None => true,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        size_of_val(&*self.words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(n: usize) -> Vec<Vec<u8>> {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let len = 16 + (state % 25) as usize;
                (0..len)
                    .map(|i| b'a' + ((state >> (i % 8 * 8)) as u8).wrapping_add(i as u8) % 26)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn every_inserted_piece_is_held() {
        let entries = pieces(3_000);
        let mut filter = LongEntryFilter::for_entries(entries.len());
        for piece in &entries {
            filter.insert(piece);
        }
        assert!(entries.iter().all(|piece| filter.may_hold(piece)));
    }

    #[test]
    fn pieces_never_inserted_are_rarely_held_and_short_ones_always() {
        let entries = pieces(3_000);
        let mut filter = LongEntryFilter::for_entries(entries.len());
        for piece in &entries {
            filter.insert(piece);
        }
        let others: Vec<Vec<u8>> = pieces(13_000).into_iter().skip(3_000).collect();
        let held = others.iter().filter(|piece| filter.may_hold(piece)).count();
        assert!(
            held * 10 < others.len(),
            "{held} of {} other pieces held",
            others.len()
        );
        assert!(filter.may_hold(b"a short piece"));
        let none = LongEntryFilter::for_entries(0);
        assert!(!none.may_hold(b"a piece of sixteen bytes or more"));
        assert_eq!(none.bytes(), MIN_WORDS * 8);
    }
}
