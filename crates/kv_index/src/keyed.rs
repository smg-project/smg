//! The word a map draws where it is built, and the keyed mix the lane map and the group view
//! hash their keys with, so where a key lands does not follow from the key alone.

use std::hash::{BuildHasher, Hasher, RandomState};

pub(crate) fn drawn_word() -> u64 {
    RandomState::new().hash_one(0u64)
}

#[inline]
pub(crate) fn finalize(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

/// The inverse of [`finalize`]: its steps in reverse order, each multiplier replaced by its
/// inverse modulo 2^64. The step `x ^= x >> 33` undoes itself, as 33 is over half the word.
#[inline]
pub(crate) fn unfinalize(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0x9CB4_B2F8_1293_37DB);
    x ^= x >> 33;
    x = x.wrapping_mul(0x4F74_430C_22A5_4005);
    x ^ (x >> 33)
}

/// The hash of the group view's maps: one word drawn for each map, and each word of a key mixed
/// in by [`finalize`].
#[derive(Clone, Copy)]
pub(crate) struct KeyedHash(pub(crate) u64);

impl Default for KeyedHash {
    fn default() -> Self {
        Self(drawn_word())
    }
}

impl BuildHasher for KeyedHash {
    type Hasher = KeyedHasher;

    #[inline]
    fn build_hasher(&self) -> KeyedHasher {
        KeyedHasher(self.0)
    }
}

/// Pack a 1..=7-byte tail into one little-endian word with its length in byte 7,
/// avoiding stack-buffer store-forwarding stalls on short slices.
#[inline]
fn pack_tail(tail: &[u8]) -> u64 {
    let mut word = (tail.len() as u64) << 56;
    let mut rest = tail;
    let mut shift = 0u32;
    if let Some((first, tail)) = rest.split_first_chunk::<4>() {
        word += u64::from(u32::from_le_bytes(*first));
        rest = tail;
        shift = 32;
    }
    if let Some((first, tail)) = rest.split_first_chunk::<2>() {
        word += u64::from(u16::from_le_bytes(*first)) << shift;
        rest = tail;
        shift += 16;
    }
    if let Some(&last) = rest.first() {
        word += u64::from(last) << shift;
    }
    word
}

pub(crate) struct KeyedHasher(u64);

impl Hasher for KeyedHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, tail) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.write_u64(u64::from_le_bytes(chunk));
        }
        if tail.is_empty() {
            self.write_u64(bytes.len() as u64);
        } else {
            self.write_u64(pack_tail(tail));
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }

    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.write_u64(u64::from(n));
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = finalize(self.0 ^ n);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

#[cfg(test)]
#[path = "../tests/unit/keyed/cases.rs"]
pub(crate) mod cases;
