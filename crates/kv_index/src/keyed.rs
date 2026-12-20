//! The word a map draws where it is built, and the keyed mix the lane map and the group view
//! hash their keys with, so where a key lands does not follow from the key alone.

use std::hash::{BuildHasher, Hasher, RandomState};

/// One word from the standard library's `RandomState`, drawn anew for each call.
pub(crate) fn drawn_word() -> u64 {
    RandomState::new().hash_one(0u64)
}

/// The 64-bit finalizer of MurmurHash3: a bijection that spreads every bit of `x` over every
/// bit of the result.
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

pub(crate) struct KeyedHasher(u64);

impl Hasher for KeyedHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = finalize(self.0 ^ n);
    }
}

/// What the cases of the keyed maps share: words drawn from a fixed seed, and the inverse that
/// builds keys of one home under an unkeyed multiplier.
#[cfg(test)]
#[path = "../tests/unit/keyed/cases.rs"]
pub(crate) mod cases;
