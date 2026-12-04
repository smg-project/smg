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
pub(crate) mod cases {
    /// The inverse of an odd word modulo 2^64, by Newton's iteration.
    pub(crate) fn inverse(odd: u64) -> u64 {
        let mut inv = odd;
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inv)));
        }
        inv
    }

    /// `count` words drawn by splitmix64 from a fixed seed, so every run reads the same.
    pub(crate) fn words(count: usize) -> Vec<u64> {
        let mut state = 0x5EED_u64;
        (0..count)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut word = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                word ^ (word >> 31)
            })
            .collect()
    }
}
