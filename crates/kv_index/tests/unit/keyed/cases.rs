use std::{collections::HashSet, hash::BuildHasher};

use super::{finalize, unfinalize, KeyedHash};

#[path = "chunk_and_int_tests.rs"]
mod chunk_and_int_tests;

/// The inverse of an odd word modulo 2^64, by Newton's iteration.
pub(crate) fn inverse(odd: u64) -> u64 {
    let mut inv = odd;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inv)));
    }
    inv
}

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

#[test]
fn two_maps_built_by_default_draw_two_words() {
    assert_ne!(KeyedHash::default().0, KeyedHash::default().0);
}

#[test]
fn the_mix_is_the_murmur3_finalizer() {
    // The values the reference fmix64 of MurmurHash3 gives for 1 and for the word of all ones.
    assert_eq!(finalize(1), 0xB456_BCFC_34C2_CB2C);
    assert_eq!(finalize(u64::MAX), 0x64B5_720B_4B82_5F21);
}

#[test]
fn the_inverse_undoes_the_mix_and_the_mix_the_inverse() {
    for word in [0, 1, u64::MAX].into_iter().chain(words(1024)) {
        assert_eq!(unfinalize(finalize(word)), word);
        assert_eq!(finalize(unfinalize(word)), word);
    }
}

#[test]
fn two_keys_that_differ_in_their_first_byte_hash_apart() {
    let hash = |key: &[u8]| KeyedHash(0x5EED).hash_one(key);
    assert_ne!(hash(b"ab"), hash(b"bb"));
}

#[test]
fn u64_keys_differing_by_one_bit_hash_apart() {
    for word in [0x5EED_u64].into_iter().chain(words(16)) {
        let hasher = KeyedHash(word);
        let zero_hash = hasher.hash_one(0u64);
        let word_hash = hasher.hash_one(word);
        for bit in 0..64 {
            let delta = 1u64 << bit;
            assert_ne!(
                zero_hash,
                hasher.hash_one(delta),
                "word {word:#x} collided 0 and 1<<{bit}"
            );
            assert_ne!(
                word_hash,
                hasher.hash_one(word ^ delta),
                "word {word:#x} collided word and word^(1<<{bit})"
            );
        }
    }
}

#[test]
fn sequential_u64_keys_spread_across_buckets() {
    for word in words(16) {
        let hasher = KeyedHash(word);
        let buckets: HashSet<u64> = (0u64..512).map(|key| hasher.hash_one(key) & 1023).collect();
        assert!(
            buckets.len() > 256,
            "word {word:#x} mapped 512 sequential keys into {} of 1024 buckets",
            buckets.len()
        );
    }
}
