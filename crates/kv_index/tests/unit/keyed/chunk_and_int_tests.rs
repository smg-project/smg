use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasher, Hasher},
};

use super::{super::pack_tail, words, KeyedHash};

const EXTRA_SEEDS: usize = if cfg!(miri) { 1 } else { 16 };
const FLIP_EXTRA_SEEDS: usize = if cfg!(miri) { 0 } else { 4 };
const FLIP_BITS: &[u32] = if cfg!(miri) {
    &[0, 7]
} else {
    &[0, 1, 2, 3, 4, 5, 6, 7]
};

fn write_only(seed: u64, parts: &[&[u8]]) -> u64 {
    let mut h = KeyedHash(seed).build_hasher();
    for part in parts {
        h.write(part);
    }
    h.finish()
}

#[test]
fn write_distinguishes_zero_slices_across_all_lengths_and_split_boundaries() {
    let zeros = [0u8; 32];
    for seed in [0x5EED_u64].into_iter().chain(words(EXTRA_SEEDS)) {
        let mut seen = HashSet::with_capacity(33);
        for len in 0..=32 {
            let slice = &zeros[..len];
            let hash = write_only(seed, &[slice]);
            assert_eq!(hash, write_only(seed, &[slice]));
            assert!(
                seen.insert(hash),
                "seed {seed:#x} collided zero slice of len {len}"
            );
        }

        let boundary_inputs: [&[&[u8]]; 7] = [
            &[b""],
            &[b"a"],
            &[b"", b"a"],
            &[b"a", b""],
            &[b"abc"],
            &[b"ab", b"c"],
            &[b"a", b"bc"],
        ];
        let boundary_hashes: HashSet<u64> = boundary_inputs
            .iter()
            .map(|parts| write_only(seed, parts))
            .collect();
        assert_eq!(boundary_hashes.len(), boundary_inputs.len());

        let eight_zeros = [0u8; 8];
        let nine_zeros = [0u8; 9];
        assert_ne!(
            write_only(seed, &[&eight_zeros]),
            write_only(seed, &[&nine_zeros])
        );
        assert_ne!(
            write_only(seed, &[&eight_zeros]),
            write_only(seed, &[&[0u8; 7], &[0u8]])
        );
    }
}

#[test]
fn write_single_bit_flips_across_lengths_zero_to_thirty_two_hash_apart() {
    for seed in [0x5EED_u64].into_iter().chain(words(FLIP_EXTRA_SEEDS)) {
        let bh = KeyedHash(seed);
        let mut buf = [0u8; 32];
        for (i, byte) in buf.iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(37).wrapping_add(5);
        }
        for len in 1..=32 {
            let base_raw = write_only(seed, &[&buf[..len]]);
            let base_one = bh.hash_one(&buf[..len]);
            assert_eq!(base_raw, write_only(seed, &[&buf[..len]]));
            assert_eq!(base_one, bh.hash_one(&buf[..len]));
            for pos in 0..len {
                for &bit in FLIP_BITS {
                    let mask = 1u8 << bit;
                    buf[pos] ^= mask;
                    let flipped_raw = write_only(seed, &[&buf[..len]]);
                    let flipped_one = bh.hash_one(&buf[..len]);
                    buf[pos] ^= mask;
                    assert_ne!(
                        base_raw, flipped_raw,
                        "seed {seed:#x} len {len} pos {pos} bit {bit} collided raw write"
                    );
                    assert_ne!(
                        base_one, flipped_one,
                        "seed {seed:#x} len {len} pos {pos} bit {bit} collided hash_one"
                    );
                }
            }
        }
    }
}

#[test]
fn integer_overrides_avalanche_and_spread_for_u16_u32_and_usize() {
    for seed in [0x5EED_u64].into_iter().chain(words(EXTRA_SEEDS)) {
        let bh = KeyedHash(seed);

        let z16 = bh.hash_one(0u16);
        let s16 = seed as u16;
        let hs16 = bh.hash_one(s16);
        assert_eq!(z16, bh.hash_one(0u16));
        for bit in 0..u16::BITS {
            let delta = 1u16 << bit;
            assert_ne!(z16, bh.hash_one(delta));
            assert_ne!(hs16, bh.hash_one(s16 ^ delta));
            assert_ne!(bh.hash_one(0i16), bh.hash_one((delta) as i16));
        }

        let z32 = bh.hash_one(0u32);
        let s32 = seed as u32;
        let hs32 = bh.hash_one(s32);
        assert_eq!(z32, bh.hash_one(0u32));
        for bit in 0..u32::BITS {
            let delta = 1u32 << bit;
            assert_ne!(z32, bh.hash_one(delta));
            assert_ne!(hs32, bh.hash_one(s32 ^ delta));
            assert_ne!(bh.hash_one(0i32), bh.hash_one((delta) as i32));
        }

        let zsize = bh.hash_one(0usize);
        let ssize = seed as usize;
        let hssize = bh.hash_one(ssize);
        assert_eq!(zsize, bh.hash_one(0usize));
        for bit in 0..usize::BITS {
            let delta = 1usize << bit;
            assert_ne!(zsize, bh.hash_one(delta));
            assert_ne!(hssize, bh.hash_one(ssize ^ delta));
            assert_ne!(bh.hash_one(0isize), bh.hash_one((delta) as isize));
        }

        let buckets_u16: HashSet<u64> = (0u16..512).map(|k| bh.hash_one(k) & 1023).collect();
        let buckets_u32: HashSet<u64> = (0u32..512).map(|k| bh.hash_one(k) & 1023).collect();
        let buckets_usize: HashSet<u64> = (0usize..512).map(|k| bh.hash_one(k) & 1023).collect();
        assert!(buckets_u16.len() > 256);
        assert!(buckets_u32.len() > 256);
        assert!(buckets_usize.len() > 256);
    }
}

#[test]
fn keyed_hashmaps_round_trip_byte_slices_and_integers() {
    let mut bytes_map: HashMap<Vec<u8>, usize, KeyedHash> =
        HashMap::with_hasher(KeyedHash(0xA11CE));
    for len in 0..=32 {
        let key: Vec<u8> = (0..len).map(|i| i as u8).collect();
        assert_eq!(bytes_map.insert(key, len), None);
    }
    assert_eq!(bytes_map.len(), 33);
    for len in 0..=32 {
        let key: Vec<u8> = (0..len).map(|i| i as u8).collect();
        assert_eq!(bytes_map.get(&key), Some(&len));
    }
    assert_eq!(bytes_map.get(&vec![0xFFu8; 9]), None);

    let mut u32_map: HashMap<u32, u16, KeyedHash> = HashMap::with_hasher(KeyedHash(0xBEEF));
    let mut usize_map: HashMap<usize, u16, KeyedHash> = HashMap::with_hasher(KeyedHash(0xCAFE));
    for k in 0..256u32 {
        assert_eq!(u32_map.insert(k, k as u16), None);
        assert_eq!(usize_map.insert(k as usize, k as u16), None);
    }
    for k in 0..256u32 {
        assert_eq!(u32_map.get(&k), Some(&(k as u16)));
        assert_eq!(usize_map.get(&(k as usize)), Some(&(k as u16)));
    }
    assert_eq!(u32_map.get(&999), None);
    assert_eq!(usize_map.get(&999), None);
}

#[test]
fn pack_tail_matches_little_endian_word_with_length_byte() {
    let sample = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77];
    for len in 1..=7 {
        let mut expected = [0u8; 8];
        expected[..len].copy_from_slice(&sample[..len]);
        expected[7] = len as u8;
        assert_eq!(pack_tail(&sample[..len]), u64::from_le_bytes(expected));
    }
}
