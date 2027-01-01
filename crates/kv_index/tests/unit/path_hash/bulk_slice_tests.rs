use super::*;

fn sample_tokens(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| {
            (i as u32)
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add(0x0102_0304)
        })
        .collect()
}

fn scalar_le_hash(tokens: &[u32]) -> u64 {
    let mut hasher = blake3::Hasher::new();
    for t in tokens {
        hasher.update(&t.to_le_bytes());
    }
    let hash = hasher.finalize();
    let h = u64::from_le_bytes(hash.as_bytes()[..8].try_into().expect("8-byte prefix"));
    if h == GLOBAL_EVICTION_HASH {
        1
    } else {
        h
    }
}

#[test]
fn hash_token_path_matches_scalar_le_bytes_across_chunk_boundaries() {
    let lengths: &[usize] = if cfg!(miri) {
        &[0, 1, 7, 17]
    } else {
        &[0, 1, 7, 255, 256, 257, 1024, 5000]
    };
    for &len in lengths {
        let tokens = sample_tokens(len);
        let got = hash_token_path(&tokens);
        assert_eq!(got, scalar_le_hash(&tokens), "len={len}");
        assert_ne!(got, GLOBAL_EVICTION_HASH, "len={len}");
    }

    let wide = sample_tokens(if cfg!(miri) { 12 } else { 1031 });
    let ranges: &[(usize, usize)] = if cfg!(miri) {
        &[(1, 10), (3, 12)]
    } else {
        &[(1, 258), (3, 1027)]
    };
    for &(start, end) in ranges {
        let sub = &wide[start..end];
        assert_eq!(hash_token_path(sub), scalar_le_hash(sub), "{start}..{end}");
    }
}

/// Wire hashes are shared across peers, so bulk-hashing must produce the exact recorded digests.
#[test]
fn token_path_hashes_are_the_recorded_values() {
    let recorded: &[(usize, u64)] = if cfg!(miri) {
        &[
            (0, 0xa6a1_f9f5_b949_13af),
            (1, 0x4cf4_22ce_ec45_952d),
            (7, 0x000f_7bca_40b6_1467),
            (257, 0x4c5d_b94e_5e7f_593d),
        ]
    } else {
        &[
            (0, 0xa6a1_f9f5_b949_13af),
            (1, 0x4cf4_22ce_ec45_952d),
            (7, 0x000f_7bca_40b6_1467),
            (255, 0x7751_d517_f8d4_2549),
            (256, 0xfe0a_538c_e26b_27f7),
            (257, 0x4c5d_b94e_5e7f_593d),
            (1024, 0xe420_0db6_2ec9_b5b1),
            (5000, 0xb15d_12e3_fcdf_cbb8),
        ]
    };
    for &(len, expected) in recorded {
        let tokens = sample_tokens(len);
        assert_eq!(hash_token_path(&tokens), expected, "len={len}");
    }
}
