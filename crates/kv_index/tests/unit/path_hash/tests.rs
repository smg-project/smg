use super::*;

#[test]
fn hash_node_path_never_returns_sentinel() {
    // A real prefix that would otherwise land on 0 must remap
    // to 1. We can't construct that input without grinding,
    // so we just assert the function never produces the
    // sentinel for representative inputs.
    for s in ["", "a", "hello world", "/api/v1/chat/completions"] {
        assert_ne!(hash_node_path(s), GLOBAL_EVICTION_HASH);
    }
}

#[test]
fn hash_token_path_never_returns_sentinel() {
    for tokens in [&[][..], &[1][..], &[1, 2, 3][..], &[0; 32][..]] {
        assert_ne!(hash_token_path(tokens), GLOBAL_EVICTION_HASH);
    }
}

#[test]
fn hash_is_deterministic() {
    assert_eq!(hash_node_path("a"), hash_node_path("a"));
    assert_eq!(hash_token_path(&[1, 2, 3]), hash_token_path(&[1, 2, 3]));
}

#[test]
fn hash_token_path_matches_concat_then_hash() {
    // Lock in wire-compatibility with the prior allocating version.
    for tokens in [&[][..], &[42][..], &[1, 2, 3, 4][..], &[0u32; 64][..]] {
        let concat: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let expected_full = blake3::hash(&concat);
        let expected = u64::from_le_bytes(expected_full.as_bytes()[..8].try_into().unwrap());
        let expected = if expected == GLOBAL_EVICTION_HASH {
            1
        } else {
            expected
        };
        assert_eq!(hash_token_path(tokens), expected);
    }
}

/// Three node paths' hashes as values. A mesh delta names a string
/// tree's node by this hash, and the peer that takes the delta has
/// hashed the path itself, so a change in how a path is hashed may not
/// move one. The first is the first eight bytes of BLAKE3's published
/// digest of no input; the last path runs past one 1,024-byte chunk of
/// the hash.
#[test]
fn node_path_hashes_are_the_recorded_values() {
    let long = "hello world ".repeat(100);
    let recorded: [(&str, u64); 3] = [
        ("", 0xa6a1_f9f5_b949_13af),
        ("hello world", 0x880c_0aa7_ef81_49d7),
        (long.as_str(), 0x63fe_c1c7_cf52_c3fc),
    ];
    for (path, hash) in recorded {
        assert_eq!(hash_node_path(path), hash, "{} bytes", path.len());
    }
}
