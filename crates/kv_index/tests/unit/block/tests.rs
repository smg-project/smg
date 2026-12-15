use super::*;

/// The streaming hasher this function used before; the one-shot path must
/// stay bit-identical because workers report hashes computed the old way.
fn streaming_content_hash(token_ids: &[u32]) -> ContentHash {
    ContentHash(streaming_hash(token_ids, XXH3_SEED))
}

/// The streaming hasher under `seed`, fed each id's little-endian bytes.
fn streaming_hash(token_ids: &[u32], seed: u64) -> u64 {
    use std::hash::Hasher;
    let mut hasher = xxhash_rust::xxh3::Xxh3::with_seed(seed);
    for &t in token_ids {
        hasher.write(&t.to_le_bytes());
    }
    hasher.finish()
}

/// A target of another byte order hashes a copy of the block. That copy
/// gives the streaming hasher's digest, and so the digest of the block
/// hashed in place, at every length across its three stack buffers and
/// its heap copy.
#[test]
fn a_copied_blocks_hash_is_the_hash_of_the_block_in_place() {
    let tokens: Vec<u32> = (0..300).map(|i| i * 7919 + 3).collect();
    for seed in [0, XXH3_SEED, u64::MAX] {
        for len in 0..=tokens.len() {
            let block = &tokens[..len];
            let copied = hash_copied_token_ids(block, seed);
            assert_eq!(
                copied,
                streaming_hash(block, seed),
                "seed {seed}, {len} tokens"
            );
            assert_eq!(
                copied,
                hash_token_ids(block, seed),
                "seed {seed}, {len} tokens"
            );
        }
    }
}

#[test]
fn content_hash_matches_streaming_hasher() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Every length through each regime of the hash: up to 16 bytes, up
    // to 128, up to 240 and beyond. On a target of another byte order
    // they also cross every bound of its copy (32, 64 and 256 tokens).
    for len in 0..=300usize {
        let tokens: Vec<u32> = (0..len).map(|_| (next() % 160_000) as u32).collect();
        assert_eq!(
            compute_content_hash(&tokens),
            streaming_content_hash(&tokens),
            "len={len}"
        );
    }
    assert_eq!(
        compute_content_hash(&[]),
        streaming_content_hash(&[]),
        "empty block"
    );
}

#[test]
fn content_hash_of_no_tokens_is_stable() {
    assert_eq!(compute_content_hash(&[]), compute_content_hash(&[]));
}

#[test]
fn content_hash_tells_single_tokens_apart() {
    assert_ne!(compute_content_hash(&[42]), compute_content_hash(&[43]));
}

#[test]
fn request_content_hashes_chunk_full_blocks() {
    let hashes = compute_request_content_hashes(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 4);
    assert_eq!(hashes.len(), 2, "a partial last block is not a block");
    assert_eq!(hashes[0], compute_content_hash(&[1, 2, 3, 4]));
    assert_eq!(hashes[1], compute_content_hash(&[5, 6, 7, 8]));
}

#[test]
fn request_content_hashes_with_zero_block_size_are_empty() {
    assert!(compute_request_content_hashes(&[1, 2, 3], 0).is_empty());
}

#[test]
fn a_prefix_hash_depends_on_both_its_inputs() {
    let a = chain_prefix_hash(SequenceHash(1), ContentHash(2));
    assert_ne!(a, chain_prefix_hash(SequenceHash(1), ContentHash(3)));
    assert_ne!(a, chain_prefix_hash(SequenceHash(2), ContentHash(2)));
    assert_eq!(a, chain_prefix_hash(SequenceHash(1), ContentHash(2)));
}
