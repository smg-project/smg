//! The namespace is folded into the XXH3 seed as 1337 + xxh3(lora_name, 0) + xxh3(cache_salt, 1),
//! wrapping; empty strings count as absent.

use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::{block::hash_token_ids, ContentHash, XXH3_SEED};

/// The XXH3 seed for a cache namespace; [`XXH3_SEED`] when there is none.
pub fn namespace_seed(lora_name: Option<&str>, cache_salt: Option<&str>) -> u64 {
    let mut seed = XXH3_SEED;
    if let Some(name) = lora_name.filter(|name| !name.is_empty()) {
        seed = seed.wrapping_add(xxh3_64_with_seed(name.as_bytes(), 0));
    }
    if let Some(salt) = cache_salt.filter(|salt| !salt.is_empty()) {
        seed = seed.wrapping_add(xxh3_64_with_seed(salt.as_bytes(), 1));
    }
    seed
}

/// [`crate::compute_content_hash`] under an explicit seed, in the same form: one shot over the
/// block's bytes.
pub fn content_hash_with_seed(token_ids: &[u32], seed: u64) -> ContentHash {
    ContentHash(hash_token_ids(token_ids, seed))
}

/// [`crate::compute_request_content_hashes`] under an explicit seed (see [`namespace_seed`]): one
/// hash per full block of `block_size` tokens, the partial tail ignored.
pub fn request_content_hashes_with_seed(
    token_ids: &[u32],
    block_size: usize,
    seed: u64,
) -> Vec<ContentHash> {
    if block_size == 0 {
        return Vec::new();
    }
    token_ids
        .chunks_exact(block_size)
        .map(|block| content_hash_with_seed(block, seed))
        .collect()
}

fn text_seed(seed: u64) -> u64 {
    seed.wrapping_add(xxh3_64_with_seed(b"text", 2))
}

/// A window is of the text's bytes as the request carries them, so it may end inside a character.
pub fn request_text_hashes_with_seed(text: &[u8], window: usize, seed: u64) -> Vec<ContentHash> {
    if window == 0 {
        return Vec::new();
    }
    let seed = text_seed(seed);
    text.chunks_exact(window)
        .map(|bytes| ContentHash(xxh3_64_with_seed(bytes, seed)))
        .collect()
}

/// [`crate::compute_request_content_hashes`] under a cache namespace.
pub fn namespaced_request_content_hashes(
    token_ids: &[u32],
    block_size: usize,
    lora_name: Option<&str>,
    cache_salt: Option<&str>,
) -> Vec<ContentHash> {
    request_content_hashes_with_seed(token_ids, block_size, namespace_seed(lora_name, cache_salt))
}

#[cfg(test)]
#[path = "../tests/unit/salt/tests.rs"]
mod tests;
