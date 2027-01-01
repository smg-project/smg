//! The namespace is folded into the XXH3 seed as 1337 + xxh3(lora_name, 0) + xxh3(cache_salt, 1),
//! wrapping; empty strings count as absent.

use xxhash_rust::xxh3::{xxh3_64_with_seed, Xxh3};

use crate::{block::hash_token_ids, ContentHash, XXH3_SEED};

const MULTIMODAL_KEY_DOMAIN_TAG: u8 = 3;
const MULTIMODAL_SEED_MIX: u64 = 0x9e37_79b9_7f4a_7c15;
const MULTIMODAL_ONESHOT_CAP: usize = 240;
const MULTIMODAL_ONESHOT_MAX_ID: usize = 223;
const INLINE_MEDIA_SPANS: usize = 16;

/// One multimodal item's identifier and placeholder token span `[offset, offset + length)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSpan<'a> {
    pub identifier: &'a str,
    pub offset: usize,
    pub length: usize,
}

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

/// Mixes one `(identifier, relative_offset)` multimodal extra key into `block_seed` under domain
/// tag `3`, order-sensitively.
pub fn fold_multimodal_key(block_seed: u64, identifier: &str, relative_offset: i64) -> u64 {
    let seed = block_seed ^ MULTIMODAL_SEED_MIX;
    let id = identifier.as_bytes();
    if id.len() <= MULTIMODAL_ONESHOT_MAX_ID {
        let mut buf = [0u8; MULTIMODAL_ONESHOT_CAP];
        buf[0] = MULTIMODAL_KEY_DOMAIN_TAG;
        buf[1..9].copy_from_slice(&(id.len() as u64).to_le_bytes());
        let offset_at = 9 + id.len();
        buf[9..offset_at].copy_from_slice(id);
        buf[offset_at..offset_at + 8].copy_from_slice(&relative_offset.to_le_bytes());
        return xxh3_64_with_seed(&buf[..offset_at + 8], seed);
    }
    let mut hasher = Xxh3::with_seed(seed);
    hasher.update(&[MULTIMODAL_KEY_DOMAIN_TAG]);
    hasher.update(&(id.len() as u64).to_le_bytes());
    hasher.update(id);
    hasher.update(&relative_offset.to_le_bytes());
    hasher.digest()
}

/// [`request_content_hashes_with_seed`] with overlapping [`MediaSpan`]s folded into each block's
/// seed in prompt-offset order; empty `media` delegates directly to the plain path.
pub fn request_content_hashes_with_media(
    token_ids: &[u32],
    block_size: usize,
    seed: u64,
    media: &[MediaSpan<'_>],
) -> Vec<ContentHash> {
    if media.is_empty() {
        return request_content_hashes_with_seed(token_ids, block_size, seed);
    }
    if block_size == 0 {
        return Vec::new();
    }
    if media.is_sorted_by_key(|span| span.offset) {
        hash_sorted_media(token_ids, block_size, seed, media)
    } else if media.len() <= INLINE_MEDIA_SPANS {
        let mut sorted = [MediaSpan {
            identifier: "",
            offset: 0,
            length: 0,
        }; INLINE_MEDIA_SPANS];
        let slice = &mut sorted[..media.len()];
        slice.copy_from_slice(media);
        slice.sort_by_key(|span| span.offset);
        hash_sorted_media(token_ids, block_size, seed, slice)
    } else {
        let mut sorted = media.to_vec();
        sorted.sort_by_key(|span| span.offset);
        hash_sorted_media(token_ids, block_size, seed, &sorted)
    }
}

fn hash_sorted_media(
    token_ids: &[u32],
    block_size: usize,
    seed: u64,
    media: &[MediaSpan<'_>],
) -> Vec<ContentHash> {
    let mut rest = media;
    token_ids
        .chunks_exact(block_size)
        .enumerate()
        .map(|(block_idx, block)| {
            let block_start = block_idx * block_size;
            let block_end = block_start + block_size;
            while let Some((first, tail)) = rest.split_first() {
                if first.offset.saturating_add(first.length) > block_start {
                    break;
                }
                rest = tail;
            }
            let mut block_seed = seed;
            let mut fold_span = |span: &MediaSpan<'_>| {
                if span.length > 0 {
                    let relative_offset = (span.offset as i128 - block_start as i128) as i64;
                    block_seed = fold_multimodal_key(block_seed, span.identifier, relative_offset);
                }
            };
            if let Some((first, tail)) = rest.split_first() {
                if first.offset < block_end {
                    fold_span(first);
                    for span in tail {
                        if span.offset >= block_end {
                            break;
                        }
                        if span.offset.saturating_add(span.length) > block_start {
                            fold_span(span);
                        }
                    }
                }
            }
            content_hash_with_seed(block, block_seed)
        })
        .collect()
}

#[cfg(test)]
#[path = "../tests/unit/salt/tests.rs"]
mod tests;
