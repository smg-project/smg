use xxhash_rust::xxh3::Xxh3;

use super::*;

fn streaming_fold_reference(block_seed: u64, identifier: &str, relative_offset: i64) -> u64 {
    let mut hasher = Xxh3::with_seed(block_seed ^ MULTIMODAL_SEED_MIX);
    hasher.update(&[MULTIMODAL_KEY_DOMAIN_TAG]);
    hasher.update(&(identifier.len() as u64).to_le_bytes());
    hasher.update(identifier.as_bytes());
    hasher.update(&relative_offset.to_le_bytes());
    hasher.digest()
}

fn vec_sort_reference(
    token_ids: &[u32],
    block_size: usize,
    seed: u64,
    media: &[MediaSpan<'_>],
) -> Vec<ContentHash> {
    if block_size == 0 {
        return Vec::new();
    }
    let mut sorted = media.to_vec();
    sorted.sort_by_key(|span| span.offset);
    token_ids
        .chunks_exact(block_size)
        .enumerate()
        .map(|(block_idx, block)| {
            let block_start = block_idx * block_size;
            let block_end = block_start + block_size;
            let mut block_seed = seed;
            for span in &sorted {
                if span.length > 0
                    && span.offset < block_end
                    && span.offset.saturating_add(span.length) > block_start
                {
                    let rel = (span.offset as i128 - block_start as i128) as i64;
                    block_seed = streaming_fold_reference(block_seed, span.identifier, rel);
                }
            }
            content_hash_with_seed(block, block_seed)
        })
        .collect()
}

#[test]
fn fold_multimodal_key_matches_streaming_xxh3_across_oneshot_boundary() {
    assert_eq!(MULTIMODAL_ONESHOT_MAX_ID + 17, MULTIMODAL_ONESHOT_CAP);
    let lengths = [0, 1, 7, 16, 64, 128, 222, 223, 224, 225, 256, 512];
    let offsets = [i64::MIN, -100, -1, 0, 1, 42, i64::MAX];
    let seeds = [0, XXH3_SEED, u64::MAX];

    for len in lengths {
        let id: String = (0..len).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        for &offset in &offsets {
            for &seed in &seeds {
                assert_eq!(
                    fold_multimodal_key(seed, &id, offset),
                    streaming_fold_reference(seed, &id, offset),
                    "mismatch for len={len} offset={offset} seed={seed}"
                );
            }
        }
    }
}

#[test]
fn request_content_hashes_with_media_matches_vec_sort_across_counts_orders_and_ties() {
    let tokens: Vec<u32> = (0..128).collect();
    let ids: Vec<String> = (0..32)
        .map(|i| format!("img-{i:02}-sha256-payload"))
        .collect();

    for count in [0, 1, 2, 8, 15, 16, 17, 32] {
        let sorted: Vec<MediaSpan<'_>> = (0..count)
            .map(|i| MediaSpan {
                identifier: &ids[i],
                offset: (i * 3) % 120,
                length: if i % 7 == 0 { 0 } else { 5 },
            })
            .collect();
        let reversed: Vec<MediaSpan<'_>> = sorted.iter().copied().rev().collect();
        let shuffled: Vec<MediaSpan<'_>> =
            (0..count).map(|i| sorted[(i * 7 + 3) % count]).collect();
        let tied: Vec<MediaSpan<'_>> = (0..count)
            .map(|i| MediaSpan {
                identifier: &ids[i],
                offset: ((count - 1 - i) / 3) * 8,
                length: 6,
            })
            .collect();

        for (label, spans) in [
            ("sorted", sorted),
            ("reversed", reversed),
            ("shuffled", shuffled),
            ("tied", tied),
        ] {
            let actual = request_content_hashes_with_media(&tokens, 8, XXH3_SEED, &spans);
            let expected = vec_sort_reference(&tokens, 8, XXH3_SEED, &spans);
            assert_eq!(actual, expected, "mismatch for count={count} order={label}");
        }
    }

    let boundary = [
        MediaSpan {
            identifier: "tail",
            offset: usize::MAX - 2,
            length: 10,
        },
        MediaSpan {
            identifier: "head",
            offset: 0,
            length: 4,
        },
    ];
    assert_eq!(
        request_content_hashes_with_media(&tokens, 8, XXH3_SEED, &boundary),
        vec_sort_reference(&tokens, 8, XXH3_SEED, &boundary)
    );
    assert!(request_content_hashes_with_media(&tokens, 0, XXH3_SEED, &boundary).is_empty());
}
