use std::hash::Hasher;

use xxhash_rust::xxh3::Xxh3;

use super::*;

mod oneshot_and_stack_sort;
mod recorded_hashes;

fn namespaced_content_hash(
    token_ids: &[u32],
    lora_name: Option<&str>,
    cache_salt: Option<&str>,
) -> ContentHash {
    content_hash_with_seed(token_ids, namespace_seed(lora_name, cache_salt))
}

use crate::{compute_content_hash, compute_request_content_hashes};

const TOKENS: [u32; 6] = [11, 22, 33, 44, 55, 66];

#[test]
fn no_namespace_is_the_plain_content_hash() {
    assert_eq!(namespace_seed(None, None), XXH3_SEED);
    assert_eq!(namespace_seed(Some(""), Some("")), XXH3_SEED);
    assert_eq!(
        namespaced_content_hash(&TOKENS, None, None),
        compute_content_hash(&TOKENS)
    );
    assert_eq!(
        namespaced_request_content_hashes(&TOKENS, 4, Some(""), None),
        compute_request_content_hashes(&TOKENS, 4)
    );
}

#[test]
fn lora_and_salt_each_change_the_hash_and_do_not_collide() {
    let plain = namespaced_content_hash(&TOKENS, None, None);
    let lora = namespaced_content_hash(&TOKENS, Some("adapter"), None);
    let salt = namespaced_content_hash(&TOKENS, None, Some("adapter"));
    let both = namespaced_content_hash(&TOKENS, Some("adapter"), Some("adapter"));
    let other_salt = namespaced_content_hash(&TOKENS, None, Some("other"));
    let distinct = [plain, lora, salt, both, other_salt];
    for (i, a) in distinct.iter().enumerate() {
        for b in &distinct[i + 1..] {
            assert_ne!(a, b);
        }
    }
}

#[test]
fn seed_mixing_matches_the_documented_formula() {
    let expected = XXH3_SEED
        .wrapping_add(xxh3_64_with_seed(b"adapter", 0))
        .wrapping_add(xxh3_64_with_seed(b"salty", 1));
    assert_eq!(namespace_seed(Some("adapter"), Some("salty")), expected);
}

#[test]
fn request_hashes_follow_the_block_grid() {
    let hashes = namespaced_request_content_hashes(&TOKENS, 4, Some("adapter"), None);
    assert_eq!(hashes.len(), 1);
    assert_eq!(
        hashes[0],
        namespaced_content_hash(&TOKENS[..4], Some("adapter"), None)
    );
    assert!(namespaced_request_content_hashes(&TOKENS, 0, None, None).is_empty());
}

#[test]
fn text_windows_follow_the_byte_grid_under_the_documented_seed() {
    let seed = namespace_seed(Some("adapter"), None);
    let window = |bytes: &[u8]| {
        ContentHash(xxh3_64_with_seed(
            bytes,
            seed.wrapping_add(xxh3_64_with_seed(b"text", 2)),
        ))
    };
    assert_eq!(
        request_text_hashes_with_seed(b"abcdefghij", 4, seed),
        [window(b"abcd"), window(b"efgh")]
    );
    let text = "abc\u{e9}";
    assert_eq!(text.len(), 5);
    assert_eq!(
        request_text_hashes_with_seed(text.as_bytes(), 4, seed),
        [window(&text.as_bytes()[..4])]
    );
    assert!(request_text_hashes_with_seed(b"abc", 4, seed).is_empty());
    assert!(request_text_hashes_with_seed(b"abcd", 0, seed).is_empty());
}

#[test]
fn a_text_window_keeps_to_its_kind_and_its_namespace() {
    let id = u32::from_le_bytes(*b"abcd");
    let text = |seed| request_text_hashes_with_seed(b"abcd", 4, seed);
    assert_ne!(
        text(XXH3_SEED),
        [content_hash_with_seed(&[id], XXH3_SEED)],
        "a token block over the same bytes"
    );
    assert_ne!(
        text(XXH3_SEED),
        text(namespace_seed(None, Some("tenant"))),
        "another namespace"
    );
}

/// The streaming hasher's digest is the rule a corpus hashed elsewhere follows, so the one-shot
/// form must equal it under every seed.
fn streaming_hash(token_ids: &[u32], seed: u64) -> ContentHash {
    let mut hasher = Xxh3::with_seed(seed);
    for &token in token_ids {
        hasher.write(&token.to_le_bytes());
    }
    ContentHash(hasher.finish())
}

#[test]
fn a_seeded_hash_is_the_streaming_hashers_digest() {
    let tokens: Vec<u32> = (0..300).map(|i| i * 7919 + 3).collect();
    let namespace = namespace_seed(Some("adapter"), Some("salty"));
    for seed in [0, XXH3_SEED, namespace, u64::MAX] {
        for len in [0, 1, 16, 32, 33, 64, 65, 255, 256, 257, 300] {
            assert_eq!(
                content_hash_with_seed(&tokens[..len], seed),
                streaming_hash(&tokens[..len], seed),
                "seed {seed}, {len} tokens"
            );
        }
    }
}

/// Workers report their blocks under these hashes and stored snapshots hold them, so a change in
/// how a block is hashed may not move one.
#[test]
fn block_hashes_are_the_recorded_values() {
    let tokens: Vec<u32> = (0..300).map(|i| i * 7919 + 3).collect();
    let namespace = namespace_seed(Some("adapter"), Some("salty"));
    let recorded: [(usize, u64, u64); 6] = [
        (1, 0x8020_bf96_9d17_68ca, 0xeb4c_1e87_7ab1_a673),
        (16, 0x5232_5333_90ea_4d1e, 0x24cf_7f3e_4dd1_08b1),
        (33, 0x6822_087f_c70d_046a, 0x1b6c_1dfb_43f0_3eb1),
        (64, 0x4baf_d877_ac9f_d0a1, 0xf325_60f0_3962_ee10),
        (256, 0x1bb3_97e2_fe40_51ec, 0x2db7_b5a4_7ed0_6f9a),
        (300, 0xc837_2a8c_c85e_f860, 0xf164_947b_61d5_fd41),
    ];
    for (len, plain, namespaced) in recorded {
        let block = &tokens[..len];
        assert_eq!(compute_content_hash(block).0, plain, "{len} tokens");
        assert_eq!(
            content_hash_with_seed(block, namespace).0,
            namespaced,
            "{len} tokens under a namespace"
        );
    }
}

#[test]
fn fold_multimodal_key_matches_documented_formula_and_separates_domains() {
    let seed = namespace_seed(Some("adapter"), Some("salty"));
    let mut expected = Xxh3::with_seed(seed ^ 0x9e37_79b9_7f4a_7c15);
    expected.update(&[3u8]);
    expected.update(&(7u64).to_le_bytes());
    expected.update(b"img-abc");
    expected.update(&(-4i64).to_le_bytes());
    assert_eq!(fold_multimodal_key(seed, "img-abc", -4), expected.digest());

    let folded = fold_multimodal_key(XXH3_SEED, "adapter", 0);
    assert_ne!(folded, XXH3_SEED);
    assert_ne!(folded, namespace_seed(Some("adapter"), None));
    assert_ne!(folded, namespace_seed(None, Some("adapter")));
    assert_ne!(folded, text_seed(XXH3_SEED));
    assert_ne!(
        content_hash_with_seed(&TOKENS, folded),
        content_hash_with_seed(&TOKENS, XXH3_SEED)
    );
    assert_ne!(
        content_hash_with_seed(&TOKENS, folded),
        content_hash_with_seed(&TOKENS, namespace_seed(Some("adapter"), None))
    );

    assert_ne!(
        fold_multimodal_key(XXH3_SEED, "img-a", 0),
        fold_multimodal_key(XXH3_SEED, "img-a", 1)
    );
    assert_ne!(
        fold_multimodal_key(XXH3_SEED, "img-a", 0),
        fold_multimodal_key(XXH3_SEED, "img-a", -4)
    );
    assert_ne!(
        fold_multimodal_key(XXH3_SEED, "img-a", 0),
        fold_multimodal_key(seed, "img-a", 0)
    );
    assert_ne!(
        fold_multimodal_key(fold_multimodal_key(seed, "a", 0), "b", 2),
        fold_multimodal_key(fold_multimodal_key(seed, "b", 2), "a", 0)
    );

    let span = MediaSpan {
        identifier: "img-a",
        offset: 4,
        length: 8,
    };
    let copied = span;
    assert_eq!(span, copied);
    assert_eq!(span, span.clone());
    assert!(format!("{span:?}").contains("img-a"));
}

#[test]
fn request_hashes_with_empty_media_match_plain_request_hashes() {
    let tokens: Vec<u32> = (1..=14).collect();
    let media = [MediaSpan {
        identifier: "img-a",
        offset: 0,
        length: 4,
    }];
    for seed in [XXH3_SEED, namespace_seed(Some("adapter"), Some("salty"))] {
        for slice in [
            &tokens[..0],
            &tokens[..3],
            &tokens[..4],
            &tokens[..10],
            &tokens[..12],
        ] {
            assert_eq!(
                request_content_hashes_with_media(slice, 4, seed, &[]),
                request_content_hashes_with_seed(slice, 4, seed)
            );
        }
        assert!(request_content_hashes_with_media(&tokens, 0, seed, &[]).is_empty());
        assert!(request_content_hashes_with_media(&tokens, 0, seed, &media).is_empty());
        assert!(request_content_hashes_with_media(&tokens[..3], 4, seed, &media).is_empty());
    }
}

#[test]
fn distinct_media_identifiers_on_identical_tokens_do_not_collide() {
    let tokens = [10, 20, 30, 40, 50, 60, 70, 80];
    let seed = namespace_seed(Some("lora"), Some("tenant"));
    let plain = request_content_hashes_with_seed(&tokens, 4, seed);
    let with_a = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[MediaSpan {
            identifier: "img-a",
            offset: 0,
            length: 4,
        }],
    );
    let with_b = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[MediaSpan {
            identifier: "img-b",
            offset: 0,
            length: 4,
        }],
    );
    assert_eq!(with_a.len(), 2);
    assert_eq!(with_b.len(), 2);
    assert_ne!(with_a[0], with_b[0]);
    assert_ne!(with_a[0], plain[0]);
    assert_ne!(with_b[0], plain[0]);
    assert_eq!(with_a[1], plain[1]);
    assert_eq!(with_b[1], plain[1]);
}

#[test]
fn multi_block_media_span_matches_event_side_relative_offsets() {
    let tokens: Vec<u32> = (100..116).collect();
    let seed = namespace_seed(Some("adapter"), None);

    let aligned = request_content_hashes_with_media(
        &tokens[..12],
        4,
        seed,
        &[MediaSpan {
            identifier: "mm-abc",
            offset: 0,
            length: 8,
        }],
    );
    assert_eq!(
        aligned,
        vec![
            content_hash_with_seed(&tokens[0..4], fold_multimodal_key(seed, "mm-abc", 0)),
            content_hash_with_seed(&tokens[4..8], fold_multimodal_key(seed, "mm-abc", -4)),
            content_hash_with_seed(&tokens[8..12], seed),
        ]
    );

    let shifted = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[MediaSpan {
            identifier: "mm-shifted",
            offset: 2,
            length: 10,
        }],
    );
    assert_eq!(
        shifted,
        vec![
            content_hash_with_seed(&tokens[0..4], fold_multimodal_key(seed, "mm-shifted", 2)),
            content_hash_with_seed(&tokens[4..8], fold_multimodal_key(seed, "mm-shifted", -2)),
            content_hash_with_seed(&tokens[8..12], fold_multimodal_key(seed, "mm-shifted", -6)),
            content_hash_with_seed(&tokens[12..16], seed),
        ]
    );
}

#[test]
fn two_overlapping_media_spans_in_one_block_are_order_sensitive() {
    let tokens: Vec<u32> = (1..=12).collect();
    let seed = XXH3_SEED;

    let ab = request_content_hashes_with_media(
        &tokens[..4],
        4,
        seed,
        &[
            MediaSpan {
                identifier: "img-a",
                offset: 1,
                length: 2,
            },
            MediaSpan {
                identifier: "img-b",
                offset: 3,
                length: 2,
            },
        ],
    );
    let expected_seed = fold_multimodal_key(fold_multimodal_key(seed, "img-a", 1), "img-b", 3);
    assert_eq!(
        ab,
        vec![content_hash_with_seed(&tokens[0..4], expected_seed)]
    );

    let swapped_ids = request_content_hashes_with_media(
        &tokens[..4],
        4,
        seed,
        &[
            MediaSpan {
                identifier: "img-b",
                offset: 1,
                length: 2,
            },
            MediaSpan {
                identifier: "img-a",
                offset: 3,
                length: 2,
            },
        ],
    );
    assert_ne!(ab, swapped_ids);

    let same_offset_ab = request_content_hashes_with_media(
        &tokens[..4],
        4,
        seed,
        &[
            MediaSpan {
                identifier: "img-a",
                offset: 1,
                length: 2,
            },
            MediaSpan {
                identifier: "img-b",
                offset: 1,
                length: 3,
            },
        ],
    );
    let same_offset_ba = request_content_hashes_with_media(
        &tokens[..4],
        4,
        seed,
        &[
            MediaSpan {
                identifier: "img-b",
                offset: 1,
                length: 3,
            },
            MediaSpan {
                identifier: "img-a",
                offset: 1,
                length: 2,
            },
        ],
    );
    assert_ne!(same_offset_ab, same_offset_ba);

    let nested = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[
            MediaSpan {
                identifier: "outer",
                offset: 0,
                length: 12,
            },
            MediaSpan {
                identifier: "inner-1",
                offset: 0,
                length: 4,
            },
            MediaSpan {
                identifier: "inner-2",
                offset: 6,
                length: 2,
            },
        ],
    );
    assert_eq!(
        nested,
        vec![
            content_hash_with_seed(
                &tokens[0..4],
                fold_multimodal_key(fold_multimodal_key(seed, "outer", 0), "inner-1", 0),
            ),
            content_hash_with_seed(
                &tokens[4..8],
                fold_multimodal_key(fold_multimodal_key(seed, "outer", -4), "inner-2", 2),
            ),
            content_hash_with_seed(&tokens[8..12], fold_multimodal_key(seed, "outer", -8)),
        ]
    );
}

#[test]
fn boundary_zero_length_prefix_suffix_and_extreme_spans_are_handled() {
    let tokens: Vec<u32> = (1..=12).collect();
    let seed = namespace_seed(None, Some("tenant"));
    let plain = request_content_hashes_with_seed(&tokens, 4, seed);

    let middle = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[MediaSpan {
            identifier: "mid",
            offset: 4,
            length: 4,
        }],
    );
    assert_eq!(middle[0], plain[0]);
    assert_eq!(
        middle[1],
        content_hash_with_seed(&tokens[4..8], fold_multimodal_key(seed, "mid", 0))
    );
    assert_eq!(middle[2], plain[2]);

    let adjacent = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[
            MediaSpan {
                identifier: "first",
                offset: 0,
                length: 4,
            },
            MediaSpan {
                identifier: "second",
                offset: 4,
                length: 4,
            },
        ],
    );
    assert_eq!(
        adjacent,
        vec![
            content_hash_with_seed(&tokens[0..4], fold_multimodal_key(seed, "first", 0)),
            content_hash_with_seed(&tokens[4..8], fold_multimodal_key(seed, "second", 0)),
            plain[2],
        ]
    );

    let gapped = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[
            MediaSpan {
                identifier: "first",
                offset: 0,
                length: 4,
            },
            MediaSpan {
                identifier: "third",
                offset: 8,
                length: 4,
            },
        ],
    );
    assert_eq!(
        gapped,
        vec![
            content_hash_with_seed(&tokens[0..4], fold_multimodal_key(seed, "first", 0)),
            plain[1],
            content_hash_with_seed(&tokens[8..12], fold_multimodal_key(seed, "third", 0)),
        ]
    );

    let zero_only = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[
            MediaSpan {
                identifier: "z0",
                offset: 0,
                length: 0,
            },
            MediaSpan {
                identifier: "z2",
                offset: 2,
                length: 0,
            },
            MediaSpan {
                identifier: "z4",
                offset: 4,
                length: 0,
            },
        ],
    );
    assert_eq!(zero_only, plain);

    let zero_in_tail = request_content_hashes_with_media(
        &tokens[..8],
        4,
        seed,
        &[
            MediaSpan {
                identifier: "real",
                offset: 0,
                length: 4,
            },
            MediaSpan {
                identifier: "empty",
                offset: 2,
                length: 0,
            },
        ],
    );
    assert_eq!(
        zero_in_tail,
        vec![
            content_hash_with_seed(&tokens[0..4], fold_multimodal_key(seed, "real", 0)),
            plain[1],
        ]
    );

    let zero_before_real = request_content_hashes_with_media(
        &tokens[..8],
        4,
        seed,
        &[
            MediaSpan {
                identifier: "empty",
                offset: 2,
                length: 0,
            },
            MediaSpan {
                identifier: "real",
                offset: 3,
                length: 2,
            },
        ],
    );
    assert_eq!(
        zero_before_real,
        vec![
            content_hash_with_seed(&tokens[0..4], fold_multimodal_key(seed, "real", 3)),
            content_hash_with_seed(&tokens[4..8], fold_multimodal_key(seed, "real", -1)),
        ]
    );

    let far_overflow = request_content_hashes_with_media(
        &tokens,
        4,
        seed,
        &[MediaSpan {
            identifier: "far",
            offset: usize::MAX,
            length: 16,
        }],
    );
    assert_eq!(far_overflow, plain);

    let wide_overflow = request_content_hashes_with_media(
        &tokens[..8],
        4,
        seed,
        &[MediaSpan {
            identifier: "wide",
            offset: 2,
            length: usize::MAX,
        }],
    );
    assert_eq!(
        wide_overflow,
        vec![
            content_hash_with_seed(&tokens[0..4], fold_multimodal_key(seed, "wide", 2)),
            content_hash_with_seed(&tokens[4..8], fold_multimodal_key(seed, "wide", -2)),
        ]
    );
}

#[test]
fn unsorted_media_spans_match_offset_sorted_order() {
    let tokens: Vec<u32> = (1..=12).collect();
    let seed = XXH3_SEED;

    let sorted = [
        MediaSpan {
            identifier: "a",
            offset: 0,
            length: 4,
        },
        MediaSpan {
            identifier: "b",
            offset: 4,
            length: 4,
        },
        MediaSpan {
            identifier: "c",
            offset: 8,
            length: 4,
        },
    ];
    let unsorted = [sorted[2], sorted[0], sorted[1]];
    assert_eq!(
        request_content_hashes_with_media(&tokens, 4, seed, &unsorted),
        request_content_hashes_with_media(&tokens, 4, seed, &sorted)
    );

    let tied_sorted = [
        MediaSpan {
            identifier: "first",
            offset: 0,
            length: 2,
        },
        MediaSpan {
            identifier: "second",
            offset: 0,
            length: 3,
        },
        MediaSpan {
            identifier: "later",
            offset: 4,
            length: 4,
        },
    ];
    let tied_unsorted = [tied_sorted[2], tied_sorted[0], tied_sorted[1]];
    assert_eq!(
        request_content_hashes_with_media(&tokens[..8], 4, seed, &tied_unsorted),
        request_content_hashes_with_media(&tokens[..8], 4, seed, &tied_sorted)
    );
}
