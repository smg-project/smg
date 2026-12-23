use kv_index::{
    compute_request_content_hashes,
    salt::{namespace_seed, request_content_hashes_with_media, MediaSpan},
    XXH3_SEED,
};

use super::{
    apply_stored, convert_kv_block,
    tests::{block, KvIndex, TOKENS},
    WorkerIndexState,
};
use crate::common_proto::{
    kv_block_extra_key::Key, KvBlockExtraKey, KvBlocksStored, KvMultimodalKey,
};

#[test]
fn blocks_with_equal_tokens_and_different_extra_keys_do_not_collide() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb1 = WorkerIndexState::default();
    let mut wb2 = WorkerIndexState::default();

    let prefix_tokens = [1, 2, 3, 4];
    let img_block0 = [10, 20, 30, 40];
    let img_block1 = [50, 60, 70, 80];
    let prompt_tokens = [1, 2, 3, 4, 10, 20, 30, 40, 50, 60, 70, 80];

    let mm_block = |hash: i64, tokens: &[u32], id: &str, offset: i64| {
        let mut b = block(hash, tokens);
        b.extra_keys.push(KvBlockExtraKey {
            key: Some(Key::Multimodal(KvMultimodalKey {
                identifier: id.to_string(),
                offset,
            })),
        });
        b
    };

    let a0 = mm_block(101, &img_block0, "img-a", 0);
    let a1 = mm_block(102, &img_block1, "img-a", -4);
    let b0 = mm_block(201, &img_block0, "img-b", 0);
    let b1 = mm_block(202, &img_block1, "img-b", -4);

    let converted_a = convert_kv_block(&a0, XXH3_SEED);
    let converted_b = convert_kv_block(&b0, XXH3_SEED);

    apply_stored(
        &KvBlocksStored {
            blocks: vec![block(100, &prefix_tokens), a0, a1],
            ..Default::default()
        },
        w1,
        &indexer,
        &mut wb1,
    );
    apply_stored(
        &KvBlocksStored {
            blocks: vec![block(200, &prefix_tokens), b0, b1],
            ..Default::default()
        },
        w2,
        &indexer,
        &mut wb2,
    );

    let plain_request = compute_request_content_hashes(&prompt_tokens, 4);
    let plain_matches = indexer.find_matches(&plain_request, false);
    assert_ne!(
        converted_a.content_hash, converted_b.content_hash,
        "blocks with equal tokens and different multimodal extra_keys collided on {:?}; plain lookup matched {:?}",
        converted_a.content_hash, plain_matches.scores
    );
    assert_eq!(plain_matches.scores.get(&w1), Some(&1));
    assert_eq!(plain_matches.scores.get(&w2), Some(&1));

    let req_a = request_content_hashes_with_media(
        &prompt_tokens,
        4,
        XXH3_SEED,
        &[MediaSpan {
            identifier: "img-a",
            offset: 4,
            length: 8,
        }],
    );
    let matches_a = indexer.find_matches(&req_a, false);
    assert_eq!(matches_a.scores.get(&w1), Some(&3));
    assert_eq!(matches_a.scores.get(&w2), Some(&1));

    let req_b = request_content_hashes_with_media(
        &prompt_tokens,
        4,
        XXH3_SEED,
        &[MediaSpan {
            identifier: "img-b",
            offset: 4,
            length: 8,
        }],
    );
    let matches_b = indexer.find_matches(&req_b, false);
    assert_eq!(matches_b.scores.get(&w1), Some(&1));
    assert_eq!(matches_b.scores.get(&w2), Some(&3));
}

#[test]
fn non_multimodal_extra_keys_do_not_double_fold_or_alter_hashes() {
    let seed = namespace_seed(Some("adapter"), Some("tenant-a"));
    let plain = convert_kv_block(&block(1, &TOKENS), seed);

    let mut with_non_mm = block(1, &TOKENS);
    with_non_mm.extra_keys = vec![
        KvBlockExtraKey {
            key: Some(Key::Text("adapter".to_string())),
        },
        KvBlockExtraKey {
            key: Some(Key::Text("tenant-a".to_string())),
        },
        KvBlockExtraKey {
            key: Some(Key::Blob(vec![1, 2, 3, 4])),
        },
        KvBlockExtraKey {
            key: Some(Key::Number(42)),
        },
        KvBlockExtraKey { key: None },
    ];
    assert_eq!(
        convert_kv_block(&with_non_mm, seed).content_hash,
        plain.content_hash
    );

    let mut two_ab = block(2, &TOKENS);
    two_ab.extra_keys = vec![
        KvBlockExtraKey {
            key: Some(Key::Text("adapter".to_string())),
        },
        KvBlockExtraKey {
            key: Some(Key::Multimodal(KvMultimodalKey {
                identifier: "img-a".to_string(),
                offset: 0,
            })),
        },
        KvBlockExtraKey {
            key: Some(Key::Multimodal(KvMultimodalKey {
                identifier: "img-b".to_string(),
                offset: 2,
            })),
        },
    ];
    let mut two_ba = block(3, &TOKENS);
    two_ba.extra_keys = vec![
        KvBlockExtraKey {
            key: Some(Key::Multimodal(KvMultimodalKey {
                identifier: "img-b".to_string(),
                offset: 2,
            })),
        },
        KvBlockExtraKey {
            key: Some(Key::Multimodal(KvMultimodalKey {
                identifier: "img-a".to_string(),
                offset: 0,
            })),
        },
    ];
    let expected = request_content_hashes_with_media(
        &TOKENS,
        4,
        seed,
        &[
            MediaSpan {
                identifier: "img-a",
                offset: 0,
                length: 2,
            },
            MediaSpan {
                identifier: "img-b",
                offset: 2,
                length: 2,
            },
        ],
    );
    assert_eq!(convert_kv_block(&two_ab, seed).content_hash, expected[0]);
    assert_ne!(
        convert_kv_block(&two_ab, seed).content_hash,
        convert_kv_block(&two_ba, seed).content_hash
    );
}
