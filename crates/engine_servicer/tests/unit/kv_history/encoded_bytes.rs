//! What the history keeps is what prost writes, byte for byte: against prost itself over generated
//! batches, and against recorded bytes, which hold when prost or the messages change as well.

use smg_grpc_client::common_proto::{
    kv_block_extra_key::Key, kv_cache_event::Data, EngineLoad, KvBlockExtraKey, KvBlocksRemoved,
    KvCacheCleared, KvMultimodalKey, KvSnapshotChunk,
};

use super::*;

struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// Zero (omitted for plain scalars) or a value up to `1..=10` varint bytes wide: bucket `n`
    /// draws `min(7 * n, 64)` random bits, so narrower widths also appear in wider buckets.
    fn wide(&mut self) -> u64 {
        match self.below(11) {
            0 => 0,
            bytes => self.next() >> (64 - (7 * bytes).min(64)),
        }
    }

    fn maybe<T>(&mut self, value: impl FnOnce(&mut Self) -> T) -> Option<T> {
        (self.below(2) == 0).then(|| value(self))
    }

    fn list<T>(&mut self, longest: u64, mut value: impl FnMut(&mut Self) -> T) -> Vec<T> {
        (0..self.below(longest + 1)).map(|_| value(self)).collect()
    }

    fn text(&mut self) -> String {
        ["", "GPU", "sliding_window", "ключ"][self.below(4) as usize]
            .repeat(1 + self.below(12) as usize)
    }

    fn extra_key(&mut self) -> KvBlockExtraKey {
        let key = match self.below(5) {
            0 => None,
            1 => Some(Key::Text(self.text())),
            2 => Some(Key::Blob(self.text().into_bytes())),
            3 => Some(Key::Number(self.wide() as i64)),
            _ => Some(Key::Multimodal(KvMultimodalKey {
                identifier: self.text(),
                offset: self.wide() as i64,
            })),
        };
        KvBlockExtraKey { key }
    }

    fn block(&mut self) -> KvBlock {
        let longest = [0, 1, 16, 70][self.below(4) as usize];
        KvBlock {
            block_hash: self.wide() as i64,
            token_ids: self.list(longest, |draws| draws.wide() as u32),
            block_size: self.wide() as i32,
            lora_id: self.maybe(|draws| draws.wide() as i64),
            cache_level: self.maybe(|draws| draws.wide() as i32),
            extra_keys: self.list(3, Self::extra_key),
        }
    }

    fn stored(&mut self) -> KvBlocksStored {
        KvBlocksStored {
            blocks: self.list(6, Self::block),
            parent_block_hash: self.maybe(|draws| draws.wide() as i64),
            tier: self.maybe(|draws| [-1, 0, 1, 2, 3, 4][draws.below(6) as usize]),
            medium: self.maybe(Self::text),
            group_idx: self.maybe(|draws| draws.wide() as u32),
            kv_cache_spec_kind: self.maybe(Self::text),
            kv_cache_spec_sliding_window: self.maybe(|draws| draws.wide() as u32),
            locality: self.maybe(|draws| [-1, 0, 1, 2][draws.below(4) as usize]),
            ownership: self.maybe(Self::text),
            session_id: self.maybe(Self::text),
            lora_name: self.maybe(Self::text),
            cache_salt: self.maybe(Self::text),
            group_mask: self.maybe(Self::wide),
            block_hashes: self.list(3, |draws| draws.wide() as i64),
            content_hashes: self.list(3, Self::wide),
            block_size: self.wide() as u32,
        }
    }

    fn event(&mut self) -> KvCacheEvent {
        let data = match self.below(8) {
            0 => None,
            1 => Some(Data::Cleared(KvCacheCleared {
                ownership: self.maybe(Self::text),
            })),
            2 | 3 => Some(Data::Removed(KvBlocksRemoved {
                block_hashes: self.list(6, |draws| draws.wide() as i64),
                tier: self.maybe(|draws| draws.below(5) as i32),
                medium: self.maybe(Self::text),
                group_mask: self.maybe(Self::wide),
                ..KvBlocksRemoved::default()
            })),
            _ => Some(Data::Stored(self.stored())),
        };
        KvCacheEvent {
            event_id: self.wide(),
            data,
        }
    }

    fn batch(&mut self) -> KvEventBatch {
        KvEventBatch {
            sequence_number: self.wide(),
            timestamp: [0.0, -0.0, 1_700_000_000.25, f64::NAN][self.below(4) as usize],
            events: self.list(4, Self::event),
            dp_rank: self.maybe(|draws| draws.wide() as i32),
            snapshot: self.maybe(|draws| KvSnapshotChunk {
                index: draws.wide() as u32,
                count: draws.wide() as u32,
                blocks: draws.wide(),
                unknown_before: draws.wide(),
            }),
            load: self.maybe(|draws| EngineLoad {
                running_requests: draws.wide() as u32,
                dp_rank_count: draws.maybe(|draws| draws.wide() as u32),
                ..EngineLoad::default()
            }),
            publisher_incarnation: self.wide(),
            replayed: self.below(2) == 0,
        }
    }
}

fn blocks(batch: &KvEventBatch) -> impl Iterator<Item = &KvBlock> {
    batch.events.iter().flat_map(|event| match &event.data {
        Some(Data::Stored(stored)) => stored.blocks.as_slice(),
        _ => &[],
    })
}

#[test]
fn a_generated_batch_is_kept_as_prost_writes_it() {
    let mut draws = Draws(20_261_228);
    // Batches without an event, with one block alone, with stores beside other events, with a
    // block without ids, and with a multimodal key.
    let mut shapes = [0; 5];
    for case in 0..20_000 {
        let batch = draws.batch();
        let kept = EncodedBatch::new(&batch);
        assert_eq!(kept.bytes, batch.encode_to_vec(), "case {case}: {batch:?}");
        let stores = |event: &KvCacheEvent| matches!(event.data, Some(Data::Stored(_)));
        let multimodal = |key: &KvBlockExtraKey| matches!(key.key, Some(Key::Multimodal(_)));
        let seen = [
            batch.events.is_empty(),
            blocks(&batch).count() == 1,
            batch.events.iter().any(stores) && !batch.events.iter().all(stores),
            blocks(&batch).any(|block| block.token_ids.is_empty()),
            blocks(&batch).any(|block| block.extra_keys.iter().any(multimodal)),
        ];
        for (count, seen) in shapes.iter_mut().zip(seen) {
            *count += usize::from(seen);
        }
    }
    assert!(shapes.iter().all(|&count| count > 1_000), "{shapes:?}");
}

/// Far more than an engine sends in a step: 2 million ids, each of the longest encoding.
#[test]
fn a_batch_of_ten_megabytes_is_kept_as_prost_writes_it() {
    let block = |block_hash| KvBlock {
        block_hash,
        token_ids: vec![u32::MAX; 512],
        block_size: 512,
        ..KvBlock::default()
    };
    let stored = KvBlocksStored {
        blocks: (-4_096..0).map(block).collect(),
        ..KvBlocksStored::default()
    };
    let batch = KvEventBatch {
        events: vec![KvCacheEvent {
            event_id: u64::MAX,
            data: Some(Data::Stored(stored)),
        }],
        ..KvEventBatch::default()
    };
    let kept = EncodedBatch::new(&batch);
    assert!(kept.len() > 10 << 20);
    assert!(kept.bytes == batch.encode_to_vec());
}

/// The bytes come from the field numbers of `common.proto`, not from a run of either encoder.
#[test]
fn recorded_batches_keep_their_bytes() {
    let hex = |batch: &KvEventBatch| -> String {
        let kept = EncodedBatch::new(batch);
        kept.bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    let event = |event_id, data| KvCacheEvent {
        event_id,
        data: Some(data),
    };
    let key = |key| KvBlockExtraKey { key: Some(key) };
    assert_eq!(hex(&KvEventBatch::default()), "");

    let one_block = KvBlocksStored {
        blocks: vec![KvBlock {
            block_hash: -2,
            token_ids: vec![0, 127, 128, 16_383, 16_384, 2_097_151, 2_097_152, u32::MAX],
            block_size: 8,
            ..KvBlock::default()
        }],
        tier: Some(1),
        medium: Some("GPU".to_string()),
        group_idx: Some(0),
        ..KvBlocksStored::default()
    };
    let batch = KvEventBatch {
        sequence_number: 7,
        timestamp: 1.5,
        events: vec![event(1, Data::Stored(one_block))],
        dp_rank: Some(0),
        ..KvEventBatch::default()
    };
    assert_eq!(
        hex(&batch),
        "080711000000000000f83f1a330801122f0a2408feffffffffffffffff011215007f8001ff7f808001ffff7f\
        80808001ffffffff0f18081801220347505528002000"
    );

    let multimodal = KvMultimodalKey {
        identifier: "img-a".to_string(),
        offset: -4,
    };
    let stored = KvBlocksStored {
        blocks: vec![
            KvBlock {
                block_hash: 11,
                token_ids: vec![1, 2, 3, 4],
                block_size: 4,
                lora_id: Some(5),
                cache_level: Some(0),
                extra_keys: vec![
                    key(Key::Text("salt".to_string())),
                    key(Key::Blob(vec![0x00, 0xff])),
                    key(Key::Number(-1)),
                    key(Key::Multimodal(multimodal)),
                ],
            },
            KvBlock {
                block_hash: 12,
                block_size: 4,
                ..KvBlock::default()
            },
        ],
        parent_block_hash: Some(-9),
        tier: Some(2),
        lora_name: Some("adapter".to_string()),
        cache_salt: Some("tenant".to_string()),
        group_mask: Some(3),
        ..KvBlocksStored::default()
    };
    let removed = KvBlocksRemoved {
        block_hashes: vec![11, -2],
        tier: Some(1),
        group_idx: Some(1),
        ..KvBlocksRemoved::default()
    };
    let mixed = KvEventBatch {
        sequence_number: 8,
        timestamp: 1.5,
        events: vec![
            event(2, Data::Stored(stored)),
            event(3, Data::Removed(removed)),
            event(4, Data::Cleared(KvCacheCleared::default())),
        ],
        dp_rank: Some(1),
        publisher_incarnation: 77,
        replayed: true,
        ..KvEventBatch::default()
    };
    assert_eq!(
        hex(&mixed),
        "080811000000000000f83f1a6b080212670a3f080b12040102030418042005280032060a0473616c74320412\
        0200ff320b18ffffffffffffffffff01321422120a05696d672d6110fcffffffffffffffff010a04080c1804\
        10f7ffffffffffffffff0118025a0761646170746572620674656e616e7468031a1508031a110a0b0bfeffff\
        ffffffffffff01180128011a04080422002001484d5001"
    );
}

#[test]
fn backward_path_runs_only_when_a_store_has_blocks() {
    let event = |data| KvCacheEvent {
        event_id: 1,
        data: Some(data),
    };
    let batch = |events| KvEventBatch {
        sequence_number: 1,
        events,
        ..KvEventBatch::default()
    };
    let empty_stored = KvBlocksStored::default();
    let flat_stored = KvBlocksStored {
        block_hashes: vec![1, 2],
        content_hashes: vec![3, 4],
        block_size: 16,
        ..KvBlocksStored::default()
    };
    let block_stored = KvBlocksStored {
        blocks: vec![KvBlock {
            block_hash: 1,
            block_size: 16,
            ..KvBlock::default()
        }],
        ..KvBlocksStored::default()
    };
    assert!(!has_blocks(&KvEventBatch::default()));
    assert!(!has_blocks(&batch(vec![event(Data::Cleared(
        KvCacheCleared::default()
    ))])));
    assert!(!has_blocks(&batch(vec![event(Data::Removed(
        KvBlocksRemoved {
            block_hashes: vec![1],
            ..KvBlocksRemoved::default()
        }
    ))])));
    assert!(!has_blocks(&batch(vec![event(Data::Stored(empty_stored))])));
    assert!(!has_blocks(&batch(vec![event(Data::Stored(
        flat_stored.clone()
    ))])));
    assert!(has_blocks(&batch(vec![event(Data::Stored(
        block_stored.clone()
    ))])));
    assert!(has_blocks(&batch(vec![
        event(Data::Removed(KvBlocksRemoved::default())),
        event(Data::Stored(flat_stored)),
        event(Data::Stored(block_stored)),
    ])));
}

#[test]
fn tightest_put_ids_headroom_and_neighbors_match_prost() {
    let bare = |block_hash, token_ids| KvEventBatch {
        events: vec![KvCacheEvent {
            event_id: 0,
            data: Some(Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash,
                    token_ids,
                    block_size: 0,
                    ..KvBlock::default()
                }],
                ..KvBlocksStored::default()
            })),
        }],
        ..KvEventBatch::default()
    };
    let hex = |batch: &KvEventBatch| -> String {
        let kept = EncodedBatch::new(batch);
        assert_eq!(kept.bytes, batch.encode_to_vec(), "{batch:?}");
        kept.bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };

    // Below 9 bytes (no ids: 6 B empty block, 8 B with 1-byte block_hash).
    assert_eq!(hex(&bare(0, vec![])), "1a0412020a00");
    assert_eq!(hex(&bare(1, vec![])), "1a0612040a020801");

    // Exact 9-byte headroom (self.at == 9 inside put_ids) and 10 bytes (one byte above).
    assert_eq!(hex(&bare(0, vec![0])), "1a0712050a03120100");
    assert_eq!(hex(&bare(0, vec![7])), "1a0712050a03120107");
    assert_eq!(hex(&bare(0, vec![127])), "1a0712050a0312017f");
    assert_eq!(hex(&bare(0, vec![128])), "1a0812060a0412028001");
    assert_eq!(hex(&bare(0, vec![1, 2])), "1a0812060a0412020102");

    // Multi-width ids (3..=5 bytes) and all width borders at the tightest 8-byte prefix.
    assert_eq!(hex(&bare(0, vec![16_384])), "1a0912070a051203808001");
    assert_eq!(hex(&bare(0, vec![2_097_152])), "1a0a12080a06120480808001");
    assert_eq!(hex(&bare(0, vec![u32::MAX])), "1a0b12090a071205ffffffff0f");
    assert_eq!(
        hex(&bare(
            0,
            vec![0, 127, 128, 16_383, 16_384, 2_097_151, 2_097_152, u32::MAX],
        )),
        "1a1b12190a171215007f8001ff7f808001ffff7f80808001ffffffff0f"
    );

    // Enclosing length-varint borders (events, stored, blocks, token_ids): prefix 8..=12 B.
    for (len, prefix) in [(121, 8), (122, 9), (124, 10), (126, 11), (128, 12)] {
        let batch = bare(0, vec![7; len]);
        let kept = EncodedBatch::new(&batch);
        assert_eq!(kept.bytes, batch.encode_to_vec(), "len={len}");
        assert_eq!(kept.len(), prefix + len, "len={len}");
    }
}
