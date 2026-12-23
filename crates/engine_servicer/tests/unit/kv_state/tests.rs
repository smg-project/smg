use std::{
    collections::{HashMap, HashSet},
    time::Instant,
};

use smg_grpc_client::common_proto::{KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent};

use super::*;

fn block(hash: i64) -> KvBlock {
    KvBlock {
        block_hash: hash,
        token_ids: (0..4u32)
            .map(|i| (hash as u32).wrapping_mul(16).wrapping_add(i))
            .collect(),
        block_size: 4,
        ..Default::default()
    }
}

fn stored(parent: Option<i64>, hashes: &[i64], tier: KvCacheTier) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: hashes.iter().map(|&hash| block(hash)).collect(),
            parent_block_hash: parent,
            tier: Some(tier as i32),
            medium: Some("GPU".to_string()),
            group_idx: Some(0),
            kv_cache_spec_kind: Some("full_attention".to_string()),
            ..Default::default()
        })),
    }
}

fn removed(hashes: &[i64], tier: KvCacheTier) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.to_vec(),
            tier: Some(tier as i32),
            ..Default::default()
        })),
    }
}

fn cleared() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(
            common::KvCacheCleared::default(),
        )),
    }
}

fn batch(seq: u64, rank: Option<i32>, events: Vec<KvCacheEvent>) -> common::KvEventBatch {
    common::KvEventBatch {
        sequence_number: seq,
        timestamp: 1.0,
        events,
        dp_rank: rank,
        snapshot: None,
        load: None,
    }
}

fn emitted(chunks: &[common::KvEventBatch]) -> Vec<(Option<i32>, i32, i64, Option<i64>)> {
    let mut out = Vec::new();
    for chunk in chunks {
        for event in &chunk.events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                let mut parent = stored.parent_block_hash;
                for block in &stored.blocks {
                    out.push((
                        chunk.dp_rank,
                        stored.tier.unwrap(),
                        block.block_hash,
                        parent,
                    ));
                    parent = Some(block.block_hash);
                }
            }
        }
    }
    out
}

fn chunks_of(state: &LiveState, through: u64) -> Vec<common::KvEventBatch> {
    SnapshotChunks::at(state.snapshot(), through, 2.0, 0).collect()
}

fn replayed_masks(chunks: &[common::KvEventBatch]) -> Vec<(Vec<i64>, Option<u64>)> {
    let mut out = Vec::new();
    for chunk in chunks {
        for event in &chunk.events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                out.push((
                    stored.blocks.iter().map(|block| block.block_hash).collect(),
                    stored.group_mask,
                ));
            }
        }
    }
    out
}

#[test]
fn a_snapshot_replays_each_stores_group_mask() {
    let device = KvCacheTier::Device;
    let masked = |parent: Option<i64>, hashes: &[i64], mask: u64| {
        let mut event = stored(parent, hashes, device);
        if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
            stored.group_mask = Some(mask);
        }
        event
    };
    let mut state = LiveState::new();
    state.apply(&batch(1, Some(0), vec![masked(None, &[1, 2], 0b111)]));
    state.apply(&batch(2, Some(0), vec![masked(Some(2), &[3], 0b001)]));
    state.apply(&batch(3, Some(0), vec![stored(Some(3), &[4], device)]));
    let replayed = replayed_masks(&chunks_of(&state, 3));
    assert_eq!(
        replayed,
        vec![
            (vec![1, 2], Some(0b111)),
            (vec![3], Some(0b001)),
            (vec![4], None),
        ],
        "the replay keeps every store's mask and splits a run where the mask changes"
    );
}

#[test]
fn stores_add_copies_removals_take_them_and_a_clear_empties_the_rank() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    state.apply(&batch(1, Some(0), vec![stored(None, &[1, 2], device)]));
    state.apply(&batch(2, Some(0), vec![stored(Some(2), &[3], device)]));
    state.apply(&batch(3, Some(1), vec![stored(None, &[1], device)]));
    assert_eq!((state.entries(), state.blocks(), state.ranks()), (4, 4, 2));
    // A second physical copy of 2 (vLLM's resend) counts without a new entry.
    state.apply(&batch(4, Some(0), vec![stored(Some(1), &[2], device)]));
    assert_eq!((state.entries(), state.blocks()), (4, 5));
    assert_eq!(state.copies(Some(0), device, 2), 2);
    state.apply(&batch(5, Some(0), vec![removed(&[2], device)]));
    assert_eq!(state.copies(Some(0), device, 2), 1);
    state.apply(&batch(6, Some(0), vec![removed(&[2, 99], device)]));
    assert_eq!(state.copies(Some(0), device, 2), 0);
    assert_eq!(state.counts().removed_unknown, 1);
    assert_eq!((state.entries(), state.blocks()), (3, 3));
    state.apply(&batch(
        7,
        Some(0),
        vec![stored(None, &[1], KvCacheTier::Host)],
    ));
    assert_eq!(state.copies(Some(0), KvCacheTier::Host, 1), 1);
    assert_eq!(state.copies(Some(0), device, 1), 1);
    state.apply(&batch(8, Some(0), vec![removed(&[1], device)]));
    assert_eq!(state.copies(Some(0), device, 1), 0);
    assert_eq!(state.copies(Some(0), KvCacheTier::Host, 1), 1);
    state.apply(&batch(9, Some(0), vec![cleared()]));
    assert_eq!((state.entries(), state.blocks(), state.ranks()), (1, 1, 1));
    assert_eq!(state.copies(Some(1), device, 1), 1);
    assert_eq!(state.counts().cleared, 1);
    state.clear();
    assert_eq!((state.entries(), state.blocks(), state.ranks()), (0, 0, 0));
}

#[test]
fn copies_are_capped_like_the_gateway_counts_them() {
    let mut state = LiveState::new();
    for seq in 0..20 {
        state.apply(&batch(
            seq,
            None,
            vec![stored(None, &[7], KvCacheTier::Device)],
        ));
    }
    assert_eq!(state.copies(None, KvCacheTier::Device, 7), COPIES_CAP);
    assert_eq!(state.blocks(), u64::from(COPIES_CAP));
    assert_eq!(state.counts().capped, 20 - u64::from(COPIES_CAP));
    let chunks = chunks_of(&state, 19);
    assert_eq!(emitted(&chunks).len(), COPIES_CAP as usize);
}

fn group_stored(group: u32, kind: &str, window: Option<u32>, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: hashes
                .iter()
                .map(|&hash| KvBlock {
                    block_hash: hash,
                    block_size: 4,
                    ..Default::default()
                })
                .collect(),
            parent_block_hash: None,
            tier: Some(KvCacheTier::Device as i32),
            medium: Some("GPU".to_string()),
            group_idx: Some(group),
            kv_cache_spec_kind: Some(kind.to_string()),
            kv_cache_spec_sliding_window: window,
            ..Default::default()
        })),
    }
}

fn group_removed(group: u32, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.to_vec(),
            tier: Some(KvCacheTier::Device as i32),
            group_idx: Some(group),
            ..Default::default()
        })),
    }
}

#[test]
fn group_lanes_are_kept_apart_from_the_main_lane_and_one_entry_leads_it() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    state.apply(&batch(
        1,
        Some(0),
        vec![
            group_stored(1, "sliding_window", Some(8), &[2, 3]),
            group_stored(2, "mamba", None, &[3]),
            stored(None, &[1, 2, 3], device),
        ],
    ));
    assert_eq!((state.entries(), state.blocks()), (6, 6));
    assert_eq!(state.copies(Some(0), device, 3), 1, "one main-lane copy");
    assert_eq!(state.group_copies(Some(0), device, 1, 3), 1);
    assert_eq!(state.group_copies(Some(0), device, 2, 3), 1);
    assert_eq!(
        state.group_copies(Some(0), device, 0, 3),
        0,
        "a main-attention group's blocks are on the main lane"
    );
    state.apply(&batch(2, Some(0), vec![group_removed(1, &[2])]));
    assert_eq!(state.copies(Some(0), device, 2), 1);
    assert_eq!(state.group_copies(Some(0), device, 1, 2), 0);
    assert_eq!(state.counts().removed_unknown, 0);
    let chunks = chunks_of(&state, 2);
    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[0];
    assert_eq!(chunk.snapshot.as_ref().map(|marker| marker.blocks), Some(5));
    let stores: Vec<&KvBlocksStored> = chunk
        .events
        .iter()
        .filter_map(|event| match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => Some(stored),
            _ => None,
        })
        .collect();
    assert_eq!(stores.len(), 3, "{stores:#?}");
    assert_eq!(stores[1].group_idx, Some(0), "the main lane comes second");
    assert_eq!(
        stores[1]
            .blocks
            .iter()
            .map(|block| block.block_hash)
            .collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert_eq!(stores[1].blocks[0].token_ids, block(1).token_ids);
    type LaneRow<'a> = (Option<u32>, Option<&'a str>, Option<u32>, Vec<(i64, usize)>);
    let lanes: Vec<LaneRow> = [&stores[0], &stores[2]]
        .into_iter()
        .map(|stored| {
            (
                stored.group_idx,
                stored.kv_cache_spec_kind.as_deref(),
                stored.kv_cache_spec_sliding_window,
                stored
                    .blocks
                    .iter()
                    .map(|block| (block.block_hash, block.token_ids.len()))
                    .collect(),
            )
        })
        .collect();
    assert_eq!(
        lanes,
        vec![
            (Some(1), Some("sliding_window"), Some(8), vec![(3, 0)]),
            (Some(2), Some("mamba"), None, vec![(3, 0)]),
        ],
        "one group entry leads and the other follows, hashes only, the removed block gone"
    );
    state.apply(&batch(3, Some(0), vec![removed(&[3], device)]));
    assert_eq!(state.copies(Some(0), device, 3), 0);
    assert_eq!(state.group_copies(Some(0), device, 2, 3), 1);
    state.apply(&batch(4, Some(0), vec![cleared()]));
    assert_eq!((state.entries(), state.blocks()), (0, 0));
    let mut kindless = group_stored(2, "mamba", None, &[9]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut kindless.data {
        stored.kv_cache_spec_kind = None;
    }
    state.apply(&batch(5, Some(0), vec![kindless]));
    assert_eq!(state.group_copies(Some(0), device, 2, 9), 1);
    assert_eq!(state.copies(Some(0), device, 9), 0);
}

#[test]
fn a_rank_with_a_group_entry_leads_a_snapshot_of_several_ranks() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    state.apply(&batch(1, Some(0), vec![stored(None, &[1, 2], device)]));
    state.apply(&batch(
        1,
        Some(1),
        vec![
            group_stored(1, "sliding_window", Some(8), &[4]),
            stored(None, &[3, 4], device),
        ],
    ));
    let chunks = chunks_of(&state, 1);
    let stores: Vec<(Option<u32>, Vec<i64>)> = chunks
        .iter()
        .flat_map(|chunk| chunk.events.iter())
        .filter_map(|event| match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => Some((
                stored.group_idx,
                stored.blocks.iter().map(|block| block.block_hash).collect(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        stores,
        vec![
            (Some(1), vec![4]),
            (Some(0), vec![3, 4]),
            (Some(0), vec![1, 2])
        ],
        "the group entry of rank 1 leads, then its main lane, then rank 0"
    );
    assert_eq!(
        chunks
            .iter()
            .filter(|chunk| chunk.dp_rank == Some(1))
            .count()
            + chunks
                .iter()
                .filter(|chunk| chunk.dp_rank == Some(0))
                .count(),
        chunks.len(),
        "every chunk carries its own rank"
    );
}

#[test]
fn a_snapshot_lists_the_live_set_parents_first_with_the_store_fields() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    state.apply(&batch(1, Some(0), vec![stored(None, &[1, 2, 3], device)]));
    state.apply(&batch(2, Some(0), vec![removed(&[1], device)]));
    state.apply(&batch(3, Some(0), vec![stored(Some(3), &[4], device)]));
    state.apply(&batch(4, Some(0), vec![stored(None, &[1], device)]));
    state.apply(&batch(5, Some(0), vec![stored(Some(4), &[5], device)]));
    let chunks = chunks_of(&state, 5);
    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[0];
    assert_eq!(chunk.sequence_number, 5);
    assert_eq!(chunk.dp_rank, Some(0));
    assert_eq!(
        chunk.snapshot,
        Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 5,
            unknown_before: 0,
        })
    );
    assert!(
        matches!(chunk.events[0].data, Some(kv_cache_event::Data::Cleared(_))),
        "the clear comes first"
    );
    let order = emitted(&chunks);
    assert_eq!(order.len(), 5);
    let position = |hash: i64| order.iter().position(|entry| entry.2 == hash).unwrap();
    for (_, _, hash, parent) in &order {
        if let Some(parent) = parent {
            assert!(
                position(*parent) < position(*hash),
                "{parent} before {hash}: {order:?}"
            );
        }
    }
    assert_eq!(order[0].2, 1);
    assert_eq!(
        &order[1..3],
        &[(Some(0), 1, 2, Some(1)), (Some(0), 1, 3, Some(2))]
    );
    let stores: Vec<&KvBlocksStored> = chunk
        .events
        .iter()
        .filter_map(|event| match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => Some(stored),
            _ => None,
        })
        .collect();
    assert_eq!(stores.len(), 1, "{stores:#?}");
    let first = &stores[0];
    assert_eq!(first.parent_block_hash, None);
    assert_eq!(first.blocks.len(), 5);
    assert_eq!(first.medium.as_deref(), Some("GPU"));
    assert_eq!(first.kv_cache_spec_kind.as_deref(), Some("full_attention"));
    assert_eq!(first.group_idx, Some(0));
    assert_eq!(first.blocks[0].token_ids, block(1).token_ids);
    assert_eq!(first.blocks[0].block_size, 4);
}

#[test]
fn chunks_are_cut_per_rank_and_stamped_up_to_the_cut() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let hashes: Vec<i64> = (1..=CHUNK_BLOCKS as i64 + 10).collect();
    state.apply(&batch(1, Some(0), vec![stored(None, &hashes, device)]));
    state.apply(&batch(2, Some(1), vec![stored(None, &[1, 2], device)]));
    let chunks = chunks_of(&state, 40);
    assert_eq!(chunks.len(), 3, "rank 0 takes two chunks, rank 1 one");
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| (chunk.sequence_number, chunk.dp_rank))
            .collect::<Vec<_>>(),
        vec![(39, Some(0)), (40, Some(0)), (40, Some(1))]
    );
    for (index, chunk) in chunks.iter().enumerate() {
        let marker = chunk.snapshot.as_ref().unwrap();
        assert_eq!((marker.index as usize, marker.count), (index, 3));
        assert_eq!(marker.blocks, CHUNK_BLOCKS as u64 + 12);
        assert_eq!(
            matches!(chunk.events[0].data, Some(kv_cache_event::Data::Cleared(_))),
            index == 0
        );
    }
    let second = emitted(&chunks[1..2]);
    assert_eq!(
        second[0],
        (
            Some(0),
            1,
            CHUNK_BLOCKS as i64 + 1,
            Some(CHUNK_BLOCKS as i64)
        )
    );
    assert_eq!(emitted(&chunks).len(), CHUNK_BLOCKS + 12);
}

#[test]
fn few_sequences_behind_a_large_state_mean_larger_chunks() {
    let mut state = LiveState::new();
    let hashes: Vec<i64> = (1..=4 * CHUNK_BLOCKS as i64).collect();
    state.apply(&batch(
        0,
        None,
        vec![stored(None, &hashes, KvCacheTier::Device)],
    ));
    state.apply(&batch(
        1,
        None,
        vec![stored(None, &[-1], KvCacheTier::Device)],
    ));
    let chunks = chunks_of(&state, 1);
    assert_eq!(chunks.len(), 2);
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| chunk.sequence_number)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(emitted(&chunks).len(), 4 * CHUNK_BLOCKS + 1);
}

fn wide_block(hash: i64, tokens: usize) -> KvBlock {
    KvBlock {
        block_hash: hash,
        token_ids: (0..tokens as u32)
            .map(|i| {
                (hash as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(i.wrapping_mul(7_919))
                    % 150_000
            })
            .collect(),
        block_size: tokens as i32,
        ..Default::default()
    }
}

fn stored_wide(parent: Option<i64>, hashes: &[i64], tokens: usize) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: hashes
                .iter()
                .map(|&hash| wide_block(hash, tokens))
                .collect(),
            parent_block_hash: parent,
            tier: Some(KvCacheTier::Device as i32),
            medium: Some("GPU".to_string()),
            ..Default::default()
        })),
    }
}

fn entry_bytes(chunk: &common::KvEventBatch) -> usize {
    chunk
        .events
        .iter()
        .filter_map(|event| match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => Some(stored),
            _ => None,
        })
        .flat_map(|stored| &stored.blocks)
        .map(|block| {
            let len = block.encoded_len();
            1 + varint_len(len as u64) + len
        })
        .sum()
}

#[test]
fn varint_lengths_are_protobufs() {
    for (value, len) in [
        (0, 1),
        (127, 1),
        (128, 2),
        (16_383, 2),
        (16_384, 3),
        (u64::MAX, 10),
    ] {
        assert_eq!(varint_len(value), len, "{value}");
    }
}

#[test]
fn large_blocks_are_cut_by_bytes_and_reassemble() {
    const BLOCKS: i64 = 3_000;
    const TOKENS: usize = 1_152;
    let mut state = LiveState::new();
    for prompt in 0..BLOCKS / 100 {
        let hashes: Vec<i64> = (prompt * 100 + 1..=prompt * 100 + 100).collect();
        state.apply(&batch(
            prompt as u64 + 1,
            Some(0),
            vec![stored_wide(None, &hashes, TOKENS)],
        ));
    }
    assert_eq!(state.blocks(), BLOCKS as u64);
    let chunks = chunks_of(&state, 10_000);

    let total: usize = chunks.iter().map(entry_bytes).sum();
    assert!(chunks.len() > 2, "{} chunks", chunks.len());
    assert!(
        chunks.len() <= total.div_ceil(CHUNK_BYTES) + 1,
        "{} chunks for {total} bytes",
        chunks.len()
    );
    for (index, chunk) in chunks.iter().enumerate() {
        assert!(
            entry_bytes(chunk) <= CHUNK_BYTES,
            "chunk {index} holds {} bytes of entries",
            entry_bytes(chunk)
        );
        assert!(
            chunk.encoded_len() <= CHUNK_BYTES + 64 * 1024,
            "chunk {index} encodes to {} bytes",
            chunk.encoded_len()
        );
        let marker = chunk.snapshot.as_ref().unwrap();
        assert_eq!(
            (marker.index as usize, marker.count as usize),
            (index, chunks.len())
        );
        assert_eq!(marker.blocks, BLOCKS as u64);
        assert_eq!(
            chunk.sequence_number,
            10_000 + 1 - chunks.len() as u64 + index as u64
        );
        assert_eq!(
            matches!(chunk.events[0].data, Some(kv_cache_event::Data::Cleared(_))),
            index == 0
        );
    }

    let order = emitted(&chunks);
    assert_eq!(order.len(), BLOCKS as usize);
    let mut hashes: Vec<i64> = order.iter().map(|entry| entry.2).collect();
    hashes.sort_unstable();
    assert_eq!(hashes, (1..=BLOCKS).collect::<Vec<_>>());
    for (_, _, hash, parent) in &order {
        let expected = if (hash - 1) % 100 == 0 {
            None
        } else {
            Some(hash - 1)
        };
        assert_eq!(*parent, expected, "parent of {hash}");
    }
    let tokens: HashMap<i64, Vec<u32>> = chunks
        .iter()
        .flat_map(|chunk| &chunk.events)
        .filter_map(|event| match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => Some(stored),
            _ => None,
        })
        .flat_map(|stored| &stored.blocks)
        .map(|block| (block.block_hash, block.token_ids.clone()))
        .collect();
    for hash in 1..=BLOCKS {
        assert_eq!(
            tokens[&hash],
            wide_block(hash, TOKENS).token_ids,
            "tokens of {hash}"
        );
    }
}

#[test]
fn the_byte_bound_yields_to_the_stamping_rule_like_the_block_bound() {
    let mut state = LiveState::new();
    let hashes: Vec<i64> = (1..=3_000).collect();
    state.apply(&batch(0, None, vec![stored_wide(None, &hashes, 1_152)]));
    state.apply(&batch(1, None, vec![stored_wide(None, &[-1], 1_152)]));
    let chunks = chunks_of(&state, 1);
    assert_eq!(chunks.len(), 2);
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| chunk.sequence_number)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!(chunks.iter().any(|chunk| entry_bytes(chunk) > CHUNK_BYTES));
    assert_eq!(emitted(&chunks).len(), 3_001);
}

#[test]
fn an_empty_state_snapshots_as_one_clear() {
    let state = LiveState::new();
    let chunks = chunks_of(&state, 12);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].sequence_number, 12);
    assert_eq!(chunks[0].events.len(), 1);
    assert_eq!(
        chunks[0].snapshot,
        Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 0,
            unknown_before: 0,
        })
    );
    assert_eq!(chunks[0].dp_rank, None);
    let late: Vec<common::KvEventBatch> =
        SnapshotChunks::at(state.snapshot(), 12, 2.0, 7).collect();
    assert_eq!(
        late[0].snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(7)
    );
}

#[test]
fn an_empty_states_clear_chunk_names_the_first_cuts_rank() {
    let cuts = BTreeMap::from([(
        Some(1),
        RankCut {
            through: 7,
            unknown_before: 2,
        },
    )]);
    let chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::new(LiveState::new().snapshot(), &cuts, 2.0).collect();
    assert_eq!(chunks.len(), 1);
    assert_eq!((chunks[0].dp_rank, chunks[0].sequence_number), (Some(1), 7));
    assert_eq!(
        chunks[0]
            .snapshot
            .as_ref()
            .map(|chunk| chunk.unknown_before),
        Some(2)
    );
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured pass is this test's report; read it with --nocapture"
)]
fn a_snapshot_of_a_large_state_is_one_brief_pass() {
    // A 676k-block pool (a large worker's) in chains of 64.
    let mut state = LiveState::new();
    let mut hash = 1i64;
    let started = Instant::now();
    for seq in 0..(676_144 / 64) {
        let hashes: Vec<i64> = (hash..hash + 64).collect();
        hash += 64;
        state.apply(&batch(
            seq,
            Some(0),
            vec![stored(None, &hashes, KvCacheTier::Device)],
        ));
    }
    let built = started.elapsed();
    assert_eq!(state.blocks(), 676_096);
    let started = Instant::now();
    let snapshot = state.snapshot();
    let collected = started.elapsed();
    let started = Instant::now();
    let mut chunks = SnapshotChunks::at(snapshot, 20_000, 3.0, 0);
    let ordered = started.elapsed();
    let started = Instant::now();
    let mut blocks = 0;
    let count = chunks.chunk_count();
    while let Some(chunk) = chunks.next_chunk() {
        blocks += emitted(std::slice::from_ref(&chunk)).len();
    }
    let encoded = started.elapsed();
    eprintln!(
        "676k snapshot: state built in {built:?}, collect {collected:?}, order {ordered:?}, {count} chunks built in {encoded:?}"
    );
    assert_eq!(blocks, 676_096);
    assert_eq!(count as usize, 676_096_usize.div_ceil(CHUNK_BLOCKS));
    assert!(
        collected.as_millis() < 1_000 || collected < built,
        "collecting under the lock took {collected:?}; building the state took {built:?}"
    );
}

type SnapshotView = BTreeMap<Option<i32>, Vec<(i32, u32, i64, u32, Vec<u32>)>>;

fn snapshot_view(snapshot: Snapshot) -> (SnapshotView, u64) {
    let ranks = snapshot
        .ranks
        .into_iter()
        .map(|(rank, entries)| {
            let mut view: Vec<_> = entries
                .iter()
                .map(|entry| {
                    let block = &entry.block;
                    (
                        block.tier,
                        block.lane,
                        block.hash,
                        entry.copies,
                        block.tokens.to_vec(),
                    )
                })
                .collect();
            view.sort_unstable();
            (rank, view)
        })
        .collect();
    (ranks, snapshot.blocks)
}

#[test]
fn a_stepped_snapshot_is_the_state_at_its_cut_whatever_lands_meanwhile() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let chain: Vec<i64> = (1..=300).collect();
    for rank in [Some(0), Some(1), Some(2)] {
        state.apply(&batch(1, rank, vec![stored(None, &chain, device)]));
        state.apply(&batch(2, rank, vec![stored(Some(4), &[5, 6, 7], device)]));
    }
    state.apply(&batch(
        3,
        Some(0),
        vec![stored(None, &[900, 901], KvCacheTier::External)],
    ));
    let at_cut = snapshot_view(state.snapshot());
    let mut copy = state.begin_snapshot();
    let mut step = 0i64;
    loop {
        let events = match step {
            0 => vec![removed(&(250..270).collect::<Vec<_>>(), device)],
            1 => vec![stored(None, &(1_000..1_030).collect::<Vec<_>>(), device)],
            2 => vec![removed(&[1, 2, 3, 5], device), stored(None, &[6], device)],
            3 => vec![stored(None, &[902], KvCacheTier::External)],
            _ => vec![
                removed(&[step + 20], device),
                stored(None, &[2_000 + step], device),
            ],
        };
        state.apply(&batch(10 + step as u64, Some(0), events));
        if step == 4 {
            state.apply(&batch(10, Some(1), vec![cleared()]));
            state.apply(&batch(11, Some(1), vec![stored(None, &[77], device)]));
        }
        if step == 6 {
            state.apply(&batch(10, Some(2), vec![removed(&chain[100..], device)]));
        }
        if state.copy_snapshot(&mut copy, 37).0 {
            break;
        }
        step += 1;
    }
    assert!(step > 10, "the copy took {step} steps");
    assert_eq!(snapshot_view(copy.finish()), at_cut);
    assert_eq!(state.copies_in_flight(), 0);
    assert!(state.detached.is_empty());
    assert_eq!(
        state.copies(Some(1), device, 77),
        1,
        "rank 1 after its clear"
    );
    assert_eq!(state.copies(Some(0), device, 260), 0);
}

#[test]
fn an_abandoned_stepped_snapshot_releases_what_the_state_kept_for_it() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let chain: Vec<i64> = (1..=100).collect();
    for rank in [Some(0), Some(1)] {
        state.apply(&batch(1, rank, vec![stored(None, &chain, device)]));
    }
    let mut copy = state.begin_snapshot();
    assert!(!state.copy_snapshot(&mut copy, 10).0);
    state.apply(&batch(2, Some(0), vec![removed(&chain[50..], device)]));
    state.apply(&batch(2, Some(1), vec![cleared()]));
    assert_eq!(state.copies_in_flight(), 2);
    drop(state.abandon_snapshot(&copy));
    assert_eq!(state.copies_in_flight(), 0);
    assert!(state.detached.is_empty());
    assert_eq!(state.entries(), 50);
}

#[test]
fn a_slot_freed_before_the_cut_and_reused_mid_copy_is_copied_as_at_the_cut() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let chain: Vec<i64> = (1..=100).collect();
    state.apply(&batch(1, Some(0), vec![stored(None, &chain, device)]));
    state.apply(&batch(2, Some(0), vec![removed(&[90], device)]));
    let at_cut = snapshot_view(state.snapshot());
    let mut copy = state.begin_snapshot();
    assert!(!state.copy_snapshot(&mut copy, 10).0);
    state.apply(&batch(3, Some(0), vec![stored(None, &[1_000], device)]));
    assert!(state.copy_snapshot(&mut copy, 1_000).0);
    assert_eq!(snapshot_view(copy.finish()), at_cut);
    assert_eq!(state.copies(Some(0), device, 1_000), 1);
}

#[test]
fn a_window_restart_mid_copy_is_copied_as_at_the_cut() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let chain: Vec<i64> = (1..=100).collect();
    let mut kindless_g2 = stored(None, &chain, device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut kindless_g2.data {
        s.group_idx = Some(2);
        s.kv_cache_spec_kind = None;
    }
    let mut window_g2 = stored(None, &[50, 101], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut window_g2.data {
        s.group_idx = Some(2);
        s.kv_cache_spec_kind = Some("sliding_window".to_string());
        s.kv_cache_spec_sliding_window = Some(8);
    }
    state.apply(&batch(1, Some(0), vec![kindless_g2]));
    state.apply(&batch(2, Some(0), vec![window_g2]));

    let at_cut = snapshot_view(state.snapshot());
    let mut copy = state.begin_snapshot();
    assert!(!state.copy_snapshot(&mut copy, 10).0);
    state.apply(&batch(3, Some(0), vec![stored(None, &[1_000], device)]));
    assert!(state.copy_snapshot(&mut copy, 1_000).0);
    assert_eq!(snapshot_view(copy.finish()), at_cut);
    assert_eq!(state.copies(Some(0), device, 1), 0);
    assert_eq!(state.copies(Some(0), device, 1_000), 1);
    assert_eq!(state.group_copies(Some(0), device, 2, 1), 1);
    assert_eq!(state.group_copies(Some(0), device, 2, 50), 2);
}

#[test]
fn two_stepped_snapshots_in_flight_are_each_the_state_at_their_own_cut() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let chain: Vec<i64> = (1..=200).collect();
    for rank in [Some(0), Some(1)] {
        state.apply(&batch(1, rank, vec![stored(None, &chain, device)]));
    }
    let first_cut = snapshot_view(state.snapshot());
    let mut first = state.begin_snapshot();
    assert!(!state.copy_snapshot(&mut first, 30).0);
    state.apply(&batch(
        2,
        Some(0),
        vec![
            removed(&chain[..40], device),
            stored(None, &[1_000, 1_001], device),
        ],
    ));
    state.apply(&batch(2, Some(1), vec![removed(&chain[150..], device)]));
    let second_cut = snapshot_view(state.snapshot());
    let mut second = state.begin_snapshot();
    let abandoned = state.begin_snapshot();
    let (mut first_done, mut second_done) = (false, false);
    let mut step = 0i64;
    while !(first_done && second_done) {
        let rank = if step % 2 == 0 { Some(0) } else { Some(1) };
        state.apply(&batch(
            3 + step as u64,
            Some(0),
            vec![removed(&[50 + step], device)],
        ));
        state.apply(&batch(
            3 + step as u64,
            rank,
            vec![stored(None, &[2_000 + step], device)],
        ));
        if step == 2 {
            drop(state.abandon_snapshot(&abandoned));
        }
        if step == 3 {
            state.apply(&batch(20, Some(1), vec![cleared()]));
            state.apply(&batch(21, Some(1), vec![stored(None, &[77], device)]));
        }
        first_done = first_done || state.copy_snapshot(&mut first, 23).0;
        second_done = second_done || state.copy_snapshot(&mut second, 31).0;
        step += 1;
    }
    assert!(step > 5, "the copies took {step} steps");
    assert_eq!(snapshot_view(first.finish()), first_cut);
    assert_eq!(snapshot_view(second.finish()), second_cut);
    assert_eq!(state.copies_in_flight(), 0);
    assert!(state.detached.is_empty());
}

#[test]
fn snapshot_clears_group_idx_for_hybrid_kindless_main_fallback() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let mut kindless_g2 = stored(None, &[1], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut kindless_g2.data {
        s.group_idx = Some(2);
        s.kv_cache_spec_kind = None;
    }
    state.apply(&batch(
        1,
        Some(0),
        vec![stored(None, &[100], device), kindless_g2],
    ));
    state.apply(&batch(
        2,
        Some(0),
        vec![group_stored(2, "sliding_window", Some(8), &[9])],
    ));
    let mut copy = state.begin_snapshot();
    while !state.copy_snapshot(&mut copy, 1).0 {}
    for snapshot in [state.snapshot(), copy.finish()] {
        let chunks: Vec<_> = SnapshotChunks::at(snapshot, 2, 2.0, 0).collect();
        let mut replayed = LiveState::new();
        for chunk in &chunks {
            replayed.apply(chunk);
        }
        assert_eq!(replayed.copies(Some(0), device, 1), 1);
        assert_eq!(replayed.group_copies(Some(0), device, 2, 1), 0);
        assert_eq!(replayed.group_copies(Some(0), device, 2, 9), 1);
    }
}

#[test]
fn token_slab_handles_empty_multi_stride_chunk_rollover_and_cow_snapshots() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let custom = |hash: i64, token_ids: Vec<u32>, lora_id: Option<i64>| KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: hash,
                block_size: 0,
                token_ids,
                lora_id,
                ..Default::default()
            }],
            parent_block_hash: None,
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            ..Default::default()
        })),
    };
    state.apply(&batch(1, Some(0), vec![custom(1, vec![], None)]));
    state.apply(&batch(
        2,
        Some(0),
        vec![custom(4_000, vec![30, 31, 32, 33, 34, 35], Some(7))],
    ));
    for i in 0..=(TOKEN_CHUNK_MAX_BLOCKS as i64 + 1) {
        let h = 10 + i;
        let base = (h as u32) * 8;
        state.apply(&batch(
            3 + i as u64,
            Some(0),
            vec![custom(h, vec![base, base + 1, base + 2, base + 3], None)],
        ));
    }
    state.apply(&batch(
        2_000,
        Some(0),
        vec![custom(4_001, vec![40, 41], None)],
    ));

    let snap = state.snapshot();
    let snap_extras = snap.ranks[0]
        .1
        .iter()
        .find(|e| e.block.hash == 4_000)
        .unwrap()
        .block
        .extras
        .as_ref()
        .unwrap();
    let live_extras = state.ranks[&Some(0)]
        .get((device as i32, MAIN_LANE, 4_000))
        .unwrap()
        .extras
        .as_ref()
        .unwrap();
    assert!(Arc::ptr_eq(snap_extras, live_extras));

    let at_cut = snapshot_view(state.snapshot());
    let mut copy = state.begin_snapshot();
    assert!(!state.copy_snapshot(&mut copy, 1).0);

    let last_fixed = 10 + TOKEN_CHUNK_MAX_BLOCKS as i64 + 1;
    state.apply(&batch(
        2_002,
        Some(0),
        vec![removed(&[10, last_fixed, 4_000, 4_001], device)],
    ));
    state.apply(&batch(
        2_003,
        Some(0),
        vec![custom(5_000, vec![50, 51, 52, 53], None)],
    ));
    state.apply(&batch(
        2_004,
        Some(0),
        vec![custom(5_001, vec![54, 55, 56, 57], None)],
    ));
    state.apply(&batch(
        2_005,
        Some(0),
        vec![custom(5_002, vec![60, 61, 62, 63], None)],
    ));
    state.apply(&batch(
        2_006,
        Some(0),
        vec![custom(5_003, vec![70, 71, 72, 73, 74, 75], None)],
    ));
    assert!(state.copy_snapshot(&mut copy, 2_000).0);
    assert_eq!(snapshot_view(snap), at_cut);
    assert_eq!(snapshot_view(copy.finish()), at_cut);

    let rank = &state.ranks[&Some(0)];
    assert_eq!(state.counts().token_overflow, 0);
    assert_eq!(rank.tokens.pools.len(), 3);
    assert_eq!(rank.tokens.pools[0].stride, 6);
    assert_eq!(rank.tokens.pools[1].stride, 4);
    assert_eq!(rank.tokens.pools[1].chunks.len(), 2);
    assert_eq!(
        rank.tokens.pools[1].chunks[0].len(),
        TOKEN_CHUNK_MAX_BLOCKS * 4
    );
    assert_eq!(rank.tokens.pools[1].chunks[1].len(), 12);
    assert_eq!(rank.tokens.pools[2].stride, 2);
    assert_eq!(rank.slots[0].as_ref().unwrap().token_pool, TOKEN_POOL_EMPTY);
    assert_eq!(rank.slots[0].as_ref().unwrap().parent(), None);

    let after = snapshot_view(state.snapshot());
    let live: HashMap<i64, Vec<u32>> = after.0[&Some(0)]
        .iter()
        .map(|(_, _, hash, _, tokens)| (*hash, tokens.clone()))
        .collect();
    assert_eq!(live[&1], Vec::<u32>::new());
    assert_eq!(
        live[&(10 + TOKEN_CHUNK_MAX_BLOCKS as i64)],
        vec![
            ((10 + TOKEN_CHUNK_MAX_BLOCKS) as u32) * 8,
            ((10 + TOKEN_CHUNK_MAX_BLOCKS) as u32) * 8 + 1,
            ((10 + TOKEN_CHUNK_MAX_BLOCKS) as u32) * 8 + 2,
            ((10 + TOKEN_CHUNK_MAX_BLOCKS) as u32) * 8 + 3,
        ]
    );
    assert_eq!(live[&5_000], vec![50, 51, 52, 53]);
    assert_eq!(live[&5_001], vec![54, 55, 56, 57]);
    assert_eq!(live[&5_002], vec![60, 61, 62, 63]);
    assert_eq!(live[&5_003], vec![70, 71, 72, 73, 74, 75]);
}

#[test]
fn token_slab_caps_chunk_bytes_routes_oversized_to_overflow_and_reclaims_empty_pools() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let expected =
        |len: usize, seed: u32| -> Vec<u32> { (0..len as u32).map(|i| seed + i).collect() };
    let tokens_of = |view: &SnapshotView, rank: Option<i32>| -> HashMap<i64, Vec<u32>> {
        view[&rank]
            .iter()
            .map(|(_, _, hash, _, tokens)| (*hash, tokens.clone()))
            .collect()
    };
    let custom = |hash: i64, len: usize, seed: u32| KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: hash,
                block_size: 0,
                token_ids: expected(len, seed),
                ..Default::default()
            }],
            parent_block_hash: None,
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            ..Default::default()
        })),
    };

    state.apply(&batch(
        1,
        Some(0),
        vec![custom(1, MAX_SLAB_STRIDE + 1, 100)],
    ));
    state.apply(&batch(2, Some(0), vec![custom(2, 8_192, 5_000)]));
    assert_eq!(state.counts().token_overflow, 2);
    assert!(state.ranks[&Some(0)].tokens.pools.is_empty());
    assert_eq!(state.ranks[&Some(0)].tokens.overflow.len(), 2);

    let cut0 = snapshot_view(state.snapshot());
    let cut0_tokens = tokens_of(&cut0.0, Some(0));
    assert_eq!(cut0_tokens[&1], expected(MAX_SLAB_STRIDE + 1, 100));
    assert_eq!(cut0_tokens[&2], expected(8_192, 5_000));
    let mut copy0 = state.begin_snapshot();
    state.apply(&batch(3, Some(0), vec![removed(&[1, 2], device)]));
    assert!(state.ranks[&Some(0)]
        .tokens
        .overflow
        .iter()
        .all(Option::is_none));
    state.apply(&batch(
        4,
        Some(0),
        vec![custom(3, MAX_SLAB_STRIDE + 2, 9_000)],
    ));
    assert_eq!(state.counts().token_overflow, 3);
    assert_eq!(state.ranks[&Some(0)].tokens.overflow.len(), 2);
    assert!(state.copy_snapshot(&mut copy0, 10).0);
    assert_eq!(snapshot_view(copy0.finish()), cut0);
    let after_reuse = snapshot_view(state.snapshot());
    assert_eq!(
        tokens_of(&after_reuse.0, Some(0))[&3],
        expected(MAX_SLAB_STRIDE + 2, 9_000)
    );

    state.apply(&batch(5, Some(0), vec![custom(10, 1_152, 1)]));
    state.apply(&batch(6, Some(0), vec![custom(11, MAX_SLAB_STRIDE, 2)]));
    assert_eq!(state.counts().token_overflow, 3);
    for pool in &state.ranks[&Some(0)].tokens.pools {
        for chunk in &pool.chunks {
            assert!(chunk.capacity() <= TOKEN_CHUNK_MAX_U32S);
        }
    }

    for w in 1..=MAX_STRIDE_POOLS {
        state.apply(&batch(
            10 + w as u64,
            Some(1),
            vec![custom(100 + w as i64, w, w as u32 * 10)],
        ));
    }
    assert_eq!(state.ranks[&Some(1)].tokens.pools.len(), MAX_STRIDE_POOLS);
    assert_eq!(state.counts().token_overflow, 3);

    state.apply(&batch(
        30,
        Some(1),
        vec![custom(200, MAX_STRIDE_POOLS + 1, 900)],
    ));
    assert_eq!(state.counts().token_overflow, 4);

    let cut1 = snapshot_view(state.snapshot());
    let cut1_tokens = tokens_of(&cut1.0, Some(1));
    assert_eq!(cut1_tokens[&103], expected(3, 30));
    assert_eq!(cut1_tokens[&200], expected(MAX_STRIDE_POOLS + 1, 900));
    let mut copy1 = state.begin_snapshot();
    state.apply(&batch(31, Some(1), vec![removed(&[103], device)]));
    state.apply(&batch(
        32,
        Some(1),
        vec![custom(201, MAX_STRIDE_POOLS + 2, 1_000)],
    ));
    assert_eq!(state.counts().token_overflow, 4);
    assert_eq!(
        state.ranks[&Some(1)].tokens.pools[2].stride,
        MAX_STRIDE_POOLS + 2
    );
    assert!(state.copy_snapshot(&mut copy1, 100).0);
    assert_eq!(snapshot_view(copy1.finish()), cut1);
    let after_reclaim = snapshot_view(state.snapshot());
    assert_eq!(
        tokens_of(&after_reclaim.0, Some(1))[&201],
        expected(MAX_STRIDE_POOLS + 2, 1_000)
    );
}

#[test]
fn stepped_snapshot_caches_one_chunk_version_under_churn() {
    const STRIDE: usize = 64;
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let tokens_for =
        |seed: u32| -> Vec<u32> { (0..STRIDE as u32).map(|i| seed * 128 + i).collect() };
    let store_one = |hash: i64, seed: u32| KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: hash,
                block_size: STRIDE as i32,
                token_ids: tokens_for(seed),
                ..Default::default()
            }],
            parent_block_hash: None,
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            ..Default::default()
        })),
    };
    let mut seq = 1u64;
    for i in 0..64i64 {
        state.apply(&batch(seq, Some(0), vec![store_one(i, i as u32)]));
        seq += 1;
    }
    for i in 0..TOKEN_CHUNK_MAX_BLOCKS as i64 {
        state.apply(&batch(seq, Some(1), vec![store_one(i, 1_000 + i as u32)]));
        seq += 1;
    }
    assert_eq!(state.ranks[&Some(1)].tokens.pools[0].chunks.len(), 1);

    let at_cut = snapshot_view(state.snapshot());
    let chunk_ptr = |state: &LiveState, rank: i32| {
        Arc::as_ptr(&state.ranks[&Some(rank)].tokens.pools[0].chunks[0])
    };
    let mut r0_ptr = chunk_ptr(&state, 0);
    let r1_ptr0 = chunk_ptr(&state, 1);
    let mut copy = state.begin_snapshot();

    let mut r1_ptr1 = r1_ptr0;
    for i in 0..512i64 {
        state.apply(&batch(
            seq,
            Some(1),
            vec![
                removed(&[i], device),
                store_one(10_000 + i, 10_000 + i as u32),
            ],
        ));
        seq += 1;
        let ptr = chunk_ptr(&state, 1);
        if i == 0 {
            assert_ne!(ptr, r1_ptr0);
            r1_ptr1 = ptr;
        } else {
            assert_eq!(ptr, r1_ptr1);
        }
    }

    assert!(!state.copy_snapshot(&mut copy, 16).0);
    let (mut r0_copies, mut r0_i, mut r1_i) = (0usize, 0i64, 0i64);
    loop {
        if r0_i < 32 {
            state.apply(&batch(
                seq,
                Some(0),
                vec![
                    removed(&[32 + r0_i], device),
                    store_one(20_000 + r0_i, 20_000 + r0_i as u32),
                ],
            ));
            seq += 1;
            let ptr = chunk_ptr(&state, 0);
            if ptr != r0_ptr {
                r0_copies += 1;
                r0_ptr = ptr;
            }
            r0_i += 1;
        }
        if r1_i < 256 {
            state.apply(&batch(
                seq,
                Some(1),
                vec![
                    removed(&[768 + r1_i], device),
                    store_one(30_000 + r1_i, 30_000 + r1_i as u32),
                ],
            ));
            seq += 1;
            assert_eq!(chunk_ptr(&state, 1), r1_ptr1);
            r1_i += 1;
        }
        if state.copy_snapshot(&mut copy, 32).0 {
            break;
        }
    }
    assert_eq!(r0_copies, 1);

    let snap = copy.finish();
    for (rank, entries) in &snap.ranks {
        let distinct: HashSet<*const Vec<u32>> = entries
            .iter()
            .filter_map(|e| e.block.tokens.0.as_ref().map(Arc::as_ptr))
            .collect();
        assert_eq!(distinct.len(), 1, "rank {rank:?} retained multiple chunks");
    }
    assert_eq!(snapshot_view(snap), at_cut);
    let live = snapshot_view(state.snapshot()).0;
    let r1_live: HashMap<i64, Vec<u32>> = live[&Some(1)]
        .iter()
        .map(|(_, _, h, _, t)| (*h, t.clone()))
        .collect();
    assert_eq!(r1_live[&10_000], tokens_for(10_000));
    assert_eq!(r1_live[&30_000], tokens_for(30_000));
}

#[test]
fn snapshot_sizing_preserves_cuts_across_copies_and_doubling() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let big = |hash: i64, fill: u32| KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: hash,
                block_size: 70_000,
                token_ids: vec![fill; 70_000],
                ..Default::default()
            }],
            parent_block_hash: None,
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            ..Default::default()
        })),
    };
    let mut seq = 1u64;
    for _ in 0..COPIES_CAP {
        state.apply(&batch(seq, Some(0), vec![big(10, 16_384)]));
        seq += 1;
    }
    for _ in 0..2 {
        state.apply(&batch(seq, Some(0), vec![big(11, 20_000)]));
        seq += 1;
    }

    let direct_cuts = |units: &[Arc<LiveBlock>], max_blocks: usize, max_bytes: usize| {
        let mut cuts = Vec::new();
        let (mut start, mut bytes) = (0, 0usize);
        for (at, unit) in units.iter().enumerate() {
            let entry = unit.entry_len();
            if at > start && (at - start >= max_blocks || bytes + entry > max_bytes) {
                cuts.push((0usize, start, at));
                start = at;
                bytes = 0;
            }
            bytes += entry;
        }
        if start < units.len() {
            cuts.push((0usize, start, units.len()));
        }
        cuts
    };

    let chunks = SnapshotChunks::at(state.snapshot(), 100, 1.0, 0);
    let units = &chunks.ranks[0].1;
    let copies = COPIES_CAP as usize;
    assert_eq!(units.len(), copies + 2);
    assert!(units[..copies].iter().all(|u| Arc::ptr_eq(u, &units[0])));
    assert!(Arc::ptr_eq(&units[copies], &units[copies + 1]));
    assert!(!Arc::ptr_eq(&units[0], &units[copies]));
    let expected = direct_cuts(units, CHUNK_BLOCKS, CHUNK_BYTES);
    assert!(expected.len() >= 3);
    assert_eq!(chunks.cuts, expected);

    let doubled = SnapshotChunks::at(state.snapshot(), 1, 1.0, 0);
    assert_eq!(
        doubled.cuts,
        direct_cuts(&doubled.ranks[0].1, CHUNK_BLOCKS * 2, CHUNK_BYTES * 2)
    );
    assert_eq!(doubled.cuts.len(), 2);
}

#[test]
fn drained_stride_pool_releases_chunks_and_free_list_on_zero_live() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let store_one = |hash: i64, stride: usize, seed: u32| KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: hash,
                block_size: 0,
                token_ids: (0..stride as u32).map(|i| seed + i).collect(),
                ..Default::default()
            }],
            parent_block_hash: None,
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            ..Default::default()
        })),
    };
    let count = TOKEN_CHUNK_MAX_BLOCKS + 5;
    let mut seq = 1u64;
    for i in 0..count as i64 {
        state.apply(&batch(seq, Some(0), vec![store_one(i, 16, i as u32 * 32)]));
        seq += 1;
    }
    for i in 0..2i64 {
        state.apply(&batch(
            seq,
            Some(0),
            vec![store_one(10_000 + i, 32, 90_000 + i as u32 * 64)],
        ));
        seq += 1;
    }
    let pools = &state.ranks[&Some(0)].tokens.pools;
    assert_eq!(pools[0].chunks.len(), 2);
    assert_eq!(pools[0].live, count);
    assert_eq!(pools[1].live, 2);

    let snap = state.snapshot();
    let at_cut = snapshot_view(state.snapshot());
    let mut copy = state.begin_snapshot();
    assert!(!state.copy_snapshot(&mut copy, 16).0);

    let all_but_last: Vec<i64> = (0..(count - 1) as i64).collect();
    state.apply(&batch(seq, Some(0), vec![removed(&all_but_last, device)]));
    seq += 1;
    let p0 = &state.ranks[&Some(0)].tokens.pools[0];
    assert_eq!(p0.live, 1);
    assert_eq!(p0.chunks.len(), 2);
    assert_eq!(p0.free.len(), count - 1);

    state.apply(&batch(
        seq,
        Some(0),
        vec![removed(&[(count - 1) as i64], device)],
    ));
    seq += 1;
    let pools = &state.ranks[&Some(0)].tokens.pools;
    assert_eq!(pools[0].live, 0);
    assert!(pools[0].chunks.is_empty());
    assert_eq!(pools[0].chunks.capacity(), 0);
    assert!(pools[0].free.is_empty());
    assert_eq!(pools[0].free.capacity(), 0);
    assert_eq!(pools[1].live, 2);
    assert_eq!(pools[1].chunks.len(), 1);

    assert!(state.copy_snapshot(&mut copy, count + 16).0);
    assert_eq!(snapshot_view(snap), at_cut);
    assert_eq!(snapshot_view(copy.finish()), at_cut);

    state.apply(&batch(seq, Some(0), vec![store_one(20_000, 16, 555)]));
    seq += 1;
    let p0 = &state.ranks[&Some(0)].tokens.pools[0];
    assert_eq!(p0.live, 1);
    assert_eq!(p0.chunks.len(), 1);
    let after = snapshot_view(state.snapshot()).0;
    let entry = after[&Some(0)]
        .iter()
        .find(|(_, _, h, _, _)| *h == 20_000)
        .unwrap();
    assert_eq!(entry.4, (0..16u32).map(|i| 555 + i).collect::<Vec<_>>());

    state.apply(&batch(seq, Some(0), vec![removed(&[20_000], device)]));
    let p0 = &state.ranks[&Some(0)].tokens.pools[0];
    assert_eq!(p0.live, 0);
    assert!(p0.chunks.is_empty());
    assert!(p0.free.is_empty());
}

#[test]
fn entry_len_matches_protobuf_encoded_len_for_every_field() {
    let cases = [
        KvBlock::default(),
        KvBlock {
            block_hash: 0,
            token_ids: vec![0, 127, 128, 16_384, u32::MAX],
            block_size: 0,
            lora_id: Some(0),
            cache_level: Some(0),
            extra_keys: Vec::new(),
        },
        KvBlock {
            block_hash: -1,
            token_ids: vec![42],
            block_size: -16,
            lora_id: Some(-7),
            cache_level: Some(-2),
            extra_keys: vec![
                common::KvBlockExtraKey {
                    key: Some(common::kv_block_extra_key::Key::Text("salt".to_string())),
                },
                common::KvBlockExtraKey {
                    key: Some(common::kv_block_extra_key::Key::Number(99)),
                },
            ],
        },
    ];
    let tail = Arc::new(StoredTail::default());
    for proto in &cases {
        let mut flags = 0u8;
        if proto.cache_level.is_some() {
            flags |= FLAG_HAS_CACHE_LEVEL;
        }
        let extras = if proto.lora_id.is_some() || !proto.extra_keys.is_empty() {
            Some(Arc::new(LiveBlockExtras {
                lora_id: proto.lora_id,
                extra_keys: proto.extra_keys.clone().into_boxed_slice(),
            }))
        } else {
            None
        };
        let tokens = if proto.token_ids.is_empty() {
            TokenSlice::default()
        } else {
            TokenSlice(
                Some(Arc::new(proto.token_ids.clone())),
                0,
                proto.token_ids.len() as u32,
            )
        };
        let block = LiveBlock {
            slot: SlotBlock {
                hash: proto.block_hash,
                parent: 0,
                order: 1,
                tail: Arc::clone(&tail),
                extras,
                tier: KvCacheTier::Device as i32,
                lane: MAIN_LANE,
                block_size: proto.block_size,
                cache_level: proto.cache_level.unwrap_or(0),
                token_slot: 0,
                token_pool: TOKEN_POOL_EMPTY,
                flags,
                copies: 1,
            },
            tokens,
        };
        let raw = proto.encoded_len();
        let expected = 1 + varint_len(raw as u64) + raw;
        assert_eq!(block.entry_len(), expected);
    }
}

#[test]
fn chunk_mut_preserves_target_capacity_on_copy_on_write() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    state.apply(&batch(1, Some(0), vec![stored(None, &[1], device)]));
    let pool = &state.ranks[&Some(0)].tokens.pools[0];
    let expected_cap = (1usize << pool.shift) * pool.stride;
    assert_eq!(pool.chunks[0].len(), 4);
    assert!(pool.chunks[0].capacity() >= expected_cap);

    let snap = state.snapshot();
    assert_eq!(
        Arc::strong_count(&state.ranks[&Some(0)].tokens.pools[0].chunks[0]),
        2
    );
    state.apply(&batch(2, Some(0), vec![stored(Some(1), &[2], device)]));

    let live_chunk = &state.ranks[&Some(0)].tokens.pools[0].chunks[0];
    assert_eq!(live_chunk.len(), 8);
    assert!(
        live_chunk.capacity() >= expected_cap,
        "CoW chunk capacity {} fell below target {}",
        live_chunk.capacity(),
        expected_cap
    );
    assert_eq!(snap.ranks[0].1[0].block.tokens.to_vec(), block(1).token_ids);
}

#[test]
fn store_preserves_extra_keys_without_lora_and_omits_empty_extras() {
    let device = KvCacheTier::Device;
    let extra = vec![
        common::KvBlockExtraKey {
            key: Some(common::kv_block_extra_key::Key::Text("salt".to_string())),
        },
        common::KvBlockExtraKey {
            key: Some(common::kv_block_extra_key::Key::Number(42)),
        },
    ];
    let mut with_extra = block(10);
    with_extra.extra_keys = extra.clone();
    let plain = block(11);
    let event = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![with_extra, plain],
            parent_block_hash: None,
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            ..Default::default()
        })),
    };
    let mut state = LiveState::new();
    state.apply(&batch(1, Some(0), vec![event]));

    let rank = &state.ranks[&Some(0)];
    let extra_slot = rank.get((device as i32, MAIN_LANE, 10)).unwrap();
    let stored_extras = extra_slot.extras.as_ref().expect("extra_keys kept");
    assert_eq!(stored_extras.lora_id, None);
    assert_eq!(stored_extras.extra_keys.as_ref(), extra.as_slice());
    assert!(rank
        .get((device as i32, MAIN_LANE, 11))
        .unwrap()
        .extras
        .is_none());

    let chunks = chunks_of(&state, 1);
    let replayed: Vec<&KvBlock> = chunks
        .iter()
        .flat_map(|c| &c.events)
        .filter_map(|e| match &e.data {
            Some(kv_cache_event::Data::Stored(s)) => Some(&s.blocks),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0].block_hash, 10);
    assert_eq!(replayed[0].lora_id, None);
    assert_eq!(replayed[0].extra_keys, extra);
    assert_eq!(replayed[1].block_hash, 11);
    assert!(replayed[1].extra_keys.is_empty());
}

#[test]
fn remove_increments_removed_count_across_copies_and_skips_unknown() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    state.apply(&batch(1, Some(0), vec![stored(None, &[1, 2], device)]));
    state.apply(&batch(2, Some(0), vec![stored(None, &[1], device)]));
    assert_eq!(state.counts().removed, 0);

    state.apply(&batch(3, Some(0), vec![removed(&[1], device)]));
    assert_eq!(state.counts().removed, 1);
    assert_eq!(state.counts().removed_unknown, 0);

    state.apply(&batch(4, Some(0), vec![removed(&[1, 99, 2], device)]));
    assert_eq!(state.counts().removed, 3);
    assert_eq!(state.counts().removed_unknown, 1);
    assert_eq!(state.blocks(), 0);
}

#[test]
fn a_populated_snapshot_emits_chunks_for_all_empty_cut_ranks() {
    let mut state = LiveState::new();
    state.apply(&batch(
        11,
        Some(0),
        vec![stored(None, &[100], KvCacheTier::Device)],
    ));
    let cuts = BTreeMap::from([
        (
            Some(0),
            RankCut {
                through: 11,
                unknown_before: 0,
            },
        ),
        (
            Some(1),
            RankCut {
                through: 1_036,
                unknown_before: 1_025,
            },
        ),
        (
            Some(2),
            RankCut {
                through: 5,
                unknown_before: 0,
            },
        ),
    ]);
    let chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::new(state.snapshot(), &cuts, 2.0).collect();
    assert_eq!(chunks.len(), 3);
    assert_eq!(
        (
            chunks[0].dp_rank,
            chunks[0].sequence_number,
            chunks[0].snapshot
        ),
        (
            Some(0),
            11,
            Some(common::KvSnapshotChunk {
                index: 0,
                count: 3,
                blocks: 1,
                unknown_before: 0,
            }),
        )
    );
    assert_eq!(
        (
            chunks[1].dp_rank,
            chunks[1].sequence_number,
            chunks[1].events.len(),
            chunks[1].snapshot
        ),
        (
            Some(1),
            1_036,
            0,
            Some(common::KvSnapshotChunk {
                index: 1,
                count: 3,
                blocks: 1,
                unknown_before: 1_025,
            }),
        )
    );
    assert_eq!(
        (
            chunks[2].dp_rank,
            chunks[2].sequence_number,
            chunks[2].events.len(),
            chunks[2].snapshot
        ),
        (
            Some(2),
            5,
            0,
            Some(common::KvSnapshotChunk {
                index: 2,
                count: 3,
                blocks: 1,
                unknown_before: 0,
            }),
        )
    );
    let at_chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::at(state.snapshot(), 11, 2.0, 5).collect();
    assert_eq!(at_chunks.len(), 1);
    assert_eq!(at_chunks[0].dp_rank, Some(0));
}

#[test]
fn an_empty_multi_rank_snapshot_emits_chunks_for_whole_and_partial_ranks() {
    let cuts = BTreeMap::from([
        (
            Some(0),
            RankCut {
                through: 10,
                unknown_before: 0,
            },
        ),
        (
            Some(1),
            RankCut {
                through: 1_036,
                unknown_before: 1_025,
            },
        ),
    ]);
    let chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::new(LiveState::new().snapshot(), &cuts, 2.0).collect();
    assert_eq!(chunks.len(), 2);
    assert_eq!(
        (
            chunks[0].dp_rank,
            chunks[0].sequence_number,
            chunks[0].events.len(),
            chunks[0].snapshot,
        ),
        (
            Some(0),
            10,
            1,
            Some(common::KvSnapshotChunk {
                index: 0,
                count: 2,
                blocks: 0,
                unknown_before: 0,
            }),
        )
    );
    assert!(matches!(
        chunks[0].events[0].data,
        Some(kv_cache_event::Data::Cleared(_))
    ));
    assert_eq!(
        (
            chunks[1].dp_rank,
            chunks[1].sequence_number,
            chunks[1].events.len(),
            chunks[1].snapshot,
        ),
        (
            Some(1),
            1_036,
            0,
            Some(common::KvSnapshotChunk {
                index: 1,
                count: 2,
                blocks: 0,
                unknown_before: 1_025,
            }),
        )
    );

    let fallback: Vec<common::KvEventBatch> =
        SnapshotChunks::new(LiveState::new().snapshot(), &BTreeMap::new(), 2.0).collect();
    assert_eq!(fallback.len(), 1);
    assert_eq!(
        (
            fallback[0].dp_rank,
            fallback[0].sequence_number,
            fallback[0].events.len(),
            fallback[0].snapshot,
        ),
        (
            None,
            0,
            1,
            Some(common::KvSnapshotChunk {
                index: 0,
                count: 1,
                blocks: 0,
                unknown_before: 0,
            }),
        )
    );
}

#[test]
fn sole_window_signal_stamps_different_group_fallback_blocks_in_snapshot() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let mut window_g1 = stored(None, &[9], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut window_g1.data {
        s.group_idx = Some(1);
        s.kv_cache_spec_kind = Some("sliding_window".to_string());
        s.kv_cache_spec_sliding_window = Some(128);
    }
    let mut kindless_g2 = stored(None, &[1], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut kindless_g2.data {
        s.group_idx = Some(2);
        s.kv_cache_spec_kind = None;
    }

    state.apply(&batch(1, Some(0), vec![window_g1]));
    state.clear_rank(Some(0));
    state.apply(&batch(2, Some(0), vec![kindless_g2]));

    let direct: Vec<_> = SnapshotChunks::at(state.snapshot(), 2, 2.0, 1_025).collect();
    let mut copy = state.begin_snapshot();
    let _ = state.copy_snapshot(&mut copy, 1);
    let mut real_main = stored(None, &[2], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut real_main.data {
        s.group_idx = Some(0);
        s.kv_cache_spec_kind = Some("full_attention".to_string());
    }
    state.apply(&batch(3, Some(0), vec![real_main]));
    while !state.copy_snapshot(&mut copy, 10).0 {}
    let stepped: Vec<_> = SnapshotChunks::at(copy.finish(), 2, 2.0, 1_025).collect();

    for chunks in [&direct, &stepped] {
        let block = chunks
            .iter()
            .flat_map(|c| &c.events)
            .find_map(|ev| match &ev.data {
                Some(kv_cache_event::Data::Stored(s))
                    if s.blocks.iter().any(|b| b.block_hash == 1) =>
                {
                    Some(s)
                }
                _ => None,
            })
            .expect("hash 1 replayed");
        assert_eq!(block.group_idx, Some(1));
        assert_eq!(block.kv_cache_spec_kind.as_deref(), Some("sliding_window"));
        assert_eq!(block.kv_cache_spec_sliding_window, Some(128));
    }
}

#[test]
fn multi_rank_snapshot_keeps_hybrid_stripping_and_window_signal_stamping_per_rank() {
    use rustc_hash::FxHashSet;

    use crate::kv_wire::{names_main, MAIN_ATTENTION_KINDS};

    let device = KvCacheTier::Device;
    let mut state = LiveState::new();

    // Rank 0 advertises main (plus its own hybrid non-main group 1 and kind-less group-1 fallback).
    let mut rank0_kindless_g1 = stored(None, &[50], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut rank0_kindless_g1.data {
        s.group_idx = Some(1);
        s.kv_cache_spec_kind = None;
    }
    let mut rank0_main = stored(None, &[100], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut rank0_main.data {
        s.group_idx = Some(0);
        s.kv_cache_spec_kind = Some("full_attention".to_string());
    }
    state.apply(&batch(1, Some(0), vec![rank0_kindless_g1, rank0_main]));
    state.apply(&batch(
        2,
        Some(0),
        vec![group_stored(1, "sliding_window", Some(64), &[90])],
    ));

    // Rank 1 stays window-only: kind-less groups 1 and 2 on main lane, then window group 1 stored and evicted.
    let mut rank1_kindless_g1 = stored(None, &[1], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut rank1_kindless_g1.data {
        s.group_idx = Some(1);
        s.kv_cache_spec_kind = None;
    }
    let mut rank1_kindless_g2 = stored(None, &[2], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut rank1_kindless_g2.data {
        s.group_idx = Some(2);
        s.kv_cache_spec_kind = None;
    }
    let mut rank1_window_g1 = stored(None, &[9], device);
    if let Some(kv_cache_event::Data::Stored(s)) = &mut rank1_window_g1.data {
        s.group_idx = Some(1);
        s.kv_cache_spec_kind = Some("sliding_window".to_string());
        s.kv_cache_spec_sliding_window = Some(128);
    }
    let mut rank1_remove_g1 = removed(&[9], device);
    if let Some(kv_cache_event::Data::Removed(r)) = &mut rank1_remove_g1.data {
        r.group_idx = Some(1);
    }

    state.apply(&batch(
        1,
        Some(1),
        vec![rank1_kindless_g1, rank1_kindless_g2],
    ));
    state.apply(&batch(2, Some(1), vec![rank1_window_g1]));
    state.apply(&batch(3, Some(1), vec![rank1_remove_g1]));

    let direct: Vec<_> = SnapshotChunks::at(state.snapshot(), 3, 3.0, 0).collect();
    let mut copy = state.begin_snapshot();
    while !state.copy_snapshot(&mut copy, 1).0 {}
    let stepped: Vec<_> = SnapshotChunks::at(copy.finish(), 3, 3.0, 0).collect();

    for chunks in [&direct, &stepped] {
        // Rank 0's hybrid fallback still strips group_idx so it replays on main.
        let r0_fallback = chunks
            .iter()
            .filter(|c| c.dp_rank == Some(0))
            .flat_map(|c| &c.events)
            .find_map(|ev| match &ev.data {
                Some(kv_cache_event::Data::Stored(s))
                    if s.blocks.iter().any(|b| b.block_hash == 50) =>
                {
                    Some(s)
                }
                _ => None,
            })
            .expect("rank 0 fallback hash 50");
        assert_eq!(r0_fallback.group_idx, None);

        // Rank 1's snapshot chunks must stamp BOTH hash 1 and hash 2 with group 1's window signal
        // and never strip hash 1 into an ungrouped main store.
        let rank1_chunks: Vec<_> = chunks.iter().filter(|c| c.dp_rank == Some(1)).collect();
        assert!(!rank1_chunks.is_empty());
        for hash in [1i64, 2] {
            let s = rank1_chunks
                .iter()
                .flat_map(|c| &c.events)
                .find_map(|ev| match &ev.data {
                    Some(kv_cache_event::Data::Stored(s))
                        if s.blocks.iter().any(|b| b.block_hash == hash) =>
                    {
                        Some(s)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("rank 1 hash {hash} missing"));
            assert_eq!(
                s.group_idx,
                Some(1),
                "rank 1 hash {hash} must keep group 1 window signal"
            );
            assert_eq!(s.kv_cache_spec_kind.as_deref(), Some("sliding_window"));
            assert_eq!(s.kv_cache_spec_sliding_window, Some(128));
        }

        // Gateway admission on rank 1's snapshot must keep main_shown = false and admit both 1 and 2 as main hits.
        let mut main_shown = false;
        let mut main_signal_groups: Vec<u32> = Vec::new();
        let mut non_main_groups: FxHashSet<u32> = FxHashSet::default();
        let mut main_hits: FxHashSet<i64> = FxHashSet::default();
        for chunk in &rank1_chunks {
            for ev in &chunk.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    if names_main(s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                        main_shown = true;
                    }
                }
            }
            for ev in &chunk.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    if let (Some(kind), Some(g)) = (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                        if !MAIN_ATTENTION_KINDS.contains(&kind) {
                            let tokenful = !s.blocks.is_empty()
                                && s.blocks.iter().all(|b| !b.token_ids.is_empty());
                            if main_shown || !tokenful {
                                non_main_groups.insert(g);
                            } else if !main_signal_groups.contains(&g) {
                                main_signal_groups.push(g);
                            }
                        }
                    }
                }
            }
            for ev in &chunk.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    let tokenful =
                        !s.blocks.is_empty() && s.blocks.iter().all(|b| !b.token_ids.is_empty());
                    let is_main = match (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                        (Some(kind), _) if MAIN_ATTENTION_KINDS.contains(&kind) => true,
                        (Some(_), Some(_)) => tokenful && !main_shown,
                        (Some(_), None) => false,
                        (None, Some(g)) => {
                            main_signal_groups.contains(&g) || !non_main_groups.contains(&g)
                        }
                        (None, None) => true,
                    };
                    if is_main && tokenful {
                        for b in &s.blocks {
                            main_hits.insert(b.block_hash);
                        }
                    }
                }
            }
        }
        assert!(!main_shown, "rank 1 must remain window-only");
        assert_eq!(main_signal_groups, vec![1]);
        assert!(non_main_groups.is_empty());
        assert_eq!(main_hits, FxHashSet::from_iter([1, 2]));
    }
}

#[test]
fn stored_tail_encoded_len_matches_protobuf_for_every_field() {
    let tails = [
        StoredTail::default(),
        StoredTail {
            tier: Some(KvCacheTier::Host as i32),
            medium: Some("GPU".to_string()),
            group_idx: Some(3),
            kv_cache_spec_kind: Some("sliding_window".to_string()),
            kv_cache_spec_sliding_window: Some(128),
            locality: Some(1),
            ownership: Some("engine".to_string()),
            session_id: Some("session-123".to_string()),
            lora_name: Some("adapter-a".to_string()),
            cache_salt: Some("s".repeat(300)),
            group_mask: Some(0x1_0001),
        },
        StoredTail {
            tier: Some(-1),
            medium: Some(String::new()),
            group_idx: Some(0),
            kv_cache_spec_kind: Some(String::new()),
            kv_cache_spec_sliding_window: Some(0),
            locality: Some(-2),
            ownership: Some(String::new()),
            session_id: Some(String::new()),
            lora_name: Some(String::new()),
            cache_salt: Some(String::new()),
            group_mask: Some(0),
        },
    ];
    for tail in &tails {
        let proto = KvBlocksStored {
            tier: tail.tier,
            medium: tail.medium.clone(),
            group_idx: tail.group_idx,
            kv_cache_spec_kind: tail.kv_cache_spec_kind.clone(),
            kv_cache_spec_sliding_window: tail.kv_cache_spec_sliding_window,
            locality: tail.locality,
            ownership: tail.ownership.clone(),
            session_id: tail.session_id.clone(),
            lora_name: tail.lora_name.clone(),
            cache_salt: tail.cache_salt.clone(),
            group_mask: tail.group_mask,
            ..Default::default()
        };
        assert_eq!(tail.encoded_len(), proto.encoded_len());
    }
}

#[test]
fn residual_window_block_is_emitted_hash_only_after_main_group_was_shown() {
    let device = KvCacheTier::Device;
    let mut state = LiveState::new();
    let window_store = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: 10,
                token_ids: vec![1, 2, 3, 4],
                block_size: 4,
                ..Default::default()
            }],
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            group_idx: Some(1),
            kv_cache_spec_kind: Some("sliding_window".to_string()),
            kv_cache_spec_sliding_window: Some(128),
            ..Default::default()
        })),
    };
    let tokenless_main = KvCacheEvent {
        event_id: 2,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: 19,
                token_ids: Vec::new(),
                block_size: 4,
                ..Default::default()
            }],
            tier: Some(device as i32),
            medium: Some("GPU".to_string()),
            group_idx: Some(0),
            kv_cache_spec_kind: Some("full_attention".to_string()),
            ..Default::default()
        })),
    };
    let main_store = stored(None, &[20], device);

    state.apply(&batch(0, Some(0), vec![window_store]));
    state.apply(&batch(1, Some(0), vec![tokenless_main]));
    let before_main = chunks_of(&state, 1);
    let before_tokens: Vec<&[u32]> = before_main
        .iter()
        .flat_map(|c| &c.events)
        .filter_map(|e| match &e.data {
            Some(kv_cache_event::Data::Stored(s)) if s.group_idx == Some(1) => {
                Some(s.blocks[0].token_ids.as_slice())
            }
            _ => None,
        })
        .collect();
    assert_eq!(before_tokens, vec![&[1u32, 2, 3, 4][..]]);

    state.apply(&batch(2, Some(0), vec![removed(&[19], device)]));
    state.apply(&batch(3, Some(0), vec![main_store]));
    state.apply(&batch(4, Some(0), vec![removed(&[20], device)]));

    let mut copy = state.begin_snapshot();
    while !state.copy_snapshot(&mut copy, 1).0 {}
    for snap in [state.snapshot(), copy.finish()] {
        let chunks: Vec<_> = SnapshotChunks::at(snap, 3, 2.0, 0).collect();
        let stored_events: Vec<&KvBlocksStored> = chunks
            .iter()
            .flat_map(|c| &c.events)
            .filter_map(|e| match &e.data {
                Some(kv_cache_event::Data::Stored(s)) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(stored_events.len(), 1);
        assert_eq!(stored_events[0].group_idx, Some(1));
        assert_eq!(
            stored_events[0].kv_cache_spec_kind.as_deref(),
            Some("sliding_window")
        );
        assert_eq!(stored_events[0].blocks.len(), 1);
        assert_eq!(stored_events[0].blocks[0].block_hash, 10);
        assert!(stored_events[0].blocks[0].token_ids.is_empty());

        let mut flat = chunks[0].clone();
        crate::kv_history::project_batch_prehashed(&mut flat);
        let Some(kv_cache_event::Data::Stored(fs)) = &flat.events[1].data else {
            panic!("expected flat stored");
        };
        assert_eq!(fs.block_hashes, vec![10]);
        assert!(fs.content_hashes.is_empty());
    }
}

#[test]
fn live_state_preserves_width_filter_decisions_until_clear_or_main_restart() {
    let make = |hash: i64, width: i32, tier: KvCacheTier, group: Option<(u32, &str)>, tok: bool| {
        KvCacheEvent {
            event_id: hash as u64,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: hash,
                    token_ids: if tok {
                        (0..width.max(1) as u32).collect()
                    } else {
                        Vec::new()
                    },
                    block_size: width,
                    ..Default::default()
                }],
                tier: Some(tier as i32),
                medium: Some("GPU".to_string()),
                group_idx: group.map(|(g, _)| g),
                kv_cache_spec_kind: group.map(|(_, k)| k.to_string()),
                ..Default::default()
            })),
        }
    };

    let mut state = LiveState::new();
    state.apply(&batch(
        1,
        Some(0),
        vec![make(10, 32, KvCacheTier::Device, None, true)],
    ));
    state.apply(&batch(
        2,
        Some(0),
        vec![
            make(11, 4, KvCacheTier::Device, None, true),
            make(12, 4, KvCacheTier::Host, None, true),
            make(13, 4, KvCacheTier::Disk, None, true),
            make(
                14,
                4,
                KvCacheTier::Device,
                Some((1, "sliding_window")),
                false,
            ),
            make(15, 4, KvCacheTier::Device, None, false),
            make(19, 32, KvCacheTier::Device, None, true),
            make(20, 0, KvCacheTier::Device, None, true),
        ],
    ));
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 10), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 11), 0);
    assert_eq!(state.copies(Some(0), KvCacheTier::Host, 12), 0);
    assert_eq!(state.copies(Some(0), KvCacheTier::Disk, 13), 1);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 14), 0);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 15), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 19), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 20), 1);

    state.apply(&batch(
        3,
        Some(0),
        vec![removed(&[10, 15, 19, 20], KvCacheTier::Device)],
    ));
    state.apply(&batch(
        4,
        Some(0),
        vec![make(16, 4, KvCacheTier::Device, None, true)],
    ));
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 16), 0);

    state.apply(&batch(5, Some(0), vec![cleared()]));
    state.apply(&batch(
        6,
        Some(0),
        vec![make(17, 4, KvCacheTier::Device, None, true)],
    ));
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 17), 1);
    state.apply(&batch(
        7,
        Some(0),
        vec![make(18, 32, KvCacheTier::Device, None, true)],
    ));
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 18), 1);

    let mut win = LiveState::new();
    win.apply(&batch(
        1,
        Some(0),
        vec![make(
            1,
            32,
            KvCacheTier::Device,
            Some((1, "sliding_window")),
            true,
        )],
    ));
    win.apply(&batch(
        2,
        Some(0),
        vec![make(
            2,
            4,
            KvCacheTier::Device,
            Some((1, "sliding_window")),
            true,
        )],
    ));
    assert_eq!(win.group_copies(Some(0), KvCacheTier::Device, 1, 1), 1);
    assert_eq!(win.group_copies(Some(0), KvCacheTier::Device, 1, 2), 0);
    win.apply(&batch(
        3,
        Some(0),
        vec![make(
            3,
            16,
            KvCacheTier::Device,
            Some((0, "full_attention")),
            true,
        )],
    ));
    assert_eq!(win.copies(Some(0), KvCacheTier::Device, 3), 1);
    win.apply(&batch(
        4,
        Some(0),
        vec![make(
            4,
            8,
            KvCacheTier::Device,
            Some((0, "full_attention")),
            true,
        )],
    ));
    assert_eq!(win.copies(Some(0), KvCacheTier::Device, 4), 0);

    let mut tokless_first = LiveState::new();
    tokless_first.apply(&batch(
        1,
        Some(2),
        vec![make(100, 32, KvCacheTier::Device, None, false)],
    ));
    tokless_first.apply(&batch(
        2,
        Some(2),
        vec![make(101, 4, KvCacheTier::Device, None, true)],
    ));
    assert_eq!(tokless_first.copies(Some(2), KvCacheTier::Device, 101), 1);
}

#[test]
fn short_history_large_salt_rebalances_within_64mib_for_both_wire_formats() {
    use smg_grpc_client::KV_EVENT_MAX_DECODING_MESSAGE_SIZE;

    let salt = "a".repeat(8_064);
    let mut state = LiveState::new();
    let blocks: Vec<KvBlock> = (0..8_192i64)
        .map(|i| KvBlock {
            block_hash: i,
            token_ids: vec![1, 2, 3, 4],
            block_size: 4,
            ..Default::default()
        })
        .collect();
    let event = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks,
            tier: Some(KvCacheTier::Device as i32),
            medium: Some("GPU".to_string()),
            cache_salt: Some(salt.clone()),
            ..Default::default()
        })),
    };
    state.apply(&batch(0, Some(0), vec![event.clone()]));
    state.apply(&batch(1, Some(0), vec![event]));
    state.apply(&batch(
        0,
        Some(1),
        vec![stored(None, &[1, 2, 3], KvCacheTier::Device)],
    ));

    let cuts = BTreeMap::from([
        (
            Some(0),
            RankCut {
                through: 1,
                unknown_before: 0,
            },
        ),
        (
            Some(1),
            RankCut {
                through: 10,
                unknown_before: 0,
            },
        ),
    ]);
    let chunks: Vec<_> = SnapshotChunks::new(state.snapshot(), &cuts, 2.0).collect();
    let r0: Vec<_> = chunks.iter().filter(|c| c.dp_rank == Some(0)).collect();
    let r1: Vec<_> = chunks.iter().filter(|c| c.dp_rank == Some(1)).collect();
    assert_eq!(r0.len(), 2);
    assert_eq!(r1.len(), 1);
    assert_eq!(
        r0.iter().map(|c| c.sequence_number).collect::<Vec<_>>(),
        vec![0, 1]
    );

    let mut legacy_blocks = 0usize;
    let mut flat_blocks = 0usize;
    for (idx, chunk) in r0.iter().enumerate() {
        let leg = chunk.encode_to_vec();
        assert!(
            leg.len() <= KV_EVENT_MAX_DECODING_MESSAGE_SIZE,
            "legacy chunk {idx} is {} B (limit {})",
            leg.len(),
            KV_EVENT_MAX_DECODING_MESSAGE_SIZE
        );
        let decoded_leg = common::KvEventBatch::decode(leg.as_slice()).expect("legacy decodes");
        legacy_blocks += decoded_leg
            .events
            .iter()
            .filter_map(|e| match &e.data {
                Some(kv_cache_event::Data::Stored(s)) => Some(s.blocks.len()),
                _ => None,
            })
            .sum::<usize>();

        let mut flat = (*chunk).clone();
        crate::kv_history::project_batch_prehashed(&mut flat);
        let flat_wire = flat.encode_to_vec();
        assert!(
            flat_wire.len() <= KV_EVENT_MAX_DECODING_MESSAGE_SIZE,
            "flat chunk {idx} is {} B (limit {})",
            flat_wire.len(),
            KV_EVENT_MAX_DECODING_MESSAGE_SIZE
        );
        let decoded_flat =
            common::KvEventBatch::decode(flat_wire.as_slice()).expect("flat decodes");
        flat_blocks += decoded_flat
            .events
            .iter()
            .filter_map(|e| match &e.data {
                Some(kv_cache_event::Data::Stored(s)) => Some(s.block_hashes.len()),
                _ => None,
            })
            .sum::<usize>();
    }
    assert_eq!(legacy_blocks, 16_384);
    assert_eq!(flat_blocks, 16_384);
}

#[test]
fn mixed_width_runs_with_large_metadata_stay_within_chunk_budget_for_both_wire_formats() {
    use smg_grpc_client::KV_EVENT_MAX_DECODING_MESSAGE_SIZE;

    let session_id = "s".repeat(32 * 1024);
    let mut state = LiveState::new();
    let mut parent = None;
    for i in 1..=128i64 {
        let width = (i * 2) as i32;
        let token_ids: Vec<u32> = (0..width as u32)
            .map(|t| (i as u32).wrapping_mul(64).wrapping_add(t))
            .collect();
        let event = KvCacheEvent {
            event_id: i as u64,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: i,
                    token_ids,
                    block_size: width,
                    ..Default::default()
                }],
                parent_block_hash: parent,
                tier: Some(KvCacheTier::Device as i32),
                session_id: Some(session_id.clone()),
                ..Default::default()
            })),
        };
        state.apply(&batch(i as u64, Some(0), vec![event]));
        parent = Some(i);
    }

    let chunks = chunks_of(&state, 10_000);
    assert!(chunks.len() > 2);
    let mut flat_emitted = Vec::new();
    for (index, chunk) in chunks.iter().enumerate() {
        let legacy_wire = chunk.encode_to_vec();
        assert!(
            legacy_wire.len() <= CHUNK_BYTES + 64 * 1024,
            "legacy chunk {index} encoded to {} bytes",
            legacy_wire.len()
        );
        assert!(legacy_wire.len() < KV_EVENT_MAX_DECODING_MESSAGE_SIZE);

        let mut flat = chunk.clone();
        crate::kv_history::project_batch_prehashed(&mut flat);
        let flat_wire = flat.encode_to_vec();
        assert!(
            flat_wire.len() <= CHUNK_BYTES + 64 * 1024,
            "flat chunk {index} encoded to {} bytes",
            flat_wire.len()
        );
        assert!(flat_wire.len() < KV_EVENT_MAX_DECODING_MESSAGE_SIZE);

        let decoded = common::KvEventBatch::decode(flat_wire.as_slice()).expect("flat decodes");
        for ev in &decoded.events {
            if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                assert!(s.blocks.is_empty());
                assert_eq!(s.block_hashes.len(), 1);
                assert_eq!(s.content_hashes.len(), 1);
                assert_eq!(s.session_id.as_deref(), Some(session_id.as_str()));
                flat_emitted.push((s.block_hashes[0], s.parent_block_hash, s.block_size));
            }
        }
    }
    assert_eq!(emitted(&chunks).len(), 128);
    assert_eq!(flat_emitted.len(), 128);
    for (idx, &(hash, par, width)) in flat_emitted.iter().enumerate() {
        let expected = idx as i64 + 1;
        assert_eq!(hash, expected);
        assert_eq!(par, (expected > 1).then_some(expected - 1));
        assert_eq!(width, (expected * 2) as u32);
    }

    let mut tiny = LiveState::new();
    let mut par = None;
    let pad = "p".repeat(16 * 1024);
    for i in 1..=256i64 {
        let tokens = if i % 2 == 1 { vec![1u32] } else { Vec::new() };
        let event = KvCacheEvent {
            event_id: i as u64,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: i,
                    token_ids: tokens,
                    block_size: 1,
                    ..Default::default()
                }],
                parent_block_hash: par,
                tier: Some(KvCacheTier::Device as i32),
                session_id: Some(pad.clone()),
                ..Default::default()
            })),
        };
        tiny.apply(&batch(i as u64, Some(0), vec![event]));
        par = Some(i);
    }
    let tiny_chunks = chunks_of(&tiny, 10_000);
    assert!(tiny_chunks.len() > 2);
    let mut tiny_tokenful_flat = 0usize;
    for chunk in &tiny_chunks {
        assert!(chunk.encoded_len() <= CHUNK_BYTES + 64 * 1024);
        let mut flat = chunk.clone();
        crate::kv_history::project_batch_prehashed(&mut flat);
        assert!(flat.encoded_len() <= CHUNK_BYTES + 64 * 1024);
        for ev in &flat.events {
            if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                tiny_tokenful_flat += s.content_hashes.len();
            }
        }
    }
    assert_eq!(tiny_tokenful_flat, 128);

    let mut chained = LiveState::new();
    let big_salt = "z".repeat(400 * 1024);
    let chain_ev = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: (1..=4i64)
                .map(|i| KvBlock {
                    block_hash: i,
                    token_ids: vec![1, 2, 3, 4],
                    block_size: 4,
                    ..Default::default()
                })
                .collect(),
            tier: Some(KvCacheTier::Device as i32),
            cache_salt: Some(big_salt.clone()),
            ..Default::default()
        })),
    };
    chained.apply(&batch(1, Some(0), vec![chain_ev]));
    assert_eq!(chunks_of(&chained, 10).len(), 1);

    let mut cut_run = LiveState::new();
    for i in 1..=4i64 {
        let ev = KvCacheEvent {
            event_id: i as u64,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: i,
                    token_ids: vec![1, 2, 3, 4],
                    block_size: 4,
                    ..Default::default()
                }],
                tier: Some(KvCacheTier::Device as i32),
                cache_salt: Some(big_salt.clone()),
                ..Default::default()
            })),
        };
        cut_run.apply(&batch(i as u64, Some(0), vec![ev]));
    }
    let cut_chunks = chunks_of(&cut_run, 10);
    assert_eq!(cut_chunks.len(), 2);
}
