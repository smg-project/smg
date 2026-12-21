use std::time::Instant;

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

type SnapshotView = BTreeMap<Option<i32>, Vec<(i32, u32, i64, u32)>>;

fn snapshot_view(snapshot: Snapshot) -> (SnapshotView, u64) {
    let ranks = snapshot
        .ranks
        .into_iter()
        .map(|(rank, entries)| {
            let mut view: Vec<_> = entries
                .iter()
                .map(|entry| {
                    let block = &entry.block;
                    (block.tier, block.lane, block.hash, entry.copies)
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
fn mixed_width_runs_with_large_metadata_stay_within_chunk_budget_for_both_wire_formats() {
    use smg_grpc_client::KV_EVENT_MAX_DECODING_MESSAGE_SIZE;

    let session_id = "s".repeat(32 * 1024);
    let mut state = LiveState::new();
    let mut parent = None;
    for i in 1..=CHUNK_BLOCKS as i64 {
        let width = if i % 2 == 1 { 32 } else { 4 };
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
    assert!(
        chunks.len() > 32,
        "expected mixed-width 32 KiB metadata runs to split across many chunks, got {}",
        chunks.len()
    );
    let mut flat_emitted = Vec::new();
    for (index, chunk) in chunks.iter().enumerate() {
        let legacy_wire = chunk.encode_to_vec();
        assert_eq!(legacy_wire.len(), chunk.encoded_len());
        assert!(
            legacy_wire.len() <= CHUNK_BYTES + 64 * 1024,
            "legacy chunk {index} encoded to {} bytes (budget {})",
            legacy_wire.len(),
            CHUNK_BYTES
        );
        assert!(legacy_wire.len() < KV_EVENT_MAX_DECODING_MESSAGE_SIZE);

        let mut flat = chunk.clone();
        crate::kv_history::project_batch_prehashed(&mut flat);
        let flat_wire = flat.encode_to_vec();
        assert_eq!(flat_wire.len(), flat.encoded_len());
        assert!(
            flat_wire.len() <= CHUNK_BYTES + 64 * 1024,
            "flat chunk {index} encoded to {} bytes (budget {})",
            flat_wire.len(),
            CHUNK_BYTES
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

    assert_eq!(emitted(&chunks).len(), CHUNK_BLOCKS);
    assert_eq!(flat_emitted.len(), CHUNK_BLOCKS);
    for (idx, &(hash, par, width)) in flat_emitted.iter().enumerate() {
        let expected = idx as i64 + 1;
        assert_eq!(hash, expected);
        assert_eq!(par, (expected > 1).then_some(expected - 1));
        assert_eq!(width, if expected % 2 == 1 { 32 } else { 4 });
    }

    let mut small_through = LiveState::new();
    let mut par = None;
    for i in 1..=80i64 {
        let width = if i % 2 == 1 { 32 } else { 4 };
        let event = KvCacheEvent {
            event_id: i as u64,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: i,
                    token_ids: vec![1; width as usize],
                    block_size: width,
                    ..Default::default()
                }],
                parent_block_hash: par,
                tier: Some(KvCacheTier::Device as i32),
                session_id: Some(session_id.clone()),
                ..Default::default()
            })),
        };
        small_through.apply(&batch(0, Some(0), vec![event]));
        par = Some(i);
    }
    let stamped = chunks_of(&small_through, 1);
    assert!(stamped.len() <= 2);
    let seqs: Vec<u64> = stamped.iter().map(|c| c.sequence_number).collect();
    assert_eq!(
        seqs,
        if stamped.len() == 1 {
            vec![1]
        } else {
            vec![0, 1]
        }
    );
    assert_eq!(emitted(&stamped).len(), 80);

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
    for (index, chunk) in tiny_chunks.iter().enumerate() {
        assert!(
            chunk.encoded_len() <= CHUNK_BYTES + 64 * 1024,
            "tiny legacy chunk {index} encoded to {} bytes",
            chunk.encoded_len()
        );
        let mut flat = chunk.clone();
        crate::kv_history::project_batch_prehashed(&mut flat);
        assert!(
            flat.encoded_len() <= CHUNK_BYTES + 64 * 1024,
            "tiny flat chunk {index} encoded to {} bytes",
            flat.encoded_len()
        );
    }
}
