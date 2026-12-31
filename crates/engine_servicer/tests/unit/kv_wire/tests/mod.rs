mod bounds;
mod shapes;
mod zero_copy_hashes;

use serde_json::{json, Value};

use super::*;

fn batch_from(value: Value) -> WireBatch {
    let bytes = rmp_serde::to_vec_named(&value).expect("encodes");
    rmp_serde::from_slice(&bytes).expect("decodes")
}

fn normalize_all(batches: Vec<Value>) -> (Vec<common::KvEventBatch>, Normalizer) {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;
    let out = batches
        .into_iter()
        .enumerate()
        .map(|(seq, value)| normalize(&mut normalizer, value, seq as u64, &mut event_id))
        .collect();
    (out, normalizer)
}

fn normalize(
    normalizer: &mut Normalizer,
    value: Value,
    seq: u64,
    event_id: &mut u64,
) -> common::KvEventBatch {
    normalizer.normalize_batch(batch_from(value), seq, event_id)
}

fn one(events: Vec<Value>) -> Value {
    json!([1700000000.5, events, 0])
}

fn store(hashes: &[i64], parent: Option<i64>, tokens: &[u32]) -> Value {
    json!({
        "type": "BlockStored",
        "block_hashes": hashes,
        "parent_block_hash": parent,
        "token_ids": tokens,
        "block_size": 4,
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    })
}

fn remove(hashes: &[i64]) -> Value {
    json!({"type": "BlockRemoved", "block_hashes": hashes, "medium": "GPU", "group_idx": 0})
}

fn with(mut value: Value, key: &str, item: Value) -> Value {
    value[key] = item;
    value
}

fn stored(event: &common::KvCacheEvent) -> &common::KvBlocksStored {
    match event.data {
        Some(kv_cache_event::Data::Stored(ref stored)) => stored,
        ref other => panic!("not a store: {other:?}"),
    }
}

fn removed(event: &common::KvCacheEvent) -> &common::KvBlocksRemoved {
    match event.data {
        Some(kv_cache_event::Data::Removed(ref removed)) => removed,
        ref other => panic!("not a removal: {other:?}"),
    }
}

#[test]
fn hash_identity_folds_like_vllm() {
    let mut digest = [0u8; 32];
    digest[23] = 0xaa;
    digest[24..].copy_from_slice(&0x8000_0000_0000_0001u64.to_be_bytes());
    assert_eq!(low64_big_endian(&digest), 0x8000_0000_0000_0001);
    assert_eq!(low64_big_endian(&[0, 0, 0, 0, 0, 0, 0, 7]), 7);

    let (batches, _) = normalize_all(vec![one(vec![store(
        &[i64::MIN + 1, -3],
        None,
        &[1, 2, 3, 4, 5, 6, 7, 8],
    )])]);
    let blocks = &stored(&batches[0].events[0]).blocks;
    assert_eq!(
        blocks[0].block_hash,
        i64::MIN + 1,
        "a u64 above i64::MAX keeps its bits"
    );
    assert_eq!(
        blocks[1].block_hash, -3,
        "SGLang's signed form passes through"
    );
}

#[test]
fn unknown_and_malformed_events_cost_themselves_not_the_batch() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
        json!({"type": "BlockMigrated", "block_hashes": [1], "destination": "peer"}),
        json!({"type": "BlockStored", "block_hashes": "nope", "token_ids": [1], "block_size": 1}),
        json!({"block_hashes": [1]}),
        json!(["BlockStored", "nope"]),
        remove(&[9]),
    ])]);
    assert_eq!(batches[0].events.len(), 1);
    assert_eq!(removed(&batches[0].events[0]).block_hashes, vec![9]);
    assert_eq!(
        batches[0].events[0].event_id, 5,
        "ids advance for dropped events too"
    );
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::UnknownType), 1);
    assert_eq!(counts.dropped(DropReason::Malformed), 3);
    assert_eq!(counts.forwarded_removed, 1);
}

#[test]
fn wide_tokens_keep_only_the_complete_prefix() {
    let pad = (1_u64 << 61) + 57;
    let mut event = store(&[10, 11, 12], None, &[]);
    event["token_ids"] = json!([1, 2, 3, u32::MAX, 5, pad, pad, 8, 9, 10, 11, 12]);
    event["extra_keys"] = json!([["tenant"], null, null]);
    let (batches, normalizer) = normalize_all(vec![one(vec![
        event,
        json!(["BlockStored", [13], null, [pad, 2, 3, 4], 4, null]),
        remove(&[10]),
    ])]);
    let events = &batches[0].events;
    assert_eq!(events.len(), 2);
    let prefix = stored(&events[0]);
    assert_eq!(prefix.parent_block_hash, None);
    assert_eq!(prefix.blocks.len(), 1);
    assert_eq!(prefix.blocks[0].block_hash, 10);
    assert_eq!(prefix.blocks[0].token_ids, [1, 2, 3, u32::MAX]);
    assert_eq!(prefix.blocks[0].extra_keys.len(), 1);
    assert_eq!(events[1].event_id, 3);
    assert_eq!(removed(&events[1]).block_hashes, [10]);
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::WideToken), 1);
    assert_eq!(counts.dropped.iter().sum::<u64>(), 1);
}

#[test]
fn wide_tokens_require_a_live_parent_across_events() {
    let mixed = |hash, parent| {
        with(
            store(&[hash, hash + 1], parent, &[]),
            "token_ids",
            json!([1, 2, 3, 4, 1_u64 << 61, 6, 7, 8]),
        )
    };
    let (batches, normalizer) = normalize_all(vec![
        one(vec![mixed(10, None)]),
        // Block 11 was omitted. Only the child of block 10 can continue.
        one(vec![mixed(20, Some(11)), mixed(30, Some(10))]),
        one(vec![remove(&[10]), mixed(40, Some(10))]),
        one(vec![store(&[50], Some(11), &[5, 6, 7, 8])]),
    ]);
    assert_eq!(batches[1].events.len(), 1);
    let child = &batches[1].events[0];
    assert_eq!(stored(child).parent_block_hash, Some(10));
    assert_eq!(stored(child).blocks[0].block_hash, 30);
    assert_eq!(batches[2].events.len(), 1);
    assert_eq!(stored(&batches[3].events[0]).parent_block_hash, Some(11));
    assert_eq!(normalizer.counts().forwarded_stored, 3);
}

#[test]
fn truncated_main_learns_its_group_only_with_a_live_parent() {
    let child = || {
        with(
            store(&[20, 21], Some(10), &[]),
            "token_ids",
            json!([1, 2, 3, 4, 1_u64 << 61, 6, 7, 8]),
        )
    };
    let signal = |hash| window(&[hash], None, &[1, 2, 3, 4]);
    let (batches, normalizer) = normalize_all(vec![
        one(vec![signal(1)]),
        one(vec![child(), signal(2)]),
        one(vec![signal(3)]),
    ]);
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 1);
    assert!(!normalizer.ranks[&0].main_seen());
    for batch in &batches {
        assert_eq!(batch.events.len(), 1);
        assert_eq!(stored(&batch.events[0]).blocks[0].token_ids, [1, 2, 3, 4]);
    }

    // A kindless parent can arrive earlier in the batch without showing a main group.
    let parent = with(
        store(&[10], None, &[5, 6, 7, 8]),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let (batches, normalizer) = normalize_all(vec![
        one(vec![parent.clone()]),
        one(vec![remove(&[10]), child(), signal(4)]),
    ]);
    assert!(!normalizer.ranks[&0].main_seen());
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 1);
    assert_eq!(
        stored(&batches[1].events[1]).blocks[0].token_ids,
        [1, 2, 3, 4]
    );

    let (batches, normalizer) = normalize_all(vec![one(vec![parent, child(), signal(4)])]);
    let events = &batches[0].events;
    assert_eq!(stored(&events[1]).parent_block_hash, Some(10));
    assert_eq!(normalizer.ranks[&0].groups.get(&0), Some(&true));
    assert!(stored(&events[2]).blocks[0].token_ids.is_empty());
}

#[test]
fn wide_tokens_reject_boolean_cells_even_after_a_pad() {
    let pad = 1_u64 << 61;
    let (batches, normalizer) = normalize_all(vec![one(vec![
        json!(["BlockStored", [1, 2], null, [true, 2, pad, 4], 2]),
        json!(["BlockStored", [3, 4], null, [1, 2, pad, false], 2]),
        json!(["BlockStored", [5, 6], null, [[1, true], [2, pad]], 1]),
    ])]);
    assert!(batches[0].events.is_empty());
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 3);
}

#[test]
fn wide_tokens_with_nonpositive_block_sizes_count_as_wide_drops() {
    let batch = one(vec![
        json!(["BlockStored", [1], null, [1, 1_u64 << 32], -1]),
        json!(["BlockStored", [2], null, [1, 1_u64 << 32], 0]),
    ]);
    let (_, normalizer) = normalize_all(vec![batch]);
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 2);
}

#[test]
fn wide_tokens_never_pair_a_tail_hash_with_prefix_tokens() {
    let pad = 1_u64 << 32;
    let legacy = |hashes: &[i64], ids: Value, width: usize| {
        json!(["BlockStored", hashes, null, ids, width, null])
    };
    let (batches, normalizer) = normalize_all(vec![one(vec![
        legacy(&[20], json!([1, 2, 3, 4, pad, 6, 7, 8]), 4),
        legacy(&[21, 22], json!([1, 2, 3, 4, pad, -1, 7, 8]), 4),
        legacy(&[23, 24], json!([[1, 2], [2, 3], [3, pad], [4, 5]]), 2),
    ])]);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    let events = &batches[0].events;
    assert_eq!(events.len(), 1);
    let blocks = &stored(&events[0]).blocks;
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].block_hash, 23);
    assert_eq!(blocks[0].token_ids, [1, 2]);
}

#[test]
fn residency_agent_events_are_dropped() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(store(&[1], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
        with(remove(&[1]), "ownership", json!("KVCR")),
        json!({"type": "AllBlocksCleared", "ownership": "kvcr"}),
        json!({"type": "AllBlocksCleared"}),
    ])]);
    assert_eq!(batches[0].events.len(), 1);
    assert!(matches!(
        batches[0].events[0].data,
        Some(kv_cache_event::Data::Cleared(_))
    ));
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::UnsupportedOwnership),
        3
    );
    assert_eq!(normalizer.counts().forwarded_cleared, 1);
}

#[test]
fn remote_and_unknown_localities_are_dropped() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "locality",
            json!("REMOTE"),
        ),
        with(remove(&[1]), "locality", json!("elsewhere")),
        with(store(&[2], None, &[1, 2, 3, 4]), "locality", json!("local")),
    ])]);
    assert_eq!(batches[0].events.len(), 1);
    assert_eq!(
        stored(&batches[0].events[0]).locality,
        Some(KvCacheLocality::Local as i32)
    );
    assert_eq!(normalizer.counts().dropped(DropReason::NonLocalLocality), 2);
}

#[test]
fn media_map_to_tiers_and_cache_levels() {
    let table = [
        (None, KvCacheTier::Device, None),
        (Some("GPU"), KvCacheTier::Device, None),
        (Some("device"), KvCacheTier::Device, None),
        (Some("CPU"), KvCacheTier::Host, Some(1)),
        (Some("CPU_PINNED"), KvCacheTier::Host, Some(1)),
        (Some("CPU_TIER1"), KvCacheTier::Host, Some(1)),
        (Some("CPU_TIER2"), KvCacheTier::Disk, Some(2)),
        (Some("DISK"), KvCacheTier::Disk, Some(2)),
        (Some("NVME"), KvCacheTier::Disk, Some(2)),
        (Some("STORAGE"), KvCacheTier::Disk, Some(2)),
        (Some("EXTERNAL"), KvCacheTier::External, Some(3)),
        (Some("NETWORK"), KvCacheTier::External, Some(3)),
        (Some("REMOTE"), KvCacheTier::External, Some(3)),
        (Some("SHARED"), KvCacheTier::External, Some(3)),
    ];
    for (medium, tier, level) in table {
        assert_eq!(tier_of(medium), Some(tier), "{medium:?}");
        assert_eq!(cache_level_of(tier), level, "{medium:?}");
    }
    assert_eq!(tier_of(Some("MARS")), None);

    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "medium",
            json!("CPU_PINNED"),
        ),
        with(remove(&[1]), "medium", json!("STORAGE")),
        with(store(&[2], None, &[1, 2, 3, 4]), "medium", json!("MARS")),
        with(store(&[3], None, &[1, 2, 3, 4]), "medium", Value::Null),
    ])]);
    let events = &batches[0].events;
    assert_eq!(events.len(), 3);
    let host = stored(&events[0]);
    assert_eq!(host.tier, Some(KvCacheTier::Host as i32));
    assert_eq!(host.medium.as_deref(), Some("CPU_PINNED"));
    assert_eq!(host.blocks[0].cache_level, Some(1));
    let disk = removed(&events[1]);
    assert_eq!(disk.tier, Some(KvCacheTier::Disk as i32));
    assert_eq!(disk.cache_level, Some(2));
    let device = stored(&events[2]);
    assert_eq!(device.tier, Some(KvCacheTier::Device as i32));
    assert_eq!(device.medium, None);
    assert_eq!(device.blocks[0].cache_level, None);
    assert_eq!(normalizer.counts().dropped(DropReason::UnknownMedium), 1);
}

#[test]
fn non_main_groups_are_forwarded_on_their_own_lane_and_remembered() {
    let sliding = |hash: i64| {
        let event = with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1));
        let event = with(event, "kv_cache_spec_kind", json!("sliding_window"));
        with(event, "kv_cache_spec_sliding_window", json!(128))
    };
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            sliding(1),
            store(&[2], None, &[1, 2, 3, 4]),
            with(
                with(
                    store(&[3], None, &[1, 2, 3, 4]),
                    "kv_cache_spec_kind",
                    json!("mla_attention"),
                ),
                "group_idx",
                json!(2),
            ),
            with(
                with(
                    store(&[4], None, &[1, 2, 3, 4]),
                    "kv_cache_spec_kind",
                    json!("sink_full_attention"),
                ),
                "group_idx",
                json!(3),
            ),
            with(
                with(
                    store(&[5], None, &[1, 2, 3, 4]),
                    "kv_cache_spec_kind",
                    json!("mamba"),
                ),
                "group_idx",
                json!(4),
            ),
        ]),
        one(vec![
            with(remove(&[1]), "group_idx", json!(1)),
            with(remove(&[2]), "group_idx", json!(0)),
            with(remove(&[7]), "group_idx", json!(9)),
            with(
                with(store(&[8], None, &[1, 2, 3, 4]), "group_idx", json!(4)),
                "kv_cache_spec_kind",
                Value::Null,
            ),
        ]),
    ]);
    assert_eq!(batches[0].events.len(), 5, "{:?}", batches[0].events);
    let window = stored(&batches[0].events[0]);
    assert_eq!(window.group_idx, Some(1));
    assert_eq!(window.kv_cache_spec_kind.as_deref(), Some("sliding_window"));
    assert_eq!(window.kv_cache_spec_sliding_window, Some(128));
    assert_eq!(window.blocks.len(), 1);
    assert_eq!(window.blocks[0].block_hash, 1);
    assert!(
        window.blocks[0].token_ids.is_empty(),
        "no tokens on a group lane"
    );
    assert_eq!(window.blocks[0].block_size, 4);
    assert_eq!(
        stored(&batches[0].events[2]).kv_cache_spec_kind.as_deref(),
        Some("mla_attention")
    );
    let state = stored(&batches[0].events[4]);
    assert_eq!(state.group_idx, Some(4));
    assert_eq!(state.kv_cache_spec_kind.as_deref(), Some("mamba"));
    assert!(state.blocks[0].token_ids.is_empty());
    assert_eq!(batches[1].events.len(), 4, "{:?}", batches[1].events);
    let gone = removed(&batches[1].events[0]);
    assert_eq!(
        (gone.block_hashes.clone(), gone.group_idx),
        (vec![1], Some(1))
    );
    assert_eq!(removed(&batches[1].events[1]).block_hashes, vec![2]);
    assert_eq!(removed(&batches[1].events[2]).block_hashes, vec![7]);
    let later = stored(&batches[1].events[3]);
    assert_eq!(later.group_idx, Some(4));
    assert!(
        later.blocks[0].token_ids.is_empty(),
        "the learned group decides"
    );
    let counts = normalizer.counts();
    assert_eq!((counts.group_stores, counts.group_removals), (3, 1));
    assert_eq!((counts.forwarded_stored, counts.forwarded_removed), (6, 3));
    assert_eq!(
        counts.dropped,
        [0; DropReason::ALL.len()],
        "{:?}",
        counts.dropped
    );
}

#[test]
fn a_clear_in_the_batch_keeps_the_learned_groups() {
    let window = |hashes: &[i64], tokens: &[u32]| {
        let event = with(store(hashes, None, tokens), "group_idx", json!(1));
        let event = with(event, "kv_cache_spec_kind", json!("sliding_window"));
        with(event, "kv_cache_spec_sliding_window", json!(8))
    };
    let prompt: Vec<u32> = (1..=12).collect();
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            window(&[1], &[1, 2, 3, 4]),
            store(&[1], None, &[1, 2, 3, 4]),
        ]),
        one(vec![
            json!({"type": "AllBlocksCleared"}),
            window(&[2, 3], &prompt),
            store(&[1, 2, 3], None, &prompt),
        ]),
        one(vec![
            window(&[4], &[13, 14, 15, 16]),
            store(&[4], Some(3), &[13, 14, 15, 16]),
        ]),
    ]);
    assert_eq!(batches[0].events.len(), 2);
    assert_eq!(batches[1].events.len(), 3, "{:?}", batches[1].events);
    assert!(matches!(
        batches[1].events[0].data,
        Some(kv_cache_event::Data::Cleared(_))
    ));
    let window_store = stored(&batches[1].events[1]);
    assert_eq!(window_store.group_idx, Some(1));
    assert_eq!(
        window_store
            .blocks
            .iter()
            .map(|block| (block.block_hash, block.token_ids.len()))
            .collect::<Vec<_>>(),
        vec![(2, 0), (3, 0)],
        "the window group's blocks, hashes only"
    );
    let prompt_store = stored(&batches[1].events[2]);
    assert_eq!(
        prompt_store
            .blocks
            .iter()
            .map(|block| block.block_hash)
            .collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert_eq!(prompt_store.group_idx, Some(0));
    assert_eq!(batches[2].events.len(), 2);
    let counts = normalizer.counts();
    assert_eq!(counts.group_stores, 3);
    assert_eq!(counts.window_only_stores, 0);
    assert_eq!(counts.forwarded_stored, 6);
    assert_eq!(
        counts.duplicate_stores, 0,
        "block 1 was stored again after the clear: a new block, not a resend"
    );
}

#[test]
fn a_snapshot_after_a_reset_step_holds_the_prompt_under_the_main_group() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let window = |hashes: &[i64], tokens: &[u32]| {
        let event = with(store(hashes, None, tokens), "group_idx", json!(1));
        let event = with(event, "kv_cache_spec_kind", json!("sliding_window"));
        with(event, "kv_cache_spec_sliding_window", json!(8))
    };
    let prompt: Vec<u32> = (1..=24).collect();
    let (batches, _) = normalize_all(vec![
        one(vec![
            window(&[9], &[1, 2, 3, 4]),
            store(&[9], None, &[1, 2, 3, 4]),
        ]),
        one(vec![
            json!({"type": "AllBlocksCleared"}),
            window(&[5, 6], &prompt),
            store(&[1, 2, 3, 4, 5, 6], None, &prompt),
        ]),
    ]);
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    let chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::at(state.snapshot(), 1, 2.0, 0).collect();
    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[0];
    assert_eq!(chunk.snapshot.as_ref().map(|marker| marker.blocks), Some(8));
    assert!(matches!(
        chunk.events[0].data,
        Some(kv_cache_event::Data::Cleared(_))
    ));
    assert_eq!(chunk.events.len(), 4, "{:?}", chunk.events);
    let run = stored(&chunk.events[2]);
    assert_eq!(run.parent_block_hash, None);
    assert_eq!(run.group_idx, Some(0));
    assert_eq!(run.kv_cache_spec_kind.as_deref(), Some("full_attention"));
    assert_eq!(
        run.blocks
            .iter()
            .map(|block| block.block_hash)
            .collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6]
    );
    let window_blocks: Vec<(i64, usize)> = [1usize, 3]
        .into_iter()
        .flat_map(|at| {
            let window_run = stored(&chunk.events[at]);
            assert_eq!(window_run.group_idx, Some(1));
            assert_eq!(
                window_run.kv_cache_spec_kind.as_deref(),
                Some("sliding_window")
            );
            assert_eq!(window_run.kv_cache_spec_sliding_window, Some(8));
            window_run
                .blocks
                .iter()
                .map(|block| (block.block_hash, block.token_ids.len()))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(window_blocks, vec![(5, 0), (6, 0)]);
}

#[test]
fn placeholders_unaligned_and_self_referencing_stores_are_dropped() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
        // vLLM's CPU offload placeholder: a chunk key, no tokens, block_size 0.
        with(
            with(store(&[1], None, &[]), "block_size", json!(0)),
            "medium",
            json!("CPU"),
        ),
        store(&[], None, &[1, 2, 3, 4]),
        store(&[2], None, &[1, 2, 3, 4, 5, 6]),
        with(store(&[3], None, &[1, 2, 3, 4]), "block_size", json!(0)),
        store(&[4], Some(4), &[1, 2, 3, 4]),
        store(&[5, 5], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        store(&[6], None, &[1, 2, 3, 4]),
    ])]);
    assert_eq!(batches[0].events.len(), 1);
    assert_eq!(stored(&batches[0].events[0]).blocks[0].block_hash, 6);
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::Placeholder), 2);
    assert_eq!(counts.dropped(DropReason::UnalignedBlocks), 2);
    assert_eq!(counts.dropped(DropReason::SelfReferencingHashes), 2);
}

#[test]
fn bigram_pages_fold_to_their_tokens() {
    let (batches, normalizer) = normalize_all(vec![one(vec![with(
        store(&[1], None, &[]),
        "token_ids",
        json!([[1, 2], [2, 3], [3, 4], [4, 5]]),
    )])]);
    let block = &stored(&batches[0].events[0]).blocks[0];
    assert_eq!(block.token_ids, vec![1, 2, 3, 4]);
    assert_eq!(block.block_size, 4);
    assert_eq!(normalizer.counts().bigram_stores, 1);
    assert_eq!(normalizer.counts().forwarded_stored, 1);
}

#[test]
fn stores_and_removals_are_forwarded_one_for_one() {
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            store(&[1, 2], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            store(&[1, 2], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            store(&[2, 3], Some(1), &[5, 6, 7, 8, 9, 10, 11, 12]),
        ]),
        one(vec![
            remove(&[1]),
            remove(&[1]),
            remove(&[1, 2]),
            store(&[1], None, &[1, 2, 3, 4]),
        ]),
    ]);
    assert_eq!(batches[0].events.len(), 3);
    assert_eq!(batches[1].events.len(), 4);
    for event in &batches[1].events[..2] {
        assert_eq!(removed(event).block_hashes, vec![1]);
    }
    assert_eq!(removed(&batches[1].events[2]).block_hashes, vec![1, 2]);
    let counts = normalizer.counts();
    assert_eq!(counts.forwarded_stored, 4);
    assert_eq!(counts.forwarded_removed, 3);
    assert_eq!(
        counts.duplicate_stores, 1,
        "only the exact resend; a re-store after removal is new"
    );
    assert_eq!(counts.dropped, [0; DropReason::ALL.len()]);
}

#[test]
fn namespaces_come_from_the_event_its_extra_keys_or_its_parent() {
    let lora = |value: Value| with(value, "lora_name", json!("adapter"));
    let (batches, _) = normalize_all(vec![
        one(vec![
            // vLLM: the salt rides in block 0's extra keys, after the LoRA
            // name and the multimodal (identifier, offset) pairs.
            with(
                lora(store(&[1], None, &[1, 2, 3, 4])),
                "extra_keys",
                json!([["adapter", ["mm-abc", 0], "salt-1"]]),
            ),
            with(
                lora(store(&[2], Some(1), &[5, 6, 7, 8])),
                "extra_keys",
                json!([["adapter"]]),
            ),
            store(&[3], Some(2), &[9, 10, 11, 12]),
            // SGLang: the salt is a field; empty strings count as absent.
            with(
                store(&[4], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("tenant-a"),
            ),
            with(
                with(store(&[5], None, &[1, 2, 3, 4]), "cache_salt", json!("")),
                "lora_name",
                json!(""),
            ),
        ]),
        json!([1700000001.0, [store(&[6], Some(3), &[13, 14, 15, 16])], 1]),
    ]);
    let events = &batches[0].events;
    let first = stored(&events[0]);
    assert_eq!(first.lora_name.as_deref(), Some("adapter"));
    assert_eq!(first.cache_salt.as_deref(), Some("salt-1"));
    let keys: Vec<_> = first.blocks[0]
        .extra_keys
        .iter()
        .map(|key| key.key.clone().expect("a key"))
        .collect();
    assert_eq!(
        keys,
        vec![
            kv_block_extra_key::Key::Text("adapter".into()),
            kv_block_extra_key::Key::Multimodal(common::KvMultimodalKey {
                identifier: "mm-abc".into(),
                offset: 0,
            }),
            kv_block_extra_key::Key::Text("salt-1".into()),
        ]
    );
    let child = stored(&events[1]);
    assert_eq!(child.lora_name.as_deref(), Some("adapter"));
    assert_eq!(
        child.cache_salt.as_deref(),
        Some("salt-1"),
        "inherited from block 0"
    );
    let grandchild = stored(&events[2]);
    assert_eq!(grandchild.lora_name.as_deref(), Some("adapter"));
    assert_eq!(grandchild.cache_salt.as_deref(), Some("salt-1"));
    assert_eq!(stored(&events[3]).cache_salt.as_deref(), Some("tenant-a"));
    assert_eq!(stored(&events[3]).lora_name, None);
    assert_eq!(stored(&events[4]).cache_salt, None);
    assert_eq!(stored(&events[4]).lora_name, None);
    let other_rank = stored(&batches[1].events[0]);
    assert_eq!(other_rank.lora_name, None);
    assert_eq!(other_rank.cache_salt, None);
}

#[test]
fn a_clear_resets_its_rank_only() {
    let (batches, normalizer) = normalize_all(vec![
        one(vec![store(&[1], None, &[1, 2, 3, 4])]),
        json!([1700000001.0, [store(&[1], None, &[1, 2, 3, 4])], 1]),
        one(vec![
            json!({"type": "AllBlocksCleared"}),
            store(&[1], None, &[1, 2, 3, 4]),
        ]),
        json!([1700000003.0, [store(&[1], None, &[1, 2, 3, 4])], 1]),
    ]);
    assert!(matches!(
        batches[2].events[0].data,
        Some(kv_cache_event::Data::Cleared(_))
    ));
    assert_eq!(batches[2].events.len(), 2);
    assert_eq!(normalizer.counts().forwarded_cleared, 1);
    assert_eq!(
        normalizer.counts().duplicate_stores,
        1,
        "rank 1 kept its seen set"
    );
    assert_eq!(batches[3].dp_rank, Some(1));
}

#[test]
fn array_and_map_layouts_decode_alike() {
    let map = one(vec![
        with(
            with(
                store(&[1, 2], Some(7), &[1, 2, 3, 4, 5, 6, 7, 8]),
                "session_id",
                json!("req-1"),
            ),
            "lora_name",
            json!("adapter"),
        ),
        with(remove(&[1]), "locality", json!("LOCAL")),
        json!({"type": "AllBlocksCleared"}),
    ]);
    let array = json!([
        1700000000.5,
        [
            [
                "BlockStored",
                [1, 2],
                7,
                [1, 2, 3, 4, 5, 6, 7, 8],
                4,
                null,
                "GPU",
                "adapter",
                null,
                0,
                "full_attention",
                null,
                null,
                null,
                "req-1"
            ],
            ["BlockRemoved", [1], "GPU", 0, "LOCAL"],
            ["AllBlocksCleared"],
        ],
        0
    ]);
    let (from_map, _) = normalize_all(vec![map]);
    let (from_array, _) = normalize_all(vec![array]);
    assert_eq!(from_map, from_array);
    let first = stored(&from_map[0].events[0]);
    assert_eq!(first.session_id.as_deref(), Some("req-1"));
    assert_eq!(first.lora_name.as_deref(), Some("adapter"));
    assert_eq!(first.parent_block_hash, Some(7));
    assert_eq!(first.group_idx, Some(0));
    assert_eq!(
        removed(&from_map[0].events[1]).locality,
        Some(KvCacheLocality::Local as i32)
    );
}

#[test]
fn a_group_mask_after_the_layouts_last_slot_is_forwarded() {
    // A publisher that reports a boundary once for every group appends the mask after the reference
    // layout's last slot: the sixteenth of a store, the seventh of a removal.
    let array = json!([
        1700000000.5,
        [
            [
                "BlockStored",
                [1, 2],
                7,
                [1, 2, 3, 4, 5, 6, 7, 8],
                4,
                null,
                "GPU",
                null,
                null,
                0,
                "full_attention",
                null,
                null,
                null,
                null,
                3
            ],
            ["BlockRemoved", [1], "GPU", 0, null, null, 2],
        ],
        0
    ]);
    let map = one(vec![
        with(
            with(
                store(&[1, 2], Some(7), &[1, 2, 3, 4, 5, 6, 7, 8]),
                "group_idx",
                json!(0),
            ),
            "group_mask",
            json!(3),
        ),
        with(
            with(remove(&[1]), "group_idx", json!(0)),
            "group_mask",
            json!(2),
        ),
    ]);
    let (from_array, _) = normalize_all(vec![array]);
    let (from_map, _) = normalize_all(vec![map]);
    assert_eq!(from_array, from_map);
    let first = stored(&from_array[0].events[0]);
    assert_eq!(first.group_idx, Some(0));
    assert_eq!(first.group_mask, Some(3));
    assert_eq!(removed(&from_array[0].events[1]).group_mask, Some(2));

    let (plain, _) = normalize_all(vec![one(vec![store(&[1], None, &[1, 2, 3, 4])])]);
    assert_eq!(stored(&plain[0].events[0]).group_mask, None);
}

#[test]
fn legacy_arrays_keep_their_trailing_slots_in_order() {
    // ownership is the removal's sixth slot and must gate the event even
    // when locality (the fifth) is set.
    let (batches, normalizer) = normalize_all(vec![json!([
        1700000000.5,
        [
            ["BlockRemoved", [1], "STORAGE", 0, "LOCAL", "kvcr"],
            ["BlockRemoved", [2], "STORAGE", 0, "REMOTE"],
            ["BlockRemoved", [3], "GPU"],
        ],
        0
    ])]);
    assert_eq!(batches[0].events.len(), 1);
    assert_eq!(removed(&batches[0].events[0]).block_hashes, vec![3]);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::UnsupportedOwnership),
        1
    );
    assert_eq!(normalizer.counts().dropped(DropReason::NonLocalLocality), 1);
}

#[test]
fn hash_check_verifies_sglang_chains_and_counts_mismatches() {
    use crate::engine_hash::{sglang_chain, sglang_salt_seed};

    let chain = sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None);
    let (first, second) = (chain[0].1, chain[1].1);
    assert_eq!(first, -3488128144981237669);
    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    let batch = normalize(
        &mut normalizer,
        one(vec![
            store(&[first], None, &[1, 2, 3, 4]),
            store(&[second], Some(first), &[5, 6, 7, 8]),
            store(&[second + 1], Some(first), &[5, 6, 7, 8]),
            store(&[99], Some(12345), &[9, 10, 11, 12]),
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(batch.events.len(), 4, "a mismatch never drops");
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (3, 1, 1)
    );

    let seed = sglang_salt_seed("tenant-a");
    let salted = sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8], 4, Some(&seed));
    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    normalize(
        &mut normalizer,
        one(vec![with(
            store(&[salted[0].1, salted[1].1], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            "cache_salt",
            json!("tenant-a"),
        )]),
        1,
        &mut 0,
    );
    let counts = normalizer.counts();
    assert_eq!((counts.hash_checked, counts.hash_mismatch), (2, 0));

    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    normalize(
        &mut normalizer,
        one(vec![with(
            store(&[-638950109823820341], None, &[]),
            "token_ids",
            json!([[1, 2], [2, 3], [3, 4], [4, 5]]),
        )]),
        1,
        &mut 0,
    );
    let counts = normalizer.counts();
    assert_eq!((counts.hash_checked, counts.hash_mismatch), (1, 0));
}

#[test]
fn hash_check_verifies_vllm_sha256_cbor_chains() {
    use crate::engine_hash::{vllm_block, vllm_event_int};

    let (a, b) = (-8885242862429187823i64, -3153830497298837583i64);
    let mut normalizer = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let batch = normalize(
        &mut normalizer,
        one(vec![
            store(&[a, b], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            // A LoRA block: the adapter path is not in the event.
            with(
                store(&[7], Some(b), &[9, 10, 11, 12]),
                "lora_name",
                json!("adapter"),
            ),
            store(&[8], Some(b), &[9, 10, 11, 12, 13]),
        ]),
        1,
        &mut 0,
    );
    assert_eq!(batch.events.len(), 2);
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (2, 0, 1)
    );

    let embeds: Vec<u8> = (0..32).collect();
    let e = vllm_block(
        None,
        &[1, 2, 3, 4],
        Some(&[
            VllmExtraKey::Mm {
                identifier: "mm-abc".into(),
                offset: 0,
            },
            VllmExtraKey::CacheSalt("salt-1".into()),
            VllmExtraKey::PromptEmbeds(embeds.clone()),
        ]),
    );
    let f = vllm_block(
        Some(&e),
        &[5, 6, 7, 8],
        Some(&[VllmExtraKey::Mm {
            identifier: "mm-abc".into(),
            offset: -4,
        }]),
    );
    let g = vllm_block(Some(&f), &[9, 10, 11, 12], None);
    let stored = |hashes: Vec<i64>, parent: Option<i64>, tokens: Vec<u32>, keys| {
        WireEvent::BlockStored(WireStored {
            block_hashes: hashes.into_iter().map(BlockHash).collect(),
            parent_block_hash: parent.map(BlockHash),
            token_ids: WireTokens::Ids(tokens),
            block_size: 4,
            lora_id: None,
            lora_name: None,
            cache_salt: None,
            extra_keys: keys,
            tail: EventTail {
                medium: Some("GPU".into()),
                group_idx: Some(0),
                kv_cache_spec_kind: Some("full_attention".into()),
                ..EventTail::default()
            },
        })
    };
    let mut normalizer = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let events = [
        stored(
            vec![vllm_event_int(&e)],
            None,
            vec![1, 2, 3, 4],
            Some(vec![Some(vec![
                ExtraKey::Multimodal {
                    identifier: "mm-abc".into(),
                    offset: 0,
                },
                ExtraKey::Text("salt-1".into()),
                ExtraKey::Blob(embeds),
            ])]),
        ),
        stored(
            vec![vllm_event_int(&f)],
            Some(vllm_event_int(&e)),
            vec![5, 6, 7, 8],
            Some(vec![Some(vec![ExtraKey::Multimodal {
                identifier: "mm-abc".into(),
                offset: -4,
            }])]),
        ),
        stored(
            vec![vllm_event_int(&g)],
            Some(vllm_event_int(&f)),
            vec![9, 10, 11, 12],
            None,
        ),
        stored(
            vec![5],
            Some(vllm_event_int(&g)),
            vec![13, 14, 15, 16],
            Some(vec![Some(vec![ExtraKey::Number(3)])]),
        ),
    ];
    for (index, event) in events.into_iter().enumerate() {
        assert!(normalizer
            .normalize(event, Some(0), index as u64 + 1)
            .is_ok());
    }
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (3, 0, 1)
    );
    assert_eq!(stored_salt(&normalizer), Some("salt-1".to_string()));
}

fn stored_salt(normalizer: &Normalizer) -> Option<String> {
    normalizer
        .ranks
        .get(&0)
        .and_then(|rank| rank.tiers.get(&(KvCacheTier::Device as i32)))
        .and_then(|tier| {
            tier.namespaces
                .values()
                .find_map(|ns| ns.cache_salt.clone())
        })
}

#[test]
fn hash_check_is_off_unless_asked() {
    assert_eq!(Normalizer::new().hash_check(), None);
    assert_eq!(
        Normalizer::with_hash_check(EngineHash::Sglang).hash_check(),
        Some(EngineHash::Sglang)
    );
    let (_, normalizer) = normalize_all(vec![one(vec![store(&[1], None, &[1, 2, 3, 4])])]);
    assert_eq!(normalizer.counts().hash_checked, 0);
}

fn window(hashes: &[i64], parent: Option<i64>, tokens: &[u32]) -> Value {
    let event = with(store(hashes, parent, tokens), "group_idx", json!(1));
    let event = with(event, "kv_cache_spec_kind", json!("sliding_window"));
    with(event, "kv_cache_spec_sliding_window", json!(128))
}

fn remove_in(hashes: &[i64], group: u32) -> Value {
    with(remove(hashes), "group_idx", json!(group))
}

#[test]
fn a_group_lanes_store_carries_its_group_mask() {
    let (batches, _) = normalize_all(vec![one(vec![
        with(window(&[1], None, &[1, 2, 3, 4]), "group_mask", json!(2)),
        with(store(&[2], None, &[1, 2, 3, 4]), "group_mask", json!(3)),
    ])]);
    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    let on_the_group_lane = stored(&batches[0].events[0]);
    assert_eq!(on_the_group_lane.group_idx, Some(1));
    assert_eq!(on_the_group_lane.group_mask, Some(2));
    assert!(
        on_the_group_lane.blocks[0].token_ids.is_empty(),
        "a group lane's store"
    );
    assert_eq!(stored(&batches[0].events[1]).group_mask, Some(3));
}

#[test]
fn two_groups_with_identical_hashes_keep_their_lanes_apart() {
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            window(&[2], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            store(&[1, 2], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ]),
        one(vec![
            remove_in(&[2], 1),
            store(&[1, 2], None, &[1, 2, 3, 4, 5, 6, 7, 8]), // the second copy
            remove_in(&[1], 0),
            remove_in(&[1], 0),
        ]),
    ]);
    assert_eq!(batches[0].events.len(), 2);
    let window_store = stored(&batches[0].events[0]);
    assert_eq!(window_store.group_idx, Some(1));
    assert_eq!(window_store.blocks.len(), 1);
    assert_eq!(window_store.blocks[0].block_hash, 2);
    assert!(window_store.blocks[0].token_ids.is_empty());
    let full = stored(&batches[0].events[1]);
    assert_eq!(
        full.blocks.iter().map(|b| b.block_hash).collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(full.blocks[1].token_ids, vec![5, 6, 7, 8]);
    assert_eq!(full.group_idx, Some(0));
    assert_eq!(batches[1].events.len(), 4);
    let window_gone = removed(&batches[1].events[0]);
    assert_eq!(
        (window_gone.block_hashes.clone(), window_gone.group_idx),
        (vec![2], Some(1))
    );
    assert_eq!(removed(&batches[1].events[2]).block_hashes, vec![1]);
    assert_eq!(removed(&batches[1].events[3]).block_hashes, vec![1]);
    let counts = normalizer.counts();
    assert_eq!((counts.group_stores, counts.group_removals), (1, 1));
    assert_eq!((counts.forwarded_stored, counts.forwarded_removed), (3, 3));
    assert_eq!(
        (
            counts.duplicate_stores,
            counts.window_only_stores,
            counts.tail_aligned_stores
        ),
        (1, 0, 0)
    );
    assert_eq!(
        counts.dropped,
        [0; DropReason::ALL.len()],
        "{:?}",
        counts.dropped
    );
}

#[test]
fn a_window_groups_hashes_take_the_tail_of_its_tokens() {
    let span: Vec<u32> = (1..=12).collect();
    let (batches, normalizer) = normalize_all(vec![one(vec![
        window(&[5], None, &span),
        window(&[6, 7], Some(5), &span),
        window(&[8], Some(7), &(1..=13).collect::<Vec<u32>>()),
        window(&[], Some(7), &(1..=16).collect::<Vec<u32>>()),
    ])]);
    assert_eq!(batches[0].events.len(), 2);
    let first = stored(&batches[0].events[0]);
    assert_eq!(first.blocks[0].token_ids, vec![9, 10, 11, 12]);
    assert_eq!(first.group_idx, Some(1));
    assert_eq!(first.kv_cache_spec_kind.as_deref(), Some("sliding_window"));
    assert_eq!(first.kv_cache_spec_sliding_window, Some(128));
    let second = stored(&batches[0].events[1]);
    assert_eq!(
        second
            .blocks
            .iter()
            .map(|b| b.token_ids.clone())
            .collect::<Vec<_>>(),
        vec![vec![5, 6, 7, 8], vec![9, 10, 11, 12]]
    );
    assert_eq!(second.parent_block_hash, Some(5));
    let counts = normalizer.counts();
    assert_eq!(
        (counts.window_only_stores, counts.tail_aligned_stores),
        (2, 2)
    );
    assert_eq!(counts.dropped(DropReason::UnalignedBlocks), 1);
    assert_eq!(counts.dropped(DropReason::Placeholder), 1);
}

#[test]
fn a_window_only_rank_is_forwarded_until_a_main_group_appears() {
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            window(&[1], None, &[1, 2, 3, 4]),
            remove_in(&[1], 1),
            window(&[2], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ]),
        one(vec![
            store(&[3], None, &[1, 2, 3, 4]), // a main-attention group shows up
            window(&[4], Some(3), &[1, 2, 3, 4, 5, 6, 7, 8]), // from here: the group lane
            remove_in(&[2], 1),               // forwarded while window-only: leaves the record too
            remove_in(&[9], 1),               // a group removal, forwarded as it came
            remove_in(&[2, 9], 1),
        ]),
    ]);
    assert_eq!(batches[0].events.len(), 3);
    let signal = stored(&batches[0].events[0]);
    assert_eq!(
        signal.blocks[0].token_ids,
        vec![1, 2, 3, 4],
        "the rank's main signal"
    );
    assert_eq!(batches[1].events.len(), 5, "{:?}", batches[1].events);
    let window_store = stored(&batches[1].events[1]);
    assert_eq!(window_store.group_idx, Some(1));
    assert_eq!(window_store.parent_block_hash, Some(3));
    assert!(
        window_store.blocks[0].token_ids.is_empty(),
        "once the rank has a main group the window group is a group lane"
    );
    assert_eq!(removed(&batches[1].events[2]).block_hashes, vec![2]);
    assert_eq!(removed(&batches[1].events[3]).block_hashes, vec![9]);
    assert_eq!(removed(&batches[1].events[4]).block_hashes, vec![2, 9]);
    let counts = normalizer.counts();
    assert_eq!(
        (counts.window_only_stores, counts.tail_aligned_stores),
        (2, 1)
    );
    assert_eq!((counts.group_stores, counts.group_removals), (1, 3));
    assert_eq!(
        counts.dropped,
        [0; DropReason::ALL.len()],
        "{:?}",
        counts.dropped
    );
}

#[test]
fn one_copy_removals_pass_through_uncollapsed() {
    // vLLM keeps up to two physical blocks per hash and publishes a removal when one copy goes; the
    // gateway counts copies, so both stores and both removals must reach it as they are.
    let (batches, normalizer) = normalize_all(vec![one(vec![
        store(&[1], None, &[1, 2, 3, 4]),
        store(&[1], None, &[1, 2, 3, 4]),
        remove(&[1]),
        remove(&[1]),
    ])]);
    assert_eq!(batches[0].events.len(), 4);
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.forwarded_stored,
            counts.forwarded_removed,
            counts.duplicate_stores
        ),
        (2, 2, 1)
    );
}

#[test]
fn the_hash_checks_parent_memory_counts_physical_copies() {
    let root = engine_hash::sglang_chain(&[1, 2, 3, 4], 4, None)[0].1;
    let child_b = engine_hash::sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)[1].1;
    let child_c = engine_hash::sglang_chain(&[1, 2, 3, 4, 13, 14, 15, 16], 4, None)[1].1;
    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    normalize(
        &mut normalizer,
        one(vec![
            store(&[root], None, &[1, 2, 3, 4]),
            store(&[root], None, &[1, 2, 3, 4]), // the second physical copy
            remove(&[root]),                     // one copy goes
            store(&[child_b], Some(root), &[5, 6, 7, 8]),
        ]),
        1,
        &mut event_id,
    );
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable,
            counts.duplicate_stores
        ),
        (3, 0, 0, 1)
    );
    normalize(
        &mut normalizer,
        one(vec![
            remove(&[root]), // the last copy
            store(&[child_c], Some(root), &[13, 14, 15, 16]),
        ]),
        2,
        &mut event_id,
    );
    let counts = normalizer.counts();
    assert_eq!((counts.hash_checked, counts.hash_unverifiable), (3, 1));
    assert_eq!((counts.forwarded_stored, counts.forwarded_removed), (4, 2));
}

fn batch_keyed(key: rmpv::Value) -> Vec<u8> {
    let event = rmpv::Value::Map(vec![(key, rmpv::Value::from("AllBlocksCleared"))]);
    let batch = rmpv::Value::Array(vec![
        rmpv::Value::from(1.5_f64),
        rmpv::Value::Array(vec![event]),
        rmpv::Value::from(0),
    ]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &batch).expect("msgpack encodes");
    bytes
}

#[test]
fn a_map_key_sent_as_bytes_reads_as_the_key_sent_as_text() {
    let text: WireBatch =
        rmp_serde::from_slice(&batch_keyed(rmpv::Value::from("type"))).expect("decodes");
    let bytes: WireBatch =
        rmp_serde::from_slice(&batch_keyed(rmpv::Value::Binary(b"type".to_vec())))
            .expect("decodes");
    assert_eq!(
        text.events,
        vec![WireEvent::AllBlocksCleared { ownership: None }]
    );
    assert_eq!(bytes.events, text.events);
}

#[test]
fn a_map_key_that_is_no_text_is_refused_as_a_string_is() {
    let refusal = |key: rmpv::Value| {
        rmp_serde::from_slice::<WireBatch>(&batch_keyed(key))
            .err()
            .expect("refused")
            .to_string()
    };
    assert_eq!(
        refusal(rmpv::Value::from(5)),
        "invalid type: integer `5`, expected a string"
    );
    assert_eq!(
        refusal(rmpv::Value::Binary(vec![0xff, 0xfe])),
        "invalid value: byte array, expected a string"
    );
}

#[test]
fn only_unowned_clears_are_unowned_clears() {
    let clear = |ownership: Option<&str>| WireEvent::AllBlocksCleared {
        ownership: ownership.map(str::to_string),
    };
    assert!(is_unowned_clear(&clear(None)));
    assert!(!is_unowned_clear(&clear(Some("engine"))));
    assert!(!is_unowned_clear(&clear(Some("kvcr"))));
    assert!(!is_unowned_clear(&clear(Some("KVCR"))));
    assert!(!is_unowned_clear(&WireEvent::Unknown));
}

#[test]
fn only_owned_clears_are_owned_clears() {
    let clear = |ownership: Option<&str>| WireEvent::AllBlocksCleared {
        ownership: ownership.map(str::to_string),
    };
    assert!(is_owned_clear(&clear(Some("engine"))));
    assert!(is_owned_clear(&clear(Some("kvcr"))));
    assert!(!is_owned_clear(&clear(None)));
    assert!(!is_owned_clear(&WireEvent::Unknown));
    let owned_non_clears = batch_from(one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "ownership",
            json!("engine"),
        ),
        with(remove(&[1]), "ownership", json!("engine")),
    ]));
    assert!(!owned_non_clears.events.iter().any(is_owned_clear));
}

#[test]
fn residency_agent_events_match_kvcr_ownership_only() {
    let kvcr = batch_from(one(vec![
        with(store(&[1], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
        with(remove(&[1]), "ownership", json!("KVCR")),
        json!({"type": "AllBlocksCleared", "ownership": "kvcr"}),
    ]));
    assert!(kvcr.events.iter().all(is_residency_agent_event));

    let engine = batch_from(one(vec![
        store(&[1], None, &[1, 2, 3, 4]),
        remove(&[1]),
        json!({"type": "AllBlocksCleared"}),
    ]));
    assert!(!engine.events.iter().any(is_residency_agent_event));
    assert!(!is_residency_agent_event(&WireEvent::Unknown));
    assert!(!is_residency_agent_event(&WireEvent::Malformed("type")));
}

fn rmpv_batch(events: Vec<rmpv::Value>) -> WireBatch {
    let batch = rmpv::Value::Array(vec![
        rmpv::Value::from(1.5_f64),
        rmpv::Value::Array(events),
        rmpv::Value::from(0),
    ]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &batch).expect("msgpack encodes");
    rmp_serde::from_slice(&bytes).expect("decodes")
}

fn mp_batch(events: Vec<rmpv::Value>) -> WireBatch {
    let batch = rmpv::Value::Array(vec![
        rmpv::Value::from(1_700_000_000.5_f64),
        rmpv::Value::Array(events),
        rmpv::Value::from(0),
    ]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &batch).expect("msgpack encodes");
    rmp_serde::from_slice(&bytes).expect("decodes")
}

fn malformed_fields(events: &[WireEvent]) -> Vec<(&'static str, &'static str)> {
    events
        .iter()
        .map(|event| match event {
            WireEvent::MalformedStored { field, .. } => ("stored", *field),
            WireEvent::MalformedRemoved { field, .. } => ("removed", *field),
            WireEvent::Malformed(field) => ("other", *field),
            other => panic!("expected malformed event, got {other:?}"),
        })
        .collect()
}

#[test]
fn boolean_values_in_integer_fields_are_rejected_as_malformed() {
    let i64_overflow = (i64::MAX as u64) + 1;
    let bad_events = vec![
        with(store(&[1], None, &[]), "token_ids", json!([true, 2, 3, 4])),
        with(
            store(&[2], None, &[]),
            "token_ids",
            json!([[true, 2], [2, 3], [3, 4], [4, 5]]),
        ),
        with(
            store(&[3], None, &[]),
            "token_ids",
            json!([[1, false], [2, 3], [3, 4], [4, 5]]),
        ),
        with(
            store(&[4], None, &[1, 2, 3, 4]),
            "block_hashes",
            json!([true]),
        ),
        with(remove(&[4]), "block_hashes", json!([false])),
        with(store(&[5], None, &[1, 2, 3, 4]), "block_size", json!(true)),
        with(
            store(&[5], None, &[1, 2, 3, 4]),
            "block_size",
            json!(i64_overflow),
        ),
        with(
            store(&[6], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(true),
        ),
        with(
            store(&[6], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(false),
        ),
        with(store(&[7], None, &[1, 2, 3, 4]), "group_idx", json!(true)),
        with(remove(&[7]), "group_idx", json!(false)),
    ];
    let decoded = batch_from(one(bad_events.clone()));
    assert_eq!(
        malformed_fields(&decoded.events[..9]),
        vec![
            ("stored", "token_ids"),
            ("stored", "token_ids"),
            ("stored", "token_ids"),
            ("stored", "block_hashes"),
            ("removed", "block_hashes"),
            ("stored", "block_size"),
            ("stored", "block_size"),
            ("stored", "parent_block_hash"),
            ("stored", "parent_block_hash"),
        ]
    );
    assert!(matches!(
        &decoded.events[9],
        WireEvent::BlockStored(s) if s.tail.group_idx == Some(u32::MAX)
    ));
    assert!(matches!(
        &decoded.events[10],
        WireEvent::BlockRemoved(r) if r.tail.group_idx == Some(u32::MAX)
    ));

    let mut events = bad_events;
    events.push(with(
        with(
            with(
                with(store(&[8], None, &[1, 2, 3, 4]), "lora_id", json!(true)),
                "kv_cache_spec_sliding_window",
                json!(true),
            ),
            "group_mask",
            json!(true),
        ),
        "extra_keys",
        json!([[true, ["mm", false]]]),
    ));
    events.push(with(
        store(&[9], None, &[1, 2, 3, 4]),
        "lora_id",
        json!(i64_overflow),
    ));

    let (batches, normalizer) = normalize_all(vec![one(events)]);
    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    let kept = stored(&batches[0].events[0]);
    assert_eq!(kept.blocks[0].block_hash, 8);
    assert_eq!(kept.blocks[0].lora_id, None);
    assert_eq!(kept.kv_cache_spec_sliding_window, None);
    assert_eq!(kept.group_mask, None);
    assert!(kept.blocks[0].extra_keys.is_empty());
    let overflow_lora = stored(&batches[0].events[1]);
    assert_eq!(overflow_lora.blocks[0].block_hash, 9);
    assert_eq!(overflow_lora.blocks[0].lora_id, None);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 11);
}

#[test]
fn unreadable_parent_block_hash_is_malformed_not_root() {
    let high_bit = 1_u64 << 63;
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        with(
            store(&[2], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(true),
        ),
        with(
            store(&[3], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(false),
        ),
        with(
            store(&[4], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(1.5),
        ),
        with(
            store(&[5], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!([1]),
        ),
        with(
            store(&[6], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!({"a": 1}),
        ),
        json!(["BlockStored", [7], "bad", [1, 2, 3, 4], 4, null, "GPU"]),
        json!(["BlockStored", [8], true, [1, 2, 3, 4], 4, null, "GPU"]),
        store(&[10], None, &[1, 2, 3, 4]),
        json!({
            "type": "BlockStored",
            "block_hashes": [11],
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "medium": "GPU",
        }),
        store(&[12], Some(0), &[1, 2, 3, 4]),
        store(&[13], Some(-3), &[1, 2, 3, 4]),
        with(
            store(&[14], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(high_bit),
        ),
        json!(["BlockStored", [15], null, [1, 2, 3, 4], 4, null, "GPU"]),
    ])]);
    assert_eq!(batches[0].events.len(), 6, "{:?}", batches[0].events);
    assert_eq!(stored(&batches[0].events[0]).parent_block_hash, None);
    assert_eq!(stored(&batches[0].events[1]).parent_block_hash, None);
    assert_eq!(stored(&batches[0].events[2]).parent_block_hash, Some(0));
    assert_eq!(stored(&batches[0].events[3]).parent_block_hash, Some(-3));
    assert_eq!(
        stored(&batches[0].events[4]).parent_block_hash,
        Some(i64::MIN)
    );
    assert_eq!(stored(&batches[0].events[5]).parent_block_hash, None);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 8);

    let bin_parent = rmpv_batch(vec![rmpv::Value::Map(vec![
        (rmpv::Value::from("type"), rmpv::Value::from("BlockStored")),
        (
            rmpv::Value::from("block_hashes"),
            rmpv::Value::Array(vec![rmpv::Value::from(16)]),
        ),
        (
            rmpv::Value::from("parent_block_hash"),
            rmpv::Value::Binary(vec![0, 0, 0, 0, 0, 0, 0, 7]),
        ),
        (
            rmpv::Value::from("token_ids"),
            rmpv::Value::Array(vec![
                rmpv::Value::from(1),
                rmpv::Value::from(2),
                rmpv::Value::from(3),
                rmpv::Value::from(4),
            ]),
        ),
        (rmpv::Value::from("block_size"), rmpv::Value::from(4)),
    ])]);
    let mut bin_norm = Normalizer::new();
    let mut id = 0;
    let out = bin_norm.normalize_batch(bin_parent, 0, &mut id);
    assert_eq!(stored(&out.events[0]).parent_block_hash, Some(7));
}

#[test]
fn unreadable_group_idx_is_malformed_on_stores_and_removals() {
    let overflow = u64::from(u32::MAX) + 1;
    let max_valid = u32::MAX - 1;
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(true)),
        with(store(&[2], None, &[1, 2, 3, 4]), "group_idx", json!(false)),
        with(store(&[3], None, &[1, 2, 3, 4]), "group_idx", json!("bad")),
        with(store(&[4], None, &[1, 2, 3, 4]), "group_idx", json!(-1)),
        with(
            store(&[5], None, &[1, 2, 3, 4]),
            "group_idx",
            json!(overflow),
        ),
        with(
            store(&[5], None, &[1, 2, 3, 4]),
            "group_idx",
            json!(u32::MAX),
        ),
        with(store(&[6], None, &[1, 2, 3, 4]), "group_idx", json!(1.5)),
        with(store(&[7], None, &[1, 2, 3, 4]), "group_idx", json!([0])),
        with(
            store(&[8], None, &[1, 2, 3, 4]),
            "group_idx",
            json!({"a": 1}),
        ),
        with(remove(&[1]), "group_idx", json!(true)),
        with(remove(&[2]), "group_idx", json!(false)),
        with(remove(&[3]), "group_idx", json!("bad")),
        with(remove(&[4]), "group_idx", json!(-1)),
        with(remove(&[5]), "group_idx", json!(overflow)),
        with(remove(&[5]), "group_idx", json!(u32::MAX)),
        with(remove(&[6]), "group_idx", json!(1.5)),
        with(remove(&[7]), "group_idx", json!([0])),
        with(remove(&[8]), "group_idx", json!({"a": 1})),
        json!([
            "BlockStored",
            [9],
            null,
            [1, 2, 3, 4],
            4,
            null,
            "GPU",
            null,
            null,
            "bad"
        ]),
        json!([
            "BlockStored",
            [9],
            null,
            [1, 2, 3, 4],
            4,
            null,
            "GPU",
            null,
            null,
            -1
        ]),
        json!(["BlockRemoved", [9], "GPU", "bad"]),
        json!(["BlockRemoved", [9], "GPU", true]),
        with(store(&[10], None, &[1, 2, 3, 4]), "group_idx", Value::Null),
        json!({
            "type": "BlockStored",
            "block_hashes": [11],
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "medium": "GPU",
        }),
        with(store(&[12], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
        with(
            store(&[13], None, &[1, 2, 3, 4]),
            "group_idx",
            json!(max_valid),
        ),
        with(remove(&[10]), "group_idx", Value::Null),
        json!({"type": "BlockRemoved", "block_hashes": [11], "medium": "GPU"}),
        with(remove(&[12]), "group_idx", json!(0)),
        with(remove(&[13]), "group_idx", json!(max_valid)),
        json!(["BlockStored", [14], null, [1, 2, 3, 4], 4, null, "GPU"]),
        json!(["BlockRemoved", [14], "GPU"]),
        json!(["BlockRemoved", [15], "GPU", null]),
    ])]);
    assert_eq!(batches[0].events.len(), 11, "{:?}", batches[0].events);
    assert_eq!(stored(&batches[0].events[0]).group_idx, None);
    assert_eq!(stored(&batches[0].events[1]).group_idx, None);
    assert_eq!(stored(&batches[0].events[2]).group_idx, Some(0));
    assert_eq!(stored(&batches[0].events[3]).group_idx, Some(max_valid));
    assert_eq!(removed(&batches[0].events[4]).group_idx, None);
    assert_eq!(removed(&batches[0].events[5]).group_idx, None);
    assert_eq!(removed(&batches[0].events[6]).group_idx, Some(0));
    assert_eq!(removed(&batches[0].events[7]).group_idx, Some(max_valid));
    assert_eq!(stored(&batches[0].events[8]).group_idx, None);
    assert_eq!(removed(&batches[0].events[9]).group_idx, None);
    assert_eq!(removed(&batches[0].events[10]).group_idx, None);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 22);

    let bin_group = rmpv_batch(vec![
        rmpv::Value::Map(vec![
            (rmpv::Value::from("type"), rmpv::Value::from("BlockStored")),
            (
                rmpv::Value::from("block_hashes"),
                rmpv::Value::Array(vec![rmpv::Value::from(1)]),
            ),
            (
                rmpv::Value::from("token_ids"),
                rmpv::Value::Array(vec![rmpv::Value::from(1)]),
            ),
            (rmpv::Value::from("block_size"), rmpv::Value::from(1)),
            (rmpv::Value::from("group_idx"), rmpv::Value::Binary(vec![0])),
        ]),
        rmpv::Value::Map(vec![
            (rmpv::Value::from("type"), rmpv::Value::from("BlockRemoved")),
            (
                rmpv::Value::from("block_hashes"),
                rmpv::Value::Array(vec![rmpv::Value::from(1)]),
            ),
            (rmpv::Value::from("group_idx"), rmpv::Value::Binary(vec![0])),
        ]),
    ]);
    assert!(matches!(
        &bin_group.events[0],
        WireEvent::BlockStored(s) if s.tail.group_idx == Some(u32::MAX)
    ));
    assert!(matches!(
        &bin_group.events[1],
        WireEvent::BlockRemoved(r) if r.tail.group_idx == Some(u32::MAX)
    ));
    let mut bin_norm = Normalizer::new();
    let bin_out = bin_norm.normalize_batch(bin_group, 0, &mut 0);
    assert!(bin_out.events.is_empty());
    assert_eq!(bin_norm.counts().dropped(DropReason::Malformed), 2);

    let precedence = batch_from(one(vec![
        with(
            with(store(&[20], None, &[1, 2, 3, 4]), "group_idx", json!("bad")),
            "parent_block_hash",
            json!("bad"),
        ),
        with(
            with(
                store(&[21], None, &[1, 2, 3, 4]),
                "block_hashes",
                json!("bad"),
            ),
            "group_idx",
            json!("bad"),
        ),
        with(
            with(store(&[22], None, &[1, 2, 3, 4]), "token_ids", json!("bad")),
            "group_idx",
            json!("bad"),
        ),
        with(
            with(
                store(&[23], None, &[1, 2, 3, 4]),
                "block_size",
                json!("bad"),
            ),
            "group_idx",
            json!("bad"),
        ),
        with(
            with(remove(&[24]), "block_hashes", json!("bad")),
            "group_idx",
            json!("bad"),
        ),
        with(remove(&[25]), "group_idx", json!("bad")),
    ]));
    assert_eq!(
        malformed_fields(&precedence.events[..5]),
        vec![
            ("stored", "parent_block_hash"),
            ("stored", "block_hashes"),
            ("stored", "token_ids"),
            ("stored", "block_size"),
            ("removed", "block_hashes"),
        ]
    );
    assert!(matches!(
        &precedence.events[5],
        WireEvent::BlockRemoved(r) if r.tail.group_idx == Some(u32::MAX)
    ));
}

#[test]
fn malformed_first_non_main_store_suppresses_kindless_removal_until_valid_store() {
    use crate::kv_state::LiveState;

    let bad_window_parent = with(
        window(&[10], None, &[1, 2, 3, 4]),
        "parent_block_hash",
        json!("bad"),
    );
    let bad_window_hash = with(
        with(window(&[10], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "block_hashes",
        json!([true]),
    );
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            with(
                store(&[10], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("tenant-a"),
            ),
            bad_window_parent,
            remove_in(&[10], 1),
            store(&[11], Some(10), &[5, 6, 7, 8]),
        ]),
        one(vec![
            remove_in(&[10], 1),
            bad_window_hash,
            remove_in(&[10], 2),
            window(&[12], None, &[9, 10, 11, 12]),
            remove_in(&[12], 1),
        ]),
    ]);

    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    assert_eq!(
        stored(&batches[0].events[1]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    assert_eq!(batches[1].events.len(), 2, "{:?}", batches[1].events);
    assert_eq!(stored(&batches[1].events[0]).group_idx, Some(1));
    assert!(stored(&batches[1].events[0]).blocks[0].token_ids.is_empty());
    assert_eq!(removed(&batches[1].events[1]).block_hashes, vec![12]);
    assert_eq!(removed(&batches[1].events[1]).group_idx, Some(1));

    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 10), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 11), 1);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 12), 0);

    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::Malformed), 2);
    assert_eq!(counts.dropped(DropReason::NonMainAttentionGroup), 3);
    assert_eq!((counts.group_stores, counts.group_removals), (1, 1));

    let (window_only_batches, window_only_norm) = normalize_all(vec![one(vec![
        with(
            store(&[20], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        window(&[21], None, &[1, 2, 3, 4]),
    ])]);
    assert_eq!(window_only_batches[0].events.len(), 1);
    assert_eq!(
        stored(&window_only_batches[0].events[0]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert_eq!(window_only_norm.counts().window_only_stores, 1);
    assert_eq!(window_only_norm.counts().group_stores, 0);
}

#[test]
fn malformed_kvcr_events_keep_residency_agent_classification() {
    let kvcr = batch_from(one(vec![
        with(
            with(remove(&[1]), "ownership", json!("kvcr")),
            "group_idx",
            json!(-1),
        ),
        with(
            with(remove(&[1]), "ownership", json!("KVCR")),
            "block_hashes",
            json!([false]),
        ),
        with(
            with(store(&[2], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
            "parent_block_hash",
            json!("bad"),
        ),
        with(
            with(store(&[3], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
            "group_idx",
            json!(-1),
        ),
        with(
            with(store(&[4], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
            "block_hashes",
            json!([true]),
        ),
        with(
            with(store(&[5], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
            "token_ids",
            json!([true, 2, 3, 4]),
        ),
        with(
            with(store(&[6], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
            "block_size",
            json!(true),
        ),
    ]));
    assert!(
        kvcr.events.iter().all(is_residency_agent_event),
        "{:?}",
        kvcr.events
    );

    let non_kvcr = batch_from(one(vec![
        with(remove(&[1]), "group_idx", json!(-1)),
        with(
            store(&[2], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        with(
            with(remove(&[3]), "ownership", json!("engine")),
            "group_idx",
            json!(-1),
        ),
    ]));
    assert!(!non_kvcr.events.iter().any(is_residency_agent_event));
}

#[test]
fn suppressed_group_drops_kindless_store_until_advertised() {
    use crate::kv_state::LiveState;

    let window_g2 =
        |hashes: &[i64], tokens: &[u32]| with(window(hashes, None, tokens), "group_idx", json!(2));
    let kindless_g2 = |hashes: &[i64], tokens: &[u32]| {
        with(
            with(store(hashes, None, tokens), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            with(
                window_g2(&[10], &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            kindless_g2(&[11], &[1, 2, 3, 4]),
            remove_in(&[11], 2),
        ]),
        one(vec![
            window_g2(&[20], &[1, 2, 3, 4]),
            kindless_g2(&[21], &[5, 6, 7, 8]),
            remove_in(&[20, 21], 2),
        ]),
    ]);
    assert!(batches[0].events.is_empty(), "{:?}", batches[0].events);
    assert_eq!(batches[1].events.len(), 3, "{:?}", batches[1].events);
    assert_eq!(
        stored(&batches[1].events[0]).kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(
        stored(&batches[1].events[1]).kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(removed(&batches[1].events[2]).block_hashes, vec![20, 21]);
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.entries(), 0);
    assert_eq!(state.blocks(), 0);
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::Malformed), 1);
    assert_eq!(counts.dropped(DropReason::NonMainAttentionGroup), 2);
    assert_eq!(counts.window_only_stores, 2);

    let (hybrid, hybrid_norm) = normalize_all(vec![
        one(vec![
            store(&[1], None, &[1, 2, 3, 4]),
            with(
                window_g2(&[2], &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            kindless_g2(&[3], &[1, 2, 3, 4]),
            remove_in(&[3], 2),
        ]),
        one(vec![with(
            remove_in(&[1], 7),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        )]),
    ]);
    assert_eq!(hybrid[0].events.len(), 1, "{:?}", hybrid[0].events);
    assert!(hybrid[1].events.is_empty(), "{:?}", hybrid[1].events);
    let mut hybrid_state = LiveState::new();
    for batch in &hybrid {
        hybrid_state.apply(batch);
    }
    assert_eq!(hybrid_state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(hybrid_state.copies(Some(0), KvCacheTier::Device, 3), 0);
    assert_eq!(hybrid_state.entries(), 1);
    assert_eq!(
        hybrid_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        3
    );
}

#[test]
fn malformed_and_mixed_field_types_preserve_sibling_events() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
        json!({"type": 42, "block_hashes": [1]}),
        json!({"type": null}),
        json!({"type": ["BlockStored"]}),
        json!({"type": {"k": 1}}),
        json!({"type": "BlockStored", "block_hashes": [1, "bad", 3], "token_ids": [1, 2, 3, 4], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1, {"nested": [2, 3]}, 4], "token_ids": [1, 2, 3, 4], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": 1.5, "token_ids": [1, 2, 3, 4], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [1, -1, 3, 4], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [1, 4_294_967_296_u64, 3, 4], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [1, [2, 3], 4], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [[1, 2], 3, [4, 5]], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [[1], [2, 3]], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [[1, 2, 3], [4, 5]], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [[1, -2]], "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": 1.5, "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": "bad", "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": {"k": 1}, "block_size": 4}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [1, 2, 3, 4], "block_size": "four"}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [1, 2, 3, 4], "block_size": 1.5}),
        json!({"type": "BlockStored", "block_hashes": [1], "token_ids": [1, 2, 3, 4], "block_size": u64::MAX}),
        json!({"type": "BlockStored", "block_hashes": [10], "token_ids": [true, false, 7, 8], "block_size": 4}),
        json!({"block_hashes": [11], "token_ids": [5, 6, 7, 8], "block_size": 4, "medium": "gpu", "locality": "Local", "type": "BlockStored"}),
        json!([
            "BlockRemoved",
            [1, "bad", 2],
            "GPU",
            0,
            "LOCAL",
            null,
            7,
            "trailing"
        ]),
        json!(["AllBlocksCleared", "engine", "extra"]),
        json!(["UnknownFutureEvent", [1, 2], {"a": 3}]),
        remove(&[12]),
    ])]);
    assert_eq!(batches[0].events.len(), 3);
    assert_eq!(stored(&batches[0].events[0]).blocks[0].block_hash, 11);
    assert!(matches!(
        batches[0].events[1].data,
        Some(kv_cache_event::Data::Cleared(ref c)) if c.ownership.as_deref() == Some("engine")
    ));
    assert_eq!(removed(&batches[0].events[2]).block_hashes, vec![12]);
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::Malformed), 21);
    assert_eq!(counts.dropped(DropReason::WideToken), 1);
    assert_eq!(counts.dropped(DropReason::UnknownType), 1);

    for bad_seq in [json!([]), json!([5, [1]])] {
        let bytes = rmp_serde::to_vec_named(&one(vec![bad_seq])).expect("encodes");
        assert!(rmp_serde::from_slice::<WireBatch>(&bytes).is_err());
    }
}

#[test]
fn extra_keys_preserve_opaque_multimodal_blob_and_non_seq_slots() {
    use rmpv::Value as V;

    let keys = V::Array(vec![
        V::Nil,
        V::from(42),
        V::Array(vec![
            V::from("salt-1"),
            V::from(-7_i64),
            V::from(true),
            V::from(u64::MAX),
            V::Binary(vec![1, 2, 3]),
            V::from(1.5_f64),
            V::Nil,
            V::Map(vec![(V::from("k"), V::from(1))]),
            V::Array(vec![V::from("mm-a"), V::from(u64::MAX)]),
            V::Array(vec![V::from("mm-b"), V::from(-4_i64)]),
            V::Array(vec![V::from("mm-over"), V::from(0), V::from(99)]),
            V::Array(vec![V::from("mm-short")]),
            V::Array(vec![V::from(123), V::from(0)]),
            V::Array(vec![V::from("mm-bad"), V::from("off")]),
        ]),
    ]);
    let map_event = V::Map(vec![
        (V::from("type"), V::from("BlockStored")),
        (V::from("block_hashes"), V::Array(vec![V::from(1)])),
        (
            V::from("parent_block_hash"),
            V::Binary(vec![0, 0, 0, 0, 0, 0, 0, 9]),
        ),
        (
            V::from("token_ids"),
            V::Array(vec![V::from(1), V::from(2), V::from(3), V::from(4)]),
        ),
        (V::from("block_size"), V::from(4)),
        (V::from("extra_keys"), keys.clone()),
    ]);
    let pos_event = V::Array(vec![
        V::from("BlockStored"),
        V::Array(vec![V::from(1)]),
        V::Binary(vec![0, 0, 0, 0, 0, 0, 0, 9]),
        V::Array(vec![V::from(1), V::from(2), V::from(3), V::from(4)]),
        V::from(4),
        V::Nil,
        V::Nil,
        V::Nil,
        keys,
    ]);
    let batch = mp_batch(vec![map_event, pos_event]);
    assert_eq!(batch.events[0], batch.events[1]);
    let WireEvent::BlockStored(ref s) = batch.events[0] else {
        panic!("expected BlockStored");
    };
    assert_eq!(s.parent_block_hash, Some(BlockHash(9)));
    assert_eq!(
        s.extra_keys,
        Some(vec![
            None,
            None,
            Some(vec![
                ExtraKey::Text("salt-1".into()),
                ExtraKey::Number(-7),
                ExtraKey::Opaque,
                ExtraKey::Opaque,
                ExtraKey::Blob(vec![1, 2, 3]),
                ExtraKey::Opaque,
                ExtraKey::Opaque,
                ExtraKey::Opaque,
                ExtraKey::Opaque,
                ExtraKey::Multimodal {
                    identifier: "mm-b".into(),
                    offset: -4,
                },
                ExtraKey::Opaque,
                ExtraKey::Opaque,
                ExtraKey::Opaque,
                ExtraKey::Opaque,
            ]),
        ])
    );
}

#[test]
fn rejected_non_main_store_does_not_suppress_earlier_kindless_main_copy() {
    use crate::kv_state::LiveState;

    let kindless_g2 = |hashes: &[i64], tokens: &[u32]| {
        with(
            with(store(hashes, None, tokens), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let bad_window_g2 = |hashes: &[i64]| {
        with(
            with(window(hashes, None, &[1, 2, 3, 4]), "group_idx", json!(2)),
            "parent_block_hash",
            json!("bad"),
        )
    };

    let (simple, simple_norm) = normalize_all(vec![
        one(vec![kindless_g2(&[1], &[1, 2, 3, 4])]),
        one(vec![bad_window_g2(&[9])]),
        one(vec![remove_in(&[1], 2)]),
    ]);
    assert_eq!(simple[2].events.len(), 1, "{:?}", simple[2].events);
    assert_eq!(removed(&simple[2].events[0]).block_hashes, vec![1]);
    assert_eq!(removed(&simple[2].events[0]).group_idx, Some(2));
    let mut simple_state = LiveState::new();
    for batch in &simple {
        simple_state.apply(batch);
    }
    assert_eq!(simple_state.blocks(), 0);
    assert_eq!(simple_norm.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(
        simple_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        0
    );

    let (mixed, mixed_norm) = normalize_all(vec![
        one(vec![
            kindless_g2(&[1], &[1, 2, 3, 4]),
            kindless_g2(&[1], &[1, 2, 3, 4]),
            store(&[9], None, &[5, 6, 7, 8]),
        ]),
        one(vec![bad_window_g2(&[9])]),
        one(vec![
            remove_in(&[1, 9], 2),
            remove_in(&[1], 2),
            remove_in(&[1], 2),
            remove_in(&[9], 2),
        ]),
    ]);
    assert_eq!(mixed[2].events.len(), 2, "{:?}", mixed[2].events);
    assert_eq!(removed(&mixed[2].events[0]).block_hashes, vec![1]);
    assert_eq!(removed(&mixed[2].events[1]).block_hashes, vec![1]);
    let mut mixed_state = LiveState::new();
    for batch in &mixed {
        mixed_state.apply(batch);
    }
    assert_eq!(mixed_state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(mixed_state.copies(Some(0), KvCacheTier::Device, 9), 1);
    assert_eq!(
        mixed_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        2
    );
}

#[test]
fn remote_non_main_stores_do_not_suppress_local_removals() {
    use crate::kv_state::LiveState;

    let ungrouped = |hash: i64| {
        with(
            with(
                store(&[hash], None, &[1, 2, 3, 4]),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let remote_window = with(
        with(window(&[9], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "locality",
        json!("REMOTE"),
    );
    let bad_remote_window = with(remote_window.clone(), "parent_block_hash", json!("bad"));

    for (foreign, expected_drop) in [
        (remote_window, DropReason::NonLocalLocality),
        (bad_remote_window, DropReason::Malformed),
    ] {
        let (batches, normalizer) = normalize_all(vec![
            one(vec![ungrouped(1), foreign]),
            one(vec![remove_in(&[1], 2)]),
        ]);
        assert_eq!(batches[0].events.len(), 1, "{:?}", batches[0].events);
        assert_eq!(batches[1].events.len(), 1, "{:?}", batches[1].events);
        assert_eq!(removed(&batches[1].events[0]).block_hashes, vec![1]);
        assert_eq!(removed(&batches[1].events[0]).group_idx, Some(2));
        let mut state = LiveState::new();
        for batch in &batches {
            state.apply(batch);
        }
        assert_eq!(state.blocks(), 0);
        assert_eq!(normalizer.counts().dropped(expected_drop), 1);
        assert_eq!(
            normalizer
                .counts()
                .dropped(DropReason::NonMainAttentionGroup),
            0
        );
    }

    let (window_only, window_only_norm) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "locality",
            json!("REMOTE"),
        ),
        window(&[2], None, &[1, 2, 3, 4]),
    ])]);
    assert_eq!(window_only[0].events.len(), 1);
    assert_eq!(
        stored(&window_only[0].events[0]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert_eq!(window_only_norm.counts().window_only_stores, 1);
    assert_eq!(window_only_norm.counts().group_stores, 0);
}

#[test]
fn rejected_truncated_window_cannot_backfill_an_advertised_size() {
    let initial = with(
        window(&[1], None, &[1, 2, 3, 4]),
        "kv_cache_spec_sliding_window",
        json!(0),
    );
    let (batches, normalizer) = normalize_all(vec![
        one(vec![initial]),
        one(vec![kindless_window_root(2), truncated_window(99)]),
        one(vec![kindless_window_root(5)]),
    ]);
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 1);
    assert_eq!(normalizer.ranks[&0].advertised_specs[&1].1, Some(0));
    for batch in &batches {
        assert_eq!(batch.events.len(), 1);
        assert_eq!(
            stored(&batch.events[0]).kv_cache_spec_sliding_window,
            Some(0)
        );
    }
}

fn kindless_window_root(hash: i64) -> Value {
    let root = with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1));
    with(root, "kv_cache_spec_kind", Value::Null)
}

fn truncated_window(parent: i64) -> Value {
    with(
        window(&[3, 4], Some(parent), &[]),
        "token_ids",
        json!([1, 2, 3, 4, 1_u64 << 61, 6, 7, 8]),
    )
}

#[test]
fn truncated_window_classifies_earlier_parents_but_only_advertises_after_acceptance() {
    for (parent, expected) in [(99, None), (2, Some(128))] {
        let (batches, normalizer) = normalize_all(vec![
            one(vec![kindless_window_root(2), truncated_window(parent)]),
            one(vec![kindless_window_root(5)]),
        ]);
        let first = stored(&batches[0].events[0]);
        assert_eq!(first.kv_cache_spec_kind.as_deref(), Some("sliding_window"));
        assert_eq!(first.kv_cache_spec_sliding_window, None);
        assert_eq!(
            normalizer.counts().dropped(DropReason::WideToken),
            u64::from(parent != 2)
        );
        assert_eq!(normalizer.ranks[&0].advertised_specs[&1].1, expected);
        assert_eq!(
            stored(&batches[1].events[0]).kv_cache_spec_sliding_window,
            expected
        );
    }
}

#[test]
fn later_kinded_window_store_in_batch_propagates_kind_to_earlier_kindless_parent() {
    use crate::kv_state::LiveState;

    let kindless_g2 = |hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        with(
            with(store(hashes, parent, tokens), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let window_g2 = |hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        with(window(hashes, parent, tokens), "group_idx", json!(2))
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            kindless_g2(&[1], None, &[1, 2, 3, 4]),
            window_g2(&[2], Some(1), &[5, 6, 7, 8]),
        ]),
        one(vec![remove_in(&[1, 2], 2)]),
    ]);
    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    let first = stored(&batches[0].events[0]);
    let second = stored(&batches[0].events[1]);
    assert_eq!(first.blocks[0].block_hash, 1);
    assert_eq!(first.blocks[0].token_ids, vec![1, 2, 3, 4]);
    assert_eq!(first.kv_cache_spec_kind.as_deref(), Some("sliding_window"));
    assert_eq!(first.kv_cache_spec_sliding_window, Some(128));
    assert_eq!(second.blocks[0].block_hash, 2);
    assert_eq!(second.parent_block_hash, Some(1));
    assert_eq!(normalizer.counts().window_only_stores, 2);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        0
    );
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.entries(), 0);
    assert_eq!(state.blocks(), 0);

    let (hybrid, hybrid_norm) = normalize_all(vec![
        one(vec![
            kindless_g2(&[1], None, &[1, 2, 3, 4]),
            window_g2(&[2], Some(1), &[5, 6, 7, 8]),
            store(&[10], None, &[9, 10, 11, 12]),
        ]),
        one(vec![remove_in(&[1, 2], 2)]),
    ]);
    assert_eq!(hybrid[0].events.len(), 3, "{:?}", hybrid[0].events);
    let promoted = stored(&hybrid[0].events[0]);
    assert_eq!(promoted.blocks[0].block_hash, 1);
    assert!(promoted.blocks[0].token_ids.is_empty());
    assert_eq!(
        promoted.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(hybrid_norm.counts().group_stores, 2);
    assert_eq!(
        hybrid_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        0
    );
    let mut hybrid_state = LiveState::new();
    for batch in &hybrid {
        hybrid_state.apply(batch);
    }
    assert_eq!(hybrid_state.entries(), 1);
    assert_eq!(hybrid_state.copies(Some(0), KvCacheTier::Device, 10), 1);

    let (rejected, rejected_norm) = normalize_all(vec![one(vec![
        kindless_g2(&[1], None, &[1, 2, 3, 4]),
        window_g2(&[2], Some(1), &[5, 6, 7]),
    ])]);
    assert!(rejected[0].events.is_empty(), "{:?}", rejected[0].events);
    assert_eq!(
        rejected_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    assert_eq!(
        rejected_norm.counts().dropped(DropReason::UnalignedBlocks),
        1
    );
}

#[test]
fn ungrouped_partial_eviction_reconciles_kindless_copy_counts() {
    use crate::kv_state::LiveState;

    let kindless = |hashes: &[i64], group: u32| {
        with(
            with(
                store(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let bad_window = |hashes: &[i64], group: u32| {
        with(
            with(
                window(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "parent_block_hash",
            json!("bad"),
        )
    };
    let ungrouped_remove = |hashes: &[i64]| with(remove(hashes), "group_idx", Value::Null);

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            kindless(&[1], 2),
            kindless(&[1], 2),
            ungrouped_remove(&[1]),
        ]),
        one(vec![
            with(
                store(&[1], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("tenant-a"),
            ),
            bad_window(&[1], 2),
        ]),
        one(vec![
            remove_in(&[1], 2),
            remove_in(&[1], 2),
            store(&[2], Some(1), &[5, 6, 7, 8]),
        ]),
    ]);
    assert_eq!(batches[2].events.len(), 2, "{:?}", batches[2].events);
    assert_eq!(removed(&batches[2].events[0]).block_hashes, vec![1]);
    assert_eq!(
        stored(&batches[2].events[1]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 2), 1);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );

    let (cleared, cleared_norm) = normalize_all(vec![
        one(vec![
            kindless(&[5], 2),
            kindless(&[5], 3),
            remove_in(&[5], 2),
            ungrouped_remove(&[5]),
        ]),
        one(vec![store(&[5], None, &[1, 2, 3, 4]), bad_window(&[5], 3)]),
        one(vec![remove_in(&[5], 3)]),
    ]);
    assert!(cleared[2].events.is_empty(), "{:?}", cleared[2].events);
    let mut cleared_state = LiveState::new();
    for batch in &cleared {
        cleared_state.apply(batch);
    }
    assert_eq!(cleared_state.copies(Some(0), KvCacheTier::Device, 5), 1);
    assert_eq!(
        cleared_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
}

#[test]
fn advertised_window_eviction_preserves_live_main_namespace() {
    use crate::kv_state::LiveState;

    let kindless_g2 = with(
        with(
            with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        ),
        "cache_salt",
        json!("tenant-a"),
    );
    let window_g2 = with(window(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2));

    let (batches, normalizer) = normalize_all(vec![
        one(vec![store(&[100], None, &[1, 2, 3, 4])]),
        one(vec![kindless_g2]),
        one(vec![window_g2]),
        one(vec![remove_in(&[1], 2)]),
        one(vec![store(&[2], Some(1), &[5, 6, 7, 8])]),
    ]);
    assert_eq!(batches[4].events.len(), 1, "{:?}", batches[4].events);
    assert_eq!(
        stored(&batches[4].events[0]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 2), 1);
    assert_eq!(state.entries(), 3);
    assert_eq!(normalizer.counts().dropped, [0; DropReason::ALL.len()]);
}

#[test]
fn ungrouped_eviction_preserves_eligible_kindless_groups_against_shared_budget() {
    use crate::kv_state::LiveState;

    let kindless = |hashes: &[i64], group: u32| {
        with(
            with(
                store(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let bad_window = |hashes: &[i64], group: u32| {
        with(
            with(
                window(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "parent_block_hash",
            json!("bad"),
        )
    };
    let ungrouped_remove = |hashes: &[i64]| with(remove(hashes), "group_idx", Value::Null);

    for suppressed_group in [2u32, 3u32] {
        let (batches, normalizer) = normalize_all(vec![
            one(vec![
                kindless(&[1], 2),
                kindless(&[1], 3),
                ungrouped_remove(&[1]),
            ]),
            one(vec![bad_window(&[9], suppressed_group)]),
            one(vec![remove_in(&[1], suppressed_group)]),
        ]);
        assert_eq!(
            batches[2].events.len(),
            1,
            "group {suppressed_group}: {:?}",
            batches[2].events
        );
        assert_eq!(removed(&batches[2].events[0]).block_hashes, vec![1]);
        let mut state = LiveState::new();
        for batch in &batches {
            state.apply(batch);
        }
        assert_eq!(state.blocks(), 0, "group {suppressed_group}");
        assert_eq!(
            normalizer
                .counts()
                .dropped(DropReason::NonMainAttentionGroup),
            0
        );
    }

    let (shared, shared_norm) = normalize_all(vec![
        one(vec![
            kindless(&[1], 2),
            kindless(&[1], 3),
            ungrouped_remove(&[1]),
        ]),
        one(vec![
            store(&[1], None, &[1, 2, 3, 4]),
            bad_window(&[9], 2),
            bad_window(&[9], 3),
        ]),
        one(vec![remove_in(&[1], 2), remove_in(&[1], 3)]),
    ]);
    assert_eq!(shared[2].events.len(), 1, "{:?}", shared[2].events);
    assert_eq!(removed(&shared[2].events[0]).block_hashes, vec![1]);
    let mut shared_state = LiveState::new();
    for batch in &shared {
        shared_state.apply(batch);
    }
    assert_eq!(shared_state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(
        shared_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );

    let (capped, capped_norm) = normalize_all(vec![
        one(vec![
            kindless(&[1], 2),
            kindless(&[1], 3),
            store(&[1], None, &[1, 2, 3, 4]),
        ]),
        one(vec![bad_window(&[9], 2)]),
        one(vec![remove_in(&[1], 2), remove_in(&[1], 2)]),
    ]);
    assert_eq!(capped[2].events.len(), 1, "{:?}", capped[2].events);
    let mut capped_state = LiveState::new();
    for batch in &capped {
        capped_state.apply(batch);
    }
    assert_eq!(capped_state.copies(Some(0), KvCacheTier::Device, 1), 2);
    assert_eq!(
        capped_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
}

#[test]
fn backfilled_window_advertisement_routes_fallback_removal_to_main_lane() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let kindless_g2 = |hashes: &[i64], tokens: &[u32]| {
        with(
            with(store(hashes, None, tokens), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let window_g2 =
        |hashes: &[i64], tokens: &[u32]| with(window(hashes, None, tokens), "group_idx", json!(2));
    let snapshot_hashes = |state: &LiveState| -> Vec<i64> {
        let mut hashes: Vec<i64> = SnapshotChunks::at(state.snapshot(), 1, 2.0, 0)
            .flat_map(|chunk| chunk.events)
            .filter_map(|event| match event.data {
                Some(kv_cache_event::Data::Stored(s)) => Some(s.blocks),
                _ => None,
            })
            .flatten()
            .map(|b| b.block_hash)
            .collect();
        hashes.sort_unstable();
        hashes
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![kindless_g2(&[1], &[1, 2, 3, 4])]),
        one(vec![
            kindless_g2(&[2], &[5, 6, 7, 8]),
            remove_in(&[1], 2),
            window_g2(&[3], &[9, 10, 11, 12]),
        ]),
    ]);
    assert_eq!(batches[1].events.len(), 3, "{:?}", batches[1].events);
    assert_eq!(removed(&batches[1].events[1]).block_hashes, vec![1]);
    assert_eq!(removed(&batches[1].events[1]).group_idx, None);
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 2, 2), 1);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 2, 3), 1);
    assert_eq!(state.entries(), 2);
    assert_eq!(state.blocks(), 2);
    assert_eq!(snapshot_hashes(&state), vec![2, 3]);
    assert_eq!(normalizer.counts().dropped, [0; DropReason::ALL.len()]);

    let (hybrid, hybrid_norm) = normalize_all(vec![
        one(vec![
            store(&[100], None, &[1, 2, 3, 4]),
            kindless_g2(&[1], &[1, 2, 3, 4]),
        ]),
        one(vec![
            kindless_g2(&[2], &[5, 6, 7, 8]),
            remove_in(&[1], 2),
            window_g2(&[3], &[9, 10, 11, 12]),
        ]),
    ]);
    assert_eq!(hybrid[1].events.len(), 3, "{:?}", hybrid[1].events);
    assert_eq!(removed(&hybrid[1].events[1]).block_hashes, vec![1]);
    assert_eq!(removed(&hybrid[1].events[1]).group_idx, None);
    let mut hybrid_state = LiveState::new();
    for batch in &hybrid {
        hybrid_state.apply(batch);
    }
    assert_eq!(hybrid_state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(hybrid_state.copies(Some(0), KvCacheTier::Device, 100), 1);
    assert_eq!(snapshot_hashes(&hybrid_state), vec![2, 3, 100]);
    assert_eq!(hybrid_norm.counts().dropped, [0; DropReason::ALL.len()]);

    let (mixed, _) = normalize_all(vec![
        one(vec![kindless_g2(&[1], &[1, 2, 3, 4])]),
        one(vec![
            kindless_g2(&[2], &[5, 6, 7, 8]),
            remove_in(&[1, 2], 2),
            window_g2(&[3], &[9, 10, 11, 12]),
        ]),
    ]);
    let mut mixed_state = LiveState::new();
    for batch in &mixed {
        mixed_state.apply(batch);
    }
    assert_eq!(mixed_state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(
        mixed_state.group_copies(Some(0), KvCacheTier::Device, 2, 2),
        0
    );
    assert_eq!(snapshot_hashes(&mixed_state), vec![3]);

    let (pre_store, _) = normalize_all(vec![
        one(vec![
            store(&[100], None, &[1, 2, 3, 4]),
            kindless_g2(&[1], &[1, 2, 3, 4]),
        ]),
        one(vec![remove_in(&[1], 2), window_g2(&[3], &[9, 10, 11, 12])]),
    ]);
    assert_eq!(removed(&pre_store[1].events[0]).group_idx, None);
    let mut pre_state = LiveState::new();
    for batch in &pre_store {
        pre_state.apply(batch);
    }
    assert_eq!(pre_state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(snapshot_hashes(&pre_state), vec![3, 100]);
}

#[test]
fn new_kindless_store_does_not_replenish_older_groups_shared_budget() {
    use crate::kv_state::LiveState;

    let kindless = |hashes: &[i64], group: u32| {
        with(
            with(
                store(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let bad_window = |hashes: &[i64], group: u32| {
        with(
            with(
                window(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "parent_block_hash",
            json!("bad"),
        )
    };
    let ungrouped_remove = |hashes: &[i64]| with(remove(hashes), "group_idx", Value::Null);

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            kindless(&[1], 2),
            kindless(&[1], 3),
            ungrouped_remove(&[1]),
            kindless(&[1], 4),
        ]),
        one(vec![bad_window(&[9], 2), bad_window(&[9], 3)]),
        one(vec![remove_in(&[1], 2), remove_in(&[1], 3)]),
        one(vec![remove_in(&[1], 4)]),
    ]);
    assert_eq!(batches[2].events.len(), 1, "{:?}", batches[2].events);
    assert_eq!(removed(&batches[2].events[0]).block_hashes, vec![1]);
    assert_eq!(batches[3].events.len(), 1, "{:?}", batches[3].events);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    let mut state = LiveState::new();
    for batch in &batches[..3] {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 1);
    state.apply(&batches[3]);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 0);

    let (nested, nested_norm) = normalize_all(vec![
        one(vec![
            kindless(&[1], 2),
            kindless(&[1], 3),
            ungrouped_remove(&[1]),
            kindless(&[1], 4),
            kindless(&[1], 5),
            ungrouped_remove(&[1]),
            kindless(&[1], 6),
        ]),
        one(vec![
            bad_window(&[9], 2),
            bad_window(&[9], 4),
            bad_window(&[9], 5),
        ]),
        one(vec![
            remove_in(&[1], 2),
            remove_in(&[1], 4),
            remove_in(&[1], 5),
        ]),
    ]);
    assert_eq!(nested[2].events.len(), 2, "{:?}", nested[2].events);
    assert_eq!(
        nested_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    let mut nested_state = LiveState::new();
    for batch in &nested {
        nested_state.apply(batch);
    }
    assert_eq!(nested_state.copies(Some(0), KvCacheTier::Device, 1), 1);

    let (newest, newest_norm) = normalize_all(vec![
        one(vec![
            kindless(&[1], 2),
            kindless(&[1], 3),
            ungrouped_remove(&[1]),
            kindless(&[1], 2),
        ]),
        one(vec![bad_window(&[9], 2), bad_window(&[9], 3)]),
        one(vec![remove_in(&[1], 2), remove_in(&[1], 3)]),
    ]);
    assert_eq!(newest[2].events.len(), 2, "{:?}", newest[2].events);
    assert_eq!(
        newest_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        0
    );
}

#[test]
fn explicit_main_removal_prefers_explicit_copy_over_ambiguous_fallback() {
    use crate::kv_state::LiveState;

    let kindless = |hashes: &[i64], group: u32| {
        with(
            with(
                store(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let bad_window = |hashes: &[i64], group: u32| {
        with(
            with(
                window(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "parent_block_hash",
            json!("bad"),
        )
    };
    let ungrouped_remove = |hashes: &[i64]| with(remove(hashes), "group_idx", Value::Null);

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            kindless(&[1], 2),
            kindless(&[1], 0),
            ungrouped_remove(&[1]),
        ]),
        one(vec![store(&[1], None, &[1, 2, 3, 4]), bad_window(&[9], 2)]),
        one(vec![
            remove_in(&[1], 0),
            remove_in(&[1], 2),
            remove_in(&[1], 2),
        ]),
    ]);
    assert_eq!(batches[2].events.len(), 2, "{:?}", batches[2].events);
    assert_eq!(removed(&batches[2].events[0]).group_idx, Some(0));
    assert_eq!(removed(&batches[2].events[1]).group_idx, Some(2));
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 0);
}

#[test]
fn window_only_switch_to_main_retires_fallback_credits() {
    use crate::kv_state::LiveState;

    let kindless_g2 = |hashes: &[i64], tokens: &[u32]| {
        with(
            with(store(hashes, None, tokens), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let window_g2 =
        |hashes: &[i64], tokens: &[u32]| with(window(hashes, None, tokens), "group_idx", json!(2));
    let bad_window_g2 = |hashes: &[i64]| {
        with(
            window_g2(hashes, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        )
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![kindless_g2(&[1], &[1, 2, 3, 4])]),
        one(vec![window_g2(&[2], &[5, 6, 7, 8])]),
        one(vec![store(&[1], None, &[1, 2, 3, 4])]),
        one(vec![remove_in(&[1], 2)]),
    ]);
    assert_eq!(batches[3].events.len(), 1, "{:?}", batches[3].events);
    let ev = removed(&batches[3].events[0]);
    assert_eq!(ev.block_hashes, vec![1]);
    assert_eq!(ev.group_idx, Some(2));
    assert_eq!(normalizer.counts().group_removals, 1);
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 2, 1), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 2, 2), 1);

    let (same_batch, same_norm) = normalize_all(vec![
        one(vec![kindless_g2(&[1], &[1, 2, 3, 4])]),
        one(vec![window_g2(&[2], &[5, 6, 7, 8])]),
        one(vec![remove_in(&[1], 2), store(&[1], None, &[1, 2, 3, 4])]),
    ]);
    assert_eq!(same_batch[2].events.len(), 2, "{:?}", same_batch[2].events);
    assert_eq!(removed(&same_batch[2].events[0]).group_idx, Some(2));
    assert_eq!(same_norm.counts().group_removals, 1);
    let mut same_state = LiveState::new();
    for batch in &same_batch {
        same_state.apply(batch);
    }
    assert_eq!(same_state.copies(Some(0), KvCacheTier::Device, 1), 1);

    let (suppressed, sup_norm) = normalize_all(vec![
        one(vec![kindless_g2(&[1], &[1, 2, 3, 4])]),
        one(vec![bad_window_g2(&[9])]),
        one(vec![store(&[1], None, &[1, 2, 3, 4])]),
        one(vec![remove_in(&[1], 2)]),
    ]);
    assert_eq!(suppressed[3].events.len(), 1, "{:?}", suppressed[3].events);
    assert_eq!(
        sup_norm.counts().dropped(DropReason::NonMainAttentionGroup),
        0
    );
    let mut sup_state = LiveState::new();
    for batch in &suppressed {
        sup_state.apply(batch);
    }
    assert_eq!(sup_state.copies(Some(0), KvCacheTier::Device, 1), 1);
}

#[test]
fn nameless_non_main_store_does_not_flip_main_shown() {
    use crate::kv_state::LiveState;

    let nameless_window = with(
        window(&[99], None, &[9, 10, 11, 12]),
        "group_idx",
        Value::Null,
    );
    let kindless_g2 = with(
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let window_g2 = with(window(&[2], None, &[5, 6, 7, 8]), "group_idx", json!(2));

    let (batches, normalizer) = normalize_all(vec![
        one(vec![nameless_window]),
        one(vec![kindless_g2]),
        one(vec![window_g2]),
        one(vec![store(&[1], None, &[1, 2, 3, 4])]),
        one(vec![remove_in(&[1], 2)]),
    ]);
    assert_eq!(batches[4].events.len(), 1, "{:?}", batches[4].events);
    let ev = removed(&batches[4].events[0]);
    assert_eq!(ev.block_hashes, vec![1]);
    assert_eq!(ev.group_idx, Some(2));
    assert_eq!(normalizer.counts().group_removals, 1);

    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 2, 1), 0);
}

#[test]
fn ungrouped_main_store_in_batch_preserves_fallback_credits_without_window_restart() {
    use crate::kv_state::LiveState;

    let nameless_window = with(
        window(&[99], None, &[9, 10, 11, 12]),
        "group_idx",
        Value::Null,
    );
    let kindless_g2 = with(
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let window_g2 = with(window(&[2], None, &[5, 6, 7, 8]), "group_idx", json!(2));
    let ungrouped_main = with(
        store(&[3], None, &[9, 10, 11, 12]),
        "group_idx",
        Value::Null,
    );

    let (batches, normalizer) = normalize_all(vec![
        one(vec![nameless_window, kindless_g2]),
        one(vec![window_g2, ungrouped_main]),
        one(vec![remove_in(&[1], 2)]),
    ]);
    assert_eq!(batches[2].events.len(), 1, "{:?}", batches[2].events);
    let ev = removed(&batches[2].events[0]);
    assert_eq!(ev.block_hashes, vec![1]);
    assert_eq!(ev.group_idx, None);

    assert_eq!(batches[1].events.len(), 2, "{:?}", batches[1].events);
    assert!(stored(&batches[1].events[0]).blocks[0].token_ids.is_empty());
    assert_eq!(normalizer.counts().window_only_stores, 0);
    assert_eq!(normalizer.counts().group_stores, 1);

    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 3), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 99), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 2, 2), 1);
}

#[test]
fn nameless_non_main_store_excluded_from_tier_accounting() {
    use crate::kv_state::LiveState;

    let window_g1 =
        |hashes: &[i64], tokens: &[u32]| with(window(hashes, None, tokens), "group_idx", json!(1));
    let kindless_g2 = with(
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let nameless_window = with(window(&[1], None, &[1, 2, 3, 4]), "group_idx", Value::Null);
    let ungrouped_remove = with(remove(&[1]), "group_idx", Value::Null);
    let bad_window_g2 = with(
        with(window(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "parent_block_hash",
        json!("bad"),
    );

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            window_g1(&[99], &[9, 10, 11, 12]),
            kindless_g2,
            nameless_window,
        ]),
        one(vec![ungrouped_remove]),
        one(vec![window_g1(&[1], &[1, 2, 3, 4])]),
        one(vec![bad_window_g2]),
        one(vec![remove_in(&[1], 2)]),
    ]);
    assert!(batches[4].events.is_empty(), "{:?}", batches[4].events);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    assert_eq!(normalizer.counts().duplicate_stores, 0);

    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 1), 1);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 99), 1);
}

#[test]
fn snapshot_preserves_fallback_main_lane_identity() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let kindless_g2 = |hashes: &[i64], tokens: &[u32]| {
        with(
            with(store(hashes, None, tokens), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let window_g2 =
        |hashes: &[i64], tokens: &[u32]| with(window(hashes, None, tokens), "group_idx", json!(2));

    let (batches, _) = normalize_all(vec![
        one(vec![
            store(&[100], None, &[1, 2, 3, 4]),
            kindless_g2(&[1], &[1, 2, 3, 4]),
        ]),
        one(vec![window_g2(&[9], &[5, 6, 7, 8])]),
        one(vec![store(&[1], None, &[1, 2, 3, 4])]),
        one(vec![remove_in(&[1], 2)]),
    ]);
    let mut live_state = LiveState::new();
    live_state.apply(&batches[0]);
    live_state.apply(&batches[1]);
    let mut snap_state = LiveState::new();
    let chunks: Vec<_> = SnapshotChunks::at(live_state.snapshot(), 2, 2.0, 0).collect();
    let hash1_group = chunks
        .iter()
        .flat_map(|c| &c.events)
        .find_map(|e| match &e.data {
            Some(kv_cache_event::Data::Stored(s)) if s.blocks.iter().any(|b| b.block_hash == 1) => {
                Some(s.group_idx)
            }
            _ => None,
        });
    assert_eq!(hash1_group, Some(None));
    for chunk in &chunks {
        snap_state.apply(chunk);
    }
    assert_eq!(snap_state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(
        snap_state.group_copies(Some(0), KvCacheTier::Device, 2, 1),
        0
    );
    for batch in &batches[2..] {
        live_state.apply(batch);
        snap_state.apply(batch);
    }
    assert_eq!(live_state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(snap_state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(
        snap_state.group_copies(Some(0), KvCacheTier::Device, 2, 9),
        1
    );

    let (wo_batches, _) = normalize_all(vec![
        one(vec![kindless_g2(&[1], &[1, 2, 3, 4])]),
        one(vec![window_g2(&[2], &[5, 6, 7, 8])]),
    ]);
    let mut wo_state = LiveState::new();
    for batch in &wo_batches {
        wo_state.apply(batch);
    }
    let wo_hash1_group = SnapshotChunks::at(wo_state.snapshot(), 2, 2.0, 0)
        .flat_map(|c| c.events)
        .find_map(|e| match e.data {
            Some(kv_cache_event::Data::Stored(s)) if s.blocks.iter().any(|b| b.block_hash == 1) => {
                Some(s.group_idx)
            }
            _ => None,
        });
    assert_eq!(wo_hash1_group, Some(Some(2)));
}

#[test]
fn unresolved_kindless_group_tracking_is_bounded_by_cap() {
    use crate::kv_state::LiveState;

    let kindless = |hashes: &[i64], group: u32| {
        with(
            with(
                store(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let bad_window = |hashes: &[i64], group: u32| {
        with(
            with(
                window(hashes, None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "parent_block_hash",
            json!("bad"),
        )
    };
    let ungrouped_remove = |hashes: &[i64]| with(remove(hashes), "group_idx", Value::Null);

    let mut setup = vec![kindless(&[1], 100)];
    for group in 101u32..=150 {
        setup.push(kindless(&[1], group));
        setup.push(ungrouped_remove(&[1]));
    }
    let mut normalizer = Normalizer::new();
    let mut event_id = 0u64;
    let b0 = normalize(&mut normalizer, one(setup), 0, &mut event_id);
    let tracked: usize = normalizer.ranks[&0].tiers[&(KvCacheTier::Device as i32)].kindless_copies
        [&1]
        .eras
        .iter()
        .map(|era| era.groups.len())
        .sum();
    assert_eq!(tracked, KINDLESS_GROUPS_CAP);
    let b1 = normalize(
        &mut normalizer,
        one(vec![bad_window(&[9], 100), bad_window(&[9], 150)]),
        1,
        &mut event_id,
    );
    let b2 = normalize(
        &mut normalizer,
        one(vec![remove_in(&[1], 100), remove_in(&[1], 150)]),
        2,
        &mut event_id,
    );
    assert_eq!(b2.events.len(), 1, "{:?}", b2.events);
    assert_eq!(removed(&b2.events[0]).group_idx, Some(150));
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    let mut state = LiveState::new();
    for batch in [&b0, &b1, &b2] {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 0);
}

#[test]
fn counts_dropped_fixed_array_and_self_ref_scratch_reuse() {
    let mut a = Counts {
        forwarded_stored: 20,
        forwarded_removed: 21,
        forwarded_cleared: 22,
        duplicate_stores: 23,
        bigram_stores: 24,
        hash_checked: 25,
        hash_mismatch: 26,
        hash_unverifiable: 27,
        window_only_stores: 28,
        tail_aligned_stores: 29,
        group_stores: 30,
        group_removals: 31,
        dropped: [0; DropReason::ALL.len()],
    };
    let mut b = Counts {
        forwarded_stored: 3,
        forwarded_removed: 4,
        forwarded_cleared: 5,
        duplicate_stores: 6,
        bigram_stores: 7,
        hash_checked: 8,
        hash_mismatch: 9,
        hash_unverifiable: 10,
        window_only_stores: 11,
        tail_aligned_stores: 12,
        group_stores: 13,
        group_removals: 14,
        dropped: [0; DropReason::ALL.len()],
    };
    let all = [
        DropReason::UnknownType,
        DropReason::UnsupportedOwnership,
        DropReason::NonLocalLocality,
        DropReason::UnknownMedium,
        DropReason::NonMainAttentionGroup,
        DropReason::UnalignedBlocks,
        DropReason::SelfReferencingHashes,
        DropReason::Placeholder,
        DropReason::Malformed,
        DropReason::WideToken,
    ];
    for (idx, reason) in all.into_iter().enumerate() {
        a.dropped[reason as usize] = idx as u64 + 1;
        b.dropped[reason as usize] = 10;
    }
    a.add(&b);
    assert_eq!(
        a,
        Counts {
            forwarded_stored: 23,
            forwarded_removed: 25,
            forwarded_cleared: 27,
            duplicate_stores: 29,
            bigram_stores: 31,
            hash_checked: 33,
            hash_mismatch: 35,
            hash_unverifiable: 37,
            window_only_stores: 39,
            tail_aligned_stores: 41,
            group_stores: 43,
            group_removals: 45,
            dropped: a.dropped,
        }
    );
    for (idx, reason) in all.into_iter().enumerate() {
        assert_eq!(a.dropped(reason), idx as u64 + 11);
    }

    let (batches, normalizer) = normalize_all(vec![one(vec![
        store(&[1, 1], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        store(&[1, 2], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        window(&[3, 3], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        window(&[3, 4], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
    ])]);
    assert_eq!(batches[0].events.len(), 2);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::SelfReferencingHashes),
        2
    );
    assert_eq!(normalizer.counts().forwarded_stored, 2);
}

#[test]
fn positional_events_decode_via_deserialize_owned_and_binary_tags() {
    use rmpv::Value as V;

    let value = one(vec![
        json!([
            "BlockStored",
            [10, 20],
            5,
            [1, 2, 3, 4, 5, 6, 7, 8],
            4,
            null,
            "GPU",
            "adapter-a",
            null,
            0,
            "full_attention",
            null,
            "LOCAL"
        ]),
        json!(["BlockRemoved", [10, 20], "GPU", 0, "LOCAL"]),
        json!(["AllBlocksCleared", "engine"]),
        json!(["UnknownFutureEvent", 123]),
    ]);
    let bytes = rmp_serde::to_vec_named(&value).expect("encodes");
    let from_slice: WireBatch = rmp_serde::from_slice(&bytes).expect("from_slice");
    let from_read: WireBatch = rmp_serde::from_read(bytes.as_slice()).expect("from_read");
    let from_value: WireBatch = serde_json::from_value(value).expect("from_value");
    let escaped = r#"[1700000000.5,[["Block\u0053tored",[10,20],5,[1,2,3,4,5,6,7,8],4,null,"GPU","adapter-a",null,0,"full_attention",null,"LOCAL"],["Block\u0052emoved",[10,20],"GPU",0,"LOCAL"],["AllBlocks\u0043leared","engine"],["UnknownFutureEvent",123]],0]"#;
    let from_escaped: WireBatch = serde_json::from_str(escaped).expect("from_str escaped");

    assert_eq!(from_read.events, from_slice.events);
    assert_eq!(from_value.events, from_slice.events);
    assert_eq!(from_escaped.events, from_slice.events);
    assert_eq!(from_slice.events.len(), 4);
    assert!(matches!(from_slice.events[0], WireEvent::BlockStored(_)));
    assert!(matches!(from_slice.events[1], WireEvent::BlockRemoved(_)));
    assert!(matches!(
        from_slice.events[2],
        WireEvent::AllBlocksCleared {
            ownership: Some(ref owner)
        } if owner == "engine"
    ));
    assert_eq!(from_slice.events[3], WireEvent::Unknown);

    let bin_ok = mp_batch(vec![V::Array(vec![
        V::Binary(b"BlockRemoved".to_vec()),
        V::Array(vec![V::from(7)]),
    ])]);
    assert!(matches!(
        bin_ok.events.as_slice(),
        [WireEvent::BlockRemoved(r)] if r.block_hashes == [BlockHash(7)]
    ));

    let bad_utf8 = V::Array(vec![
        V::from(1_700_000_000.5_f64),
        V::Array(vec![V::Array(vec![V::Binary(vec![0xff])])]),
        V::from(0),
    ]);
    let mut bad_bytes = Vec::new();
    rmpv::encode::write_value(&mut bad_bytes, &bad_utf8).expect("encodes");
    let slice_err = rmp_serde::from_slice::<WireBatch>(&bad_bytes)
        .err()
        .expect("invalid UTF-8 tag fails from_slice");
    assert!(
        slice_err.to_string().contains("an event tag"),
        "{slice_err}"
    );
    let read_err = rmp_serde::from_read::<_, WireBatch>(bad_bytes.as_slice())
        .err()
        .expect("invalid UTF-8 tag fails from_read");
    assert!(read_err.to_string().contains("an event tag"), "{read_err}");
}

#[test]
fn any_handles_option_visitors_and_read_pair_stops_at_none() {
    use serde::de::{
        value::{Error as ValError, SeqDeserializer},
        DeserializeSeed, IntoDeserializer,
    };

    struct StrictSeq {
        items: std::vec::IntoIter<u64>,
        done: bool,
    }
    impl<'de> SeqAccess<'de> for StrictSeq {
        type Error = ValError;
        fn next_element_seed<T: DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            assert!(!self.done, "SeqAccess polled after Ok(None)");
            match self.items.next() {
                Some(v) => seed.deserialize(v.into_deserializer()).map(Some),
                None => {
                    self.done = true;
                    Ok(None)
                }
            }
        }
    }

    for (input, expected) in [
        (vec![], None),
        (vec![1], None),
        (vec![1, 2], Some((Loose::Unsigned(1), Loose::Unsigned(2)))),
        (vec![1, 2, 3], None),
        (vec![1, 2, 3, 4], None),
    ] {
        let mut seq = StrictSeq {
            items: input.into_iter(),
            done: false,
        };
        assert_eq!(read_pair(&mut seq).expect("read_pair"), expected);
    }

    struct OptionDe(Option<Vec<i64>>);
    impl<'de> Deserializer<'de> for OptionDe {
        type Error = ValError;
        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            match self.0 {
                None => visitor.visit_none(),
                Some(items) => visitor.visit_some(SeqDeserializer::new(items.into_iter())),
            }
        }
        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    let none: Any<Hashes> = Deserialize::deserialize(OptionDe(None)).expect("visit_none");
    assert_eq!(none.0, None);
    let some: Any<Hashes> =
        Deserialize::deserialize(OptionDe(Some(vec![7, 8]))).expect("visit_some");
    assert_eq!(some.0, Some(vec![BlockHash(7), BlockHash(8)]));

    let any_res: Result<Any<Hashes>, ValError> =
        Deserialize::deserialize(1u128.into_deserializer());
    let any_err = any_res.err().expect("128-bit integer is rejected by Any");
    assert!(
        any_err.to_string().contains("a KV event field"),
        "{any_err}"
    );

    let tag_err = serde_json::from_str::<EventTag>("5")
        .err()
        .expect("numeric event tag is rejected");
    assert!(tag_err.to_string().contains("an event tag"), "{tag_err}");

    struct DefaultField;
    impl DecodeField for DefaultField {
        type Out = Option<u64>;
    }
    assert_eq!(DefaultField::atom(Raw::U(7)), None);
    let mut drain = StrictSeq {
        items: vec![1, 2, 3].into_iter(),
        done: false,
    };
    assert_eq!(DefaultField::seq(&mut drain).expect("default seq"), None);
    assert!(drain.done, "default DecodeField::seq drains its SeqAccess");

    assert_eq!(tier_of(Some("gpu")), Some(KvCacheTier::Device));
    assert_eq!(tier_of(Some("cpu_pinned")), Some(KvCacheTier::Host));
    assert_eq!(tier_of(Some("disk")), Some(KvCacheTier::Disk));
    assert_eq!(tier_of(Some("external")), Some(KvCacheTier::External));
    assert_eq!(tier_of(Some("VERY_LONG_UNKNOWN_MEDIUM")), None);
    assert_eq!(tier_of(Some("g\u{00e9}u")), None);
    assert_eq!(tier_of(Some("")), None);
}

#[test]
fn prealloc_caps_hints_by_one_mib_budget() {
    assert_eq!(prealloc::<u32>(None), 0);
    assert_eq!(prealloc::<u32>(Some(0)), 0);
    assert_eq!(prealloc::<u32>(Some(8)), 8);
    assert_eq!(prealloc::<u64>(Some(usize::MAX)), (1 << 20) / 8);
    assert_eq!(prealloc::<[u8; 3]>(Some(usize::MAX)), (1 << 20) / 3);
    assert_eq!(prealloc::<()>(Some(usize::MAX)), 1 << 20);
}

#[test]
fn hash_only_group_store_retains_learned_kind_for_fresh_snapshot_subscriber() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let ungrouped_main = with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", Value::Null);
    let window_g2 = with(
        with(window(&[9], None, &[5, 6, 7, 8]), "group_idx", json!(2)),
        "kv_cache_spec_sliding_window",
        json!(128),
    );
    let kindless_g2 = with(
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );

    let (batches, _) = normalize_all(vec![
        one(vec![ungrouped_main]),
        one(vec![window_g2]),
        one(vec![remove_in(&[9], 2)]),
        one(vec![kindless_g2]),
        one(vec![remove_in(&[1], 2)]),
    ]);

    let mut live_state = LiveState::new();
    for batch in &batches[..3] {
        live_state.apply(batch);
    }
    let cut = batches[2].sequence_number;
    let snapshot: Vec<_> = SnapshotChunks::at(live_state.snapshot(), cut, 3.0, 0).collect();
    let live_tail: Vec<_> = batches
        .iter()
        .filter(|batch| batch.sequence_number > cut)
        .collect();
    assert_eq!(live_tail.len(), 2);

    // Fresh worker mirroring `smg_worker::kv_events::apply` (`GroupsShown` + tokenless drop on Main).
    let mut non_main_groups = FxHashSet::default();
    let mut main_copies: FxHashMap<i64, u32> = FxHashMap::default();
    let mut group_copies: FxHashMap<(u32, i64), u32> = FxHashMap::default();
    let mut tokenless_main = 0u64;
    for batch in snapshot.iter().chain(live_tail.iter().copied()) {
        for ev in &batch.events {
            if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                if let (Some(kind), Some(g)) = (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                    if !MAIN_ATTENTION_KINDS.contains(&kind) {
                        non_main_groups.insert(g);
                    }
                }
            }
        }
        for ev in &batch.events {
            match &ev.data {
                Some(kv_cache_event::Data::Stored(s)) => {
                    let is_group = match (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                        (Some(kind), Some(g)) if !MAIN_ATTENTION_KINDS.contains(&kind) => {
                            non_main_groups.insert(g);
                            Some(g)
                        }
                        (None, Some(g)) if non_main_groups.contains(&g) => Some(g),
                        _ => None,
                    };
                    if let Some(g) = is_group {
                        for b in &s.blocks {
                            *group_copies.entry((g, b.block_hash)).or_default() += 1;
                        }
                    } else if s.blocks.iter().any(|b| b.token_ids.is_empty()) {
                        tokenless_main += 1;
                    } else {
                        for b in &s.blocks {
                            *main_copies.entry(b.block_hash).or_default() += 1;
                        }
                    }
                }
                Some(kv_cache_event::Data::Removed(r)) => {
                    if let Some(g) = r.group_idx.filter(|g| non_main_groups.contains(g)) {
                        for &h in &r.block_hashes {
                            if let Some(c) = group_copies.get_mut(&(g, h)) {
                                *c = c.saturating_sub(1);
                            }
                        }
                    } else {
                        for &h in &r.block_hashes {
                            if let Some(c) = main_copies.get_mut(&h) {
                                *c = c.saturating_sub(1);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let hash_only = stored(&batches[3].events[0]);
    assert!(hash_only.blocks[0].token_ids.is_empty());
    assert_eq!(
        hash_only.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(hash_only.kv_cache_spec_sliding_window, Some(128));
    assert_eq!(tokenless_main, 0);
    assert_eq!(main_copies.get(&1).copied().unwrap_or(0), 1);
    assert_eq!(group_copies.get(&(2, 1)).copied().unwrap_or(0), 0);

    let mut snap_state = LiveState::new();
    for batch in snapshot.iter().chain(live_tail.iter().copied()) {
        snap_state.apply(batch);
    }
    assert_eq!(snap_state.copies(Some(0), KvCacheTier::Device, 1), 1);
    assert_eq!(
        snap_state.group_copies(Some(0), KvCacheTier::Device, 2, 1),
        0
    );
}

#[test]
fn nameless_non_main_parent_preserves_bounded_cache_salt_without_copies() {
    use crate::kv_state::LiveState;

    let nameless_salted = |hash: i64, salt: &str| {
        with(
            with(
                window(&[hash], None, &[1, 2, 3, 4]),
                "group_idx",
                Value::Null,
            ),
            "extra_keys",
            json!([[salt]]),
        )
    };
    let kindless_child = |hash: i64, parent: i64| {
        with(
            with(
                store(&[hash], Some(parent), &[5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![nameless_salted(1, "tenant-a")]),
        one(vec![kindless_child(2, 1)]),
        one(vec![with(remove(&[1]), "group_idx", Value::Null)]),
        one(vec![kindless_child(3, 1)]),
        one(vec![with(
            store(&[10], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["tenant-real"]]),
        )]),
        one(vec![nameless_salted(10, "tenant-bogus")]),
        one(vec![kindless_child(11, 10)]),
    ]);

    assert_eq!(
        stored(&batches[1].events[0]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    assert_eq!(stored(&batches[3].events[0]).cache_salt, None);
    assert_eq!(
        stored(&batches[6].events[0]).cache_salt.as_deref(),
        Some("tenant-real")
    );
    let tier = &normalizer.ranks[&0].tiers[&(KvCacheTier::Device as i32)];
    assert!(!tier.copies.contains_key(&1));
    assert_eq!(tier.copies.get(&10).copied(), Some(1));
    assert_eq!(normalizer.counts().duplicate_stores, 0);

    let mut state = LiveState::new();
    for batch in &batches[..2] {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 0);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 2), 1);

    let mut cap_events = Vec::new();
    for i in 0..300_i64 {
        cap_events.push(nameless_salted(1000 + i, &format!("tenant-{i}")));
    }
    let (cap_batches, _) = normalize_all(vec![
        one(cap_events),
        one(vec![kindless_child(5000, 1000), kindless_child(5001, 1299)]),
    ]);
    assert_eq!(stored(&cap_batches[1].events[0]).cache_salt, None);
    assert_eq!(
        stored(&cap_batches[1].events[1]).cache_salt.as_deref(),
        Some("tenant-299")
    );
}

#[test]
fn nameless_non_main_store_runs_hash_check_without_overwriting_resident_digest() {
    use crate::engine_hash::sglang_chain;

    let chain = sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None);
    let (root, child) = (chain[0].1, chain[1].1);
    let nameless_bad_child = with(
        window(&[child.wrapping_add(1)], Some(root), &[5, 6, 7, 8]),
        "group_idx",
        Value::Null,
    );
    let nameless_bad_collide = with(
        window(&[root], None, &[9, 9, 9, 9]),
        "group_idx",
        Value::Null,
    );
    let valid_child = store(&[child], Some(root), &[5, 6, 7, 8]);

    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    let batch = normalize(
        &mut normalizer,
        one(vec![
            store(&[root], None, &[1, 2, 3, 4]),
            nameless_bad_child,
            nameless_bad_collide,
            valid_child,
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(batch.events.len(), 4);
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (4, 2, 0)
    );
    let tier = &normalizer.ranks[&0].tiers[&(KvCacheTier::Device as i32)];
    assert_eq!(tier.copies.get(&root).copied(), Some(1));
    assert!(!tier.copies.contains_key(&child.wrapping_add(1)));
}

#[test]
fn exhausted_era_prunes_shadow_window_entries_for_other_groups() {
    let ungrouped_main = with(store(&[99], None, &[1, 2, 3, 4]), "group_idx", Value::Null);
    let kindless = |group: u32| {
        with(
            with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(group)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let window_in = |group: u32| with(window(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(group));
    let ungrouped_remove = with(remove(&[1]), "group_idx", Value::Null);

    let mut batches = vec![one(vec![ungrouped_main, kindless(10)])];
    let mut a = 10u32;
    let mut next_group = 11u32;
    for _ in 0..64 {
        let b = next_group;
        let c = next_group + 1;
        next_group += 2;
        batches.push(one(vec![kindless(b)]));
        batches.push(one(vec![window_in(a)]));
        batches.push(one(vec![ungrouped_remove.clone()]));
        batches.push(one(vec![kindless(c)]));
        batches.push(one(vec![remove_in(&[1], b)]));
        batches.push(one(vec![remove_in(&[1], a)]));
        a = c;
    }

    let (_, normalizer) = normalize_all(batches);
    let entry = &normalizer.ranks[&0].tiers[&(KvCacheTier::Device as i32)].kindless_copies[&1];
    assert!(
        entry.windows.is_empty(),
        "stale window shadow entries leaked: len={}",
        entry.windows.len()
    );
}

#[test]
fn rejected_group_store_does_not_overwrite_advertised_sliding_window() {
    let window_g2 = with(
        with(window(&[9], None, &[5, 6, 7, 8]), "group_idx", json!(2)),
        "kv_cache_spec_sliding_window",
        json!(128),
    );
    let bad_self_ref_window_zero = with(
        with(window(&[7], Some(7), &[1, 2, 3, 4]), "group_idx", json!(2)),
        "kv_cache_spec_sliding_window",
        json!(0),
    );
    let bad_placeholder_window_zero = with(
        with(window(&[], None, &[]), "group_idx", json!(2)),
        "kv_cache_spec_sliding_window",
        json!(0),
    );
    let bad_malformed_window_zero = with(
        with(
            with(window(&[8], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
            "kv_cache_spec_sliding_window",
            json!(0),
        ),
        "parent_block_hash",
        json!("bad"),
    );
    let bad_self_ref_main_on_g2 = with(store(&[6], Some(6), &[1, 2, 3, 4]), "group_idx", json!(2));
    let kindless_g2 = with(
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );

    let (batches, normalizer) = normalize_all(vec![
        one(vec![store(&[1], None, &[1, 2, 3, 4]), window_g2]),
        one(vec![bad_self_ref_window_zero]),
        one(vec![kindless_g2.clone()]),
        one(vec![bad_placeholder_window_zero]),
        one(vec![bad_malformed_window_zero]),
        one(vec![bad_self_ref_main_on_g2]),
        one(vec![kindless_g2]),
    ]);

    assert!(batches[1].events.is_empty());
    assert_eq!(batches[2].events.len(), 1);
    assert!(batches[3].events.is_empty());
    assert!(batches[4].events.is_empty());
    assert!(batches[5].events.is_empty());
    assert_eq!(batches[6].events.len(), 1);
    for idx in [2, 6] {
        let kindless = stored(&batches[idx].events[0]);
        assert!(kindless.blocks[0].token_ids.is_empty());
        assert_eq!(
            kindless.kv_cache_spec_kind.as_deref(),
            Some("sliding_window")
        );
        assert_eq!(kindless.kv_cache_spec_sliding_window, Some(128));
    }
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::SelfReferencingHashes), 2);
    assert_eq!(counts.dropped(DropReason::Placeholder), 1);
    assert_eq!(counts.dropped(DropReason::Malformed), 1);
}

#[test]
fn nameless_non_main_hash_verification_preserves_namespaces_across_cap() {
    use crate::engine_hash::{sglang_chain, sglang_salt_seed};

    let tokens_a: Vec<u32> = (0..(258 * 4)).collect();
    let chain_a = sglang_chain(&tokens_a, 4, Some(&sglang_salt_seed("tenant-a")));
    let hashes_a: Vec<i64> = chain_a.iter().map(|&(_, h)| h).collect();

    let nameless_257 = with(
        with(
            window(&hashes_a[..257], None, &tokens_a[..(257 * 4)]),
            "group_idx",
            Value::Null,
        ),
        "cache_salt",
        json!("tenant-a"),
    );
    let child_of_257 = with(
        with(
            store(
                &[hashes_a[257]],
                Some(hashes_a[256]),
                &tokens_a[(257 * 4)..],
            ),
            "group_idx",
            Value::Null,
        ),
        "kv_cache_spec_kind",
        Value::Null,
    );

    let tokens_b: Vec<u32> = (10_000..(10_000 + 258 * 4)).collect();
    let chain_b = sglang_chain(&tokens_b, 4, Some(&sglang_salt_seed("tenant-b")));
    let hashes_b: Vec<i64> = chain_b.iter().map(|&(_, h)| h).collect();

    let nameless_root_b = with(
        with(
            window(&[hashes_b[0]], None, &tokens_b[..4]),
            "group_idx",
            Value::Null,
        ),
        "cache_salt",
        json!("tenant-b"),
    );
    let nameless_256_child_b = with(
        window(
            &hashes_b[1..257],
            Some(hashes_b[0]),
            &tokens_b[4..(257 * 4)],
        ),
        "group_idx",
        Value::Null,
    );
    let final_child_b = with(
        with(
            store(
                &[hashes_b[257]],
                Some(hashes_b[256]),
                &tokens_b[(257 * 4)..],
            ),
            "group_idx",
            Value::Null,
        ),
        "kv_cache_spec_kind",
        Value::Null,
    );

    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    let b0 = normalize(&mut normalizer, one(vec![nameless_257]), 0, &mut event_id);
    let b1 = normalize(&mut normalizer, one(vec![child_of_257]), 1, &mut event_id);
    let b2 = normalize(
        &mut normalizer,
        one(vec![nameless_root_b]),
        2,
        &mut event_id,
    );
    let b3 = normalize(
        &mut normalizer,
        one(vec![nameless_256_child_b]),
        3,
        &mut event_id,
    );
    let b4 = normalize(&mut normalizer, one(vec![final_child_b]), 4, &mut event_id);

    assert_eq!(b0.events.len(), 1);
    assert_eq!(
        stored(&b1.events[0]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    assert_eq!(b2.events.len(), 1);
    assert_eq!(
        stored(&b3.events[0]).cache_salt.as_deref(),
        Some("tenant-b")
    );
    assert_eq!(
        stored(&b4.events[0]).cache_salt.as_deref(),
        Some("tenant-b")
    );
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (258 * 2, 0, 0)
    );
}

#[test]
fn window_only_switch_to_main_preserves_nameless_parent_metadata() {
    use crate::engine_hash::{sglang_chain, sglang_salt_seed};

    let win_chain = sglang_chain(&[9, 9, 9, 9], 4, None);
    let win_hash = win_chain[0].1;
    let chain = sglang_chain(
        &[1, 2, 3, 4, 5, 6, 7, 8],
        4,
        Some(&sglang_salt_seed("tenant-a")),
    );
    let (root, child) = (chain[0].1, chain[1].1);

    let grouped_window = with(
        window(&[win_hash], None, &[9, 9, 9, 9]),
        "group_idx",
        json!(2),
    );
    let nameless_salted = with(
        with(
            window(&[root], None, &[1, 2, 3, 4]),
            "group_idx",
            Value::Null,
        ),
        "cache_salt",
        json!("tenant-a"),
    );
    let kindless_child = with(
        with(
            store(&[child], Some(root), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "kv_cache_spec_kind",
        Value::Null,
    );

    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    let _ = normalize(&mut normalizer, one(vec![grouped_window]), 0, &mut event_id);
    let _ = normalize(
        &mut normalizer,
        one(vec![nameless_salted]),
        1,
        &mut event_id,
    );
    let b2 = normalize(&mut normalizer, one(vec![kindless_child]), 2, &mut event_id);

    assert_eq!(
        stored(&b2.events[0]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (3, 0, 0)
    );
    let rank_state = &normalizer.ranks[&0];
    assert!(rank_state.window_forwarded.is_empty());
    let tier = &rank_state.tiers[&(KvCacheTier::Device as i32)];
    assert!(!tier.copies.contains_key(&win_hash));
    assert_eq!(tier.copies.get(&child).copied(), Some(1));
}

#[test]
fn repeated_nameless_store_preserves_namespace_when_parent_gone() {
    let salted_main = with(
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", Value::Null),
        "extra_keys",
        json!([["tenant-a"]]),
    );
    let nameless_b = with(
        window(&[2], Some(1), &[5, 6, 7, 8]),
        "group_idx",
        Value::Null,
    );
    let kindless_c = with(
        with(
            store(&[3], Some(2), &[9, 10, 11, 12]),
            "group_idx",
            Value::Null,
        ),
        "kv_cache_spec_kind",
        Value::Null,
    );

    let lora_salted_main = with(
        with(
            with(store(&[10], None, &[1, 2, 3, 4]), "group_idx", Value::Null),
            "lora_name",
            json!("lora-1"),
        ),
        "cache_salt",
        json!("tenant-b"),
    );
    let nameless_lora_b = with(
        with(
            window(&[11], Some(10), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "lora_name",
        json!("lora-1"),
    );
    let kindless_lora_c = with(
        with(
            store(&[12], Some(11), &[9, 10, 11, 12]),
            "group_idx",
            Value::Null,
        ),
        "kv_cache_spec_kind",
        Value::Null,
    );

    let (batches, _) = normalize_all(vec![
        one(vec![salted_main]),
        one(vec![nameless_b.clone()]),
        one(vec![with(remove(&[1]), "group_idx", Value::Null)]),
        one(vec![nameless_b]),
        one(vec![kindless_c]),
        one(vec![lora_salted_main]),
        one(vec![nameless_lora_b.clone()]),
        one(vec![with(remove(&[10]), "group_idx", Value::Null)]),
        one(vec![nameless_lora_b]),
        one(vec![kindless_lora_c]),
    ]);

    assert_eq!(
        stored(&batches[4].events[0]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    let child_lora = stored(&batches[9].events[0]);
    assert_eq!(child_lora.lora_name.as_deref(), Some("lora-1"));
    assert_eq!(child_lora.cache_salt.as_deref(), Some("tenant-b"));
}

#[test]
fn window_only_kindless_store_stamps_learned_spec_for_snapshot_restart() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let cpu_main_placeholder = with(store(&[], None, &[]), "medium", json!("CPU"));
    let window_g1 = window(&[9], None, &[1, 2, 3, 4]);
    let kindless_g1 = with(
        with(store(&[1], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let real_main = store(&[2], None, &[9, 10, 11, 12]);

    let (batches, _) = normalize_all(vec![
        one(vec![cpu_main_placeholder, window_g1]),
        one(vec![remove_in(&[9], 1)]),
        one(vec![kindless_g1]),
        one(vec![real_main]),
    ]);

    let forwarded_kindless = stored(&batches[2].events[0]);
    assert_eq!(forwarded_kindless.blocks[0].token_ids, vec![5, 6, 7, 8]);
    assert_eq!(
        forwarded_kindless.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(forwarded_kindless.kv_cache_spec_sliding_window, Some(128));

    let mut live_state = LiveState::new();
    for batch in &batches[..3] {
        live_state.apply(batch);
    }
    let cut = batches[2].sequence_number;
    let snapshot: Vec<_> = SnapshotChunks::at(live_state.snapshot(), cut, 3.0, 0).collect();
    let live_tail: Vec<_> = batches
        .iter()
        .filter(|batch| batch.sequence_number > cut)
        .collect();
    assert_eq!(live_tail.len(), 1);

    let replay_worker = |stream: &[&common::KvEventBatch]| {
        let mut main_shown = false;
        let mut main_signal_groups: Vec<u32> = Vec::new();
        let mut non_main_groups: FxHashSet<u32> = FxHashSet::default();
        let mut main_hits: FxHashSet<i64> = FxHashSet::default();
        let mut restarted = false;

        for batch in stream {
            for ev in &batch.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    if names_main(s.kv_cache_spec_kind.as_deref(), s.group_idx) && !main_shown {
                        main_shown = true;
                        if !main_signal_groups.is_empty() {
                            for g in std::mem::take(&mut main_signal_groups) {
                                non_main_groups.insert(g);
                            }
                            main_hits.clear();
                            restarted = true;
                        }
                    }
                }
            }
            for ev in &batch.events {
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
            for ev in &batch.events {
                match &ev.data {
                    Some(kv_cache_event::Data::Stored(s)) => {
                        let tokenful = !s.blocks.is_empty()
                            && s.blocks.iter().all(|b| !b.token_ids.is_empty());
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
                    Some(kv_cache_event::Data::Removed(r)) => {
                        let is_main = match r.group_idx {
                            Some(g) => {
                                main_signal_groups.contains(&g) || !non_main_groups.contains(&g)
                            }
                            None => true,
                        };
                        if is_main {
                            for h in &r.block_hashes {
                                main_hits.remove(h);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        (restarted, main_hits, non_main_groups)
    };

    let live_refs: Vec<_> = batches.iter().collect();
    let fresh_refs: Vec<_> = snapshot.iter().chain(live_tail.iter().copied()).collect();
    let (live_restarted, live_hits, live_groups) = replay_worker(&live_refs);
    let (fresh_restarted, fresh_hits, fresh_groups) = replay_worker(&fresh_refs);
    assert!(live_restarted);
    assert!(fresh_restarted);
    assert!(!live_hits.contains(&1) && live_hits.contains(&2));
    assert!(!fresh_hits.contains(&1) && fresh_hits.contains(&2));
    assert_eq!(live_hits, fresh_hits);
    assert_eq!(live_groups, fresh_groups);
    assert!(fresh_groups.contains(&1));
}

#[test]
fn batch_prescan_backfills_missing_sliding_window_for_snapshot_replay() {
    use kv_index::{
        groups::{GroupKind, WorkerGroups},
        ContentHash, SequenceHash,
    };

    use crate::kv_state::{LiveState, SnapshotChunks};

    let window_g2_sizeless = |hashes: &[i64], tokens: &[u32]| {
        with(
            with(window(hashes, None, tokens), "group_idx", json!(2)),
            "kv_cache_spec_sliding_window",
            Value::Null,
        )
    };
    let window_g2_sized = |hashes: &[i64], parent: Option<i64>, tokens: &[u32], size: u32| {
        with(
            with(window(hashes, parent, tokens), "group_idx", json!(2)),
            "kv_cache_spec_sliding_window",
            json!(size),
        )
    };
    let kindless_g2 = |hashes: &[i64], tokens: &[u32]| {
        with(
            with(store(hashes, None, tokens), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };

    let main_123 = store(&[1, 2, 3], None, &(1..=12).collect::<Vec<u32>>());
    let (batches, normalizer) = normalize_all(vec![
        one(vec![main_123, window_g2_sizeless(&[1], &[1, 2, 3, 4])]),
        one(vec![
            kindless_g2(&[90], &[1, 2, 3, 4]),
            window_g2_sized(&[91], Some(91), &[1, 2, 3, 4], 256),
        ]),
        one(vec![remove_in(&[90], 2)]),
        one(vec![
            kindless_g2(&[2], &[5, 6, 7, 8]),
            window_g2_sized(&[3], None, &[9, 10, 11, 12], 128),
        ]),
        one(vec![remove_in(&[1, 3], 2)]),
    ]);

    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::SelfReferencingHashes),
        1
    );
    assert_eq!(
        stored(&batches[1].events[0]).kv_cache_spec_sliding_window,
        None,
        "a rejected later store must not backfill a window size"
    );
    let backfilled = stored(&batches[3].events[0]);
    assert_eq!(
        backfilled.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(backfilled.kv_cache_spec_sliding_window, Some(128));

    let mut live_state = LiveState::new();
    for batch in &batches {
        live_state.apply(batch);
    }
    let cut = batches.last().unwrap().sequence_number;
    let snapshot: Vec<_> = SnapshotChunks::at(live_state.snapshot(), cut, 3.0, 0).collect();

    let groups = WorkerGroups::new();
    for batch in &snapshot {
        for ev in &batch.events {
            if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                if names_main(s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                    let blocks: Vec<_> = s
                        .blocks
                        .iter()
                        .map(|b| {
                            (
                                SequenceHash::from(b.block_hash),
                                ContentHash(b.block_hash as u64),
                            )
                        })
                        .collect();
                    groups.main_stored(s.parent_block_hash.map(SequenceHash::from), &blocks);
                } else if let (Some("sliding_window"), Some(g)) =
                    (s.kv_cache_spec_kind.as_deref(), s.group_idx)
                {
                    let width = s.blocks.first().map_or(0, |b| b.block_size.max(0) as u32);
                    groups.learn(
                        g,
                        Some(GroupKind::SlidingWindow {
                            window: s.kv_cache_spec_sliding_window.unwrap_or(0),
                        }),
                        width,
                    );
                    let hashes: Vec<_> = s
                        .blocks
                        .iter()
                        .map(|b| SequenceHash::from(b.block_hash))
                        .collect();
                    groups.stored(1u16 << g, &hashes);
                }
            }
        }
    }
    let g2 = groups
        .groups()
        .into_iter()
        .find(|g| g.index == 2)
        .expect("group 2 replayed from snapshot");
    assert_eq!(g2.kind, GroupKind::SlidingWindow { window: 128 });
    assert_eq!(g2.placed, 1);

    let window_g3_sizeless = with(
        with(window(&[10], None, &[1, 2, 3, 4]), "group_idx", json!(3)),
        "kv_cache_spec_sliding_window",
        Value::Null,
    );
    let kindless_g3 = with(
        with(store(&[11], None, &[5, 6, 7, 8]), "group_idx", json!(3)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let window_g3_sized = with(
        with(window(&[12], None, &[9, 10, 11, 12]), "group_idx", json!(3)),
        "kv_cache_spec_sliding_window",
        json!(64),
    );
    let (suppressed_batches, _) = normalize_all(vec![
        one(vec![store(
            &[10, 11, 12],
            None,
            &(1..=12).collect::<Vec<u32>>(),
        )]),
        one(vec![window_g3_sizeless, kindless_g3, window_g3_sized]),
    ]);
    assert_eq!(suppressed_batches[1].events.len(), 3);
    for event in &suppressed_batches[1].events {
        assert_eq!(stored(event).kv_cache_spec_sliding_window, Some(64));
    }
}

#[test]
fn nameless_duplicate_merge_discards_contradicted_inferred_salt() {
    let inferred_first = with(
        with(
            with(
                window(&[2], Some(1), &[5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "lora_id",
            json!(7),
        ),
        "extra_keys",
        json!([["adapter"]]),
    );
    let inferred_replay = with(inferred_first.clone(), "lora_name", json!("adapter"));
    let explicit_first = with(
        with(
            window(&[12], Some(11), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "cache_salt",
        json!("adapter"),
    );
    let explicit_replay = with(
        with(
            window(&[12], Some(11), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "lora_name",
        json!("adapter"),
    );
    let other_salt_first = with(
        with(
            window(&[22], Some(21), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "extra_keys",
        json!([["tenant-a"]]),
    );
    let other_salt_replay = with(
        with(
            window(&[22], Some(21), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "lora_name",
        json!("adapter"),
    );
    let reverse_lora_first = with(
        with(
            window(&[32], Some(31), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "lora_name",
        json!("adapter"),
    );
    let reverse_inferred_replay = with(
        with(
            with(
                window(&[32], Some(31), &[5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "lora_id",
            json!(7),
        ),
        "extra_keys",
        json!([["adapter"]]),
    );
    let kindless_child = |hash: i64, parent: i64| {
        with(
            with(
                store(&[hash], Some(parent), &[9, 10, 11, 12]),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };

    let (batches, _) = normalize_all(vec![
        one(vec![inferred_first]),
        one(vec![inferred_replay]),
        one(vec![kindless_child(3, 2)]),
        one(vec![explicit_first]),
        one(vec![explicit_replay]),
        one(vec![kindless_child(13, 12)]),
        one(vec![other_salt_first]),
        one(vec![other_salt_replay]),
        one(vec![kindless_child(23, 22)]),
        one(vec![reverse_lora_first]),
        one(vec![reverse_inferred_replay]),
        one(vec![kindless_child(33, 32)]),
    ]);

    let child_inferred = stored(&batches[2].events[0]);
    assert_eq!(child_inferred.lora_name.as_deref(), Some("adapter"));
    assert_eq!(child_inferred.cache_salt, None);

    let child_explicit = stored(&batches[5].events[0]);
    assert_eq!(child_explicit.lora_name.as_deref(), Some("adapter"));
    assert_eq!(child_explicit.cache_salt.as_deref(), Some("adapter"));

    let child_other = stored(&batches[8].events[0]);
    assert_eq!(child_other.lora_name.as_deref(), Some("adapter"));
    assert_eq!(child_other.cache_salt.as_deref(), Some("tenant-a"));

    let child_reverse = stored(&batches[11].events[0]);
    assert_eq!(child_reverse.lora_name.as_deref(), Some("adapter"));
    assert_eq!(child_reverse.cache_salt, None);
}

#[test]
fn window_only_pre_advertisement_kindless_store_restarts_snapshot_subscriber() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let kindless_g1 = with(
        with(store(&[1], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let window_g1 = window(&[9], None, &[1, 2, 3, 4]);
    let real_main = store(&[2], None, &[9, 10, 11, 12]);

    let (batches, _) = normalize_all(vec![
        one(vec![kindless_g1]),
        one(vec![window_g1]),
        one(vec![remove_in(&[9], 1)]),
        one(vec![real_main]),
    ]);

    let mut live_state = LiveState::new();
    for batch in &batches[..3] {
        live_state.apply(batch);
    }
    let cut = batches[2].sequence_number;
    let direct_snapshot: Vec<_> = SnapshotChunks::at(live_state.snapshot(), cut, 3.0, 0).collect();

    let mut copy = live_state.begin_snapshot();
    let _ = live_state.copy_snapshot(&mut copy, 1);
    live_state.apply(&batches[3]);
    while !live_state.copy_snapshot(&mut copy, 10).0 {}
    let stepped_snapshot: Vec<_> = SnapshotChunks::at(copy.finish(), cut, 3.0, 0).collect();

    for snapshot in [&direct_snapshot, &stepped_snapshot] {
        let stamped = snapshot
            .iter()
            .flat_map(|batch| &batch.events)
            .find_map(|ev| match &ev.data {
                Some(kv_cache_event::Data::Stored(s))
                    if s.blocks.iter().any(|b| b.block_hash == 1) =>
                {
                    Some(s)
                }
                _ => None,
            })
            .expect("hash 1 replayed in snapshot");
        assert_eq!(
            stamped.kv_cache_spec_kind.as_deref(),
            Some("sliding_window")
        );
        assert_eq!(stamped.kv_cache_spec_sliding_window, Some(128));
    }

    let live_tail: Vec<_> = batches
        .iter()
        .filter(|batch| batch.sequence_number > cut)
        .collect();
    assert_eq!(live_tail.len(), 1);

    let replay_worker = |stream: &[&common::KvEventBatch]| {
        let mut main_shown = false;
        let mut main_signal_groups: Vec<u32> = Vec::new();
        let mut non_main_groups: FxHashSet<u32> = FxHashSet::default();
        let mut main_hits: FxHashSet<i64> = FxHashSet::default();
        let mut restarted = false;

        for batch in stream {
            for ev in &batch.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    if names_main(s.kv_cache_spec_kind.as_deref(), s.group_idx) && !main_shown {
                        main_shown = true;
                        if !main_signal_groups.is_empty() {
                            for g in std::mem::take(&mut main_signal_groups) {
                                non_main_groups.insert(g);
                            }
                            main_hits.clear();
                            restarted = true;
                        }
                    }
                }
            }
            for ev in &batch.events {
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
            for ev in &batch.events {
                match &ev.data {
                    Some(kv_cache_event::Data::Stored(s)) => {
                        let tokenful = !s.blocks.is_empty()
                            && s.blocks.iter().all(|b| !b.token_ids.is_empty());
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
                    Some(kv_cache_event::Data::Removed(r)) => {
                        let is_main = match r.group_idx {
                            Some(g) => {
                                main_signal_groups.contains(&g) || !non_main_groups.contains(&g)
                            }
                            None => true,
                        };
                        if is_main {
                            for h in &r.block_hashes {
                                main_hits.remove(h);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        (restarted, main_hits, non_main_groups)
    };

    let live_refs: Vec<_> = batches.iter().collect();
    let (live_restarted, live_hits, live_groups) = replay_worker(&live_refs);
    assert!(live_restarted);
    assert!(!live_hits.contains(&1) && live_hits.contains(&2));
    for snapshot in [&direct_snapshot, &stepped_snapshot] {
        let fresh_refs: Vec<_> = snapshot.iter().chain(live_tail.iter().copied()).collect();
        let (fresh_restarted, fresh_hits, fresh_groups) = replay_worker(&fresh_refs);
        assert!(fresh_restarted);
        assert_eq!(fresh_hits, live_hits);
        assert_eq!(fresh_groups, live_groups);
        assert!(fresh_groups.contains(&1));
    }
}

#[test]
fn rejected_non_main_and_main_stores_do_not_suppress_known_main_eviction() {
    let main_g2 = with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(2));
    let bad_window_g2 = with(window(&[6], Some(6), &[1, 2, 3, 4]), "group_idx", json!(2));
    let bad_main_g2 = with(store(&[7], Some(7), &[1, 2, 3, 4]), "group_idx", json!(2));
    let remove_g2 = remove_in(&[1], 2);

    let (batches, normalizer) = normalize_all(vec![
        one(vec![main_g2]),
        one(vec![bad_window_g2, bad_main_g2]),
        one(vec![remove_g2]),
    ]);

    assert_eq!(batches[0].events.len(), 1);
    assert!(batches[1].events.is_empty());
    assert_eq!(batches[2].events.len(), 1);
    let rem = removed(&batches[2].events[0]);
    assert_eq!(rem.block_hashes, vec![1]);
    assert_eq!(rem.group_idx, Some(2));
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::SelfReferencingHashes),
        2
    );
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        0
    );
}

#[test]
fn kindless_window_store_with_zero_size_prefers_learned_positive_window() {
    use kv_index::{
        groups::{GroupKind, WorkerGroups},
        ContentHash, SequenceHash,
    };

    use crate::kv_state::{LiveState, SnapshotChunks};

    let window_g1_128 = |hashes: &[i64], tokens: &[u32]| {
        with(
            window(hashes, None, tokens),
            "kv_cache_spec_sliding_window",
            json!(128),
        )
    };
    let kindless_g1_zero = with(
        with(
            with(store(&[2], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            Value::Null,
        ),
        "kv_cache_spec_sliding_window",
        json!(0),
    );
    let main_123 = store(&[1, 2, 3], None, &(1..=12).collect::<Vec<u32>>());

    let (batches, _) = normalize_all(vec![
        one(vec![window_g1_128(&[1], &[1, 2, 3, 4])]),
        one(vec![kindless_g1_zero]),
        one(vec![main_123, window_g1_128(&[3], &[9, 10, 11, 12])]),
        one(vec![remove_in(&[3], 1)]),
    ]);

    let stamped = stored(&batches[1].events[0]);
    assert_eq!(
        stamped.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(stamped.kv_cache_spec_sliding_window, Some(128));

    let mut live_state = LiveState::new();
    for batch in &batches {
        live_state.apply(batch);
    }
    let cut = batches.last().unwrap().sequence_number;
    let snapshot: Vec<_> = SnapshotChunks::at(live_state.snapshot(), cut, 4.0, 0).collect();

    let groups = WorkerGroups::new();
    for batch in &snapshot {
        for ev in &batch.events {
            if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                if names_main(s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                    let blocks: Vec<_> = s
                        .blocks
                        .iter()
                        .map(|b| {
                            (
                                SequenceHash::from(b.block_hash),
                                ContentHash(b.block_hash as u64),
                            )
                        })
                        .collect();
                    groups.main_stored(s.parent_block_hash.map(SequenceHash::from), &blocks);
                } else if let (Some("sliding_window"), Some(g)) =
                    (s.kv_cache_spec_kind.as_deref(), s.group_idx)
                {
                    let width = s.blocks.first().map_or(0, |b| b.block_size.max(0) as u32);
                    groups.learn(
                        g,
                        Some(GroupKind::SlidingWindow {
                            window: s.kv_cache_spec_sliding_window.unwrap_or(0),
                        }),
                        width,
                    );
                    let hashes: Vec<_> = s
                        .blocks
                        .iter()
                        .map(|b| SequenceHash::from(b.block_hash))
                        .collect();
                    groups.stored(1u16 << g, &hashes);
                }
            }
        }
    }
    let g1 = groups
        .groups()
        .into_iter()
        .find(|g| g.index == 1)
        .expect("group 1 replayed from snapshot");
    assert_eq!(g1.kind, GroupKind::SlidingWindow { window: 128 });
    assert_eq!(g1.placed, 2);

    let kindless_g3_zero = with(
        with(
            with(store(&[11], None, &[5, 6, 7, 8]), "group_idx", json!(3)),
            "kv_cache_spec_kind",
            Value::Null,
        ),
        "kv_cache_spec_sliding_window",
        json!(0),
    );
    let window_g3_64 = with(
        with(window(&[12], None, &[9, 10, 11, 12]), "group_idx", json!(3)),
        "kv_cache_spec_sliding_window",
        json!(64),
    );
    let (suppressed_batches, _) = normalize_all(vec![
        one(vec![store(&[11, 12], None, &(1..=8).collect::<Vec<u32>>())]),
        one(vec![kindless_g3_zero, window_g3_64]),
    ]);
    assert_eq!(suppressed_batches[1].events.len(), 2);
    assert_eq!(
        stored(&suppressed_batches[1].events[0]).kv_cache_spec_sliding_window,
        Some(64)
    );
}

#[test]
fn nameless_duplicate_preserves_explicit_salt_provenance() {
    let explicit_nameless = with(
        with(
            with(
                window(&[2], Some(1), &[5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "cache_salt",
            json!("adapter"),
        ),
        "extra_keys",
        json!([["adapter"]]),
    );
    let inferred_repeat = with(
        with(
            window(&[2], Some(1), &[5, 6, 7, 8]),
            "group_idx",
            Value::Null,
        ),
        "extra_keys",
        json!([["adapter"]]),
    );
    let child_naming_lora = |hash: i64, parent: i64| {
        with(
            with(
                with(
                    store(&[hash], Some(parent), &[9, 10, 11, 12]),
                    "group_idx",
                    Value::Null,
                ),
                "kv_cache_spec_kind",
                Value::Null,
            ),
            "lora_name",
            json!("adapter"),
        )
    };
    let explicit_root = with(
        with(
            with(window(&[12], None, &[5, 6, 7, 8]), "group_idx", Value::Null),
            "cache_salt",
            json!("adapter"),
        ),
        "extra_keys",
        json!([["adapter"]]),
    );
    let inferred_root_repeat = with(
        with(window(&[12], None, &[5, 6, 7, 8]), "group_idx", Value::Null),
        "extra_keys",
        json!([["adapter"]]),
    );
    let explicit_main = with(
        with(
            store(&[22], None, &[5, 6, 7, 8]),
            "cache_salt",
            json!("adapter"),
        ),
        "extra_keys",
        json!([["adapter"]]),
    );
    let inferred_main_repeat = with(
        store(&[22], None, &[5, 6, 7, 8]),
        "extra_keys",
        json!([["adapter"]]),
    );

    let (batches, _) = normalize_all(vec![
        one(vec![explicit_nameless]),
        one(vec![inferred_repeat]),
        one(vec![child_naming_lora(3, 2)]),
        one(vec![explicit_root]),
        one(vec![inferred_root_repeat]),
        one(vec![child_naming_lora(13, 12)]),
        one(vec![explicit_main]),
        one(vec![inferred_main_repeat]),
        one(vec![child_naming_lora(23, 22)]),
    ]);

    for idx in [2, 5, 8] {
        let child = stored(&batches[idx].events[0]);
        assert_eq!(child.lora_name.as_deref(), Some("adapter"));
        assert_eq!(child.cache_salt.as_deref(), Some("adapter"));
    }
}

#[test]
fn late_lora_name_promotes_next_distinct_extra_key_as_salt() {
    let nameless_root = with(
        with(
            with(window(&[1], None, &[1, 2, 3, 4]), "group_idx", Value::Null),
            "lora_id",
            json!(7),
        ),
        "extra_keys",
        json!([["adapter", "tenant-a"]]),
    );
    let kindless_child = |hash: i64, parent: i64, lora: Option<&str>| {
        let base = with(
            with(
                store(&[hash], Some(parent), &[5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            Value::Null,
        );
        match lora {
            Some(name) => with(base, "lora_name", json!(name)),
            None => base,
        }
    };
    let multihop_root = with(
        with(
            with(window(&[11], None, &[1, 2, 3, 4]), "group_idx", Value::Null),
            "lora_id",
            json!(7),
        ),
        "extra_keys",
        json!([["adapter", "adapter", "tenant-a"]]),
    );
    let dup_first = with(
        with(
            with(
                window(&[22], Some(21), &[1, 2, 3, 4]),
                "group_idx",
                Value::Null,
            ),
            "lora_id",
            json!(7),
        ),
        "extra_keys",
        json!([["adapter", "tenant-a"]]),
    );
    let dup_late_lora = with(
        with(
            window(&[22], Some(21), &[1, 2, 3, 4]),
            "group_idx",
            Value::Null,
        ),
        "lora_name",
        json!("adapter"),
    );
    let main_root = with(
        with(store(&[31], None, &[1, 2, 3, 4]), "lora_id", json!(7)),
        "extra_keys",
        json!([["adapter", "tenant-a"]]),
    );

    let (batches, _) = normalize_all(vec![
        one(vec![nameless_root]),
        one(vec![kindless_child(2, 1, Some("adapter"))]),
        one(vec![multihop_root]),
        one(vec![kindless_child(12, 11, None)]),
        one(vec![kindless_child(13, 12, Some("adapter"))]),
        one(vec![dup_first]),
        one(vec![dup_late_lora]),
        one(vec![kindless_child(23, 22, None)]),
        one(vec![main_root]),
        one(vec![kindless_child(32, 31, Some("adapter"))]),
    ]);

    for idx in [1, 4, 7, 9] {
        let child = stored(&batches[idx].events[0]);
        assert_eq!(child.lora_name.as_deref(), Some("adapter"));
        assert_eq!(child.cache_salt.as_deref(), Some("tenant-a"));
    }
}

#[test]
fn clear_blocks_suppresses_non_main_removals_until_valid_store_readvertises() {
    let main_store = |hash: i64| {
        with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
            "kv_cache_spec_kind",
            json!("full_attention"),
        )
    };
    let window_g2 = |hash: i64, size: Value| {
        with(
            with(
                with(store(&[hash], None, &[5, 6, 7, 8]), "group_idx", json!(2)),
                "kv_cache_spec_kind",
                json!("sliding_window"),
            ),
            "kv_cache_spec_sliding_window",
            size,
        )
    };
    let malformed_g2 = |hash: i64| {
        with(
            window_g2(hash, json!(128)),
            "parent_block_hash",
            json!("bad"),
        )
    };
    let kindless_g2 = |hash: i64| {
        with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(2)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let remove_g2 = |hash: i64| with(remove(&[hash]), "group_idx", json!(2));

    // After AllBlocksCleared + rejected group-2 store, kind-less group-2 removals stay suppressed
    // until a valid store (kinded or kind-less with cached spec) re-advertises group 2.
    let (batches, normalizer) = normalize_all(vec![
        one(vec![main_store(10), window_g2(9, json!(128))]),
        one(vec![json!({"type": "AllBlocksCleared"}), main_store(1)]),
        one(vec![malformed_g2(1), remove_g2(1)]),
        one(vec![kindless_g2(2), window_g2(3, json!(0))]),
        one(vec![remove_g2(1)]),
        one(vec![json!({"type": "AllBlocksCleared"}), kindless_g2(4)]),
        one(vec![window_g2(5, json!(0))]),
    ]);

    assert!(
        batches[2].events.is_empty(),
        "group-2 removal after clear and malformed store must be suppressed: {:?}",
        batches[2].events
    );
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    assert_eq!(batches[3].events.len(), 2);
    let kindless_readv = stored(&batches[3].events[0]);
    assert_eq!(
        kindless_readv.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(kindless_readv.kv_cache_spec_sliding_window, Some(128));
    let zero_win_readv = stored(&batches[3].events[1]);
    assert_eq!(zero_win_readv.kv_cache_spec_sliding_window, Some(128));
    assert_eq!(batches[4].events.len(), 1);
    assert_eq!(removed(&batches[4].events[0]).group_idx, Some(2));
    // Solo kind-less store of a re-suppressed group with a cached spec is stamped, not dropped.
    assert_eq!(batches[5].events.len(), 2);
    let restamped = stored(&batches[5].events[1]);
    assert_eq!(
        restamped.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(restamped.kv_cache_spec_sliding_window, Some(128));
    // Solo kinded zero-window store takes the advertised positive window.
    assert_eq!(batches[6].events.len(), 1);
    assert_eq!(
        stored(&batches[6].events[0]).kv_cache_spec_sliding_window,
        Some(128)
    );
}

#[test]
fn migrated_fallback_routes_source_group_evictions_and_drops_multi_signal_fallbacks() {
    use crate::kv_state::LiveState;

    let window_g = |group: u32, hash: i64| {
        with(
            with(
                with(
                    store(&[hash], None, &[1, 2, 3, 4]),
                    "group_idx",
                    json!(group),
                ),
                "kv_cache_spec_kind",
                json!("sliding_window"),
            ),
            "kv_cache_spec_sliding_window",
            json!(128),
        )
    };
    let kindless_g = |group: u32, hash: i64| {
        with(
            with(
                store(&[hash], None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let main_g0 = |hash: i64| {
        with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
            "kv_cache_spec_kind",
            json!("full_attention"),
        )
    };

    // No-gap sole-signal migration: group 1 holds both its own copy and migrated group-2 copy,
    // and partial removal of [10, 20] on group 2 splits migrated 10 to group 1 while keeping 20.
    let (batches, _) = normalize_all(vec![
        one(vec![window_g(1, 10)]),
        one(vec![kindless_g(2, 10)]),
        one(vec![main_g0(10), kindless_g(2, 20)]),
        one(vec![remove_in(&[10], 1)]),
        one(vec![remove_in(&[10, 20], 2)]),
    ]);
    assert_eq!(batches[3].events.len(), 1);
    assert_eq!(removed(&batches[3].events[0]).group_idx, Some(1));
    assert_eq!(batches[4].events.len(), 2, "{:?}", batches[4].events);
    assert_eq!(removed(&batches[4].events[0]).group_idx, Some(1));
    assert_eq!(removed(&batches[4].events[0]).block_hashes, vec![10]);
    assert_eq!(removed(&batches[4].events[1]).group_idx, Some(2));
    assert_eq!(removed(&batches[4].events[1]).block_hashes, vec![20]);

    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 10), 1);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 20), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 10), 0);

    // Multi-signal restart drops main-lane fallbacks; later source-group removal must drop too
    // instead of evicting the fresh full-attention main copy.
    let (multi, multi_norm) = normalize_all(vec![
        one(vec![window_g(1, 9)]),
        one(vec![window_g(3, 8)]),
        one(vec![kindless_g(2, 10)]),
        one(vec![main_g0(10)]),
        one(vec![remove_in(&[10], 2)]),
    ]);
    assert!(
        multi[4].events.is_empty(),
        "multi-signal dropped fallback removal must not reach main: {:?}",
        multi[4].events
    );
    assert_eq!(
        multi_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    let mut multi_state = LiveState::new();
    for batch in &multi {
        multi_state.apply(batch);
    }
    assert_eq!(multi_state.copies(Some(0), KvCacheTier::Device, 10), 1);
}

#[test]
fn clear_gap_blocks_preserves_parent_namespace_and_digest_until_cleared_or_evicted() {
    use crate::engine_hash::{sglang_chain, sglang_salt_seed};

    let tokens: Vec<u32> = (1..=16).collect();
    let chain = sglang_chain(&tokens, 4, Some(&sglang_salt_seed("tenant-a")));
    let hashes: Vec<i64> = chain.iter().map(|&(_, h)| h).collect();

    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;

    let root = with(
        with(
            with(
                store(&[hashes[0]], None, &tokens[..4]),
                "group_idx",
                json!(0),
            ),
            "kv_cache_spec_kind",
            json!("full_attention"),
        ),
        "cache_salt",
        json!("tenant-a"),
    );
    let b0 = normalize(&mut normalizer, one(vec![root]), 0, &mut event_id);
    assert_eq!(
        stored(&b0.events[0]).cache_salt.as_deref(),
        Some("tenant-a")
    );

    // Gap clear preserves bounded parent metadata (namespace + digest) for post-gap children.
    normalizer.clear_gap_blocks(Some(0));
    let child1 = with(
        with(
            store(&[hashes[1]], Some(hashes[0]), &tokens[4..8]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let b1 = normalize(&mut normalizer, one(vec![child1]), 1, &mut event_id);
    assert_eq!(
        stored(&b1.events[0]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    assert_eq!(normalizer.counts().hash_checked, 2);
    assert_eq!(normalizer.counts().hash_mismatch, 0);
    assert_eq!(normalizer.counts().hash_unverifiable, 0);

    // Explicit eviction of pre-gap root removes its retained gap parent metadata.
    let _ = normalize(
        &mut normalizer,
        one(vec![remove_in(&[hashes[0]], 0)]),
        2,
        &mut event_id,
    );
    let child_after_evict = with(
        with(
            store(&[hashes[2]], Some(hashes[0]), &tokens[8..12]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let b3 = normalize(
        &mut normalizer,
        one(vec![child_after_evict]),
        3,
        &mut event_id,
    );
    assert_eq!(stored(&b3.events[0]).cache_salt, None);

    // AllBlocksCleared clears all retained parent metadata (unlike gap recovery).
    normalizer.clear_gap_blocks(Some(0));
    let _ = normalize(
        &mut normalizer,
        one(vec![json!({"type": "AllBlocksCleared"})]),
        4,
        &mut event_id,
    );
    let child_after_clear = with(
        with(
            store(&[hashes[3]], Some(hashes[1]), &tokens[12..16]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let b5 = normalize(
        &mut normalizer,
        one(vec![child_after_clear]),
        5,
        &mut event_id,
    );
    assert_eq!(stored(&b5.events[0]).cache_salt, None);
}
