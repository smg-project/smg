mod shapes;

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
    assert!(counts.dropped.is_empty(), "{:?}", counts.dropped);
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
    assert!(counts.dropped.is_empty());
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
    let mut out = Vec::new();
    for (index, event) in events.into_iter().enumerate() {
        assert!(normalizer
            .normalize(event, Some(0), index as u64 + 1, &mut out)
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
    assert!(counts.dropped.is_empty(), "{:?}", counts.dropped);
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
    assert!(counts.dropped.is_empty(), "{:?}", counts.dropped);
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

#[test]
fn boolean_values_in_integer_fields_are_rejected_as_malformed() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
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
        with(store(&[5], None, &[1, 2, 3, 4]), "block_size", json!(true)),
        with(
            store(&[6], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(true),
        ),
        with(store(&[7], None, &[1, 2, 3, 4]), "group_idx", json!(true)),
        with(remove(&[7]), "group_idx", json!(false)),
        with(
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
        ),
    ])]);
    assert_eq!(batches[0].events.len(), 1, "{:?}", batches[0].events);
    let kept = stored(&batches[0].events[0]);
    assert_eq!(kept.blocks[0].block_hash, 8);
    assert_eq!(kept.blocks[0].lora_id, None);
    assert_eq!(kept.kv_cache_spec_sliding_window, None);
    assert_eq!(kept.group_mask, None);
    assert!(kept.blocks[0].extra_keys.is_empty());
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 8);
}

#[test]
fn unreadable_parent_block_hash_is_malformed_not_root() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        with(
            store(&[2], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(false),
        ),
        with(
            store(&[3], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!(1.5),
        ),
        with(
            store(&[4], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!([1]),
        ),
        json!(["BlockStored", [5], "bad", [1, 2, 3, 4], 4, null, "GPU"]),
        store(&[10], None, &[1, 2, 3, 4]),
        json!({
            "type": "BlockStored",
            "block_hashes": [11],
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "medium": "GPU",
        }),
        store(&[12], Some(0), &[1, 2, 3, 4]),
    ])]);
    assert_eq!(batches[0].events.len(), 3, "{:?}", batches[0].events);
    assert_eq!(stored(&batches[0].events[0]).parent_block_hash, None);
    assert_eq!(stored(&batches[0].events[1]).parent_block_hash, None);
    assert_eq!(stored(&batches[0].events[2]).parent_block_hash, Some(0));
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 5);
}

#[test]
fn unreadable_group_idx_is_malformed_on_stores_and_removals() {
    let overflow = u64::from(u32::MAX) + 1;
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(store(&[1], None, &[1, 2, 3, 4]), "group_idx", json!(true)),
        with(store(&[2], None, &[1, 2, 3, 4]), "group_idx", json!("bad")),
        with(store(&[3], None, &[1, 2, 3, 4]), "group_idx", json!(-1)),
        with(
            store(&[4], None, &[1, 2, 3, 4]),
            "group_idx",
            json!(overflow),
        ),
        with(remove(&[1]), "group_idx", json!(true)),
        with(remove(&[2]), "group_idx", json!("bad")),
        with(remove(&[3]), "group_idx", json!(-1)),
        with(remove(&[4]), "group_idx", json!(overflow)),
        json!([
            "BlockStored",
            [5],
            null,
            [1, 2, 3, 4],
            4,
            null,
            "GPU",
            null,
            null,
            "bad"
        ]),
        json!(["BlockRemoved", [5], "GPU", "bad"]),
        with(store(&[10], None, &[1, 2, 3, 4]), "group_idx", Value::Null),
        with(
            store(&[11], None, &[1, 2, 3, 4]),
            "group_idx",
            json!(u32::MAX),
        ),
        with(remove(&[10]), "group_idx", Value::Null),
        with(remove(&[11]), "group_idx", json!(u32::MAX)),
    ])]);
    assert_eq!(batches[0].events.len(), 4, "{:?}", batches[0].events);
    assert_eq!(stored(&batches[0].events[0]).group_idx, None);
    assert_eq!(stored(&batches[0].events[1]).group_idx, Some(u32::MAX));
    assert_eq!(removed(&batches[0].events[2]).group_idx, None);
    assert_eq!(removed(&batches[0].events[3]).group_idx, Some(u32::MAX));
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 10);

    let both_bad = batch_from(one(vec![with(
        with(store(&[12], None, &[1, 2, 3, 4]), "group_idx", json!("bad")),
        "parent_block_hash",
        json!("bad"),
    )]));
    assert!(matches!(
        both_bad.events.as_slice(),
        [WireEvent::MalformedStored("group_idx", _)]
    ));
}

#[test]
fn malformed_non_main_store_preserves_group_window_and_snapshot_metadata() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let kindless_group1 = |hash: i64| {
        with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            with(
                store(&[10], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("tenant-a"),
            ),
            with(
                window(&[10], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            remove_in(&[10], 1),
            store(&[12], Some(10), &[5, 6, 7, 8]),
        ]),
        one(vec![
            kindless_group1(11),
            kindless_group1(10),
            remove_in(&[11], 1),
        ]),
    ]);
    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    assert_eq!(
        stored(&batches[0].events[1]).cache_salt.as_deref(),
        Some("tenant-a"),
        "suppressed unshown removal must leave main parent intact"
    );
    assert_eq!(batches[1].events.len(), 3, "{:?}", batches[1].events);
    for idx in [0, 1] {
        let recovered = stored(&batches[1].events[idx]);
        assert_eq!(recovered.group_idx, Some(1));
        assert_eq!(
            recovered.kv_cache_spec_kind.as_deref(),
            Some("sliding_window")
        );
        assert_eq!(recovered.kv_cache_spec_sliding_window, Some(128));
        assert!(recovered.blocks[0].token_ids.is_empty());
    }
    assert_eq!(removed(&batches[1].events[2]).block_hashes, vec![11]);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    assert_eq!(normalizer.counts().group_removals, 1);

    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    let chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::at(state.snapshot(), 1, 2.0, 0).collect();
    let group1_runs: Vec<_> = chunks[0]
        .events
        .iter()
        .filter_map(|e| match &e.data {
            Some(kv_cache_event::Data::Stored(s)) if s.group_idx == Some(1) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(group1_runs.len(), 1);
    assert_eq!(group1_runs[0].blocks[0].block_hash, 10);
    assert_eq!(
        group1_runs[0].kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(group1_runs[0].kv_cache_spec_sliding_window, Some(128));

    // Inadmissible malformed stores (kvcr, remote, unknown medium) must not seed a group.
    let (inadmissible, norm) = normalize_all(vec![one(vec![
        store(&[10], None, &[1, 2, 3, 4]),
        with(
            with(
                window(&[10], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            "ownership",
            json!("kvcr"),
        ),
        with(
            with(
                window(&[10], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            "locality",
            json!("REMOTE"),
        ),
        with(
            with(
                window(&[10], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            "medium",
            json!("MARS"),
        ),
        remove_in(&[10], 1),
    ])]);
    assert_eq!(inadmissible[0].events.len(), 2);
    assert_eq!(norm.counts().dropped(DropReason::Malformed), 3);
    assert_eq!(norm.counts().dropped(DropReason::NonMainAttentionGroup), 0);
}

#[test]
fn default_main_copies_honor_removals_after_malformed_non_main_store() {
    let kindless_group1 = |hash: i64, salt: &str| {
        with(
            with(
                with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
                "kv_cache_spec_kind",
                Value::Null,
            ),
            "cache_salt",
            json!(salt),
        )
    };
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            kindless_group1(10, "s1"),
            with(store(&[20], None, &[1, 2, 3, 4]), "cache_salt", json!("s0")),
        ]),
        one(vec![
            with(
                window(&[10], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            with(remove_in(&[10, 20], 1), "medium", json!("CPU")),
            remove_in(&[10, 20], 1),
            remove_in(&[10, 20], 1),
            store(&[11], Some(10), &[5, 6, 7, 8]),
            store(&[21], Some(20), &[5, 6, 7, 8]),
        ]),
    ]);
    let events = &batches[1].events;
    assert_eq!(events.len(), 3, "{events:?}");
    let honored = removed(&events[0]);
    assert_eq!(honored.block_hashes, vec![10]);
    assert_eq!(honored.group_idx, None);
    assert_eq!(stored(&events[1]).cache_salt, None);
    assert_eq!(stored(&events[2]).cache_salt.as_deref(), Some("s0"));
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        2
    );
    assert_eq!(normalizer.counts().forwarded_removed, 1);
    assert_eq!(normalizer.counts().group_removals, 0);

    // Removing a default-main block before the group is learned (or clearing) leaves no stale copy.
    let (cleaned, cleaned_norm) = normalize_all(vec![
        one(vec![
            kindless_group1(30, "s3"),
            remove_in(&[30], 1),
            kindless_group1(40, "s4"),
            json!({"type": "AllBlocksCleared"}),
            with(
                store(&[30, 40], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
                "cache_salt",
                json!("main"),
            ),
        ]),
        one(vec![
            with(
                window(&[30], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            remove_in(&[30, 40], 1),
            store(&[31], Some(30), &[9, 10, 11, 12]),
            store(&[41], Some(40), &[9, 10, 11, 12]),
        ]),
    ]);
    let last_two = &cleaned[1].events;
    assert_eq!(last_two.len(), 2, "{last_two:?}");
    assert_eq!(stored(&last_two[0]).cache_salt.as_deref(), Some("main"));
    assert_eq!(stored(&last_two[1]).cache_salt.as_deref(), Some("main"));
    assert_eq!(
        cleaned_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
}

#[test]
fn malformed_store_never_overwrites_established_group_classification() {
    let kindless_group0 = |hash: i64| {
        with(
            store(&[hash], None, &[1, 2, 3, 4]),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let (batches, normalizer) = normalize_all(vec![one(vec![
        store(&[1], None, &[1, 2, 3, 4]),
        with(
            with(
                store(&[2], None, &[1, 2, 3, 4]),
                "kv_cache_spec_kind",
                json!("mamba"),
            ),
            "token_ids",
            json!("bad"),
        ),
        kindless_group0(3),
    ])]);
    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    let follow = stored(&batches[0].events[1]);
    assert_eq!(follow.group_idx, Some(0));
    assert_eq!(follow.kv_cache_spec_kind.as_deref(), Some("full_attention"));
    assert_eq!(follow.blocks[0].token_ids, vec![1, 2, 3, 4]);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(normalizer.counts().group_stores, 0);
}

#[test]
fn malformed_main_store_does_not_flip_main_seen_and_retains_kind_for_recovery() {
    let kindless_group0 = |hash: i64| {
        with(
            store(&[hash], None, &[1, 2, 3, 4]),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let (batches, normalizer) = normalize_all(vec![
        one(vec![window(&[1], None, &[1, 2, 3, 4])]),
        one(vec![with(
            store(&[99], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        )]),
        one(vec![window(&[2], None, &[5, 6, 7, 8])]),
        one(vec![
            kindless_group0(10),
            window(&[10], None, &[1, 2, 3, 4]),
        ]),
    ]);
    assert_eq!(
        stored(&batches[2].events[0]).blocks[0].token_ids,
        vec![5, 6, 7, 8],
        "malformed main store must not flip main_seen"
    );
    let recovered_main = stored(&batches[3].events[0]);
    assert_eq!(
        recovered_main.kv_cache_spec_kind.as_deref(),
        Some("full_attention")
    );
    assert_eq!(recovered_main.blocks[0].token_ids, vec![1, 2, 3, 4]);
    assert!(stored(&batches[3].events[1]).blocks[0].token_ids.is_empty());
    assert_eq!(normalizer.counts().window_only_stores, 2);
    assert_eq!(normalizer.counts().group_stores, 1);

    // Same recovery when the window store precedes the kindless main store in the batch.
    let (reversed, _) = normalize_all(vec![
        one(vec![window(&[1], None, &[1, 2, 3, 4])]),
        one(vec![with(
            store(&[99], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        )]),
        one(vec![
            window(&[10], None, &[1, 2, 3, 4]),
            kindless_group0(10),
        ]),
    ]);
    assert!(stored(&reversed[2].events[0]).blocks[0]
        .token_ids
        .is_empty());
    assert_eq!(
        stored(&reversed[2].events[1]).kv_cache_spec_kind.as_deref(),
        Some("full_attention")
    );

    // A placeholder main store in the same batch must not flip batch_shows_main.
    let (with_placeholder, ph_norm) = normalize_all(vec![one(vec![
        window(&[1], None, &[1, 2, 3, 4]),
        store(&[], None, &[1, 2, 3, 4]),
    ])]);
    assert_eq!(
        stored(&with_placeholder[0].events[0]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert_eq!(ph_norm.counts().window_only_stores, 1);
    assert_eq!(ph_norm.counts().dropped(DropReason::Placeholder), 1);
}

#[test]
fn window_only_copies_count_per_group_tier_and_hash_across_main_transition() {
    let root = engine_hash::sglang_chain(&[1, 2, 3, 4], 4, None)[0].1;
    let main_root = engine_hash::sglang_chain(&[21, 22, 23, 24], 4, None)[0].1;
    let child_a = engine_hash::sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)[1].1;
    let child_b = engine_hash::sglang_chain(&[1, 2, 3, 4, 9, 10, 11, 12], 4, None)[1].1;
    let child_c = engine_hash::sglang_chain(&[1, 2, 3, 4, 13, 14, 15, 16], 4, None)[1].1;
    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    normalize(
        &mut normalizer,
        one(vec![
            window(&[root], None, &[1, 2, 3, 4]),
            window(&[root], None, &[1, 2, 3, 4]),
            with(window(&[root], None, &[1, 2, 3, 4]), "medium", json!("CPU")),
            with(remove_in(&[root], 1), "medium", json!("CPU")),
            window(&[child_a], Some(root), &[5, 6, 7, 8]),
            remove_in(&[root], 1),
            window(&[child_b], Some(root), &[9, 10, 11, 12]),
            remove_in(&[root], 1),
            window(&[child_c], Some(root), &[13, 14, 15, 16]),
        ]),
        1,
        &mut event_id,
    );
    let counts = normalizer.counts();
    assert_eq!(counts.hash_checked, 5);
    assert_eq!(counts.hash_mismatch, 0);
    assert_eq!(
        counts.hash_unverifiable, 1,
        "child_c must be unverifiable once both GPU window-only copies are removed"
    );

    normalize(
        &mut normalizer,
        one(vec![
            window(&[root], None, &[1, 2, 3, 4]),
            store(&[main_root], None, &[21, 22, 23, 24]),
            store(&[root], None, &[1, 2, 3, 4]),
            remove_in(&[root], 1),
            store(&[child_a], Some(root), &[5, 6, 7, 8]),
        ]),
        2,
        &mut event_id,
    );
    let counts = normalizer.counts();
    assert_eq!(counts.hash_checked, 8);
    assert_eq!(counts.hash_mismatch, 0);
    assert_eq!(
        counts.hash_unverifiable, 1,
        "post-transition group removal must not drop main_root's replacement copy"
    );
}

#[test]
fn malformed_kvcr_events_preserve_residency_agent_ownership() {
    let kvcr = batch_from(one(vec![
        with(
            with(store(&[1], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
            "parent_block_hash",
            json!("bad"),
        ),
        with(
            with(store(&[2], None, &[1, 2, 3, 4]), "ownership", json!("KVCR")),
            "block_hashes",
            json!("bad"),
        ),
        with(
            with(store(&[3], None, &[1, 2, 3, 4]), "ownership", json!("kvcr")),
            "group_idx",
            json!("bad"),
        ),
        with(
            with(remove(&[1]), "ownership", json!("kvcr")),
            "block_hashes",
            json!("bad"),
        ),
        with(
            with(remove(&[2]), "ownership", json!("KVCR")),
            "group_idx",
            json!(true),
        ),
    ]));
    assert!(kvcr.events.iter().all(is_residency_agent_event));
    assert!(!kvcr.events.iter().any(is_unowned_clear));
    assert!(!kvcr.events.iter().any(is_owned_clear));

    let unowned = batch_from(one(vec![with(
        store(&[1], None, &[1, 2, 3, 4]),
        "parent_block_hash",
        json!("bad"),
    )]));
    assert!(!unowned.events.iter().any(is_residency_agent_event));
}

#[test]
fn removal_preceding_groups_first_typed_store_preserves_main_parent_namespace() {
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[10], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("tenant-a"),
        ),
        remove_in(&[10], 1),
        window(&[10], None, &[1, 2, 3, 4]),
        store(&[11], Some(10), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(batches[0].events.len(), 3, "{:?}", batches[0].events);
    assert!(stored(&batches[0].events[1]).blocks[0].token_ids.is_empty());
    assert_eq!(
        stored(&batches[0].events[2]).cache_salt.as_deref(),
        Some("tenant-a")
    );
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    assert_eq!(normalizer.counts().forwarded_removed, 0);
}

#[test]
fn lookahead_sees_preceding_malformed_main_hint_for_kindless_recovery() {
    let kindless_group0 = |hash: i64| {
        with(
            store(&[hash], None, &[1, 2, 3, 4]),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        window(&[2], None, &[]),
        kindless_group0(3),
    ])]);
    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    let win = stored(&batches[0].events[0]);
    assert_eq!(win.group_idx, Some(1));
    assert!(win.blocks[0].token_ids.is_empty());
    assert_eq!(
        stored(&batches[0].events[1]).kv_cache_spec_kind.as_deref(),
        Some("full_attention")
    );
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(normalizer.counts().dropped(DropReason::Placeholder), 0);
    assert_eq!(
        (
            normalizer.counts().group_stores,
            normalizer.counts().window_only_stores
        ),
        (1, 0)
    );

    let (no_main, no_main_norm) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        window(&[2], None, &[1, 2, 3, 4]),
    ])]);
    assert_eq!(
        stored(&no_main[0].events[0]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        (
            no_main_norm.counts().group_stores,
            no_main_norm.counts().window_only_stores
        ),
        (0, 1)
    );
}

#[test]
fn default_main_removal_after_shown_non_main_group_splits_to_main_lane() {
    use crate::kv_state::LiveState;

    let kindless_group1 = |hash: i64, salt: Option<&str>| {
        let ev = with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            Value::Null,
        );
        match salt {
            Some(s) => with(ev, "cache_salt", json!(s)),
            None => ev,
        }
    };

    let (valid_batches, valid_norm) = normalize_all(vec![
        one(vec![
            store(&[1], None, &[1, 2, 3, 4]),
            kindless_group1(40, Some("s1")),
        ]),
        one(vec![window(&[41], None, &[1, 2, 3, 4])]),
        one(vec![
            remove_in(&[40, 41], 1),
            store(&[42], Some(40), &[5, 6, 7, 8]),
        ]),
    ]);
    assert_eq!(
        valid_batches[2].events.len(),
        3,
        "{:?}",
        valid_batches[2].events
    );
    let main_rm = removed(&valid_batches[2].events[0]);
    assert_eq!(
        (main_rm.block_hashes.as_slice(), main_rm.group_idx),
        (&[40][..], None)
    );
    let grp_rm = removed(&valid_batches[2].events[1]);
    assert_eq!(
        (grp_rm.block_hashes.as_slice(), grp_rm.group_idx),
        (&[41][..], Some(1))
    );
    assert_eq!(stored(&valid_batches[2].events[2]).cache_salt, None);
    assert_eq!(valid_norm.counts().group_removals, 1);
    let mut state = LiveState::new();
    for batch in &valid_batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 40), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 41), 0);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 1), 1);

    let (malformed_batches, malformed_norm) = normalize_all(vec![
        one(vec![
            store(&[1], None, &[1, 2, 3, 4]),
            kindless_group1(50, Some("s5")),
        ]),
        one(vec![
            with(
                window(&[99], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            kindless_group1(51, None),
        ]),
        one(vec![remove_in(&[50], 1)]),
    ]);
    assert_eq!(malformed_batches[2].events.len(), 1);
    let only_main = removed(&malformed_batches[2].events[0]);
    assert_eq!(
        (only_main.block_hashes.as_slice(), only_main.group_idx),
        (&[50][..], None)
    );
    assert_eq!(malformed_norm.counts().group_removals, 0);
    let mut state = LiveState::new();
    for batch in &malformed_batches {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 50), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 51), 1);
}

#[test]
fn ungrouped_removal_reconciles_default_main_copies() {
    let kindless_group1 = |hash: i64, salt: &str| {
        with(
            with(
                with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
                "kv_cache_spec_kind",
                Value::Null,
            ),
            "cache_salt",
            json!(salt),
        )
    };
    let ungrouped_remove =
        |hashes: &[i64]| json!({"type": "BlockRemoved", "block_hashes": hashes, "medium": "GPU"});

    let (batches, normalizer) = normalize_all(vec![
        one(vec![kindless_group1(10, "s1"), ungrouped_remove(&[10])]),
        one(vec![
            with(
                store(&[10], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("main"),
            ),
            with(
                window(&[10], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            remove_in(&[10], 1),
            store(&[11], Some(10), &[5, 6, 7, 8]),
        ]),
    ]);
    assert_eq!(batches[1].events.len(), 2, "{:?}", batches[1].events);
    assert_eq!(
        stored(&batches[1].events[1]).cache_salt.as_deref(),
        Some("main")
    );
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );

    let (partial, partial_norm) = normalize_all(vec![
        one(vec![
            kindless_group1(20, "s2"),
            kindless_group1(20, "s2"),
            ungrouped_remove(&[20]),
        ]),
        one(vec![
            with(
                store(&[20], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("main2"),
            ),
            with(
                window(&[20], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            remove_in(&[20], 1),
            remove_in(&[20], 1),
            store(&[21], Some(20), &[5, 6, 7, 8]),
        ]),
    ]);
    assert_eq!(partial[1].events.len(), 3, "{:?}", partial[1].events);
    assert_eq!(
        stored(&partial[1].events[2]).cache_salt.as_deref(),
        Some("main2")
    );
    assert_eq!(
        partial_norm
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
}

#[test]
fn window_only_removal_without_owned_copy_preserves_other_groups_block() {
    let window_in = |group: u32, hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        with(window(hashes, parent, tokens), "group_idx", json!(group))
    };
    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            window_in(1, &[10], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("g1-salt"),
        ),
        window_in(2, &[20], None, &[1, 2, 3, 4]),
        with(
            window_in(2, &[10], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        remove_in(&[10], 2),
        window_in(1, &[11], Some(10), &[5, 6, 7, 8]),
        remove_in(&[10, 20], 2),
        window_in(1, &[12], Some(10), &[9, 10, 11, 12]),
    ])]);
    assert_eq!(batches[0].events.len(), 5, "{:?}", batches[0].events);
    assert_eq!(
        stored(&batches[0].events[2]).cache_salt.as_deref(),
        Some("g1-salt")
    );
    let partial = removed(&batches[0].events[3]);
    assert_eq!(
        (partial.block_hashes.as_slice(), partial.group_idx),
        (&[20][..], Some(2))
    );
    assert_eq!(
        stored(&batches[0].events[4]).cache_salt.as_deref(),
        Some("g1-salt")
    );
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );

    let root = engine_hash::sglang_chain(&[1, 2, 3, 4], 4, None)[0].1;
    let other = engine_hash::sglang_chain(&[9, 10, 11, 12], 4, None)[0].1;
    let child = engine_hash::sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)[1].1;
    let mut checked = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    normalize(
        &mut checked,
        one(vec![
            window_in(1, &[root], None, &[1, 2, 3, 4]),
            window_in(2, &[other], None, &[9, 10, 11, 12]),
            with(
                window_in(2, &[root], None, &[1, 2, 3, 4]),
                "parent_block_hash",
                json!("bad"),
            ),
            remove_in(&[root], 2),
            window_in(1, &[child], Some(root), &[5, 6, 7, 8]),
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(
        (
            checked.counts().hash_checked,
            checked.counts().hash_mismatch,
            checked.counts().hash_unverifiable
        ),
        (3, 0, 0)
    );
}

#[test]
fn window_only_to_main_transition_reconciles_pre_transition_copies_in_normalizer_and_live_state() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let kindless = |group: u32, hash: i64, salt: &str| {
        with(
            with(
                with(
                    store(&[hash], None, &[1, 2, 3, 4]),
                    "group_idx",
                    json!(group),
                ),
                "kv_cache_spec_kind",
                Value::Null,
            ),
            "cache_salt",
            json!(salt),
        )
    };
    let (batches, normalizer) = normalize_all(vec![
        one(vec![kindless(1, 10, "old")]),
        one(vec![window(&[20], None, &[1, 2, 3, 4])]),
        one(vec![with(
            store(&[10], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("main"),
        )]),
        one(vec![remove_in(&[10], 1)]),
        one(vec![store(&[11], Some(10), &[5, 6, 7, 8])]),
    ]);
    let post_rm = removed(&batches[3].events[0]);
    assert_eq!(
        (post_rm.block_hashes.as_slice(), post_rm.group_idx),
        (&[10][..], Some(1))
    );
    assert_eq!(
        stored(&batches[4].events[0]).cache_salt.as_deref(),
        Some("main")
    );
    assert_eq!(normalizer.counts().group_removals, 1);

    let mut state = LiveState::new();
    for batch in &batches[..3] {
        state.apply(batch);
    }
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 10), 1);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 20), 1);
    let snap: Vec<common::KvEventBatch> = SnapshotChunks::at(state.snapshot(), 2, 2.0, 0).collect();
    let stores: Vec<_> = snap
        .iter()
        .flat_map(|c| &c.events)
        .filter_map(|e| match &e.data {
            Some(kv_cache_event::Data::Stored(s)) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(stores.len(), 2, "{stores:?}");
    assert_eq!(stores[0].group_idx, Some(1));
    assert!(stores[0].blocks[0].token_ids.is_empty());
    assert_eq!(stores[1].group_idx, Some(0));
    assert_eq!(
        stores[1].kv_cache_spec_kind.as_deref(),
        Some("full_attention")
    );
    assert_eq!(stores[1].cache_salt.as_deref(), Some("main"));

    state.apply(&batches[3]);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 10), 1);

    let (same_batch, _) = normalize_all(vec![
        one(vec![kindless(1, 10, "old")]),
        one(vec![window(&[20], None, &[1, 2, 3, 4])]),
        one(vec![
            remove_in(&[10], 1),
            with(
                store(&[10], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("main"),
            ),
        ]),
    ]);
    assert_eq!(removed(&same_batch[2].events[0]).group_idx, Some(1));
}

#[test]
fn default_main_store_and_removal_stay_consistent_across_snapshot_resync() {
    use crate::kv_state::{LiveState, SnapshotChunks};

    let kindless_g1 = |hash: i64| {
        with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let (batches, _) = normalize_all(vec![
        one(vec![store(&[1], None, &[1, 2, 3, 4]), kindless_g1(40)]),
        one(vec![window(&[41], None, &[1, 2, 3, 4])]),
        one(vec![remove_in(&[40], 1)]),
    ]);
    let mut state = LiveState::new();
    state.apply(&batches[0]);
    state.apply(&batches[1]);
    let chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::at(state.snapshot(), 1, 2.0, 0).collect();
    let replayed_40 = chunks
        .iter()
        .flat_map(|c| &c.events)
        .filter_map(|e| match &e.data {
            Some(kv_cache_event::Data::Stored(s))
                if s.blocks.iter().any(|b| b.block_hash == 40) =>
            {
                Some(s)
            }
            _ => None,
        })
        .next()
        .expect("40 in snapshot");
    assert_eq!(replayed_40.group_idx, None);
    assert_eq!(replayed_40.kv_cache_spec_kind, None);

    state.apply(&batches[2]);
    assert_eq!(state.copies(Some(0), KvCacheTier::Device, 40), 0);

    // Kindless store before main (without window-only) also replays ungrouped once main appears.
    let (before_main, _) = normalize_all(vec![
        one(vec![kindless_g1(40)]),
        one(vec![store(&[1], None, &[1, 2, 3, 4])]),
        one(vec![window(&[41], None, &[1, 2, 3, 4])]),
    ]);
    assert_eq!(stored(&before_main[0].events[0]).group_idx, Some(1));
    let mut state = LiveState::new();
    for batch in &before_main {
        state.apply(batch);
    }
    let chunks: Vec<common::KvEventBatch> =
        SnapshotChunks::at(state.snapshot(), 2, 2.0, 0).collect();
    let replayed = chunks
        .iter()
        .flat_map(|c| &c.events)
        .filter_map(|e| match &e.data {
            Some(kv_cache_event::Data::Stored(s))
                if s.blocks.iter().any(|b| b.block_hash == 40) =>
            {
                Some(s)
            }
            _ => None,
        })
        .next()
        .expect("40 in snapshot");
    assert_eq!(replayed.group_idx, None);
}

#[test]
fn lookahead_tracks_explicit_kind_changes_in_event_order() {
    let kindless_g0 = |hash: i64, tokens: &[u32]| {
        with(
            store(&[hash], None, tokens),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let window_g0 =
        |hash: i64, tokens: &[u32]| with(window(&[hash], None, tokens), "group_idx", json!(0));

    let (batches, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        window_g0(10, &[1, 2, 3, 4]),
        kindless_g0(20, &[5, 6, 7, 8]),
    ])]);
    assert_eq!(batches[0].events.len(), 2, "{:?}", batches[0].events);
    assert_eq!(
        stored(&batches[0].events[0]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        stored(&batches[0].events[1]).blocks[0].token_ids,
        vec![5, 6, 7, 8]
    );
    assert_eq!(
        (
            normalizer.counts().window_only_stores,
            normalizer.counts().group_stores,
            normalizer.counts().dropped(DropReason::Malformed),
        ),
        (2, 0, 1)
    );

    let (main_first, main_norm) = normalize_all(vec![one(vec![
        with(
            store(&[1], None, &[1, 2, 3, 4]),
            "parent_block_hash",
            json!("bad"),
        ),
        kindless_g0(20, &[5, 6, 7, 8]),
        window_g0(10, &[1, 2, 3, 4]),
    ])]);
    assert_eq!(main_first[0].events.len(), 2, "{:?}", main_first[0].events);
    assert_eq!(
        stored(&main_first[0].events[0])
            .kv_cache_spec_kind
            .as_deref(),
        Some("full_attention")
    );
    assert_eq!(
        stored(&main_first[0].events[0]).blocks[0].token_ids,
        vec![5, 6, 7, 8]
    );
    assert!(stored(&main_first[0].events[1]).blocks[0]
        .token_ids
        .is_empty());
    assert_eq!(
        (
            main_norm.counts().window_only_stores,
            main_norm.counts().group_stores,
        ),
        (0, 1)
    );
}

#[test]
fn ungrouped_removal_tracks_remaining_budget_without_discarding_surviving_owners() {
    let kindless = |group: u32, hash: i64, salt: &str| {
        with(
            with(
                with(
                    store(&[hash], None, &[1, 2, 3, 4]),
                    "group_idx",
                    json!(group),
                ),
                "kv_cache_spec_kind",
                Value::Null,
            ),
            "cache_salt",
            json!(salt),
        )
    };
    let bad_window = |group: u32, hash: i64| {
        with(
            with(
                window(&[hash], None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "parent_block_hash",
            json!("bad"),
        )
    };
    let ungrouped_remove =
        |hashes: &[i64]| json!({"type": "BlockRemoved", "block_hashes": hashes, "medium": "GPU"});

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            kindless(1, 10, "s1"),
            kindless(2, 10, "s1"),
            ungrouped_remove(&[10]),
        ]),
        one(vec![
            bad_window(2, 10),
            remove_in(&[10], 2),
            store(&[11], Some(10), &[5, 6, 7, 8]),
        ]),
    ]);
    assert_eq!(batches[1].events.len(), 2, "{:?}", batches[1].events);
    let rm = removed(&batches[1].events[0]);
    assert_eq!(
        (rm.block_hashes.as_slice(), rm.group_idx),
        (&[10][..], None)
    );
    assert_eq!(stored(&batches[1].events[1]).cache_salt, None);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        0
    );

    let (capped, cap_norm) = normalize_all(vec![
        one(vec![
            kindless(1, 20, "s2"),
            kindless(2, 20, "s2"),
            ungrouped_remove(&[20]),
        ]),
        one(vec![
            with(
                store(&[20], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("main"),
            ),
            bad_window(1, 20),
            bad_window(2, 20),
            remove_in(&[20], 2),
            remove_in(&[20], 1),
            store(&[21], Some(20), &[5, 6, 7, 8]),
        ]),
    ]);
    assert_eq!(capped[1].events.len(), 3, "{:?}", capped[1].events);
    assert_eq!(
        stored(&capped[1].events[2]).cache_salt.as_deref(),
        Some("main")
    );
    assert_eq!(
        cap_norm.counts().dropped(DropReason::NonMainAttentionGroup),
        1
    );
}

#[test]
fn window_only_per_lane_ownership_is_independent_of_saturated_tier_cap() {
    use crate::kv_state::LiveState;

    let window_in = |group: u32, hash: i64| {
        with(
            window(&[hash], None, &[1, 2, 3, 4]),
            "group_idx",
            json!(group),
        )
    };
    let mut events: Vec<Value> = (0..COPIES_CAP).map(|_| window_in(1, 10)).collect();
    events.push(window_in(2, 10));
    events.push(remove_in(&[10], 2));
    for _ in 0..COPIES_CAP {
        events.push(remove_in(&[10], 1));
    }
    let (batches, normalizer) = normalize_all(vec![one(events), one(vec![remove_in(&[10], 1)])]);
    let mut state = LiveState::new();
    for batch in &batches {
        state.apply(batch);
    }
    assert_eq!(
        normalizer.counts().forwarded_removed,
        u64::from(COPIES_CAP) + 1
    );
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 10), 0);
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 2, 10), 0);
    assert_eq!(state.blocks(), 0);
}

#[test]
fn single_event_normalize_matches_normalize_batch_on_split_removals() {
    let kindless_g1 = |hash: i64| {
        with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            Value::Null,
        )
    };
    let raw_batches = vec![
        one(vec![store(&[1], None, &[1, 2, 3, 4]), kindless_g1(40)]),
        one(vec![window(&[41], None, &[1, 2, 3, 4])]),
        one(vec![remove_in(&[40, 41], 1)]),
    ];
    let (batched, batch_norm) = normalize_all(raw_batches.clone());
    let batch_events: Vec<_> = batched.into_iter().flat_map(|b| b.events).collect();

    let mut single_norm = Normalizer::new();
    let mut single_events = Vec::new();
    let mut event_id = 0u64;
    for raw in raw_batches {
        let wire = batch_from(raw);
        for event in wire.events {
            event_id += 1;
            let _ = single_norm.normalize(event, wire.dp_rank, event_id, &mut single_events);
        }
    }
    assert_eq!(single_events, batch_events);
    assert_eq!(
        single_norm.counts().forwarded_removed,
        batch_norm.counts().forwarded_removed
    );
    assert_eq!(
        single_norm.counts().group_removals,
        batch_norm.counts().group_removals
    );

    let win_batches = vec![
        one(vec![kindless_g1(40)]),
        one(vec![window(&[41], None, &[1, 2, 3, 4])]),
        one(vec![remove_in(&[40, 41], 1)]),
    ];
    let (win_batched, _) = normalize_all(win_batches.clone());
    let win_batch_events: Vec<_> = win_batched.into_iter().flat_map(|b| b.events).collect();
    let mut win_single_norm = Normalizer::new();
    let mut win_single_events = Vec::new();
    let mut win_id = 0u64;
    for raw in win_batches {
        let wire = batch_from(raw);
        for event in wire.events {
            win_id += 1;
            let _ = win_single_norm.normalize(event, wire.dp_rank, win_id, &mut win_single_events);
        }
    }
    assert_eq!(win_single_events, win_batch_events);
}

#[test]
fn window_only_masked_store_remains_owned_by_group_idx_until_removed() {
    use crate::kv_state::LiveState;

    let window_in = |group: u32, hash: i64, parent: Option<i64>, tokens: &[u32], mask: u64| {
        with(
            with(window(&[hash], parent, tokens), "group_idx", json!(group)),
            "group_mask",
            json!(mask),
        )
    };
    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            with(
                window_in(1, 10, None, &[1, 2, 3, 4], 6),
                "cache_salt",
                json!("g1-salt"),
            ),
            window_in(2, 20, None, &[1, 2, 3, 4], 4),
            with(remove_in(&[10], 2), "group_mask", json!(4)),
            window_in(1, 11, Some(10), &[5, 6, 7, 8], 2),
            with(remove_in(&[10], 1), "group_mask", json!(2)),
        ]),
        one(vec![
            store(&[30], None, &[1, 2, 3, 4]),
            with(remove_in(&[10], 2), "group_mask", json!(4)),
        ]),
    ]);
    let mut state = LiveState::new();
    state.apply(&batches[0]);
    assert_eq!(batches[0].events.len(), 4, "{:?}", batches[0].events);
    assert_eq!(
        stored(&batches[0].events[2]).cache_salt.as_deref(),
        Some("g1-salt")
    );
    assert_eq!(state.group_copies(Some(0), KvCacheTier::Device, 1, 10), 0);
    assert_eq!(state.counts().removed_unknown, 0);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        1
    );
    assert_eq!(removed(&batches[1].events[1]).group_mask, Some(4));
}
