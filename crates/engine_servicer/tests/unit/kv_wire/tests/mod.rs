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
fn wide_token_stores_forward_leading_u32_prefix_and_drop_wide_tail() {
    let pad: u64 = 750_437_259_385_834_976;
    let max_u32 = u64::from(u32::MAX);
    let mixed = with(
        with(
            with(
                with(
                    store(&[10, 11, 12], Some(9), &[]),
                    "cache_salt",
                    json!("tenant-a"),
                ),
                "session_id",
                json!("req-mm"),
            ),
            "extra_keys",
            json!([["k0"], ["k1"], ["k2"]]),
        ),
        "token_ids",
        json!([1, 2, 3, max_u32, max_u32 + 1, pad, 7, 8, 9, 10, 11, 12]),
    );
    let all_wide = with(
        store(&[20, 21], None, &[]),
        "token_ids",
        json!([1, pad, 3, 4, 5, 6, 7, 8]),
    );
    let max_u64 = with(
        store(&[22], None, &[]),
        "token_ids",
        json!([u64::MAX, 2, 3, 4]),
    );
    let negative = with(store(&[30], None, &[]), "token_ids", json!([1, -2, 3, 4]));
    let bad_after_wide = with(
        store(&[31], None, &[]),
        "token_ids",
        json!([1, pad, "bad", 4]),
    );
    let mixed_shapes = with(store(&[32], None, &[]), "token_ids", json!([pad, [1, 2]]));
    let array_mixed = json!([
        "BlockStored",
        [40, 41],
        null,
        [10, 11, 12, 13, pad, 15, 16, 17],
        4,
        null,
        "GPU",
    ]);
    let (batches, normalizer) = normalize_all(vec![one(vec![
        store(&[9], None, &[101, 102, 103, 104]),
        mixed,
        all_wide,
        max_u64,
        negative,
        bad_after_wide,
        mixed_shapes,
        array_mixed,
    ])]);
    assert_eq!(batches[0].events.len(), 3);
    let first = stored(&batches[0].events[1]);
    assert_eq!(first.parent_block_hash, Some(9));
    assert_eq!(first.cache_salt.as_deref(), Some("tenant-a"));
    assert_eq!(first.session_id.as_deref(), Some("req-mm"));
    assert_eq!(first.blocks.len(), 1);
    assert_eq!(first.blocks[0].block_hash, 10);
    assert_eq!(first.blocks[0].token_ids, vec![1, 2, 3, u32::MAX]);
    assert_eq!(first.blocks[0].extra_keys.len(), 1);
    let from_array = stored(&batches[0].events[2]);
    assert_eq!(from_array.blocks.len(), 1);
    assert_eq!(from_array.blocks[0].block_hash, 40);
    assert_eq!(from_array.blocks[0].token_ids, vec![10, 11, 12, 13]);
    let counts = normalizer.counts();
    assert_eq!(counts.forwarded_stored, 3);
    assert_eq!(counts.dropped(DropReason::WideToken), 4);
    assert_eq!(counts.dropped(DropReason::Malformed), 3);
}

#[test]
fn wide_token_bigrams_hash_check_lanes_and_structural_gates() {
    let pad: u64 = 750_437_259_385_834_976;
    let prefix_hash = engine_hash::sglang_chain(&[1, 2, 3, 4], 4, None)[0].1;
    let mut normalizer = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    let batch = normalize(
        &mut normalizer,
        one(vec![
            with(
                store(&[prefix_hash, 101, 102], None, &[]),
                "token_ids",
                json!([1, 2, 3, 4, pad, pad, pad, pad, 9, 10, 11, 12]),
            ),
            with(
                store(&[prefix_hash, 103], None, &[]),
                "token_ids",
                json!([1, 2, 3, 4, pad + 1, pad + 1, pad + 1, pad + 1]),
            ),
            store(&[201], Some(101), &[9, 10, 11, 12]),
            with(
                store(&[300, 301], None, &[]),
                "token_ids",
                json!([
                    [1, 2],
                    [2, 3],
                    [3, 4],
                    [4, 5],
                    [5, pad],
                    [pad, 7],
                    [7, 8],
                    [8, 9]
                ]),
            ),
            with(
                store(&[302], None, &[]),
                "token_ids",
                json!([[1, 2], [2, 3], [3, 4], [4, pad]]),
            ),
            with(
                store(&[400, 400], None, &[]),
                "token_ids",
                json!([1, 2, 3, 4, 5, pad, 7, 8]),
            ),
            with(
                store(&[401], None, &[]),
                "token_ids",
                json!([1, 2, 3, 4, 5, pad]),
            ),
            with(
                with(store(&[402], None, &[]), "token_ids", json!([pad, 2, 3, 4])),
                "ownership",
                json!("kvcr"),
            ),
            with(
                window(&[500], None, &[]),
                "token_ids",
                json!([pad, 2, 3, 4]),
            ),
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(batch.events.len(), 5);
    assert_eq!(stored(&batch.events[0]).blocks.len(), 1);
    assert_eq!(stored(&batch.events[0]).blocks[0].block_hash, prefix_hash);
    assert_eq!(stored(&batch.events[1]).blocks.len(), 1);
    assert_eq!(stored(&batch.events[1]).blocks[0].block_hash, prefix_hash);
    assert_eq!(stored(&batch.events[3]).blocks.len(), 1);
    assert_eq!(stored(&batch.events[3]).blocks[0].block_hash, 300);
    assert_eq!(
        stored(&batch.events[3]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert!(stored(&batch.events[4]).blocks[0].token_ids.is_empty());
    let counts = normalizer.counts();
    assert_eq!(counts.duplicate_stores, 1);
    assert_eq!(counts.bigram_stores, 1);
    assert_eq!(counts.group_stores, 1);
    assert_eq!(counts.hash_checked, 3);
    assert_eq!(counts.hash_mismatch, 1);
    assert_eq!(counts.hash_unverifiable, 1);
    assert_eq!(counts.dropped(DropReason::WideToken), 4);
    assert_eq!(counts.dropped(DropReason::SelfReferencingHashes), 1);
    assert_eq!(counts.dropped(DropReason::UnalignedBlocks), 1);
    assert_eq!(counts.dropped(DropReason::UnsupportedOwnership), 1);
    assert_eq!(counts.dropped(DropReason::Malformed), 0);

    let (tail_batches, tail_norm) = normalize_all(vec![one(vec![
        with(
            window(&[1, 2], None, &[]),
            "token_ids",
            json!([pad, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        ),
        with(
            window(&[3, 4], None, &[]),
            "token_ids",
            json!([1, 2, 3, 4, 5, 6, 7, 8, 9, pad, 11, 12]),
        ),
    ])]);
    assert_eq!(tail_batches[0].events.len(), 2);
    assert_eq!(stored(&tail_batches[0].events[0]).blocks.len(), 2);
    assert_eq!(stored(&tail_batches[0].events[1]).blocks.len(), 1);
    assert_eq!(
        stored(&tail_batches[0].events[1]).blocks[0].token_ids,
        vec![5, 6, 7, 8]
    );
    assert_eq!(tail_norm.counts().dropped(DropReason::WideToken), 1);
    assert_eq!(tail_norm.counts().tail_aligned_stores, 2);
}

#[test]
fn full_attention_mismatched_span_is_unaligned_even_with_leading_wide_token() {
    let wide: u64 = 1 << 32;
    let two_wide = |hashes: &[i64], tokens: Value| {
        with(
            with(store(hashes, None, &[]), "block_size", json!(2)),
            "token_ids",
            tokens,
        )
    };
    let sglang_like = json!({
        "type": "BlockStored",
        "block_hashes": [3],
        "parent_block_hash": null,
        "token_ids": [wide, 2, 3, 4],
        "block_size": 2,
        "lora_id": null,
        "medium": "GPU",
    });
    let (batches, normalizer) = normalize_all(vec![one(vec![
        two_wide(&[1], json!([wide, 2, 3, 4])),
        two_wide(&[2], json!([1, 2, 3, 4])),
        sglang_like,
    ])]);
    assert!(batches[0].events.is_empty(), "{:?}", batches[0].events);
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::UnalignedBlocks), 3);
    assert_eq!(counts.dropped(DropReason::WideToken), 0);
    assert_eq!(counts.tail_aligned_stores, 0);
}

#[test]
fn wide_token_debug_log_distinguishes_truncation_from_complete_drop() {
    let pad: u64 = 750_437_259_385_834_976;
    let (logs, _guard) = crate::testing::thread_logs(tracing::Level::DEBUG);
    let (_, normalizer) = normalize_all(vec![one(vec![
        with(
            store(&[10, 11], None, &[]),
            "token_ids",
            json!([1, 2, 3, 4, pad, 6, 7, 8]),
        ),
        with(store(&[20], None, &[]), "token_ids", json!([pad, 2, 3, 4])),
    ])]);
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 2);
    let truncated = logs.lines_containing("KV event prefix-truncated");
    let dropped = logs.lines_containing("KV event not forwarded");
    assert_eq!(
        truncated.len(),
        1,
        "truncated={truncated:?} dropped={dropped:?}"
    );
    assert_eq!(
        dropped.len(),
        1,
        "truncated={truncated:?} dropped={dropped:?}"
    );
}

#[test]
fn provisional_window_only_copies_do_not_authorize_main_wide_continuations() {
    let pad: u64 = 750_437_259_385_834_976;
    let wide_store = |hashes: &[i64], parent: Option<i64>, tokens: Value| {
        with(store(hashes, parent, &[]), "token_ids", tokens)
    };
    let wide_window = |hashes: &[i64], parent: Option<i64>, tokens: Value| {
        with(window(hashes, parent, &[]), "token_ids", tokens)
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            window(&[7], None, &[1, 2, 3, 4]),
            window(&[7], None, &[1, 2, 3, 4]),
            wide_window(&[8, 9], Some(7), json!([5, 6, 7, 8, pad, 10, 11, 12])),
        ]),
        one(vec![wide_store(
            &[10, 11],
            Some(7),
            json!([9, 10, 11, 12, pad, 14, 15, 16]),
        )]),
        one(vec![
            store(&[12], Some(7), &[9, 10, 11, 12]),
            wide_store(
                &[13, 14],
                Some(12),
                json!([13, 14, 15, 16, pad, 18, 19, 20]),
            ),
        ]),
        one(vec![
            store(&[7], None, &[1, 2, 3, 4]),
            wide_store(&[15, 16], Some(7), json!([5, 6, 7, 8, pad, 10, 11, 12])),
        ]),
        one(vec![
            remove_in(&[7], 1),
            wide_store(&[17, 18], Some(7), json!([17, 18, 19, 20, pad, 22, 23, 24])),
        ]),
        one(vec![
            remove_in(&[7], 0),
            wide_store(&[19, 20], Some(7), json!([21, 22, 23, 24, pad, 26, 27, 28])),
        ]),
    ]);
    assert_eq!(batches[0].events.len(), 3);
    assert_eq!(stored(&batches[0].events[2]).parent_block_hash, Some(7));
    assert_eq!(stored(&batches[0].events[2]).blocks[0].block_hash, 8);
    assert!(
        batches[1].events.is_empty(),
        "provisional window-only hash 7 must not authorize main wide store: {:?}",
        batches[1].events
    );
    assert_eq!(batches[2].events.len(), 1);
    assert_eq!(stored(&batches[2].events[0]).blocks[0].block_hash, 12);
    assert_eq!(batches[3].events.len(), 2);
    assert_eq!(stored(&batches[3].events[1]).blocks[0].block_hash, 15);
    assert_eq!(batches[4].events.len(), 2);
    assert_eq!(stored(&batches[4].events[1]).blocks[0].block_hash, 17);
    assert_eq!(
        batches[5].events.len(),
        1,
        "only the group-0 removal should forward once the sole main copy of 7 is evicted"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 6);

    let mut direct = Normalizer::new();
    let direct_batch = batch_from(one(vec![
        window(&[7], None, &[1, 2, 3, 4]),
        wide_store(&[10, 11], Some(7), json!([5, 6, 7, 8, pad, 10, 11, 12])),
    ]));
    let mut events = direct_batch.events.into_iter();
    assert!(direct.normalize(events.next().unwrap(), Some(0), 1).is_ok());
    assert_eq!(
        direct.normalize(events.next().unwrap(), Some(0), 2),
        Err(DropReason::WideToken)
    );

    let groupless_wide = json!({
        "type": "BlockStored",
        "block_hashes": [10, 11],
        "parent_block_hash": 7,
        "token_ids": [5, 6, 7, 8, pad, 10, 11, 12],
        "block_size": 4,
        "lora_id": null,
        "medium": "GPU",
    });
    let (groupless_batches, groupless_norm) = normalize_all(vec![
        one(vec![window(&[7], None, &[1, 2, 3, 4])]),
        one(vec![groupless_wide]),
    ]);
    assert!(groupless_batches[1].events.is_empty());
    assert_eq!(groupless_norm.counts().dropped(DropReason::WideToken), 1);
}

#[test]
fn rejected_main_stores_preserve_window_provisional_parents_and_namespaces() {
    let pad: u64 = 750_437_259_385_834_976;
    let wide_window = |hashes: &[i64], parent: Option<i64>, tokens: Value| {
        with(window(hashes, parent, &[]), "token_ids", tokens)
    };
    let groupless_cpu_placeholder = json!({
        "type": "BlockStored",
        "block_hashes": [90],
        "parent_block_hash": null,
        "token_ids": [],
        "block_size": 0,
        "lora_id": null,
        "medium": "CPU",
    });
    let grouped_cpu_placeholder = with(
        with(store(&[91], None, &[]), "block_size", json!(0)),
        "medium",
        json!("CPU"),
    );
    let grouped_kvcr = with(
        store(&[92], None, &[1, 2, 3, 4]),
        "ownership",
        json!("kvcr"),
    );
    let grouped_remote = with(
        store(&[93], None, &[1, 2, 3, 4]),
        "locality",
        json!("REMOTE"),
    );
    let grouped_unknown_medium = with(store(&[94], None, &[1, 2, 3, 4]), "medium", json!("TAPE"));
    let dropped_wide_main = with(
        store(&[95, 96], Some(7), &[]),
        "token_ids",
        json!([5, 6, 7, 8, pad, 10, 11, 12]),
    );

    let (batches, normalizer) = normalize_all(vec![
        one(vec![with(
            window(&[7], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("tenant-w"),
        )]),
        one(vec![
            groupless_cpu_placeholder.clone(),
            grouped_cpu_placeholder,
            grouped_kvcr,
            grouped_remote,
            grouped_unknown_medium,
            dropped_wide_main,
        ]),
        one(vec![wide_window(
            &[8, 9],
            Some(7),
            json!([5, 6, 7, 8, pad, 10, 11, 12]),
        )]),
    ]);
    assert!(batches[1].events.is_empty(), "{:?}", batches[1].events);
    assert_eq!(
        batches[2].events.len(),
        1,
        "wide window child of live provisional parent 7 must forward after rejected main stores"
    );
    let child = stored(&batches[2].events[0]);
    assert_eq!(child.parent_block_hash, Some(7));
    assert_eq!(child.blocks.len(), 1);
    assert_eq!(child.blocks[0].block_hash, 8);
    assert_eq!(child.blocks[0].token_ids, vec![5, 6, 7, 8]);
    assert_eq!(child.cache_salt.as_deref(), Some("tenant-w"));
    assert_eq!(normalizer.counts().window_only_stores, 2);
    assert_eq!(normalizer.counts().group_stores, 0);

    let mut direct = Normalizer::new();
    let direct_batch = batch_from(one(vec![
        window(&[7], None, &[1, 2, 3, 4]),
        groupless_cpu_placeholder.clone(),
        wide_window(&[8, 9], Some(7), json!([5, 6, 7, 8, pad, 10, 11, 12])),
    ]));
    let mut events = direct_batch.events.into_iter();
    assert!(direct.normalize(events.next().unwrap(), Some(0), 1).is_ok());
    assert_eq!(
        direct.normalize(events.next().unwrap(), Some(0), 2),
        Err(DropReason::Placeholder)
    );
    let forwarded = direct
        .normalize(events.next().unwrap(), Some(0), 3)
        .expect("direct normalize keeps provisional parent 7 after rejected placeholder");
    assert_eq!(stored(&forwarded).blocks[0].block_hash, 8);
    assert_eq!(stored(&forwarded).blocks[0].token_ids, vec![5, 6, 7, 8]);

    let (solo, solo_norm) = normalize_all(vec![
        one(vec![window(&[7], None, &[1, 2, 3, 4])]),
        one(vec![
            groupless_cpu_placeholder,
            wide_window(&[8, 9], Some(7), json!([5, 6, 7, 8, pad, 10, 11, 12])),
            with(store(&[99], None, &[]), "token_ids", json!([pad, 2, 3, 4])),
        ]),
    ]);
    assert_eq!(solo[1].events.len(), 1);
    assert_eq!(stored(&solo[1].events[0]).blocks[0].block_hash, 8);
    assert_eq!(
        stored(&solo[1].events[0]).blocks[0].token_ids,
        vec![5, 6, 7, 8]
    );
    assert_eq!(solo_norm.counts().window_only_stores, 2);
    assert_eq!(solo_norm.counts().group_stores, 0);
}

#[test]
fn groupless_main_store_permanently_establishes_main_attention() {
    let pad: u64 = 750_437_259_385_834_976;
    let groupless = |hashes: &[i64], parent: Option<i64>, tokens: Value| {
        json!({
            "type": "BlockStored",
            "block_hashes": hashes,
            "parent_block_hash": parent,
            "token_ids": tokens,
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
        })
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![groupless(&[10], None, json!([1, 2, 3, 4]))]),
        one(vec![window(&[20], None, &[5, 6, 7, 8])]),
        one(vec![groupless(
            &[11, 12],
            Some(10),
            json!([9, 10, 11, 12, pad, 14, 15, 16]),
        )]),
        one(vec![
            json!({"type": "AllBlocksCleared"}),
            window(&[21], None, &[17, 18, 19, 20]),
        ]),
    ]);
    assert_eq!(batches[1].events.len(), 1);
    assert!(
        stored(&batches[1].events[0]).blocks[0].token_ids.is_empty(),
        "window store after groupless main root must route through Lane::Group"
    );
    assert_eq!(
        batches[2].events.len(),
        1,
        "groupless wide child of live root 10 must forward its prefix"
    );
    assert_eq!(stored(&batches[2].events[0]).parent_block_hash, Some(10));
    assert_eq!(stored(&batches[2].events[0]).blocks[0].block_hash, 11);
    assert_eq!(
        stored(&batches[2].events[0]).blocks[0].token_ids,
        vec![9, 10, 11, 12]
    );
    assert!(
        stored(&batches[3].events[1]).blocks[0].token_ids.is_empty(),
        "groupless main attention must persist across AllBlocksCleared"
    );
    assert_eq!(normalizer.counts().window_only_stores, 0);
    assert_eq!(normalizer.counts().group_stores, 2);

    let (same_batch, same_norm) = normalize_all(vec![one(vec![
        window(&[20], None, &[5, 6, 7, 8]),
        groupless(&[10], None, json!([1, 2, 3, 4])),
        groupless(&[11, 12], Some(10), json!([9, 10, 11, 12, pad, 14, 15, 16])),
    ])]);
    assert_eq!(same_batch[0].events.len(), 3);
    assert!(stored(&same_batch[0].events[0]).blocks[0]
        .token_ids
        .is_empty());
    assert_eq!(stored(&same_batch[0].events[2]).blocks[0].block_hash, 11);
    assert_eq!(same_norm.counts().window_only_stores, 0);
    assert_eq!(same_norm.counts().group_stores, 1);
}

#[test]
fn wide_main_store_in_first_batch_routes_window_store_to_group_lane_in_both_orders() {
    let pad: u64 = 750_437_259_385_834_976;
    let hash_only_window = with(window(&[10], None, &[]), "block_size", json!(4));
    let wide_main = with(
        store(&[10, 11], None, &[]),
        "token_ids",
        json!([1, 2, 3, 4, pad, 6, 7, 8]),
    );

    let (win_first, win_norm) = {
        let (logs, _guard) = crate::testing::thread_logs(tracing::Level::DEBUG);
        let res = normalize_all(vec![one(vec![hash_only_window.clone(), wide_main.clone()])]);
        assert_eq!(
            logs.lines_containing("KV event prefix-truncated").len(),
            1,
            "probe must not duplicate debug drop logs"
        );
        res
    };
    assert_eq!(
        win_first[0].events.len(),
        2,
        "hash-only window store preceding a forwardable wide main store must route to Lane::Group"
    );
    assert!(stored(&win_first[0].events[0]).blocks[0]
        .token_ids
        .is_empty());
    assert_eq!(stored(&win_first[0].events[1]).blocks.len(), 1);
    assert_eq!(stored(&win_first[0].events[1]).blocks[0].block_hash, 10);
    assert_eq!(
        stored(&win_first[0].events[1]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert_eq!(win_norm.counts().group_stores, 1);
    assert_eq!(win_norm.counts().window_only_stores, 0);
    assert_eq!(win_norm.counts().dropped(DropReason::WideToken), 1);

    let (main_first, main_norm) =
        normalize_all(vec![one(vec![wide_main, hash_only_window.clone()])]);
    assert_eq!(main_first[0].events.len(), 2);
    assert_eq!(stored(&main_first[0].events[0]).blocks[0].block_hash, 10);
    assert!(stored(&main_first[0].events[1]).blocks[0]
        .token_ids
        .is_empty());
    assert_eq!(main_norm.counts().group_stores, 1);
    assert_eq!(main_norm.counts().window_only_stores, 0);
    assert_eq!(main_norm.counts().dropped(DropReason::WideToken), 1);

    let all_wide_main = with(store(&[20], None, &[]), "token_ids", json!([pad, 2, 3, 4]));
    let (dropped, drop_norm) = normalize_all(vec![
        one(vec![hash_only_window.clone(), all_wide_main]),
        one(vec![window(&[21], None, &[5, 6, 7, 8])]),
    ]);
    assert!(dropped[0].events.is_empty());
    assert_eq!(
        stored(&dropped[1].events[0]).blocks[0].token_ids,
        vec![5, 6, 7, 8]
    );
    assert_eq!(drop_norm.counts().window_only_stores, 1);
    assert_eq!(drop_norm.counts().group_stores, 0);

    let kindless_root = json!({
        "type": "BlockStored",
        "block_hashes": [30],
        "parent_block_hash": null,
        "token_ids": [1, 2, 3, 4],
        "block_size": 4,
        "lora_id": null,
        "medium": "GPU",
        "group_idx": 0,
    });
    let wide_child_of_30 = with(
        store(&[31, 32], Some(30), &[]),
        "token_ids",
        json!([5, 6, 7, 8, pad, 10, 11, 12]),
    );
    let (evicted, ev_norm) = normalize_all(vec![
        one(vec![kindless_root.clone()]),
        one(vec![
            remove(&[30]),
            window(&[40], None, &[9, 10, 11, 12]),
            wide_child_of_30.clone(),
        ]),
    ]);
    assert_eq!(evicted[1].events.len(), 2);
    assert_eq!(
        stored(&evicted[1].events[1]).blocks[0].token_ids,
        vec![9, 10, 11, 12]
    );
    assert_eq!(ev_norm.counts().window_only_stores, 1);
    assert_eq!(ev_norm.counts().group_stores, 0);

    let (chained, ch_norm) = normalize_all(vec![one(vec![
        hash_only_window,
        kindless_root,
        wide_child_of_30,
    ])]);
    assert_eq!(chained[0].events.len(), 3);
    assert!(stored(&chained[0].events[0]).blocks[0].token_ids.is_empty());
    assert_eq!(stored(&chained[0].events[2]).blocks[0].block_hash, 31);
    assert_eq!(ch_norm.counts().group_stores, 1);
    assert_eq!(ch_norm.counts().window_only_stores, 0);
}

#[test]
fn self_referencing_and_duplicate_hash_main_stores_do_not_establish_main_attention() {
    let groupless = |hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        json!({
            "type": "BlockStored",
            "block_hashes": hashes,
            "parent_block_hash": parent,
            "token_ids": tokens,
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
        })
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![
            window(&[7], None, &[1, 2, 3, 4]),
            groupless(&[90], Some(90), &[5, 6, 7, 8]),
        ]),
        one(vec![window(&[8], Some(7), &[9, 10, 11, 12])]),
    ]);
    assert_eq!(batches[0].events.len(), 1);
    assert_eq!(
        stored(&batches[0].events[0]).blocks[0].token_ids,
        vec![1, 2, 3, 4],
        "self-referencing groupless store must not flip a window-only rank to Lane::Group"
    );
    assert_eq!(
        stored(&batches[1].events[0]).blocks[0].token_ids,
        vec![9, 10, 11, 12]
    );
    assert_eq!(normalizer.counts().window_only_stores, 2);
    assert_eq!(normalizer.counts().group_stores, 0);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::SelfReferencingHashes),
        1
    );

    let (dup_batches, dup_norm) = normalize_all(vec![
        one(vec![
            window(&[7], None, &[1, 2, 3, 4]),
            groupless(&[91, 91], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ]),
        one(vec![window(&[8], Some(7), &[9, 10, 11, 12])]),
    ]);
    assert_eq!(
        stored(&dup_batches[0].events[0]).blocks[0].token_ids,
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        stored(&dup_batches[1].events[0]).blocks[0].token_ids,
        vec![9, 10, 11, 12]
    );
    assert_eq!(dup_norm.counts().window_only_stores, 2);
    assert_eq!(dup_norm.counts().group_stores, 0);
    assert_eq!(
        dup_norm.counts().dropped(DropReason::SelfReferencingHashes),
        1
    );
}

#[test]
fn same_batch_main_store_excludes_provisional_window_parents_for_kindless_continuations() {
    let pad: u64 = 750_437_259_385_834_976;
    let kindless = |group: u32, hashes: &[i64], parent: Option<i64>, tokens: Value| {
        json!({
            "type": "BlockStored",
            "block_hashes": hashes,
            "parent_block_hash": parent,
            "token_ids": tokens,
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": group,
        })
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![window(&[7], None, &[1, 2, 3, 4])]),
        one(vec![
            kindless(0, &[8, 9], Some(7), json!([5, 6, 7, 8, pad, 10, 11, 12])),
            store(&[10], None, &[13, 14, 15, 16]),
        ]),
    ]);
    assert_eq!(
        batches[1].events.len(),
        1,
        "kindless wide child of provisional window parent 7 must drop when a later main store in the batch restarts the worker: {:?}",
        batches[1].events
    );
    assert_eq!(stored(&batches[1].events[0]).blocks[0].block_hash, 10);
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 1);

    let (root_batches, _) = normalize_all(vec![
        one(vec![window(&[7], None, &[1, 2, 3, 4])]),
        one(vec![
            kindless(0, &[20], None, json!([1, 2, 3, 4])),
            store(&[10], None, &[13, 14, 15, 16]),
            with(
                store(&[21, 22], Some(20), &[]),
                "token_ids",
                json!([5, 6, 7, 8, pad, 10, 11, 12]),
            ),
        ]),
    ]);
    assert_eq!(root_batches[1].events.len(), 3);
    assert_eq!(stored(&root_batches[1].events[2]).blocks[0].block_hash, 21);

    let (no_restart, no_restart_norm) = normalize_all(vec![
        one(vec![window(&[7], None, &[1, 2, 3, 4])]),
        one(vec![
            kindless(0, &[8, 9], Some(7), json!([5, 6, 7, 8, pad, 10, 11, 12])),
            with(
                store(&[10, 11], Some(7), &[]),
                "token_ids",
                json!([9, 10, 11, 12, pad, 14, 15, 16]),
            ),
        ]),
    ]);
    assert_eq!(no_restart[1].events.len(), 1);
    assert_eq!(stored(&no_restart[1].events[0]).blocks[0].block_hash, 8);
    assert_eq!(no_restart_norm.counts().dropped(DropReason::WideToken), 2);
}

#[test]
fn window_provisional_persists_across_clear_until_forwarded_main_store() {
    let pad: u64 = 750_437_259_385_834_976;
    let kindless = |group: u32, hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        json!({
            "type": "BlockStored",
            "block_hashes": hashes,
            "parent_block_hash": parent,
            "token_ids": tokens,
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": group,
        })
    };

    let (batches, normalizer) = normalize_all(vec![
        one(vec![window(&[7], None, &[1, 2, 3, 4])]),
        one(vec![json!({"type": "AllBlocksCleared"})]),
        one(vec![kindless(2, &[30], None, &[5, 6, 7, 8])]),
        one(vec![with(
            store(&[31, 32], Some(30), &[]),
            "token_ids",
            json!([9, 10, 11, 12, pad, 14, 15, 16]),
        )]),
        one(vec![
            store(&[40], None, &[17, 18, 19, 20]),
            with(
                store(&[41, 42], Some(40), &[]),
                "token_ids",
                json!([21, 22, 23, 24, pad, 26, 27, 28]),
            ),
        ]),
    ]);
    assert_eq!(batches[2].events.len(), 1);
    assert!(
        batches[3].events.is_empty(),
        "first full_attention store after clear still restarts a window-signal worker and must not use pre-restart parent 30: {:?}",
        batches[3].events
    );
    assert_eq!(batches[4].events.len(), 2);
    assert_eq!(stored(&batches[4].events[1]).blocks[0].block_hash, 41);
    assert_eq!(normalizer.counts().dropped(DropReason::WideToken), 2);
}
