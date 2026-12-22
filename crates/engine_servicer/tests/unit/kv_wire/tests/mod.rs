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
    assert_eq!(counts.dropped, [0; 8], "{:?}", counts.dropped);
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
    assert_eq!(counts.dropped, [0; 8]);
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
    assert_eq!(counts.dropped, [0; 8], "{:?}", counts.dropped);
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
    assert_eq!(counts.dropped, [0; 8], "{:?}", counts.dropped);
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
    assert_eq!(batches[0].events.len(), 4);
    assert_eq!(
        stored(&batches[0].events[0]).blocks[0].token_ids,
        vec![1, 0, 7, 8]
    );
    assert_eq!(stored(&batches[0].events[1]).blocks[0].block_hash, 11);
    assert!(matches!(
        batches[0].events[2].data,
        Some(kv_cache_event::Data::Cleared(ref c)) if c.ownership.as_deref() == Some("engine")
    ));
    assert_eq!(removed(&batches[0].events[3]).block_hashes, vec![12]);
    let counts = normalizer.counts();
    assert_eq!(counts.dropped(DropReason::Malformed), 21);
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
                ExtraKey::Number(1),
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
        dropped: [0; 8],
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
        dropped: [0; 8],
    };
    let all = [
        DropReason::UnknownType,
        DropReason::UnsupportedOwnership,
        DropReason::NonLocalLocality,
        DropReason::UnknownMedium,
        DropReason::UnalignedBlocks,
        DropReason::SelfReferencingHashes,
        DropReason::Placeholder,
        DropReason::Malformed,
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
fn group_idx_u32_max_is_rejected_as_malformed() {
    let sliding = |hash, group| {
        with(
            with(
                store(&[hash], None, &[1, 2, 3, 4]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        )
    };
    let map_store = sliding(1, u32::MAX);
    let map_remove = with(remove(&[1]), "group_idx", json!(u32::MAX));
    let pos_store = json!([
        "BlockStored",
        [2],
        null,
        [1, 2, 3, 4],
        4,
        null,
        "GPU",
        null,
        null,
        u32::MAX,
        "sliding_window"
    ]);
    let pos_remove = json!(["BlockRemoved", [2], "GPU", u32::MAX, "LOCAL"]);

    let decoded = batch_from(one(vec![
        map_store.clone(),
        map_remove.clone(),
        pos_store.clone(),
        pos_remove.clone(),
    ]));
    assert_eq!(decoded.events, vec![WireEvent::Malformed("group_idx"); 4]);

    let max_valid = u32::MAX - 1;
    let (batches, normalizer) = normalize_all(vec![one(vec![
        map_store,
        map_remove,
        pos_store,
        pos_remove,
        sliding(3, max_valid),
        with(remove(&[3]), "group_idx", json!(max_valid)),
    ])]);
    assert_eq!(batches[0].events.len(), 2);
    assert_eq!(stored(&batches[0].events[0]).group_idx, Some(max_valid));
    assert_eq!(removed(&batches[0].events[1]).group_idx, Some(max_valid));
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 4);
    assert_eq!(
        (
            normalizer.counts().forwarded_stored,
            normalizer.counts().forwarded_removed
        ),
        (1, 1)
    );

    let mut live = crate::kv_state::LiveState::new();
    live.apply(&batches[0]);
    assert_eq!(live.blocks(), 0);

    let wire_store = |hash, group, kind| {
        WireEvent::BlockStored(WireStored {
            block_hashes: vec![BlockHash(hash)],
            parent_block_hash: None,
            token_ids: WireTokens::Ids(vec![1, 2, 3, 4]),
            block_size: 4,
            lora_id: None,
            lora_name: None,
            cache_salt: None,
            extra_keys: None,
            tail: EventTail {
                group_idx: Some(group),
                kv_cache_spec_kind: Some(Cow::Borrowed(kind)),
                ..EventTail::default()
            },
        })
    };
    let mut direct = Normalizer::new();
    let direct_batch = WireBatch {
        ts: 1_700_000_000.5,
        dp_rank: Some(0),
        events: vec![
            wire_store(10, u32::MAX, "full_attention"),
            wire_store(11, 1, "sliding_window"),
        ],
    };
    let mut event_id = 0;
    let out = direct.normalize_batch(direct_batch, 1, &mut event_id);
    assert_eq!(out.events.len(), 1);
    assert_eq!(
        (
            direct.counts().dropped(DropReason::Malformed),
            direct.counts().window_only_stores,
            direct.counts().group_stores,
        ),
        (1, 1, 0)
    );
    let err = direct
        .normalize(
            WireEvent::BlockRemoved(WireRemoved {
                block_hashes: vec![BlockHash(11)],
                tail: EventTail {
                    group_idx: Some(u32::MAX),
                    ..EventTail::default()
                },
            }),
            Some(0),
            99,
        )
        .unwrap_err();
    assert_eq!(err, DropReason::Malformed);
    assert_eq!(direct.counts().dropped(DropReason::Malformed), 2);
}

#[test]
fn out_of_range_multimodal_offsets_stay_opaque_and_unverifiable() {
    use rmpv::Value as V;

    use crate::engine_hash::{vllm_block, vllm_event_int};

    let (max_signed, over_one, over_max) = (i64::MAX as u64, i64::MAX as u64 + 1, u64::MAX);
    let tokens = || V::Array(vec![V::from(1), V::from(2), V::from(3), V::from(4)]);
    let map_store = |hash: i64, keys: V| {
        V::Map(vec![
            (V::from("type"), V::from("BlockStored")),
            (V::from("block_hashes"), V::Array(vec![V::from(hash)])),
            (V::from("token_ids"), tokens()),
            (V::from("block_size"), V::from(4)),
            (V::from("extra_keys"), keys),
        ])
    };
    let keys = V::Array(vec![V::Array(vec![
        V::Array(vec![V::from("mm-max"), V::from(max_signed)]),
        V::Array(vec![V::from("mm-over-1"), V::from(over_one)]),
        V::Array(vec![V::from("mm-over-2"), V::from(over_max)]),
    ])]);
    let pos_event = V::Array(vec![
        V::from("BlockStored"),
        V::Array(vec![V::from(1)]),
        V::Nil,
        tokens(),
        V::from(4),
        V::Nil,
        V::Nil,
        V::Nil,
        keys.clone(),
    ]);
    let decoded = mp_batch(vec![map_store(1, keys), pos_event]);
    assert_eq!(decoded.events[0], decoded.events[1]);
    let WireEvent::BlockStored(ref s) = decoded.events[0] else {
        panic!("expected BlockStored");
    };
    assert_eq!(
        s.extra_keys,
        Some(vec![Some(vec![
            ExtraKey::Multimodal {
                identifier: "mm-max".into(),
                offset: i64::MAX,
            },
            ExtraKey::Opaque,
            ExtraKey::Opaque,
        ])])
    );

    let max_digest = vllm_block(
        None,
        &[1, 2, 3, 4],
        Some(&[VllmExtraKey::Mm {
            identifier: "mm-max".into(),
            offset: i64::MAX,
        }]),
    );
    let max_hash = vllm_event_int(&max_digest);
    let mm_key = |offset: u64| {
        V::Array(vec![V::Array(vec![V::Array(vec![
            V::from("mm-max"),
            V::from(offset),
        ])])])
    };
    let wire = mp_batch(vec![
        map_store(max_hash, mm_key(max_signed)),
        map_store(max_hash + 1, mm_key(over_one)),
        map_store(max_hash + 2, mm_key(over_max)),
    ]);
    let mut normalizer = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let out = normalizer.normalize_batch(wire, 1, &mut 0);
    assert_eq!(out.events.len(), 3);
    assert_eq!(
        stored(&out.events[0]).blocks[0].extra_keys,
        vec![common::KvBlockExtraKey {
            key: Some(kv_block_extra_key::Key::Multimodal(
                common::KvMultimodalKey {
                    identifier: "mm-max".into(),
                    offset: i64::MAX,
                }
            )),
        }]
    );
    assert!(stored(&out.events[1]).blocks[0].extra_keys.is_empty());
    assert!(stored(&out.events[2]).blocks[0].extra_keys.is_empty());
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (1, 0, 2)
    );
}

#[test]
fn counts_debug_formats_nonzero_drop_reasons_by_name() {
    let reasons = [
        DropReason::UnknownType,
        DropReason::UnsupportedOwnership,
        DropReason::NonLocalLocality,
        DropReason::UnknownMedium,
        DropReason::UnalignedBlocks,
        DropReason::SelfReferencingHashes,
        DropReason::Placeholder,
        DropReason::Malformed,
    ];
    let empty = format!("{:?}", Counts::default());
    assert!(
        empty.starts_with("Counts { forwarded_stored: 0,"),
        "{empty}"
    );
    assert!(empty.ends_with(", dropped: {} }"), "{empty}");
    for reason in reasons {
        assert!(!empty.contains(reason.as_str()), "{empty}");
    }

    let mut counts = Counts {
        forwarded_stored: 1,
        forwarded_removed: 2,
        forwarded_cleared: 3,
        duplicate_stores: 4,
        bigram_stores: 5,
        hash_checked: 6,
        hash_mismatch: 7,
        hash_unverifiable: 8,
        window_only_stores: 9,
        tail_aligned_stores: 10,
        group_stores: 11,
        group_removals: 12,
        dropped: [0; 8],
    };
    counts.dropped[DropReason::UnknownMedium as usize] = 3;
    counts.dropped[DropReason::Malformed as usize] = 7;

    let rendered = format!("{counts:?}");
    assert_eq!(
        rendered,
        "Counts { forwarded_stored: 1, forwarded_removed: 2, forwarded_cleared: 3, \
         duplicate_stores: 4, bigram_stores: 5, hash_checked: 6, hash_mismatch: 7, \
         hash_unverifiable: 8, window_only_stores: 9, tail_aligned_stores: 10, \
         group_stores: 11, group_removals: 12, \
         dropped: {\"unknown_medium\": 3, \"malformed\": 7} }"
    );
    for reason in reasons
        .into_iter()
        .filter(|r| !matches!(r, DropReason::UnknownMedium | DropReason::Malformed))
    {
        assert!(!rendered.contains(reason.as_str()), "{rendered}");
    }

    let mut all = Counts::default();
    for (idx, reason) in reasons.into_iter().enumerate() {
        all.dropped[reason as usize] = idx as u64 + 1;
    }
    let rendered_all = format!("{all:?}");
    assert!(
        rendered_all.ends_with(
            "dropped: {\"unknown_type\": 1, \"unsupported_ownership\": 2, \
             \"non_local_locality\": 3, \"unknown_medium\": 4, \"unaligned_blocks\": 5, \
             \"self_referencing_hashes\": 6, \"placeholder\": 7, \"malformed\": 8} }"
        ),
        "{rendered_all}"
    );
}
