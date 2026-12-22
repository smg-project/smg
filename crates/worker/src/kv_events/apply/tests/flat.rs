use prost::Message;

use super::*;

struct WorkerHarness {
    index: KvIndex,
    worker: u32,
    state: WorkerIndexState<ChainBlockMap>,
}

impl WorkerHarness {
    fn new() -> Self {
        let index = KvIndex::chain();
        let worker = index.intern_worker("http://w1:8000").unwrap();
        Self {
            index,
            worker,
            state: WorkerIndexState::default(),
        }
    }

    fn apply_event(&mut self, event: &KvCacheEvent) {
        apply_event(event, self.worker, &self.index, &mut self.state);
    }

    fn apply_events(&mut self, events: &[KvCacheEvent]) {
        apply_events(events, self.worker, &self.index, &mut self.state);
    }

    fn apply_one_or_batch(&mut self, single_event: bool, event: &KvCacheEvent) {
        if single_event {
            self.apply_event(event);
        } else {
            self.apply_events(std::slice::from_ref(event));
        }
    }

    fn apply_stored(&mut self, stored: &KvBlocksStored) {
        apply_stored(stored, self.worker, &self.index, &mut self.state);
    }

    fn apply_batch(&mut self, seq: u64, stores: Vec<KvBlocksStored>) -> AppliedBatchStats {
        let batch = KvEventBatch {
            sequence_number: seq,
            events: stores.into_iter().map(store_event).collect(),
            ..Default::default()
        };
        apply_batch_measured(
            &batch,
            "http://w1:8000",
            self.worker,
            &self.index,
            &mut self.state,
        )
    }

    fn routable(&self, hashes: &[ContentHash]) -> bool {
        routable(&self.index, self.worker, hashes)
    }

    fn retained_blocks(&self) -> usize {
        self.index
            .groups()
            .get(self.worker)
            .expect("group view")
            .retained_blocks()
    }
}

fn flat_store(block_hashes: &[i64], content_hashes: &[u64], block_size: u32) -> KvBlocksStored {
    KvBlocksStored {
        block_hashes: block_hashes.to_vec(),
        content_hashes: content_hashes.to_vec(),
        block_size,
        ..Default::default()
    }
}

fn flat_group_store(
    block_hashes: &[i64],
    content_hashes: &[u64],
    block_size: u32,
    group_idx: u32,
    kind: Option<&str>,
) -> KvBlocksStored {
    KvBlocksStored {
        block_hashes: block_hashes.to_vec(),
        content_hashes: content_hashes.to_vec(),
        block_size,
        tier: Some(KvCacheTier::Device as i32),
        group_idx: Some(group_idx),
        kv_cache_spec_kind: kind.map(str::to_string),
        ..Default::default()
    }
}

fn flat_group_event(
    block_hashes: &[i64],
    content_hashes: &[u64],
    block_size: u32,
    group_idx: u32,
    kind: Option<&str>,
) -> KvCacheEvent {
    store_event(flat_group_store(
        block_hashes,
        content_hashes,
        block_size,
        group_idx,
        kind,
    ))
}

fn content_hash(tokens: &[u32]) -> u64 {
    content_hash_with_seed(tokens, XXH3_SEED).0
}

fn legacy_block(block_hash: i64, tokens: &[u32], block_size: i32) -> KvBlock {
    KvBlock {
        block_hash,
        token_ids: tokens.to_vec(),
        block_size,
        ..Default::default()
    }
}

fn with_legacy_block(
    mut stored: KvBlocksStored,
    block_hash: i64,
    tokens: &[u32],
    block_size: i32,
) -> KvBlocksStored {
    stored
        .blocks
        .push(legacy_block(block_hash, tokens, block_size));
    stored
}

fn clear_event(owner: Option<&str>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: owner.map(str::to_string),
        })),
    }
}

#[test]
fn flat_prehashed_stores_match_legacy_content_hashes_and_chain_scores() {
    let mut legacy = WorkerHarness::new();
    let mut flat = WorkerHarness::new();

    for (lora, salt, base) in [
        (None, None, 100),
        (Some("lora-a"), None, 200),
        (None, Some("salt-b"), 300),
        (Some("lora-a"), Some("salt-b"), 400),
    ] {
        let block0: Vec<u32> = (0..16).map(|i| base as u32 * 10 + i).collect();
        let block1: Vec<u32> = (16..32).map(|i| base as u32 * 10 + i).collect();
        let seed = namespace_seed(lora, salt);
        let hash0 = content_hash_with_seed(&block0, seed).0;
        let hash1 = content_hash_with_seed(&block1, seed).0;

        let mut legacy_store = flat_group_store(&[], &[], 0, 0, Some("full_attention"));
        legacy_store.blocks = vec![
            legacy_block(base, &block0, 16),
            legacy_block(base + 1, &block1, 16),
        ];
        let mut flat_s = flat_group_store(
            &[base, base + 1],
            &[hash0, hash1],
            16,
            0,
            Some("full_attention"),
        );
        for store in [&mut legacy_store, &mut flat_s] {
            store.lora_name = lora.map(str::to_string);
            store.cache_salt = salt.map(str::to_string);
        }

        assert!(tokenful(&legacy_store));
        assert!(tokenful(&flat_s));
        assert_eq!(store_width(&flat_s), Some(16));

        let encoded = KvEventBatch {
            sequence_number: base as u64,
            events: vec![store_event(flat_s)],
            ..Default::default()
        }
        .encode_to_vec();
        let decoded = KvEventBatch::decode(encoded.as_slice()).unwrap();

        let legacy_stats = legacy.apply_batch(base as u64, vec![legacy_store]);
        let flat_stats = apply_batch_measured(
            &decoded,
            "http://w1:8000",
            flat.worker,
            &flat.index,
            &mut flat.state,
        );
        assert_eq!(legacy_stats.stored_blocks, 2);
        assert_eq!(flat_stats.stored_blocks, 2);

        let prompt: Vec<u32> = block0.into_iter().chain(block1).collect();
        let query = namespaced_request_content_hashes(&prompt, 16, lora, salt);
        assert_eq!(
            legacy
                .index
                .find_matches(&query, false)
                .scores
                .get(&legacy.worker),
            Some(&2)
        );
        assert_eq!(
            flat.index
                .find_matches(&query, false)
                .scores
                .get(&flat.worker),
            Some(&2)
        );
    }

    let device = Some(KvCacheTier::Device as i32);
    let mut sub_legacy = with_legacy_block(flat_store(&[], &[], 0), 999, &[1; 8], 8);
    let mut sub_flat = flat_store(&[999], &[content_hash(&[1; 8])], 8);
    sub_legacy.tier = device;
    sub_flat.tier = device;
    legacy.apply_event(&store_event(sub_legacy));
    flat.apply_event(&store_event(sub_flat));

    let mut group_legacy = with_legacy_block(
        flat_group_store(&[], &[], 0, 1, Some("sliding_window")),
        100,
        &[],
        16,
    );
    let mut group_flat = flat_group_store(&[100], &[], 16, 1, Some("sliding_window"));
    group_legacy.kv_cache_spec_sliding_window = Some(64);
    group_flat.kv_cache_spec_sliding_window = Some(64);
    assert!(!tokenful(&group_flat));
    assert_eq!(store_width(&group_flat), Some(16));
    legacy.apply_event(&store_event(group_legacy));
    flat.apply_event(&store_event(group_flat));

    assert_eq!(legacy.index.current_size(), flat.index.current_size());
    assert_eq!(legacy.state.counters, flat.state.counters);
    assert_eq!(legacy.state.block_of_record(), Some(16));
    assert_eq!(flat.state.block_of_record(), Some(16));
}

#[test]
fn flat_prehashed_malformed_and_empty_stores_are_rejected_safely() {
    let mut harness = WorkerHarness::new();
    let malformed = [
        flat_store(&[1, 2], &[11], 32),
        flat_store(&[1], &[11, 22], 32),
        flat_store(&[], &[11], 32),
    ];
    for store in malformed {
        assert!(!tokenful(&store));
        assert_eq!(store_width(&store), None);
        assert_eq!(stored_tier(&store), None);
        assert_eq!(stored_len(&store), 0);
        harness.apply_stored(&store);
    }

    let tokenless = flat_store(&[1, 2], &[], 32);
    assert!(!tokenful(&tokenless));
    assert_eq!(store_width(&tokenless), Some(32));
    harness.apply_stored(&tokenless);
    assert_eq!(harness.index.current_size(), 0);
    assert_eq!(harness.state.block_of_record(), None);
    assert_eq!(harness.state.counters.mismatched_hash_stores, 3);
    assert_eq!(harness.state.counters.tokenless_stores, 1);

    for empty in [KvBlocksStored::default(), flat_store(&[], &[], 32)] {
        assert!(!tokenful(&empty));
        assert_eq!(store_width(&empty), None);
        harness.apply_stored(&empty);
    }
    assert_eq!(harness.index.current_size(), 0);
    assert_eq!(harness.state.counters.sub_block_stores, 0);
    assert_eq!(harness.state.block_of_record(), None);

    let zero_width = flat_store(&[50], &[content_hash(&[1, 2, 3, 4])], 0);
    assert!(tokenful(&zero_width));
    assert_eq!(store_width(&zero_width), None);
    harness.apply_stored(&zero_width);
    assert_eq!(harness.index.current_size(), 1);
    assert_eq!(harness.state.block_of_record(), None);

    for overflow_width in [i32::MAX as u32 + 1, u32::MAX] {
        let store = flat_store(&[51], &[content_hash(&[5, 6, 7, 8])], overflow_width);
        assert_eq!(store_width(&store), None);
        harness.apply_stored(&store);
        assert_eq!(harness.state.block_of_record(), None);
    }

    let record = flat_store(&[52], &[content_hash(&[9, 10, 11, 12])], 64);
    assert_eq!(harness.index.current_size(), 2);
    assert_eq!(store_width(&record), Some(64));
    harness.apply_stored(&record);

    let empty_narrow = flat_store(&[], &[], 8);
    assert_eq!(store_width(&empty_narrow), None);
    harness.apply_stored(&empty_narrow);
    assert_eq!(harness.state.counters.sub_block_stores, 0);
    assert_eq!(harness.state.block_of_record(), Some(64));

    let legacy_tokenless = with_legacy_block(flat_store(&[], &[], 0), 53, &[], 8);
    let before = harness.state.counters.tokenless_stores;
    harness.apply_stored(&legacy_tokenless);
    assert_eq!(harness.state.counters.tokenless_stores, before + 1);
    assert_eq!(harness.state.counters.sub_block_stores, 0);
}

#[test]
fn mixed_blocks_and_flat_fields_are_rejected_uniformly() {
    let mut harness = WorkerHarness::new();
    let mixed_hashes = with_legacy_block(flat_store(&[2], &[], 0), 1, &[1, 2, 3, 4], 16);
    let mixed_content = with_legacy_block(flat_store(&[], &[99], 0), 3, &[5, 6, 7, 8], 16);
    let tokens3 = [9, 10, 11, 12];
    let group3 = flat_group_store(
        &[4],
        &[content_hash(&tokens3)],
        0,
        1,
        Some("sliding_window"),
    );
    let mut mixed_group = with_legacy_block(group3, 4, &tokens3, 16);
    mixed_group.kv_cache_spec_sliding_window = Some(64);
    let mixed_size = with_legacy_block(flat_store(&[], &[], 16), 5, &[13, 14, 15, 16], 64);

    for mut mixed in [mixed_hashes, mixed_content, mixed_group, mixed_size] {
        mixed.tier = Some(KvCacheTier::Device as i32);
        assert!(!tokenful(&mixed));
        assert_eq!(stored_tier(&mixed), None);
        assert_eq!(store_width(&mixed), None);
        assert_eq!(stored_len(&mixed), 0);
        assert_eq!(harness.apply_batch(1, vec![mixed.clone()]).stored_blocks, 0);
        harness.apply_stored(&mixed);
        apply_group_stored(
            &mixed,
            1 << 1,
            harness.worker,
            &harness.index,
            &mut harness.state,
        );
    }

    let expected_counters = WorkerIndexCounters {
        mixed_encoding_stores: 12,
        ..Default::default()
    };
    assert_eq!(harness.index.current_size(), 0);
    assert_eq!(harness.state.block_of_record(), None);
    assert_eq!(harness.state.counters, expected_counters);
    assert!(harness.state.groups.is_none());
    assert!(!harness.state.shown.main_shown);
    assert!(harness.state.shown.non_main_groups.is_empty());
    assert!(harness.state.shown.main_signal_groups.is_empty());
    assert_eq!(harness.state.shown.rejected.get(&1), Some(&true));

    harness.apply_batch(2, vec![flat_store(&[6], &[content_hash(&[1; 16])], 16)]);
    assert_eq!(harness.index.current_size(), 1);
    assert_eq!(harness.state.block_of_record(), Some(16));
    assert_eq!(harness.state.counters.sub_block_stores, 0);
}

#[test]
fn malformed_or_tokenless_flat_store_does_not_clear_window_only_prefix_index() {
    let mut harness = WorkerHarness::new();
    let window_store = |id, parent, tokens: &[u32]| {
        let mut store =
            flat_group_store(&[id], &[content_hash(tokens)], 4, 0, Some("sliding_window"));
        store.kv_cache_spec_sliding_window = Some(64);
        store.parent_block_hash = parent;
        store
    };

    assert_eq!(
        harness
            .apply_batch(1, vec![window_store(1, None, &TOKENS)])
            .stored_blocks,
        1
    );

    let mut bad_group = flat_group_store(&[20, 21], &[88], 4, 1, Some("sliding_window"));
    bad_group.kv_cache_spec_sliding_window = Some(64);
    let stats = harness.apply_batch(2, vec![flat_store(&[10, 11], &[99], 4), bad_group.clone()]);
    assert_eq!(stats.stored_blocks, 0);
    assert_eq!(harness.index.current_size(), 1);
    apply_group_stored(
        &bad_group,
        1 << 1,
        harness.worker,
        &harness.index,
        &mut harness.state,
    );

    let main_tokenless = flat_group_store(&[11], &[], 4, 1, Some("full_attention"));
    let mut legacy_tokenless = flat_store(&[], &[], 0);
    legacy_tokenless.blocks = vec![legacy_block(12, &[], 4)];
    harness.apply_batch(
        3,
        vec![
            flat_store(&[10], &[], 4),
            main_tokenless.clone(),
            legacy_tokenless,
            KvBlocksStored::default(),
        ],
    );
    harness.apply_event(&store_event(main_tokenless));

    assert_eq!(harness.index.current_size(), 1);
    assert_eq!(harness.state.counters.main_signal_dropped, 0);
    assert_eq!(harness.state.counters.mismatched_hash_stores, 3);
    assert_eq!(harness.state.counters.tokenless_stores, 4);
    assert!(!harness.state.shown.main_shown);
    assert!(harness.state.shown.non_main_groups.is_empty());
    assert_eq!(harness.state.shown.rejected.get(&1), Some(&true));
    assert!(harness.state.groups.is_none());

    harness.apply_events(&[removal_in(1, 1)]);
    assert_eq!(harness.index.current_size(), 1);
    assert_eq!(harness.state.counters.group_removals, 1);
    assert!(harness.state.groups.is_none());

    harness.apply_batch(4, vec![window_store(2, Some(1), &SECOND)]);
    assert_eq!(harness.index.current_size(), 2);
    assert_eq!(harness.state.counters.window_only_stores, 2);
    assert_eq!(harness.state.counters.group_stores, 0);

    let query = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert_eq!(
        harness
            .index
            .find_matches(&query, false)
            .scores
            .get(&harness.worker),
        Some(&2)
    );

    harness.apply_batch(5, vec![flat_group_store(&[1, 2], &[], 8, 1, Some("mamba"))]);
    assert!(!harness.state.shown.main_shown);
    assert_eq!(harness.state.shown.non_main_groups, vec![1]);
    assert!(harness.state.shown.rejected.is_empty());
    assert!(harness.state.groups.is_some());
    assert_eq!(harness.index.current_size(), 2);
    assert_eq!(harness.state.counters.group_stores, 1);
}

#[test]
fn malformed_non_main_store_guards_subsequent_removal_from_evicting_main() {
    let mut harness = WorkerHarness::new();
    let query = compute_request_content_hashes(&TOKENS, 4);
    let main0 = flat_group_store(&[1], &[content_hash(&TOKENS)], 4, 0, Some("full_attention"));
    harness.apply_batch(1, vec![main0.clone()]);
    assert!(harness.routable(&query));

    let bad_mamba = flat_group_store(&[1, 2], &[99], 64, 1, Some("mamba"));
    harness.apply_batch(2, vec![bad_mamba.clone()]);
    harness.apply_events(&[removal_in(1, 1)]);
    assert!(harness.routable(&query));
    assert!(harness.state.groups.is_none());
    assert_eq!(harness.index.current_size(), 1);
    assert_eq!(harness.state.counters.mismatched_hash_stores, 1);
    assert_eq!(harness.state.counters.group_stores, 0);
    assert_eq!(harness.state.counters.group_removals, 1);

    let mut mixed_mamba = flat_group_store(&[], &[], 16, 2, Some("mamba"));
    mixed_mamba.blocks = vec![legacy_block(1, &TOKENS, 64)];
    harness.apply_event(&store_event(mixed_mamba));
    harness.apply_event(&removal_in(2, 1));
    assert!(harness.routable(&query));
    assert!(harness.state.groups.is_none());
    assert_eq!(harness.index.current_size(), 1);
    assert_eq!(harness.state.counters.mixed_encoding_stores, 1);
    assert_eq!(harness.state.counters.group_removals, 2);

    let group1_hash_only = flat_group_store(&[1], &[], 64, 1, None);
    harness.apply_batch(3, vec![group1_hash_only.clone()]);
    assert!(!harness.state.groups.as_ref().expect("late").is_complete());
    assert_eq!(harness.state.block_of_record(), Some(4));
    assert_eq!(harness.state.counters.group_stores, 1);

    harness.apply_events(&[removal_in(0, 1)]);
    assert_eq!(harness.index.current_size(), 0);
    assert!(!harness.routable(&query));

    let mut window_harness = WorkerHarness::new();
    let bad_window = flat_group_event(&[1, 2], &[99], 4, 0, Some("sliding_window"));
    let window_store = window_only_store(0, 1, None, &TOKENS);
    window_harness.apply_events(&[bad_window]);
    window_harness.apply_events(&[window_store, removal_in(0, 1)]);
    assert_eq!(window_harness.index.current_size(), 0);
    assert_eq!(window_harness.state.counters.window_only_removals, 1);
    assert_eq!(window_harness.state.counters.group_removals, 0);

    for kindless in [
        group1_hash_only,
        flat_group_store(&[2], &[content_hash(&SECOND)], 64, 1, None),
    ] {
        let mut combined = WorkerHarness::new();
        combined.apply_batch(1, vec![main0.clone()]);
        combined.apply_batch(2, vec![kindless, bad_mamba.clone()]);
        assert!(!combined.state.groups.as_ref().expect("view").is_complete());
        assert_eq!(combined.index.current_size(), 1);
        assert_eq!(combined.state.counters.group_view_late, 1);
        assert_eq!(combined.state.counters.group_stores, 1);
    }
}

#[test]
fn flat_hybrid_group_placement_and_parent_chaining_work() {
    let mut harness = WorkerHarness::new();
    let mut group_store = flat_group_store(&[1, 2], &[], 8, 1, Some("sliding_window"));
    group_store.kv_cache_spec_sliding_window = Some(5);
    let main1 = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, Some("full_attention"));
    let mut main2 = flat_store(&[2], &[content_hash(&SECOND)], 4);
    main2.parent_block_hash = Some(1);

    harness.apply_events(&[store_event(group_store), main1, store_event(main2)]);
    let view = harness.index.groups().get(harness.worker).expect("view");
    assert_eq!(harness.index.current_size(), 2);
    assert_eq!(harness.state.block_of_record(), Some(4));
    assert_eq!(view.retained_blocks(), 2);
    assert_eq!(view.groups()[0].width, 8);
    assert_eq!(harness.state.counters.group_stores, 1);
    assert_eq!(harness.state.counters.group_blocks, 2);
    assert_eq!(harness.state.counters.group_unplaced, 0);
    assert_eq!(harness.state.counters.parentless_stores, 0);

    let query = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert_eq!(
        harness
            .index
            .find_matches(&query, false)
            .scores
            .get(&harness.worker),
        Some(&2)
    );
}

#[test]
fn cold_start_kindless_hash_only_group_store_protects_main_blocks() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let mut batched = WorkerHarness::new();
    batched.apply_batch(
        1,
        vec![flat_group_store(&[1], &[content_hash(&TOKENS)], 4, 0, None)],
    );
    assert!(batched.routable(&query));
    assert!(batched.state.groups.is_none());

    let group1_hash_only = flat_group_store(&[1], &[], 64, 1, None);
    batched.apply_batch(2, vec![group1_hash_only.clone()]);
    assert!(!batched.state.groups.as_ref().expect("view").is_complete());
    assert_eq!(batched.state.counters.tokenless_stores, 0);
    assert_eq!(batched.state.counters.group_view_late, 1);
    assert_eq!(batched.state.counters.group_stores, 1);

    batched.apply_events(&[removal_in(1, 1)]);
    assert!(batched.routable(&query));
    assert_eq!(batched.state.counters.group_removals, 1);

    batched.apply_events(&[removal_in(0, 1)]);
    assert!(!batched.routable(&query));
    assert_eq!(batched.index.current_size(), 0);

    let mut single = WorkerHarness::new();
    let seq = [
        flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, Some("full_attention")),
        store_event(group1_hash_only),
        removal_in(1, 1),
        group_store(2, None, None, &[1]),
        removal_in(2, 1),
        flat_group_event(&[9], &[], 64, 0, None),
    ];
    for event in &seq {
        single.apply_event(event);
    }
    assert!(single.routable(&query));
    assert_eq!(single.state.counters.tokenless_stores, 1);
    assert_eq!(single.state.counters.group_stores, 2);
    assert_eq!(single.state.counters.group_removals, 2);

    single.apply_event(&removal_in(0, 1));
    assert!(!single.routable(&query));
    assert_eq!(single.index.current_size(), 0);
}

#[test]
fn malformed_store_cannot_redirect_removals_of_live_main_group() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let main_kindless = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, None);
    let bad_window = flat_group_event(&[1, 2], &[99], 4, 0, Some("sliding_window"));

    for single_event in [false, true] {
        let mut harness = WorkerHarness::new();
        harness.apply_one_or_batch(single_event, &main_kindless);
        harness.apply_one_or_batch(single_event, &bad_window);
        assert!(harness.routable(&query));
        assert_eq!(harness.state.shown.main_groups.get(&0), Some(&false));
        assert!(harness.state.shown.rejected.is_empty());
        assert_eq!(harness.state.counters.mismatched_hash_stores, 1);

        harness.apply_one_or_batch(single_event, &removal_in(0, 1));
        assert!(!harness.routable(&query));
        assert_eq!(harness.index.current_size(), 0);
        assert_eq!(harness.state.counters.group_removals, 0);
    }
}

#[test]
fn rejected_window_store_recovers_on_valid_kindless_tokenful_store() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let bad_window = flat_group_event(&[1, 2], &[99], 4, 0, Some("sliding_window"));
    let recovered = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, None);

    for single_event in [false, true] {
        let mut harness = WorkerHarness::new();
        harness.apply_one_or_batch(single_event, &bad_window);
        harness.apply_one_or_batch(single_event, &recovered);
        assert!(harness.routable(&query));
        assert!(harness.state.groups.is_none());
        assert!(harness.state.shown.is_main_signal(0));
        assert!(harness.state.shown.rejected.is_empty());
        assert_eq!(harness.state.counters.window_only_stores, 1);
        assert_eq!(harness.state.counters.group_stores, 0);

        harness.apply_one_or_batch(single_event, &removal_in(0, 1));
        assert!(!harness.routable(&query));
        assert_eq!(harness.index.current_size(), 0);
        assert_eq!(harness.state.counters.window_only_removals, 1);
        assert_eq!(harness.state.counters.group_removals, 0);
    }
}

#[test]
fn inferred_main_group_expires_on_clear_while_confirmed_main_stays() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let g1_tokenful = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 1, None);
    let g0_main = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, Some("full_attention"));
    let g1_hash_only = flat_group_event(&[1], &[], 64, 1, None);

    for single_event in [false, true] {
        let mut harness = WorkerHarness::new();
        harness.apply_one_or_batch(single_event, &g1_tokenful);
        assert_eq!(harness.state.shown.main_groups.get(&1), Some(&false));
        harness.apply_one_or_batch(single_event, &clear_event(None));
        assert!(harness.state.shown.main_groups.is_empty());

        for event in [&g0_main, &g1_hash_only, &removal_in(1, 1)] {
            harness.apply_one_or_batch(single_event, event);
        }
        assert!(harness.routable(&query));
        assert_eq!(harness.index.current_size(), 1);
        assert_eq!(harness.state.counters.group_stores, 1);
        assert_eq!(harness.state.counters.group_removals, 1);

        harness.apply_one_or_batch(single_event, &removal_in(0, 1));
        assert!(!harness.routable(&query));
        assert_eq!(harness.index.current_size(), 0);
    }

    let mut same_batch = WorkerHarness::new();
    same_batch.apply_events(&[
        g1_tokenful,
        clear_event(None),
        g0_main.clone(),
        g1_hash_only,
        removal_in(1, 1),
    ]);
    assert!(same_batch.routable(&query));
    assert_eq!(same_batch.index.current_size(), 1);
    assert!(same_batch
        .state
        .groups
        .as_ref()
        .expect("view")
        .is_complete());
    assert_eq!(same_batch.retained_blocks(), 0);

    let mut confirmed = WorkerHarness::new();
    let kindless_g0 = flat_group_event(&[2], &[content_hash(&SECOND)], 4, 0, None);
    let tokenless_g0 = flat_group_event(&[9], &[], 64, 0, None);
    confirmed.apply_events(&[
        g0_main.clone(),
        kindless_g0,
        clear_event(None),
        g0_main,
        tokenless_g0,
    ]);
    assert_eq!(confirmed.state.shown.main_groups.get(&0), Some(&true));
    assert_eq!(confirmed.state.counters.tokenless_stores, 1);
    confirmed.apply_events(&[removal_in(0, 1)]);
    assert!(!confirmed.routable(&query));
    assert_eq!(confirmed.state.counters.group_removals, 0);
}

#[test]
fn deferred_group_stores_preserve_removal_order_and_replay_before_clear() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let main0 = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, Some("full_attention"));
    let group1 = flat_group_event(&[1], &[], 64, 1, None);
    let remove1 = removal_in(1, 1);

    let mut store_then_remove = WorkerHarness::new();
    store_then_remove.apply_events(&[group1.clone(), remove1.clone(), main0.clone()]);
    assert!(store_then_remove.routable(&query));
    assert_eq!(store_then_remove.index.current_size(), 1);
    assert_eq!(store_then_remove.retained_blocks(), 0);
    assert_eq!(store_then_remove.state.counters.group_stores, 1);
    assert_eq!(store_then_remove.state.counters.group_removals, 1);

    let mut duplicate_same_batch = WorkerHarness::new();
    duplicate_same_batch.apply_events(&[
        group1.clone(),
        group1.clone(),
        remove1.clone(),
        main0.clone(),
    ]);
    assert_eq!(duplicate_same_batch.retained_blocks(), 1);
    duplicate_same_batch.apply_events(std::slice::from_ref(&remove1));
    assert_eq!(duplicate_same_batch.retained_blocks(), 0);

    let mut cleared = WorkerHarness::new();
    let mut sliding = flat_group_store(&[1], &[], 8, 1, Some("sliding_window"));
    sliding.kv_cache_spec_sliding_window = Some(9);
    cleared.apply_events(&[store_event(sliding), clear_event(None), main0.clone()]);
    let view = cleared.index.groups().get(cleared.worker).expect("view");
    assert!(cleared.routable(&query));
    assert_eq!(cleared.retained_blocks(), 0);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(cleared.state.counters.group_stores, 1);
    assert_eq!(view.groups()[0].width, 8);
    assert_eq!(
        view.groups()[0].kind,
        GroupKind::SlidingWindow { window: 9 }
    );

    let hashes = [
        content_hash(&TOKENS),
        content_hash(&SECOND),
        content_hash(&[9; 4]),
        content_hash(&[13; 4]),
    ];
    let mut rest = flat_group_store(&[2, 3, 4], &hashes[1..], 4, 0, Some("full_attention"));
    rest.parent_block_hash = Some(1);
    cleared.apply_events(&[flat_group_event(&[2], &[], 0, 1, None), store_event(rest)]);
    let prefixes = kv_index::request_prefix_hashes(&hashes.map(ContentHash));
    let cap = view.cap(&prefixes, 4, 4);
    assert_eq!(cap.depth, 2);
    assert_eq!(cap.by, Some(1));

    let mut foreign_clear = WorkerHarness::new();
    foreign_clear.apply_events(&[group1, clear_event(Some("kvcr")), main0]);
    assert!(foreign_clear.routable(&query));
    assert_eq!(foreign_clear.retained_blocks(), 1);
    assert_eq!(foreign_clear.state.counters.foreign_owner, 1);

    let mut main_and_group = WorkerHarness::new();
    main_and_group.apply_events(&[window_only_store(0, 1, None, &TOKENS)]);
    let g0_hash_only = flat_group_event(&[2], &[], 4, 0, Some("sliding_window"));
    let window2 = window_only_store(0, 2, Some(1), &SECOND);
    main_and_group.apply_events(&[g0_hash_only, removal_in(0, 2), window2]);
    assert_eq!(main_and_group.retained_blocks(), 0);
    assert_eq!(main_and_group.state.counters.group_removals, 1);
    assert_eq!(main_and_group.state.counters.window_only_removals, 1);
}

#[test]
fn rejected_sub_block_or_untracked_kindless_store_does_not_infer_main_group() {
    let query = compute_request_content_hashes(&[1; 16], 16);
    let main0 = flat_group_event(
        &[1],
        &[content_hash(&[1; 16])],
        16,
        0,
        Some("full_attention"),
    );
    let sub_block_g1 = flat_group_event(&[2], &[content_hash(&[2; 8])], 8, 1, None);
    let hash_only_g1 = flat_group_event(&[1], &[], 16, 1, None);

    let mut disk_g2_store = flat_group_store(&[3], &[content_hash(&[3; 16])], 16, 2, None);
    disk_g2_store.tier = Some(KvCacheTier::Disk as i32);
    let disk_g2 = store_event(disk_g2_store);
    let hash_only_g2 = flat_group_event(&[1], &[], 16, 2, None);

    let mut split = WorkerHarness::new();
    split.apply_events(std::slice::from_ref(&main0));
    split.apply_events(&[sub_block_g1.clone(), disk_g2.clone()]);
    assert_eq!(split.state.shown.main_groups.get(&0), Some(&true));
    assert_eq!(split.state.shown.rejected.get(&1), Some(&false));
    assert_eq!(split.state.shown.rejected.get(&2), Some(&false));
    assert_eq!(split.state.counters.sub_block_stores, 1);
    assert_eq!(split.state.counters.untracked_tier, 1);
    split.apply_events(&[hash_only_g1.clone(), hash_only_g2.clone()]);
    split.apply_events(&[removal_in(1, 1), removal_in(2, 1)]);
    assert!(split.routable(&query));
    assert_eq!(split.index.current_size(), 1);
    assert_eq!(split.state.counters.group_stores, 2);
    assert_eq!(split.state.counters.group_removals, 2);

    let mut combined = WorkerHarness::new();
    combined.apply_events(&[
        main0,
        sub_block_g1,
        hash_only_g1,
        disk_g2,
        hash_only_g2,
        removal_in(1, 1),
        removal_in(2, 1),
    ]);
    assert!(combined.routable(&query));
    assert_eq!(combined.index.current_size(), 1);
    assert_eq!(combined.state.counters.sub_block_stores, 1);
    assert_eq!(combined.state.counters.untracked_tier, 1);
    assert_eq!(combined.state.counters.group_stores, 2);
    assert_eq!(combined.state.counters.group_removals, 2);
}

#[test]
fn kindless_first_shape_resolves_in_event_order_for_combined_and_split_batches() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let tokenful_a = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 1, None);
    let hash_only_b = flat_group_event(&[2], &[], 4, 1, None);

    let mut combined_ab = WorkerHarness::new();
    combined_ab.apply_events(&[tokenful_a.clone(), hash_only_b.clone()]);

    let mut split_ab = WorkerHarness::new();
    split_ab.apply_events(std::slice::from_ref(&tokenful_a));
    split_ab.apply_events(std::slice::from_ref(&hash_only_b));

    for harness in [&combined_ab, &split_ab] {
        assert!(harness.routable(&query));
        assert_eq!(harness.index.current_size(), 1);
        assert!(harness.state.groups.is_none());
        assert_eq!(harness.state.shown.main_groups.get(&1), Some(&false));
        assert_eq!(harness.state.counters.tokenless_stores, 1);
        assert_eq!(harness.state.counters.group_stores, 0);
    }

    let mut combined_ba = WorkerHarness::new();
    combined_ba.apply_events(&[hash_only_b.clone(), tokenful_a.clone()]);

    let mut split_ba = WorkerHarness::new();
    split_ba.apply_events(&[hash_only_b]);
    split_ba.apply_events(&[tokenful_a]);

    for harness in [&combined_ba, &split_ba] {
        assert!(!harness.routable(&query));
        assert_eq!(harness.index.current_size(), 0);
        assert!(harness.state.groups.is_some());
        assert_eq!(harness.state.shown.non_main_groups, vec![1]);
        assert_eq!(harness.state.counters.group_stores, 2);
    }
}

#[test]
fn block_of_record_preserves_in_batch_clear_width_and_post_promotion_rejection() {
    let mut harness = WorkerHarness::new();
    let main16 = flat_group_event(
        &[1],
        &[content_hash(&[1; 16])],
        16,
        0,
        Some("full_attention"),
    );
    let main0 = flat_group_event(
        &[2],
        &[content_hash(&[2; 16])],
        0,
        0,
        Some("full_attention"),
    );
    let main8 = flat_group_event(&[3], &[content_hash(&[3; 8])], 8, 0, Some("full_attention"));
    let main32 = flat_group_event(
        &[4],
        &[content_hash(&[4; 32])],
        32,
        0,
        Some("full_attention"),
    );

    harness.apply_events(&[main16.clone(), clear_event(None), main0]);
    assert_eq!(harness.state.block_of_record(), Some(16));
    assert_eq!(harness.state.block_of_record, 0);

    harness.apply_events(&[main8]);
    assert_eq!(harness.state.block_of_record(), Some(8));
    assert_eq!(harness.state.counters.sub_block_stores, 0);

    harness.apply_events(&[main32, clear_event(None), main16.clone()]);
    assert_eq!(harness.state.block_of_record(), Some(32));
    harness.apply_events(&[main16]);
    assert_eq!(harness.state.block_of_record(), Some(16));

    harness.apply_events(&[clear_event(None)]);
    assert_eq!(harness.state.block_of_record(), None);

    harness.apply_stored(&flat_store(&[5], &[content_hash(&[5; 16])], 16));
    assert_eq!(harness.state.block_of_record(), Some(16));
    apply_cleared(harness.worker, &harness.index, &mut harness.state);
    assert_eq!(harness.state.block_of_record(), None);

    for include_window in [true, false] {
        let mut promo = WorkerHarness::new();
        let g1_16 = flat_group_event(&[1], &[content_hash(&[1; 16])], 16, 1, None);
        let g2_win = flat_group_event(
            &[2],
            &[content_hash(&[2; 16])],
            16,
            2,
            Some("sliding_window"),
        );
        let bad_g1 = flat_group_event(&[3, 4], &[99], 64, 1, Some("mamba"));
        let g0_16 = flat_group_event(
            &[5],
            &[content_hash(&[5; 16])],
            16,
            0,
            Some("full_attention"),
        );
        let g1_64 = flat_group_event(&[6], &[content_hash(&[6; 64])], 64, 1, None);

        if include_window {
            promo.apply_events(&[g1_16, g2_win]);
        } else {
            promo.apply_events(&[g1_16]);
        }
        assert_eq!(promo.state.block_of_record(), Some(16));
        promo.apply_events(&[bad_g1, g0_16]);
        assert_eq!(promo.state.block_of_record(), Some(16));
        if include_window {
            promo.apply_events(&[g1_64]);
            assert_eq!(promo.state.block_of_record(), Some(16));
            assert_eq!(promo.state.counters.group_stores, 1);
        } else {
            let query_g1 = compute_request_content_hashes(&[1; 16], 16);
            assert!(promo.routable(&query_g1));
            promo.apply_events(&[removal_in(1, 1)]);
            assert!(!promo.routable(&query_g1));
            promo.apply_events(&[g1_64]);
            assert_eq!(promo.state.block_of_record(), Some(64));
            assert_eq!(promo.state.counters.group_stores, 0);
        }
    }
}

#[test]
fn inferred_main_group_keeps_its_removals_after_the_first_main_store() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let inferred_g1 = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 1, None);
    let main_g0 = flat_group_event(&[2], &[content_hash(&SECOND)], 4, 0, Some("full_attention"));
    let malformed_g1 = flat_group_event(&[3, 4], &[99], 4, 1, Some("sliding_window"));
    let hash_only_g1 = flat_group_event(&[5], &[], 4, 1, None);
    for hint in [malformed_g1, hash_only_g1] {
        for single_event in [false, true] {
            let mut harness = WorkerHarness::new();
            for event in [&inferred_g1, &main_g0, &hint, &removal_in(1, 1)] {
                harness.apply_one_or_batch(single_event, event);
            }
            assert!(
                !harness.routable(&query),
                "group 1's evicted block is still routable"
            );
        }
    }
}

#[test]
fn rejected_sub_block_or_untracked_store_does_not_promote_rejected_group() {
    let query = compute_request_content_hashes(&[1; 16], 16);
    let win_g0 = flat_group_event(
        &[1],
        &[content_hash(&[1; 16])],
        16,
        0,
        Some("sliding_window"),
    );
    let bad_mamba_g1 = flat_group_event(&[10, 11], &[99], 16, 1, Some("mamba"));
    let query_g1 = compute_request_content_hashes(&[4; 16], 16);

    for kind in [None, Some("mamba")] {
        let sub_block_g1 = flat_group_event(&[2], &[content_hash(&[2; 8])], 8, 1, kind);
        let mut disk_g1_store = flat_group_store(&[3], &[content_hash(&[3; 16])], 16, 1, kind);
        disk_g1_store.tier = Some(KvCacheTier::Disk as i32);
        let disk_g1 = store_event(disk_g1_store);
        let valid_g1 = flat_group_event(&[4], &[content_hash(&[4; 16])], 16, 1, kind);

        for (rejected_g1, is_sub_block) in [(&sub_block_g1, true), (&disk_g1, false)] {
            let trace = [
                win_g0.clone(),
                bad_mamba_g1.clone(),
                rejected_g1.clone(),
                removal_in(1, 1),
            ];
            for mode in 0..3 {
                let mut harness = WorkerHarness::new();
                match mode {
                    0 => harness.apply_events(&trace),
                    1 => {
                        for event in &trace {
                            harness.apply_events(std::slice::from_ref(event));
                        }
                    }
                    _ => {
                        for event in &trace {
                            harness.apply_event(event);
                        }
                    }
                }
                assert!(harness.routable(&query));
                assert_eq!(harness.index.current_size(), 1);
                assert!(harness.state.shown.is_main_signal(0));
                assert!(!harness.state.shown.is_main_signal(1));
                assert_eq!(harness.state.shown.rejected.get(&1), Some(&true));
                assert_eq!(harness.state.counters.group_removals, 1);
                assert_eq!(harness.state.counters.window_only_removals, 0);
                assert_eq!(
                    harness.state.counters.sub_block_stores,
                    u64::from(is_sub_block)
                );
                assert_eq!(
                    harness.state.counters.untracked_tier,
                    u64::from(!is_sub_block)
                );

                harness.apply_one_or_batch(mode == 2, &valid_g1);
                assert!(harness.routable(&query));
                assert!(harness.routable(&query_g1));
                assert!(harness.state.shown.is_main_signal(1));
                assert!(harness.state.shown.rejected.is_empty());
            }

            let trace_with_recovery = [
                win_g0.clone(),
                bad_mamba_g1.clone(),
                rejected_g1.clone(),
                removal_in(1, 1),
                valid_g1.clone(),
            ];
            for mode in 0..3 {
                let mut harness = WorkerHarness::new();
                match mode {
                    0 => harness.apply_events(&trace_with_recovery),
                    1 => {
                        for event in &trace_with_recovery {
                            harness.apply_events(std::slice::from_ref(event));
                        }
                    }
                    _ => {
                        for event in &trace_with_recovery {
                            harness.apply_event(event);
                        }
                    }
                }
                assert!(harness.routable(&query));
                assert!(harness.routable(&query_g1));
                assert_eq!(harness.index.current_size(), 2);
                assert!(harness.state.shown.is_main_signal(0));
                assert!(harness.state.shown.is_main_signal(1));
                assert!(harness.state.shown.rejected.is_empty());
                assert_eq!(harness.state.counters.group_removals, 1);
                assert_eq!(harness.state.counters.window_only_removals, 0);
            }
        }
    }

    let sub_named = flat_group_event(&[2], &[content_hash(&[2; 8])], 8, 1, Some("mamba"));
    for mode in 0..3 {
        let mut without_malformed = WorkerHarness::new();
        let trace = [win_g0.clone(), sub_named.clone(), removal_in(1, 1)];
        match mode {
            0 => without_malformed.apply_events(&trace),
            1 => {
                for event in &trace {
                    without_malformed.apply_events(std::slice::from_ref(event));
                }
            }
            _ => {
                for event in &trace {
                    without_malformed.apply_event(event);
                }
            }
        }
        assert!(without_malformed.routable(&query));
        assert_eq!(without_malformed.index.current_size(), 1);
        assert!(!without_malformed.state.shown.is_main_signal(1));
        assert_eq!(without_malformed.state.counters.group_removals, 1);
    }

    let group2_hash_only = flat_group_event(&[99], &[], 16, 2, None);
    let valid_g1 = flat_group_event(&[4], &[content_hash(&[4; 16])], 16, 1, None);
    let mut with_deferred = WorkerHarness::new();
    with_deferred.apply_events(&[
        win_g0,
        bad_mamba_g1,
        group2_hash_only,
        removal_in(1, 1),
        valid_g1,
    ]);
    assert!(with_deferred.routable(&query));
    assert!(with_deferred.routable(&query_g1));
    assert_eq!(with_deferred.index.current_size(), 2);
    assert!(with_deferred.state.shown.is_main_signal(1));
    assert_eq!(with_deferred.state.counters.group_removals, 1);
    assert_eq!(with_deferred.state.counters.window_only_removals, 0);
}

#[test]
fn explicit_non_main_store_does_not_poison_width_record_for_later_kindless_group() {
    let query_a = compute_request_content_hashes(&[1; 16], 16);
    let g1_kindless = flat_group_event(&[10], &[content_hash(&[10; 64])], 64, 1, None);
    let g1_mamba = flat_group_event(&[11], &[], 64, 1, Some("mamba"));
    let g2_a = flat_group_event(&[1], &[content_hash(&[1; 16])], 16, 2, None);
    let g2_b = flat_group_event(&[2], &[], 16, 2, None);

    let mut combined = WorkerHarness::new();
    combined.apply_events(&[
        g1_kindless.clone(),
        g1_mamba.clone(),
        g2_a.clone(),
        g2_b.clone(),
    ]);

    let mut split = WorkerHarness::new();
    split.apply_events(&[g1_kindless, g1_mamba]);
    split.apply_events(&[g2_a, g2_b]);

    for harness in [&combined, &split] {
        assert!(harness.routable(&query_a));
        assert_eq!(harness.index.current_size(), 1);
        assert_eq!(harness.state.block_of_record(), Some(16));
        assert_eq!(harness.state.shown.main_groups.get(&2), Some(&false));
        assert_eq!(harness.state.shown.non_main_groups, vec![1]);
        assert_eq!(harness.state.counters.tokenless_stores, 1);
        assert_eq!(harness.state.counters.group_stores, 2);
        assert_eq!(harness.state.counters.group_view_late, 0);
    }
}

#[test]
fn inferred_main_group_retires_and_cannot_evict_another_groups_block() {
    let query_a = compute_request_content_hashes(&TOKENS, 4);
    let query_b = compute_request_content_hashes(&SECOND, 4);
    let g1_a = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 1, None);
    let g0_b = flat_group_event(&[2], &[content_hash(&SECOND)], 4, 0, Some("full_attention"));
    let g1_hash_only_b = flat_group_event(&[2], &[], 4, 1, None);

    for single_event in [false, true] {
        let mut retired = WorkerHarness::new();
        for event in [&g1_a, &g0_b, &removal_in(1, 1)] {
            retired.apply_one_or_batch(single_event, event);
        }
        assert!(!retired.routable(&query_a));
        assert!(retired.routable(&query_b));
        assert_eq!(retired.state.shown.main_groups.get(&0), Some(&true));
        assert_eq!(retired.state.shown.main_groups.get(&1), None);
        assert!(retired.state.inferred.is_empty());

        for event in [&g1_hash_only_b, &removal_in(1, 2)] {
            retired.apply_one_or_batch(single_event, event);
        }
        assert!(retired.routable(&query_b));
        assert_eq!(retired.index.current_size(), 1);
        assert_eq!(retired.state.shown.non_main_groups, vec![1]);
        assert_eq!(retired.state.counters.group_stores, 1);
        assert_eq!(retired.state.counters.group_removals, 1);

        let mut while_live = WorkerHarness::new();
        for event in [&g1_a, &g0_b, &g1_hash_only_b, &removal_in(1, 2)] {
            while_live.apply_one_or_batch(single_event, event);
        }
        assert!(while_live.routable(&query_a));
        assert!(while_live.routable(&query_b));
        assert_eq!(while_live.index.current_size(), 2);
        assert_eq!(while_live.state.counters.group_stores, 1);
        assert_eq!(while_live.state.counters.group_removals, 1);

        while_live.apply_one_or_batch(single_event, &removal_in(1, 1));
        assert!(!while_live.routable(&query_a));
        assert!(while_live.routable(&query_b));
        assert_eq!(while_live.index.current_size(), 1);
        assert!(while_live.state.inferred.is_empty());

        let mut direct_remove = WorkerHarness::new();
        for event in [&g1_a, &g0_b, &removal_in(1, 2)] {
            direct_remove.apply_one_or_batch(single_event, event);
        }
        assert!(direct_remove.routable(&query_a));
        assert!(direct_remove.routable(&query_b));
        direct_remove.apply_one_or_batch(single_event, &removal_in(1, 1));
        direct_remove.apply_one_or_batch(single_event, &removal_in(1, 2));
        assert!(!direct_remove.routable(&query_a));
        assert!(direct_remove.routable(&query_b));

        let mut both_kindless = WorkerHarness::new();
        let g0_kindless_b = flat_group_event(&[2], &[content_hash(&SECOND)], 4, 0, None);
        for event in [
            &g0_kindless_b,
            &g1_a,
            &g1_hash_only_b,
            &removal_in(1, 1),
            &removal_in(1, 2),
        ] {
            both_kindless.apply_one_or_batch(single_event, event);
        }
        assert!(!both_kindless.routable(&query_a));
        assert!(both_kindless.routable(&query_b));
    }

    let mut combined = WorkerHarness::new();
    combined.apply_events(&[
        g1_a,
        g0_b,
        removal_in(1, 1),
        g1_hash_only_b,
        removal_in(1, 2),
    ]);
    assert!(!combined.routable(&query_a));
    assert!(combined.routable(&query_b));
    assert_eq!(combined.index.current_size(), 1);
    assert_eq!(combined.retained_blocks(), 0);
}

#[test]
fn malformed_kindless_store_guards_removal_until_valid_store_sets_lane() {
    let query0 = compute_request_content_hashes(&TOKENS, 4);
    let query1 = compute_request_content_hashes(&SECOND, 4);
    let main0 = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, Some("full_attention"));
    let bad_kindless = flat_group_event(&[1, 2], &[99], 64, 1, None);
    let g1_hash_only = flat_group_event(&[1], &[], 64, 1, None);
    let g1_tokenful = flat_group_event(&[2], &[content_hash(&SECOND)], 4, 1, None);

    for mode in 0..3 {
        let mut harness = WorkerHarness::new();
        let trace = [main0.clone(), bad_kindless.clone(), removal_in(1, 1)];
        match mode {
            0 => harness.apply_events(&trace),
            1 => {
                for event in &trace {
                    harness.apply_events(std::slice::from_ref(event));
                }
            }
            _ => {
                for event in &trace {
                    harness.apply_event(event);
                }
            }
        }
        assert!(harness.routable(&query0));
        assert_eq!(harness.index.current_size(), 1);
        assert!(harness.state.groups.is_none());
        assert_eq!(harness.state.shown.rejected.get(&1), Some(&false));
        assert_eq!(harness.state.counters.mismatched_hash_stores, 1);
        assert_eq!(harness.state.counters.group_removals, 1);

        harness.apply_one_or_batch(mode == 2, &g1_hash_only);
        assert_eq!(harness.state.shown.rejected.get(&1), None);
        assert_eq!(harness.state.shown.non_main_groups, vec![1]);
        assert_eq!(harness.state.counters.group_stores, 1);
        harness.apply_one_or_batch(mode == 2, &removal_in(1, 1));
        assert!(harness.routable(&query0));
        assert_eq!(harness.index.current_size(), 1);
    }

    for single_event in [false, true] {
        let mut main_lane = WorkerHarness::new();
        for event in [&main0, &bad_kindless, &removal_in(1, 1), &g1_tokenful] {
            main_lane.apply_one_or_batch(single_event, event);
        }
        assert!(main_lane.routable(&query0));
        assert!(main_lane.routable(&query1));
        assert_eq!(main_lane.state.shown.main_groups.get(&1), Some(&false));
        assert!(main_lane.state.shown.rejected.is_empty());
        assert_eq!(main_lane.state.counters.group_stores, 0);

        main_lane.apply_one_or_batch(single_event, &removal_in(1, 1));
        assert!(main_lane.routable(&query0));
        assert!(main_lane.routable(&query1));

        main_lane.apply_one_or_batch(single_event, &removal_in(1, 2));
        assert!(main_lane.routable(&query0));
        assert!(!main_lane.routable(&query1));

        let mut cold_start = WorkerHarness::new();
        let bad0 = flat_group_event(&[1, 2], &[99], 4, 0, None);
        let good0 = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, None);
        for event in [&bad0, &good0] {
            cold_start.apply_one_or_batch(single_event, event);
        }
        assert!(cold_start.routable(&query0));
        assert_eq!(cold_start.state.shown.main_groups.get(&0), Some(&false));
        assert!(cold_start.state.shown.rejected.is_empty());
        assert_eq!(cold_start.state.counters.window_only_stores, 0);
        cold_start.apply_one_or_batch(single_event, &removal_in(0, 1));
        assert!(!cold_start.routable(&query0));
    }
}

fn apply_in_mode(harness: &mut WorkerHarness, mode: u8, events: &[KvCacheEvent]) {
    match mode {
        0 => harness.apply_events(events),
        1 => {
            for event in events {
                harness.apply_events(std::slice::from_ref(event));
            }
        }
        _ => {
            for event in events {
                harness.apply_event(event);
            }
        }
    }
}

#[test]
fn promoting_inferred_group_to_main_signal_or_confirmed_main_clears_inferred_tracking() {
    let query_a = compute_request_content_hashes(&TOKENS, 4);
    let query_b = compute_request_content_hashes(&SECOND, 4);
    let g1_a = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 1, None);
    let g1_window_b =
        flat_group_event(&[2], &[content_hash(&SECOND)], 4, 1, Some("sliding_window"));
    let g1_full_b = flat_group_event(&[2], &[content_hash(&SECOND)], 4, 1, Some("full_attention"));
    let g2_hash_only = flat_group_event(&[1], &[], 4, 2, None);
    let g1_window_hash_only = flat_group_event(&[3], &[], 4, 1, Some("sliding_window"));

    for mode in 0..3 {
        let mut to_signal = WorkerHarness::new();
        apply_in_mode(
            &mut to_signal,
            mode,
            &[g1_a.clone(), g1_window_b.clone(), removal_in(1, 2)],
        );
        assert!(to_signal.routable(&query_a));
        assert!(!to_signal.routable(&query_b));
        assert_eq!(to_signal.index.current_size(), 1);
        assert!(to_signal.state.shown.is_main_signal(1));
        assert!(to_signal.state.inferred.is_empty());
        assert_eq!(to_signal.state.counters.window_only_removals, 1);

        apply_in_mode(&mut to_signal, mode, &[removal_in(1, 1)]);
        assert!(!to_signal.routable(&query_a));
        assert_eq!(to_signal.index.current_size(), 0);
        assert_eq!(to_signal.state.counters.window_only_removals, 2);

        let mut to_confirmed = WorkerHarness::new();
        apply_in_mode(
            &mut to_confirmed,
            mode,
            &[g1_a.clone(), g1_full_b.clone(), removal_in(1, 2)],
        );
        assert!(to_confirmed.routable(&query_a));
        assert!(!to_confirmed.routable(&query_b));
        assert_eq!(to_confirmed.index.current_size(), 1);
        assert!(to_confirmed.state.shown.confirmed_main(1));
        assert!(to_confirmed.state.inferred.is_empty());

        apply_in_mode(&mut to_confirmed, mode, &[removal_in(1, 1)]);
        assert!(!to_confirmed.routable(&query_a));
        assert_eq!(to_confirmed.index.current_size(), 0);

        let mut with_deferred = WorkerHarness::new();
        apply_in_mode(
            &mut with_deferred,
            mode,
            &[
                g1_a.clone(),
                g1_window_b.clone(),
                g2_hash_only.clone(),
                removal_in(1, 2),
            ],
        );
        assert!(with_deferred.routable(&query_a));
        assert!(!with_deferred.routable(&query_b));
        assert_eq!(with_deferred.index.current_size(), 1);
        assert!(with_deferred.state.shown.is_main_signal(1));
        assert!(with_deferred.state.inferred.is_empty());
        assert_eq!(with_deferred.state.counters.window_only_removals, 1);

        let mut main_and_group = WorkerHarness::new();
        apply_in_mode(
            &mut main_and_group,
            mode,
            &[g1_a.clone(), g1_window_b.clone()],
        );
        apply_in_mode(
            &mut main_and_group,
            mode,
            &[g1_window_hash_only.clone(), removal_in(1, 2)],
        );
        assert!(main_and_group.routable(&query_a));
        assert!(!main_and_group.routable(&query_b));
        assert_eq!(main_and_group.index.current_size(), 1);
        assert!(main_and_group.state.inferred.is_empty());
        assert_eq!(main_and_group.state.counters.window_only_removals, 1);
        assert_eq!(main_and_group.state.counters.group_removals, 1);
    }
}

#[test]
fn unknown_other_group_removal_cannot_evict_main_signal_block() {
    let query_a = compute_request_content_hashes(&TOKENS, 4);
    let g0_window = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, Some("sliding_window"));
    let g2_hash_only = flat_group_event(&[1], &[], 4, 2, None);

    for mode in 0..3 {
        let mut harness = WorkerHarness::new();
        apply_in_mode(&mut harness, mode, &[g0_window.clone(), removal_in(1, 1)]);
        assert!(harness.routable(&query_a));
        assert_eq!(harness.index.current_size(), 1);
        assert!(harness.state.shown.is_main_signal(0));
        assert!(harness.state.shown.main_groups.is_empty());
        assert_eq!(harness.state.counters.group_removals, 1);
        assert_eq!(harness.state.counters.window_only_removals, 0);

        apply_in_mode(&mut harness, mode, &[removal_in(0, 1)]);
        assert!(!harness.routable(&query_a));
        assert_eq!(harness.index.current_size(), 0);
        assert_eq!(harness.state.counters.window_only_removals, 1);

        let mut with_deferred = WorkerHarness::new();
        apply_in_mode(
            &mut with_deferred,
            mode,
            &[g0_window.clone(), g2_hash_only.clone(), removal_in(1, 1)],
        );
        assert!(with_deferred.routable(&query_a));
        assert_eq!(with_deferred.index.current_size(), 1);
        assert_eq!(with_deferred.state.counters.group_removals, 1);
        assert_eq!(with_deferred.state.counters.window_only_removals, 0);
    }
}

#[test]
fn mid_batch_retired_group_hash_only_store_initializes_late_view_and_defers_removal() {
    let query_a = compute_request_content_hashes(&TOKENS, 4);
    let query_b = compute_request_content_hashes(&SECOND, 4);
    let g0_a = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, None);
    let ungrouped_a = store_event(flat_store(&[1], &[content_hash(&TOKENS)], 4));
    let g1_b = flat_group_event(&[2], &[content_hash(&SECOND)], 4, 1, None);
    let g1_hash_only_a = flat_group_event(&[1], &[], 4, 1, None);

    for mode in 0..3 {
        let mut late_view = WorkerHarness::new();
        apply_in_mode(
            &mut late_view,
            mode,
            &[
                g0_a.clone(),
                g1_b.clone(),
                removal_in(1, 2),
                g1_hash_only_a.clone(),
                removal_in(1, 1),
            ],
        );
        assert!(late_view.routable(&query_a));
        assert!(!late_view.routable(&query_b));
        assert_eq!(late_view.index.current_size(), 1);
        let view = late_view.state.groups.as_ref().expect("view");
        assert!(!view.is_complete());
        assert_eq!(late_view.state.counters.group_view_late, 1);
        assert_eq!(view.pending_blocks(), 0);
        assert_eq!(view.retained_blocks(), 0);
        assert_eq!(late_view.state.shown.non_main_groups, vec![1]);
        assert_eq!(late_view.state.counters.group_stores, 1);
        assert_eq!(late_view.state.counters.group_removals, 1);

        let mut empty_main_groups = WorkerHarness::new();
        empty_main_groups.apply_event(&ungrouped_a);
        apply_in_mode(
            &mut empty_main_groups,
            mode,
            &[
                g1_b.clone(),
                removal_in(1, 2),
                g1_hash_only_a.clone(),
                removal_in(1, 1),
            ],
        );
        assert!(empty_main_groups.routable(&query_a));
        assert_eq!(empty_main_groups.index.current_size(), 1);
        let view = empty_main_groups.state.groups.as_ref().expect("view");
        assert!(!view.is_complete());
        assert_eq!(empty_main_groups.state.counters.group_view_late, 1);
        assert_eq!(view.pending_blocks(), 0);
        assert_eq!(empty_main_groups.state.counters.group_stores, 1);
        assert_eq!(empty_main_groups.state.counters.group_removals, 1);

        let mut complete_view = WorkerHarness::new();
        apply_in_mode(
            &mut complete_view,
            mode,
            &[
                g1_b.clone(),
                removal_in(1, 2),
                g1_hash_only_a.clone(),
                g0_a.clone(),
            ],
        );
        assert!(complete_view.routable(&query_a));
        assert!(!complete_view.routable(&query_b));
        assert_eq!(complete_view.index.current_size(), 1);
        let view = complete_view.state.groups.as_ref().expect("view");
        assert!(view.is_complete());
        assert_eq!(complete_view.state.counters.group_view_late, 0);
        assert_eq!(view.retained_blocks(), 1);
        assert_eq!(view.pending_blocks(), 0);
    }
}
