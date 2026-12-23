use prost::Message;

use super::*;

pub(super) struct WorkerHarness {
    pub(super) index: KvIndex,
    pub(super) worker: u32,
    pub(super) state: WorkerIndexState<ChainBlockMap>,
}

impl WorkerHarness {
    pub(super) fn new() -> Self {
        let index = KvIndex::chain();
        let worker = index.intern_worker("http://w1:8000").unwrap();
        Self {
            index,
            worker,
            state: WorkerIndexState::default(),
        }
    }

    pub(super) fn apply_event(&mut self, event: &KvCacheEvent) {
        apply_event(event, self.worker, &self.index, &mut self.state);
    }

    pub(super) fn apply_events(&mut self, events: &[KvCacheEvent]) {
        apply_events(events, self.worker, &self.index, &mut self.state);
    }

    pub(super) fn apply_stored(&mut self, stored: &KvBlocksStored) {
        apply_stored(stored, self.worker, &self.index, &mut self.state);
    }

    pub(super) fn apply_batch(
        &mut self,
        seq: u64,
        stores: Vec<KvBlocksStored>,
    ) -> AppliedBatchStats {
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

    pub(super) fn routable(&self, hashes: &[ContentHash]) -> bool {
        routable(&self.index, self.worker, hashes)
    }

    pub(super) fn retained_blocks(&self) -> usize {
        self.index
            .groups()
            .get(self.worker)
            .expect("group view")
            .retained_blocks()
    }
}

pub(super) fn flat_store(
    block_hashes: &[i64],
    content_hashes: &[u64],
    block_size: u32,
) -> KvBlocksStored {
    KvBlocksStored {
        block_hashes: block_hashes.to_vec(),
        content_hashes: content_hashes.to_vec(),
        block_size,
        ..Default::default()
    }
}

pub(super) fn flat_group_store(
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

pub(super) fn flat_group_event(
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

pub(super) fn content_hash(tokens: &[u32]) -> u64 {
    content_hash_with_seed(tokens, XXH3_SEED).0
}

pub(super) fn legacy_block(block_hash: i64, tokens: &[u32], block_size: i32) -> KvBlock {
    KvBlock {
        block_hash,
        token_ids: tokens.to_vec(),
        block_size,
        ..Default::default()
    }
}

pub(super) fn with_legacy_block(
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

pub(super) fn clear_event(owner: Option<&str>) -> KvCacheEvent {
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
    assert_eq!(store_width(&group_flat), None);
    assert_eq!(raw_store_width(&group_flat), Some(16));
    legacy.apply_event(&store_event(group_legacy));
    flat.apply_event(&store_event(group_flat));

    let sub_group_legacy = with_legacy_block(
        flat_group_store(&[], &[], 0, 1, Some("sliding_window")),
        101,
        &[],
        8,
    );
    let sub_group_flat = flat_group_store(&[101], &[], 8, 1, Some("sliding_window"));
    legacy.apply_event(&store_event(sub_group_legacy));
    flat.apply_event(&store_event(sub_group_flat));

    assert_eq!(legacy.index.current_size(), flat.index.current_size());
    assert_eq!(legacy.state.counters, flat.state.counters);
    assert_eq!(legacy.state.counters.sub_block_stores, 2);
    assert_eq!(legacy.state.counters.sub_block_blocks, 2);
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
    assert_eq!(store_width(&tokenless), None);
    assert_eq!(raw_store_width(&tokenless), Some(32));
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

    let mut disk_store = flat_store(&[54], &[content_hash(&[13, 14, 15, 16])], 64);
    disk_store.tier = Some(KvCacheTier::Disk as i32);
    assert_eq!(stored_tier(&disk_store), None);
    harness.apply_stored(&disk_store);
    assert_eq!(harness.state.counters.untracked_tier, 1);
    assert_eq!(harness.state.counters.mismatched_hash_stores, 3);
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
    assert_eq!(harness.state.shown, GroupsShown::default());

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
    assert_eq!(harness.state.shown.non_main_groups, 0);
    assert!(harness.state.shown.overflow.is_none());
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
    assert_eq!(harness.state.shown.non_main_groups, 1 << 1);
    assert!(harness.state.shown.overflow.is_none());
    assert!(harness.state.groups.is_some());
    assert_eq!(harness.index.current_size(), 2);
    assert_eq!(harness.state.counters.group_stores, 1);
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
fn cleared_split_replays_deferred_group_stores_before_clear_and_preserves_batch_width() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let main0 = flat_group_event(&[1], &[content_hash(&TOKENS)], 4, 0, Some("full_attention"));
    let mut sliding = flat_group_store(&[1], &[], 8, 1, Some("sliding_window"));
    sliding.kv_cache_spec_sliding_window = Some(9);

    let mut cleared = WorkerHarness::new();
    cleared.apply_events(&[
        store_event(sliding.clone()),
        clear_event(None),
        main0.clone(),
    ]);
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
    foreign_clear.apply_events(&[store_event(sliding), clear_event(Some("kvcr")), main0]);
    assert!(foreign_clear.routable(&query));
    assert_eq!(foreign_clear.retained_blocks(), 1);
    assert_eq!(foreign_clear.state.counters.foreign_owner, 1);

    let mut widths = WorkerHarness::new();
    let main16 = flat_group_event(
        &[1],
        &[content_hash(&[1; 16])],
        16,
        0,
        Some("full_attention"),
    );
    let main0_w = flat_group_event(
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

    widths.apply_events(&[main16.clone(), clear_event(None), main0_w]);
    assert_eq!(widths.state.block_of_record(), Some(16));
    assert_eq!(widths.state.block_of_record, 0);

    widths.apply_events(std::slice::from_ref(&main8));
    assert_eq!(widths.state.block_of_record(), Some(8));
    assert_eq!(widths.state.counters.sub_block_stores, 0);

    widths.apply_events(&[main32, clear_event(None), main16.clone()]);
    assert_eq!(widths.state.block_of_record(), Some(32));
    widths.apply_events(std::slice::from_ref(&main16));
    assert_eq!(widths.state.block_of_record(), Some(16));

    widths.apply_events(&[clear_event(None), main8]);
    assert_eq!(widths.state.block_of_record(), Some(8));

    widths.apply_events(&[clear_event(None)]);
    assert_eq!(widths.state.block_of_record(), None);

    widths.apply_stored(&flat_store(&[5], &[content_hash(&[5; 16])], 16));
    assert_eq!(widths.state.block_of_record(), Some(16));
    apply_cleared(widths.worker, &widths.index, &mut widths.state);
    assert_eq!(widths.state.block_of_record(), None);
}

#[test]
fn direct_apply_event_and_admit_require_tokenful_full_attention_to_mark_main_shown() {
    let mut fresh = WorkerHarness::new();
    fresh.apply_event(&flat_group_event(&[1], &[], 4, 0, Some("full_attention")));
    assert_eq!(fresh.state.shown, GroupsShown::default());
    assert_eq!(fresh.state.counters.tokenless_stores, 1);

    fresh.apply_event(&flat_group_event(
        &[2],
        &[content_hash(&TOKENS)],
        4,
        0,
        Some("full_attention"),
    ));
    assert!(fresh.state.shown.main_shown);
    assert_eq!(fresh.state.shown.non_main_groups, 0);
    assert!(fresh.state.shown.overflow.is_none());
    assert_eq!(fresh.index.current_size(), 1);

    let mut non_main = WorkerHarness::new();
    non_main.apply_event(&flat_group_event(&[1], &[], 4, 0, Some("sliding_window")));
    non_main.apply_event(&flat_group_event(&[2], &[], 4, 1, Some("mamba")));
    assert!(!non_main.state.shown.main_shown);
    assert_eq!(non_main.state.shown.non_main_groups, (1 << 0) | (1 << 1));
    assert!(non_main.state.shown.overflow.is_none());

    non_main.apply_event(&flat_group_event(&[3], &[], 4, 0, Some("full_attention")));
    assert!(!non_main.state.shown.main_shown);
    assert_eq!(non_main.state.shown.non_main_groups, (1 << 0) | (1 << 1));

    non_main.apply_event(&flat_group_event(
        &[4],
        &[content_hash(&SECOND)],
        4,
        0,
        Some("full_attention"),
    ));
    assert!(non_main.state.shown.main_shown);
    assert_eq!(non_main.state.shown.non_main_groups, 1 << 1);
    assert!(non_main.state.shown.overflow.is_none());
    assert_eq!(non_main.index.current_size(), 1);

    for group in [0u32, 64u32] {
        let mut shown = GroupsShown::default();
        assert_eq!(
            shown.admit(Some("full_attention"), Some(group), false, None, None),
            Admission::Main
        );
        assert_eq!(shown, GroupsShown::default());
        assert_eq!(
            shown.admit(Some("sliding_window"), Some(group), false, None, None),
            Admission::Group(group)
        );
        assert!(shown.knows_group(group));
        assert_eq!(
            shown.admit(Some("full_attention"), Some(group), false, None, None),
            Admission::Main
        );
        assert!(!shown.main_shown);
        assert!(shown.knows_group(group));
        assert_eq!(
            shown.admit(Some("full_attention"), Some(group), true, None, None),
            Admission::Main
        );
        assert!(shown.main_shown);
        assert!(!shown.knows_group(group));
        assert_eq!(shown.non_main_groups, 0);
        assert!(shown.overflow.is_none());
    }
}

#[tracing_test::traced_test]
#[test]
fn malformed_store_warns_once_per_reason() {
    let mut harness = WorkerHarness::new();
    let assert_warn_counts = |mismatch: usize, mixed: usize| {
        logs_assert(|lines: &[&str]| {
            let matching = |reason: &str| {
                lines
                    .iter()
                    .filter(|line| {
                        line.contains("KV index rejected a malformed store")
                            && line.contains(reason)
                    })
                    .count()
            };
            let total = lines
                .iter()
                .filter(|line| line.contains("KV index rejected a malformed store"))
                .count();
            let got = (matching("HashLengthMismatch"), matching("MixedEncoding"));
            if got == (mismatch, mixed) && total == mismatch + mixed {
                Ok(())
            } else {
                Err(format!(
                    "expected ({mismatch}, {mixed}) malformed warnings (total {}), got {got:?} (total {total})",
                    mismatch + mixed
                ))
            }
        });
    };

    let mismatch = flat_store(&[1, 2], &[11], 16);
    harness.apply_event(&store_event(mismatch.clone()));
    assert_eq!(harness.state.counters.mismatched_hash_stores, 1);
    assert_warn_counts(1, 0);

    harness.apply_event(&store_event(mismatch.clone()));
    harness.apply_event(&store_event(mismatch));
    assert_eq!(harness.state.counters.mismatched_hash_stores, 3);
    assert_warn_counts(1, 0);

    let mixed = with_legacy_block(flat_store(&[3], &[], 0), 3, &[1, 2, 3, 4], 16);
    harness.apply_event(&store_event(mixed.clone()));
    assert_eq!(harness.state.counters.mixed_encoding_stores, 1);
    assert_warn_counts(1, 1);

    harness.apply_event(&store_event(mixed.clone()));
    harness.apply_event(&store_event(mixed));
    assert_eq!(harness.state.counters.mixed_encoding_stores, 3);
    assert_warn_counts(1, 1);
}

#[test]
fn flat_store_width_reports_only_unambiguous_main_stores_while_groups_keep_their_width() {
    let ch = content_hash(&TOKENS);
    for kind in ["full_attention", "mla_attention", "sink_full_attention"] {
        let store = flat_group_store(&[1], &[ch], 4, 0, Some(kind));
        assert_eq!(store_width(&store), Some(4));
        assert_eq!(raw_store_width(&store), Some(4));
    }
    let ungrouped_min = flat_store(&[1], &[ch], 1);
    assert_eq!(store_width(&ungrouped_min), Some(1));
    let ungrouped_max = flat_store(&[1], &[ch], i32::MAX as u32);
    assert_eq!(store_width(&ungrouped_max), Some(i32::MAX as u32));
    let mut host_main = flat_group_store(&[1], &[ch], 16, 0, Some("full_attention"));
    host_main.tier = Some(KvCacheTier::Host as i32);
    assert_eq!(store_width(&host_main), Some(16));

    let mut disk_main = flat_group_store(&[1], &[ch], 8, 0, Some("full_attention"));
    disk_main.tier = Some(KvCacheTier::Disk as i32);
    let mut kvcr_main = flat_group_store(&[1], &[ch], 8, 0, Some("full_attention"));
    kvcr_main.ownership = Some("kvcr".to_string());
    let mut remote_main = flat_group_store(&[1], &[ch], 8, 0, Some("full_attention"));
    remote_main.locality = Some(KvCacheLocality::Remote as i32);
    let rejected = [
        flat_group_store(&[1, 2], &[], 8, 1, Some("sliding_window")),
        flat_group_store(&[1], &[ch], 8, 1, Some("sliding_window")),
        flat_group_store(&[1], &[], 8, 1, Some("mamba")),
        flat_group_store(&[1], &[ch], 8, 1, Some("mamba")),
        flat_group_store(&[1], &[ch], 8, 1, None),
        flat_group_store(&[1], &[], 8, 1, None),
        flat_group_store(&[1], &[], 8, 0, Some("full_attention")),
        disk_main,
        kvcr_main,
        remote_main,
    ];
    for store in rejected {
        assert_eq!(store_width(&store), None, "{store:?}");
        assert_eq!(raw_store_width(&store), Some(8), "{store:?}");
    }
}

#[test]
fn malformed_store_guards_unclaimed_group_removals_without_overriding_live_main() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let ch = content_hash(&TOKENS);
    let ch2 = content_hash(&SECOND);

    for group in [1u32, 64u32] {
        let bad_mamba = flat_group_event(&[1, 2], &[11], 8, group, Some("mamba"));
        let main0 = flat_group_event(&[1], &[ch], 4, 0, Some("full_attention"));

        let mut batched = WorkerHarness::new();
        batched.apply_events(&[main0.clone(), bad_mamba.clone()]);
        assert!(batched.state.groups.is_none());
        assert_eq!(batched.state.counters.mismatched_hash_stores, 1);
        batched.apply_events(&[removal_in(group, 1)]);
        assert!(batched.routable(&query));
        assert_eq!(batched.index.current_size(), 1);
        batched.apply_events(&[removal_in(0, 1)]);
        assert_eq!(batched.index.current_size(), 0);

        let mut reversed = WorkerHarness::new();
        reversed.apply_events(std::slice::from_ref(&main0));
        reversed.apply_events(&[removal_in(group, 1), bad_mamba.clone()]);
        assert!(reversed.routable(&query));
        assert_eq!(reversed.index.current_size(), 1);

        let mut standalone = WorkerHarness::new();
        standalone.apply_event(&main0);
        standalone.apply_event(&bad_mamba);
        standalone.apply_event(&removal_in(group, 1));
        assert!(standalone.routable(&query));
        assert_eq!(standalone.index.current_size(), 1);
        assert!(standalone.state.groups.is_none());

        let mut foreign_bad = flat_group_store(&[1, 2], &[11], 8, group + 1, Some("mamba"));
        foreign_bad.ownership = Some("kvcr".to_string());
        let foreign_bad_ev = store_event(foreign_bad);
        standalone.apply_event(&foreign_bad_ev);
        assert!(!standalone.state.rejected_groups.contains(group + 1));
        batched.apply_events(&[
            foreign_bad_ev,
            flat_group_event(&[1], &[], 4, group + 2, Some("full_attention")),
        ]);
        assert!(!batched.state.rejected_groups.contains(group + 1));
        assert!(!batched.state.rejected_groups.contains(group + 2));

        standalone.apply_event(&flat_group_event(
            &[9],
            &[ch2],
            4,
            group,
            Some("full_attention"),
        ));
        assert!(!standalone.state.rejected_groups.contains(group));
        standalone.apply_event(&removal_in(group, 9));
        assert_eq!(standalone.index.current_size(), 1);

        let mut recover_kindless = WorkerHarness::new();
        recover_kindless.apply_events(&[main0.clone(), bad_mamba.clone()]);
        recover_kindless.apply_event(&flat_group_event(&[9], &[ch2], 4, group, None));
        assert!(!recover_kindless.state.rejected_groups.contains(group));
        recover_kindless.apply_event(&removal_in(group, 9));
        assert_eq!(recover_kindless.index.current_size(), 1);

        let mut recover_group = WorkerHarness::new();
        recover_group.apply_events(&[main0.clone(), bad_mamba.clone()]);
        recover_group.apply_event(&flat_group_event(&[1], &[], 8, group, Some("mamba")));
        assert!(!recover_group.state.rejected_groups.contains(group));
        recover_group.apply_event(&removal_in(group, 1));
        assert!(recover_group.routable(&query));
        assert_eq!(recover_group.state.counters.group_removals, 1);

        let mut confirmed_owner = WorkerHarness::new();
        let main_g = flat_group_event(&[1], &[ch], 4, group, Some("full_attention"));
        confirmed_owner.apply_event(&main_g);
        confirmed_owner.apply_event(&bad_mamba);
        confirmed_owner.apply_event(&removal_in(group, 1));
        assert_eq!(confirmed_owner.index.current_size(), 0);
        apply_cleared(
            confirmed_owner.worker,
            &confirmed_owner.index,
            &mut confirmed_owner.state,
        );
        confirmed_owner.apply_event(&bad_mamba);
        assert!(!confirmed_owner.state.rejected_groups.contains(group));
        confirmed_owner.apply_events(&[bad_mamba.clone(), main_g.clone(), removal_in(group, 1)]);
        assert_eq!(confirmed_owner.index.current_size(), 0);
        assert!(!confirmed_owner.state.rejected_groups.contains(group));

        let mut live_owner = WorkerHarness::new();
        live_owner.apply_event(&flat_group_event(&[1], &[ch], 4, group, None));
        live_owner.apply_event(&bad_mamba);
        live_owner.apply_event(&removal_in(group, 1));
        assert_eq!(live_owner.index.current_size(), 0);
        live_owner.apply_events(&[flat_group_event(&[2], &[ch2], 4, group, None)]);
        live_owner.apply_events(&[bad_mamba.clone(), removal_in(group, 2)]);
        assert_eq!(live_owner.index.current_size(), 0);

        let mut signal_owner = WorkerHarness::new();
        signal_owner.apply_event(&flat_group_event(
            &[1],
            &[ch],
            4,
            group,
            Some("sliding_window"),
        ));
        signal_owner.apply_event(&bad_mamba);
        signal_owner.apply_event(&removal_in(group, 1));
        assert_eq!(signal_owner.index.current_size(), 0);
        signal_owner.apply_events(&[flat_group_event(
            &[2],
            &[ch2],
            4,
            group,
            Some("sliding_window"),
        )]);
        signal_owner.apply_events(&[bad_mamba, removal_in(group, 2)]);
        assert_eq!(signal_owner.index.current_size(), 0);
    }
}

#[test]
fn kindless_hash_only_group_stores_are_admitted_while_preserving_confirmed_main() {
    let query = compute_request_content_hashes(&TOKENS, 4);
    let ch = content_hash(&TOKENS);
    let ch2 = content_hash(&SECOND);

    for group in [1u32, 64u32] {
        let main0 = flat_group_event(&[1], &[ch], 4, 0, Some("full_attention"));
        let hash_only = flat_group_event(&[1], &[], 8, group, None);

        let mut batched = WorkerHarness::new();
        batched.apply_events(&[main0.clone(), hash_only.clone(), removal_in(group, 1)]);
        assert!(batched.routable(&query));
        assert_eq!(batched.index.current_size(), 1);
        assert!(batched.state.shown.knows_group(group));
        assert_eq!(batched.state.counters.group_stores, 1);
        assert_eq!(batched.state.counters.group_removals, 1);
        assert_eq!(batched.state.counters.tokenless_stores, 0);

        let mut standalone = WorkerHarness::new();
        standalone.apply_event(&main0);
        standalone.apply_event(&hash_only);
        standalone.apply_event(&removal_in(group, 1));
        assert!(standalone.routable(&query));
        assert_eq!(standalone.index.current_size(), 1);
        assert!(standalone.state.shown.knows_group(group));
        assert_eq!(standalone.state.counters.group_stores, 1);
        assert_eq!(standalone.state.counters.group_removals, 1);
        assert_eq!(standalone.state.counters.tokenless_stores, 0);

        let mut confirmed = WorkerHarness::new();
        let main_g = flat_group_event(&[1], &[ch], 4, group, Some("full_attention"));
        confirmed.apply_events(&[hash_only.clone(), main_g.clone()]);
        assert!(!confirmed.state.shown.knows_group(group));
        assert!(confirmed.state.groups.is_none());
        assert_eq!(confirmed.state.counters.tokenless_stores, 1);
        confirmed.apply_events(&[clear_event(None), main_g, hash_only.clone()]);
        assert!(!confirmed.state.shown.knows_group(group));
        assert_eq!(confirmed.state.counters.tokenless_stores, 2);
        confirmed.apply_event(&hash_only);
        assert!(!confirmed.state.shown.knows_group(group));
        assert_eq!(confirmed.state.counters.tokenless_stores, 3);
        confirmed.apply_event(&removal_in(group, 1));
        assert_eq!(confirmed.index.current_size(), 0);

        let mut direct_confirmed = WorkerHarness::new();
        direct_confirmed.apply_event(&flat_group_event(
            &[1],
            &[ch],
            4,
            group,
            Some("full_attention"),
        ));
        apply_cleared(
            direct_confirmed.worker,
            &direct_confirmed.index,
            &mut direct_confirmed.state,
        );
        direct_confirmed.apply_event(&hash_only);
        assert!(!direct_confirmed.state.shown.knows_group(group));
        assert_eq!(direct_confirmed.state.counters.tokenless_stores, 1);

        let mut signal_hash_only = WorkerHarness::new();
        signal_hash_only.apply_events(&[
            flat_group_event(&[1], &[ch], 4, group, Some("sliding_window")),
            hash_only.clone(),
        ]);
        assert!(!signal_hash_only.state.shown.knows_group(group));
        assert_eq!(signal_hash_only.state.counters.tokenless_stores, 1);

        let mut live_cleared = WorkerHarness::new();
        live_cleared.apply_event(&flat_group_event(&[1], &[ch], 4, group, None));
        live_cleared.apply_events(std::slice::from_ref(&hash_only));
        assert!(!live_cleared.state.shown.knows_group(group));
        assert_eq!(live_cleared.state.counters.tokenless_stores, 1);
        live_cleared.apply_events(&[clear_event(None), main0.clone(), hash_only.clone()]);
        assert!(live_cleared.state.shown.knows_group(group));
        assert_eq!(live_cleared.state.counters.group_stores, 1);
        live_cleared.apply_events(&[removal_in(group, 1)]);
        assert!(live_cleared.routable(&query));
    }

    let mut fresh = WorkerHarness::new();
    fresh.apply_events(&[
        flat_group_event(&[1], &[], 8, 1, None),
        flat_group_event(&[1], &[ch], 4, 0, Some("full_attention")),
    ]);
    let view = fresh.index.groups().get(fresh.worker).expect("view");
    assert!(view.is_complete());
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.groups()[0].width, 8);
    assert_eq!(fresh.state.counters.group_unplaced, 0);
    fresh.apply_events(&[removal_in(1, 1)]);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(fresh.index.current_size(), 1);

    let mut legacy_cases = WorkerHarness::new();
    legacy_cases.apply_events(&[flat_group_event(&[1], &[ch], 4, 0, Some("full_attention"))]);
    let mut partial = flat_group_store(&[], &[], 0, 2, None);
    partial.blocks = vec![legacy_block(2, &TOKENS, 4), legacy_block(3, &[], 4)];
    let empty_grouped = flat_group_store(&[], &[], 4, 3, None);
    let mut foreign_hash_only = flat_group_store(&[1], &[], 4, 4, None);
    foreign_hash_only.ownership = Some("kvcr".to_string());
    let legacy_hash_only = with_legacy_block(flat_group_store(&[], &[], 0, 5, None), 1, &[], 8);
    legacy_cases.apply_events(&[
        store_event(partial),
        store_event(empty_grouped),
        store_event(foreign_hash_only),
        store_event(legacy_hash_only),
    ]);
    assert!(!legacy_cases.state.shown.knows_group(2));
    assert!(!legacy_cases.state.shown.knows_group(3));
    assert!(!legacy_cases.state.shown.knows_group(4));
    assert!(legacy_cases.state.shown.knows_group(5));
    assert_eq!(legacy_cases.state.counters.tokenless_stores, 1);
    assert_eq!(legacy_cases.state.counters.group_stores, 1);

    let mut restarted = WorkerHarness::new();
    restarted.apply_events(&[
        flat_group_event(&[1], &[ch], 4, 2, None),
        flat_group_event(&[2], &[ch2], 4, 3, Some("sliding_window")),
    ]);
    assert!(restarted.state.live_main.contains(2));
    restarted.apply_events(&[
        flat_group_event(&[1], &[ch], 4, 0, Some("full_attention")),
        flat_group_event(&[1], &[], 8, 2, None),
    ]);
    assert!(!restarted.state.live_main.contains(2));
    assert!(restarted.state.shown.knows_group(2));
    restarted.apply_events(&[removal_in(2, 1)]);
    assert!(restarted.routable(&query));

    let mut direct_shown = GroupsShown::default();
    assert_eq!(
        direct_shown.show_batch(&[flat_group_event(&[1], &[ch], 4, 1, Some("sliding_window"))]),
        (None, false)
    );
    assert_eq!(
        direct_shown.show_batch(&[flat_group_event(&[1], &[ch], 4, 0, Some("full_attention"))]),
        (Some((1, 1)), true)
    );
    assert_eq!(
        direct_shown.show_batch(&[
            flat_group_event(&[1], &[], 4, 0, None),
            flat_group_event(&[1], &[ch], 4, 0, Some("full_attention")),
            flat_group_event(&[1], &[], 8, 2, None),
        ]),
        (None, true)
    );
    assert!(!direct_shown.knows_group(0));
    assert!(direct_shown.knows_group(1));
    assert!(direct_shown.knows_group(2));
}

#[test]
fn deferred_group_stores_flush_before_same_segment_removals_in_wire_order() {
    let ch1 = content_hash(&TOKENS);
    let ch2 = content_hash(&SECOND);
    let mut group_store = flat_group_store(&[1, 2], &[], 8, 1, Some("sliding_window"));
    group_store.kv_cache_spec_sliding_window = Some(5);
    let main1 = flat_group_event(&[1], &[ch1], 4, 0, Some("full_attention"));
    let mut main2 = flat_store(&[2], &[ch2], 4);
    main2.parent_block_hash = Some(1);

    let mut harness = WorkerHarness::new();
    harness.apply_events(&[
        store_event(group_store.clone()),
        removal_in(1, 2),
        main1.clone(),
        store_event(main2.clone()),
    ]);
    let view = harness.index.groups().get(harness.worker).expect("view");
    assert_eq!(harness.index.current_size(), 2);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.groups()[0].width, 8);
    assert_eq!(harness.state.counters.group_removals, 1);
    let prefixes = kv_index::request_prefix_hashes(&[ContentHash(ch1), ContentHash(ch2)]);
    let cap = view.cap(&prefixes, 2, 4);
    assert_eq!(cap.depth, 0);
    assert_eq!(cap.by, Some(1));

    let mut restored = WorkerHarness::new();
    restored.apply_events(&[
        store_event(group_store.clone()),
        removal_in(1, 2),
        flat_group_event(&[2], &[], 8, 1, Some("sliding_window")),
        main1.clone(),
        store_event(main2.clone()),
    ]);
    let restored_view = restored.index.groups().get(restored.worker).expect("view");
    assert_eq!(restored_view.retained_blocks(), 2);
    assert_eq!(restored_view.pending_blocks(), 0);
    assert_eq!(restored_view.cap(&prefixes, 2, 4).depth, 2);

    let mut after_main = WorkerHarness::new();
    after_main.apply_events(&[
        store_event(group_store),
        main1,
        store_event(main2),
        removal_in(1, 2),
    ]);
    let after_view = after_main
        .index
        .groups()
        .get(after_main.worker)
        .expect("view");
    assert_eq!(after_view.retained_blocks(), 1);
    assert_eq!(after_main.state.counters.group_unplaced, 0);
}

#[test]
fn tokenful_window_before_clear_preserves_window_rule_and_discards_provisional_width() {
    let ch1 = content_hash(&TOKENS);
    let main0 = flat_group_event(&[1], &[ch1], 4, 0, Some("full_attention"));
    let mut sliding = flat_group_store(&[1], &[ch1], 8, 1, Some("sliding_window"));
    sliding.kv_cache_spec_sliding_window = Some(9);

    let mut same_batch = WorkerHarness::new();
    same_batch.apply_events(&[
        store_event(sliding.clone()),
        clear_event(None),
        main0.clone(),
    ]);
    let view = same_batch
        .index
        .groups()
        .get(same_batch.worker)
        .expect("view");
    assert_eq!(same_batch.state.block_of_record(), Some(4));
    assert_eq!(same_batch.state.record_before_clear, 0);
    assert!(same_batch.state.signal_meta.is_empty());
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.groups()[0].width, 8);
    assert_eq!(
        view.groups()[0].kind,
        GroupKind::SlidingWindow { window: 9 }
    );

    let hashes = [
        ch1,
        content_hash(&SECOND),
        content_hash(&[9; 4]),
        content_hash(&[13; 4]),
    ];
    let mut rest = flat_group_store(&[2, 3, 4], &hashes[1..], 4, 0, Some("full_attention"));
    rest.parent_block_hash = Some(1);
    same_batch.apply_events(&[flat_group_event(&[2], &[], 0, 1, None), store_event(rest)]);
    let prefixes = kv_index::request_prefix_hashes(&hashes.map(ContentHash));
    let cap = view.cap(&prefixes, 4, 4);
    assert_eq!(cap.depth, 2);
    assert_eq!(cap.by, Some(1));

    let mut zero_main = WorkerHarness::new();
    zero_main.apply_events(&[
        store_event(sliding.clone()),
        clear_event(None),
        flat_group_event(&[1], &[ch1], 0, 0, Some("full_attention")),
    ]);
    assert_eq!(zero_main.state.block_of_record(), None);
    assert_eq!(zero_main.state.record_before_clear, 0);

    let mut cross_batch = WorkerHarness::new();
    cross_batch.apply_events(&[store_event(sliding.clone())]);
    assert_eq!(cross_batch.state.block_of_record(), Some(8));
    cross_batch.apply_events(std::slice::from_ref(&main0));
    let cross_view = cross_batch
        .index
        .groups()
        .get(cross_batch.worker)
        .expect("view");
    assert_eq!(cross_batch.state.counters.sub_block_stores, 0);
    assert_eq!(cross_batch.index.current_size(), 1);
    assert_eq!(cross_batch.state.block_of_record(), Some(4));
    assert_eq!(cross_view.retained_blocks(), 1);
    assert_eq!(cross_view.groups()[0].width, 8);
    assert_eq!(
        cross_view.groups()[0].kind,
        GroupKind::SlidingWindow { window: 9 }
    );

    let mut merged = WorkerHarness::new();
    merged.apply_events(&[
        flat_group_event(&[1], &[ch1], 4, 1, Some("custom_attn")),
        store_event(sliding.clone()),
        flat_group_event(&[2], &[content_hash(&SECOND)], 2, 1, Some("custom_attn")),
        flat_group_event(&[3], &[content_hash(&THIRD)], 0, 1, None),
        flat_group_event(
            &[4],
            &[content_hash(&[7; 4])],
            16,
            64,
            Some("sliding_window"),
        ),
    ]);
    assert_eq!(merged.state.signal_meta.len(), 1);
    merged.apply_events(&[main0]);
    let merged_view = merged.index.groups().get(merged.worker).expect("view");
    assert_eq!(merged_view.groups().len(), 1);
    assert_eq!(merged_view.groups()[0].width, 8);
    assert_eq!(
        merged_view.groups()[0].kind,
        GroupKind::SlidingWindow { window: 9 }
    );

    let mut self_promoted = WorkerHarness::new();
    self_promoted.apply_events(&[
        store_event(sliding),
        clear_event(None),
        flat_group_event(&[1], &[ch1], 4, 1, Some("full_attention")),
    ]);
    let self_view = self_promoted
        .index
        .groups()
        .get(self_promoted.worker)
        .expect("view");
    assert!(self_view.groups().is_empty());
    assert_eq!(self_promoted.state.block_of_record(), Some(4));
}
