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
    assert_eq!(store_width(&group_flat), Some(16));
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
