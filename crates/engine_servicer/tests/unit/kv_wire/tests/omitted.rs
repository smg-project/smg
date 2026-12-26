use std::sync::Arc;

use kv_index::{
    compute_request_content_hashes, salt::namespaced_request_content_hashes, ApplyError,
    ChainBlockMap, ChainIndex, ContentHash, GroupViews, SequenceHash, StoredBlock, WorkerGroups,
};
use serde_json::{json, Value};
use smg_grpc_client::common_proto::{kv_cache_event, KvCacheTier};
use smg_worker::kv_events::apply::{apply_events, BlockIndex, HeldBlocks, WorkerIndexState};

use super::{
    batch_from, is_residency_agent_event, normalize, one, remove, remove_in, removed, store,
    stored, with, DropReason, Normalizer, OmittedBlocks, COPIES_CAP, OMITTED_BLOCKS_CAP,
};
use crate::kv_state::{LiveState, SnapshotChunks};

#[derive(Default)]
struct HeldMap(ChainBlockMap);

impl HeldBlocks for HeldMap {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.0.contains_key(hash)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.0.iter().map(|(hash, _)| hash).collect()
    }
}

struct ChainIndexer {
    chain: ChainIndex,
    groups: GroupViews,
}

impl ChainIndexer {
    fn new() -> Self {
        Self {
            chain: ChainIndex::with_max_workers(64),
            groups: GroupViews::new(),
        }
    }

    fn intern(&self, url: &str) -> u32 {
        self.chain.intern_worker(url).expect("worker slot")
    }

    fn depth(&self, worker: u32, tokens: &[u32]) -> u32 {
        let hashes: Vec<ContentHash> = compute_request_content_hashes(tokens, 4);
        self.chain
            .find_matches(&hashes, false)
            .scores
            .get(&worker)
            .copied()
            .unwrap_or(0)
    }

    fn namespaced_depth(
        &self,
        worker: u32,
        tokens: &[u32],
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> u32 {
        let hashes = namespaced_request_content_hashes(tokens, 4, lora_name, cache_salt);
        self.chain
            .find_matches(&hashes, false)
            .scores
            .get(&worker)
            .copied()
            .unwrap_or(0)
    }
}

impl BlockIndex for ChainIndexer {
    type Held = HeldMap;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut Self::Held,
    ) -> Result<(), ApplyError> {
        self.chain.apply_stored(worker, blocks, parent, &mut held.0)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut Self::Held) {
        self.chain.apply_removed(worker, hashes, &mut held.0);
    }

    fn apply_cleared(&self, worker: u32, held: &mut Self::Held) {
        self.chain.apply_cleared(worker, &mut held.0);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.groups.get_or_create(worker)
    }
}

fn wide_store(hashes: &[i64], parent: Option<i64>) -> Value {
    let mut tokens: Vec<u64> = Vec::with_capacity(hashes.len() * 4);
    for idx in 0..hashes.len() {
        let base = (idx as u64) * 4;
        tokens.extend([base + 1, base + 2, base + 3, (1u64 << 40) + base]);
    }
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

fn apply_normalized(
    normalizer: &mut Normalizer,
    batches: Vec<Value>,
    indexer: &ChainIndexer,
    worker: u32,
    wb: &mut WorkerIndexState<HeldMap>,
) -> usize {
    let mut event_id = 0;
    let mut forwarded = 0;
    for (seq, value) in batches.into_iter().enumerate() {
        let batch = normalize(normalizer, value, seq as u64, &mut event_id);
        forwarded += batch.events.len();
        apply_events(&batch.events, worker, indexer, wb);
    }
    forwarded
}

#[test]
fn dropped_wide_parent_drops_narrow_descendants_and_never_reroots_in_chain_index() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let forwarded = apply_normalized(
        &mut normalizer,
        vec![
            one(vec![
                wide_store(&[10, 11], None),
                store(&[12], Some(11), &[101, 102, 103, 104]),
            ]),
            one(vec![
                store(&[13], Some(12), &[201, 202, 203, 204]),
                store(&[14], Some(10), &[301, 302, 303, 304]),
            ]),
        ],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(forwarded, 0, "no descendant of a dropped block may forward");
    assert_eq!(indexer.chain.current_size(), 0);
    assert_eq!(indexer.depth(w1, &[101, 102, 103, 104]), 0);
    assert_eq!(indexer.depth(w1, &[201, 202, 203, 204]), 0);
    assert_eq!(indexer.depth(w1, &[301, 302, 303, 304]), 0);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 3);
    assert_eq!(DropReason::DroppedParent.as_str(), "dropped_parent");
}

#[test]
fn dropped_unaligned_placeholder_self_referencing_and_malformed_size_drop_children() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let forwarded = apply_normalized(
        &mut normalizer,
        vec![one(vec![
            store(&[20], None, &[1, 2, 3]),
            store(&[21], None, &[]),
            store(&[22], Some(22), &[1, 2, 3, 4]),
            with(
                store(&[23], None, &[1, 2, 3, 4]),
                "block_size",
                json!("bad"),
            ),
            store(&[30], Some(20), &[11, 12, 13, 14]),
            store(&[31], Some(21), &[21, 22, 23, 24]),
            store(&[32], Some(22), &[31, 32, 33, 34]),
            store(&[33], Some(23), &[41, 42, 43, 44]),
        ])],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(forwarded, 0);
    assert_eq!(indexer.chain.current_size(), 0);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::UnalignedBlocks), 1);
    assert_eq!(normalizer.counts().dropped(DropReason::Placeholder), 1);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::SelfReferencingHashes),
        1
    );
    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 1);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 4);
}

#[test]
fn cold_start_unknown_parent_is_declined_by_chain_index() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let forwarded = apply_normalized(
        &mut normalizer,
        vec![one(vec![
            store(&[50], Some(999), &[1, 2, 3, 4]),
            store(&[51], Some(50), &[5, 6, 7, 8]),
        ])],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(forwarded, 2);
    assert_eq!(indexer.chain.current_size(), 0);
    assert_eq!(indexer.depth(w1, &[1, 2, 3, 4, 5, 6, 7, 8]), 0);
    assert_eq!(wb.counters.parentless_stores, 2);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 0);
}

#[test]
fn valid_restore_of_dropped_hash_clears_omitted_state() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let forwarded = apply_normalized(
        &mut normalizer,
        vec![
            one(vec![
                wide_store(&[70], None),
                store(&[71], Some(70), &[5, 6, 7, 8]),
            ]),
            one(vec![
                store(&[70], None, &[1, 2, 3, 4]),
                store(&[72], Some(70), &[9, 10, 11, 12]),
                store(&[73], Some(71), &[13, 14, 15, 16]),
            ]),
        ],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(forwarded, 2);
    assert_eq!(indexer.chain.current_size(), 2);
    assert_eq!(indexer.depth(w1, &[1, 2, 3, 4, 9, 10, 11, 12]), 2);
    assert_eq!(indexer.depth(w1, &[13, 14, 15, 16]), 0);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 2);
}

#[test]
fn all_blocks_cleared_resets_omitted_state_per_rank_and_block_removed_keeps_it() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    let b0 = normalize(
        &mut normalizer,
        json!([1700000000.0, [
            wide_store(&[90], None),
            {"type": "BlockRemoved", "block_hashes": [90], "medium": "GPU", "group_idx": 0},
            store(&[91], Some(90), &[1, 2, 3, 4]),
        ], 0]),
        0,
        &mut event_id,
    );
    assert_eq!(
        b0.events.len(),
        1,
        "only BlockRemoved forwards before clear"
    );

    let b1 = normalize(
        &mut normalizer,
        json!([1700000001.0, [wide_store(&[90], None)], 1]),
        1,
        &mut event_id,
    );
    assert!(b1.events.is_empty());

    let b2 = normalize(
        &mut normalizer,
        json!([1700000002.0, [
            {"type": "AllBlocksCleared"},
            store(&[92], Some(90), &[5, 6, 7, 8]),
        ], 0]),
        2,
        &mut event_id,
    );
    assert_eq!(
        b2.events.len(),
        2,
        "clear on rank 0 lets post-clear store pass"
    );

    let b3 = normalize(
        &mut normalizer,
        json!([1700000003.0, [
            {"type": "AllBlocksCleared", "ownership": "kvcr"},
            store(&[93], Some(90), &[9, 10, 11, 12]),
        ], 1]),
        3,
        &mut event_id,
    );
    assert!(
        b3.events.is_empty(),
        "rank 0 clear and kvcr clear must not clear rank 1 omitted hashes"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 2);
}

#[test]
fn live_blocks_non_local_foreign_non_main_other_tier_and_other_rank_do_not_poison_omitted() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    let b0 = normalize(
        &mut normalizer,
        one(vec![
            store(&[80], None, &[1, 2, 3, 4]),
            wide_store(&[80, 81], None),
            with(wide_store(&[82], None), "locality", json!("REMOTE")),
            with(wide_store(&[83], None), "ownership", json!("kvcr")),
            with(wide_store(&[84], None), "medium", json!("MARS")),
            with(
                with(wide_store(&[85], None), "group_idx", json!(1)),
                "kv_cache_spec_kind",
                json!("sliding_window"),
            ),
            with(
                with(store(&[86], None, &[]), "block_size", json!(0)),
                "medium",
                json!("CPU"),
            ),
            wide_store(&[87], None),
        ]),
        0,
        &mut event_id,
    );
    assert_eq!(b0.events.len(), 1);

    let b1 = normalize(
        &mut normalizer,
        one(vec![
            store(&[180], Some(80), &[5, 6, 7, 8]),
            store(&[181], Some(81), &[9, 10, 11, 12]),
            store(&[182], Some(82), &[13, 14, 15, 16]),
            store(&[183], Some(83), &[17, 18, 19, 20]),
            store(&[184], Some(84), &[21, 22, 23, 24]),
            store(&[185], Some(85), &[25, 26, 27, 28]),
            store(&[186], Some(86), &[29, 30, 31, 32]),
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(
        b1.events.len(),
        6,
        "only hash 81 (unlive on GPU) is omitted; live 80 and isolated events pass"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);

    let rank1 = normalize(
        &mut normalizer,
        json!([
            1700000002.0,
            [store(&[187], Some(87), &[33, 34, 35, 36])],
            1
        ]),
        2,
        &mut event_id,
    );
    assert_eq!(
        rank1.events.len(),
        1,
        "rank 0 omitted hash does not affect rank 1"
    );

    let kvcr_malformed = batch_from(one(vec![with(
        wide_store(&[88], None),
        "ownership",
        json!("kvcr"),
    )]));
    assert!(is_residency_agent_event(&kvcr_malformed.events[0]));
    let engine_malformed = batch_from(one(vec![wide_store(&[88], None)]));
    assert!(!is_residency_agent_event(&engine_malformed.events[0]));
}

#[test]
fn window_only_rank_forwards_child_of_dropped_window_block_for_worker_decline() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let window_wide = with(
        with(wide_store(&[40], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let window_child = with(
        with(store(&[41], Some(40), &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let forwarded = apply_normalized(
        &mut normalizer,
        vec![one(vec![window_wide, window_child])],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(forwarded, 1);
    assert_eq!(indexer.chain.current_size(), 0);
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 0);
}

#[test]
fn omitted_blocks_evicts_lru_and_bounds_queue_under_churn() {
    let mut omitted = OmittedBlocks::default();
    for hash in [1, 2, 3] {
        omitted.insert(hash, 3);
    }
    assert!(omitted.contains_and_touch(1, 3));
    omitted.insert(4, 3);
    assert_eq!(omitted.entries.len(), 3);
    assert!(
        omitted.contains_and_touch(1, 3),
        "touched entry stays resident"
    );
    assert!(!omitted.contains_and_touch(2, 3), "LRU entry 2 was evicted");
    assert!(omitted.contains_and_touch(3, 3));
    assert!(omitted.contains_and_touch(4, 3));

    for i in 0..50 {
        omitted.insert(100 + i, 3);
        omitted.remove(100 + i);
        assert!(omitted.entries.len() <= 3);
        assert!(omitted.order.len() <= 6);
    }

    let mut zero = OmittedBlocks::default();
    zero.insert(1, 0);
    assert!(zero.entries.is_empty());
}

#[test]
fn normalizer_omitted_state_evicts_past_cap_and_stays_bounded_at_default_cap() {
    let mut small = Normalizer::new();
    small.omitted_cap = Some(3);
    let mut event_id = 0;
    let b0 = normalize(
        &mut small,
        one(vec![
            wide_store(&[1, 2, 3, 4], None),
            store(&[11], Some(1), &[1, 2, 3, 4]),
            store(&[12], Some(2), &[5, 6, 7, 8]),
        ]),
        0,
        &mut event_id,
    );
    assert_eq!(
        b0.events.len(),
        1,
        "hash 1 was evicted; hash 2 stays omitted"
    );
    assert_eq!(small.counts().dropped(DropReason::DroppedParent), 1);

    let mut bounded = Normalizer::new();
    let over_cap: Vec<i64> = (1..=(OMITTED_BLOCKS_CAP as i64 + 64)).collect();
    normalize(
        &mut bounded,
        one(vec![json!({
            "type": "BlockStored",
            "block_hashes": over_cap,
            "parent_block_hash": null,
            "token_ids": "bad",
            "block_size": 4,
            "medium": "GPU",
        })]),
        0,
        &mut event_id,
    );
    let tier = &bounded.ranks[&0].tiers[&(KvCacheTier::Device as i32)];
    assert_eq!(tier.omitted.entries.len(), OMITTED_BLOCKS_CAP);
    assert!(tier.omitted.order.len() <= OMITTED_BLOCKS_CAP * 2);

    let b_evicted = normalize(
        &mut bounded,
        one(vec![store(&[999_999], Some(1), &[1, 2, 3, 4])]),
        1,
        &mut event_id,
    );
    assert_eq!(
        b_evicted.events.len(),
        1,
        "oldest hash 1 was evicted at cap"
    );

    let b_retained = normalize(
        &mut bounded,
        one(vec![store(
            &[999_998],
            Some(OMITTED_BLOCKS_CAP as i64 + 64),
            &[5, 6, 7, 8],
        )]),
        2,
        &mut event_id,
    );
    assert!(
        b_retained.events.is_empty(),
        "newest hash stays omitted at cap"
    );
}

#[test]
fn restoring_suppressed_child_reconciles_first_removal_without_rerooting() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let b0 = normalize(
        &mut normalizer,
        one(vec![
            wide_store(&[10], None),
            store(&[11], Some(10), &[5, 6, 7, 8]),
        ]),
        0,
        &mut event_id,
    );
    assert!(b0.events.is_empty());
    apply_events(&b0.events, w1, &indexer, &mut wb);

    let b1 = normalize(
        &mut normalizer,
        one(vec![
            store(&[10, 11], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            remove(&[11]),
            store(&[12], Some(11), &[9, 10, 11, 12]),
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(b1.events.len(), 2, "first removal of 11 is reconciled");
    assert_eq!(
        normalizer.counts().dropped(DropReason::DroppedParent),
        1,
        "swallowed removal does not count as dropped_parent"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 1);
    assert_eq!(DropReason::SuppressedCopy.as_str(), "suppressed_copy");
    apply_events(&b1.events, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(
        indexer.depth(w1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        3
    );
    assert!(wb.blocks.contains_key(SequenceHash::from(11i64)));

    let b2 = normalize(&mut normalizer, one(vec![remove(&[11])]), 2, &mut event_id);
    assert_eq!(b2.events.len(), 1, "second removal of 11 forwards");
    apply_events(&b2.events, w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash::from(11i64)));

    let b3 = normalize(
        &mut normalizer,
        one(vec![
            wide_store(&[20], None),
            store(&[21], Some(20), &[25, 26, 27, 28]),
            store(&[29], None, &[29, 30, 31, 32]),
            store(&[20, 21], None, &[21, 22, 23, 24, 25, 26, 27, 28]),
            remove(&[21, 29]),
        ]),
        3,
        &mut event_id,
    );
    assert_eq!(b3.events.len(), 3);
    assert_eq!(removed(&b3.events[2]).block_hashes, vec![29]);
    apply_events(&b3.events, w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(21i64)));
    assert!(!wb.blocks.contains_key(SequenceHash::from(29i64)));

    let b4 = normalize(
        &mut normalizer,
        one(vec![
            wide_store(&[30], None),
            store(&[31], Some(30), &[35, 36, 37, 38]),
            remove(&[31]),
            store(&[30, 31], None, &[31, 32, 33, 34, 35, 36, 37, 38]),
            remove(&[31]),
        ]),
        4,
        &mut event_id,
    );
    apply_events(&b4.events, w1, &indexer, &mut wb);
    assert!(
        !wb.blocks.contains_key(SequenceHash::from(31i64)),
        "removal before restore consumed the suppressed copy"
    );
}

#[test]
fn malformed_main_store_does_not_teach_group_before_window_store() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let window_h = with(
        with(store(&[400], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let forwarded = apply_normalized(
        &mut normalizer,
        vec![
            one(vec![window_h, wide_store(&[400], None)]),
            one(vec![store(&[401], Some(400), &[5, 6, 7, 8])]),
        ],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(
        forwarded, 2,
        "window store stays window-only while malformed main store is rejected; switching batch forwards 401 for the worker to decline"
    );
    assert_eq!(indexer.chain.current_size(), 0);
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.main_signal_dropped, 1);
    assert_eq!(normalizer.counts().window_only_stores, 1);
    assert_eq!(normalizer.counts().group_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 0);

    let mut isolated = Normalizer::new();
    let mut event_id = 0;
    let b = normalize(
        &mut isolated,
        one(vec![
            with(wide_store(&[410], None), "ownership", json!("kvcr")),
            with(wide_store(&[411], None), "locality", json!("REMOTE")),
            with(wide_store(&[412], None), "medium", json!("MARS")),
            with(
                with(store(&[413], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
                "kv_cache_spec_kind",
                json!("sliding_window"),
            ),
        ]),
        0,
        &mut event_id,
    );
    assert_eq!(b.events.len(), 1);
    assert_eq!(isolated.counts().window_only_stores, 1);
    assert_eq!(isolated.counts().group_stores, 0);
}

#[test]
fn nameless_non_main_store_neither_records_nor_restores_omitted() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let nameless_wide = with(
        with(wide_store(&[500], None), "group_idx", json!(null)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let nameless_valid = with(
        with(store(&[510], None, &[1, 2, 3, 4]), "group_idx", json!(null)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    apply_normalized(
        &mut normalizer,
        vec![
            one(vec![nameless_wide, store(&[501], Some(500), &[1, 2, 3, 4])]),
            one(vec![
                wide_store(&[510], None),
                nameless_valid,
                store(&[511], Some(510), &[9, 10, 11, 12]),
            ]),
        ],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(indexer.depth(w1, &[1, 2, 3, 4]), 0);
    assert_eq!(indexer.depth(w1, &[9, 10, 11, 12]), 0);
    assert_eq!(wb.counters.group_nameless, 1);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        0
    );
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
}

#[test]
fn live_parent_on_other_indexed_tier_overrides_omission_while_disk_does_not() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    apply_normalized(
        &mut normalizer,
        vec![
            one(vec![
                wide_store(&[600], None),
                with(
                    store(&[600], None, &[1, 2, 3, 4]),
                    "medium",
                    json!("CPU_PINNED"),
                ),
                store(&[601], Some(600), &[5, 6, 7, 8]),
            ]),
            one(vec![
                with(wide_store(&[610], None), "medium", json!("CPU_PINNED")),
                store(&[610], None, &[11, 12, 13, 14]),
                with(
                    store(&[611], Some(610), &[15, 16, 17, 18]),
                    "medium",
                    json!("CPU_PINNED"),
                ),
            ]),
            one(vec![
                wide_store(&[620], None),
                with(
                    store(&[620], None, &[21, 22, 23, 24]),
                    "medium",
                    json!("DISK"),
                ),
                store(&[621], Some(620), &[25, 26, 27, 28]),
            ]),
        ],
        &indexer,
        w1,
        &mut wb,
    );

    assert_eq!(indexer.depth(w1, &[1, 2, 3, 4, 5, 6, 7, 8]), 2);
    assert_eq!(indexer.depth(w1, &[11, 12, 13, 14, 15, 16, 17, 18]), 2);
    assert_eq!(indexer.depth(w1, &[25, 26, 27, 28]), 0);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
}

#[test]
fn cpu_offload_placeholder_leaves_omitted_set_empty() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    let b0 = normalize(
        &mut normalizer,
        one(vec![with(
            with(store(&[700, 701], None, &[]), "block_size", json!(0)),
            "medium",
            json!("CPU"),
        )]),
        0,
        &mut event_id,
    );
    assert!(b0.events.is_empty());
    assert_eq!(normalizer.counts().dropped(DropReason::Placeholder), 1);
    let host_omitted = normalizer
        .ranks
        .get(&0)
        .and_then(|state| state.tiers.get(&(KvCacheTier::Host as i32)))
        .map_or(0, |tier| tier.omitted.entries.len());
    assert_eq!(host_omitted, 0);

    let b1 = normalize(
        &mut normalizer,
        one(vec![with(
            store(&[702], Some(700), &[1, 2, 3, 4]),
            "medium",
            json!("CPU_PINNED"),
        )]),
        1,
        &mut event_id,
    );
    assert_eq!(b1.events.len(), 1);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 0);
}

#[test]
fn window_only_state_is_isolated_from_main_accounting_on_rank_switch() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();

    let host_window = with(
        with(
            with(
                store(&[800], None, &[1, 2, 3, 4]),
                "medium",
                json!("CPU_PINNED"),
            ),
            "group_idx",
            json!(1),
        ),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    apply_normalized(
        &mut normalizer,
        vec![
            one(vec![host_window]),
            one(vec![
                wide_store(&[800], None),
                store(&[801], Some(800), &[5, 6, 7, 8]),
            ]),
            one(vec![
                wide_store(&[802], None),
                store(&[803], Some(802), &[9, 10, 11, 12]),
            ]),
        ],
        &indexer,
        w1,
        &mut wb,
    );
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);

    let mut norm2 = Normalizer::new();
    let idx2 = ChainIndexer::new();
    let w2 = idx2.intern("http://w2:8000");
    let mut wb2 = WorkerIndexState::default();

    let window_wide = with(
        with(wide_store(&[810], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    apply_normalized(
        &mut norm2,
        vec![
            one(vec![window_wide]),
            one(vec![
                store(&[810], None, &[1, 2, 3, 4]),
                with(remove(&[810]), "group_idx", json!(1)),
                remove(&[810]),
            ]),
        ],
        &idx2,
        w2,
        &mut wb2,
    );
    assert!(
        !wb2.blocks.contains_key(SequenceHash::from(810i64)),
        "suppressed window copy must not swallow main removal after rank switches"
    );
}

#[test]
fn group_learned_from_malformed_store_suppresses_non_main_and_protects_main() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let malformed_g1 = with(
        with(
            with(wide_store(&[820], None), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        ),
        "kv_cache_spec_sliding_window",
        json!(128),
    );
    let kindless_g1 = with(
        with(store(&[820], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let b0 = normalize(
        &mut normalizer,
        one(vec![
            store(&[820], None, &[1, 2, 3, 4]),
            malformed_g1,
            kindless_g1,
            with(remove(&[820]), "group_idx", json!(1)),
        ]),
        0,
        &mut event_id,
    );
    apply_events(&b0.events, w1, &indexer, &mut wb);
    live.apply(&b0);

    assert_eq!(b0.events.len(), 1);
    assert_eq!(
        normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup),
        2
    );
    assert!(
        wb.blocks.contains_key(SequenceHash::from(820i64)),
        "group-1 removal must not evict genuine main block"
    );
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 820), 1);

    let malformed_g2 = with(
        with(wide_store(&[825], None), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let b1 = normalize(
        &mut normalizer,
        one(vec![
            store(&[825], None, &[5, 6, 7, 8]),
            malformed_g2,
            with(remove(&[825]), "group_idx", json!(2)),
        ]),
        1,
        &mut event_id,
    );
    apply_events(&b1.events, w1, &indexer, &mut wb);
    live.apply(&b1);

    assert!(
        wb.blocks.contains_key(SequenceHash::from(825i64)),
        "unannounced group-2 removal must not evict genuine main block"
    );
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 825), 1);
}

#[test]
fn nameless_non_main_placeholder_is_dropped_and_does_not_resurrect_snapshot() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let nameless_placeholder = with(
        with(store(&[830], None, &[]), "group_idx", Value::Null),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let nameless_tokenful = with(
        with(store(&[831], None, &[1, 2, 3, 4]), "group_idx", Value::Null),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let b0 = normalize(
        &mut normalizer,
        one(vec![
            store(&[830], None, &[1, 2, 3, 4]),
            nameless_placeholder,
            nameless_tokenful,
            remove(&[830]),
        ]),
        0,
        &mut event_id,
    );
    apply_events(&b0.events, w1, &indexer, &mut wb);
    live.apply(&b0);

    assert_eq!(b0.events.len(), 3);
    assert_eq!(normalizer.counts().group_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::Placeholder), 1);
    assert_eq!(wb.counters.group_nameless, 1);
    assert_eq!(
        DropReason::NonMainAttentionGroup.as_str(),
        "non_main_attention_group"
    );
    assert!(!wb.blocks.contains_key(SequenceHash::from(830i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 830), 0);
    assert_eq!(live.blocks(), 0);
}

#[test]
fn late_non_main_group_discovery_reconciles_previously_forwarded_copies() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let kindless_g1 = with(
        with(store(&[840], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let malformed_g1 = with(
        with(wide_store(&[841], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [
        one(vec![kindless_g1]),
        one(vec![malformed_g1]),
        one(vec![with(remove(&[840]), "group_idx", json!(1))]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, seq as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert!(!normalizer.ranks[&0].tiers[&(KvCacheTier::Device as i32)]
        .copies
        .contains_key(&840));
    assert!(!wb.blocks.contains_key(SequenceHash::from(840i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 840), 0);

    let kindless_g2 = with(
        with(store(&[846], None, &[5, 6, 7, 8]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let valid_g2 = with(
        with(store(&[847], None, &[9, 10, 11, 12]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [
        one(vec![store(&[845], None, &[1, 2, 3, 4]), kindless_g2]),
        one(vec![valid_g2]),
        one(vec![with(remove(&[846]), "group_idx", json!(2))]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, (seq + 3) as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert!(!normalizer.ranks[&0].tiers[&(KvCacheTier::Device as i32)]
        .copies
        .contains_key(&846));
    assert!(!wb.blocks.contains_key(SequenceHash::from(846i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 846), 0);
    assert!(wb.blocks.contains_key(SequenceHash::from(845i64)));
}

#[test]
fn cross_tier_parent_inherits_cache_salt_and_lora_name() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let host_parent = with(
        with(
            with(
                store(&[850], None, &[1, 2, 3, 4]),
                "medium",
                json!("CPU_PINNED"),
            ),
            "cache_salt",
            json!("tenant-a"),
        ),
        "lora_name",
        json!("adapter-a"),
    );
    let b0 = normalize(
        &mut normalizer,
        one(vec![
            wide_store(&[850], None),
            host_parent,
            store(&[851], Some(850), &[5, 6, 7, 8]),
        ]),
        0,
        &mut event_id,
    );
    assert_eq!(b0.events.len(), 2);
    let gpu_child = stored(&b0.events[1]);
    assert_eq!(gpu_child.cache_salt.as_deref(), Some("tenant-a"));
    assert_eq!(gpu_child.lora_name.as_deref(), Some("adapter-a"));
    apply_events(&b0.events, w1, &indexer, &mut wb);
    assert_eq!(
        indexer.namespaced_depth(
            w1,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            Some("adapter-a"),
            Some("tenant-a"),
        ),
        2
    );

    let b1 = normalize(
        &mut normalizer,
        one(vec![
            with(
                store(&[852], None, &[11, 12, 13, 14]),
                "cache_salt",
                json!("tenant-b"),
            ),
            with(
                store(&[853], Some(852), &[15, 16, 17, 18]),
                "medium",
                json!("CPU_PINNED"),
            ),
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(
        stored(&b1.events[1]).cache_salt.as_deref(),
        Some("tenant-b")
    );

    let b2 = normalize(
        &mut normalizer,
        one(vec![
            with(
                with(
                    store(&[854], None, &[21, 22, 23, 24]),
                    "medium",
                    json!("DISK"),
                ),
                "cache_salt",
                json!("tenant-c"),
            ),
            store(&[855], Some(854), &[25, 26, 27, 28]),
        ]),
        2,
        &mut event_id,
    );
    assert_eq!(stored(&b2.events[1]).cache_salt, None);
}

#[test]
fn combined_forwarded_and_suppressed_copies_respect_copies_cap() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let mut events = vec![
        wide_store(&[860], None),
        store(&[861], Some(860), &[5, 6, 7, 8]),
    ];
    for _ in 0..COPIES_CAP {
        events.push(store(&[860, 861], None, &[1, 2, 3, 4, 5, 6, 7, 8]));
    }
    for _ in 0..COPIES_CAP {
        events.push(remove(&[861]));
    }
    let b0 = normalize(&mut normalizer, one(events), 0, &mut event_id);
    apply_events(&b0.events, w1, &indexer, &mut wb);
    let forwarded_removals = b0
        .events
        .iter()
        .filter(|e| matches!(e.data, Some(kv_cache_event::Data::Removed(_))))
        .count();
    assert_eq!(forwarded_removals, COPIES_CAP as usize);
    assert!(!wb.blocks.contains_key(SequenceHash::from(861i64)));

    let mut events_b = Vec::new();
    for _ in 0..COPIES_CAP {
        events_b.push(store(&[862], None, &[1, 2, 3, 4]));
    }
    events_b.push(wide_store(&[862], None));
    for _ in 0..COPIES_CAP {
        events_b.push(remove(&[862]));
    }
    let b1 = normalize(&mut normalizer, one(events_b), 1, &mut event_id);
    apply_events(&b1.events, w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash::from(862i64)));

    let mut events_c = Vec::new();
    for _ in 1..COPIES_CAP {
        events_c.push(store(&[863], None, &[1, 2, 3, 4]));
    }
    events_c.push(wide_store(&[863], None));
    for _ in 0..COPIES_CAP {
        events_c.push(remove(&[863]));
    }
    let b2 = normalize(&mut normalizer, one(events_c), 2, &mut event_id);
    apply_events(&b2.events, w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash::from(863i64)));
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 1);
}

#[test]
fn malformed_and_unaligned_stores_of_live_hash_reconcile_removal_without_rerooting() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let cases = [
        (
            870i64,
            872i64,
            [1u32, 2, 3, 4, 5, 6, 7, 8],
            wide_store(&[870, 871], None),
        ),
        (
            880,
            882,
            [11, 12, 13, 14, 15, 16, 17, 18],
            store(&[880, 881], None, &[1, 2, 3]),
        ),
        (
            890,
            892,
            [21, 22, 23, 24, 25, 26, 27, 28],
            with(
                store(&[890, 891], None, &[1, 2, 3, 4]),
                "block_size",
                json!(0),
            ),
        ),
    ];
    for (seq, (root, child, toks, bad)) in cases.into_iter().enumerate() {
        let b = normalize(
            &mut normalizer,
            one(vec![
                store(&[root], None, &toks[..4]),
                bad,
                remove(&[root]),
                store(&[child], Some(root), &toks[4..]),
            ]),
            (seq * 2) as u64,
            &mut event_id,
        );
        assert_eq!(b.events.len(), 2, "first removal of {root} is swallowed");
        apply_events(&b.events, w1, &indexer, &mut wb);
        assert!(wb.blocks.contains_key(SequenceHash::from(root)));
        assert_eq!(indexer.depth(w1, &toks), 2);

        let b_evict = normalize(
            &mut normalizer,
            one(vec![remove(&[root])]),
            (seq * 2 + 1) as u64,
            &mut event_id,
        );
        assert_eq!(b_evict.events.len(), 1);
        apply_events(&b_evict.events, w1, &indexer, &mut wb);
        assert!(!wb.blocks.contains_key(SequenceHash::from(root)));
    }
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 3);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 0);
}

#[test]
fn mixed_group_removal_splits_unknown_main_and_group_evictions() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let kindless_g2 = with(
        with(store(&[901], None, &[5, 6, 7, 8]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let valid_g2 = with(
        with(store(&[902], None, &[9, 10, 11, 12]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [
        one(vec![store(&[900], None, &[1, 2, 3, 4]), kindless_g2]),
        one(vec![valid_g2]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, seq as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 901), 1);
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 2, 902), 1);

    let id_before_split = event_id;
    let b2 = normalize(
        &mut normalizer,
        one(vec![with(remove(&[901, 902]), "group_idx", json!(2))]),
        2,
        &mut event_id,
    );
    assert_eq!(b2.events.len(), 2, "mixed removal must split by lane");
    assert_eq!(b2.events[0].event_id, id_before_split + 1);
    assert_eq!(b2.events[1].event_id, b2.events[0].event_id);
    assert_eq!(event_id, id_before_split + 1);
    let main_rem = removed(&b2.events[0]);
    let group_rem = removed(&b2.events[1]);
    assert_eq!(main_rem.block_hashes, vec![901]);
    assert_eq!(main_rem.group_idx, None);
    assert_eq!(group_rem.block_hashes, vec![902]);
    assert_eq!(group_rem.group_idx, Some(2));
    assert_eq!(normalizer.counts().group_removals, 1);

    apply_events(&b2.events, w1, &indexer, &mut wb);
    live.apply(&b2);
    assert!(!wb.blocks.contains_key(SequenceHash::from(901i64)));
    assert!(wb.blocks.contains_key(SequenceHash::from(900i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 901), 0);
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 2, 902), 0);
    assert_eq!(indexer.groups.retained_blocks(), 0);

    let b3 = normalize(&mut normalizer, one(vec![remove(&[900])]), 3, &mut event_id);
    assert_eq!(b3.events.len(), 1);
    assert_eq!(b3.events[0].event_id, b2.events[0].event_id + 1);
    assert_eq!(event_id, b2.events[0].event_id + 1);

    let mut win_norm = Normalizer::new();
    let mut win_live = LiveState::new();
    let mut win_event_id = 0;
    let kindless_g1 = with(
        with(store(&[903], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let window_g1 = with(
        with(store(&[904], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [one(vec![kindless_g1]), one(vec![window_g1])]
        .into_iter()
        .enumerate()
    {
        let b = normalize(&mut win_norm, batch_val, seq as u64, &mut win_event_id);
        win_live.apply(&b);
    }
    let win_id_before_split = win_event_id;
    let b_win = normalize(
        &mut win_norm,
        one(vec![with(remove(&[903, 904]), "group_idx", json!(1))]),
        2,
        &mut win_event_id,
    );
    assert_eq!(b_win.events.len(), 2);
    assert_eq!(b_win.events[0].event_id, win_id_before_split + 1);
    assert_eq!(b_win.events[1].event_id, b_win.events[0].event_id);
    assert_eq!(win_event_id, win_id_before_split + 1);
    assert_eq!(removed(&b_win.events[0]).block_hashes, vec![903]);
    assert_eq!(removed(&b_win.events[0]).group_idx, None);
    assert_eq!(removed(&b_win.events[1]).block_hashes, vec![904]);
    assert_eq!(removed(&b_win.events[1]).group_idx, Some(1));
    win_live.apply(&b_win);
    assert_eq!(win_live.copies(Some(0), KvCacheTier::Device, 903), 0);
    assert_eq!(
        win_live.group_copies(Some(0), KvCacheTier::Device, 1, 904),
        0
    );
}

#[test]
fn learned_main_group_keeps_kindless_store_untyped_and_indexes_child() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let malformed_g1 = with(
        with(wide_store(&[940], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let kindless_w = with(
        with(store(&[941], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let malformed_g0 = with(
        with(wide_store(&[942], None), "group_idx", json!(0)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let kindless_p = with(
        with(store(&[943], None, &[5, 6, 7, 8]), "group_idx", json!(0)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let typed_c = store(&[944], Some(943), &[9, 10, 11, 12]);

    let batches = [
        one(vec![malformed_g1]),
        one(vec![kindless_w]),
        one(vec![malformed_g0]),
        one(vec![kindless_p]),
        one(vec![typed_c]),
    ];
    let mut out = Vec::new();
    for (seq, batch_val) in batches.into_iter().enumerate() {
        let b = normalize(&mut normalizer, batch_val, seq as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        out.push(b);
    }

    assert!(
        out[1].events.is_empty(),
        "kindless store on suppressed non-main group stays dropped until advertised"
    );
    assert_eq!(stored(&out[3].events[0]).kv_cache_spec_kind, None);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert!(wb.blocks.contains_key(SequenceHash::from(943i64)));
    assert!(wb.blocks.contains_key(SequenceHash::from(944i64)));
    assert_eq!(indexer.depth(w1, &[5, 6, 7, 8, 9, 10, 11, 12]), 2);
}

#[test]
fn late_group_snapshot_replay_preserves_main_lane_placement() {
    let mut normalizer = Normalizer::new();
    let indexer1 = ChainIndexer::new();
    let w1 = indexer1.intern("http://w1:8000");
    let mut wb1 = WorkerIndexState::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let kindless_g2 = with(
        with(store(&[951], None, &[5, 6, 7, 8]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let valid_g2 = with(
        with(store(&[952], None, &[9, 10, 11, 12]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [
        one(vec![store(&[950], None, &[1, 2, 3, 4]), kindless_g2]),
        one(vec![valid_g2]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, seq as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer1, &mut wb1);
        live.apply(&b);
    }

    let indexer2 = ChainIndexer::new();
    let w2 = indexer2.intern("http://w2:8000");
    let mut wb2 = WorkerIndexState::default();
    for chunk in SnapshotChunks::at(live.snapshot(), 1, 1.0, 0) {
        apply_events(&chunk.events, w2, &indexer2, &mut wb2);
    }
    assert!(
        wb2.blocks.contains_key(SequenceHash::from(951i64)),
        "snapshot must replay 951 onto main lane"
    );

    let indexer3 = ChainIndexer::new();
    let w3 = indexer3.intern("http://w3:8000");
    let mut wb3 = WorkerIndexState::default();
    let mut copy = live.begin_snapshot();
    loop {
        let (done, _retired) = live.copy_snapshot(&mut copy, 1);
        if done {
            break;
        }
    }
    for chunk in SnapshotChunks::at(copy.finish(), 1, 1.0, 0) {
        apply_events(&chunk.events, w3, &indexer3, &mut wb3);
    }
    assert!(wb3.blocks.contains_key(SequenceHash::from(951i64)));

    let b2 = normalize(
        &mut normalizer,
        one(vec![store(&[951], None, &[5, 6, 7, 8])]),
        2,
        &mut event_id,
    );
    let b3 = normalize(
        &mut normalizer,
        one(vec![with(remove(&[951]), "group_idx", json!(2))]),
        3,
        &mut event_id,
    );
    for b in [&b2, &b3] {
        apply_events(&b.events, w1, &indexer1, &mut wb1);
        apply_events(&b.events, w2, &indexer2, &mut wb2);
        apply_events(&b.events, w3, &indexer3, &mut wb3);
        live.apply(b);
    }
    assert!(wb1.blocks.contains_key(SequenceHash::from(951i64)));
    assert!(
        wb2.blocks.contains_key(SequenceHash::from(951i64)),
        "group-2 removal must not evict genuine main copy after snapshot replay"
    );
    assert!(wb3.blocks.contains_key(SequenceHash::from(951i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 951), 1);

    let b4 = normalize(&mut normalizer, one(vec![remove(&[951])]), 4, &mut event_id);
    apply_events(&b4.events, w1, &indexer1, &mut wb1);
    apply_events(&b4.events, w2, &indexer2, &mut wb2);
    apply_events(&b4.events, w3, &indexer3, &mut wb3);
    live.apply(&b4);
    assert!(!wb1.blocks.contains_key(SequenceHash::from(951i64)));
    assert!(!wb2.blocks.contains_key(SequenceHash::from(951i64)));
    assert!(!wb3.blocks.contains_key(SequenceHash::from(951i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 951), 0);
}

#[test]
fn unknown_group_drop_does_not_record_omission_or_swallow_main_removal() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let malformed_g1 = with(
        with(wide_store(&[960], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let learn_g1 = with(
        with(store(&[961], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [
        one(vec![store(&[960], None, &[1, 2, 3, 4]), malformed_g1]),
        one(vec![learn_g1]),
        one(vec![
            with(remove(&[960]), "group_idx", json!(1)),
            remove(&[960]),
        ]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, seq as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(960i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 960), 0);

    let malformed_g3 = with(
        with(wide_store(&[975], None), "group_idx", json!(3)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let child_g3 = with(
        with(
            store(&[976], Some(975), &[5, 6, 7, 8]),
            "group_idx",
            json!(3),
        ),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let b3 = normalize(
        &mut normalizer,
        one(vec![malformed_g3, child_g3]),
        3,
        &mut event_id,
    );
    apply_events(&b3.events, w1, &indexer, &mut wb);
    assert_eq!(b3.events.len(), 1);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 0);
    assert_eq!(wb.counters.parentless_stores, 1);

    let malformed_g4_unk = with(
        with(wide_store(&[980], None), "group_idx", json!(4)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let malformed_g4_learn = with(
        with(wide_store(&[981], None), "group_idx", json!(4)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [
        one(vec![store(&[980], None, &[1, 2, 3, 4]), malformed_g4_unk]),
        one(vec![malformed_g4_learn]),
        one(vec![
            with(remove(&[980]), "group_idx", json!(4)),
            remove(&[980]),
        ]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, (seq + 4) as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(980i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 980), 0);

    // Neither fallback (`take_fallback_removed`) nor suppressed (`Lane::Suppressed`) removals of
    // a newly learned non-main group may consume main's suppressed copy.
    for (idx, (group, hash, learn_non_main)) in [
        (
            5i64,
            985i64,
            with(
                with(store(&[986], None, &[9, 10, 11, 12]), "group_idx", json!(5)),
                "kv_cache_spec_kind",
                json!("sliding_window"),
            ),
        ),
        (
            6,
            987,
            with(
                with(wide_store(&[988], None), "group_idx", json!(6)),
                "kv_cache_spec_kind",
                json!("sliding_window"),
            ),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let kindless = with(
            with(
                store(&[hash], None, &[5, 6, 7, 8]),
                "group_idx",
                json!(group),
            ),
            "kv_cache_spec_kind",
            Value::Null,
        );
        let base_seq = (7 + idx * 4) as u64;
        for (seq, batch_val) in [
            one(vec![
                kindless,
                store(&[hash], None, &[5, 6, 7, 8]),
                wide_store(&[hash], None),
            ]),
            one(vec![
                learn_non_main,
                with(remove(&[hash]), "group_idx", json!(group)),
            ]),
            one(vec![remove(&[hash])]),
        ]
        .into_iter()
        .enumerate()
        {
            let b = normalize(
                &mut normalizer,
                batch_val,
                base_seq + seq as u64,
                &mut event_id,
            );
            apply_events(&b.events, w1, &indexer, &mut wb);
            live.apply(&b);
            if seq == 1 {
                assert_eq!(
                    normalizer.counts().dropped(DropReason::SuppressedCopy),
                    idx as u64,
                    "group {group}'s removal must not consume main's suppressed copy"
                );
            }
        }
        assert_eq!(
            normalizer.counts().dropped(DropReason::SuppressedCopy),
            (idx + 1) as u64
        );
        assert!(wb.blocks.contains_key(SequenceHash::from(hash)));
        let evict = normalize(
            &mut normalizer,
            one(vec![remove(&[hash])]),
            base_seq + 3,
            &mut event_id,
        );
        apply_events(&evict.events, w1, &indexer, &mut wb);
        live.apply(&evict);
        assert!(!wb.blocks.contains_key(SequenceHash::from(hash)));
    }
}

#[test]
fn invalid_group_idx_explicit_main_store_records_omitted_without_learning_group() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut event_id = 0;

    let malformed_a = wide_store(&[1001], None);
    let invalid_b = with(
        with(
            store(&[1002], Some(1001), &[5, 6, 7, 8]),
            "group_idx",
            json!(-1),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let valid_c = with(
        with(
            store(&[1003], Some(1002), &[9, 10, 11, 12]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let invalid_malformed_b2 = with(
        with(wide_store(&[1004], Some(1001)), "group_idx", json!(-1)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let valid_c2 = with(
        with(
            store(&[1005], Some(1004), &[13, 14, 15, 16]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );

    for (seq, batch_val) in [
        one(vec![malformed_a]),
        one(vec![invalid_b, invalid_malformed_b2]),
        one(vec![valid_c, valid_c2]),
    ]
    .into_iter()
    .enumerate()
    {
        let batch = normalize(&mut normalizer, batch_val, seq as u64, &mut event_id);
        apply_events(&batch.events, w1, &indexer, &mut wb);
    }

    assert_eq!(normalizer.counts().dropped(DropReason::Malformed), 3);
    assert_eq!(
        normalizer.counts().dropped(DropReason::DroppedParent),
        2,
        "children of invalid-group explicitly main stores must be dropped, not re-rooted"
    );
    assert_eq!(
        wb.blocks.len(),
        0,
        "no descendant should be re-rooted in worker index"
    );
    assert!(!normalizer.ranks[&0].groups.contains_key(&u32::MAX));

    let restore_b = with(
        with(store(&[1002], None, &[5, 6, 7, 8]), "group_idx", json!(0)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let remove_b = with(remove(&[1002]), "group_idx", json!(0));
    let b3 = normalize(
        &mut normalizer,
        one(vec![restore_b, remove_b]),
        3,
        &mut event_id,
    );
    apply_events(&b3.events, w1, &indexer, &mut wb);
    assert_eq!(b3.events.len(), 2);
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1002i64)));

    let live_store = with(
        with(store(&[1010], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let invalid_live_dup = with(
        with(store(&[1010], None, &[1, 2, 3, 4]), "group_idx", json!(-1)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let child_of_live = with(
        with(
            store(&[1011], Some(1010), &[5, 6, 7, 8]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let b4 = normalize(
        &mut normalizer,
        one(vec![
            live_store,
            invalid_live_dup,
            child_of_live,
            with(remove(&[1010]), "group_idx", json!(0)),
        ]),
        4,
        &mut event_id,
    );
    apply_events(&b4.events, w1, &indexer, &mut wb);
    assert_eq!(b4.events.len(), 3);
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1010i64)));
    assert!(wb.blocks.contains_key(SequenceHash::from(1011i64)));

    let invalid_non_main = with(
        with(store(&[1020], None, &[1, 2, 3, 4]), "group_idx", json!(-1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let invalid_kindless = with(
        with(store(&[1021], None, &[1, 2, 3, 4]), "group_idx", json!(-1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let child_non_main = with(
        with(
            store(&[1022], Some(1020), &[5, 6, 7, 8]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let child_kindless = with(
        with(
            store(&[1023], Some(1021), &[9, 10, 11, 12]),
            "group_idx",
            json!(0),
        ),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let b5 = normalize(
        &mut normalizer,
        one(vec![
            invalid_non_main,
            invalid_kindless,
            child_non_main,
            child_kindless,
        ]),
        5,
        &mut event_id,
    );
    assert_eq!(b5.events.len(), 2);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 2);
}

#[test]
fn malformed_group_removal_consumes_unambiguous_suppressed_only_copy() {
    let run_single_group = |malformed: Value, restore: Value, valid_remove: Value, hash: i64| {
        let mut normalizer = Normalizer::new();
        let indexer = ChainIndexer::new();
        let w1 = indexer.intern("http://w1");
        let mut wb = WorkerIndexState::<HeldMap>::default();
        let mut live = LiveState::new();
        let mut event_id = 0;

        let b0 = normalize(&mut normalizer, one(vec![malformed]), 0, &mut event_id);
        let b1 = normalize(
            &mut normalizer,
            one(vec![with(remove(&[hash]), "group_idx", json!(-1))]),
            1,
            &mut event_id,
        );
        let b2 = normalize(&mut normalizer, one(vec![restore]), 2, &mut event_id);
        let b3 = normalize(&mut normalizer, one(vec![valid_remove]), 3, &mut event_id);
        for batch in [&b0, &b1, &b2, &b3] {
            apply_events(&batch.events, w1, &indexer, &mut wb);
            live.apply(batch);
        }
        assert!(b0.events.is_empty());
        assert!(b1.events.is_empty());
        assert_eq!(b2.events.len(), 1);
        assert_eq!(
            b3.events.len(),
            1,
            "final valid removal must be forwarded, not swallowed as suppressed_copy"
        );
        assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
        assert!(!wb.blocks.contains_key(SequenceHash::from(hash)));
        assert_eq!(live.copies(Some(0), KvCacheTier::Device, hash), 0);
    };

    run_single_group(
        with(
            with(wide_store(&[1101], None), "group_idx", Value::Null),
            "kv_cache_spec_kind",
            Value::Null,
        ),
        store(&[1101], None, &[1, 2, 3, 4]),
        remove(&[1101]),
        1101,
    );
    run_single_group(
        wide_store(&[1102], None),
        with(
            with(store(&[1102], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
            "kv_cache_spec_kind",
            json!("full_attention"),
        ),
        with(remove(&[1102]), "group_idx", json!(0)),
        1102,
    );
    let mut known_norm = Normalizer::new();
    let known_idx = ChainIndexer::new();
    let known_w = known_idx.intern("http://w1");
    let mut known_wb = WorkerIndexState::<HeldMap>::default();
    let mut known_eid = 0;
    let known_batches = [
        one(vec![store(&[1100], None, &[1, 2, 3, 4])]),
        one(vec![in_group(wide_store(&[1103], None), 0, Value::Null)]),
        one(vec![with(remove(&[1103]), "group_idx", json!(-1))]),
        one(vec![in_group(
            store(&[1103], None, &[5, 6, 7, 8]),
            0,
            Value::Null,
        )]),
        one(vec![with(remove(&[1103]), "group_idx", json!(0))]),
    ];
    let known_out: Vec<_> = known_batches
        .into_iter()
        .enumerate()
        .map(|(seq, val)| {
            let batch = normalize(&mut known_norm, val, seq as u64, &mut known_eid);
            apply_events(&batch.events, known_w, &known_idx, &mut known_wb);
            batch
        })
        .collect();
    assert!(known_out[1].events.is_empty());
    assert!(known_out[2].events.is_empty());
    assert_eq!(known_out[3].events.len(), 1);
    assert_eq!(known_out[4].events.len(), 1);
    assert_eq!(known_norm.counts().dropped(DropReason::SuppressedCopy), 0);
    assert!(!known_wb.blocks.contains_key(SequenceHash::from(1103i64)));

    let mut live_norm = Normalizer::new();
    let mut eid = 0;
    let b_live = normalize(
        &mut live_norm,
        one(vec![
            store(&[1110], None, &[1, 2, 3, 4]),
            with(
                with(wide_store(&[1110], None), "group_idx", Value::Null),
                "kv_cache_spec_kind",
                Value::Null,
            ),
            with(remove(&[1110]), "group_idx", json!(-1)),
            remove(&[1110]),
        ]),
        0,
        &mut eid,
    );
    assert_eq!(b_live.events.len(), 1);
    assert_eq!(live_norm.counts().dropped(DropReason::SuppressedCopy), 1);
    assert_eq!(
        live_norm.ranks[&0].tiers[&(KvCacheTier::Device as i32)].copies[&1110],
        1
    );
    let b_live_evict = normalize(&mut live_norm, one(vec![remove(&[1110])]), 1, &mut eid);
    assert_eq!(b_live_evict.events.len(), 1);

    let mut hybrid_norm = Normalizer::new();
    let mut heid = 0;
    let learn_win = with(
        with(store(&[1121], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let _ = normalize(
        &mut hybrid_norm,
        one(vec![
            store(&[1119], None, &[9, 10, 11, 12]),
            wide_store(&[1120], None),
            learn_win,
            with(remove(&[1120]), "group_idx", json!(-1)),
        ]),
        0,
        &mut heid,
    );
    let h_restore = with(
        with(store(&[1120], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let b_hyb = normalize(
        &mut hybrid_norm,
        one(vec![
            h_restore,
            with(remove(&[1120]), "group_idx", json!(0)),
        ]),
        1,
        &mut heid,
    );
    assert_eq!(b_hyb.events.len(), 1);
    assert_eq!(hybrid_norm.counts().dropped(DropReason::SuppressedCopy), 1);
    let b_hyb_evict = normalize(
        &mut hybrid_norm,
        one(vec![with(remove(&[1120]), "group_idx", json!(0))]),
        2,
        &mut heid,
    );
    assert_eq!(b_hyb_evict.events.len(), 1);

    let mut child_norm = Normalizer::new();
    let mut ceid = 0;
    let b_child = normalize(
        &mut child_norm,
        one(vec![
            with(
                with(wide_store(&[1130], None), "group_idx", Value::Null),
                "kv_cache_spec_kind",
                Value::Null,
            ),
            with(remove(&[1130]), "group_idx", json!(-1)),
            store(&[1131], Some(1130), &[5, 6, 7, 8]),
        ]),
        0,
        &mut ceid,
    );
    assert!(b_child.events.is_empty());
    assert_eq!(child_norm.counts().dropped(DropReason::DroppedParent), 1);
}

#[test]
fn clear_blocks_preserves_window_signal_for_main_discovery_cleanup() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut event_id = 0;

    let win_g1 = with(
        with(store(&[1201], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let kindless_g2 = with(
        with(store(&[1202], None, &[5, 6, 7, 8]), "group_idx", json!(2)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let main_g0 = with(
        with(store(&[1202], None, &[5, 6, 7, 8]), "group_idx", json!(0)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    let win_g2 = with(
        with(
            store(&[1203], None, &[9, 10, 11, 12]),
            "group_idx",
            json!(2),
        ),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let rem_g2 = with(remove(&[1202]), "group_idx", json!(2));

    let batches: Vec<_> = [
        one(vec![win_g1]),
        one(vec![json!({"type": "AllBlocksCleared"})]),
        one(vec![kindless_g2]),
        one(vec![main_g0]),
        one(vec![win_g2]),
        one(vec![rem_g2]),
    ]
    .into_iter()
    .enumerate()
    .map(|(seq, val)| {
        let batch = normalize(&mut normalizer, val, seq as u64, &mut event_id);
        apply_events(&batch.events, w1, &indexer, &mut wb);
        batch
    })
    .collect();

    assert_eq!(batches[5].events.len(), 1);
    assert_eq!(
        removed(&batches[5].events[0]).group_idx,
        Some(1),
        "post-clear provisional group-2 removal must route to migrated group 1, not evict main"
    );
    assert!(
        wb.blocks.contains_key(SequenceHash::from(1202i64)),
        "worker must keep the sole valid main copy of 1202"
    );
}

fn in_group(event: Value, group: i64, kind: Value) -> Value {
    with(
        with(event, "group_idx", json!(group)),
        "kv_cache_spec_kind",
        kind,
    )
}

#[test]
fn window_rank_switches_to_main_in_lockstep_with_worker_and_live_state() {
    let kindless = |group: i64, hash: i64, parent: Option<i64>| {
        in_group(
            store(&[hash], parent, &[hash as u32, 2, 3, 4]),
            group,
            Value::Null,
        )
    };
    let main = |hash: i64, parent: Option<i64>| store(&[hash], parent, &[hash as u32, 2, 3, 4]);
    let window = |group: i64, hash: i64, parent: Option<i64>| {
        in_group(
            store(&[hash], parent, &[hash as u32, 2, 3, 4]),
            group,
            json!("sliding_window"),
        )
    };
    let host_kindless =
        |group: i64, hash: i64| with(kindless(group, hash, None), "medium", json!("CPU_PINNED"));
    let tokenless_kindless =
        |group: i64, hash: i64| in_group(store(&[hash], None, &[]), group, Value::Null);

    // Each variant switches a window-only rank (or fresh hybrid rank) to main: relay `main_shown`,
    // worker index, and `LiveState` must stay in lockstep, and same-batch kind-less blocks must
    // leave the worker on removal rather than being mis-migrated to the window group.
    let variants: Vec<(&str, Vec<Value>, Vec<Value>, i64)> = vec![
        (
            "pre-switch kindless block plus main descendant of another group's drop",
            vec![
                window(1, 1470, None),
                wide_store(&[1470], None),
                with(wide_store(&[1475], None), "group_idx", json!(2)),
                kindless(0, 1471, None),
            ],
            vec![
                kindless(0, 1476, None),
                main(1472, Some(1475)),
                with(main(1473, Some(1472)), "group_idx", json!(2)),
            ],
            1476,
        ),
        (
            "host restore in same switching batch accepts GPU child and main grandchild",
            vec![window(1, 1470, None), wide_store(&[1470], None)],
            vec![
                host_kindless(0, 1470),
                kindless(0, 1472, Some(1470)),
                main(1473, Some(1472)),
            ],
            1472,
        ),
        (
            "rejected duplicate kindless store before main child does not mis-migrate live block",
            vec![window(1, 1470, None)],
            vec![
                kindless(0, 1476, None),
                tokenless_kindless(0, 1476),
                main(1473, Some(1476)),
            ],
            1476,
        ),
        (
            "kindless store later classified as window in same batch keeps main switch honest",
            vec![window(1, 1470, None), wide_store(&[1475], None)],
            vec![
                kindless(2, 1475, None),
                main(1473, Some(1475)),
                window(2, 1474, None),
            ],
            1471,
        ),
        (
            "fresh hybrid batch with malformed main, kindless window, window and main child",
            Vec::new(),
            vec![
                wide_store(&[1470], None),
                kindless(1, 1470, None),
                window(1, 1472, Some(1470)),
                main(1473, Some(1470)),
            ],
            1471,
        ),
    ];

    for (name, setup, switch_batch, tracked_hash) in variants {
        let mut normalizer = Normalizer::new();
        let indexer = ChainIndexer::new();
        let w1 = indexer.intern("http://w1");
        let mut wb = WorkerIndexState::<HeldMap>::default();
        let mut live = LiveState::new();
        let mut event_id = 0;
        let mut main_forwarded = false;

        let mut seq = 0u64;
        if !setup.is_empty() {
            let b0 = normalize(&mut normalizer, one(setup), seq, &mut event_id);
            apply_events(&b0.events, w1, &indexer, &mut wb);
            live.apply(&b0);
            seq += 1;
        }
        let b_switch = normalize(&mut normalizer, one(switch_batch), seq, &mut event_id);
        apply_events(&b_switch.events, w1, &indexer, &mut wb);
        live.apply(&b_switch);
        main_forwarded |= b_switch.events.iter().any(|event| {
            matches!(
                &event.data,
                Some(kv_cache_event::Data::Stored(stored))
                    if stored.kv_cache_spec_kind.as_deref() == Some("full_attention")
            )
        });
        assert_eq!(
            normalizer.ranks[&0].main_shown, main_forwarded,
            "{name}: main_shown must match whether a main store was forwarded"
        );
        seq += 1;

        let b_rem = normalize(
            &mut normalizer,
            one(vec![remove(&[tracked_hash, 1471])]),
            seq,
            &mut event_id,
        );
        apply_events(&b_rem.events, w1, &indexer, &mut wb);
        live.apply(&b_rem);
        assert!(
            !wb.blocks.contains_key(SequenceHash::from(tracked_hash)),
            "{name}: removal must evict {tracked_hash} from the worker"
        );
        assert_eq!(
            live.copies(Some(0), KvCacheTier::Device, tracked_hash),
            0,
            "{name}: LiveState must evict {tracked_hash}"
        );
        assert_eq!(
            live.copies(Some(0), KvCacheTier::Device, 1471)
                + live.group_copies(Some(0), KvCacheTier::Device, 1, 1471),
            0,
            "{name}: pre-switch block 1471 must not leak in LiveState"
        );
    }

    // Window-only rejected kind-less stores do not pollute another window group's eviction
    // or block later reverse-scan backfill.
    let mut norm = Normalizer::new();
    let idx = ChainIndexer::new();
    let w = idx.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut live = LiveState::new();
    let mut eid = 0;
    for (seq, val) in [
        one(vec![window(2, 1480, None)]),
        one(vec![in_group(
            wide_store(&[1481], None),
            1,
            json!("sliding_window"),
        )]),
        one(vec![kindless(1, 1480, None)]),
        one(vec![remove_in(&[1480], 2)]),
        one(vec![remove_in(&[1480], 1)]),
    ]
    .into_iter()
    .enumerate()
    {
        let batch = normalize(&mut norm, val, seq as u64, &mut eid);
        apply_events(&batch.events, w, &idx, &mut wb);
        live.apply(&batch);
    }
    assert!(
        !wb.blocks.contains_key(SequenceHash::from(1480i64)),
        "group 1's rejected kind-less store must not swallow group 2's genuine eviction"
    );
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 2, 1480), 0);

    let mut bf = Normalizer::new();
    let mut bf_eid = 0;
    let _ = normalize(
        &mut bf,
        one(vec![in_group(
            wide_store(&[1490], None),
            1,
            json!("sliding_window"),
        )]),
        0,
        &mut bf_eid,
    );
    let _ = normalize(&mut bf, one(vec![kindless(1, 1491, None)]), 1, &mut bf_eid);
    let b_bf = normalize(
        &mut bf,
        one(vec![kindless(1, 1491, None), window(1, 1492, Some(1491))]),
        2,
        &mut bf_eid,
    );
    assert_eq!(
        b_bf.events.len(),
        2,
        "rejected kind-less window store must not block later backfill restoration"
    );
}

#[test]
fn invalid_index_removal_spares_main_group_outside_its_mask() {
    let full = |hash: i64| store(&[hash], None, &[hash as u32, 2, 3, 4]);
    for (mask, should_consume) in [(0u64, false), (0b100, false), (0b001, true)] {
        let masked_rem = with(remove_in(&[1431], u32::MAX), "group_mask", json!(mask));
        let mut normalizer = Normalizer::new();
        let indexer = ChainIndexer::new();
        let w1 = indexer.intern("http://w1");
        let mut wb = WorkerIndexState::<HeldMap>::default();
        let mut event_id = 0;
        let mut step = |events: Vec<Value>| {
            let batch = normalize(&mut normalizer, one(events), 0, &mut event_id);
            apply_events(&batch.events, w1, &indexer, &mut wb);
            (
                batch.events.len(),
                wb.blocks.contains_key(SequenceHash::from(1431i64)),
            )
        };
        assert_eq!(step(vec![full(1430)]), (1, false));
        assert_eq!(step(vec![wide_store(&[1431], None)]), (0, false));
        assert_eq!(step(vec![masked_rem]), (0, false));
        assert_eq!(step(vec![full(1431)]), (1, true));
        assert_eq!(
            step(vec![remove_in(&[1431], 0)]),
            (usize::from(should_consume), !should_consume),
            "mask {mask:#b}: only a mask naming main group 0 gives up its dropped copy"
        );
        assert!(!step(vec![remove_in(&[1431], 0)]).1);
    }
}

#[test]
fn hybrid_batch_with_root_main_store_tracks_omitted_children() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut event_id = 0;

    let win = in_group(
        store(&[1500], None, &[1, 2, 3, 4]),
        1,
        json!("sliding_window"),
    );
    let b0 = normalize(&mut normalizer, one(vec![win]), 0, &mut event_id);
    let b1 = normalize(
        &mut normalizer,
        one(vec![
            store(&[1501], None, &[5, 6, 7, 8]),
            wide_store(&[1502], None),
            store(&[1503], Some(1502), &[9, 10, 11, 12]),
        ]),
        1,
        &mut event_id,
    );
    for batch in [&b0, &b1] {
        apply_events(&batch.events, w1, &indexer, &mut wb);
    }

    assert_eq!(b1.events.len(), 1);
    assert_eq!(stored(&b1.events[0]).blocks[0].block_hash, 1501);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert!(wb.blocks.contains_key(SequenceHash::from(1501i64)));
    assert!(!wb.blocks.contains_key(SequenceHash::from(1503i64)));
}
