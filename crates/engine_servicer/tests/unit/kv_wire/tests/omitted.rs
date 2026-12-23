use std::{borrow::Cow, sync::Arc};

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
fn window_only_rank_drops_descendants_of_dropped_window_blocks() {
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

    assert_eq!(forwarded, 0);
    assert_eq!(indexer.chain.current_size(), 0);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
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
        forwarded, 1,
        "window store stays window-only while malformed main store is rejected; child drops"
    );
    assert_eq!(indexer.chain.current_size(), 1);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(wb.counters.main_signal_dropped, 0);
    assert_eq!(normalizer.counts().window_only_stores, 1);
    assert_eq!(normalizer.counts().group_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);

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
        ],
        &indexer,
        w1,
        &mut wb,
    );
    assert_eq!(wb.counters.parentless_stores, 0);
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
fn repeated_kind_learning_reuses_advertised_specs_in_place() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    let g1_first = with(
        with(store(&[905], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let g2_first = with(
        with(
            store(&[909], None, &[17, 18, 19, 20]),
            "group_idx",
            json!(2),
        ),
        "kv_cache_spec_kind",
        json!("custom_window_kind"),
    );
    normalize(
        &mut normalizer,
        one(vec![store(&[906], None, &[5, 6, 7, 8]), g1_first, g2_first]),
        0,
        &mut event_id,
    );
    assert!(matches!(
        normalizer.ranks[&0].advertised_specs[&2].0,
        Cow::Owned(_)
    ));
    let ptr2 = normalizer.ranks[&0].advertised_specs[&2].0.as_ptr();

    let g1_second = with(
        with(
            with(store(&[907], None, &[9, 10, 11, 12]), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        ),
        "kv_cache_spec_sliding_window",
        json!(256),
    );
    let g2_second = with(
        with(
            with(
                store(&[910], None, &[21, 22, 23, 24]),
                "group_idx",
                json!(2),
            ),
            "kv_cache_spec_kind",
            json!("custom_window_kind"),
        ),
        "kv_cache_spec_sliding_window",
        json!(128),
    );
    normalize(
        &mut normalizer,
        one(vec![
            store(&[908], None, &[13, 14, 15, 16]),
            g1_second,
            g2_second,
        ]),
        1,
        &mut event_id,
    );

    let g1_third = with(
        with(
            store(&[911], None, &[25, 26, 27, 28]),
            "group_idx",
            json!(1),
        ),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let g2_third = with(
        with(
            store(&[912], None, &[29, 30, 31, 32]),
            "group_idx",
            json!(2),
        ),
        "kv_cache_spec_kind",
        json!("custom_window_kind"),
    );
    let b2 = normalize(
        &mut normalizer,
        one(vec![g1_third, g2_third]),
        2,
        &mut event_id,
    );
    assert_eq!(b2.events.len(), 2);
    assert_eq!(
        stored(&b2.events[0]).kv_cache_spec_sliding_window,
        Some(256)
    );
    assert_eq!(normalizer.ranks[&0].advertised_specs[&1].1, Some(256));
    assert_eq!(
        stored(&b2.events[1]).kv_cache_spec_sliding_window,
        Some(128)
    );
    assert_eq!(normalizer.ranks[&0].advertised_specs[&2].1, Some(128));
    assert_eq!(normalizer.ranks[&0].advertised_specs[&2].0.as_ptr(), ptr2);
}

#[test]
fn switching_to_main_preserves_unrelated_main_omissions() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let window_w = with(
        with(store(&[910], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let malformed_g0 = with(
        with(wide_store(&[911], None), "group_idx", json!(0)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let malformed_groupless = with(
        with(wide_store(&[912], None), "group_idx", Value::Null),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let b0 = normalize(&mut normalizer, one(vec![window_w]), 0, &mut event_id);
    apply_events(&b0.events, w1, &indexer, &mut wb);
    let b1 = normalize(
        &mut normalizer,
        one(vec![malformed_g0, malformed_groupless]),
        1,
        &mut event_id,
    );
    assert!(b1.events.is_empty());

    let b2 = normalize(
        &mut normalizer,
        one(vec![
            store(&[913], Some(911), &[5, 6, 7, 8]),
            store(&[914], Some(912), &[9, 10, 11, 12]),
        ]),
        2,
        &mut event_id,
    );
    apply_events(&b2.events, w1, &indexer, &mut wb);

    assert!(
        b2.events.is_empty(),
        "omitted parents must survive main switch"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 2);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(913i64)));
    assert!(!wb.blocks.contains_key(SequenceHash::from(914i64)));
}

#[test]
fn unannounced_window_removal_consumes_local_suppression() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let malformed_h = with(
        with(wide_store(&[920], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let valid_h = with(
        with(store(&[920], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let rem_h = || with(remove(&[920]), "group_idx", json!(1));

    let b0 = normalize(&mut normalizer, one(vec![malformed_h]), 0, &mut event_id);
    assert!(b0.events.is_empty());
    let b1 = normalize(&mut normalizer, one(vec![rem_h()]), 1, &mut event_id);
    assert!(b1.events.is_empty());
    let b2 = normalize(&mut normalizer, one(vec![valid_h]), 2, &mut event_id);
    assert_eq!(b2.events.len(), 1);
    apply_events(&b2.events, w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(920i64)));

    let b3 = normalize(&mut normalizer, one(vec![rem_h()]), 3, &mut event_id);
    assert_eq!(
        b3.events.len(),
        1,
        "restored window block removal must forward"
    );
    apply_events(&b3.events, w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash::from(920i64)));
}

#[test]
fn late_window_discovery_migrates_provisional_parent_omissions() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1:8000");
    let mut wb = WorkerIndexState::default();
    let mut event_id = 0;

    let malformed_p = with(
        with(wide_store(&[930], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let window_child = with(
        with(
            store(&[931], Some(930), &[5, 6, 7, 8]),
            "group_idx",
            json!(1),
        ),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );

    let b0 = normalize(&mut normalizer, one(vec![malformed_p]), 0, &mut event_id);
    assert!(b0.events.is_empty());
    let b1 = normalize(&mut normalizer, one(vec![window_child]), 1, &mut event_id);
    apply_events(&b1.events, w1, &indexer, &mut wb);

    assert!(
        b1.events.is_empty(),
        "migrated omission must drop window child"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(931i64)));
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
fn provisional_unknown_group_suppression_does_not_swallow_main_removal() {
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
        with(wide_store(&[970], None), "group_idx", json!(3)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let learn_g3_main = with(
        with(store(&[971], None, &[9, 10, 11, 12]), "group_idx", json!(3)),
        "kv_cache_spec_kind",
        json!("full_attention"),
    );
    for (seq, batch_val) in [
        one(vec![store(&[970], None, &[1, 2, 3, 4]), malformed_g3]),
        one(vec![learn_g3_main]),
        one(vec![with(remove(&[970]), "group_idx", json!(3))]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, (seq + 3) as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 1);
    assert!(wb.blocks.contains_key(SequenceHash::from(970i64)));

    let b6 = normalize(&mut normalizer, one(vec![remove(&[970])]), 6, &mut event_id);
    apply_events(&b6.events, w1, &indexer, &mut wb);
    live.apply(&b6);
    assert!(!wb.blocks.contains_key(SequenceHash::from(970i64)));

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
        let b = normalize(&mut normalizer, batch_val, (seq + 7) as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 1);
    assert!(!wb.blocks.contains_key(SequenceHash::from(980i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 980), 0);

    let kindless_g5 = with(
        with(store(&[985], None, &[5, 6, 7, 8]), "group_idx", json!(5)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let learn_g5 = with(
        with(store(&[986], None, &[9, 10, 11, 12]), "group_idx", json!(5)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    for (seq, batch_val) in [
        one(vec![
            kindless_g5,
            store(&[985], None, &[5, 6, 7, 8]),
            wide_store(&[985], None),
        ]),
        one(vec![learn_g5, with(remove(&[985]), "group_idx", json!(5))]),
        one(vec![remove(&[985])]),
    ]
    .into_iter()
    .enumerate()
    {
        let b = normalize(&mut normalizer, batch_val, (seq + 10) as u64, &mut event_id);
        apply_events(&b.events, w1, &indexer, &mut wb);
        live.apply(&b);
    }
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 2);
    assert!(wb.blocks.contains_key(SequenceHash::from(985i64)));
    let b13 = normalize(
        &mut normalizer,
        one(vec![remove(&[985])]),
        13,
        &mut event_id,
    );
    apply_events(&b13.events, w1, &indexer, &mut wb);
    live.apply(&b13);
    assert!(!wb.blocks.contains_key(SequenceHash::from(985i64)));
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
    run_single_group(
        with(
            with(wide_store(&[1103], None), "group_idx", json!(0)),
            "kv_cache_spec_kind",
            Value::Null,
        ),
        with(
            with(store(&[1103], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
            "kv_cache_spec_kind",
            Value::Null,
        ),
        with(remove(&[1103]), "group_idx", json!(0)),
        1103,
    );
    run_single_group(
        with(
            with(wide_store(&[1104], None), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        ),
        with(
            with(store(&[1104], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        ),
        with(remove(&[1104]), "group_idx", json!(1)),
        1104,
    );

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

#[test]
fn main_group_discovery_ignores_pending_window_copy_when_migrating_omission() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let window_h = with(
        with(store(&[1300], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let child_h = store(&[1301], Some(1300), &[5, 6, 7, 8]);
    let unrelated_root = store(&[1302], None, &[9, 10, 11, 12]);
    let restore = store(&[1300, 1301], None, &[1, 2, 3, 4, 5, 6, 7, 8]);

    let b0 = normalize(
        &mut normalizer,
        one(vec![window_h, wide_store(&[1300], None)]),
        0,
        &mut event_id,
    );
    let b1 = normalize(
        &mut normalizer,
        one(vec![child_h, unrelated_root]),
        1,
        &mut event_id,
    );
    let b2 = normalize(&mut normalizer, one(vec![restore]), 2, &mut event_id);
    let b3 = normalize(
        &mut normalizer,
        one(vec![remove(&[1301])]),
        3,
        &mut event_id,
    );
    let b4 = normalize(
        &mut normalizer,
        one(vec![remove(&[1301])]),
        4,
        &mut event_id,
    );

    for batch in [&b0, &b1, &b2, &b3] {
        apply_events(&batch.events, w1, &indexer, &mut wb);
        live.apply(batch);
    }

    assert_eq!(
        b1.events.len(),
        1,
        "child of omitted main parent must be dropped even when a later main root teaches group 0"
    );
    assert_eq!(wb.counters.parentless_stores, 0);
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
    assert!(
        b3.events.is_empty(),
        "first removal after restore must consume suppressed copy instead of evicting 1301"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 1);
    assert!(wb.blocks.contains_key(SequenceHash::from(1301i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 1301), 1);

    apply_events(&b4.events, w1, &indexer, &mut wb);
    live.apply(&b4);
    assert_eq!(b4.events.len(), 1);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1301i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 1301), 0);
}

#[test]
fn mixed_suppressed_window_removal_consumes_local_suppression_for_dropped_hashes() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let kindless_a = with(
        with(store(&[1310], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let malformed_b = with(
        with(wide_store(&[1311], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let mixed_rem = with(remove(&[1310, 1311]), "group_idx", json!(1));
    let restore_b = with(
        with(store(&[1311], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let rem_b = with(remove(&[1311]), "group_idx", json!(1));

    let b0 = normalize(&mut normalizer, one(vec![kindless_a]), 0, &mut event_id);
    let b1 = normalize(&mut normalizer, one(vec![malformed_b]), 1, &mut event_id);
    let b2 = normalize(&mut normalizer, one(vec![mixed_rem]), 2, &mut event_id);
    let b3 = normalize(&mut normalizer, one(vec![restore_b]), 3, &mut event_id);
    let b4 = normalize(&mut normalizer, one(vec![rem_b]), 4, &mut event_id);

    for batch in [&b0, &b1, &b2, &b3, &b4] {
        apply_events(&batch.events, w1, &indexer, &mut wb);
        live.apply(batch);
    }

    assert!(b1.events.is_empty());
    assert_eq!(b2.events.len(), 1);
    assert_eq!(removed(&b2.events[0]).block_hashes, vec![1310]);
    assert_eq!(
        b4.events.len(),
        1,
        "restored window hash must evict after mixed removal consumed its suppressed copy"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1310i64)));
    assert!(!wb.blocks.contains_key(SequenceHash::from(1311i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 1310), 0);
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 1, 1311), 0);

    let mut same_norm = Normalizer::new();
    let same_indexer = ChainIndexer::new();
    let same_w1 = same_indexer.intern("http://w1");
    let mut same_wb = WorkerIndexState::<HeldMap>::default();
    let mut same_eid = 0;

    let kindless_c = with(
        with(
            store(&[1312], None, &[9, 10, 11, 12]),
            "group_idx",
            json!(1),
        ),
        "kv_cache_spec_kind",
        Value::Null,
    );
    let malformed_c = with(
        with(wide_store(&[1312], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let rem_c = || with(remove(&[1312]), "group_idx", json!(1));

    let s0 = normalize(&mut same_norm, one(vec![kindless_c]), 0, &mut same_eid);
    let s1 = normalize(&mut same_norm, one(vec![malformed_c]), 1, &mut same_eid);
    let s2 = normalize(&mut same_norm, one(vec![rem_c()]), 2, &mut same_eid);
    let s3 = normalize(&mut same_norm, one(vec![rem_c()]), 3, &mut same_eid);

    for batch in [&s0, &s1, &s2] {
        apply_events(&batch.events, same_w1, &same_indexer, &mut same_wb);
    }
    assert!(
        s2.events.is_empty(),
        "first removal of kindless+suppressed hash must swallow window suppression before evicting"
    );
    assert_eq!(same_norm.counts().dropped(DropReason::SuppressedCopy), 1);
    assert!(same_wb.blocks.contains_key(SequenceHash::from(1312i64)));

    apply_events(&s3.events, same_w1, &same_indexer, &mut same_wb);
    assert_eq!(s3.events.len(), 1);
    assert!(!same_wb.blocks.contains_key(SequenceHash::from(1312i64)));
}

#[test]
fn malformed_group_removal_reconciles_window_suppression_with_other_live_block() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let live_x = with(
        with(store(&[1320], None, &[1, 2, 3, 4]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let malformed_h = with(
        with(wide_store(&[1321], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let restore_h = with(
        with(store(&[1321], None, &[5, 6, 7, 8]), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let invalid_rem_h = with(remove(&[1321]), "group_idx", json!(-1));
    let valid_rem_h = with(remove(&[1321]), "group_idx", json!(1));

    let b0 = normalize(&mut normalizer, one(vec![live_x]), 0, &mut event_id);
    let b1 = normalize(&mut normalizer, one(vec![malformed_h]), 1, &mut event_id);
    let b2 = normalize(&mut normalizer, one(vec![invalid_rem_h]), 2, &mut event_id);
    let b3 = normalize(&mut normalizer, one(vec![restore_h]), 3, &mut event_id);
    let b4 = normalize(&mut normalizer, one(vec![valid_rem_h]), 4, &mut event_id);

    for batch in [&b0, &b1, &b2, &b3, &b4] {
        apply_events(&batch.events, w1, &indexer, &mut wb);
        live.apply(batch);
    }

    assert!(b1.events.is_empty());
    assert!(b2.events.is_empty());
    assert_eq!(
        b4.events.len(),
        1,
        "invalid-index removal must consume suppressed-only window copy even when another block is live"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1321i64)));
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 1, 1321), 0);
    assert!(wb.blocks.contains_key(SequenceHash::from(1320i64)));
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 1, 1320), 1);

    let malformed_x = with(
        with(wide_store(&[1320], None), "group_idx", json!(1)),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let invalid_rem_x = with(remove(&[1320]), "group_idx", json!(-1));
    let valid_rem_x = || with(remove(&[1320]), "group_idx", json!(1));

    let b5 = normalize(&mut normalizer, one(vec![malformed_x]), 5, &mut event_id);
    let b6 = normalize(&mut normalizer, one(vec![invalid_rem_x]), 6, &mut event_id);
    let b7 = normalize(&mut normalizer, one(vec![valid_rem_x()]), 7, &mut event_id);
    let b8 = normalize(&mut normalizer, one(vec![valid_rem_x()]), 8, &mut event_id);

    for batch in [&b5, &b6, &b7] {
        apply_events(&batch.events, w1, &indexer, &mut wb);
        live.apply(batch);
    }
    assert!(b6.events.is_empty());
    assert!(
        b7.events.is_empty(),
        "invalid-index removal must not consume suppression when the removed hash itself is live"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 1);
    assert!(wb.blocks.contains_key(SequenceHash::from(1320i64)));
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 1, 1320), 1);

    apply_events(&b8.events, w1, &indexer, &mut wb);
    live.apply(&b8);
    assert_eq!(b8.events.len(), 1);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1320i64)));
    assert_eq!(live.group_copies(Some(0), KvCacheTier::Device, 1, 1320), 0);
}

fn in_group(event: Value, group: i64, kind: Value) -> Value {
    with(
        with(event, "group_idx", json!(group)),
        "kv_cache_spec_kind",
        kind,
    )
}

#[test]
fn main_group_discovery_counts_parent_restored_earlier_in_batch() {
    let restore_h = || store(&[1400], None, &[1, 2, 3, 4]);
    // A window-only rank whose main store restores 1400, then a main rank whose kindless store does.
    let ranks = [
        (
            in_group(restore_h(), 1, json!("sliding_window")),
            restore_h(),
        ),
        (
            store(&[1404], None, &[13, 14, 15, 16]),
            in_group(restore_h(), 0, Value::Null),
        ),
    ];
    for (first, restore) in ranks {
        let mut normalizer = Normalizer::new();
        let indexer = ChainIndexer::new();
        let w1 = indexer.intern("http://w1");
        let mut wb = WorkerIndexState::<HeldMap>::default();
        let mut live = LiveState::new();
        let mut event_id = 0;

        let malformed_p = with(wide_store(&[1401], None), "group_idx", json!(2));
        let child_of_p = store(&[1402], Some(1401), &[5, 6, 7, 8]);
        let child_of_h = with(
            store(&[1403], Some(1400), &[9, 10, 11, 12]),
            "group_idx",
            json!(2),
        );

        let b0 = normalize(
            &mut normalizer,
            one(vec![first, wide_store(&[1400], None), malformed_p]),
            0,
            &mut event_id,
        );
        let b1 = normalize(
            &mut normalizer,
            one(vec![restore, child_of_p, child_of_h]),
            1,
            &mut event_id,
        );
        for batch in [&b0, &b1] {
            apply_events(&batch.events, w1, &indexer, &mut wb);
            live.apply(batch);
        }

        assert_eq!(
            b1.events.len(),
            2,
            "child of dropped group-2 parent must drop once the restored 1400 lets the batch show group 2 as main"
        );
        assert_eq!(stored(&b1.events[0]).blocks[0].block_hash, 1400);
        assert_eq!(stored(&b1.events[1]).blocks[0].block_hash, 1403);
        assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
        assert_eq!(wb.counters.parentless_stores, 0);
        assert!(wb.blocks.contains_key(SequenceHash::from(1403i64)));
        assert_eq!(live.copies(Some(0), KvCacheTier::Device, 1402), 0);
    }
}

#[test]
fn pre_scan_keeps_window_rank_when_main_store_descends_from_dropped_kindless_store() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let window_h = in_group(
        store(&[1410], None, &[1, 2, 3, 4]),
        1,
        json!("sliding_window"),
    );
    let kindless_a = in_group(store(&[1411], None, &[5, 6, 7, 8]), 0, Value::Null);
    let kindless_c = in_group(store(&[1412], Some(1410), &[9, 10, 11, 12]), 0, Value::Null);
    let main_d = store(&[1413], Some(1412), &[13, 14, 15, 16]);
    let restore = store(
        &[1410, 1412, 1413],
        None,
        &[1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16],
    );

    let b0 = normalize(
        &mut normalizer,
        one(vec![window_h, wide_store(&[1410], None), kindless_a]),
        0,
        &mut event_id,
    );
    let b1 = normalize(
        &mut normalizer,
        one(vec![kindless_c, main_d]),
        1,
        &mut event_id,
    );
    let b2 = normalize(
        &mut normalizer,
        one(vec![remove(&[1411])]),
        2,
        &mut event_id,
    );
    for batch in [&b0, &b1, &b2] {
        apply_events(&batch.events, w1, &indexer, &mut wb);
        live.apply(batch);
    }

    assert!(
        b1.events.is_empty(),
        "both descendants of dropped 1410 must drop, so no main store commits the main switch"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 2);
    assert_eq!(wb.counters.parentless_stores, 0);
    assert!(
        wb.blocks.contains_key(SequenceHash::from(1410i64)),
        "worker keeps the window copy while no main store reaches it"
    );
    assert_eq!(b2.events.len(), 1);
    assert_eq!(
        removed(&b2.events[0]).group_idx,
        Some(0),
        "rank stayed window-only, so the kindless removal keeps its own group"
    );
    assert!(!wb.blocks.contains_key(SequenceHash::from(1411i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 1411), 0);

    let b3 = normalize(&mut normalizer, one(vec![restore]), 3, &mut event_id);
    let b4 = normalize(
        &mut normalizer,
        one(vec![remove(&[1413])]),
        4,
        &mut event_id,
    );
    let b5 = normalize(
        &mut normalizer,
        one(vec![remove(&[1413])]),
        5,
        &mut event_id,
    );
    for batch in [&b3, &b4] {
        apply_events(&batch.events, w1, &indexer, &mut wb);
        live.apply(batch);
    }
    assert_eq!(b3.events.len(), 1);
    assert!(
        b4.events.is_empty(),
        "dropped 1413 left a suppressed copy that its first removal consumes"
    );
    assert!(wb.blocks.contains_key(SequenceHash::from(1413i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 1413), 1);
    apply_events(&b5.events, w1, &indexer, &mut wb);
    live.apply(&b5);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1413i64)));
    assert_eq!(live.copies(Some(0), KvCacheTier::Device, 1413), 0);
}

#[test]
fn pre_scan_keeps_window_rank_when_main_store_descends_from_malformed_kindless_store() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    let window_w = |hash: i64| {
        in_group(
            store(&[hash], None, &[1, 2, 3, 4]),
            1,
            json!("sliding_window"),
        )
    };
    let malformed_p = in_group(wide_store(&[1421], None), 0, Value::Null);
    let main_child = store(&[1422], Some(1421), &[5, 6, 7, 8]);

    let b0 = normalize(&mut normalizer, one(vec![window_w(1420)]), 0, &mut event_id);
    let b1 = normalize(
        &mut normalizer,
        one(vec![malformed_p, main_child]),
        1,
        &mut event_id,
    );
    let b2 = normalize(&mut normalizer, one(vec![window_w(1423)]), 2, &mut event_id);

    assert_eq!(b0.events.len(), 1);
    assert!(b1.events.is_empty());
    assert_eq!(normalizer.counts().dropped(DropReason::DroppedParent), 1);
    assert_eq!(b2.events.len(), 1);
    assert_eq!(
        normalizer.counts().window_only_stores,
        2,
        "no main store was forwarded, so the next window store still signals a window-only rank"
    );
    assert_eq!(normalizer.counts().group_stores, 0);
    assert!(!stored(&b2.events[0]).blocks[0].token_ids.is_empty());
}

#[test]
fn window_rank_switches_to_main_only_with_forwarded_main_store() {
    let kindless = |group: i64, hash: i64, parent: Option<i64>| {
        in_group(
            store(&[hash], parent, &[hash as u32, 2, 3, 4]),
            group,
            Value::Null,
        )
    };
    let main = |hash: i64, parent: Option<i64>| store(&[hash], parent, &[hash as u32, 2, 3, 4]);
    let variants = [
        (
            "kindless parent in the main store's group",
            vec![kindless(0, 1472, Some(1470)), main(1473, Some(1472))],
        ),
        (
            "kindless parent in another unknown group",
            vec![kindless(5, 1472, Some(1470)), main(1473, Some(1472))],
        ),
        (
            "malformed kindless parent",
            vec![
                in_group(wide_store(&[1472], None), 0, Value::Null),
                main(1473, Some(1472)),
            ],
        ),
        (
            "root main store after the dropped ones",
            vec![
                kindless(0, 1472, Some(1470)),
                main(1473, Some(1472)),
                main(1474, None),
            ],
        ),
        (
            "main store of the group whose record drops its own parent",
            vec![
                main(1472, Some(1475)),
                with(main(1473, Some(1472)), "group_idx", json!(2)),
            ],
        ),
    ];
    for (name, batch) in variants {
        let mut normalizer = Normalizer::new();
        let mut live = LiveState::new();
        let mut event_id = 0;
        let window_h = in_group(main(1470, None), 1, json!("sliding_window"));
        let b0 = one(vec![
            window_h,
            wide_store(&[1470], None),
            with(wide_store(&[1475], None), "group_idx", json!(2)),
            kindless(0, 1471, None),
        ]);
        let mut main_forwarded = false;
        for (seq, value) in [b0, one(batch), one(vec![remove(&[1471])])]
            .into_iter()
            .enumerate()
        {
            let out = normalize(&mut normalizer, value, seq as u64, &mut event_id);
            live.apply(&out);
            main_forwarded |= out.events.iter().any(|event| {
                matches!(&event.data, Some(kv_cache_event::Data::Stored(stored))
                    if stored.kv_cache_spec_kind.as_deref() == Some("full_attention"))
            });
            assert_eq!(
                normalizer.ranks[&0].main_shown, main_forwarded,
                "{name}: batch {seq}"
            );
        }
        assert_eq!(
            live.copies(Some(0), KvCacheTier::Device, 1471)
                + live.group_copies(Some(0), KvCacheTier::Device, 1, 1471),
            0,
            "{name}: the snapshot state must follow the removal of 1471"
        );
    }
}

#[test]
fn invalid_index_removal_spares_lane_outside_its_mask() {
    let window = |hash: i64| {
        in_group(
            store(&[hash], None, &[hash as u32, 2, 3, 4]),
            1,
            json!("sliding_window"),
        )
    };
    let kindless_g5 = |event: Value| in_group(event, 5, Value::Null);
    let full = |hash: i64| store(&[hash], None, &[hash as u32, 2, 3, 4]);
    // The lane's group, the stores before the drop, the dropped store and its valid restore.
    let lanes = [
        (
            1u32,
            vec![window(1430)],
            in_group(wide_store(&[1431], None), 1, json!("sliding_window")),
            window(1431),
        ),
        (0, vec![full(1430)], wide_store(&[1431], None), full(1431)),
        (
            5,
            Vec::new(),
            kindless_g5(wide_store(&[1431], None)),
            kindless_g5(full(1431)),
        ),
    ];
    for (group, before, dropped, restore) in lanes {
        for named in [false, true] {
            let mask = if named { 1u64 << group } else { 0b100 };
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
            if !before.is_empty() {
                step(before.clone());
            }
            assert_eq!(step(vec![dropped.clone()]), (0, false));
            assert_eq!(step(vec![masked_rem]), (0, false));
            assert_eq!(step(vec![restore.clone()]), (1, true));
            assert_eq!(
                step(vec![remove_in(&[1431], group)]),
                (usize::from(named), !named),
                "group {group}, mask {mask:#b}: only a mask that names the group gives up its dropped copy"
            );
            assert!(!step(vec![remove_in(&[1431], group)]).1);
        }
    }
}

#[test]
fn main_lane_copies_trim_window_suppression_to_shared_budget() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut event_id = 0;

    let kindless = |group: i64| in_group(store(&[1440], None, &[1, 2, 3, 4]), group, Value::Null);
    let malformed_g1 = in_group(wide_store(&[1440], None), 1, json!("sliding_window"));
    let mut batches = vec![one(vec![kindless(1)]), one(vec![malformed_g1])];
    batches.extend((1..COPIES_CAP).map(|_| one(vec![kindless(2)])));
    batches.push(one(vec![remove_in(&[1440], 1)]));
    batches.extend((1..COPIES_CAP).map(|_| one(vec![remove_in(&[1440], 2)])));

    let forwarded: Vec<usize> = batches
        .into_iter()
        .enumerate()
        .map(|(seq, value)| {
            let batch = normalize(&mut normalizer, value, seq as u64, &mut event_id);
            apply_events(&batch.events, w1, &indexer, &mut wb);
            batch.events.len()
        })
        .collect();

    let cap = COPIES_CAP as usize;
    assert_eq!(
        forwarded[cap + 1],
        1,
        "eight live copies leave no budget for group 1's suppressed copy, so its removal is forwarded"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 0);
    assert_eq!(forwarded.iter().sum::<usize>(), 2 * cap);
    assert!(
        !wb.blocks.contains_key(SequenceHash::from(1440i64)),
        "COPIES_CAP removals must evict the block"
    );
}

#[test]
fn rejected_kindless_window_copy_consumes_its_own_suppression() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut live = LiveState::new();
    let mut event_id = 0;

    let batches = [
        one(vec![in_group(
            store(&[1450], None, &[1, 2, 3, 4]),
            1,
            Value::Null,
        )]),
        one(vec![in_group(
            wide_store(&[1451], None),
            1,
            json!("sliding_window"),
        )]),
        one(vec![in_group(
            store(&[1452], None, &[5, 6, 7, 8]),
            1,
            Value::Null,
        )]),
        one(vec![in_group(
            wide_store(&[1452], None),
            2,
            json!("sliding_window"),
        )]),
        one(vec![remove_in(&[1450, 1452], 1)]),
        one(vec![in_group(
            store(&[1452], None, &[5, 6, 7, 8]),
            2,
            json!("sliding_window"),
        )]),
        one(vec![remove_in(&[1452], 2)]),
        one(vec![remove_in(&[1452], 2)]),
    ];
    let out: Vec<_> = batches
        .into_iter()
        .enumerate()
        .map(|(seq, value)| {
            let batch = normalize(&mut normalizer, value, seq as u64, &mut event_id);
            apply_events(&batch.events, w1, &indexer, &mut wb);
            live.apply(&batch);
            (
                batch,
                wb.blocks.contains_key(SequenceHash::from(1452i64)),
                live.group_copies(Some(0), KvCacheTier::Device, 2, 1452),
            )
        })
        .collect();

    assert!(
        out[2].0.events.is_empty(),
        "unannounced group 1 rejects its kindless store"
    );
    assert_eq!(removed(&out[4].0.events[0]).block_hashes, vec![1450]);
    assert_eq!(out[5].0.events.len(), 1);
    assert!(
        out[6].0.events.is_empty(),
        "group 2's malformed copy is still suppressed after group 1 removed its own rejected copy"
    );
    assert_eq!(normalizer.counts().dropped(DropReason::SuppressedCopy), 1);
    assert!(
        out[6].1,
        "worker keeps 1452 while group 2 holds one more copy"
    );
    assert_eq!(out[6].2, 1);
    assert_eq!(out[7].0.events.len(), 1);
    assert!(!out[7].1);
    assert_eq!(out[7].2, 0);
}

#[test]
fn rejected_kindless_window_store_drops_its_window_children() {
    let mut normalizer = Normalizer::new();
    let indexer = ChainIndexer::new();
    let w1 = indexer.intern("http://w1");
    let mut wb = WorkerIndexState::<HeldMap>::default();
    let mut event_id = 0;

    let kindless = |hash: i64, parent: Option<i64>, tokens: &[u32]| {
        in_group(store(&[hash], parent, tokens), 1, Value::Null)
    };
    let window_child = |hash: i64, parent: i64| {
        in_group(
            store(&[hash], Some(parent), &[9, 10, 11, 12]),
            1,
            json!("sliding_window"),
        )
    };
    let rejected = one(vec![
        kindless(1461, None, &[1, 2, 3, 4]),
        in_group(wide_store(&[1462], None), 1, Value::Null),
        with(kindless(1463, None, &[]), "block_size", json!(0)),
        kindless(1464, Some(1460), &[]),
        kindless(1465, Some(1465), &[5, 6, 7, 8]),
    ]);
    let batches = [
        one(vec![in_group(
            wide_store(&[1460], None),
            1,
            json!("sliding_window"),
        )]),
        rejected,
        one(vec![window_child(1466, 1461), window_child(1467, 1462)]),
        one(vec![window_child(1468, 1463)]),
    ];
    let mut forwarded = Vec::new();
    for (seq, value) in batches.into_iter().enumerate() {
        let batch = normalize(&mut normalizer, value, seq as u64, &mut event_id);
        apply_events(&batch.events, w1, &indexer, &mut wb);
        forwarded.push(batch.events.len());
        if seq == 1 {
            let tracked = &normalizer.ranks[&0].window_omitted[&(KvCacheTier::Device as i32)];
            assert!(tracked.has_suppressed(1461) && tracked.has_suppressed(1462));
            assert!(
                !tracked.contains(1463),
                "offload placeholder records nothing"
            );
            assert!(tracked.contains(1464) && !tracked.has_suppressed(1464));
            assert!(tracked.contains(1465) && !tracked.has_suppressed(1465));
        }
    }

    assert_eq!(forwarded, [0, 0, 0, 1]);
    assert_eq!(
        normalizer.counts().dropped(DropReason::DroppedParent),
        2,
        "children of the rejected and of the malformed kindless store drop"
    );
    assert_eq!(wb.counters.parentless_stores, 1);
}
