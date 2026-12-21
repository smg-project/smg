use std::sync::Arc;

use kv_index::{
    compute_request_content_hashes, ApplyError, ChainBlockMap, ChainIndex, ContentHash, GroupViews,
    SequenceHash, StoredBlock, WorkerGroups,
};
use serde_json::{json, Value};
use smg_grpc_client::common_proto::KvCacheTier;
use smg_worker::kv_events::apply::{apply_events, BlockIndex, HeldBlocks, WorkerIndexState};

use super::{
    batch_from, is_residency_agent_event, normalize, one, store, with, DropReason, Normalizer,
    OmittedBlocks, OMITTED_BLOCKS_CAP,
};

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
fn cold_start_unknown_parent_still_indexes_in_chain_index() {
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
    assert_eq!(indexer.chain.current_size(), 2);
    assert_eq!(indexer.depth(w1, &[1, 2, 3, 4, 5, 6, 7, 8]), 2);
    assert_eq!(wb.counters.parentless_stores, 1);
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
