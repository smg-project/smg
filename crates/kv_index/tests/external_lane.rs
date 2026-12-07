//! Integration tests for the bounded shared external-tier lane in `ChainIndex` and
//! `ShardedChainIndex`.

use std::{sync::Arc, thread};

use kv_index::{
    ApplyError, ChainBlockMap, ChainIndex, ContentHash, SequenceHash, ShardedChainIndex,
    StoredBlock,
};

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}

/// Build `len` blocks of chain `stream` starting at `from`, salted by `engine_salt` for the
/// engine's `SequenceHash` while keeping `ContentHash` canonical across engines.
fn make_blocks(stream: u64, from: usize, len: usize, engine_salt: u64) -> Vec<StoredBlock> {
    (from..from + len)
        .map(|pos| {
            let content = mix((stream << 32) ^ (pos as u64 + 1));
            let seq = mix(content ^ engine_salt ^ ((pos as u64) << 48));
            StoredBlock {
                seq_hash: SequenceHash(seq),
                content_hash: ContentHash(content),
            }
        })
        .collect()
}

fn content_hashes(blocks: &[StoredBlock]) -> Vec<ContentHash> {
    blocks.iter().map(|b| b.content_hash).collect()
}

fn raw_hashes(blocks: &[StoredBlock]) -> Vec<u64> {
    blocks.iter().map(|b| b.content_hash.0).collect()
}

#[test]
fn arena_reuse_between_worker_and_external_allocates_single_run() {
    let index = ChainIndex::with_external_capacity(16, 1024);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    let chain = make_blocks(1, 0, 16, 0x1111);
    index.apply_stored(w0, &chain, None, &mut map0).unwrap();
    let stats_after_worker = index.stats();
    assert_eq!(stats_after_worker.runs_live, 1);
    assert_eq!(stats_after_worker.blocks_live, 16);

    // Storing the same chain in the shared external lane (even from another engine salt) must
    // reuse the exact same run and hash arrays without allocating new runs or arena words.
    let chain_alt_salt = make_blocks(1, 0, 16, 0x2222);
    let placed = index
        .apply_external_stored(w0, &chain_alt_salt, None, None)
        .unwrap();
    assert_eq!(placed, 16);

    let stats_after_ext = index.stats();
    assert_eq!(stats_after_ext.runs_live, 1);
    assert_eq!(stats_after_ext.blocks_live, 16);
    assert_eq!(stats_after_ext.arena_bytes, stats_after_worker.arena_bytes);
    assert_eq!(stats_after_ext.external_blocks_live, 16);

    // Worker evicting its local Device copy leaves the run alive for the shared external lane.
    index.apply_cleared(w0, &mut map0);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert!(index.is_empty());
    assert!(index.has_external_blocks());
    assert_eq!(index.external_block_count(), 16);
    assert_eq!(index.stats().runs_live, 1);

    let hashes = raw_hashes(&chain);
    assert_eq!(index.external_depth(&hashes, |&h| h), 16);
}

#[test]
fn external_only_blocks_do_not_perturb_worker_queries_or_counts() {
    let index = ChainIndex::with_external_capacity(16, 1024);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_blocks(7, 0, 12, 0xabcd);

    assert_eq!(
        index.apply_external_stored(w0, &chain, None, None).unwrap(),
        12
    );

    // All per-worker APIs must behave as if the index holds zero worker blocks.
    assert!(index.is_empty());
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.worker_block_count(w0), 0);
    assert!(index.has_external_blocks());
    assert_eq!(index.external_block_count(), 12);

    let ch = content_hashes(&chain);
    let rh = raw_hashes(&chain);
    assert!(index.find_matches(&ch, false).scores.is_empty());
    assert!(index.find_matches(&ch, true).scores.is_empty());

    let mut scored = Vec::new();
    index.score_into(&rh, |&h| h, false, |w, s| scored.push((w, s)));
    assert!(scored.is_empty());

    let mut kept = Vec::new();
    let within = [u64::MAX];
    index.deepest_into(&rh, |&h| h, &within, 4, |_| 0, &mut kept);
    assert!(kept.is_empty());

    // Single-walk external-aware query sees depth 12 even with `cap == 0` or empty `within`.
    assert_eq!(index.external_depth(&rh, |&h| h), 12);
    let (walked_zero_cap, ext_zero_cap) =
        index.deepest_with_external_into(&rh, |&h| h, &[], 0, |_| 0, &mut kept);
    assert_eq!(walked_zero_cap, 1);
    assert_eq!(ext_zero_cap, 12);
    assert!(kept.is_empty());

    let (walked_with_within, ext_with_within) =
        index.deepest_with_external_into(&rh, |&h| h, &within, 4, |_| 0, &mut kept);
    assert_eq!(walked_with_within, 1);
    assert_eq!(ext_with_within, 12);
    assert!(kept.is_empty());
}

#[test]
fn deterministic_tail_first_lru_eviction_and_50k_silent_eviction_churn() {
    // Part 1: Verify tail-first insertion preserves prefix heads without splitting on eviction.
    let index = ChainIndex::with_external_capacity(8, 10);
    let w0 = index.intern_worker("http://w0:8000").unwrap();

    let chain_a = make_blocks(10, 0, 8, 0x1010);
    index
        .apply_external_stored(w0, &chain_a, None, None)
        .unwrap();
    assert_eq!(index.external_block_count(), 8);

    // Adding a 5-block chain B forces eviction of 3 blocks from A. Tail-first order must evict
    // A[7], A[6], A[5] (the leaf tail), keeping A[0..5] intact with zero hole splits!
    let chain_b = make_blocks(20, 0, 5, 0x2020);
    index
        .apply_external_stored(w0, &chain_b, None, None)
        .unwrap();
    assert_eq!(index.external_block_count(), 10);
    assert_eq!(index.stats().external_evictions, 3);
    assert_eq!(index.stats().splits_by_hole, 0);
    assert_eq!(index.stats().external_splits_by_hole, 0);
    assert_eq!(index.external_depth(&raw_hashes(&chain_a), |&h| h), 5);
    assert_eq!(index.external_depth(&raw_hashes(&chain_b), |&h| h), 5);

    // Part 2: 50,000 silent-eviction churn steps (continuous external stores, zero removals).
    let cap = 256;
    let churn = ChainIndex::with_external_capacity(16, cap);
    let w = churn.intern_worker("http://w-churn:8000").unwrap();

    for step in 0..50_000u64 {
        let blocks = make_blocks(step + 1, 0, 4, step.wrapping_mul(31));
        let placed = churn.apply_external_stored(w, &blocks, None, None).unwrap();
        assert_eq!(placed, 4);
    }

    let stats = churn.stats();
    let (by_prefix, nodes, by_engine) = churn.debug_external_state_counts();
    assert_eq!(churn.external_block_count(), cap);
    assert_eq!(stats.external_blocks_live, cap);
    assert_eq!(by_prefix, cap);
    assert!(
        nodes <= cap,
        "node arena grew past capacity: {nodes} > {cap}"
    );
    assert!(
        by_engine <= cap,
        "engine alias map leaked under silent eviction: {by_engine} > {cap}"
    );
    assert_eq!(stats.external_evictions, 50_000 * 4 - cap);
    assert!(stats.runs_died > 40_000);
    assert!(stats.runs_free > 0);
    assert!(stats.arena_free_bytes > 0);
    assert!(
        stats.runs_live <= cap,
        "dead runs were not unlinked: runs_live={}",
        stats.runs_live
    );
}

#[test]
fn cross_engine_salted_dedup_and_decode_offload_local_map_chaining() {
    let index = ChainIndex::with_external_capacity(16, 1024);
    let prefill = index.intern_worker("http://prefill:8000").unwrap();
    let decode = index.intern_worker("http://decode:8000").unwrap();
    let mut decode_local = ChainBlockMap::new();

    // Prompt prefix [0..6] and decode tail [6..10].
    let prompt_prefill_salt = make_blocks(42, 0, 6, 0xAAAA_1111);
    let full_decode_salt = make_blocks(42, 0, 10, 0xBBBB_2222);

    // Prefill worker writes prompt [0..6] to shared external L3 under salt A.
    index
        .apply_external_stored(prefill, &prompt_prefill_salt, None, None)
        .unwrap();
    assert_eq!(index.external_block_count(), 6);

    // Decode worker holds prompt [0..6] locally under salt B (never wrote [0..6] to external),
    // and now offloads generated decode blocks [6..10] to external L3 referencing parent block 5
    // from its local `ChainBlockMap`!
    index
        .apply_stored(decode, &full_decode_salt[..6], None, &mut decode_local)
        .unwrap();
    let placed = index
        .apply_external_stored(
            decode,
            &full_decode_salt[6..10],
            Some(full_decode_salt[5].seq_hash),
            Some(&decode_local),
        )
        .unwrap();
    assert_eq!(placed, 4);
    assert_eq!(index.external_block_count(), 10);

    // Now the full 10-block chain is continuously matched in the shared external lane!
    let full_hashes = raw_hashes(&full_decode_salt);
    assert_eq!(index.external_depth(&full_hashes, |&h| h), 10);

    // Decode worker also re-storing [0..6] to external under salt B deduplicates against salt A
    // (total external_block_count remains 10, not 16) and does NOT perturb worker-local
    // `engine_conflicts`.
    let conflicts_before = index.stats().engine_conflicts;
    index
        .apply_external_stored(decode, &full_decode_salt[..6], None, None)
        .unwrap();
    assert_eq!(index.external_block_count(), 10);
    assert_eq!(
        index.stats().engine_conflicts,
        conflicts_before,
        "external cross-salt dedup must not increment worker-local engine_conflicts"
    );

    // Verify MAX_ENGINE_ALIASES cap: 12 distinct engines storing the exact same 2 blocks grow
    // `by_engine` by exactly 16 (8 aliases per block).
    let (_, _, by_engine_before) = index.debug_external_state_counts();
    let shared_2 = make_blocks(99, 0, 2, 0);
    for e in 0..12u64 {
        let salted = make_blocks(99, 0, 2, 0x5000 + e);
        index
            .apply_external_stored(e as u32, &salted, None, None)
            .unwrap();
    }
    assert_eq!(index.external_block_count(), 12);
    assert_eq!(index.external_depth(&raw_hashes(&shared_2), |&h| h), 2);
    let (by_prefix, _, by_engine_after) = index.debug_external_state_counts();
    assert_eq!(by_prefix, 12);
    assert_eq!(by_engine_after - by_engine_before, 2 * 8);
}

#[test]
fn mid_run_hole_splitting_and_content_path_invalidation() {
    let index = ChainIndex::with_external_capacity(8, 1024);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_blocks(55, 0, 10, 0x5555);
    let hashes = raw_hashes(&chain);

    index.apply_external_stored(w0, &chain, None, None).unwrap();
    assert_eq!(index.external_depth(&hashes, |&h| h), 10);

    // Mid-run removal of blocks [4, 5] splits the run at 6, keeping [0..4) and [6..10), without
    // perturbing worker-local `splits_by_hole`.
    index.apply_external_removed(w0, &[chain[4].seq_hash, chain[5].seq_hash]);
    assert_eq!(index.external_block_count(), 8);
    assert_eq!(index.external_depth(&hashes, |&h| h), 4);
    assert_eq!(index.stats().splits_by_hole, 0);

    // Passive lazy invalidation from block 2 invalidates blocks 2, 3 AND orphaned tail [6..10)
    // along the content path (total 6 blocks invalidated), leaving [0..2) intact.
    let invalidated = index.invalidate_external_from(&hashes, |&h| h, 2);
    assert_eq!(invalidated, 6);
    assert_eq!(index.external_block_count(), 2);
    assert_eq!(index.external_depth(&hashes, |&h| h), 2);
    assert_eq!(index.stats().external_invalidations, 6);

    // Full invalidation from block 0 clears the remaining [0..2) and unlinks all dead runs.
    let invalidated_rest = index.invalidate_external_from(&hashes, |&h| h, 0);
    assert_eq!(invalidated_rest, 2);
    assert_eq!(index.external_block_count(), 0);
    assert!(!index.has_external_blocks());
    assert_eq!(index.external_depth(&hashes, |&h| h), 0);
    assert_eq!(index.stats().runs_live, 0);
    assert_eq!(index.stats().external_invalidations, 8);
}

#[test]
fn worker_remove_and_id_reuse_isolates_external_aliases() {
    let index = ChainIndex::with_external_capacity(4, 1024);
    let w_a = index.intern_worker("http://worker-a:8000").unwrap();
    let mut map_a = ChainBlockMap::new();

    let chain_a = make_blocks(100, 0, 6, 0xCAFE);
    index.apply_stored(w_a, &chain_a, None, &mut map_a).unwrap();
    index
        .apply_external_stored(w_a, &chain_a, None, None)
        .unwrap();

    // Worker A departs: its local blocks are dropped and its ID slot is freed, but shared
    // external blocks survive.
    index.remove_worker(w_a, map_a);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.external_block_count(), 6);
    assert_eq!(index.external_depth(&raw_hashes(&chain_a), |&h| h), 6);

    // Worker B is interned and reuses Worker A's numeric slot.
    let w_b = index.intern_worker("http://worker-b:8000").unwrap();
    assert_eq!(w_b, w_a);
    assert_eq!(index.ids_reused(), 1);

    // Worker B issuing an external removal for Worker A's old `seq_hash` must be ignored because
    // Worker B has a fresh incarnation.
    index.apply_external_removed(w_b, &[chain_a[0].seq_hash, chain_a[1].seq_hash]);
    assert_eq!(index.external_block_count(), 6);
    assert_eq!(index.external_depth(&raw_hashes(&chain_a), |&h| h), 6);

    // Worker B trying to attach a child using Worker A's old `seq_hash` as parent must return
    // `ParentBlockNotFound`, not silently chain onto Worker A's prefix.
    let child_b = make_blocks(200, 0, 2, 0xBEEF);
    let err = index
        .apply_external_stored(w_b, &child_b, Some(chain_a[5].seq_hash), None)
        .unwrap_err();
    assert!(matches!(err, ApplyError::ParentBlockNotFound));
}

#[test]
fn single_walk_deepest_with_external_covers_local_vs_external_and_branching() {
    let index = ChainIndex::with_external_capacity(16, 1024);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();

    // Shared trunk [0..8].
    let trunk = make_blocks(70, 0, 8, 0x7000);
    // Branch B diverging at offset 4: [4b, 5b, 6b].
    let branch_b = make_blocks(71, 4, 3, 0x7100);
    // Tail continuing trunk after offset 8: [8..12].
    let tail = make_blocks(70, 8, 4, 0x7000);

    // w0 holds trunk[0..8]; w1 holds trunk[0..3] (partial).
    index.apply_stored(w0, &trunk, None, &mut map0).unwrap();
    index
        .apply_stored(w1, &trunk[..3], None, &mut map1)
        .unwrap();
    // External holds trunk[0..4] + branch_b[0..3] (total depth 7 along branch B),
    // while along trunk+tail external stops at 4 and w0 reaches 8.
    index
        .apply_external_stored(w0, &trunk[..4], None, None)
        .unwrap();
    index
        .apply_external_stored(w0, &branch_b, Some(trunk[3].seq_hash), None)
        .unwrap();

    let within = [(1u64 << w0) | (1u64 << w1)];
    let mut kept = Vec::new();

    // Query 1: trunk + tail -> w0=8, w1=3, external=4.
    let mut q_trunk = raw_hashes(&trunk);
    q_trunk.extend(raw_hashes(&tail));
    let (_walked, ext) =
        index.deepest_with_external_into(&q_trunk, |&h| h, &within, 4, |_| 0, &mut kept);
    kept.sort_unstable();
    assert_eq!(kept, vec![(w0, 8), (w1, 3)]);
    assert_eq!(ext, 4);

    // Query 2: trunk[..4] + branch_b -> w0=4, w1=3, external=7 (external deeper than all workers!).
    let mut q_branch = raw_hashes(&trunk[..4]);
    q_branch.extend(raw_hashes(&branch_b));
    let (_walked, ext_b) =
        index.deepest_with_external_into(&q_branch, |&h| h, &within, 4, |_| 0, &mut kept);
    kept.sort_unstable();
    assert_eq!(kept, vec![(w0, 4), (w1, 3)]);
    assert_eq!(ext_b, 7);

    // Query 3: dynamic set_external_capacity(0) disables and empties external without touching w0/w1.
    index.set_external_capacity(0);
    assert!(!index.has_external_blocks());
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.worker_block_count(w0), 8);
    assert_eq!(index.worker_block_count(w1), 3);
    let (_walked, ext_after_off) =
        index.deepest_with_external_into(&q_branch, |&h| h, &within, 4, |_| 0, &mut kept);
    kept.sort_unstable();
    assert_eq!(kept, vec![(w0, 4), (w1, 3)]);
    assert_eq!(ext_after_off, 0);
}

#[test]
fn sharded_chain_index_external_lane_forwarding_and_stats() {
    let sharded = ShardedChainIndex::with_external_capacity(2, 16, 64);
    let w0 = sharded.intern_worker_in(0, "http://s0-w0:8000").unwrap();
    let w1 = sharded.intern_worker_in(1, "http://s1-w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();

    let chain = make_blocks(300, 0, 8, 0x3000);
    sharded.apply_stored(w0, &chain, None, &mut map0).unwrap();
    sharded
        .apply_stored(w1, &chain[..4], None, &mut map1)
        .unwrap();

    // Shard 1 worker writes to the shared external lane (hosted on shard 0).
    assert_eq!(
        sharded
            .apply_external_stored(w1, &chain, None, Some(&map1))
            .unwrap(),
        8
    );
    assert!(sharded.has_external_blocks());
    assert_eq!(sharded.external_block_count(), 8);
    assert_eq!(sharded.external_capacity(), 64);
    assert_eq!(sharded.stats().external_blocks_live, 8);

    let hashes = raw_hashes(&chain);
    assert_eq!(sharded.external_depth(&hashes, |&h| h), 8);

    let mut kept = Vec::new();
    let set_bit = |mask: &mut Vec<u64>, global: u32| {
        let word = (global / 64) as usize;
        if mask.len() <= word {
            mask.resize(word + 1, 0);
        }
        mask[word] |= 1u64 << (global % 64);
    };
    let mut within = Vec::new();
    set_bit(&mut within, w0);
    let (_, ext) =
        sharded.deepest_with_external_into(&hashes, |&h| h, &within, 2, |_| 0, &mut kept);
    assert_eq!(kept, vec![(w0, 8)]);
    assert_eq!(ext, 8);

    // Multi-shard `within` with global worker IDs across BOTH shard 0 (`w0`) and shard 1 (`w1`):
    // both workers must be returned with their global IDs alongside shard 0's external depth.
    set_bit(&mut within, w1);
    let (_, ext_both) =
        sharded.deepest_with_external_into(&hashes, |&h| h, &within, 4, |_| 0, &mut kept);
    kept.sort_unstable();
    assert_eq!(kept, vec![(w0, 8), (w1, 4)]);
    assert_eq!(ext_both, 8);

    // Querying ONLY shard 1 (`w1`) must return `w1` (not shard-0 local worker 0!) and `ext == 8`.
    let mut within_s1 = Vec::new();
    set_bit(&mut within_s1, w1);
    let (_, ext_s1) =
        sharded.deepest_with_external_into(&hashes, |&h| h, &within_s1, 2, |_| 0, &mut kept);
    assert_eq!(kept, vec![(w1, 4)]);
    assert_eq!(ext_s1, 8);

    // Cap = 1 across shards keeps strictly deepest holder (`w0` at depth 8 over `w1` at depth 4).
    let (_, ext_cap1) =
        sharded.deepest_with_external_into(&hashes, |&h| h, &within, 1, |_| 0, &mut kept);
    assert_eq!(kept, vec![(w0, 8)]);
    assert_eq!(ext_cap1, 8);

    assert_eq!(sharded.invalidate_external_from(&hashes, |&h| h, 5), 3);
    assert_eq!(sharded.external_block_count(), 5);
    assert_eq!(sharded.external_depth(&hashes, |&h| h), 5);
    assert_eq!(sharded.stats().external_invalidations, 3);

    sharded.clear_external();
    assert_eq!(sharded.external_block_count(), 0);
    assert_eq!(sharded.worker_block_count(w0), 8);
    assert_eq!(sharded.worker_block_count(w1), 4);
}

#[test]
fn concurrent_worker_external_writers_and_lock_free_readers() {
    let index = Arc::new(ChainIndex::with_external_capacity(16, 128));
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let w2 = index.intern_worker("http://w2:8000").unwrap();

    // Shared pool of 32 chains of 8 blocks each.
    let chains: Arc<Vec<Vec<StoredBlock>>> = Arc::new(
        (0..32u64)
            .map(|stream| make_blocks(stream + 1, 0, 8, stream * 17 + 3))
            .collect(),
    );

    let mut handles = Vec::new();

    // Worker writers (local Device/Host lane).
    for (tid, worker) in [(0usize, w0), (1usize, w1)] {
        let index = Arc::clone(&index);
        let chains = Arc::clone(&chains);
        handles.push(thread::spawn(move || {
            let mut map = ChainBlockMap::new();
            for iter in 0..800usize {
                let chain = &chains[(iter + tid * 7) % chains.len()];
                let _ = index.apply_stored(worker, chain, None, &mut map);
                if iter % 5 == 0 {
                    let victim = &chains[(iter + 3) % chains.len()];
                    index.apply_removed(
                        worker,
                        &[victim[3].seq_hash, victim[7].seq_hash],
                        &mut map,
                    );
                }
                if iter % 100 == 99 {
                    index.apply_cleared(worker, &mut map);
                }
            }
            index.apply_cleared(worker, &mut map);
        }));
    }

    // External writers (stores, removals, invalidations, capacity churn).
    for ext_tid in 0..2usize {
        let index = Arc::clone(&index);
        let chains = Arc::clone(&chains);
        handles.push(thread::spawn(move || {
            let worker = if ext_tid == 0 { w2 } else { w1 };
            for iter in 0..800usize {
                let chain = &chains[(iter * 3 + ext_tid * 11) % chains.len()];
                let _ = index.apply_external_stored(worker, chain, None, None);
                if iter % 7 == 0 {
                    let victim = &chains[(iter + 5) % chains.len()];
                    index.apply_external_removed(worker, &[victim[4].seq_hash]);
                }
                if iter % 13 == 0 {
                    let target = &chains[(iter + 2) % chains.len()];
                    let hashes = raw_hashes(target);
                    let _ = index.invalidate_external_from(&hashes, |&h| h, 3);
                }
            }
        }));
    }

    // Lock-free readers running `external_depth` and `deepest_with_external_into`.
    for reader_id in 0..4usize {
        let index = Arc::clone(&index);
        let chains = Arc::clone(&chains);
        handles.push(thread::spawn(move || {
            let within = [u64::MAX];
            let mut kept = Vec::with_capacity(4);
            for iter in 0..2000usize {
                let chain = &chains[(iter + reader_id * 5) % chains.len()];
                let hashes = raw_hashes(chain);
                let d1 = index.external_depth(&hashes, |&h| h);
                assert!(d1 <= hashes.len() as u32);
                let (_walked, d2) =
                    index.deepest_with_external_into(&hashes, |&h| h, &within, 4, |_| 0, &mut kept);
                assert!(d2 <= hashes.len() as u32);
                for &(_, score) in &kept {
                    assert!(score <= hashes.len() as u32);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    // Post-stress consistency checks: external count strictly <= capacity, zero leak after clear.
    let (by_prefix, nodes, _) = index.debug_external_state_counts();
    assert_eq!(index.external_block_count(), by_prefix);
    assert!(by_prefix <= 128);
    assert!(nodes <= 128);

    index.clear_external();
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.current_size(), 0);
    assert!(index.is_empty());
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn diverging_decode_offload_inside_local_run_is_reachable() {
    let index = ChainIndex::with_external_capacity(8, 1024);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    // Local worker holds [0..10) with ext == 0.
    let local_chain = make_blocks(500, 0, 10, 0x5000);
    index
        .apply_stored(w0, &local_chain, None, &mut map0)
        .unwrap();

    // Offload a diverging branch [6b, 7b] at offset 6 (parent = block 5) via `local_map`
    // while `ext == 0 < offset == 6`. Must hang off the run at offset 6, never offset 0 of a
    // suffix.
    let diverging_tail = make_blocks(501, 6, 2, 0x5001);
    let placed = index
        .apply_external_stored(
            w0,
            &diverging_tail,
            Some(local_chain[5].seq_hash),
            Some(&map0),
        )
        .unwrap();
    assert_eq!(placed, 2);

    // Also test diverging offload when `ext == 4 < offset == 7` (partial external prefix on the
    // same run, diverging at offset 7).
    index
        .apply_external_stored(w0, &local_chain[..4], None, None)
        .unwrap();
    let diverging_tail_2 = make_blocks(502, 7, 2, 0x5002);
    assert_eq!(
        index
            .apply_external_stored(
                w0,
                &diverging_tail_2,
                Some(local_chain[6].seq_hash),
                Some(&map0),
            )
            .unwrap(),
        2
    );

    // Now store [0..7) in external so both diverging branches become reachable from ROOT.
    index
        .apply_external_stored(w0, &local_chain[..7], None, None)
        .unwrap();

    let mut q1 = raw_hashes(&local_chain[..6]);
    q1.extend(raw_hashes(&diverging_tail));
    assert_eq!(index.external_depth(&q1, |&h| h), 8);

    let within = [1u64 << w0];
    let mut kept = Vec::new();
    let (_walked, ext1) =
        index.deepest_with_external_into(&q1, |&h| h, &within, 4, |_| 0, &mut kept);
    assert_eq!(ext1, 8);
    assert_eq!(kept, vec![(w0, 6)]);

    let mut q2 = raw_hashes(&local_chain[..7]);
    q2.extend(raw_hashes(&diverging_tail_2));
    assert_eq!(index.external_depth(&q2, |&h| h), 9);
    let (_walked, ext2) =
        index.deepest_with_external_into(&q2, |&h| h, &within, 4, |_| 0, &mut kept);
    assert_eq!(ext2, 9);
    assert_eq!(kept, vec![(w0, 7)]);
}

#[test]
fn sharded_shard1_decode_offload_chains_onto_shard0_external_prefix() {
    let sharded = ShardedChainIndex::with_external_capacity(2, 16, 128);
    let prefill = sharded
        .intern_worker_in(0, "http://prefill-s0:8000")
        .unwrap();
    let decode = sharded
        .intern_worker_in(1, "http://decode-s1:8000")
        .unwrap();
    let mut decode_local = ChainBlockMap::new();

    let prompt_prefill = make_blocks(600, 0, 6, 0xAAAA);
    let full_decode = make_blocks(600, 0, 10, 0xBBBB);

    // Prefill on shard 0 writes prompt [0..6) to shared external lane.
    assert_eq!(
        sharded
            .apply_external_stored(prefill, &prompt_prefill, None, None)
            .unwrap(),
        6
    );

    // Decode on shard 1 holds [0..6) locally under salt B and offloads [6..10) referencing its
    // local block 5 via `decode_local`.
    sharded
        .apply_stored(decode, &full_decode[..6], None, &mut decode_local)
        .unwrap();
    let placed = sharded
        .apply_external_stored(
            decode,
            &full_decode[6..10],
            Some(full_decode[5].seq_hash),
            Some(&decode_local),
        )
        .unwrap();
    assert_eq!(placed, 4);
    assert_eq!(sharded.external_block_count(), 10);
    assert_eq!(
        sharded.external_depth(&raw_hashes(&full_decode), |&h| h),
        10
    );
}

#[test]
fn stale_twin_hash_local_map_entry_rejected_for_external_parent() {
    let index = ChainIndex::with_external_capacity(8, 128);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();

    // w0 stores [0..4) under primary hashes, then files a twin seq_hash on block 3.
    let chain0 = make_blocks(700, 0, 4, 0x1111);
    index.apply_stored(w0, &chain0, None, &mut map0).unwrap();
    let twin_block3 = StoredBlock {
        seq_hash: SequenceHash(0xDEAD_BEEF_CAFE_0003),
        content_hash: chain0[3].content_hash,
    };
    index
        .apply_stored(w0, &[twin_block3], Some(chain0[2].seq_hash), &mut map0)
        .unwrap();

    // Removing the primary hashes unlinks w0's run, while `twin_block3.seq_hash` stays in `map0`.
    let primaries: Vec<SequenceHash> = chain0.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &primaries, &mut map0);
    assert_eq!(index.worker_block_count(w0), 0);

    // w1 stores an unrelated chain, reusing the freed run header slot.
    let chain1 = make_blocks(701, 0, 4, 0x2222);
    index.apply_stored(w1, &chain1, None, &mut map1).unwrap();

    // w0 attempting to offload an external tail using the stale twin hash from `map0` must be
    // rejected (`ParentBlockNotFound`), never chaining onto w1's reincarnated run.
    let tail = make_blocks(702, 4, 2, 0x3333);
    let err = index
        .apply_external_stored(w0, &tail, Some(twin_block3.seq_hash), Some(&map0))
        .unwrap_err();
    assert!(matches!(err, ApplyError::ParentBlockNotFound));
    assert_eq!(index.external_block_count(), 0);
}

#[test]
fn same_worker_recycled_slot_stale_twin_rejected_while_split_parent_resolves() {
    let index = ChainIndex::with_external_capacity(8, 128);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();

    // w0 stores [0..4) under primary hashes, then files a twin seq_hash on block 3.
    let chain0 = make_blocks(710, 0, 4, 0x1111);
    index.apply_stored(w0, &chain0, None, &mut map0).unwrap();
    let twin_block3 = StoredBlock {
        seq_hash: SequenceHash(0xDEAD_BEEF_CAFE_7103),
        content_hash: chain0[3].content_hash,
    };
    index
        .apply_stored(w0, &[twin_block3], Some(chain0[2].seq_hash), &mut map0)
        .unwrap();

    // Remove primary hashes so the run dies and its slab slot is freed, leaving `twin_block3`
    // stale in `map0`. Now let the SAME worker `w0` store an unrelated replacement chain into the
    // recycled run slot.
    let primaries: Vec<SequenceHash> = chain0.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &primaries, &mut map0);
    let replacement = make_blocks(711, 0, 4, 0x2222);
    index
        .apply_stored(w0, &replacement, None, &mut map0)
        .unwrap();

    // Generation validation must reject the stale twin even though `w0` owns the recycled slot!
    let tail = make_blocks(712, 4, 2, 0x3333);
    let err = index
        .apply_external_stored(w0, &tail, Some(twin_block3.seq_hash), Some(&map0))
        .unwrap_err();
    assert!(matches!(err, ApplyError::ParentBlockNotFound));
    assert_eq!(index.external_block_count(), 0);

    // Meanwhile, a valid parent whose run was SPLIT (not recycled) must still resolve cleanly.
    // Force a split of `replacement` at offset 2 by having w1 store `replacement[..2]` and w0
    // remove `replacement[1]`.
    index
        .apply_stored(w1, &replacement[..2], None, &mut map1)
        .unwrap();
    index.apply_removed(w0, &[replacement[1].seq_hash], &mut map0);
    let placed = index
        .apply_external_stored(w0, &tail, Some(replacement[3].seq_hash), Some(&map0))
        .unwrap();
    assert_eq!(placed, 2);
    assert_eq!(index.external_block_count(), 2);
}

#[test]
fn capacity_one_chained_stores_do_not_leak_ancestors() {
    let index = ChainIndex::with_external_capacity(4, 1);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    // Chain 64 single-block external-only stores under `capacity == 1`: a child under an already
    // depth-1 parent requires `base_chain_len + 1 == 2 > cap`, so the child is refused cleanly
    // without leaking ancestors or unbounded runs in the slab.
    let chain = make_blocks(800, 0, 64, 0x8000);
    index
        .apply_external_stored(w0, &chain[0..1], None, None)
        .unwrap();
    assert_eq!(index.external_block_count(), 1);
    assert_eq!(index.debug_external_ancestor_count(), 0);
    assert_eq!(index.stats().runs_live, 1);

    // Storing block 1 under block 0 at `capacity == 1` exceeds the prefix-tree budget
    // (`base_chain_len = 1 >= cap = 1`), so block 1 is refused cleanly and block 0 stays bounded.
    let placed = index
        .apply_external_stored(w0, &chain[1..2], Some(chain[0].seq_hash), None)
        .unwrap();
    assert_eq!(placed, 0);
    assert_eq!(index.external_block_count(), 1);
    assert_eq!(index.debug_external_ancestor_count(), 0);
    assert_eq!(index.stats().runs_live, 1);

    // Repeat 100 root-to-child pairs to verify slab/arena stay strictly bounded.
    for i in 0..100u64 {
        let pair = make_blocks(801 + i, 0, 2, 0x9000 + i);
        index
            .apply_external_stored(w0, &pair[0..1], None, None)
            .unwrap();
        let _ = index
            .apply_external_stored(w0, &pair[1..2], Some(pair[0].seq_hash), None)
            .unwrap();
        assert!(index.stats().runs_live <= 1);
    }

    // Even when a worker holds ancestor block 0 locally, the external prefix-tree budget applies
    // uniformly (`base_chain_len = 1 >= cap = 1`): block 1 is not retained while block 0 stays
    // intact for the worker.
    let shared = make_blocks(950, 0, 2, 0x9500);
    index
        .apply_stored(w0, &shared[0..1], None, &mut map0)
        .unwrap();
    index
        .apply_external_stored(w0, &shared[0..1], None, None)
        .unwrap();
    let placed = index
        .apply_external_stored(w0, &shared[1..2], Some(shared[0].seq_hash), Some(&map0))
        .unwrap();
    assert_eq!(placed, 0);
    assert_eq!(index.external_block_count(), 1);
    assert_eq!(index.debug_external_ancestor_count(), 0);
    assert_eq!(index.worker_block_count(w0), 1);
}

#[test]
fn sharded_nonzero_shard_decode_offload_with_local_only_parent_matches_shard_zero() {
    let sharded = ShardedChainIndex::with_external_capacity(4, 16, 256);
    let prefill = sharded
        .intern_worker_in(0, "http://prefill-s0:8000")
        .unwrap();
    let decode = sharded
        .intern_worker_in(2, "http://decode-s2:8000")
        .unwrap();
    assert_eq!(ShardedChainIndex::shard_of(decode), 2);

    let full_prefill = make_blocks(960, 0, 10, 0xA000);
    let full_decode = make_blocks(960, 0, 10, 0xB000);
    let mut decode_local = ChainBlockMap::new();

    // Decode on shard 2 holds [0..6) ONLY in its local lane (shard 0 has NEVER seen [0..6) yet!).
    sharded
        .apply_stored(decode, &full_decode[..6], None, &mut decode_local)
        .unwrap();
    assert_eq!(sharded.external_block_count(), 0);

    // Offloading [6..10) referencing local-only parent block 5 must succeed identically to shard 0.
    let placed = sharded
        .apply_external_stored(
            decode,
            &full_decode[6..10],
            Some(full_decode[5].seq_hash),
            Some(&decode_local),
        )
        .unwrap();
    assert_eq!(placed, 4);
    assert_eq!(sharded.external_block_count(), 4);
    // Until [0..6) itself enters L3, leading external depth is 0 (matching shard-0 local-only
    // parent semantics).
    assert_eq!(sharded.external_depth(&raw_hashes(&full_decode), |&h| h), 0);

    // Once prefill later stores [0..6) to L3, the whole [0..10) chain connects seamlessly!
    sharded
        .apply_external_stored(prefill, &full_prefill[..6], None, None)
        .unwrap();
    assert_eq!(sharded.external_block_count(), 10);
    assert_eq!(
        sharded.external_depth(&raw_hashes(&full_decode), |&h| h),
        10
    );

    // Clearing external reclaims every external & bridge run on shard 0 cleanly.
    sharded.clear_external();
    assert_eq!(sharded.external_block_count(), 0);
    assert_eq!(sharded.shard(0).stats().runs_live, 0);
}

#[test]
fn invalidate_external_from_reentrant_hash_callback_does_not_deadlock() {
    let index = ChainIndex::with_external_capacity(4, 128);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_blocks(970, 0, 6, 0x9700);
    let hashes = raw_hashes(&chain);
    index.apply_external_stored(w0, &chain, None, None).unwrap();

    // Callback re-enters `debug_external_state_counts()` (which locks `external.state`): must not
    // deadlock because prefix keys are computed before locking.
    let invalidated = index.invalidate_external_from(
        &hashes,
        |&h| {
            let (by_prefix, _, _) = index.debug_external_state_counts();
            assert_eq!(by_prefix, 6);
            h
        },
        2,
    );
    assert_eq!(invalidated, 4);
    assert_eq!(index.external_block_count(), 2);
}

#[test]
fn is_empty_remains_true_during_concurrent_external_store_and_clear() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    let index = Arc::new(ChainIndex::with_external_capacity(4, 128));
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let stop = Arc::new(AtomicBool::new(false));

    let idx_w = Arc::clone(&index);
    let stop_w = Arc::clone(&stop);
    let writer = thread::spawn(move || {
        let chain = make_blocks(980, 0, 8, 0x9800);
        while !stop_w.load(Ordering::Relaxed) {
            let _ = idx_w.apply_external_stored(w0, &chain, None, None);
            idx_w.clear_external();
        }
    });

    // No worker ever holds a block, so `is_empty()` must NEVER return `false`.
    for _ in 0..5_000 {
        assert!(
            index.is_empty(),
            "is_empty() transiently returned false on an external-only tree"
        );
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();
}

#[test]
fn deferred_incarnation_preserved_across_disable_remove_reenable() {
    let index = ChainIndex::new();
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    // Enable external lane lazily (allocates incarnation array on first enablement).
    index.set_external_capacity(64);
    let chain = make_blocks(990, 0, 4, 0x9900);
    index.apply_external_stored(w0, &chain, None, None).unwrap();
    assert_eq!(index.external_block_count(), 4);

    // Disable external lane, remove worker `w0`, re-intern a new worker reusing slot `w0`, and
    // re-enable external lane: incarnation must have bumped and stayed preserved.
    index.set_external_capacity(0);
    index.remove_worker(w0, map0);
    map0 = ChainBlockMap::new();
    let w0_reused = index.intern_worker("http://w0-reused:8000").unwrap();
    assert_eq!(w0_reused, w0);
    index.set_external_capacity(64);
    index
        .apply_stored(w0_reused, &chain, None, &mut map0)
        .unwrap();
    index
        .apply_external_stored(w0_reused, &chain, None, None)
        .unwrap();
    assert_eq!(index.external_block_count(), 4);
}

#[test]
fn explicit_removal_preserves_ancestor_eviction_cascade_across_gap() {
    let index = ChainIndex::with_external_capacity(4, 3);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_blocks(1000, 0, 3, 0xA100);

    // Store A -> B -> C as separate single-block calls so each is a distinct external node.
    index
        .apply_external_stored(w0, &chain[0..1], None, None)
        .unwrap();
    index
        .apply_external_stored(w0, &chain[1..2], Some(chain[0].seq_hash), None)
        .unwrap();
    index
        .apply_external_stored(w0, &chain[2..3], Some(chain[1].seq_hash), None)
        .unwrap();
    assert_eq!(index.external_block_count(), 3);

    // Explicitly remove middle node B: C remains live, bridged directly to grandparent A.
    index.apply_external_removed(w0, &[chain[1].seq_hash]);
    assert_eq!(index.external_block_count(), 2);

    // Lower capacity to 1: A (oldest LRU head) is evicted and must cascade through the removed B
    // gap to also evict C, reclaiming every holderless run cleanly.
    index.set_external_capacity(1);
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn alternating_store_and_remove_cannot_leak_holderless_ancestors() {
    let index = ChainIndex::with_external_capacity(4, 2);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_blocks(1010, 0, 64, 0xA200);

    // Store block 0, then repeatedly store block i+1 under block i and remove block i:
    // without pinned-ancestor accounting, removing the parent would let holderless runs grow
    // unbounded while live_blocks stayed <= 2.
    index
        .apply_external_stored(w0, &chain[0..1], None, None)
        .unwrap();
    for i in 0..60 {
        let _ =
            index.apply_external_stored(w0, &chain[i + 1..i + 2], Some(chain[i].seq_hash), None);
        index.apply_external_removed(w0, &[chain[i].seq_hash]);
        assert!(
            index.stats().runs_live <= 2,
            "holderless ancestor leak at step {i}: runs_live={}",
            index.stats().runs_live
        );
    }
    index.clear_external();
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn sharded_bridge_parent_chain_is_bounded_by_external_capacity() {
    let sharded = ShardedChainIndex::with_external_capacity(4, 16, 4);
    let decode = sharded
        .intern_worker_in(2, "http://decode-s2-bounded:8000")
        .unwrap();
    assert_eq!(ShardedChainIndex::shard_of(decode), 2);

    let full = make_blocks(1020, 0, 12, 0xA300);
    let mut local_map = ChainBlockMap::new();
    // Decode on shard 2 holds 8 local-only blocks, exceeding shard 0's `external_capacity = 4`.
    sharded
        .apply_stored(decode, &full[..8], None, &mut local_map)
        .unwrap();

    // Offloading [8..12) would require an 8-block holderless bridge on shard 0 (>= capacity 4),
    // so shard 0 refuses the bridge cleanly without allocating unbounded bridge runs.
    let placed = sharded
        .apply_external_stored(
            decode,
            &full[8..12],
            Some(full[7].seq_hash),
            Some(&local_map),
        )
        .unwrap();
    assert_eq!(placed, 0);
    assert_eq!(sharded.external_block_count(), 0);
    assert_eq!(sharded.shard(0).stats().runs_live, 0);
}

#[test]
fn worker_leaf_appends_in_place_even_when_externally_covered() {
    let index = ChainIndex::with_external_capacity(4, 64);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let chain = make_blocks(1030, 0, 3, 0xA400);

    // Worker stores block 0, which also becomes covered by the external lane (`external == 1`).
    index
        .apply_stored(w0, &chain[0..1], None, &mut map0)
        .unwrap();
    index
        .apply_external_stored(w0, &chain[0..1], None, None)
        .unwrap();
    assert_eq!(index.stats().runs_live, 1);

    // Worker appends blocks [1..3) to its own leaf: must extend in place (still 1 run!) without
    // bumping `external` past 1.
    index
        .apply_stored(w0, &chain[1..3], Some(chain[0].seq_hash), &mut map0)
        .unwrap();
    assert_eq!(index.stats().runs_live, 1);
    let hashes = raw_hashes(&chain);
    let within = [1u64 << w0];
    let mut winners = Vec::new();
    let (matched_workers, ext_depth) =
        index.deepest_with_external_into(&hashes, |&h| h, &within, 1, |_| 0, &mut winners);
    assert_eq!(matched_workers, 1);
    assert_eq!(winners, vec![(w0, 3)]);
    assert_eq!(ext_depth, 1);
}

#[test]
fn external_store_never_perturbs_worker_landing_mismatches_and_tracks_external_diagnostics() {
    let index = ChainIndex::with_external_capacity(4, 64);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let chain = make_blocks(1040, 0, 4, 0xA500);

    index.apply_stored(w0, &chain, None, &mut map0).unwrap();
    assert_eq!(index.stats().landing_mismatches, 0);

    // Non-vacuous `!landing_holds` probe: match `chain[0]` and `chain[1]` by `seq_hash` (`matched
    // == 2`) while corrupting `chain[1].content_hash` so `content_eq(1)` is false and `match_run`
    // enters `!landing_holds`. Worker `landing_mismatches` must remain 0.
    let mismatch_pair = [
        chain[0],
        StoredBlock {
            seq_hash: chain[1].seq_hash,
            content_hash: ContentHash(chain[1].content_hash.0 ^ 0xFFFF_FFFF),
        },
    ];
    index
        .apply_external_stored(w0, &mismatch_pair, None, None)
        .unwrap();
    assert_eq!(index.stats().landing_mismatches, 0);

    // Salted external store matching `chain`'s content with a different worker's `seq_hash` records
    // `external_engine_conflicts` without perturbing worker-local `engine_conflicts`.
    let salted = make_blocks(1040, 0, 4, 0xB500);
    index
        .apply_external_stored(w1, &salted, None, None)
        .unwrap();
    let after_conflict = index.stats();
    assert_eq!(after_conflict.engine_conflicts, 0);
    assert!(after_conflict.external_engine_conflicts > 0);

    // Removing a middle external block (`salted[1]`) splits the run externally and increments
    // `external_splits_by_hole` without perturbing worker-local `splits_by_hole`.
    index.apply_external_removed(w1, &[salted[1].seq_hash]);
    let after_split = index.stats();
    assert_eq!(after_split.splits_by_hole, 0);
    assert!(after_split.external_splits_by_hole > 0);
}

#[test]
fn is_empty_remains_false_during_cross_worker_handoff_and_external_churn() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    let index = Arc::new(ChainIndex::with_external_capacity(4, 64));
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let w_ext = index.intern_worker("http://w-ext:8000").unwrap();

    // Seed `w0` before spawning readers so at least one worker holds blocks at every instant.
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();
    let local_chain0 = make_blocks(1050, 0, 4, 0xA600);
    let local_chain1 = make_blocks(1050, 0, 4, 0xA601);
    index
        .apply_stored(w0, &local_chain0, None, &mut map0)
        .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let idx_handoff = Arc::clone(&index);
    let stop_handoff = Arc::clone(&stop);
    let handoff = thread::spawn(move || {
        while !stop_handoff.load(Ordering::Relaxed) {
            // Overlap `w1` store BEFORE `w0` clear, then `w0` store BEFORE `w1` clear: total
            // worker blocks is strictly >= 4 at every linearizable point.
            idx_handoff
                .apply_stored(w1, &local_chain1, None, &mut map1)
                .unwrap();
            idx_handoff.apply_cleared(w0, &mut map0);
            idx_handoff
                .apply_stored(w0, &local_chain0, None, &mut map0)
                .unwrap();
            idx_handoff.apply_cleared(w1, &mut map1);
        }
    });

    let idx_ext = Arc::clone(&index);
    let stop_ext = Arc::clone(&stop);
    let ext_writer = thread::spawn(move || {
        let ext_chain = make_blocks(1051, 0, 8, 0xA700);
        while !stop_ext.load(Ordering::Relaxed) {
            let _ = idx_ext.apply_external_stored(w_ext, &ext_chain, None, None);
            idx_ext.clear_external();
        }
    });

    // At least one of `w0` / `w1` holds 4 local blocks throughout, so `is_empty()` must NEVER
    // return `true` even during overlapping cross-worker store/clear handoffs + external churn.
    for _ in 0..5_000 {
        assert!(
            !index.is_empty(),
            "is_empty() transiently returned true during cross-worker handoff"
        );
    }
    stop.store(true, Ordering::Relaxed);
    handoff.join().unwrap();
    ext_writer.join().unwrap();
}

#[test]
fn ancestor_restore_preserves_cascade_multi_gap_and_fanout_accounting() {
    // Part A: A -> B -> C, remove root A (A becomes retained ancestor), re-store A (promotes
    // ancestor back to live without losing A -> B edge), then evict A -> must cascade through B
    // and C cleanly.
    let index = ChainIndex::with_external_capacity(4, 3);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_blocks(1070, 0, 3, 0xAB00);
    index
        .apply_external_stored(w0, &chain[0..1], None, None)
        .unwrap();
    index
        .apply_external_stored(w0, &chain[1..2], Some(chain[0].seq_hash), None)
        .unwrap();
    index
        .apply_external_stored(w0, &chain[2..3], Some(chain[1].seq_hash), None)
        .unwrap();

    index.apply_external_removed(w0, &[chain[0].seq_hash]);
    assert_eq!(index.external_block_count(), 2);
    assert_eq!(index.debug_external_ancestor_count(), 1);

    // Re-storing A at `cap == 3` promotes ancestor A back to live (net budget delta 0) and keeps
    // A -> B -> C intact.
    index
        .apply_external_stored(w0, &chain[0..1], None, None)
        .unwrap();
    assert_eq!(index.external_block_count(), 3);
    assert_eq!(index.debug_external_ancestor_count(), 0);

    // Evicting A (by lowering capacity below 3 and touching B/C so A is LRU head) must cascade to
    // B and C, reclaiming all runs cleanly.
    index
        .apply_external_stored(w0, &chain[1..2], Some(chain[0].seq_hash), None)
        .unwrap();
    index
        .apply_external_stored(w0, &chain[2..3], Some(chain[1].seq_hash), None)
        .unwrap();
    index.set_external_capacity(2);
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.debug_external_ancestor_count(), 0);
    assert_eq!(index.stats().runs_live, 0);

    // Part B: X(local) -> A -> B -> C; remove B and A (3 ancestors: X, A, B), then store X ->
    // `ancestors` drops from 3 to 2 (A and B remain). Make X the oldest LRU entry before
    // shrinking capacity so X is genuinely evicted first and unconditionally cascades through
    // ancestors A and B to reclaim C (even while X stays locally held by the worker).
    let index2 = ChainIndex::with_external_capacity(4, 8);
    let w0 = index2.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let four = make_blocks(1071, 0, 4, 0xAC00);
    index2
        .apply_stored(w0, &four[0..1], None, &mut map0)
        .unwrap();
    index2
        .apply_external_stored(w0, &four[1..2], Some(four[0].seq_hash), Some(&map0))
        .unwrap();
    index2
        .apply_external_stored(w0, &four[2..3], Some(four[1].seq_hash), None)
        .unwrap();
    index2
        .apply_external_stored(w0, &four[3..4], Some(four[2].seq_hash), None)
        .unwrap();
    index2.apply_external_removed(w0, &[four[2].seq_hash]);
    index2.apply_external_removed(w0, &[four[1].seq_hash]);
    assert_eq!(index2.external_block_count(), 1);
    assert_eq!(index2.debug_external_ancestor_count(), 3);

    // Storing X externally promotes X from ancestor to live while preserving ancestors A and B.
    index2
        .apply_external_stored(w0, &four[0..1], None, None)
        .unwrap();
    assert_eq!(index2.external_block_count(), 2);
    assert_eq!(index2.debug_external_ancestor_count(), 2);

    // Arrange X as LRU head ahead of C (store X first, then A -> B -> C, then remove B & A),
    // and shrink capacity to 3 (`budget_used == 4 > 3`): X is evicted first and unconditionally
    // cascades through ancestors A and B to evict C, while worker `w0b` keeps X locally.
    let index2b = ChainIndex::with_external_capacity(4, 8);
    let w0b = index2b.intern_worker("http://w0b:8000").unwrap();
    let mut map0b = ChainBlockMap::new();
    index2b
        .apply_stored(w0b, &four[0..1], None, &mut map0b)
        .unwrap();
    index2b
        .apply_external_stored(w0b, &four[0..1], None, None)
        .unwrap();
    index2b
        .apply_external_stored(w0b, &four[1..2], Some(four[0].seq_hash), None)
        .unwrap();
    index2b
        .apply_external_stored(w0b, &four[2..3], Some(four[1].seq_hash), None)
        .unwrap();
    index2b
        .apply_external_stored(w0b, &four[3..4], Some(four[2].seq_hash), None)
        .unwrap();
    index2b.apply_external_removed(w0b, &[four[2].seq_hash]);
    index2b.apply_external_removed(w0b, &[four[1].seq_hash]);
    // LRU order is now [X (head), C (tail)] with 2 retained ancestors (A, B).
    assert_eq!(index2b.external_block_count(), 2);
    assert_eq!(index2b.debug_external_ancestor_count(), 2);
    index2b.set_external_capacity(3);
    assert_eq!(index2b.external_block_count(), 0);
    assert_eq!(index2b.debug_external_ancestor_count(), 0);
    assert_eq!(index2b.worker_block_count(w0b), 1);
    index2b.apply_removed(w0b, &[four[0].seq_hash], &mut map0b);
    assert_eq!(index2b.stats().runs_live, 0);

    // Part C: Fan-out A -> {B1, B2, B3}; removing A counts A once (`ancestors == 1`), not 3x
    // across siblings.
    let index3 = ChainIndex::with_external_capacity(4, 8);
    let w0 = index3.intern_worker("http://w0:8000").unwrap();
    let root = make_blocks(1073, 0, 1, 0xAE00);
    index3.apply_external_stored(w0, &root, None, None).unwrap();
    for branch in 0..3u64 {
        let child = make_blocks(1074 + branch, 1, 1, 0xAF00 + branch);
        index3
            .apply_external_stored(w0, &child, Some(root[0].seq_hash), None)
            .unwrap();
    }
    index3.apply_external_removed(w0, &[root[0].seq_hash]);
    assert_eq!(index3.external_block_count(), 3);
    assert_eq!(index3.debug_external_ancestor_count(), 1);
}

#[test]
fn disabled_to_enabled_stale_twin_rejected_and_salted_cross_engine_parent_resolves() {
    // Start with external lane DISABLED (`external_capacity == 0`).
    let index = ChainIndex::new();
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();

    // Part A: stale twin from before enablement pointing to a recycled slot owned by the SAME
    // worker must be rejected after `set_external_capacity`, and a post-enablement stale twin
    // pointing to a recycled slot must ALSO be rejected via opt-in lane-map generation tracking.
    let chain0 = make_blocks(1060, 0, 5, 0xA800);
    index
        .apply_stored(w0, &chain0[..4], None, &mut map0)
        .unwrap();
    let stale_twin_pre = StoredBlock {
        seq_hash: SequenceHash(0xDEAD_BEEF_1063),
        content_hash: chain0[3].content_hash,
    };
    index
        .apply_stored(w0, &[stale_twin_pre], Some(chain0[2].seq_hash), &mut map0)
        .unwrap();
    let primaries: Vec<SequenceHash> = chain0[..4].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &primaries, &mut map0);

    // Enable external lane lazily: opt-in generation side table activates for subsequent stores.
    index.set_external_capacity(64);

    let replacement = make_blocks(1061, 0, 5, 0xA900);
    index
        .apply_stored(w0, &replacement, None, &mut map0)
        .unwrap();
    let tail = make_blocks(1062, 5, 2, 0xAA00);
    let err = index
        .apply_external_stored(w0, &tail, Some(stale_twin_pre.seq_hash), Some(&map0))
        .unwrap_err();
    assert!(matches!(err, ApplyError::ParentBlockNotFound));
    assert_eq!(index.external_block_count(), 0);

    // Post-enablement stale twin pointing to a recycled run slot owned by the same worker must also
    // be rejected by generation mismatch, even after `store_walk_locked` refreshes the parent.
    let chain1 = make_blocks(1063, 0, 5, 0xAB00);
    index
        .apply_stored(w0, &chain1[..4], None, &mut map0)
        .unwrap();
    let stale_twin_post = StoredBlock {
        seq_hash: SequenceHash(0xDEAD_BEEF_1064),
        content_hash: chain1[3].content_hash,
    };
    index
        .apply_stored(w0, &[stale_twin_post], Some(chain1[2].seq_hash), &mut map0)
        .unwrap();
    index
        .apply_stored(w0, &chain1[4..5], Some(stale_twin_post.seq_hash), &mut map0)
        .unwrap();
    let primaries1: Vec<SequenceHash> = chain1.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &primaries1, &mut map0);
    let replacement2 = make_blocks(1064, 0, 5, 0xAC00);
    index
        .apply_stored(w0, &replacement2, None, &mut map0)
        .unwrap();
    // Local `apply_stored` under `stale_twin_post` must ALSO be rejected with `ParentBlockNotFound`
    // rather than silently refreshing `stale_twin_post`'s generation onto `replacement2`'s run!
    let stale_local_err = index
        .apply_stored(w0, &tail[..1], Some(stale_twin_post.seq_hash), &mut map0)
        .unwrap_err();
    assert!(matches!(stale_local_err, ApplyError::ParentBlockNotFound));
    let err = index
        .apply_external_stored(w0, &tail, Some(stale_twin_post.seq_hash), Some(&map0))
        .unwrap_err();
    assert!(matches!(err, ApplyError::ParentBlockNotFound));
    assert_eq!(index.external_block_count(), 0);

    // Part B: two workers store the SAME content under DIFFERENT engine salts while enabled;
    // the shared run keeps `w0`'s engine hash, while `w1` keeps its own salted entry in `map1`.
    let shared_w0 = make_blocks(1065, 0, 4, 0xB100);
    let shared_w1 = make_blocks(1065, 0, 4, 0xB200);
    index.apply_stored(w0, &shared_w0, None, &mut map0).unwrap();
    index.apply_stored(w1, &shared_w1, None, &mut map1).unwrap();

    // Valid salted cross-engine parent from `w1` MUST resolve cleanly!
    let offload = make_blocks(1065, 4, 2, 0xB200);
    let placed = index
        .apply_external_stored(w1, &offload, Some(shared_w1[3].seq_hash), Some(&map1))
        .unwrap();
    assert_eq!(placed, 2);
    assert_eq!(index.external_block_count(), 2);
}

#[test]
fn uniform_prefix_tree_budget_applies_to_local_only_ancestry_on_shard_zero() {
    let index = ChainIndex::with_external_capacity(4, 1);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    // Worker holds a 64-block prompt locally on shard 0; offloading 1 external child under
    // block 63 requires `64 ancestors + 1 live == 65 > cap == 1`, so it is cleanly refused.
    let chain = make_blocks(1080, 0, 65, 0xC100);
    index
        .apply_stored(w0, &chain[..64], None, &mut map0)
        .unwrap();
    let placed = index
        .apply_external_stored(w0, &chain[64..65], Some(chain[63].seq_hash), Some(&map0))
        .unwrap();
    assert_eq!(placed, 0);
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.debug_external_ancestor_count(), 0);
    assert_eq!(index.worker_block_count(w0), 64);

    // Raising capacity to 65 fits all 64 ancestors + 1 live external child (`budget == 65`).
    index.set_external_capacity(65);
    let placed = index
        .apply_external_stored(w0, &chain[64..65], Some(chain[63].seq_hash), Some(&map0))
        .unwrap();
    assert_eq!(placed, 1);
    assert_eq!(index.external_block_count(), 1);
    assert_eq!(index.debug_external_ancestor_count(), 64);

    // Lowering capacity back to 64 evicts the child and prunes all 64 ancestors immediately while
    // leaving the worker's 64 local blocks intact.
    index.set_external_capacity(64);
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.debug_external_ancestor_count(), 0);
    assert_eq!(index.worker_block_count(w0), 64);
    index.apply_cleared(w0, &mut map0);
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn capacity_eviction_cascades_unconditionally_while_preserving_worker_local_holdings() {
    let index = ChainIndex::with_external_capacity(4, 2);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let chain = make_blocks(1081, 0, 2, 0xC200);

    // Worker holds A locally; store A then B externally (`cap == 2`, LRU = [A (head), B (tail)]).
    index
        .apply_stored(w0, &chain[0..1], None, &mut map0)
        .unwrap();
    index
        .apply_external_stored(w0, &chain[0..1], None, None)
        .unwrap();
    let placed = index
        .apply_external_stored(w0, &chain[1..2], Some(chain[0].seq_hash), Some(&map0))
        .unwrap();
    assert_eq!(placed, 1);
    assert_eq!(index.external_block_count(), 2);
    assert_eq!(index.debug_external_ancestor_count(), 0);

    // Lowering capacity to 1 evicts A (LRU head) and unconditionally cascades to B regardless of
    // worker local holdings, while preserving A in `w0`'s local lane.
    index.set_external_capacity(1);
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.debug_external_ancestor_count(), 0);
    assert_eq!(index.worker_block_count(w0), 1);

    // Removing A from the worker reclaims the remaining run cleanly.
    index.apply_removed(w0, &[chain[0].seq_hash], &mut map0);
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn replayed_batch_under_bridge_never_evicts_and_clears_retained_block() {
    let sharded = ShardedChainIndex::with_external_capacity(4, 16, 2);
    let w0 = sharded
        .intern_worker_in(0, "http://prefill-s0:8000")
        .unwrap();
    let w1 = sharded
        .intern_worker_in(1, "http://decode-s1:8000")
        .unwrap();
    let mut map1 = ChainBlockMap::new();
    let chain_w0 = make_blocks(1082, 0, 3, 0xC300);
    let chain_w1 = make_blocks(1082, 0, 3, 0xC400);

    // Shard-1 worker holds local-only parent A (`chain_w1[0]`) and offloads B (`chain_w1[1]`) at
    // `cap == 2`: shard 0 retains 1 ancestor (A) + 1 live external block (B).
    sharded
        .apply_stored(w1, &chain_w1[0..1], None, &mut map1)
        .unwrap();
    let placed1 = sharded
        .apply_external_stored(w1, &chain_w1[1..2], Some(chain_w1[0].seq_hash), Some(&map1))
        .unwrap();
    assert_eq!(placed1, 1);
    assert_eq!(sharded.external_block_count(), 1);
    assert_eq!(sharded.shard(0).debug_external_ancestor_count(), 1);

    // Replay `[B, C]` under A at `cap == 2`: only B fits alongside ancestor A (`max_retain == 1`).
    // B must remain externally resident (never cleared by a queued eviction from the same store!)
    // and ancestor A must remain charged (`ancestors == 1`).
    let placed2 = sharded
        .apply_external_stored(w1, &chain_w1[1..3], Some(chain_w1[0].seq_hash), Some(&map1))
        .unwrap();
    assert_eq!(placed2, 1);
    assert_eq!(sharded.external_block_count(), 1);
    assert_eq!(sharded.shard(0).debug_external_ancestor_count(), 1);

    // Verify B's `run.external` cutoff is genuinely intact by promoting A into L3 from w0: depth
    // must immediately reach 2 (A + B), not 1!
    sharded
        .apply_external_stored(w0, &chain_w0[0..1], None, None)
        .unwrap();
    assert_eq!(sharded.external_block_count(), 2);
    assert_eq!(sharded.shard(0).debug_external_ancestor_count(), 0);
    assert_eq!(sharded.external_depth(&raw_hashes(&chain_w0), |&h| h), 2);
}

#[test]
fn sharded_prefix_tree_budget_matches_shard_zero_for_existing_worker_held_parent() {
    let sharded = ShardedChainIndex::with_external_capacity(4, 16, 2);
    let w0 = sharded
        .intern_worker_in(0, "http://prefill-s0:8000")
        .unwrap();
    let w1 = sharded
        .intern_worker_in(1, "http://decode-s1:8000")
        .unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();
    let chain_w0 = make_blocks(1083, 0, 5, 0xC500);
    let chain_w1 = make_blocks(1083, 0, 5, 0xC600);

    // Both shard-0 and shard-1 workers hold `[0..4)` locally; at `cap == 2`, a 4-block prefix
    // exceeds the uniform prefix-tree budget on shard 0 and shard 1 alike.
    sharded
        .apply_stored(w0, &chain_w0[..4], None, &mut map0)
        .unwrap();
    sharded
        .apply_stored(w1, &chain_w1[..4], None, &mut map1)
        .unwrap();

    let placed = sharded
        .apply_external_stored(w1, &chain_w1[4..5], Some(chain_w1[3].seq_hash), Some(&map1))
        .unwrap();
    assert_eq!(placed, 0);
    assert_eq!(sharded.external_block_count(), 0);
    assert_eq!(sharded.shard(0).debug_external_ancestor_count(), 0);

    // Raising capacity to 5 accommodates the 4 ancestors + 1 live external child uniformly.
    sharded.set_external_capacity(5);
    let placed = sharded
        .apply_external_stored(w1, &chain_w1[4..5], Some(chain_w1[3].seq_hash), Some(&map1))
        .unwrap();
    assert_eq!(placed, 1);
    assert_eq!(sharded.external_block_count(), 1);
    assert_eq!(sharded.shard(0).debug_external_ancestor_count(), 4);

    // Clearing the shard-0 worker leaves the external child and its budgeted ancestors intact
    // (`budget == 5 <= 5`); clearing external reclaims all shard-0 runs cleanly.
    sharded.apply_cleared(w0, &mut map0);
    assert_eq!(sharded.external_block_count(), 1);
    assert_eq!(sharded.shard(0).debug_external_ancestor_count(), 4);
    sharded.clear_external();
    assert_eq!(sharded.external_block_count(), 0);
    assert_eq!(sharded.shard(0).debug_external_ancestor_count(), 0);
    assert_eq!(sharded.shard(0).stats().runs_live, 0);
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, max: usize) -> usize {
        (self.next() as usize) % max
    }
}

#[test]
fn randomized_deepest_with_external_matches_deepest_and_external_depth() {
    let mut rng = XorShift64(0x2026_1207_CAFE_BABE);
    let index = ChainIndex::with_external_capacity(16, 48);
    let workers: Vec<u32> = (0..8)
        .map(|i| {
            index
                .intern_worker(&format!("http://eq-w{i}:8000"))
                .unwrap()
        })
        .collect();
    let mut maps: Vec<ChainBlockMap> = (0..workers.len()).map(|_| ChainBlockMap::new()).collect();

    // Shared prompt family with common prefix roots and branching suffixes.
    let prompts: Vec<Vec<StoredBlock>> = (0..12)
        .map(|p| {
            let root = (p / 3) as u64;
            let mut blocks = make_blocks(root + 1, 0, 4, 0x5000);
            let branch = make_blocks(100 + p as u64, 4, 8, 0x5000 + p as u64);
            blocks.extend(branch);
            blocks
        })
        .collect();

    let mut kept_combined = Vec::new();
    let mut kept_plain = Vec::new();

    for step in 0..2_000usize {
        let wi = rng.range(workers.len());
        let w = workers[wi];
        let pi = rng.range(prompts.len());
        let chain = &prompts[pi];
        match rng.range(10) {
            0..=3 => {
                // Worker store prefix of random length (forces splits, partials, and merges).
                let len = 1 + rng.range(chain.len());
                let _ = index.apply_stored(w, &chain[..len], None, &mut maps[wi]);
            }
            4..=5 => {
                // Worker hole or tail removal.
                let start = rng.range(chain.len());
                let end = (start + 1 + rng.range(3)).min(chain.len());
                let to_remove: Vec<SequenceHash> =
                    chain[start..end].iter().map(|b| b.seq_hash).collect();
                index.apply_removed(w, &to_remove, &mut maps[wi]);
            }
            6..=7 => {
                // External store (root-chained or local-parent-chained).
                let len = 1 + rng.range(chain.len());
                if rng.range(2) == 0 || len < 2 {
                    let _ = index.apply_external_stored(w, &chain[..len], None, Some(&maps[wi]));
                } else {
                    let split = 1 + rng.range(len - 1);
                    let _ = index.apply_external_stored(
                        w,
                        &chain[split..len],
                        Some(chain[split - 1].seq_hash),
                        Some(&maps[wi]),
                    );
                }
            }
            8 => {
                // External invalidation or removal.
                let from = rng.range(chain.len());
                let hashes = raw_hashes(chain);
                if rng.range(2) == 0 {
                    index.invalidate_external_from(&hashes, |&h| h, from);
                } else {
                    let to_remove: Vec<SequenceHash> =
                        chain[from..].iter().map(|b| b.seq_hash).collect();
                    index.apply_external_removed(w, &to_remove);
                }
            }
            _ => {
                if rng.range(3) == 0 {
                    index.apply_cleared(w, &mut maps[wi]);
                } else if rng.range(2) == 0 {
                    index.clear_external();
                } else {
                    index.set_external_capacity(16 + rng.range(64));
                }
            }
        }

        // Verify equivalence on a random prompt, random `within` mask, and `cap` >= workers.
        if step % 4 == 0 {
            let q = &prompts[rng.range(prompts.len())];
            let qlen = 1 + rng.range(q.len());
            let qhashes = raw_hashes(&q[..qlen]);
            let mask = rng.next() & 0xFF;
            let within = [mask];
            let (_, ext_combined) = index.deepest_with_external_into(
                &qhashes,
                |&h| h,
                &within,
                workers.len(),
                |_| 0,
                &mut kept_combined,
            );
            index.deepest_into(
                &qhashes,
                |&h| h,
                &within,
                workers.len(),
                |_| 0,
                &mut kept_plain,
            );
            let ext_plain = index.external_depth(&qhashes, |&h| h);
            kept_combined.sort_unstable();
            kept_plain.sort_unstable();
            assert_eq!(
                kept_combined, kept_plain,
                "deepest_with_external_into holders diverged from deepest_into at step {step}"
            );
            assert_eq!(
                ext_combined, ext_plain,
                "deepest_with_external_into external depth diverged from external_depth at step {step}"
            );
        }
    }
}

#[test]
fn randomized_reference_exactness_with_active_external_lane() {
    use kv_index::{chain_prefix_hash, ReferenceIndexer};

    let mut rng = XorShift64(0x2026_1207_FEED_FACE);
    let index = ChainIndex::with_external_capacity(16, 40);
    let mut reference = ReferenceIndexer::new();

    let mut worker_names: Vec<String> = (0..6).map(|i| format!("http://ref-w{i}:8000")).collect();
    let mut workers: Vec<u32> = worker_names
        .iter()
        .map(|name| index.intern_worker(name).unwrap())
        .collect();
    let mut maps: Vec<ChainBlockMap> = (0..workers.len()).map(|_| ChainBlockMap::new()).collect();
    let mut next_worker_gen = 6usize;

    // Build a branching prompt corpus (shared roots + divergent tails) with distinct salts per worker.
    let mut content_prompts: Vec<Vec<ContentHash>> = Vec::new();
    for p in 0..10u64 {
        let root_id = p / 3;
        let mut contents: Vec<ContentHash> = (0..4)
            .map(|pos| ContentHash(0x8800_0000 + root_id * 100 + pos))
            .collect();
        for pos in 4..12 {
            contents.push(ContentHash(0x9900_0000 + p * 100 + pos));
        }
        content_prompts.push(contents);
    }
    let blocks_for = |contents: &[ContentHash], salt: u64| -> Vec<StoredBlock> {
        let mut out = Vec::with_capacity(contents.len());
        let mut prev: Option<SequenceHash> = None;
        for &c in contents {
            let seq = match prev {
                None => SequenceHash(c.0 ^ salt),
                Some(p) => SequenceHash(chain_prefix_hash(p, c).0 ^ salt),
            };
            out.push(StoredBlock {
                seq_hash: seq,
                content_hash: c,
            });
            prev = Some(seq);
        }
        out
    };

    for step in 0..2_500usize {
        let wi = rng.range(workers.len());
        let w = workers[wi];
        let pi = rng.range(content_prompts.len());
        let contents = &content_prompts[pi];
        let salt = ((wi as u64) + 1) * 0x1000_0001;
        let blocks = blocks_for(contents, salt);

        match rng.range(14) {
            0..=4 => {
                // Worker store prefix (possibly partial or overlapping with external runs).
                let len = 1 + rng.range(blocks.len());
                index
                    .apply_stored(w, &blocks[..len], None, &mut maps[wi])
                    .unwrap();
                reference.apply_stored(w, &blocks[..len], None).unwrap();
            }
            5..=6 => {
                // Worker removal (including mid-run holes inside externally covered runs!).
                let start = rng.range(blocks.len());
                let end = (start + 1 + rng.range(3)).min(blocks.len());
                let hashes: Vec<SequenceHash> =
                    blocks[start..end].iter().map(|b| b.seq_hash).collect();
                index.apply_removed(w, &hashes, &mut maps[wi]);
                reference.apply_removed(w, &hashes);
            }
            7..=9 => {
                // External store (root-chained or local-parent-chained) — MUST be invisible to
                // per-worker `score_into`, `entry_count`, `current_size`, `is_empty`.
                let len = 1 + rng.range(blocks.len());
                if rng.range(2) == 0 || len < 2 {
                    let _ = index.apply_external_stored(w, &blocks[..len], None, Some(&maps[wi]));
                } else {
                    let split = 1 + rng.range(len - 1);
                    let _ = index.apply_external_stored(
                        w,
                        &blocks[split..len],
                        Some(blocks[split - 1].seq_hash),
                        Some(&maps[wi]),
                    );
                }
            }
            10 => {
                // External removal.
                let start = rng.range(blocks.len());
                let hashes: Vec<SequenceHash> =
                    blocks[start..].iter().map(|b| b.seq_hash).collect();
                index.apply_external_removed(w, &hashes);
            }
            11 => {
                // External invalidation.
                let from = rng.range(contents.len());
                index.invalidate_external_from(contents, |c| c.0, from);
            }
            12 => {
                // Worker clear or remove + re-intern (exercises slot reuse with active external).
                if rng.range(3) == 0 {
                    let old_map = std::mem::take(&mut maps[wi]);
                    index.remove_worker(w, old_map);
                    reference.remove_worker(w);
                    next_worker_gen += 1;
                    worker_names[wi] = format!("http://ref-w{next_worker_gen}:8000");
                    workers[wi] = index.intern_worker(&worker_names[wi]).unwrap();
                } else {
                    index.apply_cleared(w, &mut maps[wi]);
                    reference.apply_cleared(w);
                }
            }
            _ => {
                if rng.range(2) == 0 {
                    index.clear_external();
                } else {
                    index.set_external_capacity(12 + rng.range(48));
                }
            }
        }

        // Assert exactness against ReferenceIndexer every 5 steps (and at the final step).
        if step % 5 == 0 || step == 2_499 {
            let ref_blocks = reference.blocks();
            let ref_distinct: std::collections::BTreeSet<(usize, ContentHash, SequenceHash)> =
                ref_blocks
                    .iter()
                    .map(|&(_, pos, content, prefix)| (pos, content, prefix))
                    .collect();
            assert_eq!(
                index.debug_blocks(),
                ref_blocks,
                "held blocks diverged from ReferenceIndexer at step {step}"
            );
            assert_eq!(
                index.entry_count(),
                ref_distinct.len(),
                "entry_count diverged at step {step}"
            );
            assert_eq!(
                index.current_size(),
                ref_blocks.len(),
                "current_size diverged at step {step}"
            );
            assert_eq!(
                index.is_empty(),
                ref_blocks.is_empty(),
                "is_empty diverged at step {step}"
            );
            for &worker in &workers {
                assert_eq!(
                    index.worker_block_count(worker),
                    reference.worker_block_count(worker),
                    "worker_block_count({worker}) diverged at step {step}"
                );
            }
            for prompt in &content_prompts {
                let expected = reference.find_matches(prompt);
                let mut actual = std::collections::BTreeMap::new();
                index.score_into(
                    prompt,
                    |c| c.0,
                    false,
                    |worker, score| {
                        assert!(
                            actual.insert(worker, score).is_none(),
                            "duplicate worker {worker} in score_into at step {step}"
                        );
                    },
                );
                assert_eq!(
                    actual, expected,
                    "score_into diverged from ReferenceIndexer at step {step}"
                );
            }
        }
    }

    // Drain every worker while external lane may still hold blocks: worker state must be empty.
    for (wi, &w) in workers.iter().enumerate() {
        index.apply_cleared(w, &mut maps[wi]);
        reference.apply_cleared(w);
    }
    assert!(index.is_empty());
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.current_size(), 0);
    index.clear_external();
    assert_eq!(index.external_block_count(), 0);
    assert_eq!(index.stats().runs_live, 0);
}
