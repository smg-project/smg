use super::*;

fn make_chain(seed: u64, len: usize) -> Vec<StoredBlock> {
    (0..len)
        .map(|i| {
            let c = (seed << 32) ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            StoredBlock {
                seq_hash: SequenceHash(c ^ 0xA5A5_5A5A_1234_5678),
                content_hash: ContentHash(c),
            }
        })
        .collect()
}

#[test]
fn lower_arena_cap_refuses_external_store_and_preserves_consistency() {
    let mut index = ChainIndex::with_external_capacity(4, 1024);
    index.lower_arena_cap(64);
    let w = index.intern_worker("http://w0:8000").unwrap();

    let mut refused = false;
    let mut stored_chains = Vec::new();
    for stream in 0..32u64 {
        let chain = make_chain(stream + 1, 8);
        match index.apply_external_stored(w, &chain, None, None) {
            Ok(placed) => {
                assert_eq!(placed, 8);
                stored_chains.push(chain);
            }
            Err(ApplyError::ArenaCapReached { placed }) => {
                refused = true;
                assert!(placed < 8);
                break;
            }
            Err(other) => panic!("unexpected error: {other}"),
        }
    }
    assert!(refused, "tiny arena cap must trigger ArenaCapReached");
    let stats = index.stats();
    assert_eq!(
        stats.cap_refusals, 0,
        "external cap refusals must not perturb worker-local cap_refusals"
    );
    assert!(
        stats.external_cap_refusals > 0,
        "external cap refusals must be recorded on external_cap_refusals"
    );
    assert_eq!(stats.external_blocks_live, index.external_block_count());
    let (by_prefix, nodes, _) = index.debug_external_state_counts();
    assert_eq!(by_prefix, stats.external_blocks_live);
    assert!(nodes <= 1024);

    // Every chain that succeeded before the cap must still match cleanly.
    for chain in &stored_chains {
        let hashes: Vec<u64> = chain.iter().map(|b| b.content_hash.0).collect();
        assert_eq!(index.external_depth(&hashes, |&h| h), chain.len() as u32);
    }

    // Clearing external must restore live count to zero and recycle all runs cleanly.
    index.clear_external();
    assert_eq!(index.external_block_count(), 0);
    assert!(!index.has_external_blocks());
    assert_eq!(index.stats().runs_live, 0);
    assert_eq!(index.stats().cap_refusals, 0);
    assert!(index.stats().external_cap_refusals > 0);
}

#[test]
fn lower_arena_cap_hole_split_failure_resets_external_without_drift() {
    // Store one 12-block external run, then advance the arena cursor to its hard end so a mid-run
    // hole split cannot allocate a forwarding table (`forwards_room` -> `None` -> `AtCap`).
    // `remove_external_from_runs` must trigger `clear_external_locked(full_scan = true)` so all
    // external blocks reset cleanly to 0 with zero drift and zero leaked runs.
    let index = ChainIndex::with_external_capacity(4, 1024);
    let w = index.intern_worker("http://w0:8000").unwrap();

    let chain = make_chain(99, 12);
    assert_eq!(
        index.apply_external_stored(w, &chain, None, None).unwrap(),
        12
    );
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);

    // Removing block 3 forces a split at offset 4 while the arena is exhausted -> AtCap full reset.
    index.apply_external_removed(w, &[chain[3].seq_hash]);
    assert_eq!(index.external_block_count(), 0);
    let (by_prefix, _, _) = index.debug_external_state_counts();
    assert_eq!(by_prefix, 0);
    let hashes: Vec<u64> = chain.iter().map(|b| b.content_hash.0).collect();
    assert_eq!(index.external_depth(&hashes, |&h| h), 0);
    assert_eq!(index.stats().runs_live, 0);
    assert_eq!(index.stats().cap_refusals, 0);
    assert!(index.stats().external_cap_refusals > 0);
}

#[test]
fn full_scan_clear_concurrent_with_worker_splits_leaves_zero_external_cutoffs() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    let index = Arc::new(ChainIndex::with_external_capacity(8, 2048));
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let stop = Arc::new(AtomicBool::new(false));

    let idx_w = Arc::clone(&index);
    let stop_w = Arc::clone(&stop);
    let worker_thread = std::thread::spawn(move || {
        let mut map = ChainBlockMap::new();
        let mut iter = 0u64;
        while !stop_w.load(Ordering::Relaxed) {
            let chain = make_chain(10_000 + (iter % 16), 8);
            let _ = idx_w.apply_stored(w0, &chain, None, &mut map);
            // Trigger mid-run splits via hole removals and prefix stores.
            idx_w.apply_removed(w0, &[chain[3].seq_hash], &mut map);
            let _ = idx_w.apply_stored(w0, &chain[..5], None, &mut map);
            idx_w.apply_cleared(w0, &mut map);
            iter += 1;
        }
    });

    for round in 0..40u64 {
        for s in 0..8u64 {
            let chain = make_chain(10_000 + s, 8);
            let _ = index.apply_external_stored(w1, &chain, None, None);
        }
        let mut state = index.external.state.lock();
        let epoch_guard = EpochGuard::enter(&index.external.epoch);
        assert_eq!(
            index.external.epoch() & 1,
            1,
            "epoch must stay odd during full_scan clear"
        );
        index.clear_external_locked(&mut state, &epoch_guard, true);
        assert_eq!(
            index.external.epoch() & 1,
            1,
            "clear_external_locked must not double-toggle epoch to even"
        );
        drop(epoch_guard);
        drop(state);
        // Verify ZERO live runs retain a nonzero external cutoff right after full_scan clear.
        let allocated = index.slab.allocated() as u32;
        for run_id in 1..allocated {
            let run = index.slab.run(run_id);
            let meta = index.lock_run(run_id);
            if !meta.dead {
                assert_eq!(
                    run.external.load(Ordering::Acquire),
                    0,
                    "round {round}: live run {run_id} retained stale external cutoff after full reset"
                );
            }
        }
    }

    stop.store(true, Ordering::Relaxed);
    worker_thread.join().unwrap();
}

#[test]
fn clear_external_between_root_observation_and_count_read_preserves_is_empty() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    let index = Arc::new(ChainIndex::with_external_capacity(4, 64));
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_chain(501, 4);
    index.apply_external_stored(w0, &chain, None, None).unwrap();
    assert!(!index.root_is_empty());

    // Deterministic interleaving (`r4816090179`): fire `clear_external()` inside the
    // `external_block_count()` read expression of `is_empty()`, so swapping the
    // `external_block_count()` and second `epoch()` reads would fail this test.
    let fired = Arc::new(AtomicBool::new(false));
    let idx_hook = Arc::clone(&index);
    let fired_hook = Arc::clone(&fired);
    set_is_empty_before_ext_count_hook(Box::new(move || {
        fired_hook.store(true, Ordering::Relaxed);
        idx_hook.clear_external();
    }));

    assert!(
        index.is_empty(),
        "is_empty() must return true when clear_external runs right before external_block_count()"
    );
    assert!(
        fired.load(Ordering::Relaxed),
        "before-ext-count hook must have executed inside is_empty()"
    );
    assert_eq!(index.external_block_count(), 0);
}

#[test]
fn pending_worker_credit_keeps_is_empty_false_while_external_blocks_live() {
    let index = ChainIndex::with_external_capacity(4, 64);
    let w_a = index.intern_worker("http://wa:8000").unwrap();
    let w_b = index.intern_worker("http://wb:8000").unwrap();
    let mut map_b = ChainBlockMap::new();

    // External lane holds a chain and Worker B holds blocks locally.
    let ext_chain = make_chain(601, 4);
    let b_chain = make_chain(602, 4);
    index
        .apply_external_stored(w_a, &ext_chain, None, None)
        .unwrap();
    index.apply_stored(w_b, &b_chain, None, &mut map_b).unwrap();

    // Simulate Worker A paused right after entering `PendingCreditGuard` (linking its child under
    // ROOT) and before crediting `worker_lanes[w_a].blocks`, while Worker B clears its blocks to 0.
    let guard = PendingCreditGuard::enter_for(w_a, &index.worker_lanes);
    index.apply_cleared(w_b, &mut map_b);
    assert_eq!(index.current_size(), 0);
    assert!(
        !index.is_empty(),
        "is_empty() must remain false while a worker's child publication is awaiting credit"
    );
    drop(guard);
    assert!(index.is_empty());

    // Dynamic `0 -> N` enablement crossing an in-flight worker publication:
    // Start with external lane disabled (`external_capacity == 0`), begin Worker A's publication
    // before enabling L3, then enable L3 and store external blocks while Worker A is still
    // pre-credit. `is_empty()` must still see the pending publication and return `false`.
    let dyn_index = ChainIndex::new();
    let w_dyn = dyn_index.intern_worker("http://wdyn:8000").unwrap();
    let mut map_dyn = ChainBlockMap::new();
    dyn_index
        .apply_stored(w_dyn, &b_chain, None, &mut map_dyn)
        .unwrap();
    let pre_enable_guard = PendingCreditGuard::enter_for(w_dyn, &dyn_index.worker_lanes);
    dyn_index.set_external_capacity(64);
    dyn_index
        .apply_external_stored(w_dyn, &ext_chain, None, None)
        .unwrap();
    dyn_index.apply_cleared(w_dyn, &mut map_dyn);
    assert_eq!(dyn_index.current_size(), 0);
    assert!(
        !dyn_index.is_empty(),
        "is_empty() must remain false when a worker publication crossed first 0 -> N enablement"
    );
    drop(pre_enable_guard);
    assert!(dyn_index.is_empty());

    // Verify `CachePadded<WorkerLane>` adds zero memory overhead over `CachePadded<AtomicUsize>`
    // and that `interned_workers` bounds the `is_empty()` slow-path scan to actually interned ids.
    assert_eq!(
        size_of::<CachePadded<WorkerLane>>(),
        size_of::<CachePadded<AtomicUsize>>()
    );
    assert_eq!(dyn_index.interned_workers.load(Ordering::Acquire), 1);
}

#[test]
fn worker_incarnation_direct_check_across_disable_remove_reenable() {
    let index = ChainIndex::new();
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    assert_eq!(index.worker_incarnation(w0), 0);

    // Enable external lane lazily (allocates incarnation array), then disable, remove worker, and
    // re-enable: `worker_incarnation(w0)` must advance to 1 and stay preserved.
    index.set_external_capacity(64);
    assert_eq!(index.worker_incarnation(w0), 0);

    index.set_external_capacity(0);
    index.remove_worker(w0, ChainBlockMap::new());
    assert_eq!(index.worker_incarnation(w0), 1);

    // Re-intern a new worker into slot `w0` both before and after re-enabling and assert the
    // incarnation directly so slot reuse can never silently reset it.
    let w0_reused = index.intern_worker("http://w0-reused:8000").unwrap();
    assert_eq!(w0_reused, w0);
    assert_eq!(index.worker_incarnation(w0_reused), 1);

    index.set_external_capacity(64);
    assert_eq!(index.worker_incarnation(w0_reused), 1);
}

#[test]
fn generation_free_local_map_parent_entry_is_rejected() {
    let index = ChainIndex::with_external_capacity(4, 64);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let chain = make_chain(901, 3);
    index
        .apply_stored(w0, &chain[..2], None, &mut map0)
        .unwrap();

    // Copy the valid `BlockRef` into a generation-free manual entry via `ChainBlockMap::insert`:
    // `apply_external_stored` must reject it with `ParentBlockNotFound` while the original
    // generation-tagged entry from `apply_stored` succeeds.
    let valid_ref = map0.get(chain[1].seq_hash).unwrap();
    let manual_hash = SequenceHash(0xBEEF_CAFE_0001);
    map0.insert(manual_hash, valid_ref);
    let err = index
        .apply_external_stored(w0, &chain[2..3], Some(manual_hash), Some(&map0))
        .unwrap_err();
    assert!(matches!(err, ApplyError::ParentBlockNotFound));
    assert_eq!(index.external_block_count(), 0);

    assert_eq!(
        index
            .apply_external_stored(w0, &chain[2..3], Some(chain[1].seq_hash), Some(&map0))
            .unwrap(),
        1
    );
    assert_eq!(index.external_block_count(), 1);
}

#[test]
fn deep_holderless_ancestor_chain_clears_without_stack_overflow() {
    // Build a chain of 5,000 distinct single-block runs (forcing a new child run at every link
    // via a temporary sibling branch), remove blocks 0..4999 so 4,999 consecutive holderless
    // ancestor runs sit above leaf 4999, then clear on a 2 MiB spawned thread stack.
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            const DEPTH: usize = 5_000;
            let index = ChainIndex::with_external_capacity(4, DEPTH * 2 + 64);
            let w0 = index.intern_worker("http://w0:8000").unwrap();
            let chain = make_chain(950, DEPTH);
            let dummies = make_chain(951, DEPTH);

            let mut parent = None;
            for i in 0..DEPTH {
                index
                    .apply_external_stored(w0, &chain[i..i + 1], parent, None)
                    .unwrap();
                // Attach a 1-block sibling off `chain[i]` so `chain[i]` has `children != NONE`
                // and `chain[i + 1]` allocates its own child run instead of appending in-place.
                index
                    .apply_external_stored(w0, &dummies[i..i + 1], Some(chain[i].seq_hash), None)
                    .unwrap();
                parent = Some(chain[i].seq_hash);
            }
            let dummy_hashes: Vec<SequenceHash> = dummies.iter().map(|b| b.seq_hash).collect();
            index.apply_external_removed(w0, &dummy_hashes);

            // Remove ancestors 0..DEPTH-1 so all 4,999 ancestors are holderless runs pinned only
            // by leaf `chain[DEPTH - 1]`.
            let ancestor_hashes: Vec<SequenceHash> =
                chain[..DEPTH - 1].iter().map(|b| b.seq_hash).collect();
            index.apply_external_removed(w0, &ancestor_hashes);
            assert_eq!(index.external_block_count(), 1);
            assert_eq!(index.debug_external_ancestor_count(), DEPTH - 1);
            assert_eq!(index.stats().runs_live, DEPTH);

            index.clear_external();
            assert_eq!(index.external_block_count(), 0);
            assert_eq!(index.debug_external_ancestor_count(), 0);
            assert_eq!(index.stats().runs_live, 0);
        })
        .expect("spawn 2 MiB stack thread");
    handle.join().unwrap();
}

#[test]
fn chained_alias_offloads_perform_zero_ancestor_walks_below_and_at_capacity() {
    // Part A: 512 chained 1-block alias offloads strictly below capacity -> 0 ancestor walk steps.
    let index = ChainIndex::with_external_capacity(4, 1024);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let chain = make_chain(701, 512);
    let mut parent = None;
    for block in &chain {
        assert_eq!(
            index
                .apply_external_stored(w0, std::slice::from_ref(block), parent, None)
                .unwrap(),
            1
        );
        parent = Some(block.seq_hash);
    }
    assert_eq!(index.external_block_count(), 512);
    assert_eq!(
        index.external.state.lock().anc_walk_steps,
        0,
        "chained alias offloads below capacity must never walk ancestors"
    );

    // Part B: 512 chained 1-block alias offloads at capacity (`cap == 512`) evicting 512
    // pre-populated unrelated single-block root trees -> still 0 ancestor walk steps because
    // `root_prefix != batch_root` short-circuits in O(1).
    let index2 = ChainIndex::with_external_capacity(4, 512);
    let w1 = index2.intern_worker("http://w1:8000").unwrap();
    for s in 0..512u64 {
        let unrelated = make_chain(800 + s, 1);
        assert_eq!(
            index2
                .apply_external_stored(w1, &unrelated, None, None)
                .unwrap(),
            1
        );
    }
    assert_eq!(index2.external_block_count(), 512);
    let chain2 = make_chain(2000, 512);
    let mut parent2 = None;
    for block in &chain2 {
        assert_eq!(
            index2
                .apply_external_stored(w1, std::slice::from_ref(block), parent2, None)
                .unwrap(),
            1
        );
        parent2 = Some(block.seq_hash);
    }
    assert_eq!(index2.external_block_count(), 512);
    assert_eq!(
        index2.external.state.lock().anc_walk_steps,
        0,
        "chained alias offloads evicting disjoint trees at capacity must never walk ancestors"
    );
}

#[test]
fn concurrent_clearing_split_followed_by_at_cap_retires_uncovered_leaf() {
    // Regression test for concurrent worker store hitting `AtCap` after `split_locked` cleared
    // an external-only run's external coverage while `clearing` was set: the uncovered childless
    // leaf must be retired on the failed-store path rather than leaked with `is_empty() == false`.
    let mut index = ChainIndex::with_external_capacity(4, 64);
    index.lower_arena_cap(64);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    // Create a 4-block run held by both w0 (via two twin hashes at block 1) and the external lane,
    // then remove w0's primary hashes so the run becomes external-only (`external == 4`, zero
    // worker holders) while `stale_twin` remains in `map0` pointing to `(run, offset = 1)`.
    let chain = make_chain(970, 4);
    index.apply_stored(w0, &chain, None, &mut map0).unwrap();
    let stale_twin = StoredBlock {
        seq_hash: SequenceHash(0xDEAD_C1EA_0001),
        content_hash: chain[1].content_hash,
    };
    index
        .apply_stored(w0, &[stale_twin], Some(chain[0].seq_hash), &mut map0)
        .unwrap();
    index.apply_external_stored(w0, &chain, None, None).unwrap();
    let primaries: Vec<SequenceHash> = chain.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &primaries, &mut map0);
    assert_eq!(index.worker_block_count(w0), 0);
    assert_eq!(index.external_block_count(), 4);
    assert_eq!(index.stats().runs_live, 1);

    // Simulate `clear_external_locked(full_scan = true)` setting `clearing = true`:
    // A worker store through `stale_twin` (at offset 2 > held=0) whose first block matches
    // `chain[2]` splits the external-only run with `ext = 0` (`split_locked` truncates len to 2,
    // zeroes `external`, returns `GONE`), and then `store_at` fails with `AtCap` because
    // `oversized_tail` exceeds the lowered arena cap.
    index.external.clearing.store(true, Ordering::SeqCst);
    let mut oversized_tail = make_chain(971, 80);
    oversized_tail[0].content_hash = chain[2].content_hash;
    let err = index
        .apply_stored(w0, &oversized_tail, Some(stale_twin.seq_hash), &mut map0)
        .unwrap_err();
    assert!(matches!(err, ApplyError::ArenaCapReached { placed: 0 }));
    index.external.clearing.store(false, Ordering::Release);

    // Finish the full-scan external clear: the sweep skips `external == 0` runs and `state.reset()`
    // drops external state, so if the failed store leaked the uncovered leaf, `runs_live` would
    // stay 1 and `is_empty()` would stay permanently false!
    {
        let mut state = index.external.state.lock();
        let epoch_guard = EpochGuard::enter(&index.external.epoch);
        index.clear_external_locked(&mut state, &epoch_guard, true);
    }

    assert!(
        index.is_empty(),
        "is_empty() must return true after failed-store split during clearing"
    );
    assert_eq!(
        index.stats().runs_live,
        0,
        "uncovered leaf must be retired on failed store at cap"
    );
    assert_eq!(index.stats().blocks_live, 0);
}

#[test]
fn divergent_worker_store_under_stale_twin_branches_at_split_offset() {
    // L3 holds `[A, B, C]`, worker holds `[A]` plus a stale twin for `B`, stores divergent `X`
    // (`X != C`) under the twin, then restores `B`. Lookup for `[A, B, X]` must reach depth 3
    // (branch at offset 2, not under suffix `[C]`).
    let index = ChainIndex::with_external_capacity(4, 64);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    let abc = make_chain(980, 3);
    index.apply_stored(w0, &abc, None, &mut map0).unwrap();
    let stale_twin_b = StoredBlock {
        seq_hash: SequenceHash(0xDEAD_B000_0001),
        content_hash: abc[1].content_hash,
    };
    index
        .apply_stored(w0, &[stale_twin_b], Some(abc[0].seq_hash), &mut map0)
        .unwrap();
    index.apply_external_stored(w0, &abc, None, None).unwrap();

    // Remove B and C from w0 so w0 holds only A (`held == 1`), while L3 keeps `[A, B, C]` alive
    // as one run and `stale_twin_b` still points to offset 1 (so store starts at offset 2).
    index.apply_removed(w0, &[abc[1].seq_hash, abc[2].seq_hash], &mut map0);
    assert_eq!(index.worker_block_count(w0), 1);
    assert_eq!(index.external_block_count(), 3);

    // Store divergent block X under `stale_twin_b`, then restore B.
    let x = StoredBlock {
        seq_hash: SequenceHash(0xAAAA_BBBB_9803),
        content_hash: ContentHash(0xCCCC_DDDD_9803),
    };
    index
        .apply_stored(w0, &[x], Some(stale_twin_b.seq_hash), &mut map0)
        .unwrap();
    index
        .apply_stored(w0, &abc[1..2], Some(abc[0].seq_hash), &mut map0)
        .unwrap();

    let abx = [abc[0].content_hash, abc[1].content_hash, x.content_hash];
    let matches = index.find_matches(&abx, false);
    assert_eq!(
        matches.scores.get(&w0),
        Some(&3),
        "divergent store under stale twin must branch at offset 2 so [A, B, X] scores 3"
    );
    // External residency for `[A, B, C]` remains intact at depth 3.
    let abc_hashes = [
        abc[0].content_hash,
        abc[1].content_hash,
        abc[2].content_hash,
    ];
    assert_eq!(index.external_depth(&abc_hashes, |c| c.0), 3);
}

#[test]
fn unverified_pre_enablement_parent_refresh_preserves_none_generation() {
    let index = ChainIndex::new();
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let mut map0 = ChainBlockMap::new();

    // Pre-enablement store (`external_capacity == 0`): entries have generation `None`.
    let chain = make_chain(990, 4);
    index
        .apply_stored(w0, &chain[..2], None, &mut map0)
        .unwrap();
    assert_eq!(map0.get_with_generation(chain[1].seq_hash).unwrap().1, None);

    // Enable L3 dynamically, then store a child under the pre-enablement parent:
    // the unverified parent entry MUST retain `None`, while the newly placed child gets `Some(gen)`.
    index.set_external_capacity(64);
    index
        .apply_stored(w0, &chain[2..3], Some(chain[1].seq_hash), &mut map0)
        .unwrap();
    assert_eq!(
        map0.get_with_generation(chain[1].seq_hash).unwrap().1,
        None,
        "refreshing an unverified pre-enablement parent must not fabricate a generation"
    );
    let child_gen = map0.get_with_generation(chain[2].seq_hash).unwrap().1;
    assert!(
        child_gen.is_some(),
        "blocks placed by matching content after enablement must carry a verified generation"
    );

    // By contrast, a parent whose generation WAS verified keeps a verified generation even after
    // a split forwards it to a suffix run.
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map1 = ChainBlockMap::new();
    let post = make_chain(991, 4);
    index.apply_stored(w1, &post[..3], None, &mut map1).unwrap();
    let before_ref = map1.get_with_generation(post[2].seq_hash).unwrap();
    assert!(before_ref.1.is_some());
    // Open a hole at offset 1 to force a split forwarding `post[2]` onto a suffix run.
    index.apply_removed(w1, &[post[1].seq_hash], &mut map1);
    index
        .apply_stored(w1, &post[3..4], Some(post[2].seq_hash), &mut map1)
        .unwrap();
    let after_ref = map1.get_with_generation(post[2].seq_hash).unwrap();
    assert_ne!(after_ref.0.run, before_ref.0.run);
    assert!(
        after_ref.1.is_some(),
        "forwarded parent whose original generation was verified must retain a verified generation"
    );
}

#[test]
fn bridge_run_does_not_fast_match_unrelated_prefix_with_colliding_last_engine_hash() {
    let index = ChainIndex::with_external_capacity(4, 64);
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();

    // Build an external-only bridge run `[A, B, C]` via cross-shard bridge materialization
    // (`fallback_parent_chain = [A, B, C]` -> child `D`).
    let a = ContentHash(0x1000_0001);
    let b = ContentHash(0x1000_0002);
    let c = ContentHash(0x1000_0003);
    let x = ContentHash(0x1000_0099);
    let d = StoredBlock {
        seq_hash: SequenceHash(0x2000_0004),
        content_hash: ContentHash(0x1000_0004),
    };
    let parent_prefix = chain_prefix_hash(chain_prefix_hash(SequenceHash(a.0), b), c);
    let placed = index
        .apply_external_stored_with_incarnation(
            w0,
            w0,
            0,
            &[d],
            Some(SequenceHash(0xDEAD_0003)),
            None,
            Some(parent_prefix),
            Some(&[a.0, b.0, c.0]),
        )
        .unwrap();
    assert_eq!(placed, 1);

    // Store `[A, X, C]` for w0 where the last block's `seq_hash.0` collides with `c.0`!
    // Because the bridge run `[A, B, C]` has `engine == NONE`, `match_run` MUST compare content
    // directly and branch at offset 1 (`X != B`) instead of fast-matching all 3 blocks on `c.0`.
    let axc = [
        StoredBlock {
            seq_hash: SequenceHash(a.0),
            content_hash: a,
        },
        StoredBlock {
            seq_hash: SequenceHash(x.0),
            content_hash: x,
        },
        StoredBlock {
            seq_hash: SequenceHash(c.0),
            content_hash: c,
        },
    ];
    index.apply_stored(w0, &axc, None, &mut map0).unwrap();

    // `[A, B, C]` must score only 1 for w0 (matches `A`, diverges at `B != X`), NOT 3!
    let abc_query = [a, b, c];
    let matches_abc = index.find_matches(&abc_query, false);
    assert_eq!(
        matches_abc.scores.get(&w0),
        Some(&1),
        "worker storing [A, X, C] must NOT falsely match bridge [A, B, C]"
    );
    // `[A, X, C]` scores 3 for w0.
    let axc_query = [a, x, c];
    let matches_axc = index.find_matches(&axc_query, false);
    assert_eq!(matches_axc.scores.get(&w0), Some(&3));

    // Meanwhile, a worker storing matching `[A, B, C]` reuses the bridge cleanly, can continue
    // past it, and can split it (`array_retain(NONE)` + `append` with `engine == NONE`).
    let abc = [
        StoredBlock {
            seq_hash: SequenceHash(0x9000_0001),
            content_hash: a,
        },
        StoredBlock {
            seq_hash: SequenceHash(0x9000_0002),
            content_hash: b,
        },
        StoredBlock {
            seq_hash: SequenceHash(0x9000_0003),
            content_hash: c,
        },
    ];
    index.apply_stored(w1, &abc, None, &mut map1).unwrap();
    let matches_abc2 = index.find_matches(&abc_query, false);
    assert_eq!(matches_abc2.scores.get(&w1), Some(&3));
    assert_eq!(matches_abc2.scores.get(&w0), Some(&1));
    assert_eq!(index.external_block_count(), 1);
    // Marking the bridge prefix `[A, B, C]` externally resident too yields contiguous depth 4.
    assert_eq!(
        index.apply_external_stored(w1, &abc, None, None).unwrap(),
        3
    );
    assert_eq!(index.external_depth(&[a, b, c, d.content_hash], |h| h.0), 4);

    // Split the bridge run by removing `b` on w1 and verify w1 still holds `a` cleanly while
    // external depth across the split bridge remains 4.
    index.apply_removed(w1, &[abc[1].seq_hash], &mut map1);
    assert_eq!(
        index.find_matches(&abc_query, false).scores.get(&w1),
        Some(&1)
    );
    assert_eq!(index.external_depth(&[a, b, c, d.content_hash], |h| h.0), 4);
}

#[test]
fn default_off_divergent_continuation_at_held_lt_offset_branches_without_splitting_suffix() {
    // External lane completely disabled (`external_capacity == 0`): worker-only regression test
    // pinning that a divergent store under a stale twin (`held < offset`) branches directly off
    // `offset` instead of splitting and linking under another worker's preserved suffix.
    let index = ChainIndex::new();
    let w0 = index.intern_worker("http://w0:8000").unwrap();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut map0 = ChainBlockMap::new();
    let mut map1 = ChainBlockMap::new();

    let abc = make_chain(995, 3);
    index.apply_stored(w0, &abc, None, &mut map0).unwrap();
    index.apply_stored(w1, &abc, None, &mut map1).unwrap();

    // Record a stale twin for B under w0, then remove B and C from w0 so w0 holds only A
    // (`held == 1`) while w1 keeps `[A, B, C]` alive as one run (`offset == 2 > held`).
    let stale_twin_b = StoredBlock {
        seq_hash: SequenceHash(0xDEAD_B995_0001),
        content_hash: abc[1].content_hash,
    };
    index
        .apply_stored(w0, &[stale_twin_b], Some(abc[0].seq_hash), &mut map0)
        .unwrap();
    index.apply_removed(w0, &[abc[1].seq_hash, abc[2].seq_hash], &mut map0);
    assert_eq!(index.worker_block_count(w0), 1);
    assert_eq!(index.worker_block_count(w1), 3);

    let splits_before = index.stats().splits_by_mid_run_store;
    let x = StoredBlock {
        seq_hash: SequenceHash(0xAAAA_BBBB_9953),
        content_hash: ContentHash(0xCCCC_DDDD_9953),
    };
    index
        .apply_stored(w0, &[x], Some(stale_twin_b.seq_hash), &mut map0)
        .unwrap();
    assert_eq!(
        index.stats().splits_by_mid_run_store,
        splits_before,
        "divergent continuation at held < offset must branch directly without mid-run split"
    );

    // Restore B on w0 and verify both `[A, B, X]` (w0) and `[A, B, C]` (w1) score exact depths.
    index
        .apply_stored(w0, &abc[1..2], Some(abc[0].seq_hash), &mut map0)
        .unwrap();
    let abx = [abc[0].content_hash, abc[1].content_hash, x.content_hash];
    assert_eq!(index.find_matches(&abx, false).scores.get(&w0), Some(&3));
    let abc_hashes = [
        abc[0].content_hash,
        abc[1].content_hash,
        abc[2].content_hash,
    ];
    assert_eq!(
        index.find_matches(&abc_hashes, false).scores.get(&w1),
        Some(&3)
    );
}
