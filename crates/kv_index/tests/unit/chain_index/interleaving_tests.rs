//! Deterministic lock-free `walk.rs` reader interleavings for `ChainIndex`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Condvar, Mutex as StdMutex,
    },
    thread,
};

use super::*;

/// Panic-safe multi-party rendezvous gate that wakes waiters on unfinished exit or panic.
struct SyncGate {
    state: StdMutex<(usize, bool, bool)>,
    cvar: Condvar,
    parties: usize,
}

impl SyncGate {
    fn new(parties: usize) -> Self {
        Self {
            state: StdMutex::new((0, false, false)),
            cvar: Condvar::new(),
            parties,
        }
    }

    fn wait(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.2 {
            return false;
        }
        guard.0 += 1;
        if guard.0 >= self.parties {
            guard.1 = true;
            self.cvar.notify_all();
            return true;
        }
        while !guard.1 && !guard.2 {
            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        !guard.2
    }

    fn abort_if_unfinished(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.1 {
            guard.2 = true;
            self.cvar.notify_all();
        }
    }
}

struct AbortUnfinishedGatesOnDrop<'a>(&'a [&'a SyncGate]);

impl Drop for AbortUnfinishedGatesOnDrop<'_> {
    fn drop(&mut self) {
        for gate in self.0 {
            gate.abort_if_unfinished();
        }
    }
}

struct ResetWalkHookOnDrop;

impl Drop for ResetWalkHookOnDrop {
    fn drop(&mut self) {
        WALK_HOOK.with(|slot| *slot.borrow_mut() = None);
    }
}

fn gated_hash<'a>(
    calls: &'a AtomicUsize,
    paused: &'a AtomicBool,
    at: usize,
    gates: [&'a SyncGate; 2],
) -> impl Fn(&ContentHash) -> u64 + 'a {
    move |c| {
        let call = calls.fetch_add(1, Ordering::AcqRel);
        if call == at && !paused.swap(true, Ordering::AcqRel) {
            assert!(gates[0].wait(), "enter gate aborted before pause");
            assert!(gates[1].wait(), "release gate aborted before completion");
        }
        c.0
    }
}

fn assert_live_scores_valid(
    got: &[(u32, u32)],
    prompt_len: usize,
    valid_workers: &BTreeSet<u32>,
    early_exit: bool,
    context: &str,
) {
    let mut seen = BTreeSet::new();
    for &(worker, score) in got {
        assert!(
            seen.insert(worker),
            "{context}: duplicate worker {worker} in {got:?}"
        );
        assert!(
            valid_workers.contains(&worker),
            "{context}: fabricated worker {worker} not in {valid_workers:?}"
        );
        assert!(
            score >= 1 && score as usize <= prompt_len,
            "{context}: invalid score {score} for prompt len {prompt_len}"
        );
        if early_exit {
            assert_eq!(score, 1, "{context}: early_exit score must be 1");
        }
    }
}

fn assert_deepest_valid(
    kept: &[(u32, u32)],
    prompt_len: usize,
    valid_workers: &BTreeSet<u32>,
    within_mask: u64,
    cap: usize,
    context: &str,
) {
    assert!(
        kept.len() <= cap,
        "{context}: deepest_into returned {} > cap {cap}",
        kept.len()
    );
    assert_live_scores_valid(kept, prompt_len, valid_workers, false, context);
    for &(worker, _) in kept {
        assert!(
            worker < 64 && ((within_mask >> worker) & 1) == 1,
            "{context}: worker {worker} outside within_mask {within_mask:#x}"
        );
    }
}

fn assert_reference_parity(
    index: &ChainIndex,
    reference: &ReferenceIndexer,
    queries: &[Vec<ContentHash>],
    worker_maps: &[(u32, &ChainBlockMap)],
) {
    assert_eq!(
        index.debug_blocks(),
        reference.blocks(),
        "post-quiescence block set diverged from ReferenceIndexer"
    );
    for &(worker, map) in worker_maps {
        assert_eq!(
            index.worker_block_count(worker),
            map.len(),
            "worker {worker} block count disagreed with lane map"
        );
        assert_eq!(
            index.worker_block_count(worker),
            reference.worker_block_count(worker),
            "worker {worker} block count disagreed with ReferenceIndexer"
        );
    }

    let within = [u64::MAX];
    for query in queries {
        let expected = reference.find_matches(query);
        let got_find: BTreeMap<u32, u32> = index
            .find_matches(query, false)
            .scores
            .into_iter()
            .collect();
        assert_eq!(got_find, expected, "find_matches(false) parity mismatch");

        let got_early: BTreeMap<u32, u32> =
            index.find_matches(query, true).scores.into_iter().collect();
        let expected_early: BTreeMap<u32, u32> = expected.keys().map(|&w| (w, 1)).collect();
        assert_eq!(
            got_early, expected_early,
            "find_matches(true) parity mismatch"
        );

        let mut got_score = BTreeMap::new();
        index.score_into(
            query,
            |c| c.0,
            false,
            |w, s| {
                assert!(got_score.insert(w, s).is_none(), "duplicate worker {w}");
            },
        );
        assert_eq!(got_score, expected, "score_into parity mismatch");

        let cap = 2usize;
        let mut kept = Vec::new();
        index.deepest_into(query, |c| c.0, &within, cap, |_| 0, &mut kept);
        assert_eq!(kept.len(), expected.len().min(cap));
        let mut kept_workers = BTreeSet::new();
        let mut min_kept = u32::MAX;
        for &(w, s) in &kept {
            assert!(kept_workers.insert(w));
            assert_eq!(expected.get(&w), Some(&s));
            min_kept = min_kept.min(s);
        }
        for (&w, &s) in &expected {
            if !kept_workers.contains(&w) {
                assert!(
                    s <= min_kept,
                    "deepest_into skipped higher-scoring worker {w}"
                );
            }
        }
    }
}

fn store_both(
    index: &ChainIndex,
    reference: &mut ReferenceIndexer,
    worker: u32,
    blocks: &[StoredBlock],
    parent: Option<SequenceHash>,
    map: &mut ChainBlockMap,
) {
    index
        .apply_stored(worker, blocks, parent, map)
        .expect("apply_stored");
    reference
        .apply_stored(worker, blocks, parent)
        .expect("reference apply_stored");
}

fn remove_both(
    index: &ChainIndex,
    reference: &mut ReferenceIndexer,
    worker: u32,
    hashes: &[SequenceHash],
    map: &mut ChainBlockMap,
) {
    index.apply_removed(worker, hashes, map);
    reference.apply_removed(worker, hashes);
}

#[test]
fn walk_readers_pinned_across_split_locked_reallocation() {
    let index = ChainIndex::with_max_workers(16);
    let mut reference = ReferenceIndexer::new();
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut map0 = ChainBlockMap::default();
    let mut map1 = ChainBlockMap::default();

    let long_chain: Vec<ContentHash> = (0..12).map(|p| content(10_001, p)).collect();
    let mut deep_branch = long_chain[..8].to_vec();
    deep_branch.push(content(10_003, 0));

    let long_blocks = blocks_of(&long_chain);
    let deep_blocks = blocks_of(&deep_branch);
    store_both(&index, &mut reference, w0, &long_blocks, None, &mut map0);
    store_both(
        &index,
        &mut reference,
        w1,
        &long_blocks[..8],
        None,
        &mut map1,
    );
    store_both(
        &index,
        &mut reference,
        w0,
        &deep_blocks[8..],
        Some(long_blocks[7].seq_hash),
        &mut map0,
    );

    let run_id = map0.get(long_blocks[0].seq_hash).expect("head run").run;
    let version_before = index.slab.run(run_id).version.load(Ordering::Acquire);
    let valid_workers: BTreeSet<u32> = [w0, w1].into_iter().collect();

    // Pause both `score_into` and `deepest_into` after `run.snapshot()` (hash call #2).
    let readers_in_hop = SyncGate::new(3);
    let split_done = SyncGate::new(3);
    let score_calls = AtomicUsize::new(0);
    let deepest_calls = AtomicUsize::new(0);
    let score_paused = AtomicBool::new(false);
    let deepest_paused = AtomicBool::new(false);

    let (score_out, deepest_out, find_out) = thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&readers_in_hop, &split_done]);
        let r_score = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&readers_in_hop, &split_done]);
            let mut out = Vec::new();
            index.score_into(
                &long_chain,
                gated_hash(
                    &score_calls,
                    &score_paused,
                    2,
                    [&readers_in_hop, &split_done],
                ),
                false,
                |w, s| out.push((w, s)),
            );
            assert!(
                score_paused.load(Ordering::Acquire),
                "score_into did not pause at call == 2"
            );
            out
        });

        let r_deepest = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&readers_in_hop, &split_done]);
            let mut kept = Vec::new();
            let within = [u64::MAX];
            index.deepest_into(
                &long_chain,
                gated_hash(
                    &deepest_calls,
                    &deepest_paused,
                    2,
                    [&readers_in_hop, &split_done],
                ),
                &within,
                2,
                |_| 0,
                &mut kept,
            );
            assert!(
                deepest_paused.load(Ordering::Acquire),
                "deepest_into did not pause at call == 2"
            );
            kept
        });

        assert!(readers_in_hop.wait());
        // Removing block 3 creates a hole (`end = 4 < held = 8`), triggering `split_locked` at 4.
        remove_both(
            &index,
            &mut reference,
            w0,
            &[long_blocks[3].seq_hash],
            &mut map0,
        );
        assert!(
            index.slab.run(run_id).version.load(Ordering::Acquire) > version_before,
            "split_locked must advance run version"
        );
        assert_eq!(index.slab.run(run_id).len(), 4);
        let find_res: Vec<(u32, u32)> = index
            .find_matches(&long_chain, false)
            .scores
            .into_iter()
            .collect();
        assert!(split_done.wait());

        (
            r_score.join().expect("score_into reader"),
            r_deepest.join().expect("deepest_into reader"),
            find_res,
        )
    });

    assert!(score_paused.load(Ordering::Acquire));
    assert!(deepest_paused.load(Ordering::Acquire));
    assert!(
        score_calls.load(Ordering::Acquire) > long_chain.len() + 1,
        "score_into must detect version bump and retry hop 0"
    );
    assert!(
        deepest_calls.load(Ordering::Acquire) > long_chain.len() + 1,
        "deepest_into must detect version bump and retry hop 0"
    );

    assert_live_scores_valid(
        &score_out,
        long_chain.len(),
        &valid_workers,
        false,
        "split/score",
    );
    assert_deepest_valid(
        &deepest_out,
        long_chain.len(),
        &valid_workers,
        u64::MAX,
        2,
        "split/deepest",
    );
    assert_live_scores_valid(
        &find_out,
        long_chain.len(),
        &valid_workers,
        false,
        "split/find",
    );
    let expected_after_first: Vec<(u32, u32)> =
        reference.find_matches(&long_chain).into_iter().collect();
    assert_eq!(expected_after_first, vec![(w0, 3), (w1, 8)]);
    let mut score_sorted = score_out;
    score_sorted.sort_unstable();
    assert_eq!(score_sorted, expected_after_first);
    let mut deepest_sorted = deepest_out;
    deepest_sorted.sort_unstable();
    assert_eq!(deepest_sorted, expected_after_first);
    let mut find_sorted = find_out;
    find_sorted.sort_unstable();
    assert_eq!(find_sorted, expected_after_first);

    // Concurrent smoke check: exercise `find_matches` (false/true) beside a second split at 2.
    let start = SyncGate::new(2);
    let find_race = thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&start]);
        let w_thread = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&start]);
            assert!(start.wait());
            index.apply_removed(w0, &[long_blocks[1].seq_hash], &mut map0);
        });
        let r_thread = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&start]);
            assert!(start.wait());
            let a: Vec<(u32, u32)> = index
                .find_matches(&long_chain, false)
                .scores
                .into_iter()
                .collect();
            let b: Vec<(u32, u32)> = index
                .find_matches(&long_chain, true)
                .scores
                .into_iter()
                .collect();
            (a, b)
        });
        w_thread.join().expect("split writer");
        r_thread.join().expect("find_matches reader")
    });
    reference.apply_removed(w0, &[long_blocks[1].seq_hash]);
    assert_eq!(index.slab.run(run_id).len(), 2);
    assert_live_scores_valid(
        &find_race.0,
        long_chain.len(),
        &valid_workers,
        false,
        "split2/find",
    );
    let mut split2_full = find_race.0;
    split2_full.sort_unstable();
    assert!(
        split2_full == vec![(w0, 3), (w1, 8)] || split2_full == vec![(w0, 1), (w1, 8)],
        "split2/find must observe exact pre- or post-split scores, got {split2_full:?}"
    );
    assert_live_scores_valid(
        &find_race.1,
        long_chain.len(),
        &valid_workers,
        true,
        "split2/early",
    );
    let mut split2_early = find_race.1;
    split2_early.sort_unstable();
    assert_eq!(split2_early, vec![(w0, 1), (w1, 1)]);

    assert_reference_parity(
        &index,
        &reference,
        &[long_chain, deep_branch],
        &[(w0, &map0), (w1, &map1)],
    );
}

#[test]
fn walk_readers_pinned_across_append_reallocation_and_array_reuse() {
    let index = ChainIndex::with_max_workers(16);
    let mut reference = ReferenceIndexer::new();
    let w0 = index.intern_worker("w0").expect("w0");
    let w_other = index.intern_worker("w_other").expect("w_other");
    let mut map0 = ChainBlockMap::default();
    let mut map_other = ChainBlockMap::default();

    // 8 blocks allocate a 12-word class (`capacity_for(8) == 10`); appending 8 more reallocates.
    let full_chain: Vec<ContentHash> = (0..16).map(|p| content(20_001, p)).collect();
    let unrelated_chain: Vec<ContentHash> = (0..8).map(|p| content(20_999, p)).collect();
    let full_blocks = blocks_of(&full_chain);
    let unrelated_blocks = blocks_of(&unrelated_chain);

    store_both(
        &index,
        &mut reference,
        w0,
        &full_blocks[..8],
        None,
        &mut map0,
    );
    let run_id = map0.get(full_blocks[0].seq_hash).expect("run").run;
    let block_before = index.slab.run(run_id).block.load(Ordering::Acquire);

    // Only `w0` ever touches `full_chain`; `w_other` must never appear in `full_chain` reads.
    let valid_for_full: BTreeSet<u32> = [w0].into_iter().collect();
    let readers_in_hop = SyncGate::new(3);
    let realloc_done = SyncGate::new(3);
    let score_calls = AtomicUsize::new(0);
    let deepest_calls = AtomicUsize::new(0);
    let score_paused = AtomicBool::new(false);
    let deepest_paused = AtomicBool::new(false);

    let (score_out, deepest_out) = thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&readers_in_hop, &realloc_done]);
        let r_score = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&readers_in_hop, &realloc_done]);
            let mut out = Vec::new();
            index.score_into(
                &full_chain,
                gated_hash(
                    &score_calls,
                    &score_paused,
                    2,
                    [&readers_in_hop, &realloc_done],
                ),
                false,
                |w, s| out.push((w, s)),
            );
            assert!(
                score_paused.load(Ordering::Acquire),
                "score_into did not pause at call == 2"
            );
            out
        });

        let r_deepest = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&readers_in_hop, &realloc_done]);
            let mut kept = Vec::new();
            let within = [u64::MAX];
            index.deepest_into(
                &full_chain,
                gated_hash(
                    &deepest_calls,
                    &deepest_paused,
                    2,
                    [&readers_in_hop, &realloc_done],
                ),
                &within,
                2,
                |_| 0,
                &mut kept,
            );
            assert!(
                deepest_paused.load(Ordering::Acquire),
                "deepest_into did not pause at call == 2"
            );
            kept
        });

        assert!(readers_in_hop.wait());
        store_both(
            &index,
            &mut reference,
            w0,
            &full_blocks[8..],
            Some(full_blocks[7].seq_hash),
            &mut map0,
        );
        let block_after = index.slab.run(run_id).block.load(Ordering::Acquire);
        assert_ne!(
            block_after, block_before,
            "append past 12-word class must reallocate the run's hash array"
        );
        // Reuse the released 12-word array slot with unrelated content for `w_other`.
        store_both(
            &index,
            &mut reference,
            w_other,
            &unrelated_blocks,
            None,
            &mut map_other,
        );
        let other_run = map_other
            .get(unrelated_blocks[0].seq_hash)
            .expect("other run")
            .run;
        let reused_block = index.slab.run(other_run).block.load(Ordering::Acquire);
        assert_eq!(
            reused_block, block_before,
            "unrelated 8-block chain must reuse the released 12-word hash array"
        );
        assert!(realloc_done.wait());

        (
            r_score.join().expect("score_into reader"),
            r_deepest.join().expect("deepest_into reader"),
        )
    });

    assert!(score_paused.load(Ordering::Acquire));
    assert!(deepest_paused.load(Ordering::Acquire));
    assert!(score_calls.load(Ordering::Acquire) > full_chain.len() + 1);
    assert!(deepest_calls.load(Ordering::Acquire) > full_chain.len() + 1);
    assert_live_scores_valid(
        &score_out,
        full_chain.len(),
        &valid_for_full,
        false,
        "append/score",
    );
    assert_deepest_valid(
        &deepest_out,
        full_chain.len(),
        &valid_for_full,
        u64::MAX,
        2,
        "append/deepest",
    );
    assert_eq!(score_out, vec![(w0, 16)]);
    assert_eq!(deepest_out, vec![(w0, 16)]);

    // Concurrent smoke check: exercise `find_matches` beside a second reallocation (16 -> 32).
    let ext_chain: Vec<ContentHash> = (0..32)
        .map(|p| {
            if p < 16 {
                full_chain[p]
            } else {
                content(20_001, p)
            }
        })
        .collect();
    let ext_blocks = blocks_of(&ext_chain);
    let block_mid = index.slab.run(run_id).block.load(Ordering::Acquire);
    let start = SyncGate::new(2);
    let find_out = thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&start]);
        let writer_t = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&start]);
            assert!(start.wait());
            index
                .apply_stored(
                    w0,
                    &ext_blocks[16..],
                    Some(ext_blocks[15].seq_hash),
                    &mut map0,
                )
                .expect("second realloc append");
        });
        let reader_t = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&start]);
            assert!(start.wait());
            index
                .find_matches(&ext_chain, false)
                .scores
                .into_iter()
                .collect::<Vec<_>>()
        });
        writer_t.join().expect("append writer");
        reader_t.join().expect("find reader")
    });
    reference
        .apply_stored(w0, &ext_blocks[16..], Some(ext_blocks[15].seq_hash))
        .expect("ref second realloc");
    assert_ne!(
        index.slab.run(run_id).block.load(Ordering::Acquire),
        block_mid
    );
    assert_live_scores_valid(
        &find_out,
        ext_chain.len(),
        &valid_for_full,
        false,
        "append/find",
    );
    assert!(
        find_out == vec![(w0, 16)] || find_out == vec![(w0, 32)],
        "append/find must observe exact pre- or post-append length, got {find_out:?}"
    );

    assert_reference_parity(
        &index,
        &reference,
        &[full_chain, ext_chain, unrelated_chain],
        &[(w0, &map0), (w_other, &map_other)],
    );
}

#[test]
fn walk_readers_pinned_across_unlink_child_compaction_and_table_free() {
    let index = ChainIndex::with_max_workers(16);
    let mut reference = ReferenceIndexer::new();
    let w0 = index.intern_worker("w0").expect("w0");
    let w_other = index.intern_worker("w_other").expect("w_other");
    let mut map0 = ChainBlockMap::default();
    let mut map_other = ChainBlockMap::default();

    // `chains[0]` occupies `parent_run` (`[p0, p1, c0]`); `chains[1..7]` fill 6 live child slots.
    let parent = [content(30_001, 0), content(30_001, 1)];
    let chains: Vec<Vec<ContentHash>> = (0..7)
        .map(|i| vec![parent[0], parent[1], content(30_100 + i, 0)])
        .collect();
    let all_blocks: Vec<Vec<StoredBlock>> = chains.iter().map(|c| blocks_of(c)).collect();

    store_both(&index, &mut reference, w0, &all_blocks[0], None, &mut map0);
    for blocks in &all_blocks[1..] {
        store_both(
            &index,
            &mut reference,
            w0,
            &blocks[2..],
            Some(blocks[1].seq_hash),
            &mut map0,
        );
    }

    let parent_run = map0.get(all_blocks[0][0].seq_hash).expect("parent run").run;
    let table_before = index.slab.run(parent_run).children.load(Ordering::Acquire);
    assert_eq!(index.arena.table_slots(table_before), 8);
    assert_eq!(index.arena.table_live(table_before), 6);
    let valid_workers: BTreeSet<u32> = [w0].into_iter().collect();

    // Pause right before `arena.table_find(window.children, child_key)` (hash call #4).
    let readers_at_table = SyncGate::new(3);
    let compact_done = SyncGate::new(3);
    let score_calls = AtomicUsize::new(0);
    let deepest_calls = AtomicUsize::new(0);
    let score_paused = AtomicBool::new(false);
    let deepest_paused = AtomicBool::new(false);
    let survivor = &chains[6];

    let (score_out, deepest_out) = thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&readers_at_table, &compact_done]);
        let r_score = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&readers_at_table, &compact_done]);
            let mut out = Vec::new();
            index.score_into(
                survivor,
                gated_hash(
                    &score_calls,
                    &score_paused,
                    4,
                    [&readers_at_table, &compact_done],
                ),
                false,
                |w, s| out.push((w, s)),
            );
            assert!(
                score_paused.load(Ordering::Acquire),
                "score_into did not pause at call == 4"
            );
            out
        });

        let r_deepest = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&readers_at_table, &compact_done]);
            let mut kept = Vec::new();
            let within = [u64::MAX];
            index.deepest_into(
                survivor,
                gated_hash(
                    &deepest_calls,
                    &deepest_paused,
                    4,
                    [&readers_at_table, &compact_done],
                ),
                &within,
                2,
                |_| 0,
                &mut kept,
            );
            assert!(
                deepest_paused.load(Ordering::Acquire),
                "deepest_into did not pause at call == 4"
            );
            kept
        });

        assert!(readers_at_table.wait());
        // Unlink 5 of 6 children -> `dead == 5 > 8 / 2`, triggering `unlink_child` compaction.
        for blocks in &all_blocks[1..=5] {
            remove_both(&index, &mut reference, w0, &[blocks[2].seq_hash], &mut map0);
        }
        let table_after = index.slab.run(parent_run).children.load(Ordering::Acquire);
        assert_ne!(table_after, NONE);
        assert_ne!(
            table_after, table_before,
            "unlink_child must compact and replace child table past half tombstones"
        );
        assert_eq!(index.arena.table_dead(table_after), 0);

        // Allocate an unrelated branching tree for `w_other` to reuse the freed 8-slot table.
        let other_p = [content(31_001, 0), content(31_001, 1)];
        let other_chains: Vec<Vec<ContentHash>> = (0..6)
            .map(|i| vec![other_p[0], other_p[1], content(31_100 + i, 0)])
            .collect();
        let other_blocks: Vec<Vec<StoredBlock>> =
            other_chains.iter().map(|c| blocks_of(c)).collect();
        store_both(
            &index,
            &mut reference,
            w_other,
            &other_blocks[0],
            None,
            &mut map_other,
        );
        for blocks in &other_blocks[1..] {
            store_both(
                &index,
                &mut reference,
                w_other,
                &blocks[2..],
                Some(blocks[1].seq_hash),
                &mut map_other,
            );
        }
        let other_parent = map_other
            .get(other_blocks[0][0].seq_hash)
            .expect("other parent")
            .run;
        let other_table = index
            .slab
            .run(other_parent)
            .children
            .load(Ordering::Acquire);
        assert_eq!(
            other_table, table_before,
            "unrelated branching tree must reuse the freed 8-slot child table"
        );
        assert!(compact_done.wait());

        (
            r_score.join().expect("score_into reader"),
            r_deepest.join().expect("deepest_into reader"),
        )
    });

    assert!(score_paused.load(Ordering::Acquire));
    assert!(deepest_paused.load(Ordering::Acquire));
    assert_live_scores_valid(
        &score_out,
        survivor.len(),
        &valid_workers,
        false,
        "unlink/score",
    );
    assert_deepest_valid(
        &deepest_out,
        survivor.len(),
        &valid_workers,
        u64::MAX,
        2,
        "unlink/deepest",
    );
    assert_eq!(score_out, vec![(w0, 3)]);
    assert_eq!(deepest_out, vec![(w0, 3)]);

    // Concurrent smoke check: exercise `find_matches` beside unlinking the last child (`-> NONE`).
    let start = SyncGate::new(2);
    let find_out = thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&start]);
        let remover = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&start]);
            assert!(start.wait());
            index.apply_removed(w0, &[all_blocks[6][2].seq_hash], &mut map0);
        });
        let reader = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&start]);
            assert!(start.wait());
            index
                .find_matches(survivor, false)
                .scores
                .into_iter()
                .collect::<Vec<_>>()
        });
        remover.join().expect("last unlink");
        reader.join().expect("find reader")
    });
    reference.apply_removed(w0, &[all_blocks[6][2].seq_hash]);
    assert_eq!(
        index.slab.run(parent_run).children.load(Ordering::Acquire),
        NONE
    );
    assert_live_scores_valid(
        &find_out,
        survivor.len(),
        &valid_workers,
        false,
        "unlink_empty/find",
    );
    assert!(
        find_out == vec![(w0, 3)] || find_out == vec![(w0, 2)],
        "unlink_empty/find must observe exact pre- or post-unlink length, got {find_out:?}"
    );

    assert_reference_parity(
        &index,
        &reference,
        &chains,
        &[(w0, &map0), (w_other, &map_other)],
    );
}

#[test]
fn walk_readers_pinned_across_apply_cleared() {
    for pause_in_child_run in [false, true] {
        let index = ChainIndex::with_max_workers(16);
        let mut reference = ReferenceIndexer::new();
        let w_clear = index.intern_worker("w_clear").expect("w_clear");
        let w_keep = index.intern_worker("w_keep").expect("w_keep");
        let mut map_clear = ChainBlockMap::default();
        let mut map_keep = ChainBlockMap::default();

        let shared: Vec<ContentHash> = (0..6).map(|p| content(40_001, p)).collect();
        let mut only_clear = shared[..3].to_vec();
        only_clear.extend((0..4).map(|p| content(40_002, p)));
        let mut only_keep = shared[..3].to_vec();
        only_keep.extend((0..3).map(|p| content(40_003, p)));

        let clear_blocks = blocks_of(&only_clear);
        let keep_blocks = blocks_of(&only_keep);
        // Store `keep_blocks` first so `only_clear`'s suffix sits in a `w_clear`-only child run.
        store_both(
            &index,
            &mut reference,
            w_keep,
            &keep_blocks,
            None,
            &mut map_keep,
        );
        store_both(
            &index,
            &mut reference,
            w_clear,
            &clear_blocks,
            None,
            &mut map_clear,
        );

        let keep_run = map_keep.get(keep_blocks[0].seq_hash).expect("keep run").run;
        let clear_child = map_clear
            .get(clear_blocks[3].seq_hash)
            .expect("clear child run")
            .run;
        assert_ne!(
            keep_run, clear_child,
            "only_clear suffix must live in a w_clear-only child run"
        );
        assert_eq!(index.slab.run(clear_child).len(), 4);

        let pause_call = if pause_in_child_run { 6 } else { 2 };
        let valid_workers: BTreeSet<u32> = [w_clear, w_keep].into_iter().collect();
        let readers_paused = SyncGate::new(3);
        let cleared_done = SyncGate::new(3);
        let score_paused = AtomicBool::new(false);
        let deepest_paused = AtomicBool::new(false);
        let score_calls = AtomicUsize::new(0);
        let deepest_calls = AtomicUsize::new(0);

        // `call == 2` pins hop 0 on `keep_run`; `call == 6` pins hop 1 on `clear_child`.
        let (score_out, deepest_out, find_out) = thread::scope(|scope| {
            let _gates = AbortUnfinishedGatesOnDrop(&[&readers_paused, &cleared_done]);
            let r_score = scope.spawn(|| {
                let _g = AbortUnfinishedGatesOnDrop(&[&readers_paused, &cleared_done]);
                let mut out = Vec::new();
                index.score_into(
                    &only_clear,
                    gated_hash(
                        &score_calls,
                        &score_paused,
                        pause_call,
                        [&readers_paused, &cleared_done],
                    ),
                    false,
                    |w, s| out.push((w, s)),
                );
                assert!(
                    score_paused.load(Ordering::Acquire),
                    "score_into did not pause at call == {pause_call}"
                );
                out
            });

            let r_deepest = scope.spawn(|| {
                let _g = AbortUnfinishedGatesOnDrop(&[&readers_paused, &cleared_done]);
                let mut kept = Vec::new();
                let within = [u64::MAX];
                index.deepest_into(
                    &only_clear,
                    gated_hash(
                        &deepest_calls,
                        &deepest_paused,
                        pause_call,
                        [&readers_paused, &cleared_done],
                    ),
                    &within,
                    2,
                    |_| 0,
                    &mut kept,
                );
                assert!(
                    deepest_paused.load(Ordering::Acquire),
                    "deepest_into did not pause at call == {pause_call}"
                );
                kept
            });

            assert!(readers_paused.wait());
            let died_before = index.worker_counters[w_clear as usize]
                .runs_died
                .load(Ordering::Acquire);
            index.apply_cleared(w_clear, &mut map_clear);
            reference.apply_cleared(w_clear);
            let died_after = index.worker_counters[w_clear as usize]
                .runs_died
                .load(Ordering::Acquire);
            assert!(
                died_after > died_before,
                "apply_cleared must kill w_clear's child run (runs_died stayed {died_after})"
            );
            assert_eq!(index.slab.run(clear_child).len(), 0);
            let find_res: Vec<(u32, u32)> = index
                .find_matches(&only_clear, false)
                .scores
                .into_iter()
                .collect();
            assert!(cleared_done.wait());

            (
                r_score.join().expect("score reader"),
                r_deepest.join().expect("deepest reader"),
                find_res,
            )
        });

        assert!(score_paused.load(Ordering::Acquire));
        assert!(deepest_paused.load(Ordering::Acquire));
        assert!(
            score_calls.load(Ordering::Acquire) > only_clear.len() + 1,
            "score_into must exceed unretried root-only call count"
        );
        assert!(
            deepest_calls.load(Ordering::Acquire) > only_clear.len() + 1,
            "deepest_into must exceed unretried root-only call count"
        );
        assert_live_scores_valid(
            &score_out,
            only_clear.len(),
            &valid_workers,
            false,
            "clear/score",
        );
        assert_deepest_valid(
            &deepest_out,
            only_clear.len(),
            &valid_workers,
            u64::MAX,
            2,
            "clear/deepest",
        );
        assert_eq!(find_out, vec![(w_keep, 3)]);
        if pause_in_child_run {
            // Hop 0 confirmed `w_clear` and `w_keep` at prefix 3 before hop 1 saw the killed child.
            let mut both_at_3 = vec![(w_clear, 3), (w_keep, 3)];
            both_at_3.sort_unstable();
            let mut score_sorted = score_out;
            score_sorted.sort_unstable();
            assert_eq!(
                score_sorted, both_at_3,
                "score_into must retain both hop-0 prefix-3 holders when hop 1 retries killed child"
            );
            let mut deepest_sorted = deepest_out;
            deepest_sorted.sort_unstable();
            assert_eq!(
                deepest_sorted, both_at_3,
                "deepest_into must retain both hop-0 prefix-3 holders when hop 1 retries killed child"
            );
        } else {
            assert_eq!(score_out, vec![(w_keep, 3)]);
            assert_eq!(deepest_out, vec![(w_keep, 3)]);
        }
        assert_eq!(index.worker_block_count(w_clear), 0);

        assert_reference_parity(
            &index,
            &reference,
            &[shared, only_clear, only_keep],
            &[(w_clear, &map_clear), (w_keep, &map_keep)],
        );
    }
}

#[test]
fn walk_readers_pinned_across_run_id_reuse_generation_bump() {
    for window_between_hops in [true, false] {
        let index = ChainIndex::with_max_workers(16);
        let mut reference = ReferenceIndexer::new();
        let w0 = index.intern_worker("w0").expect("w0");
        let w1 = index.intern_worker("w1").expect("w1");
        let w_partial = index.intern_worker("w_partial").expect("w_partial");
        let w_intruder = index.intern_worker("w_intruder").expect("w_intruder");
        let mut map0 = ChainBlockMap::default();
        let mut map1 = ChainBlockMap::default();
        let mut map_partial = ChainBlockMap::default();
        let mut map_intruder = ChainBlockMap::default();

        // `w0` + `w1` share `parent_run` (`[p0, p1]`), forcing `w0`'s suffix into a separate child run.
        let mut query: Vec<ContentHash> = (0..6).map(|p| content(50_001, p)).collect();
        let intruder_chain: Vec<ContentHash> = (0..10).map(|p| content(50_999, p)).collect();
        let query_blocks = blocks_of(&query);
        let intruder_blocks = blocks_of(&intruder_chain);

        store_both(
            &index,
            &mut reference,
            w0,
            &query_blocks[..2],
            None,
            &mut map0,
        );
        store_both(
            &index,
            &mut reference,
            w1,
            &query_blocks[..2],
            None,
            &mut map1,
        );
        store_both(
            &index,
            &mut reference,
            w0,
            &query_blocks[2..],
            Some(query_blocks[1].seq_hash),
            &mut map0,
        );
        store_both(
            &index,
            &mut reference,
            w_partial,
            &query_blocks[..1],
            None,
            &mut map_partial,
        );

        let parent_run = map0.get(query_blocks[0].seq_hash).expect("parent run").run;
        let child_run = map0.get(query_blocks[2].seq_hash).expect("child run").run;
        assert_ne!(
            parent_run, child_run,
            "suffix must occupy a distinct child run"
        );
        assert_eq!(index.slab.run(parent_run).len(), 2);
        assert_eq!(index.slab.run(child_run).len(), 4);

        let child_gen_before = index.slab.run(child_run).generation();
        // `w_intruder` never holds any block of `query` and must never be fabricated.
        let valid_for_query: BTreeSet<u32> = [w0, w1, w_partial].into_iter().collect();

        let reader_paused = SyncGate::new(3);
        let reuse_done = SyncGate::new(3);
        let score_paused = AtomicBool::new(false);
        let deepest_paused = AtomicBool::new(false);
        let hash_calls = AtomicUsize::new(0);
        let deepest_calls = AtomicUsize::new(0);

        let ((score_out, score_walked), (deepest_out, deepest_walked)) = thread::scope(|scope| {
            let _gates = AbortUnfinishedGatesOnDrop(&[&reader_paused, &reuse_done]);
            let r_score = scope.spawn(|| {
                let _g = AbortUnfinishedGatesOnDrop(&[&reader_paused, &reuse_done]);
                let mut out = Vec::new();
                let walked = if window_between_hops {
                    // `report(w_partial, 1)` runs on hop 0 AFTER `next = Some((child_run, gen))`.
                    index.score_into(
                        &query,
                        |c| c.0,
                        false,
                        |w, s| {
                            out.push((w, s));
                            if w == w_partial && !score_paused.swap(true, Ordering::AcqRel) {
                                assert!(
                                    reader_paused.wait(),
                                    "reader_paused aborted in report callback"
                                );
                                assert!(reuse_done.wait(), "reuse_done aborted in report callback");
                            }
                        },
                    )
                } else {
                    // Pause inside hop-1 `matched_blocks` (`call == 4`: 1 head + 2 hop0 + 1 child_key).
                    index.score_into(
                        &query,
                        gated_hash(&hash_calls, &score_paused, 4, [&reader_paused, &reuse_done]),
                        false,
                        |w, s| out.push((w, s)),
                    )
                };
                assert!(
                    score_paused.load(Ordering::Acquire),
                    "score_into did not pause"
                );
                (out, walked)
            });

            let r_deepest = scope.spawn(|| {
                let _g = AbortUnfinishedGatesOnDrop(&[&reader_paused, &reuse_done]);
                let mut kept = Vec::new();
                let within = [u64::MAX];
                // Pause `deepest_into` inside hop-1 `matched_blocks` across the exact same reuse.
                let walked = index.deepest_into(
                    &query,
                    gated_hash(
                        &deepest_calls,
                        &deepest_paused,
                        4,
                        [&reader_paused, &reuse_done],
                    ),
                    &within,
                    3,
                    |_| 0,
                    &mut kept,
                );
                assert!(
                    deepest_paused.load(Ordering::Acquire),
                    "deepest_into did not pause at call == 4"
                );
                (kept, walked)
            });

            assert!(reader_paused.wait());
            // Remove all blocks of `child_run` so `child_run` returns to `slab.free`, then reuse it.
            let child_seq_hashes: Vec<SequenceHash> =
                query_blocks[2..].iter().map(|b| b.seq_hash).collect();
            remove_both(&index, &mut reference, w0, &child_seq_hashes, &mut map0);
            store_both(
                &index,
                &mut reference,
                w_intruder,
                &intruder_blocks,
                None,
                &mut map_intruder,
            );
            let reused_run = map_intruder
                .get(intruder_blocks[0].seq_hash)
                .expect("reused run")
                .run;
            assert_eq!(
                reused_run, child_run,
                "new unrelated chain must reuse freed run id {child_run}"
            );
            assert_eq!(
                index.slab.run(child_run).generation(),
                child_gen_before + 1,
                "reincarnated run must advance generation"
            );
            assert!(reuse_done.wait());

            (
                r_score.join().expect("score reader thread"),
                r_deepest.join().expect("deepest reader thread"),
            )
        });

        assert!(score_paused.load(Ordering::Acquire));
        assert!(deepest_paused.load(Ordering::Acquire));
        assert_eq!(
            score_walked, 1,
            "window_between_hops={window_between_hops}: score_into must reject reincarnated child run on generation mismatch without walking hop 1"
        );
        assert_eq!(
            deepest_walked, 1,
            "window_between_hops={window_between_hops}: deepest_into must reject reincarnated child run on generation mismatch without walking hop 1"
        );
        assert_live_scores_valid(
            &score_out,
            query.len(),
            &valid_for_query,
            false,
            "reuse/score",
        );
        assert_deepest_valid(
            &deepest_out,
            query.len(),
            &valid_for_query,
            u64::MAX,
            3,
            "reuse/deepest",
        );
        let mut expected_reuse = vec![(w0, 2), (w1, 2), (w_partial, 1)];
        expected_reuse.sort_unstable();
        let mut score_sorted = score_out;
        score_sorted.sort_unstable();
        assert_eq!(
            score_sorted, expected_reuse,
            "generation mismatch must stop score_into at exact parent prefix"
        );
        let mut deepest_sorted = deepest_out;
        deepest_sorted.sort_unstable();
        assert_eq!(
            deepest_sorted, expected_reuse,
            "generation mismatch must stop deepest_into at exact parent prefix"
        );

        query.push(content(50_003, 0));
        assert_reference_parity(
            &index,
            &reference,
            &[query, intruder_chain],
            &[
                (w0, &map0),
                (w1, &map1),
                (w_partial, &map_partial),
                (w_intruder, &map_intruder),
            ],
        );
    }
}

#[test]
fn chain_index_three_thread_combined_schedule_with_reference_parity() {
    let index = ChainIndex::with_max_workers(16);
    let mut reference = ReferenceIndexer::new();
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let mut map0 = ChainBlockMap::default();
    let mut map1 = ChainBlockMap::default();
    let mut map2 = ChainBlockMap::default();

    let base: Vec<ContentHash> = (0..10).map(|p| content(60_001, p)).collect();
    let mut branch_a = base[..4].to_vec();
    branch_a.extend((0..8).map(|p| content(60_002, p)));
    let mut branch_b = base[..4].to_vec();
    branch_b.extend((0..6).map(|p| content(60_003, p)));
    let solo: Vec<ContentHash> = (0..9).map(|p| content(60_004, p)).collect();

    let base_blocks = blocks_of(&base);
    let branch_a_blocks = blocks_of(&branch_a);
    let branch_b_blocks = blocks_of(&branch_b);
    let solo_blocks = blocks_of(&solo);

    let valid_shared: BTreeSet<u32> = [w0, w1].into_iter().collect();
    let valid_solo: BTreeSet<u32> = [w2].into_iter().collect();
    let queries = [
        base.clone(),
        branch_a.clone(),
        branch_b.clone(),
        solo.clone(),
    ];

    let round_start = SyncGate::new(3);
    let hook_hits = Arc::new(AtomicUsize::new(0));
    let pinned_calls = AtomicUsize::new(0);
    let pinned_paused = AtomicBool::new(false);
    let reads_checked = AtomicUsize::new(0);

    store_both(&index, &mut reference, w0, &base_blocks, None, &mut map0);
    store_both(&index, &mut reference, w2, &solo_blocks, None, &mut map2);

    let w1_at_hook = Arc::new(SyncGate::new(3));
    let w0_done_phase1 = SyncGate::new(2);
    let mid_checked = Arc::new(SyncGate::new(2));

    thread::scope(|scope| {
        let _gates =
            AbortUnfinishedGatesOnDrop(&[&round_start, &w1_at_hook, &w0_done_phase1, &mid_checked]);
        let writer0 = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&round_start, &w1_at_hook, &w0_done_phase1]);
            assert!(round_start.wait());
            assert!(w1_at_hook.wait());
            index
                .apply_stored(
                    w0,
                    &branch_a_blocks[4..],
                    Some(branch_a_blocks[3].seq_hash),
                    &mut map0,
                )
                .expect("w0 split branch_a");
            let rm: Vec<SequenceHash> = base_blocks[6..].iter().map(|b| b.seq_hash).collect();
            index.apply_removed(w0, &rm, &mut map0);
            assert!(w0_done_phase1.wait());
        });

        let writer1 = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&round_start, &w1_at_hook, &mid_checked]);
            let _reset = ResetWalkHookOnDrop;
            let h_at = Arc::clone(&w1_at_hook);
            let h_mid = Arc::clone(&mid_checked);
            let hits = Arc::clone(&hook_hits);
            let fired = AtomicBool::new(false);
            WALK_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == WalkPoint::BeforeConfirm && !fired.swap(true, Ordering::AcqRel) {
                        hits.fetch_add(1, Ordering::AcqRel);
                        assert!(h_at.wait(), "w1_at_hook aborted");
                        assert!(h_mid.wait(), "mid_checked aborted");
                    }
                }));
            });
            assert!(round_start.wait());
            index
                .apply_stored(w1, &branch_b_blocks, None, &mut map1)
                .expect("w1 store branch_b");
            assert_eq!(
                hook_hits.load(Ordering::Acquire),
                1,
                "WalkPoint::BeforeConfirm hook did not fire"
            );
            index.apply_cleared(w2, &mut map2);
            index
                .apply_stored(w2, &solo_blocks[..5], None, &mut map2)
                .expect("w2 re-store solo prefix");
        });

        let reader = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[
                &round_start,
                &w1_at_hook,
                &w0_done_phase1,
                &mid_checked,
            ]);
            assert!(round_start.wait());
            // Phase 1: hold a lock-free `run.snapshot()` on `base` across `writer0`'s split+remove
            // while `writer1` is parked at `WalkPoint::BeforeConfirm`, forcing a retry to `w0 == 6`.
            let mut pinned_out = Vec::new();
            index.score_into(
                &base,
                gated_hash(
                    &pinned_calls,
                    &pinned_paused,
                    2,
                    [w1_at_hook.as_ref(), &w0_done_phase1],
                ),
                false,
                |w, s| pinned_out.push((w, s)),
            );
            assert!(pinned_paused.load(Ordering::Acquire));
            assert!(
                pinned_calls.load(Ordering::Acquire) > base.len() + 1,
                "pinned reader must retry across writer0 split+remove"
            );
            assert_eq!(pinned_out, vec![(w0, 6)]);

            // Assert exact deterministic middle state across all 4 queries before releasing `writer1`.
            let mid_expected = [vec![(w0, 6)], vec![(w0, 12)], vec![(w0, 4)], vec![(w2, 9)]];
            for (q, expected) in queries.iter().zip(&mid_expected) {
                let got: Vec<(u32, u32)> =
                    index.find_matches(q, false).scores.into_iter().collect();
                assert_eq!(
                    &got, expected,
                    "middle state mismatch before writer1 resumes"
                );
            }
            assert!(mid_checked.wait());

            // Phase 2: concurrent reader lookups across `writer1`'s `branch_b` store + `w2` clear/re-store.
            let within = [u64::MAX];
            let mut kept = Vec::new();
            for _ in 0..8 {
                for (qi, q) in queries.iter().enumerate() {
                    let valid = if qi == 3 { &valid_solo } else { &valid_shared };
                    let fm: Vec<(u32, u32)> =
                        index.find_matches(q, false).scores.into_iter().collect();
                    assert_live_scores_valid(&fm, q.len(), valid, false, "combined/find");

                    let fe: Vec<(u32, u32)> =
                        index.find_matches(q, true).scores.into_iter().collect();
                    assert_live_scores_valid(&fe, q.len(), valid, true, "combined/early");

                    let mut sc = Vec::new();
                    index.score_into(q, |c| c.0, false, |w, s| sc.push((w, s)));
                    assert_live_scores_valid(&sc, q.len(), valid, false, "combined/score");

                    index.deepest_into(q, |c| c.0, &within, 2, |_| 0, &mut kept);
                    assert_deepest_valid(&kept, q.len(), valid, u64::MAX, 2, "combined/deepest");
                    if qi < 3 {
                        let check_shared = |scores: &[(u32, u32)]| match qi {
                            0 => {
                                assert!(scores
                                    .iter()
                                    .any(|&(w, s)| w == w0 && (s == 6 || s == 10)));
                                assert!(scores.iter().all(|&(w, s)| w != w1 || s == 4));
                            }
                            1 => {
                                assert!(scores
                                    .iter()
                                    .any(|&(w, s)| w == w0 && (s == 4 || s == 12)));
                                assert!(scores.iter().all(|&(w, s)| w != w1 || s == 4));
                            }
                            _ => {
                                assert!(scores.contains(&(w0, 4)));
                                assert!(scores.iter().all(|&(w, s)| w != w1 || s == 4 || s == 10));
                            }
                        };
                        check_shared(&fm);
                        assert!(fe.contains(&(w0, 1)));
                        check_shared(&sc);
                        check_shared(&kept);
                    } else {
                        assert!(fm.is_empty() || fm == vec![(w2, 5)] || fm == vec![(w2, 9)]);
                        assert!(sc.is_empty() || sc == vec![(w2, 5)] || sc == vec![(w2, 9)]);
                        assert!(kept.is_empty() || kept == vec![(w2, 5)] || kept == vec![(w2, 9)]);
                    }
                    reads_checked.fetch_add(4, Ordering::Relaxed);
                }
            }
        });

        writer0.join().expect("writer0");
        writer1.join().expect("writer1");
        reader.join().expect("reader");
    });

    assert_eq!(hook_hits.load(Ordering::Acquire), 1);
    assert_eq!(reads_checked.load(Ordering::Acquire), 8 * 4 * 4);

    reference
        .apply_stored(w0, &branch_a_blocks[4..], Some(branch_a_blocks[3].seq_hash))
        .expect("ref w0 branch_a");
    let rm: Vec<SequenceHash> = base_blocks[6..].iter().map(|b| b.seq_hash).collect();
    reference.apply_removed(w0, &rm);
    reference
        .apply_stored(w1, &branch_b_blocks, None)
        .expect("ref w1 branch_b");
    reference.apply_cleared(w2);
    reference
        .apply_stored(w2, &solo_blocks[..5], None)
        .expect("ref w2 solo prefix");

    assert_reference_parity(
        &index,
        &reference,
        &queries,
        &[(w0, &map0), (w1, &map1), (w2, &map2)],
    );
}
