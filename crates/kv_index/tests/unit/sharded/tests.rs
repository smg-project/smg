mod intern_race;

use super::*;
use crate::{
    chain_index::tests::{blocks_of, content},
    reference::ReferenceIndexer,
};

fn sorted(scores: OverlapScores) -> Vec<(u32, u32)> {
    let mut v: Vec<(u32, u32)> = scores.scores.into_iter().collect();
    v.sort_unstable();
    v
}

#[test]
fn a_shards_cap_refusal_is_in_the_total() {
    let mut index = ShardedChainIndex::new(2, 8);
    index.shards[1].lower_arena_cap(64);
    let w = index.intern_worker_in(1, "w").expect("id");
    let mut map = ChainBlockMap::default();
    let parent = content(5, 0);
    for i in 0..13 {
        index
            .apply_stored(w, &blocks_of(&[parent, content(6, i)]), None, &mut map)
            .expect("a child within the cap");
    }
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&[parent, content(6, 13)]), None, &mut map),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    assert_eq!(index.stats().cap_refusals, 1);
    let per_shard: Vec<usize> = index
        .shard_stats()
        .iter()
        .map(|stats| stats.cap_refusals)
        .collect();
    assert_eq!(per_shard, vec![0, 1]);
}

#[test]
fn one_shard_is_the_chain_index() {
    let single = ChainIndex::with_max_workers(8);
    let sharded = ShardedChainIndex::new(1, 8);
    let chain: Vec<ContentHash> = (0..40).map(|p| content(1, p)).collect();
    let mut fork = chain[..10].to_vec();
    fork.extend((10..30).map(|p| content(2, p)));
    for (name, contents) in [("a", &chain), ("b", &fork), ("c", &chain)] {
        let (w1, w2) = (
            single.intern_worker(name).expect("id"),
            sharded.intern_worker(name).expect("id"),
        );
        assert_eq!(w1, w2);
        let (mut m1, mut m2) = (ChainBlockMap::default(), ChainBlockMap::default());
        single
            .apply_stored(w1, &blocks_of(contents), None, &mut m1)
            .expect("store");
        sharded
            .apply_stored(w2, &blocks_of(contents), None, &mut m2)
            .expect("store");
        let tail: Vec<SequenceHash> = blocks_of(contents)[25..]
            .iter()
            .map(|block| block.seq_hash)
            .collect();
        single.apply_removed(w1, &tail, &mut m1);
        sharded.apply_removed(w2, &tail, &mut m2);
        assert_eq!(m1.len(), m2.len());
    }
    for query in [&chain, &fork] {
        assert_eq!(
            sorted(single.find_matches(query, false)),
            sorted(sharded.find_matches(query, false))
        );
        assert_eq!(
            sorted(single.find_matches(query, true)),
            sorted(sharded.find_matches(query, true))
        );
    }
    assert_eq!(single.debug_blocks(), sharded.debug_blocks());
    assert_eq!(single.entry_count(), sharded.entry_count());
    assert_eq!(single.current_size(), sharded.current_size());
    assert_eq!(single.stats().arena_bytes, sharded.stats().arena_bytes);
    assert_eq!(sharded.shards(), 1);
    assert_eq!(
        ShardedChainIndex::shard_of(sharded.worker_id("b").expect("b")),
        0
    );
    assert_eq!(single.is_empty(), sharded.is_empty());
    assert!(ShardedChainIndex::new(2, 4).is_empty());
}

#[test]
fn two_shards_are_exact_against_the_reference() {
    let index = ShardedChainIndex::new(2, 8);
    let mut reference = ReferenceIndexer::new();
    let chain: Vec<ContentHash> = (0..60).map(|p| content(3, p)).collect();
    let mut fork = chain[..20].to_vec();
    fork.extend((20..50).map(|p| content(4, p)));
    let names = ["a", "b", "c", "d"];
    let ids: Vec<u32> = names
        .iter()
        .map(|name| index.intern_worker(name).expect("id"))
        .collect();
    let e = index.intern_worker_in(1, "e").expect("id");
    assert_eq!(
        ids.iter()
            .map(|&id| ShardedChainIndex::shard_of(id))
            .collect::<Vec<_>>(),
        vec![0, 1, 0, 1]
    );
    assert_eq!(ShardedChainIndex::shard_of(e), 1);
    assert_eq!(index.intern_worker("e").expect("again"), e);
    let mut maps: Vec<ChainBlockMap> = (0..5).map(|_| ChainBlockMap::default()).collect();
    let workers = [ids[0], ids[1], ids[2], ids[3], e];
    let stores = [
        (0usize, blocks_of(&chain)),
        (1, blocks_of(&chain)),
        (2, blocks_of(&fork)),
        (3, blocks_of(&fork)),
        (4, blocks_of(&chain[..30])),
    ];
    for (slot, blocks) in &stores {
        index
            .apply_stored(workers[*slot], blocks, None, &mut maps[*slot])
            .expect("store");
        reference
            .apply_stored(workers[*slot], blocks, None)
            .expect("ref store");
    }
    let hole: Vec<SequenceHash> = blocks_of(&chain)[10..15]
        .iter()
        .map(|block| block.seq_hash)
        .collect();
    index.apply_removed(workers[1], &hole, &mut maps[1]);
    reference.apply_removed(workers[1], &hole);
    let more = blocks_of(&chain);
    index
        .apply_stored(
            workers[4],
            &more[30..45],
            Some(more[29].seq_hash),
            &mut maps[4],
        )
        .expect("extend");
    reference
        .apply_stored(workers[4], &more[30..45], Some(more[29].seq_hash))
        .expect("ref extend");
    index.apply_cleared(workers[2], &mut maps[2]);
    reference.apply_cleared(workers[2]);
    index.remove_worker(workers[3], std::mem::take(&mut maps[3]));
    reference.remove_worker(workers[3]);
    let mut extended = chain[..45].to_vec();
    extended.extend((45..70).map(|p| content(5, p)));
    for query in [&chain, &fork, &extended, &chain[..12].to_vec()] {
        let expected: Vec<(u32, u32)> = reference.find_matches(query).into_iter().collect();
        assert_eq!(
            sorted(index.find_matches(query, false)),
            expected,
            "{query:?}"
        );
        let first: Vec<(u32, u32)> = expected.iter().map(|&(w, _)| (w, 1)).collect();
        assert_eq!(sorted(index.find_matches(query, true)), first);
    }
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(
        index.current_size(),
        reference.blocks().len(),
        "memberships summed over the shards"
    );
    assert!(index.is_held(workers[0], &maps[0], more[0].seq_hash));
    assert!(!index.is_held(workers[1], &maps[1], more[12].seq_hash));
    assert_eq!(index.worker_block_count(workers[1]), 55);
    assert_eq!(index.worker_block_count(workers[2]), 0);
    assert!(!index.is_empty());
    let per_shard = index.shard_stats();
    assert_eq!(per_shard.len(), 2);
    assert!(per_shard.iter().all(|stats| stats.blocks_live > 0));
    assert_eq!(
        index.entry_count(),
        index.shard(0).entry_count() + index.shard(1).entry_count()
    );
    assert!(index.entry_count() > 60 + 30);
}

#[test]
fn a_lookup_fanned_out_per_shard_is_the_union_lookup() {
    let index = ShardedChainIndex::new(2, 8);
    let contents: Vec<ContentHash> = (0..40).map(|p| content(7, p)).collect();
    let mut workers = Vec::new();
    for (shard, name, len) in [(0, "a", 40), (1, "b", 25), (0, "c", 10), (1, "d", 40)] {
        let worker = index.intern_worker_in(shard, name).expect("id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks_of(&contents[..len]), None, &mut map)
            .expect("store");
        workers.push(worker);
    }
    let query = &contents[..32];
    let mut fanned: Vec<(u32, u32)> = Vec::new();
    for shard in 0..2 {
        index.score_shard_into(
            shard,
            query,
            |c| c.0,
            false,
            |worker, score| {
                fanned.push((worker, score));
            },
        );
    }
    fanned.sort_unstable();
    assert_eq!(fanned, sorted(index.find_matches(query, false)));
    let mut expected = vec![
        (workers[0], 32),
        (workers[1], 25),
        (workers[2], 10),
        (workers[3], 32),
    ];
    expected.sort_unstable();
    assert_eq!(fanned, expected);
    let mut from_shard_1 = Vec::new();
    index.score_shard_into(
        1,
        query,
        |c| c.0,
        false,
        |worker, _| from_shard_1.push(worker),
    );
    from_shard_1.sort_unstable();
    assert_eq!(from_shard_1, vec![workers[1], workers[3]]);
}

#[test]
fn interning_is_idempotent_across_shards() {
    let index = ShardedChainIndex::new(3, 4);
    let a = index.intern_worker_in(2, "a").expect("a");
    assert_eq!(ShardedChainIndex::shard_of(a), 2);
    assert_eq!(index.intern_worker_in(0, "a").expect("a again"), a);
    assert_eq!(index.intern_worker("a").expect("a once more"), a);
    assert_eq!(index.worker_id("a"), Some(a));
    assert_eq!(index.worker_id("zz"), None);
    let placed: Vec<usize> = ["p", "q", "r", "s", "t", "u"]
        .iter()
        .map(|name| ShardedChainIndex::shard_of(index.intern_worker(name).expect("id")))
        .collect();
    assert_eq!(placed.iter().filter(|&&s| s == 0).count(), 2);
    assert_eq!(placed.iter().filter(|&&s| s == 1).count(), 2);
    assert_eq!(placed.iter().filter(|&&s| s == 2).count(), 2);
    for name in ["v", "w", "x", "y"] {
        let _ = index.intern_worker_in(0, name);
    }
    assert!(index.intern_worker_in(0, "overflow").is_err());
}

fn full_nonempty_root_scan(index: &ShardedChainIndex) -> usize {
    (0..index.shards())
        .map(|s| index.shard(s).nonempty_root_count())
        .sum()
}

fn find_colliding_root_hashes(index: &ShardedChainIndex, worker: u32) -> (u64, u64) {
    let mut map = ChainBlockMap::new();
    let mut seen: Vec<u64> = Vec::new();
    let mut h = 10_000u64;
    let collide = loop {
        h += 1;
        let before = index.nonempty_roots.load(Ordering::Acquire);
        let blk = StoredBlock {
            seq_hash: SequenceHash(h),
            content_hash: ContentHash(h),
        };
        index
            .apply_stored(worker, &[blk], None, &mut map)
            .expect("probe store");
        if index.nonempty_roots.load(Ordering::Acquire) == before {
            break h;
        }
        seen.push(h);
    };
    index.apply_cleared(worker, &mut map);
    let b2 = StoredBlock {
        seq_hash: SequenceHash(collide),
        content_hash: ContentHash(collide),
    };
    for cand in seen {
        let b1 = StoredBlock {
            seq_hash: SequenceHash(cand),
            content_hash: ContentHash(cand),
        };
        index
            .apply_stored(worker, &[b1], None, &mut map)
            .expect("cand");
        index
            .apply_stored(worker, &[b2], None, &mut map)
            .expect("collide");
        let same_root = index.shard(0).nonempty_root_count() == 1;
        index.apply_cleared(worker, &mut map);
        if same_root {
            assert!(index.is_empty());
            return (cand, collide);
        }
    }
    panic!("no colliding partner found");
}

#[test]
fn sharded_block_counts_table_emptying_and_is_empty_match_debug_blocks() {
    let idx = ShardedChainIndex::new(4, 16);
    let w0 = idx.intern_worker_in(0, "w0").expect("w0");
    let w1 = idx.intern_worker_in(0, "w1").expect("w1");
    let w2 = idx.intern_worker_in(1, "w2").expect("w2");
    let w3 = idx.intern_worker_in(2, "w3").expect("w3");
    let all_ws = [w0, w1, w2, w3];
    let mut m0 = ChainBlockMap::new();
    let mut m1 = ChainBlockMap::new();
    let mut m2 = ChainBlockMap::new();
    let mut m3 = ChainBlockMap::new();

    let check = |tag: &str| {
        let full = idx.debug_blocks();
        assert_eq!(idx.current_size(), full.len(), "{tag}: current_size");
        assert_eq!(idx.is_empty(), full.is_empty(), "{tag}: is_empty");
        assert_eq!(
            idx.nonempty_roots.load(Ordering::Acquire),
            full_nonempty_root_scan(&idx),
            "{tag}: nonempty_roots vs full scan"
        );
        for &worker in &all_ws {
            let want = full.iter().filter(|&&(bw, _, _, _)| bw == worker).count();
            assert_eq!(idx.worker_block_count(worker), want, "{tag}: {worker:#x}");
        }
    };
    let mk = |seq_base: u64, hs: &[u64]| -> Vec<StoredBlock> {
        hs.iter()
            .enumerate()
            .map(|(i, &h)| StoredBlock {
                seq_hash: SequenceHash(seq_base + i as u64),
                content_hash: ContentHash(h),
            })
            .collect()
    };

    check("init");
    idx.apply_stored(w0, &mk(100, &[1, 2, 3, 4, 5]), None, &mut m0)
        .expect("store w0");
    check("store w0");
    idx.apply_stored(w1, &mk(200, &[1, 2, 3]), None, &mut m1)
        .expect("store w1");
    check("store w1 shared");
    idx.apply_stored(w1, &mk(210, &[9, 10]), Some(SequenceHash(202)), &mut m1)
        .expect("store w1 branch");
    idx.apply_stored(w2, &mk(300, &[1, 2, 3, 4, 5, 6]), None, &mut m2)
        .expect("store w2");
    idx.apply_stored(w3, &mk(400, &[7, 8]), None, &mut m3)
        .expect("store w3");
    assert!(full_nonempty_root_scan(&idx) >= 3);
    check("all stored");

    idx.apply_removed(
        w0,
        &[SequenceHash(102), SequenceHash(9999), SequenceHash(102)],
        &mut m0,
    );
    check("hole remove w0");
    idx.apply_removed(w0, &[SequenceHash(100), SequenceHash(104)], &mut m0);
    check("head/tail remove w0");
    idx.apply_removed(w0, &[SequenceHash(101), SequenceHash(103)], &mut m0);
    check("empty remove w0");

    idx.apply_cleared(w1, &mut m1);
    idx.apply_cleared(w0, &mut m0);
    check("cleared w1 w0");

    idx.remove_worker(w2, m2);
    check("remove_worker w2");
    let w2_reused = idx.intern_worker_in(1, "w2_new").expect("reuse");
    assert_eq!(w2_reused, w2);
    let mut m2_new = ChainBlockMap::new();
    idx.apply_stored(w2_reused, &mk(500, &[11, 12, 13]), None, &mut m2_new)
        .expect("reused store");
    check("reused store");

    idx.remove_worker(w3, m3);
    check("remove_worker w3");
    idx.apply_cleared(w2_reused, &mut m2_new);
    check("final empty");
    assert!(idx.is_empty());

    // Exercise root-shard table upgrade (`prev_key != 0`) and table-emptied `unlink_child` path.
    let (h1, h2) = find_colliding_root_hashes(&idx, w0);
    let b1 = StoredBlock {
        seq_hash: SequenceHash(h1),
        content_hash: ContentHash(h1),
    };
    let b2 = StoredBlock {
        seq_hash: SequenceHash(h2),
        content_hash: ContentHash(h2),
    };
    idx.apply_stored(w0, &[b1], None, &mut m0).expect("b1");
    assert_eq!(idx.nonempty_roots.load(Ordering::Acquire), 1);
    idx.apply_stored(w0, &[b2], None, &mut m0).expect("b2");
    assert_eq!(idx.nonempty_roots.load(Ordering::Acquire), 1);
    assert_eq!(idx.shard(0).nonempty_root_count(), 1);
    assert_eq!(idx.current_size(), 2);
    idx.apply_removed(w0, &[b1.seq_hash], &mut m0);
    assert_eq!(idx.nonempty_roots.load(Ordering::Acquire), 1);
    assert!(!idx.is_empty());
    idx.apply_removed(w0, &[b2.seq_hash], &mut m0);
    assert_eq!(idx.nonempty_roots.load(Ordering::Acquire), 0);
    assert!(idx.is_empty());

    // A store that unwinds part way leaves the count in step with the root shards it linked.
    let oob_idx = ShardedChainIndex::new(1, 4);
    let mut oob_map = ChainBlockMap::new();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = oob_idx.apply_stored(10, &[b1], None, &mut oob_map);
    }));
    assert!(panicked.is_err());
    assert_eq!(oob_idx.is_empty(), oob_idx.debug_blocks().is_empty());
    assert_eq!(
        oob_idx.nonempty_roots.load(Ordering::Acquire),
        full_nonempty_root_scan(&oob_idx)
    );
}

#[test]
fn sharded_cross_shard_handoff_never_reports_empty() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Barrier,
    };

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let wait_val = |slot: &AtomicUsize, done: &AtomicBool, want: usize| -> bool {
        while !done.load(Ordering::Acquire) && slot.load(Ordering::Acquire) != want {
            std::thread::yield_now();
        }
        !done.load(Ordering::Acquire)
    };

    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w1 = index.intern_worker_in(1, "w1").expect("w1");
    let mut m0 = ChainBlockMap::new();
    let mut m1 = ChainBlockMap::new();
    let put = |worker: u32, hash: u64, map: &mut ChainBlockMap| {
        let block = StoredBlock {
            seq_hash: SequenceHash(hash),
            content_hash: ContentHash(hash),
        };
        index
            .apply_stored(worker, &[block], None, map)
            .expect("store");
    };

    let rounds = 500usize;
    let done = AtomicBool::new(false);
    let start = Barrier::new(3);
    let sync = [const { AtomicUsize::new(0) }; 6];
    let clear_after = |w_wait: u32, w_drop: u32, round: usize, map: &mut ChainBlockMap| {
        while !done.load(Ordering::Acquire) && index.worker_block_count(w_wait) == 0 {
            std::thread::yield_now();
        }
        if done.load(Ordering::Acquire) {
            return;
        }
        if round < 4 {
            let seen = sync[1].load(Ordering::Acquire);
            while !done.load(Ordering::Acquire) && sync[1].load(Ordering::Acquire) < seen + 2 {
                std::thread::yield_now();
            }
        }
        if round % 4 < 2 {
            index.apply_cleared(w_drop, map);
        } else {
            index.apply_removed(w_drop, &[SequenceHash(22 + (round - 1) as u64)], map);
        }
    };

    put(w0, 11, &mut m0);
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        let idx = &index;
        let sync_ref = &sync;
        let done_ref = &done;
        let start_ref = &start;
        let m1_ref = &mut m1;
        scope.spawn(move || {
            let _stop = Stop(done_ref);
            start_ref.wait();
            for round in 0..rounds {
                if !wait_val(&sync_ref[2], done_ref, round * 3 + 2) {
                    return;
                }
                if round.is_multiple_of(2) {
                    put(w1, 22 + round as u64, m1_ref);
                } else {
                    clear_after(w0, w1, round, m1_ref);
                }
                sync_ref[5].store(round + 1, Ordering::Release);
            }
        });
        scope.spawn(move || {
            let _stop = Stop(done_ref);
            start_ref.wait();
            for round in 0..rounds {
                if !wait_val(&sync_ref[2], done_ref, round * 3 + 1) {
                    return;
                }
                assert!(!idx.is_empty(), "transient false empty");
                sync_ref[0].fetch_add(1, Ordering::Relaxed);
                sync_ref[3].store(round + 1, Ordering::Release);
                while !done_ref.load(Ordering::Acquire)
                    && sync_ref[2].load(Ordering::Acquire) < round * 3 + 3
                {
                    let in_handoff = sync_ref[2].load(Ordering::Acquire) == round * 3 + 2;
                    assert!(!idx.is_empty(), "transient false empty");
                    sync_ref[0].fetch_add(1, Ordering::Relaxed);
                    if in_handoff {
                        sync_ref[1].fetch_add(1, Ordering::Release);
                    }
                }
                if done_ref.load(Ordering::Acquire) {
                    return;
                }
                let even = round.is_multiple_of(2);
                assert!(!idx.is_empty());
                assert_eq!(
                    (
                        idx.worker_block_count(w0) > 0,
                        idx.worker_block_count(w1) > 0
                    ),
                    (!even, even)
                );
                sync_ref[0].fetch_add(1, Ordering::Relaxed);
                sync_ref[4].store(round + 1, Ordering::Release);
            }
        });
        start.wait();
        for round in 0..rounds {
            sync[2].store(round * 3 + 1, Ordering::Release);
            if !wait_val(&sync[3], &done, round + 1) {
                break;
            }
            sync[2].store(round * 3 + 2, Ordering::Release);
            if round.is_multiple_of(2) {
                clear_after(w1, w0, round, &mut m0);
            } else {
                put(w0, 22 + round as u64, &mut m0);
            }
            if !wait_val(&sync[5], &done, round + 1) {
                break;
            }
            sync[2].store(round * 3 + 3, Ordering::Release);
            if !wait_val(&sync[4], &done, round + 1) {
                break;
            }
        }
        done.store(true, Ordering::Release);
    });
    assert!(sync[0].load(Ordering::Relaxed) >= rounds * 2);
    assert!(sync[1].load(Ordering::Relaxed) >= 4);
    assert!(!index.is_empty());
    index.apply_cleared(w0, &mut m0);
    index.apply_cleared(w1, &mut m1);
    assert!(index.is_empty());
}

#[test]
fn is_empty_never_false_empty_while_block_visible_in_find_matches() {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let idx = ShardedChainIndex::new(1, 16);
    let w0 = idx.intern_worker_in(0, "w0").expect("w0");
    let (h1, h2) = find_colliding_root_hashes(&idx, w0);
    let mut m0 = ChainBlockMap::new();
    let current = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let checks = AtomicUsize::new(0);
    let violations = AtomicUsize::new(0);

    // Illegal iff the exact same `(run_id, generation)` is visible in `head_entry` before and
    // after an `is_empty() == true` read (a re-insert after an empty gap advances `generation`).
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let idx_ref = &idx;
        let cur_ref = &current;
        let stop_ref = &stop;
        let checks_ref = &checks;
        let viol_ref = &violations;

        for _ in 0..4 {
            scope.spawn(move || {
                let _reader_stop = Stop(stop_ref);
                while !stop_ref.load(Ordering::Acquire) {
                    let h = cur_ref.load(Ordering::Acquire);
                    if h == 0 {
                        continue;
                    }
                    let Some(before) = idx_ref.shard(0).head_entry(h) else {
                        continue;
                    };
                    let empty = idx_ref.is_empty();
                    let after = idx_ref.shard(0).head_entry(h);
                    checks_ref.fetch_add(1, Ordering::Relaxed);
                    if empty && after == Some(before) {
                        viol_ref.fetch_add(1, Ordering::Relaxed);
                        stop_ref.store(true, Ordering::Release);
                    }
                }
            });
        }

        // Phase 1: inline single-slot `link_child` (`0 -> 1`) and `unlink_child` (`1 -> 0`).
        for i in 1u64..=60_000 {
            if stop.load(Ordering::Acquire) {
                break;
            }
            current.store(i, Ordering::Release);
            let blk = StoredBlock {
                seq_hash: SequenceHash(i),
                content_hash: ContentHash(i),
            };
            idx.apply_stored(w0, &[blk], None, &mut m0).expect("store");
            idx.apply_cleared(w0, &mut m0);
        }

        // Phase 2: root-table `unlink_child` (`table != NONE` -> `NONE`).
        let b1 = StoredBlock {
            seq_hash: SequenceHash(h1),
            content_hash: ContentHash(h1),
        };
        let b2 = StoredBlock {
            seq_hash: SequenceHash(h2),
            content_hash: ContentHash(h2),
        };
        current.store(h2, Ordering::Release);
        for _ in 0..8_000 {
            if stop.load(Ordering::Acquire) {
                break;
            }
            idx.apply_stored(w0, &[b1], None, &mut m0).expect("b1");
            idx.apply_stored(w0, &[b2], None, &mut m0).expect("b2");
            idx.apply_removed(w0, &[b1.seq_hash], &mut m0);
            idx.apply_removed(w0, &[b2.seq_hash], &mut m0);
        }
        stop.store(true, Ordering::Release);
    });

    assert!(checks.load(Ordering::Relaxed) > 0);
    assert_eq!(violations.load(Ordering::Relaxed), 0);
    assert!(idx.is_empty());
}

#[test]
fn sharded_nonempty_count_never_drifts_under_concurrent_random_ops() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct StopOnPanic<'a>(&'a AtomicBool);
    impl Drop for StopOnPanic<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.store(true, Ordering::Release);
            }
        }
    }

    fn next_rng(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn verify_count_matches_full_scan(index: &ShardedChainIndex, tag: &str) {
        let full = index.debug_blocks();
        let expected_roots = full_nonempty_root_scan(index);
        let count = index.nonempty_roots.load(Ordering::Acquire);
        assert_eq!(count, expected_roots, "{tag}: nonempty_roots vs full scan");
        assert_eq!(index.is_empty(), full.is_empty(), "{tag}: is_empty");
        assert_eq!(index.current_size(), full.len(), "{tag}: current_size");
    }

    for (shards, max_per_shard, threads, workers_per_thread, phases, rounds_per_phase, cap_words) in [
        (4usize, 16usize, 8usize, 3usize, 2usize, 250usize, None),
        (1usize, 32usize, 4usize, 4usize, 2usize, 250usize, None),
        (
            2usize,
            16usize,
            4usize,
            3usize,
            1usize,
            250usize,
            Some(2_048usize),
        ),
    ] {
        let mut index = ShardedChainIndex::new(shards, max_per_shard);
        if let Some(words) = cap_words {
            index.lower_arena_cap(words);
        }
        let max_roots = shards * 512;
        let mut thread_states: Vec<_> = (0..threads)
            .map(|tid| {
                let rng = (0x9e37_79b9_7f4a_7c15u64 ^ ((tid as u64 + 1) * 0xbf58_476d)) | 1;
                let seq_gen = ((tid as u64) + 1) << 32;
                let slots: Vec<(usize, String, u32, ChainBlockMap, Vec<u64>, usize)> = (0
                    ..workers_per_thread)
                    .map(|slot| {
                        let shard = (tid + slot) % shards;
                        let name = format!("t{tid}-s{slot}-0");
                        let id = index.intern_worker_in(shard, &name).expect("intern");
                        (shard, name, id, ChainBlockMap::new(), Vec::new(), 0usize)
                    })
                    .collect();
                (tid, rng, seq_gen, slots)
            })
            .collect();

        for phase in 0..phases {
            let stop = AtomicBool::new(false);
            std::thread::scope(|scope| {
                let _stop = StopOnPanic(&stop);
                let idx = &index;
                let stop_ref = &stop;
                let reader = scope.spawn(move || {
                    let _guard = StopOnPanic(stop_ref);
                    while !stop_ref.load(Ordering::Acquire) {
                        let c = idx.nonempty_roots.load(Ordering::Acquire);
                        assert!(c <= max_roots, "nonempty count {c} exceeded {max_roots}");
                        let _ = idx.is_empty();
                    }
                });

                std::thread::scope(|writers| {
                    for state in &mut thread_states {
                        writers.spawn(move || {
                            let _guard = StopOnPanic(stop_ref);
                            let (tid, rng, seq_gen, slots) = state;
                            for _ in 0..rounds_per_phase {
                                if stop_ref.load(Ordering::Acquire) {
                                    break;
                                }
                                let pick = (next_rng(rng) as usize) % slots.len();
                                let op = (next_rng(rng) as usize) % 100;
                                let (shard, name, wid, map, held, inc) = &mut slots[pick];

                                if op < 46 {
                                    let parent = if !held.is_empty() && (next_rng(rng) & 1) == 0 {
                                        Some(SequenceHash(
                                            held[(next_rng(rng) as usize) % held.len()],
                                        ))
                                    } else {
                                        None
                                    };
                                    let len = 1 + ((next_rng(rng) as usize) % 5);
                                    let mut blks = Vec::with_capacity(len);
                                    let mut seqs = Vec::with_capacity(len);
                                    for _ in 0..len {
                                        *seq_gen += 1;
                                        let content = 1 + (next_rng(rng) % 6);
                                        blks.push(StoredBlock {
                                            seq_hash: SequenceHash(*seq_gen),
                                            content_hash: ContentHash(content),
                                        });
                                        seqs.push(*seq_gen);
                                    }
                                    if idx.apply_stored(*wid, &blks, parent, map).is_ok() {
                                        held.extend(seqs);
                                    }
                                } else if op < 76 {
                                    let n = 1 + ((next_rng(rng) as usize) % 4);
                                    let mut rm = Vec::with_capacity(n);
                                    for _ in 0..n {
                                        if !held.is_empty() && !next_rng(rng).is_multiple_of(4) {
                                            let at = (next_rng(rng) as usize) % held.len();
                                            rm.push(SequenceHash(held.swap_remove(at)));
                                        } else {
                                            rm.push(SequenceHash(
                                                0xffff_0000 + (next_rng(rng) % 64),
                                            ));
                                        }
                                    }
                                    idx.apply_removed(*wid, &rm, map);
                                } else if op < 88 {
                                    idx.apply_cleared(*wid, map);
                                    held.clear();
                                } else {
                                    let old_map = std::mem::take(map);
                                    idx.remove_worker(*wid, old_map);
                                    held.clear();
                                    *inc += 1;
                                    *name = format!("t{tid}-s{pick}-{inc}");
                                    *wid = idx.intern_worker_in(*shard, name).expect("re-intern");
                                }
                            }
                        });
                    }
                });
                stop.store(true, Ordering::Release);
                if let Err(panic) = reader.join() {
                    std::panic::resume_unwind(panic);
                }
            });
            verify_count_matches_full_scan(&index, &format!("shards={shards} phase={phase}"));
        }

        for (_, _, _, slots) in thread_states {
            for (_, _, wid, map, _, _) in slots {
                index.remove_worker(wid, map);
            }
        }
        verify_count_matches_full_scan(&index, &format!("shards={shards} final_empty"));
        assert!(index.is_empty());
        assert!(index.debug_blocks().is_empty());
    }
}
