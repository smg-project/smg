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

/// A store a shard declines at its arena cap is counted in the sharded total, like every
/// other counter: the gateway's gauge reads the total.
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

/// One shard is the chain index: the same ids, scores, blocks and counters for the same
/// events.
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

/// Two shards, workers placed round robin and by hand: every lookup, with and without the
/// early exit, and the final block set agree with the reference, through stores,
/// extensions, a divergence, a hole, a clear and a worker's removal.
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
    // A hole in b's chain, e extends after its last block, c is cleared, d leaves.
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
    // The chain is held on both shards: once per shard in the distinct count and the arena.
    let per_shard = index.shard_stats();
    assert_eq!(per_shard.len(), 2);
    assert!(per_shard.iter().all(|stats| stats.blocks_live > 0));
    assert_eq!(
        index.entry_count(),
        index.shard(0).entry_count() + index.shard(1).entry_count()
    );
    assert!(index.entry_count() > 60 + 30);
}

/// A caller that interns into shards of its own choosing, including the same name from
/// two places, gets one id per name and the shard it asked for first.
/// A lookup fanned out one shard at a time reports, over the shards, exactly what the union
/// lookup reports, and a shard reports only the workers it holds.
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
    // Round robin fills the shards evenly for names without a placement.
    let placed: Vec<usize> = ["p", "q", "r", "s", "t", "u"]
        .iter()
        .map(|name| ShardedChainIndex::shard_of(index.intern_worker(name).expect("id")))
        .collect();
    assert_eq!(placed.iter().filter(|&&s| s == 0).count(), 2);
    assert_eq!(placed.iter().filter(|&&s| s == 1).count(), 2);
    assert_eq!(placed.iter().filter(|&&s| s == 2).count(), 2);
    // A shard's slots run out on their own.
    for name in ["v", "w", "x", "y"] {
        let _ = index.intern_worker_in(0, name);
    }
    assert!(index.intern_worker_in(0, "overflow").is_err());
}
