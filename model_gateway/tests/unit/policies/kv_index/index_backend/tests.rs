use kv_index::compute_content_hash;

use super::*;

fn chain(contents: &[&[u32]]) -> Vec<StoredBlock> {
    let hashes: Vec<ContentHash> = contents.iter().map(|c| compute_content_hash(c)).collect();
    hashes
        .iter()
        .zip(request_prefix_hashes(&hashes))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect()
}

fn backends() -> Vec<KvIndex> {
    vec![KvIndex::chain(), KvIndex::reference()]
}

#[test]
fn every_backend_scores_stores_removals_and_clears_the_same_way() {
    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let request: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    for index in backends() {
        let name = index.name();
        assert!(index.is_empty(), "{name}: empty at start");
        let w1 = index.intern_worker("grpc://w1").unwrap();
        let w2 = index.intern_worker("grpc://w2").unwrap();
        assert_eq!(index.worker_id("grpc://w2"), Some(w2), "{name}");
        let mut held1 = WorkerBlocks::default();
        let mut held2 = WorkerBlocks::default();
        index.apply_stored(w1, &blocks, None, &mut held1).unwrap();
        index
            .apply_stored(w2, &blocks[..2], None, &mut held2)
            .unwrap();
        assert!(!index.is_empty(), "{name}: not empty after stores");
        assert!(held1.contains_key(blocks[2].seq_hash), "{name}");
        assert!(!held2.contains_key(blocks[2].seq_hash), "{name}");
        assert_eq!(held1.len(), 3, "{name}");
        assert_eq!(index.worker_block_count(w1), 3, "{name}");
        assert_eq!(index.worker_block_count(w2), 2, "{name}");
        assert_eq!(index.current_size(), 5, "{name}");

        let scores = index.find_matches(&request, false).scores;
        assert_eq!(scores.get(&w1), Some(&3), "{name}: w1 holds the chain");
        assert_eq!(scores.get(&w2), Some(&2), "{name}: w2 holds two blocks");
        let early = index.find_matches(&request, true).scores;
        assert_eq!(early.get(&w1), Some(&1), "{name}: early exit scores 1");
        assert_eq!(early.get(&w2), Some(&1), "{name}: early exit scores 1");

        index.apply_removed(w1, &[blocks[1].seq_hash], &mut held1);
        let scores = index.find_matches(&request, false).scores;
        assert_eq!(scores.get(&w1), Some(&1), "{name}: hole ends the match");
        assert_eq!(scores.get(&w2), Some(&2), "{name}");
        assert_eq!(index.worker_block_count(w1), 2, "{name}");

        index
            .apply_stored(w1, &blocks[1..2], Some(blocks[0].seq_hash), &mut held1)
            .unwrap();
        let scores = index.find_matches(&request, false).scores;
        assert_eq!(scores.get(&w1), Some(&3), "{name}: healed");

        assert!(
            matches!(
                index.apply_stored(w2, &blocks[2..], Some(SequenceHash(0xdead)), &mut held2),
                Err(ApplyError::ParentBlockNotFound)
            ),
            "{name}"
        );
        let mut fresh = WorkerBlocks::default();
        let w3 = index.intern_worker("grpc://w3").unwrap();
        assert!(
            matches!(
                index.apply_stored(w3, &blocks[1..], Some(blocks[0].seq_hash), &mut fresh),
                Err(ApplyError::WorkerNotTracked)
            ),
            "{name}"
        );

        index.apply_cleared(w1, &mut held1);
        assert!(held1.is_empty(), "{name}: cleared state is empty");
        assert_eq!(index.worker_block_count(w1), 0, "{name}");
        assert!(
            !index.find_matches(&request, false).scores.contains_key(&w1),
            "{name}: cleared worker scores nothing"
        );
        index.remove_worker(w2, held2);
        assert_eq!(index.worker_block_count(w2), 0, "{name}");
        assert!(index.is_empty(), "{name}: empty again");
        assert_eq!(index.current_size(), 0, "{name}");
        assert!(index.debug_blocks().is_empty(), "{name}");
    }
}

#[test]
fn the_chain_index_hands_back_removed_worker_ids_and_knows_when_it_is_empty() {
    let index = KvIndex::chain();
    let first = index.intern_worker("grpc://a").unwrap();
    let mut held = WorkerBlocks::default();
    let blocks = chain(&[&[1, 2, 3, 4]]);
    index.apply_stored(first, &blocks, None, &mut held).unwrap();
    index.remove_worker(first, held);
    assert_eq!(index.worker_id("grpc://a"), None);
    assert!(index.is_empty());
    let again = index.intern_worker("grpc://b").unwrap();
    assert_eq!(again, first);
    let mut held = WorkerBlocks::default();
    index.apply_stored(again, &blocks, None, &mut held).unwrap();
    assert!(!index.is_empty());
    assert_eq!(index.chain_stats().map(|s| s.blocks_live), Some(1));
}

#[test]
fn the_index_names_itself() {
    assert_eq!(KvIndex::chain().name(), "chain");
    assert!(KvIndex::chain().chain_stats().is_some());
    assert!(KvIndex::reference().chain_stats().is_none());
    assert_eq!(
        format!("{:?}", KvIndex::chain()),
        "KvIndex { kind: \"chain\", blocks: 0 }"
    );
}

fn naming(ids: &[u32]) -> Vec<u64> {
    let mut mask = vec![0u64; 1];
    for &id in ids {
        let word = (id / 64) as usize;
        if mask.len() <= word {
            mask.resize(word + 1, 0);
        }
        mask[word] |= 1 << (id % 64);
    }
    mask
}

#[test]
fn the_engines_lookup_keeps_the_deepest_holders_its_mask_names() {
    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    for index in backends() {
        let name = index.name();
        let ids: Vec<u32> = (0..4)
            .map(|at| index.intern_worker(&format!("grpc://w{at}")).unwrap())
            .collect();
        for (&id, depth) in ids.iter().zip([3, 2, 2, 1]) {
            let mut held = WorkerBlocks::default();
            index
                .apply_stored(id, &blocks[..depth], None, &mut held)
                .unwrap();
        }
        assert_eq!(index.worker_number("grpc://w2"), Some(ids[2]), "{name}");
        assert_eq!(index.worker_number("grpc://nobody"), None, "{name}");
        assert_eq!(index.worker_blocks(ids[0]), 3, "{name}");
        let lookup = |within: &[u32], cap: usize, drawn: u32| {
            let mut kept = vec![(u32::MAX, 0)];
            index.deepest_into(&request, 4, &naming(within), cap, &mut |_| drawn, &mut kept);
            kept.sort_unstable();
            kept
        };
        let whole = [(ids[0], 3), (ids[1], 2), (ids[2], 2), (ids[3], 1)];
        assert_eq!(lookup(&ids, 16, 0), whole, "{name}");
        let cut: Vec<_> = (0..2).map(|drawn| lookup(&ids, 2, drawn)).collect();
        for kept in &cut {
            assert_eq!(kept.len(), 2, "{name}");
            assert!(kept.contains(&whole[0]), "{name}: {kept:?}");
            assert!(
                kept.iter().all(|&(_, depth)| depth >= 2),
                "{name}: {kept:?}"
            );
        }
        assert_ne!(cut[0], cut[1], "{name}: the draw chooses");
        assert_eq!(lookup(&ids, 1, 0), [whole[0]], "{name}");
        assert_eq!(lookup(&ids[1..], 16, 0), whole[1..], "{name}");
        assert!(lookup(&ids, 0, 0).is_empty(), "{name}");
        assert!(lookup(&[], 16, 0).is_empty(), "{name}");
    }
}

#[test]
fn multi_shard_lookup_and_id_reuse_stay_dense_across_all_shards() {
    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let contents: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    let request: Vec<u64> = contents.iter().map(|h| h.0).collect();
    let index = KvIndex::chain();
    let mut held = Vec::new();
    let mut ids = Vec::new();
    for at in 0..72usize {
        let id = index.intern_worker(&format!("grpc://w{at}")).unwrap();
        assert!(id < 1024, "dense id {id}");
        let mut wb = WorkerBlocks::default();
        let depth = if at % 18 == 0 { 3 } else { 2 };
        index
            .apply_stored(id, &blocks[..depth], None, &mut wb)
            .unwrap();
        ids.push(id);
        held.push(wb);
    }
    assert_eq!(index.worker_block_count(1024), 0);
    assert_eq!(index.worker_block_count(u32::MAX), 0);

    let mut scored = Vec::new();
    index.score_into(&contents, false, |w, d| scored.push((w, d)));
    scored.sort_unstable();
    let mut matched: Vec<_> = index
        .find_matches(&contents, false)
        .scores
        .into_iter()
        .collect();
    matched.sort_unstable();
    assert_eq!(scored, matched);

    let mut kept = Vec::new();
    index.deepest_into(&request, 4, &naming(&ids), 6, &mut |_| 0, &mut kept);
    assert_eq!(kept.len(), 6);
    assert_eq!(kept.iter().filter(|&&(_, d)| d == 3).count(), 4);
    assert_eq!(kept.iter().filter(|&&(_, d)| d == 2).count(), 2);

    let mut tied_all = Vec::new();
    let tied_ids: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|&id| id != ids[0] && id != ids[18] && id != ids[36] && id != ids[54])
        .collect();
    index.deepest_into(
        &request,
        4,
        &naming(&tied_ids),
        4,
        &mut |n| n - 1,
        &mut tied_all,
    );
    assert_eq!(tied_all.len(), 4);
    assert!(tied_all.iter().all(|&(_, d)| d == 2));

    let shard1_only: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|&id| (128..256).contains(&id))
        .collect();
    assert!(!shard1_only.is_empty());
    let mut single_shard = Vec::new();
    index.deepest_into(
        &request,
        4,
        &naming(&shard1_only),
        4,
        &mut |_| 0,
        &mut single_shard,
    );
    assert_eq!(single_shard.len(), 4);
    assert!(single_shard.iter().all(|&(w, _)| shard1_only.contains(&w)));

    let reused_before = index.numbers_reused();
    let last = ids.pop().unwrap();
    index.remove_worker(last, held.pop().unwrap());
    let fresh = index.intern_worker("grpc://replacement").unwrap();
    assert!(fresh < 1024);
    assert!(index.numbers_reused() > reused_before);
}

#[test]
fn dense_sharded_active_mask_tracks_shards_and_rolls_back_failed_intern() {
    let blocks = chain(&[&[1, 2, 3, 4]]);
    let contents: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    let sharded = DenseSharded::new();
    assert_eq!(sharded.active.load(Ordering::Acquire), 0);

    let mut shard0_ids = Vec::with_capacity(SHARD_BAND);
    for at in 0..SHARD_BAND {
        let id = sharded.intern_worker(&format!("grpc://w{at}")).unwrap();
        assert_eq!(id, at as u32);
        assert_eq!(sharded.active.load(Ordering::Acquire), 1u8 << 0);
        shard0_ids.push(id);
    }

    let w8 = sharded.intern_worker("grpc://w8").unwrap();
    assert_eq!(w8, SHARD_WORKERS as u32);
    assert_eq!(
        sharded.active.load(Ordering::Acquire),
        (1u8 << 0) | (1u8 << 1)
    );
    let mut map8 = ChainBlockMap::default();
    sharded.apply_stored(w8, &blocks, None, &mut map8).unwrap();
    let mut seen = Vec::new();
    sharded.score_into(&contents, false, |w, d| seen.push((w, d)));
    assert_eq!(seen, vec![(w8, 1)]);

    sharded.remove_worker(w8, map8);
    assert_eq!(sharded.active.load(Ordering::Acquire), 1u8 << 0);

    for i in 0..SHARD_WORKERS {
        sharded
            .index
            .intern_worker_in(1, &format!("grpc://raw-empty-s1-{i}"))
            .unwrap();
    }
    assert!(sharded.intern_worker("grpc://overflow-empty-s1").is_err());
    assert_eq!(sharded.active.load(Ordering::Acquire), 1u8 << 0);

    for id in shard0_ids.iter().copied().take(SHARD_BAND - 1) {
        sharded.remove_worker(id, ChainBlockMap::default());
        assert_eq!(sharded.active.load(Ordering::Acquire), 1u8 << 0);
    }
    sharded.remove_worker(shard0_ids[SHARD_BAND - 1], ChainBlockMap::default());
    assert_eq!(sharded.active.load(Ordering::Acquire), 0);

    let partial = DenseSharded::new();
    for at in 0..SHARD_BAND {
        partial.intern_worker(&format!("grpc://p{at}")).unwrap();
    }
    let live_s1 = partial.intern_worker("grpc://p8").unwrap();
    assert_eq!(live_s1, SHARD_WORKERS as u32);
    assert_eq!(
        partial.active.load(Ordering::Acquire),
        (1u8 << 0) | (1u8 << 1)
    );
    for i in 0..(SHARD_WORKERS - 1) {
        partial
            .index
            .intern_worker_in(1, &format!("grpc://raw-live-s1-{i}"))
            .unwrap();
    }
    assert!(partial.intern_worker("grpc://overflow-live-s1").is_err());
    assert_eq!(
        partial.active.load(Ordering::Acquire),
        (1u8 << 0) | (1u8 << 1)
    );
}
