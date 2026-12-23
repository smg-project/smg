use std::sync::atomic::Ordering;

use kv_index::{compute_content_hash, request_prefix_hashes};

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

fn next_draw(state: &mut u64, n: u32) -> u32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((u128::from(z) * u128::from(n)) >> 64) as u32
}

fn assert_zero_alloc(f: impl FnOnce()) {
    #[cfg(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    ))]
    {
        use crate::routers::grpc::testing::bytes_allocated_during;
        assert_eq!(bytes_allocated_during(f), 0);
    }
    #[cfg(not(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    )))]
    drop(f);
}

fn store(idx: &KvIndex, w: u32, blocks: &[StoredBlock]) {
    idx.apply_stored(w, blocks, None, &mut WorkerBlocks::default())
        .unwrap();
}

fn synth_chain(len: u32, salt: u32) -> (Vec<StoredBlock>, Vec<u64>) {
    let hashes: Vec<ContentHash> = (0..len)
        .map(|i| compute_content_hash(&[i + salt, i.wrapping_mul(31), i ^ 0x55aa]))
        .collect();
    let seqs = request_prefix_hashes(&hashes);
    let blocks = hashes
        .iter()
        .zip(seqs)
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect();
    (blocks, hashes.iter().map(|h| h.0).collect())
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
    use std::collections::BTreeMap;

    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let contents: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    let request: Vec<u64> = contents.iter().map(|h| h.0).collect();
    let index = KvIndex::chain();
    let reference = KvIndex::reference();
    let mut held = Vec::new();
    let mut ids = Vec::new();
    let mut ref_ids = Vec::new();
    let mut expected = Vec::new();
    let mut expected_by_name = BTreeMap::new();
    let mut chain_names = BTreeMap::new();
    let mut ref_names = BTreeMap::new();
    for at in 0..72usize {
        let name = format!("grpc://w{at}");
        let id = index.intern_worker(&name).unwrap();
        let ref_id = reference.intern_worker(&name).unwrap();
        assert!(id < 1024, "dense id {id}");
        let depth = if at % 18 == 0 { 3 } else { 2 };
        let mut wb = WorkerBlocks::default();
        index
            .apply_stored(id, &blocks[..depth], None, &mut wb)
            .unwrap();
        let mut ref_wb = WorkerBlocks::default();
        reference
            .apply_stored(ref_id, &blocks[..depth], None, &mut ref_wb)
            .unwrap();
        ids.push(id);
        ref_ids.push(ref_id);
        held.push(wb);
        expected.push((id, depth as u32));
        expected_by_name.insert(name.clone(), depth as u32);
        chain_names.insert(id, name.clone());
        ref_names.insert(ref_id, name);
    }
    expected.sort_unstable();
    let expected_map: BTreeMap<u32, u32> = expected.iter().copied().collect();
    let id_set: BTreeSet<u32> = ids.iter().copied().collect();
    let deepest_ids: BTreeSet<u32> = [ids[0], ids[18], ids[36], ids[54]].into_iter().collect();
    assert_eq!(index.worker_block_count(1024), 0);
    assert_eq!(index.worker_block_count(u32::MAX), 0);

    let mut scored = Vec::new();
    index.score_into(&contents, false, |w, d| scored.push((w, d)));
    scored.sort_unstable();
    assert_eq!(scored, expected);
    let mut matched: Vec<_> = index
        .find_matches(&contents, false)
        .scores
        .into_iter()
        .collect();
    matched.sort_unstable();
    assert_eq!(matched, expected);
    let ref_scores: BTreeMap<String, u32> = reference
        .find_matches(&contents, false)
        .scores
        .into_iter()
        .map(|(w, d)| (ref_names[&w].clone(), d))
        .collect();
    assert_eq!(ref_scores, expected_by_name);

    let all_mask = naming(&ids);
    let mut all_chain = Vec::new();
    index.deepest_into(&request, 4, &all_mask, 72, &mut |_| 0, &mut all_chain);
    all_chain.sort_unstable();
    assert_eq!(all_chain, expected);
    let mut all_ref = Vec::new();
    reference.deepest_into(&request, 4, &naming(&ref_ids), 72, &mut |_| 0, &mut all_ref);
    let chain_by_name: BTreeMap<String, u32> = all_chain
        .iter()
        .map(|&(w, d)| (chain_names[&w].clone(), d))
        .collect();
    let ref_by_name: BTreeMap<String, u32> = all_ref
        .iter()
        .map(|&(w, d)| (ref_names[&w].clone(), d))
        .collect();
    assert_eq!(chain_by_name, ref_by_name);

    let mut kept = Vec::new();
    index.deepest_into(&request, 4, &all_mask, 6, &mut |_| 0, &mut kept);
    assert_eq!(kept.len(), 6);
    let kept_ids: BTreeSet<u32> = kept.iter().map(|&(w, _)| w).collect();
    assert_eq!(kept_ids.len(), 6);
    assert!(kept_ids.is_subset(&id_set));
    assert!(deepest_ids.is_subset(&kept_ids));
    for &(w, d) in &kept {
        assert_eq!(d, expected_map[&w]);
    }

    let mut top1_lo = Vec::with_capacity(1);
    index.deepest_into(&request, 4, &all_mask, 1, &mut |_| 0, &mut top1_lo);
    assert_eq!(top1_lo.len(), 1);
    assert_eq!(top1_lo.capacity(), 1);
    assert!(deepest_ids.contains(&top1_lo[0].0) && top1_lo[0].1 == 3);
    let mut top1_hi = Vec::with_capacity(1);
    index.deepest_into(&request, 4, &all_mask, 1, &mut |n| n - 1, &mut top1_hi);
    assert_eq!(top1_hi.len(), 1);
    assert_eq!(top1_hi.capacity(), 1);
    assert!(deepest_ids.contains(&top1_hi[0].0) && top1_hi[0].1 == 3);
    assert_ne!(top1_lo[0].0, top1_hi[0].0);

    let tied_ids: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|id| !deepest_ids.contains(id))
        .collect();
    let tied_set: BTreeSet<u32> = tied_ids.iter().copied().collect();
    let tied_mask = naming(&tied_ids);
    let (mut tied_lo, mut tied_hi) = (Vec::new(), Vec::new());
    index.deepest_into(&request, 4, &tied_mask, 4, &mut |_| 0, &mut tied_lo);
    index.deepest_into(&request, 4, &tied_mask, 4, &mut |n| n - 1, &mut tied_hi);
    for drawn in [&tied_lo, &tied_hi] {
        let uniq: BTreeSet<u32> = drawn.iter().map(|&(w, _)| w).collect();
        assert_eq!(drawn.len(), 4);
        assert_eq!(uniq.len(), 4);
        assert!(uniq.is_subset(&tied_set));
        assert!(drawn.iter().all(|&(_, d)| d == 2));
    }
    assert_ne!(tied_lo, tied_hi);

    let shard1_only: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|&id| (128..256).contains(&id))
        .collect();
    assert!(!shard1_only.is_empty());
    let shard1_mask = naming(&shard1_only);
    let mut single_shard = Vec::new();
    index.deepest_into(&request, 4, &shard1_mask, 4, &mut |_| 0, &mut single_shard);
    let single_uniq: BTreeSet<u32> = single_shard.iter().map(|&(w, _)| w).collect();
    assert_eq!(single_shard.len(), 4);
    assert_eq!(single_uniq.len(), 4);
    assert!(single_shard
        .iter()
        .all(|&(w, d)| shard1_only.contains(&w) && d == expected_map[&w]));

    assert_zero_alloc(|| {
        index.deepest_into(&request, 4, &all_mask, 1, &mut |_| 0, &mut top1_lo);
    });
    assert_zero_alloc(|| {
        index.deepest_into(&request, 4, &all_mask, 6, &mut |_| 0, &mut kept);
    });
    assert_zero_alloc(|| {
        index.deepest_into(&request, 4, &shard1_mask, 4, &mut |_| 0, &mut single_shard);
    });

    let reused_before = index.numbers_reused();
    let last = ids.pop().unwrap();
    index.remove_worker(last, held.pop().unwrap());
    let fresh = index.intern_worker("grpc://replacement").unwrap();
    assert!(fresh < 1024);
    assert!(index.numbers_reused() > reused_before);
}

#[test]
fn multi_shard_group_capped_deepest_matches_reference() {
    use std::{collections::BTreeMap, sync::mpsc, time::Duration};

    use kv_index::GroupKind;

    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let contents: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    let request: Vec<u64> = contents.iter().map(|h| h.0).collect();
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    let chain_idx = Arc::new(KvIndex::chain());
    let ref_idx = KvIndex::reference();
    let (mut chain_ids, mut ref_ids) = (Vec::new(), Vec::new());
    let (mut chain_names, mut ref_names) = (BTreeMap::new(), BTreeMap::new());
    let mut expected_capped = BTreeMap::new();
    for at in 0..72usize {
        let name = format!("grpc://g{at}");
        let cid = chain_idx.intern_worker(&name).unwrap();
        let rid = ref_idx.intern_worker(&name).unwrap();
        let depth = if at % 9 == 0 { 3 } else { 2 };
        let (mut cwb, mut rwb) = (WorkerBlocks::default(), WorkerBlocks::default());
        chain_idx
            .apply_stored(cid, &blocks[..depth], None, &mut cwb)
            .unwrap();
        ref_idx
            .apply_stored(rid, &blocks[..depth], None, &mut rwb)
            .unwrap();
        let final_depth = if at % 18 == 0 {
            for (idx, id) in [(&*chain_idx, cid), (&ref_idx, rid)] {
                let v = idx.groups().get_or_create(id);
                v.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
                v.main_stored(None, &pairs[..depth]);
                v.group_stored(1, &[blocks[0].seq_hash]);
            }
            1u32
        } else if at % 18 == 9 {
            for (idx, id) in [(&*chain_idx, cid), (&ref_idx, rid)] {
                let v = idx.groups().get_or_create(id);
                v.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
                v.main_stored(None, &pairs[..depth]);
                v.group_stored(1, &[blocks[0].seq_hash]);
                v.group_removed(1, &[blocks[0].seq_hash]);
            }
            0u32
        } else {
            depth as u32
        };
        if final_depth > 0 {
            expected_capped.insert(name.clone(), final_depth);
        }
        chain_ids.push(cid);
        ref_ids.push(rid);
        chain_names.insert(cid, name.clone());
        ref_names.insert(rid, name);
    }

    let all_mask = naming(&chain_ids);
    let (mut got_all, mut want_all) = (Vec::new(), Vec::new());
    chain_idx.deepest_into(&request, 4, &all_mask, 72, &mut |_| 0, &mut got_all);
    ref_idx.deepest_into(
        &request,
        4,
        &naming(&ref_ids),
        72,
        &mut |_| 0,
        &mut want_all,
    );
    let got_by_name: BTreeMap<String, u32> = got_all
        .iter()
        .map(|&(w, d)| (chain_names[&w].clone(), d))
        .collect();
    let want_by_name: BTreeMap<String, u32> = want_all
        .iter()
        .map(|&(w, d)| (ref_names[&w].clone(), d))
        .collect();
    assert_eq!(got_by_name, expected_capped);
    assert_eq!(got_by_name, want_by_name);

    let mut top1 = Vec::with_capacity(1);
    chain_idx.deepest_into(&request, 4, &all_mask, 1, &mut |_| 0, &mut top1);
    assert_eq!(top1.len(), 1);
    assert_eq!(top1.capacity(), 1);
    assert_eq!(top1[0].1, 2);
    assert_eq!(expected_capped[&chain_names[&top1[0].0]], 2);

    let (mut cap6_lo, mut cap6_hi) = (Vec::new(), Vec::new());
    chain_idx.deepest_into(&request, 4, &all_mask, 6, &mut |_| 0, &mut cap6_lo);
    chain_idx.deepest_into(&request, 4, &all_mask, 6, &mut |n| n - 1, &mut cap6_hi);
    for res in [&cap6_lo, &cap6_hi] {
        let uniq: BTreeSet<u32> = res.iter().map(|&(w, _)| w).collect();
        assert_eq!(res.len(), 6);
        assert_eq!(uniq.len(), 6);
        assert!(res
            .iter()
            .all(|&(w, d)| d == 2 && expected_capped[&chain_names[&w]] == 2));
    }
    assert_ne!(cap6_lo, cap6_hi);

    assert_zero_alloc(|| {
        chain_idx.deepest_into(&request, 4, &all_mask, 1, &mut |_| 0, &mut top1);
    });
    assert_zero_alloc(|| {
        chain_idx.deepest_into(&request, 4, &all_mask, 6, &mut |_| 0, &mut cap6_lo);
    });

    let mut draw_checked = false;
    let mut probe = Vec::with_capacity(6);
    chain_idx.deepest_into(
        &request,
        4,
        &all_mask,
        6,
        &mut |n| {
            if !draw_checked {
                draw_checked = true;
                let (tx, rx) = mpsc::channel();
                let bg = Arc::clone(&chain_idx);
                let handle = std::thread::spawn(move || {
                    bg.groups().remove(u32::MAX);
                    let _ = tx.send(());
                });
                rx.recv_timeout(Duration::from_secs(2))
                    .expect("group read lock still held during tie-breaking draw");
                handle.join().unwrap();
            }
            n - 1
        },
        &mut probe,
    );
    assert!(draw_checked);

    let mut raw_scores = Vec::new();
    chain_idx.score_into(&contents, false, |w, d| raw_scores.push((w, d)));
    let mut caps = Vec::new();
    chain_idx.cap_in(
        (&contents, 4, |c| c),
        (&mut Vec::new(), &mut raw_scores),
        |g| caps.push(g),
    );
    assert_eq!(caps.len(), 8);
    assert_eq!(raw_scores.len(), expected_capped.len());
}

#[test]
fn chain_backend_lazy_shards_and_active_mask_roll_back_failed_intern() {
    let blocks = chain(&[&[1, 2, 3, 4]]);
    let contents: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    let backend = ChainBackend::new();
    assert_eq!(backend.index.2.load(Ordering::Acquire), 0);
    assert!(backend.index.0[0].get().is_some());
    assert!(backend.index.0[1..].iter().all(|c| c.get().is_none()));
    let s0_slab = backend.stats().slab_bytes;
    assert!(s0_slab > 0);

    let mut shard0_ids = Vec::with_capacity(SHARD_BAND);
    for at in 0..SHARD_BAND {
        let id = backend.intern_worker(&format!("grpc://w{at}")).unwrap();
        assert_eq!(id, at as u32);
        assert_eq!(backend.index.2.load(Ordering::Acquire), 1u8 << 0);
        assert!(backend.index.0[0].get().is_some());
        assert!(backend.index.0[1..].iter().all(|c| c.get().is_none()));
        shard0_ids.push(id);
    }
    assert_eq!(backend.stats().slab_bytes, s0_slab);

    let w8 = backend.intern_worker("grpc://w8").unwrap();
    assert_eq!(w8, SHARD_WORKERS as u32);
    assert_eq!(
        backend.index.2.load(Ordering::Acquire),
        (1u8 << 0) | (1u8 << 1)
    );
    assert!(backend.index.0[1].get().is_some());
    assert!(backend.index.0[2..].iter().all(|c| c.get().is_none()));
    assert!(backend.stats().slab_bytes > s0_slab);
    let mut held8 = WorkerBlocks::default();
    backend.apply_stored(w8, &blocks, None, &mut held8).unwrap();
    let mut seen = Vec::new();
    backend
        .index
        .score_into(&contents, false, |w, d| seen.push((w, d)));
    assert_eq!(seen, vec![(w8, 1)]);

    backend.remove_worker(w8, held8);
    assert_eq!(backend.index.2.load(Ordering::Acquire), 1u8 << 0);

    let s1 = backend.index.0[1].get().expect("shard 1 built");
    for i in 0..SHARD_WORKERS {
        s1.intern_worker(&format!("grpc://raw-empty-s1-{i}"))
            .unwrap();
    }
    assert!(backend.intern_worker("grpc://overflow-empty-s1").is_err());
    assert_eq!(backend.index.2.load(Ordering::Acquire), 1u8 << 0);

    for id in shard0_ids.iter().copied().take(SHARD_BAND - 1) {
        backend.remove_worker(id, WorkerBlocks::default());
        assert_eq!(backend.index.2.load(Ordering::Acquire), 1u8 << 0);
    }
    backend.remove_worker(shard0_ids[SHARD_BAND - 1], WorkerBlocks::default());
    assert_eq!(backend.index.2.load(Ordering::Acquire), 0);

    let partial = ChainBackend::new();
    for at in 0..SHARD_BAND {
        partial.intern_worker(&format!("grpc://p{at}")).unwrap();
    }
    let live_s1 = partial.intern_worker("grpc://p8").unwrap();
    assert_eq!(live_s1, SHARD_WORKERS as u32);
    assert_eq!(
        partial.index.2.load(Ordering::Acquire),
        (1u8 << 0) | (1u8 << 1)
    );
    let ps1 = partial.index.0[1].get().expect("partial shard 1 built");
    for i in 0..(SHARD_WORKERS - 1) {
        ps1.intern_worker(&format!("grpc://raw-live-s1-{i}"))
            .unwrap();
    }
    assert!(partial.intern_worker("grpc://overflow-live-s1").is_err());
    assert_eq!(
        partial.index.2.load(Ordering::Acquire),
        (1u8 << 0) | (1u8 << 1)
    );
}

#[test]
fn multi_shard_deepest_into_respects_second_mask_word() {
    use kv_index::GroupKind;

    let blocks = chain(&[
        &[1, 2, 3, 4],
        &[5, 6, 7, 8],
        &[9, 10, 11, 12],
        &[13, 14, 15, 16],
    ]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    let index = KvIndex::chain();
    let mut ids = Vec::with_capacity(513);
    for at in 0..513usize {
        ids.push(index.intern_worker(&format!("grpc://w2-{at}")).unwrap());
    }
    assert!(ids.contains(&0));
    assert!(ids.contains(&1));
    assert!(ids.contains(&2));
    assert!(ids.contains(&64));
    assert!(ids.contains(&128));

    for (worker, depth) in [(0u32, 1usize), (64, 3), (128, 2)] {
        let mut held = WorkerBlocks::default();
        index
            .apply_stored(worker, &blocks[..depth], None, &mut held)
            .unwrap();
    }

    let mut kept = Vec::new();
    for grouped in [false, true] {
        let extra: &[u32] = if grouped {
            index.groups().get_or_create(0);
            for w in [1u32, 2] {
                let mut held = WorkerBlocks::default();
                index.apply_stored(w, &blocks, None, &mut held).unwrap();
                let view = index.groups().get_or_create(w);
                view.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
                view.main_stored(None, &pairs);
                view.group_stored(1, &[blocks[0].seq_hash]);
                view.group_removed(1, &[blocks[0].seq_hash]);
            }
            &[1, 2]
        } else {
            &[]
        };

        let mask_with = |base: &[u32]| {
            let mut list = base.to_vec();
            list.extend_from_slice(extra);
            naming(&list)
        };

        index.deepest_into(
            &request,
            4,
            &mask_with(&[64, 128]),
            1,
            &mut |_| 0,
            &mut kept,
        );
        assert_eq!(kept, vec![(64, 3)], "grouped {grouped}");
        if grouped {
            assert_eq!(DEEPEST_STATS.get().rounds, 3);
        }

        index.deepest_into(&request, 4, &mask_with(&[0, 128]), 1, &mut |_| 0, &mut kept);
        assert_eq!(kept, vec![(128, 2)], "grouped {grouped}");
        if grouped {
            assert_eq!(DEEPEST_STATS.get().rounds, 3);
        }

        index.deepest_into(&request, 4, &mask_with(&[64]), 1, &mut |_| 0, &mut kept);
        assert_eq!(kept, vec![(64, 3)], "grouped {grouped}");
        if grouped {
            assert_eq!(DEEPEST_STATS.get().rounds, 3);
        }
    }
}

#[test]
fn engine_conflicts_counts_within_shard_only() {
    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
    let contents: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    let index = KvIndex::chain();
    let mut ids = Vec::new();
    for at in 0..9usize {
        ids.push(index.intern_worker(&format!("grpc://ec-{at}")).unwrap());
    }
    let (w0, w1, w8) = (ids[0], ids[1], ids[8]);
    assert_eq!((w0, w1, w8), (0, 1, SHARD_WORKERS as u32));

    let with_seq = |base: u64| -> Vec<StoredBlock> {
        contents
            .iter()
            .enumerate()
            .map(|(i, &content_hash)| StoredBlock {
                seq_hash: SequenceHash(base + i as u64),
                content_hash,
            })
            .collect()
    };

    let (mut h0, mut h1, mut h8) = (
        WorkerBlocks::default(),
        WorkerBlocks::default(),
        WorkerBlocks::default(),
    );
    index
        .apply_stored(w0, &with_seq(1000), None, &mut h0)
        .unwrap();
    index
        .apply_stored(w8, &with_seq(2000), None, &mut h8)
        .unwrap();
    assert_eq!(index.chain_stats().unwrap().engine_conflicts, 0);

    index
        .apply_stored(w1, &with_seq(3000), None, &mut h1)
        .unwrap();
    assert_eq!(index.chain_stats().unwrap().engine_conflicts, 2);

    let mut matched: Vec<_> = index
        .find_matches(&contents, false)
        .scores
        .into_iter()
        .collect();
    matched.sort_unstable();
    assert_eq!(matched, vec![(w0, 2), (w1, 2), (w8, 2)]);
}

#[test]
fn score_into_never_duplicates_worker_during_partial_clear_and_restore() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize},
        Barrier,
    };

    let blocks = chain(&[
        &[1, 2, 3, 4],
        &[5, 6, 7, 8],
        &[9, 10, 11, 12],
        &[13, 14, 15, 16],
    ]);
    let contents: Vec<ContentHash> = blocks.iter().map(|b| b.content_hash).collect();
    let index = Arc::new(KvIndex::chain());
    let w0 = index.intern_worker("grpc://full").unwrap();
    let w1 = index.intern_worker("grpc://pin-partial").unwrap();
    let w2 = index.intern_worker("grpc://churn-partial").unwrap();

    let mut h0 = WorkerBlocks::default();
    let mut h1 = WorkerBlocks::default();
    let mut h2 = WorkerBlocks::default();
    index.apply_stored(w0, &blocks, None, &mut h0).unwrap();
    index.apply_stored(w1, &blocks[..2], None, &mut h1).unwrap();
    index.apply_stored(w2, &blocks[..1], None, &mut h2).unwrap();

    let ready = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let saw_restored = Arc::new(AtomicBool::new(false));
    let reader_idx = Arc::clone(&index);
    let reader_ready = Arc::clone(&ready);
    let reader_done = Arc::clone(&done);
    let reader_reads = Arc::clone(&reads);
    let reader_saw_restored = Arc::clone(&saw_restored);
    let reader_contents = contents.clone();
    let reader = std::thread::spawn(move || {
        reader_ready.wait();
        let mut total_reads = 0usize;
        let mut saw_w2_d3 = false;
        while !reader_done.load(Ordering::Acquire) {
            let mut seen = 0u64;
            reader_idx.score_into(&reader_contents, false, |w, d| {
                let bit = 1u64 << w;
                assert_eq!(seen & bit, 0, "duplicate worker {w} at depth {d}");
                seen |= bit;
                assert!(d > 0);
                if w == w2 && d == 3 {
                    saw_w2_d3 = true;
                    reader_saw_restored.store(true, Ordering::Release);
                }
            });
            total_reads += 1;
            reader_reads.fetch_add(1, Ordering::Release);
        }
        (total_reads, saw_w2_d3)
    });

    ready.wait();
    const MIN_ROUNDS: usize = 4_000;
    const MAX_ROUNDS: usize = 64_000;
    const MAX_WAIT_YIELDS: usize = 10_000;
    let mut round = 0usize;
    while !reader.is_finished()
        && round < MAX_ROUNDS
        && (round < MIN_ROUNDS
            || reads.load(Ordering::Acquire) < 64
            || !saw_restored.load(Ordering::Acquire))
    {
        index.apply_cleared(w2, &mut h2);
        let depth = if round.is_multiple_of(2) { 1 } else { 3 };
        index
            .apply_stored(w2, &blocks[..depth], None, &mut h2)
            .unwrap();
        round += 1;
        if round.is_multiple_of(64) {
            let target = reads.load(Ordering::Acquire) + 2;
            let mut yields = 0usize;
            while !reader.is_finished()
                && reads.load(Ordering::Acquire) < target
                && yields < MAX_WAIT_YIELDS
            {
                std::thread::yield_now();
                yields += 1;
            }
        }
    }
    done.store(true, Ordering::Release);
    let (total_reads, saw_w2_d3) = reader.join().unwrap();
    assert!(
        total_reads >= 64,
        "reader only completed {total_reads} lookups"
    );
    assert!(
        saw_w2_d3,
        "reader never observed restored worker w2 during churn"
    );
}

#[test]
fn multi_shard_deepest_into_1024_uses_per_shard_deepest_and_exact_tie_weights() {
    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let index = KvIndex::chain();
    let mut ids = Vec::with_capacity(CHAIN_INDEX_MAX_WORKERS);
    for at in 0..CHAIN_INDEX_MAX_WORKERS {
        let id = index.intern_worker(&format!("grpc://fleet-{at}")).unwrap();
        let mut wb = WorkerBlocks::default();
        index.apply_stored(id, &blocks, None, &mut wb).unwrap();
        ids.push(id);
    }
    let all_mask = naming(&ids);
    let mut kept = Vec::with_capacity(1);
    let mut args = Vec::new();
    index.deepest_into(
        &request,
        4,
        &all_mask,
        1,
        &mut |n| {
            args.push(n);
            0
        },
        &mut kept,
    );
    assert_eq!(args, vec![128, 128, 128, 128, 128, 128, 128, 128, 1024]);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept.capacity(), 1);
    assert_eq!(kept[0].1, 3);

    assert_zero_alloc(|| {
        index.deepest_into(&request, 4, &all_mask, 1, &mut |_| 0, &mut kept);
    });

    let mut weighted: Vec<u32> = (0..10u32).collect();
    weighted.extend(128..228u32);
    let weighted_mask = naming(&weighted);
    let mut w_args = Vec::new();
    index.deepest_into(
        &request,
        4,
        &weighted_mask,
        1,
        &mut |n| {
            w_args.push(n);
            0
        },
        &mut kept,
    );
    assert_eq!(w_args, vec![10, 100, 110]);

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_below = |n: u32| next_draw(&mut state, n);
    let mut shard0_wins = 0usize;
    for _ in 0..11_000 {
        index.deepest_into(&request, 4, &weighted_mask, 1, &mut next_below, &mut kept);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, 3);
        if kept[0].0 < 128 {
            assert!(kept[0].0 < 10);
            shard0_wins += 1;
        } else {
            assert!((128..228).contains(&kept[0].0));
        }
    }
    assert!(
        (850..=1150).contains(&shard0_wins),
        "shard 0 won {shard0_wins}/11000 (expected ~1000)"
    );

    weighted.extend(256..258u32);
    let tri_mask = naming(&weighted);
    let mut cap3 = Vec::with_capacity(3);
    let mut global_first = 0u32;
    index.deepest_into(
        &request,
        4,
        &tri_mask,
        3,
        &mut |n| {
            if n > 100 && global_first == 0 {
                global_first = n;
            }
            0
        },
        &mut cap3,
    );
    assert_eq!(global_first, 112);
    assert_eq!(cap3.len(), 3);
    assert_eq!(cap3.capacity(), 3);

    let mut cap64 = Vec::with_capacity(64);
    index.deepest_into(&request, 4, &all_mask, 64, &mut next_below, &mut cap64);
    let uniq64: BTreeSet<u32> = cap64.iter().map(|x| x.0).collect();
    assert_eq!(cap64.len(), 64);
    assert_eq!(cap64.capacity(), 64);
    assert_eq!(uniq64.len(), 64);
    assert!(cap64.iter().all(|&(w, d)| w < 1024 && d == 3));
    assert_zero_alloc(|| {
        index.deepest_into(&request, 4, &all_mask, 64, &mut next_below, &mut cap64);
    });
}

#[test]
fn multi_shard_deepest_into_exact_weights_with_partials_and_mixed_depths() {
    use std::collections::BTreeMap;

    let blocks = chain(&[
        &[1, 2, 3, 4],
        &[5, 6, 7, 8],
        &[9, 10, 11, 12],
        &[13, 14, 15, 16],
        &[17, 18, 19, 20],
        &[21, 22, 23, 24],
    ]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();

    let idx = KvIndex::chain();
    for at in 0..16usize {
        idx.intern_worker(&format!("grpc://wa-{at}")).unwrap();
    }
    for (w, d) in [(0u32, 6usize), (1, 3), (2, 3), (3, 5), (128, 5)] {
        let mut wb = WorkerBlocks::default();
        idx.apply_stored(w, &blocks[..d], None, &mut wb).unwrap();
    }
    let world_a = naming(&[1, 2, 3, 128]);
    let mut kept = Vec::with_capacity(1);
    let mut args_a = Vec::new();
    idx.deepest_into(
        &request,
        4,
        &world_a,
        1,
        &mut |n| {
            args_a.push(n);
            0
        },
        &mut kept,
    );
    assert_eq!(args_a, vec![2]);
    let (mut state, mut s0_wins) = (1u64, 0usize);
    for _ in 0..2_000 {
        idx.deepest_into(
            &request,
            4,
            &world_a,
            1,
            &mut |n| next_draw(&mut state, n),
            &mut kept,
        );
        assert!(kept == [(3, 5)] || kept == [(128, 5)]);
        s0_wins += usize::from(kept[0].0 == 3);
    }
    assert!(
        (850..=1150).contains(&s0_wins),
        "world A shard 0 won {s0_wins}/2000"
    );

    let mut wb4 = WorkerBlocks::default();
    idx.apply_stored(4, &blocks[..5], None, &mut wb4).unwrap();
    let mut wb129 = WorkerBlocks::default();
    idx.apply_stored(129, &blocks[..5], None, &mut wb129)
        .unwrap();
    let world_b = naming(&[3, 4, 128, 129]);
    let mut args_b = Vec::new();
    idx.deepest_into(
        &request,
        4,
        &world_b,
        1,
        &mut |n| {
            args_b.push(n);
            0
        },
        &mut kept,
    );
    assert_eq!(args_b, vec![2, 2, 4]);

    let mixed = KvIndex::chain();
    for at in 0..16usize {
        mixed.intern_worker(&format!("grpc://mx-{at}")).unwrap();
    }
    for (w, d) in [
        (0u32, 1usize),
        (1, 1),
        (2, 1),
        (3, 2),
        (4, 2),
        (5, 3),
        (6, 4),
        (128, 2),
        (129, 2),
        (130, 3),
    ] {
        let mut wb = WorkerBlocks::default();
        mixed.apply_stored(w, &blocks[..d], None, &mut wb).unwrap();
    }
    let mix_mask = naming(&[0, 1, 2, 3, 4, 5, 6, 128, 129, 130]);
    let mut cap4 = Vec::with_capacity(4);
    let mut args_mix = Vec::new();
    mixed.deepest_into(
        &request,
        4,
        &mix_mask,
        4,
        &mut |n| {
            args_mix.push(n);
            0
        },
        &mut cap4,
    );
    assert_eq!(args_mix, vec![4]);
    let mut mix_s0 = 0usize;
    for _ in 0..2_000 {
        mixed.deepest_into(
            &request,
            4,
            &mix_mask,
            4,
            &mut |n| next_draw(&mut state, n),
            &mut cap4,
        );
        assert_eq!(cap4.len(), 4);
        let d2: Vec<u32> = cap4.iter().filter(|x| x.1 == 2).map(|x| x.0).collect();
        assert_eq!(d2.len(), 1);
        mix_s0 += usize::from(d2[0] < 128);
    }
    assert!(
        (850..=1150).contains(&mix_s0),
        "mixed cap=4 shard 0 won {mix_s0}/2000"
    );

    let chain_idx = KvIndex::chain();
    let ref_idx = KvIndex::reference();
    let (mut c_ids, mut r_ids) = (Vec::new(), Vec::new());
    let (mut c_names, mut r_names) = (BTreeMap::new(), BTreeMap::new());
    for at in 0..72usize {
        let name = format!("grpc://cmp-{at}");
        let cid = chain_idx.intern_worker(&name).unwrap();
        let rid = ref_idx.intern_worker(&name).unwrap();
        let d = match at {
            0 | 9 => 5,
            1..=3 | 10 => 4,
            _ if at % 7 == 0 => 3,
            _ => 2,
        };
        let (mut cwb, mut rwb) = (WorkerBlocks::default(), WorkerBlocks::default());
        chain_idx
            .apply_stored(cid, &blocks[..d], None, &mut cwb)
            .unwrap();
        ref_idx
            .apply_stored(rid, &blocks[..d], None, &mut rwb)
            .unwrap();
        c_ids.push(cid);
        r_ids.push(rid);
        c_names.insert(cid, (name.clone(), d as u32));
        r_names.insert(rid, (name, d as u32));
    }
    let (c_mask, r_mask) = (naming(&c_ids), naming(&r_ids));
    for cap in [1usize, 3, 6, 72] {
        let (mut got, mut want) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
        chain_idx.deepest_into(&request, 4, &c_mask, cap, &mut |_| 0, &mut got);
        ref_idx.deepest_into(&request, 4, &r_mask, cap, &mut |_| 0, &mut want);
        assert_eq!(got.len(), want.len());
        assert_eq!(got.capacity(), cap);
        let uniq: BTreeSet<u32> = got.iter().map(|x| x.0).collect();
        assert_eq!(uniq.len(), got.len());
        for &(w, d) in &got {
            assert_eq!(c_names[&w].1, d);
        }
        let mut gd: Vec<u32> = got.iter().map(|x| x.1).collect();
        let mut wd: Vec<u32> = want.iter().map(|x| x.1).collect();
        gd.sort_unstable();
        wd.sort_unstable();
        assert_eq!(gd, wd, "cap {cap}");
    }

    let alt = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[99, 98, 97, 96]]);
    let split_idx = KvIndex::chain();
    for at in 0..5usize {
        split_idx.intern_worker(&format!("grpc://sp-{at}")).unwrap();
    }
    split_idx
        .apply_stored(0, &blocks[..6], None, &mut WorkerBlocks::default())
        .unwrap();
    split_idx
        .apply_stored(1, &alt, None, &mut WorkerBlocks::default())
        .unwrap();
    for (w, d) in [(2u32, 2usize), (3, 3), (4, 4)] {
        split_idx
            .apply_stored(w, &blocks[..d], None, &mut WorkerBlocks::default())
            .unwrap();
    }
    let (mut sp_got, mut sp_args) = (Vec::with_capacity(2), Vec::new());
    split_idx.deepest_into(
        &request,
        4,
        &naming(&[2, 3, 4]),
        2,
        &mut |n| {
            sp_args.push(n);
            0
        },
        &mut sp_got,
    );
    sp_got.sort_unstable();
    assert_eq!(sp_got, vec![(3, 3), (4, 4)]);
    assert!(sp_args.is_empty());
}

#[test]
fn multi_shard_deepest_into_retries_when_group_view_appears_mid_walk() {
    use kv_index::GroupKind;

    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();

    let index = KvIndex::chain();
    for at in 0..9usize {
        index.intern_worker(&format!("grpc://mw-{at}")).unwrap();
    }
    let w8 = SHARD_WORKERS as u32;
    let mut h8 = WorkerBlocks::default();
    for w in [0u32, 1] {
        index
            .apply_stored(w, &blocks[..2], None, &mut WorkerBlocks::default())
            .unwrap();
    }
    index.apply_stored(w8, &blocks[..1], None, &mut h8).unwrap();

    let mut triggered = false;
    let mut kept = Vec::with_capacity(1);
    index.deepest_into(
        &request,
        4,
        &naming(&[0, 1, w8]),
        1,
        &mut |n| {
            if !triggered {
                triggered = true;
                assert_eq!(n, 2);
                index.apply_cleared(w8, &mut h8);
                let view = index.groups().get_or_create(w8);
                view.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
                view.main_stored(None, &pairs);
                view.group_stored(1, &[blocks[0].seq_hash]);
                index.apply_stored(w8, &blocks, None, &mut h8).unwrap();
            }
            0
        },
        &mut kept,
    );
    assert!(triggered);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].1, 2);
    assert!(kept[0].0 == 0 || kept[0].0 == 1);

    let reset_idx = KvIndex::chain();
    for at in 0..10usize {
        reset_idx.intern_worker(&format!("grpc://mr-{at}")).unwrap();
    }
    let (w8, w9) = (SHARD_WORKERS as u32, SHARD_WORKERS as u32 + 1);
    let mut h8 = WorkerBlocks::default();
    for w in [0u32, 1, 2, w9] {
        reset_idx
            .apply_stored(w, &blocks[..2], None, &mut WorkerBlocks::default())
            .unwrap();
    }
    reset_idx
        .apply_stored(w8, &blocks[..1], None, &mut h8)
        .unwrap();

    let (mut injected, mut retry_args) = (false, Vec::new());
    let mut kept2 = Vec::with_capacity(1);
    reset_idx.deepest_into(
        &request,
        4,
        &naming(&[0, 1, 2, w8, w9]),
        1,
        &mut |n| {
            if injected {
                retry_args.push(n);
            } else {
                injected = true;
                assert_eq!(n, 3);
                reset_idx.apply_cleared(w8, &mut h8);
                let v8 = reset_idx.groups().get_or_create(w8);
                v8.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
                v8.main_stored(None, &pairs);
                v8.group_stored(1, &[blocks[0].seq_hash]);
                reset_idx.apply_stored(w8, &blocks, None, &mut h8).unwrap();
                let v0 = reset_idx.groups().get_or_create(0);
                v0.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
                v0.main_stored(None, &pairs[..2]);
                v0.group_stored(1, &[blocks[0].seq_hash]);
                v0.group_removed(1, &[blocks[0].seq_hash]);
            }
            0
        },
        &mut kept2,
    );
    assert!(injected);
    assert_eq!(retry_args, vec![3, 4, 3]);
    assert_eq!(kept2.len(), 1);
    assert_eq!(kept2[0].1, 2);
    assert!(matches!(kept2[0].0, 1 | 2) || kept2[0].0 == w9);
}

#[test]
fn multi_shard_grouped_deepest_into_bounds_enumeration_and_preserves_weights() {
    use kv_index::GroupKind;

    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    let seqs: Vec<_> = blocks.iter().map(|b| b.seq_hash).collect();

    let mixed = KvIndex::chain();
    let mut all_ids = Vec::with_capacity(CHAIN_INDEX_MAX_WORKERS);
    for at in 0..CHAIN_INDEX_MAX_WORKERS {
        let id = mixed.intern_worker(&format!("grpc://gm-{at}")).unwrap();
        let depth = if id == 0 { 3 } else { 2 };
        mixed
            .apply_stored(id, &blocks[..depth], None, &mut WorkerBlocks::default())
            .unwrap();
        all_ids.push(id);
    }
    let v0 = mixed.groups().get_or_create(0);
    v0.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
    v0.main_stored(None, &pairs);
    v0.group_stored(1, &seqs[..1]);

    let all_mask = naming(&all_ids);
    let mut kept = Vec::with_capacity(1);
    let mut args = Vec::new();
    mixed.deepest_into(
        &request,
        4,
        &all_mask,
        1,
        &mut |n| {
            args.push(n);
            0
        },
        &mut kept,
    );
    assert_eq!(
        args,
        vec![128, 128, 128, 128, 128, 128, 128, 127, 128, 128, 128, 128, 128, 128, 128, 1023]
    );
    let mixed_stats = DEEPEST_STATS.get();
    assert_eq!(mixed_stats.shard_candidates, 2 * SHARDS);
    assert_eq!(mixed_stats.cap_visits, 1);
    assert_eq!(mixed_stats.prefix_hashes, 3);
    assert!(
        mixed_stats.peak_done <= 1,
        "peak_done={}",
        mixed_stats.peak_done
    );
    assert!(
        mixed_stats.peak_pool <= SHARDS + 1,
        "peak_pool={}",
        mixed_stats.peak_pool
    );
    assert!(mixed_stats.peak_p <= 1, "peak_p={}", mixed_stats.peak_p);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept.capacity(), 1);
    assert_ne!(kept[0].0, 0);
    assert_eq!(kept[0].1, 2);

    assert_zero_alloc(|| {
        mixed.deepest_into(&request, 4, &all_mask, 1, &mut |_| 0, &mut kept);
    });

    v0.group_stored(1, &seqs[1..2]);
    let mut tie_args = Vec::new();
    mixed.deepest_into(
        &request,
        4,
        &all_mask,
        1,
        &mut |n| {
            tie_args.push(n);
            n - 1
        },
        &mut kept,
    );
    assert_eq!(
        tie_args,
        vec![128, 128, 128, 128, 128, 128, 128, 127, 128, 128, 128, 128, 128, 128, 128, 1024]
    );
    assert_eq!(kept, vec![(0, 2)]);

    let mut sub_ids: Vec<u32> = (0..11u32).collect();
    sub_ids.extend(128..227u32);
    let sub_mask = naming(&sub_ids);
    let (mut state, mut w0_wins, mut s0_ungrouped_wins) =
        (0x1234_5678_9abc_def0u64, 0usize, 0usize);
    for _ in 0..11_000 {
        mixed.deepest_into(
            &request,
            4,
            &sub_mask,
            1,
            &mut |n| next_draw(&mut state, n),
            &mut kept,
        );
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, 2);
        if kept[0].0 == 0 {
            w0_wins += 1;
        } else if kept[0].0 < 128 {
            s0_ungrouped_wins += 1;
        }
    }
    assert!(
        (60..=150).contains(&w0_wins),
        "shrunk w0 won {w0_wins}/11000 (expected ~100)"
    );
    assert!(
        (850..=1150).contains(&s0_ungrouped_wins),
        "shard-0 ungrouped won {s0_ungrouped_wins}/11000 (expected ~1000)"
    );

    let all_grouped = KvIndex::chain();
    let mut g_ids = Vec::with_capacity(CHAIN_INDEX_MAX_WORKERS);
    for at in 0..CHAIN_INDEX_MAX_WORKERS {
        let id = all_grouped
            .intern_worker(&format!("grpc://ag-{at}"))
            .unwrap();
        all_grouped
            .apply_stored(id, &blocks, None, &mut WorkerBlocks::default())
            .unwrap();
        let v = all_grouped.groups().get_or_create(id);
        v.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
        v.main_stored(None, &pairs);
        v.group_stored(1, &seqs);
        g_ids.push(id);
    }
    let g_mask = naming(&g_ids);
    let mut fast_args = Vec::new();
    all_grouped.deepest_into(
        &request,
        4,
        &g_mask,
        1,
        &mut |n| {
            fast_args.push(n);
            0
        },
        &mut kept,
    );
    assert_eq!(
        fast_args,
        vec![128, 128, 128, 128, 128, 128, 128, 128, 1024]
    );
    let unshrunk_stats = DEEPEST_STATS.get();
    assert_eq!(unshrunk_stats.shard_candidates, SHARDS);
    assert_eq!(unshrunk_stats.cap_visits, 1);
    assert_eq!(unshrunk_stats.prefix_hashes, 3);
    assert_eq!(unshrunk_stats.peak_done, 0);
    assert!(
        unshrunk_stats.peak_pool <= SHARDS,
        "peak_pool={}",
        unshrunk_stats.peak_pool
    );
    assert_eq!(unshrunk_stats.peak_p, 1);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept.capacity(), 1);
    assert_eq!(kept[0].1, 3);

    assert_zero_alloc(|| {
        all_grouped.deepest_into(&request, 4, &g_mask, 1, &mut |_| 0, &mut kept);
    });

    for id in 10..128u32 {
        all_grouped
            .groups()
            .get(id)
            .unwrap()
            .group_removed(1, &seqs);
    }
    for id in 218..256u32 {
        all_grouped
            .groups()
            .get(id)
            .unwrap()
            .group_removed(1, &seqs);
    }
    let two_shard_ids: Vec<u32> = (0..256u32).collect();
    let two_shard_mask = naming(&two_shard_ids);
    let mut s0_valid_wins = 0usize;
    for _ in 0..5_000 {
        all_grouped.deepest_into(
            &request,
            4,
            &two_shard_mask,
            1,
            &mut |n| next_draw(&mut state, n),
            &mut kept,
        );
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, 3);
        let w = kept[0].0;
        assert!(w < 10 || (128..218).contains(&w), "evicted worker {w} won");
        s0_valid_wins += usize::from(w < 10);
    }
    assert!(
        (380..=620).contains(&s0_valid_wins),
        "shard 0 valid won {s0_valid_wins}/5000 (expected ~500)"
    );

    for &id in &g_ids {
        let v = all_grouped.groups().get(id).unwrap();
        v.group_removed(1, &seqs[1..]);
        v.group_stored(1, &seqs[..1]);
    }
    let (mut lo, mut hi, mut shrunk_args) =
        (Vec::with_capacity(1), Vec::with_capacity(1), Vec::new());
    all_grouped.deepest_into(
        &request,
        4,
        &g_mask,
        1,
        &mut |n| {
            shrunk_args.push(n);
            0
        },
        &mut lo,
    );
    let shrunk_stats = DEEPEST_STATS.get();
    assert!(shrunk_stats.rounds <= 3, "rounds={}", shrunk_stats.rounds);
    assert!(
        shrunk_stats.shard_candidates <= 2 * SHARDS,
        "shard_candidates={}",
        shrunk_stats.shard_candidates
    );
    assert_eq!(shrunk_stats.cap_visits, CHAIN_INDEX_MAX_WORKERS);
    assert_eq!(shrunk_stats.prefix_hashes, 3);
    assert!(
        shrunk_stats.peak_done <= 1,
        "peak_done={}",
        shrunk_stats.peak_done
    );
    assert!(
        shrunk_stats.peak_pool <= SHARDS + 1,
        "peak_pool={}",
        shrunk_stats.peak_pool
    );
    assert!(shrunk_stats.peak_p <= 1, "peak_p={}", shrunk_stats.peak_p);
    all_grouped.deepest_into(&request, 4, &g_mask, 1, &mut |n| n - 1, &mut hi);
    assert_eq!(
        shrunk_args.last().copied(),
        Some(CHAIN_INDEX_MAX_WORKERS as u32)
    );
    assert!(
        shrunk_args.len() <= 50,
        "1024-holder cap-1 drew {} times",
        shrunk_args.len()
    );
    assert_eq!(lo.len(), 1);
    assert_eq!(lo.capacity(), 1);
    assert_eq!(lo[0].1, 1);
    assert_eq!(hi.len(), 1);
    assert_eq!(hi.capacity(), 1);
    assert_eq!(hi[0].1, 1);
    assert_ne!(lo[0].0, hi[0].0);

    let survivor = g_ids[CHAIN_INDEX_MAX_WORKERS - 1];
    all_grouped
        .groups()
        .get(survivor)
        .unwrap()
        .group_stored(1, &seqs[1..]);
    let mut found = Vec::with_capacity(1);
    all_grouped.deepest_into(&request, 4, &g_mask, 1, &mut |_| 0, &mut found);
    let surv_stats = DEEPEST_STATS.get();
    assert_eq!(found, vec![(survivor, 3)]);
    assert_eq!(surv_stats.prefix_hashes, 3);
    assert!(
        surv_stats.peak_done <= 1,
        "peak_done={}",
        surv_stats.peak_done
    );
    assert!(
        surv_stats.peak_pool <= SHARDS + 1,
        "peak_pool={}",
        surv_stats.peak_pool
    );
    assert!(surv_stats.peak_p <= 1, "peak_p={}", surv_stats.peak_p);
    all_grouped
        .groups()
        .get(survivor)
        .unwrap()
        .group_removed(1, &seqs[1..]);

    let tiered = KvIndex::chain();
    let mut t_ids = Vec::with_capacity(CHAIN_INDEX_MAX_WORKERS);
    for at in 0..CHAIN_INDEX_MAX_WORKERS {
        let id = tiered.intern_worker(&format!("grpc://tg-{at}")).unwrap();
        let depth = if at < 10 { 3 } else { 1 };
        store(&tiered, id, &blocks[..depth]);
        let v = tiered.groups().get_or_create(id);
        v.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
        v.main_stored(None, &pairs[..depth]);
        v.group_stored(1, if at < 10 { &seqs[..2] } else { &seqs[..1] });
        t_ids.push(id);
    }
    let t_mask = naming(&t_ids);
    let mut t_out = Vec::with_capacity(1);
    tiered.deepest_into(&request, 4, &t_mask, 1, &mut |_| 0, &mut t_out);
    let tier_stats = DEEPEST_STATS.get();
    assert_eq!(t_out.len(), 1);
    assert_eq!(t_out[0].1, 2);
    assert_eq!(tier_stats.cap_visits, 10);
    assert_eq!(tier_stats.prefix_hashes, 3);
    assert!(tier_stats.peak_done <= 1 && tier_stats.peak_pool <= SHARDS + 1);
    assert!(tier_stats.peak_p <= 1, "peak_p={}", tier_stats.peak_p);

    let adv = KvIndex::chain();
    let mut adv_ids = Vec::with_capacity(CHAIN_INDEX_MAX_WORKERS);
    for at in 0..CHAIN_INDEX_MAX_WORKERS {
        let id = adv.intern_worker(&format!("grpc://adv-{at}")).unwrap();
        store(&adv, id, &blocks);
        let v = adv.groups().get_or_create(id);
        v.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
        v.main_stored(None, &pairs);
        if id == 0 {
            v.group_stored(1, &seqs);
        } else {
            v.group_stored(1, &seqs[..1]);
            v.group_removed(1, &seqs[..1]);
        }
        adv_ids.push(id);
    }
    let adv_mask = naming(&adv_ids);
    let (mut adv_out, mut adv_draws) = (Vec::with_capacity(1), 0usize);
    adv.deepest_into(
        &request,
        4,
        &adv_mask,
        1,
        &mut |n| {
            adv_draws += 1;
            n - 1
        },
        &mut adv_out,
    );
    let adv_stats = DEEPEST_STATS.get();
    assert_eq!(adv_out, vec![(0, 3)]);
    assert!(
        adv_draws <= 50,
        "adversarial index-0 valid drew {adv_draws} times"
    );
    assert_eq!(adv_stats.prefix_hashes, 3);
    assert_eq!(adv_stats.peak_done, 0);
    assert!(adv_stats.peak_pool <= SHARDS && adv_stats.peak_p == 1);

    let mut all_shrunk = Vec::with_capacity(CHAIN_INDEX_MAX_WORKERS);
    all_grouped.deepest_into(
        &request,
        4,
        &g_mask,
        CHAIN_INDEX_MAX_WORKERS,
        &mut |_| 0,
        &mut all_shrunk,
    );
    let uniq_shrunk: BTreeSet<u32> = all_shrunk.iter().map(|&(w, _)| w).collect();
    assert_eq!(all_shrunk.len(), CHAIN_INDEX_MAX_WORKERS);
    assert_eq!(uniq_shrunk.len(), CHAIN_INDEX_MAX_WORKERS);
    assert!(all_shrunk.iter().all(|&(_, d)| d == 1));

    assert_zero_alloc(|| {
        all_grouped.deepest_into(&request, 4, &g_mask, 1, &mut |_| 0, &mut lo);
    });

    let cap2_idx = KvIndex::chain();
    let mut cap2_ids = Vec::with_capacity(110);
    for at in 0..110usize {
        let id = cap2_idx.intern_worker(&format!("grpc://c2-{at}")).unwrap();
        let depth = if at < 10 { 3 } else { 2 };
        store(&cap2_idx, id, &blocks[..depth]);
        if at < 10 {
            let v = cap2_idx.groups().get_or_create(id);
            v.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
            v.main_stored(None, &pairs);
            v.group_stored(1, if at == 0 { &seqs } else { &seqs[..2] });
        }
        cap2_ids.push(id);
    }
    let cap2_mask = naming(&cap2_ids);
    let shrunk_set: BTreeSet<u32> = cap2_ids[1..10].iter().copied().collect();
    let mut cap2_out = Vec::with_capacity(2);
    let mut shrunk_d2_wins = 0usize;
    for _ in 0..5_450 {
        cap2_idx.deepest_into(
            &request,
            4,
            &cap2_mask,
            2,
            &mut |n| next_draw(&mut state, n),
            &mut cap2_out,
        );
        assert_eq!(cap2_out.len(), 2);
        assert_eq!(cap2_out.capacity(), 2);
        let d3: Vec<_> = cap2_out.iter().filter(|x| x.1 == 3).collect();
        let d2: Vec<_> = cap2_out.iter().filter(|x| x.1 == 2).collect();
        assert_eq!(d3, vec![&(cap2_ids[0], 3)]);
        assert_eq!(d2.len(), 1);
        shrunk_d2_wins += usize::from(shrunk_set.contains(&d2[0].0));
    }
    assert!(
        (340..=560).contains(&shrunk_d2_wins),
        "shrunk depth-2 group won {shrunk_d2_wins}/5450 (expected ~450)"
    );
}

#[test]
fn deepest_into_keeps_already_capped_holder_when_state_checkpoint_advances_mid_retry() {
    use kv_index::GroupKind;

    let blocks = chain(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();

    let index = KvIndex::chain();
    let w0 = index.intern_worker("grpc://state-0").unwrap();
    let w1 = index.intern_worker("grpc://state-1").unwrap();
    let w2 = index.intern_worker("grpc://state-2").unwrap();
    for w in [w1, w2] {
        index
            .apply_stored(w, &blocks[..1], None, &mut WorkerBlocks::default())
            .unwrap();
    }
    index
        .apply_stored(w0, &blocks, None, &mut WorkerBlocks::default())
        .unwrap();
    let v0 = index.groups().get_or_create(w0);
    v0.learn(1, Some(GroupKind::State), 0);
    v0.main_stored(None, &pairs);
    v0.group_stored(1, &[blocks[1].seq_hash]);

    let mask = naming(&[w0, w1, w2]);
    let mut upgraded = false;
    let mut kept = Vec::with_capacity(1);
    index.deepest_into(
        &request,
        4,
        &mask,
        1,
        &mut |n| {
            if !upgraded {
                upgraded = true;
                assert_eq!(n, 2);
                v0.group_stored(1, &[blocks[2].seq_hash]);
                v0.group_removed(1, &[blocks[1].seq_hash]);
            }
            0
        },
        &mut kept,
    );
    assert!(upgraded);
    assert_eq!(kept, vec![(w0, 2)]);

    let mut after = Vec::with_capacity(1);
    index.deepest_into(&request, 4, &mask, 1, &mut |_| 0, &mut after);
    assert_eq!(after, vec![(w0, 3)]);
}

#[test]
fn deepest_into_cap2_unshrunk_winner_with_1023_shrunk_bounds_walks_and_samples_uniformly() {
    use kv_index::GroupKind;

    let blocks = chain(&[
        &[1, 2, 3, 4],
        &[5, 6, 7, 8],
        &[9, 10, 11, 12],
        &[13, 14, 15, 16],
    ]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    let seqs: Vec<_> = blocks.iter().map(|b| b.seq_hash).collect();

    let index = KvIndex::chain();
    let mut ids = Vec::with_capacity(CHAIN_INDEX_MAX_WORKERS);
    for at in 0..CHAIN_INDEX_MAX_WORKERS {
        let id = index.intern_worker(&format!("grpc://c2t-{at}")).unwrap();
        let depth = if id == 0 { 4 } else { 3 };
        index
            .apply_stored(id, &blocks[..depth], None, &mut WorkerBlocks::default())
            .unwrap();
        let v = index.groups().get_or_create(id);
        v.learn(1, Some(GroupKind::SlidingWindow { window: 5 }), 0);
        v.main_stored(None, &pairs[..depth]);
        v.group_stored(1, if id == 0 { &seqs } else { &seqs[..1] });
        ids.push(id);
    }
    let all_mask = naming(&ids);

    let (mut lo, mut hi) = (Vec::with_capacity(2), Vec::with_capacity(2));
    index.deepest_into(&request, 4, &all_mask, 2, &mut |_| 0, &mut lo);
    let stats = DEEPEST_STATS.get();
    assert_eq!(lo, vec![(0, 4), (1, 1)]);
    assert_eq!(lo.capacity(), 2);
    assert!(stats.rounds <= 3, "rounds={}", stats.rounds);
    assert!(
        stats.shard_candidates <= 2 * SHARDS * 2,
        "shard_candidates={}",
        stats.shard_candidates
    );
    assert!(stats.peak_p <= 2, "peak_p={}", stats.peak_p);
    assert!(stats.peak_done <= 2, "peak_done={}", stats.peak_done);
    assert!(
        stats.peak_pool <= SHARDS * 2 + 2,
        "peak_pool={}",
        stats.peak_pool
    );
    assert_eq!(stats.prefix_hashes, 4);

    index.deepest_into(&request, 4, &all_mask, 2, &mut |n| n - 1, &mut hi);
    assert_eq!(hi, vec![(0, 4), (1023, 1)]);
    assert_eq!(hi.capacity(), 2);

    assert_zero_alloc(|| {
        index.deepest_into(&request, 4, &all_mask, 2, &mut |_| 0, &mut lo);
    });

    let mut state = 0x517c_c1b7_2722_0a95u64;
    let mut next_below = |n: u32| next_draw(&mut state, n);
    let (mut s0_wins, mut s7_wins) = (0usize, 0usize);
    for _ in 0..4_092 {
        index.deepest_into(&request, 4, &all_mask, 2, &mut next_below, &mut lo);
        assert_eq!(lo.len(), 2);
        assert_eq!(lo[0], (0, 4));
        let (w, d) = lo[1];
        assert!(w > 0 && w < 1024 && d == 1);
        s0_wins += usize::from(w < 128);
        s7_wins += usize::from(w >= 896);
    }
    assert!(
        (420..=596).contains(&s0_wins),
        "shard 0 shrunk won {s0_wins}/4092 (expected ~508)"
    );
    assert!(
        (424..=600).contains(&s7_wins),
        "shard 7 shrunk won {s7_wins}/4092 (expected ~512)"
    );
}

#[test]
fn multi_shard_deepest_into_mid_draw_store_keeps_sampled_shard_weight() {
    let blocks = chain(&[
        &[1, 2, 3, 4],
        &[5, 6, 7, 8],
        &[9, 10, 11, 12],
        &[13, 14, 15, 16],
    ]);
    let request: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let w8 = SHARD_WORKERS as u32;

    let whole = KvIndex::chain();
    for at in 0..10usize {
        whole.intern_worker(&format!("grpc://mdw-{at}")).unwrap();
    }
    for w in [0u32, 1, w8] {
        store(&whole, w, &blocks[..2]);
    }
    let (mut stored_newcomer, mut args, mut kept) = (false, Vec::new(), Vec::with_capacity(1));
    whole.deepest_into(
        &request,
        4,
        &naming(&[0, 1, 2, w8]),
        1,
        &mut |n| {
            args.push(n);
            if !stored_newcomer {
                stored_newcomer = true;
                store(&whole, 2, &blocks[..2]);
            }
            0
        },
        &mut kept,
    );
    assert!(stored_newcomer);
    assert_eq!(args, vec![2, 3]);
    assert_eq!(kept, vec![(0, 2)]);

    let partial = KvIndex::chain();
    for at in 0..10usize {
        partial.intern_worker(&format!("grpc://mdp-{at}")).unwrap();
    }
    store(&partial, 0, &blocks);
    for w in [1u32, 2, w8] {
        store(&partial, w, &blocks[..2]);
    }
    let (mut stored_partial, mut partial_args) = (false, Vec::new());
    partial.deepest_into(
        &request,
        4,
        &naming(&[1, 2, 3, w8]),
        1,
        &mut |n| {
            partial_args.push(n);
            if !stored_partial {
                stored_partial = true;
                store(&partial, 3, &blocks[..2]);
            }
            0
        },
        &mut kept,
    );
    assert!(stored_partial);
    assert_eq!(partial_args, vec![2, 3]);
    assert_eq!(kept.len(), 1);
    assert!(matches!(kept[0], (1 | 2, 2)));
}

#[test]
fn multi_shard_grouped_round2_increasing_depths_uses_min_heap_without_rescan() {
    use kv_index::GroupKind;

    let (blocks, request) = synth_chain(1025, 0);
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    let index = KvIndex::chain();
    let ids: Vec<u32> = (0..CHAIN_INDEX_MAX_WORKERS)
        .map(|at| {
            let id = index.intern_worker(&format!("grpc://mh-{at}")).unwrap();
            let depth = if id < SHARD_WORKERS as u32 {
                1025
            } else {
                1024
            };
            store(&index, id, &blocks[..depth]);
            let view = index.groups().get_or_create(id);
            view.learn(1, Some(GroupKind::State), 0);
            view.main_stored(None, &pairs[..depth]);
            view.group_stored(1, &[blocks[id as usize].seq_hash]);
            id
        })
        .collect();

    let mask = naming(&ids);
    let mut kept = Vec::with_capacity(64);
    index.deepest_into(&request, 4, &mask, 64, &mut |_| 0, &mut kept);
    let stats = DEEPEST_STATS.get();
    assert_eq!(stats.rounds, 3);
    assert!(stats.peak_done <= 64, "peak_done={}", stats.peak_done);
    assert!(
        stats.done_pops <= CHAIN_INDEX_MAX_WORKERS,
        "done_pops={}",
        stats.done_pops
    );
    kept.sort_unstable();
    assert_eq!(
        kept,
        (960..1024u32).map(|id| (id, id + 1)).collect::<Vec<_>>()
    );
    assert_zero_alloc(|| {
        index.deepest_into(&request, 4, &mask, 64, &mut |_| 0, &mut kept);
    });
}

#[test]
fn probe_mode_deepest_into_handles_ascending_depths_and_mixed_ties() {
    let (blocks, request) = synth_chain(140, 7000);
    let index = KvIndex::chain();
    let ids: Vec<u32> = (0..CHAIN_INDEX_MAX_WORKERS)
        .map(|at| index.intern_worker(&format!("grpc://pm-{at}")).unwrap())
        .collect();
    let s0: Vec<u32> = ids.iter().copied().filter(|&id| id < 128).collect();
    assert_eq!(s0.len(), 128);
    for &id in &s0 {
        store(&index, id, &blocks[..(id as usize + 1)]);
    }
    let s0_mask = naming(&s0);
    let (mut kept, mut args) = (Vec::with_capacity(64), Vec::new());
    index.deepest_into(
        &request,
        4,
        &s0_mask,
        64,
        &mut |n| {
            args.push(n);
            0
        },
        &mut kept,
    );
    assert!(args.is_empty(), "distinct depths need no draw: {args:?}");
    kept.sort_unstable();
    assert_eq!(
        kept,
        (64..128u32).map(|id| (id, id + 1)).collect::<Vec<_>>()
    );

    let tied = KvIndex::chain();
    for at in 0..20usize {
        tied.intern_worker(&format!("grpc://pt-{at}")).unwrap();
    }
    for (w, d) in [(0u32, 20usize), (7, 15), (128, 10)]
        .into_iter()
        .chain((1..=6u32).map(|w| (w, 10)))
    {
        store(&tied, w, &blocks[..d]);
    }
    let (mut tie_args, mut tie_out) = (Vec::new(), Vec::with_capacity(4));
    tied.deepest_into(
        &request,
        4,
        &naming(&[1, 2, 3, 4, 5, 6, 7, 128]),
        4,
        &mut |n| {
            tie_args.push(n);
            0
        },
        &mut tie_out,
    );
    assert_eq!(tie_args[0], 6);
    assert_eq!(tie_out.len(), 4);
    assert!(tie_out.contains(&(7, 15)));
    assert_eq!(tie_out.iter().filter(|x| x.1 == 10).count(), 3);
}
