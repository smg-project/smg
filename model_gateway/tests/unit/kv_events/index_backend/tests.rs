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

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
fn assert_zero_alloc(f: impl FnOnce()) {
    use crate::routers::grpc::testing::bytes_allocated_during;
    assert_eq!(bytes_allocated_during(f), 0);
}

#[cfg(not(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
)))]
fn assert_zero_alloc(f: impl FnOnce()) {
    f();
}

#[test]
fn score_into_and_cap_scores_by_groups_match_allocating_paths_and_zero_alloc() {
    use std::collections::{BTreeMap, HashSet};

    use kv_index::GroupKind;

    let blocks_a = chain(&[
        &[1, 2, 3, 4],
        &[5, 6, 7, 8],
        &[9, 10, 11, 12],
        &[13, 14, 15, 16],
        &[17, 18, 19, 20],
        &[21, 22, 23, 24],
    ]);
    let req_a: Vec<ContentHash> = blocks_a.iter().map(|b| b.content_hash).collect();
    let pairs_a: Vec<_> = blocks_a
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    let seqs_a: Vec<_> = blocks_a.iter().map(|b| b.seq_hash).collect();

    let blocks_b = chain(&[&[31, 32, 33, 34], &[35, 36, 37, 38], &[39, 40, 41, 42]]);
    let req_b: Vec<ContentHash> = blocks_b.iter().map(|b| b.content_hash).collect();
    let pairs_b: Vec<_> = blocks_b
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    let seqs_b: Vec<_> = blocks_b.iter().map(|b| b.seq_hash).collect();

    for index in backends() {
        let name = index.name();
        let ids: Vec<u32> = (0..6)
            .map(|i| index.intern_worker(&format!("grpc://sc-{i}")).unwrap())
            .collect();
        for (&id, depth) in ids.iter().zip([1usize, 6, 4, 5, 3, 2]) {
            let mut held = WorkerBlocks::default();
            index
                .apply_stored(id, &blocks_a[..depth], None, &mut held)
                .unwrap();
        }
        // Check score_into against find_matches for both early_exit settings, empty, and hits.
        for early in [false, true] {
            let want: BTreeMap<u32, u32> = index
                .find_matches(&req_a, early)
                .scores
                .into_iter()
                .collect();
            let mut raw = Vec::new();
            index.score_into(&req_a, early, |w, s| raw.push((w, s)));
            let mut seen = HashSet::new();
            let got: BTreeMap<u32, u32> = raw
                .iter()
                .map(|&(w, s)| {
                    assert!(seen.insert(w), "{name}: duplicate worker {w}");
                    (w, s)
                })
                .collect();
            assert_eq!(got, want, "{name}: early={early}");
        }
        let mut empty_out = Vec::new();
        index.score_into(&[], false, |w, s| empty_out.push((w, s)));
        assert!(empty_out.is_empty(), "{name}: empty request");

        let mut ungrouped = index.find_matches(&req_a, false);
        assert_zero_alloc(|| {
            let caps = index.cap_by_groups(&req_a, 4, &mut ungrouped);
            assert!(caps.is_empty(), "{name}: no group, no cap");
        });
        assert_eq!(ungrouped.scores.len(), ids.len(), "{name}: no group");

        // Pre-populated `caps` clears even when `groups().is_empty()`.
        let mut scores = vec![(ids[0], 1), (ids[1], 6)];
        let mut prefixes = Vec::new();
        let mut caps = vec![GroupCap {
            worker: 99,
            uncapped: 5,
            capped: 1,
            group: 1,
        }];
        index.cap_scores_by_groups(&req_a, 4, &mut scores, &mut prefixes, &mut caps);
        assert!(caps.is_empty(), "{name}: caps cleared when no groups");
        assert_eq!(scores, vec![(ids[0], 1), (ids[1], 6)], "{name}");

        // Configure mixed groups: uncapped (ids[0]), partially capped (ids[1], ids[2]),
        // capped to zero (ids[3]), ungrouped (ids[4], ids[5]).
        let v0 = index.groups().get_or_create(ids[0]);
        v0.learn(1, Some(GroupKind::SlidingWindow { window: 8 }), 4);
        v0.main_stored(None, &pairs_a[..1]);
        v0.group_stored(1, &seqs_a[..1]);

        let v1 = index.groups().get_or_create(ids[1]);
        v1.learn(1, Some(GroupKind::SlidingWindow { window: 8 }), 4);
        v1.main_stored(None, &pairs_a[..6]);
        v1.group_stored(1, &seqs_a[..3]);

        let v2 = index.groups().get_or_create(ids[2]);
        v2.learn(2, Some(GroupKind::State), 4);
        v2.main_stored(None, &pairs_a[..4]);
        v2.group_stored(2, &[seqs_a[1]]);

        let v3 = index.groups().get_or_create(ids[3]);
        v3.learn(1, Some(GroupKind::SlidingWindow { window: 8 }), 4);
        v3.main_stored(None, &pairs_a[..5]);
        v3.group_stored(1, &seqs_a[..1]);
        v3.group_removed(1, &seqs_a[..1]);

        // What the groups above leave of each worker's depth.
        let cut = |worker: u32, uncapped: u32, capped: u32, group: u32| GroupCap {
            worker,
            uncapped,
            capped,
            group,
        };
        let want_scores = BTreeMap::from([
            (ids[0], 1),
            (ids[1], 3),
            (ids[2], 2),
            (ids[4], 3),
            (ids[5], 2),
        ]);
        let want_caps = vec![
            cut(ids[1], 6, 3, 1),
            cut(ids[2], 4, 2, 2),
            cut(ids[3], 5, 0, 1),
        ];
        let mut overlap = index.find_matches(&req_a, false);
        let mut map_caps = index.cap_by_groups(&req_a, 4, &mut overlap);
        map_caps.sort_unstable_by_key(|c| c.worker);
        assert_eq!(BTreeMap::from_iter(overlap.scores), want_scores, "{name}");
        assert_eq!(map_caps, want_caps, "{name}: cap_by_groups");

        // Feed ascending, peak, then descending depths into cap_scores_by_groups.
        scores.clear();
        index.score_into(&req_a, false, |w, s| scores.push((w, s)));
        scores.sort_unstable_by_key(|&(w, _)| w);
        index.cap_scores_by_groups(&req_a, 4, &mut scores, &mut prefixes, &mut caps);
        caps.sort_unstable_by_key(|c| c.worker);
        let got_scores: BTreeMap<u32, u32> = scores.iter().copied().collect();
        assert_eq!(got_scores, want_scores, "{name}: capped scores");
        assert_eq!(caps, want_caps, "{name}: group caps");
        assert!(!got_scores.contains_key(&ids[3]), "{name}: zero cap drops");
        assert_eq!(
            caps.iter().find(|c| c.worker == ids[2]).map(|c| c.group),
            Some(2),
            "{name}: preserves capping group id"
        );
        assert!(
            !caps.iter().any(|c| c.worker == ids[0]),
            "{name}: uncapped grouped worker emits no GroupCap"
        );

        // Second call on a different prompt with reused dirty `prefixes` and `caps`.
        let mut held_b = WorkerBlocks::default();
        index
            .apply_stored(ids[1], &blocks_b, None, &mut held_b)
            .unwrap();
        v1.main_stored(None, &pairs_b);
        v1.group_stored(1, &seqs_b[..2]);
        let want_scores_b = BTreeMap::from([(ids[1], 2)]);
        let want_caps_b = vec![cut(ids[1], 3, 2, 1)];
        scores.clear();
        index.score_into(&req_b, false, |w, s| scores.push((w, s)));
        // Include a synthetic depth > req_b.len() to exercise clamping without panic.
        let mut clamped = vec![(ids[1], 10)];
        index.cap_scores_by_groups(&req_b, 4, &mut clamped, &mut prefixes, &mut caps);
        assert_eq!(clamped, vec![(ids[1], 2)], "{name}: clamps depth > len");
        index.cap_scores_by_groups(&req_b, 4, &mut scores, &mut prefixes, &mut caps);
        let got_scores_b: BTreeMap<u32, u32> = scores.iter().copied().collect();
        assert_eq!(got_scores_b, want_scores_b, "{name}: second prompt scores");
        assert_eq!(caps, want_caps_b, "{name}: second prompt caps");

        if matches!(index, KvIndex::Chain(_)) {
            scores.clear();
            index.score_into(&req_a, false, |w, s| scores.push((w, s)));
            index.cap_scores_by_groups(&req_a, 4, &mut scores, &mut prefixes, &mut caps);
            assert_zero_alloc(|| {
                scores.clear();
                index.score_into(&req_a, false, |w, s| scores.push((w, s)));
                index.cap_scores_by_groups(&req_a, 4, &mut scores, &mut prefixes, &mut caps);
                std::hint::black_box((scores.len(), caps.len()));
            });
        }
    }
}
