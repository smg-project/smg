use std::collections::BTreeMap;

use kv_index::{
    compute_content_hash, request_prefix_hashes, ApplyError, ChainBlockMap, ChainIndex,
    ContentHash, ReferenceIndexer, ShardedChainIndex, StoredBlock,
};

mod common;
use common::{blocks_of, content};

fn chain(stream: u64, shared: &[ContentHash], len: usize) -> Vec<StoredBlock> {
    let mut contents: Vec<ContentHash> = shared.to_vec();
    for position in contents.len()..len {
        contents.push(compute_content_hash(&[stream as u32, position as u32]));
    }
    contents
        .iter()
        .zip(request_prefix_hashes(&contents))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect()
}

#[test]
fn splits_are_counted_by_cause() {
    let index = ShardedChainIndex::new(2, 8);
    let a = index.intern_worker_in(0, "a").unwrap();
    let b = index.intern_worker_in(0, "b").unwrap();
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain_a = chain(1, &[], 100);
    index.apply_stored(a, &chain_a, None, &mut ma).unwrap();
    let before = index.stats();
    assert_eq!(
        (
            before.splits_by_branch,
            before.splits_by_hole,
            before.splits_by_mid_run_store
        ),
        (0, 0, 0)
    );

    let shared: Vec<ContentHash> = chain_a[..50]
        .iter()
        .map(|block| block.content_hash)
        .collect();
    let chain_b = chain(2, &shared, 100);
    index.apply_stored(b, &chain_b, None, &mut mb).unwrap();
    let stats = index.stats();
    assert_eq!(
        stats.splits_by_branch, 0,
        "a divergence inside a run splits nothing"
    );
    assert_eq!(stats.splits_by_hole, 0);
    assert_eq!(stats.runs_live, 2);

    let hole: Vec<_> = chain_a[20..30].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(a, &hole, &mut ma);
    let stats = index.stats();
    assert_eq!(stats.splits_by_hole, 1, "a removal that leaves a hole");
    assert_eq!(stats.splits_by_branch, 0);

    let died_before = index.stats().runs_died;
    let tail: Vec<_> = chain_b[50..].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(b, &tail, &mut mb);
    assert!(
        index.stats().runs_died > died_before,
        "b's private tail run died with its only holder"
    );
}

fn chain_contents(stream: u64, len: usize) -> Vec<ContentHash> {
    (0..len).map(|pos| content(stream, pos)).collect()
}

fn extended_contents(prefix: &[ContentHash], stream: u64, tail_len: usize) -> Vec<ContentHash> {
    let mut out = prefix.to_vec();
    for pos in 0..tail_len {
        out.push(content(stream, pos));
    }
    out
}

fn scores_of(index: &ChainIndex, contents: &[ContentHash]) -> BTreeMap<u32, u32> {
    index
        .find_matches(contents, false)
        .scores
        .into_iter()
        .collect()
}

fn leave_prefix_holder_with_twin_tail(
    index: &ChainIndex,
    worker: u32,
    map: &mut ChainBlockMap,
    base_blocks: &[StoredBlock],
    cutoff: usize,
    twin_stream: u64,
) -> Vec<StoredBlock> {
    // Re-storing the same content hashes with distinct engine sequence hashes keeps a map entry
    // past `cutoff` after the worker drops `cutoff..` and becomes a prefix holder at `cutoff`.
    let mut twin_contents = Vec::with_capacity(base_blocks.len() - cutoff + 1);
    twin_contents.push(content(twin_stream, 0));
    twin_contents.extend(base_blocks[cutoff..].iter().map(|block| block.content_hash));
    let twin_blocks = blocks_of(&twin_contents)[1..].to_vec();
    let stored = index.apply_stored(
        worker,
        &twin_blocks,
        Some(base_blocks[cutoff - 1].seq_hash),
        map,
    );
    assert!(stored.is_ok(), "worker twin tail store failed: {stored:?}");
    let original_tail: Vec<_> = base_blocks[cutoff..]
        .iter()
        .map(|block| block.seq_hash)
        .collect();
    index.apply_removed(worker, &original_tail, map);
    twin_blocks
}

#[test]
fn mid_run_diverging_store_past_held_prefix_splits_a_run_with_children() {
    let index = ChainIndex::new();
    let w0 = index.intern_worker("w0").expect("worker 0");
    let w1 = index.intern_worker("w1").expect("worker 1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());

    let base_contents = chain_contents(20, 8);
    let base_blocks = blocks_of(&base_contents);
    let ext_contents = extended_contents(&base_contents, 21, 1);
    let ext_blocks = blocks_of(&ext_contents);
    let div_contents = extended_contents(&base_contents[..6], 22, 1);
    let div_blocks = blocks_of(&div_contents);

    // Sharing the base run across both workers prevents w0's extension from appending in place,
    // attaching a child table before the mid-run diverging store.
    index
        .apply_stored(w0, &base_blocks, None, &mut m0)
        .expect("w0 base store");
    index
        .apply_stored(w1, &base_blocks, None, &mut m1)
        .expect("w1 base store");
    index
        .apply_stored(w0, &ext_blocks[8..], Some(base_blocks[7].seq_hash), &mut m0)
        .expect("w0 child extension");

    let with_child = index.stats();
    assert_eq!(with_child.runs_live, 2);
    assert_eq!(with_child.child_entries, 1);
    assert_eq!(with_child.splits_by_mid_run_store, 0);

    let twin_blocks = leave_prefix_holder_with_twin_tail(&index, w1, &mut m1, &base_blocks, 4, 23);

    let before_split = index.stats();
    assert_eq!(before_split.runs_live, 2);
    assert_eq!(before_split.partial_entries, 1);
    assert_eq!(before_split.splits_by_mid_run_store, 0);

    index
        .apply_stored(
            w1,
            &div_blocks[6..7],
            Some(twin_blocks[1].seq_hash),
            &mut m1,
        )
        .expect("w1 mid-run diverging store");

    let after = index.stats();
    assert_eq!(after.splits_by_mid_run_store, 1);
    assert_eq!(after.splits_by_hole, 0);
    assert_eq!(after.splits_by_branch, 0);
    assert_eq!(after.runs_live, 4);
    assert_eq!(after.blocks_live, 10);
    assert_eq!(after.partial_entries, 1);
    assert_eq!(index.worker_block_count(w0), 9);
    assert_eq!(index.worker_block_count(w1), 5);
    assert_eq!(
        scores_of(&index, &ext_contents),
        BTreeMap::from([(w0, 9), (w1, 4)])
    );
    assert_eq!(
        scores_of(&index, &div_contents),
        BTreeMap::from([(w0, 6), (w1, 4)])
    );
}

#[test]
fn mid_run_matching_store_past_held_prefix_splits_and_restores_full_score() {
    let index = ChainIndex::new();
    let w0 = index.intern_worker("w0").expect("worker 0");
    let w1 = index.intern_worker("w1").expect("worker 1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());

    let base_contents = chain_contents(30, 8);
    let base_blocks = blocks_of(&base_contents);
    index
        .apply_stored(w0, &base_blocks, None, &mut m0)
        .expect("w0 base store");
    index
        .apply_stored(w1, &base_blocks, None, &mut m1)
        .expect("w1 base store");

    let twin_blocks = leave_prefix_holder_with_twin_tail(&index, w1, &mut m1, &base_blocks, 4, 31);
    assert_eq!(index.stats().splits_by_mid_run_store, 0);

    index
        .apply_stored(
            w1,
            &base_blocks[6..8],
            Some(twin_blocks[1].seq_hash),
            &mut m1,
        )
        .expect("w1 mid-run matching store");

    let after_split = index.stats();
    assert_eq!(after_split.splits_by_mid_run_store, 1);
    assert_eq!(after_split.runs_live, 2);
    assert_eq!(after_split.blocks_live, 8);
    assert_eq!(after_split.partial_entries, 1);
    assert_eq!(index.worker_block_count(w1), 6);
    assert_eq!(
        scores_of(&index, &base_contents),
        BTreeMap::from([(w0, 8), (w1, 4)])
    );

    index
        .apply_stored(
            w1,
            &base_blocks[4..6],
            Some(base_blocks[3].seq_hash),
            &mut m1,
        )
        .expect("w1 heals prefix gap");

    let healed = index.stats();
    assert_eq!(healed.splits_by_mid_run_store, 1);
    assert_eq!(healed.partial_entries, 0);
    assert_eq!(index.worker_block_count(w1), 8);
    assert_eq!(
        scores_of(&index, &base_contents),
        BTreeMap::from([(w0, 8), (w1, 8)])
    );
}

/// Workers 0 and 1 stored `base`, eight blocks. Worker 1 stored blocks 4 and 5 under second names
/// and dropped 4 to 7 by their first: it holds four, and can still name block 5 as a parent.
struct PastThePrefix {
    index: ChainIndex,
    reference: ReferenceIndexer,
    maps: [ChainBlockMap; 3],
    base: Vec<StoredBlock>,
    /// The six first blocks of `base`, then another one.
    diverged: Vec<StoredBlock>,
    second_name: StoredBlock,
}

impl PastThePrefix {
    fn new() -> Self {
        let index = ChainIndex::new();
        for worker in 0..3 {
            assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
        }
        let base = chain_contents(40, 8);
        let mut case = Self {
            index,
            reference: ReferenceIndexer::new(),
            maps: Default::default(),
            diverged: blocks_of(&extended_contents(&base[..6], 41, 1)),
            base: blocks_of(&base),
            second_name: blocks_of(&chain_contents(42, 1))[0],
        };
        let base = case.base.clone();
        case.store(0, &base, None);
        case.store(1, &base, None);
        case.second_name.content_hash = base[5].content_hash;
        let first_of_two = StoredBlock {
            seq_hash: blocks_of(&chain_contents(43, 1))[0].seq_hash,
            content_hash: base[4].content_hash,
        };
        case.store(1, &[first_of_two, case.second_name], Some(base[3]));
        case.remove(1, &base[4..]);
        assert_eq!(case.index.worker_block_count(1), 4);
        assert_eq!(case.index.stats().partial_entries, 1);
        case
    }

    fn store(&mut self, worker: u32, blocks: &[StoredBlock], parent: Option<StoredBlock>) {
        let parent = parent.map(|block| block.seq_hash);
        let map = &mut self.maps[worker as usize];
        let stored = self.index.apply_stored(worker, blocks, parent, map);
        assert!(stored.is_ok(), "index store failed: {stored:?}");
        let stored = self.reference.apply_stored(worker, blocks, parent);
        assert!(stored.is_ok(), "reference store failed: {stored:?}");
    }

    fn remove(&mut self, worker: u32, blocks: &[StoredBlock]) {
        let names: Vec<_> = blocks.iter().map(|block| block.seq_hash).collect();
        let map = &mut self.maps[worker as usize];
        self.index.apply_removed(worker, &names, map);
        self.reference.apply_removed(worker, &names);
    }

    /// Worker 1 stores the last block of `diverged` where the run of `base` goes on otherwise.
    fn diverge(&mut self) {
        let last = self.diverged[6];
        self.store(1, &[last], Some(self.second_name));
        assert_eq!(self.index.stats().splits_by_mid_run_store, 1);
        assert_eq!(self.index.worker_block_count(1), 5);
    }

    fn assert_scores(&self, blocks: &[StoredBlock], scores: &[(u32, u32)]) {
        let query: Vec<_> = blocks.iter().map(|block| block.content_hash).collect();
        let scores: BTreeMap<_, _> = scores.iter().copied().collect();
        assert_eq!(scores_of(&self.index, &query), scores, "index");
        assert_eq!(self.reference.find_matches(&query), scores, "reference");
    }
}

#[test]
fn a_diverging_store_past_a_prefix_holder_scores_once_the_gap_is_held() {
    let mut case = PastThePrefix::new();
    case.diverge();
    let (base, diverged) = (case.base.clone(), case.diverged.clone());
    case.store(1, &base[4..6], Some(base[3]));
    case.assert_scores(&diverged, &[(0, 6), (1, 7)]);
    case.assert_scores(&base, &[(0, 8), (1, 6)]);

    let before = case.index.stats();
    case.store(2, &diverged, None);
    let after = case.index.stats();
    assert_eq!(after.runs_live, before.runs_live, "no second copy");
    assert_eq!(after.blocks_live, before.blocks_live);
    case.assert_scores(&diverged, &[(0, 6), (1, 7), (2, 7)]);
}

#[test]
fn a_diverging_store_past_a_prefix_holder_joins_the_child_another_worker_hung_there() {
    let mut case = PastThePrefix::new();
    let (base, diverged) = (case.base.clone(), case.diverged.clone());
    case.store(2, &diverged, None);
    case.diverge();
    let stats = case.index.stats();
    assert_eq!(stats.runs_live, 3, "prefix, suffix and one child");
    assert_eq!(stats.blocks_live, 9);
    case.store(1, &base[4..6], Some(base[3]));
    case.assert_scores(&diverged, &[(0, 6), (1, 7), (2, 7)]);
}

#[test]
fn the_suffix_of_a_diverging_store_goes_with_its_last_holder() {
    let mut case = PastThePrefix::new();
    case.diverge();
    assert_eq!(case.index.stats().runs_live, 3);
    let (base, diverged) = (case.base.clone(), case.diverged.clone());
    case.remove(0, &base[6..]);
    let stats = case.index.stats();
    assert_eq!(stats.runs_live, 2, "the suffix carries no child");
    assert_eq!(stats.blocks_live, 7);

    case.remove(0, &base[..6]);
    case.remove(1, &base[..4]);
    case.remove(1, &diverged[6..]);
    assert_eq!(case.index.stats().runs_live, 0);
    assert!(case.index.is_empty());
}

#[test]
fn a_store_under_a_name_whose_run_went_to_another_chain_scores_nothing_there() {
    for keep_anchor in [false, true] {
        let index = ChainIndex::new();
        let w0 = index.intern_worker("w0").expect("worker 0");
        let w1 = index.intern_worker("w1").expect("worker 1");
        let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
        if keep_anchor {
            let anchor = blocks_of(&chain_contents(49, 1));
            index
                .apply_stored(w0, &anchor, None, &mut m0)
                .expect("w0 anchor");
        }
        let first = blocks_of(&chain_contents(50, 1))[0];
        let second = StoredBlock {
            seq_hash: blocks_of(&chain_contents(51, 1))[0].seq_hash,
            content_hash: first.content_hash,
        };
        for name in [first, second] {
            index
                .apply_stored(w0, &[name], None, &mut m0)
                .expect("w0 stores one block under two names");
        }
        index.apply_removed(w0, &[first.seq_hash], &mut m0);
        let freed = index.stats();
        let other = chain_contents(52, 2);
        index
            .apply_stored(w1, &blocks_of(&other), None, &mut m1)
            .expect("w1 stores another chain");
        let reused = index.stats();
        assert_eq!(
            (freed.runs_free, reused.runs_free),
            (1, 0),
            "the id is taken"
        );
        assert_eq!(freed.runs_allocated, reused.runs_allocated);

        let diverged = extended_contents(&other[..1], 53, 1);
        let blocks = blocks_of(&diverged);
        let stored = index.apply_stored(w0, &blocks[1..], Some(second.seq_hash), &mut m0);
        if keep_anchor {
            assert!(
                matches!(stored, Err(ApplyError::ParentBlockNotFound)),
                "{stored:?}"
            );
        } else {
            assert!(
                matches!(stored, Err(ApplyError::WorkerNotTracked)),
                "{stored:?}"
            );
        }
        index
            .apply_stored(w0, &blocks[..1], None, &mut m0)
            .expect("w0 stores the head of that chain");
        assert_eq!(
            scores_of(&index, &diverged),
            BTreeMap::from([(w0, 1), (w1, 1)])
        );
    }
}

#[test]
fn a_matching_mid_run_store_reaches_its_suffix_under_a_child_key_collision() {
    // child_key(2, 0x9f036b085644911b) == child_key(6, 7) for every random salt because the
    // offset-mixed XOR cancels before child_key_xor is applied.
    const COLLIDING_HEAD: u64 = 0x9f03_6b08_5644_911b;
    const SUFFIX_HEAD: u64 = 7;

    let index = ChainIndex::new();
    let w0 = index.intern_worker("w0").expect("worker 0");
    let w1 = index.intern_worker("w1").expect("worker 1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());

    let mut base_contents = chain_contents(60, 8);
    base_contents[6] = ContentHash(SUFFIX_HEAD);
    let base = blocks_of(&base_contents);

    let mut branch_contents = base_contents[..2].to_vec();
    branch_contents.push(ContentHash(COLLIDING_HEAD));
    branch_contents.push(content(61, 0));
    let branch = blocks_of(&branch_contents);

    index
        .apply_stored(w0, &base, None, &mut m0)
        .expect("w0 base");
    index
        .apply_stored(w0, &branch, None, &mut m0)
        .expect("w0 colliding branch at offset 2");
    index
        .apply_stored(w1, &base, None, &mut m1)
        .expect("w1 base");

    let twin4 = StoredBlock {
        seq_hash: blocks_of(&chain_contents(62, 1))[0].seq_hash,
        content_hash: base[4].content_hash,
    };
    let twin5 = StoredBlock {
        seq_hash: blocks_of(&chain_contents(63, 1))[0].seq_hash,
        content_hash: base[5].content_hash,
    };
    index
        .apply_stored(w1, &[twin4, twin5], Some(base[3].seq_hash), &mut m1)
        .expect("w1 twins");
    let remove_tail: Vec<_> = base[4..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &remove_tail, &mut m1);
    assert_eq!(index.worker_block_count(w1), 4);

    // Matching mid-run store at offset 6 whose key collides with `branch` at offset 2.
    index
        .apply_stored(w1, &base[6..], Some(twin5.seq_hash), &mut m1)
        .expect("w1 matching mid-run store");
    let stats = index.stats();
    assert_eq!(stats.splits_by_mid_run_store, 1);
    assert_eq!(
        stats.runs_live, 3,
        "prefix, colliding branch, and suffix only — no child hung under branch"
    );
    assert_eq!(
        stats.blocks_live, 10,
        "8 base + 2 branch, no duplicate suffix"
    );
    assert_eq!(stats.landing_mismatches, 0);
    assert_eq!(index.worker_block_count(w1), 6);

    // Removing the colliding branch must unlink it cleanly without stranding w1's suffix.
    let remove_branch: Vec<_> = branch[2..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &remove_branch, &mut m0);
    assert_eq!(index.stats().runs_live, 2, "prefix and suffix remain");
    assert_eq!(index.stats().blocks_live, 8);

    // Filling w1's gap restores full score on `base` for both workers.
    index
        .apply_stored(w1, &base[4..6], Some(base[3].seq_hash), &mut m1)
        .expect("w1 fills gap");
    assert_eq!(
        scores_of(&index, &base_contents),
        BTreeMap::from([(w0, 8), (w1, 8)])
    );
}

#[test]
fn mid_run_divergence_counts_reused_engine_hash_as_landing_mismatch() {
    // Base-0 run: diverging block at offset 6 reuses base[6].seq_hash with different content.
    let mut case = PastThePrefix::new();
    case.diverged[6].seq_hash = case.base[6].seq_hash;
    case.diverge();
    assert_eq!(case.index.stats().landing_mismatches, 1);

    // Control: distinct seq_hash on diverging block counts no mismatch.
    let mut clean = PastThePrefix::new();
    clean.diverge();
    assert_eq!(clean.index.stats().landing_mismatches, 0);

    // Non-zero base run (suffix from an earlier hole split): verifies engine_at adds run.base.
    let index = ChainIndex::new();
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    let contents = chain_contents(70, 10);
    let base = blocks_of(&contents);
    index.apply_stored(w0, &base, None, &mut m0).expect("w0");
    index.apply_stored(w1, &base, None, &mut m1).expect("w1");
    // Removing block 1 from both workers splits off suffix run `base[2..10]` with run.base == 2.
    index.apply_removed(w0, &[base[1].seq_hash], &mut m0);
    index.apply_removed(w1, &[base[1].seq_hash], &mut m1);
    assert_eq!(index.stats().splits_by_hole, 1);

    // On suffix `base[2..10]`, leave w1 holding local 0..4 (`base[2..6]`) with twins at 4..6.
    let twin6 = StoredBlock {
        seq_hash: blocks_of(&chain_contents(71, 1))[0].seq_hash,
        content_hash: base[6].content_hash,
    };
    let twin7 = StoredBlock {
        seq_hash: blocks_of(&chain_contents(72, 1))[0].seq_hash,
        content_hash: base[7].content_hash,
    };
    index
        .apply_stored(w1, &[twin6, twin7], Some(base[5].seq_hash), &mut m1)
        .expect("w1 suffix twins");
    let tail: Vec<_> = base[6..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &tail, &mut m1);

    let reused = StoredBlock {
        seq_hash: base[8].seq_hash,
        content_hash: content(73, 0),
    };
    index
        .apply_stored(w1, &[reused], Some(twin7.seq_hash), &mut m1)
        .expect("w1 diverges on nonzero-base suffix");
    assert_eq!(index.stats().splits_by_mid_run_store, 1);
    assert_eq!(index.stats().landing_mismatches, 1);
}

#[test]
fn a_diverging_mid_run_store_under_a_child_key_collision_keeps_both_branches() {
    // child_key(2, 0x9f036b085644911b) == child_key(6, 7) for every random salt.
    const COLLIDING_HEAD: u64 = 0x9f03_6b08_5644_911b;
    const DIVERGENT_HEAD: u64 = 7;

    let index = ChainIndex::new();
    let w0 = index.intern_worker("w0").expect("worker 0");
    let w1 = index.intern_worker("w1").expect("worker 1");
    let w2 = index.intern_worker("w2").expect("worker 2");
    let (mut m0, mut m1, mut m2) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );

    let mut base_contents = chain_contents(80, 8);
    base_contents[6] = ContentHash(8);
    let base = blocks_of(&base_contents);

    let mut branch_contents = base_contents[..2].to_vec();
    branch_contents.push(ContentHash(COLLIDING_HEAD));
    branch_contents.push(content(81, 0));
    let branch = blocks_of(&branch_contents);

    let mut diverged_contents = base_contents[..6].to_vec();
    diverged_contents.push(ContentHash(DIVERGENT_HEAD));
    let diverged = blocks_of(&diverged_contents);

    // Recycle slab run 0 once so `base` runs with generation >= 1 (pinning generation shifts).
    let warmup = blocks_of(&chain_contents(79, 1));
    index
        .apply_stored(w0, &warmup, None, &mut m0)
        .expect("warmup");
    index.apply_removed(w0, &[warmup[0].seq_hash], &mut m0);

    index
        .apply_stored(w0, &base, None, &mut m0)
        .expect("w0 base");
    index
        .apply_stored(w0, &branch, None, &mut m0)
        .expect("w0 colliding branch at offset 2");
    index
        .apply_stored(w1, &base, None, &mut m1)
        .expect("w1 base");

    let twin4 = StoredBlock {
        seq_hash: blocks_of(&chain_contents(82, 1))[0].seq_hash,
        content_hash: base[4].content_hash,
    };
    let twin5 = StoredBlock {
        seq_hash: blocks_of(&chain_contents(83, 1))[0].seq_hash,
        content_hash: base[5].content_hash,
    };
    index
        .apply_stored(w1, &[twin4, twin5], Some(base[3].seq_hash), &mut m1)
        .expect("w1 twins");
    let remove_tail: Vec<_> = base[4..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &remove_tail, &mut m1);

    // Diverging mid-run store at offset 6 whose key collides with `branch` at offset 2.
    index
        .apply_stored(w1, &diverged[6..], Some(twin5.seq_hash), &mut m1)
        .expect("w1 diverging mid-run store");
    let stats = index.stats();
    assert_eq!(stats.splits_by_mid_run_store, 1);
    assert_eq!(
        stats.runs_live, 4,
        "prefix, offset-2 branch, suffix, and offset-6 divergence"
    );
    assert_eq!(stats.blocks_live, 11);

    // Restore w1's gap: BOTH colliding branches must score accurately while both are live.
    index
        .apply_stored(w1, &base[4..6], Some(base[3].seq_hash), &mut m1)
        .expect("w1 fills gap");
    assert_eq!(
        scores_of(&index, &branch_contents),
        BTreeMap::from([(w0, 4), (w1, 2)])
    );
    assert_eq!(
        scores_of(&index, &diverged_contents),
        BTreeMap::from([(w0, 6), (w1, 7)])
    );
    assert_eq!(
        scores_of(&index, &base_contents),
        BTreeMap::from([(w0, 8), (w1, 6)])
    );

    // Another worker holding the prefix and storing `diverged` from root while the colliding
    // offset-2 branch is still live must hit `Plan::Collided` after `Plan::Skip(6)` and join
    // the offset-6 diverging child rather than colliding with the offset-2 branch.
    index
        .apply_stored(w2, &base[..6], None, &mut m2)
        .expect("w2 prefix");
    index
        .apply_stored(w2, &diverged, None, &mut m2)
        .expect("w2 joins diverging child under collision");
    // Also store `base` via `w2` so `child_match` verifies the nonzero-base suffix (`base == 6`).
    index
        .apply_stored(w2, &base, None, &mut m2)
        .expect("w2 joins nonzero-base suffix");
    assert_eq!(index.stats().runs_live, 4, "no duplicate run");
    assert_eq!(index.stats().blocks_live, 11);
    assert_eq!(
        scores_of(&index, &diverged_contents),
        BTreeMap::from([(w0, 6), (w1, 7), (w2, 7)])
    );
    assert_eq!(
        scores_of(&index, &base_contents),
        BTreeMap::from([(w0, 8), (w1, 6), (w2, 8)])
    );

    // Removing the offset-2 branch leaves the offset-6 divergence intact; w0 then joins it cleanly.
    let remove_branch: Vec<_> = branch[2..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &remove_branch, &mut m0);
    assert_eq!(index.stats().runs_live, 3);
    assert_eq!(index.stats().blocks_live, 9);
    assert_eq!(
        scores_of(&index, &branch_contents),
        BTreeMap::from([(w0, 2), (w1, 2), (w2, 2)])
    );
    index
        .apply_stored(w0, &diverged, None, &mut m0)
        .expect("w0 stores diverged after removing colliding branch");
    assert_eq!(index.stats().runs_live, 3);
    assert_eq!(
        scores_of(&index, &diverged_contents),
        BTreeMap::from([(w0, 7), (w1, 7), (w2, 7)])
    );
}
