//! A block's first name and its further ones: which of them takes the block along, and which may be
//! left behind when the run is gone.

use std::{
    sync::{atomic::AtomicBool, Barrier},
    thread,
    time::{Duration, Instant},
};

use rand::{rngs::StdRng, RngExt, SeedableRng};

use super::{removal_and_hop_tests::blk, *};

struct Named {
    id: u32,
    map: ChainBlockMap,
}

impl Named {
    fn new(index: &ChainIndex, name: &str) -> Self {
        let id = index.intern_worker(name).expect("worker");
        let map = ChainBlockMap::default();
        Self { id, map }
    }

    fn store(
        &mut self,
        index: &ChainIndex,
        parent: Option<u64>,
        blocks: &[(u64, ContentHash)],
    ) -> Result<(), ApplyError> {
        let blocks: Vec<StoredBlock> = blocks.iter().map(|&(name, at)| blk(name, at)).collect();
        index.apply_stored(self.id, &blocks, parent.map(SequenceHash), &mut self.map)
    }

    fn remove(&mut self, index: &ChainIndex, names: &[u64]) {
        let names: Vec<SequenceHash> = names.iter().copied().map(SequenceHash).collect();
        index.apply_removed(self.id, &names, &mut self.map);
    }

    fn twin(&self, name: u64) -> Option<(BlockRef, u32)> {
        let (at, generation) = self.map.find(SequenceHash(name))?;
        Some((at, generation?))
    }

    /// The first names and the blocks this worker holds are one to one.
    fn check_first_names(&self, index: &ChainIndex) {
        let mut blocks = FxHashSet::default();
        for (name, _) in self.map.iter() {
            let Some((at, None)) = self.map.find(name) else {
                continue;
            };
            let (at, _) = index.resolve(at).expect("a first name has a block");
            let (run, _, coverage) = index.slab.run_writer_and_coverage(at.run);
            let state = RunState::read(run, coverage);
            let held = index.holding_of(state, self.id).held(state.len);
            assert!(
                (at.offset as usize) < held,
                "{name:?} names a block not held"
            );
            assert!(
                blocks.insert(at),
                "{name:?} is the second first name of its block"
            );
        }
        assert_eq!(blocks.len(), index.worker_block_count(self.id));
    }
}

fn one_block_two_names(index: &ChainIndex, x: ContentHash) -> Named {
    let mut w = Named::new(index, "w");
    w.store(index, None, &[(1, x)]).expect("first");
    w.store(index, None, &[(2, x)]).expect("second");
    assert_eq!((index.worker_block_count(w.id), w.map.len()), (1, 2));
    assert!(w.twin(1).is_none() && w.twin(2).is_some());
    w
}

#[test]
fn a_block_goes_with_its_first_name_and_not_with_another() {
    let index = ChainIndex::with_max_workers(8);
    let [x, y] = [0, 1].map(|i| content(801, i));
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x), (2, y)]).expect("first");
    w.store(&index, None, &[(11, x), (12, y)]).expect("second");
    let mut names: Vec<u64> = w.map.iter().map(|(name, _)| name.0).collect();
    names.sort_unstable();
    assert_eq!(names, [1, 2, 11, 12]);
    w.remove(&index, &[12]);
    assert_eq!((scores(&index, &[x, y]), w.map.len()), (vec![(w.id, 2)], 3));
    w.remove(&index, &[2]);
    assert_eq!(scores(&index, &[x, y]), vec![(w.id, 1)]);
    w.check_first_names(&index);
    w.remove(&index, &[11, 1]);
    assert_eq!((index.stats().runs_live, w.map.is_empty()), (0, true));
}

#[test]
fn a_store_names_again_only_the_blocks_held_before_it() {
    let index = ChainIndex::with_max_workers(8);
    let chain = [0, 1, 2, 3].map(|i| content(802, i));
    let [a, b, c, d] = chain;
    let mut v = Named::new(&index, "v");
    v.store(&index, None, &[(1, a), (2, b), (3, c), (4, d)])
        .expect("v");
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, a), (2, b)]).expect("w");
    w.store(&index, Some(1), &[(12, b), (13, c), (14, d)])
        .expect("w goes on");
    assert!(w.twin(12).is_some() && w.twin(13).is_none() && w.twin(14).is_none());
    w.check_first_names(&index);
    w.remove(&index, &[12]);
    assert_eq!(index.worker_block_count(w.id), 4);
    w.remove(&index, &[13]);
    assert_eq!(index.worker_block_count(w.id), 3);
    assert_eq!(scores(&index, &chain), vec![(v.id, 4), (w.id, 2)]);
    w.check_first_names(&index);
}

#[test]
fn a_block_whose_first_name_moves_within_a_batch_goes_with_the_name_that_keeps_it() {
    let index = ChainIndex::with_max_workers(8);
    let [x, y] = [0, 1].map(|i| content(803, i));
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x)]).expect("first");
    w.store(&index, None, &[(2, x), (1, y)]).expect("batch");
    assert_eq!(index.stats().moved_hashes, 1);
    assert_eq!(scores(&index, &[x, y]), vec![(w.id, 2)]);
    w.check_first_names(&index);
    w.remove(&index, &[2]);
    assert_eq!(index.worker_block_count(w.id), 1);
    assert!(scores(&index, &[x]).is_empty());
    w.check_first_names(&index);
}

/// 5 names x and then y; the first name of x moves on to z, so no name keeps x.
#[test]
fn a_block_whose_first_name_moves_goes_where_the_batch_took_its_other_name_on() {
    let index = ChainIndex::with_max_workers(8);
    let chain = [0, 1, 2].map(|i| content(817, i));
    let [x, y, z] = chain;
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x), (3, y)]).expect("first");
    w.store(&index, None, &[(5, x), (5, y), (1, z)])
        .expect("batch");
    assert_eq!((index.worker_block_count(w.id), w.map.len()), (2, 3));
    assert!(scores(&index, &chain).is_empty());
    assert!(w.twin(5).is_some());
    w.check_first_names(&index);
}

#[test]
fn a_name_for_a_held_and_a_new_block_of_one_batch_is_filed_once() {
    let index = ChainIndex::with_max_workers(8);
    let [x, y] = [0, 1].map(|i| content(818, i));
    let mut v = Named::new(&index, "v");
    v.store(&index, None, &[(1, x), (2, y)]).expect("v");
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x)]).expect("w");
    w.store(&index, None, &[(2, x), (2, y)]).expect("batch");
    let names: Vec<u64> = w.map.iter().map(|(name, _)| name.0).collect();
    assert_eq!(
        (names.len(), w.map.len(), w.twin(2).is_none()),
        (2, 2, true)
    );
    w.check_first_names(&index);
    w.remove(&index, &[2]);
    assert_eq!(scores(&index, &[x, y]), vec![(v.id, 2), (w.id, 1)]);
    assert_eq!(w.map.len(), 1);
}

/// `apply_stored` whose walk starts again after the first `cut` blocks.
fn store_in_two_walks(
    index: &ChainIndex,
    w: &mut Named,
    parent: u64,
    blocks: &[(u64, ContentHash)],
    cut: usize,
) {
    let blocks: Vec<StoredBlock> = blocks.iter().map(|&(name, at)| blk(name, at)).collect();
    let name = SequenceHash(parent);
    let origin = w.map.find(name).map(|(at, twin)| (name, at, twin));
    let mut pending = PendingRuns::Empty;
    let walk = index.store_walk_locked(
        w.id,
        &blocks[..cut],
        origin,
        &mut w.map,
        &mut pending,
        Mismatches::default(),
    );
    assert!(matches!(walk, Walk::Done(_)));
    let origin = index.after_placed(&blocks, &pending);
    let walk = index.store_walk(
        w.id,
        &blocks,
        origin,
        &mut w.map,
        &mut pending,
        (Mismatches::default(), false),
    );
    assert!(matches!(walk, Walk::Done(_)));
}

#[test]
fn a_walk_that_starts_again_goes_on_after_what_it_placed() {
    let chain = [0, 1, 2, 3, 4].map(|i| content(819, i));
    // The batch gives the parent's name to its first or second block, or one name to two blocks.
    for names in [[2, 4, 5], [4, 2, 5], [4, 4, 5], [4, 5, 5], [4, 5, 6]] {
        for (cut, held_by_v) in [(1, 0), (1, 3), (1, 5), (2, 0), (2, 3), (2, 5)] {
            let index = ChainIndex::with_max_workers(8);
            let blocks = [0, 1, 2].map(|i| (names[i], chain[2 + i]));
            let first = [(1, chain[0]), (2, chain[1])];
            let mut v = Named::new(&index, "v");
            let theirs: Vec<(u64, ContentHash)> =
                (0..held_by_v).map(|i| (101 + i as u64, chain[i])).collect();
            v.store(&index, None, &theirs).expect("v");
            let [mut w, mut u] = ["w", "u"].map(|name| Named::new(&index, name));
            for named in [&mut w, &mut u] {
                named.store(&index, None, &first).expect("A, B");
            }
            store_in_two_walks(&index, &mut w, 2, &blocks, cut);
            u.store(&index, Some(2), &blocks).expect("one walk");
            let held = |id: u32| -> Vec<_> {
                let blocks = index.debug_blocks().into_iter();
                blocks.filter(|b| b.0 == id).map(|b| (b.1, b.2)).collect()
            };
            assert_eq!(held(w.id), held(u.id), "{names:?} cut at {cut}");
            assert_eq!(w.map.len(), u.map.len());
            w.check_first_names(&index);
            w.remove(&index, &[1, 2, 4, 5, 6]);
            assert_eq!((index.worker_block_count(w.id), w.map.len()), (0, 0));
        }
    }
}

#[test]
fn a_walk_that_placed_nothing_starts_again_under_its_parent() {
    let index = ChainIndex::with_max_workers(8);
    let mut w = Named::new(&index, "w");
    let [a, b] = [0, 1].map(|i| blk(1 + i as u64, content(833, i)));
    let stored = [(1, a.content_hash), (2, b.content_hash)];
    w.store(&index, None, &stored).expect("w");
    let run = w.map.get(a.seq_hash).expect("named").run;
    let placed = |start, count, offset| Placed {
        run,
        offset,
        start,
        count,
        held: 0,
        conflicts: 0,
    };
    let mut pending = PendingRuns::Empty;
    pending.push(placed(0, 0, 1));
    assert!(index.after_placed(&[a, b], &pending).is_none());
    pending.push(placed(0, 1, 0));
    pending.push(placed(1, 0, 0));
    let after = index.after_placed(&[a, b], &pending);
    let life = index.slab.run(run).generation();
    assert_eq!(
        after,
        Some((a.seq_hash, BlockRef { run, offset: 0 }, Some(life)))
    );
}

struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Another engine hangs D below C and takes it off, so that a walk of `w` that placed C loses its
/// way to D. Both name the blocks alike, but that the batch of `w` gives C the name of its parent.
#[test]
fn a_store_that_races_with_the_end_of_a_run_leaves_no_block_without_a_name() {
    let index = ChainIndex::with_max_workers(8);
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| content(830, i));
    let done = AtomicBool::new(false);
    let resumed = || index.walks_resumed.load(Ordering::Relaxed);
    let (mut rounds, mut left) = (0, 0);
    thread::scope(|scope| {
        let _stop = StopOnDrop(&done);
        let mut v = Named::new(&index, "v");
        v.store(&index, None, &[(1, a), (2, b), (3, c)]).expect("v");
        v.store(&index, Some(3), &[(5, content(831, 0))])
            .expect("a fork, so that D is a run of its own");
        let rival = scope.spawn(|| {
            let mut v = v;
            while !done.load(Ordering::Relaxed) {
                v.store(&index, Some(3), &[(4, d)]).expect("D");
                v.remove(&index, &[4]);
            }
        });
        let mut w = Named::new(&index, "w");
        let deadline = Instant::now() + Duration::from_secs(30);
        while resumed() < 200 && left == 0 && Instant::now() < deadline && !rival.is_finished() {
            rounds += 1;
            w.store(&index, None, &[(1, a), (2, b)]).expect("A, B");
            w.store(&index, Some(2), &[(2, c), (4, d)]).expect("C, D");
            w.remove(&index, &[1, 2, 4]);
            left = index.worker_block_count(w.id) + w.map.len();
        }
        done.store(true, Ordering::Relaxed);
    });
    assert_eq!(left, 0, "after {} walks that started again", resumed());
    assert!(
        resumed() > 0,
        "no walk started again after it had placed a block"
    );
    // C under another name, once a round: a walk that starts again does not write it twice.
    assert_eq!(index.stats().engine_conflicts, rounds);
}

#[test]
fn a_name_that_leaves_its_block_for_a_held_one_is_a_twin_there() {
    let index = ChainIndex::with_max_workers(8);
    let [x, y] = [0, 1].map(|i| content(804, i));
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x)]).expect("x");
    w.store(&index, None, &[(3, y)]).expect("y");
    w.store(&index, None, &[(3, x)]).expect("3 to x");
    assert_eq!(index.stats().moved_hashes, 1);
    assert!(scores(&index, &[y]).is_empty());
    assert_eq!((w.map.len(), w.twin(3).is_some()), (2, true));
    w.check_first_names(&index);
    w.remove(&index, &[3]);
    assert_eq!(scores(&index, &[x]), vec![(w.id, 1)]);
}

#[test]
fn a_twin_that_stores_a_block_again_after_its_first_name_went_is_the_first_name() {
    let index = ChainIndex::with_max_workers(8);
    let [x, pinned] = [0, 1].map(|i| content(805, i));
    let mut w = one_block_two_names(&index, x);
    w.store(&index, None, &[(99, pinned)]).expect("pin");
    w.remove(&index, &[1]);
    assert!(scores(&index, &[x]).is_empty());
    assert_eq!(w.map.len(), 2);
    w.store(&index, None, &[(2, x)]).expect("again");
    assert_eq!((w.map.len(), w.twin(2).is_none()), (2, true));
    w.check_first_names(&index);
    w.remove(&index, &[2, 99]);
    assert_eq!((index.stats().runs_live, w.map.len()), (0, 0));
}

#[test]
fn the_names_of_a_new_map_take_the_blocks_along() {
    let index = ChainIndex::with_max_workers(8);
    let chain = [0, 1].map(|i| content(806, i));
    let blocks = [(1, chain[0]), (2, chain[1])];
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &blocks).expect("old map");
    w.map = ChainBlockMap::default();
    w.store(&index, None, &blocks).expect("new map");
    w.check_first_names(&index);
    w.remove(&index, &[1, 2]);
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn a_store_under_a_twin_leaves_it_a_twin() {
    let index = ChainIndex::with_max_workers(8);
    let [x, y] = [0, 1].map(|i| content(807, i));
    let mut w = one_block_two_names(&index, x);
    w.store(&index, Some(2), &[(5, y)]).expect("under a twin");
    assert_eq!(scores(&index, &[x, y]), vec![(w.id, 2)]);
    assert!(w.twin(2).is_some());
    w.remove(&index, &[2]);
    assert_eq!(scores(&index, &[x, y]), vec![(w.id, 2)]);
    w.check_first_names(&index);
}

#[test]
fn a_store_under_a_twin_follows_a_split_into_a_run_of_another_generation() {
    let index = ChainIndex::with_max_workers(8);
    let chain = [0, 1, 2].map(|i| content(815, i));
    let [x, y, z] = chain;
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(9, z)]).expect("first life");
    w.remove(&index, &[9]);
    w.store(&index, None, &[(1, x), (2, y)]).expect("w");
    w.store(&index, Some(1), &[(12, y)]).expect("twin");
    let mut v = Named::new(&index, "v");
    v.store(&index, None, &[(1, x), (2, y)]).expect("v");
    v.remove(&index, &[1]);
    let (at, generation) = w.twin(12).expect("twin");
    let (now, _) = index.resolve(at).expect("held");
    assert_ne!(index.slab.run(now.run).generation(), generation);
    for child in [z, content(816, 0)] {
        w.store(&index, Some(12), &[(5, child)]).expect("held");
        assert_eq!(scores(&index, &[x, y, child]), vec![(w.id, 3)]);
        w.check_first_names(&index);
    }
}

#[test]
fn a_name_takes_its_new_place_after_a_split_when_it_is_stored_again_or_a_parent() {
    let index = ChainIndex::with_max_workers(8);
    let blocks = [0, 1, 2, 3].map(|i| (1 + i as u64, content(808, i)));
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &blocks).expect("w");
    let mut v = Named::new(&index, "v");
    v.store(&index, None, &blocks).expect("v");
    v.remove(&index, &[2]);
    let [third, last] = [3, 4].map(|name| {
        let before = w.map.get(SequenceHash(name)).expect("named");
        let (after, _) = index.resolve(before).expect("forwarded");
        assert_ne!(before, after);
        Some((after, None))
    });
    w.store(&index, Some(4), &[(5, content(832, 0))])
        .expect("under it");
    assert_eq!(w.map.find(SequenceHash(4)), last);
    assert_ne!(w.map.find(SequenceHash(3)), third);
    w.store(&index, None, &blocks).expect("again");
    assert_eq!(w.map.find(SequenceHash(3)), third);
    assert_eq!((index.stats().moved_hashes, w.map.len()), (0, 5));
    w.check_first_names(&index);
}

#[test]
fn a_stale_twin_removed_or_stored_elsewhere_keeps_the_reused_runs_block() {
    let [x, y, z, pin] = [0, 1, 2, 3].map(|i| content(880, i));
    for action in ["removed", "stored elsewhere"] {
        let index = ChainIndex::with_max_workers(8);
        let mut w = one_block_two_names(&index, x);
        w.store(&index, None, &[(99, pin)]).expect("pin");
        let (at, generation) = w.twin(2).expect("twin");
        w.remove(&index, &[1]);
        assert!(w.twin(2).is_some());
        w.store(&index, None, &[(3, y)]).expect("reuse run id");
        assert_eq!(w.map.get(SequenceHash(3)).expect("reused").run, at.run);
        assert_eq!(index.slab.run(at.run).generation(), generation + 1);

        if action == "removed" {
            w.remove(&index, &[2]);
            assert_eq!(scores(&index, &[y]), vec![(w.id, 1)], "{action}");
            assert_eq!(index.worker_block_count(w.id), 2, "{action}");
            assert!(w.map.get(SequenceHash(2)).is_none());
        } else {
            w.store(&index, None, &[(2, z)]).expect("store elsewhere");
            assert_eq!(scores(&index, &[y]), vec![(w.id, 1)], "{action}");
            assert_eq!(scores(&index, &[z]), vec![(w.id, 1)], "{action}");
            assert_eq!(index.worker_block_count(w.id), 3, "{action}");
            assert!(w.twin(2).is_none());
        }
        w.check_first_names(&index);
    }
}

#[test]
fn stale_twins_stay_bounded_across_repeated_first_name_evictions() {
    for pinned in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let mut w = Named::new(&index, "w");
        if pinned {
            w.store(&index, None, &[(1, content(882, 0))]).expect("pin");
        }
        for i in 0..50_000usize {
            let block = content(883, i);
            let first = 10 + (i as u64) * 2;
            let twin = first + 1;
            w.store(&index, None, &[(first, block)]).expect("first");
            w.store(&index, None, &[(twin, block)]).expect("twin");
            w.remove(&index, &[first]);
            if pinned && i == 63 {
                assert_eq!(
                    w.map.len(),
                    2,
                    "cycle 63 store-side sweep clears cycles 0..62 and resets evictions, leaving pin + cycle 63's twin"
                );
            }
        }
        if pinned {
            assert_eq!(index.worker_block_count(w.id), 1);
            assert!(
                w.map.len() <= 65,
                "pinned map grew to {} entries across 50,000 cycles",
                w.map.len()
            );
            w.check_first_names(&index);
        } else {
            assert!(w.map.is_empty());
            assert_eq!(w.map.len(), 0);
            assert_eq!(index.worker_block_count(w.id), 0);
        }
    }

    let index = ChainIndex::with_max_workers(8);
    let [prefix, suffix] = [0, 1].map(|i| content(884, i));
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, prefix)]).expect("prefix");
    for i in 0..5_000usize {
        let first = 10 + (i as u64) * 2;
        let twin = first + 1;
        w.store(&index, Some(1), &[(first, suffix)]).expect("first");
        w.store(&index, Some(1), &[(twin, suffix)]).expect("twin");
        w.remove(&index, &[first]);
    }
    assert_eq!(index.worker_block_count(w.id), 1);
    assert!(
        w.map.len() <= 130,
        "fixed-suffix eviction cycle grew map to {} entries",
        w.map.len()
    );
    w.check_first_names(&index);
}

#[test]
fn a_store_under_a_twin_finds_no_parent_once_the_run_is_gone() {
    let [x, y, z, pin] = [0, 1, 2, 3].map(|i| content(809, i));
    for reused_by in ["nobody", "w", "v"] {
        let index = ChainIndex::with_max_workers(8);
        let mut w = one_block_two_names(&index, x);
        w.store(&index, None, &[(99, pin)]).expect("pin");
        w.remove(&index, &[1]);
        let (at, generation) = w.twin(2).expect("left behind");
        let mut v = Named::new(&index, "v");
        match reused_by {
            "w" => w.store(&index, None, &[(3, y)]).expect("w"),
            "v" => v.store(&index, None, &[(3, y)]).expect("v"),
            _ => assert!(index.slab.writer(at.run).meta.lock().dead),
        }
        let reused = index.slab.run(at.run).generation() - generation;
        assert_eq!(reused, u32::from(reused_by != "nobody"));

        let before = index.debug_blocks();
        let stored = w.store(&index, Some(2), &[(5, z)]);
        assert!(
            matches!(stored, Err(ApplyError::ParentBlockNotFound)),
            "{reused_by}: {stored:?}"
        );
        assert_eq!(index.debug_blocks(), before, "{reused_by}");
        assert!(w.map.get(SequenceHash(2)).is_none() && w.map.get(SequenceHash(5)).is_none());
    }
}

/// The run the twin names lives on; the part of it that had the block, split off since, does not.
#[test]
fn a_twin_does_not_follow_a_split_into_a_run_that_took_the_id() {
    let index = ChainIndex::with_max_workers(8);
    let chain = [0, 1, 2].map(|i| content(810, i));
    let blocks = [0, 1, 2].map(|i| (1 + i as u64, chain[i]));
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &blocks).expect("w");
    w.store(&index, Some(2), &[(13, chain[2])]).expect("twin");
    let mut v = Named::new(&index, "v");
    v.store(&index, None, &blocks).expect("v");
    v.remove(&index, &[2]);
    index.apply_cleared(v.id, &mut v.map);
    let (at, _) = w.twin(13).expect("twin");
    let (suffix, generation) = index.resolve(at).expect("split off");
    assert_ne!(suffix.run, at.run);
    w.remove(&index, &[3]);
    v.store(&index, None, &[(4, content(811, 0))]).expect("v");
    assert_eq!(index.slab.run(suffix.run).generation(), generation + 1);
    let stored = w.store(&index, Some(13), &[(5, content(811, 1))]);
    assert!(matches!(stored, Err(ApplyError::ParentBlockNotFound)));
    assert_eq!(scores(&index, &chain), vec![(w.id, 2)]);
}

#[test]
fn an_id_is_not_used_again_after_a_life_in_its_last_generation() {
    let x = content(812, 0);
    for (dead_in, given_back) in [(u32::MAX - 2, true), (u32::MAX - 1, false)] {
        for end in ["removed", "cleared", "worker removed"] {
            let index = ChainIndex::with_max_workers(8);
            let mut w = Named::new(&index, "w");
            w.store(&index, None, &[(1, x)]).expect("first life");
            let id = w.map.get(SequenceHash(1)).expect("named").run;
            w.remove(&index, &[1]);
            let version = u64::from(dead_in) << 32;
            index.slab.run(id).version.store(version, Ordering::Relaxed);

            w.store(&index, None, &[(1, x)]).expect("next life");
            assert_eq!(w.map.get(SequenceHash(1)).expect("named").run, id);
            assert_eq!(index.slab.run(id).generation(), dead_in + 1);
            match end {
                "removed" => w.remove(&index, &[1]),
                "cleared" => index.apply_cleared(w.id, &mut w.map),
                _ => index.remove_worker(w.id, w.map),
            }
            assert!(index.slab.writer(id).meta.lock().dead);
            let free = index.slab.pop_any_free();
            assert_eq!(free, given_back.then_some(id), "{end} in {dead_in}");
        }
    }
}

/// Four workers hang one new child under a run at once: those that come second give their run back.
#[test]
fn four_threads_that_lose_a_race_for_a_child_do_not_give_back_a_last_generation() {
    let [p, q, r] = [0, 1, 2].map(|i| content(813, i));
    let mut lost = 0;
    for _ in 0..3_000 {
        if lost >= 10 {
            break;
        }
        let index = ChainIndex::with_max_workers(8);
        let mut workers = [0, 1, 2, 3].map(|i| Named::new(&index, &format!("w{i}")));
        for w in &mut workers {
            w.store(&index, None, &[(1, p)]).expect("parent");
        }
        workers[0].store(&index, Some(1), &[(2, q)]).expect("child");
        for spare in 0..4 {
            let block = (10 + spare, content(814, spare as usize));
            workers[0].store(&index, None, &[block]).expect("spare");
        }
        workers[0].remove(&index, &[10, 11, 12, 13]);
        assert_eq!(index.stats().runs_free, 4);
        for id in 1..index.slab.next.load(Ordering::Relaxed) {
            if index.slab.writer(id).meta.lock().dead {
                let last_but_one = u64::from(u32::MAX - 1) << 32;
                let version = &index.slab.run(id).version;
                version.store(last_but_one, Ordering::Relaxed);
            }
        }
        let died = index.stats().runs_died;
        let barrier = Barrier::new(4);
        thread::scope(|scope| {
            for w in &mut workers {
                let (index, barrier) = (&index, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    w.store(index, Some(1), &[(3, r)]).expect("race");
                });
            }
        });
        assert_eq!(scores(&index, &[p, r]).len(), 4);
        lost += index.stats().runs_died - died;
        while let Some(id) = index.slab.pop_any_free() {
            assert_ne!(index.slab.run(id).generation(), u32::MAX);
        }
    }
    assert!(lost > 0, "no worker lost the race");
}

/// What one engine said: the path of contents each name was stored under. A path is kept while no
/// name of it was removed or stored elsewhere since it was last stored.
#[derive(Default)]
struct Ledger {
    names: FxHashMap<u64, Vec<ContentHash>>,
    kept: FxHashSet<Vec<ContentHash>>,
    live_names: FxHashSet<u64>,
}

impl Ledger {
    fn invalidate_path(&mut self, path: &Vec<ContentHash>) {
        self.kept.remove(path);
        self.live_names
            .retain(|name| self.names.get(name) != Some(path));
    }

    fn stored(&mut self, parent: Option<u64>, blocks: &[(u64, ContentHash)]) {
        let mut path = parent.map_or_else(Vec::new, |parent| self.names[&parent].clone());
        let mut left = Vec::new();
        let mut placed = Vec::new();
        for &(name, content) in blocks {
            path.push(content);
            if let Some(old) = self.names.insert(name, path.clone()) {
                if old != path {
                    left.push(old);
                }
            }
            placed.push((name, path.clone()));
        }
        for old in &left {
            self.invalidate_path(old);
        }
        for (name, p) in placed {
            self.kept.insert(p);
            self.live_names.insert(name);
        }
    }

    /// The index holds every kept path for the worker, and none that no name is left for.
    fn check(&self, index: &ChainIndex, worker: u32) {
        let block = |path: &Vec<ContentHash>| {
            let prefix = *request_prefix_hashes(path).last().expect("a path");
            (path.len() - 1, path[path.len() - 1], prefix)
        };
        let blocks = index.debug_blocks();
        let held: FxHashSet<_> = blocks
            .iter()
            .filter(|held| held.0 == worker)
            .map(|held| (held.1, held.2, held.3))
            .collect();
        let known: FxHashSet<_> = self.names.values().map(block).collect();
        for path in &self.kept {
            assert!(held.contains(&block(path)), "lost {path:?}");
        }
        assert!(held.is_subset(&known), "{held:?} beyond {known:?}");
    }
}

/// All four threads get here, or this one fails: a thread that died does not leave it waiting.
fn meet(arrived: &AtomicUsize, meetings: &mut usize) {
    *meetings += 1;
    arrived.fetch_add(1, Ordering::AcqRel);
    let deadline = Instant::now() + Duration::from_secs(30);
    while arrived.load(Ordering::Acquire) < 4 * *meetings {
        assert!(Instant::now() < deadline, "another thread died");
        thread::yield_now();
    }
}

/// Four engines store, remove and clear chains under several names a block, and leave and return.
/// They share one chain, which other engines split, and each has two of its own, whose runs die and
/// leave their ids to the others. Each keeps a ledger and checks it whenever the four have met.
#[test]
fn four_threads_with_several_names_a_block_hold_what_each_engine_said() {
    let index = ChainIndex::with_max_workers(8);
    let arrived = AtomicUsize::new(0);
    let [mut refused, mut dropped, mut left, mut live_twin_ok] = [0usize; 4];
    thread::scope(|scope| {
        let threads = [0u64, 1, 2, 3].map(|t| {
            let (index, arrived) = (&index, &arrived);
            scope.spawn(move || {
                let mut rng = StdRng::seed_from_u64(t);
                let chain = |c: usize| {
                    let stream = if c == 0 { 820 } else { 821 + t };
                    [0, 1, 2].map(|at| content(stream, 3 * c + at))
                };
                let mut w = Named::new(index, &format!("w{t}"));
                let mut ledger = Ledger::default();
                let mut meetings = 0;
                let [mut refused, mut dropped, mut left, mut live_twin_ok] = [0usize; 4];
                // A twin whose id another run has by now.
                let reused = |w: &Named, name: u64| {
                    w.twin(name).is_some_and(|(at, generation)| {
                        let run = index.slab.run(at.run);
                        run.generation() != generation && run.len() != 0
                    })
                };
                for step in 0..3_000 {
                    let c = rng.random_range(0..3);
                    let mut named: Vec<u64> = ledger.names.keys().copied().collect();
                    named.sort_unstable();
                    match rng.random_range(0..100) {
                        0..60 => {
                            // At the root, or under any name but one of the last level.
                            let parents = named.iter().copied().filter(|name| *name < 40);
                            let parents: Vec<u64> = parents.collect();
                            let under = !parents.is_empty() && rng.random_bool(0.5);
                            // Rather one whose id another run has.
                            let stale = parents.iter().find(|&&name| reused(&w, name));
                            let parent = under.then(|| {
                                let any = parents[rng.random_range(0..parents.len())];
                                stale.copied().unwrap_or(any)
                            });
                            let depth = parent.map_or(0, |parent| ledger.names[&parent].len());
                            let to = rng.random_range(depth + 1..=3);
                            let names =
                                (depth..to).map(|at| 20 * at as u64 + rng.random_range(0..5));
                            let blocks: Vec<(u64, ContentHash)> =
                                names.zip(chain(c)[depth..].iter().copied()).collect();
                            let gone = parent.is_some_and(|parent| reused(&w, parent));
                            let twin = parent.is_some_and(|parent| {
                                !matches!(w.map.find(SequenceHash(parent)), Some((_, None)))
                            });
                            let live_parent =
                                parent.is_some_and(|parent| ledger.live_names.contains(&parent));
                            match w.store(index, parent, &blocks) {
                                Ok(()) => {
                                    assert!(!gone, "a store under a name of a run that is gone");
                                    live_twin_ok += usize::from(twin && live_parent);
                                    ledger.stored(parent, &blocks);
                                }
                                Err(refusal) => {
                                    assert!(
                                        !live_parent,
                                        "live block refused as parent (twin={twin}): {refusal:?}"
                                    );
                                    let p = parent.expect("a parent");
                                    ledger.names.remove(&p);
                                    ledger.live_names.remove(&p);
                                    assert!(twin, "a first name has no block: {refusal:?}");
                                    refused += usize::from(gone);
                                }
                            }
                        }
                        60..96 if !named.is_empty() => {
                            let names = [0; 2].map(|_| named[rng.random_range(0..named.len())]);
                            dropped += names.iter().filter(|&&name| reused(&w, name)).count();
                            w.remove(index, &names);
                            for &name in &names {
                                ledger.live_names.remove(&name);
                                if let Some(path) = ledger.names.remove(&name) {
                                    ledger.invalidate_path(&path);
                                }
                            }
                        }
                        96..99 => {
                            index.apply_cleared(w.id, &mut w.map);
                            ledger = Ledger::default();
                        }
                        99.. => {
                            index.remove_worker(w.id, w.map);
                            w = Named::new(index, &format!("w{t}"));
                            ledger = Ledger::default();
                            left += 1;
                        }
                        _ => {}
                    }
                    if step % 15 == 14 {
                        meet(arrived, &mut meetings);
                        ledger.check(index, w.id);
                        w.check_first_names(index);
                        // Ids come back oldest first: keep few, so that one is soon used again.
                        while t == 0 && index.slab.free_count() > 2 {
                            index.slab.pop_any_free();
                        }
                        meet(arrived, &mut meetings);
                    }
                }
                [refused, dropped, left, live_twin_ok]
            })
        });
        for thread in threads {
            let counts = thread.join().expect("worker");
            refused += counts[0];
            dropped += counts[1];
            left += counts[2];
            live_twin_ok += counts[3];
        }
    });
    assert!(
        refused > 0,
        "no store came under a name whose id was reused"
    );
    assert!(dropped > 0, "no name whose id was reused was removed");
    assert!(left > 0, "no worker left and returned");
    assert!(live_twin_ok > 0, "no store succeeded under a live twin");
}

#[test]
fn twin_sweep_keeps_live_twins_across_splits_and_drops_live_run_evicted_twins() {
    let index = ChainIndex::with_max_workers(8);
    let chain = [0, 1, 2].map(|i| content(885, i));
    let mut w = Named::new(&index, "w");
    let mut v = Named::new(&index, "v");
    let blocks = [(1, chain[0]), (2, chain[1]), (3, chain[2])];
    w.store(&index, None, &blocks).expect("w");
    v.store(&index, None, &blocks).expect("v");
    w.store(&index, Some(2), &[(13, chain[2])])
        .expect("live twin on split suffix");
    w.store(&index, None, &[(11, chain[0])])
        .expect("twin whose block w drops while v keeps run");
    // Force a split between block 1 and block 2 so twin 13 must resolve across forwarding.
    v.remove(&index, &[2]);
    // w drops block 0 while v still keeps the run alive.
    w.remove(&index, &[1]);
    // Drive 64 stale twins to trigger trim_twins / retain_twins.
    for i in 0..64usize {
        let b = content(886, i);
        let f = 100 + (i as u64) * 2;
        w.store(&index, None, &[(f, b)]).expect("f");
        w.store(&index, None, &[(f + 1, b)]).expect("t");
        w.remove(&index, &[f]);
    }
    assert!(w.twin(13).is_some(), "live twin across split must stay");
    assert!(w.twin(11).is_none(), "live-run dropped twin must be swept");
    w.store(&index, Some(13), &[(50, content(887, 0))])
        .expect("live twin remains usable as parent after sweep");
    w.check_first_names(&index);
}

#[test]
fn a_walk_that_restarts_after_a_mismatch_keeps_the_landed_mismatch() {
    struct ClearHook;
    impl Drop for ClearHook {
        fn drop(&mut self) {
            WALK_HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }
    let index = Arc::new(ChainIndex::with_max_workers(8));
    let [a, b, x, y, z, sib] = [0, 1, 2, 3, 4, 5].map(|i| content(888, i));
    let mut v = Named::new(&index, "v");
    v.store(&index, None, &[(1, a), (2, b)]).expect("v main");
    v.store(&index, Some(1), &[(10, x), (11, y)])
        .expect("v branch");
    v.store(&index, Some(10), &[(12, sib)])
        .expect("r2 child table");
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, a), (10, x)]).expect("w prefix");
    let r2 = w.map.get(SequenceHash(10)).expect("r2").run;

    let idx = Arc::clone(&index);
    let mut fired = false;
    WALK_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move |point| {
            if point == WalkPoint::BeforeInsertChild && !fired {
                fired = true;
                let run = idx.slab.run(r2);
                run.begin_update();
                run.end_update();
            }
        }));
    });
    let _guard = ClearHook;

    // Engine hash 2 collides with B while content is X -> mismatch on descend into r2, then restart before Z.
    w.store(&index, Some(1), &[(2, x), (20, z)])
        .expect("resumed with mismatch");
    assert_eq!(index.walks_resumed.load(Ordering::Relaxed), 1);
    assert_eq!(index.stats().landing_mismatches, 1);
    assert_eq!(scores(&index, &[a, x, z]), vec![(v.id, 2), (w.id, 3)]);
    w.check_first_names(&index);
}

#[test]
fn rebuilding_a_replaced_map_across_separate_stores_restores_all_first_names() {
    let [x, y] = [0, 1].map(|i| content(889, i));
    for teardown in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let mut w = Named::new(&index, "w");
        w.store(&index, None, &[(1, x)]).expect("x");
        w.store(&index, None, &[(2, y)]).expect("y");
        w.map = ChainBlockMap::default();

        w.store(&index, None, &[(1, x)]).expect("replay x");
        w.store(&index, None, &[(11, x)])
            .expect("twin x while y unmapped");
        w.store(&index, None, &[(2, y)]).expect("replay y");
        assert!(w.twin(11).is_some());
        assert!(w.twin(2).is_none());
        w.check_first_names(&index);

        if teardown {
            index.remove_worker(w.id, w.map);
            assert_eq!(index.stats().runs_live, 0);
            assert!(scores(&index, &[x]).is_empty());
            assert!(scores(&index, &[y]).is_empty());
        } else {
            w.remove(&index, &[2]);
            assert!(scores(&index, &[y]).is_empty());
            assert_eq!(scores(&index, &[x]), vec![(w.id, 1)]);
            w.remove(&index, &[1]);
            assert_eq!(index.stats().runs_live, 0);
        }
    }

    let index = ChainIndex::with_max_workers(8);
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x)]).expect("x");
    w.store(&index, None, &[(2, y)]).expect("y");
    w.map = ChainBlockMap::default();
    w.store(&index, None, &[(1, x)]).expect("replay x");
    w.store(&index, None, &[(1, y)])
        .expect("move 1 onto unmapped y");
    assert!(scores(&index, &[x]).is_empty());
    assert_eq!(scores(&index, &[y]), vec![(w.id, 1)]);
    w.check_first_names(&index);
}

#[test]
fn moving_a_live_twin_increments_moved_hashes_without_evicting_its_old_block() {
    let index = ChainIndex::with_max_workers(8);
    let [x, y, z] = [0, 1, 2].map(|i| content(890, i));
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x)]).expect("1:X");
    w.store(&index, None, &[(2, x)]).expect("2:X");
    assert_eq!(index.stats().moved_hashes, 0);

    w.store(&index, None, &[(2, y)]).expect("2:Y");
    assert_eq!(index.stats().moved_hashes, 1);
    assert_eq!(scores(&index, &[x]), vec![(w.id, 1)]);
    assert_eq!(scores(&index, &[y]), vec![(w.id, 1)]);
    assert!(w.twin(2).is_none());
    w.check_first_names(&index);

    w.store(&index, None, &[(3, y)]).expect("3:Y");
    w.store(&index, None, &[(3, x)]).expect("3:X");
    assert_eq!(index.stats().moved_hashes, 2);
    assert!(w.twin(3).is_some());

    w.store(&index, None, &[(3, x)]).expect("3:X again");
    assert_eq!(index.stats().moved_hashes, 2);

    w.remove(&index, &[1]);
    w.store(&index, None, &[(3, z)]).expect("stale twin 3:Z");
    assert_eq!(index.stats().moved_hashes, 2);
    w.check_first_names(&index);
}

#[test]
fn concurrent_sweep_and_run_split_never_drops_a_live_twin() {
    let index = ChainIndex::with_max_workers(8);
    let pin = content(890, 0);
    let done = AtomicBool::new(false);
    let phase = AtomicUsize::new(0);
    let wait_phase = |target: usize| -> bool {
        while phase.load(Ordering::Acquire) != target {
            if done.load(Ordering::Relaxed) {
                return false;
            }
            thread::yield_now();
        }
        true
    };
    const ROUNDS: usize = 200;

    thread::scope(|scope| {
        let _stop = StopOnDrop(&done);
        let mut w = Named::new(&index, "w");
        let mut u = Named::new(&index, "u");
        let v = Named::new(&index, "v");
        w.store(&index, None, &[(99, pin)]).expect("w pin");

        let splitter = scope.spawn(|| {
            let _stop = StopOnDrop(&done);
            let mut v = v;
            for round in 0..ROUNDS {
                let [a, b, c] = [0, 1, 2].map(|j| content(891, round * 3 + j));
                let base = 10_000 + (round as u64) * 10;
                v.store(&index, None, &[(base, a), (base + 1, b), (base + 2, c)])
                    .expect("v 3-block run");
                phase.store(round * 4 + 1, Ordering::Release);
                if !wait_phase(round * 4 + 2) {
                    return;
                }
                // Removing middle block `b` forces `split_locked` (SplitCause::Hole) at offset 2,
                // promoting `w` from partials to coverage while `u` remains partial.
                v.remove(&index, &[base + 1]);
                phase.store(round * 4 + 3, Ordering::Release);
                if !wait_phase(round * 4 + 4) {
                    return;
                }
                v.remove(&index, &[base, base + 2]);
            }
        });

        let mut next_hash = 100_000u64;
        for round in 0..ROUNDS {
            assert!(wait_phase(round * 4 + 1), "splitter stopped early");
            let [a, b] = [0, 1].map(|j| content(891, round * 3 + j));
            let u_a = next_hash;
            let w_a = next_hash + 1;
            let w_b = next_hash + 2;
            let w_twin = next_hash + 3;
            next_hash += 4;
            u.store(&index, None, &[(u_a, a)]).expect("u partial 1");
            w.store(&index, None, &[(w_a, a), (w_b, b)])
                .expect("w partial 2");
            w.store(&index, Some(w_a), &[(w_twin, b)])
                .expect("w live twin");

            let stale_block = content(892, round);
            for _ in 0..16 {
                let first = next_hash;
                let twin = next_hash + 1;
                next_hash += 2;
                w.store(&index, None, &[(first, stale_block)]).expect("tmp");
                w.store(&index, None, &[(twin, stale_block)])
                    .expect("tmp twin");
                w.remove(&index, &[first]);
            }
            assert!(w.map.len() >= w.map.first_name_count() + 17);

            // Trigger a full sweep directly alongside the concurrent `split_locked` on every round.
            phase.store(round * 4 + 2, Ordering::Release);
            w.map
                .retain_twins(|t, r| index.twin_is_live(w.id, t, Some(r)));

            assert!(wait_phase(round * 4 + 3), "splitter stopped mid-round");
            assert_eq!(
                w.map.len(),
                w.map.first_name_count() + 1,
                "all 16 stale twins must be swept on round {round}"
            );
            assert!(
                w.twin(w_twin).is_some(),
                "live twin dropped during concurrent split_locked/sweep race at round {round}"
            );
            let child = content(893, round);
            let child_hash = next_hash;
            next_hash += 1;
            w.store(&index, Some(w_twin), &[(child_hash, child)])
                .expect("store under live twin after split");
            w.remove(&index, &[child_hash, w_b, w_a]);
            u.remove(&index, &[u_a]);
            phase.store(round * 4 + 4, Ordering::Release);
            assert!(!splitter.is_finished() || round + 1 == ROUNDS);
        }
        done.store(true, Ordering::Relaxed);
    });
    assert!(
        index.stats().splits_by_hole >= ROUNDS,
        "test must trigger split_locked via SplitCause::Hole on every round: got {}",
        index.stats().splits_by_hole
    );
}

#[test]
fn rebuilding_a_replaced_map_under_concurrent_splits_keeps_one_first_name_per_block() {
    let index = ChainIndex::with_max_workers(8);
    let done = AtomicBool::new(false);
    let phase = AtomicUsize::new(0);
    let wait_phase = |target: usize| -> bool {
        while phase.load(Ordering::Acquire) != target {
            if done.load(Ordering::Relaxed) {
                return false;
            }
            thread::yield_now();
        }
        true
    };
    const ROUNDS: usize = 128;

    thread::scope(|scope| {
        let _stop = StopOnDrop(&done);
        let mut w = Named::new(&index, "w");
        let v = Named::new(&index, "v");

        let splitter = scope.spawn(|| {
            let _stop = StopOnDrop(&done);
            let mut v = v;
            for round in 0..ROUNDS {
                let [a, b, c] = [0, 1, 2].map(|j| content(894, round * 3 + j));
                let base = 20_000 + (round as u64) * 10;
                v.store(&index, None, &[(base, a), (base + 1, b), (base + 2, c)])
                    .expect("v 3-block run");
                phase.store(round * 4 + 1, Ordering::Release);
                if !wait_phase(round * 4 + 2) {
                    return;
                }
                // Removing `a` splits at offset 1 (SplitCause::Hole), forwarding `w`'s already-mapped
                // `b` from `(r1, 1)` to `(r2, 0)` while `w` is inside `restore_names`.
                v.remove(&index, &[base]);
                phase.store(round * 4 + 3, Ordering::Release);
                if !wait_phase(round * 4 + 4) {
                    return;
                }
                v.remove(&index, &[base + 1, base + 2]);
            }
        });

        let mut next_hash = 500_000u64;
        for round in 0..ROUNDS {
            assert!(wait_phase(round * 4 + 1), "splitter stopped early");
            let [a, b, c] = [0, 1, 2].map(|j| content(894, round * 3 + j));
            let [h1, h2, h3, h4, h5, h6] = [0, 1, 2, 3, 4, 5].map(|k| next_hash + k);
            next_hash += 6;
            w.store(&index, None, &[(h1, a), (h2, b), (h3, c)])
                .expect("w initial chain");
            w.map = ChainBlockMap::default();
            w.store(&index, None, &[(h1, a), (h2, b)])
                .expect("w partial replay");
            assert_eq!(w.map.first_name_count(), 2);

            phase.store(round * 4 + 2, Ordering::Release);
            w.store(&index, None, &[(h4, a), (h5, b), (h6, c)])
                .expect("w full replay during split");

            assert!(wait_phase(round * 4 + 3), "splitter stopped mid-round");
            w.check_first_names(&index);
            assert!(w.twin(h4).is_some());
            assert!(w.twin(h5).is_some());
            assert!(w.twin(h6).is_none());
            w.remove(&index, &[h6, h2, h1]);
            assert_eq!(index.worker_block_count(w.id), 0);
            phase.store(round * 4 + 4, Ordering::Release);
            assert!(!splitter.is_finished() || round + 1 == ROUNDS);
        }
        done.store(true, Ordering::Relaxed);
    });
    assert!(
        index.stats().splits_by_hole >= ROUNDS,
        "test must trigger split_locked via SplitCause::Hole on every round: got {}",
        index.stats().splits_by_hole
    );
}

#[test]
fn interleaved_evictions_and_restores_bound_stale_twins_over_5000_cycles() {
    let index = ChainIndex::with_max_workers(8);
    let [a, b] = [content(895, 0), content(895, 1)];
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, a), (2, b)]).expect("A, B");
    let mut next = 10u64;
    for cycle in 0..5_000usize {
        let [t1, t2, c_hash] = [next, next + 1, next + 2];
        next += 3;
        w.store(&index, Some(1), &[(t1, b)]).expect("B twin 1");
        w.store(&index, Some(1), &[(t2, b)]).expect("B twin 2");
        w.remove(&index, &[2]);
        w.store(&index, Some(1), &[(2, b)]).expect("restore B");
        let c = content(896, cycle);
        w.store(&index, None, &[(c_hash, c)]).expect("unrelated C");
        w.remove(&index, &[c_hash]);
    }
    assert_eq!(index.worker_block_count(w.id), 2);
    assert!(
        w.map.len() <= 130,
        "stale B twins accumulated across interleaved C evictions: map.len() = {}",
        w.map.len()
    );
    w.check_first_names(&index);
}

#[test]
fn reborn_holding_lifetime_handles_splits_new_twins_unaffected_blocks_and_moves() {
    let index = ChainIndex::with_max_workers(8);
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| content(897, i));
    let mut v = Named::new(&index, "v");
    let mut w = Named::new(&index, "w");

    // Case 1 & 3 & 4: split BEFORE re-store, unaffected A twin, new twin born AFTER re-store.
    // Because only `insert_run` writes `reborn`, `twin_is_live` genuinely hops `(R1, 2) -> (R2, 0)`.
    v.store(&index, None, &[(1, a), (2, b), (3, c)]).expect("v");
    w.store(&index, None, &[(1, a), (2, b), (3, c)]).expect("w");
    w.store(&index, None, &[(10, a)]).expect("live twin on A");
    w.store(&index, Some(2), &[(30, c)]).expect("t1 on C");
    w.remove(&index, &[3]);
    v.remove(&index, &[2]); // SplitCause::Hole forwards C before w re-stores C.
    w.store(&index, Some(2), &[(3, c)]).expect("re-store C");
    w.store(&index, Some(2), &[(31, c)])
        .expect("t2 born after re-store");
    w.map
        .retain_twins(|t, r| index.twin_is_live(w.id, t, Some(r)));
    assert!(
        w.twin(30).is_none(),
        "pre-restore twin across split dropped"
    );
    assert!(w.twin(31).is_some(), "post-restore twin survives");
    assert!(w.twin(10).is_some(), "unaffected A twin survives");

    // Case 1b: v splits BEFORE twin `32` is born at post-split `(R2, 0)` while w's first name is
    // still at pre-split `(R1, 2)`, then w removes and re-stores C at `(R2, 0)`.
    let [a2, b2, c2] = [0, 1, 2].map(|i| content(902, i));
    v.store(&index, None, &[(301, a2), (302, b2), (303, c2)])
        .expect("v1b");
    w.store(&index, None, &[(301, a2), (302, b2), (303, c2)])
        .expect("w1b");
    let pre_split_c = w.map.get(SequenceHash(303)).expect("pre-split c");
    v.remove(&index, &[302]); // SplitCause::Hole forwards c2 to new suffix run R2.
    w.store(&index, Some(302), &[(332, c2)])
        .expect("twin 332 born at post-split (R2, 0)");
    let (twin_place, _) = w.twin(332).expect("twin 332");
    assert_ne!(twin_place, pre_split_c);
    w.remove(&index, &[303]);
    w.store(&index, Some(302), &[(303, c2)])
        .expect("re-store c2 at (R2, 0)");
    w.map
        .retain_twins(|t, r| index.twin_is_live(w.id, t, Some(r)));
    assert!(
        w.twin(332).is_none(),
        "post-split twin must be dropped after first name is removed and re-stored"
    );

    // Case 2: split AFTER re-store still drops pre-restore twin walking through old_at.
    let [e, f, g] = [0, 1, 2].map(|i| content(898, i));
    v.store(&index, None, &[(101, e), (102, f), (103, g)])
        .expect("v2");
    w.store(&index, None, &[(101, e), (102, f), (103, g)])
        .expect("w2");
    w.store(&index, Some(102), &[(130, g)]).expect("g twin");
    w.remove(&index, &[103]);
    w.store(&index, Some(102), &[(103, g)]).expect("re-store g");
    v.remove(&index, &[102]); // Split AFTER re-store.
    w.map
        .retain_twins(|t, r| index.twin_is_live(w.id, t, Some(r)));
    assert!(
        w.twin(130).is_none(),
        "pre-restore twin dropped when split occurs after re-store"
    );

    // Case 6: moving a stale twin of a removed-then-restored block before a sweep does NOT count
    // in `moved_hashes` (both across batches and within the same batch that re-stores the block).
    w.store(&index, Some(102), &[(131, g)]).expect("stale twin");
    w.remove(&index, &[103]);
    w.store(&index, Some(102), &[(103, g)])
        .expect("re-store g 2");
    let before_moves = index.stats().moved_hashes;
    w.store(&index, None, &[(131, d)])
        .expect("move stale twin to D");
    assert_eq!(
        index.stats().moved_hashes,
        before_moves,
        "stale twin of removed-then-restored block must not count as a live moved_hash"
    );

    // Case 6b: same-batch move of stale twin 132 from removed block onto held prefix while the
    // batch's unheld tail re-stores that same block must NOT count in `moved_hashes`.
    let [u, vv] = [content(903, 0), content(903, 1)];
    v.store(&index, None, &[(401, u), (402, vv)]).expect("v uv");
    w.store(&index, None, &[(401, u), (402, vv)]).expect("w uv");
    w.store(&index, Some(401), &[(420, vv)])
        .expect("twin 420 on vv");
    w.remove(&index, &[402]);
    let before_same_batch = index.stats().moved_hashes;
    w.store(&index, None, &[(420, u), (402, vv)])
        .expect("move stale twin 420 onto held u while tail re-stores vv");
    assert_eq!(
        index.stats().moved_hashes,
        before_same_batch,
        "stale twin moved in the same batch that re-stores its old block must not count in moved_hashes"
    );

    // Exact holding boundary (`offset == held`) with no `reborn` map must return false (`<`, not `<=`).
    let [p, q] = [content(901, 0), content(901, 1)];
    v.store(&index, None, &[(201, p), (202, q)]).expect("v pq");
    w.store(&index, None, &[(201, p)])
        .expect("w holds offset 0 only");
    let p_ref = w.map.get(SequenceHash(201)).expect("p ref");
    let p_gen = index.slab.run(p_ref.run).generation();
    assert!(index.twin_is_live(w.id, (p_ref, p_gen, 0), None));
    assert!(!index.twin_is_live(
        w.id,
        (
            BlockRef {
                run: p_ref.run,
                offset: p_ref.offset + 1,
            },
            p_gen,
            0,
        ),
        None,
    ));

    // Case 7: store-side bound prevents unbounded `reborn` growth with 0 evictions.
    for i in 0..300usize {
        w.store(&index, None, &[(10_000 + i as u64, content(899, i))])
            .expect("fresh root");
    }
    assert!(w.twin(10).is_some(), "live twin on A survives store sweeps");
    assert!(
        w.map.reborn().is_some_and(|r| r.len() < 200),
        "reborn map stays strictly below 200 across 300 store-only roots (proving store-side sweeps fired)"
    );
    w.check_first_names(&index);
}

#[test]
fn intra_span_twin_move_increments_moved_hashes_without_evicting_blocks() {
    let index = ChainIndex::with_max_workers(8);
    let [x, y] = [content(900, 0), content(900, 1)];
    let mut w = Named::new(&index, "w");
    w.store(&index, None, &[(1, x), (2, y)]).expect("X, Y");
    w.store(&index, None, &[(3, x)]).expect("twin 3 on X");
    assert_eq!(index.stats().moved_hashes, 0);

    w.store(&index, None, &[(3, x), (3, y)])
        .expect("intra-span move of twin 3 from X to Y");
    assert_eq!(index.stats().moved_hashes, 1);
    assert_eq!(index.worker_block_count(w.id), 2);
    assert_eq!(scores(&index, &[x, y]), vec![(w.id, 2)]);
    assert_eq!(w.twin(3).map(|(at, _)| at), w.map.get(SequenceHash(2)));
    w.check_first_names(&index);
}

#[test]
fn reused_slab_id_into_split_suffix_keeps_live_twin_and_moved_hashes() {
    // Part A: single-worker slab reuse into split suffix (`retain_twins` + `parent` + `moved_hashes`).
    {
        let index = ChainIndex::with_max_workers(8);
        let [a, b, z, c, d] = [0, 1, 2, 3, 4].map(|i| content(910, i));
        let mut w = Named::new(&index, "w");
        w.store(&index, None, &[(1, a), (2, b)])
            .expect("R1: [a, b]");
        w.store(&index, Some(1), &[(12, b)]).expect("live twin 12");
        w.store(&index, Some(1), &[(13, b)]).expect("live twin 13");
        w.store(&index, None, &[(99, z)]).expect("R2: [z] at gen 0");
        let r2 = w.map.get(SequenceHash(99)).expect("r2").run;
        w.remove(&index, &[99]); // R2 dies -> slab.free.push(R2)
        w.remove(&index, &[1]); // splits R1 at 1 -> pops R2 (gen 1) as suffix for B
        let (resolved, _) = index
            .resolve(w.map.get(SequenceHash(2)).expect("b"))
            .expect("resolved b");
        assert_eq!(resolved, BlockRef { run: r2, offset: 0 });

        // Moving live twin 13 BEFORE sweep must increment `moved_hashes`.
        let moves_before = index.stats().moved_hashes;
        w.store(&index, None, &[(13, d)])
            .expect("move live twin 13");
        assert_eq!(
            index.stats().moved_hashes,
            moves_before + 1,
            "live twin on reused suffix id must count in moved_hashes before sweep"
        );

        // Sweeping must keep live twin 12 and allow storing under it as parent.
        w.map
            .retain_twins(|t, r| index.twin_is_live(w.id, t, Some(r)));
        assert!(
            w.twin(12).is_some(),
            "live twin 12 must survive sweep after slab id reuse into split suffix"
        );
        w.store(&index, Some(12), &[(5, c)])
            .expect("live twin 12 must remain usable as parent");
        w.check_first_names(&index);
    }

    // Part B: cross-worker `SplitCause::Hole` reuses slab id + automatic `trim_twins` sweep.
    {
        let index = ChainIndex::with_max_workers(8);
        let [a, b, c, z, child] = [0, 1, 2, 3, 4].map(|i| content(911, i));
        let mut v = Named::new(&index, "v");
        let mut w = Named::new(&index, "w");
        v.store(&index, None, &[(1, a), (2, b), (3, c)]).expect("v");
        w.store(&index, None, &[(1, a), (2, b), (3, c)]).expect("w");
        w.store(&index, Some(2), &[(30, c)]).expect("live twin 30");
        w.store(&index, None, &[(99, z)]).expect("R2: [z] at gen 0");
        let r2 = w.map.get(SequenceHash(99)).expect("r2").run;
        w.remove(&index, &[99]); // R2 dies -> slab.free
        v.remove(&index, &[2]); // SplitCause::Hole pops R2 (gen 1) as suffix for C
        let (resolved, _) = index
            .resolve(w.map.get(SequenceHash(3)).expect("c"))
            .expect("resolved c");
        assert_eq!(resolved, BlockRef { run: r2, offset: 0 });

        // Drive automatic `trim_twins` via 64 unrelated evictions.
        for i in 0..64usize {
            let h = 1000 + i as u64;
            let blk = content(912, i);
            w.store(&index, None, &[(h, blk)]).expect("tmp");
            w.remove(&index, &[h]);
        }
        assert!(
            w.twin(30).is_some(),
            "live twin 30 must survive automatic trim_twins across cross-worker split suffix reuse"
        );
        w.store(&index, Some(30), &[(50, child)])
            .expect("live twin 30 usable as parent after automatic sweep");
        w.check_first_names(&index);
    }
}
