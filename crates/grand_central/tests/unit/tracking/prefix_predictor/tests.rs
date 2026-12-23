use std::collections::{BTreeSet, HashMap};

use super::*;

const SEED: u64 = 7;

fn worker(id: u64) -> WorkerId {
    WorkerId(id)
}

fn request(head: &[u64], tail: &[u64]) -> Vec<u64> {
    [head, tail].concat()
}

thread_local! {
    static TICK: std::cell::Cell<u16> = const { std::cell::Cell::new(0) };
    static REPLAY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REPLAY_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REPLAY_MAX_WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WALK_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn note_walk_steps(steps: usize) {
    WALK_STEPS.with(|s| s.set(s.get() + steps));
}

pub(crate) fn reset_walk_steps() {
    WALK_STEPS.with(|s| s.set(0));
}

pub(crate) fn walk_steps() -> usize {
    WALK_STEPS.with(std::cell::Cell::get)
}

pub(crate) fn note_replay_window(built: bool, work: usize) {
    REPLAY_CALLS.with(|c| c.set(c.get() + 1));
    if built {
        REPLAY_BUILT.with(|c| c.set(c.get() + 1));
    }
    REPLAY_MAX_WORK.with(|m| m.set(m.get().max(work)));
}

pub(crate) fn reset_replay_window_stats() {
    REPLAY_CALLS.with(|c| c.set(0));
    REPLAY_BUILT.with(|c| c.set(0));
    REPLAY_MAX_WORK.with(|m| m.set(0));
}

pub(crate) fn replay_window_stats() -> (usize, usize, usize) {
    (
        REPLAY_CALLS.with(std::cell::Cell::get),
        REPLAY_BUILT.with(std::cell::Cell::get),
        REPLAY_MAX_WORK.with(std::cell::Cell::get),
    )
}

/// Advance one tick per write so the fixtures preserve recency order.
trait ByRequest {
    fn deepest_by(&self, seed: u64, hashes: &[u64]) -> DeepestPrefix<'_>;
    fn sent_by(&mut self, seed: u64, hashes: &[u64], worker: WorkerId);
}

impl ByRequest for PrefixPredictor {
    fn deepest_by(&self, seed: u64, hashes: &[u64]) -> DeepestPrefix<'_> {
        self.deepest(&keys(seed, hashes))
    }

    fn sent_by(&mut self, seed: u64, hashes: &[u64], worker: WorkerId) {
        let tick = TICK.get().wrapping_add(1);
        TICK.set(tick);
        self.record(&keys(seed, hashes), worker, tick);
    }
}

fn keys(seed: u64, hashes: &[u64]) -> Vec<u64> {
    let mut keys = Vec::new();
    PrefixPredictor::fold_into(&mut keys, seed, hashes);
    keys
}

fn read(predictor: &PrefixPredictor, hashes: &[u64]) -> (u32, Vec<u64>) {
    let found = predictor.deepest_by(SEED, hashes);
    let mut holders: Vec<u64> = found.holders().map(|worker| worker.0).collect();
    holders.sort_unstable();
    (found.blocks(), holders)
}

impl PrefixPredictor {
    fn check(&self) {
        let mut followers: HashMap<u32, u32> = HashMap::new();
        let (mut placements, mut blocks, mut listed) = (0, 0, 0);
        for at in 0..self.span {
            let block = self.block(at);
            if block.after == FREE {
                assert_eq!((block.older, block.newer), (UNLISTED, UNLISTED), "{at}");
                continue;
            }
            blocks += 1;
            listed += usize::from(block.older != UNLISTED);
            assert_eq!(self.find(block.key), Some(at), "{at}");
            if block.group != NONE {
                assert_eq!(block.lone, NOBODY, "{at}");
                assert!(self.groups[block.group as usize].len() >= 2, "{at}");
            }
            let holders = self.holders(block);
            placements += holders.iter().filter(|&&place| place != NOBODY).count();
            if block.after == 0 {
                assert_ne!(block.older, UNLISTED, "an end off the list: {at}");
            }
            if block.before != NONE {
                let before = self.block(block.before);
                assert_ne!(before.after, FREE, "{at}");
                *followers.entry(block.before).or_default() += 1;
                for &place in holders {
                    if place != NOBODY && self.is_live(place) {
                        assert!(self.holders(before).contains(&place), "{at}");
                    }
                }
            }
        }
        for at in 0..self.span {
            let block = self.block(at);
            if block.after != FREE {
                assert_eq!(
                    block.after,
                    followers.get(&at).copied().unwrap_or(0),
                    "{at}"
                );
            }
        }
        assert_eq!((placements, blocks), (self.placements, self.blocks));
        assert_eq!(self.maps.iter().map(|map| map.len()).sum::<usize>(), blocks);
        let (mut at, mut older, mut walked) = (self.oldest, NONE, 0);
        while at != NONE {
            let block = self.block(at);
            assert_ne!(block.after, FREE, "{at}");
            assert!(!block.waits(), "a block that waits among the ends: {at}");
            assert_eq!(block.older, older, "{at}");
            (older, at, walked) = (at, block.newer, walked + 1);
        }
        assert_eq!(older, self.newest);
        let (mut at, mut older) = (self.waiting, NONE);
        while at != NONE {
            let block = self.block(at);
            assert!(block.waits(), "an end among the blocks that wait: {at}");
            assert_eq!(block.older, older, "{at}");
            (older, at, walked) = (at, block.newer, walked + 1);
        }
        assert_eq!(walked, listed);
    }
}

#[test]
fn a_request_sent_before_reads_whole_and_adds_nothing() {
    let mut predictor = PrefixPredictor::new(1_000);
    let hashes = [11, 12, 13, 14];
    assert_eq!(read(&predictor, &hashes), (0, vec![]));
    predictor.sent_by(SEED, &hashes, worker(1));
    assert_eq!(read(&predictor, &hashes), (4, vec![1]));
    assert_eq!((predictor.len(), predictor.blocks()), (4, 4));
    predictor.sent_by(SEED, &hashes, worker(1));
    assert_eq!(
        (predictor.len(), predictor.blocks(), predictor.dropped()),
        (4, 4, 0)
    );
    predictor.sent_by(SEED, &[], worker(1));
    assert_eq!(read(&predictor, &[]), (0, vec![]));
    predictor.check();
}

#[test]
fn a_request_grown_by_a_turn_reads_its_old_depth_and_adds_its_new_blocks() {
    let mut predictor = PrefixPredictor::new(1_000);
    let turn = [11, 12, 13, 14];
    let next = [11, 12, 13, 14, 15, 16];
    predictor.sent_by(SEED, &turn, worker(1));
    assert_eq!(read(&predictor, &next), (4, vec![1]));
    predictor.sent_by(SEED, &next, worker(1));
    assert_eq!(read(&predictor, &next), (6, vec![1]));
    assert_eq!((predictor.len(), predictor.blocks()), (6, 6));
    assert_eq!(read(&predictor, &turn), (4, vec![1]));
    assert_eq!(read(&predictor, &[11, 12, 99, 14]), (2, vec![1]));
    assert_eq!(read(&predictor, &[99, 12, 13, 14]), (0, vec![]));
    assert_eq!(read(&predictor, &[12, 11]), (0, vec![]));
    predictor.check();
}

#[test]
fn the_deepest_group_alone_is_read() {
    let mut predictor = PrefixPredictor::new(1_000);
    let long: Vec<u64> = (1..=10).collect();
    predictor.sent_by(SEED, &long, worker(1));
    predictor.sent_by(SEED, &long[..5], worker(2));
    assert_eq!(read(&predictor, &long), (10, vec![1]));
    assert_eq!(read(&predictor, &long[..5]), (5, vec![1, 2]));
    assert_eq!(
        read(&predictor, &request(&long[..5], &[77])),
        (5, vec![1, 2])
    );
    assert_eq!(read(&predictor, &request(&long[..7], &[77])), (7, vec![1]));
    assert_eq!((predictor.len(), predictor.blocks()), (15, 10));
    predictor.check();
}

#[test]
fn a_worker_is_added_past_what_it_was_sent_alone() {
    let mut predictor = PrefixPredictor::new(1_000);
    let long: Vec<u64> = (1..=10).collect();
    predictor.sent_by(SEED, &long, worker(1));
    predictor.sent_by(SEED, &long[..3], worker(2));
    assert_eq!((predictor.len(), predictor.blocks()), (13, 10));
    predictor.sent_by(SEED, &long[..8], worker(2));
    assert_eq!((predictor.len(), predictor.blocks()), (18, 10));
    let longer = request(&long, &[11, 12]);
    predictor.sent_by(SEED, &longer, worker(2));
    assert_eq!((predictor.len(), predictor.blocks()), (22, 12));
    assert_eq!(read(&predictor, &longer), (12, vec![2]));
    assert_eq!(read(&predictor, &long), (10, vec![1, 2]));
    predictor.check();
}

#[test]
fn a_namespace_keeps_the_same_blocks_apart() {
    let mut predictor = PrefixPredictor::new(1_000);
    let hashes = [11, 12, 13, 14];
    predictor.sent_by(1, &hashes, worker(1));
    assert_eq!(predictor.deepest_by(2, &hashes).blocks(), 0);
    assert_eq!(predictor.deepest_by(1, &hashes).blocks(), 4);
    predictor.sent_by(2, &hashes, worker(2));
    assert_eq!(predictor.blocks(), 8);
    let of_two: Vec<u64> = predictor
        .deepest_by(2, &hashes)
        .holders()
        .map(|w| w.0)
        .collect();
    assert_eq!(of_two, [2]);
    predictor.check();
}

fn three_paths(bound: usize) -> (PrefixPredictor, [Vec<u64>; 3]) {
    let mut predictor = PrefixPredictor::new(bound);
    let paths = [31, 41, 51].map(|tail| vec![1, 2, tail, tail + 1, tail + 2]);
    for path in &paths {
        predictor.sent_by(SEED, path, worker(1));
    }
    assert_eq!((predictor.len(), predictor.dropped()), (11, 0));
    (predictor, paths)
}

#[test]
fn the_oldest_path_leaves_first_from_its_deep_end() {
    let (mut predictor, [first, second, third]) = three_paths(11);
    let fourth = [1, 2, 61, 62, 63];
    predictor.sent_by(SEED, &fourth, worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (11, 0));
    assert_eq!(read(&predictor, &first), (2, vec![1]));
    for path in [&second[..], &third[..], &fourth[..]] {
        assert_eq!(read(&predictor, path), (5, vec![1]), "{path:?}");
    }
    predictor.sent_by(SEED, &[1, 2, 71], worker(1));
    assert_eq!(read(&predictor, &second), (4, vec![1]));
    assert_eq!(read(&predictor, &third), (5, vec![1]));
    assert_eq!(predictor.len(), 11);
    predictor.check();
}

#[test]
fn a_path_sent_again_is_the_newest() {
    let (mut predictor, [first, second, third]) = three_paths(11);
    predictor.sent_by(SEED, &first, worker(1));
    predictor.sent_by(SEED, &[1, 2, 61, 62, 63], worker(1));
    assert_eq!(read(&predictor, &first), (5, vec![1]));
    assert_eq!(read(&predictor, &second), (2, vec![1]));
    assert_eq!(read(&predictor, &third), (5, vec![1]));
    predictor.check();
}

#[test]
fn a_block_a_later_request_ended_at_outlives_the_older_paths_behind_it() {
    let mut predictor = PrefixPredictor::new(6);
    let (first, second) = ([1, 2, 31, 32], [1, 2, 41, 42]);
    predictor.sent_by(SEED, &first, worker(1));
    predictor.sent_by(SEED, &second, worker(1));
    predictor.sent_by(SEED, &[1, 2], worker(1));
    assert_eq!(predictor.len(), 6);
    let apart = [91, 92, 93, 94];
    predictor.sent_by(SEED, &apart, worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (6, 0));
    assert_eq!(read(&predictor, &first), (2, vec![1]));
    assert_eq!(read(&predictor, &second), (2, vec![1]));
    assert_eq!(read(&predictor, &apart), (4, vec![1]));
    predictor.sent_by(SEED, &[81], worker(1));
    assert_eq!(read(&predictor, &[1, 2]), (1, vec![1]));
    assert_eq!(read(&predictor, &apart), (4, vec![1]));
    predictor.check();
}

#[test]
fn a_write_past_the_bound_is_cut_at_its_deep_end_and_counted() {
    let mut predictor = PrefixPredictor::new(3);
    let hashes = [11, 12, 13, 14, 15];
    predictor.sent_by(SEED, &hashes, worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (3, 2));
    assert_eq!(read(&predictor, &hashes), (3, vec![1]));
    predictor.sent_by(SEED, &hashes, worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (3, 4));
    assert_eq!(read(&predictor, &hashes), (3, vec![1]));
    predictor.check();

    let mut none = PrefixPredictor::new(0);
    none.sent_by(SEED, &hashes, worker(1));
    assert_eq!((none.len(), none.blocks(), none.dropped()), (0, 0, 5));
    none.check();
}

#[test]
fn a_request_takes_room_from_older_paths_and_never_from_itself() {
    let mut predictor = PrefixPredictor::new(6);
    let (old, turn) = ([9, 8], [1, 2, 3, 4]);
    predictor.sent_by(SEED, &turn, worker(1));
    predictor.sent_by(SEED, &old, worker(1));
    let next = [1, 2, 3, 4, 5, 6];
    predictor.sent_by(SEED, &next, worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (6, 0));
    assert_eq!(read(&predictor, &next), (6, vec![1]));
    assert_eq!(read(&predictor, &old), (0, vec![]));
    predictor.sent_by(SEED, &request(&next, &[7, 8]), worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (6, 2));
    assert_eq!(read(&predictor, &request(&next, &[7, 8])), (6, vec![1]));
    predictor.check();
}

#[test]
fn a_worker_that_left_is_not_read_and_a_shallower_holder_is() {
    let mut predictor = PrefixPredictor::new(1_000);
    let long: Vec<u64> = (1..=10).collect();
    predictor.sent_by(SEED, &long, worker(1));
    predictor.sent_by(SEED, &long[..5], worker(2));
    predictor.forget(worker(1));
    predictor.forget(worker(9));
    assert_eq!(read(&predictor, &long), (5, vec![2]));
    assert_eq!((predictor.len(), predictor.blocks()), (15, 10));
    predictor.check();
    // Until a whole pass has run, its place is no other worker's: a new worker is not read as sent
    // what the worker that left was.
    predictor.sent_by(SEED, &[60], worker(4));
    assert_eq!(read(&predictor, &long), (5, vec![2]));
    predictor.forget(worker(4));
    assert_eq!(predictor.sweep(4), 4);
    assert_eq!(read(&predictor, &long), (5, vec![2]));
    // Five visits, five evictions, then eleven visits for the worker removed mid-pass.
    assert_eq!(predictor.sweep(usize::MAX), 5 + 5 + 11);
    assert_eq!((predictor.len(), predictor.blocks()), (5, 5));
    assert_eq!(predictor.sweep(usize::MAX), 0);
    predictor.check();
    predictor.sent_by(SEED, &[50, 51], worker(3));
    predictor.sent_by(SEED, &[52], worker(5));
    assert_eq!(
        (predictor.places[&worker(3)], predictor.places[&worker(5)]),
        (2, 0)
    );
    assert_eq!(read(&predictor, &long), (5, vec![2]));
    assert_eq!(read(&predictor, &[50, 51]), (2, vec![3]));
    predictor.check();
}

#[test]
fn a_worker_back_under_its_old_id_starts_with_nothing() {
    let mut predictor = PrefixPredictor::new(1_000);
    let long: Vec<u64> = (1..=10).collect();
    predictor.sent_by(SEED, &long, worker(1));
    predictor.forget(worker(1));
    predictor.sent_by(SEED, &long[..2], worker(1));
    assert_eq!(read(&predictor, &long), (2, vec![1]));
    predictor.check();
    predictor.sweep(usize::MAX);
    assert_eq!((predictor.len(), predictor.blocks()), (2, 2));
    assert_eq!(read(&predictor, &long), (2, vec![1]));
    predictor.check();
}

#[test]
fn a_block_holds_as_many_workers_as_were_sent_it() {
    let mut predictor = PrefixPredictor::new(1_000);
    let head = [1, 2, 3];
    for id in 1..=6 {
        predictor.sent_by(SEED, &head, worker(id));
    }
    assert_eq!(read(&predictor, &head), (3, vec![1, 2, 3, 4, 5, 6]));
    assert_eq!((predictor.len(), predictor.blocks()), (18, 3));
    predictor.forget(worker(2));
    predictor.forget(worker(5));
    assert_eq!(read(&predictor, &head), (3, vec![1, 3, 4, 6]));
    predictor.sweep(usize::MAX);
    assert_eq!((predictor.len(), predictor.blocks()), (12, 3));
    predictor.check();
    for id in [1, 3, 4, 6] {
        predictor.forget(worker(id));
    }
    assert_eq!(read(&predictor, &head), (0, vec![]));
    predictor.sweep(usize::MAX);
    assert_eq!((predictor.len(), predictor.blocks()), (0, 0));
    predictor.check();
    for id in 11..=13 {
        predictor.sent_by(SEED, &head, worker(id));
    }
    assert_eq!(read(&predictor, &head), (3, vec![11, 12, 13]));
    assert_eq!((predictor.span, predictor.groups.len()), (3, 3));
    assert!(predictor.workers.len() <= 6);
    predictor.check();
}

#[test]
fn a_lowered_bound_is_met_by_the_sweep_a_bounded_count_a_call() {
    let mut predictor = PrefixPredictor::new(1_000);
    let paths: Vec<Vec<u64>> = (1..=5u64)
        .map(|path| (0..4).map(|block| path * 10 + block).collect())
        .collect();
    for path in &paths {
        predictor.sent_by(SEED, path, worker(1));
    }
    predictor.set_bound(8);
    assert_eq!((predictor.bound(), predictor.len()), (8, 20));
    assert_eq!(predictor.sweep(3), 3);
    assert_eq!(predictor.len(), 17);
    assert_eq!(predictor.sweep(100), 9);
    assert_eq!(predictor.len(), 8);
    for (place, path) in paths.iter().enumerate() {
        let kept = if place < 3 { (0, vec![]) } else { (4, vec![1]) };
        assert_eq!(read(&predictor, path), kept, "{path:?}");
    }
    predictor.check();
}

#[test]
fn a_worker_past_the_places_a_block_can_name_is_dropped_and_counted() {
    let mut predictor = PrefixPredictor::new(usize::MAX);
    let most = u64::from(NOBODY);
    for id in 0..most {
        predictor.sent_by(SEED, &[id], worker(id));
    }
    assert_eq!((predictor.len() as u64, predictor.dropped()), (most, 0));
    predictor.sent_by(SEED, &[most, most], worker(most));
    assert_eq!((predictor.len() as u64, predictor.dropped()), (most, 2));
    assert_eq!(read(&predictor, &[most, most]), (0, vec![]));
    predictor.forget(worker(0));
    predictor.sweep(usize::MAX);
    predictor.sent_by(SEED, &[most, most], worker(most));
    assert_eq!(read(&predictor, &[most, most]), (2, vec![most]));
}

#[test]
fn a_block_that_gains_a_follower_is_an_end_no_longer() {
    let mut predictor = PrefixPredictor::new(1_000);
    let path: Vec<u64> = (1..=6).collect();
    for turn in [2, 4, 6] {
        predictor.sent_by(SEED, &path[..turn], worker(1));
    }
    predictor.set_bound(0);
    assert_eq!(predictor.sweep(usize::MAX), 6);
    assert_eq!((predictor.len(), predictor.blocks()), (0, 0));
    predictor.check();
}

#[test]
fn a_block_no_worker_is_left_of_stays_while_a_write_stands_on_it() {
    let mut predictor = PrefixPredictor::new(1_000);
    predictor.sent_by(SEED, &[1, 2, 3], worker(1));
    predictor.sent_by(SEED, &[1, 2, 3, 4], worker(1));
    predictor.sent_by(SEED, &[1, 2], worker(2));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(3), 3);
    assert_eq!((predictor.len(), predictor.blocks()), (3, 4));
    predictor.set_bound(3);
    predictor.sent_by(SEED, &[1, 2, 3, 5, 6], worker(2));
    assert_eq!((predictor.len(), predictor.dropped()), (3, 2));
    assert_eq!(read(&predictor, &[1, 2, 3, 5, 6]), (3, vec![2]));
    predictor.check();
}

#[test]
fn a_write_takes_a_bounded_count_of_steps_at_the_old_end() {
    let mut predictor = PrefixPredictor::new(11);
    let path: Vec<u64> = (1..=11).collect();
    predictor.sent_by(SEED, &path, worker(1));
    for blocks in 1..=10 {
        predictor.sent_by(SEED, &path[..blocks], worker(1));
    }
    predictor.sent_by(SEED, &path, worker(1));
    // A write of one block takes ten steps and no more: each passes one of the ten over, none makes
    // room, and the block is dropped.
    predictor.sent_by(SEED, &[99], worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (11, 1));
    assert_eq!(read(&predictor, &[99]), (0, vec![]));
    assert_eq!(predictor.oldest, 10, "the path's end, its eleventh entry");
    predictor.sent_by(SEED, &[98], worker(1));
    assert_eq!((predictor.len(), predictor.dropped()), (11, 1));
    assert_eq!(read(&predictor, &[98]), (1, vec![1]));
    assert_eq!(read(&predictor, &path), (10, vec![1]));
    predictor.check();
}

#[test]
fn a_path_no_worker_is_left_of_leaves_a_block_a_step_of_the_sweep() {
    let mut predictor = PrefixPredictor::new(1_000);
    let path: Vec<u64> = (1..=40).collect();
    predictor.sent_by(SEED, &path, worker(1));
    predictor.forget(worker(1));
    // The pass empties the 39 blocks ahead of the last, an entry a step; at the last block four
    // steps are left, so four blocks leave from the deep end.
    assert_eq!(predictor.sweep(43), 43);
    assert_eq!((predictor.len(), predictor.blocks()), (0, 36));
    predictor.check();
    let mut calls = 0;
    while predictor.blocks() != 0 {
        let held = predictor.blocks();
        let steps = predictor.sweep(8);
        assert_ne!(steps, 0, "the rest of the path waits");
        assert_eq!(held - predictor.blocks(), steps);
        predictor.check();
        calls += 1;
    }
    assert_eq!(calls, 5);
    assert_eq!(predictor.sweep(usize::MAX), 0);
}

#[test]
fn a_writes_room_takes_out_as_many_blocks_as_it_has_steps() {
    let mut predictor = PrefixPredictor::new(1_000);
    let path: Vec<u64> = (1..=40).collect();
    predictor.sent_by(SEED, &path, worker(1));
    predictor.sent_by(SEED, &[900], worker(2));
    predictor.sent_by(SEED, &[902], worker(2));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(39), 39);
    assert_eq!((predictor.len(), predictor.blocks()), (3, 42));
    predictor.set_bound(2);
    predictor.sent_by(SEED, &[901], worker(2));
    assert_eq!((predictor.len(), predictor.blocks()), (2, 32));
    assert_eq!(predictor.dropped(), 1);
    assert_eq!(read(&predictor, &[901]), (0, vec![]));
    assert_eq!(read(&predictor, &[900]), (1, vec![2]));
    predictor.check();
    // The sweep takes the 30 path blocks left, then ends the pass over its last three entries.
    assert_eq!(predictor.sweep(usize::MAX), 30 + 3);
    assert_eq!((predictor.len(), predictor.blocks()), (2, 2));
    predictor.check();
}

#[test]
fn a_block_no_worker_is_left_of_leaves_though_a_request_ended_there() {
    let mut predictor = PrefixPredictor::new(1_000);
    predictor.sent_by(SEED, &[1, 2, 3], worker(1));
    predictor.sent_by(SEED, &[7], worker(2));
    predictor.sent_by(SEED, &[1, 2], worker(1));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(usize::MAX), 3 + 2 + 1);
    assert_eq!((predictor.len(), predictor.blocks()), (1, 1));
    assert_eq!(read(&predictor, &[1, 2, 3]), (0, vec![]));
    assert_eq!(read(&predictor, &[7]), (1, vec![2]));
    predictor.check();
}

#[test]
fn a_write_on_a_block_no_worker_is_left_of_still_takes_older_paths_for_room() {
    let mut predictor = PrefixPredictor::new(1_000);
    predictor.sent_by(SEED, &[1, 2, 3], worker(1));
    predictor.sent_by(SEED, &[1, 2, 3, 4], worker(1));
    predictor.sent_by(SEED, &[8], worker(2));
    predictor.sent_by(SEED, &[9], worker(2));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(3), 3);
    assert_eq!((predictor.len(), predictor.blocks()), (3, 6));
    predictor.set_bound(3);
    predictor.sent_by(SEED, &[1, 2, 3, 6, 7], worker(2));
    assert_eq!(
        (predictor.len(), predictor.blocks(), predictor.dropped()),
        (3, 3, 2)
    );
    assert_eq!(read(&predictor, &[1, 2, 3, 6, 7]), (3, vec![2]));
    assert_eq!(read(&predictor, &[8]), (0, vec![]));
    predictor.check();
}

#[test]
fn a_list_of_workers_keeps_no_room_for_the_workers_that_left() {
    let room =
        |predictor: &PrefixPredictor| -> usize { predictor.groups.iter().map(Vec::capacity).sum() };
    let mut predictor = PrefixPredictor::new(10_000);
    for round in 0..20u64 {
        predictor.sent_by(SEED, &[1_000 + round], worker(1));
        for id in 0..39 {
            predictor.sent_by(SEED, &[1_000 + round], worker(100 + round * 39 + id));
        }
        for id in 0..39 {
            predictor.forget(worker(100 + round * 39 + id));
        }
        predictor.sweep(usize::MAX);
    }
    assert_eq!((predictor.len(), predictor.blocks()), (20, 20));
    assert!(room(&predictor) <= POOLED, "{} places", room(&predictor));
    assert_eq!(read(&predictor, &[1_010]), (1, vec![1]));
    predictor.check();
    predictor.sent_by(SEED, &[2_000], worker(1));
    predictor.sent_by(SEED, &[2_000], worker(2));
    for id in 0..38 {
        predictor.sent_by(SEED, &[2_000], worker(5_000 + id));
    }
    for id in 0..38 {
        predictor.forget(worker(5_000 + id));
    }
    predictor.sweep(usize::MAX);
    assert!(room(&predictor) <= 2 * 2, "{} places", room(&predictor));
    assert_eq!(read(&predictor, &[2_000]), (1, vec![1, 2]));
    predictor.check();
    for id in 0..40 {
        predictor.sent_by(SEED, &[3_000], worker(9_000 + id));
    }
    predictor.set_bound(0);
    predictor.sweep(usize::MAX);
    assert_eq!((predictor.len(), predictor.blocks()), (0, 0));
    assert!(room(&predictor) <= POOLED * predictor.groups.len());
    predictor.check();
}

#[test]
fn a_block_no_worker_is_left_of_waits_again_behind_a_write_it_gave_no_room() {
    let mut predictor = PrefixPredictor::new(1_000);
    let path: Vec<u64> = (1..=12).collect();
    predictor.sent_by(SEED, &path, worker(2));
    for blocks in 1..=12 {
        predictor.sent_by(SEED, &path[..blocks], worker(2));
    }
    predictor.sent_by(SEED, &[500, 501], worker(1));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(14), 14);
    assert_eq!((predictor.len(), predictor.blocks()), (12, 13));
    predictor.set_bound(12);
    predictor.sent_by(SEED, &[500], worker(2));
    assert_eq!(
        (predictor.len(), predictor.blocks(), predictor.dropped()),
        (12, 13, 1)
    );
    assert_eq!(predictor.sweep(usize::MAX), 1);
    assert_eq!((predictor.len(), predictor.blocks()), (12, 12));
    assert_eq!(read(&predictor, &path), (12, vec![2]));
    predictor.check();
}

#[test]
fn a_block_that_waits_leaves_though_a_held_block_became_the_oldest_end() {
    let mut predictor = PrefixPredictor::new(1_000);
    let path: Vec<u64> = (1..=12).collect();
    predictor.sent_by(SEED, &path, worker(2));
    for blocks in 1..=11 {
        predictor.sent_by(SEED, &path[..blocks], worker(2));
    }
    predictor.sent_by(SEED, &[600], worker(2));
    predictor.sent_by(SEED, &[700], worker(1));
    predictor.sent_by(SEED, &[600, 601, 602], worker(1));
    predictor.sent_by(SEED, &[700, 701], worker(1));
    predictor.sent_by(SEED, &path, worker(2));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(16), 16);
    assert_eq!((predictor.len(), predictor.blocks()), (14, 16));
    predictor.set_bound(13);
    predictor.sent_by(SEED, &[600, 601], worker(3));
    assert_eq!(
        (predictor.len(), predictor.blocks(), predictor.dropped()),
        (13, 15, 2)
    );
    predictor.check();
    assert_eq!(predictor.sweep(usize::MAX), 3);
    assert_eq!((predictor.len(), predictor.blocks()), (13, 13));
    assert_eq!(read(&predictor, &[600, 601]), (1, vec![2]));
    assert_eq!(read(&predictor, &[700]), (0, vec![]));
    assert_eq!(read(&predictor, &path), (12, vec![2]));
    predictor.check();
}

#[test]
fn a_write_with_room_on_a_block_that_waits_makes_it_the_newest() {
    let mut predictor = PrefixPredictor::new(1_000);
    predictor.sent_by(SEED, &[500, 501], worker(1));
    predictor.sent_by(SEED, &[8], worker(2));
    predictor.sent_by(SEED, &[9], worker(2));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(2), 2);
    assert_eq!((predictor.len(), predictor.blocks()), (2, 3));
    predictor.sent_by(SEED, &[500], worker(3));
    assert_eq!((predictor.len(), predictor.blocks()), (3, 3));
    predictor.check();
    predictor.set_bound(2);
    assert_eq!(predictor.sweep(1), 1);
    assert_eq!(read(&predictor, &[500]), (1, vec![3]));
    assert_eq!(read(&predictor, &[8]), (0, vec![]));
    assert_eq!(read(&predictor, &[9]), (1, vec![2]));
    predictor.check();
}

#[test]
fn a_block_another_follows_keeps_its_place_behind_a_write_it_gave_no_room() {
    let mut predictor = PrefixPredictor::new(1_000);
    let path: Vec<u64> = (1..=20).collect();
    predictor.sent_by(SEED, &path, worker(2));
    predictor.sent_by(SEED, &[500, 501], worker(1));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(21), 21);
    assert_eq!((predictor.len(), predictor.blocks()), (21, 22));
    predictor.set_bound(1);
    predictor.sent_by(SEED, &[500], worker(2));
    assert_eq!(
        (predictor.len(), predictor.blocks(), predictor.dropped()),
        (11, 12, 1)
    );
    predictor.check();
    assert_eq!(predictor.sweep(1), 1);
    assert_eq!((predictor.len(), predictor.blocks()), (10, 11));
    assert_eq!(read(&predictor, &path), (9, vec![2]));
    predictor.check();
}

#[test]
fn the_sweep_spends_no_step_on_a_block_another_follows() {
    let mut predictor = PrefixPredictor::new(1_000);
    predictor.sent_by(SEED, &[1, 2], worker(1));
    predictor.sent_by(SEED, &[1], worker(1));
    predictor.sent_by(SEED, &[1, 2], worker(1));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(usize::MAX), 3);
    assert_eq!((predictor.len(), predictor.blocks()), (0, 0));
    predictor.check();
}

#[test]
fn a_block_whose_follower_waits_stays_while_a_write_stands_on_it() {
    let mut predictor = PrefixPredictor::new(1_000);
    predictor.sent_by(SEED, &[1, 2, 3], worker(1));
    predictor.sent_by(SEED, &[8], worker(2));
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(3), 3);
    assert_eq!((predictor.len(), predictor.blocks()), (1, 3));
    predictor.set_bound(1);
    predictor.sent_by(SEED, &[1], worker(2));
    assert_eq!(
        (predictor.len(), predictor.blocks(), predictor.dropped()),
        (1, 1, 0)
    );
    assert_eq!(read(&predictor, &[1]), (1, vec![2]));
    assert_eq!(read(&predictor, &[8]), (0, vec![]));
    predictor.check();
}

struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    fn request(&mut self, most: u64) -> Vec<u64> {
        let blocks = 1 + self.below(most);
        (0..blocks).map(|_| 1 + self.below(3)).collect()
    }
}

#[derive(Default)]
struct Record {
    sent: Vec<(Vec<u64>, u64)>,
}

impl Record {
    fn depths(&self, request: &[u64]) -> HashMap<u64, u32> {
        let mut depths: HashMap<u64, u32> = HashMap::new();
        for (sent, worker) in &self.sent {
            let shared = sent.iter().zip(request).take_while(|(a, b)| a == b).count() as u32;
            let depth = depths.entry(*worker).or_default();
            *depth = (*depth).max(shared);
        }
        depths
    }

    fn read(&self, request: &[u64]) -> (u32, Vec<u64>) {
        let depths = self.depths(request);
        let deepest = depths.values().copied().max().unwrap_or(0);
        if deepest == 0 {
            return (0, vec![]);
        }
        let holders: BTreeSet<u64> = depths
            .iter()
            .filter(|&(_, &depth)| depth == deepest)
            .map(|(&worker, _)| worker)
            .collect();
        (deepest, holders.into_iter().collect())
    }
}

fn drawn(seed: u64, bound: Option<usize>, steps: usize) {
    let mut draws = Draws(seed);
    let mut predictor = PrefixPredictor::new(bound.unwrap_or(usize::MAX));
    let mut record = Record::default();
    for step in 0..steps {
        match draws.below(10) {
            0 => {
                let worker_id = 1 + draws.below(6);
                predictor.forget(worker(worker_id));
                record.sent.retain(|(_, of)| *of != worker_id);
            }
            1 => {
                predictor.sweep(draws.below(12) as usize);
            }
            _ => {
                let (hashes, worker_id) = (draws.request(12), 1 + draws.below(6));
                predictor.sent_by(SEED, &hashes, worker(worker_id));
                record.sent.push((hashes, worker_id));
            }
        }
        let asked = draws.request(14);
        let found = read(&predictor, &asked);
        match bound {
            None => assert_eq!(found, record.read(&asked), "step {step}: {asked:?}"),
            Some(bound) => {
                assert!(predictor.len() <= bound, "step {step}");
                let depths = record.depths(&asked);
                for holder in &found.1 {
                    assert!(depths[holder] >= found.0, "step {step}: {asked:?}");
                }
                assert!(found.0 <= record.read(&asked).0, "step {step}: {asked:?}");
            }
        }
        if step % 16 == 0 {
            predictor.check();
        }
    }
    predictor.check();
    predictor.sweep(usize::MAX);
    predictor.check();
    for at in 0..predictor.span {
        let block = predictor.block(at);
        assert!(block.after == FREE || !block.unheld(), "{at}");
    }
}

#[test]
fn drawn_requests_read_as_a_plain_record_of_them_reads() {
    for seed in [1, 0x9E37_79B9, 0xDEAD_BEEF_CAFE] {
        drawn(seed, None, 3_000);
    }
}

#[test]
fn drawn_requests_under_a_small_bound_keep_every_rule() {
    for (seed, bound) in [(3, 40), (0x51_7C_C1_B7, 9), (0xABCD_EF01, 150)] {
        drawn(seed, Some(bound), 3_000);
    }
}

#[test]
fn a_read_writes_nothing() {
    let mut predictor = PrefixPredictor::new(64);
    let sent: Vec<u64> = (1..=8).collect();
    predictor.record(&keys(SEED, &sent), worker(1), 3);
    let before = format!("{predictor:?}");
    let shared: &PrefixPredictor = &predictor;
    assert_eq!(shared.deepest(&keys(SEED, &sent)).blocks(), 8);
    assert_eq!(shared.deepest(&keys(SEED, &[90, 91])).blocks(), 0);
    assert_eq!(
        shared
            .deepest(&keys(SEED, &request(&sent, &[9, 10])))
            .blocks(),
        8
    );
    assert_eq!(format!("{predictor:?}"), before);
    predictor.check();
}

#[test]
fn an_end_is_fresh_at_the_tick_it_was_written() {
    let mut predictor = PrefixPredictor::new(64);
    let sent: Vec<u64> = (1..=4).collect();
    let folded = keys(SEED, &sent);
    predictor.record(&folded, worker(1), 7);
    let found = predictor.deepest(&folded);
    assert_eq!(
        (found.blocks(), found.fresh(7), found.fresh(8)),
        (4, true, false)
    );
    let longer = keys(SEED, &request(&sent, &[5, 6]));
    let found = predictor.deepest(&longer);
    assert_eq!((found.blocks(), found.fresh(7)), (4, true));
    let never = predictor.deepest(&keys(SEED, &[90]));
    assert_eq!(
        (never.blocks(), never.fresh(0), never.fresh(7)),
        (0, false, false)
    );
}

#[test]
fn a_request_sent_again_is_fresh_at_the_new_tick() {
    let mut predictor = PrefixPredictor::new(64);
    let sent: Vec<u64> = (1..=4).collect();
    let folded = keys(SEED, &sent);
    predictor.record(&folded, worker(1), 7);
    predictor.record(&folded, worker(1), 9);
    let found = predictor.deepest(&folded);
    assert_eq!((found.fresh(9), found.fresh(7)), (true, false));
    let part = predictor.deepest(&folded[..2]);
    assert_eq!(
        (part.blocks(), part.fresh(7), part.fresh(9)),
        (2, true, false)
    );
}

#[test]
fn a_block_keeps_its_thirty_two_bytes() {
    assert_eq!(size_of::<Block>(), 32);
}

#[test]
fn a_map_entry_keeps_its_twelve_bytes() {
    assert_eq!(size_of::<(Halves, u32)>(), 12);
}

#[test]
fn a_requests_keys_are_its_folds_under_its_seed() {
    let hashes: Vec<u64> = (1..=6).collect();
    let folded = keys(SEED, &hashes);
    assert_eq!(folded.len(), 6);
    assert_eq!(keys(SEED, &hashes[..3]), folded[..3]);
    let other = keys(SEED + 1, &hashes);
    assert!(folded.iter().zip(&other).all(|(a, b)| a != b));
    let mut buffer = folded.clone();
    PrefixPredictor::fold_into(&mut buffer, SEED, &hashes[..2]);
    assert_eq!(buffer, folded[..2]);
}

#[test]
fn a_write_in_two_parts_leaves_what_one_write_leaves() {
    let hashes: Vec<u64> = (1..=64).collect();
    let folded = keys(SEED, &hashes);
    let (mut parts, mut whole) = (PrefixPredictor::new(256), PrefixPredictor::new(256));
    parts.record(&folded[..16], worker(1), 5);
    parts.record(&folded, worker(1), 5);
    whole.record(&folded, worker(1), 5);
    assert_eq!(format!("{parts:?}"), format!("{whole:?}"));
    parts.check();
}

#[test]
fn a_swept_block_keeps_its_tick() {
    let mut predictor = PrefixPredictor::new(2);
    let first = keys(SEED, &[1, 2]);
    predictor.record(&first, worker(1), 4);
    predictor.record(&keys(SEED, &[9]), worker(1), 6);
    let left = predictor.deepest(&first[..1]);
    assert_eq!(
        (left.blocks(), left.fresh(4), left.fresh(6)),
        (1, true, false)
    );
    predictor.check();
}

#[test]
fn the_first_piece_doubles_with_its_blocks_to_a_whole_piece() {
    let mut predictor = PrefixPredictor::new(usize::MAX);
    let hashes: Vec<u64> = (0..=CHUNK as u64).collect();
    let mut room = 64;
    while room < CHUNK {
        for (blocks, want) in [(room, room), (room + 1, room * 2)] {
            predictor.sent_by(SEED, &hashes[..blocks], worker(1));
            assert_eq!(predictor.chunks[0].len(), want, "{blocks} blocks");
        }
        room *= 2;
    }
    predictor.sent_by(SEED, &hashes, worker(1));
    let rooms: Vec<usize> = predictor.chunks.iter().map(|piece| piece.len()).collect();
    assert_eq!(rooms, [CHUNK, CHUNK]);
    predictor.check();
}

#[test]
fn a_write_handed_a_depth_leaves_what_a_searching_write_leaves() {
    let mut draws = Draws(0x5EED_1234);
    let (mut searched, mut handed) = (PrefixPredictor::new(60), PrefixPredictor::new(60));
    for step in 0..2_000u16 {
        if draws.below(12) == 0 {
            let left = worker(1 + draws.below(4));
            searched.forget(left);
            handed.forget(left);
        }
        let (sent, to) = (keys(SEED, &draws.request(12)), worker(1 + draws.below(4)));
        let known = match (draws.below(4), searched.places.get(&to)) {
            (1.., Some(&place)) => searched.depth(&sent, sent.len(), Ask::Holds(place)).0,
            _ => draws.below(14) as usize,
        };
        searched.record(&sent, to, step);
        handed.record_behind(&sent, known, to, step);
        assert_eq!(
            format!("{handed:?}"),
            format!("{searched:?}"),
            "step {step}: {known} of {sent:?}"
        );
    }
    handed.check();
}

#[test]
fn a_write_that_meets_another_prefixs_block_keeps_its_own_on_the_lists() {
    let mut predictor = PrefixPredictor::new(64);
    predictor.record(&[30], worker(1), 1);
    predictor.record(&[10, 20, 30, 40], worker(1), 2);
    predictor.check();
    predictor.record(&[50, 60, 30], worker(2), 3);
    predictor.check();
    let mut predictor = PrefixPredictor::new(64);
    predictor.record(&[30, 31], worker(1), 1);
    predictor.forget(worker(1));
    assert_eq!(predictor.sweep(2), 2);
    predictor.record(&[10, 20, 30, 40], worker(2), 2);
    predictor.check();
    let mut predictor = PrefixPredictor::new(64);
    predictor.record(&[10], worker(1), 1);
    predictor.record(&[20], worker(2), 2);
    predictor.set_bound(1);
    predictor.record(&[10, 20], worker(1), 3);
    predictor.check();
}

#[test]
fn a_stamped_write_stamps_each_block_it_makes() {
    let mut predictor = PrefixPredictor::new(64);
    let sent: Vec<u64> = (1..=4).collect();
    let folded = keys(SEED, &sent);
    predictor.record(&folded, worker(1), 1);
    assert!(predictor.stamps.is_empty(), "no stamp, no column");
    assert!(!predictor.deepest(&folded).stamped_within(1_000, 1 << 30));
    let other = keys(SEED, &[9, 8, 7]);
    predictor.record_stamped(&other, other.len(), 0, worker(1), 2, (1_000, &[]));
    for depth in 1..=3 {
        let part = predictor.deepest(&other[..depth]);
        assert_eq!(part.blocks() as usize, depth);
        assert!(part.stamped_within(1_000, 0), "depth {depth}");
        assert!(part.stamped_within(1_200, 200), "depth {depth}");
        assert!(!part.stamped_within(1_201, 200), "depth {depth}");
    }
    let unstamped = predictor.deepest(&folded);
    assert!(!unstamped.stamped_within(1_000, 200));
    assert!(!unstamped.stamped_within(900_000, 200));
    let never = predictor.deepest(&keys(SEED, &[90]));
    assert!(!never.stamped_within(1_000, u32::MAX));
}

#[test]
fn a_worker_added_to_a_block_moves_its_stamp() {
    let mut predictor = PrefixPredictor::new(64);
    let head: Vec<u64> = (1..=4).collect();
    let first = keys(SEED, &request(&head, &[5, 6]));
    predictor.record_stamped(&first, first.len(), 0, worker(1), 1, (1_000, &[]));
    let second = keys(SEED, &request(&head, &[7, 8]));
    predictor.record_stamped(&second, second.len(), 0, worker(2), 2, (500_000, &[]));
    let sibling = keys(SEED, &request(&head, &[9]));
    let found = predictor.deepest(&sibling);
    assert_eq!(found.blocks(), 4);
    assert!(found.stamped_within(500_100, 200));
    let mut holders: Vec<u64> = found.holders().map(|worker| worker.0).collect();
    holders.sort_unstable();
    assert_eq!(holders, [1, 2]);
    assert!(!predictor.deepest(&first).stamped_within(500_100, 200));
}

#[test]
fn a_write_stamps_the_block_it_starts_behind() {
    let mut predictor = PrefixPredictor::new(64);
    let head: Vec<u64> = (1..=4).collect();
    let folded = keys(SEED, &head);
    predictor.record_stamped(&folded, folded.len(), 0, worker(1), 1, (1_000, &[]));
    let longer = keys(SEED, &request(&head, &[5, 6]));
    for known in [4, 0] {
        let mut predictor = PrefixPredictor::new(64);
        predictor.record_stamped(&folded, folded.len(), 0, worker(1), 1, (1_000, &[]));
        predictor.record_stamped(&longer, longer.len(), known, worker(1), 2, (500_000, &[]));
        let part = |depth: usize| {
            let found = predictor.deepest(&longer[..depth]);
            found.stamped_within(500_100, 200)
        };
        assert!(part(4), "known {known}: the block the write started behind");
        assert!(part(5) && part(6), "known {known}: the blocks it made");
        assert!(
            !part(3) && !part(1),
            "known {known}: the shallower keep theirs"
        );
    }
    predictor.record_stamped(&longer, longer.len(), 0, worker(1), 2, (500_000, &[]));
    predictor.record_stamped(&longer, longer.len(), 6, worker(1), 3, (900_000, &[]));
    let later = |depth: usize| {
        let found = predictor.deepest(&longer[..depth]);
        found.stamped_within(900_100, 200)
    };
    assert!(later(6));
    assert!(!later(5) && !later(4));
    predictor.check();
}

#[test]
fn the_stamps_column_follows_the_blocks_pieces() {
    let mut predictor = PrefixPredictor::new(1 << 20);
    let first = keys(SEED, &[1, 2]);
    predictor.record_stamped(&first, first.len(), 0, worker(1), 1, (1_000, &[]));
    let long: Vec<u64> = (100..5_100).collect();
    let unstamped = keys(SEED, &long);
    predictor.record(&unstamped, worker(1), 2);
    assert!(!predictor.deepest(&unstamped).stamped_within(1_100, 200));
    let last = keys(SEED, &[7, 7, 7]);
    predictor.record_stamped(&last, last.len(), 0, worker(2), 3, (2_000, &[]));
    assert!(predictor.deepest(&last).stamped_within(2_100, 200));
    assert!(predictor.deepest(&first).stamped_within(1_100, 200));
    assert!(!predictor.deepest(&unstamped).stamped_within(2_100, 200));
    assert!(!predictor
        .deepest(&unstamped[..70])
        .stamped_within(2_100, 200));
    predictor.check();
}

/// A stamp is 31 bits of milliseconds: it reads across the wrap of its clock, whatever the caller's
/// clock holds above them, and a block stamped a whole range ago reads as stamped now.
#[test]
fn a_stamp_reads_across_the_wrap_of_its_clock() {
    const RANGE: u64 = 1 << 31;
    let mut predictor = PrefixPredictor::new(64);
    let folded = keys(SEED, &[1, 2]);
    predictor.record_stamped(&folded, folded.len(), 0, worker(1), 1, (RANGE - 50, &[]));
    let found = predictor.deepest(&folded);
    assert!(
        found.stamped_within(RANGE + 100, 200),
        "150 milliseconds on"
    );
    assert!(!found.stamped_within(RANGE + 151, 200));
    assert!(found.stamped_within(RANGE - 50, 0));
    assert!(
        found.stamped_within(u64::from(u32::MAX) - 49, 0),
        "a whole range on"
    );
}

#[test]
fn a_kept_write_moves_no_later_stamp_back() {
    let mut predictor = PrefixPredictor::new(64);
    let head: Vec<u64> = (1..=4).collect();
    let folded = keys(SEED, &head);
    predictor.record_stamped(&folded, folded.len(), 0, worker(1), 1, (1_100, &[]));
    predictor.record_stamped(&folded, folded.len(), 0, worker(2), 2, (1_000, &[]));
    let found = predictor.deepest(&folded);
    assert_eq!(found.holders().count(), 2);
    assert!(found.stamped_within(1_300, 200), "by the later stamp");
    assert!(!found.stamped_within(1_301, 200));
    let longer = keys(SEED, &request(&head, &[5, 6]));
    predictor.record_stamped(&longer, longer.len(), 0, worker(2), 3, (1_050, &[]));
    assert!(predictor.deepest(&folded).stamped_within(1_300, 200));
    let tail = predictor.deepest(&longer);
    assert!(tail.stamped_within(1_250, 200) && !tail.stamped_within(1_251, 200));
    predictor.record_stamped(&folded, folded.len(), 0, worker(3), 4, (1_200, &[]));
    assert!(predictor.deepest(&folded).stamped_within(1_400, 200));
    let far = 1_200 + (1u64 << 30) + 5;
    predictor.record_stamped(&folded, folded.len(), 4, worker(1), 5, (far, &[]));
    assert!(predictor.deepest(&folded).stamped_within(far, 200));
    predictor.record_stamped(&folded, folded.len(), 4, worker(1), 6, (far - 100, &[]));
    assert!(predictor.deepest(&folded).stamped_within(far + 200, 200));
    assert!(!predictor.deepest(&folded).stamped_within(far + 201, 200));
    predictor.check();
}

#[test]
fn a_block_made_in_a_place_that_left_keeps_no_stamp() {
    let mut predictor = PrefixPredictor::new(1);
    let first = keys(SEED, &[1]);
    predictor.record_stamped(&first, first.len(), 0, worker(1), 1, (1_000, &[]));
    assert!(predictor.deepest(&first).stamped_within(1_100, 200));
    let second = keys(SEED, &[2]);
    predictor.record(&second, worker(1), 2);
    assert_eq!(predictor.deepest(&first).blocks(), 0, "the first left");
    let found = predictor.deepest(&second);
    assert_eq!(found.blocks(), 1);
    assert!(!found.stamped_within(1_100, 200), "no write stamped it");
    predictor.record_stamped(&first, first.len(), 0, worker(1), 3, (5_000, &[]));
    assert!(predictor.deepest(&first).stamped_within(5_100, 200));
    predictor.check();
}

#[test]
fn a_delayed_fresh_write_moves_no_later_stamp_back() {
    const RANGE: u64 = 1 << 31;
    let mut predictor = PrefixPredictor::new(64);
    let folded = keys(SEED, &[1, 2, 3, 4]);
    let other = keys(SEED, &[9, 8, 7]);
    predictor.record_stamped(&folded, folded.len(), 0, worker(1), 1, (1_100, &[]));
    predictor.record_stamped(&folded, folded.len(), 0, worker(2), 2, (1_000, &[]));
    let found = predictor.deepest(&folded);
    assert_eq!(found.holders().count(), 2);
    assert!(found.stamped_within(1_300, 200), "by the later stamp");
    assert!(!found.stamped_within(1_301, 200));

    predictor.record_stamped(&other, other.len(), 0, worker(1), 3, (RANGE - 50, &[]));
    predictor.record_stamped(&folded, folded.len(), 4, worker(1), 4, (RANGE + 50, &[]));
    predictor.record_stamped(&folded, folded.len(), 4, worker(2), 5, (RANGE - 20, &[]));
    assert!(predictor.deepest(&folded).stamped_within(RANGE + 250, 200));
    assert!(!predictor.deepest(&folded).stamped_within(RANGE + 251, 200));

    predictor.record_stamped(&other, other.len(), 3, worker(1), 6, (RANGE - 20, &[]));
    assert!(predictor.deepest(&other).stamped_within(RANGE + 180, 200));
    assert!(!predictor.deepest(&other).stamped_within(RANGE + 181, 200));

    let stale = keys(SEED, &[5, 6]);
    predictor.record_stamped(&stale, stale.len(), 0, worker(1), 7, (10, &[]));
    assert!(!predictor.deepest(&stale).stamped_within(RANGE + 50, 200));

    let jumped = RANGE + 50 + (1 << 30) + 5;
    predictor.record_stamped(&other, other.len(), 3, worker(1), 8, (jumped, &[]));
    assert!(predictor.deepest(&other).stamped_within(jumped + 200, 200));
    assert!(!predictor.deepest(&other).stamped_within(jumped + 201, 200));
    predictor.check();
}

#[test]
fn carried_prefix_ends_stamp_below_and_above_held_depth() {
    let mut predictor = PrefixPredictor::new(64);
    let head: Vec<u64> = (1..=3).collect();
    let three = keys(SEED, &head);
    let four = keys(SEED, &request(&head, &[4]));
    assert_eq!(
        predictor.record_stamped(&three, three.len(), 0, worker(1), 1, (1_000, &[])),
        3
    );
    assert!(predictor.holds_key(three[2], worker(1)));
    assert!(!predictor.holds_key(four[3], worker(1)));
    assert!(!predictor.holds_key(three[2], worker(2)));
    assert_eq!(
        predictor.record_stamped(
            &four,
            four.len(),
            0,
            worker(1),
            2,
            (1_220, &[(2, Some(1_210))]),
        ),
        4
    );
    assert!(predictor.holds_key(four[3], worker(1)));
    assert!(predictor.deepest(&four[..2]).stamped_within(1_410, 200));
    assert!(!predictor.deepest(&four[..2]).stamped_within(1_411, 200));
    assert!(predictor.deepest(&four[..3]).stamped_within(1_420, 200));
    assert!(predictor.deepest(&four).stamped_within(1_420, 200));
    assert!(!predictor.deepest(&four[..1]).stamped_within(1_201, 200));

    let fresh = keys(SEED, &[10, 20, 30, 40]);
    assert_eq!(
        predictor.record_stamped(
            &fresh,
            fresh.len(),
            0,
            worker(1),
            3,
            (2_000, &[(2, Some(2_100))]),
        ),
        4
    );
    assert!(predictor.deepest(&fresh[..1]).stamped_within(2_300, 200));
    assert!(predictor.deepest(&fresh[..2]).stamped_within(2_300, 200));
    assert!(!predictor.deepest(&fresh[..2]).stamped_within(2_301, 200));
    assert!(predictor.deepest(&fresh[..3]).stamped_within(2_200, 200));
    assert!(!predictor.deepest(&fresh[..3]).stamped_within(2_201, 200));
    assert!(predictor.deepest(&fresh).stamped_within(2_200, 200));
    assert!(!predictor.deepest(&fresh).stamped_within(2_201, 200));
    predictor.check();
}

#[test]
fn an_intermediate_slice_keeps_held_end_stamp_unless_carried() {
    let mut predictor = PrefixPredictor::new(64);
    let path: Vec<u64> = (1..=6).collect();
    let folded = keys(SEED, &path);
    predictor.record_stamped(&folded, folded.len(), 0, worker(1), 1, (1_000, &[]));
    assert_eq!(
        predictor.record_stamped(&folded, 4, 0, worker(1), 2, (1_500, &[])),
        4
    );
    assert!(!predictor.deepest(&folded[..4]).stamped_within(1_500, 200));
    assert_eq!(
        predictor.record_stamped(&folded, 4, 0, worker(1), 2, (1_500, &[(4, Some(1_400))])),
        4
    );
    assert!(predictor.deepest(&folded[..4]).stamped_within(1_600, 200));
    assert!(!predictor.deepest(&folded[..4]).stamped_within(1_601, 200));
    predictor.check();
}

#[test]
fn an_intermediate_slice_stamps_held_end_when_next_key_is_unheld() {
    let mut predictor = PrefixPredictor::new(64);
    let path: Vec<u64> = (1..=18).collect();
    let eighteen = keys(SEED, &path);
    predictor.record_stamped(&eighteen[..16], 16, 0, worker(1), 1, (1_000, &[]));
    assert_eq!(
        predictor.record_stamped(&eighteen, 16, 0, worker(1), 2, (1_250, &[])),
        16
    );
    assert_eq!(
        predictor.record_stamped(&eighteen[..17], 17, 0, worker(1), 2, (1_100, &[])),
        17
    );
    assert_eq!(
        predictor.record_stamped(&eighteen, 18, 16, worker(1), 2, (1_250, &[])),
        18
    );
    assert!(predictor
        .deepest(&eighteen[..16])
        .stamped_within(1_350, 200));
    assert!(predictor
        .deepest(&eighteen[..16])
        .stamped_within(1_450, 200));
    assert!(!predictor
        .deepest(&eighteen[..16])
        .stamped_within(1_451, 200));
    predictor.check();
}

#[test]
fn replay_window_accounts_for_protected_prefixes_and_earlier_evictions() {
    let mut predictor = PrefixPredictor::new(6);
    let four = keys(SEED, &[1, 2, 3, 4]);
    let other = keys(SEED + 1, &[10, 11]);
    predictor.record(&four, worker(2), 1);
    predictor.record(&four[..2], worker(1), 1);

    let mut without_evict = predictor
        .replay_window(
            [four.as_slice()].into_iter(),
            &[],
            64,
            PrefixPredictor::REPLAY_WINDOW_CAP,
        )
        .expect("within replay window cap");
    without_evict.check();
    without_evict.record_behind(&four, 0, worker(1), 2);
    without_evict.check();
    assert!(!without_evict.holds_key(four[2], worker(1)));

    let mut with_evict = predictor
        .replay_window(
            [other.as_slice(), four.as_slice()].into_iter(),
            &[],
            128,
            PrefixPredictor::REPLAY_WINDOW_CAP,
        )
        .expect("within replay window cap");
    with_evict.check();
    with_evict.record_behind(&other, 0, worker(3), 2);
    with_evict.record_behind(&four, 0, worker(1), 2);
    with_evict.check();
    assert!(with_evict.holds_key(four[2], worker(1)));
    predictor.check();
}

#[test]
fn replay_window_returns_none_past_cap_on_large_predictor_or_budget() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
    let mut deep = PrefixPredictor::new(2_000);
    for p in 0..50u64 {
        let chain: Vec<u64> = (0..40).map(|i| p * 100 + i + 1).collect();
        deep.record(&keys(SEED, &chain), worker(1), 1);
    }
    let query = keys(SEED + 1, &[1, 2]);
    reset_replay_window_stats();
    assert!(deep
        .replay_window([query.as_slice()].into_iter(), &[], cap + 1, cap)
        .is_none());
    assert_eq!(replay_window_stats(), (1, 0, 0));

    reset_replay_window_stats();
    assert!(deep
        .replay_window([query.as_slice()].into_iter(), &[], 64, cap)
        .is_none());
    let (calls, built, work) = replay_window_stats();
    assert_eq!((calls, built), (1, 0));
    assert!(work <= cap);

    let mut wide = PrefixPredictor::new(1_000);
    let shared = keys(SEED, &[1, 2]);
    for w in 0..300u64 {
        wide.record(&shared, worker(w + 1), 1);
    }
    reset_replay_window_stats();
    assert!(wide
        .replay_window([shared.as_slice()].into_iter(), &[], 16, cap)
        .is_none());
    let (calls, built, work) = replay_window_stats();
    assert_eq!((calls, built), (1, 0));
    assert!(work <= cap);
}

#[test]
fn replay_window_limits_probe_ancestry_and_fallback_tracks_room_and_evictions() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
    let mut predictor = PrefixPredictor::new(257);
    let chain_raw: Vec<u64> = (1..=257).collect();
    let chain = keys(SEED, &chain_raw);
    let other = keys(SEED + 1, &[1]);
    predictor.record(&chain, worker(1), 1);

    reset_replay_window_stats();
    let mut sim = predictor
        .replay_window([other.as_slice()].into_iter(), &[chain[256]], 10, cap)
        .expect("probe key must not walk full 257-block ancestry");
    let (calls, built, work) = replay_window_stats();
    assert_eq!((calls, built), (1, 1));
    assert!(work <= 12);
    sim.record_behind(&other, 0, worker(2), 2);
    assert!(!sim.holds_key(chain[256], worker(1)));

    let mut budget = cap;
    assert!(predictor.evicts_key(chain[256], (None, None), &[], (1, 10), &mut budget));
    assert!(!predictor.evicts_key(chain[255], (None, None), &[], (1, 10), &mut budget));
    assert!(predictor.evicts_key(chain[255], (None, None), &[], (2, 12), &mut budget));

    let mut shared = PrefixPredictor::new(6);
    let four = keys(SEED + 2, &[1, 2, 3, 4]);
    shared.record(&four, worker(2), 1);
    shared.record(&four[..2], worker(1), 1);
    let (have, held, keep, _) = shared.depths_on(&four, worker(1));
    assert_eq!((have, held), (4, 2));
    let keep = keep.expect("shared end");
    let mut budget = cap;
    assert_eq!(shared.protected_on(keep, None, 0, &mut budget), Some(6));
    assert_eq!(
        shared.room_after_evict(keep, worker(1), &[], (2, 12), &mut budget),
        Some(4)
    );
}

#[test]
fn evict_margin_tracks_parents_becoming_leaves_across_lru_orders() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;

    // Parent x listed AFTER child y on LRU: peeling y drops x.after to 0 before x is visited.
    let mut listed_after = PrefixPredictor::new(42);
    let xy = keys(SEED, &[1, 2]);
    let ab = keys(SEED + 1, &[1, 2]);
    listed_after.record(&xy, worker(1), 1);
    listed_after.record(&xy[..1], worker(1), 2);
    listed_after.record(&ab, worker(1), 3);
    let mut budget = cap;
    reset_walk_steps();
    assert!(!listed_after.evicts_key(ab[1], (None, None), &[], (2, 20), &mut budget));
    assert!(walk_steps() <= 4);
    assert!(listed_after.evicts_key(ab[1], (None, None), &[], (3, 20), &mut budget));

    // Parent x listed BEFORE child y on LRU: x is unlinked while after==1, then y relinks x oldest.
    let mut listed_before = PrefixPredictor::new(42);
    listed_before.record(&xy, worker(1), 1);
    listed_before.record(&xy[..1], worker(1), 2);
    listed_before.record(&xy, worker(1), 3);
    listed_before.record(&ab, worker(1), 4);
    let mut budget = cap;
    assert!(!listed_before.evicts_key(ab[1], (None, None), &[], (2, 20), &mut budget));
    assert!(listed_before.evicts_key(ab[1], (None, None), &[], (3, 20), &mut budget));

    // Two-child parent x becomes a leaf only after both y1 and y2 drop.
    let mut two_children = PrefixPredictor::new(42);
    let xy1 = keys(SEED + 2, &[1, 2]);
    let xy2 = keys(SEED + 2, &[1, 3]);
    two_children.record(&xy1, worker(1), 1);
    two_children.record(&xy2, worker(1), 2);
    two_children.record(&ab, worker(1), 3);
    let mut budget = cap;
    assert!(!two_children.evicts_key(ab[1], (None, None), &[], (3, 20), &mut budget));
    assert!(two_children.evicts_key(ab[1], (None, None), &[], (4, 20), &mut budget));
}

#[test]
fn replay_window_preserves_pending_sweep_order_and_second_pass() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
    let mut predictor = PrefixPredictor::new(259);
    let chain_raw: Vec<u64> = (1..=258).collect();
    let chain = keys(SEED, &chain_raw);
    let u1 = keys(SEED + 1, &[1]);
    let u2 = keys(SEED + 2, &[1]);
    predictor.record(&chain, worker(1), 1);
    predictor.record(&chain[..1], worker(2), 1);
    predictor.forget(worker(2));

    let mut sim = predictor
        .replay_window(
            [u1.as_slice(), u2.as_slice()].into_iter(),
            &[chain[256]],
            148,
            cap,
        )
        .expect("replay window with pending sweep must build within cap");
    sim.record_behind(&u1, 0, worker(3), 2);
    assert_eq!(sim.sweep(64), 64);
    sim.record_behind(&u2, 0, worker(4), 3);
    assert!(
        sim.holds_key(chain[256], worker(1)),
        "first sweep must free worker 2's placement on block 1 so u2 keeps block 257"
    );

    // Second-pass sweep via `gone`: advance cursor past block 0, then forget worker 3 holding
    // block 0 so clearing happens in pass 2.
    let mut two_pass = PrefixPredictor::new(6);
    let p = keys(SEED + 3, &[1, 2, 3, 4]);
    two_pass.record(&p, worker(1), 1);
    two_pass.record(&p[..1], worker(2), 1);
    two_pass.record(&p[..1], worker(3), 1);
    two_pass.forget(worker(2));
    assert_eq!(two_pass.sweep(2), 2);
    two_pass.forget(worker(3));
    let mut sim2 = two_pass
        .replay_window([u1.as_slice()].into_iter(), &[p[3]], 64, cap)
        .expect("two-pass pending sweep replay window");
    let mut sweep_budget = cap;
    let (freed, visited, done) = two_pass.sweep_dead_placements(0, 64, &mut sweep_budget);
    assert_eq!((freed, done), (1, true));
    assert!(visited > 0);
    assert_eq!(sim2.len(), two_pass.len());
    sim2.sweep(64);
    two_pass.sweep(64);
    assert_eq!(sim2.len(), two_pass.len());
    sim2.check();
}

#[test]
fn sweep_dead_placements_preserves_waiting_parent_priority() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;

    // 33-block chain followed by unrelated singleton: real sweep(64) frees 33 and spends 31 steps
    // dropping waiting parents without reaching the singleton.
    let mut chain_pred = PrefixPredictor::new(64);
    let chain_raw: Vec<u64> = (1..=33).collect();
    let chain = keys(SEED, &chain_raw);
    let singleton = keys(SEED + 1, &[1]);
    chain_pred.record(&chain, worker(1), 1);
    chain_pred.record(&singleton, worker(1), 1);
    chain_pred.forget(worker(1));
    let mut budget = cap;
    let (freed, visited, done) = chain_pred.sweep_dead_placements(0, 64, &mut budget);
    assert_eq!((freed, visited, done), (33, 33, false));
}

#[test]
fn sweep_scan_and_replay_window_charge_wide_group_holders_before_scanning() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;

    // Wide groups: 64 blocks each shared by 300 live workers plus a forgotten worker must not
    // bypass REPLAY_WINDOW_CAP in sweep_dead_placements or replay_window.
    let mut wide = PrefixPredictor::new(30_000);
    let shared_raw: Vec<u64> = (1..=64).collect();
    let shared = keys(SEED + 2, &shared_raw);
    for w in 1..=300u64 {
        wide.record(&shared, worker(w), 1);
    }
    let gone = keys(SEED + 3, &[1]);
    wide.record(&gone, worker(301), 1);
    wide.forget(worker(301));

    let mut budget = cap;
    reset_walk_steps();
    let (wide_freed, wide_visited, wide_done) = wide.sweep_dead_placements(0, 64, &mut budget);
    assert_eq!((wide_freed, wide_visited, wide_done), (0, 0, false));
    assert_eq!(budget, 0);
    assert!(walk_steps() <= cap);

    reset_replay_window_stats();
    let other = keys(SEED + 4, &[1]);
    assert!(wide
        .replay_window([other.as_slice()].into_iter(), &[], 64, cap)
        .is_none());
    let (calls, built, work) = replay_window_stats();
    assert_eq!((calls, built), (1, 0));
    assert!(work <= cap);
}

#[test]
fn record_eviction_victims_subtracts_partially_swept_dead_holders() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
    let mut pred = PrefixPredictor::new(10);
    let b1 = keys(SEED, &[1]);
    let b2 = keys(SEED + 1, &[1]);
    pred.record(&b1, worker(1), 1);
    pred.record(&b1, worker(2), 1);
    pred.record(&b2, worker(2), 1);
    pred.forget(worker(2));

    let mut sim = pred.sweep_sim();
    let mut budget = cap;
    assert_eq!(pred.sweep_step(&mut sim, 0, 1, &mut budget), (1, 1, false));
    assert_eq!(
        pred.record_eviction_victims(&mut sim, 1, (None, None), &[], (2, 8), &mut budget),
        Some((2, 2, 2))
    );
    assert_eq!(pred.sweep_step(&mut sim, 2, 64, &mut budget), (0, 1, true));
}

#[test]
fn sweep_step_respects_queued_holders_and_children() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
    let mut pred = PrefixPredictor::new(64);
    let chain_raw: Vec<u64> = (1..=33).collect();
    let chain = keys(SEED, &chain_raw);
    let singleton = keys(SEED + 1, &[1]);
    pred.record(&chain, worker(1), 1);
    pred.record(&singleton, worker(1), 1);
    pred.forget(worker(1));

    let mut sim = pred.sweep_sim();
    for &key in &chain {
        sim.add_queued_holder(pred.find(key).expect("chain block"), 1);
    }
    sim.add_queued_child(pred.find(*chain.last().expect("tail")).expect("tail block"));
    let mut budget = cap;
    assert_eq!(
        pred.sweep_step(&mut sim, 0, 64, &mut budget),
        (34, 34, true)
    );
}

#[test]
fn a_delayed_write_repopulating_a_dead_block_resets_its_stamp() {
    let mut pred = PrefixPredictor::new(64);
    let prompt = keys(SEED, &[1, 2, 3, 4]);
    pred.record_stamped(&prompt, prompt.len(), 0, worker(1), 1, (1_100, &[]));
    pred.forget(worker(1));
    pred.record_stamped(&prompt, prompt.len(), 0, worker(2), 1, (1_000, &[]));
    let found = pred.deepest(&prompt);
    assert_eq!(found.blocks(), 4);
    assert!(found.stamped_within(1_200, 200));
    assert!(!found.stamped_within(1_201, 200));
}

#[test]
fn room_after_evict_bounds_wide_group_membership_scans() {
    let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
    let mut pred = PrefixPredictor::new(25_000);
    let raw: Vec<u64> = (1..=64).collect();
    let shared = keys(SEED, &raw);
    for w in 1..=299u64 {
        pred.record(&shared, worker(w), 1);
    }
    pred.record(&shared[..63], worker(300), 1);
    let keep = pred.find(shared[63]).expect("block 64");
    let own = pred.find(shared[62]).expect("block 63");
    let mut budget = cap;
    reset_walk_steps();
    assert!(pred
        .room_after_evict(keep, worker(300), &[], (1, 10), &mut budget)
        .is_none());
    assert_eq!(budget, 0);
    assert!(walk_steps() <= cap);

    let sim = pred.sweep_sim();
    let mut sim_budget = cap;
    reset_walk_steps();
    let avail = pred.room_after_evict_sim(keep, Some(own), &[], (1, 10), (&sim, &mut sim_budget));
    assert_eq!(avail, Some(25_000 - 63 * 299));
    assert!(walk_steps() <= 65);
}
