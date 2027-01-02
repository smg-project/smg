use super::*;
use crate::reference::request_prefix_hashes;

mod reset;

fn contents(blocks: usize) -> Vec<ContentHash> {
    (0..blocks as u64).map(|at| ContentHash(100 + at)).collect()
}

fn engine(position: usize) -> SequenceHash {
    SequenceHash(1000 + position as u64)
}

fn view(index: u32, kind: GroupKind, blocks: usize, retained: &[usize]) -> WorkerGroups {
    let view = WorkerGroups::new();
    let main: Vec<(SequenceHash, ContentHash)> = contents(blocks)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &main);
    view.learn(index, Some(kind), 0);
    let hashes: Vec<SequenceHash> = retained.iter().map(|&at| engine(at)).collect();
    view.group_stored(index, &hashes);
    view
}

fn prefixes(blocks: usize) -> Vec<SequenceHash> {
    request_prefix_hashes(&contents(blocks))
}

const WINDOW: GroupKind = GroupKind::SlidingWindow { window: 64 };

#[test]
fn a_restart_keeps_the_memberships_for_the_names_to_come() {
    let path = prefixes(4);
    let view = view(1, WINDOW, 4, &[0, 1]);
    assert_eq!(view.cap(&path, 4, 16).depth, 2, "the leading run of two");
    view.restarted();
    assert!(view.is_complete());
    assert_eq!((view.named_blocks(), view.retained_blocks()), (0, 0));
    let main: Vec<(SequenceHash, ContentHash)> = contents(4)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    assert_eq!(
        view.main_stored(None, &main),
        2,
        "the waiting blocks placed again"
    );
    assert_eq!(view.retained_blocks(), 2);
    assert_eq!(view.cap(&path, 4, 16).depth, 2);
}

#[test]
fn a_sliding_window_group_needs_its_tail_at_the_hit_or_keeps_the_leading_run() {
    let path = prefixes(10);
    for (retained, want, note) in [
        (
            vec![6, 7, 8, 9],
            10,
            "the tail ends at the full-attention depth",
        ),
        (vec![4, 5, 6, 7], 8, "the rightmost full tail below it"),
        (
            vec![3, 4, 5, 6, 7, 8],
            9,
            "a longer tail: the hit is its end",
        ),
        (vec![0, 1], 2, "no full tail: the leading run"),
        (vec![0, 1, 2, 3], 4, "a leading run of the window's length"),
        (
            vec![3, 4, 5, 6, 7, 8, 9],
            10,
            "a dense tail ending at the depth",
        ),
        (
            vec![7, 8],
            0,
            "two blocks short of a tail and not leading: nothing",
        ),
        (vec![0, 1, 2, 5, 6], 3, "a broken run: the leading part"),
    ] {
        let cap = view(1, WINDOW, 10, &retained).cap(&path, 10, 16);
        assert_eq!(cap.depth, want, "{note}: retained {retained:?}");
        assert_eq!(cap.by, (want < 10).then_some(1), "{note}");
    }
    assert_eq!(
        view(1, WINDOW, 10, &[4, 5, 6, 7]).cap(&path, 7, 16),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
    assert_eq!(
        view(1, WINDOW, 10, &[4, 5, 6, 7]).cap(&path, 8, 16).depth,
        8
    );
}

/// The window's block count is the engine's own: `cdiv(window - 1, block)`. The expected values are
/// the engine's lookup rule read at that boundary, not this code's.
#[test]
fn a_window_one_token_past_a_block_multiple_needs_one_block() {
    let path = prefixes(4);
    let cells = [(16, 1, 4), (17, 1, 4), (18, 2, 0), (32, 2, 0), (33, 2, 0)];
    for (window, need, want) in cells {
        let view = view(1, GroupKind::SlidingWindow { window }, 4, &[3]);
        assert_eq!(
            view.cap(&path, 4, 16).depth,
            want,
            "window {window}: {need} block(s), one retained at the hit"
        );
    }
    for (window, want) in [(17, 4), (18, 4), (32, 4), (33, 4), (34, 0)] {
        let view = view(1, GroupKind::SlidingWindow { window }, 4, &[2, 3]);
        assert_eq!(
            view.cap(&path, 4, 16).depth,
            want,
            "window {window}, two retained"
        );
    }
}

#[test]
fn a_state_group_ends_the_hit_at_its_rightmost_retained_block() {
    let path = prefixes(10);
    for (retained, want) in [(vec![9], 10), (vec![5], 6), (vec![5, 9], 10)] {
        let cap = view(2, GroupKind::State, 10, &retained).cap(&path, 10, 16);
        assert_eq!(cap.depth, want, "retained {retained:?}");
        assert_eq!(cap.by, (want < 10).then_some(2));
    }
    assert_eq!(
        view(2, GroupKind::State, 10, &[]).cap(&path, 10, 16).depth,
        10,
        "a group that never placed a block is left out of the rule"
    );
    assert_eq!(
        view(2, GroupKind::State, 10, &[5, 9])
            .cap(&path, 9, 16)
            .depth,
        6
    );
}

#[test]
fn the_rule_is_the_fixed_point_over_the_groups() {
    let path = prefixes(10);
    let view = view(1, WINDOW, 10, &[6, 7, 8, 9]);
    view.learn(2, Some(GroupKind::State), 0);
    view.group_stored(2, &[engine(5)]);
    assert_eq!(
        view.cap(&path, 10, 16),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
    view.group_stored(1, &[engine(2), engine(3), engine(4), engine(5)]);
    assert_eq!(
        view.cap(&path, 10, 16),
        Cap {
            depth: 6,
            by: Some(2)
        }
    );
}

#[test]
fn a_wider_group_block_is_read_at_the_main_block_it_ends_on() {
    let path = prefixes(12);
    let view = view(2, GroupKind::State, 12, &[]);
    view.learn(2, Some(GroupKind::State), 64);
    view.group_stored(2, &[engine(7)]);
    assert_eq!(view.cap(&path, 12, 16).depth, 8);
    assert_eq!(
        view.cap(&path, 7, 16).depth,
        0,
        "the block is not whole below 8"
    );
    view.group_stored(2, &[engine(11)]);
    assert_eq!(view.cap(&path, 12, 16).depth, 12);
    let wide = self::view(1, GroupKind::SlidingWindow { window: 128 }, 12, &[]);
    wide.learn(1, None, 64);
    wide.group_stored(1, &[engine(7), engine(11)]);
    assert_eq!(wide.cap(&path, 12, 16).depth, 12);
    wide.group_removed(1, &[engine(7)]);
    assert_eq!(
        wide.cap(&path, 12, 16).depth,
        0,
        "one group block is no tail"
    );
    wide.group_stored(1, &[engine(3)]);
    assert_eq!(
        wide.cap(&path, 12, 16).depth,
        4,
        "the leading run is one block"
    );
}

#[test]
fn a_group_the_rule_cannot_read_leaves_the_overlap_standing() {
    let path = prefixes(10);
    let unknown = view(3, GroupKind::Unknown, 10, &[9]);
    assert_eq!(
        unknown.cap(&path, 10, 16),
        Cap {
            depth: 10,
            by: None
        }
    );

    let odd_width = view(1, WINDOW, 10, &[9]);
    odd_width.learn(1, None, 24);
    assert_eq!(
        odd_width.cap(&path, 10, 16),
        Cap {
            depth: 10,
            by: None
        }
    );

    let far = view(MAX_GROUPS + 1, GroupKind::State, 10, &[9]);
    assert_eq!(
        far.cap(&path, 10, 16),
        Cap {
            depth: 10,
            by: None
        }
    );
    assert_eq!(
        far.groups()[0].placed,
        0,
        "nothing placed past the last bit"
    );
    assert_eq!(far.retained_blocks(), 0);

    let masked = view(1, GroupKind::SlidingWindow { window: 16 }, 10, &[]);
    masked.learn(2, Some(GroupKind::State), 0);
    assert_eq!(masked.stored(0b110, &[engine(9)]), (1, 0));
    assert_eq!(
        masked.cap(&path, 10, 16).depth,
        10,
        "both groups serve the depth"
    );
    assert_eq!(
        masked
            .groups()
            .iter()
            .map(|group| group.placed)
            .sum::<u64>(),
        2
    );
    masked.removed(0b010, &[engine(9)]);
    assert_eq!(
        masked.retained_blocks(),
        1,
        "the state group still holds it"
    );
    assert_eq!(
        masked.cap(&path, 10, 16),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
    masked.removed(0b100, &[engine(9)]);
    assert_eq!(masked.retained_blocks(), 0);

    let unplaced = WorkerGroups::new();
    unplaced.learn(1, Some(WINDOW), 0);
    assert_eq!(unplaced.group_stored(1, &[engine(9)]), (0, 1));
    assert_eq!(
        unplaced.cap(&path, 10, 16),
        Cap {
            depth: 10,
            by: None
        }
    );

    let empty = WorkerGroups::new();
    assert_eq!(
        empty.cap(&path, 10, 16),
        Cap {
            depth: 10,
            by: None
        }
    );
    assert_eq!(empty.cap(&path, 0, 16), Cap { depth: 0, by: None });
}

#[test]
fn a_group_that_placed_blocks_but_retains_none_on_the_path_serves_nothing() {
    let path = prefixes(10);
    let view = view(1, WINDOW, 10, &[9]);
    view.group_removed(1, &[engine(9)]);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(
        view.cap(&path, 10, 16),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
}

#[test]
fn the_depth_never_exceeds_the_path() {
    let view = view(1, WINDOW, 10, &[0, 1, 2, 3]);
    assert_eq!(view.cap(&prefixes(4), 10, 16).depth, 4);
    assert_eq!(view.cap(&[], 10, 16).depth, 0);
}

#[test]
fn a_second_copy_needs_a_second_removal_and_a_clear_keeps_the_groups() {
    let view = view(1, WINDOW, 4, &[0, 1]);
    assert_eq!(
        view.group_stored(1, &[engine(1)]),
        (1, 0),
        "the second copy places"
    );
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 2, "one copy of the block stays");
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[SequenceHash(7)]);
    assert_eq!(view.retained_blocks(), 1, "an unknown hash is nobody's");
    view.clear();
    assert_eq!((view.retained_blocks(), view.named_blocks()), (0, 0));
    assert!(view.knows(1), "the groups describe the model");
    assert!(!view.knows(2));
    assert_eq!(view.groups().len(), 1);
}

#[test]
fn the_first_width_after_a_clear_replaces_the_old_one() {
    let widths = |view: &WorkerGroups| view.groups().iter().map(|g| g.width).collect::<Vec<_>>();
    let view = state_groups(&[1, 2]);
    for index in [1, 2] {
        view.learn(index, None, 32);
    }
    view.clear();
    view.learn(1, Some(GroupKind::State), 0);
    assert_eq!(widths(&view), [32, 32], "none is named yet");
    view.learn(1, None, 16);
    assert_eq!(widths(&view), [16, 32]);
    view.learn(1, None, 24);
    view.learn(1, None, 16);
    view.learn(2, None, 16);
    assert_eq!(widths(&view), [24, 16], "each group keeps its own bit");
    view.learn(2, None, 48);
    view.learn(2, None, 32);
    assert_eq!(widths(&view), [24, 48], "the widest since the clear");
}

#[test]
fn a_later_kind_replaces_an_unknown_one_and_the_mask_is_per_group() {
    let view = view(1, GroupKind::Unknown, 4, &[]);
    view.learn(1, Some(GroupKind::State), 0);
    view.learn(1, Some(GroupKind::Unknown), 0);
    view.learn(1, None, 0);
    assert_eq!(view.groups()[0].kind, GroupKind::State);
    view.learn(2, Some(GroupKind::SlidingWindow { window: 32 }), 0);
    view.group_stored(1, &[engine(0)]);
    view.group_stored(2, &[engine(0)]);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.retained_blocks(), 1, "group 2 still retains the block");
    view.group_removed(2, &[engine(0)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn a_block_a_group_retains_outlives_its_main_copy() {
    let path = prefixes(4);
    let view = view(1, WINDOW, 4, &[0, 1, 2, 3]);
    view.main_removed(&[engine(3)]);
    assert_eq!(view.named_blocks(), 4, "the name lingers");
    view.main_stored(Some(engine(2)), &[(engine(3), ContentHash(103))]);
    assert_eq!(view.cap(&path, 4, 16).depth, 4);
    view.main_removed(&[engine(3), engine(2)]);
    view.group_removed(1, &[engine(3), engine(2)]);
    assert_eq!((view.retained_blocks(), view.named_blocks()), (2, 2));
    view.main_removed(&[engine(0)]);
    view.main_stored(None, &[(engine(0), ContentHash(100))]);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);
    view.main_stored(None, &[(engine(1), ContentHash(101))]);
    assert_eq!(
        view.cap(&path, 2, 16).depth,
        1,
        "block 1 moved to a root chain is another position"
    );
    assert_eq!(view.retained_blocks(), 2, "the membership moved, not lost");
}

#[test]
fn a_group_store_ahead_of_its_main_store_is_placed_when_the_main_store_comes() {
    let path = prefixes(4);
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);
    let tail: Vec<SequenceHash> = (0..4).map(engine).collect();
    assert_eq!(view.group_stored(1, &tail), (0, 4));
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (0, 4));
    assert_eq!(
        view.cap(&path, 4, 16).depth,
        4,
        "a group with nothing placed yet is left out"
    );
    let main: Vec<(SequenceHash, ContentHash)> = contents(4)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    assert_eq!(view.main_stored(None, &main[..2]), 2);
    assert_eq!(view.main_stored(Some(engine(1)), &main[2..]), 2);
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (4, 0));
    assert_eq!(view.groups()[0].placed, 4);
    assert_eq!(view.cap(&path, 4, 16).depth, 4);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(
        view.cap(&path, 4, 16).depth,
        0,
        "the window needs four blocks: block 0 gone, no tail and no leading run"
    );

    view.learn(2, Some(GroupKind::State), 0);
    view.group_stored(2, &[engine(7), engine(8)]);
    view.group_removed(2, &[engine(7)]);
    assert_eq!(view.pending_blocks(), 1);
    view.clear();
    assert_eq!(view.pending_blocks(), 0);
    for hash in 0..PENDING_CAP as u64 + 8 {
        view.group_stored(2, &[SequenceHash(hash)]);
    }
    assert_eq!(view.pending_blocks(), PENDING_CAP, "the wait is bounded");
    assert_eq!(view.dropped_blocks(), 8, "the dropped blocks are counted");
}

#[test]
fn the_restarts_wait_is_bounded() {
    let view = WorkerGroups::new();
    view.learn(0, Some(WINDOW), 64);
    let signal: Vec<SequenceHash> = (0..PENDING_CAP as u64 + 2).map(SequenceHash).collect();
    assert_eq!(
        view.waiting(0b1, &signal),
        PENDING_CAP,
        "the cap's worth wait"
    );
    assert_eq!(view.pending_blocks(), PENDING_CAP, "the wait is bounded");
    assert_eq!(view.dropped_blocks(), 2, "the dropped blocks are counted");
    assert_eq!(
        view.waiting(0b1, &signal[..2]),
        2,
        "a waiting block is re-marked, not dropped"
    );
    assert_eq!(view.dropped_blocks(), 2);
    drop(view);

    let cap = state_groups(&[1, 2, 3]);
    let c = ContentHash(101);
    let root = request_prefix_hashes(&[c]);
    let a = SequenceHash(PENDING_CAP as u64 + 10);
    let b = SequenceHash(PENDING_CAP as u64 + 11);
    cap.main_stored(None, &[(a, c)]);
    cap.main_stored(None, &[(b, c)]);
    cap.stored(0b1110, &[a, b]);
    cap.main_removed(&[b]);
    assert_eq!(
        cap.waiting(0b10, &signal[..PENDING_CAP - 1]),
        PENDING_CAP - 1
    );
    cap.restarted();
    assert_eq!(cap.pending_blocks(), PENDING_CAP);
    assert_eq!(cap.dropped_blocks(), 1);

    assert_eq!(cap.main_stored(None, &[(signal[0], c)]), 1);
    cap.group_stored(2, &[signal[0]]);
    assert_eq!(cap.waiting(0b1010, &[signal[0]]), 1);
    cap.restarted();
    assert_eq!(cap.pending_blocks(), PENDING_CAP);
    assert_eq!(cap.dropped_blocks(), 1);
    assert_eq!(cap.main_stored(None, &[(signal[0], c)]), 1);
    assert_eq!(cap.cap(&root, 1, 16).depth, 1);
}

#[test]
fn a_full_wait_takes_the_newest_blocks() {
    let (hash, c) = (engine(0), ContentHash(100));
    let others: Vec<SequenceHash> = (0..PENDING_CAP as u64)
        .map(|at| SequenceHash(at + 5_000))
        .collect();
    let view = state_groups(&[1]);
    assert_eq!(view.waiting(0b10, &others), PENDING_CAP);
    for round in 1..=3 {
        assert_eq!(view.group_stored(1, &[hash]), (0, 1));
        assert_eq!(view.pending_blocks(), PENDING_CAP);
        assert_eq!(view.main_stored(None, &[(hash, c)]), 1, "round {round}");
        view.group_removed(1, &[hash]);
        view.main_removed(&[hash]);
        assert_eq!(
            view.dropped_blocks(),
            1,
            "round {round} found the slot free"
        );
    }
    assert_eq!(view.main_stored(None, &[(others[0], c)]), 1, "an early one");

    view.clear();
    assert!(view.inner.read().newest.blocks.is_empty());
    assert_eq!(view.waiting(0b10, &others), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 1);
}

#[test]
fn turns_across_u32_max_wrap_keep_order_and_leave_cleanly() {
    assert_eq!(size_of::<Waiting>(), 8);
    let others: Vec<SequenceHash> = (0..PENDING_CAP as u64)
        .map(|at| SequenceHash(at + 5_000))
        .collect();
    let (early, late) = others.split_at(PENDING_CAP - NEWEST_CAP);
    let view = state_groups(&[1]);
    view.waiting(0b10, early);
    view.inner.write().newest.turn = u32::MAX - 2;
    view.waiting(0b10, &[engine(10), engine(11), engine(12), engine(13)]);
    assert_eq!(view.inner.read().newest.blocks.len(), 4);
    view.group_removed(1, &[engine(11)]);
    assert_eq!(view.inner.read().newest.blocks.len(), 3);
    view.waiting(0b10, &late[..NEWEST_CAP - 2]);
    assert_eq!(view.pending_blocks(), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 1);
    let inner = view.inner.read();
    assert!(!inner.pending.contains_key(&engine(10)), "oldest evicted");
    assert!(inner.pending.contains_key(&engine(12)));
    assert!(inner.pending.contains_key(&engine(13)));
}

#[test]
fn demoted_block_clears_its_turn_before_u32_max_rollover() {
    let blocks = |from: u64, n: usize| -> Vec<SequenceHash> {
        (from..from + n as u64).map(SequenceHash).collect()
    };
    let early = blocks(1_000, PENDING_CAP - NEWEST_CAP);
    let late = blocks(5_000_000, NEWEST_CAP);
    let view = state_groups(&[1]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late);
    view.group_removed(1, &early[..2]);
    view.waiting(0b10, &blocks(9_000_000, 2));
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending[&late[0]].turn, 0);
        assert_eq!(inner.pending[&late[1]].turn, 0);
    }
    view.inner.write().newest.turn = u32::MAX;
    view.waiting(0b10, &[SequenceHash(9_000_002)]);
    view.group_removed(1, &[late[1]]);
    assert_eq!(view.inner.read().newest.blocks.get(&2), Some(&late[4]));
    view.waiting(0b10, &blocks(9_000_003, 2));
    let inner = view.inner.read();
    assert!(!inner.pending.contains_key(&late[4]), "late[4] evicted");
    assert!(inner.pending.contains_key(&late[5]), "late[5] kept");
}

#[test]
fn a_full_wait_does_not_wear_out() {
    let others: Vec<SequenceHash> = (0..PENDING_CAP as u64)
        .map(|at| SequenceHash(at + 5_000))
        .collect();
    let block = |at: usize| (engine(at), ContentHash(100 + at as u64));
    for named in [false, true] {
        let view = state_groups(&[1]);
        view.waiting(0b10, &others);
        for _ in 0..=NEWEST_CAP {
            view.group_stored(1, &[engine(0)]);
            if named {
                view.main_stored(None, &[block(0)]);
                view.main_removed(&[engine(0)]);
            }
            view.group_removed(1, &[engine(0)]);
        }
        assert_eq!(view.dropped_blocks(), 1, "each found the first one's slot");
        for at in 0..8 {
            view.group_stored(1, &[engine(at)]);
        }
        assert_eq!(view.pending_blocks(), PENDING_CAP);
        assert_eq!(
            view.main_stored(None, &[0, 1, 2, 3, 4, 5, 6, 7].map(block)),
            8
        );
    }
}

#[test]
fn a_wait_with_free_slots_drops_no_block() {
    let blocks = |from: u64, n: usize| -> Vec<SequenceHash> {
        (from..from + n as u64).map(SequenceHash).collect()
    };
    let waiting = |view: &WorkerGroups, hashes: &[SequenceHash]| {
        let inner = view.inner.read();
        let waits = |hash: &&SequenceHash| inner.pending.contains_key(hash);
        hashes.iter().filter(waits).count()
    };
    let early = blocks(1_000, PENDING_CAP - NEWEST_CAP);
    let (late, more) = (blocks(5_000_000, NEWEST_CAP), blocks(9_000_000, 1_000));
    let view = state_groups(&[1]);
    view.waiting(0b10, &early);
    assert!(
        view.inner.read().newest.blocks.is_empty(),
        "no queue so far"
    );
    view.waiting(0b10, &late);
    view.group_removed(1, &early[..1_000]);
    assert_eq!(view.waiting(0b10, &more), 1_000);
    let dropped = (view.dropped_blocks(), waiting(&view, &late));
    assert_eq!(dropped, (0, NEWEST_CAP));
    assert_eq!(view.waiting(0b10, &blocks(7_000_000, 1)), 0);
    assert_eq!(waiting(&view, &late[..1_001]), 1_000);
    assert_eq!(waiting(&view, &late[1_000..1_001]), 0);

    let (again, others) = (SequenceHash(77), blocks(5_000_000, 100));
    let view = state_groups(&[1]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &[again]);
    view.waiting(0b10, &others);
    view.group_removed(1, &[again]);
    view.waiting(0b10, &[again]);
    view.waiting(0b10, &blocks(9_000_000, NEWEST_CAP - 50));
    let dropped = (view.dropped_blocks(), waiting(&view, &others));
    assert_eq!(dropped, (51, 49));
    let left = waiting(&view, &[again]);
    assert_eq!(left, 1, "it is as new as its last turn");
}

#[test]
fn removing_group_bits_reaches_pending_when_named_lacks_the_bit() {
    let (hash, c) = (engine(0), ContentHash(100));
    for lingers in [false, true] {
        let view = state_groups(&[1, 2]);
        view.main_stored(None, &[(hash, c)]);
        view.group_stored(1, &[hash]);
        if lingers {
            view.group_stored(2, &[hash]);
            view.main_removed(&[hash]);
        }
        view.waiting(0b10, &[hash]);
        view.group_removed(1, &[hash]);
        assert_eq!(view.pending_blocks(), 1, "named bit took first removal");
        view.group_removed(1, &[hash]);
        assert_eq!(view.pending_blocks(), 0, "pending bit took second removal");
        if lingers {
            assert_eq!(view.retained_blocks(), 1, "group 2 still holds it");
            view.group_removed(2, &[hash]);
        }
        assert_eq!(view.retained_blocks(), 0, "lingers={lingers}");
    }
    // 2 named copies + 1 waiting bit: named extra copy takes the first removal without touching pending.
    let view = state_groups(&[1]);
    view.main_stored(None, &[(hash, c)]);
    view.group_stored(1, &[hash, hash]);
    view.waiting(0b10, &[hash]);
    view.group_removed(1, &[hash]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[hash]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[hash]);
    assert_eq!(view.pending_blocks(), 0);
    // Multi-group removal spanning lingering (group 1) and pending (group 2) in one call.
    let view = state_groups(&[1, 2]);
    view.main_stored(None, &[(hash, c)]);
    view.group_stored(1, &[hash]);
    view.main_removed(&[hash]);
    view.waiting(0b100, &[hash]);
    view.removed(0b110, &[hash]);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.pending_blocks(), 0);
}

#[test]
fn removing_an_unknown_hash_does_not_allocate_pending() {
    let view = state_groups(&[1]);
    assert_eq!(view.inner.read().pending.capacity(), 0);
    view.group_removed(1, &[engine(0), engine(1)]);
    assert_eq!(view.inner.read().pending.capacity(), 0);
}

#[test]
fn full_wait_merges_existing_oldest_late_entries_before_evicting() {
    let blocks = |from: u64, n: usize| -> Vec<SequenceHash> {
        (from..from + n as u64).map(SequenceHash).collect()
    };
    let early = blocks(1_000, PENDING_CAP - NEWEST_CAP);
    let late = blocks(5_000_000, NEWEST_CAP);

    // 1. `waiting(0b01, &[y, x])` at PENDING_CAP: `x` (oldest late holding 0b10) keeps both bits, 1 eviction.
    let view = state_groups(&[0, 1]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late);
    let (x, y) = (late[0], SequenceHash(9_000_000));
    assert_eq!(view.waiting(0b01, &[y, x]), 1);
    assert_eq!(view.dropped_blocks(), 1, "one new hash costs one eviction");
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending.get(&x).map(|w| w.mask), Some(0b11));
        assert_eq!(inner.pending.get(&y).map(|w| w.mask), Some(0b01));
    }
    assert_eq!(view.main_stored(None, &[(x, ContentHash(1))]), 1);
    assert_eq!(view.cap(&[SequenceHash(1)], 1, 16).depth, 1);

    // 2. `waiting` at PENDING_CAP - 1: `&[x]` fits without refresh, while `&[y1, y2, x]` overflows room=1.
    let view = state_groups(&[0, 1]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late[..NEWEST_CAP - 1]);
    let turn_before = view.inner.read().pending[&x].turn;
    assert_eq!(view.waiting(0b01, &[x]), 1);
    assert_eq!(
        view.inner.read().pending[&x].turn,
        turn_before,
        "room >= hashes.len() needs no refresh"
    );
    let (y1, y2) = (SequenceHash(9_000_001), SequenceHash(9_000_002));
    assert_eq!(view.waiting(0b01, &[y1, y2, x]), 2);
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(
        view.inner.read().pending.get(&x).map(|w| w.mask),
        Some(0b11)
    );

    // 3. `stored(0b01, &[y, x])` at PENDING_CAP preserves oldest late `x` with both bits and 1 eviction,
    //    and leaves named/lingering hashes' pending turns untouched.
    let view = state_groups(&[0, 1]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late[..NEWEST_CAP - 1]);
    let turn_before = view.inner.read().pending[&x].turn;
    assert_eq!(view.stored(0b01, &[x]), (0, 1));
    assert_eq!(view.inner.read().pending[&x].turn, turn_before);
    assert_eq!(view.stored(0b01, &[y1, y2, x]), (0, 3));
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(
        view.inner.read().pending.get(&x).map(|w| w.mask),
        Some(0b11)
    );

    let view = state_groups(&[0, 1]);
    let (named_h, ling_h) = (late[0], late[1]);
    view.main_stored(
        None,
        &[(named_h, ContentHash(20)), (ling_h, ContentHash(21))],
    );
    view.group_stored(0, &[ling_h]);
    view.main_removed(&[ling_h]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late);
    let (t_named, t_ling) = {
        let inner = view.inner.read();
        (inner.pending[&named_h].turn, inner.pending[&ling_h].turn)
    };
    assert_eq!(view.stored(0b01, &[named_h, ling_h]), (2, 0));
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending[&named_h].turn, t_named);
        assert_eq!(inner.pending[&ling_h].turn, t_ling);
    }

    // 4. `restarted()` preserves oldest late `x` across both `by_engine` and `lingering`, and skips
    //    refresh when room >= named.len() + lingering.len().
    let view = state_groups(&[0, 1]);
    let z = SequenceHash(9_000_003);
    view.main_stored(
        None,
        &[
            (y, ContentHash(10)),
            (x, ContentHash(11)),
            (z, ContentHash(12)),
        ],
    );
    view.group_stored(0, &[y, x, z]);
    view.main_removed(&[z]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late[..NEWEST_CAP - 2]);
    view.restarted();
    assert_eq!(view.dropped_blocks(), 0);
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending.get(&x).map(|w| w.mask), Some(0b11));
        assert_eq!(inner.pending.get(&y).map(|w| w.mask), Some(0b01));
        assert_eq!(inner.pending.get(&z).map(|w| w.mask), Some(0b01));
    }

    let view = state_groups(&[0, 1]);
    view.main_stored(None, &[(x, ContentHash(30))]);
    view.group_stored(0, &[x]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late[..NEWEST_CAP - 1]);
    let turn_before = view.inner.read().pending[&x].turn;
    view.restarted();
    assert_eq!(view.inner.read().pending[&x].turn, turn_before);

    let view = state_groups(&[0, 1]);
    view.main_stored(
        None,
        &[
            (y1, ContentHash(40)),
            (y2, ContentHash(41)),
            (x, ContentHash(42)),
        ],
    );
    view.group_stored(0, &[y1, y2, x]);
    view.main_removed(&[y2]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late[..NEWEST_CAP - 1]);
    view.restarted();
    assert_eq!(view.dropped_blocks(), 1);
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending.get(&x).map(|w| w.mask), Some(0b11));
        assert_eq!(inner.pending.get(&y1).map(|w| w.mask), Some(0b01));
        assert_eq!(inner.pending.get(&y2).map(|w| w.mask), Some(0b01));
    }

    // `restarted()` with `lingering.is_empty()` at `PENDING_CAP` (`named + 0 > 0` vs `named * 0 == 0`).
    let view = state_groups(&[0, 1]);
    view.main_stored(None, &[(y, ContentHash(50)), (x, ContentHash(51))]);
    view.group_stored(0, &[y, x]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late);
    view.restarted();
    assert_eq!(view.dropped_blocks(), 1);
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending.get(&x).map(|w| w.mask), Some(0b11));
        assert_eq!(inner.pending.get(&y).map(|w| w.mask), Some(0b01));
    }
}

#[test]
fn full_wait_one_new_hash_beside_all_newest_late_entries_costs_one_eviction() {
    let blocks = |from: u64, n: usize| -> Vec<SequenceHash> {
        (from..from + n as u64).map(SequenceHash).collect()
    };
    let early = blocks(1_000, PENDING_CAP - NEWEST_CAP);
    let late = blocks(5_000_000, NEWEST_CAP);
    let y = SequenceHash(9_000_000);
    let mut batch = Vec::with_capacity(NEWEST_CAP + 1);
    batch.push(y);
    batch.extend_from_slice(&late);

    // 1. `waiting(0b01, &[y, X_0..X_{NEWEST_CAP-1}])`: 1 eviction (not domino cascade), returns NEWEST_CAP.
    let view = state_groups(&[0, 1]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late);
    assert_eq!(view.waiting(0b01, &batch), NEWEST_CAP);
    assert_eq!(view.dropped_blocks(), 1);
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending.get(&y).map(|w| w.mask), Some(0b01));
        assert!(!inner.pending.contains_key(&late[0]), "only oldest evicted");
        assert!(late[1..]
            .iter()
            .all(|h| inner.pending.get(h).map(|w| w.mask) == Some(0b11)));
    }
    // Re-merging an already-set bit (0b10) preserves 0b11 (kills `|=` -> `^=`).
    assert_eq!(view.waiting(0b10, &[late[1]]), 1);
    assert_eq!(
        view.inner.read().pending.get(&late[1]).map(|w| w.mask),
        Some(0b11)
    );

    // 2. `stored(0b01, &[y, X_0..X_{NEWEST_CAP-1}])`: 1 eviction, X_1.. keep 0b11, y keeps 0b01.
    let view = state_groups(&[0, 1]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late);
    assert_eq!(view.stored(0b01, &batch), (0, NEWEST_CAP + 1));
    assert_eq!(view.dropped_blocks(), 1);
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending.get(&y).map(|w| w.mask), Some(0b01));
        assert!(!inner.pending.contains_key(&late[0]));
        assert!(late[1..]
            .iter()
            .all(|h| inner.pending.get(h).map(|w| w.mask) == Some(0b11)));
    }

    // 3. `restarted()` with `y` + all `NEWEST_CAP` late entries in `by_engine`/`lingering` + a mask==0 entry.
    let view = state_groups(&[0, 1]);
    let mut main_pairs = Vec::with_capacity(NEWEST_CAP + 2);
    main_pairs.push((y, ContentHash(9_000_000)));
    for (idx, &h) in late.iter().enumerate() {
        main_pairs.push((h, ContentHash(5_000_000 + idx as u64)));
    }
    main_pairs.push((SequenceHash(9_999_999), ContentHash(9_999_999)));
    view.main_stored(None, &main_pairs);
    view.group_stored(0, &batch);
    // Move one late entry into `lingering` so both `by_engine` and `lingering` retain-paths run.
    view.main_removed(&[late[NEWEST_CAP - 1]]);
    view.waiting(0b10, &early);
    view.waiting(0b10, &late);
    view.restarted();
    assert_eq!(view.dropped_blocks(), 1);
    {
        let inner = view.inner.read();
        assert_eq!(inner.pending.get(&y).map(|w| w.mask), Some(0b01));
        assert!(!inner.pending.contains_key(&SequenceHash(9_999_999)));
        assert_eq!(
            late.iter()
                .filter(|h| inner.pending.get(h).map(|w| w.mask) == Some(0b11))
                .count(),
            NEWEST_CAP - 1
        );
    }
}

#[test]
fn a_block_under_a_parent_the_view_does_not_know_is_not_named() {
    let view = WorkerGroups::new();
    assert_eq!(
        view.main_stored(Some(engine(0)), &[(engine(1), ContentHash(101))]),
        0
    );
    assert_eq!((view.named_blocks(), view.unnamed_blocks()), (0, 1));
    view.main_stored(None, &[(engine(0), ContentHash(100))]);
    view.main_stored(Some(engine(0)), &[(engine(1), ContentHash(101))]);
    assert_eq!((view.named_blocks(), view.unnamed_blocks()), (2, 1));
    view.learn(1, Some(WINDOW), 0);
    view.group_stored(1, &[engine(0), engine(1)]);
    assert_eq!(view.cap(&prefixes(2), 2, 16).depth, 2);
}

#[test]
fn an_incomplete_view_leaves_the_overlap_standing_until_a_clear() {
    let path = prefixes(4);
    let view = view(1, WINDOW, 4, &[0]);
    assert_eq!(
        view.cap(&path, 4, 16).depth,
        1,
        "a complete view reads the window"
    );
    view.created_over(3);
    assert!(!view.is_complete());
    assert_eq!(view.cap(&path, 4, 16), Cap { depth: 4, by: None });
    view.clear();
    assert!(view.is_complete());
    view.created_over(0);
    assert!(
        view.is_complete(),
        "nothing indexed before the view: complete"
    );
    view.main_stored(Some(engine(9)), &[(engine(1), ContentHash(101))]);
    assert!(!view.is_complete(), "a block it could not name: incomplete");
}

#[test]
fn the_registry_counts_views_and_hands_them_out() {
    let views = GroupViews::new();
    assert!(views.is_empty());
    assert!(views.get(7).is_none());
    let first = views.get_or_create(7);
    let again = views.get_or_create(7);
    assert!(Arc::ptr_eq(&first, &again));
    assert_eq!(views.len(), 1);
    first.main_stored(
        None,
        &[(engine(0), ContentHash(100)), (engine(1), ContentHash(101))],
    );
    first.learn(1, Some(GroupKind::State), 0);
    first.group_stored(1, &[engine(0), engine(1)]);
    assert_eq!(views.retained_blocks(), 2);
    views.remove(7);
    views.remove(7);
    assert!(views.is_empty());
    assert!(views.get(7).is_none());
}

#[test]
fn the_registry_is_a_table_by_worker_id() {
    let views = GroupViews::new();
    let far = views.get_or_create(300);
    let near = views.get_or_create(2);
    assert_eq!(views.len(), 2);
    {
        let table = views.read();
        assert!(std::ptr::eq(table.view(300).expect("the far view"), &*far));
        assert!(std::ptr::eq(table.view(2).expect("the near view"), &*near));
        assert!(table.view(1).is_none(), "an id never given a view");
        assert!(table.view(4096).is_none(), "an id past the table's end");
    }
    views.remove(2);
    assert_eq!(views.len(), 1);
    assert!(views.read().view(2).is_none());
    assert!(views.read().view(300).is_some(), "the far view stays");
}

#[test]
fn a_bucket_of_the_group_maps_does_not_follow_from_the_key_alone() {
    use std::hash::BuildHasher;

    use crate::keyed::cases;

    let inv = cases::inverse(0xF135_7AEA_2E62_A9C5);
    let keys: Vec<SequenceHash> = (1..=512u64)
        .map(|j| SequenceHash(j.wrapping_mul(inv)))
        .collect();
    for word in cases::words(16) {
        let hash = KeyedHash(word);
        let buckets: std::collections::HashSet<u64> =
            keys.iter().map(|key| hash.hash_one(key) & 1023).collect();
        assert!(
            buckets.len() * 2 > keys.len(),
            "{} buckets of 1024 for {} keys",
            buckets.len(),
            keys.len()
        );
        let mut map: KeyedMap<SequenceHash, u16> = HashMap::with_hasher(hash);
        for (at, &key) in keys.iter().enumerate() {
            assert_eq!(map.insert(key, at as u16), None);
        }
        for (at, key) in keys.iter().enumerate() {
            assert_eq!(map.get(key), Some(&(at as u16)));
        }
    }
}

fn state_groups(groups: &[u32]) -> WorkerGroups {
    let view = WorkerGroups::new();
    for &g in groups {
        view.learn(g, Some(GroupKind::State), 0);
    }
    view
}

#[test]
fn moving_a_single_retained_block_updates_cap_without_adding_extra_copies() {
    let c = ContentHash(101);
    let (chain, root) = (prefixes(2), request_prefix_hashes(&[c]));
    let view = view(1, GroupKind::State, 2, &[1]);

    view.main_stored(None, &[(engine(1), c)]);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&chain, 2, 16).depth, 0);
    assert_eq!(view.cap(&root, 1, 16).depth, 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.cap(&root, 1, 16).depth, 0);

    view.main_stored(Some(engine(0)), &[(engine(1), c)]);
    assert_eq!(view.retained_blocks(), 0);

    view.group_stored(1, &[engine(1), engine(1)]);
    view.main_stored(Some(engine(0)), &[(engine(1), c)]);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.cap(&chain, 2, 16).depth, 2);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn moving_a_retained_block_migrates_extra_copies_to_the_new_prefix() {
    let c = ContentHash(101);
    let (chain, root) = (prefixes(2), request_prefix_hashes(&[c]));
    for linger in [false, true] {
        let view = view(1, GroupKind::State, 2, &[1]);
        if linger {
            view.main_removed(&[engine(1)]);
        }
        assert_eq!(view.group_stored(1, &[engine(1)]), (1, 0));
        view.main_stored(None, &[(engine(1), c)]);
        assert_eq!(view.cap(&chain, 2, 16).depth, 0);
        assert_eq!(view.cap(&root, 1, 16).depth, 1);
        view.group_removed(1, &[engine(1)]);
        assert_eq!(view.cap(&root, 1, 16).depth, 1, "linger={linger}");
        view.group_removed(1, &[engine(1)]);
        assert_eq!(view.retained_blocks(), 0);
    }
}

#[test]
fn moving_a_retained_block_leaves_no_stale_extra_copies_at_the_old_prefix() {
    let (c, chain) = (ContentHash(101), prefixes(2));
    for linger in [false, true] {
        let view = view(1, GroupKind::State, 2, &[1]);
        view.group_stored(1, &[engine(1)]);
        if linger {
            view.main_removed(&[engine(1)]);
        }
        view.main_stored(None, &[(engine(1), c)]);
        view.main_stored(Some(engine(0)), &[(engine(2), c)]);
        view.group_stored(1, &[engine(2)]);
        view.group_removed(1, &[engine(2)]);
        assert_eq!(view.cap(&chain, 2, 16).depth, 0, "linger={linger}");
        assert_eq!(view.retained_blocks(), 1);
    }
}

#[test]
fn moving_a_retained_block_onto_an_occupied_prefix_keeps_each_hash_copies() {
    let c = ContentHash(101);
    let (chain, root) = (prefixes(2), request_prefix_hashes(&[c]));
    let view = state_groups(&[1, 2, 3]);
    view.main_stored(None, &[(engine(0), ContentHash(100)), (engine(1), c)]);
    view.main_stored(None, &[(engine(2), c)]);
    view.main_stored(None, &[(engine(3), c)]);
    view.group_stored(1, &[engine(1), engine(1), engine(2), engine(2), engine(3)]);
    view.group_stored(2, &[engine(1), engine(1)]);
    view.group_stored(3, &[engine(2), engine(2)]);

    view.main_stored(None, &[(engine(1), c)]);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&chain, 2, 16).depth, 0);
    view.group_removed(1, &[engine(1), engine(1), engine(1)]);
    assert_eq!(view.cap(&root, 1, 16).depth, 1);
    view.group_removed(1, &[engine(3), engine(2)]);
    view.group_removed(2, &[engine(1)]);
    view.group_removed(3, &[engine(2)]);
    assert_eq!(view.cap(&root, 1, 16).depth, 1);
    view.group_removed(1, &[engine(2)]);
    assert_eq!(view.cap(&root, 1, 16).by, Some(1));
    assert_eq!(view.cap(&root, 1, 16).depth, 0);
    view.group_removed(2, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(3, &[engine(2)]);
    assert_eq!(view.retained_blocks(), 0);

    let capped = self::view(1, GroupKind::State, 2, &[]);
    capped.main_stored(None, &[(engine(2), c)]);
    capped.group_stored(1, &[engine(1); COPIES_CAP as usize + 2]);
    capped.group_stored(1, &[engine(2), engine(2)]);
    capped.main_stored(None, &[(engine(1), c)]);
    capped.group_removed(1, &[engine(2), engine(2)]);
    capped.group_removed(1, &[engine(1); COPIES_CAP as usize - 1]);
    assert_eq!(capped.cap(&root, 1, 16).depth, 1);
    capped.group_removed(1, &[engine(1)]);
    assert_eq!(capped.retained_blocks(), 0);
}

#[test]
fn clearing_or_restarting_forgets_shared_holders() {
    let c = ContentHash(101);
    for restart in [false, true] {
        let shared = state_groups(&[1]);
        shared.main_stored(None, &[(engine(1), c)]);
        shared.main_stored(None, &[(engine(2), c)]);
        shared.group_stored(1, &[engine(1), engine(2)]);
        if restart {
            shared.restarted();
            assert_eq!(shared.pending_blocks(), 2);
            assert_eq!(shared.main_stored(None, &[(engine(1), c)]), 1);
        } else {
            shared.clear();
            shared.main_stored(None, &[(engine(1), c)]);
            shared.group_stored(1, &[engine(1)]);
        }
        shared.group_removed(1, &[engine(1)]);
        assert_eq!(shared.retained_blocks(), 0, "restart={restart}");
    }
}

#[test]
fn replaying_a_shifted_chain_moves_each_block_once() {
    let c = ContentHash(101);
    let path = request_prefix_hashes(&[c, c, c]);
    let (a, b, c_eng) = (engine(0), engine(1), engine(2));

    for linger in [false, true] {
        let view = state_groups(&[1]);
        view.main_stored(None, &[(b, c), (c_eng, c)]);
        view.group_stored(1, &[b, b, c_eng, c_eng, c_eng]);
        if linger {
            view.main_removed(&[b, c_eng]);
        }
        view.main_stored(None, &[(a, c), (b, c), (c_eng, c)]);
        assert_eq!((view.named_blocks(), view.retained_blocks()), (3, 2));
        view.group_removed(1, &[c_eng, c_eng]);
        assert_eq!(view.cap(&path, 3, 16).depth, 3, "linger={linger}");
        view.group_removed(1, &[c_eng]);
        assert_eq!(view.cap(&path, 3, 16).depth, 2, "linger={linger}");
        view.group_removed(1, &[b]);
        assert_eq!(view.cap(&path, 3, 16).depth, 2, "linger={linger}");
        view.group_removed(1, &[b]);
        assert_eq!(view.retained_blocks(), 0, "linger={linger}");
    }

    for linger in [false, true] {
        let split = state_groups(&[1]);
        split.main_stored(None, &[(b, c)]);
        split.group_stored(1, &[b, b]);
        if linger {
            split.main_removed(&[b]);
        }
        assert_eq!(split.group_stored(1, &[a]), (0, 1));
        assert_eq!(split.main_stored(None, &[(a, c)]), 1);
        split.main_stored(Some(a), &[(b, c)]);
        assert_eq!(split.retained_blocks(), 2, "linger={linger}");
        split.group_removed(1, &[b]);
        assert_eq!(split.cap(&path, 2, 16).depth, 2, "linger={linger}");
        split.group_removed(1, &[b]);
        assert_eq!(split.cap(&path, 2, 16).depth, 1, "linger={linger}");
        split.group_removed(1, &[a]);
        assert_eq!(split.retained_blocks(), 0, "linger={linger}");
    }
}

#[test]
fn a_pending_block_named_at_a_retained_prefix_keeps_both_hashes() {
    let c = ContentHash(101);
    let path = request_prefix_hashes(&[c]);
    let (a, b) = (engine(0), engine(1));

    for (first, second, mid_named) in [(b, a, 1), (a, b, 2)] {
        let view = state_groups(&[1]);
        view.main_stored(None, &[(b, c)]);
        view.group_stored(1, &[b]);
        view.main_removed(&[b]);
        assert_eq!(view.group_stored(1, &[a]), (0, 1));
        assert_eq!(view.main_stored(None, &[(a, c)]), 1);
        view.group_removed(1, &[first]);
        assert_eq!(view.named_blocks(), mid_named);
        assert_eq!(view.cap(&path, 1, 16).depth, 1);
        view.group_removed(1, &[second]);
        assert_eq!((view.named_blocks(), view.retained_blocks()), (1, 0));
        assert_eq!(view.group_stored(1, &[b]), (0, 1));
        assert_eq!(view.retained_blocks(), 0);
    }

    let multi = state_groups(&[1, 2, 3]);
    multi.main_stored(None, &[(b, c)]);
    multi.stored(0b110, &[b]);
    multi.main_removed(&[b]);
    multi.main_stored(None, &[(a, c)]);
    multi.main_removed(&[a]);
    assert_eq!(multi.named_blocks(), 1);
    multi.main_stored(None, &[(a, c)]);
    multi.group_stored(3, &[a]);
    multi.group_removed(3, &[b]);
    assert_eq!(multi.cap(&path, 1, 16).depth, 1);
    multi.group_removed(1, &[b]);
    assert_eq!((multi.named_blocks(), multi.retained_blocks()), (2, 1));
    multi.group_removed(2, &[b]);
    assert_eq!(multi.named_blocks(), 1);
    assert_eq!(multi.group_stored(2, &[b]), (0, 1));
    multi.group_removed(3, &[a]);
    assert_eq!(multi.retained_blocks(), 0);
}
