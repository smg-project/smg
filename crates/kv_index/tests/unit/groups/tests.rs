use super::*;
use crate::reference::request_prefix_hashes;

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
    assert_eq!(view.dropped_blocks(), 8, "the refused blocks are counted");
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
    assert_eq!(view.dropped_blocks(), 2, "the refused blocks are counted");
    assert_eq!(
        view.waiting(0b1, &signal[..2]),
        2,
        "a waiting block is re-marked, not refused"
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

#[test]
fn pending_duplicate_stores_survive_partial_removal_and_transfer_to_extra_copies() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    view.group_stored(1, &[engine(0)]);
    view.group_stored(1, &[engine(0)]);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(view.main_stored(None, &[(engine(0), ContentHash(100))]), 1);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.retained_blocks(), 0);

    view.group_stored(1, &[engine(1)]);
    view.group_stored(1, &[engine(1)]);
    assert_eq!(view.main_stored(None, &[(engine(1), ContentHash(101))]), 1);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 0);

    for _ in 0..(usize::from(COPIES_CAP) + 4) {
        view.group_stored(1, &[engine(2)]);
    }
    for _ in 0..(COPIES_CAP - 1) {
        view.group_removed(1, &[engine(2)]);
        assert_eq!(view.pending_blocks(), 1);
    }
    view.group_removed(1, &[engine(2)]);
    assert_eq!(view.pending_blocks(), 0);

    for _ in 0..(usize::from(COPIES_CAP) + 4) {
        view.group_stored(1, &[engine(3)]);
    }
    assert_eq!(view.main_stored(None, &[(engine(3), ContentHash(103))]), 1);
    for _ in 0..(COPIES_CAP - 1) {
        view.group_removed(1, &[engine(3)]);
        assert_eq!(view.retained_blocks(), 1);
    }
    view.group_removed(1, &[engine(3)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(4), ContentHash(104))]);
    for _ in 0..(usize::from(COPIES_CAP) + 4) {
        view.group_stored(1, &[engine(4)]);
    }
    for _ in 0..(COPIES_CAP - 1) {
        view.group_removed(1, &[engine(4)]);
        assert_eq!(view.retained_blocks(), 1);
    }
    view.group_removed(1, &[engine(4)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn clear_and_restarted_handle_pending_extra_copies_consistently() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    view.group_stored(1, &[engine(0)]);
    view.group_stored(1, &[engine(0)]);
    view.clear();
    assert_eq!(view.pending_blocks(), 0);
    view.group_stored(1, &[engine(0)]);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 0);

    view.main_stored(None, &[(engine(1), ContentHash(101))]);
    view.group_stored(1, &[engine(1)]);
    view.group_stored(1, &[engine(1)]);
    view.restarted();
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(view.retained_blocks(), 0);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(view.main_stored(None, &[(engine(1), ContentHash(101))]), 1);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(2), ContentHash(102))]);
    view.group_stored(1, &[engine(2)]);
    view.group_stored(1, &[engine(2)]);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(2), ContentHash(102))]), 1);
    view.group_removed(1, &[engine(2)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(2)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(5), ContentHash(105))]);
    view.group_stored(1, &[engine(5), engine(5)]);
    assert_eq!(view.waiting(mask_of(1), &[engine(5)]), 1);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(5), ContentHash(105))]), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(6), ContentHash(106))]);
    view.group_stored(1, &[engine(6)]);
    assert_eq!(view.waiting(mask_of(1), &[engine(6)]), 1);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(6), ContentHash(106))]), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn restarted_preserves_per_engine_copy_ownership_at_shared_prefix() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    view.main_stored(None, &[(engine(3), ContentHash(103))]);
    view.group_stored(1, &[engine(3)]);
    view.group_stored(1, &[engine(4)]);
    view.group_stored(1, &[engine(4)]);
    assert_eq!(view.main_stored(None, &[(engine(4), ContentHash(103))]), 1);
    view.restarted();
    assert_eq!(view.pending_blocks(), 2);
    assert_eq!(view.retained_blocks(), 0);

    view.group_removed(1, &[engine(3)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(3)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(4)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(4)]);
    assert_eq!(view.pending_blocks(), 0);

    view.main_stored(None, &[(engine(5), ContentHash(105))]);
    view.group_stored(1, &[engine(5)]);
    view.group_stored(1, &[engine(6)]);
    view.group_stored(1, &[engine(6)]);
    assert_eq!(view.main_stored(None, &[(engine(6), ContentHash(105))]), 1);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(5), ContentHash(105))]), 1);
    assert_eq!(view.main_stored(None, &[(engine(6), ContentHash(105))]), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn restarted_respects_pending_cap_for_new_and_existing_hashes() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);
    view.learn(2, Some(WINDOW), 0);

    let existing = SequenceHash(0);
    let overflow = SequenceHash(PENDING_CAP as u64 + 1);
    view.main_stored(
        None,
        &[(existing, ContentHash(100)), (overflow, ContentHash(101))],
    );
    view.group_stored(1, &[existing, overflow]);
    view.group_stored(1, &[existing, overflow]);

    let pending_hashes: Vec<SequenceHash> = (0..PENDING_CAP as u64).map(SequenceHash).collect();
    assert_eq!(view.waiting(mask_of(2), &pending_hashes), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 0);

    view.restarted();
    assert_eq!(view.pending_blocks(), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(view.retained_blocks(), 0);

    assert_eq!(view.main_stored(None, &[(overflow, ContentHash(101))]), 0);
    assert_eq!(view.main_stored(None, &[(existing, ContentHash(100))]), 1);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[existing]);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&prefixes(1), 1, 16), Cap { depth: 1, by: None });
    view.group_removed(1, &[existing]);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(
        view.cap(&prefixes(1), 1, 16),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
    view.group_removed(2, &[existing]);
    assert_eq!(view.retained_blocks(), 0);

    // Confirm dropped `overflow` left no stale `pending_extra` count behind.
    view.main_removed(&[overflow]);
    view.group_removed(2, &[SequenceHash(1)]);
    assert_eq!(view.pending_blocks(), PENDING_CAP - 2);
    view.group_stored(1, &[overflow]);
    assert_eq!(view.pending_blocks(), PENDING_CAP - 1);
    view.group_removed(1, &[overflow]);
    assert_eq!(view.pending_blocks(), PENDING_CAP - 2);
}

#[test]
fn removing_pending_hash_from_unrelated_group_preserves_pending_and_copies() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);
    view.learn(2, Some(WINDOW), 0);

    view.group_stored(1, &[engine(0)]);
    view.group_removed(2, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 0);

    view.group_stored(1, &[engine(1)]);
    view.group_stored(1, &[engine(1)]);
    view.group_removed(2, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 0);
}

#[test]
fn restarted_orders_pending_overflow_deterministically_by_hash() {
    const FREE_SLOTS: usize = 8;
    const RETAINED: usize = 16;
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);
    let pending: Vec<SequenceHash> = (0..(PENDING_CAP - FREE_SLOTS) as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view.waiting(mask_of(1), &pending), PENDING_CAP - FREE_SLOTS);

    let base = PENDING_CAP as u64;
    let unretained = SequenceHash(base + 5);
    let hashes: Vec<SequenceHash> = (0..RETAINED as u64)
        .map(|offset| SequenceHash(base + 10 + offset))
        .collect();
    let mut main_blocks: Vec<(SequenceHash, ContentHash)> = hashes
        .iter()
        .rev()
        .enumerate()
        .map(|(idx, &hash)| (hash, ContentHash(200 + idx as u64)))
        .collect();
    main_blocks.push((unretained, ContentHash(102)));
    view.main_stored(None, &main_blocks);
    view.group_stored(1, &hashes);
    view.main_removed(&[hashes[0]]);

    view.restarted();
    assert_eq!(view.pending_blocks(), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), (RETAINED - FREE_SLOTS) as u64);
    for (idx, &hash) in hashes.iter().enumerate() {
        let want = usize::from(idx < FREE_SLOTS);
        assert_eq!(
            view.main_stored(None, &[(hash, ContentHash(300 + idx as u64))]),
            want,
            "hash at index {idx} survival mismatch"
        );
    }
    assert_eq!(view.main_stored(None, &[(unretained, ContentHash(102))]), 0);
}

#[test]
fn restarted_then_waiting_preserves_retained_and_signal_copies() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    // Production main_group_shown order: restarted() followed by waiting().
    view.main_stored(None, &[(engine(6), ContentHash(106))]);
    view.group_stored(1, &[engine(6)]);
    view.restarted();
    assert_eq!(view.waiting(mask_of(1), &[engine(6)]), 1);
    assert_eq!(view.main_stored(None, &[(engine(6), ContentHash(106))]), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(7), ContentHash(107))]);
    view.group_stored(1, &[engine(7), engine(7)]);
    view.restarted();
    assert_eq!(view.waiting(mask_of(1), &[engine(7)]), 1);
    assert_eq!(view.main_stored(None, &[(engine(7), ContentHash(107))]), 1);
    view.group_removed(1, &[engine(7)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(7)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(7)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn waiting_on_named_hash_preserves_retained_extra_copies() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    view.main_stored(None, &[(engine(8), ContentHash(108))]);
    view.group_stored(1, &[engine(8), engine(8)]);
    assert_eq!(view.waiting(mask_of(1), &[engine(8)]), 1);
    view.group_removed(1, &[engine(8)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(8)]);
    assert_eq!(view.retained_blocks(), 0);
}
