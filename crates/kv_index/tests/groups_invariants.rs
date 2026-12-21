//! Public-API invariants for hybrid KV cache group views (`GroupKind`, `WorkerGroups`,
//! and `GroupViews`).

use std::sync::Arc;

use kv_index::{
    groups::MAX_GROUPS, request_prefix_hashes, Cap, ContentHash, GroupKind, GroupViews,
    SequenceHash, WorkerGroups,
};

fn contents(blocks: usize) -> Vec<ContentHash> {
    (0..blocks as u64).map(|at| ContentHash(100 + at)).collect()
}

fn engine(position: usize) -> SequenceHash {
    SequenceHash(1000 + position as u64)
}

fn main_blocks(blocks: usize) -> Vec<(SequenceHash, ContentHash)> {
    contents(blocks)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect()
}

fn prefixes(blocks: usize) -> Vec<SequenceHash> {
    request_prefix_hashes(&contents(blocks))
}

#[test]
fn only_main_group_kind_reports_is_main() {
    assert!(GroupKind::Main.is_main());
    assert!(!GroupKind::State.is_main());
    assert!(!GroupKind::Unknown.is_main());
    assert!(!GroupKind::SlidingWindow { window: 0 }.is_main());
    assert!(!GroupKind::SlidingWindow { window: 64 }.is_main());
}

#[test]
fn zero_token_sliding_window_leaves_overlap_uncapped() {
    let view = WorkerGroups::new();
    view.main_stored(None, &main_blocks(4));
    view.learn(1, Some(GroupKind::SlidingWindow { window: 0 }), 0);
    assert_eq!(view.group_stored(1, &[engine(0)]), (1, 0));
    assert_eq!(view.cap(&prefixes(4), 4, 16), Cap { depth: 4, by: None });
}

#[test]
fn learning_a_new_known_kind_replaces_an_earlier_known_kind() {
    let view = WorkerGroups::new();
    view.learn(1, Some(GroupKind::SlidingWindow { window: 32 }), 0);
    view.learn(1, Some(GroupKind::SlidingWindow { window: 64 }), 0);
    assert_eq!(
        view.groups()[0].kind,
        GroupKind::SlidingWindow { window: 64 }
    );
    view.learn(1, Some(GroupKind::State), 0);
    assert_eq!(view.groups()[0].kind, GroupKind::State);
    view.learn(1, Some(GroupKind::Unknown), 0);
    assert_eq!(view.groups()[0].kind, GroupKind::State);
}

#[test]
fn moving_a_retained_block_to_a_new_prefix_transfers_its_group_credit() {
    let view = WorkerGroups::new();
    let blocks = main_blocks(2);
    let (e1, c1) = blocks[1];
    view.main_stored(None, &blocks);
    view.learn(1, Some(GroupKind::State), 0);
    assert_eq!(view.group_stored(1, &[e1]), (1, 0));

    let old_path = prefixes(2);
    let moved_path = request_prefix_hashes(&[c1]);
    assert_eq!(view.cap(&old_path, 2, 16), Cap { depth: 2, by: None });
    assert_eq!(
        view.cap(&moved_path, 1, 16),
        Cap {
            depth: 0,
            by: Some(1),
        }
    );

    view.main_stored(None, &[(e1, c1)]);
    assert_eq!(
        view.cap(&old_path, 2, 16),
        Cap {
            depth: 0,
            by: Some(1),
        }
    );
    assert_eq!(view.cap(&moved_path, 1, 16), Cap { depth: 1, by: None });

    view.group_removed(1, &[e1]);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(
        view.cap(&moved_path, 1, 16),
        Cap {
            depth: 0,
            by: Some(1),
        }
    );
}

#[test]
fn empty_store_mask_counts_every_block_as_unplaced() {
    let view = WorkerGroups::new();
    let hashes = [engine(0), engine(1)];
    assert_eq!(view.stored(0, &hashes), (0, 2));
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (0, 0));

    view.main_stored(None, &main_blocks(2));
    assert_eq!(view.stored(0, &hashes), (0, 2));
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (0, 0));
}

#[test]
fn duplicate_group_stores_saturate_at_eight_copies() {
    let view = WorkerGroups::new();
    view.main_stored(None, &main_blocks(1));
    view.learn(1, Some(GroupKind::State), 0);
    for _ in 0..10 {
        assert_eq!(view.group_stored(1, &[engine(0)]), (1, 0));
    }

    let path = prefixes(1);
    for _ in 0..7 {
        view.group_removed(1, &[engine(0)]);
    }
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&path, 1, 16), Cap { depth: 1, by: None });

    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(
        view.cap(&path, 1, 16),
        Cap {
            depth: 0,
            by: Some(1),
        }
    );
}

#[test]
fn unplaced_group_stores_are_counted_even_after_main_places_them() {
    let view = WorkerGroups::new();
    view.learn(1, Some(GroupKind::State), 0);
    assert_eq!(view.group_stored(1, &[engine(0), engine(1)]), (0, 2));
    assert_eq!((view.groups()[0].placed, view.groups()[0].unplaced), (0, 2));

    assert_eq!(view.main_stored(None, &main_blocks(2)), 2);
    assert_eq!((view.groups()[0].placed, view.groups()[0].unplaced), (2, 2));
    assert_eq!(view.cap(&prefixes(2), 2, 16), Cap { depth: 2, by: None });
}

#[test]
fn waiting_memberships_take_effect_when_main_names_them() {
    let view = WorkerGroups::new();
    view.learn(1, Some(GroupKind::State), 0);
    assert_eq!(view.waiting(0, &[engine(0)]), 0);
    assert_eq!(view.waiting(1 << 1, &[engine(0)]), 1);
    assert_eq!(view.pending_blocks(), 1);

    assert_eq!(view.main_stored(None, &main_blocks(2)), 1);
    assert_eq!((view.pending_blocks(), view.retained_blocks()), (0, 1));
    assert_eq!(view.groups()[0].placed, 1);
    assert_eq!(
        view.cap(&prefixes(2), 2, 16),
        Cap {
            depth: 1,
            by: Some(1),
        }
    );
}

#[test]
fn unnamed_blocks_counts_zero_initially_and_every_block_of_an_orphaned_store() {
    let view = WorkerGroups::new();
    assert_eq!(view.unnamed_blocks(), 0);
    assert_eq!(
        view.main_stored(
            Some(engine(0)),
            &[(engine(1), ContentHash(101)), (engine(2), ContentHash(102))],
        ),
        0
    );
    assert_eq!(view.unnamed_blocks(), 2);
    assert!(!view.is_complete());
}

#[test]
fn three_group_fixed_point_attributes_cap_to_the_group_that_zeroes_depth() {
    let view = WorkerGroups::new();
    view.main_stored(None, &main_blocks(5));
    for (group, retained) in [(1, [1, 3, 4]), (2, [0, 2, 4]), (3, [1, 2, 3])] {
        view.learn(group, Some(GroupKind::State), 0);
        let hashes = retained.map(engine);
        assert_eq!(view.group_stored(group, &hashes), (hashes.len(), 0));
    }
    // Pass 1 cuts 5 -> 4 via group 3, pass 2 cuts 4 -> 3 via group 2, and pass 3
    // cuts 3 -> 2 (group 1), 2 -> 1 (group 2), then 1 -> 0 via group 3.
    assert_eq!(
        view.cap(&prefixes(5), 5, 16),
        Cap {
            depth: 0,
            by: Some(3),
        }
    );
}

#[test]
fn group_index_at_max_groups_is_ignored_while_last_bit_participates() {
    let view = WorkerGroups::new();
    view.main_stored(None, &main_blocks(2));
    let path = prefixes(2);

    view.learn(MAX_GROUPS, Some(GroupKind::State), 0);
    assert_eq!(view.group_stored(MAX_GROUPS, &[engine(0)]), (0, 1));
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.cap(&path, 2, 16), Cap { depth: 2, by: None });
    view.group_removed(MAX_GROUPS, &[engine(0)]);

    let last = MAX_GROUPS - 1;
    view.learn(last, Some(GroupKind::State), 0);
    assert_eq!(view.group_stored(last, &[engine(0)]), (1, 0));
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(
        view.cap(&path, 2, 16),
        Cap {
            depth: 1,
            by: Some(last),
        }
    );
}

#[test]
fn group_views_reports_non_empty_and_returns_registered_worker() {
    let views = GroupViews::new();
    assert!(views.is_empty());
    let created = views.get_or_create(7);
    assert!(!views.is_empty());
    let found = views.get(7).expect("registered worker should have a view");
    assert!(Arc::ptr_eq(&found, &created));
    views.remove(7);
    assert!(views.is_empty());
    assert!(views.get(7).is_none());
}
