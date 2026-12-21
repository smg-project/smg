//! Public-API invariants for hybrid KV cache group views (`GroupKind`, `WorkerGroups`,
//! `GroupViews`) and auxiliary APIs (`ChainBlockMap`, `ModelTrees`, `ReferenceIndexer`,
//! `TreeSnapshot`).

use std::sync::Arc;

use kv_index::{
    groups::MAX_GROUPS, request_prefix_hashes, snapshot::TreeSnapshot, Cap, ChainBlockMap,
    ChainIndex, ContentHash, GroupKind, GroupViews, ModelTrees, ReferenceIndexer, SequenceHash,
    StoredBlock, Tree, WorkerGroups,
};

mod common;
use common::{blocks_of, content};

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

fn chain_blocks(stream: u64, len: usize) -> Vec<StoredBlock> {
    let contents: Vec<_> = (0..len).map(|pos| content(stream, pos)).collect();
    blocks_of(&contents)
}

#[test]
fn chain_block_map_keeps_exact_three_quarter_load_capacity_on_batch_store() {
    let index = ChainIndex::new();
    let w1 = index.intern_worker("w1").expect("worker 1");
    let w2 = index.intern_worker("w2").expect("worker 2");

    let mut map1 = ChainBlockMap::new();
    assert_eq!(map1.len(), 0);
    assert_eq!(map1.capacity(), 0);

    let blocks13 = chain_blocks(1, 13);
    index
        .apply_stored(w1, &blocks13[..12], None, &mut map1)
        .expect("12-block batch store");
    assert_eq!(map1.len(), 12);
    assert_eq!(
        map1.capacity(),
        16,
        "12 blocks fit at exact 3/4 load in 16 slots without doubling"
    );

    index
        .apply_stored(
            w1,
            &blocks13[12..13],
            Some(blocks13[11].seq_hash),
            &mut map1,
        )
        .expect("13th block store");
    assert_eq!(map1.len(), 13);
    assert_eq!(
        map1.capacity(),
        32,
        "13th block exceeds 3/4 of 16 slots and grows capacity to 32"
    );
    assert_eq!(index.worker_block_count(w1), 13);

    let mut map2 = ChainBlockMap::new();
    let blocks25 = chain_blocks(2, 25);
    index
        .apply_stored(w2, &blocks25[..24], None, &mut map2)
        .expect("24-block batch store");
    assert_eq!(map2.len(), 24);
    assert_eq!(
        map2.capacity(),
        32,
        "24 blocks fit at exact 3/4 load in 32 slots without doubling"
    );

    index
        .apply_stored(
            w2,
            &blocks25[24..25],
            Some(blocks25[23].seq_hash),
            &mut map2,
        )
        .expect("25th block store");
    assert_eq!(map2.len(), 25);
    assert_eq!(
        map2.capacity(),
        64,
        "25th block exceeds 3/4 of 32 slots and grows capacity to 64"
    );
}

#[test]
fn model_trees_token_tree_count_tracks_distinct_token_trees_only() {
    let trees = ModelTrees::new(4);
    assert_eq!(trees.token_tree_count(), 0);
    assert_eq!(trees.string_tree_count(), 0);

    let _string_only = trees.string_tree_or_new("model-string");
    assert_eq!(trees.string_tree_count(), 1);
    assert_eq!(trees.token_tree_count(), 0);

    let model_a = trees.token_tree_or_new("model-a");
    assert_eq!(trees.token_tree_count(), 1);
    assert_eq!(trees.string_tree_count(), 1);

    let model_a_again = trees.token_tree_or_new("model-a");
    assert!(Arc::ptr_eq(&model_a, &model_a_again));
    assert_eq!(trees.token_tree_count(), 1);

    let _string_for_a = trees.string_tree_or_new("model-a");
    assert_eq!(trees.string_tree_count(), 2);
    assert_eq!(trees.token_tree_count(), 1);

    let model_b = trees.token_tree_or_new("model-b");
    assert!(!Arc::ptr_eq(&model_a, &model_b));
    assert_eq!(trees.token_tree_count(), 2);
    assert_eq!(trees.token_trees().len(), 2);
}

#[test]
fn reference_indexer_worker_block_count_tracks_stores_removals_and_clears() {
    let mut reference = ReferenceIndexer::new();
    assert_eq!(reference.worker_block_count(1), 0);
    assert_eq!(reference.worker_block_count(99), 0);

    let chain_w1 = chain_blocks(10, 2);
    assert_ne!(chain_w1[0].seq_hash, chain_w1[1].seq_hash);
    assert_ne!(chain_w1[0].content_hash, chain_w1[1].content_hash);

    reference
        .apply_stored(1, &chain_w1, None)
        .expect("2-block chain store");
    assert_eq!(reference.worker_block_count(1), 2);
    assert_eq!(reference.worker_block_count(99), 0);

    reference.apply_removed(1, &[chain_w1[1].seq_hash]);
    assert_eq!(reference.worker_block_count(1), 1);

    reference.apply_removed(1, &[chain_w1[0].seq_hash]);
    assert_eq!(reference.worker_block_count(1), 0);

    let chain_w2 = chain_blocks(11, 2);
    reference
        .apply_stored(2, &chain_w2, None)
        .expect("second worker store");
    assert_eq!(reference.worker_block_count(2), 2);

    reference.apply_cleared(2);
    assert_eq!(reference.worker_block_count(2), 0);

    let chain_w3 = chain_blocks(12, 2);
    reference
        .apply_stored(3, &chain_w3, None)
        .expect("third worker store");
    assert_eq!(reference.worker_block_count(3), 2);

    reference.remove_worker(3);
    assert_eq!(reference.worker_block_count(3), 0);
}

#[test]
fn tree_snapshot_total_edge_bytes_sums_utf8_edge_lengths_across_round_trip() {
    let empty = TreeSnapshot::empty();
    assert_eq!(empty.node_count(), 0);
    assert_eq!(empty.total_edge_bytes(), 0);

    let empty_tree_snapshot = Tree::new().snapshot();
    assert_eq!(empty_tree_snapshot.node_count(), 1);
    assert_eq!(empty_tree_snapshot.total_edge_bytes(), 0);

    let tree = Tree::new();
    tree.insert_text("hello world", "w1");
    tree.insert_text("hello café", "w2");
    tree.insert_text("日本語", "w1");
    tree.insert_text("🚀✨", "w2");

    // Shared prefix "hello " splits once, leaving six nodes with 20 chars and 32 UTF-8 bytes.
    let expected_bytes =
        "hello ".len() + "world".len() + "café".len() + "日本語".len() + "🚀✨".len();
    assert_eq!(expected_bytes, 32);

    let snapshot = tree.snapshot();
    assert_eq!(snapshot.node_count(), 6);
    assert_eq!(snapshot.total_edge_bytes(), expected_bytes);

    let encoded = snapshot.to_bytes().expect("serialize snapshot");
    let decoded = TreeSnapshot::from_bytes(&encoded).expect("deserialize snapshot");
    assert_eq!(decoded, snapshot);
    assert_eq!(decoded.total_edge_bytes(), expected_bytes);

    let rebuilt = Tree::from_snapshot(&decoded);
    let round_tripped = rebuilt.snapshot();
    assert_eq!(round_tripped.node_count(), 6);
    assert_eq!(round_tripped.total_edge_bytes(), expected_bytes);
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("hello café")
            .matched_char_count,
        10
    );
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("日本語")
            .matched_char_count,
        3
    );
    assert_eq!(
        rebuilt.match_prefix_with_counts("🚀✨").matched_char_count,
        2
    );
}
