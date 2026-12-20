use kv_index::{compute_request_content_hashes, ContentHash, GroupCap, WorkerGroups};
use smg_grand_central::engine::CacheIndex;
use smg_worker::{
    common_proto::{kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent},
    kv_events::apply::{apply_cleared, apply_event, apply_events, WorkerIndexState},
};

use super::KvIndex;

const TOKENS: [u32; 4] = [10, 20, 30, 40];

fn block(hash: i64, tokens: &[u32]) -> KvBlock {
    KvBlock {
        block_hash: hash,
        token_ids: tokens.to_vec(),
        block_size: tokens.len() as i32,
        ..Default::default()
    }
}

fn stored_event(hash: i64, tokens: &[u32]) -> KvBlocksStored {
    KvBlocksStored {
        blocks: vec![block(hash, tokens)],
        ..Default::default()
    }
}

fn removed_event(hash: i64) -> KvBlocksRemoved {
    KvBlocksRemoved {
        block_hashes: vec![hash],
        ..Default::default()
    }
}

fn routable(indexer: &KvIndex, worker: u32, hashes: &[ContentHash]) -> bool {
    indexer
        .find_matches(hashes, false)
        .scores
        .get(&worker)
        .is_some_and(|&depth| depth > 0)
}

fn store_event(stored: KvBlocksStored) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(stored)),
    }
}

fn remove_event(removed: KvBlocksRemoved) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(removed)),
    }
}

fn group_store(
    group: u32,
    kind: Option<&str>,
    window: Option<u32>,
    hashes: &[i64],
) -> KvCacheEvent {
    store_event(KvBlocksStored {
        blocks: hashes
            .iter()
            .map(|&hash| KvBlock {
                block_hash: hash,
                token_ids: Vec::new(),
                block_size: 4,
                lora_id: None,
                cache_level: None,
                ..Default::default()
            })
            .collect(),
        parent_block_hash: None,
        group_idx: Some(group),
        kv_cache_spec_kind: kind.map(str::to_string),
        kv_cache_spec_sliding_window: window,
        ..Default::default()
    })
}

fn capped(
    indexer: &KvIndex,
    worker: u32,
    hashes: &[ContentHash],
    block_size: usize,
) -> (Option<u32>, Vec<GroupCap>) {
    let mut overlap = indexer.find_matches(hashes, false);
    let caps = indexer.cap_by_groups(hashes, block_size, &mut overlap);
    (overlap.scores.get(&worker).copied(), caps)
}

#[test]
fn non_main_attention_groups_are_kept_in_the_worker_view() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut full = stored_event(1, &TOKENS);
    full.group_idx = Some(0);
    full.kv_cache_spec_kind = Some("full_attention".to_string());
    let mut second = stored_event(2, &[50, 60, 70, 80]);
    second.parent_block_hash = Some(1);
    let batch = [
        group_store(1, Some("sliding_window"), Some(5), &[1, 2]),
        store_event(full),
        store_event(second),
    ];
    apply_events(&batch, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2, "the main chain alone is indexed");
    assert_eq!(indexer.groups().len(), 1);
    let view = indexer.groups().get(w1).expect("the view");
    assert_eq!(view.retained_blocks(), 2, "both window blocks placed");
    assert_eq!(
        (
            wb.counters.group_stores,
            wb.counters.group_blocks,
            wb.counters.group_unplaced
        ),
        (1, 2, 0)
    );

    let hashes = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert_eq!(capped(&indexer, w1, &hashes, 4), (Some(2), Vec::new()));

    let mut gone = removed_event(2);
    gone.group_idx = Some(1);
    apply_event(&remove_event(gone), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(wb.counters.group_removals, 1);
    let (depth, caps) = capped(&indexer, w1, &hashes, 4);
    assert_eq!(depth, Some(1));
    assert_eq!(
        caps,
        vec![GroupCap {
            worker: w1,
            uncapped: 2,
            capped: 1,
            group: 1
        }]
    );
    let request: Vec<u64> = hashes.iter().map(|hash| hash.0).collect();
    let mut kept = Vec::new();
    indexer.deepest_into(&request, 4, &[1 << w1], 16, &mut |_| 0, &mut kept);
    assert_eq!(kept, [(w1, 1)]);

    let mut later = stored_event(2, &[]);
    later.group_idx = Some(1);
    later.blocks[0].token_ids.clear();
    apply_event(&store_event(later), w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 2);
    assert_eq!(capped(&indexer, w1, &hashes, 4).0, Some(2));

    apply_event(&group_store(1, None, None, &[77]), w1, &indexer, &mut wb);
    assert_eq!(
        (wb.counters.group_blocks, wb.counters.group_unplaced),
        (3, 1)
    );

    let mut main_gone = removed_event(2);
    main_gone.group_idx = Some(0);
    apply_event(&remove_event(main_gone), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(view.named_blocks(), 2);
    apply_cleared(w1, &indexer, &mut wb);
    assert_eq!((view.retained_blocks(), view.named_blocks()), (0, 0));
    assert!(view.knows(1));

    indexer.remove_worker(w1, wb.blocks);
    assert!(indexer.groups().is_empty());
}

#[test]
fn a_group_store_is_placed_whichever_side_of_the_main_store_it_comes() {
    let hashes = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    let mut second = stored_event(2, &[50, 60, 70, 80]);
    second.parent_block_hash = Some(1);

    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            store_event(stored_event(1, &TOKENS)),
            store_event(second.clone()),
            group_store(1, Some("sliding_window"), Some(5), &[1, 2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = indexer.groups().get(w1).expect("the view");
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (2, 0));
    assert_eq!(
        (wb.counters.group_blocks, wb.counters.group_unplaced),
        (2, 0)
    );
    assert_eq!(capped(&indexer, w1, &hashes, 4), (Some(2), Vec::new()));

    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[group_store(1, Some("sliding_window"), Some(5), &[1, 2])],
        w1,
        &indexer,
        &mut wb,
    );
    let view = indexer.groups().get(w1).expect("the view");
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (0, 2));
    assert_eq!(
        (wb.counters.group_blocks, wb.counters.group_unplaced),
        (0, 2),
        "counted as they wait"
    );
    apply_events(
        &[store_event(stored_event(1, &TOKENS))],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(
        capped(&indexer, w1, &hashes, 4),
        (Some(1), Vec::new()),
        "one block named: the leading run"
    );
    apply_events(&[store_event(second)], w1, &indexer, &mut wb);
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (2, 0));
    assert_eq!(
        (wb.counters.group_blocks, wb.counters.group_unplaced),
        (2, 2),
        "placed as the main stores came"
    );
    assert_eq!(capped(&indexer, w1, &hashes, 4), (Some(2), Vec::new()));
}

#[test]
fn a_group_that_never_placed_a_block_leaves_the_overlap_standing() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(5), &[9]),
            store_event(stored_event(1, &TOKENS)),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(
        (wb.counters.group_blocks, wb.counters.group_unplaced),
        (0, 1)
    );
    let hashes = compute_request_content_hashes(&TOKENS, 4);
    assert_eq!(capped(&indexer, w1, &hashes, 4), (Some(1), Vec::new()));

    apply_event(
        &group_store(2, Some("chunked_local"), None, &[1]),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(capped(&indexer, w1, &hashes, 4), (Some(1), Vec::new()));
    apply_event(
        &group_store(3, Some("mamba"), None, &[1]),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(capped(&indexer, w1, &hashes, 4).0, Some(1));
    let mut gone = removed_event(1);
    gone.group_idx = Some(3);
    apply_event(&remove_event(gone), w1, &indexer, &mut wb);
    let (depth, caps) = capped(&indexer, w1, &hashes, 4);
    assert_eq!(depth, None, "capped to nothing: no longer a holder");
    assert_eq!(caps[0].capped, 0);
    assert_eq!(
        indexer.current_size(),
        1,
        "the index still holds the main block"
    );
}

#[test]
fn a_view_created_after_the_first_main_stores_caps_nothing_until_a_clear() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[store_event(stored_event(1, &TOKENS))],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(indexer.groups().is_empty());
    let mut second = stored_event(2, &[50, 60, 70, 80]);
    second.parent_block_hash = Some(1);
    apply_events(
        &[
            store_event(second),
            group_store(1, Some("sliding_window"), Some(5), &[2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = indexer.groups().get(w1).expect("the view");
    assert!(!view.is_complete());
    assert_eq!(
        view.named_blocks(),
        0,
        "block 2 hangs on a block the view never named"
    );
    assert_eq!(
        (wb.counters.group_unnamed, wb.counters.group_view_late),
        (1, 1)
    );
    let hashes = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert_eq!(
        capped(&indexer, w1, &hashes, 4),
        (Some(2), Vec::new()),
        "the index's overlap stands"
    );

    apply_cleared(w1, &indexer, &mut wb);
    assert!(view.is_complete());
    let mut second = stored_event(2, &[50, 60, 70, 80]);
    second.parent_block_hash = Some(1);
    apply_events(
        &[
            store_event(stored_event(1, &TOKENS)),
            store_event(second),
            group_store(1, Some("sliding_window"), Some(5), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.named_blocks(), 2);
    let (depth, caps) = capped(&indexer, w1, &hashes, 4);
    assert_eq!(
        depth,
        Some(1),
        "the window's one block ends the hit at block 1"
    );
    assert_eq!(caps.len(), 1);
}

#[test]
fn a_nameless_group_store_is_counted_and_a_plain_worker_has_no_view() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut nameless = stored_event(1, &TOKENS);
    nameless.kv_cache_spec_kind = Some("sliding_window".to_string());
    apply_event(&store_event(nameless), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert_eq!(wb.counters.group_nameless, 1);
    apply_event(
        &store_event(stored_event(1, &TOKENS)),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 1);
    assert!(indexer.groups().is_empty(), "no view without a group");
    let hashes = compute_request_content_hashes(&TOKENS, 4);
    assert_eq!(capped(&indexer, w1, &hashes, 4), (Some(1), Vec::new()));
}

fn window_only_store(group: u32, hash: i64, parent: Option<i64>, tokens: &[u32]) -> KvCacheEvent {
    store_event(KvBlocksStored {
        blocks: vec![block(hash, tokens)],
        parent_block_hash: parent,
        group_idx: Some(group),
        kv_cache_spec_kind: Some("sliding_window".to_string()),
        kv_cache_spec_sliding_window: Some(64),
        ..Default::default()
    })
}

const SECOND: [u32; 4] = [50, 60, 70, 80];
const THIRD: [u32; 4] = [90, 91, 92, 93];

#[test]
fn a_view_created_late_is_complete_after_the_restart() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);
    let two = compute_request_content_hashes(&SECOND, 4);
    let three = compute_request_content_hashes(&THIRD, 4);
    apply_events(
        &[window_only_store(0, 1, None, &TOKENS)],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[group_store(0, Some("sliding_window"), Some(64), &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb
        .groups
        .clone()
        .expect("the hashes-only store gives a view");
    assert!(!view.is_complete(), "created over the signal's block");
    assert_eq!(wb.counters.group_view_late, 1);

    apply_events(
        &[window_only_store(0, 2, None, &SECOND)],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[group_store(0, Some("sliding_window"), Some(64), &[2])],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[window_only_store(0, 3, None, &THIRD)],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!((view.named_blocks(), view.retained_blocks()), (2, 1));

    let mut main = stored_event(2, &SECOND);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    assert!(view.is_complete(), "the restart cleared the names");
    assert_eq!(wb.counters.main_signal_dropped, 3);
    assert!(!routable(&indexer, w1, &one), "the signal's block went");
    assert!(routable(&indexer, w1, &two));
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(view.named_blocks(), 1, "the main group's block is named");
    assert_eq!(
        view.retained_blocks(),
        1,
        "the window group's membership came back with the name"
    );
    assert_eq!(
        capped(&indexer, w1, &two, 4).0,
        Some(1),
        "the path the engine serves keeps its credit"
    );

    let mut third = stored_event(3, &THIRD);
    third.group_idx = Some(1);
    third.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(third)], w1, &indexer, &mut wb);
    assert_eq!((view.named_blocks(), view.retained_blocks()), (2, 2));
    assert_eq!(capped(&indexer, w1, &three, 4).0, Some(1));
}

#[test]
fn the_signals_blocks_keep_the_window_groups_membership_across_the_restart() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);
    apply_events(
        &[window_only_store(0, 1, None, &TOKENS)],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.groups.is_none());

    let mut main = stored_event(1, &TOKENS);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("the restart makes the view");
    assert!(view.is_complete());
    assert_eq!(
        view.retained_blocks(),
        1,
        "the signal's block waited and was placed as the window group's"
    );

    let mut second = stored_event(2, &SECOND);
    second.group_idx = Some(1);
    second.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(
        &[
            group_store(0, Some("sliding_window"), Some(64), &[2]),
            store_event(second),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 2);
    assert_eq!(
        capped(&indexer, w1, &one, 4).0,
        Some(1),
        "the path the engine serves keeps its credit"
    );
}

#[test]
fn another_groups_memberships_survive_the_restart() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);
    let two = compute_request_content_hashes(&SECOND, 4);
    let placed_by = |view: &WorkerGroups, index: u32| {
        view.groups()
            .iter()
            .find(|group| group.index == index)
            .map_or(0, |group| group.placed)
    };
    apply_events(
        &[window_only_store(0, 1, None, &TOKENS)],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[group_store(2, Some("mamba"), None, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb
        .groups
        .clone()
        .expect("the hashes-only store gives a view");
    assert!(!view.is_complete(), "created over the signal's block");
    apply_events(
        &[window_only_store(0, 2, None, &SECOND)],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[group_store(2, Some("mamba"), None, &[2])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(
        (
            view.named_blocks(),
            view.retained_blocks(),
            view.pending_blocks()
        ),
        (1, 1, 1),
        "block 2 named and retained, block 1 waiting"
    );
    assert_eq!(placed_by(&view, 2), 1);

    let mut main = stored_event(2, &SECOND);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    assert!(view.is_complete(), "the restart cleared the names");
    assert_eq!(wb.counters.main_signal_dropped, 2);
    assert_eq!(
        (
            view.named_blocks(),
            view.retained_blocks(),
            view.pending_blocks()
        ),
        (1, 1, 1),
        "block 2 placed again, block 1 still waiting"
    );
    assert_eq!(
        placed_by(&view, 2),
        2,
        "the retained membership came back with the name (placed twice: before and after)"
    );
    assert_eq!(
        placed_by(&view, 0),
        1,
        "the signal group's seeded bit placed"
    );
    assert_eq!(
        capped(&indexer, w1, &two, 4).0,
        Some(1),
        "the state group reads block 2: the path keeps its credit"
    );

    let mut first = stored_event(1, &TOKENS);
    first.group_idx = Some(1);
    first.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(first)], w1, &indexer, &mut wb);
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (2, 0));
    assert_eq!((placed_by(&view, 2), placed_by(&view, 0)), (3, 2));
    assert_eq!(capped(&indexer, w1, &one, 4).0, Some(1));
}
