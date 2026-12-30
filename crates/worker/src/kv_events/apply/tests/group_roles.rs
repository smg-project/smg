//! What a cache group is to a worker: the main one, a window or a state group, or the stand-in of a main
//! group that has not shown yet.

use super::*;

pub(super) const MAIN: u32 = 0;
pub(super) const WINDOW: u32 = 1;
pub(super) const STATE: u32 = 2;

pub(super) struct Worker<I: BlockIndex> {
    pub(super) indexer: I,
    pub(super) state: WorkerIndexState<I::Held>,
}

impl Worker<KvIndex> {
    pub(super) fn new() -> Self {
        let indexer = KvIndex::chain();
        indexer.intern_worker("http://w0:8000").unwrap();
        Self {
            indexer,
            state: WorkerIndexState::default(),
        }
    }
}

impl<I: BlockIndex> Worker<I> {
    pub(super) fn apply(&mut self, events: &[KvCacheEvent]) {
        apply_events(events, 0, &self.indexer, &mut self.state);
    }

    pub(super) fn view(&self) -> Arc<WorkerGroups> {
        self.indexer.groups(0)
    }

    /// Blocks the groups hold: the ones placed on a main block, and the ones waiting for it.
    pub(super) fn group_blocks(&self) -> (usize, usize) {
        let view = self.view();
        (view.retained_blocks(), view.pending_blocks())
    }

    pub(super) fn indexed(&self, hash: i64) -> bool {
        self.state.blocks.contains_key(SequenceHash::from(hash))
    }
}

pub(super) fn window(hash: i64) -> KvCacheEvent {
    group_store(WINDOW, Some("sliding_window"), Some(4), &[hash])
}

pub(super) fn state(hash: i64) -> KvCacheEvent {
    group_store(STATE, Some("mamba"), None, &[hash])
}

pub(super) fn main(hash: i64) -> KvCacheEvent {
    main_store_in(MAIN, hash, &[hash as u32, 1, 2, 3])
}

pub(super) fn clear() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    }
}

pub(super) fn on_host(mut event: KvCacheEvent) -> KvCacheEvent {
    let host = Some(KvCacheTier::Host as i32);
    match &mut event.data {
        Some(kv_cache_event::Data::Stored(stored)) => stored.tier = host,
        Some(kv_cache_event::Data::Removed(removed)) => removed.tier = host,
        _ => {}
    }
    event
}

/// The depth the groups leave of a one-block hit on `hash`.
pub(super) fn depth(view: &WorkerGroups, hash: i64) -> u32 {
    let content = compute_request_content_hashes(&[hash as u32, 1, 2, 3], 4);
    view.cap(&request_prefix_hashes(&content), 1, 4).depth
}

/// A store of a block of eight tokens, the last block of its hash and that block's parent.
fn wide(group: u32, kind: &str, hash: i64) -> KvCacheEvent {
    let parent = hash as u32 - 1;
    store_event(KvBlocksStored {
        group_idx: Some(group),
        kv_cache_spec_kind: Some(kind.to_string()),
        kv_cache_spec_sliding_window: Some(64),
        ..stored_width(hash, 8, &[parent, 1, 2, 3, hash as u32, 1, 2, 3], None)
    })
}

/// The depth the groups leave of a hit on blocks 1 and 2.
pub(super) fn depth_of_two(view: &WorkerGroups) -> u32 {
    let content = compute_request_content_hashes(&[1, 1, 2, 3, 2, 1, 2, 3], 4);
    view.cap(&request_prefix_hashes(&content), 2, 4).depth
}

pub(super) fn main_after(hash: i64, parent: i64) -> KvCacheEvent {
    let mut stored = stored_event(hash, &[hash as u32, 1, 2, 3]);
    stored.group_idx = Some(MAIN);
    stored.kv_cache_spec_kind = Some("full_attention".to_string());
    stored.parent_block_hash = Some(parent);
    store_event(stored)
}

#[test]
fn a_wider_main_signal_does_not_shut_out_the_main_groups_blocks() {
    let mut worker = Worker::new();
    worker.apply(&[wide(WINDOW, "sliding_window", 2)]);
    assert_eq!(worker.state.block_of_record(), Some(8));
    worker.apply(&[main(1), main_after(2, 1)]);
    assert!(worker.indexed(1) && worker.indexed(2));
    assert_eq!(worker.state.block_of_record(), Some(4));
    assert_eq!(worker.group_blocks(), (1, 0));

    // Two groups were the signal, or one the view has no bit for.
    for signal in [&[WINDOW, STATE][..], &[u16::BITS]] {
        let mut worker = Worker::new();
        for &group in signal {
            worker.apply(&[wide(group, "mamba", 2)]);
        }
        worker.apply(&[main(1), main_after(2, 1)]);
        assert!(worker.indexed(1) && worker.indexed(2), "{signal:?}");
        assert!(!worker.view().knows(u16::BITS));
    }

    // The first width after the restart is held against the one before it, for the log.
    let mut worker = Worker::new();
    worker.apply(&[wide(WINDOW, "sliding_window", 2)]);
    let mut on_disk = main(1);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut on_disk.data {
        stored.tier = Some(KvCacheTier::Disk as i32);
    }
    worker.apply(&[on_disk]);
    assert_eq!(worker.state.block_of_record(), None);
    assert_eq!(worker.state.record_before_clear, 8);
}

#[test]
fn a_restart_keeps_the_kind_and_the_width_the_signals_stores_named() {
    let tokens = [1, 1, 2, 3];
    for kind in ["sliding_window", "mamba"] {
        let mut worker = Worker::new();
        worker.apply(&[wide(WINDOW, kind, 2), kindless_store(STATE, 9, &tokens)]);
        worker.apply(&[kindless_store(WINDOW, 8, &tokens)]);
        worker.apply(&[main(1), main_after(2, 1)]);
        assert_eq!(depth_of_two(&worker.view()), 2, "{kind} covers both blocks");
        assert!(!worker.view().knows(STATE), "no kind named it");
        worker.apply(&[removal_in(WINDOW, 2)]);
        assert_eq!(depth_of_two(&worker.view()), 0, "{kind} still bounds hits");
    }

    // Each of two groups keeps its own, and a store without its kind takes nothing away.
    let mut worker = Worker::new();
    worker.apply(&[
        window_only_store(WINDOW, 1, None, &tokens),
        kindless_store(WINDOW, 1, &tokens),
    ]);
    let mut other = window_only_store(STATE, 1, None, &tokens);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut other.data {
        stored.kv_cache_spec_kind = Some("mamba".to_string());
    }
    worker.apply(&[other]);
    worker.apply(&[main(1)]);
    let kinds: Vec<_> = worker
        .view()
        .groups()
        .iter()
        .map(|g| (g.index, g.kind, g.width))
        .collect();
    assert_eq!(
        kinds,
        [
            (WINDOW, GroupKind::SlidingWindow { window: 64 }, 4),
            (STATE, GroupKind::State, 4)
        ]
    );
}

#[test]
fn a_block_keeps_both_its_copies_while_it_waits_and_over_a_restart() {
    let signal = || window_only_store(WINDOW, 1, None, &[1, 1, 2, 3]);
    let gone = || removal_in(WINDOW, 1);
    for (stores, removals) in [
        ([signal(), signal()], [gone(), gone()]),
        ([signal(), on_host(signal())], [gone(), on_host(gone())]),
        ([signal(), window(1)], [gone(), gone()]),
        ([window(1), window(1)], [gone(), gone()]),
    ] {
        let mut worker = Worker::new();
        worker.apply(&stores[..1]);
        worker.apply(&stores[1..]);
        worker.apply(&[main(1)]);
        assert_eq!(worker.group_blocks(), (1, 0));
        worker.apply(&removals[..1]);
        assert_eq!(
            depth(&worker.view(), 1),
            1,
            "one of two is left: {stores:?}"
        );
        worker.apply(&removals[1..]);
        assert_eq!(worker.group_blocks(), (0, 0));
    }
}

/// The kind and width of each group of the worker's view.
fn named(worker: &Worker<KvIndex>) -> Vec<(u32, GroupKind, u32)> {
    let groups = worker.view().groups();
    groups.iter().map(|g| (g.index, g.kind, g.width)).collect()
}

fn signal(kind: &str, hash: i64) -> KvCacheEvent {
    let mut signal = window_only_store(WINDOW, hash, None, &[hash as u32, 1, 2, 3]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut signal.data {
        stored.kv_cache_spec_kind = Some(kind.to_string());
    }
    signal
}

#[test]
fn a_restart_takes_the_last_known_kind_of_a_signals_group() {
    let window = GroupKind::SlidingWindow { window: 64 };
    let mut foreign = signal("mamba", 2);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut foreign.data {
        stored.ownership = Some("kvcr".to_string());
    }
    let kindless = |hash: i64| kindless_store(WINDOW, hash, &[hash as u32, 1, 2, 3]);
    for (stores, kind) in [
        (
            vec![signal("sliding_window", 1), signal("mamba", 2)],
            GroupKind::State,
        ),
        // Behind a clear, with a store of the old engine that came late.
        (
            vec![
                signal("sliding_window", 1),
                clear(),
                signal("sliding_window", 3),
                signal("mamba", 2),
            ],
            GroupKind::State,
        ),
        // A store by hash names the kind too.
        (
            vec![
                signal("sliding_window", 1),
                clear(),
                group_store(WINDOW, Some("mamba"), None, &[2]),
            ],
            GroupKind::State,
        ),
        // A store of another cache names nothing here.
        (vec![signal("sliding_window", 1), foreign], window),
        // Neither an unknown kind nor none takes the known one away, also not behind a clear.
        (
            vec![signal("sliding_window", 1), signal("a_new_kind", 2)],
            window,
        ),
        (vec![signal("sliding_window", 1), kindless(2)], window),
        (
            vec![signal("sliding_window", 1), clear(), kindless(2)],
            window,
        ),
        (
            vec![signal("mamba", 1), clear(), signal("a_new_kind", 2)],
            GroupKind::State,
        ),
    ] {
        let mut worker = Worker::new();
        for store in &stores {
            worker.apply(std::slice::from_ref(store));
        }
        worker.apply(&[main(2)]);
        assert_eq!(named(&worker), [(WINDOW, kind, 4)], "{stores:?}");
    }
}

#[test]
fn a_restart_gives_each_group_the_width_its_own_stores_named() {
    let mut worker = Worker::new();
    worker.apply(&[signal("sliding_window", 1), wide(STATE, "mamba", 2)]);
    worker.apply(&[removal_in(WINDOW, 1), removal_in(STATE, 2)]);
    worker.apply(&[main(3)]);
    let sliding = GroupKind::SlidingWindow { window: 64 };
    let both = [(WINDOW, sliding, 4), (STATE, GroupKind::State, 8)];
    assert_eq!(named(&worker), both);
    worker.apply(&[window(3)]);
    assert_eq!(depth(&worker.view(), 3), 1, "block 3 covers its own width");

    // The widest since the last clear counts: another engine may be behind it.
    let mut worker = Worker::new();
    worker.apply(&[wide(WINDOW, "mamba", 2), clear()]);
    worker.apply(&[signal("mamba", 1), main(1)]);
    assert_eq!(named(&worker), [(WINDOW, GroupKind::State, 4)]);
    assert_eq!(depth(&worker.view(), 1), 1);

    // The engine behind a further clear has blocks of eight tokens, and the one behind that of four.
    worker.apply(&[clear(), wide(WINDOW, "mamba", 2)]);
    assert_eq!(named(&worker), [(WINDOW, GroupKind::State, 8)]);
    worker.apply(&[
        clear(),
        main(1),
        group_store(WINDOW, Some("mamba"), None, &[1]),
    ]);
    assert_eq!(named(&worker), [(WINDOW, GroupKind::State, 4)]);
    assert_eq!(depth(&worker.view(), 1), 1);
}

#[test]
fn a_removal_of_a_signals_group_takes_one_copy() {
    // The index has the block on the device, and the group a copy of its own on the host.
    let stores = [
        signal("sliding_window", 1),
        on_host(window(1)),
        removal_in(WINDOW, 1),
    ];
    for cut in 0..=stores.len() {
        let mut worker = Worker::new();
        let (first, second) = stores.split_at(cut);
        worker.apply(first);
        worker.apply(second);
        assert!(!worker.indexed(1), "cut at {cut}: the device copy went");
        assert_eq!(worker.state.counters.window_only_removals, 1);
        worker.apply(&[main(1)]);
        assert_eq!(
            depth(&worker.view(), 1),
            1,
            "cut at {cut}: the host copy is left"
        );
        worker.apply(&[on_host(removal_in(WINDOW, 1))]);
        assert_eq!(depth(&worker.view(), 1), 0, "cut at {cut}");
    }

    // The host copy goes first, and the index keeps the block.
    let mut worker = Worker::new();
    worker.apply(&[signal("sliding_window", 1), on_host(window(1))]);
    worker.apply(&[on_host(removal_in(WINDOW, 1))]);
    assert!(worker.indexed(1));
    assert_eq!(worker.group_blocks(), (0, 0));

    // The index has the host copy, and the device copy is the group's own.
    let mut worker = Worker::new();
    worker.apply(&[on_host(signal("sliding_window", 1)), window(1)]);
    worker.apply(&[removal_in(WINDOW, 1)]);
    assert!(worker.indexed(1));
    assert_eq!(worker.group_blocks(), (0, 0), "the group's own went");

    // One event names block 1 twice. The index has one or two copies of it, the group one of its own.
    for (indexed, left) in [(1, 0), (2, 1)] {
        let mut worker = Worker::new();
        worker.apply(&vec![signal("sliding_window", 1); indexed]);
        worker.apply(&[window(1), window(2)]);
        let mut gone = removed_event(1);
        gone.group_idx = Some(WINDOW);
        gone.block_hashes = vec![1, 2, 1];
        worker.apply(&[remove_event(gone)]);
        assert!(!worker.indexed(1));
        assert_eq!(worker.group_blocks(), (0, left), "{indexed} in the index");
    }
}

#[test]
fn a_groups_removal_follows_its_stores_and_a_clear_takes_them_away() {
    let mut worker = Worker::new();
    worker.apply(&[main(1), state(1)]);
    // The main store of block 2 comes last, and the removals name both groups.
    worker.apply(&[state(2), removal_in(STATE, 1), main_after(2, 1)]);
    assert_eq!(depth_of_two(&worker.view()), 2);
    worker.apply(&[state(3), removal_in(STATE, 3), removal_in(MAIN, 2)]);
    assert_eq!(worker.group_blocks(), (1, 0), "block 3 came and went");
    assert!(!worker.indexed(2), "a main block goes at its place");

    let stores = worker.state.counters.group_stores;
    worker.apply(&[state(4), clear(), main(1), state(1)]);
    assert_eq!(worker.group_blocks(), (1, 0), "block 4 went with the clear");
    assert_eq!(worker.state.counters.group_stores, stores + 2);

    // The clear of a cache that is not the worker's takes nothing away.
    let mut foreign = clear();
    if let Some(kv_cache_event::Data::Cleared(cleared)) = &mut foreign.data {
        cleared.ownership = Some("kvcr".to_string());
    }
    worker.apply(&[state(5), foreign, main(5)]);
    assert_eq!(worker.group_blocks(), (2, 0));
}

#[test]
fn a_removal_ends_a_waiting_block_whatever_else_its_batch_stores() {
    // Window block 1 goes ahead of its main store, so the group has bound no hit so far.
    for ahead in [&[][..], &[state(9)]] {
        let mut worker = Worker::new();
        worker.apply(&[main(5), window(1)]);
        worker.apply(&[ahead, &[removal_in(WINDOW, 1), main(1)]].concat());
        assert_eq!(depth(&worker.view(), 1), 1);
        assert_eq!(worker.group_blocks(), (0, ahead.len()));
    }
}

#[test]
fn one_of_two_waiting_copies_stays_for_the_main_store() {
    let events = [window(1), window(1), removal_in(WINDOW, 1)];
    for cut in 0..=events.len() {
        let mut worker = Worker::new();
        worker.apply(&[main(5), window(5)]);
        let (first, second) = events.split_at(cut);
        worker.apply(first);
        worker.apply(second);
        worker.apply(&[main(1)]);
        assert_eq!(depth(&worker.view(), 1), 1, "cut at {cut}");
        worker.apply(&[removal_in(WINDOW, 1)]);
        assert_eq!(depth(&worker.view(), 1), 0, "cut at {cut}");
    }
}

#[test]
fn a_main_store_without_tokens_leaves_its_group_as_it_was() {
    let mut worker = Worker::new();
    worker.apply(&[main(1), main_after(2, 1), state(1)]);
    assert_eq!(depth_of_two(&worker.view()), 1);
    worker.apply(&[group_store(STATE, Some("full_attention"), None, &[2])]);
    assert_eq!(
        depth_of_two(&worker.view()),
        1,
        "the state group's rule stands"
    );
}

#[test]
fn a_restart_from_a_group_past_the_views_bits_leaves_the_rule_off() {
    let past = u16::BITS;
    let mut worker = Worker::new();
    worker.apply(&[window_only_store(past, 1, None, &[1, 1, 2, 3])]);
    worker.apply(&[main(1), removal_in(past, 1)]);
    assert!(!worker.view().is_complete());
    assert_eq!(worker.group_blocks(), (0, 0));
    assert!(worker.indexed(1));
    worker.apply(&[group_store(past, Some("mamba"), None, &[1])]);
    assert!(!worker.view().knows(past), "the view has no bit for it");
}

#[test]
fn a_kind_less_event_ahead_of_its_groups_main_store_is_the_indexs() {
    let mut worker = Worker::new();
    worker.apply(&[main(2), window(2)]);
    worker.apply(&[
        kindless_store(WINDOW, 4, &[4, 1, 2, 3]),
        removal_in(WINDOW, 2),
        main_store_in(WINDOW, 1, &TOKENS),
    ]);
    assert!(worker.indexed(4), "stored as a main block");
    assert!(!worker.indexed(2), "removed as a main block");
    assert!(worker.indexed(1));
    assert_eq!(worker.group_blocks(), (1, 0), "the group's copy of block 2");
}

#[test]
fn a_group_that_becomes_main_bounds_hits_no_more() {
    let mut worker = Worker::new();
    worker.apply(&[main(1), window(1), state(1)]);
    worker.apply(&[clear()]);
    worker.apply(&[main_store_in(WINDOW, 3, &[3, 1, 2, 3])]);
    assert_eq!(
        depth(&worker.view(), 3),
        0,
        "the state group bounds it still"
    );
    worker.apply(&[state(3)]);
    assert_eq!(depth(&worker.view(), 3), 1);

    // A window group again. As a new one it bounds hits from the first main block it holds.
    worker.apply(&[main(5), window(1), state(5)]);
    assert_eq!(depth(&worker.view(), 5), 1);
    worker.apply(&[window(5)]);
    worker.apply(&[removal_in(WINDOW, 5)]);
    assert_eq!(depth(&worker.view(), 5), 0);

    // The main signal of a window-only worker is the first main group, with no store by hash before.
    let mut worker = Worker::new();
    worker.apply(&[signal("mamba", 1)]);
    let second = main_store_in(WINDOW, 2, &[2, 1, 2, 3]);
    worker.apply(&[main_store_in(WINDOW, 1, &[1, 1, 2, 3]), second]);
    assert_eq!(depth(&worker.view(), 2), 1);

    let mut worker = Worker::new();
    worker.apply(&[window_only_store(WINDOW, 1, None, &[1, 1, 2, 3])]);
    worker.apply(&[main(1), window(1)]);
    assert_eq!(depth(&worker.view(), 1), 1);
    worker.apply(&[main_store_in(WINDOW, 2, &[2, 1, 2, 3])]);
    assert_eq!(depth(&worker.view(), 2), 1);

    let mut worker = Worker::new();
    worker.apply(&[window_only_store(WINDOW, 1, None, &[1, 1, 2, 3]), window(1)]);
    let promoted = main_store_in(WINDOW, 2, &[2, 1, 2, 3]);
    worker.apply(&[main_store_in(WINDOW, 1, &[1, 1, 2, 3]), promoted]);
    assert_eq!(depth(&worker.view(), 2), 1);
}

#[test]
fn a_store_is_a_groups_by_its_kind_or_by_what_its_group_showed() {
    let is_group = |shown: &GroupsShown, event: &KvCacheEvent| match &event.data {
        Some(kv_cache_event::Data::Stored(stored)) => shown.is_group_store(stored),
        _ => false,
    };
    let signal = window_only_store(WINDOW, 1, None, &TOKENS);
    let mut shown = GroupsShown::default();
    assert!(is_group(&shown, &window(1)), "hashes only");
    assert!(
        !is_group(&shown, &signal),
        "it stands in for the main group"
    );
    assert!(!is_group(&shown, &kindless_store(WINDOW, 1, &TOKENS)));
    shown.show_batch(&[main(1), window(1)]);
    assert!(is_group(&shown, &signal));
    assert!(is_group(&shown, &kindless_store(WINDOW, 1, &TOKENS)));
    assert!(!is_group(&shown, &main(1)));
}

#[test]
fn a_full_wait_costs_no_block_that_its_batch_names() {
    let mut worker = Worker::new();
    worker.apply(&[main(1), state(1)]);
    let others: Vec<SequenceHash> = (10_000..10_000 + (1 << 20)).map(SequenceHash).collect();
    assert_eq!(worker.view().waiting(1 << STATE, &others), others.len());
    worker.apply(&[state(2), state(2), removal_in(STATE, 2), main_after(2, 1)]);
    assert_eq!(depth_of_two(&worker.view()), 2, "one of two copies is left");
    assert_eq!(worker.view().dropped_blocks(), 1);
}
