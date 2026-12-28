//! What a worker's stream has shown about its cache groups, over clears, resyncs and publisher
//! restarts that one `WorkerIndexState` lives through.

use std::{collections::BTreeSet, sync::Arc};

use kv_index::{
    compute_request_content_hashes, request_prefix_hashes, ApplyError, ChainBlockMap, ChainIndex,
    GroupViews, SequenceHash, StoredBlock, WorkerGroups,
};

use crate::{
    common_proto::{
        kv_cache_event::Data, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared,
        KvCacheEvent, KvEventBatch,
    },
    kv_events::apply::{apply_batch_measured, BlockIndex, HeldBlocks, WorkerIndexState},
};

const URL: &str = "http://w1:8000";
const BLOCK: usize = 4;
const WINDOW: &str = "sliding_window";
const FULL: &str = "full_attention";

#[derive(Default)]
struct Held(ChainBlockMap);

impl HeldBlocks for Held {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.0.contains_key(hash)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.0.iter().map(|(hash, _)| hash).collect()
    }
}

struct Index {
    chain: ChainIndex,
    groups: GroupViews,
}

impl BlockIndex for Index {
    type Held = Held;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut Held,
    ) -> Result<(), ApplyError> {
        self.chain.apply_stored(worker, blocks, parent, &mut held.0)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut Held) {
        self.chain.apply_removed(worker, hashes, &mut held.0);
    }

    fn apply_cleared(&self, worker: u32, held: &mut Held) {
        self.chain.apply_cleared(worker, &mut held.0);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.groups.get_or_create(worker)
    }
}

/// One subscriber: its index and the state it keeps from its first batch on.
struct Subscriber {
    index: Index,
    worker: u32,
    state: WorkerIndexState<Held>,
}

impl Subscriber {
    fn new() -> Self {
        let chain = ChainIndex::with_max_workers(8);
        let worker = chain.intern_worker(URL).expect("the first worker's id");
        Self {
            index: Index {
                chain,
                groups: GroupViews::new(),
            },
            worker,
            state: WorkerIndexState::default(),
        }
    }

    fn take_from(&mut self, dp_rank: Option<i32>, incarnation: u64, events: Vec<KvCacheEvent>) {
        let batch = KvEventBatch {
            events,
            dp_rank,
            publisher_incarnation: incarnation,
            ..Default::default()
        };
        apply_batch_measured(&batch, URL, self.worker, &self.index, &mut self.state);
    }

    fn take(&mut self, incarnation: u64, events: Vec<KvCacheEvent>) {
        self.take_from(None, incarnation, events);
    }

    /// As both hosts do when a stream ends with a lost place: the index drops the worker's blocks,
    /// then the state hears of it.
    fn resync(&mut self) {
        self.index
            .apply_cleared(self.worker, &mut self.state.blocks);
        self.state.index_emptied_in(&self.index, self.worker);
    }

    fn holds(&self, hash: i64) -> bool {
        self.state.blocks.contains_key(SequenceHash::from(hash))
    }

    /// The blocks a request for `hash` alone is routed by: the index's match under the group
    /// view's cap.
    fn routed(&self, hash: i64) -> u32 {
        let content = compute_request_content_hashes(&tokens(hash), BLOCK);
        let found = self.index.chain.find_matches(&content, false);
        let depth = found.scores.get(&self.worker).copied().unwrap_or(0);
        match self.index.groups.get(self.worker) {
            Some(view) => {
                view.cap(&request_prefix_hashes(&content), depth, BLOCK)
                    .depth
            }
            None => depth,
        }
    }
}

fn tokens(hash: i64) -> Vec<u32> {
    let first = hash as u32 * 10;
    (first..first + BLOCK as u32).collect()
}

fn stored(kind: Option<&str>, group: u32, hash: i64, token_ids: Vec<u32>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: hash,
                token_ids,
                block_size: BLOCK as i32,
                ..Default::default()
            }],
            group_idx: Some(group),
            kv_cache_spec_kind: kind.map(str::to_string),
            kv_cache_spec_sliding_window: (kind == Some(WINDOW)).then_some(BLOCK as u32),
            ..Default::default()
        })),
    }
}

fn with_tokens(kind: Option<&str>, group: u32, hash: i64) -> KvCacheEvent {
    stored(kind, group, hash, tokens(hash))
}

fn hash_only(kind: Option<&str>, group: u32, hash: i64) -> KvCacheEvent {
    stored(kind, group, hash, Vec::new())
}

fn removed(group: u32, hash: i64) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(Data::Removed(KvBlocksRemoved {
            block_hashes: vec![hash],
            group_idx: Some(group),
            ..Default::default()
        })),
    }
}

fn cleared() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(Data::Cleared(KvCacheCleared::default())),
    }
}

/// A group index in the inline masks and one past them.
const GROUPS: [u32; 2] = [1, 64];

/// The main group holds `hash`, and so does window group `group`.
fn hybrid(group: u32, hash: i64) -> Vec<KvCacheEvent> {
    vec![
        with_tokens(Some(FULL), 0, hash),
        hash_only(Some(WINDOW), group, hash),
    ]
}

#[test]
fn a_restarted_publishers_kindless_store_is_indexed_and_routed_by() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take(1, hybrid(group, 7));
        sub.resync();
        sub.take(2, vec![with_tokens(None, group, 8)]);
        assert!(sub.holds(8), "group {group} is the new publisher's own");
        assert_eq!(sub.routed(8), 1, "no cap of the old group {group} is left");
        sub.take(2, vec![removed(group, 8)]);
        assert!(!sub.holds(8));
    }
}

#[test]
fn a_late_subscribers_hash_only_snapshot_does_not_outlive_its_publisher() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take(1, vec![hash_only(Some(WINDOW), group, 7)]);
        sub.resync();
        sub.take(2, vec![with_tokens(None, group, 8)]);
        assert!(sub.holds(8), "group {group}");
    }
}

#[test]
fn one_publishers_groups_stand_over_clears_resyncs_and_unstamped_batches() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take(1, hybrid(group, 7));
        sub.take(
            1,
            vec![cleared(), with_tokens(None, 0, 8), removed(group, 8)],
        );
        assert!(sub.holds(8), "a clear keeps group {group}");
        sub.resync();
        sub.take(1, vec![with_tokens(None, 0, 8), removed(group, 8)]);
        assert!(sub.holds(8), "a resync with the same publisher keeps it");
        sub.resync();
        sub.take(0, vec![with_tokens(None, 0, 8), removed(group, 8)]);
        assert!(sub.holds(8), "a batch without a stamp keeps it");
        sub.resync();
        sub.take(2, vec![with_tokens(None, group, 9)]);
        assert!(sub.holds(9), "and hides no later change of publisher");
    }
}

#[test]
fn a_first_stamp_after_unstamped_batches_keeps_the_groups() {
    let mut sub = Subscriber::new();
    sub.take(0, hybrid(1, 7));
    sub.take(5, vec![removed(1, 7)]);
    assert!(sub.holds(7));
}

#[test]
fn a_new_stamp_over_an_unstamped_snapshot_keeps_what_its_blocks_rest_on() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take(1, hybrid(group, 5));
        sub.resync();
        sub.take(0, hybrid(group, 7));
        sub.take(2, vec![removed(group, 7)]);
        assert!(
            sub.holds(7),
            "group {group}'s removal is not the main one's"
        );
        let view = sub.state.groups.clone().expect("a hybrid worker's view");
        assert_eq!((view.retained_blocks(), view.pending_blocks()), (0, 0));

        // Neither stands in the way of the next restart, nor does a batch without events.
        sub.resync();
        sub.take(0, vec![]);
        sub.take(3, vec![with_tokens(None, group, 8)]);
        assert!(sub.holds(8), "group {group}");
        assert_eq!(sub.routed(8), 1);
    }
}

#[test]
fn a_new_stamp_over_one_lane_of_an_unstamped_snapshot_keeps_the_groups() {
    for group in GROUPS {
        let main = with_tokens(None, 0, 7);
        for (unstamped, stamped) in [
            (main.clone(), vec![]),
            (hash_only(Some(WINDOW), group, 7), vec![main.clone()]),
            (hash_only(None, group, 7), vec![main]),
        ] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 5));
            sub.resync();
            sub.take(0, vec![unstamped]);
            sub.take(2, stamped);
            sub.take(2, vec![removed(group, 7)]);
            assert!(sub.holds(7), "group {group} is still a window group");
        }
    }
}

#[test]
fn an_unstamped_batch_that_leaves_nothing_hides_no_restart() {
    for group in GROUPS {
        for unstamped in [
            vec![cleared()],
            vec![removed(group, 7), removed(0, 7)],
            vec![with_tokens(None, 0, 7), removed(0, 7)],
            vec![with_tokens(None, 0, 7), cleared()],
        ] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 7));
            sub.resync();
            sub.take(0, unstamped);
            sub.take(2, vec![with_tokens(None, group, 8)]);
            assert!(sub.holds(8), "group {group} is the new publisher's own");
            assert_eq!(sub.routed(8), 1);
        }
    }
}

/// The hosts empty the index ahead of a rank's new stamp; without that, no block is orphaned.
#[test]
fn a_new_or_an_old_stamp_over_live_blocks_forgets_no_group() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take(1, hybrid(group, 7));
        sub.take(2, vec![removed(group, 7)]);
        assert!(sub.holds(7), "a new stamp, group {group}");

        let mut late = Subscriber::new();
        late.take(1, vec![]);
        late.resync();
        late.take(2, hybrid(group, 7));
        late.take(1, vec![with_tokens(Some(FULL), 0, 8)]);
        late.take(2, vec![removed(group, 7)]);
        assert!(late.holds(7), "a late batch of the old one, group {group}");
    }
}

/// A new stamp also comes with a relay that restarts beside a running engine. Its subscriber then
/// knows what a new one knows: a window group from the first store that names it.
#[test]
fn a_relay_restart_beside_a_running_engine_leaves_what_a_new_subscriber_has() {
    for group in GROUPS {
        let mut old = Subscriber::new();
        old.take(1, hybrid(group, 7));
        old.resync();
        let mut new = Subscriber::new();
        for (named, holds) in [(false, false), (true, true)] {
            for sub in [&mut old, &mut new] {
                sub.take(2, vec![with_tokens(Some(FULL), 0, 7)]);
                if named {
                    sub.take(2, vec![hash_only(Some(WINDOW), group, 8)]);
                }
                sub.take(2, vec![removed(group, 7)]);
                assert_eq!(sub.holds(7), holds, "group {group}, named: {named}");
            }
        }
    }
}

/// A row without a rank of its own takes the batches of every rank into one state.
#[test]
fn ranks_with_publishers_of_their_own_do_not_reset_each_other() {
    let mut sub = Subscriber::new();
    sub.take_from(Some(0), 1, hybrid(1, 7));
    sub.take_from(Some(1), 2, vec![with_tokens(Some(FULL), 0, 8)]);
    sub.take_from(Some(0), 1, vec![removed(1, 7)]);
    assert!(sub.holds(7), "rank 1's stamp is no restart of rank 0");

    // Rank 1 restarts: the host empties the index that both share.
    sub.resync();
    sub.take_from(Some(1), 3, vec![]);
    sub.take_from(Some(0), 1, vec![with_tokens(None, 0, 7), removed(1, 7)]);
    assert!(sub.holds(7), "rank 0's publisher still stands for group 1");
}

#[test]
fn a_rank_first_heard_after_anothers_clear_does_not_reset_it() {
    for clear in [vec![cleared()], vec![cleared(), with_tokens(None, 0, 7)]] {
        let mut sub = Subscriber::new();
        sub.take_from(Some(0), 1, hybrid(1, 7));
        sub.take_from(Some(0), 1, clear);
        sub.take_from(Some(1), 2, vec![with_tokens(None, 0, 8)]);
        sub.take_from(Some(0), 1, vec![with_tokens(None, 0, 7), removed(1, 7)]);
        assert!(sub.holds(7) && sub.holds(8));
    }
}

/// One relay stamps every rank, and a rank that said nothing before the restart speaks first.
#[test]
fn a_silent_ranks_first_batch_after_a_restart_resets_the_groups() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take_from(Some(0), 1, hybrid(group, 7));
        sub.resync();
        sub.take_from(Some(1), 2, vec![with_tokens(Some(FULL), 0, 9)]);
        sub.take_from(Some(0), 2, vec![with_tokens(None, group, 8)]);
        assert!(sub.holds(8) && sub.holds(9), "group {group}");
        assert_eq!(sub.routed(8), 1);
    }
}

#[test]
fn ranks_that_share_a_stamp_reset_once_a_restart() {
    let mut sub = Subscriber::new();
    sub.take_from(Some(0), 1, hybrid(1, 7));
    sub.take_from(Some(1), 1, hybrid(1, 7));
    sub.resync();
    sub.take_from(Some(0), 2, hybrid(1, 7));
    sub.take_from(Some(1), 2, vec![removed(1, 7)]);
    assert!(sub.holds(7), "rank 0 showed group 1 after the restart");

    // Rank 1 says nothing in the third life, and does not hold up the fourth.
    sub.resync();
    sub.take_from(Some(0), 3, hybrid(1, 7));
    sub.resync();
    sub.take_from(Some(0), 4, vec![with_tokens(None, 1, 8)]);
    assert!(sub.holds(8));
}

/// A subscriber that saw the window group with tokens, then lost its place past the first main
/// store, is served the window group by hash.
fn resynced_past_the_first_main_store(group: u32) -> Subscriber {
    let mut sub = Subscriber::new();
    sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
    assert!(sub.holds(5));
    sub.resync();
    sub
}

#[test]
fn a_window_removal_after_a_resync_leaves_the_main_groups_block() {
    for group in GROUPS {
        let mut sub = resynced_past_the_first_main_store(group);
        sub.take(1, vec![hash_only(Some(WINDOW), group, 7)]);
        sub.take(1, vec![with_tokens(None, 0, 7)]);
        sub.take(1, vec![removed(group, 7)]);
        assert!(sub.holds(7), "group {group} had no block in the index");
        sub.take(1, vec![removed(0, 7)]);
        assert!(!sub.holds(7));

        let mut main_first = resynced_past_the_first_main_store(group);
        main_first.take(1, vec![with_tokens(None, 0, 7)]);
        main_first.take(1, vec![hash_only(Some(WINDOW), group, 7)]);
        main_first.take(1, vec![removed(group, 7)]);
        assert!(main_first.holds(7), "nor where the main store came first");
    }
}

#[test]
fn a_kindless_window_event_after_an_emptied_index_is_never_the_main_groups() {
    for group in GROUPS {
        for by_clear in [false, true] {
            let subscriber = || {
                let mut sub = Subscriber::new();
                sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
                if by_clear {
                    sub.take(1, vec![cleared()]);
                } else {
                    sub.resync();
                }
                sub
            };
            let mut removal = subscriber();
            removal.take(1, vec![with_tokens(None, 0, 7)]);
            removal.take(1, vec![removed(group, 7)]);
            assert!(removal.holds(7), "a removal in group {group}");
            removal.take(1, vec![removed(0, 7)]);
            assert!(!removal.holds(7));

            let mut store = subscriber();
            store.take(1, vec![hash_only(None, group, 7)]);
            assert_eq!(store.state.counters.group_stores, 1, "group {group}");
            assert_eq!(store.state.counters.tokenless_stores, 0);
            store.take(1, vec![with_tokens(None, 0, 7)]);
            store.take(1, vec![removed(group, 7)]);
            assert!(
                store.holds(7),
                "a removal of the copy that group {group} sent"
            );
        }
    }
}

#[test]
fn a_past_signals_removal_leaves_the_block_of_a_live_one() {
    for (past, live) in [(1, 2), (64, 65), (1, 64), (64, 1)] {
        let mut sub = Subscriber::new();
        for group in [past, live] {
            sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
        }
        sub.take(1, vec![cleared(), with_tokens(None, live, 6)]);
        sub.take(1, vec![removed(past, 6)]);
        assert!(sub.holds(6), "group {live} holds it, not group {past}");
        sub.take(1, vec![removed(live, 6)]);
        assert!(!sub.holds(6));
    }
}

#[test]
fn a_window_group_known_only_by_hash_never_becomes_the_signal() {
    for group in GROUPS {
        for restarted in [false, true] {
            let subscriber = || {
                let mut sub = Subscriber::new();
                if restarted {
                    sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
                    sub.resync();
                }
                sub.take(2, vec![hash_only(Some(WINDOW), group, 5)]);
                sub.take(2, vec![with_tokens(None, group, 6)]);
                sub.take(2, vec![with_tokens(None, 0, 7)]);
                assert!(!sub.holds(6) && sub.holds(7), "group {group}");
                sub
            };
            let mut removal = subscriber();
            removal.take(2, vec![removed(group, 7)]);
            assert!(removal.holds(7), "a removal in group {group}");

            let mut main_kind = subscriber();
            main_kind.take(2, vec![with_tokens(Some(FULL), 0, 8)]);
            assert!(main_kind.holds(7) && main_kind.holds(8), "group {group}");
            assert_eq!(main_kind.state.counters.main_signal_dropped, 0);
        }
    }
}

#[test]
fn a_store_ahead_of_a_clear_in_its_batch_is_not_indexed_behind_it() {
    for (signal, by_hash) in [(1, 2), (64, 65), (1, 64), (64, 1)] {
        let mut sub = Subscriber::new();
        sub.take(1, vec![with_tokens(Some(WINDOW), signal, 5)]);
        sub.take(1, vec![hash_only(Some(WINDOW), by_hash, 5)]);
        sub.take(1, vec![with_tokens(None, by_hash, 6), cleared()]);
        assert!(!sub.holds(6), "groups {signal} and {by_hash}");
    }
}

#[test]
fn no_store_resumes_a_signal_once_a_main_group_is_shown() {
    for group in GROUPS {
        for emptied in [false, true] {
            let mut sub = Subscriber::new();
            sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
            if emptied {
                sub.resync();
            }
            sub.take(1, vec![with_tokens(Some(FULL), 0, 7)]);
            sub.take(1, vec![with_tokens(None, group, 8)]);
            sub.take(1, vec![removed(group, 7)]);
            assert!(sub.holds(7) && !sub.holds(8), "group {group}");
        }
    }
}

/// A view made by a kindless store knows nothing of the blocks indexed before it, so it caps none.
#[test]
fn a_view_first_needed_by_a_kindless_store_is_late_over_indexed_blocks() {
    let mut sub = resynced_past_the_first_main_store(1);
    sub.take(1, vec![with_tokens(None, 0, 7)]);
    sub.take(1, vec![hash_only(None, 1, 7)]);
    let view = sub.state.groups.clone().expect("a hybrid worker's view");
    assert!(!view.is_complete());
    assert_eq!(sub.state.counters.group_view_late, 1);
    sub.take(1, vec![with_tokens(None, 0, 9)]);
    sub.take(1, vec![hash_only(Some(WINDOW), 1, 9)]);
    assert_eq!((sub.routed(7), sub.routed(9)), (1, 1));

    sub.take(1, vec![cleared(), with_tokens(None, 0, 7)]);
    assert!(view.is_complete());
    assert_eq!(sub.routed(7), 0, "the window group holds no block of it");
}

/// The clear ends the signal after the batch was read ahead for the groups that need a view.
#[test]
fn a_view_first_needed_behind_a_clear_in_its_batch_is_late_too() {
    for group in GROUPS {
        let signal = vec![with_tokens(Some(WINDOW), group, 5)];
        let rest = vec![
            cleared(),
            with_tokens(None, 0, 8),
            hash_only(None, group, 8),
        ];
        let one_batch = [signal.clone(), rest.clone()].concat();
        for batches in [vec![signal, rest], vec![one_batch]] {
            let mut sub = Subscriber::new();
            for events in batches {
                sub.take(1, events);
            }
            let both = vec![with_tokens(None, 0, 9), hash_only(Some(WINDOW), group, 9)];
            sub.take(1, both);
            assert_eq!((sub.routed(8), sub.routed(9)), (1, 1), "group {group}");
            assert_eq!(sub.state.counters.group_view_late, 1);
            let view = sub.state.groups.clone().expect("a hybrid worker's view");
            assert!(!view.is_complete());
        }
    }
}

#[test]
fn an_ended_signal_is_kept_inline_below_64_and_leaves_with_its_group() {
    for group in [0, 63, 64, 200] {
        let mut sub = resynced_past_the_first_main_store(group);
        assert_eq!(sub.state.shown.overflow.is_some(), group >= 64);
        sub.take(1, vec![with_tokens(Some(FULL), group, 7)]);
        assert!(sub.state.shown.overflow.is_none(), "group {group} is main");
        sub.take(1, vec![removed(group, 7)]);
        assert!(!sub.holds(7));
    }
}

#[test]
fn a_main_kind_after_a_resync_drops_no_main_block() {
    for group in GROUPS {
        let mut sub = resynced_past_the_first_main_store(group);
        sub.take(1, vec![with_tokens(None, 0, 7)]);
        sub.take(1, vec![with_tokens(Some(FULL), 0, 8)]);
        assert!(sub.holds(7) && sub.holds(8));
        assert_eq!(sub.state.counters.main_signal_dropped, 0);
        assert_eq!(sub.state.counters.group_view_late, 1, "7 came before it");

        sub.take(1, vec![with_tokens(None, 9, 9), removed(group, 9)]);
        assert!(
            sub.holds(9),
            "group {group} alone turned into a window group"
        );
    }
}

#[test]
fn a_main_kind_after_a_resync_makes_a_complete_view() {
    let mut plain = Subscriber::new();
    plain.take(1, vec![with_tokens(Some(FULL), 0, 7)]);
    assert!(plain.state.groups.is_none(), "one group needs no view");
    for group in GROUPS {
        let mut sub = resynced_past_the_first_main_store(group);
        sub.take(1, vec![with_tokens(Some(FULL), 0, 7)]);
        let view = sub.state.groups.clone().expect("a hybrid worker's view");
        assert!(view.is_complete());
        sub.take(1, vec![hash_only(None, group, 7)]);
        assert_eq!(sub.state.counters.group_stores, 1);
        assert_eq!(sub.state.counters.group_view_late, 0);
    }
}

#[test]
fn a_window_only_workers_kindless_stores_after_a_clear_are_still_its_signal() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
        sub.take(1, vec![cleared(), with_tokens(None, group, 6)]);
        assert!(sub.holds(6) && !sub.holds(5));
        sub.take(1, vec![with_tokens(None, group, 8), removed(group, 8)]);
        assert!(!sub.holds(8));
        let counters = sub.state.counters;
        assert_eq!(counters.window_only_removals, 1);
        assert_eq!(counters.group_removals, 0, "it has no group view");
        assert!(sub.state.groups.is_none());
        sub.take(1, vec![with_tokens(Some(FULL), 0, 7)]);
        assert!(!sub.holds(6), "a window block is no main block");
        assert!(sub.holds(7));
        assert_eq!(sub.state.counters.main_signal_dropped, 1);
    }
}

#[test]
fn a_window_only_worker_with_hash_only_copies_keeps_its_signal_over_a_clear() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
        sub.take(1, vec![hash_only(Some(WINDOW), group, 6)]);
        sub.take(1, vec![cleared(), hash_only(Some(WINDOW), group, 6)]);
        sub.take(1, vec![with_tokens(None, group, 7)]);
        assert!(sub.holds(7), "a store with tokens speaks for group {group}");
        sub.take(1, vec![removed(group, 7)]);
        assert!(!sub.holds(7));
        let removals = sub.state.counters.group_removals;
        assert_eq!(
            removals, 1,
            "and its removal may name the copy sent by hash"
        );

        sub.take(1, vec![cleared()]);
        sub.take(1, vec![with_tokens(None, group, 8), removed(group, 8)]);
        assert!(!sub.holds(8), "the store was not put off past its removal");
    }
}

#[test]
fn a_window_store_ahead_of_its_main_store_finds_the_block_named() {
    let mut sub = Subscriber::new();
    for (kind, hash) in [(Some(WINDOW), 7), (None, 8)] {
        sub.take(
            1,
            vec![hash_only(kind, 1, hash), with_tokens(Some(FULL), 0, hash)],
        );
    }
    let counters = sub.state.counters;
    assert_eq!((counters.group_blocks, counters.group_unplaced), (2, 0));
}

/// What an engine holds and what its relay sends of it, in the relay's words: the window groups go
/// out with tokens until a main group is shown, by hash from then on, and a removal names no kind.
struct Engine {
    rng: u64,
    life: u64,
    main: Option<u32>,
    windows: Vec<u32>,
    main_shown: bool,
    held: BTreeSet<(u32, i64)>,
    /// Of `held`, the copies whose store the subscriber lost and no snapshot sent again.
    missed: BTreeSet<(u32, i64)>,
    /// Groups whose kind the subscriber was told since its last join.
    told: BTreeSet<u32>,
}

const HASHES: u64 = 6;
const IDS: [u32; 6] = [0, 1, 2, 63, 64, 200];

impl Engine {
    fn new(seed: u64) -> Self {
        let mut engine = Self {
            rng: seed,
            life: 0,
            main: None,
            windows: Vec::new(),
            main_shown: false,
            held: BTreeSet::new(),
            missed: BTreeSet::new(),
            told: BTreeSet::new(),
        };
        engine.restart();
        engine
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.rng;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (mixed ^ (mixed >> 31)) % bound
    }

    fn restart(&mut self) {
        self.life += 1;
        self.held.clear();
        self.missed.clear();
        self.told.clear();
        self.main_shown = false;
        let mut ids = IDS.to_vec();
        let mut pick = |engine: &mut Self| {
            let at = engine.below(ids.len() as u64) as usize;
            ids.swap_remove(at)
        };
        self.windows = vec![pick(self), pick(self)];
        self.main = (self.below(3) > 0).then(|| pick(self));
    }

    fn store_event(&mut self, group: u32, hash: i64) -> KvCacheEvent {
        let main = self.main == Some(group);
        let kind = if main { FULL } else { WINDOW };
        let windows_by_hash = self.main_shown && !main;
        // A subscriber takes a group that never named its kind for the main group, so an engine
        // that has one names each window group once a join, and its first main store.
        let must_name = if main {
            !self.main_shown
        } else {
            self.main.is_some() && !self.told.contains(&group)
        };
        let named = must_name || self.below(2) == 0;
        if named {
            self.told.insert(group);
        }
        self.main_shown |= main;
        let kind = named.then_some(kind);
        if windows_by_hash {
            hash_only(kind, group, hash)
        } else {
            with_tokens(kind, group, hash)
        }
    }

    fn step(&mut self) -> Vec<KvCacheEvent> {
        let hash = 1 + self.below(HASHES) as i64;
        let groups: Vec<u32> = self.windows.iter().copied().chain(self.main).collect();
        let group = groups[self.below(groups.len() as u64) as usize];
        if self.below(24) == 0 {
            self.held.clear();
            self.missed.clear();
            return vec![cleared()];
        }
        if self.held.remove(&(group, hash)) {
            self.missed.remove(&(group, hash));
            return vec![removed(group, hash)];
        }
        self.held.insert((group, hash));
        vec![self.store_event(group, hash)]
    }

    /// The subscriber loses `steps` steps and what it held, and no snapshot follows. An unnamed
    /// group's removal reads as the main group's, and one window group's may take the block of
    /// another while they are the prefixes, so the engine lets go of such copies among the steps.
    fn lose(&mut self, steps: u64) {
        let told = self.told.clone();
        for _ in 0..steps {
            self.step();
        }
        self.told = told;
        let (main, main_shown, told) = (self.main, self.main_shown, &self.told);
        self.held
            .retain(|(group, _)| main_shown && (main == Some(*group) || told.contains(group)));
        self.missed = self.held.clone();
    }

    fn snapshot(&mut self) -> Vec<Vec<KvCacheEvent>> {
        self.missed.clear();
        self.told.clear();
        let mut blocks: Vec<(u32, i64)> = self.held.iter().copied().collect();
        for at in (1..blocks.len()).rev() {
            let other = self.below(at as u64 + 1) as usize;
            blocks.swap(at, other);
        }
        blocks
            .into_iter()
            .map(|(group, hash)| vec![self.store_event(group, hash)])
            .collect()
    }

    /// The main group's blocks, or every window block of an engine that has shown no main group,
    /// as far as the subscriber was sent them.
    fn prefixes(&self) -> BTreeSet<i64> {
        self.held
            .difference(&self.missed)
            .filter(|(group, _)| !self.main_shown || self.main == Some(*group))
            .map(|&(_, hash)| hash)
            .collect()
    }
}

#[test]
fn a_followed_engines_prefixes_are_the_index_over_clears_resyncs_and_restarts() {
    let (mut resyncs, mut restarts, mut gaps, mut checks) = (0, 0, 0, 0);
    for seed in 0..24 {
        let mut engine = Engine::new(seed);
        let mut sub = Subscriber::new();
        for step in 0..2_000 {
            match engine.below(20) {
                0 => {
                    restarts += 1;
                    engine.restart();
                    sub.resync();
                }
                1 => {
                    resyncs += 1;
                    for _ in 0..engine.below(12) {
                        engine.step();
                    }
                    sub.resync();
                    for chunk in engine.snapshot() {
                        sub.take(engine.life, chunk);
                    }
                }
                2 => {
                    gaps += 1;
                    let steps = engine.below(12);
                    engine.lose(steps);
                    sub.resync();
                }
                _ => {
                    let steps = 1 + engine.below(3);
                    let events = (0..steps).flat_map(|_| engine.step()).collect();
                    sub.take(engine.life, events);
                }
            }
            let indexed: BTreeSet<i64> = (1..=HASHES as i64)
                .filter(|&hash| sub.holds(hash))
                .collect();
            assert_eq!(indexed, engine.prefixes(), "seed {seed}, step {step}");
            if !engine.main_shown {
                assert!(
                    indexed.iter().all(|&hash| sub.routed(hash) == 1),
                    "no group caps a window-only engine: seed {seed}, step {step}"
                );
            }
            checks += 1;
        }
    }
    assert!(resyncs > 1_000 && restarts > 1_000 && gaps > 1_000);
    assert_eq!(checks, 48_000);
}
