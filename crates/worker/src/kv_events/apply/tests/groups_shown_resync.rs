//! What a worker's stream has shown about its cache groups, over clears, resyncs and publisher
//! restarts that one `WorkerIndexState` lives through.

use std::{collections::BTreeSet, iter};

use kv_index::{
    compute_request_content_hashes, request_prefix_hashes, ChainBlockMap, GroupKind, SequenceHash,
};

use super::{
    super::{apply_batch_measured, BlockIndex, WorkerIndexState, UNVIEWED_CAP},
    EmptyingCapIndex, KvIndex,
};
use crate::common_proto::{
    kv_cache_event::Data, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvEventBatch,
};

const URL: &str = "http://w1:8000";
const BLOCK: usize = 4;
const WINDOW: &str = "sliding_window";
const FULL: &str = "full_attention";

/// One subscriber: its index and the state it keeps from its first batch on.
struct Subscriber {
    index: KvIndex,
    worker: u32,
    state: WorkerIndexState<ChainBlockMap>,
}

impl Subscriber {
    fn new() -> Self {
        let index = KvIndex::chain();
        let worker = index.intern_worker(URL).expect("the first worker's id");
        Self {
            index,
            worker,
            state: WorkerIndexState::default(),
        }
    }

    fn take_from(&mut self, dp_rank: Option<i32>, incarnation: u64, events: Vec<KvCacheEvent>) {
        let batch = batch(dp_rank, incarnation, events);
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
        let found = self.index.find_matches(&content, false);
        let depth = found.scores.get(&self.worker).copied().unwrap_or(0);
        match self.index.groups().get(self.worker) {
            Some(view) => {
                view.cap(&request_prefix_hashes(&content), depth, BLOCK)
                    .depth
            }
            None => depth,
        }
    }
}

fn batch(dp_rank: Option<i32>, incarnation: u64, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        events,
        dp_rank,
        publisher_incarnation: incarnation,
        ..Default::default()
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

/// A main store as an engine with one group sends it, without a kind or a group.
fn nameless(hash: i64) -> KvCacheEvent {
    let mut event = with_tokens(None, 0, hash);
    if let Some(Data::Stored(stored)) = &mut event.data {
        stored.group_idx = None;
    }
    event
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
    cleared_by(None)
}

fn cleared_by(owner: Option<&str>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(Data::Cleared(KvCacheCleared {
            ownership: owner.map(str::to_string),
        })),
    }
}

/// A group index in the inline masks and one past them.
const GROUPS: [u32; 2] = [1, 64];

/// Two groups on each side of the inline masks, and one on either side.
const PAIRS: [(u32, u32); 4] = [(1, 2), (64, 65), (1, 64), (64, 1)];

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
        let window = hash_only(Some(WINDOW), group, 7);
        for (unstamped, stamped) in [
            (vec![main.clone()], vec![]),
            (vec![window.clone()], vec![main.clone()]),
            (vec![hash_only(None, group, 7)], vec![main.clone()]),
            (vec![main.clone(), window, removed(0, 7)], vec![main]),
        ] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 5));
            sub.resync();
            for event in unstamped {
                sub.take(0, vec![event]);
            }
            sub.take(0, vec![removed(group, 9), removed(0, 9)]);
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

#[test]
fn unstamped_batches_whose_last_copy_has_left_hide_no_restart() {
    for group in GROUPS {
        let main = with_tokens(None, 0, 7);
        let window = hash_only(Some(WINDOW), group, 7);
        let kindless = hash_only(None, group, 7);
        let (main_leaves, window_leaves) = (removed(0, 7), removed(group, 7));
        for one_batch_each in [
            vec![main.clone(), main_leaves.clone()],
            vec![window.clone(), window_leaves.clone()],
            vec![kindless.clone(), window_leaves.clone()],
            vec![kindless, cleared()],
            vec![
                main.clone(),
                window.clone(),
                main_leaves.clone(),
                window_leaves.clone(),
            ],
            vec![main, window, window_leaves, main_leaves],
        ] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 5));
            sub.resync();
            for event in one_batch_each {
                sub.take(0, vec![event]);
            }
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

#[test]
fn a_rank_first_heard_after_a_resync_does_not_reset_the_others() {
    for group in GROUPS {
        for first in [vec![], vec![with_tokens(Some(FULL), 0, 9)]] {
            let mut sub = Subscriber::new();
            sub.take_from(Some(0), 1, hybrid(group, 7));
            sub.resync();
            sub.take_from(Some(1), 2, first);
            let back = vec![with_tokens(None, 0, 7), removed(group, 7)];
            sub.take_from(Some(0), 1, back);
            assert!(sub.holds(7), "group {group} is still rank 0's window group");
        }
    }
}

#[test]
fn a_ranks_own_new_stamp_resets_the_groups() {
    for group in GROUPS {
        for (heard, restarted) in [
            (vec![Some(0)], Some(0)),
            (vec![Some(3)], Some(3)),
            (vec![None], Some(0)),
            (vec![Some(0), Some(1)], Some(0)),
            (vec![Some(0), Some(1)], Some(1)),
        ] {
            let mut sub = Subscriber::new();
            for &rank in &heard {
                sub.take_from(rank, 1, hybrid(group, 7));
            }
            sub.resync();
            sub.take_from(restarted, 2, vec![with_tokens(None, group, 8)]);
            assert!(sub.holds(8), "group {group}, {restarted:?} of {heard:?}");
            assert_eq!(sub.routed(8), 1);
        }
    }
}

/// One relay may stamp every rank. Where a rank that said nothing before the restart speaks first,
/// the groups stay until the next restart, since that rank may have a publisher of its own.
#[test]
fn a_silent_ranks_first_batch_after_a_restart_puts_the_reset_off() {
    for group in GROUPS {
        let mut sub = Subscriber::new();
        sub.take_from(Some(0), 1, hybrid(group, 7));
        sub.resync();
        sub.take_from(Some(1), 2, vec![with_tokens(Some(FULL), 0, 9)]);
        sub.take_from(Some(0), 2, vec![with_tokens(None, group, 8)]);
        assert!(!sub.holds(8) && sub.holds(9), "group {group}");
        sub.resync();
        sub.take_from(Some(1), 3, vec![with_tokens(None, group, 8)]);
        assert!(sub.holds(8), "both ranks were at one stamp, group {group}");
    }
}

/// A row keeps the stamps of 64 ranks; past them a rank may be missing, so nothing is forgotten.
#[test]
fn a_row_of_more_ranks_than_it_keeps_stamps_of_is_not_reset() {
    for (ranks, resets) in [(64, true), (65, false), (200, false)] {
        let mut sub = Subscriber::new();
        for rank in 0..ranks {
            sub.take_from(Some(rank), 1, hybrid(1, 7));
        }
        for stamp in [2, 3] {
            sub.resync();
            sub.take_from(Some(0), stamp, vec![with_tokens(None, 1, 8)]);
            assert_eq!(sub.holds(8), resets, "{ranks} ranks, stamp {stamp}");
        }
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
    for (past, live) in PAIRS {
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
fn an_ended_signal_makes_no_other_window_group_the_signal() {
    for (ended, by_hash) in PAIRS {
        let mut sub = resynced_past_the_first_main_store(ended);
        sub.take(1, vec![hash_only(Some(WINDOW), by_hash, 5)]);
        sub.take(1, vec![with_tokens(None, by_hash, 6)]);
        sub.take(1, vec![with_tokens(None, 0, 7)]);
        assert!(!sub.holds(6) && sub.holds(7), "group {by_hash}");
        sub.take(1, vec![removed(by_hash, 7)]);
        assert!(sub.holds(7), "a removal in group {by_hash}");

        sub.take(1, vec![with_tokens(None, ended, 8)]);
        assert!(sub.holds(8), "group {ended} was the signal");
        sub.take(1, vec![removed(ended, 8)]);
        assert!(!sub.holds(8));
    }
}

#[test]
fn a_signal_resumes_after_each_of_several_clears() {
    for (first, second) in PAIRS {
        let mut sub = Subscriber::new();
        for group in [first, second] {
            sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
        }
        for clears in 1..4 {
            sub.take(1, vec![cleared(); clears]);
            for group in [first, second] {
                sub.take(1, vec![with_tokens(None, group, 6)]);
                assert!(sub.holds(6), "group {group} after {clears} clears");
                sub.take(1, vec![removed(group, 6)]);
                assert!(!sub.holds(6));
            }
        }
    }
}

#[test]
fn an_old_publishers_ended_signal_is_not_the_new_ones() {
    for group in GROUPS {
        let mut sub = resynced_past_the_first_main_store(group);
        sub.take(2, vec![hash_only(Some(WINDOW), group, 5)]);
        sub.take(2, vec![with_tokens(None, group, 6)]);
        assert!(!sub.holds(6), "group {group} is known only by hash");
    }
}

#[test]
fn a_window_copy_ahead_of_a_clear_in_its_batch_is_gone_behind_it() {
    let main = || vec![with_tokens(None, 0, 7), with_tokens(None, 0, 8)];
    for kind in [None, Some(WINDOW)] {
        let copy = |hash| hash_only(kind, 1, hash);
        let mut gone = resynced_past_the_first_main_store(1);
        gone.take(1, vec![copy(7), cleared(), copy(8)]);
        gone.take(1, main());
        let view = gone.state.groups.clone().expect("a hybrid worker's view");
        assert_eq!((view.retained_blocks(), view.pending_blocks()), (1, 0));

        let mut stands = resynced_past_the_first_main_store(1);
        stands.take(1, vec![cleared(), copy(7)]);
        stands.take(1, main());
        let view = stands.state.groups.clone().expect("a hybrid worker's view");
        assert_eq!((view.retained_blocks(), view.pending_blocks()), (1, 0));
        stands.take(1, vec![removed(1, 7)]);
        assert_eq!(view.retained_blocks(), 0, "it was the copy of 7");
    }
}

#[test]
fn a_window_kind_named_ahead_of_a_clear_in_its_batch_is_learned() {
    let mut sub = Subscriber::new();
    sub.take(1, vec![with_tokens(Some(FULL), 0, 7)]);
    sub.take(1, vec![hash_only(Some(WINDOW), 1, 7), cleared()]);
    let view = sub.state.groups.clone().expect("a hybrid worker's view");
    let kinds: Vec<_> = view.groups().iter().map(|group| group.kind).collect();
    let window = BLOCK as u32;
    assert_eq!(kinds, [GroupKind::SlidingWindow { window }]);
    assert!(view.is_complete());
}

/// Such a clear is skipped, so the store still finds the main block named that follows it.
#[test]
fn a_residency_agents_clear_leaves_a_window_store_put_off() {
    let mut sub = Subscriber::new();
    let skipped = cleared_by(Some("kvcr"));
    let window = hash_only(Some(WINDOW), 1, 7);
    sub.take(1, vec![window, skipped, with_tokens(Some(FULL), 0, 7)]);
    let counters = sub.state.counters;
    assert_eq!((counters.group_blocks, counters.group_unplaced), (1, 0));
}

#[test]
fn a_store_ahead_of_a_clear_in_its_batch_is_not_indexed_behind_it() {
    for (signal, by_hash) in PAIRS {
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

#[test]
fn a_waiting_copy_removed_ahead_of_its_main_block_is_never_placed() {
    let mut sub = Subscriber::new();
    let waiting = hash_only(Some(WINDOW), 1, 7);
    sub.take(1, vec![with_tokens(Some(FULL), 0, 5), waiting]);
    sub.take(1, vec![removed(1, 7), with_tokens(None, 0, 7)]);
    assert_eq!(sub.state.counters.group_blocks, 0);
    assert_eq!(sub.routed(7), 1, "a group that placed no block caps none");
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

/// Both sides of the group view's 16 groups and of the inline masks.
const SIDES: [u32; 5] = [1, 15, 16, 64, 200];

#[test]
fn a_window_copy_removed_in_its_own_batch_hides_no_restart() {
    for group in SIDES {
        for kind in [None, Some(WINDOW)] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 7));
            sub.resync();
            sub.take(0, vec![hash_only(kind, group, 7), removed(group, 7)]);
            sub.take(2, vec![with_tokens(None, group, 8)]);
            assert!(sub.holds(8), "group {group}, {kind:?}");
            assert_eq!(sub.routed(8), 1);
        }
    }
}

#[test]
fn one_batch_leaves_the_window_copies_its_events_leave_one_by_one() {
    let (store, leave) = (|| hash_only(Some(WINDOW), 1, 7), || removed(1, 7));
    for (events, left) in [
        (vec![store(), leave()], 1),
        (vec![leave(), store()], 1),
        (vec![store(), leave(), leave()], 0),
        (vec![leave(), store(), leave()], 0),
        (vec![store(), leave(), leave(), store()], 1),
        (vec![store(), leave(), cleared()], 0),
    ] {
        let mut sub = Subscriber::new();
        sub.take(1, hybrid(1, 7));
        let removals = events.iter().filter(|&event| *event == leave()).count();
        sub.take(1, events);
        let view = sub.state.groups.clone().expect("a hybrid worker's view");
        assert_eq!((view.retained_blocks(), view.pending_blocks()), (left, 0));
        assert_eq!(sub.state.counters.group_removals, removals as u64);
        assert!(sub.state.unviewed.is_empty(), "the view placed each copy");
    }
}

#[test]
fn a_live_signals_removal_behind_its_copy_by_hash_reaches_both() {
    for group in SIDES {
        let mut sub = Subscriber::new();
        sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
        let copy = hash_only(Some(WINDOW), group, 6);
        sub.take(1, vec![copy, removed(group, 5), removed(group, 6)]);
        assert!(!sub.holds(5), "group {group}");
        assert_eq!(sub.state.counters.window_only_removals, 2);
        assert!(!sub.state.rests_on_groups(), "group {group}");
    }
}

#[test]
fn window_copies_the_engine_let_go_take_no_memory() {
    for group in SIDES {
        for one_batch in [false, true] {
            let mut sub = Subscriber::new();
            sub.take(1, vec![with_tokens(Some(FULL), 0, 1)]);
            for hash in 100..2_100 {
                let copy = hash_only(Some(WINDOW), group, hash);
                if one_batch {
                    sub.take(1, vec![copy, removed(group, hash)]);
                } else {
                    sub.take(1, vec![copy]);
                    assert_eq!(sub.state.unviewed.len(), 1, "group {group}");
                    sub.take(1, vec![removed(group, hash)]);
                }
            }
            assert!(sub.state.unviewed.is_empty(), "group {group}");
            assert!(sub.state.unviewed.capacity() < 100);
        }
    }
}

#[test]
fn a_second_copy_of_a_window_block_still_protects_the_groups() {
    for group in SIDES {
        // Two copies wait, the main block places them as one, and a third is placed.
        let mut third = Subscriber::new();
        third.take(1, hybrid(group, 5));
        third.resync();
        let copy = || vec![hash_only(Some(WINDOW), group, 7)];
        let main = || vec![with_tokens(None, 0, 7)];
        for events in [copy(), copy(), main(), copy()] {
            third.take(0, events);
        }
        third.take(0, vec![removed(group, 7), removed(group, 7), removed(0, 7)]);
        third.take(2, main());
        third.take(2, vec![removed(group, 7)]);
        assert!(third.holds(7), "group {group}");

        for main_first in [false, true] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 5));
            sub.resync();
            if main_first {
                sub.take(0, vec![with_tokens(None, 0, 7)]);
            }
            for _ in 0..2 {
                sub.take(0, vec![hash_only(Some(WINDOW), group, 7)]);
            }
            sub.take(0, vec![removed(group, 7)]);
            if main_first {
                sub.take(0, vec![removed(0, 7)]);
            }
            sub.take(2, vec![with_tokens(None, 0, 7)]);
            sub.take(2, vec![removed(group, 7)]);
            assert!(sub.holds(7), "group {group}, main first: {main_first}");

            // The last copy has left, so the next restart is seen.
            sub.take(2, vec![removed(0, 7)]);
            sub.take(3, vec![with_tokens(None, group, 8)]);
            assert!(sub.holds(8), "group {group}, main first: {main_first}");
        }
    }
}

/// Past the limit the copies are not counted: their groups stay until the index is emptied.
#[test]
fn the_copies_counted_beside_the_view_are_bounded() {
    let many = |group, count: usize| {
        let hashes = (0..count).map(|at| 100 + at as i64);
        let block = |hash| KvBlock {
            block_hash: hash,
            block_size: BLOCK as i32,
            ..Default::default()
        };
        let mut store = hash_only(Some(WINDOW), group, 0);
        if let Some(Data::Stored(stored)) = &mut store.data {
            stored.blocks = hashes.clone().map(block).collect();
        }
        let mut leave = removed(group, 0);
        if let Some(Data::Removed(removed)) = &mut leave.data {
            removed.block_hashes = hashes.collect();
        }
        (store, leave)
    };
    for group in [1, 64] {
        for (count, counted) in [(UNVIEWED_CAP, true), (UNVIEWED_CAP + 1, false)] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 7));
            sub.resync();
            let (store, leave) = many(group, count);
            sub.take(0, vec![store]);
            let held = if counted { UNVIEWED_CAP } else { 0 };
            assert_eq!(sub.state.unviewed.len(), held);
            sub.take(0, vec![hash_only(None, group, 7)]);
            assert!(sub.state.unviewed.len() <= UNVIEWED_CAP);
            assert!(sub.state.unviewed.capacity() <= 2 * UNVIEWED_CAP);
            assert_eq!(size_of_val(&((group, SequenceHash(0)), 0u32)), 24);

            sub.resync();
            let (store, _) = many(group, count);
            sub.take(0, vec![store, leave]);
            sub.take(2, vec![with_tokens(None, group, 8)]);
            assert_eq!(sub.holds(8), counted, "group {group}, {count} copies");
            sub.resync();
            sub.take(3, vec![with_tokens(None, group, 8)]);
            assert!(sub.holds(8), "an emptied index counts anew");
        }
    }
}

/// The hosts empty the index first; here the new publisher's own events take the old blocks.
#[test]
fn a_replaced_publishers_groups_go_with_the_last_of_its_blocks() {
    for group in SIDES {
        let kindless = || with_tokens(None, group, 8);
        let (main_leaves, window_leaves) = (removed(0, 7), removed(group, 7));
        let both_leave = vec![main_leaves.clone(), window_leaves.clone()];
        let short_lived = vec![hash_only(None, group, 9), removed(group, 9)];
        let main_before = hash_only(Some(WINDOW), 0, 9);
        for batches in [
            vec![vec![cleared(), kindless()]],
            vec![vec![cleared()], vec![kindless()]],
            vec![vec![], vec![cleared(), kindless()]],
            vec![both_leave.clone(), vec![kindless()]],
            vec![vec![window_leaves, main_leaves], vec![kindless()]],
            vec![vec![removed(0, 7)], vec![removed(group, 7), kindless()]],
            vec![[both_leave.clone(), vec![kindless()]].concat()],
            vec![[short_lived, both_leave.clone(), vec![kindless()]].concat()],
            vec![[both_leave, vec![main_before, kindless()]].concat()],
            vec![
                vec![with_tokens(Some(FULL), 0, 9)],
                vec![cleared(), kindless()],
            ],
        ] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 7));
            for events in batches.clone() {
                sub.take(2, events);
            }
            assert!(sub.holds(8) && !sub.holds(7), "group {group}: {batches:?}");
            assert_eq!(sub.routed(8), 1, "group {group}: {batches:?}");
            sub.take(2, vec![removed(group, 8)]);
            assert!(!sub.holds(8), "group {group}: {batches:?}");
        }

        let mut resynced = Subscriber::new();
        resynced.take(1, hybrid(group, 7));
        resynced.take(2, vec![with_tokens(Some(FULL), 0, 9)]);
        resynced.resync();
        resynced.take(2, vec![kindless()]);
        assert!(resynced.holds(8), "group {group}");
    }
}

#[test]
fn what_a_new_publisher_showed_over_old_blocks_stays_when_they_go() {
    for group in SIDES {
        let all_leave = [(0, 7), (group, 7), (0, 8), (group, 8)];
        let all_leave = all_leave.map(|(group, hash)| removed(group, hash)).to_vec();
        for emptied in [vec![cleared()], all_leave] {
            let mut sub = Subscriber::new();
            sub.take(1, hybrid(group, 7));
            sub.take(2, hybrid(group, 8));
            sub.take(2, emptied);
            sub.take(2, vec![with_tokens(None, 0, 9), hash_only(None, group, 9)]);
            assert_eq!(sub.routed(9), 1);
            sub.take(2, vec![removed(group, 9)]);
            assert!(sub.holds(9), "group {group} is the new publisher's too");
            let capped = if group < 16 { 0 } else { 1 };
            assert_eq!(sub.routed(9), capped, "and of the kind it named");
        }
    }
}

#[test]
fn a_nameless_main_store_over_old_blocks_still_shows_the_main_group() {
    for group in SIDES {
        for unstamped in [false, true] {
            for again in [false, true] {
                let mut sub = Subscriber::new();
                sub.take(1, hybrid(group, 7));
                if unstamped {
                    sub.resync();
                    sub.take(0, hybrid(group, 7));
                }
                sub.take(2, vec![nameless(9); 1 + usize::from(again)]);
                sub.take(2, vec![cleared()]);
                sub.take(2, vec![with_tokens(Some(WINDOW), group, 8)]);
                sub.take(2, vec![with_tokens(None, 0, 9)]);
                sub.take(2, vec![removed(group, 9)]);
                assert!(!sub.holds(8), "8 is a window block of group {group}");
                assert!(sub.holds(9), "group {group} removed its own copy of 9");
            }
        }
    }
}

#[test]
fn a_new_publishers_signal_ends_at_its_nameless_main_store_over_old_blocks() {
    for group in SIDES {
        let mut sub = Subscriber::new();
        sub.take(1, hybrid(3, 7));
        sub.take(2, vec![with_tokens(Some(WINDOW), group, 8)]);
        sub.take(2, vec![nameless(9)]);
        sub.take(2, vec![cleared()]);
        sub.take(2, vec![with_tokens(None, group, 8)]);
        assert!(!sub.holds(8), "group {group} is no longer the signal");
        sub.take(2, vec![nameless(9), removed(group, 9)]);
        assert!(sub.holds(9), "group {group}");
    }
}

#[test]
fn a_new_publishers_batch_is_read_ahead_past_the_clear_in_it() {
    let mut sub = Subscriber::new();
    sub.take(1, hybrid(1, 7));
    let window_ahead = with_tokens(Some(WINDOW), 2, 8);
    let main = with_tokens(Some(FULL), 0, 9);
    sub.take(2, vec![cleared(), window_ahead, main]);
    assert!(sub.holds(9) && !sub.holds(8), "8 is a window group's");
}

#[test]
fn a_group_the_new_publisher_turned_into_its_main_one_is_indexed() {
    for group in SIDES {
        let mut sub = Subscriber::new();
        sub.take(1, hybrid(3, 7));
        sub.take(2, vec![hash_only(Some(WINDOW), group, 9)]);
        sub.take(2, vec![with_tokens(Some(FULL), group, 10)]);
        sub.take(2, vec![cleared(), with_tokens(None, group, 11)]);
        assert!(sub.holds(11), "group {group}");
    }
}

/// The old main group makes the new publisher's prefixes read as window copies until it is gone.
#[test]
fn a_new_window_only_publishers_signal_starts_where_the_old_blocks_end() {
    for group in SIDES {
        let leave = vec![removed(group, 8), removed(0, 7), removed(group, 7)];
        for emptied in [vec![cleared()], leave] {
            let subscriber = || {
                let mut sub = Subscriber::new();
                sub.take(1, hybrid(group, 7));
                sub.take(2, vec![with_tokens(Some(WINDOW), group, 8)]);
                sub.take(2, emptied.clone());
                sub
            };
            let mut signal = subscriber();
            signal.take(2, vec![with_tokens(None, group, 9)]);
            assert!(signal.holds(9), "group {group}");
            assert_eq!(
                signal.routed(9),
                1,
                "group {group} caps no block of its own"
            );

            let mut main = subscriber();
            main.take(2, vec![with_tokens(None, 0, 9), removed(group, 9)]);
            assert!(main.holds(9), "group {group} had no block in the index");
        }
    }
}

/// Unstamped window-only batches, then the first main store: the signal's blocks turn into copies.
fn signals_turned_into_copies(signals: &[u32], copies: usize) -> Subscriber {
    let mut sub = Subscriber::new();
    for &group in signals {
        sub.take(1, vec![with_tokens(Some(WINDOW), group, 5)]);
    }
    sub.resync();
    for &group in signals {
        for _ in 0..copies {
            sub.take(0, vec![with_tokens(None, group, 7)]);
        }
    }
    sub.take(0, vec![with_tokens(Some(FULL), 0, 9)]);
    sub.take(0, vec![removed(0, 9)]);
    sub
}

#[test]
fn copies_that_were_the_signals_blocks_protect_the_groups() {
    let singles = SIDES.map(|group| (vec![group], 1));
    let duplicated = SIDES.map(|group| (vec![group], 2));
    let pairs = PAIRS.map(|(first, second)| (vec![first, second], 1));
    for (signals, copies) in singles.into_iter().chain(duplicated).chain(pairs) {
        let mut sub = signals_turned_into_copies(&signals, copies);
        if signals.len() * copies > 1 {
            sub.take(0, vec![removed(signals[0], 7)]);
        }
        let last = signals[signals.len() - 1];
        sub.take(2, vec![with_tokens(None, 0, 7), removed(last, 7)]);
        assert!(sub.holds(7), "groups {signals:?}, {copies} copies");
    }
    for group in SIDES {
        let mut sub = signals_turned_into_copies(&[group], 1);
        sub.take(0, vec![removed(group, 7)]);
        sub.take(2, vec![with_tokens(None, group, 8)]);
        assert!(sub.holds(8), "no copy of group {group} is left");
    }
    let mut empty = Subscriber::new();
    for group in [1, 2] {
        let signal = with_tokens(Some(WINDOW), group, 5);
        empty.take(1, vec![signal, removed(group, 5)]);
    }
    empty.take(1, vec![with_tokens(Some(FULL), 0, 9), removed(0, 9)]);
    empty.take(2, vec![with_tokens(None, 1, 8)]);
    assert!(empty.holds(8), "signals without a block leave no copy");
}

/// The view's restart leaves a copy it had placed waiting for its main block.
#[test]
fn a_placed_copy_that_waits_again_protects_the_groups() {
    let mut sub = Subscriber::new();
    sub.take(1, vec![with_tokens(Some(WINDOW), 1, 5)]);
    sub.resync();
    sub.take(0, vec![with_tokens(None, 1, 7)]);
    sub.take(0, vec![hash_only(Some(WINDOW), 2, 7)]);
    sub.take(0, vec![with_tokens(None, 1, 8)]);
    sub.take(0, vec![hash_only(Some(WINDOW), 2, 8)]);
    sub.take(0, vec![with_tokens(Some(FULL), 0, 9)]);
    let gone = [(1, 7), (2, 7), (1, 8), (0, 9)];
    let gone = gone.map(|(group, hash)| removed(group, hash)).to_vec();
    sub.take(0, gone);
    assert!(sub.state.unviewed.is_empty());
    sub.take(2, vec![with_tokens(None, 0, 8), removed(2, 8)]);
    assert!(sub.holds(8), "group 2 still held its copy of 8");
}

/// The view's restart keeps one mark for the copies it had placed of a block. For the last pair
/// they are counted, since the view places none of group 16.
#[test]
fn a_second_placed_copy_over_the_first_main_group_protects_the_groups() {
    for (signal, other) in [(1, 2), (64, 2), (1, 15), (1, 16)] {
        for (unstamped, signal_left) in [(true, false), (true, true), (false, false), (false, true)]
        {
            let mut sub = Subscriber::new();
            let old = if unstamped { 0 } else { 1 };
            if unstamped {
                sub.take(1, vec![with_tokens(Some(WINDOW), signal, 5)]);
                sub.resync();
            }
            // The view must stand before the block, to name it.
            sub.take(old, vec![hash_only(Some(WINDOW), other, 6)]);
            sub.take(old, vec![removed(other, 6)]);
            sub.take(old, vec![with_tokens(Some(WINDOW), signal, 7)]);
            for _ in 0..2 {
                sub.take(old, vec![hash_only(Some(WINDOW), other, 7)]);
            }
            if signal_left {
                sub.take(old, vec![removed(signal, 7)]);
            }
            sub.take(old, vec![with_tokens(Some(FULL), 0, 9)]);
            if !signal_left {
                sub.take(2, vec![removed(signal, 7)]);
            }
            sub.take(2, vec![removed(other, 7), removed(0, 9)]);
            sub.take(2, vec![with_tokens(None, 0, 7)]);
            sub.take(2, vec![removed(other, 7)]);
            let case = (signal, other, unstamped, signal_left);
            assert!(
                sub.holds(7),
                "{case:?}: group {other} removed its last copy"
            );

            sub.resync();
            sub.take(3, vec![with_tokens(None, other, 8)]);
            assert!(sub.holds(8), "{case:?}: an emptied index counts anew");
        }
    }
}

#[test]
fn a_view_without_a_placed_copy_leaves_the_signals_blocks_counted() {
    for group in SIDES {
        let mut sub = Subscriber::new();
        sub.take(1, vec![hash_only(Some(WINDOW), 2, 6), removed(2, 6)]);
        assert!(sub.state.groups.is_some());
        sub.take(1, vec![with_tokens(Some(WINDOW), group, 7)]);
        sub.take(1, vec![with_tokens(Some(FULL), 0, 9)]);
        sub.take(1, vec![removed(group, 7), removed(0, 9)]);
        sub.take(2, vec![with_tokens(None, group, 8)]);
        assert!(sub.holds(8), "no copy of group {group} is left");
    }
}

/// A refusal that empties the index restarts the view too: its placed copy waits, not counted.
#[test]
fn a_copy_that_waits_behind_a_cap_refusal_protects_the_groups() {
    let index = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: false.into(),
    };
    let worker = index.inner.intern_worker(URL).expect("the first id");
    let mut state = WorkerIndexState::default();
    let mut take = |incarnation, events| {
        let batch = batch(None, incarnation, events);
        apply_batch_measured(&batch, URL, worker, &index, &mut state);
        state.blocks.contains_key(SequenceHash::from(7i64))
    };
    assert!(take(1, hybrid(1, 7)));
    index.empty_next.set(true);
    assert!(!take(1, vec![with_tokens(None, 0, 8)]), "refused");
    assert!(take(2, vec![with_tokens(None, 0, 7)]));
    assert!(take(2, vec![removed(1, 7)]), "group 1 still held its copy");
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

/// The copies an engine holds, over publishers that number their groups anew once the blocks of
/// the one before are gone: the groups end exactly then, however the events are cut into batches.
#[test]
fn the_groups_rest_on_exactly_the_copies_an_engine_still_holds() {
    let (mut replaced_over_blocks, mut one_batch) = (0, 0);
    for seed in 0..32 {
        let mut rng = Engine::new(seed);
        let mut sub = Subscriber::new();
        sub.take(1, vec![]);
        let mut groups = [0, 1, 64];
        let mut named = BTreeSet::new();
        let mut copies: Vec<(u32, i64)> = Vec::new();
        let (mut stamp, mut replaced) = (1, false);
        for step in 0..1_000 {
            let restarts = rng.below(8) == 0 && !replaced;
            if restarts {
                (stamp, replaced) = (stamp + 1, true);
                replaced_over_blocks += u32::from(!copies.is_empty());
            }
            let mut events = Vec::new();
            for _ in 0..rng.below(7) {
                if replaced && copies.is_empty() {
                    one_batch += u32::from(!events.is_empty());
                    replaced = false;
                    named.clear();
                    groups.rotate_left(1 + rng.below(2) as usize);
                }
                let leaves = replaced || copies.len() == 8 || rng.below(2) == 0;
                if leaves && !copies.is_empty() {
                    if rng.below(12) == 0 {
                        copies.clear();
                        events.push(cleared());
                        continue;
                    }
                    let (group, hash) = copies.swap_remove(rng.below(copies.len() as u64) as usize);
                    events.push(removed(group, hash));
                    continue;
                }
                let (at, hash) = (rng.below(3) as usize, 1 + rng.below(3) as i64);
                let named = named.insert(at) || rng.below(2) == 0;
                events.push(if at == 0 {
                    with_tokens(named.then_some(FULL), groups[at], hash)
                } else {
                    hash_only(named.then_some(WINDOW), groups[at], hash)
                });
                copies.push((groups[at], hash));
            }
            let unstamped = !restarts && rng.below(4) == 0;
            sub.take(if unstamped { 0 } else { stamp }, events);
            let main: BTreeSet<i64> = (1..=3).filter(|&hash| sub.holds(hash)).collect();
            let copies_of_main = copies.iter().filter(|(group, _)| *group == groups[0]);
            let expected: BTreeSet<i64> = copies_of_main.map(|&(_, hash)| hash).collect();
            assert_eq!(main, expected, "seed {seed}, step {step}");
            let rests = sub.state.rests_on_groups();
            assert_eq!(rests, !copies.is_empty(), "seed {seed}, step {step}");
            if !replaced && rng.below(16) == 0 {
                sub.resync();
                copies.clear();
            }
        }
    }
    assert!(replaced_over_blocks > 1_000 && one_batch > 1_000);
}

#[test]
fn a_followed_engines_prefixes_are_the_index_over_clears_resyncs_and_restarts() {
    let (mut resyncs, mut restarts, mut clears, mut gaps) = (0, 0, 0, 0);
    let mut checks = 0;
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
                    // No host emptied the index: the new publisher's own clear does.
                    clears += 1;
                    engine.restart();
                    let steps = engine.below(4);
                    let events = (0..steps).flat_map(|_| engine.step());
                    let events = iter::once(cleared()).chain(events).collect();
                    sub.take(engine.life, events);
                }
                2 => {
                    resyncs += 1;
                    for _ in 0..engine.below(12) {
                        engine.step();
                    }
                    sub.resync();
                    for chunk in engine.snapshot() {
                        sub.take(engine.life, chunk);
                    }
                }
                3 => {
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
    assert!(resyncs > 1_000 && restarts > 1_000 && clears > 1_000 && gaps > 1_000);
    assert_eq!(checks, 48_000);
}
