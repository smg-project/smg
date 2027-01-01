use std::sync::{mpsc, Arc};

use super::*;

#[cfg(feature = "in-process")]
pub(crate) mod ended;
#[cfg(feature = "controller")]
mod ended_requests;

thread_local! {
    static BETWEEN_OLDEST: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
    static AFTER_INSERT_UNLOCK: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
    static BEFORE_LOCK_LANES: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
}

pub(super) fn pause_between_oldest_updates() {
    if let Some(hook) = BETWEEN_OLDEST.with(Cell::take) {
        hook();
    }
}

pub(super) fn pause_after_insert_unlock() {
    if let Some(hook) = AFTER_INSERT_UNLOCK.with(Cell::take) {
        hook();
    }
}

pub(super) fn pause_before_lock_lanes() {
    if let Some(hook) = BEFORE_LOCK_LANES.with(Cell::take) {
        hook();
    }
}

#[cfg(feature = "controller")]
pub(super) fn on_next_oldest_pause(hook: impl FnOnce() + 'static) {
    BETWEEN_OLDEST.with(|slot| slot.set(Some(Box::new(hook))));
}

#[cfg(feature = "controller")]
pub(crate) fn on_next_insert_unlock_pause(hook: impl FnOnce() + 'static) {
    AFTER_INSERT_UNLOCK.with(|slot| slot.set(Some(Box::new(hook))));
}

#[cfg(any(feature = "controller", feature = "in-process"))]
pub(crate) fn on_next_lock_lanes_pause(hook: impl FnOnce() + 'static) {
    BEFORE_LOCK_LANES.with(|slot| slot.set(Some(Box::new(hook))));
}

#[cfg(feature = "in-process")]
impl RankCredit {
    pub(crate) fn told_behind(&self) -> (u64, u64, u64) {
        (
            self.done.load(Ordering::Acquire) >> DONE_BITS,
            self.told().since.load(Ordering::Acquire),
            self.told_delay().load(Ordering::Acquire),
        )
    }
}

/// Pins this thread's lane, so a test owns one lane per thread. A lane
/// that a row does not have is refused here, not at the next dispatch.
pub(crate) fn take_lane(lane: usize) {
    assert!(lane < DISPATCH_LANES, "a row has {DISPATCH_LANES} lanes");
    LANE.with(|drawn| drawn.set(Some(lane)));
}

impl RankCredit {
    pub(crate) fn held_for_test(&self) -> (HeldCredit, u16) {
        (
            self.held_credit(),
            self.unsized_held.load(Ordering::Relaxed),
        )
    }

    fn words_for_test(&self) -> (u64, u64, u16, u64) {
        let (HeldCredit { tokens, requests }, unsized_held) = self.held_for_test();
        let estimated = self.estimated_held.load(Ordering::Relaxed);
        (tokens, requests, unsized_held, estimated)
    }

    pub(crate) fn settle_for_test(&self) {
        self.settle();
    }

    pub(crate) fn singles_for_test(&self) -> usize {
        let held_lanes = self.lock_lanes();
        held_lanes.iter().map(|lane| lane.len()).sum()
    }

    pub(crate) fn folds_for_test(&self) -> ([(u64, u32); 2], bool) {
        let folds = *self.folds.lock();
        let of = |fold: Fold| (fold.newest_micros, fold.sends);
        ([of(folds.first), of(folds.second)], folds.sealed)
    }

    pub(crate) fn lanes_held_for_test(&self) -> bool {
        self.lanes.iter().all(|lane| lane.dispatches.is_locked())
    }
}

fn read_of(folds: Folds, sends: Vec<(u64, SendSize)>) -> HeldSends {
    let mut lanes: [Vec<(u64, SendSize)>; DISPATCH_LANES] = Default::default();
    lanes[0] = sends;
    (folds, lanes, Default::default())
}

#[test]
fn a_lanes_dispatches_are_held_by_instant_and_let_go_through_one() {
    let mut dispatches = Dispatches::default();
    assert_eq!(dispatches.oldest(), None);
    dispatches.hold(20, SendSize::stated(2));
    dispatches.hold(30, SendSize::stated(3));
    assert_eq!(dispatches.oldest(), Some(20));
    dispatches.hold(10, SendSize::stated(1));
    dispatches.hold(25, SendSize::stated(4));
    dispatches.hold(20, SendSize::stated(5));
    assert_eq!((dispatches.oldest(), dispatches.len()), (Some(10), 5));
    assert_eq!(dispatches.let_go(9), None);
    assert_eq!(dispatches.let_go(10), Some((10, SendSize::stated(1))));
    assert_eq!(dispatches.let_go(19), None);
    assert_eq!(dispatches.oldest(), Some(20));
    let gone: Vec<(u64, u32)> = std::iter::from_fn(|| dispatches.let_go(u64::MAX))
        .map(|(at, size)| (at, size.tokens()))
        .collect();
    assert_eq!(gone, [(20, 2), (20, 5), (25, 4), (30, 3)]);
    assert_eq!((dispatches.oldest(), dispatches.len()), (None, 0));
}

#[test]
fn a_release_leaves_the_rows_oldest_instant_at_the_lowest_front_of_its_lanes() {
    let row = RankCredit::default();
    let oldest = || row.oldest_micros.load(Ordering::Acquire);
    take_lane(0);
    row.record(30, SendSize::stated(1));
    take_lane(1);
    row.record(10, SendSize::stated(1));
    row.record(20, SendSize::stated(1));
    assert_eq!(oldest(), 10);
    assert_eq!(row.counts_through(15).requests, 2);
    assert_eq!(oldest(), 20, "the second lane's front");
    assert_eq!(row.counts_through(25).requests, 1);
    assert_eq!(oldest(), 30, "the first lane's front");
    assert_eq!(row.counts_through(30).requests, 0);
    assert_eq!(oldest(), u64::MAX, "no lane holds a dispatch");
}

#[test]
fn a_rank_is_found_behind_one_the_table_dropped() {
    let at = |id: u64| RankTable::start(&(WorkerId(id), 0)) & 7;
    let alike: Vec<RankKey> = (1..)
        .filter(|&id| at(id) == at(1))
        .take(3)
        .map(|id| (WorkerId(id), 0))
        .collect();
    let mut table = RankTable::default();
    for &rank in &alike {
        table.insert(rank, Arc::new(RankCredit::default()));
    }
    assert!(alike.iter().all(|rank| table.contains_key(rank)));
    let table = table.retained(|rank, _| *rank != alike[0]);
    assert!(!table.contains_key(&alike[0]));
    assert!(table.contains_key(&alike[1]) && table.contains_key(&alike[2]));
    assert_eq!(table.iter().count(), 2);
}

#[test]
fn retained_shrinks_after_downscale_and_skips_alloc_when_empty() {
    let mut table = RankTable::default();
    let mut rows = Vec::with_capacity(1_024);
    for id in 1..=1_024u64 {
        let key = (WorkerId(id), 0);
        let row = Arc::new(RankCredit::default());
        table.insert(key, Arc::clone(&row));
        rows.push((key, row));
    }
    assert_eq!(table.slot_count(), 2_048);
    assert_eq!(table.iter().count(), 1_024);

    let empty = table.retained(|_, _| false);
    assert!(empty.is_empty());
    assert_eq!(empty.slot_count(), 0);
    assert_eq!(empty.iter().count(), 0);
    assert!(empty.get(&rows[0].0).is_none());

    let still_empty = RankTable::default().retained(|_, _| true);
    assert!(still_empty.is_empty());
    assert_eq!(still_empty.slot_count(), 0);

    for (keep, expected_slots) in [
        (1usize, 4usize),
        (2, 4),
        (3, 8),
        (4, 8),
        (5, 16),
        (1_024, 2_048),
    ] {
        let shrunk = table.retained(|(w, _), _| w.0 <= keep as u64);
        assert_eq!(shrunk.slot_count(), expected_slots, "keep={keep}");
        assert_eq!(shrunk.iter().count(), keep, "keep={keep}");
        for (key, row) in &rows[..keep] {
            let got = shrunk.get(key).expect("kept entry present");
            assert!(Arc::ptr_eq(got, row), "keep={keep} {key:?}");
        }
        if keep < rows.len() {
            assert!(shrunk.get(&rows[keep].0).is_none(), "keep={keep}");
        }
    }

    let wrap_keys: Vec<RankKey> = (1..)
        .map(|id| (WorkerId(id), 0))
        .filter(|key| RankTable::start(key) & 3 == 3)
        .take(2)
        .collect();
    let other_key = (WorkerId(wrap_keys[1].0 .0 + 1), 0);
    let mut wrap_table = RankTable::default();
    for &key in &[wrap_keys[0], wrap_keys[1], other_key] {
        wrap_table.insert(key, Arc::new(RankCredit::default()));
    }
    let wrap_shrunk = wrap_table.retained(|rank, _| *rank != other_key);
    assert_eq!(wrap_shrunk.slot_count(), 4);
    assert!(wrap_shrunk.contains_key(&wrap_keys[0]));
    assert!(wrap_shrunk.contains_key(&wrap_keys[1]));
    assert!(!wrap_shrunk.contains_key(&other_key));

    let credits = Credits::default();
    for id in 1..=1_024u64 {
        credits.entry((WorkerId(id), 0));
    }
    assert_eq!(credits.tally.load().slot_count(), 2_048);
    let keep_a = credits
        .tally
        .load()
        .get(&(WorkerId(1), 0))
        .map(Arc::clone)
        .expect("w1");
    let keep_b = credits
        .tally
        .load()
        .get(&(WorkerId(2), 0))
        .map(Arc::clone)
        .expect("w2");
    credits.forget(|(w, _)| w.0 > 2, None, &|| 20);
    {
        let after = credits.tally.load();
        assert_eq!(after.slot_count(), 4);
        assert_eq!(after.iter().count(), 2);
        assert!(Arc::ptr_eq(
            after.get(&(WorkerId(1), 0)).expect("w1"),
            &keep_a
        ));
        assert!(Arc::ptr_eq(
            after.get(&(WorkerId(2), 0)).expect("w2"),
            &keep_b
        ));
    }
    credits.forget(|_| true, None, &|| 30);
    assert!(credits.tally.load().is_empty());
    assert_eq!(credits.tally.load().slot_count(), 0);
}

#[test]
fn a_read_across_a_release_counts_no_more_unsized_dispatches_than_dispatches() {
    const HELD: u32 = 64;
    let row = RankCredit::default();
    for at in 1..=u64::from(HELD) {
        row.record(at, SendSize::stated(0));
    }
    let held = row.held_word();
    row.release_through(u64::from(HELD));
    let read = row.sent_behind(&held);
    assert_eq!((read.requests, read.unsized_requests), (HELD, 0));
    assert_eq!(row.sent_through(0), SentCredit::default());
}

#[test]
fn a_read_across_a_release_adds_no_estimate_of_a_dispatch_let_go() {
    const HELD: u32 = 64;
    const EACH: u32 = 3;
    let row = RankCredit::default();
    for at in 1..=u64::from(HELD) {
        row.record(at, SendSize::estimated(EACH));
    }
    let held = row.held_word();
    row.release_through(u64::from(HELD));
    let read = row.counts_behind(&held);
    let counts = DispatchCounts {
        requests: HELD,
        tokens: 0,
    };
    assert_eq!(read, counts);
    assert_eq!(row.counts_through(0), DispatchCounts::default());
}

#[test]
fn a_read_between_a_releases_writes_counts_no_more_unsized_dispatches_than_dispatches() {
    const HELD: u32 = 64;
    let row = RankCredit::default();
    for at in 1..=u64::from(HELD) {
        row.record(at, SendSize::stated(0));
    }
    let mut gone = 0;
    let mut held_lanes = row.lock_lanes();
    for dispatches in &mut held_lanes {
        while let Some((_, size)) = dispatches.let_go(u64::from(HELD)) {
            let unpriced = row.unprice(size);
            let read = row.sent_through(0);
            assert_eq!(
                (read.requests, read.unsized_requests),
                (HELD - gone, HELD - gone - 1),
                "the dispatches beside those of no tokens, {gone} let go"
            );
            row.take_out(unpriced);
            gone += 1;
        }
    }
    drop(held_lanes);
    assert_eq!(gone, HELD, "one read at each dispatch let go");
    assert_eq!(row.sent_through(u64::from(HELD)), SentCredit::default());
}

#[test]
fn a_read_between_a_releases_writes_adds_no_estimate_of_a_dispatch_let_go() {
    const HELD: u32 = 64;
    const EACH: u32 = 3;
    let row = RankCredit::default();
    for at in 1..=u64::from(HELD) {
        row.record(at, SendSize::estimated(EACH));
    }
    let mut gone = 0;
    let mut held_lanes = row.lock_lanes();
    for dispatches in &mut held_lanes {
        while let Some((_, size)) = dispatches.let_go(u64::from(HELD)) {
            let unpriced = row.unprice(size);
            let read = row.counts_through(0);
            let counts = DispatchCounts {
                requests: HELD - gone,
                tokens: u64::from(EACH) * u64::from(HELD - gone - 1),
            };
            assert_eq!(read, counts, "the documents' two numbers, {gone} let go");
            row.take_out(unpriced);
            gone += 1;
        }
    }
    drop(held_lanes);
    assert_eq!(gone, HELD, "one read at each dispatch let go");
    let left = row.counts_through(u64::from(HELD));
    assert_eq!(left, DispatchCounts::default());
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the dispatch stated its size")]
fn the_value_of_a_stated_dispatch_made_for_an_estimate_stops_a_debug_build() {
    let _unpriced = RankCredit::unpriced_stated(SendSize::estimated(3));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the dispatch stated its size")]
fn the_value_of_a_stated_dispatch_made_for_one_of_no_tokens_stops_a_debug_build() {
    let _unpriced = RankCredit::unpriced_stated(SendSize::stated(0));
}

#[test]
fn a_copy_holds_the_longest_of_its_reads_and_of_two_as_long_the_earlier() {
    let read = |tokens| read_of(Folds::default(), vec![(91_300, SendSize::stated(tokens))]);
    let longest = Credits::longest_read([HeldSends::default(), read(317)].into_iter());
    assert_eq!(longest.1, read(317).1, "the read that holds a dispatch");
    let longest = Credits::longest_read([read(317), read(211)].into_iter());
    assert_eq!(longest.1, read(317).1, "the earlier of two as long");
    let worker = WorkerId(7);
    let standing = [Credits::default(), Credits::default()];
    for tally in &standing {
        let row = tally.entry((worker, 0)).expect("the rank's entry");
        row.record(91_300, SendSize::stated(317));
    }
    let first = standing[0].entry((worker, 0)).expect("the rank's entry");
    first.release_through(u64::MAX);
    let copy = Credits::default();
    copy.copy_fullest(standing.iter());
    assert_eq!(copy.held(worker), 1, "the dispatch the second holds");
    let held: Vec<_> = standing.iter().map(|tally| tally.held(worker)).collect();
    assert_eq!(held, [0, 1], "the first let its own go");
}

#[test]
fn a_read_is_as_long_as_the_dispatches_it_counts_folded_or_not() {
    let at = |instant| (instant, SendSize::stated(317));
    let folded = Folds {
        first: Fold {
            newest_micros: 91_302,
            tokens: 634,
            estimates: 0,
            sends: 2,
            unsized_sends: 0,
            early: false,
        },
        ..Folds::default()
    };
    let in_lanes = read_of(Folds::default(), vec![at(91_310), at(91_320), at(91_330)]);
    let with_a_fold = read_of(folded, vec![at(91_310), at(91_320)]);
    let longest = Credits::longest_read([in_lanes, with_a_fold].into_iter());
    assert_eq!(longest.0.sends(), 2, "the read that counts four");
    assert_eq!(longest.1[0].len(), 2);
}

#[test]
fn a_copy_holds_each_dispatch_in_the_lane_it_stood_in() {
    let worker = WorkerId(7);
    let standing = Credits::default();
    let row = standing.entry((worker, 0)).expect("the rank's entry");
    take_lane(0);
    for at in [91_310, 91_320, 91_330] {
        row.record(at, SendSize::stated(317));
    }
    take_lane(1);
    for at in [91_300, 91_305] {
        row.record(at, SendSize::stated(317));
    }
    let instants = |read: &[(u64, SendSize)]| read.iter().map(|&(at, _)| at).collect::<Vec<_>>();
    let read = row.held_sends();
    assert_eq!(instants(&read.1[0]), [91_310, 91_320, 91_330]);
    assert_eq!(instants(&read.1[1]), [91_300, 91_305]);
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    assert_eq!(copy.held(worker), 5, "every dispatch");
    let copied = copy.entry((worker, 0)).expect("the rank's entry");
    assert_eq!(copied.held_sends().1, read.1, "lane by lane");
    assert_eq!(copied.words_for_test(), row.words_for_test());
    let oldest = copied.oldest_micros.load(Ordering::Acquire);
    assert_eq!(oldest, 91_300, "the lowest front of its lanes");
}

#[test]
fn a_copy_folds_two_lanes_of_one_instant_as_the_row_does() {
    let worker = WorkerId(7);
    let standing = Credits::default();
    let row = standing.entry((worker, 0)).expect("the rank's entry");
    let one = SendSize::stated(1);
    take_lane(1);
    row.record(10, SendSize::stated(100));
    take_lane(0);
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    let copied = copy.entry((worker, 0)).expect("the rank's entry");
    for row in [&row, &copied] {
        row.record(10, one);
        row.record(10, one);
        for _ in 0..RANK_CREDIT_KEPT - 2 {
            row.record(20, one);
        }
        assert_eq!(row.counts_through(9).requests, 8_193);
        assert_eq!(row.folds_for_test(), ([(10, 2), (0, 0)], true));
        row.record(30, one);
        let read = row.counts_through(10);
        assert_eq!((read.requests, read.tokens), (8_192, 8_291));
        assert_eq!(row.folds_for_test(), ([(20, 2), (0, 0)], true));
    }
}

#[test]
fn a_stated_size_of_no_tokens_is_held_as_a_send_of_no_stated_size() {
    assert_eq!(SendSize::stated(0), SendSize::estimated(0));
    let row = RankCredit::default();
    row.record(1, SendSize::stated(0));
    assert_eq!(row.words_for_test(), (0, 1, 1, 0));
}

#[test]
fn a_size_at_the_marks_bit_is_held_under_it_and_in_its_own_word() {
    const MOST: u64 = (1 << 30) - 1;
    for size in [1u32 << 30, 1 << 31, u32::MAX] {
        let row = RankCredit::default();
        row.record(1, SendSize::stated(size));
        assert_eq!(row.words_for_test(), (MOST, 1, 0, 0), "stated {size}");
        row.record(2, SendSize::estimated(size));
        assert_eq!(row.words_for_test(), (MOST, 2, 1, MOST), "{size}");
        let read = row.counts_through(1);
        assert_eq!((read.requests, read.tokens), (1, MOST), "{size}");
        assert_eq!(row.words_for_test(), (0, 1, 1, MOST), "{size}");
        row.counts_through(2);
        assert_eq!(row.words_for_test(), (0, 0, 0, 0), "{size}");
    }
}

#[test]
fn a_mixed_lane_reads_back_to_nothing_by_a_release_and_by_a_folds_release() {
    let mixed = [
        SendSize::stated(7),
        SendSize::estimated(101),
        SendSize::stated(5),
    ];
    let row = RankCredit::default();
    for (at, size) in (1..).zip(mixed) {
        row.record(at, size);
    }
    assert_eq!(row.words_for_test(), (12, 3, 1, 101));
    let read = row.counts_through(0);
    assert_eq!((read.requests, read.tokens), (3, 113));
    let sent = row.sent_through(0);
    assert_eq!((sent.requests, sent.tokens), (3, 12));
    assert_eq!(sent.unsized_requests, 1);
    row.counts_through(1);
    assert_eq!(row.words_for_test(), (5, 2, 1, 101));
    row.counts_through(2);
    assert_eq!(row.words_for_test(), (5, 1, 0, 0));
    row.counts_through(3);
    assert_eq!(row.words_for_test(), (0, 0, 0, 0));

    let row = RankCredit::default();
    for at in 0..RANK_CREDIT_KEPT {
        row.record(at + 1, mixed[(at % 3) as usize]);
    }
    assert_eq!(
        row.words_for_test(),
        (2_731 * 7 + 2_730 * 5, 8_192, 2_731, 2_731 * 101)
    );
    for at in RANK_CREDIT_KEPT..RANK_CREDIT_KEPT + 2 {
        row.record(at + 1, mixed[(at % 3) as usize]);
    }
    let counted = (2_732 * 7 + 2_731 * 5, 8_194, 2_731, 2_731 * 101);
    assert_eq!(row.words_for_test(), counted, "every dispatch counts");
    row.counts_through(2);
    assert_eq!(row.words_for_test(), counted, "a fold goes whole or stays");
    assert_eq!(row.folds_for_test(), ([(3, 3), (0, 0)], true));
    row.counts_through(3);
    assert_eq!(
        row.words_for_test(),
        (2_731 * 7 + 2_730 * 5, 8_191, 2_730, 2_730 * 101),
        "the three went, each with its own word's share"
    );
    row.counts_through(u64::MAX);
    assert_eq!(row.words_for_test(), (0, 0, 0, 0));
}

#[test]
fn a_read_called_for_runs_one_release_and_states_the_rows_oldest_instant() {
    let row = RankCredit::default();
    let (first, last) = (10, 10 + RANK_CREDIT_KEPT);
    for at in first..=last {
        row.record(at, SendSize::stated(1));
    }
    let oldest = || row.oldest_micros.load(Ordering::Acquire);
    let handed = |through_micros| {
        let mut handed = Vec::new();
        row.each_through(through_micros, |at_micros, _| handed.push(at_micros));
        handed
    };
    let every = RANK_CREDIT_KEPT as u32 + 1;
    assert_eq!(oldest(), READ_CALLED_FOR, "the dispatch past the bound");
    assert_eq!(row.counts_through(0).requests, every);
    assert_eq!(oldest(), READ_CALLED_FOR, "a read of no sample leaves it");
    assert_eq!(row.singles_for_test(), every as usize, "one waits");
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
    let in_lanes: Vec<u64> = (first + 2..=last).collect();
    assert_eq!(handed(first - 1), in_lanes);
    assert_eq!(row.folds_for_test(), ([(first + 1, 2), (0, 0)], true));
    assert_eq!(oldest(), first + 1, "the fold's instant");
    assert_eq!(row.counts_through(first).requests, every);
    assert_eq!(handed(first), in_lanes);
    assert_eq!(oldest(), first + 1, "a read short of it stores none");
    assert_eq!(handed(first + 1), in_lanes);
    assert_eq!(oldest(), first + 2, "a read that reaches it releases");
    assert_eq!(row.counts_through(first + 1).requests, every - 2);
}

#[test]
fn a_report_sampled_at_a_folds_instant_releases_it_and_leaves_the_later_dispatches() {
    let (at, later) = (5_000, 6_000);
    let row = RankCredit::default();
    for _ in 0..RANK_CREDIT_KEPT {
        row.record(at, SendSize::stated(7));
    }
    for _ in 0..100 {
        row.record(later, SendSize::stated(7));
    }
    let every = RANK_CREDIT_KEPT + 100;
    assert_eq!(row.words_for_test(), (7 * every, every, 0, 0));
    let left = row.counts_through(at);
    assert_eq!((left.requests, left.tokens), (100, 700));
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
}

#[test]
fn a_row_that_takes_more_than_its_bound_a_report_settles_at_the_steady_cases_numbers() {
    let row = RankCredit::default();
    let (mut now, mut priced) = (1, Vec::new());
    for _ in 0..4 {
        let mut sample = now;
        for sent in 1..=10_000 {
            now += 1;
            row.record(now, SendSize::stated(1));
            if sent == 1_000 {
                sample = now;
            }
        }
        priced.push(row.counts_through(sample).requests);
    }
    assert_eq!(priced, [10_000, 18_191, 18_190, 18_190]);
    assert_eq!(row.counts_through(now), DispatchCounts::default());
    assert_eq!(row.words_for_test(), (0, 0, 0, 0));
}

#[derive(Default)]
struct PlainHistory {
    entries: VecDeque<(u64, u64, u64)>,
    sealed: bool,
}

impl PlainHistory {
    fn record(&mut self, at_micros: u64, tokens: u64) {
        self.entries.push_back((at_micros, tokens, 1));
        if self.entries.len() as u64 > RANK_CREDIT_KEPT {
            let oldest = usize::from(self.sealed);
            if let Some((_, tokens, dispatches)) = self.entries.remove(oldest) {
                let behind = &mut self.entries[oldest];
                behind.1 += tokens;
                behind.2 += dispatches;
            }
        }
    }

    fn read(&mut self, through_micros: u64) -> (u64, u64) {
        while self
            .entries
            .front()
            .is_some_and(|&(at_micros, ..)| at_micros <= through_micros)
        {
            self.entries.pop_front();
            self.sealed = false;
        }
        let fold_first = self.entries.front().is_some_and(|&(.., n)| n > 1);
        if through_micros != 0 && fold_first {
            self.sealed = true;
        }
        let entries = self.entries.iter();
        entries.fold((0, 0), |(dispatches, tokens), &(_, of, n)| {
            (dispatches + n, tokens + of)
        })
    }
}

#[test]
fn a_row_reads_what_the_plain_rule_reads_at_every_read_of_seeded_sequences() {
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }
    for seed in 1..=6u64 {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let row = RankCredit::default();
        let mut plain = PlainHistory::default();
        let (mut now, mut sample) = (1u64, 0u64);
        for _ in 0..40 {
            for _ in 0..1 + next(&mut state) % 3_000 {
                now += next(&mut state) % 3;
                let drawn = next(&mut state);
                let tokens = 1 + (drawn >> 8) % 1_024;
                let size = if drawn.is_multiple_of(8) {
                    SendSize::estimated(tokens as u32)
                } else {
                    SendSize::stated(tokens as u32)
                };
                row.record(now, size);
                plain.record(now, tokens);
            }
            for _ in 0..1 + next(&mut state) % 3 {
                let through = match next(&mut state) % 8 {
                    0 => 0,
                    1 => sample.saturating_sub(next(&mut state) % 5).max(1),
                    _ => {
                        let back = next(&mut state) % (3 * RANK_CREDIT_KEPT);
                        sample = now.saturating_sub(back).max(1);
                        sample
                    }
                };
                let counts = row.counts_through(through);
                let read = (u64::from(counts.requests), counts.tokens);
                assert_eq!(
                    read,
                    plain.read(through),
                    "seed {seed}, a read through {through}"
                );
            }
        }
        row.settle_for_test();
        let ([first, second], _) = row.folds_for_test();
        let folds = usize::from(first.1 != 0) + usize::from(second.1 != 0);
        assert_eq!(
            row.singles_for_test() + folds,
            plain.entries.len(),
            "seed {seed}"
        );
    }
}

#[test]
fn a_read_while_dispatches_wait_past_the_bound_reads_what_the_plain_rule_reads() {
    let batch = SETTLE_BATCH;
    for waiting in [1, 100, batch - 1, batch, batch + 1, batch + 44] {
        let (first, last) = (10, 9 + RANK_CREDIT_KEPT + waiting);
        let folds_end = first + waiting;
        for through in [0, first - 1, first + 1, folds_end - 1, folds_end, last] {
            let row = RankCredit::default();
            let mut plain = PlainHistory::default();
            let both = |row: &RankCredit, plain: &mut PlainHistory, at| {
                row.record(at, SendSize::stated(3));
                plain.record(at, 3);
            };
            let agree = |row: &RankCredit, plain: &mut PlainHistory, through| {
                let counts = row.counts_through(through);
                let read = (u64::from(counts.requests), counts.tokens);
                assert_eq!(
                    read,
                    plain.read(through),
                    "{waiting} past, through {through}"
                );
            };
            for at in first..=last {
                both(&row, &mut plain, at);
            }
            let ([folded, _], sealed) = row.folds_for_test();
            let settled = if waiting < batch { 0 } else { batch + 1 };
            assert_eq!((u64::from(folded.1), sealed), (settled, false));
            let in_lanes = RANK_CREDIT_KEPT + waiting - settled;
            assert_eq!(row.singles_for_test() as u64, in_lanes);
            let mark = row.oldest_micros.load(Ordering::Acquire);
            assert_eq!(mark, READ_CALLED_FOR, "a read is called for");
            agree(&row, &mut plain, through);
            for at in last + 1..=last + 300 {
                both(&row, &mut plain, at);
            }
            agree(&row, &mut plain, last + 150);
            agree(&row, &mut plain, u64::MAX);
            assert_eq!(row.words_for_test(), (0, 0, 0, 0));
        }
    }
}

#[test]
fn a_read_of_no_sample_seals_no_fold_and_leaves_the_read_called_for() {
    let row = RankCredit::default();
    let mut plain = PlainHistory::default();
    let both = |plain: &mut PlainHistory, at| {
        row.record(at, SendSize::stated(3));
        plain.record(at, 3);
    };
    let agree = |plain: &mut PlainHistory, through| {
        let counts = row.counts_through(through);
        let read = (u64::from(counts.requests), counts.tokens);
        assert_eq!(read, plain.read(through), "a read through {through}");
    };
    let oldest = || row.oldest_micros.load(Ordering::Acquire);
    for at in 0..=RANK_CREDIT_KEPT {
        both(&mut plain, at);
    }
    assert_eq!(oldest(), 0, "an instant under the mark stays");
    agree(&mut plain, 0);
    assert_eq!(row.folds_for_test(), ([(1, 2), (0, 0)], false));
    assert_eq!(oldest(), READ_CALLED_FOR, "the release leaves it");
    let last = RANK_CREDIT_KEPT + 600;
    for at in RANK_CREDIT_KEPT + 1..=last {
        both(&mut plain, at);
    }
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(601, 602), (0, 0)], false));
    agree(&mut plain, 300);
    assert_eq!(row.folds_for_test(), ([(601, 602), (0, 0)], true));
    assert_eq!(oldest(), 601, "the fold's instant behind the mark");
    for at in last + 1..=last + 10 {
        both(&mut plain, at);
    }
    agree(&mut plain, 600);
    agree(&mut plain, 601);
    agree(&mut plain, u64::MAX);
    assert_eq!(row.words_for_test(), (0, 0, 0, 0));
}

/// Lays the row's oldest instant as it stands between a dispatch's count and its call for a read;
/// no case can stop a dispatch there.
#[test]
fn a_read_between_the_two_writes_of_the_first_dispatch_past_the_bound_seals_no_fold() {
    let row = RankCredit::default();
    let mut plain = PlainHistory::default();
    let both = |plain: &mut PlainHistory, at| {
        row.record(at, SendSize::stated(1));
        plain.record(at, 1);
    };
    let counted = |through| u64::from(row.counts_through(through).requests);
    let (first, last) = (10, 10 + RANK_CREDIT_KEPT);
    for at in first..=last {
        both(&mut plain, at);
    }
    let every = RANK_CREDIT_KEPT + 1;
    row.oldest_micros.store(first, Ordering::Release);
    assert_eq!(counted(first - 1), every);
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
    assert_eq!(plain.read(first - 1), (every, every));
    assert!(plain.sealed, "the plain rule seals at that read");
    row.oldest_micros
        .fetch_min(READ_CALLED_FOR, Ordering::AcqRel);
    for at in last + 1..=last + 3 {
        both(&mut plain, at);
    }
    assert_eq!(counted(first - 1), every + 3);
    assert_eq!(plain.read(first - 1), (every + 3, every + 3));
    assert_eq!(row.folds_for_test(), ([(first + 4, 5), (0, 0)], true));
    assert_eq!(counted(first + 1), every + 3);
    assert_eq!(plain.read(first + 1), (every + 1, every + 1));
    assert_eq!(counted(first + 4), every - 2);
    assert_eq!(plain.read(first + 4), (every + 1, every + 1));
    assert_eq!(counted(first + 5), every - 3);
    assert_eq!(plain.read(first + 5), (every - 3, every - 3));
}

#[test]
fn a_row_whose_folds_hold_their_most_dispatches_lets_its_oldest_go_at_each_settle() {
    const FOLDED: u64 = 49_152;
    const KEPT: u64 = RANK_CREDIT_KEPT;
    let size = |at: u64| {
        if at.is_multiple_of(3) {
            SendSize::estimated(at as u32)
        } else {
            SendSize::stated(at as u32)
        }
    };
    let words = |held: [std::ops::RangeInclusive<u64>; 2]| {
        let mut words = (0, 0, 0u16, 0);
        for at in held.into_iter().flatten() {
            let size = size(at);
            words.0 += u64::from(size.tokens());
            words.1 += 1;
            words.2 += u16::from(size.is_unsized());
            words.3 += u64::from(size.estimate());
        }
        words
    };
    let worker = WorkerId(7);
    let standing = Credits::default();
    let row = standing.entry((worker, 0)).expect("the rank's entry");
    let folded = || u64::from(row.folded.load(Ordering::Relaxed));
    let mut at = 0;
    while folded() < FOLDED {
        at += 1;
        row.record(at, size(at));
        assert!(
            row.words_for_test().1 == at || folded() == FOLDED,
            "each counts"
        );
        assert!(at < 60_000, "the folds take dispatches still");
    }
    assert_eq!(at, FOLDED + KEPT + 191);
    assert_eq!(
        row.words_for_test(),
        words([1..=FOLDED, at - KEPT + 1..=at])
    );
    let ([first, second], sealed) = row.folds_for_test();
    assert_eq!((first, second, sealed), ((FOLDED, 49_152), (0, 0), false));
    let mut waiting = 0;
    for _ in 0..1_000 {
        at += 1;
        row.record(at, size(at));
        waiting = (waiting + 1) % SETTLE_BATCH;
        assert_eq!(row.words_for_test().1, FOLDED + KEPT + waiting);
        if waiting <= 1 || waiting == SETTLE_BATCH - 1 {
            let held = words([1..=FOLDED, at - KEPT - waiting + 1..=at]);
            assert_eq!(row.words_for_test(), held, "{waiting} wait");
        }
    }
    assert_eq!(waiting, 232);
    assert_eq!(row.singles_for_test() as u64, KEPT + waiting);
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    let copied = copy.entry((worker, 0)).expect("the rank's entry");
    assert_eq!(
        row.words_for_test(),
        words([1..=FOLDED, at - KEPT + 1..=at])
    );
    assert_eq!(copied.words_for_test(), row.words_for_test());
    assert_eq!(copied.folds_for_test(), row.folds_for_test());
    assert_eq!(copied.singles_for_test() as u64, KEPT);
    assert_eq!(u64::from(row.counts_through(FOLDED).requests), KEPT);
    assert_eq!(folded(), 0);
    for _ in 0..300 {
        at += 1;
        row.record(at, size(at));
    }
    assert_eq!((row.words_for_test().1, folded()), (KEPT + 300, 257));
}

#[test]
fn a_row_whose_folds_hold_their_most_keeps_what_a_row_of_no_fold_keeps() {
    const FOLDED: u64 = 49_152;
    let row = RankCredit::default();
    let one = SendSize::stated(1);
    let mut at = 0;
    while u64::from(row.folded.load(Ordering::Relaxed)) < FOLDED {
        at += 1;
        row.record(at, one);
        if at == 10_000 {
            assert_eq!(row.counts_through(1).requests, 10_000);
        }
        assert!(at < 60_000, "the folds take dispatches still");
    }
    for _ in 0..3_000 {
        at += 1;
        row.record(at, one);
    }
    let ([first, second], sealed) = row.folds_for_test();
    assert!(sealed && first.1 != 0 && second.1 != 0, "two folds stand");
    let folds_end = first.0.max(second.0);
    let read = u64::from(row.counts_through(folds_end).requests);
    assert_eq!(read, RANK_CREDIT_KEPT);
    assert_eq!(row.words_for_test(), (read, read, 0, 0));
    assert_eq!(row.counts_through(at - 100).requests, 100);
}

#[test]
fn a_row_at_its_most_dispatches_of_the_largest_size_fills_no_word() {
    const MOST: u64 = (1 << 30) - 1;
    const FOLDED: u64 = 49_152;
    let row = RankCredit::default();
    let mut most = 0;
    for at in 1..=60_000 {
        row.record(at, SendSize::stated(u32::MAX));
        let (tokens, requests, ..) = row.words_for_test();
        assert_eq!(tokens, MOST * requests, "at {at}");
        most = most.max(requests);
    }
    assert_eq!(u64::from(row.folded.load(Ordering::Relaxed)), FOLDED);
    assert_eq!(most, FOLDED + RANK_CREDIT_KEPT + SETTLE_BATCH - 1);
}

#[test]
fn a_copy_of_a_row_past_its_bound_counts_and_releases_as_the_row_does() {
    let worker = WorkerId(7);
    let mixed = [
        SendSize::stated(7),
        SendSize::estimated(101),
        SendSize::stated(5),
    ];
    let standing = Credits::default();
    let row = standing.entry((worker, 0)).expect("the rank's entry");
    let every = RANK_CREDIT_KEPT + 100;
    for at in 0..every {
        row.record(at + 1, mixed[(at % 3) as usize]);
    }
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    let copied = copy.entry((worker, 0)).expect("the rank's entry");
    assert_eq!(copy.held(worker) as u64, every);
    assert_eq!(copied.words_for_test(), row.words_for_test());
    assert_eq!(copied.folds_for_test(), ([(101, 101), (0, 0)], false));
    for through in [50, 101, 5_000, u64::MAX] {
        let read = copied.counts_through(through);
        assert_eq!(read, row.counts_through(through), "through {through}");
        assert_eq!(copied.words_for_test(), row.words_for_test());
        assert_eq!(copied.folds_for_test(), row.folds_for_test());
    }
}

#[test]
fn a_copy_of_a_row_with_a_sealed_fold_and_a_second_folds_and_releases_as_the_row_does() {
    let worker = WorkerId(7);
    let mixed = [
        SendSize::stated(7),
        SendSize::estimated(101),
        SendSize::stated(5),
    ];
    let standing = Credits::default();
    let row = standing.entry((worker, 0)).expect("the rank's entry");
    let mut at = 0;
    let mut send = |to: &[&RankCredit], count: u64| {
        for _ in 0..count {
            at += 1;
            for row in to {
                row.record(at, mixed[(at % 3) as usize]);
            }
        }
    };
    send(&[&*row], RANK_CREDIT_KEPT + 1);
    assert_eq!(row.counts_through(1).requests, 8_193);
    send(&[&*row], 300);
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    let copied = copy.entry((worker, 0)).expect("the rank's entry");
    let folds = ([(2, 2), (303, 301)], true);
    assert_eq!(row.folds_for_test(), folds);
    assert_eq!(copied.folds_for_test(), folds);
    assert_eq!(copied.words_for_test(), row.words_for_test());
    send(&[&*row, &*copied], 600);
    for through in [1, 2, 200, 303, 400, u64::MAX] {
        let read = copied.counts_through(through);
        assert_eq!(read, row.counts_through(through), "through {through}");
        assert_eq!(copied.words_for_test(), row.words_for_test());
        assert_eq!(copied.folds_for_test(), row.folds_for_test());
    }
}

#[test]
fn a_copy_of_a_row_whose_fold_stands_at_instant_zero_releases_it_as_the_row_does() {
    let worker = WorkerId(7);
    let standing = Credits::default();
    let row = standing.entry((worker, 0)).expect("the rank's entry");
    let one = SendSize::stated(1);
    row.record(0, one);
    row.record(0, one);
    for _ in 0..RANK_CREDIT_KEPT - 1 {
        row.record(10, one);
    }
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    let copied = copy.entry((worker, 0)).expect("the rank's entry");
    assert_eq!(copied.folds_for_test(), ([(0, 2), (0, 0)], false));
    for through in [0, 5, 10] {
        let read = copied.counts_through(through);
        assert_eq!(read, row.counts_through(through), "through {through}");
        assert_eq!(copied.folds_for_test(), row.folds_for_test());
    }
    assert_eq!(copied.words_for_test(), (0, 0, 0, 0));
}

#[test]
fn a_dispatch_that_lands_dated_before_a_sealed_folds_newest_joins_that_fold() {
    let row = RankCredit::default();
    let one = SendSize::stated(1);
    let folded = || u64::from(row.folded.load(Ordering::Relaxed));
    for at in [10, 11, 20, 21] {
        row.record(at, one);
    }
    for _ in 0..RANK_CREDIT_KEPT - 3 {
        row.record(30, one);
    }
    assert_eq!(row.counts_through(9).requests, 8_193);
    assert_eq!(row.folds_for_test(), ([(11, 2), (0, 0)], true));
    row.record(31, one);
    assert_eq!(row.counts_through(11).requests, 8_192);
    assert_eq!(row.folds_for_test(), ([(21, 2), (0, 0)], true));
    row.record(12, SendSize::stated(100));
    row.record(13, one);
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(21, 3), (0, 0)], true));
    assert_eq!(row.singles_for_test() as u64, RANK_CREDIT_KEPT - 1);
    assert_eq!(row.counts_through(12).requests, 8_194);
    let read = row.counts_through(13);
    assert_eq!((read.requests, read.tokens), (8_193, 8_292));
    assert_eq!(row.folds_for_test(), ([(21, 3), (0, 0)], true));
    let mut plain = PlainHistory::default();
    for (at, tokens) in [(10, 1), (11, 1), (12, 100), (13, 1), (20, 1), (21, 1)] {
        plain.record(at, tokens);
    }
    for _ in 0..RANK_CREDIT_KEPT - 3 {
        plain.record(30, 1);
    }
    plain.read(9);
    plain.record(31, 1);
    plain.read(11);
    plain.read(12);
    assert_eq!(plain.read(13), (8_192, 8_192));
    row.record(15, one);
    row.record(21, SendSize::stated(7));
    row.record(32, one);
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(21, 4), (30, 2)], true));
    assert_eq!(folded(), 6);
    row.record(20, one);
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(21, 5), (30, 2)], true));
    let read = row.counts_through(21);
    assert_eq!((read.requests, read.tokens), (8_192, 8_198));
    assert_eq!(row.folds_for_test(), ([(30, 2), (0, 0)], true));
    assert_eq!(row.counts_through(30).requests, 2);
    assert_eq!(row.words_for_test(), (2, 2, 0, 0));
}

#[test]
fn a_dispatch_a_read_overtook_goes_with_the_fold_its_date_stands_in() {
    let row = RankCredit::default();
    let one = SendSize::stated(1);
    take_lane(0);
    row.record(10, one);
    row.record(20, one);
    for at in 0..RANK_CREDIT_KEPT - 1 {
        row.record(30 + at, one);
    }
    assert_eq!(row.counts_through(1).requests, 8_193);
    assert_eq!(row.folds_for_test(), ([(20, 2), (0, 0)], true));
    take_lane(1);
    row.record(5, SendSize::stated(100));
    let read = row.counts_through(20);
    assert_eq!((read.requests, read.tokens), (8_191, 8_191));
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
}

#[test]
fn a_fold_a_late_dispatch_joined_can_end_ahead_of_the_plain_rules() {
    let row = RankCredit::default();
    let mut plain = PlainHistory::default();
    let one = SendSize::stated(1);
    take_lane(0);
    row.record(10, one);
    row.record(20, SendSize::stated(100));
    for (at, tokens) in [(10, 1), (15, 100), (20, 100)] {
        plain.record(at, tokens);
    }
    for at in 0..RANK_CREDIT_KEPT - 2 {
        row.record(30 + at, one);
        plain.record(30 + at, 1);
    }
    assert_eq!(row.counts_through(1).requests, 8_192);
    assert_eq!(plain.read(1), (8_193, 8_391));
    row.record(9_000, one);
    plain.record(9_000, 1);
    assert_eq!(row.counts_through(1).requests, 8_193);
    assert_eq!(row.folds_for_test(), ([(20, 2), (0, 0)], true));
    assert_eq!(plain.read(1), (8_194, 8_392));
    take_lane(1);
    row.record(15, SendSize::stated(100));
    let read = row.counts_through(20);
    assert_eq!((read.requests, read.tokens), (8_191, 8_191));
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
    assert_eq!(plain.read(20), (8_192, 8_291));
}

#[test]
fn late_dispatches_join_a_sealed_fold_as_far_as_the_folds_have_room() {
    const FOLDED: u64 = 49_152;
    let row = RankCredit::default();
    let one = SendSize::stated(1);
    let counted = |through| u64::from(row.counts_through(through).requests);
    let every = FOLDED - 1 + RANK_CREDIT_KEPT - 1;
    for at in 1..=every {
        row.record(1_000 + at, one);
    }
    row.settle_for_test();
    assert_eq!(counted(1), every);
    let fold_at = 1_000 + FOLDED - 1;
    assert_eq!(row.folds_for_test(), ([(fold_at, 49_151), (0, 0)], true));
    row.record(500, SendSize::stated(100));
    row.record(600, SendSize::stated(7));
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(fold_at, 49_152), (0, 0)], true));
    assert_eq!(row.singles_for_test() as u64, RANK_CREDIT_KEPT);
    assert_eq!(row.words_for_test(), (every + 107, every + 2, 0, 0));
    assert_eq!(counted(500), every + 2);
    assert_eq!(counted(600), every + 1);
    assert_eq!(row.words_for_test().0, every + 100);
    assert_eq!(counted(fold_at), RANK_CREDIT_KEPT - 1);
    assert_eq!(row.words_for_test().0, RANK_CREDIT_KEPT - 1);
}

#[test]
fn a_copy_of_a_row_whose_count_ran_past_its_width_is_read_behind_a_settle() {
    const EVERY: u64 = 1 << REQUEST_BITS;
    const HELD: u64 = 57_344;
    let worker = WorkerId(7);
    let sends: Vec<_> = (1..=EVERY).map(|at| (at, SendSize::estimated(3))).collect();
    for spread in [true, false] {
        let standing = Credits::default();
        let row = standing.entry((worker, 0)).expect("the rank's entry");
        for (lane, sends) in sends.chunks(RANK_CREDIT_KEPT as usize).enumerate() {
            row.hold_lane(if spread { lane } else { 0 }, sends);
        }
        assert_eq!(row.singles_for_test() as u64, EVERY);
        // The word reads no request, and one token that no dispatch stated.
        assert_eq!(row.words_for_test(), (1, 0, 0, 3 * EVERY));
        assert!(row.folds_idle(), "the word says the folds have no work");
        let copy = Credits::default();
        copy.copy_fullest(std::iter::once(&standing));
        let copied = copy.entry((worker, 0)).expect("the rank's entry");
        for row in [&row, &copied] {
            assert_eq!(row.words_for_test(), (0, HELD, 57_344, 3 * HELD));
            assert_eq!(row.folds_for_test(), ([(49_152, 49_152), (0, 0)], false));
            assert_eq!(row.singles_for_test() as u64, RANK_CREDIT_KEPT);
        }
    }
}

#[test]
fn a_settle_at_the_far_bound_lets_go_in_one_exact_step_past_the_counts_width() {
    const FOLDED: u64 = 49_152;
    const HELD: u64 = FOLDED + RANK_CREDIT_KEPT;
    const UNSIZED_KEPT: u64 = 4_096;
    const WIDTH: u64 = 1 << REQUEST_BITS;
    // The largest size a dispatch is held at.
    const MOST: u32 = (1 << 30) - 1;
    let stay = (53_248, HELD, 4_096, 20_480);
    let worker = WorkerId(7);
    let discards = [65_535, WIDTH, 73_728, 147_456];
    let discards = discards
        .into_iter()
        .flat_map(|gone| (0..3).map(move |form| (gone, form)));
    // Forms 4 and 5 state 2^48 - 1 and 2^49 - 1 tokens in all: a plain sum overflows at both.
    let more = [(73_728, 3), (147_456, 3), (131_073, 4), (262_146, 5)];
    for (gone, form) in discards.chain(more) {
        let every = FOLDED + gone + RANK_CREDIT_KEPT;
        let size = |at: u64| match (at > FOLDED && at <= FOLDED + gone, form) {
            (true, 0) if at == FOLDED + 1 => SendSize::stated(4),
            (true, 1) => SendSize::estimated(3),
            (true, 2) => SendSize::stated(0),
            (true, 3) if at <= FOLDED + WIDTH => SendSize::estimated(3),
            (true, 4) if at == FOLDED + 1 => SendSize::stated(131_071),
            (true, 4) => SendSize::stated(MOST),
            (true, 5) if at == FOLDED + 1 => SendSize::stated(262_142),
            (true, 5) if at > FOLDED + 2 => SendSize::stated(MOST),
            _ if at > every - UNSIZED_KEPT => SendSize::estimated(5),
            _ => SendSize::stated(1),
        };
        let sends: Vec<_> = (1..=every).map(|at| (at, size(at))).collect();
        let standing = Credits::default();
        let row = standing.entry((worker, 0)).expect("the rank's entry");
        for (run, sends) in sends.chunks(RANK_CREDIT_KEPT as usize).enumerate() {
            row.hold_lane(run % DISPATCH_LANES, sends);
        }
        assert_eq!(row.singles_for_test() as u64, every);
        let copy = Credits::default();
        copy.copy_fullest(std::iter::once(&standing));
        let copied = copy.entry((worker, 0)).expect("the rank's entry");
        for row in [&row, &copied] {
            assert_eq!(row.words_for_test(), stay, "{gone} go, form {form}");
            assert_eq!(row.folds_for_test(), ([(FOLDED, 49_152), (0, 0)], false));
            assert_eq!(row.singles_for_test() as u64, RANK_CREDIT_KEPT);
        }
    }
}

#[test]
fn a_read_beside_a_settle_at_the_far_bound_finds_one_end_of_its_step() {
    const EVERY: u64 = 49_152 + 147_456 + RANK_CREDIT_KEPT;
    let sends: Vec<_> = (1..=EVERY).map(|at| (at, SendSize::stated(1))).collect();
    // Four rows, so a reader that misses one settle still sees a two-step settle at another.
    for _ in 0..4 {
        let row = RankCredit::default();
        for (run, sends) in sends.chunks(RANK_CREDIT_KEPT as usize).enumerate() {
            row.hold_lane(run % DISPATCH_LANES, sends);
        }
        let read = || {
            let HeldCredit { tokens, requests } = row.held_credit();
            (tokens, requests)
        };
        let before = (EVERY + 3, 8_192);
        assert_eq!(read(), before);
        let mut between = Vec::new();
        std::thread::scope(|scope| {
            let settle = scope.spawn(|| row.settle_for_test());
            while !settle.is_finished() {
                let held = read();
                if held != before && between.last() != Some(&held) {
                    between.push(held);
                }
            }
        });
        let behind = (57_344, 57_344);
        assert_eq!(read(), behind);
        between.retain(|&held| held != behind);
        assert!(between.is_empty(), "between the two ends: {between:?}");
    }
}

#[test]
fn of_two_lanes_at_one_instant_the_lower_lane_is_folded_first() {
    let row = RankCredit::default();
    take_lane(1);
    row.record(10, SendSize::stated(100));
    take_lane(0);
    row.record(10, SendSize::stated(1));
    row.record(10, SendSize::stated(1));
    for _ in 0..RANK_CREDIT_KEPT - 2 {
        row.record(20, SendSize::stated(1));
    }
    assert_eq!(row.counts_through(9).requests, 8_193);
    assert_eq!(row.folds_for_test(), ([(10, 2), (0, 0)], true));
    row.record(30, SendSize::stated(1));
    let read = row.counts_through(10);
    assert_eq!((read.requests, read.tokens), (8_192, 8_291));
    assert_eq!(row.folds_for_test(), ([(20, 2), (0, 0)], true));
}

#[test]
fn a_settle_folds_the_rows_oldest_across_its_lanes() {
    const LANES: [[usize; 4]; 5] = [
        [2, 0, 1, 0],
        [1, 2, 2, 0],
        [2, 0, 1, 1],
        [2, 0, 0, 2],
        [0, 2, 2, 0],
    ];
    for folded in [2usize, 99, 100, 101, 102, 103, 104, 105, 113, 115, 117, 256] {
        let row = RankCredit::default();
        // A fold's birth takes one dispatch more than stand past the bound.
        let every = RANK_CREDIT_KEPT as usize + folded - 1;
        let landed: Vec<(u64, usize, u32)> = (0..every)
            .map(|n| match n.checked_sub(100) {
                None => (1 + n as u64, 1, 1 + n as u32),
                Some(m) => {
                    let lanes = LANES[m / 4 % LANES.len()];
                    (101 + (m / 4) as u64, lanes[m % 4], 1 + n as u32)
                }
            })
            .collect();
        for &(at, lane, tokens) in &landed {
            take_lane(lane);
            row.record(at, SendSize::stated(tokens));
        }
        assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
        row.settle_for_test();
        let mut oldest_first = landed;
        oldest_first.sort_by_key(|&(at, lane, _)| (at, lane));
        let (gone, left) = oldest_first.split_at(folded);
        let newest = gone.last().map(|&(at, ..)| at).expect("a dispatch");
        assert_eq!(
            row.folds_for_test(),
            ([(newest, folded as u32), (0, 0)], false),
            "{folded} folded"
        );
        let mut left: Vec<(u64, u32)> = left.iter().map(|&(at, _, tokens)| (at, tokens)).collect();
        left.sort_unstable();
        let mut held = Vec::new();
        row.each_through(0, |at, tokens| held.push((at, tokens)));
        held.sort_unstable();
        assert_eq!(held, left, "{folded} folded");
    }
}

#[test]
fn a_row_at_its_bound_has_no_work_for_its_folds_and_one_past_it_has() {
    let row = RankCredit::default();
    for at in 1..=RANK_CREDIT_KEPT {
        row.record(at, SendSize::stated(3));
    }
    assert!(row.folds_idle(), "the bound's dispatches and no fold");
    row.record(RANK_CREDIT_KEPT + 1, SendSize::stated(3));
    assert!(!row.folds_idle(), "a dispatch waits past the bound");
    assert_eq!(row.counts_through(8_000).requests, 193);
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
    assert!(row.folds_idle(), "the fold went with its report");
}

#[test]
fn a_release_of_a_row_at_its_bound_leaves_the_folds_lock_alone() {
    let row = RankCredit::default();
    for at in 1..=RANK_CREDIT_KEPT {
        row.record(at, SendSize::stated(3));
    }
    let held = row.folds.lock();
    let (done, ended) = mpsc::channel();
    std::thread::scope(|scope| {
        let row = &row;
        scope.spawn(move || {
            let mut every = 0;
            row.each_through(0, |_, _| every += 1);
            let released = row.counts_through(50).requests;
            let mut walked = 0;
            row.each_through(60, |_, _| walked += 1);
            done.send((every, released, walked))
                .expect("the case waits");
        });
        let ends = ended.recv_timeout(std::time::Duration::from_secs(60));
        // The lock goes ahead of the scope's end: a thread that waits for
        // it ends too, and the case fails by its assertion.
        drop(held);
        assert_eq!(ends, Ok((8_192, 8_142, 8_132)), "none waited for the lock");
    });
}

#[test]
fn a_row_is_ten_lines_of_64_bytes() {
    assert_eq!(size_of::<Folds>(), 72);
    assert_eq!(size_of::<RankCredit>(), 640);
    let line = [
        std::mem::offset_of!(RankCredit, oldest_micros),
        std::mem::offset_of!(RankCredit, held),
        std::mem::offset_of!(RankCredit, estimated_held),
        std::mem::offset_of!(RankCredit, unsized_held),
    ]
    .map(|at| at / 64);
    assert_eq!(line, [line[0]; 4]);
}

#[test]
fn dispatches_past_the_bound_from_many_threads_are_each_counted() {
    const EACH: u64 = 3_000;
    for threads in [8usize, 16] {
        let row = RankCredit::default();
        let most_seen = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for thread in 0..threads {
                let (row, most_seen) = (&row, &most_seen);
                scope.spawn(move || {
                    take_lane(thread % DISPATCH_LANES);
                    for sent in 0..EACH {
                        row.record(1_000 + sent, SendSize::stated(1));
                        if sent.is_multiple_of(16) {
                            most_seen.fetch_max(row.singles_for_test(), Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        let every = threads as u64 * EACH;
        assert_eq!(
            row.words_for_test(),
            (every, every, 0, 0),
            "{threads} threads"
        );
        let most = (RANK_CREDIT_KEPT + 4 * SETTLE_BATCH) as usize + threads;
        let seen = most_seen.load(Ordering::Relaxed);
        assert!(seen <= most, "{seen} in the lanes, {threads} threads");
        row.settle_for_test();
        let ([first, second], _) = row.folds_for_test();
        let folds = usize::from(first.1 != 0) + usize::from(second.1 != 0);
        assert_eq!(row.singles_for_test() + folds, RANK_CREDIT_KEPT as usize);
        assert_eq!(
            u64::from(first.1 + second.1) + row.singles_for_test() as u64,
            every
        );
    }
}

#[test]
fn dispatches_past_the_folds_most_from_many_threads_leave_the_lanes_their_share() {
    const FOLDED: u64 = 49_152;
    const EVERY: u64 = 72_000;
    for threads in [8usize, 16] {
        let row = RankCredit::default();
        let most_seen = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for thread in 0..threads {
                let (row, most_seen) = (&row, &most_seen);
                scope.spawn(move || {
                    take_lane(thread % DISPATCH_LANES);
                    for sent in 0..EVERY / threads as u64 {
                        row.record(1_000 + sent, SendSize::stated(1));
                        if sent.is_multiple_of(16) {
                            most_seen.fetch_max(row.singles_for_test(), Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        let most = (RANK_CREDIT_KEPT + 4 * SETTLE_BATCH) as usize + threads;
        let seen = most_seen.load(Ordering::Relaxed);
        assert!(seen <= most, "{seen} in the lanes, {threads} threads");
        row.settle_for_test();
        let ([first, second], _) = row.folds_for_test();
        assert_eq!(u64::from(first.1 + second.1), FOLDED, "{threads} threads");
        assert_eq!(row.singles_for_test(), RANK_CREDIT_KEPT as usize);
        let counted = FOLDED + RANK_CREDIT_KEPT;
        assert_eq!(row.words_for_test(), (counted, counted, 0, 0));
    }
}

#[cfg(feature = "in-process")]
#[test]
fn counts_reconciling_single_handles_empty_o1_prefix_folds_and_under_lock_release() {
    let empty = RankCredit::default();
    assert_eq!(
        empty.counts_reconciling_single(80, 100, 4_000, false),
        (DispatchCounts::default(), 0, 0)
    );

    let o1 = RankCredit::default();
    o1.record(90, SendSize::stated(2_000));
    o1.record(95, SendSize::estimated(2_000));
    assert_eq!(
        o1.counts_reconciling_single(80, 100, 5_000, false),
        (
            DispatchCounts {
                requests: 2,
                tokens: 4_000
            },
            4_000,
            1
        )
    );
    assert_eq!(
        o1.counts_reconciling_single(80, 100, 3_000, false),
        (
            DispatchCounts {
                requests: 2,
                tokens: 4_000
            },
            3_000,
            1
        )
    );

    // Post-cutoff send forces O(n) prefix sum and is never absorbed.
    o1.record(105, SendSize::stated(1_500));
    assert_eq!(
        o1.counts_reconciling_single(80, 100, 5_000, false),
        (
            DispatchCounts {
                requests: 3,
                tokens: 5_500
            },
            4_000,
            1
        )
    );

    // Folded token mass past RANK_CREDIT_KEPT reconciles without a 256-entry clip.
    let folded = RankCredit::default();
    for _ in 0..9_000 {
        folded.record(95, SendSize::stated(1));
    }
    assert_eq!(
        folded.counts_reconciling_single(80, 100, 9_000, false),
        (
            DispatchCounts {
                requests: 9_000,
                tokens: 9_000
            },
            9_000,
            0
        )
    );
    folded.record(105, SendSize::stated(500));
    assert_eq!(
        folded.counts_reconciling_single(80, 100, 9_000, false),
        (
            DispatchCounts {
                requests: 9_001,
                tokens: 9_500
            },
            9_000,
            0
        )
    );

    // A fold whose newest send lies past hi contributes zero eligible tokens.
    let post_fold = RankCredit::default();
    for _ in 0..9_000 {
        post_fold.record(105, SendSize::stated(1));
    }
    assert_eq!(
        post_fold.counts_reconciling_single(80, 100, 9_000, false),
        (
            DispatchCounts {
                requests: 9_000,
                tokens: 9_000
            },
            0,
            0
        )
    );

    // A send dated at or before rel that lands before lock_lanes is released under the locks.
    let raced = Arc::new(RankCredit::default());
    raced.record(95, SendSize::stated(4_000));
    let raced_hook = Arc::clone(&raced);
    on_next_lock_lanes_pause(move || {
        raced_hook.record(70, SendSize::stated(1_000));
    });
    assert_eq!(
        raced.counts_reconciling_single(80, 100, 4_000, false),
        (
            DispatchCounts {
                requests: 1,
                tokens: 4_000
            },
            4_000,
            0
        )
    );
}

#[cfg(feature = "in-process")]
#[test]
fn an_estimate_holds_no_token_of_a_send_counted_early_unless_the_reader_dates_it() {
    let row = RankCredit::default();
    row.record(90, SendSize::stated(4_000).early());
    row.record(95, SendSize::stated(1_000));
    row.record(96, SendSize::estimated(200));
    let copy = RankCredit::default();
    copy.hold(&row.held_sends());
    for (of, row) in [("the row", &row), ("its copy", &copy)] {
        let read = |rel, early| {
            let (counts, shared, _) = row.counts_reconciling_single(rel, 100, 9_000, early);
            (counts.requests, counts.tokens, shared)
        };
        assert_eq!(read(80, false), (3, 5_200, 1_200), "{of}");
        assert_eq!(read(80, true), (3, 5_200, 5_200), "{of}, dated by a delay");
        assert_eq!(read(90, false), (2, 1_200, 1_200), "{of}, a report past it");
    }

    let folded = RankCredit::default();
    folded.record(90, SendSize::stated(1).early());
    for _ in 0..9_000 {
        folded.record(95, SendSize::stated(1));
    }
    folded.held_sends();
    let folds = u64::from(folded.folded.load(Ordering::Relaxed));
    assert!(folds > 0, "the oldest sends are folded");
    let shared = |early| {
        let (_, shared, _) = folded.counts_reconciling_single(80, 100, 10_000, early);
        shared
    };
    assert_eq!((shared(false), shared(true)), (9_001 - folds, 9_001));
}

#[test]
fn a_send_cut_to_its_uncached_part_stays_early_and_as_sized() {
    for size in [SendSize::stated(400), SendSize::estimated(400)] {
        for size in [size, size.early()] {
            let part = size.cut_to(100);
            assert_eq!((part.read(), part.is_unsized()), (100, size.is_unsized()));
            assert_eq!(part.is_early(), size.is_early());
        }
    }
    for size in [1 << 30, 1 << 31, u32::MAX] {
        assert!(!SendSize::stated(size).is_early(), "stated {size}");
        assert!(!SendSize::estimated(size).is_early(), "estimated {size}");
        let most = SendSize::stated(size).early();
        assert_eq!((most.tokens(), most.estimate()), ((1 << 30) - 1, 0));
    }
}

#[cfg(feature = "in-process")]
#[test]
fn sends_behind_an_estimate_alone_are_read_without_the_lanes_locks() {
    let row = RankCredit::default();
    let locked = Arc::new(AtomicUsize::new(0));
    let read = || {
        let seen = Arc::clone(&locked);
        on_next_lock_lanes_pause(move || {
            seen.fetch_add(1, Ordering::Relaxed);
        });
        let (counts, shared, _) = row.counts_reconciling_single(80, 100, 4_000, false);
        (counts.tokens, shared, locked.load(Ordering::Relaxed))
    };
    row.record(101, SendSize::stated(3_000));
    assert_eq!(read(), (3_000, 0, 0), "behind the estimate");
    row.record(100, SendSize::stated(1_000));
    assert_eq!(read(), (4_000, 1_000, 1), "one as the estimate came");
}

#[cfg(feature = "in-process")]
#[test]
fn partition_unread_splits_prev_and_curr_lock_free_after_hi_and_across_folds_and_early() {
    let split = |row: &RankCredit, rel, hi, early| {
        let (s, pt, pu) = row.partition_unread(rel, hi, early);
        (s.requests, pt, pu, s.tokens - pt, s.unsized_requests - pu)
    };
    let empty = RankCredit::default();
    assert_eq!(split(&empty, 80, 100, false), (0, 0, 0, 0, 0));

    let row = RankCredit::default();
    let locked = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&locked);
    on_next_lock_lanes_pause(move || {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    row.record(101, SendSize::stated(3_000));
    row.record(102, SendSize::estimated(500));
    assert_eq!(split(&row, 80, 100, false), (2, 0, 0, 3_000, 1));
    assert_eq!(locked.load(Ordering::Relaxed), 0);

    row.record(80, SendSize::stated(999));
    row.record(95, SendSize::stated(2_000));
    row.record(100, SendSize::estimated(400));
    row.record(98, SendSize::stated(700).early());
    assert_eq!(split(&row, 80, 100, false), (5, 2_000, 1, 3_700, 1));
    assert_eq!(split(&row, 80, 100, true), (5, 2_700, 1, 3_000, 1));
    assert_eq!(split(&row, 0, 0, false), (5, 0, 0, 5_700, 2));

    let folded = RankCredit::default();
    for _ in 0..9_000 {
        folded.record(95, SendSize::stated(10_000));
    }
    folded.record(105, SendSize::stated(500));
    folded.record(106, SendSize::estimated(100));
    assert_eq!(
        split(&folded, 80, 100, false),
        (9_002, 90_000_000, 0, 500, 1)
    );

    let raced = Arc::new(RankCredit::default());
    raced.record(95, SendSize::stated(4_000));
    let raced_hook = Arc::clone(&raced);
    on_next_lock_lanes_pause(move || {
        raced_hook.record(70, SendSize::stated(1_000));
    });
    assert_eq!(split(&raced, 80, 100, false), (1, 4_000, 0, 0, 0));
}

#[cfg(feature = "in-process")]
#[test]
fn partition_unread_caches_prev_lock_free_until_release_or_window_change() {
    let split = |row: &RankCredit, rel, hi, early| {
        let (s, pt, pu) = row.partition_unread(rel, hi, early);
        (s.requests, pt, pu, s.tokens - pt, s.unsized_requests - pu)
    };
    let row = RankCredit::default();
    row.record(95, SendSize::stated(2_000));
    row.record(98, SendSize::stated(700).early());
    row.record(99, SendSize::estimated(400));
    row.record(105, SendSize::stated(1_000));

    assert_eq!(split(&row, 80, 100, false), (4, 2_000, 1, 1_700, 0));

    // Post-window sends and steady-state re-reads must hit the cache with zero lane locks.
    row.record(110, SendSize::stated(4_000));
    row.record(111, SendSize::estimated(300));
    let locked = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&locked);
    on_next_lock_lanes_pause(move || {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(split(&row, 80, 100, false), (6, 2_000, 1, 5_700, 1));
    assert_eq!(
        locked.load(Ordering::Relaxed),
        0,
        "second read of the same (rel, hi) must take no lane lock"
    );
    BEFORE_LOCK_LANES.with(|slot| slot.set(None));

    // Switching counts_early recomputes, then subsequent reads hit lock-free.
    assert_eq!(split(&row, 80, 100, true), (6, 2_700, 1, 5_000, 1));
    let seen = Arc::clone(&locked);
    on_next_lock_lanes_pause(move || {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(split(&row, 80, 100, true), (6, 2_700, 1, 5_000, 1));
    assert_eq!(locked.load(Ordering::Relaxed), 0);
    BEFORE_LOCK_LANES.with(|slot| slot.set(None));

    // Advancing rel past 95 with the same hi=100 invalidates the cached prev, then re-caches.
    assert_eq!(split(&row, 96, 100, false), (5, 0, 1, 5_700, 1));
    let seen = Arc::clone(&locked);
    on_next_lock_lanes_pause(move || {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(split(&row, 96, 100, false), (5, 0, 1, 5_700, 1));
    assert_eq!(locked.load(Ordering::Relaxed), 0);
    BEFORE_LOCK_LANES.with(|slot| slot.set(None));

    // Advancing hi recomputes once and caches the wider window.
    assert_eq!(split(&row, 96, 110, false), (5, 5_000, 1, 700, 1));
    let seen = Arc::clone(&locked);
    on_next_lock_lanes_pause(move || {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(split(&row, 96, 110, false), (5, 5_000, 1, 700, 1));
    assert_eq!(locked.load(Ordering::Relaxed), 0);
    BEFORE_LOCK_LANES.with(|slot| slot.set(None));

    // Settle invalidates cached prev when a send inside hi folds with a newer send past hi.
    // Use rel = 0 (< READ_CALLED_FOR) so release_held does not run and settle_held alone invalidates.
    let folding = RankCredit::default();
    folding.record(95, SendSize::stated(10));
    for _ in 0..RANK_CREDIT_KEPT - 1 {
        folding.record(105, SendSize::stated(5));
    }
    assert_eq!(
        split(&folding, 0, 100, false),
        (
            RANK_CREDIT_KEPT as u32,
            10,
            0,
            (RANK_CREDIT_KEPT - 1) * 5,
            0
        )
    );
    folding.record(105, SendSize::stated(5));
    folding.settle_for_test();
    assert_eq!(
        split(&folding, 0, 100, false),
        (
            RANK_CREDIT_KEPT as u32 + 1,
            0,
            0,
            RANK_CREDIT_KEPT * 5 + 10,
            0
        )
    );

    // Concurrent alternating windows over fixed sends catch torn seqlock (hi, prev) pairings.
    let fixed = Arc::new(RankCredit::default());
    fixed.record(95, SendSize::stated(10));
    fixed.record(105, SendSize::stated(10));
    fixed.record(105, SendSize::estimated(50));
    std::thread::scope(|scope| {
        for t in 0..4u64 {
            let row = Arc::clone(&fixed);
            scope.spawn(move || {
                for step in 0..2_000u64 {
                    let hi = if (step + t).is_multiple_of(2) {
                        100
                    } else {
                        110
                    };
                    let (sent, pt, pu) = row.partition_unread(80, hi, false);
                    assert_eq!(
                        (sent.requests, sent.tokens, sent.unsized_requests),
                        (3, 20, 1)
                    );
                    assert_eq!((pt, pu), if hi == 100 { (10, 0) } else { (20, 1) });
                }
            });
        }
    });

    // Concurrent writers (record + release) and readers make progress without panic or deadlock.
    let shared = Arc::new(RankCredit::default());
    std::thread::scope(|scope| {
        for t in 0..4u64 {
            let s = Arc::clone(&shared);
            scope.spawn(move || {
                take_lane(t as usize);
                for step in 1..=500u64 {
                    s.record(100 + step, SendSize::stated(10));
                    if step % 25 == 0 {
                        let _ = s.partition_unread(80 + step, 100 + step, false);
                    }
                }
            });
        }
        for _ in 0..2 {
            let s = Arc::clone(&shared);
            scope.spawn(move || {
                for step in 1..=500u64 {
                    let (sent, pt, pu) = s.partition_unread(80 + step / 2, 100 + step / 2, false);
                    assert!(pt <= sent.tokens && pt.is_multiple_of(10) && pu == 0);
                }
            });
        }
    });
}
