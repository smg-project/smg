use std::sync::{mpsc, Arc};

use super::*;

#[cfg(feature = "in-process")]
mod ended;

/// Pins this thread's lane, so a test owns one lane per thread. A lane
/// that a row does not have is refused here, not at the next dispatch.
pub(crate) fn take_lane(lane: usize) {
    assert!(lane < DISPATCH_LANES, "a row has {DISPATCH_LANES} lanes");
    LANE.with(|drawn| drawn.set(Some(lane)));
}

// What a test reads of a row. The row's words stay `rank_credit.rs`'s own.
impl RankCredit {
    /// The held token-work and requests, and the sends of no stated size.
    pub(crate) fn held_for_test(&self) -> (HeldCredit, u16) {
        (
            self.held_credit(),
            self.unsized_held.load(Ordering::Relaxed),
        )
    }

    /// The row's three words as they stand: the stated token-work, the
    /// requests, the sends of no stated size and their estimates.
    fn words_for_test(&self) -> (u64, u64, u16, u64) {
        let (HeldCredit { tokens, requests }, unsized_held) = self.held_for_test();
        let estimated = self.estimated_held.load(Ordering::Relaxed);
        (tokens, requests, unsized_held, estimated)
    }

    /// One settle, as one dispatch in a batch past the bound runs it.
    pub(crate) fn settle_for_test(&self) {
        self.settle();
    }

    /// The dispatches the row's lanes hold, apart from the ones it has
    /// folded, under one hold of every lane's lock: the one read that
    /// tells a dispatch that waits past the bound from a folded one.
    pub(crate) fn singles_for_test(&self) -> usize {
        let held_lanes = self.lock_lanes();
        held_lanes.iter().map(|lane| lane.len()).sum()
    }

    /// The row's two folds as they stand, the first and the one behind
    /// its seal: of each its instant and its dispatches, and whether the
    /// first is sealed.
    pub(crate) fn folds_for_test(&self) -> ([(u64, u32); 2], bool) {
        let folds = *self.folds.lock();
        let of = |fold: Fold| (fold.newest_micros, fold.sends);
        ([of(folds.first), of(folds.second)], folds.sealed)
    }

    /// Whether every lane's lock is held now: what a dispatch's record
    /// and a release wait for.
    pub(crate) fn lanes_held_for_test(&self) -> bool {
        (0..DISPATCH_LANES).all(|at| self.lane_dispatches(at).is_locked())
    }
}

/// A read of a row that holds `folds` and, in its first lane, `sends`.
fn read_of(folds: Folds, sends: Vec<(u64, SendSize)>) -> HeldSends {
    let mut lanes: [Vec<LaneDispatch>; DISPATCH_LANES] = Default::default();
    lanes[0] = sends
        .into_iter()
        .map(|(at_micros, size)| LaneDispatch {
            at_micros,
            size,
            prefill_raw_dur: 0,
        })
        .collect();
    (folds, lanes, Default::default(), PrefillFrontier::default())
}

/// A lane's dispatches are held by instant and let go through one: one
/// dated earlier lands in front, one made at a held instant behind it,
/// and the oldest goes where it was made at or before the instant.
#[test]
fn a_lanes_dispatches_are_held_by_instant_and_let_go_through_one() {
    let mut dispatches = Dispatches::default();
    assert_eq!(dispatches.oldest(), None);
    // The first held is the oldest. A later one is not.
    dispatches.hold(20, SendSize::stated(2), 0);
    dispatches.hold(30, SendSize::stated(3), 0);
    assert_eq!(dispatches.oldest(), Some(20));
    dispatches.hold(10, SendSize::stated(1), 0);
    dispatches.hold(25, SendSize::stated(4), 0);
    dispatches.hold(20, SendSize::stated(5), 0);
    assert_eq!((dispatches.oldest(), dispatches.len()), (Some(10), 5));
    // The oldest stays while the instant is before it and goes at its
    // own instant. The next stays one microsecond short of its own.
    assert_eq!(dispatches.let_go(9), None);
    assert_eq!(
        dispatches.let_go(10),
        Some(LaneDispatch {
            at_micros: 10,
            size: SendSize::stated(1),
            prefill_raw_dur: 0,
        })
    );
    assert_eq!(dispatches.let_go(19), None);
    assert_eq!(dispatches.oldest(), Some(20));
    // Oldest first, and of one instant the earlier held first.
    let gone: Vec<(u64, u32)> = std::iter::from_fn(|| dispatches.let_go(u64::MAX))
        .map(|entry| (entry.at_micros, entry.size.tokens()))
        .collect();
    assert_eq!(gone, [(20, 2), (20, 5), (25, 4), (30, 3)]);
    assert_eq!((dispatches.oldest(), dispatches.len()), (None, 0));
}

/// A release leaves the row's oldest instant at the lowest front of its
/// lanes, whichever lane holds it: the next read with a later sample
/// releases from there. The first lane holds one dispatch, later than the
/// second lane's two.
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

/// Three ranks whose walks start at one slot are each found, and the two
/// behind are still found once the first is dropped: a walk stops at a
/// free slot, so the table is laid again and no slot is freed in place.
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

/// A read loads the held word ahead of the count of the dispatches of
/// no tokens. The row holds such dispatches alone. The case takes the
/// read's two steps itself, and a release that lets every dispatch go
/// runs whole between them. The read finds the dispatches the held word
/// counted and none of no tokens: no more of them than dispatches.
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

/// A read of the documents' two numbers loads the held word ahead of
/// the estimates' word. Every dispatch here is an estimate of three
/// tokens. The case takes the read's two steps itself, and a release
/// that lets every dispatch go runs whole between them. The read finds
/// the dispatches the held word counted and no token: it adds no
/// estimate of a dispatch the held word has let go.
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

/// The count of the dispatches of no tokens goes down ahead of the held
/// word at each such dispatch a release lets go. The row holds such
/// dispatches alone. The case lets each one go by a release's two steps
/// itself, under every lane's lock as a release holds them, and reads the
/// row's two words between the two. Each read finds the held word still
/// counting the dispatch and the count not: one dispatch more than
/// dispatches of no tokens, at every dispatch let go.
#[test]
fn a_read_between_a_releases_writes_counts_no_more_unsized_dispatches_than_dispatches() {
    const HELD: u32 = 64;
    let row = RankCredit::default();
    for at in 1..=u64::from(HELD) {
        row.record(at, SendSize::stated(0));
    }
    // The dispatches let go so far.
    let mut gone = 0;
    let mut held_lanes = row.lock_lanes();
    for dispatches in &mut held_lanes {
        while let Some(entry) = dispatches.let_go(u64::from(HELD)) {
            let unpriced = row.unprice(entry.size);
            // An instant ahead of every dispatch releases none.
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

/// The estimates' word goes down ahead of the held word at each
/// dispatch of an estimate that a release lets go. Every dispatch here
/// is an estimate of three tokens. The case lets each one go by a
/// release's two steps itself, under every lane's lock as a release
/// holds them, and reads the documents' two numbers between the two.
/// Each read finds the held word still counting the dispatch and its
/// estimate gone: it adds no estimate of a dispatch the held word has
/// let go, and reads that one dispatch at no tokens.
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
        while let Some(entry) = dispatches.let_go(u64::from(HELD)) {
            let unpriced = row.unprice(entry.size);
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

/// The release of a row whose dispatches all stated their sizes makes
/// the value of each one that it lets go with no first step. Made for a
/// dispatch of an estimate, the value would have the held word's step
/// take that dispatch out and leave its estimate and its mark in their
/// words, so a debug build stops at the making.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the dispatch stated its size")]
fn the_value_of_a_stated_dispatch_made_for_an_estimate_stops_a_debug_build() {
    let _unpriced = RankCredit::unpriced_stated(SendSize::estimated(3));
}

/// A size made of a count of no tokens is held as an estimate of none
/// (`SendSize::stated`). Its dispatch stated no size either: its mark
/// stands in the count of no stated size, with nothing in the estimates'
/// word. A debug build stops at the making of its value too.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the dispatch stated its size")]
fn the_value_of_a_stated_dispatch_made_for_one_of_no_tokens_stops_a_debug_build() {
    let _unpriced = RankCredit::unpriced_stated(SendSize::stated(0));
}

/// A copy takes the longest of its reads of a rank's standing rows,
/// and of two as long the earlier. Of an empty read and a read of one
/// dispatch the second is handed, and of two reads of one dispatch the
/// first: their sizes tell them apart. So a copy of two tallies whose
/// first let its one dispatch go holds the dispatch the second still
/// holds.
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

/// A read is as long as the dispatches it counts, folded or not: of a
/// read of three dispatches in its lanes and a read of two in its lanes
/// and two in a fold, the copy takes the second.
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
        },
        ..Folds::default()
    };
    let in_lanes = read_of(Folds::default(), vec![at(91_310), at(91_320), at(91_330)]);
    let with_a_fold = read_of(folded, vec![at(91_310), at(91_320)]);
    let longest = Credits::longest_read([in_lanes, with_a_fold].into_iter());
    assert_eq!(longest.0.sends(), 2, "the read that counts four");
    assert_eq!(longest.1[0].len(), 2);
}

/// A copy holds each dispatch in the lane it stood in. The standing row
/// holds three dispatches in its first lane and two older ones in its
/// second, and the copy's own read hands the same five, lane by lane,
/// though one thread made the copy.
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
    let instants =
        |read: &[LaneDispatch]| read.iter().map(|entry| entry.at_micros).collect::<Vec<_>>();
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

/// Two dispatches of one instant that stood in two lanes fold in a copy
/// as they fold in the row. The second lane takes one of 100 tokens at an
/// instant and the row is copied, by the first lane's thread. The row
/// and its copy then take the same dispatches: two of one token at that
/// instant in the first lane, and the rest later. In each the fold a read
/// seals holds the first lane's two, and the dispatch of 100 is folded
/// behind the seal: a copy that laid it in the copying thread's lane
/// would fold it first.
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

/// A dispatch that states no tokens states no size: it is held as an
/// estimate of none, among the sends of no stated size.
#[test]
fn a_stated_size_of_no_tokens_is_held_as_a_send_of_no_stated_size() {
    assert_eq!(SendSize::stated(0), SendSize::estimated(0));
    let row = RankCredit::default();
    row.record(1, SendSize::stated(0));
    assert_eq!(row.words_for_test(), (0, 1, 1, 0));
}

/// A size is held under the mark of an estimate, stated or estimated:
/// one at the mark's bit and one past it are held as the largest
/// under it. A stated one stays a stated one. It is not read as an
/// estimate, and its release takes it out of the held word and
/// leaves the estimates' word as it stands.
#[test]
fn a_size_at_the_marks_bit_is_held_under_it_and_in_its_own_word() {
    const MOST: u64 = (1 << 31) - 1;
    for size in [1u32 << 31, u32::MAX] {
        let row = RankCredit::default();
        row.record(1, SendSize::stated(size));
        assert_eq!(row.words_for_test(), (MOST, 1, 0, 0), "stated {size}");
        row.record(2, SendSize::estimated(size));
        assert_eq!(row.words_for_test(), (MOST, 2, 1, MOST), "{size}");
        // A report sampled at the first lets the stated one go alone.
        let read = row.counts_through(1);
        assert_eq!((read.requests, read.tokens), (1, MOST), "{size}");
        assert_eq!(row.words_for_test(), (0, 1, 1, MOST), "{size}");
        row.counts_through(2);
        assert_eq!(row.words_for_test(), (0, 0, 0, 0), "{size}");
    }
}

/// A lane that holds a stated size, an estimate and a stated size
/// reads back to nothing in each of the row's words, by the release of
/// its dispatches and by the release of a fold: an estimate goes with
/// its dispatch, folded or not. The documents' read adds the estimate
/// to the stated token-work, and the read of a stage that prices such a
/// send itself counts it and adds none.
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

    // A fold: two dispatches that land past the row's bound are counted
    // as every other, a stated size of five and one of seven.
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
    // The row's three oldest stand in one fold from its next settle: a
    // stated size, an estimate and a stated size, dated at the newest.
    // A release short of that instant takes none of the three.
    row.counts_through(2);
    assert_eq!(row.words_for_test(), counted, "a fold goes whole or stays");
    assert_eq!(row.folds_for_test(), ([(3, 3), (0, 0)], true));
    // One that reaches it takes the fold, each word's share with it.
    row.counts_through(3);
    assert_eq!(
        row.words_for_test(),
        (2_731 * 7 + 2_730 * 5, 8_191, 2_730, 2_730 * 101),
        "the three went, each with its own word's share"
    );
    row.counts_through(u64::MAX);
    assert_eq!(row.words_for_test(), (0, 0, 0, 0));
}

/// The dispatch past the bound of a row that holds no fold calls for a
/// read: it stores the mark in the row's oldest instant, which is no
/// instant. A read of no sample, through instant zero, takes no release
/// at the mark and leaves it, and the dispatch past the bound waits in
/// its lane. The first read with a sample runs the release once, though
/// its instant is short of every dispatch: it folds the row's two
/// oldest, seals that fold, and stores the fold's instant as the row's
/// oldest. It hands the dispatches the lanes hold, the folded two not
/// among them. A second read short of that instant writes nothing of the
/// row. A read that reaches it releases the fold and states the oldest
/// dispatch the row still holds.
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

/// A history of 8,192 dispatches at one instant and a hundred at a
/// later one, as the gateway's own least-load tally states the case of
/// its bounded history: the row counts every one of the 8,292, and a
/// report sampled at the first instant releases the fold with the rest
/// of that instant and leaves the hundred later ones.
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

/// The steady case of the gateway's own least-load tally, with that
/// case's four numbers: a row takes 10,000 dispatches a report, and each
/// report is sampled at the 1,000th of them, 9,000 dispatches back. The
/// first read prices all 10,000 behind a fold it seals. Each later read
/// releases the sealed fold and seals the one behind it, so the row
/// settles at 18,190 where 9,000 dispatches are unreported: more than no
/// report reflects by what one sealed fold holds. A report sampled now
/// leaves nothing.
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

/// The rule a row past its bound follows, stated plainly for one
/// history in clock order: what the case below holds a row to at every
/// read. A history keeps 8,192 entries, each its instant, its tokens and
/// its dispatches. A dispatch that makes one more folds the oldest entry
/// into the one behind it, which keeps its own instant, or the second
/// into the third where the first is sealed. A read lets every entry go
/// whose instant it reaches. A read with a sample seals a first entry of
/// several dispatches that it leaves.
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

    /// The dispatches and the tokens a read through `through_micros`
    /// leaves: instant zero is a read of no sample.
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

/// A row reads what the plain rule reads, at every read of seeded
/// sequences that take it past its bound many times: bursts of
/// dispatches whose instants rise with ties, of stated sizes and of
/// estimates, and between them reads of no sample, reads through a
/// sample up to three bounds back, and reads through an older sample
/// behind a newer one. The row folds late, a batch at a time and ahead
/// of each release, and the plain rule folds at every dispatch: no read
/// tells the two apart. Once the row has settled it holds the rule's
/// entries too.
#[test]
fn a_row_reads_what_the_plain_rule_reads_at_every_read_of_seeded_sequences() {
    // A small generator of the case's own, so the sequences are the same
    // on every run.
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

/// A read while dispatches wait past the bound reads what the plain
/// rule reads. The row holds its bound and some more: one, a hundred, and
/// one under a batch, where every dispatch past the bound waits in its
/// lane, the mark stands and no fold is born; a batch, where the settle
/// of that dispatch has folded them all; one past it and some more,
/// where dispatches wait behind a fold. Each is read through no sample,
/// short of every dispatch, at the row's second oldest, one short of the
/// instant the folded ones end at, at that instant, and at the newest.
/// More dispatches then land, and a later read and a last one agree too.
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
            // What the row has folded so far: nothing under a batch, and
            // from a batch on the batch and the one its fold's birth takes.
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

/// A read of no sample seals no fold. Such a read releases through
/// instant zero, and takes the release where a dispatch is dated at that
/// instant, which lowers the row's oldest instant under the mark. The
/// dispatch stands in the row's fold here, dated at the fold's newest, so
/// the release takes none, seals none and leaves the read called for. The
/// dispatches that land behind it go into the same fold, as the plain rule
/// folds them, and the first read with a sample seals it.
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

/// A read between the two writes of a row's first dispatch past its
/// bound counts that dispatch and seals no fold, where the plain rule
/// seals: the dispatch's call for a read is stored behind its count, and
/// a read short of every dispatch takes a release at the call alone. No
/// case stops a dispatch between its two writes, so this one lays the
/// row's oldest instant as it stands there, the instant of its oldest
/// dispatch. The next read with a sample seals. The row's first fold then
/// takes as many more of the row's oldest dispatches as landed between
/// the two reads, and is dated at the newest it holds: a report short of
/// that instant leaves the fold where the plain rule lets its own first
/// fold go, and a report at it lets go the dispatches the plain rule's
/// second fold still holds. A report past both folds leaves the two the
/// same dispatches.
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
    // The word between the dispatch's count and its call for a read.
    row.oldest_micros.store(first, Ordering::Release);
    assert_eq!(counted(first - 1), every);
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
    assert_eq!(plain.read(first - 1), (every, every));
    assert!(plain.sealed, "the plain rule seals at that read");
    // The dispatch's second write, and three dispatches behind it.
    row.oldest_micros
        .fetch_min(READ_CALLED_FOR, Ordering::AcqRel);
    for at in last + 1..=last + 3 {
        both(&mut plain, at);
    }
    assert_eq!(counted(first - 1), every + 3);
    assert_eq!(plain.read(first - 1), (every + 3, every + 3));
    // The row's fold: the two the plain rule sealed, and the three behind.
    assert_eq!(row.folds_for_test(), ([(first + 4, 5), (0, 0)], true));
    // Short of the row's fold the plain rule lets its two go.
    assert_eq!(counted(first + 1), every + 3);
    assert_eq!(plain.read(first + 1), (every + 1, every + 1));
    // At the row's fold its five go: the plain rule's second fold, dated
    // a microsecond later, holds three of them still.
    assert_eq!(counted(first + 4), every - 2);
    assert_eq!(plain.read(first + 4), (every + 1, every + 1));
    // Past both folds the two hold the same dispatches.
    assert_eq!(counted(first + 5), every - 3);
    assert_eq!(plain.read(first + 5), (every - 3, every - 3));
}

/// A row counts every dispatch until its folds hold their most, 49,152
/// dispatches. The settle that fills them lets go the dispatches they have
/// no room for, and so does each settle from there. The row keeps its
/// folds' dispatches and the newest 8,192 of its lanes: it counts 57,344
/// behind a settle, and each dispatch that lands until the next. A
/// dispatch's size is its instant, and every third states none: the row's
/// four words say which dispatches it holds. A copy of the row holds what
/// the row holds behind a settle. A row with no report is read through
/// instant zero, so its one fold is never sealed and takes them all.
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
    // The four words of a row that holds the dispatches of these instants.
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
    // The settle that filled the folds found 256 dispatches past the
    // bound's 8,192: the folds had room for 65, and the other 191 went.
    assert_eq!(at, FOLDED + KEPT + 191);
    assert_eq!(
        row.words_for_test(),
        words([1..=FOLDED, at - KEPT + 1..=at])
    );
    let ([first, second], sealed) = row.folds_for_test();
    assert_eq!((first, second, sealed), ((FOLDED, 49_152), (0, 0), false));
    // The row counts each dispatch that lands until the next settle, which
    // lets go as many as landed since the last: a batch.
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
    // A release that reaches the fold lets it go, and the row folds again.
    assert_eq!(u64::from(row.counts_through(FOLDED).requests), KEPT);
    assert_eq!(folded(), 0);
    for _ in 0..300 {
        at += 1;
        row.record(at, size(at));
    }
    assert_eq!((row.words_for_test().1, folded()), (KEPT + 300, 257));
}

/// A row whose folds hold their most counts no fewer dispatches than a
/// row that keeps its newest 8,192 and no fold, at any read: a report
/// that reaches its folds leaves it the newest 8,192, the ones such a
/// row would hold, where its dispatches behind the sample are as many.
/// Two folds stand here, the first sealed by an early read.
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
            // A sample short of the first fold seals it and lets none go.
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
    // A read behind every dispatch a fold holds: the row of no fold reads
    // its newest 8,192, and so does this one.
    let folds_end = first.0.max(second.0);
    let read = u64::from(row.counts_through(folds_end).requests);
    assert_eq!(read, RANK_CREDIT_KEPT);
    assert_eq!(row.words_for_test(), (read, read, 0, 0));
    // The dispatches it holds are the newest: a sample 100 short of the
    // last leaves 100.
    assert_eq!(row.counts_through(at - 100).requests, 100);
}

/// The held word's token-work holds what a row counts at its most: its
/// folds' most dispatches, the newest 8,192 of its lanes and the ones
/// that wait for a settle, each of the largest size. The word's
/// token-work stays the sum of what the row counts: it fills for no
/// input.
#[test]
fn a_row_at_its_most_dispatches_of_the_largest_size_fills_no_word() {
    const MOST: u64 = (1 << 31) - 1;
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

/// A copy of a row past its bound carries the row's folds with the
/// dispatches of its lanes: it counts every dispatch the row counts, in
/// each of its words, and it releases what the row releases, at a
/// sample short of the fold, at the fold's instant and past it.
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
    // The fold holds the row's 101 oldest, dated at the newest of them.
    assert_eq!(copied.folds_for_test(), ([(101, 101), (0, 0)], false));
    for through in [50, 101, 5_000, u64::MAX] {
        let read = copied.counts_through(through);
        assert_eq!(read, row.counts_through(through), "through {through}");
        assert_eq!(copied.words_for_test(), row.words_for_test());
        assert_eq!(copied.folds_for_test(), row.folds_for_test());
    }
}

/// A copy of a row with a sealed fold and a second behind it holds both
/// as they stand, the seal with them: it counts what the row counts in
/// each of its words, folds the dispatches that land later where the row
/// folds them, and releases what the row releases.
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
    // A sample short of the two oldest seals their fold.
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

/// A copy of a row whose fold stands at instant zero releases it as the
/// row does: a read of no sample reaches a fold dated at that instant,
/// in the row and in its copy.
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

/// A dispatch that lands late, dated before the newest of a sealed
/// first fold, joins that fold where the row stands past its bound: the
/// fold's instant stays, and the report that reaches the fold takes the
/// dispatch with it. Two land here while one entry stands past the
/// bound: the older joins the fold, and the other keeps its lane and
/// goes at its own instant. The joined one, of 100 tokens, counts until
/// the fold's report. The plain rule, told every dispatch in the order
/// of its date, ends its first fold at the other one's instant: at that
/// read it holds a dispatch and 100 tokens fewer than the row. A later
/// dispatch dated at the fold's own instant joins no sealed fold: it is
/// folded behind the seal, and the second fold is never dated ahead of
/// the first. One dated a microsecond before the fold's instant joins
/// it, while a second fold stands.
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
    // The first read seals the fold of the two oldest, dated 11.
    assert_eq!(row.counts_through(9).requests, 8_193);
    assert_eq!(row.folds_for_test(), ([(11, 2), (0, 0)], true));
    // The next lets it go, and the fold behind it stands first, sealed.
    row.record(31, one);
    assert_eq!(row.counts_through(11).requests, 8_192);
    assert_eq!(row.folds_for_test(), ([(21, 2), (0, 0)], true));
    // Two dispatches dated before the fold's newest land late. One entry
    // stands past the bound, so a settle moves one: the older, into the
    // sealed fold.
    row.record(12, SendSize::stated(100));
    row.record(13, one);
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(21, 3), (0, 0)], true));
    assert_eq!(row.singles_for_test() as u64, RANK_CREDIT_KEPT - 1);
    // A sample at the joined one's date lets none go: it stands in the
    // fold. The other goes at its own instant.
    assert_eq!(row.counts_through(12).requests, 8_194);
    let read = row.counts_through(13);
    assert_eq!((read.requests, read.tokens), (8_193, 8_292));
    assert_eq!(row.folds_for_test(), ([(21, 3), (0, 0)], true));
    // The plain rule, told the same dispatches in the order of their
    // dates and read at the same places: its first fold ends at 13, and
    // the read there lets its four oldest go.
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
    // One lands dated before the fold's newest and one at it, with one
    // more behind: two entries stand past the bound. The first joins the
    // sealed fold; the one dated at the fold's instant is folded behind
    // the seal with the next oldest.
    row.record(15, one);
    row.record(21, SendSize::stated(7));
    row.record(32, one);
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(21, 4), (30, 2)], true));
    assert_eq!(folded(), 6);
    // One more lands late, dated a microsecond before the first fold's
    // instant, while a second fold stands: it joins the first.
    row.record(20, one);
    row.settle_for_test();
    assert_eq!(row.folds_for_test(), ([(21, 5), (30, 2)], true));
    // A report at the first fold's instant takes its five, the late three
    // among them, and the fold behind it stands first.
    let read = row.counts_through(21);
    assert_eq!((read.requests, read.tokens), (8_192, 8_198));
    assert_eq!(row.folds_for_test(), ([(30, 2), (0, 0)], true));
    assert_eq!(row.counts_through(30).requests, 2);
    assert_eq!(row.words_for_test(), (2, 2, 0, 0));
}

/// A dispatch one thread dated and another thread's read overtook: a
/// read seals the fold of the row's two oldest, and a dispatch of 100
/// tokens dated before both lands behind it, from another lane. It joins
/// the sealed fold, and a report at the fold's instant takes the three:
/// 8,191 tokens stay, as in a history that took the three in the order
/// of their dates. Folded behind the seal with a later dispatch, it
/// would count for 100 tokens until that one's report.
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

/// A fold a late dispatch joined can end ahead of the plain rule's. The
/// row takes a dispatch at 10, one of 100 tokens at 20 and the rest of
/// its bound later, while one of 100 tokens dated 15 is on its way. A
/// first read finds the row at its bound, with no fold. One more
/// dispatch lands, and the next read seals the fold of the two oldest,
/// dated 20. The dispatch dated 15 lands behind that read and joins the
/// fold, and a report at 20 takes the three. The plain rule, told the
/// dispatch of 15 at its date, stands one past its bound at the first
/// read and seals a fold of the ones at 10 and 15 there. It folds the
/// one of 20 behind that seal with a later dispatch: the report at 20
/// leaves it that dispatch and its 100 tokens. The row lets none go
/// ahead of a report sampled at or after it.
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
    // The dispatch dated 15 lands, from another lane.
    take_lane(1);
    row.record(15, SendSize::stated(100));
    let read = row.counts_through(20);
    assert_eq!((read.requests, read.tokens), (8_191, 8_191));
    assert_eq!(row.folds_for_test(), ([(0, 0), (0, 0)], false));
    assert_eq!(plain.read(20), (8_192, 8_291));
}

/// Late dispatches join a sealed fold as far as the folds have room. The
/// row's one fold holds a dispatch short of the folds' most, and a read
/// seals it. Two dispatches dated before its newest land late, so two
/// entries stand past the bound. A settle moves the older one into the
/// fold, which is then full, and lets none go: the lanes hold the
/// bound's 8,192. A report at the older one's date lets none go. The
/// other keeps its lane and goes at its own instant, and the older goes
/// with the fold.
#[test]
fn late_dispatches_join_a_sealed_fold_as_far_as_the_folds_have_room() {
    const FOLDED: u64 = 49_152;
    let row = RankCredit::default();
    let one = SendSize::stated(1);
    let counted = |through| u64::from(row.counts_through(through).requests);
    // The bound's entries: a fold one short of its most and 8,191 dispatches.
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
    // The older one stands in the fold: a report at its date lets none go.
    assert_eq!(counted(500), every + 2);
    // The one in its lane goes at its own instant, the other with the fold.
    assert_eq!(counted(600), every + 1);
    assert_eq!(row.words_for_test().0, every + 100);
    assert_eq!(counted(fold_at), RANK_CREDIT_KEPT - 1);
    assert_eq!(row.words_for_test().0, RANK_CREDIT_KEPT - 1);
}

/// A copy reads a settled row, whatever the row's held word counts. The
/// word's count of requests is 16 bits wide, so a row whose lanes hold
/// 65,536 dispatches reads as one that holds no request and has no work
/// for its folds: the row of a host whose threads each stopped between
/// a record and the settle behind it. The dispatches are laid here as a
/// copy lays a lane, each of no stated size: eight runs of 8,192, a run
/// a lane and then all eight in one lane. The copy's read settles by
/// the lanes themselves: the folds take their most, the lanes keep the
/// newest 8,192 and the 8,192 between them go. The row and its copy
/// then count the 57,344 dispatches a settled row holds at its most, in
/// each of their words.
#[test]
fn a_copy_of_a_row_whose_count_ran_past_its_width_is_read_behind_a_settle() {
    const EVERY: u64 = 1 << REQUEST_BITS;
    const HELD: u64 = 57_344;
    let worker = WorkerId(7);
    let sends: Vec<_> = (1..=EVERY)
        .map(|at_micros| LaneDispatch {
            at_micros,
            size: SendSize::estimated(3),
            prefill_raw_dur: 0,
        })
        .collect();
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

/// A settle at the far bound lets go in one step, and leaves each of the
/// row's words at what the dispatches that stay sum to: past the width of
/// the held word's count too. A row's lanes hold dispatches that no
/// settle reached, and a copy reads it: the folds take the oldest 49,152,
/// the lanes keep the newest 8,192, and the ones between them go. They
/// are 65,535, the most the held word's count of 16 bits holds; then
/// 65,536; 73,728; and 147,456, more than twice 65,536. The ones that
/// stay state one token each, but the newest 4,096, which state no size
/// and are priced at 5.
///
/// At each of the four counts the ones that go come in three forms. Each
/// states a size, the oldest four tokens and the others one: past the
/// count's width their count, laid beside that sum and not added to it,
/// loses a bit the two share. Each states no size and is priced at 3:
/// their count wraps in the fold, to none at 65,536, and their estimates
/// still go. Each states no tokens: a fold of 65,536 such has no count
/// and no estimate to take out, and the row's own count of them is right
/// as it stands.
///
/// At the two counts past 65,536 a fourth form mixes them: the oldest
/// 65,536 state no size and are priced at 3, and the others state one
/// token. The fold then holds stated work beside a count of no stated
/// size that wrapped to none, and its estimates still go.
///
/// Two discards more state sizes that fill the held word's token-work,
/// which is 48 bits wide. Of 131,073, one states 131,071 tokens and the
/// others the largest size: one under 2^48 together. Shifted, that sum
/// fits the word above the count's bits and fills it, and the count
/// wraps it. Of 262,146, one states 262,142 tokens, one states one and
/// the others the largest size: one under 2^49 together. Shifted, that
/// sum loses its top bit and fills the word as the other does. A plain
/// sum of tokens and count stops a checked build at both.
///
/// Counted by hand, the row and its copy then hold 57,344 dispatches:
/// 53,248 tokens stated, and 4,096 of no stated size at 20,480 tokens.
#[test]
fn a_settle_at_the_far_bound_lets_go_in_one_exact_step_past_the_counts_width() {
    const FOLDED: u64 = 49_152;
    const HELD: u64 = FOLDED + RANK_CREDIT_KEPT;
    const UNSIZED_KEPT: u64 = 4_096;
    const WIDTH: u64 = 1 << REQUEST_BITS;
    // The largest size a dispatch is held at.
    const MOST: u32 = (1 << 31) - 1;
    let stay = (53_248, HELD, 4_096, 20_480);
    let worker = WorkerId(7);
    let discards = [65_535, WIDTH, 73_728, 147_456];
    let discards = discards
        .into_iter()
        .flat_map(|gone| (0..3).map(move |form| (gone, form)));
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
        let sends: Vec<_> = (1..=every)
            .map(|at_micros| LaneDispatch {
                at_micros,
                size: size(at_micros),
                prefill_raw_dur: 0,
            })
            .collect();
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

/// A read beside a settle at the far bound finds the held word as it
/// stood before the step or as the step left it: the dispatches go in
/// one step, so no third word stands between the two. A row's lanes hold
/// 204,800 dispatches of one token that no settle reached, and the held
/// word counts them: 8,192 requests, and three carries of the count
/// beside the tokens. One thread settles the row: the folds take the
/// oldest 49,152, the lanes keep the newest 8,192, and 147,456 go. This
/// thread reads the held word until that settle ends.
///
/// A settle that let them go in two steps would leave a third word for
/// as long as it takes the second half out of the lanes. The row is laid
/// four times, so a host that runs this thread for none of one settle
/// shows that word at another. No timing fails the case: whenever this
/// thread reads, one step has left the word at one of its two ends.
#[test]
fn a_read_beside_a_settle_at_the_far_bound_finds_one_end_of_its_step() {
    const EVERY: u64 = 49_152 + 147_456 + RANK_CREDIT_KEPT;
    let sends: Vec<_> = (1..=EVERY)
        .map(|at_micros| LaneDispatch {
            at_micros,
            size: SendSize::stated(1),
            prefill_raw_dur: 0,
        })
        .collect();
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

/// Of two lanes that hold a dispatch of one instant, the lower lane's is
/// folded first: the lanes keep no order of two such dispatches. The
/// second lane takes one of 100 tokens at an instant, then the first
/// takes two of one token at the same instant and the rest later. The
/// fold a read seals holds the first lane's two, so a report sampled at
/// their instant lets go 2 tokens. The dispatch of 100 was folded behind
/// the seal with a later one, and counts until that one's report.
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

/// A settle takes the row's oldest dispatches across its lanes: by
/// instant, and of two lanes at one instant the lower lane first. One
/// lane holds the hundred oldest, an instant each. From there four
/// dispatches land at each instant, on lanes that change with the
/// instant, a higher lane's ahead of a lower one's, and for two instants
/// in five the lane of the hundred takes none. Each dispatch states its
/// own number of tokens, so the read of the row's dispatches one by one
/// says which ones a settle left. Each row is settled once. The fold
/// ends inside the first lane's run, at its end, at each dispatch of the
/// instant behind it, where one lane's front is far behind the others',
/// and at the most one settle moves.
#[test]
fn a_settle_folds_the_rows_oldest_across_its_lanes() {
    // The lanes of an instant's four dispatches, in the order they land.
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
        // Each dispatch's instant, lane and tokens, as they land.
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
        // The rule stated plainly: by instant, then by lane, then as landed.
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

/// A row has no work for its folds' lock while it holds no fold and no
/// more than its bound's dispatches: at the bound to the dispatch it has
/// none, and one dispatch more ends that. The fold that dispatch bears
/// goes with a report that reaches it, and the row has none again.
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

/// A release of a row that holds no fold and no dispatch past its bound
/// leaves the folds' lock alone, and so does a read of its dispatches
/// one by one, with a release and with none: each ends while the lock is
/// held elsewhere. The row holds its bound to the dispatch, the most
/// such a row holds. The case waits a minute for the three. It fails
/// where one of them waits for the lock, and where the host runs their
/// thread for none of that minute.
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
            // A sample short of every dispatch: a read with no release.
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

/// A row is 640 bytes, as it was before it kept folds: the three words
/// a decision reads, what a dispatch past the bound reads of the folds
/// and the two folds behind their lock on two lines, and eight lanes of a
/// line each.
#[test]
fn a_row_is_ten_lines_of_64_bytes() {
    assert_eq!(size_of::<Folds>(), 72);
    assert_eq!(size_of::<RankCredit>(), 640);
    // The six words a read loads stand on one line.
    let line = [
        std::mem::offset_of!(RankCredit, oldest_micros),
        std::mem::offset_of!(RankCredit, held),
        std::mem::offset_of!(RankCredit, estimated_held),
        std::mem::offset_of!(RankCredit, unsized_held),
        std::mem::offset_of!(RankCredit, prefill_done),
        std::mem::offset_of!(RankCredit, provisional_prefill),
    ]
    .map(|at| at / 64);
    assert_eq!(line, [line[0]; 6]);
}

/// Dispatches past the bound from 8 threads and from 16, which share
/// the row's eight lanes: every one is counted. While they land each
/// thread counts the lanes at every sixteenth of its dispatches, and
/// finds no more than the bound, four batches and one dispatch a thread.
/// Once the row has settled, its lanes and its folds are the bound's
/// entries.
#[test]
fn dispatches_past_the_bound_from_many_threads_are_each_counted() {
    // Under the far bound from 16 threads too: 48,000 dispatches.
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

/// Dispatches from 8 threads and from 16 that take a row past what its
/// folds hold. While they land each thread counts the lanes at every
/// sixteenth of its dispatches, and finds no more than the bound, four
/// batches and one dispatch a thread: the held word's count has room for
/// that many. Once the row has settled it holds its folds' most and the
/// newest 8,192 of its lanes.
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

/// After the final provisional prefill reservation retires (`active == 0`), a
/// subsequent membership removal must still reap the departed rank's cached
/// buffer so repeated reserve/retire/remove cycles do not leak keys.
#[test]
fn forget_reaps_provisional_buckets_after_final_retirement() {
    use crate::tracking::lease::Membership;

    let credits = Credits::default();
    let w = WorkerId(77);
    credits.reserve_prefill((w, 0), 1, 1_000_000, 100_000, 200_000, || true);
    assert_eq!(credits.provisional_key_count_for_test(), 1);
    credits.retire_prefill((w, 0), 1, 200_000);
    // Warm empty buffer stays until worker leaves...
    assert_eq!(credits.provisional_key_count_for_test(), 1);
    // ...and is reaped on membership removal even though active count is zero.
    credits.membership(&Membership::Removed(w));
    assert_eq!(
        credits.provisional_key_count_for_test(),
        0,
        "membership removal must reap cached provisional buffers even when active == 0"
    );
}

/// Brute-force Pareto oracle for `(start, raw_dur)` prefill windows: keeps
/// `(s, d)` iff it is nonzero and no distinct entry `(s', d')` satisfies both
/// `s' >= s` and `s' + d' >= s + d` (deduplicating identical pairs).
fn pareto_oracle(inputs: &[(u64, u32)]) -> Vec<(u64, u32)> {
    let mut uniq: Vec<(u64, u32)> = inputs
        .iter()
        .copied()
        .filter(|&(s, d)| s != 0 && d != 0)
        .collect();
    uniq.sort_unstable();
    uniq.dedup();
    let mut out = Vec::new();
    for (i, &(s, d)) in uniq.iter().enumerate() {
        let end = prefill_end((s, d));
        let dominated = uniq
            .iter()
            .enumerate()
            .any(|(j, &(s2, d2))| j != i && s2 >= s && prefill_end((s2, d2)) >= end);
        if !dominated {
            out.push((s, d));
        }
    }
    out
}

/// Out-of-order inserts (including equal-start replacements across inline and
/// spilled representations), sorted merges, and expiry pruning must match the
/// brute-force Pareto oracle exactly.
#[test]
fn prefill_frontier_and_retained_match_pareto_oracle_under_arbitrary_orders_and_merges() {
    // Explicit regression for equal-start replacement at a non-tail index.
    let equal_start_case = [
        (1_000_000, 120_000),
        (1_001_000, 105_000),
        (1_000_000, 140_000),
    ];
    let expected = pareto_oracle(&equal_start_case);
    assert_eq!(expected, vec![(1_000_000, 140_000), (1_001_000, 105_000)]);

    let mut pf = PrefillFrontier::default();
    let mut rp = RetainedPrefills::default();
    let mut vec = Vec::new();
    for &(s, d) in &equal_start_case {
        pf.record(s, d);
        rp.record_one(s, d);
        record_sorted_vec(&mut vec, s, d);
    }
    assert_eq!(pf.slice(), expected.as_slice());
    assert_eq!(rp.to_frontier().slice(), expected.as_slice());
    assert_eq!(vec, expected);

    // Deterministic PRNG driving out-of-order inserts across the inline->spill
    // boundary (INLINE_FRONTIER_CAP = 4), merges, and expiry pruning.
    let mut state = 0x5EED_CAFE_1234_5678u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for trial in 0..128 {
        let count = 1 + (next_u64() as usize % 24);
        let mut batch_a = Vec::with_capacity(count);
        let mut batch_b = Vec::with_capacity(count);
        let mut pf_a = PrefillFrontier::default();
        let mut pf_b = PrefillFrontier::default();
        let mut rp_a = RetainedPrefills::default();
        let mut vec_a = Vec::new();

        for _ in 0..count {
            // Cluster starts so equal-start overwrites and out-of-order inserts
            // happen frequently alongside inline->spill transitions.
            let s = 1_000_000 + (next_u64() % 12) * 10_000;
            let d = 50_000 + (next_u64() % 200_000) as u32;
            batch_a.push((s, d));
            pf_a.record(s, d);
            rp_a.record_one(s, d);
            record_sorted_vec(&mut vec_a, s, d);

            let sb = 1_000_000 + (next_u64() % 16) * 10_000;
            let db = 50_000 + (next_u64() % 200_000) as u32;
            batch_b.push((sb, db));
            pf_b.record(sb, db);
        }

        let oracle_a = pareto_oracle(&batch_a);
        assert_eq!(pf_a.slice(), oracle_a.as_slice(), "trial {trial} pf_a");
        assert_eq!(
            rp_a.to_frontier().slice(),
            oracle_a.as_slice(),
            "trial {trial} rp_a"
        );
        assert_eq!(vec_a, oracle_a, "trial {trial} vec_a");

        let oracle_b = pareto_oracle(&batch_b);
        assert_eq!(pf_b.slice(), oracle_b.as_slice(), "trial {trial} pf_b");

        let mut combined = batch_a.clone();
        combined.extend_from_slice(&batch_b);
        let oracle_ab = pareto_oracle(&combined);

        let merged_direct = merge_sorted_frontiers(pf_a.slice(), pf_b.slice());
        assert_eq!(
            merged_direct.slice(),
            oracle_ab.as_slice(),
            "trial {trial} merge_sorted_frontiers"
        );

        let mut pf_merged = pf_a.clone();
        pf_merged.merge_sorted(pf_b.slice());
        assert_eq!(
            pf_merged.slice(),
            oracle_ab.as_slice(),
            "trial {trial} PrefillFrontier::merge_sorted"
        );

        rp_a.merge_sorted(pf_b.slice());
        assert_eq!(
            rp_a.to_frontier().slice(),
            oracle_ab.as_slice(),
            "trial {trial} RetainedPrefills::merge_sorted"
        );
        let mut vec_in_place = oracle_a.clone();
        merge_sorted_into_vec(&mut vec_in_place, pf_b.slice());
        assert_eq!(
            vec_in_place, oracle_ab,
            "trial {trial} merge_sorted_into_vec"
        );

        // Chronological append onto an already-spilled RetainedPrefills.
        let base_s = combined.iter().map(|&(s, _)| s).max().unwrap_or(1_000_000) + 10_000;
        let mut chrono = PrefillFrontier::default();
        let chrono_pairs = [(base_s, 180_000u32), (base_s + 5_000, 120_000)];
        for &(s, d) in &chrono_pairs {
            chrono.record(s, d);
            combined.push((s, d));
        }
        let oracle_chrono = pareto_oracle(&combined);
        pf_merged.merge_sorted(chrono.slice());
        rp_a.merge_sorted(chrono.slice());
        assert_eq!(
            pf_merged.slice(),
            oracle_chrono.as_slice(),
            "trial {trial} chrono PrefillFrontier"
        );
        assert_eq!(
            rp_a.to_frontier().slice(),
            oracle_chrono.as_slice(),
            "trial {trial} chrono RetainedPrefills"
        );

        // Expiry pruning must keep exactly entries with `start + raw_dur > through`.
        let cutoff = 1_100_000 + (next_u64() % 200_000);
        rp_a.prune_expired(cutoff);
        let expected_pruned: Vec<(u64, u32)> = oracle_chrono
            .into_iter()
            .filter(|&e| prefill_end(e) > cutoff)
            .collect();
        assert_eq!(
            rp_a.to_frontier().slice(),
            expected_pruned.as_slice(),
            "trial {trial} prune_expired({cutoff})"
        );
    }
}
