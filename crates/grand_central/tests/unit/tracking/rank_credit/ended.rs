use std::{cell::RefCell, sync::Arc};

use super::{
    super::{credits::DROPPED_KEPT, *},
    take_lane,
};
use crate::tracking::lease::Membership;

const WORKER: WorkerId = WorkerId(7);

fn row_of(tally: &Credits) -> Arc<RankCredit> {
    tally.entry((WORKER, 0)).expect("the rank's entry")
}

fn behind(tally: &Credits, worker: WorkerId) -> u64 {
    tally.dropped.lock().behind(worker)
}

fn flying(row: &RankCredit, through: u64) -> (i64, i64) {
    let (counts, ended) = row.flying_through(through);
    let tokens = i64::try_from(counts.tokens).expect("tokens under 2^63");
    (i64::from(counts.requests) - ended.0, tokens - ended.1)
}

/// The mark of a tally that no copy took: a row told under it answers no mark of its own.
static UNMARKED: AtomicU64 = AtomicU64::new(0);

#[test]
fn an_end_joins_the_rows_ended_sends_and_leaves_its_sends_whole() {
    let row = RankCredit::default();
    for at in [100, 200, 300] {
        row.record(at, SendSize::stated(10));
    }
    row.send_ended(10, 100, || true, &UNMARKED);
    row.send_ended(10, 200, || true, &UNMARKED);
    let counts = row.counts_through(0);
    assert_eq!((counts.requests, counts.tokens), (3, 30), "the sends");
    assert_eq!(row.ended_so_far(), (2, 20), "the ended ones");
    assert_eq!(flying(&row, 0), (1, 10), "the one in flight");
}

#[test]
fn a_release_through_a_later_instant_starts_the_ended_sends_anew_and_once() {
    let row = RankCredit::default();
    for at in [100, 200, 600] {
        row.record(at, SendSize::stated(10));
    }
    row.send_ended(10, 100, || true, &UNMARKED);
    row.send_ended(10, 200, || true, &UNMARKED);
    assert_eq!(flying(&row, 300), (1, 10), "the send behind the report");
    assert_eq!(row.ended_so_far(), (0, 0), "the ends went with their sends");
    row.send_ended(10, 600, || true, &UNMARKED);
    assert_eq!(flying(&row, 300), (0, 0), "the same report starts once");
    assert_eq!(flying(&row, 250), (0, 0), "an earlier one starts nothing");
    assert_eq!(row.ended_so_far(), (1, 10));
}

#[test]
fn a_read_through_an_instant_ahead_of_the_rows_sends_keeps_their_ends() {
    let row = RankCredit::default();
    for at in [600, 700] {
        row.record(at, SendSize::stated(10));
    }
    row.send_ended(10, 600, || true, &UNMARKED);
    assert_eq!(flying(&row, 500), (1, 10), "the send in flight");
    assert_eq!(row.ended_so_far(), (1, 10), "the end stays");
    row.send_ended(10, 450, || true, &UNMARKED);
    assert_eq!(flying(&row, 500), (0, 0), "a send issued ahead of it");
}

#[test]
fn an_end_of_a_send_at_or_ahead_of_the_rows_instant_takes_nothing() {
    let row = RankCredit::default();
    row.record(450, SendSize::stated(10));
    row.record(501, SendSize::stated(10));
    assert_eq!(flying(&row, 500), (1, 10), "the release let one send go");
    row.send_ended(10, 400, || true, &UNMARKED);
    row.send_ended(10, 500, || true, &UNMARKED);
    assert_eq!(row.ended_so_far(), (0, 0), "sends the report states");
    row.send_ended(10, 501, || true, &UNMARKED);
    assert_eq!(row.ended_so_far(), (1, 10), "a send behind it");
}

#[test]
fn an_end_told_around_a_release_leaves_no_part_under() {
    let row = RankCredit::default();
    row.record(420, SendSize::stated(10));
    row.send_ended(10, 400, || true, &UNMARKED);
    assert_eq!(flying(&row, 450), (0, 0), "the release let the send go");
    assert_eq!(row.ended_so_far(), (0, 0), "and its end with it");

    let row = RankCredit::default();
    row.record(420, SendSize::stated(10));
    assert_eq!(flying(&row, 450), (0, 0), "the release let the send go");
    row.send_ended(10, 400, || true, &UNMARKED);
    assert_eq!(row.ended_so_far(), (0, 0), "a send the report states");
    assert_eq!(flying(&row, 9_000), (0, 0), "nor at a later report");
}

#[test]
fn an_end_and_a_lines_read_wait_for_the_first_lane() {
    use std::sync::atomic::{AtomicU32, Ordering};
    let row = RankCredit::default();
    row.record(420, SendSize::stated(10));
    let (started, done, read) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
    std::thread::scope(|scope| {
        let first = row.lanes[0].dispatches.lock();
        scope.spawn(|| {
            started.fetch_add(1, Ordering::SeqCst);
            row.send_ended(10, 420, || true, &UNMARKED);
            done.fetch_add(1, Ordering::SeqCst);
        });
        scope.spawn(|| {
            started.fetch_add(1, Ordering::SeqCst);
            read.store(row.flying_through(0).0.requests, Ordering::SeqCst);
            done.fetch_add(1, Ordering::SeqCst);
        });
        while started.load(Ordering::SeqCst) != 2 {
            std::thread::yield_now();
        }
        for _ in 0..1_000 {
            std::thread::yield_now();
        }
        assert_eq!(done.load(Ordering::SeqCst), 0, "both wait for the lane");
        drop(first);
    });
    assert_eq!(done.load(Ordering::SeqCst), 2, "both went on behind it");
    assert_eq!(read.load(Ordering::SeqCst), 1, "the row's one send");
    assert_eq!(row.ended_so_far(), (1, 10), "the end, once");
}

#[test]
fn a_lines_read_releases_first_and_takes_out_the_ends_of_sends_it_counts() {
    let row = RankCredit::default();
    row.record(100, SendSize::stated(10));
    row.record(600, SendSize::stated(10));
    row.send_ended(10, 100, || true, &UNMARKED);
    let (counts, ended) = row.flying_through(300);
    assert_eq!((counts.requests, ended), (1, (0, 0)), "the send it left");
    row.record(700, SendSize::stated(10));
    row.send_ended(10, 650, || true, &UNMARKED);
    let (counts, ended) = row.flying_through(300);
    assert_eq!((counts.requests, ended), (2, (1, 10)), "one told and ended");
}

#[test]
fn a_send_recorded_behind_its_rows_removal_takes_no_part_of_the_next_row() {
    let tally = Credits::default();
    row_of(&tally).record(100, SendSize::stated(10));
    let clock = || {
        let stands = tally.tally.load().contains_key(&(WORKER, 0));
        assert!(!stands, "read behind the removal");
        460
    };
    tally.credit_rank(
        (WORKER, 0),
        460,
        || SendSize::stated(10),
        || true,
        |row, at_micros, size| {
            tally.membership_at(&Membership::Resized(WORKER), &clock);
            row.record(at_micros, size);
        },
    );
    assert_eq!(behind(&tally, WORKER), 460, "at or behind the send's issue");
    let again = row_of(&tally);
    again.record(500, SendSize::stated(10));
    again.send_ended(10, 450, || true, &UNMARKED);
    assert_eq!(flying(&again, 0), (1, 10), "the send in flight");
}

#[test]
fn what_the_far_bound_lets_go_leaves_the_ended_sends_too() {
    take_lane(0);
    let row = RankCredit::default();
    for at in 1..=59_344 {
        row.record(at, SendSize::stated(1));
    }
    for at in 1..=59_000 {
        row.send_ended(1, at, || true, &UNMARKED);
    }
    row.settle_for_test();
    let held = i64::try_from(row.sends()).expect("a count of sends");
    let gone = 59_344 - held;
    assert!(gone > 0, "the far bound let sends go");
    assert_eq!(row.ended_so_far(), (59_000 - gone, 59_000 - gone));
    assert_eq!(flying(&row, 0), (344, 344), "the sends in flight");
}

#[test]
fn a_release_short_of_what_the_far_bound_let_go_leaves_it_counted() {
    take_lane(0);
    let row = RankCredit::default();
    for at in 1..=59_344 {
        row.record(at, SendSize::stated(1));
    }
    row.settle_for_test();
    let held = i64::try_from(row.sends()).expect("a count of sends");
    let gone = 59_344 - held;
    assert!(gone > 0, "the far bound let sends go");
    let behind = 59_344 - i64::try_from(FOLDED_MOST).expect("a count of sends");
    assert_eq!(
        flying(&row, FOLDED_MOST),
        (behind, behind),
        "the fold went, and each send behind it counts"
    );
    let newest = FOLDED_MOST + u64::try_from(gone).expect("a count of sends");
    for at in FOLDED_MOST + 1..=newest {
        row.send_ended(1, at, || true, &UNMARKED);
    }
    let kept = behind - gone;
    assert_eq!(
        flying(&row, FOLDED_MOST),
        (kept, kept),
        "each left at its end"
    );
    assert_eq!(
        flying(&row, newest + 1),
        (kept - 1, kept - 1),
        "a report that reaches them states them, and one send more"
    );
}

#[test]
fn a_row_read_as_ended_reads_none_of_what_its_far_bound_let_go() {
    take_lane(0);
    let row = RankCredit::default();
    for at in 1..=59_344 {
        row.record(at, SendSize::stated(1));
    }
    row.settle_for_test();
    let held = i64::try_from(row.sends()).expect("a count of sends");
    let singles = held - i64::try_from(FOLDED_MOST).expect("a count of sends");
    row.end_held();
    assert_eq!(flying(&row, 0), (0, 0), "none of the sends it took");
    assert_eq!(
        flying(&row, FOLDED_MOST),
        (singles, singles),
        "the sends the report does not state, and none the bound let go"
    );
}

#[test]
fn a_report_leaves_nothing_of_what_its_own_settle_lets_go() {
    take_lane(0);
    let row = RankCredit::default();
    for at in 1..=57_345 {
        row.record(at, SendSize::stated(1));
    }
    let singles = u64::try_from(row.singles_for_test()).expect("a count of sends");
    let room = FOLDED_MOST - (57_345 - singles);
    assert!(
        singles - RANK_CREDIT_KEPT > room,
        "more wait than the fold takes"
    );
    assert_eq!(flying(&row, 57_345), (0, 0), "the report states every send");
    assert_eq!(
        row.ended_so_far(),
        (0, 0),
        "nothing of what the bound let go"
    );
    row.record(60_000, SendSize::stated(1));
    assert_eq!(flying(&row, 57_345), (1, 1), "a later send, and no other");
    row.send_ended(1, 60_000, || true, &UNMARKED);
    assert_eq!(flying(&row, 57_345), (0, 0));
}

#[test]
fn a_release_that_starts_nothing_leaves_nothing_of_what_its_settle_lets_go() {
    take_lane(0);
    let row = RankCredit::default();
    row.record(1, SendSize::stated(1));
    assert_eq!(flying(&row, 100_000), (0, 0), "a report states the first");
    for at in 2..=57_346 {
        row.record(at, SendSize::stated(1));
    }
    assert_eq!(flying(&row, 100_000), (0, 0), "the same report states each");
    assert_eq!(
        row.ended_so_far(),
        (0, 0),
        "nothing of what the bound let go"
    );
    row.record(100_001, SendSize::stated(1));
    assert_eq!(flying(&row, 100_000), (1, 1), "a later send, and no other");
}

#[test]
fn a_report_states_the_sends_it_covers_among_what_its_settle_lets_go() {
    take_lane(0);
    let row = RankCredit::default();
    for at in 1..=57_346 {
        row.record(at, SendSize::stated(1));
    }
    assert_eq!(flying(&row, 49_153), (8_193, 8_193), "each send behind it");
    assert_eq!(row.ended_so_far(), (-1, -1), "the one the bound let go");
    row.send_ended(1, 49_154, || true, &UNMARKED);
    assert_eq!(flying(&row, 49_153), (8_192, 8_192), "it left at its end");
}

#[test]
fn a_copy_takes_the_ended_sends_of_the_row_it_reads() {
    let standing = Credits::default();
    let row = row_of(&standing);
    for at in [100, 200, 300] {
        row.record(at, SendSize::stated(10));
    }
    assert_eq!(flying(&row, 150), (2, 20), "a report states the first");
    row.send_ended(10, 200, || true, &UNMARKED);
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    let copied = row_of(&copy);
    assert_eq!(copied.ended_so_far(), (1, 10), "the ended send");
    copied.send_ended(10, 150, || true, &UNMARKED);
    assert_eq!(copied.ended_so_far(), (1, 10), "behind the row's instant");
    assert_eq!(flying(&copied, 150), (1, 10));
}

#[test]
fn a_copy_takes_what_the_far_bound_of_the_row_it_reads_let_go() {
    let standing = Credits::default();
    let row = row_of(&standing);
    row.record(300, SendSize::stated(10));
    row.let_go(2, 20, 250);
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    let copied = row_of(&copy);
    assert_eq!(copied.gone_behind(200), (2, 20), "a start short of them");
    assert_eq!(copied.gone_behind(250), (0, 0), "and one that reaches them");
}

#[test]
fn a_copy_that_is_told_on_marks_the_rows_it_reads_and_those_laid_behind_it() {
    let standing = Credits::default();
    let row = row_of(&standing);
    let size = SendSize::stated(10);
    let marked = &standing.copied;
    let sent = |row: &RankCredit, at| row.record_told(at, size, || false, marked);
    assert_eq!(sent(&row, 100), 0, "no copy yet");
    let copy = Credits::default();
    standing.copy_told(&copy, 2);
    assert_eq!(row_of(&copy).sends(), 1, "the send the copy read");
    assert_eq!(sent(&row, 200), 2, "a send behind it");
    let ended = row.send_ended(10, 100, || true, marked);
    assert_eq!(ended, 2, "and an end");
    assert_eq!(row_of(&copy).sends(), 1, "the row hands nothing on");
    let later = standing.entry((WorkerId(8), 0));
    let later = later.expect("the rank's entry");
    assert_eq!(sent(&later, 300), 2, "a row laid behind it");
    // A zero tally mark masks the row's mark.
    let unread = row.send_ended(10, 200, || false, &UNMARKED);
    assert_eq!(unread, 0, "no mark under a tally's zero");
    assert_eq!(row.ended_so_far(), (1, 10), "and no part of that end");
}

#[test]
fn a_rank_that_a_membership_change_drops_stands_again_behind_its_note() {
    let tally = Credits::default();
    let row = row_of(&tally);
    row.record(100, SendSize::stated(10));
    row.record(200, SendSize::stated(10));
    row.send_ended(10, 5, || true, &UNMARKED);
    assert_eq!(row.ended_so_far(), (1, 10), "a worker no change named");
    tally.membership(&Membership::Removed(WORKER));
    assert_eq!(behind(&tally, WORKER), 200, "its newest send");
    assert_eq!(behind(&tally, WorkerId(8)), 0, "no note, and none went");
    let again = row_of(&tally);
    assert!(!Arc::ptr_eq(&row, &again), "a row of its own");
    again.record(300, SendSize::stated(10));
    again.send_ended(10, 200, || true, &UNMARKED);
    assert_eq!(again.ended_so_far(), (0, 0), "a send the dropped row took");
    again.send_ended(10, 300, || true, &UNMARKED);
    assert_eq!(flying(&again, 0), (0, 0), "its own send ended");
}

#[test]
fn a_change_that_states_its_instant_notes_its_worker_beside_it() {
    let tally = Credits::default();
    let row = row_of(&tally);
    row.record(100, SendSize::stated(10));
    tally.membership_at(&Membership::Removed(WORKER), &|| 400);
    assert_eq!(behind(&tally, WORKER), 400, "the leave's instant");
    tally.membership_at(&Membership::Added(WORKER), &|| 450);
    assert_eq!(behind(&tally, WORKER), 450, "the join's, with no row");
    let again = row_of(&tally);
    again.record(500, SendSize::stated(10));
    again.send_ended(10, 350, || true, &UNMARKED);
    assert_eq!(again.ended_so_far(), (0, 0), "a send no row took");
    again.send_ended(10, 480, || true, &UNMARKED);
    assert_eq!(flying(&again, 0), (0, 0), "the row's own send ended");
    tally.membership_at(&Membership::Removed(WORKER), &|| 420);
    assert_eq!(behind(&tally, WORKER), 500, "the row's newest send");
}

#[test]
fn a_tally_keeps_the_notes_of_its_newest_workers() {
    let tally = Credits::default();
    let workers = u64::try_from(DROPPED_KEPT).expect("a count of notes") + 1;
    for id in 1..=workers {
        let row = tally.entry((WorkerId(id), 0)).expect("the rank's entry");
        row.record(1_000 + id, SendSize::stated(10));
        tally.membership(&Membership::Removed(WorkerId(id)));
    }
    assert_eq!(behind(&tally, WorkerId(1)), 1_001, "the note that went");
    assert_eq!(behind(&tally, WorkerId(2)), 1_002);
    assert_eq!(behind(&tally, WorkerId(workers)), 1_000 + workers);
    let row = tally.entry((WorkerId(2), 0)).expect("the rank's entry");
    row.record(5_000, SendSize::stated(10));
    tally.membership(&Membership::Removed(WorkerId(2)));
    assert_eq!(behind(&tally, WorkerId(2)), 5_000);
    assert_eq!(tally.dropped.lock().notes.len(), DROPPED_KEPT);
    assert_eq!(behind(&tally, WorkerId(workers + 7)), 1_001);
    let row = tally.entry((WorkerId(1), 0)).expect("the rank's entry");
    row.record(6_000, SendSize::stated(10));
    row.send_ended(10, 1_001, || true, &UNMARKED);
    assert_eq!(
        row.ended_so_far(),
        (0, 0),
        "a send decided ahead of its change"
    );
}

#[test]
fn a_row_of_sends_that_took_no_end_reads_each_as_ended() {
    let row = RankCredit::default();
    for at in [100, 200, 300] {
        row.record(at, SendSize::stated(10));
    }
    row.end_held();
    assert_eq!(row.ended_so_far(), (3, 30));
    assert_eq!(flying(&row, 0), (0, 0), "none of the sends it held");
    row.record(400, SendSize::stated(10));
    assert_eq!(flying(&row, 0), (1, 10), "a send since");
    row.send_ended(10, 400, || true, &UNMARKED);
    assert_eq!(flying(&row, 0), (0, 0));
}

#[test]
fn a_row_read_as_ended_lets_go_first_what_its_last_report_states() {
    let row = RankCredit::default();
    row.record(100, SendSize::stated(10));
    assert_eq!(flying(&row, 500), (0, 0), "a report states the first");
    row.record(450, SendSize::stated(10));
    row.record(600, SendSize::stated(10));
    row.end_held();
    assert_eq!(row.ended_so_far(), (1, 10), "the send the row still holds");
    assert_eq!(flying(&row, 500), (0, 0), "none of the sends it held");
    row.record(700, SendSize::stated(10));
    assert_eq!(flying(&row, 500), (1, 10), "a send since stands whole");
}

#[test]
fn a_send_ended_at_its_dispatch_reads_as_nothing() {
    let row = RankCredit::default();
    row.record(100, SendSize::stated(10));
    assert_eq!(flying(&row, 150), (0, 0), "a report states the first");
    row.record_told(300, SendSize::stated(10), || true, &UNMARKED);
    assert_eq!(flying(&row, 150), (0, 0), "nothing of the send");
    row.record(400, SendSize::stated(10));
    assert_eq!(flying(&row, 150), (1, 10), "a send since");
}

#[test]
fn a_send_born_ended_leaves_with_its_part_at_a_release() {
    let row = RankCredit::default();
    row.record_told(100, SendSize::stated(10), || true, &UNMARKED);
    assert_eq!(row.ended_so_far(), (1, 10), "marked where it is held");
    assert_eq!(flying(&row, 150), (0, 0), "a report states it");
    assert_eq!(row.ended_so_far(), (0, 0), "its part went with it");
    row.record(300, SendSize::stated(10));
    assert_eq!(flying(&row, 150), (1, 10), "a later send stands whole");
}

#[test]
fn a_send_born_ended_that_a_report_states_adds_no_part() {
    let row = RankCredit::default();
    row.record(100, SendSize::stated(10));
    assert_eq!(flying(&row, 500), (0, 0), "a report states the first");
    row.record_told(450, SendSize::stated(10), || true, &UNMARKED);
    assert_eq!(row.ended_so_far(), (0, 0), "a send the report states");
    assert_eq!(flying(&row, 500), (0, 0), "the same report lets it go");
    row.record(600, SendSize::stated(10));
    assert_eq!(flying(&row, 500), (1, 10), "a later send stands whole");
}

#[test]
fn a_copy_of_a_rank_that_holds_no_send_stands_behind_its_rows_instant() {
    let (early, standing) = (Credits::default(), Credits::default());
    let first = row_of(&early);
    first.record(50, SendSize::stated(10));
    assert_eq!(flying(&first, 60), (0, 0), "a report states it");
    let row = row_of(&standing);
    row.record(100, SendSize::stated(10));
    assert_eq!(flying(&row, 200), (0, 0), "a later report states it");
    let copy = Credits::default();
    copy.copy_fullest([&early, &standing].into_iter());
    let copied = row_of(&copy);
    copied.record(300, SendSize::stated(10));
    copied.send_ended(10, 100, || true, &UNMARKED);
    assert_eq!(copied.ended_so_far(), (0, 0), "a send a report let go");
    assert_eq!(flying(&copied, 200), (1, 10), "the copy's own send");
}

#[test]
fn a_tally_that_takes_rows_over_takes_the_standing_notes() {
    let standing = Credits::default();
    let row = row_of(&standing);
    row.record(100, SendSize::stated(10));
    standing.membership_at(&Membership::Removed(WORKER), &|| 400);
    standing.dropped.lock().floor = 30;
    let copy = Credits::default();
    copy.copy_fullest(std::iter::once(&standing));
    assert_eq!(behind(&copy, WORKER), 400, "the standing note");
    assert_eq!(behind(&copy, WorkerId(8)), 30, "the standing floor");
    let again = row_of(&copy);
    again.record(500, SendSize::stated(10));
    again.send_ended(10, 100, || true, &UNMARKED);
    assert_eq!(again.ended_so_far(), (0, 0), "decided ahead of the leave");
    copy.membership_at(&Membership::Removed(WORKER), &|| 600);
    copy.take_notes([&standing, &copy].into_iter());
    assert_eq!(behind(&copy, WORKER), 600);
    assert_eq!(copy.dropped.lock().notes.len(), 1);
}

#[test]
fn a_membership_change_holds_the_notes_from_its_removal_to_its_note() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let tally = Credits::default();
    let row = row_of(&tally);
    row.record(100, SendSize::stated(10));
    let free = AtomicBool::new(false);
    let gone = |(worker, _): &RankKey| {
        // Asked first by the removal: the notes are held there already.
        free.fetch_or(tally.dropped.try_lock().is_some(), Ordering::Relaxed);
        *worker == WORKER
    };
    tally.forget(gone, Some(WORKER), &|| 400);
    assert!(!free.load(Ordering::Relaxed), "held at every question");
    assert_eq!(behind(&tally, WORKER), 400, "noted under the same hold");
    let again = row_of(&tally);
    again.record(500, SendSize::stated(10));
    again.send_ended(10, 400, || true, &UNMARKED);
    assert_eq!(again.ended_so_far(), (0, 0), "a send the dropped row took");
}

#[test]
fn a_row_laid_while_its_worker_leaves_stands_behind_that_leave() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let tally = Credits::default();
    let done = AtomicBool::new(false);
    // Stop the entering thread before asserting so the scope can join it on failure.
    let took = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                drop(tally.entry((WORKER, 0)));
            }
        });
        let took = (1..=20_000_u64).find(|round| {
            let sent = round * 10;
            row_of(&tally).record(sent, SendSize::stated(10));
            tally.membership(&Membership::Removed(WORKER));
            let again = row_of(&tally);
            again.send_ended(10, sent, || true, &UNMARKED);
            again.ended_so_far() != (0, 0)
        });
        done.store(true, Ordering::Relaxed);
        took
    });
    assert_eq!(took, None, "the round whose end took a part");
}

type LiveReadStep = Box<dyn FnMut(u8)>;

thread_local! {
    static LIVE_READ_STEP: RefCell<Option<LiveReadStep>> = const { RefCell::new(None) };
}

pub(in crate::tracking::rank_credit) fn run_the_live_read_step(point: u8) {
    if let Some(mut step) = LIVE_READ_STEP.with(RefCell::take) {
        step(point);
        LIVE_READ_STEP.with(|cell| *cell.borrow_mut() = Some(step));
    }
}

pub(crate) fn on_live_read_step(step: impl FnMut(u8) + 'static) {
    LIVE_READ_STEP.with(|cell| *cell.borrow_mut() = Some(Box::new(step)));
}

pub(crate) fn clear_live_read_step() {
    LIVE_READ_STEP.with(|cell| *cell.borrow_mut() = None);
}

#[test]
fn flying_live_never_undercounts_across_concurrent_ends_born_ended_sends_and_releases() {
    for point in [0u8, 1] {
        // Case 1: concurrent send_ended landing mid-read must never drop below remaining in-flight (1, 10).
        let row = Arc::new(RankCredit::default());
        row.record(100, SendSize::stated(10));
        row.record(200, SendSize::stated(20));
        let r = Arc::clone(&row);
        on_live_read_step(move |p| {
            if p == point {
                r.send_ended(20, 200, || true, &UNMARKED);
            }
        });
        let got = row.flying_live(u64::MAX).expect("no release ran");
        on_live_read_step(|_| {});
        assert!(
            got.0 >= 1 && got.1 >= 10,
            "point {point}: end race undercounted: {got:?}"
        );
        assert_eq!(row.flying_live(u64::MAX), Some((1, 10)));

        // Case 2: concurrent born-ended send landing mid-read must never drop below existing in-flight (1, 10).
        let row = Arc::new(RankCredit::default());
        row.record(100, SendSize::stated(10));
        let r = Arc::clone(&row);
        on_live_read_step(move |p| {
            if p == point {
                r.record_told(200, SendSize::stated(30), || true, &UNMARKED);
            }
        });
        let got = row.flying_live(u64::MAX).expect("no release ran");
        on_live_read_step(|_| {});
        assert!(
            got.0 >= 1 && got.1 >= 10,
            "point {point}: born-ended race undercounted: {got:?}"
        );
        assert_eq!(row.flying_live(u64::MAX), Some((1, 10)));

        // Case 3: concurrent release past max_since landing mid-read must return None.
        let row = Arc::new(RankCredit::default());
        row.record(100, SendSize::stated(10));
        row.record(200, SendSize::stated(20));
        let r = Arc::clone(&row);
        on_live_read_step(move |p| {
            if p == point {
                r.release_through(150);
            }
        });
        let got = row.flying_live(120);
        on_live_read_step(|_| {});
        assert_eq!(
            got, None,
            "point {point}: release past max_since must fall back"
        );
    }
}
