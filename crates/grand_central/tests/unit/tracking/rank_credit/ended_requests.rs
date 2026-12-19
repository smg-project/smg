//! Cases of a row's count of ended requests: the requests that its rank's newest report still
//! counts and that ended since. A controller tells the row each report and each end.

use std::time::{Duration, Instant};

use super::super::*;

/// What a read under the report `publication` takes: the row's ended requests, and its sends.
fn read(row: &RankCredit, through_micros: u64, publication: u64) -> (u32, u32) {
    let ended = row.release_counting(through_micros, publication);
    (ended, row.sent_now().requests)
}

/// A row told the report numbered 7, which releases through instant 1,000 and was told at 1,100.
fn told() -> RankCredit {
    let row = RankCredit::default();
    row.count_behind(7, || 1_000, 1_100);
    row
}

#[test]
fn an_end_counts_where_the_report_reflects_its_send_and_was_told_ahead_of_it() {
    let row = RankCredit::default();
    row.completed(900, 1_200);
    assert_eq!(read(&row, 1_000, 7).0, 0, "no report was told");
    row.count_behind(7, || 1_000, 1_100);
    // Sent behind the report's sample, then ended no later than the report was told.
    row.completed(1_001, 1_300);
    row.completed(900, 1_100);
    assert_eq!(read(&row, 1_000, 7).0, 0);
    assert!(!row.reaches(u64::MAX - 1), "it calls for no read");
    row.completed(900, 1_101);
    row.completed(1_000, 5_000);
    assert_eq!(read(&row, 1_000, 7).0, 2);
    assert!(row.reaches(READ_CALLED_FOR) && !row.reaches(0));
}

/// A read takes the count under its report's number alone, whatever instant it releases through.
#[test]
fn a_read_takes_the_count_by_its_reports_number_whatever_it_releases_through() {
    let row = told();
    row.completed(900, 1_200);
    for through in [1, 400, 1_000, 2_000] {
        assert_eq!(read(&row, through, 7).0, 1, "through {through}");
    }
    assert_eq!(read(&row, 1_000, 6).0, 0, "an earlier report");
    assert_eq!(read(&row, 1_000, 8).0, 0, "a later report, not told yet");
    assert_eq!(read(&row, 1_000, 7).0, 1, "a read changes nothing");
}

#[test]
fn a_report_told_again_keeps_the_count_and_a_later_one_starts_it_anew() {
    let row = told();
    row.completed(900, 1_200);
    row.count_behind(7, || 9_000, 9_000);
    row.count_behind(6, || 9_000, 9_000);
    // The test of an end stands as the first telling left it.
    row.completed(900, 1_300);
    assert_eq!(read(&row, 1_000, 7).0, 2);

    row.count_behind(8, || 2_000, 2_100);
    assert_eq!((read(&row, 2_000, 8).0, read(&row, 1_000, 7).0), (0, 0));
    assert!(!row.reaches(u64::MAX - 1), "it calls for no read");
    row.completed(1_500, 2_200);
    assert_eq!(read(&row, 2_000, 8).0, 1);
}

/// A send dated at the very instant its report releases through is reflected by that report: the
/// read lets it go and takes its request's end. One made behind the sample stays.
#[test]
fn a_send_at_the_reports_own_instant_goes_at_the_read_that_takes_its_end() {
    let row = RankCredit::default();
    row.record(1_000, SendSize::stated(7));
    row.count_behind(7, || 1_000, 1_000);
    row.completed(1_000, 1_001);
    assert_eq!(
        read(&row, 1_000, 7),
        (1, 0),
        "the end taken, the send let go"
    );
    row.record(1_000, SendSize::stated(7));
    assert_eq!(read(&row, 1_000, 7), (1, 0), "a send recorded late");
    row.record(1_001, SendSize::stated(7));
    assert_eq!(
        read(&row, 1_000, 7),
        (1, 1),
        "a send made behind the sample"
    );
}

/// A row that counts ended requests is read at every decision. Its read takes the lanes' locks
/// only where a send is to let go: under a lane's lock held elsewhere it returns all the same.
#[test]
fn a_read_of_a_row_that_counts_takes_no_lock_where_no_send_is_to_let_go() {
    let row = told();
    row.record(1_500, SendSize::stated(7));
    row.completed(900, 1_200);
    let held = row.lanes[5].dispatches.lock();
    let (returned, taken) = std::thread::scope(|scope| {
        let reading = scope.spawn(|| read(&row, 1_000, 7));
        let patience = Instant::now() + Duration::from_secs(20);
        while !reading.is_finished() && Instant::now() < patience {
            std::thread::yield_now();
        }
        let returned = reading.is_finished();
        drop(held);
        (returned, reading.join().expect("the read"))
    });
    assert!(returned, "the read waited for a lane's lock");
    assert_eq!(taken, (1, 1));
}

/// A release leaves the row's call for a read while it counts, and the reads of a count's other
/// readers find its sends as before. The next report ends the call.
#[test]
fn a_row_that_counts_calls_for_each_read_until_its_next_report() {
    let row = told();
    row.record(900, SendSize::stated(7));
    row.completed(900, 1_200);
    assert_eq!(read(&row, 1_000, 7), (1, 0));
    assert!(row.reaches(1_000), "it still calls for a read");
    row.record(1_500, SendSize::stated(3));
    assert_eq!(row.counts_through(1_000).requests, 1);
    assert_eq!(row.sent_through(1_000).requests, 1);
    assert_eq!(row.counts_through(1_600).requests, 0);
    row.count_behind(8, || 2_000, 2_100);
    assert!(!row.reaches(2_000), "it calls for no read");
}

/// A request sent at or ahead of the note its row was made behind went to the worker's last
/// registration: its end counts nothing on the row.
#[test]
fn a_request_sent_ahead_of_its_rows_note_counts_nothing() {
    let row = RankCredit::behind(500);
    row.count_behind(7, || 1_000, 1_100);
    row.completed(500, 1_200);
    assert_eq!(read(&row, 1_000, 7).0, 0);
    row.completed(501, 1_200);
    assert_eq!(read(&row, 1_000, 7).0, 1);
}

/// A copy of a row takes none of its count. Its note is the instant the row's ended sends count
/// behind, no earlier than the row's own: a request sent at or ahead of it counts nothing there.
#[test]
fn a_copy_of_a_row_takes_no_count_and_a_note_no_earlier_than_the_rows() {
    let row = RankCredit::behind(500);
    row.record(600, SendSize::stated(7));
    row.count_behind(7, || 700, 800);
    row.completed(600, 900);
    assert_eq!(read(&row, 700, 7), (1, 0), "counted, and the send let go");
    let copy = RankCredit::default();
    copy.hold(&row.held_sends());
    assert_eq!(read(&copy, 700, 7).0, 0);
    copy.count_behind(8, || 1_000, 1_100);
    copy.completed(700, 1_200);
    assert_eq!(
        read(&copy, 1_000, 8).0,
        0,
        "sent where the row was read through"
    );
    copy.completed(701, 1_200);
    assert_eq!(read(&copy, 1_000, 8).0, 1);
}

#[test]
fn the_count_stays_at_its_most() {
    let row = told();
    for _ in 0..DONE_MASK + 3 {
        row.completed(900, 1_200);
    }
    assert_eq!(u64::from(read(&row, 1_000, 7).0), DONE_MASK);
    assert_eq!(read(&row, 1_000, 8).0, 0, "the number above stands clear");
}

#[test]
fn the_counts_words_stand_on_the_reads_line() {
    assert_eq!(size_of::<RankCredit>(), 640);
    let line = |at: usize| at / 64;
    let read = line(std::mem::offset_of!(RankCredit, oldest_micros));
    assert_eq!(line(std::mem::offset_of!(RankCredit, release_from)), read);
    assert_eq!(line(std::mem::offset_of!(RankCredit, done)), read);
}
