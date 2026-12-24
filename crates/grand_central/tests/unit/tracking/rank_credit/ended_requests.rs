use std::{
    sync::{atomic::AtomicU64, mpsc, Arc},
    thread,
    time::Duration,
};

use super::*;

fn read(row: &RankCredit, through: u64, publication: u64) -> (u32, u32) {
    let ended = row.release_counting(through, publication, 0);
    (ended, row.sent_now().requests)
}

#[test]
fn an_end_counts_where_the_report_reflects_its_send_and_was_told_ahead_of_it() {
    let row = RankCredit::default();
    row.completed(500, 1_500, None);
    assert!(!row.reaches(10_000));

    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(1_001, 1_500, None);
    row.completed(1_000, 1_100, None);
    row.completed(500, 500, None);
    assert!(!row.reaches(10_000));
    assert_eq!(read(&row, 1_000, 7), (0, 0));

    row.completed(1_000, 1_101, None);
    row.completed(500, 1_500, None);
    assert!(row.reaches(1));
    assert!(!row.reaches(0));
    assert_eq!(read(&row, 1_000, 7), (2, 0));
}

#[test]
fn count_behind_evaluates_through_before_locking_lanes() {
    let row = RankCredit::default();
    let mut called = 0u32;
    row.count_behind(
        7,
        || {
            called += 1;
            assert!(
                row.lanes[0].dispatches.try_lock().is_some(),
                "lane locks must not be held while computing through"
            );
            1_000
        },
        (1, 0),
        1_100,
    );
    assert_eq!(called, 1);

    row.count_behind(
        7,
        || {
            called += 1;
            2_000
        },
        (1, 0),
        2_100,
    );
    assert_eq!(called, 1);
}

#[test]
fn a_report_told_again_keeps_the_count_and_a_later_one_starts_it_anew() {
    let row = RankCredit::default();
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(500, 1_200, None);
    row.count_behind(7, || 9_000, (1, 0), 9_100);
    row.count_behind(6, || 9_000, (1, 0), 9_100);
    assert_eq!(read(&row, 1_000, 7), (1, 0));
    row.completed(500, 1_200, None);
    assert_eq!(read(&row, 1_000, 7), (2, 0));

    row.count_behind(8, || 2_000, (1, 0), 2_100);
    assert!(!row.reaches(10_000));
    assert_eq!(read(&row, 2_000, 7), (0, 0));
    assert_eq!(read(&row, 2_000, 8), (0, 0));
}

#[test]
fn each_through_does_not_reset_ended_sends_when_no_dispatch_is_due() {
    static UNMARKED: AtomicU64 = AtomicU64::new(0);
    let row = RankCredit::default();
    row.record(1_500, SendSize::stated(10));
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(900, 1_200, None);
    assert!(row.reaches(1_000));

    row.send_ended(10, 1_500, || true, &UNMARKED);
    assert_eq!(row.ended_so_far(), (1, 10));

    let mut seen = Vec::new();
    row.each_through(1_000, |at, tokens| seen.push((at, tokens)));
    assert_eq!(seen, [(1_500, 10)]);
    assert_eq!(row.ended().since.load(Ordering::SeqCst), 0);
    assert_eq!(row.ended_so_far(), (1, 10));
    let (counts, ended) = row.flying_through(0);
    assert_eq!(
        (
            i64::from(counts.requests) - ended.0,
            i64::try_from(counts.tokens).expect("tokens") - ended.1
        ),
        (0, 0)
    );
    assert_eq!(row.flying_live(0), Some((0, 0)));
}

#[test]
fn a_read_takes_the_count_by_its_reports_number_whatever_it_releases_through() {
    let row = RankCredit::default();
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(800, 1_200, None);
    for through in [1, 400, 1_000, 2_000] {
        assert_eq!(read(&row, through, 7).0, 1, "through {through}");
    }
    assert_eq!(read(&row, 1_000, 6).0, 0);
    assert_eq!(read(&row, 1_000, 8).0, 0);
    assert_eq!(read(&row, 1_000, 7).0, 1);
}

#[test]
fn a_send_at_the_reports_own_instant_goes_at_the_read_that_takes_its_end() {
    let row = RankCredit::default();
    row.record(1_000, SendSize::stated(10));
    row.count_behind(7, || 1_000, (1, 0), 1_000);
    row.completed(1_000, 1_001, None);
    assert_eq!(read(&row, 1_000, 7), (1, 0));

    row.record(1_000, SendSize::stated(10));
    assert_eq!(read(&row, 1_000, 7), (1, 0));

    row.record(1_001, SendSize::stated(10));
    assert_eq!(read(&row, 1_000, 7), (1, 1));
}

#[test]
fn a_read_of_a_row_that_counts_takes_no_lock_where_no_send_is_to_let_go() {
    let row = Arc::new(RankCredit::default());
    row.record(1_500, SendSize::stated(10));
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(500, 1_200, None);
    let _held = row.lanes[5].dispatches.lock();
    let (tx, rx) = mpsc::channel();
    let read_row = Arc::clone(&row);
    let reader = thread::spawn(move || {
        tx.send(read(&read_row, 1_000, 7)).expect("channel open");
    });
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(2)),
        Ok((1, 1)),
        "no lane lock taken"
    );
    drop(_held);
    reader.join().expect("reader finished");
}

#[test]
fn a_request_sent_ahead_of_its_rows_note_counts_nothing() {
    let row = RankCredit::behind(500);
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(500, 1_200, None);
    assert_eq!(read(&row, 1_000, 7).0, 0);
    row.completed(501, 1_200, None);
    assert_eq!(read(&row, 1_000, 7).0, 1);
}

#[test]
fn a_copy_of_a_row_takes_no_count_and_a_note_no_earlier_than_the_rows() {
    let row = RankCredit::behind(500);
    row.record(600, SendSize::stated(7));
    row.count_behind(7, || 700, (1, 0), 800);
    row.completed(600, 900, None);
    assert_eq!(read(&row, 700, 7), (1, 0));

    let copy = RankCredit::default();
    copy.hold(&row.held_sends());
    assert_eq!(read(&copy, 700, 7).0, 0);
    copy.count_behind(8, || 1_000, (1, 0), 1_100);
    copy.completed(700, 1_200, None);
    assert_eq!(read(&copy, 1_000, 8).0, 0);
    copy.completed(701, 1_200, None);
    assert_eq!(read(&copy, 1_000, 8).0, 1);
}

#[test]
fn the_count_stays_at_its_most() {
    let row = RankCredit::default();
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    for _ in 0..=DONE_MASK + 2 {
        row.completed(500, 1_200, None);
    }
    assert_eq!(read(&row, 1_000, 7).0, DONE_MASK as u32);
    assert_eq!(read(&row, 1_000, 8).0, 0);
}

#[test]
fn the_counts_words_stand_on_the_reads_line() {
    assert_eq!(size_of::<RankCredit>(), 640);
    let line = |offset| offset / 64;
    let oldest = line(std::mem::offset_of!(RankCredit, oldest_micros));
    assert_eq!(line(std::mem::offset_of!(RankCredit, release_from)), oldest);
    assert_eq!(line(std::mem::offset_of!(RankCredit, done)), oldest);
}

#[test]
fn a_release_that_lets_a_send_go_keeps_a_counting_row_read() {
    let row = RankCredit::default();
    row.record(900, SendSize::stated(10));
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(900, 1_200, None);
    assert_eq!(read(&row, 1_000, 7), (1, 0));
    assert!(row.reaches(1), "the count still calls for a read");
    row.count_behind(8, || 2_000, (1, 0), 2_100);
    assert!(!row.reaches(10_000));
}

#[test]
fn older_generation_count_behind_is_rejected_and_preserves_counts() {
    let row = RankCredit::default();
    row.count_behind(7, || 10_000, (2, 5_000), 10_100);
    row.completed(4_000, 10_500, None);
    assert_eq!(row.release_counting(5_000, 7, 5_000), 1);

    // An older generation (1 < 2) with 0 delay must not overwrite told_delay or through.
    row.count_behind(7, || 10_000, (1, 0), 10_100);
    assert_eq!(row.release_counting(5_000, 7, 5_000), 1);

    // Advancing to generation 3 with the same 5_000 delay fences out generation 2 too.
    row.count_behind(7, || 10_000, (3, 5_000), 10_100);
    row.count_behind(7, || 10_000, (2, 0), 10_100);
    assert_eq!(row.release_counting(5_000, 7, 5_000), 1);
}

#[test]
fn older_generation_advances_newer_publication_under_recorded_delay() {
    // Gen 2 stamps pub 7 with 5 ms delay; an older gen-1 caller with newer pub 8 advances pub 8
    // using gen 2's recorded 5 ms delay without overwriting told_delay or told_gen.
    let row = RankCredit::default();
    row.count_behind(7, || 10_000, (2, 5_000), 10_100);
    row.count_behind(8, || 20_000, (1, 0), 20_100);
    // Send at 18 ms passes gen 1's 0 ms delay but fails gen 2's 5 ms delay (through = 15 ms).
    row.completed(18_000, 20_500, None);
    assert_eq!(row.release_counting(15_000, 8, 5_000), 0);
    // Send at 14 ms qualifies under gen 2's 5 ms delay and survives gen 2's later tell for pub 8.
    row.completed(14_000, 20_500, None);
    assert_eq!(row.release_counting(15_000, 8, 5_000), 1);
    row.count_behind(8, || 20_000, (1, 0), 20_100);
    assert_eq!(row.release_counting(15_000, 8, 5_000), 1);
    row.count_behind(8, || 20_000, (2, 5_000), 20_100);
    assert_eq!(row.release_counting(15_000, 8, 5_000), 1);

    // Converse: gen 2 lowered delay to 0 ms, gen 1 arrives with 5 ms delay on newer pub 8.
    let row2 = RankCredit::default();
    row2.count_behind(7, || 10_000, (2, 0), 10_100);
    row2.count_behind(8, || 20_000, (1, 5_000), 20_100);
    row2.completed(18_000, 20_500, None);
    assert_eq!(row2.release_counting(20_000, 8, 0), 1);
    assert_eq!(row2.release_counting(15_000, 8, 5_000), 0);
    row2.count_behind(8, || 20_000, (2, 0), 20_100);
    assert_eq!(row2.release_counting(20_000, 8, 0), 1);
}

#[test]
fn older_generation_picks_its_delay_under_the_lane_locks() {
    let row = Arc::new(RankCredit::default());
    row.count_behind(6, || 5_000, (1, 0), 5_100);
    // Gen 2 stamps pub 7 at lock_lanes entry, after gen 1's sampled() and before locking lane 0.
    let hook_row = Arc::clone(&row);
    row.count_behind(
        8,
        || {
            assert!(
                row.lanes[0].dispatches.try_lock().is_some(),
                "lane locks must not be held while computing through"
            );
            on_next_lock_lanes_pause(move || {
                assert!(
                    hook_row.lanes[0].dispatches.try_lock().is_some(),
                    "lane locks must not be held before lock_lanes acquires them"
                );
                hook_row.count_behind(7, || 10_000, (2, 5_000), 10_100);
            });
            20_000
        },
        (1, 0),
        20_100,
    );
    row.completed(18_000, 20_500, None);
    assert_eq!(row.release_counting(15_000, 8, 5_000), 0);
    row.completed(14_000, 20_500, None);
    assert_eq!(row.release_counting(15_000, 8, 5_000), 1);
}

#[test]
fn an_older_publication_that_waited_for_the_locks_keeps_the_newer_count() {
    let row = Arc::new(RankCredit::default());
    row.count_behind(6, || 5_000, (1, 0), 5_100);
    let hook_row = Arc::clone(&row);
    row.count_behind(
        8,
        || {
            // Pub 9 is told, and an end counted behind it, after pub 8's unlocked check.
            on_next_lock_lanes_pause(move || {
                assert!(
                    hook_row.lanes[0].dispatches.try_lock().is_some(),
                    "lane locks must not be held before lock_lanes acquires them"
                );
                hook_row.count_behind(9, || 30_000, (1, 0), 30_100);
                hook_row.completed(24_000, 30_500, None);
            });
            20_000
        },
        (3, 5_000),
        20_100,
    );
    assert_eq!(row.release_counting(30_000, 9, 0), 1);
    // Pub 9 keeps its 30 ms cutoff: a send at 25 ms, after pub 8's 15 ms, still counts.
    row.completed(25_000, 30_600, None);
    assert_eq!(row.release_counting(30_000, 9, 0), 2);
    // The stale call leaves pub 9's 0 ms delay in place, so a 5 ms reader takes no count.
    assert_eq!(row.release_counting(30_000, 9, 5_000), 0);
    // Stale pub 8 also leaves told_gen at 1, so a gen-2 refresh of pub 9 resets the count.
    row.count_behind(9, || 25_000, (2, 5_000), 30_700);
    assert_eq!(row.release_counting(25_000, 9, 0), 0);
}

#[test]
fn lower_oldest_publishes_oldest_micros_before_release_from() {
    let row = Arc::new(RankCredit::default());
    let (entered_tx, entered_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let first_row = Arc::clone(&row);
    let first = thread::spawn(move || {
        take_lane(0);
        on_next_oldest_pause(move || {
            entered_tx.send(()).expect("main waiting");
            let _ = resume_rx.recv();
        });
        first_row.record(100, SendSize::stated(10));
    });

    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("first lane paused between oldest_micros and release_from");
    take_lane(1);
    row.record(200, SendSize::stated(10));
    assert!(
        row.reaches(200),
        "second lane's dispatch must not escape release"
    );
    assert!(row.release_from.load(Ordering::Acquire) <= 200);

    resume_tx.send(()).expect("resume first lane");
    first.join().expect("first lane finished");
    assert_eq!(row.sent_through(200).requests, 0);
}

#[test]
fn completed_with_publication_rejects_mismatched_publication() {
    let row = RankCredit::default();
    row.count_behind(7, || 1_000, (1, 0), 1_100);
    row.completed(500, 1_500, Some(6));
    row.completed(500, 1_500, Some(8));
    assert_eq!(
        read(&row, 1_000, 7).0,
        0,
        "mismatched publication must not increment done"
    );
    row.completed(500, 1_500, Some(7));
    assert_eq!(read(&row, 1_000, 7).0, 1);

    row.count_behind(8, || 2_000, (1, 0), 2_100);
    row.completed(500, 2_500, Some(7));
    assert_eq!(
        read(&row, 2_000, 8).0,
        0,
        "superseded publication must not credit newer publication"
    );
    row.completed(500, 2_500, Some(8));
    assert_eq!(read(&row, 2_000, 8).0, 1);
}
