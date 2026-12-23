//! A standby logs a read that fails once for each state of the file: its identity and the
//! error. What a leader tells stays the door's, once under each lead.

use tracing::Level;

use super::{
    shared_lease::{bed_under, standby},
    *,
};
use crate::{document::operator::test_support::Logged, tests::logs::subscribe};

const NO_PERMISSION: &str = "Permission denied (os error 13)";

/// This thread's lines from the debug level up, kept while the second value lives.
fn debug_lines() -> (Logged, impl Sized) {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::DEBUG)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    (lines, subscribe(subscriber))
}

/// The standby's lines of a read that failed with `error`.
fn said(lines: &Logged, error: &str) -> usize {
    let text = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    let standbys = |line: &&str| line.contains("not read on a standby") && line.contains(error);
    text.lines().filter(standbys).count()
}

fn fails(file: &mut SpecFile, error: &'static str) -> Look {
    file.poll_reading(look, failing(error))
}

/// Two looks at a file that stood, each with a read that fails with `error`.
fn fails_twice(file: &mut SpecFile, error: &'static str) {
    for _ in 0..2 {
        assert_eq!(fails(file, error), unread(error));
    }
}

#[test]
fn a_standby_logs_a_read_that_keeps_failing_once() {
    let (_bed, mut file, _elector) = standby(LEAST_LOAD.as_bytes());
    let (lines, _kept) = debug_lines();
    let reads = Cell::new(0);
    let read = |_: &Identity| {
        reads.set(reads.get() + 1);
        Some(Err(SpecRejected::Unreadable(NO_DESCRIPTOR.to_owned())))
    };
    assert_eq!(file.poll_reading(look, read), Look::Settling);
    for _ in 0..3 {
        assert_eq!(file.poll_reading(look, read), unread(NO_DESCRIPTOR));
    }
    assert_eq!(said(&lines, NO_DESCRIPTOR), 1, "one state, one line");
    assert_eq!(reads.get(), 4, "each look tries the read");
}

#[test]
fn a_standby_logs_each_new_state_of_a_failed_read_once() {
    let (bed, mut file, _elector) = standby(LEAST_LOAD.as_bytes());
    let (lines, _kept) = debug_lines();
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), Look::Settling);
    fails_twice(&mut file, NO_DESCRIPTOR);
    fails_twice(&mut file, NO_PERMISSION);
    assert_eq!(
        (said(&lines, NO_DESCRIPTOR), said(&lines, NO_PERMISSION)),
        (1, 1),
        "another error"
    );

    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(fails(&mut file, NO_PERMISSION), Look::Settling);
    fails_twice(&mut file, NO_PERMISSION);
    assert_eq!(said(&lines, NO_PERMISSION), 2, "another file");

    assert_eq!(file.poll(), Look::Settling, "a read that works");
    fails_twice(&mut file, NO_PERMISSION);
    assert_eq!(said(&lines, NO_PERMISSION), 3, "a read that worked");
}

#[test]
fn a_standby_that_logged_a_failed_read_tells_it_once_under_its_lead() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    let (lines, _kept) = debug_lines();
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), Look::Settling);
    fails_twice(&mut file, NO_DESCRIPTOR);
    assert_eq!((said(&lines, NO_DESCRIPTOR), bed.rejected()), (1, 0));
    elector.tick(Instant::now()).expect("a take");
    fails_twice(&mut file, NO_DESCRIPTOR);
    assert_eq!((said(&lines, NO_DESCRIPTOR), bed.rejected()), (1, 1));
}

#[test]
fn a_leader_that_steps_down_logs_its_failed_read_once_each_time() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    let (lines, _kept) = debug_lines();
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), Look::Settling);
    for (told, logged) in (1..=2).zip(1..) {
        fails_twice(&mut file, NO_DESCRIPTOR);
        assert_eq!(bed.rejected(), told, "once under each lead");
        assert!(elector.release().expect("a release"), "it held the lease");
        fails_twice(&mut file, NO_DESCRIPTOR);
        assert_eq!(said(&lines, NO_DESCRIPTOR), logged, "once each time");
        elector.tick(Instant::now()).expect("a take again");
    }
}

/// A late renewal closes the lead and the next one opens it again in the same term. The
/// standby's look in between leaves what the lead told: the door counts the state once.
#[test]
fn a_lead_that_opens_again_in_its_term_tells_a_failed_read_once() {
    let deadline = Duration::from_secs(30);
    let mut elector = election_under(deadline);
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file = bed.start();
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    let (lines, _kept) = debug_lines();
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), Look::Settling);
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), unread(NO_DESCRIPTOR));

    let late = Instant::now()
        .checked_sub(2 * deadline)
        .expect("a host that is up for a minute");
    let renewed = elector.tick(late);
    assert!(matches!(renewed, Ok(TickOutcome::Renewed { .. })));
    assert!(!bed.generations.source_writes(), "past its deadline");
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), unread(NO_DESCRIPTOR));
    let renewed = elector.tick(Instant::now());
    assert!(matches!(renewed, Ok(TickOutcome::Renewed { .. })));
    assert!(bed.generations.source_writes(), "it leads again");
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), unread(NO_DESCRIPTOR));
    assert_eq!(
        (said(&lines, NO_DESCRIPTOR), bed.rejected()),
        (1, 1),
        "one line, one count"
    );
    assert_eq!(bed.generations.takes(), 1, "no take since the first");

    let renewed = elector.tick(late);
    assert!(matches!(renewed, Ok(TickOutcome::Renewed { .. })));
    assert!(!bed.generations.source_writes(), "past its deadline again");
    fails_twice(&mut file, NO_DESCRIPTOR);
    assert_eq!(
        (said(&lines, NO_DESCRIPTOR), bed.rejected()),
        (2, 1),
        "a line for each closed window, one count"
    );
    assert_eq!(bed.generations.takes(), 1, "still the first take");
}
