//! A standby logs a read that fails once for each state of the file: its identity and the
//! error. What a leader tells stays the door's, once under each lead.

use std::sync::atomic::{AtomicUsize, Ordering};

use tracing::Level;

use super::{
    shared_lease::{bed_under, follow, standby},
    *,
};
use crate::{document::operator::test_support::Logged, tests::logs::subscribe};

const NO_PERMISSION: &str = "Permission denied (os error 13)";

/// This thread's lines from the debug level up, kept while the second value lives.
pub(super) fn debug_lines() -> (Logged, impl Sized) {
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

/// The warnings of a standby whose file `refusal` tells, and the door's word on the file.
pub(super) fn faulted(bed: &Bed, lines: &Logged, refusal: &str) -> (usize, bool) {
    let text = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    let warned = |line: &&str| line.contains(" WARN ") && line.contains(refusal);
    let warned = text.lines().filter(warned).count();
    (warned, bed.generations.file_faulted())
}

#[test]
fn a_standby_warns_once_of_each_broken_state_of_its_file_until_it_passes() {
    const NOT_READ: &str = "policy spec file not read on a standby";
    const NOT_RUN: &str = "policy spec file does not run on a standby";
    let (bed, mut file, _elector) = standby(LEAST_LOAD.as_bytes());
    let (lines, _kept) = debug_lines();
    assert!(!bed.generations.file_faulted(), "the start's file passed");
    let settles = |file: &mut SpecFile| {
        assert_eq!(file.poll(), Look::Settling);
        assert_eq!(file.poll(), Look::Shown);
        assert_eq!((file.poll(), file.poll()), (Look::Same, Look::Same));
    };

    fs::remove_file(&bed.path).expect("the file goes");
    settles(&mut file);
    assert_eq!(faulted(&bed, &lines, NOT_READ), (1, true));
    replace(&bed.path, RANDOM.as_bytes());
    settles(&mut file);
    assert_eq!(faulted(&bed, &lines, NOT_READ), (1, false), "put right");

    let unknown = LEAST_LOAD.replace("[healthy]", "[nowhere]");
    let broken = [
        &b"{ no policy"[..],
        b"{ no policy at all",
        unknown.as_bytes(),
    ];
    for (nth, broken) in broken.into_iter().enumerate() {
        replace(&bed.path, broken);
        settles(&mut file);
        assert_eq!(faulted(&bed, &lines, NOT_RUN), (nth + 1, true));
    }
    replace(&bed.path, LEAST_LOAD.as_bytes());
    settles(&mut file);
    assert_eq!(faulted(&bed, &lines, NOT_RUN), (3, false), "put right");
    assert_eq!(faulted(&bed, &lines, NOT_READ).0, 1);
    assert_eq!(fails(&mut file, NO_DESCRIPTOR), Look::Settling);
    fails_twice(&mut file, NO_DESCRIPTOR);
    let unchanged = faulted(&bed, &lines, NO_DESCRIPTOR);
    assert_eq!(unchanged, (1, false), "it passed, and is the same file");

    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(fails(&mut file, NO_PERMISSION), Look::Settling);
    fails_twice(&mut file, NO_PERMISSION);
    assert_eq!(faulted(&bed, &lines, NO_PERMISSION), (1, true));

    follow(&bed, &[RANDOM]);
    replace(&bed.path, &with_line(LEAST_LOAD, 1));
    settles(&mut file);
    let of_its_line = faulted(&bed, &lines, NOT_RUN);
    assert_eq!(of_its_line, (3, false), "refused for its line alone");
    assert_eq!(bed.rejected(), 0, "a standby refuses nothing");
}

#[test]
fn a_file_that_broke_under_a_lead_is_still_told_behind_it() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    elector.tick(Instant::now()).expect("a take");
    replace(&bed.path, b"{ no policy");
    assert_eq!(file.poll(), Look::Settling);
    assert!(matches!(file.poll(), Look::Read(Err(_))));
    assert!(bed.generations.file_faulted());
    assert!(elector.release().expect("a release"), "it held the lease");
    assert_eq!(file.poll(), Look::Same);
    assert!(bed.generations.file_faulted(), "the file is as it was");
}

#[test]
fn a_file_that_moves_at_each_look_is_told_until_it_rests() {
    const MOVES: &str = "policy spec file moves at each look of a standby";
    for leads in [false, true] {
        let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
        let (lines, _kept) = debug_lines();
        if leads {
            elector.tick(Instant::now()).expect("a take");
            assert_eq!(file.poll(), Look::Same);
        }
        let mut writes = 0;
        for _ in 0..2 * RESTLESS_LOOKS {
            let _ = file.poll_looking(|path| {
                writes += 1;
                let grown = format!("{RANDOM}#{}\n", "x".repeat(writes));
                fs::write(path, grown).expect("the file");
                look(path)
            });
        }
        let warned = usize::from(!leads);
        assert_eq!(faulted(&bed, &lines, MOVES), (warned, true), "{leads}");
        assert_eq!(bed.rejected(), u64::from(leads));

        let rested = file.poll();
        assert!(
            matches!(rested, Look::Shown | Look::Read(Ok(_))),
            "{rested:?}"
        );
        assert!(!bed.generations.file_faulted(), "{leads}");
    }
}

/// A look that finds another state each time, with the file left as it is.
fn moved(file: &mut SpecFile) -> Look {
    static MOVES: AtomicUsize = AtomicUsize::new(0);
    file.poll_looking(|_| {
        let nth = MOVES.fetch_add(1, Ordering::Relaxed);
        Seen::Unreadable(format!("moved {nth}"))
    })
}

#[test]
fn a_file_that_rests_as_it_was_ends_the_fault_and_is_not_applied_at_a_take() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    for _ in 0..RESTLESS_LOOKS {
        assert_eq!(moved(&mut file), Look::Settling);
    }
    assert!(bed.generations.file_faulted(), "it moved at each look");
    assert_eq!(file.poll(), Look::Same);
    assert!(!bed.generations.file_faulted(), "at rest, as it passed");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same, "an older document of its leader's");
    assert_eq!((bed.generation(), bed.rejected()), (2, 0));
}

#[test]
fn a_lead_lost_one_look_short_still_tells_a_file_that_moves() {
    const MOVES: &str = "policy spec file moves at each look of a standby";
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    let (lines, _kept) = debug_lines();
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same);
    for _ in 1..RESTLESS_LOOKS {
        assert_eq!(moved(&mut file), Look::Settling);
    }
    assert_eq!(faulted(&bed, &lines, MOVES), (0, true), "a leader rejects");
    assert!(elector.release().expect("a release"), "it held the lease");
    for _ in 0..RESTLESS_LOOKS {
        assert_eq!(moved(&mut file), Look::Settling);
    }
    assert_eq!(faulted(&bed, &lines, MOVES), (1, true));
    assert_eq!(bed.rejected(), 0);
}

#[test]
fn a_standby_warns_again_of_a_file_that_moves_again_after_it_rested() {
    const MOVES: &str = "policy spec file moves at each look of a standby";
    let (bed, mut file, _elector) = standby(LEAST_LOAD.as_bytes());
    let (lines, _kept) = debug_lines();
    for run in 1..=2 {
        for _ in 0..RESTLESS_LOOKS {
            assert_eq!(moved(&mut file), Look::Settling);
        }
        assert_eq!(faulted(&bed, &lines, MOVES), (run, true), "run {run}");
        assert_eq!(file.poll(), Look::Same, "at rest, as it was");
        assert!(!bed.generations.file_faulted());
    }
}
