//! The term a controller process starts at: the clock's seconds, never a
//! term a start in an earlier second took, and above a floor a gateway says.

use std::{
    sync::atomic::AtomicU64,
    time::{SystemTime, UNIX_EPOCH},
};

use super::*;

/// A wall clock that reads `at` seconds past the terms' date, and moves
/// with the test's paused clock.
fn wall_at(at: Duration) -> impl Fn() -> SystemTime {
    let opened = tokio::time::Instant::now();
    move || UNIX_EPOCH + TERMS_FROM + at + opened.elapsed()
}

#[tokio::test(start_paused = true)]
async fn a_start_in_the_second_an_earlier_start_read_takes_a_higher_term() {
    let wall = wall_at(Duration::from_millis(12_300));
    let first = start_term(&wall).await.expect("a term");
    let second = start_term(&wall).await.expect("a term");
    assert_eq!((first, second), (12, 13));
    assert!(wall() >= UNIX_EPOCH + TERMS_FROM + Duration::from_secs(14));
}

#[tokio::test(start_paused = true)]
async fn a_start_waits_no_longer_than_into_the_next_second() {
    let opened = tokio::time::Instant::now();
    let term = start_term(wall_at(Duration::from_millis(7_250)))
        .await
        .expect("a term");
    assert_eq!((term, opened.elapsed()), (7, Duration::from_millis(750)));
}

#[tokio::test(start_paused = true)]
async fn a_clock_past_the_last_term_or_before_the_date_refuses_the_start() {
    let last = Duration::from_secs(TERM_CEILING - 1);
    assert_eq!(
        start_term(wall_at(last)).await.expect("the last term"),
        TERM_CEILING - 1
    );
    let past = start_term(wall_at(last + Duration::from_secs(1))).await;
    assert!(
        matches!(past, Err(LeaseError::ClockPastLastTerm(term)) if term == TERM_CEILING),
        "{past:?}"
    );
    let before = start_term(|| UNIX_EPOCH + TERMS_FROM - Duration::from_secs(1)).await;
    assert!(
        matches!(before, Err(LeaseError::ClockBeforeTerms)),
        "{before:?}"
    );
}

/// A wall clock a case sets, in milliseconds past the terms' date.
fn set_wall(millis: u64) -> (Arc<AtomicU64>, impl Fn() -> SystemTime + Send + 'static) {
    let at = Arc::new(AtomicU64::new(millis));
    let read = Arc::clone(&at);
    (at, move || {
        UNIX_EPOCH + TERMS_FROM + Duration::from_millis(read.load(Ordering::Relaxed))
    })
}

fn taken(outcome: TickOutcome) -> Option<u64> {
    match outcome {
        TickOutcome::Acquired { term } | TickOutcome::Renewed { term } => Some(term),
        _ => None,
    }
}

#[test]
fn a_run_takes_a_term_only_once_the_clock_has_passed_its_second() -> Result<(), ElectError> {
    let now = Instant::now();
    let (at, wall) = set_wall(40_500);
    let mut elector = Elector::alone("c@host:1", ElectionSettings::default())?;
    elector.starts_at(40, wall)?;
    assert_eq!(taken(elector.tick(now)?), None, "second 40 has not passed");
    at.store(41_000, Ordering::Relaxed);
    assert_eq!(taken(elector.tick(now)?), Some(40));
    // A floor moves the run above it, but not under a second still to come:
    // a restart in second 48 would read 48 again.
    elector.step_down(Some(47), now)?;
    at.store(48_999, Ordering::Relaxed);
    assert_eq!(taken(elector.tick(now)?), None, "second 48 has not passed");
    at.store(49_000, Ordering::Relaxed);
    assert_eq!(taken(elector.tick(now)?), Some(48));

    let (at, wall) = set_wall(49_000);
    let mut restarted = Elector::alone("c@host:1", ElectionSettings::default())?;
    restarted.starts_at(49, wall)?;
    assert_eq!(taken(restarted.tick(now)?), None);
    at.store(50_000, Ordering::Relaxed);
    assert_eq!(taken(restarted.tick(now)?), Some(49));
    Ok(())
}

#[test]
fn a_run_takes_its_start_term_and_one_above_a_higher_floor() -> Result<(), ElectError> {
    let now = Instant::now();
    for (floor, after_floor) in [(None, 40), (Some(39), 40), (Some(40), 40), (Some(90), 91)] {
        let mut elector = Elector::alone("c@host:1", ElectionSettings::default())?;
        elector.starts_at(40, set_wall(1_000_000).1)?;
        assert_eq!(taken(elector.tick(now)?), Some(40));
        if floor.is_some() {
            elector.step_down(floor, now)?;
        }
        assert_eq!(
            taken(elector.tick(now)?),
            Some(after_floor),
            "floor {floor:?}"
        );
    }
    let mut elector = Elector::alone("c@host:1", ElectionSettings::default())?;
    assert!(elector.starts_at(TERM_CEILING, set_wall(0).1).is_err());
    Ok(())
}

#[tokio::test]
async fn a_lone_retake_retries_at_the_next_second_even_with_a_minute_between_renewals() {
    let mut elector = Elector::alone("c@host:1", unhurried()).expect("valid settings");
    let millis = AtomicU64::new(41_997);
    elector
        .starts_at(40, move || {
            UNIX_EPOCH + TERMS_FROM + Duration::from_millis(millis.fetch_add(1, Ordering::Relaxed))
        })
        .expect("a start term");
    let (standing, mut seen) = watch::channel(ElectionObservation::default());
    let looping = looping_behind(
        elector,
        Arc::new(MemoryStore::new()),
        standing,
        vec![Word::StepDown(None)],
    );
    let led = seen.wait_for(|step| step.term == 41 && !step.holder.is_empty());
    let retaken = matches!(
        tokio::time::timeout(Duration::from_secs(10), led).await,
        Ok(Ok(_))
    );
    let (waits, lines) = looping.stopped_with("waiting for the clock");
    assert!(retaken, "{lines}");
    assert_eq!(waits, 1, "{lines}");
    assert!(lines.contains("next_term=41"), "{lines}");
}

/// A standby that starts long after the leader's take follows the leader
/// under its lower term: the start term bounds its own takes alone.
#[test]
fn a_standby_that_starts_later_follows_the_holder_under_its_lower_term() -> Result<(), ElectError> {
    let now = Instant::now();
    let lease = MemoryLease::new();
    let settings = ElectionSettings::default();
    let mut leader = Elector::new(Box::new(lease.clone()), "a@host:1", settings)?;
    assert_eq!(taken(leader.tick(now)?), Some(1));
    let mut standby = Elector::new(Box::new(lease), "b@host:2", settings)?;
    standby.starts_at(40, set_wall(1_000_000).1)?;
    let outcome = standby.tick(now)?;
    assert!(
        matches!(&outcome, TickOutcome::Following { holder, term: 1 } if holder == "a@host:1"),
        "{outcome:?}"
    );
    assert_eq!(standby.highest_term(), 1);
    Ok(())
}

#[test]
fn a_shared_take_uses_the_start_or_one_above_the_record_and_floor() -> Result<(), ElectError> {
    let now = Instant::now();
    for (stored, seed, floor, expected) in [
        (0, 1_000, None, 1_000),
        (1_000, 40, None, 1_001),
        (1_000, 40, Some(900), 1_001),
        (1_000, 1_001, None, 1_001),
        (1_000, 100_000, None, 100_000),
        ((1 << 24) - 1, 30_000_000, None, 30_000_000),
        (1_000, 2_000, Some(1_500), 2_000),
        (1_000, 2_000, Some(2_000), 2_001),
        (1_000, 2_000, Some(2_500), 2_501),
        (TERM_CEILING - 2, 40, None, TERM_CEILING - 1),
    ] {
        let mut lease = MemoryLease::new();
        let released = LeaseRecord {
            term: stored,
            ..LeaseRecord::default()
        };
        assert_eq!(lease.write(None, &released)?, ConditionalWriteOutcome::Done);
        let mut successor = Elector::new(Box::new(lease), "b@host:2", ElectionSettings::default())?;
        successor.starts_at(seed, set_wall(seed * 1_000).1)?;
        if floor.is_some() {
            successor.step_down(floor, now)?;
        }
        assert_eq!(
            successor.tick(now)?,
            TickOutcome::Acquired { term: expected },
            "record {stored}, seed {seed}, floor {floor:?}"
        );
    }
    Ok(())
}

#[test]
fn a_lone_elector_rejects_the_ceiling_before_waiting_for_the_clock() -> Result<(), ElectError> {
    let now = Instant::now();
    let last = TERM_CEILING - 1;
    let waiting = TickOutcome::Waiting { term: last - 1 };
    let acquired = TickOutcome::Acquired { term: last };
    for (start, second, expected) in [
        (last - 1, last, Ok(waiting)),
        (last - 1, TERM_CEILING, Ok(acquired)),
        (last, TERM_CEILING, Err(TERM_CEILING)),
    ] {
        let mut elector = Elector::alone("c@host:1", ElectionSettings::default())?;
        elector.starts_at(start, set_wall(second * 1_000).1)?;
        assert_eq!(elector.tick(now)?, TickOutcome::Acquired { term: start });
        assert!(elector.step_down(None, now)?);
        let retake = match elector.tick(now) {
            Ok(outcome) => Ok(outcome),
            Err(ElectError::Term(term)) => Err(term),
            Err(error) => return Err(error),
        };
        assert_eq!(retake, expected, "after term {start} in second {second}");
    }
    Ok(())
}

#[test]
fn a_shared_record_past_the_ceiling_is_refused_even_with_a_clock_seed() -> Result<(), ElectError> {
    let mut lease = MemoryLease::new();
    let free = LeaseRecord {
        holder: String::new(),
        term: u64::MAX,
        acquired_at_micros: 1,
        renewed_at_micros: 1,
        duration_ms: 0,
    };
    assert_eq!(
        lease.write(None, &free).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut elector = Elector::new(Box::new(lease), "b@host:2", ElectionSettings::default())?;
    elector.starts_at(40, set_wall(41_000).1)?;
    let refused = elector
        .tick(Instant::now())
        .expect_err("no term is left to take");
    assert!(matches!(refused, ElectError::Term(u64::MAX)), "{refused}");
    Ok(())
}
