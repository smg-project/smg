//! The clock, stored terms and accepted gateway floors bound each new take.

use std::{
    sync::atomic::AtomicU64,
    time::{SystemTime, UNIX_EPOCH},
};

use super::*;

#[test]
fn a_lone_start_must_pass_the_final_shared_term_even_before_a_gateway_connects() {
    let at = UNIX_EPOCH + TERMS_FROM + Duration::from_millis(100_000_999);
    for (last, allowed) in [
        (None, true),
        (Some("99999"), true),
        (Some("100000"), false),
        (Some("100001"), false),
        (Some("2147483647"), false),
        (Some("18446744073709551615"), false),
        (Some(""), false),
        (Some("-1"), false),
    ] {
        let term = start_term(at, last.map(Into::into));
        assert_eq!(term.ok(), allowed.then_some(100_000), "after {last:?}");
    }
}

#[test]
fn a_clock_past_the_last_term_or_before_the_date_refuses_the_start() {
    let last = UNIX_EPOCH + TERMS_FROM + Duration::from_secs(TERM_CEILING - 1);
    assert_eq!(
        start_term(last, None).expect("the last term"),
        TERM_CEILING - 1
    );
    let past = start_term(last + Duration::from_secs(1), None);
    assert!(
        matches!(past, Err(LeaseError::ClockPastLastTerm(term)) if term == TERM_CEILING),
        "{past:?}"
    );
    let before = start_term(UNIX_EPOCH + TERMS_FROM - Duration::from_secs(1), None);
    assert!(
        matches!(before, Err(LeaseError::ClockBeforeTerms)),
        "{before:?}"
    );
}

/// A wall clock a case sets, in milliseconds past the terms' date.
fn set_wall(
    millis: u64,
) -> (
    Arc<AtomicU64>,
    impl Fn() -> SystemTime + Send + Sync + 'static,
) {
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
fn a_lone_controller_waits_out_its_serving_second_even_after_a_slow_bind() -> Result<(), ElectError>
{
    let now = Instant::now();
    for (millis, term) in [(40_000, 40), (40_999, 40), (95_999, 95)] {
        let mut elector = Elector::alone("a", ElectionSettings::default())?;
        let (at, wall) = set_wall(millis);
        elector.starts_at(40, wall)?;
        let _ = elector.begin_serving()?;
        assert_eq!(elector.tick(now)?, TickOutcome::Waiting { term: 0 });
        let boundary = (term + 1) * 1_000;
        assert_eq!(
            elector.clock_wait(),
            Some((term, Duration::from_millis(boundary - millis)))
        );
        at.store(boundary, Ordering::Relaxed);
        assert_eq!(taken(elector.tick(now)?), Some(term));
    }
    let mut elector = Elector::alone("b", ElectionSettings::default())?;
    elector.starts_at(40, set_wall(TERM_CEILING * 1_000).1)?;
    assert!(matches!(
        elector.begin_serving(),
        Err(ElectError::Term(TERM_CEILING))
    ));
    Ok(())
}

#[test]
fn a_run_takes_a_term_only_once_the_clock_has_passed_its_second() -> Result<(), ElectError> {
    let now = Instant::now();
    let (at, wall) = set_wall(40_500);
    let mut elector = Elector::alone("c@host:1", ElectionSettings::default())?;
    elector.starts_at(40, wall)?;
    assert_eq!(taken(elector.tick(now)?), None, "second 40 has not passed");
    assert_eq!(elector.clock_wait(), Some((40, Duration::from_millis(500))));
    at.store(41_000, Ordering::Relaxed);
    assert_eq!(taken(elector.tick(now)?), Some(40));
    at.store(48_000, Ordering::Relaxed);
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

/// A standby's start term bounds only its own takes.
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
fn a_shared_take_reaches_the_clock_and_exceeds_the_record_and_floor() -> Result<(), ElectError> {
    let now = Instant::now();
    for (stored, seed, second, floor, expected) in [
        (0, 1_000, 1_000, None, 1_001),
        (1_000, 40, 40, None, 1_001),
        (1_000, 40, 40, Some(900), 1_001),
        (1_000, 1_001, 1_001, None, 1_001),
        (1_000, 100_000, 100_000, None, 100_000),
        (1_000, 1_000, 100_001, None, 100_001),
        ((1 << 24) - 1, 30_000_000, 30_000_000, None, 30_000_000),
        (1_000, 2_000, 900, Some(1_500), 2_000),
        (1_000, 2_000, 2_000, Some(2_000), 2_001),
        (1_000, 2_000, 2_000, Some(2_500), 2_501),
        (TERM_CEILING - 2, 40, 40, None, TERM_CEILING - 1),
    ] {
        let mut lease = MemoryLease::new();
        let released = LeaseRecord {
            term: stored,
            ..LeaseRecord::default()
        };
        assert_eq!(lease.write(None, &released)?, ConditionalWriteOutcome::Done);
        let mut successor = Elector::new(Box::new(lease), "b@host:2", ElectionSettings::default())?;
        successor.starts_at(seed, set_wall(second * 1_000).1)?;
        if floor.is_some() {
            successor.step_down(floor, now)?;
        }
        assert_eq!(
            successor.tick(now)?,
            TickOutcome::Acquired { term: expected },
            "record {stored}, seed {seed}, second {second}, floor {floor:?}"
        );
    }
    Ok(())
}

#[test]
fn a_fresh_candidate_cannot_repeat_a_take_lost_in_the_same_second() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let now = Instant::now() + Duration::from_secs(3_600);
    let lost = now + Duration::from_millis(1);
    for (second, empty) in [(100_000, false), (100_000, true), (TERM_CEILING - 1, true)] {
        let mut lease = MemoryLease::new();
        let released = LeaseRecord {
            term: 1_000,
            ..LeaseRecord::default()
        };
        lease.write(None, &released)?;
        let mut first = Elector::new(Box::new(lease.clone()), "a", settings)?;
        first.starts_at(second, set_wall(second * 1_000).1)?;
        assert_eq!(taken(first.tick(now)?), Some(second));
        assert_eq!(first.fence().leader_term(now), Some(second));
        lease.lose();
        if empty {
            lease.write(None, &LeaseRecord::default())?;
        }
        let mut fresh = Elector::new(Box::new(lease), "b", settings)?;
        fresh.starts_at(second, set_wall(second * 1_000 + 1).1)?;
        let step = fresh.tick(lost);
        if second == TERM_CEILING - 1 {
            assert!(matches!(step, Err(ElectError::Term(TERM_CEILING))));
        } else {
            assert_eq!(taken(step?), Some(second + 1), "empty {empty}");
            assert!(fresh.waits_to_lead());
            assert_eq!(
                taken(fresh.tick(lost + settings.renew_period)?),
                Some(second + 1)
            );
            let deadline = now + settings.renew_deadline;
            assert_eq!(first.fence().leader_term(deadline), Some(second));
            assert_eq!(fresh.fence().leader_term(deadline), None);
            let opens = lost + settings.renew_deadline;
            assert_eq!(first.fence().leader_term(opens), None);
            assert_eq!(fresh.fence().leader_term(opens), Some(second + 1));
        }
    }
    Ok(())
}

#[test]
fn a_standby_that_missed_a_take_refreshes_its_clock_after_a_reset() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let now = Instant::now() + Duration::from_secs(3_600);
    for (start, reset, second, expected) in [
        (1_000, None, 100_001, Ok(100_002)),
        (1_000, Some(("", 0)), 100_001, Ok(100_002)),
        (1_000, Some(("", 999)), 100_001, Ok(100_002)),
        (1_000, Some(("old", 999)), 100_001, Ok(100_002)),
        (1_000, Some(("b", 999)), 100_001, Ok(100_002)),
        (1_000, Some(("a", 1_000)), 100_001, Ok(100_001)),
        (1_000, Some(("old", 1_001)), 100_001, Ok(100_001)),
        (1_000, None, 900, Ok(1_001)),
        (100_002, None, 900, Ok(100_002)),
        (1_000, Some(("", 0)), TERM_CEILING - 1, Err(TERM_CEILING)),
    ] {
        let mut lease = MemoryLease::new();
        let mut first = Elector::new(Box::new(lease.clone()), "a", settings)?;
        first.step_down(Some(999), now)?;
        assert_eq!(taken(first.tick(now)?), Some(1_000));
        let prior = lease.read()?.expect("a held record");
        let mut late = Elector::new(Box::new(lease.clone()), "c", settings)?;
        late.starts_at(100_000, set_wall(100_000_000).1)?;
        assert!(matches!(late.tick(now)?, TickOutcome::Following { .. }));
        let observed = now + settings.renew_period;
        let (at, wall) = set_wall(start * 1_000);
        let mut standby = Elector::new(Box::new(lease.clone()), "b", settings)?;
        standby.starts_at(start, wall)?;
        assert!(matches!(
            standby.tick(observed)?,
            TickOutcome::Following { term: 1_000, .. }
        ));
        let takeover = now + settings.duration;
        assert_eq!(taken(late.tick(takeover)?), Some(100_000));

        lease.lose();
        let mut since = takeover;
        let mut waiting = TickOutcome::Gone { term: 1_000 };
        if let Some((holder, term)) = reset {
            let record = LeaseRecord {
                holder: holder.to_owned(),
                term,
                duration_ms: if holder.is_empty() {
                    0
                } else {
                    prior.duration_ms
                },
                ..prior.clone()
            };
            assert_eq!(lease.write(None, &record)?, ConditionalWriteOutcome::Done);
            if record == prior {
                since = observed;
            }
            if !holder.is_empty() {
                waiting = TickOutcome::Following {
                    holder: holder.to_owned(),
                    term,
                };
            }
        }
        assert_eq!(standby.tick(takeover)?, waiting);
        let expiry = since + settings.duration;
        at.store(second * 1_000, Ordering::Relaxed);
        assert_eq!(standby.tick(expiry - Duration::from_nanos(1))?, waiting);
        let recovered = match standby.tick(expiry) {
            Ok(outcome) => Ok(outcome),
            Err(ElectError::Term(term)) => Err(term),
            Err(error) => return Err(error),
        };
        assert_eq!(
            recovered,
            expected.map(|term| TickOutcome::Acquired { term }),
            "start {start}, reset {reset:?} at second {second}"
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
        term: u64::MAX,
        acquired_at_micros: 1,
        renewed_at_micros: 1,
        ..LeaseRecord::default()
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
