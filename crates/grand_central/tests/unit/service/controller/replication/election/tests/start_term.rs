//! The clock, stored terms and accepted gateway floors bound each new take.

use std::{
    fs,
    sync::atomic::AtomicU64,
    time::{SystemTime, UNIX_EPOCH},
};

use super::*;
use crate::service::elector::FileLease;

#[test]
fn every_start_must_pass_the_saved_term_even_before_a_gateway_connects() {
    use crate::service::controller::config::tests::valid;

    let at = UNIX_EPOCH + TERMS_FROM + Duration::from_millis(100_000_999);
    for (last, alone, shared) in [
        (None, Some(100_000), Some(100_000)),
        (Some(99_999), Some(100_000), Some(100_000)),
        (Some(100_000), None, Some(100_001)),
        (Some(100_001), None, Some(100_002)),
        (Some(TERM_CEILING - 2), None, Some(TERM_CEILING - 1)),
        (Some(TERM_CEILING - 1), None, None),
        (Some(TERM_CEILING), None, None),
        (Some(u64::MAX), None, None),
    ] {
        for (lease, expected) in [
            (LeasePlace::Process, alone),
            (LeasePlace::File("lease".into()), shared),
            #[cfg(feature = "kubernetes")]
            (
                LeasePlace::Kubernetes {
                    namespace: None,
                    name: "lease".into(),
                },
                shared,
            ),
        ] {
            let mut config = valid();
            config.election.lease = lease;
            config.election.last_shared_term = last;
            assert_eq!(
                config.validate().is_ok(),
                shared.is_some(),
                "a successor must fit before bind, regardless of the clock or lease: {last:?}"
            );
            assert_eq!(
                start_term(at, &config.election).ok(),
                expected,
                "{} after {last:?}",
                config.election.lease
            );
        }
    }
}

#[test]
fn a_clock_past_the_last_term_or_before_the_date_refuses_the_start() {
    let config = ElectionConfig::default();
    let last = UNIX_EPOCH + TERMS_FROM + Duration::from_secs(TERM_CEILING - 1);
    assert_eq!(
        start_term(last, &config).expect("the last term"),
        TERM_CEILING - 1
    );
    let past = start_term(last + Duration::from_secs(1), &config);
    assert!(
        matches!(past, Err(LeaseError::ClockPastLastTerm(term)) if term == TERM_CEILING),
        "{past:?}"
    );
    let before = start_term(UNIX_EPOCH + TERMS_FROM - Duration::from_secs(1), &config);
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

/// Only an elector alone waits for its clock. A shared take leads as its
/// record allows, also above its clock's second.
#[test]
fn only_an_elector_alone_waits_for_its_clock() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let now = Instant::now() + Duration::from_secs(3_600);
    let second = 100_000;
    for (alone, stored, held, term) in [
        (true, 0, false, second),
        (false, second - 1, false, second),
        (false, second, false, second + 1),
        (false, second + 59, false, second + 60),
        (false, second + 59, true, second + 60),
    ] {
        let mut lease = MemoryLease::new();
        let record = LeaseRecord {
            holder: if held { "a".to_owned() } else { String::new() },
            term: stored,
            acquired_at_micros: 1,
            renewed_at_micros: 1,
            duration_ms: if held { 3_000 } else { 0 },
            ..LeaseRecord::default()
        };
        lease.write(None, &record)?;
        let mut elector = if alone {
            Elector::alone("b", settings)?
        } else {
            Elector::new(Box::new(lease), "b", settings)?
        };
        elector.starts_at(second, set_wall(second * 1_000).1)?;
        let mut at = now;
        if held {
            assert!(matches!(elector.tick(at)?, TickOutcome::Following { .. }));
            at += settings.duration;
        }
        let step = elector.tick(at)?;
        let (expected, wait) = if alone {
            let left = Duration::from_secs(1);
            (TickOutcome::Waiting { term: 0 }, Some((term, left)))
        } else {
            (TickOutcome::Acquired { term }, None)
        };
        let case = format!("alone {alone}, record {stored}, held {held}");
        assert_eq!(step, expected, "{case}");
        assert_eq!(elector.clock_wait(), wait, "{case}");
        let leads = (!alone).then_some(term);
        assert_eq!(elector.fence().leader_term(at), leads, "{case}");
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
        let (at, wall) = set_wall(second * 1_000 + 1);
        fresh.starts_at(second, wall)?;
        let step = fresh.tick(lost);
        if second == TERM_CEILING - 1 {
            assert!(matches!(step, Err(ElectError::Term(TERM_CEILING))));
        } else {
            assert_eq!(taken(step?), Some(second + 1), "empty {empty}");
            assert!(fresh.waits_to_lead());
            at.store((second + 1) * 1_000, Ordering::Relaxed);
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

#[tokio::test]
async fn restoring_a_release_cannot_repeat_an_issued_id() -> Result<(), LeaseError> {
    use crate::{service::controller::gateways::tests::lease, store::GatewayId, tracking::LeaseId};

    let dir = tempfile::tempdir().expect("a lease directory");
    let path = dir.path().join("lease");
    let config = ElectionConfig {
        lease: LeasePlace::File(path.clone()),
        ..ElectionConfig::default()
    };
    let mut file = FileLease::new(path);
    let now = Instant::now() + Duration::from_secs(3_600);
    let released = LeaseRecord {
        term: 40,
        ..LeaseRecord::default()
    };
    for (start, millis, floor, expected) in [
        (99, 100_000, None, 100),
        (100, 100_500, None, 101),
        (99, 101_100, None, 102),
        (99, 101_200, Some(159), 160),
        (101, 101_300, None, 161),
    ] {
        let current = file.read()?;
        assert_eq!(
            file.write(current.as_ref(), &released)?,
            ConditionalWriteOutcome::Done
        );
        let mut candidate = elector(&config, "replica".to_owned()).await?;
        candidate.starts_at(start, set_wall(millis).1)?;
        if floor.is_some() {
            candidate.step_down(floor, now)?;
        }
        let store = MemoryStore::new();
        let step = candidate.tick_taking(now, |term, synced| {
            super::super::taken(&store, term, synced)
        })?;
        assert_eq!(taken(step), Some(expected), "start {start}, at {millis} ms");
        assert_eq!(candidate.waits_to_lead(), expected > 100);
        let opens = now + config.settings.renew_deadline;
        assert_eq!(
            candidate.tick(opens)?,
            TickOutcome::Renewed { term: expected }
        );
        let mut request = lease(GatewayId(1), 1, opens);
        request.term = candidate.fence().leader_term(opens).expect("the leader");
        let id = store.issue_decided(request, |_| {}).expect("a lease").id;
        assert_eq!(id, LeaseId(expected << LeaseId::MINTED_UNDER | 1));
    }
    Ok(())
}

#[tokio::test]
async fn an_unreadable_or_exhausted_term_file_never_opens_the_fence() -> Result<(), LeaseError> {
    let dir = tempfile::tempdir().expect("a lease directory");
    let config = ElectionConfig {
        lease: LeasePlace::File(dir.path().join("lease")),
        ..ElectionConfig::default()
    };
    let last = LeaseRecord {
        term: TERM_CEILING - 1,
        ..LeaseRecord::default()
    };
    let foreign = LeaseRecord {
        term: 80,
        holder: "another lease".to_owned(),
        ..LeaseRecord::default()
    };
    for (contents, exhausted) in [
        (b"bad".to_vec(), false),
        (Vec::new(), false),
        (
            serde_json::to_vec(&foreign).expect("a different lease"),
            false,
        ),
        (serde_json::to_vec(&last).expect("a term record"), true),
    ] {
        fs::write(dir.path().join("lease.term"), contents).expect("a saved term");
        let mut candidate = elector(&config, "replica".to_owned()).await?;
        candidate.starts_at(99, set_wall(100_000).1)?;
        let error = candidate
            .tick(Instant::now())
            .expect_err("no safe term to issue");
        assert!(
            matches!(
                (exhausted, &error),
                (false, ElectError::Malformed { .. }) | (true, ElectError::Term(TERM_CEILING))
            ),
            "{error}"
        );
        assert!(!candidate.is_holder());
        assert!(!dir.path().join("lease").exists());
    }
    Ok(())
}

fn one_step(candidate: &mut Elector, store: &Arc<MemoryStore>) -> ElectionObservation {
    let (standing, _) = watch::channel(ElectionObservation::default());
    let (stop, words) = mpsc::channel();
    stop.send(Word::Stop).expect("stop after the first look");
    let failed = StepFailures::default();
    run_loop(candidate, store, &standing, &words, &failed)
}

#[test]
fn a_bad_term_never_reaches_a_gateway_and_repair_needs_no_restart() -> Result<(), ElectError> {
    for (name, holder, term) in [
        ("lease.term", "", TERM_CEILING),
        ("lease.term", "", u64::MAX),
        ("lease.term", "", 0),
        ("lease", "", TERM_CEILING),
        ("lease", "other", u64::MAX),
    ] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let mut file = FileLease::new(dir.path().join(name));
        let bad = LeaseRecord {
            term,
            holder: holder.to_owned(),
            duration_ms: if holder.is_empty() { 0 } else { 3_000 },
            ..LeaseRecord::default()
        };
        assert_eq!(file.write(None, &bad)?, ConditionalWriteOutcome::Done);
        let mut candidate = Elector::on_file(
            FileLease::new(dir.path().join("lease")),
            "replica".to_owned(),
            unhurried(),
        )?;
        candidate.starts_at(99, set_wall(100_000).1)?;
        let store = Arc::new(MemoryStore::new());
        assert_eq!(
            one_step(&mut candidate, &store),
            ElectionObservation::default(),
            "{name} at {term}"
        );
        assert_eq!(store.term(), 0);
        let repaired = LeaseRecord {
            term: 120,
            ..LeaseRecord::default()
        };
        assert_eq!(
            file.write(Some(&bad), &repaired)?,
            ConditionalWriteOutcome::Done
        );
        let seen = one_step(&mut candidate, &store);
        assert!(seen.looked);
        assert_eq!((seen.term, store.term()), (121, 121));
    }
    Ok(())
}

#[test]
fn a_take_retries_its_unsaved_term_without_following_itself() -> Result<(), ElectError> {
    let dir = tempfile::tempdir().expect("a lease directory");
    let term_tmp = dir.path().join("lease.term.tmp");
    let lease_tmp = dir.path().join("lease.tmp");
    let mut candidate = Elector::on_file(
        FileLease::new(dir.path().join("lease")),
        "replica".to_owned(),
        unhurried(),
    )?;
    candidate.starts_at(99, set_wall(100_000).1)?;
    let store = Arc::new(MemoryStore::new());
    for blocked in [&term_tmp, &term_tmp, &lease_tmp, &lease_tmp, &term_tmp] {
        fs::create_dir(blocked).expect("block the write before rename");
        let seen = one_step(&mut candidate, &store);
        fs::remove_dir(blocked).expect("allow the next write");
        assert!(!lease_tmp.exists(), "a failed save left a staged renewal");
        assert_eq!(seen.term, 101, "the election write landed");
        assert!(
            !seen.looked && seen.holder.is_empty(),
            "{blocked:?} gave {seen:?}"
        );
        assert_eq!((store.term(), candidate.fence().term()), (0, 0));
        assert!(!candidate.is_holder());
    }
    let seen = one_step(&mut candidate, &store);
    assert!(seen.looked && candidate.is_holder(), "{seen:?}");
    assert_eq!((seen.term, store.term()), (101, 101));
    let mut saved = FileLease::new(dir.path().join("lease.term"));
    assert_eq!(saved.read()?.expect("a durable term").term, 101);
    assert!(candidate.waits_to_lead(), "the original take owed a wait");
    Ok(())
}

#[test]
fn a_restored_holder_cannot_renew_over_a_newer_saved_term() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let start = Instant::now() + Duration::from_secs(3_600);
    let now = start + settings.renew_deadline;
    for replaced in [false, true] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let mut file = FileLease::new(&path);
        let mut first = Elector::on_file(FileLease::new(&path), "a".to_owned(), settings)?;
        let mut next = Elector::on_file(FileLease::new(&path), "b".to_owned(), settings)?;
        assert_eq!(taken(first.tick(start)?), Some(1));
        assert_eq!(taken(first.tick(now)?), Some(1));
        assert_eq!(first.fence().leader_term(now), Some(1));
        let snapshot = file.read()?.expect("the first holder");
        assert!(matches!(
            next.tick(now)?,
            TickOutcome::Following { term: 1, .. }
        ));
        let later = now + settings.duration;
        if replaced {
            assert_eq!(taken(next.tick(later)?), Some(2));
            let held = file.read()?.expect("the second holder");
            assert_eq!(
                file.write(Some(&held), &snapshot)?,
                ConditionalWriteOutcome::Done
            );
        }
        assert_eq!(first.fence().leader_term(later), None);
        let step = first.tick(later)?;
        if replaced {
            assert!(
                matches!(step, TickOutcome::Lost { term: 1, .. }),
                "{step:?}"
            );
            assert!(!first.is_holder());
            assert_eq!(first.highest_term(), 2);
            assert_eq!(file.read()?, Some(snapshot), "no stale renewal");
            assert_eq!(first.fence().leader_term(later), None);
            assert_eq!(next.fence().leader_term(later), Some(2));
        } else {
            assert_eq!(step, TickOutcome::Renewed { term: 1 });
            assert_eq!(first.fence().leader_term(later), Some(1));
        }
    }
    Ok(())
}

#[test]
fn a_raised_release_only_proves_the_original_holder_stopped() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let start = Instant::now() + Duration::from_secs(3_600);
    let takeover = start + settings.duration;
    for (stale, floor, legacy) in [
        (true, 2, false),
        (true, 7, false),
        (true, 7, true),
        (false, 7, false),
    ] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let candidate =
            |name: &str| Elector::on_file(FileLease::new(&path), name.to_owned(), settings);
        let mut first = candidate("a")?;
        let mut second = candidate("b")?;
        let mut file = FileLease::new(&path);
        assert_eq!(taken(first.tick(start)?), Some(1));
        let old = file.read()?.expect("the first take");
        assert!(matches!(second.tick(start)?, TickOutcome::Following { .. }));
        assert_eq!(taken(second.tick(takeover)?), Some(2));
        let later = takeover + Duration::from_millis(1);
        if stale {
            let current = file.read()?.expect("the second take");
            assert_eq!(
                file.write(Some(&current), &old)?,
                ConditionalWriteOutcome::Done
            );
            assert!(first.step_down(Some(floor), later)?);
        } else {
            assert!(second.step_down(Some(floor), later)?);
        }
        if legacy {
            let released = file.read()?.expect("the raised release");
            let mut anonymous = released.clone();
            anonymous.released_by = None;
            assert_eq!(
                file.write(Some(&released), &anonymous)?,
                ConditionalWriteOutcome::Done
            );
        }
        let mut fresh = candidate("c")?;
        assert_eq!(taken(fresh.tick(later)?), Some(floor + 1));
        assert_eq!(fresh.waits_to_lead(), stale, "floor {floor}");
        let end = takeover + settings.renew_deadline;
        assert_eq!(second.fence().leader_term(end), stale.then_some(2));
        assert_eq!(
            fresh.fence().leader_term(end),
            (!stale).then_some(floor + 1)
        );
    }
    Ok(())
}

#[test]
fn a_startup_clock_wait_longer_than_one_second_warns_once() -> Result<(), ElectError> {
    use super::super::{report, Streak};
    use crate::tests::logs::CapturedLogs;

    for (alone, first, later, warned) in [
        (true, 1, 1, 0),
        (true, 1_000, 1_000, 0),
        (true, 1_001, 1_001, 1),
        (true, 3_601_000, 3_601_000, 1),
        (false, 1_001, 1_001, 0),
        (false, 1, 3_600_000, 0),
    ] {
        let logs = CapturedLogs::start();
        let mut elector = if alone {
            Elector::alone("a", unhurried())?
        } else {
            let mut lease = MemoryLease::new();
            let release = LeaseRecord {
                term: 9_999,
                ..LeaseRecord::default()
            };
            lease.write(None, &release)?;
            Elector::new(Box::new(lease), "a", unhurried())?
        };
        let boundary = if alone { 10_001_000 } else { 10_000_000 };
        let (at, wall) = set_wall(boundary - first);
        elector.starts_at(10_000, wall)?;
        let _ = elector.begin_serving()?;
        let mut streak = Streak::default();
        let mut following = String::new();
        let mut leading = false;
        let store = MemoryStore::new();
        for wait in [first, later, 1, later] {
            at.store(boundary - wait, Ordering::Relaxed);
            let step = elector.tick(Instant::now())?;
            if alone {
                assert_eq!(step, TickOutcome::Waiting { term: 0 });
            } else {
                assert!(elector.is_holder());
            }
            at.store(boundary, Ordering::Relaxed);
            assert_eq!(
                report(
                    &elector,
                    &step,
                    &store,
                    &mut following,
                    &mut streak,
                    &mut leading
                ),
                None
            );
        }
        let lines = logs.text();
        assert!(!lines.contains("past the renew deadline"), "{lines}");
        assert_eq!(
            lines.matches("waiting for the clock").count(),
            warned,
            "{lines}"
        );
        if warned > 0 {
            assert!(lines.contains("next_term=10000"), "{lines}");
        }
    }
    Ok(())
}

#[test]
fn a_standbys_future_term_warns_once_per_new_high() -> Result<(), ElectError> {
    use crate::{
        service::controller::{floor::Floors, replication::said},
        tests::logs::CapturedLogs,
    };

    let mut elector = Elector::new(Box::new(MemoryLease::new()), "leader", unhurried())?;
    let (at, wall) = set_wall(47_000);
    elector.starts_at(40, wall)?;
    let (door, heard) = Said::with_clock(elector.begin_serving()?);
    let floors = Floors::default();
    floors.open(door);
    let logs = CapturedLogs::start();
    for seen in [49, 49, 48, 50] {
        said(&floors, "standby", seen, 40);
    }
    assert!(heard.terms().is_empty());
    let lines = logs.text();
    assert_eq!(lines.matches("retry_second=").count(), 2, "{lines}");
    assert!(lines.contains("retry_second=50"), "{lines}");
    assert!(lines.contains("retry_second=51"), "{lines}");
    at.store(51_000, Ordering::Relaxed);
    said(&floors, "standby", 50, 40);
    assert_eq!(heard.terms(), [50]);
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
fn a_release_that_reads_a_term_past_the_ceiling_still_answers_the_word() -> Result<(), ElectError> {
    use super::super::step_down;

    let mut lease = MemoryLease::new();
    let settings = ElectionSettings::default();
    let mut leader = Elector::new(Box::new(lease.clone()), "a@host:1", settings)?;
    assert_eq!(
        leader.tick(Instant::now())?,
        TickOutcome::Acquired { term: 1 }
    );
    let held = lease.read()?;
    let corrupt = LeaseRecord {
        term: TERM_CEILING,
        ..held.clone().expect("the held record")
    };
    lease.write(held.as_ref(), &corrupt)?;
    let count = StepFailures::default();
    assert_eq!(step_down(&mut leader, Some(TERM_CEILING - 1), &count), None);
    assert_eq!(step_down(&mut leader, None, &count), Some(true));
    assert!(leader.is_holder(), "the release is tried again");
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
