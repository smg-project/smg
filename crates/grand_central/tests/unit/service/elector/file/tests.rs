use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use super::*;
use crate::service::elector::{ElectionSettings, Elector, TickOutcome};

const S: Duration = Duration::from_secs(1);

/// The elector dates a first sight at the later of the caller's instant and its own clock, so
/// instants start ahead of the real clock.
const AHEAD: Duration = S.saturating_mul(3_600);

type AtSync = Box<dyn FnOnce() -> io::Result<()>>;

thread_local! {
    static AT_SYNC: Cell<Option<(usize, AtSync)>> = const { Cell::new(None) };
    static AT_MISSING_DIR: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
}

pub(super) fn before_missing_dir_check() {
    if let Some(action) = AT_MISSING_DIR.take() {
        action();
    }
}

pub(super) fn sync_directory(directory: &File) -> io::Result<()> {
    if let Some((remaining, action)) = AT_SYNC.take() {
        if remaining == 1 {
            action()?;
        } else {
            AT_SYNC.set(Some((remaining - 1, action)));
        }
    }
    directory.sync_all()
}

#[test]
fn a_visible_file_take_must_sync_before_a_retry_can_lead() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let start = Instant::now() + AHEAD;
    for (released, failures) in [(true, 2), (true, 4), (false, 2)] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let mut file = FileLease::new(&path);
        if released {
            file.write(None, &LeaseRecord::term_only(40))?;
        }
        let mut first = candidate(&path, "a");
        let mut standby = candidate(&path, "b");
        let term = if released { 41 } else { 1 };
        let mut visible = None;
        for step in 0..failures {
            let now = start + step * settings.renew_period;
            AT_SYNC.set(Some((1, Box::new(|| Err(io::Error::other("sync failed"))))));
            let result = first.tick(now);
            assert!(matches!(result, Err(ElectError::Io { .. })), "{result:?}");
            assert!(!first.is_holder());
            assert_eq!(first.fence().term(), 0);
            let record = file.read()?.expect("the rename landed");
            assert_eq!(record.term, term);
            assert_eq!(&record, visible.get_or_insert_with(|| record.clone()));
            if now < start + settings.duration {
                assert!(matches!(standby.tick(now)?, TickOutcome::Following { .. }));
            }
        }
        let now = start + failures * settings.renew_period;
        if now >= start + settings.duration {
            assert_eq!(standby.tick(now)?, TickOutcome::Acquired { term: term + 1 });
            assert!(matches!(first.tick(now)?, TickOutcome::Following { .. }));
        } else {
            assert_eq!(first.tick(now)?, TickOutcome::Acquired { term });
            assert_eq!(first.fence().leader_term(now), released.then_some(term));
        }
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_take_requires_directory_sync_until_its_term_is_durable() -> Result<(), ElectError> {
    for (fail_at, floor, retry) in [(1, None, 160), (1, Some(160), 161), (2, None, 161)] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let mut candidate = Elector::on_file(
            FileLease::new(&path),
            "a".to_owned(),
            ElectionSettings::default(),
        )?;
        let now = Instant::now() + AHEAD;
        candidate.step_down(Some(159), now)?;
        let fail = || Err(io::Error::other("directory sync failed after rename"));
        AT_SYNC.set(Some((fail_at, Box::new(fail))));
        let failed = candidate.tick_taking(now, |_, _| panic!("the store started before sync"));
        assert!(matches!(failed, Err(ElectError::Io { .. })), "{failed:?}");
        assert_eq!(candidate.fence().term(), 0);
        assert!(!candidate.is_holder());
        let mut saved = FileLease::new(dir.path().join("lease.term"));
        assert_eq!(FileLease::new(&path).read()?.expect("renamed").term, 160);
        assert_eq!(saved.read()?.is_some(), fail_at == 2);
        if floor.is_some() {
            candidate.step_down(floor, now)?;
        }
        AT_SYNC.set(Some((2, Box::new(fail))));
        assert_eq!(candidate.tick(now)?, TickOutcome::Acquired { term: retry });
        assert!(AT_SYNC.take().is_none(), "the lease refresh was not synced");
        assert_eq!(saved.read()?.expect("saved before use").term, retry);
        assert!(candidate.waits_to_lead());
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_release_after_an_unsynced_file_take_frees_the_lease_with_a_safety_wait(
) -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let expected_wait_ms = u64::try_from(settings.renew_deadline.as_millis()).expect("ms");
    for rival_moved in [false, true] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let mut file = FileLease::new(&path);
        let prior = LeaseRecord {
            term: 40,
            released_by: Some(("x".to_owned(), 40)),
            ..LeaseRecord::default()
        };
        file.write(None, &prior)?;
        FileLease::new(dir.path().join("lease.term")).write(
            None,
            &LeaseRecord {
                term: 40,
                ..LeaseRecord::default()
            },
        )?;
        let mut candidate = Elector::on_file(FileLease::new(&path), "a".to_owned(), settings)?;
        let now = Instant::now() + AHEAD;
        let fail = || Err(io::Error::other("directory sync failed after rename"));
        AT_SYNC.set(Some((1, Box::new(fail))));
        let failed = candidate.tick_taking(now, |_, _| panic!("the store started before sync"));
        assert!(matches!(failed, Err(ElectError::Io { .. })), "{failed:?}");
        assert!(!candidate.is_holder());
        let landed = file.read()?.expect("renamed");
        assert_eq!((landed.holder.as_str(), landed.term), ("a", 41));
        if rival_moved {
            let rival = LeaseRecord {
                holder: "b".to_owned(),
                term: 42,
                acquired_at_micros: landed.renewed_at_micros + 1,
                renewed_at_micros: landed.renewed_at_micros + 1,
                duration_ms: 3_000,
                released_by: None,
            };
            assert_eq!(
                file.write(Some(&landed), &rival)?,
                ConditionalWriteOutcome::Done
            );
            assert!(!candidate.release()?);
            assert_eq!(file.read()?, Some(rival));
        } else {
            assert!(candidate.release()?);
            assert_eq!(candidate.fence().leader_term(now), None);
            let stored = file.read()?.expect("released");
            assert!(stored.is_released(), "{stored:?}");
            assert_eq!(stored.term, 41);
            assert_eq!(stored.released_by, Some(("a".to_owned(), 41)));
            assert_eq!(stored.duration_ms, expected_wait_ms);
        }
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_renewal_of_a_durable_term_survives_directory_sync_failures() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let start = Instant::now() + AHEAD;
    for (controller, fail_at) in [(true, 1), (true, 2), (false, 1)] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        FileLease::new(&path).write(None, &LeaseRecord::term_only(40))?;
        let replica = |name: &str| {
            if controller {
                Elector::on_file(FileLease::new(&path), name.to_owned(), settings)
            } else {
                Elector::new(Box::new(FileLease::new(&path)), name, settings)
            }
        };
        let mut leader = replica("a")?;
        let mut standby = replica("b")?;
        assert_eq!(leader.tick(start)?, TickOutcome::Acquired { term: 41 });
        let mut now = start;
        while now < start + settings.duration * 2 {
            now += settings.renew_period;
            let fail = || Err(io::Error::other("directory sync failed after rename"));
            AT_SYNC.set(Some((fail_at, Box::new(fail))));
            assert_eq!(leader.tick(now)?, TickOutcome::Renewed { term: 41 });
            assert!(AT_SYNC.take().is_none(), "sync {fail_at} was never tried");
            assert_eq!(leader.fence().leader_term(now), Some(41));
            assert!(matches!(
                standby.tick(now)?,
                TickOutcome::Following { term: 41, .. }
            ));
        }
        let expiry = now + settings.duration;
        assert_eq!(standby.tick(expiry)?, TickOutcome::Acquired { term: 42 });
        assert_eq!(leader.fence().leader_term(expiry), None);
        assert_eq!(standby.fence().leader_term(expiry), Some(42));
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn an_expired_record_proves_expiry_only_for_the_latest_renewal() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let start = Instant::now() + AHEAD;
    for (prior, restored) in [(0, true), (1, true), (0, false), (1, false)] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let mut file = FileLease::new(&path);
        file.write(None, &LeaseRecord::term_only(40))?;
        let replica =
            |name: &str| Elector::on_file(FileLease::new(&path), name.to_owned(), settings);
        let mut leader = replica("a")?;
        let mut standby = replica("b")?;
        assert_eq!(leader.tick(start)?, TickOutcome::Acquired { term: 41 });
        let seen = start + settings.renew_period * prior;
        if prior != 0 {
            leader.tick(seen)?;
        }
        let snapshot = file.read()?.expect("a held lease");
        assert!(matches!(
            standby.tick(seen)?,
            TickOutcome::Following { term: 41, .. }
        ));
        if restored {
            for period in 1..=2 {
                leader.tick(seen + settings.renew_period * period)?;
            }
            let current = file.read()?.expect("the latest renewal");
            assert_eq!(
                file.write(Some(&current), &snapshot)?,
                ConditionalWriteOutcome::Done
            );
        }
        let expiry = seen + settings.duration;
        assert_eq!(standby.tick(expiry)?, TickOutcome::Acquired { term: 42 });
        assert_eq!(leader.fence().leader_term(expiry), restored.then_some(41));
        assert_eq!(
            standby.fence().leader_term(expiry),
            (!restored).then_some(42)
        );
        let next = expiry + settings.renew_period;
        assert_eq!(standby.tick(next)?, TickOutcome::Renewed { term: 42 });
        assert_eq!(leader.fence().leader_term(next), restored.then_some(41));
        assert_eq!(standby.fence().leader_term(next), (!restored).then_some(42));
        let opens = expiry + settings.renew_deadline;
        assert_eq!(leader.fence().leader_term(opens), None);
        assert_eq!(standby.fence().leader_term(opens), Some(42));
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_conflicting_record_during_either_write_cannot_open_the_fence() -> Result<(), ElectError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Step {
        Take,
        Retry,
        Renew,
    }
    for (action, at, other) in [
        (Step::Take, 1, "lease"),
        (Step::Take, 1, "lease.term"),
        (Step::Take, 2, "lease"),
        (Step::Take, 2, "lease.term"),
        (Step::Retry, 1, "lease.term"),
        (Step::Retry, 1, "lease"),
        (Step::Retry, 2, "lease.term"),
        (Step::Retry, 2, "lease"),
        (Step::Renew, 1, "lease"),
        (Step::Renew, 1, "lease.term"),
        (Step::Renew, 2, "lease"),
        (Step::Renew, 2, "lease.term"),
    ] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let mut file = FileLease::new(dir.path().join("lease"));
        file.write(None, &LeaseRecord::term_only(40))?;
        let mut candidate = Elector::on_file(file, "a".to_owned(), ElectionSettings::default())?;
        let start = Instant::now() + AHEAD;
        match action {
            Step::Take => {}
            Step::Retry => {
                AT_SYNC.set(Some((1, Box::new(|| Err(io::Error::other("lost answer"))))));
                assert!(matches!(candidate.tick(start), Err(ElectError::Io { .. })));
            }
            Step::Renew => {
                assert_eq!(candidate.tick(start)?, TickOutcome::Acquired { term: 41 });
            }
        }
        let path = dir.path().join(other);
        let newer = serde_json::to_vec(&LeaseRecord::term_only(42)).expect("a term");
        AT_SYNC.set(Some((at, Box::new(move || fs::write(path, newer)))));
        let now = start + 4 * S;
        let step = candidate.tick_taking(now, |_, _| panic!("the store started after a conflict"));
        assert!(!dir.path().join("lease.tmp").exists(), "{other} at {at}");
        assert!(!candidate.is_holder());
        assert_eq!(candidate.fence().leader_term(now), None);
        if action == Step::Renew {
            assert!(matches!(step?, TickOutcome::Lost { term: 41, .. }));
        } else if other == "lease.term" {
            assert!(matches!(step, Err(ElectError::Io { .. })), "{step:?}");
            assert_eq!(candidate.tick(now)?, TickOutcome::Acquired { term: 43 });
            assert!(candidate.waits_to_lead());
            continue;
        } else {
            assert_eq!(step?, TickOutcome::Raced);
        }
        assert_eq!(candidate.highest_term(), 42);
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_conflicting_save_always_waits_out_the_previous_leader() -> Result<(), ElectError> {
    use std::time::UNIX_EPOCH;

    use parking_lot::Mutex;

    use crate::service::elector::TERMS_FROM;

    let settings = ElectionSettings::default();
    let now = Instant::now() + AHEAD;
    for (saved, expected, renewal) in [
        (99, 100, false),
        (100, 101, false),
        (101, 102, false),
        (99, 100, true),
    ] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let release = LeaseRecord::term_only(40);
        FileLease::new(&path).write(None, &release)?;
        let mut first = Elector::on_file(FileLease::new(&path), "a".to_owned(), settings)?;
        let mut candidate = Elector::on_file(FileLease::new(&path), "b".to_owned(), settings)?;
        let epoch = UNIX_EPOCH + TERMS_FROM;
        first.starts_at(saved, move || epoch + Duration::from_secs(saved))?;
        let restore = if renewal {
            let seen = now - settings.duration;
            first.tick(seen)?;
            assert!(matches!(
                candidate.tick(seen)?,
                TickOutcome::Following { .. }
            ));
            first.observed().expect("the prior renewal").clone()
        } else {
            release
        };
        let previous = first.fence();
        let first = Mutex::new(first);
        // A takes or renews between B's read and write. Only the lease is restored.
        candidate.starts_at(99, move || {
            let mut leader = first.lock();
            if !leader.is_holder() || leader.observed() == Some(&restore) {
                leader.tick(now).expect("the competing write");
                assert_eq!(leader.fence().leader_term(now), Some(saved));
                assert_eq!(
                    FileLease::new(&path)
                        .write(leader.observed(), &restore)
                        .expect("restore the earlier record"),
                    ConditionalWriteOutcome::Done
                );
            }
            epoch + Duration::from_secs(100)
        })?;
        let failed =
            candidate.tick_taking(now, |_, _| panic!("a conflicting take started the log"));
        assert!(matches!(failed, Err(ElectError::Io { .. })), "{failed:?}");
        let retry = now + settings.renew_period;
        assert_eq!(
            candidate.tick(retry)?,
            TickOutcome::Acquired { term: expected }
        );
        let opens = retry + settings.renew_deadline;
        assert_eq!(previous.leader_term(retry), Some(saved));
        assert_eq!(candidate.fence().leader_term(retry), None, "saved {saved}");
        assert_eq!(
            candidate.tick(retry + settings.renew_period)?,
            TickOutcome::Renewed { term: expected }
        );
        assert_eq!(
            candidate
                .fence()
                .leader_term(opens - Duration::from_nanos(1)),
            None
        );
        assert_eq!(previous.leader_term(opens), None);
        assert_eq!(candidate.fence().leader_term(opens), Some(expected));
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_local_term_file_error_cannot_keep_a_standby_from_taking_over() -> Result<(), ElectError> {
    let settings = ElectionSettings::default();
    let start = Instant::now() + AHEAD;
    for (blocked, holder) in [
        ("lease.term.lock", false),
        ("lease.term.tmp", false),
        ("lease.term", true),
        ("lease.term.lock", true),
        ("lease.term.tmp", true),
        ("directory sync", false),
    ] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let mut lease = FileLease::new(&path);
        lease.write(None, &LeaseRecord::term_only(40))?;
        let mut faulty = Elector::on_file(FileLease::new(&path), "a".to_owned(), settings)?;
        let mut standby = Elector::on_file(FileLease::new(&path), "b".to_owned(), settings)?;
        if holder {
            assert_eq!(faulty.tick(start)?, TickOutcome::Acquired { term: 41 });
        }
        let fault = dir.path().join(blocked);
        let kept = dir.path().join("kept");
        let mut now = start;
        loop {
            let before = lease.read()?;
            if fault.exists() {
                fs::rename(&fault, &kept).expect("hide the file from the holder");
            }
            if blocked == "directory sync" {
                let save = if now == start { 2 } else { 1 };
                let fail = || Err(io::Error::other("term sync failed"));
                AT_SYNC.set(Some((save, Box::new(fail))));
            } else {
                fs::create_dir(&fault).expect("block access for one replica");
            }
            let failed =
                faulty.tick_taking(now, |_, _| panic!("an unverified take started the log"));
            if blocked != "directory sync" {
                fs::remove_dir(&fault).expect("restore access for the standby");
            }
            if kept.exists() {
                fs::rename(&kept, &fault).expect("restore the file");
            }
            assert!(matches!(failed, Err(ElectError::Io { .. })), "{failed:?}");
            if holder || now > start {
                assert_eq!(lease.read()?, before, "{blocked} at {now:?}");
            }
            if now >= start + settings.duration {
                break;
            }
            let step = standby.tick(now)?;
            assert!(
                matches!(step, TickOutcome::Following { term: 41, .. }),
                "{step:?}"
            );
            now += settings.renew_period;
        }
        let saved = FileLease::new(dir.path().join("lease.term"))
            .read()?
            .map_or(0, |record| record.term);
        let term = saved.max(41) + 1;
        assert_eq!(
            standby.tick(now)?,
            TickOutcome::Acquired { term },
            "{blocked}"
        );
        assert_eq!(faulty.fence().leader_term(now), None);
        assert_eq!(standby.waits_to_lead(), saved > 41);
        let opens = now + settings.renew_deadline;
        assert_eq!(standby.tick(opens)?, TickOutcome::Renewed { term });
        assert_eq!(standby.fence().leader_term(opens), Some(term));
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_standby_behind_the_saved_term_or_unable_to_read_it_is_out_of_sync() -> Result<(), ElectError> {
    use parking_lot::Mutex;

    #[derive(Clone, Copy, Debug)]
    enum Between {
        Renewal,
        UnreadableSave,
        Release,
        MissedTakeThenDeleted,
        MissedTakeThenRestored,
        MissedTakeThenRestoredRaised,
    }
    let settings = ElectionSettings::default();
    let now = Instant::now() + AHEAD;
    let opens = now + settings.renew_deadline;
    let later = opens + settings.renew_period;
    let unsynced_wait = settings.renew_period * 2;
    let following = TickOutcome::Following {
        holder: "a".to_owned(),
        term: 1,
    };
    for (between, look, told_after, takes) in [
        (Between::Renewal, Some(following.clone()), Some(1), None),
        (Between::UnreadableSave, None, None, None),
        (
            Between::Release,
            Some(TickOutcome::Acquired { term: 2 }),
            Some(2),
            None,
        ),
        (
            Between::MissedTakeThenDeleted,
            Some(TickOutcome::Gone { term: 1 }),
            None,
            Some((settings.duration + unsynced_wait, 3)),
        ),
        (
            Between::MissedTakeThenRestored,
            Some(TickOutcome::Gone { term: 1 }),
            None,
            Some((unsynced_wait, 3)),
        ),
        (
            Between::MissedTakeThenRestoredRaised,
            Some(TickOutcome::Gone { term: 5 }),
            None,
            Some((unsynced_wait, 6)),
        ),
    ] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let replica =
            |name: &str| Elector::on_file(FileLease::new(&path), name.to_owned(), settings);
        let mut leader = replica("a")?;
        let mut standby = replica("b")?;
        let told = Arc::new(Mutex::new(None));
        let tell = Arc::clone(&told);
        let read = Arc::clone(&told);
        standby.tells_take(move |lease, _| {
            *tell.lock() = lease.map(|(_, term)| term);
            None
        });
        standby.unsynced_at(move |_| Some(*read.lock() != Some(1)));
        assert_eq!(leader.tick(now)?, TickOutcome::Acquired { term: 1 });
        assert_eq!(standby.tick(now)?, following);
        assert_eq!(leader.tick(opens)?, TickOutcome::Renewed { term: 1 });
        let mut file = FileLease::new(&path);
        let saved = dir.path().join("lease.term");
        let kept = dir.path().join("kept");
        match between {
            Between::Renewal | Between::UnreadableSave => {
                assert_eq!(leader.tick(later)?, TickOutcome::Renewed { term: 1 });
            }
            Between::Release => assert!(leader.release()?),
            missed => {
                assert!(leader.release()?);
                let release = file.read()?.expect("the release");
                assert_eq!(replica("c")?.tick(now)?, TickOutcome::Acquired { term: 2 });
                let current = file.read()?;
                let put_back = match missed {
                    Between::MissedTakeThenRestoredRaised => LeaseRecord { term: 5, ..release },
                    _ => release,
                };
                if matches!(missed, Between::MissedTakeThenDeleted) {
                    fs::remove_file(&path).expect("delete the lease");
                } else {
                    file.write(current.as_ref(), &put_back)?;
                }
            }
        }
        if matches!(between, Between::UnreadableSave) {
            fs::rename(&saved, &kept).expect("hide the saved term");
            fs::create_dir(&saved).expect("make it unreadable");
        }
        let step = standby.tick(later);
        if kept.exists() {
            fs::remove_dir(&saved).expect("unblock");
            fs::rename(&kept, &saved).expect("restore the saved term");
        }
        assert_eq!(step.as_ref().ok(), look.as_ref(), "{between:?}: {step:?}");
        assert!(look.is_some() || matches!(step, Err(ElectError::Io { .. })));
        assert_eq!(*told.lock(), told_after, "{between:?}");
        if let Some((wait, term)) = takes {
            let step = standby.tick(later + wait)?;
            assert_eq!(step, TickOutcome::Acquired { term }, "{between:?}");
        }
    }
    Ok(())
}

#[cfg(feature = "controller")]
#[test]
fn a_named_release_seen_while_the_saved_term_is_unreadable_is_taken_once_it_reads(
) -> Result<(), ElectError> {
    use parking_lot::Mutex;

    let settings = ElectionSettings::default();
    let start = Instant::now() + AHEAD;
    let seen = start + settings.renew_deadline;
    let word = seen + settings.renew_period / 2;
    for failed_looks in [0, 2] {
        let dir = tempfile::tempdir().expect("a lease directory");
        let path = dir.path().join("lease");
        let replica =
            |name: &str| Elector::on_file(FileLease::new(&path), name.to_owned(), settings);
        let mut leader = replica("a")?;
        let mut standby = replica("b")?;
        let told = Arc::new(Mutex::new(None));
        let tell = Arc::clone(&told);
        standby.tells_take(move |lease, _| {
            *tell.lock() = lease.map(|(_, term)| term);
            None
        });
        standby.unsynced_at(move |_| Some(*told.lock() != Some(1)));
        assert_eq!(leader.tick(start)?, TickOutcome::Acquired { term: 1 });
        assert_eq!(leader.tick(seen)?, TickOutcome::Renewed { term: 1 });
        let step = standby.tick(seen)?;
        assert!(
            matches!(step, TickOutcome::Following { term: 1, .. }),
            "{step:?}"
        );
        let take = FileLease::new(&path)
            .read()?
            .expect("the held lease")
            .take();
        assert!(leader.names_a_successor());
        assert!(leader.step_down(None, word)?);
        standby.named_successor_under(1, &take);
        let saved = dir.path().join("lease.term");
        let kept = dir.path().join("kept");
        fs::rename(&saved, &kept).expect("hide the saved term");
        fs::create_dir(&saved).expect("make it unreadable");
        let mut now = word;
        for _ in 0..failed_looks {
            let step = standby.tick(now);
            assert!(matches!(step, Err(ElectError::Io { .. })), "{step:?}");
            now += settings.renew_period;
        }
        fs::remove_dir(&saved).expect("unblock");
        fs::rename(&kept, &saved).expect("restore the saved term");
        assert_eq!(
            standby.tick(now)?,
            TickOutcome::Acquired { term: 2 },
            "after {failed_looks} failed looks"
        );
        assert_eq!(standby.fence().leader_term(now), Some(2));
    }
    Ok(())
}

fn record(holder: &str, term: u64, renewed_at_micros: u64) -> LeaseRecord {
    LeaseRecord {
        holder: holder.to_string(),
        term,
        acquired_at_micros: 1,
        renewed_at_micros,
        duration_ms: 3_000,
        ..LeaseRecord::default()
    }
}

fn candidate(path: &Path, identity: &str) -> Elector {
    Elector::new(
        Box::new(FileLease::new(path)),
        identity,
        ElectionSettings::default(),
    )
    .expect("valid settings")
}

#[test]
fn a_bare_file_name_lives_in_the_working_directory() {
    assert_eq!(directory_of(Path::new("policy.lease")), Path::new("."));
    assert_eq!(
        directory_of(Path::new("/var/lib/smg/policy.lease")),
        Path::new("/var/lib/smg")
    );
    assert_eq!(directory_of(Path::new("state/lease")), Path::new("state"));
}

#[test]
fn the_record_is_one_json_line_and_the_side_files_sit_beside_it() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("policy.lease");
    let mut lease = FileLease::new(&path);
    assert_eq!(lease.path(), path);
    assert_eq!(lease.read().expect("read"), None, "no file yet");
    let first = record("a@host:1", 1, 5);
    assert_eq!(
        lease.write(None, &first).expect("write"),
        ConditionalWriteOutcome::Done
    );
    let text = fs::read_to_string(&path).expect("the file");
    assert_eq!(
        text,
        "{\"holder\":\"a@host:1\",\"term\":1,\"acquired_at_micros\":1,\"renewed_at_micros\":5,\"duration_ms\":3000}\n"
    );
    assert!(
        dir.path().join("policy.lease.lock").exists(),
        "the lock file"
    );
    assert!(
        !dir.path().join("policy.lease.tmp").exists(),
        "renamed over the path"
    );
    assert_eq!(lease.read().expect("read"), Some(first));
    assert_eq!(lease.place(), path.display().to_string());
}

/// The lock file is opened at every write and never rewritten; a truncate would change the file at
/// every renewal and wait for the filesystem on a loaded disk.
#[test]
fn a_write_of_the_lease_leaves_the_lock_file_as_it_stands() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("policy.lease");
    let lock = dir.path().join("policy.lease.lock");
    let mut lease = FileLease::new(&path);
    let first = record("a@host:1", 1, 5);
    assert_eq!(
        lease.write(None, &first).expect("write"),
        ConditionalWriteOutcome::Done
    );
    assert_eq!(fs::read(&lock).expect("the lock file"), b"", "made empty");
    fs::write(&lock, b"kept").expect("the mark");
    let second = record("a@host:1", 1, 6);
    assert_eq!(
        lease.write(Some(&first), &second).expect("write"),
        ConditionalWriteOutcome::Done
    );
    assert_eq!(fs::read(&lock).expect("the lock file"), b"kept");
    let theirs = record("b@host:2", 2, 7);
    assert_eq!(
        lease.write(Some(&first), &theirs).expect("write"),
        ConditionalWriteOutcome::Moved
    );
    assert_eq!(fs::read(&lock).expect("the lock file"), b"kept");
    assert_eq!(lease.read().expect("read"), Some(second));
}

#[test]
fn an_empty_file_is_no_lease_and_a_malformed_one_is_an_error() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    fs::write(&path, "\n").expect("touch");
    let mut a = candidate(&path, "a@host:1");
    assert_eq!(
        a.tick(Instant::now()).expect("tick"),
        TickOutcome::Acquired { term: 1 }
    );

    fs::write(&path, "{\"holder\":").expect("a torn line by hand");
    let mut b = candidate(&path, "b@host:2");
    let err = b.tick(Instant::now()).expect_err("malformed");
    assert!(
        matches!(&err, ElectError::Malformed { place, .. } if place == &path.display().to_string()),
        "{err}"
    );
    assert!(!b.is_holder(), "nothing taken");
    assert_eq!(
        fs::read_to_string(&path).expect("the file"),
        "{\"holder\":",
        "nothing written"
    );
    assert!(err.to_string().contains("cannot read"));
}

#[test]
fn a_missing_directory_is_an_io_error_naming_the_path() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("absent").join("lease");
    let mut a = candidate(&path, "a@host:1");
    let err = a.tick(Instant::now()).expect_err("no directory");
    assert!(
        matches!(&err, ElectError::Io { place, .. } if place == &path.display().to_string()),
        "{err}"
    );
    assert!(!a.is_holder());
}

fn file_elector(path: &Path, identity: &str) -> Elector {
    #[cfg(feature = "controller")]
    {
        Elector::on_file(
            FileLease::new(path),
            identity.to_owned(),
            ElectionSettings::default(),
        )
        .expect("valid settings")
    }
    #[cfg(not(feature = "controller"))]
    {
        candidate(path, identity)
    }
}

#[test]
fn a_temporarily_missing_directory_keeps_a_failed_step_down_until_restored(
) -> Result<(), ElectError> {
    let root = tempfile::tempdir().expect("a temp dir");
    let sub = root.path().join("lease_dir");
    let moved = root.path().join("lease_dir.away");
    fs::create_dir(&sub).expect("create lease dir");
    let path = sub.join("lease");
    assert_eq!(FileLease::new(&path).read()?, None);
    let mut a = file_elector(&path, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0)?, TickOutcome::Acquired { term: 1 });
    fs::rename(&sub, &moved).expect("hide lease dir");
    assert!(matches!(
        a.step_down(None, t0 + S),
        Err(ElectError::Io { .. })
    ));
    assert!(a.is_holder());
    let missing = a.tick(t0 + 2 * S);
    assert!(
        matches!(&missing, Err(ElectError::Io { place, .. }) if place == &path.display().to_string()),
        "{missing:?}"
    );
    assert!(a.is_holder());
    fs::rename(&moved, &sub).expect("restore lease dir");
    assert_eq!(a.tick(t0 + 3 * S)?, TickOutcome::Waiting { term: 1 });
    assert!(!a.is_holder());
    let stored = FileLease::new(&path).read()?.expect("released");
    assert!(stored.is_released(), "{stored:?}");
    assert_eq!(stored.released_by, Some(("a@host:1".to_owned(), 1)));
    Ok(())
}

#[test]
fn a_directory_restored_during_a_not_found_read_returns_its_lease_record() -> Result<(), ElectError>
{
    let root = tempfile::tempdir().expect("a temp dir");
    let sub = root.path().join("lease_dir");
    let moved = root.path().join("lease_dir.away");
    fs::create_dir(&sub).expect("create lease dir");
    let path = sub.join("lease");
    let mut a = file_elector(&path, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0)?, TickOutcome::Acquired { term: 1 });
    fs::rename(&sub, &moved).expect("hide lease dir");
    assert!(matches!(
        a.step_down(None, t0 + S),
        Err(ElectError::Io { .. })
    ));
    assert!(a.is_holder());
    let restore_from = moved.clone();
    let restore_to = sub.clone();
    AT_MISSING_DIR.set(Some(Box::new(move || {
        fs::rename(&restore_from, &restore_to).expect("restore lease dir during NotFound");
    })));
    assert_eq!(a.tick(t0 + 2 * S)?, TickOutcome::Waiting { term: 1 });
    assert!(AT_MISSING_DIR.take().is_none(), "hook fired");
    assert!(!a.is_holder());
    let stored = FileLease::new(&path).read()?.expect("released");
    assert!(stored.is_released(), "{stored:?}");
    assert_eq!(stored.released_by, Some(("a@host:1".to_owned(), 1)));
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn a_search_only_directory_still_reads_an_absent_lease_as_none() -> Result<(), ElectError> {
    use std::os::unix::fs::PermissionsExt;

    struct RestoreMode(PathBuf);
    impl Drop for RestoreMode {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
        }
    }

    let root = tempfile::tempdir().expect("a temp dir");
    let sub = root.path().join("search_only");
    fs::create_dir(&sub).expect("create dir");
    let _restore = RestoreMode(sub.clone());
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o111)).expect("chmod 0111");
    let path = sub.join("lease");
    assert_eq!(FileLease::new(&path).read()?, None);
    Ok(())
}

#[test]
fn two_candidates_over_one_file_elect_one_and_hand_over_on_expiry() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    let mut a = candidate(&path, "a@host:1");
    let mut b = candidate(&path, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("tick"), TickOutcome::Acquired { term: 1 });
    assert_eq!(
        b.tick(t0).expect("tick"),
        TickOutcome::Following {
            holder: "a@host:1".to_string(),
            term: 1
        }
    );
    for i in 1..=3u32 {
        assert_eq!(
            a.tick(t0 + i * S).expect("renew"),
            TickOutcome::Renewed { term: 1 }
        );
        assert!(matches!(
            b.tick(t0 + i * S).expect("follow"),
            TickOutcome::Following { .. }
        ));
    }
    assert_eq!(
        b.tick(t0 + 6 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(a.fence().leader_term(t0 + 6 * S), None);
    assert_eq!(b.fence().leader_term(t0 + 6 * S), Some(2));
    assert_eq!(
        a.tick(t0 + 6 * S).expect("the stalled renewal"),
        TickOutcome::Lost {
            term: 1,
            holder: "b@host:2".to_string()
        }
    );
    let stored: LeaseRecord =
        serde_json::from_str(&fs::read_to_string(&path).expect("the file")).expect("a record");
    assert_eq!(stored.holder, "b@host:2");
    assert_eq!(stored.term, 2);
}

#[test]
fn a_rewrite_is_atomic_for_readers_without_the_lock() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    let stop = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let path = path.clone();
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                let mut lease = FileLease::new(&path);
                let mut seen = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    if let Some(record) = lease.read().expect("a whole record or none") {
                        assert_eq!(record.holder, "w@host:1");
                        seen += 1;
                    }
                }
                seen
            })
        })
        .collect();
    let mut writer = FileLease::new(&path);
    let mut previous: Option<LeaseRecord> = None;
    for i in 1..=500u64 {
        let next = record("w@host:1", 1, i);
        assert_eq!(
            writer.write(previous.as_ref(), &next).expect("write"),
            ConditionalWriteOutcome::Done
        );
        previous = Some(next);
    }
    stop.store(true, Ordering::Relaxed);
    let reads: u64 = readers
        .into_iter()
        .map(|r| r.join().expect("a reader"))
        .sum();
    assert!(reads > 0, "the readers read while the writer wrote");
    assert!(!dir.path().join("lease.tmp").exists());
}

#[test]
fn concurrent_writers_serialize_on_the_lock_and_one_wins_each_round() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    let rounds = 40u64;
    let start = Arc::new(Barrier::new(4));
    let writers: Vec<_> = (0..4u64)
        .map(|w| {
            let path = path.clone();
            let start = Arc::clone(&start);
            thread::spawn(move || {
                let mut lease = FileLease::new(&path);
                let mut won = 0u64;
                start.wait();
                for round in 1..=rounds {
                    loop {
                        let current = lease.read().expect("read");
                        let term = current.as_ref().map_or(0, |r| r.term);
                        if term >= round {
                            break;
                        }
                        let next = record(&format!("w{w}"), term + 1, round);
                        if lease.write(current.as_ref(), &next).expect("write")
                            == ConditionalWriteOutcome::Done
                        {
                            won += 1;
                            break;
                        }
                    }
                }
                won
            })
        })
        .collect();
    let winners: Vec<u64> = writers
        .into_iter()
        .map(|h| h.join().expect("a writer"))
        .collect();
    assert_eq!(winners.iter().sum::<u64>(), rounds, "one write per round");
    let last = FileLease::new(&path)
        .read()
        .expect("read")
        .expect("the record");
    assert_eq!(last.term, rounds);
}
