//! Any standby with a binding nomination can skip the matching release's stated wait.
//! Other releases still require the usual wait. See `Elector::named_under`.

use super::{
    uncertain_writes::{Failing, Interposed},
    *,
};

/// Half a renew period in milliseconds under these settings.
const STATED: u64 = 500;

fn stored(lease: &MemoryLease) -> (String, u64, u64) {
    let record = lease.clone().read().expect("read").expect("the record");
    (record.holder, record.term, record.duration_ms)
}

/// The leader of term 1 at `t0`: its take's wait is over, so it owes none.
fn leads(lease: &MemoryLease, t0: Instant) -> Elector {
    let mut a = candidate(lease, "a@host:1");
    a.lead_at(t0);
    a
}

/// This standby first counts term 1 when it sees the leader holding the lease.
fn follows(lease: &MemoryLease, identity: &str, t0: Instant) -> Elector {
    let mut standby = candidate(lease, identity);
    let look = standby.tick(t0).expect("follow");
    let following = matches!(look, TickOutcome::Following { term: 1, .. });
    assert!(following, "{look:?}");
    standby
}

/// Request the handover wait before attempting the release, as the election thread does.
fn names_and_leaves(a: &mut Elector, word: Instant) {
    assert!(a.names_a_successor(), "its take owes nothing");
    assert!(a.step_down(None, word).expect("the release"));
}

#[test]
fn a_named_leave_states_half_a_renew_period_and_the_named_standby_waits_none_of_it() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut b = follows(&lease, "b@host:2", t0);
    let mut c = follows(&lease, "c@host:3", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    assert_eq!(stored(&lease), (String::new(), 1, STATED));
    // The leader's fence reads closed where its standby's take is written.
    assert_eq!(a.fence().leader_term(word), None);
    assert_eq!(c.tick(word).expect("look"), TickOutcome::Gone { term: 1 });
    named_held(&mut b, 1);
    assert_eq!(
        b.tick(word).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(b.fence().leader_term(word), Some(2));
    assert_eq!(b.named, None, "the take ended the word");
    let follow = c.tick(word + S).expect("follow");
    assert!(
        matches!(follow, TickOutcome::Following { term: 2, .. }),
        "{follow:?}"
    );
}

#[test]
fn a_word_handed_behind_the_releases_first_sight_takes_it_at_the_next_step() {
    // The leader sends the name at stream end after the release attempt. A standby can read
    // the release first and still bind the later word to the last take it saw held.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut b = follows(&lease, "b@host:2", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    assert_eq!(b.tick(word).expect("look"), TickOutcome::Gone { term: 1 });
    named_held(&mut b, 1);
    assert_eq!(
        b.tick(word).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(b.fence().leader_term(word), Some(2));
}

#[test]
fn a_standby_that_read_anothers_name_takes_the_release_at_its_step_with_no_wait() {
    // Each stream for the term gets the same name. With the nominee gone, another recipient
    // first sees the release one renew period after the word.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut other = follows(&lease, "c@host:3", t0);
    let mut unread = follows(&lease, "d@host:4", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut other, 1);
    let step = word + S;
    assert_eq!(
        unread.tick(step).expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        other.tick(step).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(other.fence().leader_term(step), Some(2));
}

#[test]
fn two_standbys_that_read_the_name_step_on_one_release_and_one_take_lands() {
    // Both can skip the wait, but each write is conditional on the record read.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let rival = Arc::new(Mutex::new(None));
    let backend = Interposed {
        lease: lease.clone(),
        rival: Arc::clone(&rival),
    };
    let mut c = Elector::new(Box::new(backend), "c@host:3", settings()).expect("settings");
    let look = c.tick(t0).expect("follow");
    assert!(
        matches!(look, TickOutcome::Following { term: 1, .. }),
        "{look:?}"
    );
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut c, 1);
    // Interpose the rival's take between the release read and the conditional write.
    *rival.lock() = Some(LeaseRecord {
        holder: "b@host:2".to_owned(),
        term: 2,
        acquired_at_micros: 9,
        renewed_at_micros: 9,
        duration_ms: 3_000,
        ..LeaseRecord::default()
    });
    assert_eq!(c.tick(word).expect("the race"), TickOutcome::Raced);
    assert_eq!(c.fence().leader_term(word), None);
    let follow = c.tick(word + S).expect("follow");
    assert!(
        matches!(follow, TickOutcome::Following { term: 2, .. }),
        "{follow:?}"
    );
    assert_eq!(c.named, None, "the sight of that take ended the word");
}

#[test]
fn a_take_that_still_waits_to_lead_names_no_successor_and_states_no_wait() {
    // An unseen holder may still lead until this take opens. Releasing early passes on
    // only the remaining wait, with no extra wait for a successor.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut x = taken_again(&lease, t0);
    let word = t0 + S + Duration::from_micros(1);
    assert_eq!(
        x.tick(word).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(!x.names_a_successor(), "its take still waits to lead");
    assert!(x.step_down(None, word).expect("the release"));
    assert_eq!(stored(&lease), (String::new(), 1, 1_000));
}

#[test]
fn a_candidate_that_read_no_name_waits_the_stated_wait_and_takes_behind_it() {
    // The nominee is gone. A standby that read no name waits the stated wait from first sight,
    // as would the nominee on a broken stream or an older build.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut named = follows(&lease, "b@host:2", t0);
    let mut c = follows(&lease, "c@host:3", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut named, 1);
    drop(named);
    for wait in [Duration::ZERO, S / 2 - Duration::from_micros(1)] {
        assert_eq!(
            c.tick(word + wait).expect("look"),
            TickOutcome::Gone { term: 1 },
            "{wait:?}"
        );
    }
    assert_eq!(
        c.tick(word + S / 2).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(c.fence().leader_term(word + S / 2), Some(2));
}

#[test]
fn the_stated_wait_ends_at_the_next_take_and_an_elector_alone_states_none() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    assert_eq!(stored(&lease), (String::new(), 1, STATED));
    assert_eq!(
        a.tick(word + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(a.step_down(None, word + 4 * S).expect("the release"));
    assert_eq!(stored(&lease), (String::new(), 2, 0));

    // A lone elector has no standby to name and would have to wait out its own stated wait.
    let mut alone = Elector::alone("a@host:1", settings()).expect("settings");
    alone.lead_at(t0);
    assert!(alone.names_a_successor(), "its leave names, with no wait");
    assert!(alone.step_down(None, t0 + S).expect("the release"));
    let said = alone.observed().map(|record| record.duration_ms);
    assert_eq!(said, Some(0));
}

/// The counter sets how many upcoming writes fail.
fn leads_over_failing(lease: &MemoryLease, t0: Instant) -> (Elector, Arc<AtomicU32>) {
    let fails = Arc::new(AtomicU32::new(0));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    a.lead_at(t0);
    (a, fails)
}

#[test]
fn a_named_leaves_release_that_failed_is_written_again_with_the_stated_wait() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let (mut a, fails) = leads_over_failing(&lease, t0);
    let word = t0 + S / 2;
    fails.store(1, Ordering::Relaxed);
    a.names_a_successor();
    a.step_down(None, word).expect_err("the backend is away");
    assert_eq!(stored(&lease).0, "a@host:1", "the record stands held");
    assert_eq!(a.fence().leader_term(word), None, "closed at the word");
    // The next step is the release again, never a renewal.
    assert_eq!(
        a.tick(word + S).expect("the release again"),
        TickOutcome::Waiting { term: 1 }
    );
    assert_eq!(stored(&lease), (String::new(), 1, STATED));
}

#[test]
fn a_leader_told_a_higher_term_while_it_leaves_releases_under_it_and_its_standby_waits() {
    // The standby gets the name despite the failed release. Its term 1 nomination cannot
    // waive the wait on the retry under term 7.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let (mut a, fails) = leads_over_failing(&lease, t0);
    let mut b = follows(&lease, "b@host:2", t0);
    let word = t0 + S / 2;
    fails.store(1, Ordering::Relaxed);
    a.names_a_successor();
    a.step_down(None, word).expect_err("the backend is away");
    named_held(&mut b, 1);
    let look = b.tick(word).expect("follow");
    assert!(
        matches!(look, TickOutcome::Following { term: 1, .. }),
        "{look:?}"
    );
    let told = word + S / 4;
    assert!(a.step_down(Some(7), told).expect("the release"));
    assert_eq!(stored(&lease), (String::new(), 7, STATED));
    for wait in [Duration::ZERO, S / 2 - Duration::from_micros(1)] {
        assert_eq!(
            b.tick(told + wait).expect("look"),
            TickOutcome::Gone { term: 7 },
            "{wait:?}"
        );
    }
    assert_eq!(
        b.tick(told + S / 2).expect("take"),
        TickOutcome::Acquired { term: 8 }
    );
}

/// A fresh candidate takes an absent record as term 1. Sleep to separate the wall-clock
/// acquisition stamps by at least a microsecond.
fn taken_again(lease: &MemoryLease, at: Instant) -> Elector {
    thread::sleep(Duration::from_millis(1));
    let mut x = candidate(lease, "x@host:9");
    assert_eq!(x.tick(at).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(x.waits_to_lead(), "a take with no holder to wait for");
    x
}

#[test]
fn another_runs_release_under_the_same_term_number_is_waited_out_by_the_named_standby() {
    // Losing the record lets another run reuse term 1. The nomination covers the original take.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut s = follows(&lease, "b@host:2", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut s, 1);
    lease.lose();
    let mut x = taken_again(&lease, word);
    // Stopping at acquisition leaves the full renew deadline unpaid.
    assert!(x.release().expect("the stop"));
    assert_eq!(stored(&lease), (String::new(), 1, 2_000));
    for wait in [Duration::ZERO, S, 2 * S - Duration::from_micros(1)] {
        assert_eq!(
            s.tick(word + wait).expect("look"),
            TickOutcome::Gone { term: 1 },
            "{wait:?}"
        );
    }
    assert_eq!(
        s.tick(word + 2 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn a_term_seen_held_under_two_takes_binds_no_name() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut s = follows(&lease, "b@host:2", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    lease.lose();
    let mut x = taken_again(&lease, word);
    let look = s.tick(word).expect("follow");
    assert!(
        matches!(look, TickOutcome::Following { term: 1, .. }),
        "{look:?}"
    );
    named_held(&mut s, 1);
    assert_eq!(s.named, None);
    assert!(x.release().expect("the stop"));
    let seen = word + S / 4;
    assert_eq!(s.tick(seen).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(
        s.tick(seen + 2 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn a_term_counted_from_a_release_ahead_of_the_takes_first_sight_binds_no_name() {
    // Seeing the release already counted term 1, even though the standby later sees only
    // one take held under that term.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let released = LeaseRecord {
        holder: String::new(),
        term: 1,
        acquired_at_micros: 1,
        renewed_at_micros: 1,
        duration_ms: STATED,
        ..LeaseRecord::default()
    };
    let written = lease.clone().write(None, &released);
    assert_eq!(written.expect("a write"), ConditionalWriteOutcome::Done);
    let mut s = candidate(&lease, "b@host:2");
    assert_eq!(s.tick(t0).expect("look"), TickOutcome::Gone { term: 1 });
    lease.lose();
    let mut a = leads(&lease, t0);
    let look = s.tick(t0).expect("follow");
    assert!(
        matches!(look, TickOutcome::Following { term: 1, .. }),
        "{look:?}"
    );
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut s, 1);
    assert_eq!(s.named, None);
    assert_eq!(s.tick(word).expect("look"), TickOutcome::Gone { term: 1 });
}

#[test]
fn a_word_under_a_term_the_standby_did_not_see_held_last_binds_nothing() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut s = follows(&lease, "b@host:2", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut s, 9);
    assert_eq!(s.named, None);
    assert_eq!(s.tick(word).expect("look"), TickOutcome::Gone { term: 1 });
}

#[test]
fn the_named_standby_waits_for_a_record_gone_as_every_candidate() {
    // A release below the last held term counts as a lost record. Wait the last held duration,
    // then one renew deadline after acquisition before leading.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut s = follows(&lease, "b@host:2", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut s, 1);
    let left = lease.clone().read().expect("read").expect("the release");
    let emptied = LeaseRecord {
        term: 0,
        ..left.clone()
    };
    let written = lease.clone().write(Some(&left), &emptied);
    assert_eq!(written.expect("a write"), ConditionalWriteOutcome::Done);
    for wait in [Duration::ZERO, 3 * S - Duration::from_micros(1)] {
        assert_eq!(
            s.tick(word + wait).expect("look"),
            TickOutcome::Gone { term: 1 },
            "{wait:?}"
        );
    }
    let took = word + 3 * S;
    assert_eq!(
        s.tick(took).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(s.fence().leader_term(took), None, "its lead still waits");
}

#[test]
fn the_named_standby_inside_its_own_hold_waits_its_hold() {
    // The nomination survives the standby's one-lease hold here. Without the name, a first
    // look at `word` would leave a quarter second to wait when the hold ends.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut s = candidate(&lease, "b@host:2");
    s.lead_at(t0);
    let mut a = follows(&lease, "a@host:1", t0);
    let left = t0 + S / 2;
    assert!(s.step_down(None, left).expect("the release"));
    assert_eq!(
        a.tick(left).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    let look = s.tick(left + 2 * S).expect("follow");
    assert!(
        matches!(look, TickOutcome::Following { term: 2, .. }),
        "{look:?}"
    );
    let word = left + 2 * S + 3 * S / 4;
    names_and_leaves(&mut a, word);
    named_held(&mut s, 2);
    assert!(s.named.is_some(), "bound to the take it saw held");
    for at in [word, left + 3 * S - Duration::from_micros(1)] {
        assert_eq!(s.tick(at).expect("look"), TickOutcome::Waiting { term: 2 });
    }
    assert_eq!(
        s.tick(left + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 3 }
    );
}

/// The standby last saw the take held at `t0`, half a second before the named leave.
fn named_at(lease: &MemoryLease, t0: Instant) -> Elector {
    let mut a = leads(lease, t0);
    let mut s = follows(lease, "b@host:2", t0);
    names_and_leaves(&mut a, t0 + S / 2);
    named_held(&mut s, 1);
    assert!(s.named.is_some(), "bound to the take it saw held");
    s
}

#[test]
fn the_named_takes_release_first_seen_past_the_lapse_is_waited_out() {
    // The nomination still applies exactly one renew deadline after last seeing the take held.
    let t0 = Instant::now() + AHEAD;
    let lapse = t0 + 2 * S;
    let mut s = named_at(&MemoryLease::new(), t0);
    assert_eq!(
        s.tick(lapse).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    // If first seen after that deadline, the release requires its full wait from that sight.
    let mut s = named_at(&MemoryLease::new(), t0);
    let late = lapse + Duration::from_micros(1);
    for wait in [Duration::ZERO, S / 2 - Duration::from_micros(1)] {
        assert_eq!(
            s.tick(late + wait).expect("look"),
            TickOutcome::Gone { term: 1 },
            "{wait:?}"
        );
    }
    assert_eq!(
        s.tick(late + S / 2).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn a_word_ends_where_the_named_standby_sees_another_take_held() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut s = named_at(&lease, t0);
    let mut c = candidate(&lease, "c@host:3");
    let word = t0 + S / 2;
    assert_eq!(c.tick(word).expect("look"), TickOutcome::Gone { term: 1 });
    let took = word + 2 * S;
    assert_eq!(
        c.tick(took).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    let look = s.tick(took).expect("follow");
    assert!(
        matches!(look, TickOutcome::Following { term: 2, .. }),
        "{look:?}"
    );
    assert_eq!(s.named, None);
}

#[test]
fn the_bound_takes_release_put_back_behind_another_take_held_is_waited_out() {
    // Seeing another take ends the nomination even if the original release reappears within
    // one renew deadline of last seeing the original take held.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut s = named_at(&lease, t0);
    let left = lease.clone().read().expect("read").expect("the release");
    lease.lose();
    let _x = taken_again(&lease, t0 + S / 2);
    let look = s.tick(t0 + S).expect("follow");
    assert!(
        matches!(look, TickOutcome::Following { term: 1, .. }),
        "{look:?}"
    );
    let held = lease.clone().read().expect("read").expect("the take");
    let written = lease.clone().write(Some(&held), &left);
    assert_eq!(written.expect("a write"), ConditionalWriteOutcome::Done);
    let back = t0 + S + S / 2;
    for wait in [Duration::ZERO, S / 2 - Duration::from_micros(1)] {
        assert_eq!(
            s.tick(back + wait).expect("look"),
            TickOutcome::Gone { term: 1 },
            "{wait:?}"
        );
    }
    assert_eq!(
        s.tick(back + S / 2).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn which_releases_preserve_sync_or_match_a_nomination() {
    let mut standby = candidate(&MemoryLease::new(), "b@host:2");
    let at = Instant::now() + AHEAD;
    let held = held_by("a@host:1", 3, 3_000);
    standby.observe(Some(&held), at);
    named_held(&mut standby, held.term);
    let same = Some((held.holder.as_str(), held.term));
    for (term, stamp, released_by, synced, nominated) in [
        (3, 1, same, true, true),
        (4, 1, same, true, false),
        (2, 1, same, false, false),
        (3, 2, same, false, false),
        (3, 1, Some(("a@host:1", 2)), false, false),
        (4, 1, Some(("a@host:1", 4)), false, false),
        (3, 1, Some(("c@host:3", 3)), false, false),
        (3, 1, None, false, true),
        (4, 1, None, false, false),
        (3, 2, None, false, false),
        (0, 1, same, false, false),
        (0, 1, None, false, false),
        (0, 0, same, false, false),
        (0, 0, None, true, false),
    ] {
        let release = LeaseRecord {
            term,
            acquired_at_micros: stamp,
            released_by: released_by.map(|(holder, under)| (holder.to_owned(), under)),
            ..LeaseRecord::default()
        };
        assert_eq!(
            (
                standby.lease_take(Some(&release)).is_some(),
                standby.named_leave(&release, at)
            ),
            (synced, nominated),
            "{release:?}"
        );
    }
    for (renewed_at_micros, duration_ms) in [(1, 0), (0, 1)] {
        let partial = LeaseRecord {
            renewed_at_micros,
            duration_ms,
            ..LeaseRecord::default()
        };
        assert_eq!(standby.lease_take(Some(&partial)), None, "{partial:?}");
    }
}

#[test]
fn a_nomination_cannot_waive_an_unseen_holders_wait_at_the_same_stamp() {
    let mut lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut c = candidate(&lease, "c@host:3");
    c.tick(t0).expect("c takes the lease");
    let earlier = LeaseRecord {
        holder: "a@host:1".to_owned(),
        ..c.observed().expect("the take").clone()
    };
    assert!(c.release().expect("c releases inside its wait"));
    let released = c.observed().expect("the release");
    lease.write(Some(released), &earlier).expect("a's take");
    let mut b = follows(&lease, "b@host:2", t0);
    named_held(&mut b, 1);
    lease.write(Some(&earlier), released).expect("c's release");
    assert_eq!(
        b.tick(t0 + S).expect("a look"),
        TickOutcome::Gone { term: 1 }
    );
}

/// A different holder after record loss means a different take even if term and stamp match.
#[test]
fn a_nominee_that_reads_another_holder_under_the_same_term_and_stamp_waits_its_release() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let record = |holder: &str, duration_ms| LeaseRecord {
        holder: holder.to_owned(),
        term: 1,
        acquired_at_micros: 7,
        renewed_at_micros: 7,
        duration_ms,
        ..LeaseRecord::default()
    };
    let write = |record: &LeaseRecord| {
        let mut backend = lease.clone();
        let current = backend.read().expect("read");
        let written = backend.write(current.as_ref(), record).expect("write");
        assert_eq!(written, ConditionalWriteOutcome::Done);
    };
    write(&record("a@host:1", 3_000));
    let mut c = follows(&lease, "c@host:3", t0);
    named_held(&mut c, 1);
    lease.lose();
    write(&record("b@host:2", 3_000));
    let seen = c.tick(t0 + S).expect("a look");
    assert!(
        matches!(seen, TickOutcome::Following { term: 1, .. }),
        "{seen:?}"
    );
    write(&record("", STATED));
    assert_eq!(
        c.tick(t0 + 2 * S).expect("a look"),
        TickOutcome::Gone { term: 1 },
        "b's release is no leave of the take c's word is bound to"
    );
}

#[test]
fn a_word_for_another_holders_take_under_the_term_seen_binds_nothing() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let write = |holder: &str, term, stamp, duration_ms| {
        let record = LeaseRecord {
            holder: holder.to_owned(),
            term,
            acquired_at_micros: stamp,
            renewed_at_micros: stamp,
            duration_ms,
            ..LeaseRecord::default()
        };
        let mut backend = lease.clone();
        let current = backend.read().expect("read");
        let written = backend.write(current.as_ref(), &record).expect("write");
        assert_eq!(written, ConditionalWriteOutcome::Done);
    };
    write("a@host:1", 1, 7, 3_000);
    let mut s = follows(&lease, "s@host:4", t0);
    lease.lose();
    write("b@host:2", 2, 8, 3_000);
    lease.lose();
    write("c@host:3", 2, 9, 3_000);
    let seen = s.tick(t0 + S).expect("a look");
    assert!(
        matches!(seen, TickOutcome::Following { term: 2, .. }),
        "{seen:?}"
    );
    let b = Take {
        holder: "b@host:2".to_owned(),
        stamp: 8,
    };
    s.named_under(2, &b);
    write("", 2, 9, STATED);
    assert_eq!(
        s.tick(t0 + 2 * S).expect("a look"),
        TickOutcome::Gone { term: 2 },
        "c's release is no leave of b's take"
    );
}
