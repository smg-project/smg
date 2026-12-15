//! A leave that names a successor: the wait its release states, and who
//! waits it. A standby that read the name takes with none of that wait.
//! Every other release is waited out by such a standby too.

use super::{
    uncertain_writes::{Failing, Interposed},
    *,
};

/// The wait a named leave states under the cases' settings: half a renew
/// period, in the record's milliseconds.
const STATED: u64 = 500;

/// What the store holds: the holder, the term and the duration its record
/// says.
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

/// A standby that follows the leader of term 1 at `t0`: it saw that
/// leader's record held, under a term it had not counted before.
fn follows(lease: &MemoryLease, identity: &str, t0: Instant) -> Elector {
    let mut standby = candidate(lease, identity);
    let look = standby.tick(t0).expect("follow");
    let following = matches!(look, TickOutcome::Following { term: 1, .. });
    assert!(following, "{look:?}");
    standby
}

/// The leader's leave at `word` for a successor it names, as the election
/// thread makes it: the word of the name, then the leave.
fn names_and_leaves(a: &mut Elector, word: Instant) {
    assert!(a.names_a_successor(), "its take owes nothing");
    assert!(a.step_down(None, word).expect("the release"));
}

#[test]
fn a_named_leave_states_half_a_renew_period_and_the_named_standby_waits_none_of_it() {
    // The plain order: each standby is a run that starts under the
    // standing leader, so it counted no term before that leader's.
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
    // A standby that read no name waits the release out.
    assert_eq!(c.tick(word).expect("look"), TickOutcome::Gone { term: 1 });
    // The named one takes at its step, by the election's own take: the
    // next term, led at once.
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
    // The leader says the name where it ends its streams, behind the
    // release's write. So the named standby's own step can read the
    // release first: it waits as every candidate does. The word that
    // follows binds to the take seen held last, and the next step takes.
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
    // The word is the leader's own, told to every standby alike: it asks
    // nothing of who is named. The named standby is gone. Another that
    // read its name steps one renew period behind the word, by the
    // election thread's order. That step is its first sight of the
    // release, and it takes there, where one that read no name waits.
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
    // Each read the release, and each skips its wait. A take is a write
    // conditional on the record its run read, so one lands. The other
    // run reads that take held, and its word ends.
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
    // The other standby's take, written between this one's read of the
    // release and its own write.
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
    // A take with no holder to wait for covers a holder nobody saw, to
    // its opening. Its leave names nobody: the release says what the take
    // still owed, and no stated wait beside it.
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
    // The named standby is gone: it steps no more. A candidate that read
    // no name waits the stated wait from its first sight of the release:
    // a standby whose stream did not stand, or one of an earlier build,
    // the named one among them.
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
    // Nobody takes the named leave's release. The replica that left takes
    // it back behind its hold, and its next leave names nobody: the
    // record says no wait.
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

    // An elector alone has no standby to name, and its own next take
    // would wait out what it wrote.
    let mut alone = Elector::alone("a@host:1", settings()).expect("settings");
    alone.lead_at(t0);
    assert!(alone.names_a_successor(), "its leave names, with no wait");
    assert!(alone.step_down(None, t0 + S).expect("the release"));
    let said = alone.observed().map(|record| record.duration_ms);
    assert_eq!(said, Some(0));
}

/// A leader over a store whose writes can fail, at `t0`, with the count of
/// writes that fail next.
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
    // The named leave's release fails, and its answer is told all the
    // same. Then the leader is told a term above its own: its release
    // lands under that term. The word says term 1, so the named standby
    // waits as every candidate does.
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

/// A run that never saw the lease takes the absent record at `at`, under
/// term 1 again: a take that waits to lead. It is stamped by another wall
/// microsecond than the first take of term 1.
fn taken_again(lease: &MemoryLease, at: Instant) -> Elector {
    thread::sleep(Duration::from_millis(1));
    let mut x = candidate(lease, "x@host:9");
    assert_eq!(x.tick(at).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(x.waits_to_lead(), "a take with no holder to wait for");
    x
}

#[test]
fn another_runs_release_under_the_same_term_number_is_waited_out_by_the_named_standby() {
    // The leader of term 1 names its standby and leaves. The record is
    // lost, and a run that never saw term 1 takes it again: a holder
    // nobody saw may lead until that take's opening. Stopped inside its
    // wait, it releases under term 1 and says what it owed. That release
    // is not the leave of the take that named the standby, so the standby
    // waits it out.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = leads(&lease, t0);
    let mut s = follows(&lease, "b@host:2", t0);
    let word = t0 + S / 2;
    names_and_leaves(&mut a, word);
    named_held(&mut s, 1);
    lease.lose();
    let mut x = taken_again(&lease, word);
    // Stopped at its take's own instant, it owed the whole of its wait:
    // one renew deadline.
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
    // The standby saw term 1 held under its leader's take, and then under
    // another run's, taken over a lost record. A name under term 1 that
    // reaches it behind that sight binds to neither take.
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
    // The standby's first sight of the lease is a release under term 1
    // that says a wait: it counts the term. The record is lost, and a run
    // that never saw term 1 takes it again and leads. The standby follows
    // that leader under a term it had counted already, and saw it held
    // under that one take alone. A name under term 1 binds to nothing.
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
    // A hand leaves the record released under a term below the one the
    // standby saw held last: no holder's release, and no leave of the
    // take that named it. It waits the duration of the record it saw
    // held, and its take leads one renew deadline later.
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
    // The standby led term 1 and left on a word: it takes nothing for one
    // lease duration. The replica that took term 2 names it and leaves
    // late inside that hold. The standby's hold stands. At its end the
    // word still does: the standby takes, where the release's own wait
    // runs a quarter of a second on for one that read no name.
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

/// The standby of a leader of term 1 that named it and left half a second
/// past `t0`. Its last sight of the leader's take held is at `t0`, and the
/// word is bound.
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
    // One renew deadline after its last sight of the take held, to the
    // instant, the word still stands.
    let t0 = Instant::now() + AHEAD;
    let lapse = t0 + 2 * S;
    let mut s = named_at(&MemoryLease::new(), t0);
    assert_eq!(
        s.tick(lapse).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    // Past it the release is any candidate's: the standby waits what the
    // record says, from its own first sight.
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
    // Another candidate takes the named leave's release behind its wait.
    // The named standby's sight of that take held ends its word.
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
    // The named standby sees another take held: a run that never saw term
    // 1 took it again over a lost record. Then a hand puts the named
    // leader's release back, inside one renew deadline of the standby's
    // last sight of that leader's take. The sight of the other take ended
    // the word, so the standby waits the release out.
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

/// A nominee bound to a's take reads b holding the lease under the same
/// term and acquire stamp, after a's record was lost: that is another take,
/// and its release is waited out as any other's.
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

/// A word told late, for b's take under term 2, reaches a standby that
/// saw c take term 2 after a lost record: the word binds nothing, and c's
/// release is waited out as any other's.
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
