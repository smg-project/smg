//! Election transitions when the store answers every write.

use super::*;

#[test]
fn an_elector_alone_over_its_own_lease_leads_at_its_take() {
    // An elector with a private lease can rule out an unseen holder.
    let mut alone = Elector::alone("a@host:1", settings()).expect("valid settings");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(
        alone.tick(t0).expect("tick"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(alone.fence().leader_term(t0), Some(1));
    // Even an in-memory lease supplied by the caller may be shared through clones.
    let mut handed = candidate(&MemoryLease::new(), "b@host:2");
    assert_eq!(
        handed.tick(t0).expect("tick"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(handed.fence().leader_term(t0), None);
}

#[test]
fn a_candidate_takes_an_absent_lease_at_term_one_and_leads_a_renew_deadline_later() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("tick"), TickOutcome::Acquired { term: 1 });
    assert!(a.is_holder());
    let record = a.observed().expect("the record").clone();
    assert_eq!(record.holder, "a@host:1");
    assert_eq!(record.duration_ms, 3_000);
    assert_eq!(record.acquired_at_micros, record.renewed_at_micros);
    assert!(record.acquired_at_micros > 0);
    // An unseen holder may still lead for one renew deadline after the take.
    let fence = a.fence();
    assert_eq!(fence.leader_term(t0), None);
    assert_eq!(fence.term(), 1, "the term is on the frames from the take");
    // Without renewal the deadline coincides with the opening, leaving no window.
    assert_eq!(fence.leader_term(t0 + 2 * S), None, "no renewal landed");
    assert_eq!(
        a.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(fence.leader_term(t0 + S), None, "inside the renew deadline");
    // The clock alone can open and close the renewed window.
    assert_eq!(fence.turns_at(t0 + S), Some(t0 + 2 * S));
    assert_eq!(fence.turns_at(t0 + 2 * S), Some(t0 + 3 * S));
    assert_eq!(fence.turns_at(t0 + 3 * S), Some(t0 + 3 * S));
    let past = t0 + 3 * S + Duration::from_micros(1);
    assert_eq!(fence.turns_at(past), None);
    // The pair by one read is the two reads at one instant.
    for at in [t0 + S, t0 + 2 * S, t0 + 3 * S, past] {
        assert_eq!(
            fence.term_and_turn(at),
            (fence.leader_term(at), fence.turns_at(at))
        );
    }
    assert_eq!(
        fence.leader_term(t0 + 2 * S - Duration::from_micros(1)),
        None,
        "the instant before the opening"
    );
    assert_eq!(fence.leader_term(t0 + 2 * S), Some(1));
    assert_eq!(fence.leader_term(t0 + 3 * S), Some(1), "at the deadline");
    assert_eq!(
        fence.leader_term(t0 + 3 * S + Duration::from_micros(1)),
        None,
        "past the renew deadline the fence closes by itself"
    );
    // Renewing within the window extends its end and preserves its opening.
    assert_eq!(
        a.tick(t0 + 3 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(fence.leader_term(t0 + 2 * S), Some(1));
    assert_eq!(fence.leader_term(t0 + 5 * S), Some(1), "at the deadline");
    assert_eq!(
        fence.leader_term(t0 + 5 * S + Duration::from_micros(1)),
        None
    );
}

#[test]
fn a_candidate_takes_an_empty_record_and_leads_a_renew_deadline_later() {
    // An empty `Lease` manifest can replace a live record and reads as released at term zero.
    // No holder releases at zero because takes start at one and releases never lower the term.
    // A candidate that never saw a holder treats this like an absent record.
    let mut lease = MemoryLease::new();
    let empty = LeaseRecord::default();
    assert_eq!(
        lease.write(None, &empty).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("tick"), TickOutcome::Acquired { term: 1 });
    let fence = a.fence();
    assert_eq!(fence.leader_term(t0), None);
    assert_eq!(
        a.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(fence.leader_term(t0 + S), None, "inside the renew deadline");
    assert_eq!(
        a.tick(t0 + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(fence.leader_term(t0 + 2 * S), Some(1));
}

#[test]
fn a_follower_times_the_record_from_its_own_first_sight() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect("acquire");
    // The follower times the record on its own clock, independent of the writer's.
    let t1 = t0 + S / 2;
    assert_eq!(
        b.tick(t1).expect("tick"),
        TickOutcome::Following {
            holder: "a@host:1".to_string(),
            term: 1
        }
    );
    assert!(matches!(
        b.tick(t0 + 3 * S).expect("tick"),
        TickOutcome::Following { .. }
    ));
    assert!(matches!(
        b.tick(t1 + 3 * S - Duration::from_micros(1)).expect("tick"),
        TickOutcome::Following { .. }
    ));
    assert_eq!(
        b.tick(t1 + 3 * S).expect("tick"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(b.fence().leader_term(t1 + 3 * S), Some(2));
}

#[test]
fn a_stalled_holders_renewal_is_refused_by_the_moved_record() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect("acquire");
    b.tick(t0).expect("follow");
    assert_eq!(
        b.tick(t0 + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(
        a.fence().leader_term(t0 + 3 * S),
        None,
        "a fenced itself at 2 s"
    );
    assert_eq!(
        a.tick(t0 + 3 * S + S / 2).expect("the stalled renewal"),
        TickOutcome::Lost {
            term: 1,
            holder: "b@host:2".to_string()
        }
    );
    assert!(!a.is_holder());
    assert_eq!(a.fence().term(), 1, "the lost term stays on a's frames");
    assert_eq!(
        a.tick(t0 + 4 * S + S / 2).expect("tick"),
        TickOutcome::Following {
            holder: "b@host:2".to_string(),
            term: 2
        }
    );
    assert_eq!(
        b.tick(t0 + 4 * S).expect("renew"),
        TickOutcome::Renewed { term: 2 }
    );
}

#[test]
fn a_renewing_holder_keeps_its_lease_against_a_waiting_candidate() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    for i in 1..=10u32 {
        let now = t0 + i * S;
        assert_eq!(
            a.tick(now).expect("renew"),
            TickOutcome::Renewed { term: 1 }
        );
        assert!(matches!(
            b.tick(now).expect("follow"),
            TickOutcome::Following { term: 1, .. }
        ));
        assert_eq!(a.fence().leader_term(now), Some(1));
        assert_eq!(b.fence().leader_term(now), None);
    }
}

#[test]
fn a_release_inside_the_takes_wait_leaves_the_wait_to_the_next_candidate() {
    // An unseen holder may still lead. The next candidate times the remaining wait from
    // its first sight of the release.
    let lease = MemoryLease::new();
    let mut b = candidate(&lease, "b@host:2");
    let mut c = candidate(&lease, "c@host:3");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(b.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(matches!(
        c.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    assert!(b.release().expect("release"));
    let released = b.observed().expect("the release").clone();
    assert!(released.is_released());
    assert_eq!(released.duration_ms, 2_000);
    let saw = t0 + Duration::from_millis(1);
    assert_eq!(c.tick(saw).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(
        c.tick(saw + 2 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        c.tick(saw + 2 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(c.fence().leader_term(saw + 2 * S), Some(2));
}

#[test]
fn a_releaser_waits_out_its_own_release_from_the_writes_return() {
    // The supplied instant predates the read. Using it to time the release would shorten
    // the wait. The releaser must count from no earlier than the release write's return.
    let lease = MemoryLease::new();
    let mut b = candidate(&lease, "b@host:2");
    let before = Instant::now();
    thread::sleep(Duration::from_millis(20));
    assert_eq!(
        b.tick(before).expect("take"),
        TickOutcome::Acquired { term: 1 }
    );
    assert!(b.release().expect("release"));
    let released = Instant::now();
    assert_eq!(
        b.tick(before + 2 * S).expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(b.fence().leader_term(before + 2 * S), None);
    assert_eq!(
        b.tick(released + 2 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(b.fence().leader_term(released + 2 * S), Some(2));
}

#[test]
fn a_taker_whose_lease_went_waits_for_nothing() {
    // Loss and release both end the wait attached to this take.
    let mut lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(a.waits_to_lead());
    let own = a.observed().expect("the take's record").clone();
    let other = held_by("x@host:8", 2, 3_000);
    assert_eq!(
        lease.write(Some(&own), &other).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    assert!(matches!(
        a.tick(t0 + S).expect("look"),
        TickOutcome::Lost { term: 1, .. }
    ));
    assert!(!a.waits_to_lead());
    let mut b = candidate(&MemoryLease::new(), "b@host:2");
    assert_eq!(b.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(b.waits_to_lead());
    assert!(b.release().expect("release"));
    assert!(!b.waits_to_lead());
}

#[test]
fn a_released_lease_is_taken_at_once_with_the_next_term() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    // This leader owes no opening wait and names no successor, so its release carries no wait.
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { .. }
    ));
    assert!(a.release().expect("release"));
    assert!(!a.is_holder());
    assert_eq!(
        a.fence().leader_term(t0),
        None,
        "released: the fence closes now"
    );
    assert!(!a.release().expect("a second release"), "nothing held");
    let record = b.observed().expect("b's last read");
    assert_eq!(record.holder, "a@host:1", "b has not looked again yet");
    assert_eq!(
        b.tick(t0 + Duration::from_millis(1)).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(
        b.fence().leader_term(t0 + Duration::from_millis(1)),
        Some(2),
        "a holder's release is led at once"
    );
    assert!(
        a.observed().expect("a's last write").is_released(),
        "a's last sight of the record is its own release"
    );
}

#[test]
fn a_restart_under_the_same_identity_takes_the_term_above() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let acquired_at = {
        let mut a = candidate(&lease, "a@host:1");
        a.tick(t0).expect("acquire");
        a.observed().expect("the record").acquired_at_micros
    };
    // The same identity may still have a live writer. Wait a full record duration without
    // change from first sight, then take a new term.
    let mut again = candidate(&lease, "a@host:1");
    let first_sight = t0 + S / 10;
    assert_eq!(
        again.tick(first_sight).expect("look"),
        TickOutcome::Following {
            holder: "a@host:1".to_string(),
            term: 1
        },
        "not yet: the earlier run may still be writing"
    );
    assert!(matches!(
        again
            .tick(first_sight + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Following { .. }
    ));
    assert_eq!(
        again.tick(first_sight + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    let record = again.observed().expect("the record");
    assert_eq!(record.term, 2);
    assert!(
        record.acquired_at_micros > acquired_at,
        "a take in every field"
    );
    assert_eq!(record.acquired_at_micros, record.renewed_at_micros);
    assert_eq!(again.fence().leader_term(first_sight + 3 * S), Some(2));
}

#[test]
fn a_restart_takes_only_once_the_stalled_earlier_runs_fence_is_closed() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut earlier = candidate(&lease, "a@host:1");
    earlier.lead_at(t0);
    assert_eq!(
        earlier.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    // One quiet renew period could still leave the previous run's fence open.
    let mut again = candidate(&lease, "a@host:1");
    let first_sight = t0 + S + S / 10;
    assert!(matches!(
        again.tick(first_sight).expect("look"),
        TickOutcome::Following { .. }
    ));
    let deadline = t0 + S + 2 * S;
    assert_eq!(earlier.fence().leader_term(deadline), Some(1));
    assert!(matches!(
        again.tick(deadline).expect("look"),
        TickOutcome::Following { .. }
    ));
    assert_eq!(again.fence().leader_term(deadline), None);
    assert!(matches!(
        again
            .tick(first_sight + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Following { .. }
    ));
    assert_eq!(
        again.tick(first_sight + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(earlier.fence().leader_term(first_sight + 3 * S), None);
    assert_eq!(again.fence().leader_term(first_sight + 3 * S), Some(2));
}

#[test]
fn terms_only_grow_across_takes_and_releases() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    let mut c = candidate(&lease, "c@host:3");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    a.release().expect("release");
    assert_eq!(
        b.tick(t0 + S).expect("tick"),
        TickOutcome::Acquired { term: 2 }
    );
    c.tick(t0 + S).expect("c sees b");
    assert_eq!(
        c.tick(t0 + 4 * S).expect("b expired for c"),
        TickOutcome::Acquired { term: 3 }
    );
    c.release().expect("release");
    assert_eq!(
        a.tick(t0 + 5 * S).expect("tick"),
        TickOutcome::Acquired { term: 4 }
    );
    assert_eq!(
        b.tick(t0 + 5 * S).expect("b's stalled renewal"),
        TickOutcome::Lost {
            term: 2,
            holder: "a@host:1".to_string()
        }
    );
}

#[test]
fn a_release_past_the_takes_opening_hands_on_no_wait() {
    // After one renew deadline from the take's write, an unseen holder can no longer lead.
    let settings = ElectionSettings {
        duration: Duration::from_millis(60),
        renew_period: Duration::from_millis(10),
        renew_deadline: Duration::from_millis(40),
    };
    let lease = MemoryLease::new();
    let mut b = Elector::new(Box::new(lease.clone()), "b@host:2", settings).expect("settings");
    let take = b.tick(Instant::now()).expect("take");
    assert_eq!(take, TickOutcome::Acquired { term: 1 });
    assert!(b.waits_to_lead());
    // No step since the take: the clock alone ends the wait.
    thread::sleep(settings.renew_deadline);
    assert!(!b.waits_to_lead(), "the wait ended at its instant");
    assert!(b.release().expect("release"));
    let released = b.observed().expect("the release").clone();
    assert!(released.is_released());
    assert_eq!(released.duration_ms, 0);
    let mut c = Elector::new(Box::new(lease.clone()), "c@host:3", settings).expect("settings");
    let now = Instant::now();
    assert_eq!(
        c.tick(now).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(c.fence().leader_term(now), Some(2));
}

#[test]
fn a_holder_told_to_leave_releases_and_takes_nothing_for_the_duration_its_record_said() {
    // The hold starts at the step-down request and lasts the holder's recorded lease duration.
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let word = t0 + S / 2;
    assert!(a.step_down(None, word).expect("the release"));
    assert!(!a.is_holder());
    assert_eq!(a.fence().leader_term(word), None, "closed at the word");
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        (stored.holder.as_str(), stored.term, stored.duration_ms),
        ("", 1, 0),
        "a holder's release under its own term"
    );
    for wait in [Duration::ZERO, S, 3 * S - Duration::from_micros(1)] {
        assert_eq!(
            a.tick(word + wait).expect("look"),
            TickOutcome::Waiting { term: 1 },
            "{wait:?}"
        );
    }
    assert_eq!(
        a.tick(word + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(a.fence().leader_term(word + 3 * S), Some(2));
    assert_eq!(
        a.tick(word + 4 * S).expect("renew"),
        TickOutcome::Renewed { term: 2 }
    );
}

#[test]
fn a_replica_whose_hold_ended_over_a_release_that_still_says_a_duration_reads_it_gone() {
    // Once the local hold expires, the other release's outstanding wait gives `Gone` again.
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let word = t0 + S / 2;
    assert!(a.step_down(None, word).expect("the release"));
    let own = lease.clone().read().expect("read").expect("the record");
    let later = LeaseRecord {
        term: 2,
        renewed_at_micros: own.renewed_at_micros + 1,
        duration_ms: 60_000,
        ..own.clone()
    };
    assert_eq!(
        lease.clone().write(Some(&own), &later).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    assert_eq!(
        a.tick(word + S).expect("look"),
        TickOutcome::Waiting { term: 2 }
    );
    assert_eq!(
        a.tick(word + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Waiting { term: 2 }
    );
    assert_eq!(
        a.tick(word + 3 * S).expect("look"),
        TickOutcome::Gone { term: 2 }
    );
    assert!(!a.is_holder());
}

#[test]
fn a_standby_takes_a_stepped_down_holders_lease_at_its_next_look() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    let word = t0 + S / 2;
    assert!(a.step_down(None, word).expect("the release"));
    assert_eq!(
        b.tick(word).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(b.fence().leader_term(word), Some(2));
    // Following a new holder does not cancel the previous holder's local hold.
    assert!(matches!(
        a.tick(word + S).expect("follow"),
        TickOutcome::Following { term: 2, .. }
    ));
    assert!(b.release().expect("the taker's stop"));
    assert_eq!(
        a.tick(word + 2 * S).expect("look"),
        TickOutcome::Waiting { term: 2 }
    );
    assert_eq!(
        a.tick(word + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 3 }
    );
}

#[test]
fn a_term_told_to_a_holder_goes_into_the_record_it_releases() {
    // Carrying the higher term into the release forces the next take above it.
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    let word = t0 + S / 2;
    assert!(a.step_down(Some(7), word).expect("the release"));
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        (stored.holder.as_str(), stored.term, stored.duration_ms),
        ("", 7, 0)
    );
    assert_eq!(
        a.tick(word).expect("look"),
        TickOutcome::Waiting { term: 7 }
    );
    assert_eq!(
        b.tick(word).expect("take"),
        TickOutcome::Acquired { term: 8 }
    );
    assert_eq!(b.fence().leader_term(word), Some(8));
}

#[test]
fn an_elector_alone_told_a_term_takes_above_it_at_its_next_step() {
    // Only this elector can take its private lease, so stepping down imposes no hold.
    let mut a = Elector::alone("a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    assert!(a.step_down(Some(5), t0 + S).expect("the word"));
    assert_eq!(a.fence().leader_term(t0 + S), None);
    assert_eq!(
        a.tick(t0 + S).expect("take"),
        TickOutcome::Acquired { term: 6 }
    );
    assert_eq!(a.fence().leader_term(t0 + S), Some(6));
}

#[test]
fn a_word_inside_the_takes_wait_hands_the_wait_on_as_a_stop_does() {
    // Stepping down before opening passes on the remaining wait just as stopping does.
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(a.waits_to_lead());
    assert!(a.step_down(None, t0 + S).expect("the word"));
    let released = a.observed().expect("the release").clone();
    assert!(released.is_released());
    assert_eq!(released.duration_ms, 1_000);
    assert!(!a.waits_to_lead());
    // The local hold applies even when the replica sees its own release.
    assert_eq!(
        a.tick(t0 + S + Duration::from_millis(1)).expect("a step"),
        TickOutcome::Waiting { term: 1 }
    );
    // `Waiting` reflects the higher term even if `step_down` reports no new release.
    assert!(!a
        .step_down(Some(5), t0 + S + Duration::from_millis(2))
        .expect("a word"));
    assert_eq!(
        a.tick(t0 + S + Duration::from_millis(3)).expect("a step"),
        TickOutcome::Waiting { term: 5 }
    );
    let mut b = candidate(&MemoryLease::new(), "b@host:2");
    assert_eq!(b.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(b.step_down(None, t0 + 2 * S).expect("the word"));
    assert_eq!(b.observed().expect("the release").duration_ms, 0);
}

#[test]
fn a_higher_term_said_after_the_release_goes_into_the_released_record() {
    // Each successful raise must update the observed release for the next conditional write.
    // The next take must clear all three gateways' term floors.
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    let word = t0 + S / 2;
    assert!(a.step_down(Some(5), word).expect("the release"));
    assert!(!a.step_down(Some(9), word).expect("the term is written"));
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        (stored.holder.as_str(), stored.term, stored.duration_ms),
        ("", 9, 0)
    );
    assert!(!a.step_down(Some(12), word).expect("the term is written"));
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        (stored.holder.as_str(), stored.term, stored.duration_ms),
        ("", 12, 0)
    );
    assert!(!a.step_down(Some(12), word).expect("no write"));
    assert!(!a.step_down(Some(7), word).expect("no write"));
    assert_eq!(lease.clone().read().expect("read"), Some(stored));
    assert_eq!(
        a.tick(word).expect("look"),
        TickOutcome::Waiting { term: 12 }
    );
    assert_eq!(
        b.tick(word).expect("take"),
        TickOutcome::Acquired { term: 13 }
    );
    assert_eq!(b.fence().leader_term(word), Some(13));
}

#[test]
fn a_term_said_over_a_release_that_moved_is_counted_and_writes_nothing() {
    // Once another holder takes the lease, the gateway can report the higher term directly to it.
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    let word = t0 + S / 2;
    assert!(a.step_down(Some(5), word).expect("the release"));
    assert_eq!(
        b.tick(word).expect("take"),
        TickOutcome::Acquired { term: 6 }
    );
    assert!(!a.step_down(Some(9), word).expect("the record moved"));
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!((stored.holder.as_str(), stored.term), ("b@host:2", 6));
    assert_eq!(a.highest_term(), 9);
}

#[test]
fn a_term_said_over_a_record_gone_for_the_run_writes_nothing() {
    // A restored release below the last held term counts as record loss for this candidate.
    // Raising its term during the wait could make it look voluntary and allow a second
    // leader while the holder's fence may still be open.
    let lease = MemoryLease::new();
    let mut w = candidate(&lease, "w@host:1");
    let t0 = Instant::now() + AHEAD;
    w.lead_at(t0);
    let mut x = candidate(&lease, "x@host:2");
    let mut c = candidate(&lease, "c@host:3");
    x.tick(t0).expect("follow");
    assert!(w.step_down(Some(4), t0 + S).expect("the release"));
    let released = lease.clone().read().expect("read").expect("the release");
    let took = x.tick(t0 + S).expect("take");
    assert!(matches!(took, TickOutcome::Acquired { .. }), "{took:?}");
    c.tick(t0 + 2 * S).expect("follow");
    x.tick(t0 + 2 * S).expect("renew");
    let held = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        lease
            .clone()
            .write(Some(&held), &released)
            .expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let at = t0 + 3 * S;
    let gone = c.tick(at).expect("look");
    assert!(!matches!(gone, TickOutcome::Acquired { .. }), "{gone:?}");
    let said = held.term;
    assert!(!c.step_down(Some(said), at).expect("the word"));
    assert_eq!(lease.clone().read().expect("read"), Some(released));
    assert_eq!(c.highest_term(), said);
    let next = c.tick(at).expect("look");
    assert!(!matches!(next, TickOutcome::Acquired { .. }), "{next:?}");
    assert_eq!(c.fence().leader_term(at), None);
    assert_eq!(x.fence().leader_term(at), Some(said));
}

#[test]
fn a_term_at_or_under_a_holders_own_and_a_word_to_a_candidate_move_no_lease() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    assert!(!a.step_down(Some(1), t0).expect("no write"));
    assert_eq!(
        a.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(a.fence().leader_term(t0 + S), Some(1));
    // A candidate counts the reported term without acquiring a step-down hold.
    assert!(!b.step_down(Some(7), t0 + S).expect("no write"));
    assert!(!b.step_down(None, t0 + S).expect("no write"));
    assert!(a.release().expect("the holder's stop"));
    assert_eq!(
        b.tick(t0 + S).expect("take"),
        TickOutcome::Acquired { term: 8 }
    );
}

#[test]
fn a_take_that_would_reach_the_term_ceiling_is_an_error_at_every_step() {
    let free = LeaseRecord {
        holder: String::new(),
        ..held_by("x@host:9", TERM_CEILING - 2, 0)
    };
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &free).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(
        b.tick(t0).expect("the last term"),
        TickOutcome::Acquired {
            term: TERM_CEILING - 1
        }
    );
    assert!(b.release().expect("the stop"));
    let mut c = candidate(&lease, "c@host:3");
    for step in 1..=2 {
        let err = c.tick(t0 + step * S).expect_err("no term is left");
        assert_eq!(
            err.to_string(),
            format!(
                "election term: the next term {TERM_CEILING} is not below the ceiling {TERM_CEILING}"
            )
        );
        assert!(!c.is_holder());
    }
    let stored = lease.clone().read().expect("read").expect("the record");
    assert!(stored.is_released(), "nothing was written");
}

#[test]
fn a_take_over_the_largest_term_a_record_can_say_is_the_term_error() {
    // An externally written maximum term must never wrap to an eligible term.
    let free = LeaseRecord {
        holder: String::new(),
        ..held_by("x@host:9", u64::MAX, 0)
    };
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &free).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let refused = b
        .tick(Instant::now() + AHEAD)
        .expect_err("no term is left to take");
    assert!(matches!(refused, ElectError::Term(u64::MAX)), "{refused}");
    assert!(!b.is_holder());
    let stored = lease.clone().read().expect("read").expect("the record");
    assert!(stored.is_released(), "nothing was written");
}

#[test]
fn a_step_handed_an_earlier_instant_leaves_the_latest_one_standing() {
    // An out-of-order step cannot rewind the clock used to check the wait.
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert_eq!(
        a.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(a.waits_to_lead());
    assert_eq!(
        a.tick(t0 + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(!a.waits_to_lead());
    assert_eq!(
        a.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(!a.waits_to_lead(), "the opening stays passed");
}

#[test]
fn a_taker_stopped_at_half_its_wait_hands_on_the_half_it_still_owed() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    // Round the remaining fractional millisecond up so the next take cannot lead early.
    let stopped = t0 + S + Duration::from_micros(1);
    assert_eq!(
        a.tick(stopped).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(a.waits_to_lead());
    assert!(a.release().expect("the stop"));
    let released = lease.clone().read().expect("read").expect("the record");
    assert!(released.is_released());
    assert_eq!(released.duration_ms, 1_000);
    let saw = t0 + S + Duration::from_millis(1);
    assert_eq!(b.tick(saw).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(
        b.tick(saw + S - Duration::from_micros(1)).expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        b.tick(saw + S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(b.fence().leader_term(saw + S), Some(2));
    assert!(!b.waits_to_lead());
}

#[test]
fn a_release_after_the_lease_moved_answers_false() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect("acquire");
    assert!(a.waits_to_lead());
    b.tick(t0).expect("follow");
    assert_eq!(
        b.tick(t0 + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(
        !a.release().expect("nothing to give up"),
        "the lease is b's"
    );
    assert!(!a.is_holder());
    assert!(!a.waits_to_lead(), "the wait went with the lease");
    assert_eq!(
        lease
            .clone()
            .read()
            .expect("read")
            .expect("the record")
            .holder,
        "b@host:2"
    );
}

#[test]
fn a_term_said_that_leaves_none_to_take_is_refused_before_it_is_counted() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    for said in [TERM_CEILING - 1, TERM_CEILING, u64::MAX] {
        let refused = a
            .step_down(Some(said), t0)
            .expect_err("no term is left to take");
        assert!(
            matches!(refused, ElectError::Term(next) if next == said.saturating_add(1)),
            "{refused}"
        );
    }
    assert!(a.is_holder());
    assert_eq!(a.fence().leader_term(t0), Some(1));
    assert_eq!(
        a.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    // The highest term a word may say leaves the last one to take.
    assert!(a
        .step_down(Some(TERM_CEILING - 2), t0 + S)
        .expect("the word"));
    let released = a.observed().expect("the release").clone();
    assert_eq!(released.term, TERM_CEILING - 2);
}
