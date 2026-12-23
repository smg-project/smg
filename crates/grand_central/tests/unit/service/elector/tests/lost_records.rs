use super::*;

#[test]
fn a_take_of_a_record_that_vanished_leads_a_renew_deadline_later() {
    let mut lease = MemoryLease::new();
    let held = held_by("x@host:8", 1, 3_000);
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    lease.lose();
    assert_eq!(b.tick(t0 + S).expect("look"), TickOutcome::Gone { term: 1 });
    let took = t0 + 4 * S;
    assert_eq!(
        b.tick(took).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    let fence = b.fence();
    assert_eq!(fence.leader_term(took), None);
    assert_eq!(
        b.tick(took + S).expect("renew"),
        TickOutcome::Renewed { term: 2 }
    );
    assert_eq!(fence.leader_term(took + S), None);
    assert_eq!(
        b.tick(took + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 2 }
    );
    assert_eq!(fence.leader_term(took + 2 * S), Some(2));
}

#[test]
fn a_replica_started_while_a_live_holders_record_is_gone_leads_after_that_holders_fence() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    lease.lose();
    let mut c = candidate(&lease, "c@host:3");
    let took = t0 + S / 10;
    assert_eq!(
        c.tick(took).expect("take"),
        TickOutcome::Acquired { term: 1 }
    );
    let (holders, takers) = (a.fence(), c.fence());
    assert_eq!(
        c.tick(took + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(holders.leader_term(t0 + 2 * S), Some(1));
    assert_eq!(takers.leader_term(t0 + 2 * S), None);
    assert_eq!(
        c.tick(took + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(holders.leader_term(took + 2 * S), None);
    assert_eq!(takers.leader_term(took + 2 * S), Some(1));
}

#[test]
fn a_record_removed_again_before_a_waiter_saw_its_taker_has_one_leader() {
    let mut lease = MemoryLease::new();
    let held = held_by("a@host:1", 1, 3_000);
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let (mut b, mut c) = (candidate(&lease, "b@host:2"), candidate(&lease, "c@host:3"));
    let t0 = Instant::now() + AHEAD;
    for waiter in [&mut b, &mut c] {
        assert!(matches!(
            waiter.tick(t0).expect("follow"),
            TickOutcome::Following { term: 1, .. }
        ));
    }
    lease.lose();
    for waiter in [&mut b, &mut c] {
        assert_eq!(
            waiter.tick(t0 + S).expect("look"),
            TickOutcome::Gone { term: 1 }
        );
    }
    let took = t0 + 4 * S;
    assert_eq!(
        b.tick(took).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    lease.lose();
    let again = took + S / 2;
    assert_eq!(
        c.tick(again).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(b.fence().leader_term(again), None);
    assert_eq!(c.fence().leader_term(again), None);
    assert_eq!(
        b.tick(took + S).expect("the renewal"),
        TickOutcome::Lost {
            term: 2,
            holder: "c@host:3".to_string()
        }
    );
    assert_eq!(
        c.tick(again + S).expect("renew"),
        TickOutcome::Renewed { term: 2 }
    );
    assert_eq!(c.fence().leader_term(again + S), None);
    assert_eq!(
        c.tick(again + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 2 }
    );
    assert_eq!(c.fence().leader_term(again + 2 * S), Some(2));
    assert_eq!(b.fence().leader_term(again + 2 * S), None);
}

#[test]
fn a_record_that_vanished_is_waited_out_and_taken_at_the_term_after_the_highest_seen() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    let mut a =
        Elector::new(Box::new(FileLease::new(&path)), "a@host:1", settings()).expect("settings");
    let mut b =
        Elector::new(Box::new(FileLease::new(&path)), "b@host:2", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    assert!(a.release().expect("release"));
    assert_eq!(
        b.tick(t0 + S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(matches!(
        a.tick(t0 + S + S / 2).expect("follow"),
        TickOutcome::Following { term: 2, .. }
    ));
    std::fs::remove_file(&path).expect("the deletion");
    let a_saw = t0 + S + 3 * S / 4;
    assert_eq!(a.tick(a_saw).expect("look"), TickOutcome::Gone { term: 2 });
    assert_eq!(a.observed(), None, "nobody is named");
    assert_eq!(
        b.fence().leader_term(a_saw),
        Some(2),
        "the holder still leads when the candidate first sees the loss"
    );
    assert_eq!(
        b.tick(t0 + 2 * S).expect("look"),
        TickOutcome::Lost {
            term: 2,
            holder: String::new()
        }
    );
    assert_eq!(
        b.tick(t0 + 3 * S).expect("look"),
        TickOutcome::Gone { term: 2 }
    );
    assert_eq!(
        a.tick(a_saw + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 2 },
        "the record's duration counts from a's first sight of the loss"
    );
    assert_eq!(
        a.tick(a_saw + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 3 }
    );
    assert!(matches!(
        b.tick(t0 + 5 * S).expect("follow"),
        TickOutcome::Following { term: 3, .. }
    ));
}

#[test]
fn an_emptied_lease_file_is_waited_out_as_a_deleted_one() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    let mut a =
        Elector::new(Box::new(FileLease::new(&path)), "a@host:1", settings()).expect("settings");
    let mut b =
        Elector::new(Box::new(FileLease::new(&path)), "b@host:2", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    assert!(matches!(
        b.tick(t0 + S / 2).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    std::fs::write(&path, b"").expect("the emptying");
    let b_saw = t0 + 3 * S / 4;
    assert_eq!(b.tick(b_saw).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(
        a.fence().leader_term(b_saw),
        Some(1),
        "the holder still leads when the candidate first sees the loss"
    );
    assert_eq!(
        b.tick(b_saw + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        a.fence().leader_term(b_saw + 3 * S),
        None,
        "the holder's fence closed inside the wait"
    );
    assert_eq!(
        b.tick(b_saw + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

fn cleared(lease: &MemoryLease, holder: &Elector) {
    let held = holder.observed().expect("the holder's record").clone();
    let cleared = LeaseRecord {
        holder: String::new(),
        ..held.clone()
    };
    let mut hand = lease.clone();
    assert_eq!(
        hand.write(Some(&held), &cleared).expect("a write"),
        ConditionalWriteOutcome::Done
    );
}

#[test]
fn a_record_cleared_in_place_under_a_live_holder_is_waited_out() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    cleared(&lease, &a);
    let saw = t0 + S / 2;
    assert_eq!(b.tick(saw).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(a.fence().leader_term(saw), Some(1));
    assert_eq!(b.fence().leader_term(saw), None);
    assert_eq!(
        a.tick(t0 + S).expect("the renewal"),
        TickOutcome::Lost {
            term: 1,
            holder: String::new()
        }
    );
    assert_eq!(a.fence().leader_term(t0 + S), None);
    assert_eq!(
        a.tick(t0 + 2 * S).expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        b.tick(saw + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        b.tick(saw + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn a_candidate_that_never_saw_the_lease_held_waits_out_a_record_cleared_in_place() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    cleared(&lease, &a);
    let mut c = candidate(&lease, "c@host:3");
    let saw = t0 + S / 2;
    assert_eq!(c.tick(saw).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(a.fence().leader_term(saw), Some(1));
    assert_eq!(c.fence().leader_term(saw), None);
    assert_eq!(
        c.tick(saw + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        c.tick(saw + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(a.fence().leader_term(saw + 3 * S), None);
    assert_eq!(c.fence().leader_term(saw + 3 * S), Some(2));
}

#[test]
fn a_record_cleared_in_place_under_a_passed_term_is_waited_out_for_its_own_duration() {
    let held = held_by("x@host:9", 4, 3_000);
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 4, .. }
    ));
    let late = LeaseRecord {
        holder: String::new(),
        ..held_by("y@host:8", 2, 5_000)
    };
    assert_eq!(
        lease.write(Some(&held), &late).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let saw = t0 + S;
    for wait in [Duration::ZERO, 3 * S, 5 * S - Duration::from_micros(1)] {
        let look = b.tick(saw + wait).expect("look");
        assert!(
            matches!(look, TickOutcome::Gone { .. }),
            "{wait:?}: {look:?}"
        );
    }
    assert_eq!(
        b.tick(saw + 5 * S).expect("take"),
        TickOutcome::Acquired { term: 5 }
    );
    let took = saw + 5 * S;
    assert_eq!(b.fence().leader_term(took), None);
    assert_eq!(
        b.tick(took + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 5 }
    );
    assert_eq!(b.fence().leader_term(took + 2 * S), Some(5));
}

#[test]
fn a_lease_replaced_by_an_empty_one_is_waited_out() {
    let held = held_by("x@host:9", 4, 3_000);
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 4, .. }
    ));
    let empty = LeaseRecord::default();
    assert_eq!(
        lease.write(Some(&held), &empty).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let saw = t0 + S;
    assert_eq!(b.tick(saw).expect("look"), TickOutcome::Gone { term: 4 });
    assert_eq!(
        b.tick(saw + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 4 }
    );
    assert_eq!(
        b.tick(saw + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 5 }
    );
    assert_eq!(b.fence().leader_term(saw + 3 * S), None);
    let own = b.observed().expect("the take's record").clone();
    assert_eq!(
        lease.write(Some(&own), &empty).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let again = saw + 4 * S;
    assert_eq!(
        b.tick(again).expect("look"),
        TickOutcome::Lost {
            term: 5,
            holder: String::new()
        }
    );
    assert_eq!(
        b.tick(again + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 5 }
    );
    assert_eq!(
        b.tick(again + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 6 }
    );
}

#[test]
fn a_take_past_a_record_lost_under_its_holder_takes_over_by_the_standbys_sync() {
    let held = held_by("x@host:8", 1, 3_000);
    for emptied in [false, true] {
        for (unsynced, over) in [
            (Some(false), Some(true)),
            (Some(true), Some(false)),
            (None, Some(false)),
        ] {
            let mut lease = MemoryLease::new();
            assert_eq!(
                lease.write(None, &held).expect("a write"),
                ConditionalWriteOutcome::Done
            );
            let mut b = candidate(&lease, "b@host:2");
            b.unsynced_at(move |_| unsynced);
            let t0 = Instant::now() + AHEAD;
            assert!(matches!(
                b.tick(t0).expect("follow"),
                TickOutcome::Following { term: 1, .. }
            ));
            if emptied {
                assert_eq!(
                    lease
                        .write(Some(&held), &LeaseRecord::default())
                        .expect("a write"),
                    ConditionalWriteOutcome::Done
                );
            } else {
                lease.lose();
            }
            let saw = t0 + S;
            assert_eq!(b.tick(saw).expect("look"), TickOutcome::Gone { term: 1 });
            assert_eq!(
                b.tick(saw + 5 * S).expect("take"),
                TickOutcome::Acquired { term: 2 }
            );
            assert_eq!(
                b.took_over(),
                over,
                "emptied: {emptied}, out of sync: {unsynced:?}"
            );
        }
    }
}

fn takes_within_minutes(b: &mut Elector, from: Instant) -> bool {
    (0..4).any(|minute| {
        let now = from + 60 * S * minute;
        matches!(b.tick(now).expect("a step"), TickOutcome::Acquired { .. })
    })
}

#[test]
fn a_take_counts_as_a_takeover_only_over_a_record_another_replica_wrote() {
    let own = "b@host:2";
    let other = "x@host:8";
    let released = |by: Option<&str>, term: u64| LeaseRecord {
        term,
        acquired_at_micros: 1,
        renewed_at_micros: 2,
        duration_ms: 1_000,
        released_by: by.map(|holder| (holder.to_owned(), term)),
        ..LeaseRecord::default()
    };
    let unnumbered = LeaseRecord {
        term: 0,
        ..held_by(other, 1, 1_000)
    };
    let cases = [
        (true, held_by(other, 3, 1_000)),
        (false, held_by(own, 3, 1_000)),
        (true, unnumbered),
        (true, released(Some(other), 3)),
        (false, released(Some(own), 3)),
        (true, released(None, 3)),
        (false, released(None, 0)),
    ];
    for (counted, record) in cases {
        let mut lease = MemoryLease::new();
        assert_eq!(
            lease.write(None, &record).expect("a write"),
            ConditionalWriteOutcome::Done
        );
        let mut b = candidate(&lease, own);
        assert!(
            takes_within_minutes(&mut b, Instant::now() + AHEAD),
            "{record:?}"
        );
        assert_eq!(b.took_over().is_some(), counted, "{record:?}");
    }
}

#[test]
fn a_take_counts_only_when_the_last_record_read_was_another_replicas() {
    type Change = fn(&MemoryLease, &LeaseRecord, &mut Elector, Instant);
    fn overwrite(lease: &MemoryLease, held: &LeaseRecord, record: &LeaseRecord) {
        let mut hand = lease.clone();
        assert_eq!(
            hand.write(Some(held), record).expect("a write"),
            ConditionalWriteOutcome::Done
        );
    }
    let cases: [(&str, Change, Option<bool>); 5] = [
        ("lost", |lease, _, _, _| lease.lose(), None),
        (
            "emptied",
            |lease, held, _, _| overwrite(lease, held, &LeaseRecord::default()),
            None,
        ),
        (
            "cleared in place",
            |lease, held, _, _| {
                let cleared = LeaseRecord {
                    holder: String::new(),
                    ..held.clone()
                };
                overwrite(lease, held, &cleared);
            },
            None,
        ),
        (
            "released under a reused term by another replica",
            |lease, held, _, _| {
                let released = LeaseRecord {
                    holder: String::new(),
                    duration_ms: 0,
                    acquired_at_micros: held.acquired_at_micros + 1,
                    ..held.clone()
                };
                overwrite(lease, held, &released);
            },
            Some(false),
        ),
        (
            "lost after another replica's release was read",
            |lease, held, a, t0| {
                let released = LeaseRecord {
                    holder: String::new(),
                    term: 2,
                    duration_ms: 0,
                    released_by: Some(("b@host:2".to_owned(), 2)),
                    ..held.clone()
                };
                overwrite(lease, held, &released);
                a.tick(t0 + S / 2).expect("read the release");
                lease.lose();
            },
            Some(false),
        ),
    ];
    for (name, change, counted) in cases {
        let lease = MemoryLease::new();
        let mut a = candidate(&lease, "a@host:1");
        let t0 = Instant::now() + AHEAD;
        a.lead_at(t0);
        let held = a.observed().expect("the holder's record").clone();
        change(&lease, &held, &mut a, t0);
        assert!(takes_within_minutes(&mut a, t0 + S), "{name}");
        assert_eq!(a.took_over(), counted, "{name}");
    }
}

#[test]
fn a_take_after_another_replicas_release_vanished_while_waiting_counts() {
    let released = LeaseRecord {
        term: 3,
        acquired_at_micros: 1,
        renewed_at_micros: 2,
        duration_ms: 1_000,
        released_by: Some(("x@host:8".to_owned(), 3)),
        ..LeaseRecord::default()
    };
    for emptied in [false, true] {
        let mut lease = MemoryLease::new();
        assert_eq!(
            lease.write(None, &released).expect("a write"),
            ConditionalWriteOutcome::Done
        );
        let mut b = candidate(&lease, "b@host:2");
        b.unsynced_at(|_| Some(true));
        let t0 = Instant::now() + AHEAD;
        assert!(!matches!(
            b.tick(t0).expect("read the release"),
            TickOutcome::Acquired { .. }
        ));
        if emptied {
            assert_eq!(
                lease
                    .write(Some(&released), &LeaseRecord::default())
                    .expect("a write"),
                ConditionalWriteOutcome::Done
            );
        } else {
            lease.lose();
        }
        assert!(takes_within_minutes(&mut b, t0 + S), "emptied: {emptied}");
        assert_eq!(b.took_over(), Some(false), "emptied: {emptied}");
        lease.lose();
        assert!(
            takes_within_minutes(&mut b, t0 + 300 * S),
            "emptied: {emptied}"
        );
        assert_eq!(b.took_over(), None, "emptied: {emptied}");
    }
}

#[test]
fn a_release_without_a_term_that_names_this_replica_is_its_own() {
    let release = |holder: &str, term: u64| LeaseRecord {
        term,
        acquired_at_micros: 1,
        renewed_at_micros: 2,
        duration_ms: 1_000,
        released_by: Some((holder.to_owned(), term)),
        ..LeaseRecord::default()
    };
    for (writer, counted) in [("b@host:2", false), ("x@host:8", true)] {
        let mut lease = MemoryLease::new();
        let other = release("x@host:8", 3);
        assert_eq!(
            lease.write(None, &other).expect("a write"),
            ConditionalWriteOutcome::Done
        );
        let mut b = candidate(&lease, "b@host:2");
        let t0 = Instant::now() + AHEAD;
        assert!(!matches!(
            b.tick(t0).expect("read the release"),
            TickOutcome::Acquired { .. }
        ));
        let restored = LeaseRecord {
            term: 0,
            ..release(writer, 3)
        };
        assert_eq!(
            lease.write(Some(&other), &restored).expect("a write"),
            ConditionalWriteOutcome::Done
        );
        assert!(takes_within_minutes(&mut b, t0 + S), "{writer}");
        assert_eq!(b.took_over().is_some(), counted, "{writer}");
    }
}

#[test]
fn a_take_of_the_lease_this_replica_released_is_no_takeover() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    assert!(a.release().expect("a release"));
    assert!(takes_within_minutes(&mut a, t0 + 60 * S));
    assert_eq!(a.took_over(), None);
}

#[test]
fn a_candidate_that_never_saw_the_lease_held_takes_an_empty_one_at_once() {
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &LeaseRecord::default()).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert_eq!(a.took_over(), None);
}

#[test]
fn a_release_at_the_held_term_is_taken_at_once_by_a_run_that_saw_a_higher_term() {
    let mut lease = MemoryLease::new();
    let (first, fallen) = (held_by("x@host:8", 5, 3_000), held_by("y@host:9", 3, 3_000));
    assert_eq!(
        lease.write(None, &first).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 5, .. }
    ));
    assert_eq!(
        lease.write(Some(&first), &fallen).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    assert!(matches!(
        b.tick(t0 + S).expect("follow"),
        TickOutcome::Following { term: 3, .. }
    ));
    let released = LeaseRecord {
        holder: String::new(),
        duration_ms: 0,
        renewed_at_micros: 2,
        ..fallen.clone()
    };
    assert_eq!(
        lease.write(Some(&fallen), &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    assert_eq!(
        b.tick(t0 + S + Duration::from_millis(1)).expect("take"),
        TickOutcome::Acquired { term: 6 },
        "at once, above the highest term this run saw"
    );
}

#[test]
fn a_held_record_under_a_lower_term_is_no_loss_and_its_own_loss_is_waited_from_that_sight() {
    let mut lease = MemoryLease::new();
    let (first, fallen) = (held_by("x@host:8", 5, 3_000), held_by("y@host:9", 3, 3_000));
    assert_eq!(
        lease.write(None, &first).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 5, .. }
    ));
    assert_eq!(
        lease.write(Some(&first), &fallen).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    assert!(matches!(
        b.tick(t0 + S).expect("follow"),
        TickOutcome::Following { term: 3, .. }
    ));
    lease.lose();
    let saw = t0 + 2 * S;
    assert_eq!(b.tick(saw).expect("look"), TickOutcome::Gone { term: 3 });
    assert_eq!(
        b.tick(saw + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 3 },
        "the duration counts from the first sight of the loss"
    );
    assert_eq!(
        b.tick(saw + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 6 },
        "above the highest term this run saw"
    );
}

#[test]
fn a_lost_record_is_waited_out_for_its_own_duration_not_the_waiters() {
    let mut lease = MemoryLease::new();
    let long = held_by("x@host:8", 1, 6_000);
    assert_eq!(
        lease.write(None, &long).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    lease.lose();
    let saw = t0 + S;
    assert_eq!(b.tick(saw).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(
        b.tick(saw + 6 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 1 },
        "six seconds, the lost record's, where this replica runs three"
    );
    assert_eq!(
        b.tick(saw + 6 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    let own = b.observed().expect("the take's record").clone();
    let short = held_by("z@host:9", 3, 1_000);
    assert_eq!(
        lease.write(Some(&own), &short).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let lost = saw + 7 * S;
    assert!(matches!(
        b.tick(lost).expect("look"),
        TickOutcome::Lost { term: 2, .. }
    ));
    lease.lose();
    let again = lost + S / 2;
    assert_eq!(b.tick(again).expect("look"), TickOutcome::Gone { term: 3 });
    assert_eq!(
        b.tick(again + S - Duration::from_micros(1)).expect("look"),
        TickOutcome::Gone { term: 3 },
        "one second, the lost record's"
    );
    assert_eq!(
        b.tick(again + S).expect("take"),
        TickOutcome::Acquired { term: 4 }
    );
}

#[test]
fn a_record_taken_while_it_was_gone_ends_the_wait_and_is_followed() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(
        a.tick(t0).expect("acquire"),
        TickOutcome::Acquired { term: 1 }
    );
    assert!(matches!(
        b.tick(t0 + S / 2).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    lease.lose();
    assert_eq!(b.tick(t0 + S).expect("look"), TickOutcome::Gone { term: 1 });
    let mut c = candidate(&lease, "c@host:3");
    assert_eq!(
        c.tick(t0 + S + S / 2).expect("take"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(
        b.tick(t0 + 2 * S).expect("follow"),
        TickOutcome::Following {
            holder: "c@host:3".to_string(),
            term: 1
        }
    );
    lease.lose();
    let again = t0 + 2 * S + S / 2;
    assert_eq!(b.tick(again).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(
        b.tick(again + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        b.tick(again + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn a_record_under_this_identity_that_came_back_lower_is_taken_above_the_highest_term() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    let mut a =
        Elector::new(Box::new(FileLease::new(&path)), "a@host:1", settings()).expect("settings");
    let mut b =
        Elector::new(Box::new(FileLease::new(&path)), "b@host:2", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    assert!(a.release().expect("release"));
    assert_eq!(
        b.tick(t0 + S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(matches!(
        a.tick(t0 + S + S / 2).expect("follow"),
        TickOutcome::Following { term: 2, .. }
    ));
    std::fs::remove_file(&path).expect("the deletion");
    let mut again =
        Elector::new(Box::new(FileLease::new(&path)), "a@host:1", settings()).expect("settings");
    assert_eq!(
        again.tick(t0 + 2 * S).expect("take"),
        TickOutcome::Acquired { term: 1 }
    );
    let first_sight = t0 + 2 * S + S / 2;
    assert!(matches!(
        a.tick(first_sight).expect("look"),
        TickOutcome::Following { term: 1, .. }
    ));
    let twins = a.observed().expect("the twin's record").clone();
    assert_eq!(
        a.tick(first_sight + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 3 }
    );
    let taken = a.observed().expect("the take's record").clone();
    assert_eq!(taken.acquired_at_micros, taken.renewed_at_micros);
    assert!(taken.acquired_at_micros > twins.acquired_at_micros);
    std::fs::remove_file(&path).expect("the second deletion");
    assert_eq!(
        a.tick(first_sight + 4 * S).expect("look"),
        TickOutcome::Lost {
            term: 3,
            holder: String::new()
        }
    );
    assert_eq!(
        a.tick(first_sight + 7 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Gone { term: 3 }
    );
    assert_eq!(
        a.tick(first_sight + 7 * S).expect("take"),
        TickOutcome::Acquired { term: 4 }
    );
}

#[test]
fn a_take_past_a_lost_record_stamps_above_every_stamp_the_run_saw() {
    let mut lease = MemoryLease::new();
    let ahead = u64::try_from(
        (SystemTime::now() + Duration::from_secs(3_600))
            .duration_since(UNIX_EPOCH)
            .expect("after the epoch")
            .as_micros(),
    )
    .expect("a stamp");
    let held = LeaseRecord {
        acquired_at_micros: ahead,
        renewed_at_micros: ahead,
        ..held_by("x@host:8", 1, 3_000)
    };
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    lease.lose();
    assert_eq!(b.tick(t0 + S).expect("look"), TickOutcome::Gone { term: 1 });
    assert_eq!(
        b.tick(t0 + 4 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    let took = b.observed().expect("the take").acquired_at_micros;
    assert!(took > ahead, "{took} not above {ahead}");
}

#[test]
fn a_take_past_the_last_stamp_is_an_error() {
    let mut lease = MemoryLease::new();
    let last = LeaseRecord {
        acquired_at_micros: u64::MAX,
        renewed_at_micros: u64::MAX,
        ..held_by("x@host:8", 1, 3_000)
    };
    assert_eq!(
        lease.write(None, &last).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    lease.lose();
    let took = (1..10u32)
        .map(|k| b.tick(t0 + k * S))
        .find(|step| !matches!(step, Ok(TickOutcome::Gone { .. })));
    assert!(
        matches!(took, Some(Err(ElectError::Stamp(u64::MAX)))),
        "{took:?}"
    );
}

#[test]
fn every_stamp_a_run_writes_counts_toward_its_next_takes_floor() {
    let lease = MemoryLease::new();
    let stored = || {
        let record = lease.clone().read().expect("a read");
        record.expect("a record")
    };
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    let mut below = Vec::new();
    let mut wrote = |what: &'static str, a: &Elector| {
        let record = stored();
        if a.highest_stamp < record.acquired_at_micros.max(record.renewed_at_micros) {
            below.push(what);
        }
    };
    let took = a.tick(t0).expect("the take");
    assert_eq!(took, TickOutcome::Acquired { term: 1 });
    wrote("a take", &a);
    let renewed = a.tick(t0 + S).expect("a renewal");
    assert_eq!(renewed, TickOutcome::Renewed { term: 1 });
    wrote("a renewal", &a);
    assert!(a.release().expect("the release"));
    wrote("a release", &a);
    assert!(!a.step_down(Some(4), t0 + 2 * S).expect("the word"));
    assert_eq!(stored().term, 4, "the release written again under term 4");
    wrote("a release under a higher term", &a);
    assert!(below.is_empty(), "writes above the floor: {below:?}");
}
