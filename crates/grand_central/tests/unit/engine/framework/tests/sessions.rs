use super::*;

/// Delegation must give scorers the same narrowed set the picker compares, as for unkeyed requests.
#[test]
fn a_delegating_sessions_rule_narrows_as_the_profile_run_does() {
    let (engine, handed) = probed(Box::new(CountFirst), Some(SESSIONS));
    let pool = [
        candidate(0, 4),
        candidate(1, 2),
        candidate(2, 2),
        candidate(3, 9),
    ];
    let decision = decide_keyed(&engine, &pool, 41, 1_000);
    let pick = decision.pick().expect("a pick");
    assert_eq!(
        *handed.lock().expect("the probe's rows"),
        [1, 2],
        "the two that hold two"
    );
    let order: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    assert_eq!(
        order,
        [2, 1, 0, 3],
        "the later of the fewest, then by count"
    );
    assert_eq!(pick.trace.survivors.get(), Some(4));
}

#[test]
fn a_keyed_request_stays_on_its_pin_and_recovers_by_the_rule() {
    for (recovery, back_to_first) in [(Recovery::Latest, false), (Recovery::Original, true)] {
        let engine = session_engine(SessionRule {
            recovery,
            ..SESSIONS
        });
        let mut pool = vec![candidate(0, 5), candidate(1, 0), candidate(2, 3)];
        assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 1);
        pool[1].in_flight = 9;
        for t in 1..4 {
            assert_eq!(
                place_keyed(&engine, &pool, 7, 10 + t).position,
                1,
                "the pin holds past the load ({recovery:?})"
            );
        }
        pool[1].health.healthy = false;
        assert_eq!(
            place_keyed(&engine, &pool, 7, 20).position,
            2,
            "the emptiest routable worker takes the key"
        );
        pool[1].health.healthy = true;
        let back = place_keyed(&engine, &pool, 7, 30);
        assert_eq!(back.position == 1, back_to_first, "{recovery:?}");
        assert_eq!(engine.sessions().len(), 1);
    }
}

/// A respill to a failover below cap changes the lead even under `Original` recovery.
#[test]
fn a_saturated_owner_respills_onto_its_failover_and_the_failover_leads_after() {
    let engine = session_engine(SessionRule {
        recovery: Recovery::Original,
        ..SESSIONS
    });
    let mut pool = vec![candidate(0, 9), candidate(1, 0), candidate(2, 1)];
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 1);
    pool[1].health.healthy = false;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 20).position,
        2,
        "the failover"
    );
    pool[1].health.healthy = true;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 30).position,
        1,
        "the first owner leads under original recovery"
    );
    pool[1].session_in_flight = 2;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 40).position,
        1,
        "the fewest requests are the owner's: the stages pick it again"
    );
    pool[1].in_flight = 5;
    assert_eq!(place_keyed(&engine, &pool, 7, 45).position, 2);
    pool[1].session_in_flight = 0;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 50).position,
        2,
        "the respill moved the pin to the failover"
    );
}

/// At the cap the stages still consider every candidate, including other capped workers.
#[test]
fn at_the_cap_a_request_goes_where_the_stages_say_and_the_pin_moves_only_under_the_cap() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![candidate(0, 0), candidate(1, 3), candidate(2, 3)];
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 0);
    for c in &mut pool {
        c.session_in_flight = 2;
    }
    assert_eq!(
        place_keyed(&engine, &pool, 7, 20).position,
        0,
        "the stages pick the owner again"
    );
    pool[0].in_flight = 9;
    pool[1].in_flight = 2;
    let decision = decide_keyed(&engine, &pool, 7, 30);
    let pick = decision.pick().expect("the stages place");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(pick.session_verdict, SessionVerdict::None, "no pin moves");
    assert_eq!(place_keyed(&engine, &pool, 7, 40).position, 1);
    for c in &mut pool {
        c.session_in_flight = 0;
    }
    assert_eq!(
        place_keyed(&engine, &pool, 7, 50).position,
        0,
        "the pin stood on the owner"
    );
    pool[0].session_in_flight = 2;
    assert_eq!(place_keyed(&engine, &pool, 7, 60).position, 1);
    pool[0].session_in_flight = 0;
    pool[0].in_flight = 0;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 70).position,
        1,
        "the respill moved the pin"
    );
}

/// Following a pin counts as rule placement even when the profile handles misses and respills.
#[test]
fn a_keyed_pick_says_who_placed_it() {
    use decision::PlacedBy;
    for (assignment, placed) in [
        (Assignment::Delegate, PlacedBy::Stages),
        (Assignment::MinLoad, PlacedBy::Rule),
    ] {
        let engine = session_engine(SessionRule {
            assignment,
            ..SESSIONS
        });
        let mut pool = vec![candidate(0, 0), candidate(1, 3), candidate(2, 3)];
        let by = |decision: &Decision| decision.pick().expect("a pick").placed_by();
        let new = decide_keyed(&engine, &pool, 7, 10);
        assert_eq!(by(&new), placed, "{assignment:?}: a key with no pin");
        assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 0);
        let pinned = decide_keyed(&engine, &pool, 7, 20);
        assert_eq!(by(&pinned), PlacedBy::Rule, "{assignment:?}: a pin");
        pool[0].session_in_flight = 2;
        pool[0].in_flight = 9;
        let again = decide_keyed(&engine, &pool, 7, 30);
        let pick = again.pick().expect("the respill places");
        assert_eq!(pick.session_verdict, SessionVerdict::Respill);
        assert_eq!(by(&again), placed, "{assignment:?}: a pin at its cap");
    }
}

/// Dispatch promotes whichever target took the respill, so even alternates must be below cap.
#[test]
fn a_respill_names_no_alternate_at_the_cap() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![
        candidate(0, 0),
        candidate(1, 1),
        candidate(2, 2),
        candidate(3, 3),
    ];
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 0);
    pool[0].session_in_flight = 2;
    pool[0].in_flight = 9;
    pool[2].session_in_flight = 2;
    let decision = decide_keyed(&engine, &pool, 7, 20);
    let pick = decision.pick().expect("the respill places");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    let placed: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    assert_eq!(placed, [1, 3], "the workers under the cap alone");
    let alternate = pick.targets.as_slice()[1];
    let lease = Lease {
        session: session(7),
        session_verdict: pick.session_verdict,
        issued_micros: 20,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &alternate, Side::Single, 0);
    let first = pick.targets.as_slice()[0];
    assert_eq!(
        engine.sessions().pins(session(7)),
        Some([alternate.id, first.id]),
        "the alternate, then the worker first taken"
    );
    pool[0].session_in_flight = 0;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 30).position,
        3,
        "the pin moved under the cap"
    );
}

/// The gateway's sticky map moves pins at selection and writes none at send time.
/// Here the next request follows the move before dispatch while the new worker is below cap.
#[test]
fn a_respill_fronts_its_worker_where_it_is_decided() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![candidate(0, 0), candidate(1, 1), candidate(2, 2)];
    let home = place_keyed(&engine, &pool, 7, 10);
    assert_eq!(home.position, 0);
    let pins = || engine.sessions().pins(session(7));
    pool[0].in_flight = 9;
    for row in &mut pool {
        row.session_in_flight = 2;
    }
    let over = decide_keyed(&engine, &pool, 7, 15);
    let pick = over.pick().expect("a placement at the cap");
    assert_eq!(pick.session_verdict, SessionVerdict::None);
    assert_eq!(pins(), Some([home.id, WorkerId(0)]), "no verdict");
    (pool[1].session_in_flight, pool[2].session_in_flight) = (0, 0);
    let respill = decide_keyed(&engine, &pool, 7, 20);
    let pick = respill.pick().expect("the respill places");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    let taken = *pick.targets.first().expect("a target");
    assert_eq!(taken.position, 1);
    assert_eq!(pins(), Some([taken.id, home.id]), "ahead of its dispatch");
    let next = decide_keyed(&engine, &pool, 7, 30);
    let pick = next.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|target| target.id), Some(taken.id));
    let lease = Lease {
        session: session(7),
        session_verdict: SessionVerdict::Respill,
        issued_micros: 20,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &taken, Side::Single, 0);
    assert_eq!(pins(), Some([taken.id, home.id]), "behind its dispatch");
}

/// Date leases at decision time. After expiry and a new claim on the same worker, the old
/// lease's refusal or dispatch elsewhere must leave the new claim intact.
#[test]
fn a_leases_word_takes_back_the_claim_of_its_own_decision_alone() {
    let engine = session_engine(SessionRule {
        ttl_micros: Some(1_000),
        sweep_micros: 100,
        ..SESSIONS
    });
    let pool = [candidate(0, 0), candidate(1, 5)];
    let (claimed, other) = (pool[0].id, pool[1].id);
    let pins = || engine.sessions().pins(session(7));
    let leased = |now: u64| {
        let decision = decide_keyed(&engine, &pool, 7, now);
        let pick = decision.pick().expect("a pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Claimed(claimed));
        Lease {
            session: session(7),
            session_verdict: pick.session_verdict,
            issued_micros: now,
            ..Lease::default()
        }
    };
    // The key idles out between the two decisions.
    let (older, later) = (leased(10), leased(1_200));
    assert_eq!(pins(), Some([claimed, WorkerId(0)]));
    engine.on_released(&older, ReleaseReason::CommitFailed);
    assert_eq!(pins(), Some([claimed, WorkerId(0)]), "the later claim");
    let elsewhere = Target {
        position: 1,
        id: other,
        ..Target::default()
    };
    engine.on_dispatched(&older, &elsewhere, Side::Single, 0);
    assert_eq!(pins(), Some([claimed, WorkerId(0)]), "the later claim");
    engine.on_released(&later, ReleaseReason::CommitFailed);
    assert_eq!(pins(), Some([WorkerId(0); 2]), "its own refusal");
    // A lease that states no instant reaches a claim by its worker.
    let undated = Lease {
        issued_micros: 0,
        ..leased(2_400)
    };
    assert_eq!(pins(), Some([claimed, WorkerId(0)]), "the key started over");
    engine.on_released(&undated, ReleaseReason::CommitFailed);
    assert_eq!(pins(), Some([WorkerId(0); 2]), "by its worker");
}

/// An alternate dispatch could move the pin by recovery even to another capped worker.
#[test]
fn the_pin_taken_again_at_the_cap_names_no_alternate() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![
        candidate(0, 0),
        candidate(1, 1),
        candidate(2, 2),
        candidate(3, 3),
    ];
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 0);
    for c in &mut pool {
        c.session_in_flight = 2;
    }
    let decision = decide_keyed(&engine, &pool, 7, 20);
    let pick = decision.pick().expect("the stages place");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    let last = *pick.targets.as_slice().last().expect("a target");
    let lease = Lease {
        session: session(7),
        session_verdict: pick.session_verdict,
        issued_micros: 20,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &last, Side::Single, 0);
    for c in &mut pool {
        c.session_in_flight = 0;
    }
    assert_eq!(
        place_keyed(&engine, &pool, 7, 30).position,
        0,
        "the pin stayed"
    );
    let placed: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    assert_eq!(placed, [0], "the pin alone");
}

#[test]
fn a_key_without_a_routable_pin_is_placed_by_the_rules_assignment() {
    let mut pool = vec![candidate(0, 1), candidate(1, 4), candidate(2, 2)];
    pool[0].active_sessions = 7;
    pool[1].active_sessions = 1;
    pool[2].active_sessions = 3;
    let by = |assignment| {
        let engine = session_engine(SessionRule {
            assignment,
            ..SESSIONS
        });
        place_keyed(&engine, &pool, 7, 10).position
    };
    assert_eq!(by(Assignment::Delegate), 0, "the profile's fewest requests");
    assert_eq!(by(Assignment::MinLoad), 0);
    assert_eq!(by(Assignment::MinGroup), 1, "the fewest sessions");
    assert!(by(Assignment::Random) < 3);
}

#[test]
fn a_join_under_an_id_that_left_ends_its_absence() {
    let engine = session_engine(SESSIONS);
    let pool = vec![candidate(0, 1), candidate(1, 4)];
    // A key in the table: a table that holds none files no absence.
    place_keyed(&engine, &pool, 7, 10);
    let (a, b) = (WorkerId(100), WorkerId(101));
    engine.on_membership(&Membership::Removed(a));
    assert_eq!(engine.sessions.absent(), 1);
    engine.on_membership(&Membership::Added(a));
    assert_eq!(engine.sessions.absent(), 0, "a join's own word");
    engine.on_membership(&Membership::Removed(a));
    engine.on_membership(&Membership::Removed(b));
    engine.on_membership(&Membership::Snapshot(&[a]));
    assert_eq!(engine.sessions.absent(), 1, "the snapshot lists one");
    let replaced = Membership::Replaced {
        old: WorkerId(300),
        new: b,
    };
    engine.on_membership(&replaced);
    assert_eq!(engine.sessions.absent(), 1, "the old life alone");
}

#[test]
fn a_removed_workers_keys_fall_to_their_failover_and_go_back_with_the_worker() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![
        candidate(0, 1),
        candidate(1, 4),
        candidate(2, 2),
        candidate(3, 3),
    ];
    // Key 8 keeps worker 100 as failover when it moves to 102. Key 7 has no failover.
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 0);
    assert_eq!(place_keyed(&engine, &pool, 8, 10).position, 0);
    pool[0].health.healthy = false;
    assert_eq!(place_keyed(&engine, &pool, 8, 20).position, 2);
    pool[0].health.healthy = true;
    pool[0].in_flight = 9;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 30).position,
        0,
        "a pin holds under load"
    );
    assert_eq!(place_keyed(&engine, &pool, 8, 30).position, 2);
    // Row positions must match pool indices after removal.
    let renumber = |pool: &mut [Candidate]| {
        for (row, index) in pool.iter_mut().zip(0u32..) {
            row.position = index;
        }
    };
    engine.on_membership(&Membership::Removed(WorkerId(102)));
    pool.remove(2);
    renumber(&mut pool);
    assert_eq!(
        engine.sessions.pins(session(8)),
        Some([WorkerId(102), WorkerId(100)]),
        "the pins stand through the leave"
    );
    assert_eq!(place_keyed(&engine, &pool, 8, 40).id, WorkerId(100));
    // The host recognizes the same worker under a new ID, so its pins follow.
    engine.on_membership(&Membership::Added(WorkerId(202)));
    engine.pins_follow(WorkerId(102), WorkerId(202));
    pool.push(Candidate {
        id: WorkerId(202),
        ..candidate(3, 5)
    });
    assert_eq!(
        engine.sessions.pins(session(8)),
        Some([WorkerId(202), WorkerId(100)]),
        "the pins follow the key"
    );
    assert_eq!(place_keyed(&engine, &pool, 8, 50).id, WorkerId(202));
    // The host treats the replacement as a different worker and forgets the old pins.
    engine.on_membership(&Membership::Replaced {
        old: WorkerId(100),
        new: WorkerId(200),
    });
    assert_eq!(
        engine.sessions.pins(session(7)),
        Some([WorkerId(100), WorkerId(0)]),
        "a replacement's pins stand until the host says which way"
    );
    engine.pins_forget(&[WorkerId(100)]);
    pool.remove(0);
    renumber(&mut pool);
    assert_eq!(engine.sessions.pins(session(7)), None);
    assert_eq!(
        engine.sessions.pins(session(8)),
        Some([WorkerId(202), WorkerId(0)])
    );
    assert_eq!(place_keyed(&engine, &pool, 7, 60).id, WorkerId(103));
    assert_eq!(place_keyed(&engine, &pool, 8, 60).id, WorkerId(202));
}

/// When the host renames a worker between the row read and the claim, the table uses the
/// current ID. The verdict and dispatch still use the ID read and can confirm that claim.
#[test]
fn a_claim_behind_its_workers_rename_leads_under_the_id_that_stands() {
    let engine = session_engine(SESSIONS);
    let read = [candidate(0, 0), candidate(1, 1)];
    let mut rows = read;
    rows[0].id = WorkerId(900);
    engine.on_membership(&Membership::Replaced {
        old: read[0].id,
        new: rows[0].id,
    });
    engine.pins_follow(read[0].id, rows[0].id);
    let decision = decide_keyed(&engine, &read, 7, 10);
    let pick = decision.pick().expect("a placement");
    let first = *pick.targets.first().expect("a target");
    assert_eq!(first.id, read[0].id);
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(read[0].id));
    let pins = || engine.sessions.pins(session(7));
    assert_eq!(
        pins(),
        Some([rows[0].id, WorkerId(0)]),
        "the id that stands"
    );
    rows[0].in_flight = 9;
    let next = decide_keyed(&engine, &rows, 7, 20);
    let pick = next.pick().expect("a pick");
    assert_eq!(pick.targets.first().map(|t| t.id), Some(rows[0].id));
    let lease = Lease {
        session: session(7),
        session_verdict: SessionVerdict::Claimed(read[0].id),
        issued_micros: 10,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &first, Side::Single, 0);
    assert_eq!(pins(), Some([rows[0].id, WorkerId(0)]), "confirmed");
}

/// The old rows lack the pin's new ID. Rotation can still pick that worker by its old ID,
/// so the table must recognize an existing pin and the rule must enforce its cap.
#[test]
fn a_pick_answered_as_a_pin_already_is_put_to_the_rules_cap() {
    let engine = session_engine_of(round_robin_profile(), SESSIONS);
    let read = [
        candidate(0, 0),
        candidate(1, 0),
        candidate(2, 0),
        candidate(3, 0),
    ];
    let home = place_keyed(&engine, &read, 7, 10);
    let stands = WorkerId(900);
    engine.on_membership(&Membership::Replaced {
        old: home.id,
        new: stands,
    });
    engine.pins_follow(home.id, stands);
    let pins = || engine.sessions.pins(session(7));
    assert_eq!(pins(), Some([stands, WorkerId(0)]));
    let turn = |now: u64| {
        let facts = RequestFacts {
            model: "m",
            now_micros: now,
            ..RequestFacts::default()
        };
        let (shared, cx) = (PoolFacts::default(), Constraints::default());
        let decision = engine.decide(&facts, &shared, &read, &cx, &mut Scratch::new());
        let pick = decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    // Three keyless turns reach the pinned worker again. At cap the next turn takes the key.
    let behind: Vec<u32> = (0..3).map(|step| turn(20 + step)).collect();
    assert!(!behind.contains(&home.position), "{behind:?}");
    let under = decide_keyed(&engine, &read, 7, 30);
    let pick = under.pick().expect("a pick");
    assert_eq!(pick.targets.first().map(|t| t.id), Some(home.id));
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned, "no claim");
    assert_eq!(pins(), Some([stands, WorkerId(0)]), "nothing is written");
    let behind: Vec<u32> = (0..3).map(|step| turn(40 + step)).collect();
    assert!(!behind.contains(&home.position), "{behind:?}");
    let mut capped = read;
    capped[home.position as usize].session_in_flight = SESSIONS.inflight_cap;
    let handed = decide_keyed(&engine, &capped, 7, 50);
    let pick = handed.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    let taken = *pick.targets.first().expect("a target");
    assert_ne!(taken.id, home.id);
    assert_eq!(pins(), Some([taken.id, stands]), "ahead of its dispatch");
}

#[test]
fn two_first_decisions_of_a_fresh_key_agree_on_the_first_claim() {
    let engine = session_engine(SESSIONS);
    let key = session(7);
    let mut pool = vec![candidate(0, 1), candidate(1, 4), candidate(2, 2)];
    let first = decide_keyed(&engine, &pool, 7, 10);
    let first_pick = first.pick().expect("a pick");
    assert_eq!(first_pick.targets.first().map(|t| t.position), Some(0));
    let claimed = first_pick.targets.first().expect("a target").id;
    assert_eq!(first_pick.session_verdict, SessionVerdict::Claimed(claimed));
    // The second decision sees the claim before commit. Even a claim made between
    // lookup and claim is followed if its worker survives.
    pool[0].in_flight = 9;
    let second = decide_keyed(&engine, &pool, 7, 11);
    let targets = second.pick().expect("a pick").targets;
    assert_eq!(
        targets.first().map(|t| t.position),
        Some(0),
        "the claim leads"
    );
    assert_eq!(targets.len(), 1, "a hit on the claim");
    assert_eq!(
        engine.sessions.pins(key),
        Some([WorkerId(100), WorkerId(0)])
    );
    // The commits, in either order, keep the one pin.
    let lease = |decision: &Decision, now| Lease {
        session: key,
        session_verdict: decision.pick().expect("a pick").session_verdict,
        issued_micros: now,
        ..Lease::default()
    };
    let target = |decision: &Decision| {
        *decision
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target")
    };
    engine.on_dispatched(&lease(&second, 11), &target(&second), Side::Single, 0);
    engine.on_dispatched(&lease(&first, 10), &target(&first), Side::Single, 0);
    assert_eq!(
        engine.sessions.pins(key),
        Some([WorkerId(100), WorkerId(0)])
    );
}

/// With the owner down under `Original`, dispatching the alternate replaces the claim
/// in the failover slot and preserves the owner.
#[test]
fn an_alternate_commit_withdraws_the_claim_and_keeps_the_owner() {
    let engine = session_engine(SessionRule {
        recovery: Recovery::Original,
        ..SESSIONS
    });
    let key = session(7);
    let mut pool = vec![candidate(0, 1), candidate(1, 4), candidate(2, 2)];
    let owner = place_keyed(&engine, &pool, 7, 10);
    assert_eq!(owner.position, 0);
    pool[0].health.healthy = false;
    let decision = decide_keyed(&engine, &pool, 7, 20);
    let pick = decision.pick().expect("a pick");
    let claimed = pick.targets.first().expect("a target").id;
    let alternate = pick.targets.as_slice()[1];
    assert_ne!(alternate.id, claimed);
    assert_eq!(engine.sessions.pins(key), Some([owner.id, claimed]));
    let lease = Lease {
        session: key,
        session_verdict: pick.session_verdict,
        issued_micros: 20,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &alternate, Side::Single, 0);
    assert_eq!(
        engine.sessions.pins(key),
        Some([owner.id, alternate.id]),
        "the claim is withdrawn, the owner keeps the lead"
    );
    pool[0].health.healthy = true;
    assert_eq!(place_keyed(&engine, &pool, 7, 30).position, 0);
}

/// Either binding can trigger the shared sweep. Each idle key retains its own rule's expiry.
#[test]
fn the_table_sweeps_at_the_shortest_interval_of_the_bindings_rules() {
    let hourly = SessionRule {
        ttl_micros: Some(3_600_000_000),
        sweep_micros: 3_600_000_000,
        ..SESSIONS
    };
    let short = SessionRule {
        ttl_micros: Some(1_000),
        sweep_micros: 1_000,
        ..SESSIONS
    };
    let binding = |model: &str, rule: SessionRule| Binding {
        model: model.into(),
        plan: Plan::Single,
        profile: 0,
        decode_profile: None,
        shadow: None,
        decode_shadow: None,
        sessions: Some(rule),
    };
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![binding("a", hourly), binding("b", short)],
        1,
        Needs::default(),
    );
    let pool = vec![candidate(0, 1), candidate(1, 4)];
    let place = |model: &'static str, key: u64, now: u64| {
        let facts = RequestFacts {
            model,
            session_key: Identity::hashed(key),
            now_micros: now,
            ..RequestFacts::default()
        };
        let mut scratch = Scratch::new();
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut scratch,
        );
        let pick = decision.pick().expect("a pick");
        let target = *pick.targets.first().expect("a target");
        let lease = Lease {
            session: facts.session(),
            session_verdict: pick.session_verdict,
            issued_micros: now,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &target, Side::Single, 0);
    };
    place("a", 1, 0);
    place("b", 2, 0);
    place("b", 3, 2_000);
    assert_eq!(
        engine.sessions().len(),
        2,
        "the hourly key and the fresh one stay, the short key was swept"
    );
    let swept = RequestFacts {
        model: "b",
        session_key: Identity::hashed(2),
        ..RequestFacts::default()
    };
    assert!(engine.sessions.pins(swept.session()).is_none());
}

#[test]
fn a_key_whose_pins_are_all_down_is_claimed_at_its_decision_too() {
    let engine = session_engine(SESSIONS);
    let key = session(7);
    let mut pool = vec![candidate(0, 1), candidate(1, 4), candidate(2, 2)];
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 0);
    pool[0].health.healthy = false;
    let first = decide_keyed(&engine, &pool, 7, 20);
    let lead = |d: &Decision| {
        d.pick()
            .expect("a pick")
            .targets
            .first()
            .map(|t| t.position)
    };
    assert_eq!(lead(&first), Some(2));
    assert_eq!(
        engine.sessions.pins(key),
        Some([WorkerId(102), WorkerId(100)])
    );
    pool[2].in_flight = 9;
    let second = decide_keyed(&engine, &pool, 7, 21);
    assert_eq!(lead(&second), Some(2), "the claim is the pin");
}

/// Expiry rounds up to the first sweep boundary at or after the idle deadline.
const ENDING: SessionRule = SessionRule {
    ttl_micros: Some(1_000),
    sweep_micros: 100,
    ..SESSIONS
};

/// The pick must be from 20 µs, while the table was full. Sweep before dispatch to
/// measure any entries added by dispatch alone.
fn dispatched_behind_room(
    engine: &Engine,
    key: Session,
    pick: &Pick,
) -> (SessionVerdict, Option<[WorkerId; 2]>, usize) {
    let table = engine.sessions();
    let full = table.len();
    table.sweep_due(1_200);
    let held = table.len();
    assert_eq!(full - held, 1, "the key read at 10 left: one room is back");
    let lease = Lease {
        session: key,
        session_verdict: pick.session_verdict,
        issued_micros: 20,
        ..Lease::default()
    };
    let target = *pick.targets.first().expect("the key is placed");
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    (pick.session_verdict, table.pins(key), table.len() - held)
}

/// Like the gateway's sticky map, the full table places this new key without recording
/// it. Space freed after the decision cannot turn the dispatch into a new pin.
#[test]
fn a_key_a_full_table_gave_no_room_says_no_verdict_and_its_dispatch_writes_nothing() {
    let engine = session_engine(ENDING);
    let pool = [candidate(0, 1), candidate(1, 2)];
    engine.sessions().one_room_left();
    let last = decide_keyed(&engine, &pool, 40, 10);
    let last = last.pick().expect("a pick").session_verdict;
    assert!(matches!(last, SessionVerdict::Claimed(_)), "{last:?}");
    let decision = decide_keyed(&engine, &pool, 41, 20);
    let pick = decision.pick().expect("a key with no room is placed");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(0));
    assert_eq!(engine.sessions().pins(session(41)), None);
    assert_eq!(
        dispatched_behind_room(&engine, session(41), pick),
        (SessionVerdict::None, None, 0)
    );
}

/// Even a key denied a slot takes its round-robin turn.
#[cfg(feature = "in-process")]
#[test]
fn a_draw_for_a_key_a_full_table_gave_no_room_says_no_verdict_and_writes_nothing() {
    let engine = session_engine_of(round_robin_profile(), ENDING);
    let fixed = pool_of(20, |_| false);
    let word = AtomicU64::new(3);
    let pool = PoolFacts {
        word: Some(&word),
        ..PoolFacts::default()
    };
    let draw = |key: u64, now: u64| {
        let facts = RequestFacts {
            session_key: Identity::hashed(key),
            now_micros: now,
            ..request(0)
        };
        let drawn = engine.drawn_for(&facts, &pool, fixed.len());
        let mut rows = vec![Candidate::default(); fixed.len()];
        let decision = engine.decide_claimed(
            drawn.expect("a draw that claims"),
            &facts,
            &pool,
            &fixed,
            &mut rows,
            &mut |head: &Candidate, row: &mut Candidate| *row = *head,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let pick = decision.as_ref().and_then(Decision::pick);
        (facts.session(), *pick.expect("the draw places the key"))
    };
    engine.sessions().one_room_left();
    let (_, last) = draw(40, 10);
    let last = last.session_verdict;
    assert!(matches!(last, SessionVerdict::Claimed(_)), "{last:?}");
    let (key, pick) = draw(41, 20);
    let turn = pick.targets.first().map(|target| target.position);
    assert_eq!(turn, Some(4), "the turn behind key 40's");
    assert_eq!(engine.sessions().pins(key), None);
    assert_eq!(
        dispatched_behind_room(&engine, key, &pick),
        (SessionVerdict::None, None, 0)
    );
}

/// The session table and host sweep time in microseconds.
type StagedPass = (Arc<SessionTable>, u64);

/// Model a host timer firing once between lookup and claim. The initial `sweep_due(0)`
/// disables sweeps on reads, so the expired entry occupies the last slot at lookup.
#[derive(Debug)]
struct PassesBeside(FirstKept, Arc<Mutex<Option<StagedPass>>>);

impl Lifecycle for PassesBeside {}

impl Picker for PassesBeside {
    fn name(&self) -> &'static str {
        "passes-beside"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        if let Some((table, at)) = self.1.lock().expect("the staged pass").take() {
            table.sweep_due(at);
        }
        self.0.pick(facts, candidates, kept, scores, band, out);
    }
}

fn sent_keyed(engine: &Engine, pool: &[Candidate], key: u64, now: u64) -> (Target, SessionVerdict) {
    let decision = decide_keyed(engine, pool, key, now);
    let pick = decision.pick().expect("a pick");
    let target = *pick.targets.first().expect("a target");
    let lease = Lease {
        session: session(key),
        session_verdict: pick.session_verdict,
        issued_micros: now,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    (target, pick.session_verdict)
}

/// When a sweep frees space between lookup and claim, the new entry gets the rule's
/// full idle time, as in the gateway's sticky map at selection.
#[test]
fn a_key_whose_claim_makes_its_entry_keeps_its_pin_for_its_idle_time() {
    let staged = Arc::new(Mutex::new(None));
    let picker = PassesBeside(FirstKept, Arc::clone(&staged));
    let (engine, _) = probed(Box::new(picker), Some(ENDING));
    let table = engine.sessions();
    table.sweep_due(0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    // Key 40's idle deadline of 1,010 µs rounds up to 1,100 µs.
    table.one_room_left();
    let (_, last) = sent_keyed(&engine, &pool, 40, 10);
    assert!(matches!(last, SessionVerdict::Claimed(_)), "{last:?}");
    let full = table.len();
    pool[0].health.healthy = false;
    let pass = (Arc::clone(&engine.sessions), 1_150);
    *staged.lock().expect("the staged pass") = Some(pass);
    let (first, verdict) = sent_keyed(&engine, &pool, 41, 1_150);
    assert_eq!(first.position, 1);
    assert_eq!(verdict, SessionVerdict::Claimed(first.id));
    assert_eq!(table.len(), full, "key 40 left, and key 41 took its room");
    // Before renewal, the claim's idle deadline of 2,150 µs rounds up to 2,200 µs.
    let ends = table.held(session(41)).map(|(_, ends)| ends);
    assert_eq!(ends, Some(SessionExpiry::At(2_200)));
    pool[0].health.healthy = true;
    let (next, verdict) = sent_keyed(&engine, &pool, 41, 1_160);
    assert_eq!((next.position, verdict), (1, SessionVerdict::Pinned));
    // The renewed deadline of 2,160 µs rounds to the same expiry.
    let (afresh, _) = sent_keyed(&engine, &pool, 41, 3_300);
    assert_eq!(afresh.position, 0, "a new life");
}

/// Construct the draw directly because this picker takes no turn. A pin leaves the
/// next request to the whole decision.
#[cfg(feature = "in-process")]
#[test]
fn a_draw_whose_claim_makes_its_keys_entry_keeps_the_pin_for_its_idle_time() {
    let staged = Arc::new(Mutex::new(None));
    let profile = Profile {
        picker: Box::new(PassesBeside(FirstKept, Arc::clone(&staged))),
        ..round_robin_profile()
    };
    let engine = session_engine_of(profile, ENDING);
    let table = engine.sessions();
    table.sweep_due(0);
    let word = AtomicU64::new(3);
    let pool = PoolFacts {
        word: Some(&word),
        ..PoolFacts::default()
    };
    let draw = |fixed: &[Candidate], key: u64, now: u64| {
        let facts = RequestFacts {
            session_key: Identity::hashed(key),
            now_micros: now,
            ..request(0)
        };
        assert!(engine.drawn_for(&facts, &pool, fixed.len()).is_none());
        let (entry, index, _) = engine
            .resolve(facts.model, facts.phase)
            .expect("the binding");
        let drawn = Drawn {
            index,
            vetoed: entry.vetoed,
            claims: true,
        };
        let mut rows = vec![Candidate::default(); fixed.len()];
        let decision = engine.decide_claimed(
            drawn,
            &facts,
            &pool,
            fixed,
            &mut rows,
            &mut |head: &Candidate, row: &mut Candidate| *row = *head,
            &Constraints::default(),
            &mut Scratch::new(),
        )?;
        let pick = *decision.pick().expect("the draw places the key");
        let target = *pick.targets.first().expect("a target");
        let lease = Lease {
            session: facts.session(),
            session_verdict: pick.session_verdict,
            issued_micros: now,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &target, Side::Single, 0);
        Some((target.position, pick.session_verdict))
    };
    let mut fixed = pool_of(4, |_| false);
    table.one_room_left();
    let last = draw(&fixed, 40, 10).map(|(_, verdict)| verdict);
    assert!(matches!(last, Some(SessionVerdict::Claimed(_))), "{last:?}");
    // The staged sweep frees key 40's slot during the draw.
    fixed[0].health.healthy = false;
    let pass = (Arc::clone(&engine.sessions), 1_150);
    *staged.lock().expect("the staged pass") = Some(pass);
    let claimed = SessionVerdict::Claimed(fixed[1].id);
    assert_eq!(draw(&fixed, 41, 1_150), Some((1, claimed)));
    fixed[0].health.healthy = true;
    assert_eq!(
        draw(&fixed, 41, 1_160),
        None,
        "a pin is the whole decision's"
    );
    // The pin check returned before the draw could renew the entry.
    let ends = table.held(session(41)).map(|(_, ends)| ends);
    assert_eq!(ends, Some(SessionExpiry::At(2_200)));
    let (next, verdict) = sent_keyed(&engine, &fixed, 41, 1_160);
    assert_eq!((next.position, verdict), (1, SessionVerdict::Pinned));
}

#[test]
fn a_keyed_request_under_a_binding_without_a_sessions_rule_pins_nothing() {
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let pool = vec![candidate(0, 1), candidate(1, 4)];
    let decision = decide_keyed(&engine, &pool, 7, 10);
    let pick = decision.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::None);
    let lease = Lease {
        session: session(7),
        session_verdict: pick.session_verdict,
        issued_micros: 10,
        ..Lease::default()
    };
    engine.on_dispatched(
        &lease,
        pick.targets.first().expect("a target"),
        Side::Single,
        0,
    );
    assert!(engine.sessions.is_empty(), "no rule, no row");
}

/// On one engine, two hosts must agree on the session for a plain key and its fingerprint
/// when model and phase match.
#[test]
fn two_hosts_requests_for_one_key_model_and_phase_meet_on_one_pin() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![candidate(0, 1), candidate(1, 4), candidate(2, 2)];
    let commit = |facts: &RequestFacts<'_>, pool: &[Candidate]| {
        let mut scratch = Scratch::new();
        let decision = engine.decide(
            facts,
            &PoolFacts::default(),
            pool,
            &Constraints::default(),
            &mut scratch,
        );
        let pick = decision.pick().expect("a pick");
        let target = *pick.targets.first().expect("a target");
        let lease = Lease {
            session: facts.session(),
            session_verdict: pick.session_verdict,
            issued_micros: facts.now_micros,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &target, Side::Single, 0);
        (target.position, pick.session_verdict)
    };
    let plain = RequestFacts {
        model: "m",
        session_key: Identity::plain("conversation-7"),
        now_micros: 10,
        ..RequestFacts::default()
    };
    let (first, verdict) = commit(&plain, &pool);
    assert_eq!(first, 0, "the fewest requests");
    assert_eq!(verdict, SessionVerdict::Claimed(WorkerId(100)));
    pool[0].in_flight = 9;
    let hashed = RequestFacts {
        session_key: Identity::hashed(view::fingerprint(b"conversation-7")),
        now_micros: 20,
        ..plain
    };
    assert_eq!(
        commit(&hashed, &pool),
        (0, SessionVerdict::Pinned),
        "one pin for both forms of the key"
    );
    assert_eq!(engine.sessions().len(), 1);
    let other_model = RequestFacts {
        model: "n",
        now_micros: 30,
        ..plain
    };
    assert_eq!(
        commit(&other_model, &pool).0,
        2,
        "placed afresh, by the load"
    );
    let other_phase = RequestFacts {
        phase: Phase::Decode,
        now_micros: 40,
        ..plain
    };
    assert_eq!(
        commit(&other_phase, &pool).0,
        2,
        "placed afresh, by the load"
    );
    assert_eq!(engine.sessions().len(), 3, "three sessions of one key");
}

fn manual_engine(sessions: Option<SessionRule>) -> Engine {
    Engine::new(
        vec![manual_profile()],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions,
        }],
        1,
        Needs::default(),
    )
}

/// A key of zero means no session key.
fn decide_seeded(
    engine: &Engine,
    pool: &[Candidate],
    key: u64,
    seed: u64,
) -> (u32, SessionVerdict) {
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        seed,
        now_micros: 10,
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        pool,
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("a pick");
    (
        pick.targets.first().expect("a target").position,
        pick.session_verdict,
    )
}

/// With the same assignment and seed here, a manual keyed miss and a keyless request
/// must pick the same worker.
#[test]
fn the_manual_picker_places_a_keyed_miss_and_a_keyless_request_by_one_assignment() {
    let mut pool = vec![
        candidate(0, 1),
        candidate(1, 4),
        candidate(2, 1),
        candidate(3, 2),
    ];
    pool[0].active_sessions = 7;
    pool[1].active_sessions = 1;
    pool[2].active_sessions = 3;
    pool[3].active_sessions = 1;
    for (assignment, may) in [
        (Assignment::Random, &[0u32, 1, 2, 3][..]),
        (Assignment::MinLoad, &[0, 2][..]),
        (Assignment::MinGroup, &[1, 3][..]),
        // No stages of its own to delegate to: the fewest in flight.
        (Assignment::Delegate, &[0, 2][..]),
    ] {
        let rule = SessionRule {
            assignment,
            ..SESSIONS
        };
        let mut taken = [false; 4];
        for seed in 1..=64u64 {
            let (keyless, verdict) = decide_seeded(&manual_engine(Some(rule)), &pool, 0, seed);
            assert_eq!(verdict, SessionVerdict::None, "{assignment:?}");
            let (keyed, verdict) = decide_seeded(&manual_engine(Some(rule)), &pool, 7, seed);
            assert!(
                matches!(verdict, SessionVerdict::Claimed(_)),
                "{assignment:?}: {verdict:?}"
            );
            assert_eq!(keyless, keyed, "{assignment:?}, seed {seed}");
            assert!(may.contains(&keyless), "{assignment:?} took {keyless}");
            taken[keyless as usize] = true;
        }
        for &position in may {
            assert!(
                taken[position as usize],
                "{assignment:?} never took {position}"
            );
        }
    }
}

#[test]
fn a_keyless_request_under_the_manual_picker_pins_nothing() {
    let engine = manual_engine(Some(SESSIONS));
    let pool = vec![candidate(0, 3), candidate(1, 1)];
    let target = place_keyed(&engine, &pool, 0, 10);
    assert_eq!(target.position, 1, "the fewest in flight under delegate");
    assert!(engine.sessions.is_empty(), "no key, no row");
}

#[test]
fn without_a_rule_the_manual_picker_takes_the_fewest_in_flight() {
    let engine = manual_engine(None);
    let pool = vec![candidate(0, 3), candidate(1, 1), candidate(2, 2)];
    for key in [0, 7] {
        for seed in 1..=8 {
            assert_eq!(
                decide_seeded(&engine, &pool, key, seed),
                (1, SessionVerdict::None)
            );
        }
    }
    assert!(engine.sessions.is_empty());
}

/// The manual picker's fallback to fewest in flight is internal. Readers still see
/// the declared `Delegate` assignment.
#[test]
fn the_engine_answers_a_binding_as_it_was_declared() {
    for assignment in [
        Assignment::Random,
        Assignment::MinLoad,
        Assignment::MinGroup,
        Assignment::Delegate,
    ] {
        let rule = SessionRule {
            assignment,
            ..SESSIONS
        };
        let engine = manual_engine(Some(rule));
        let read_back = engine
            .binding("m", Phase::Single)
            .and_then(|binding| binding.sessions);
        assert_eq!(read_back, Some(rule), "{assignment:?}");
    }
    let unruled = manual_engine(None);
    let read_back = unruled
        .binding("m", Phase::Single)
        .map(|binding| binding.sessions);
    assert_eq!(read_back, Some(None), "no rule declared, none read back");
    let engine = manual_engine(Some(SESSIONS));
    let declared = engine
        .binding("m", Phase::Single)
        .and_then(|binding| binding.sessions)
        .map(|rule| rule.assignment);
    assert_eq!(declared, Some(Assignment::Delegate));
    let pool = vec![candidate(0, 3), candidate(1, 1)];
    assert_eq!(place_keyed(&engine, &pool, 0, 10).position, 1);
}

#[test]
fn a_key_under_the_manual_picker_stays_on_its_worker_and_the_first_owner_leads_again() {
    let engine = manual_engine(Some(SessionRule {
        assignment: Assignment::MinLoad,
        recovery: Recovery::Original,
        ..SESSIONS
    }));
    let mut pool = vec![candidate(0, 5), candidate(1, 0), candidate(2, 3)];
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 1);
    pool[1].in_flight = 9;
    assert_eq!(place_keyed(&engine, &pool, 7, 20).position, 1);
    pool[1].health.healthy = false;
    assert_eq!(
        place_keyed(&engine, &pool, 7, 30).position,
        2,
        "the fewest in flight of the routable workers"
    );
    pool[1].health.healthy = true;
    assert_eq!(place_keyed(&engine, &pool, 7, 40).position, 1);
    assert_eq!(
        engine.sessions.pins(session(7)),
        Some([WorkerId(101), WorkerId(102)])
    );
}

/// Under manual `Delegate`, picking a different worker below cap by fewest in flight
/// counts as a respill.
#[test]
fn a_respill_under_the_manual_picker_takes_the_fewest_in_flight() {
    let engine = manual_engine(Some(SESSIONS));
    let mut pool = vec![candidate(0, 5), candidate(1, 0), candidate(2, 3)];
    assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 1);
    pool[1].session_in_flight = SESSIONS.inflight_cap;
    pool[1].in_flight = 9;
    let decision = decide_keyed(&engine, &pool, 7, 20);
    let pick = decision.pick().expect("the respill places");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(2));
}

/// For keyless requests, profile filters run before manual placement even without a rule.
#[test]
fn a_keyless_request_under_the_manual_picker_passes_the_profiles_filters() {
    let mut pool = vec![candidate(0, 0), candidate(1, 3), candidate(2, 2)];
    pool[0].health.healthy = false;
    pool[1].active_sessions = 5;
    pool[2].active_sessions = 4;
    let rules = [
        Assignment::Random,
        Assignment::MinLoad,
        Assignment::MinGroup,
        Assignment::Delegate,
    ]
    .map(|assignment| {
        Some(SessionRule {
            assignment,
            ..SESSIONS
        })
    });
    for rule in rules.into_iter().chain([None]) {
        let engine = manual_engine(rule);
        for seed in 1..=64u64 {
            let (taken, _) = decide_seeded(&engine, &pool, 0, seed);
            assert_ne!(taken, 0, "{rule:?}, seed {seed}: the worker that is down");
        }
    }
}

/// Take the session from the keyed request even without a rule. The pick's verdict
/// tells dispatch whether to pin the target.
#[test]
fn a_lease_takes_the_requests_session_and_the_picks_verdict() {
    let pool = vec![candidate(0, 3), candidate(1, 1)];
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(7),
        now_micros: 10,
        ..RequestFacts::default()
    };
    let pick_of = |engine: &Engine| {
        let mut scratch = Scratch::new();
        *engine
            .decide(
                &facts,
                &PoolFacts::default(),
                &pool,
                &Constraints::default(),
                &mut scratch,
            )
            .pick()
            .expect("a pick")
    };
    let lease_of = |pick: &Pick| Lease {
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros: 10,
        ..Lease::default()
    };
    let ruled = manual_engine(Some(SESSIONS));
    let miss = pick_of(&ruled);
    let target = *miss.targets.first().expect("a target");
    ruled.on_dispatched(&lease_of(&miss), &target, Side::Single, 0);
    let hit = pick_of(&ruled);
    assert_eq!(hit.session_verdict, SessionVerdict::Pinned);
    assert_eq!(hit.targets.first().map(|t| t.id), Some(target.id));
    let bare = manual_engine(None);
    let unruled = pick_of(&bare);
    assert_eq!(unruled.session_verdict, SessionVerdict::None);
    let target = *unruled.targets.first().expect("a target");
    bare.on_dispatched(&lease_of(&unruled), &target, Side::Single, 0);
    assert!(bare.sessions.is_empty(), "no rule, no row");
}

/// With a TTL the row survives a decline until expiry. A retry can still claim the key.
#[test]
fn a_keyed_decision_that_names_no_worker_gives_its_keys_room_back_under_no_ttl() {
    let ttl = SessionRule {
        ttl_micros: Some(1_000),
        sweep_micros: 100,
        ..SESSIONS
    };
    for (rule, rows, site) in [(SESSIONS, 0, "no TTL"), (ttl, 1, "a TTL")] {
        let (engine, _) = probed(Box::new(RefusesClass(7)), Some(rule));
        let mut pool = [candidate(0, 1), candidate(1, 2)];
        pool[0].pair_class = 7;
        let declined = decide_keyed(&engine, &pool, 41, 10);
        assert!(declined.pick().is_none(), "{site}: the picker declined");
        assert_eq!(engine.sessions().len(), rows, "{site}");
        pool[0].pair_class = 0;
        assert_eq!(place_keyed(&engine, &pool, 41, 20).position, 0, "{site}");
        // The pin answers where the picker would decline again.
        pool[0].pair_class = 7;
        assert_eq!(place_keyed(&engine, &pool, 41, 30).position, 0, "{site}");
        assert_eq!(engine.sessions().len(), 1, "{site}");
    }
}

/// Only `CommitFailed` and `LateDecision` releases undo this new key's unconfirmed claim.
/// The release removes the row too if there is no TTL and no other request read it.
#[test]
fn a_release_that_takes_its_claim_back_gives_its_keys_room_back_under_no_ttl() {
    let pool = [candidate(0, 0), candidate(1, 5)];
    let claimed = pool[0].id;
    // No arm for the rest: a new reason fails to build here; list it in `reasons` too.
    let takes_claim_back = |reason| match reason {
        ReleaseReason::CommitFailed | ReleaseReason::LateDecision => true,
        ReleaseReason::Abandoned
        | ReleaseReason::ClientGone
        | ReleaseReason::Expired
        | ReleaseReason::WorkerRemoved
        | ReleaseReason::Preempted => false,
    };
    let reasons = [
        ReleaseReason::CommitFailed,
        ReleaseReason::LateDecision,
        ReleaseReason::Abandoned,
        ReleaseReason::ClientGone,
        ReleaseReason::Expired,
        ReleaseReason::WorkerRemoved,
        ReleaseReason::Preempted,
    ];
    for (rule, rows, site) in [(SESSIONS, 0, "no TTL"), (ENDING, 1, "a TTL")] {
        for reason in reasons {
            let takes = takes_claim_back(reason);
            for read_again in [false, true] {
                let site = format!("{site}, {reason:?}, read again: {read_again}");
                let engine = session_engine(rule);
                let decision = decide_keyed(&engine, &pool, 7, 10);
                let pick = decision.pick().expect("a pick");
                assert_eq!(pick.session_verdict, SessionVerdict::Claimed(claimed));
                let lease = Lease {
                    session: session(7),
                    session_verdict: pick.session_verdict,
                    issued_micros: 10,
                    ..Lease::default()
                };
                if read_again {
                    let mut later = pool;
                    later[0].in_flight = 9;
                    let next = decide_keyed(&engine, &later, 7, 20);
                    let hit = next.pick().expect("a pick");
                    assert_eq!(hit.session_verdict, SessionVerdict::Pinned, "{site}");
                    assert_eq!(hit.targets.first().map(|t| t.id), Some(claimed), "{site}");
                }
                engine.on_released(&lease, reason);
                if !takes {
                    let pins = engine.sessions().pins(session(7));
                    assert_eq!(pins, Some([claimed, WorkerId(0)]), "{site}");
                    engine.on_released(&lease, ReleaseReason::CommitFailed);
                }
                let held = if read_again { 1 } else { rows };
                assert_eq!(engine.sessions().len(), held, "{site}");
                let pins = (held == 1).then_some([WorkerId(0); 2]);
                assert_eq!(engine.sessions().pins(session(7)), pins, "{site}");
            }
        }
    }
}

fn places_of(pool: &[Candidate]) -> FxHashMap<WorkerId, u32> {
    let mut map = FxHashMap::with_capacity_and_hasher(pool.len(), Default::default());
    for (at, row) in pool.iter().enumerate() {
        if map.insert(row.id, at as u32).is_some() {
            map.clear();
            break;
        }
    }
    map
}

fn decide_keyed_indexed(
    engine: &Engine,
    pool: &[Candidate],
    places: &FxHashMap<WorkerId, u32>,
    generation: u64,
    key: u64,
    now: u64,
    cx: &Constraints<'_>,
) -> Decision {
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        now_micros: now,
        session_counted: true,
        ..RequestFacts::default()
    };
    let pool_facts = PoolFacts {
        pool_size: pool.len() as u32,
        membership_epoch: generation,
        generation,
        places: Some(places),
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    engine.decide(&facts, &pool_facts, pool, cx, &mut scratch)
}

fn place_keyed_indexed(
    engine: &Engine,
    pool: &[Candidate],
    places: &FxHashMap<WorkerId, u32>,
    generation: u64,
    key: u64,
    now: u64,
) -> Target {
    let decision = decide_keyed_indexed(
        engine,
        pool,
        places,
        generation,
        key,
        now,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("a pick");
    let target = *pick.targets.first().expect("a target");
    let lease = Lease {
        session: session(key),
        session_verdict: pick.session_verdict,
        issued_micros: now,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    target
}

/// Indexed pin lookup resolves without scanning `kept_where` at 8 and 512 workers, including partial kept sets and places.
#[test]
fn a_pin_lookup_with_a_pool_index_does_not_scan_at_8_or_512_workers() {
    for size in [8u32, 512u32] {
        let engine = session_engine(SESSIONS);
        let mut pool: Vec<Candidate> = (0..size).map(|i| candidate(i, 5)).collect();
        let last = (size - 1) as usize;
        pool[last].in_flight = 0;
        let places = places_of(&pool);

        let pinned = place_keyed_indexed(&engine, &pool, &places, 1, 77, 10);
        assert_eq!(pinned.position, size - 1);
        pool[last].in_flight = 9;

        // All rows kept (O(1) whole-pool membership path).
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 77, 20, &Constraints::default());
        let pick = hit.pick().expect("pinned pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(pick.targets.first().map(|t| t.position), Some(size - 1));
        assert_eq!(take_kept_where_tested(), 0, "all kept at {size} workers");

        // Subset kept (one unhealthy row exercises binary search over ascending kept).
        pool[0].health.healthy = false;
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 77, 30, &Constraints::default());
        assert_eq!(
            hit.pick()
                .expect("pinned pick")
                .targets
                .first()
                .map(|t| t.position),
            Some(size - 1)
        );
        assert_eq!(take_kept_where_tested(), 0, "subset kept at {size} workers");
        pool[0].health.healthy = true;

        // Places-restricted subset (odd rows include last).
        let allowed: Vec<u32> = (0..size).filter(|i| i % 2 == 1).collect();
        let held = Constraints {
            places: Some(&allowed),
            ..Constraints::default()
        };
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 77, 40, &held);
        assert_eq!(
            hit.pick()
                .expect("pinned pick")
                .targets
                .first()
                .map(|t| t.position),
            Some(size - 1)
        );
        assert_eq!(take_kept_where_tested(), 0, "places kept at {size} workers");
    }
}

/// Leaving workers miss the list's index in O(1) and fall back to failover or fresh placement.
#[test]
fn a_pinned_worker_that_left_the_pool_falls_back_in_o1() {
    let engine = session_engine(SessionRule {
        recovery: Recovery::Original,
        ..SESSIONS
    });
    let mut pool: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    pool[500].in_flight = 0;
    pool[400].in_flight = 1;
    let places = places_of(&pool);
    let primary = place_keyed_indexed(&engine, &pool, &places, 1, 91, 10);
    assert_eq!(primary.id, WorkerId(600));

    // Create a failover pin on worker 400 while 500 is briefly down, then restore 500.
    pool[500].health.healthy = false;
    let failover = place_keyed_indexed(&engine, &pool, &places, 1, 91, 20);
    assert_eq!(failover.id, WorkerId(500));
    pool[500].health.healthy = true;
    assert_eq!(
        engine.sessions().pins(session(91)),
        Some([primary.id, failover.id])
    );

    // Primary leaves the pool: O(1) lookup falls back to failover without scanning.
    let mut without_primary: Vec<Candidate> = pool
        .iter()
        .copied()
        .filter(|c| c.id != primary.id)
        .enumerate()
        .map(|(i, mut c)| {
            c.position = i as u32;
            c
        })
        .collect();
    let places2 = places_of(&without_primary);
    let _ = take_kept_where_tested();
    let decision = decide_keyed_indexed(
        &engine,
        &without_primary,
        &places2,
        2,
        91,
        30,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("failover pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.id), Some(failover.id));
    assert_eq!(take_kept_where_tested(), 0);

    // Failover leaves too: O(1) misses for both pins, fresh placement claims a standing worker.
    without_primary.retain(|c| c.id != failover.id);
    for (i, c) in without_primary.iter_mut().enumerate() {
        c.position = i as u32;
    }
    without_primary[10].in_flight = 0;
    let places3 = places_of(&without_primary);
    let _ = take_kept_where_tested();
    let decision = decide_keyed_indexed(
        &engine,
        &without_primary,
        &places3,
        3,
        91,
        40,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("fresh pick");
    let chosen = pick.targets.first().expect("a target").id;
    assert_eq!(chosen, without_primary[10].id);
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(chosen));
    assert_eq!(take_kept_where_tested(), 0);
}

/// Unhealthy pinned workers fail the binary-search membership check and fall back cleanly.
#[test]
fn an_unhealthy_pinned_worker_falls_back_in_o1() {
    let engine = session_engine(SessionRule {
        recovery: Recovery::Original,
        ..SESSIONS
    });
    let mut pool: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    pool[500].in_flight = 0;
    pool[400].in_flight = 1;
    let places = places_of(&pool);
    let primary = place_keyed_indexed(&engine, &pool, &places, 1, 92, 10);
    assert_eq!(primary.position, 500);

    pool[500].health.healthy = false;
    let _ = take_kept_where_tested();
    let failover = place_keyed_indexed(&engine, &pool, &places, 1, 92, 20);
    assert_eq!(failover.position, 400);
    assert_eq!(take_kept_where_tested(), 0);

    // Primary recovers, then goes unhealthy again: failover is followed in O(1).
    pool[500].health.healthy = true;
    assert_eq!(
        place_keyed_indexed(&engine, &pool, &places, 1, 92, 30).position,
        500
    );
    pool[500].health.healthy = false;
    let _ = take_kept_where_tested();
    let decision =
        decide_keyed_indexed(&engine, &pool, &places, 1, 92, 40, &Constraints::default());
    let pick = decision.pick().expect("failover pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(400));
    assert_eq!(take_kept_where_tested(), 0);

    // Both pins unhealthy: neither is chosen, fresh healthy worker is claimed in O(1).
    pool[400].health.healthy = false;
    pool[12].in_flight = 0;
    let _ = take_kept_where_tested();
    let decision =
        decide_keyed_indexed(&engine, &pool, &places, 1, 92, 50, &Constraints::default());
    let pick = decision.pick().expect("fresh pick");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(12));
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(pool[12].id));
    assert_eq!(take_kept_where_tested(), 0);
}

/// A pin made in one list generation resolves to its worker's new position in the next generation.
#[test]
fn a_pinned_worker_in_a_new_list_generation_is_followed_at_its_new_position() {
    let engine = session_engine(SESSIONS);
    let mut gen1: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    gen1[500].in_flight = 0;
    let places1 = places_of(&gen1);
    let pinned = place_keyed_indexed(&engine, &gen1, &places1, 1, 93, 10);
    assert_eq!(pinned.position, 500);
    let pinned_id = pinned.id;

    // Generation 2: shift and replace workers so `pinned_id` sits at 17 and a new worker sits at 500.
    let mut gen2: Vec<Candidate> = (0..512)
        .map(|i| Candidate {
            position: i,
            id: WorkerId(10_000 + u64::from(i)),
            key: 10_000 + i,
            health: Health {
                healthy: true,
                ..Health::default()
            },
            in_flight: 1,
            ..Candidate::default()
        })
        .collect();
    gen2[17].id = pinned_id;
    gen2[17].in_flight = 9;
    let places2 = places_of(&gen2);

    // All healthy in generation 2: resolves to new position 17, not 500.
    let _ = take_kept_where_tested();
    let hit = decide_keyed_indexed(&engine, &gen2, &places2, 2, 93, 20, &Constraints::default());
    let pick = hit.pick().expect("pinned in gen2");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.trace.generation, 2);
    assert_eq!(pick.targets.first().map(|t| t.id), Some(pinned_id));
    assert_eq!(pick.targets.first().map(|t| t.position), Some(17));
    assert_eq!(take_kept_where_tested(), 0);

    // Partial kept set in generation 2 (row 0 unhealthy): binary search still finds row 17 without scanning.
    gen2[0].health.healthy = false;
    let _ = take_kept_where_tested();
    let hit = decide_keyed_indexed(&engine, &gen2, &places2, 2, 93, 30, &Constraints::default());
    let pick = hit.pick().expect("pinned in gen2 subset");
    assert_eq!(pick.targets.first().map(|t| t.id), Some(pinned_id));
    assert_eq!(pick.targets.first().map(|t| t.position), Some(17));
    assert_eq!(take_kept_where_tested(), 0);

    // A stale map from gen1 cannot misroute to the wrong worker at index 500.
    let hit = decide_keyed_indexed(&engine, &gen2, &places1, 2, 93, 40, &Constraints::default());
    let pick = hit.pick().expect("pinned under stale map");
    assert_eq!(pick.targets.first().map(|t| t.id), Some(pinned_id));
    assert_eq!(pick.targets.first().map(|t| t.position), Some(17));
}

/// Both the lifted kept-key cap check, Claim::Standing, and indexed respill with a capped alternate resolve without scanning.
#[test]
fn claim_standing_and_kept_cap_check_resolve_in_o1() {
    // 1) Claim::Standing via renamed pin.
    let engine = session_engine(SESSIONS);
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    pool[10].in_flight = 1;
    let places = places_of(&pool);
    let home = place_keyed_indexed(&engine, &pool, &places, 1, 94, 10);
    assert_eq!(home.position, 60);
    let stands = WorkerId(90_000);
    engine.on_membership(&Membership::Replaced {
        old: home.id,
        new: stands,
    });
    engine.pins_follow(home.id, stands);
    // `home.id` is still in `pool` while the pin holds `stands`, so lookup misses and
    // `place` picks `home.id` again; `claim` answers `Claim::Standing(home.id, ..)` and
    // `at_cap` runs `hand_on`/`respill` (which keeps the single target when the pin wins again).
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    let _ = take_kept_where_tested();
    let handed = decide_keyed_indexed(&engine, &pool, &places, 1, 94, 100, &Constraints::default());
    let pick = handed.pick().expect("standing claim handled");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.len(), 1);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(60));
    assert_eq!(take_kept_where_tested(), 0);

    // 2) KEPT && pins.contains(&first) with inflight_cap != 0.
    let mut kept_engine = session_engine_of(
        Profile {
            name: "kept".into(),
            filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        },
        SESSIONS,
    );
    kept_engine.places_by_key(0);
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    let places = places_of(&pool);
    let owner = place_keyed_indexed(&kept_engine, &pool, &places, 1, 95, 10);
    assert_eq!(owner.position, 60);
    // Owner is overloaded and at cap: unlifted pass filters it out, lifted pass picks it again,
    // cap check triggers hand_on/respill onto an un-overloaded worker under cap.
    pool[60].health.overloaded = true;
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    pool[10].in_flight = 1;
    let _ = take_kept_where_tested();
    let handed = decide_keyed_indexed(
        &kept_engine,
        &pool,
        &places,
        1,
        95,
        20,
        &Constraints::default(),
    );
    let pick = handed.pick().expect("respill on kept pin");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(10));
    assert_eq!(take_kept_where_tested(), 0);

    // 3) Indexed respill drops a capped alternate directly from `candidates[row]`.
    let respill_engine = session_engine(SESSIONS);
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    let places = places_of(&pool);
    let home = place_keyed_indexed(&respill_engine, &pool, &places, 1, 97, 10);
    assert_eq!(home.position, 60);
    pool[60].in_flight = 9;
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    pool[10].in_flight = 0;
    pool[11].in_flight = 1;
    pool[11].session_in_flight = SESSIONS.inflight_cap;
    pool[12].in_flight = 2;
    let _ = take_kept_where_tested();
    let decision = decide_keyed_indexed(
        &respill_engine,
        &pool,
        &places,
        1,
        97,
        20,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("respill with alternates");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    let positions: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    assert_eq!(positions[0], 10);
    assert!(!positions.contains(&11), "capped alternate must be dropped");
    assert!(positions.contains(&12), "uncapped alternate stays");
    assert_eq!(take_kept_where_tested(), 0);
}

/// Duplicate worker ids leave the map empty and fall back to exact scan behavior.
#[test]
fn a_pool_with_duplicate_worker_ids_keeps_exact_pin_behavior() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![candidate(0, 0), candidate(1, 5), candidate(2, 5)];
    pool[1].id = pool[0].id;
    let places = places_of(&pool);
    assert!(places.is_empty(), "duplicate ids clear the index");
    let first = place_keyed_indexed(&engine, &pool, &places, 1, 96, 10);
    assert_eq!(first.position, 0);
    pool[0].health.healthy = false;
    let next = decide_keyed_indexed(&engine, &pool, &places, 1, 96, 20, &Constraints::default());
    let pick = next.pick().expect("duplicate row still pinned");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
}

/// Pin lookup on a full-path InProcess binding stays O(1) at 8 and 512 workers and across list generations.
#[cfg(feature = "in-process")]
#[test]
fn a_full_path_session_pin_lookup_does_not_grow_with_pool_size() {
    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker},
            builder::BasicWorkerBuilder,
        },
        model_card::ModelCard,
        test_support::no_health_check,
        worker::{WorkerSpec, WorkerStatus, WorkerType},
    };

    use crate::{
        document::{AppliedSpec, MANUAL_SESSION_HEADER},
        engine::{
            in_process::InProcess, records::worker_id, PlaceRequest, PublishedList, WorkerLists,
        },
        tracking::lease::TransportClass,
    };

    let make_worker = |port: usize| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: WorkerType::Regular,
            ..WorkerSpec::new(format!("http://10.0.0.1:{port}"))
        };
        let w = <BasicWorkerBuilder>::from_spec(spec)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w) as Arc<dyn Worker>
    };

    let measure = |workers_count: usize| -> usize {
        let mut document = PolicySpec::preset("manual").expect("manual preset");
        let rr = PolicySpec::preset("round_robin").expect("round_robin preset");
        document.profiles = rr.profiles;
        let twin = document.profiles["round_robin"].clone();
        document.profiles.insert("twin".into(), twin);
        document.bindings[0].profile = Some(spec::ProfileNames::One("round_robin".into()));
        document.bindings[0].shadow = Some(spec::ShadowSpec::Profile("twin".into()));
        let rule = document.sessions.get_mut("manual").expect("manual rule");
        rule.assignment = Assignment::Delegate;
        let spec = AppliedSpec::validate(&document).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let workers: Vec<Arc<dyn Worker>> =
            (0..workers_count).map(|i| make_worker(8000 + i)).collect();
        let last_id = worker_id(workers[workers_count - 1].as_ref());
        let list = PublishedList::new(workers.clone().into());
        let mut target_key = None;
        for k in 1..=(workers_count as u64 * 4) {
            let key = format!("sess-{k}");
            let headers = [(MANUAL_SESSION_HEADER, key.as_str())];
            let mut req = PlaceRequest::of("m", WorkerLists::Single(list.lent()));
            req.headers = &headers;
            let mut placement = engine.place(&req).expect("placed");
            let id = placement.id();
            placement.sent(Side::Single);
            let end = Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, id);
            placement.ended(Side::Single, end);
            if id == last_id {
                target_key = Some(key);
                break;
            }
        }
        let key = target_key.expect("last worker pinned");
        let _ = take_kept_where_tested();
        let headers = [(MANUAL_SESSION_HEADER, key.as_str())];
        let mut req = PlaceRequest::of("m", WorkerLists::Single(list.lent()));
        req.headers = &headers;
        let placement = engine.place(&req).expect("pinned hit");
        assert_eq!(placement.id(), last_id);
        let tested = take_kept_where_tested();

        // New list generation: remove worker 0 so the pinned worker moves to index `workers_count - 2`.
        let shifted: Vec<Arc<dyn Worker>> = workers[1..].to_vec();
        let list2 = PublishedList::new(shifted.into());
        let _ = take_kept_where_tested();
        let mut req2 = PlaceRequest::of("m", WorkerLists::Single(list2.lent()));
        req2.headers = &headers;
        let placement2 = engine
            .place(&req2)
            .expect("pinned hit in new list generation");
        assert_eq!(placement2.id(), last_id);
        assert_eq!(take_kept_where_tested(), 0);
        tested
    };

    let at_8 = measure(8);
    let at_512 = measure(512);
    assert_eq!(at_8, 0, "expected no kept_where scan at 8 workers");
    assert_eq!(at_512, 0, "expected no kept_where scan at 512 workers");
}

/// Narrowed pools resolve pinned rows via binary search over ascending `buf.kept` without scanning.
#[test]
fn a_narrowed_pool_resolves_pinned_rows_by_binary_search_without_scanning() {
    let engine = session_engine(SESSIONS);
    let mut pool: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    let places = places_of(&pool);

    // Pin workers at the front (0), middle (252), back (511), and an excluded slot (13).
    for &(key, pos) in &[(101u64, 0usize), (102, 252), (103, 511), (104, 13)] {
        pool[pos].in_flight = 0;
        let placed = place_keyed_indexed(&engine, &pool, &places, 1, key, 10);
        assert_eq!(placed.position, pos as u32);
        pool[pos].in_flight = 5;
    }

    // Narrow via health filter to multiples of 7 plus 511 (75 kept rows of 512).
    for (i, c) in pool.iter_mut().enumerate() {
        c.health.healthy = i.is_multiple_of(7) || i == 511;
    }
    for &(key, expected) in &[(101u64, 0u32), (102, 252), (103, 511)] {
        let _ = take_kept_where_tested();
        let hit =
            decide_keyed_indexed(&engine, &pool, &places, 1, key, 20, &Constraints::default());
        let pick = hit.pick().expect("narrowed pinned pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(pick.targets.first().map(|t| t.position), Some(expected));
        assert_eq!(take_kept_where_tested(), 0);
    }

    // Filtered-out pin (13) misses binary search and claims a healthy row without scanning.
    pool[7].in_flight = 0;
    let _ = take_kept_where_tested();
    let miss = decide_keyed_indexed(&engine, &pool, &places, 1, 104, 20, &Constraints::default());
    let pick = miss.pick().expect("fallback pick");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(7));
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(pool[7].id));
    assert_eq!(take_kept_where_tested(), 0);

    // Narrow further via `Constraints::places` (`open_held` / `keep_held` path).
    let subset = [0u32, 252, 511];
    let held = Constraints {
        places: Some(&subset),
        ..Constraints::default()
    };
    for &(key, expected) in &[(101u64, 0u32), (102, 252), (103, 511)] {
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, key, 30, &held);
        let pick = hit.pick().expect("held narrowed pinned pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(pick.targets.first().map(|t| t.position), Some(expected));
        assert_eq!(take_kept_where_tested(), 0);
    }
}

/// A narrowing picker that permutes `buf.kept` must not break the `Claim::Standing` lookup.
#[test]
fn a_narrowing_picker_reordering_kept_preserves_claim_standing() {
    let engine = session_engine_of(
        Profile {
            name: "count-first".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(CountFirst),
        },
        SESSIONS,
    );
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    let places = places_of(&pool);
    let home = place_keyed_indexed(&engine, &pool, &places, 1, 105, 10);
    assert_eq!(home.position, 60);

    // Rename `home.id` -> `stands` so initial lookup misses, `place` picks `home.id` again, and
    // `claim` answers `Claim::Standing(home.id, ..)`.
    let stands = WorkerId(91_000);
    engine.on_membership(&Membership::Replaced {
        old: home.id,
        new: stands,
    });
    engine.pins_follow(home.id, stands);

    // Partial kept set (row 0 unhealthy -> 63 < 64) forces the non-full path; `CountFirst::narrow`
    // swaps row 60 (`in_flight = 0`) to `kept[0]`, leaving `buf.kept` unsorted before `Claim::Standing`.
    // `home` at cap triggers `hand_on`/`respill` (which collapses targets to 1) only if `Claim::Standing` finds it.
    pool[0].health.healthy = false;
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    let _ = take_kept_where_tested();
    let decision =
        decide_keyed_indexed(&engine, &pool, &places, 1, 105, 20, &Constraints::default());
    let pick = decision.pick().expect("standing claim after narrow");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.len(), 1);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(60));
    assert_eq!(take_kept_where_tested(), 0);
}

/// Staged (non-folded) filter passes keep `buf.kept` ascending and resolve pins via the pool index.
#[test]
fn a_staged_filter_pass_resolves_session_pins_via_pool_index() {
    #[derive(Debug)]
    struct KeepEven;
    impl Lifecycle for KeepEven {}
    impl Filter for KeepEven {
        fn name(&self) -> &'static str {
            "keep-even"
        }
        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position.is_multiple_of(2)
        }
    }

    let engine = session_engine_of(
        Profile {
            name: "staged".into(),
            filters: vec![Box::new(Healthy), Box::new(KeepEven)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        },
        SESSIONS,
    );
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[62].in_flight = 0;
    let places = places_of(&pool);
    let pinned = place_keyed_indexed(&engine, &pool, &places, 1, 106, 10);
    assert_eq!(pinned.position, 62);
    pool[62].in_flight = 9;

    // 32 of 64 kept through the staged filter pass: resolves via index + binary search.
    let _ = take_kept_where_tested();
    let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 106, 20, &Constraints::default());
    let pick = hit.pick().expect("staged pinned pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(62));
    assert_eq!(take_kept_where_tested(), 0);

    // Unhealthy pinned row misses via binary search and claims another even row without scanning.
    pool[62].health.healthy = false;
    pool[4].in_flight = 0;
    let _ = take_kept_where_tested();
    let miss = decide_keyed_indexed(&engine, &pool, &places, 1, 106, 30, &Constraints::default());
    let pick = miss.pick().expect("staged fallback pick");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(4));
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(pool[4].id));
    assert_eq!(take_kept_where_tested(), 0);
}

/// Paired session passes (both folded and staged) resolve pins through `PairPools::{prefill,decode}_places`.
#[test]
fn a_paired_session_pass_resolves_pins_through_side_places_maps() {
    #[derive(Debug)]
    struct KeepAllCustom;
    impl Lifecycle for KeepAllCustom {}
    impl Filter for KeepAllCustom {
        fn name(&self) -> &'static str {
            "keep-all-custom"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    let make_side = |first_id: u64| -> Vec<Candidate> {
        let mut rows = classed_rows(&vec![1; 64]);
        for row in &mut rows {
            row.id = WorkerId(first_id + u64::from(row.position));
            row.in_flight = 5;
        }
        rows
    };

    for staged in [false, true] {
        let mut filters: Vec<Box<dyn Filter>> = vec![Box::new(Healthy)];
        if staged {
            filters.push(Box::new(KeepAllCustom));
        }
        let profile = Profile {
            name: if staged { "pair-staged" } else { "pair-folded" }.into(),
            filters,
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        };
        let rule = SessionRule {
            assignment: Assignment::Delegate,
            inflight_cap: 0,
            ..SESSIONS
        };
        let binding = Binding {
            decode_profile: Some(0),
            sessions: Some(rule),
            ..pair_binding()
        };
        let engine = Engine::new(vec![profile], vec![binding], 1, Needs::default());

        let mut prefills = make_side(1_000);
        let mut decodes = make_side(2_000);
        prefills[60].in_flight = 0;
        decodes[58].in_flight = 0;
        let prefill_places = places_of(&prefills);
        let decode_places = places_of(&decodes);

        let facts = RequestFacts {
            session_key: Identity::hashed(107),
            now_micros: 10,
            ..request(7)
        };
        let mut scratch = Scratch::new();
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_places: Some(&prefill_places),
            decode_places: Some(&decode_places),
            ..PairPools::default()
        };
        let first = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = first.pick().expect("initial pair pick");
        let target = *pick.targets.first().expect("prefill target");
        let pair = target.pair.expect("decode target");
        assert_eq!((target.position, pair.decode_position), (60, 58));

        let prefill_lease = Lease {
            session: RequestFacts {
                phase: Phase::Prefill,
                ..facts
            }
            .session(),
            session_verdict: pick.session_verdict,
            ..Lease::default()
        };
        engine.on_dispatched(
            &prefill_lease,
            &Target {
                pair: None,
                ..target
            },
            Side::Prefill,
            0,
        );
        let decode_lease = Lease {
            session: RequestFacts {
                phase: Phase::Decode,
                ..facts
            }
            .session(),
            session_verdict: pair.decode_verdict.on(pair.decode_id),
            ..Lease::default()
        };
        engine.on_dispatched(
            &decode_lease,
            &Target {
                position: pair.decode_position,
                id: pair.decode_id,
                dp_rank: pair.decode_dp_rank,
                pair: None,
            },
            Side::Decode,
            0,
        );

        prefills[60].in_flight = 9;
        decodes[58].in_flight = 9;

        // 1) Full sides: O(1) whole-pool membership.
        let _ = take_kept_where_tested();
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_places: Some(&prefill_places),
            decode_places: Some(&decode_places),
            ..PairPools::default()
        };
        let hit = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = hit.pick().expect("pinned pair pick");
        let target = *pick.targets.first().expect("prefill target");
        let pair = target.pair.expect("decode target");
        assert_eq!((target.position, pair.decode_position), (60, 58));
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(take_kept_where_tested(), 0, "staged={staged} full sides");

        // 2) Narrowed sides (row 0 unhealthy -> 63 of 64 kept): index + binary search.
        prefills[0].health.healthy = false;
        decodes[0].health.healthy = false;
        let _ = take_kept_where_tested();
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_places: Some(&prefill_places),
            decode_places: Some(&decode_places),
            ..PairPools::default()
        };
        let hit = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = hit.pick().expect("narrowed pinned pair pick");
        let target = *pick.targets.first().expect("prefill target");
        let pair = target.pair.expect("decode target");
        assert_eq!((target.position, pair.decode_position), (60, 58));
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(
            take_kept_where_tested(),
            0,
            "staged={staged} narrowed sides"
        );
    }
}
