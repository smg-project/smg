use super::*;

mod pin_lookups;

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
    let undated = Lease {
        issued_micros: 0,
        ..leased(2_400)
    };
    assert_eq!(pins(), Some([claimed, WorkerId(0)]), "the key started over");
    engine.on_released(&undated, ReleaseReason::CommitFailed);
    assert_eq!(pins(), Some([WorkerId(0); 2]), "by its worker");
}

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

const ENDING: SessionRule = SessionRule {
    ttl_micros: Some(1_000),
    sweep_micros: 100,
    ..SESSIONS
};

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

#[test]
fn a_key_whose_claim_makes_its_entry_keeps_its_pin_for_its_idle_time() {
    let staged = Arc::new(Mutex::new(None));
    let picker = PassesBeside(FirstKept, Arc::clone(&staged));
    let (engine, _) = probed(Box::new(picker), Some(ENDING));
    let table = engine.sessions();
    table.sweep_due(0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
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
    let ends = table.held(session(41)).map(|(_, ends)| ends);
    assert_eq!(ends, Some(SessionExpiry::At(2_200)));
    pool[0].health.healthy = true;
    let (next, verdict) = sent_keyed(&engine, &pool, 41, 1_160);
    assert_eq!((next.position, verdict), (1, SessionVerdict::Pinned));
    let (afresh, _) = sent_keyed(&engine, &pool, 41, 3_300);
    assert_eq!(afresh.position, 0, "a new life");
}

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
        pool[0].pair_class = 7;
        assert_eq!(place_keyed(&engine, &pool, 41, 30).position, 0, "{site}");
        assert_eq!(engine.sessions().len(), 1, "{site}");
    }
}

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

#[test]
fn an_unhealthy_pin_is_not_followed_without_a_healthy_filter() {
    struct Rows<'a>(&'a [Candidate]);
    impl PoolRows for Rows<'_> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn read(&self, place: u32) -> Option<Candidate> {
            self.0.get(place as usize).copied()
        }
        fn place_of(&self, id: WorkerId) -> Option<u32> {
            self.0.iter().position(|r| r.id == id).map(|at| at as u32)
        }
        fn generation(&self) -> u64 {
            1
        }
    }
    let rr = || Profile {
        name: "rr".into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    for (recovery, returns_to_a) in [(Recovery::Original, true), (Recovery::Latest, false)] {
        let rule = SessionRule {
            recovery,
            ..SESSIONS
        };
        let engine = session_engine_of(rr(), rule);
        let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
        let first = place_keyed(&engine, &pool, 7, 10);
        assert_eq!(first.position, 0, "first request pins key to worker a");
        // Advance round-robin back to 0 so placement also tests skipping a.
        for turn in 0..2 {
            let unkeyed = RequestFacts {
                model: "m",
                now_micros: 11 + turn,
                ..RequestFacts::default()
            };
            let _ = engine.decide(
                &unkeyed,
                &PoolFacts::default(),
                &pool,
                &Constraints::default(),
                &mut Scratch::new(),
            );
        }
        pool[0].health.healthy = false;
        let keyed_req = RequestFacts {
            model: "m",
            session_key: Identity::hashed(7),
            now_micros: 20,
            ..RequestFacts::default()
        };
        assert!(
            engine
                .decide_keyed(&keyed_req, &Rows(&pool), &Constraints::default())
                .is_none(),
            "keyed path must not follow unhealthy pin ({recovery:?})"
        );
        let next = decide_keyed(&engine, &pool, 7, 20);
        let picked = next.pick().expect("a live worker pick");
        assert_ne!(
            picked.targets.first().map(|t| t.position),
            Some(0),
            "pin on unhealthy worker a must not be followed"
        );
        assert!(
            picked.targets.iter().all(|t| t.position != 0),
            "unhealthy worker a must not appear in targets ({recovery:?})"
        );
        let moved = place_keyed(&engine, &pool, 7, 21);
        assert_ne!(moved.position, 0, "moved to a live worker ({recovery:?})");
        for step in 0..3 {
            let again = place_keyed(&engine, &pool, 7, 22 + step);
            assert_eq!(
                again.position, moved.position,
                "stays on new pin while a is down"
            );
        }
        pool[0].health.healthy = true;
        let back = place_keyed(&engine, &pool, 7, 30);
        assert_eq!(back.position == 0, returns_to_a, "recovery ({recovery:?})");
    }
    // Open breaker, stalled, draining, and host mask each refuse the pin like `healthy`.
    type Mark = (&'static str, fn(&mut Candidate), &'static [u32]);
    let cases: [Mark; 4] = [
        ("breaker_open", |c| c.health.breaker_open = true, &[]),
        ("stalled", |c| c.health.stalled = true, &[]),
        ("draining", |c| c.health.draining = true, &[]),
        ("masked", |_| {}, &[0]),
    ];
    for (name, mark, masked) in cases {
        let engine = session_engine_of(rr(), SESSIONS);
        let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
        assert_eq!(place_keyed(&engine, &pool, 7, 10).position, 0);
        mark(&mut pool[0]);
        let cx = Constraints {
            stalled: masked,
            ..Constraints::default()
        };
        let req = RequestFacts {
            model: "m",
            session_key: Identity::hashed(7),
            now_micros: 20,
            ..RequestFacts::default()
        };
        assert!(
            engine.decide_keyed(&req, &Rows(&pool), &cx).is_none(),
            "{name}: keyed path refuses pin"
        );
        let decision = engine.decide(&req, &PoolFacts::default(), &pool, &cx, &mut Scratch::new());
        let pick = decision.pick().expect("a live worker");
        assert_ne!(
            pick.targets.first().map(|t| t.position),
            Some(0),
            "{name}: full path refuses pin"
        );
    }
}

#[test]
fn reading_a_dead_pin_on_unkept_pass_without_a_healthy_filter_does_not_renew_idle_time() {
    let profile = Profile {
        name: "rr".into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let rule = SessionRule {
        ttl_micros: Some(60_000_000),
        sweep_micros: 10_000_000,
        ..SESSIONS
    };
    let engine = session_engine_of(profile, rule);
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let first = place_keyed(&engine, &pool, 7, 1_000);
    assert_eq!(first.position, 0);
    let before = engine.sessions().held(session(7)).expect("a pin");
    for row in &mut pool {
        row.health.healthy = false;
    }
    let decision = decide_keyed(&engine, &pool, 7, 30_000_000);
    let after = engine.sessions().held(session(7)).expect("a pin");
    assert_eq!(after, before, "reading a dead pin must not renew idle time");
    assert!(
        matches!(
            decision,
            Decision::Shed(ref s) if s.reason == ShedReason::NoEndpoints && s.emptied_by == "healthy"
        ),
        "expected NoEndpoints shed from healthy, got {decision:?}"
    );
}

#[test]
fn a_dead_pin_on_the_kept_branch_refuses_the_dead_worker_and_matches_healthy_filter_order() {
    let profile = || Profile {
        name: "rr".into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let rule = SessionRule {
        ttl_micros: Some(60_000_000),
        sweep_micros: 10_000_000,
        ..SESSIONS
    };
    let mut engine = session_engine_of(profile(), rule);
    engine.places_by_key(0);
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let first = place_keyed(&engine, &pool, 7, 1_000);
    assert_eq!(first.position, 0);
    pool[0].health.healthy = false;
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(7),
        now_micros: 20_000,
        session_counted: true,
        ..RequestFacts::default()
    };
    let moved = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let pick = moved.pick().expect("kept branch moves off dead worker a");
    assert_ne!(pick.targets.first().map(|t| t.position), Some(0));
    // When every worker is unhealthy, kept matches `filter: [healthy]` (lookup before lifted shed).
    let mut engine = session_engine_of(profile(), rule);
    engine.places_by_key(0);
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    assert_eq!(place_keyed(&engine, &pool, 7, 1_000).position, 0);
    let before = engine.sessions().held(session(7)).expect("a pin");
    for row in &mut pool {
        row.health.healthy = false;
    }
    let later = RequestFacts {
        now_micros: 30_000_000,
        ..facts
    };
    let decision = engine.decide(
        &later,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(
        matches!(
            decision,
            Decision::Shed(ref s) if s.reason == ShedReason::NoEndpoints && s.emptied_by == "healthy"
        ),
        "expected NoEndpoints shed from healthy, got {decision:?}"
    );
    let after = engine.sessions().held(session(7)).expect("a pin");
    assert_eq!(after.0, before.0, "dead pin does not move");
    assert_ne!(
        after.1, before.1,
        "kept branch keeps main lookup-before-lifted order"
    );
}

#[test]
fn staged_pass_without_healthy_filter_fuses_health_into_first_row_wise_filter() {
    #[derive(Debug)]
    struct SeesHealthy {
        seen: Arc<Mutex<Vec<u32>>>,
        soft: bool,
    }
    impl Filter for SeesHealthy {
        fn name(&self) -> &'static str {
            "sees-healthy"
        }
        fn row_wise(&self) -> bool {
            true
        }
        fn soft(&self) -> bool {
            self.soft
        }
        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            self.seen.lock().unwrap().push(c.position);
            c.in_flight < 5
        }
        fn retain(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &Constraints<'_>,
            _: &mut Vec<u32>,
        ) {
            panic!("fused path must not call bulk retain");
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let profile = Profile {
        name: "unfolded-soft".into(),
        filters: vec![Box::new(SeesHealthy {
            seen: Arc::clone(&seen),
            soft: true,
        })],
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let engine = session_engine_of(profile, SESSIONS);
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 9)];
    let pinned = place_keyed(&engine, &pool, 7, 10).position;
    let live = 1 - pinned;
    pool[pinned as usize].health.healthy = false;
    seen.lock().unwrap().clear();
    let next = decide_keyed(&engine, &pool, 7, 20);
    let pick = next.pick().expect("a live worker");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(live));
    assert_eq!(*seen.lock().unwrap(), vec![live, 2]);
    // Soft-filter fallback restores both healthy rows when every healthy row fails the soft filter.
    pool[live as usize].in_flight = 9;
    seen.lock().unwrap().clear();
    let stepped = decide_keyed(&engine, &pool, 8, 25);
    let pick = stepped.pick().expect("soft fallback keeps healthy rows");
    let mut kept: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    kept.sort_unstable();
    assert_eq!(kept, vec![live, 2]);
    assert_eq!(*seen.lock().unwrap(), vec![live, 2]);
    // All unhealthy sheds `healthy` without calling the fused filter.
    for row in &mut pool {
        row.health.healthy = false;
    }
    seen.lock().unwrap().clear();
    let shed = decide_keyed(&engine, &pool, 9, 30);
    assert!(matches!(
        shed,
        Decision::Shed(ref s) if s.reason == ShedReason::NoEndpoints && s.emptied_by == "healthy"
    ));
    assert!(seen.lock().unwrap().is_empty());
    // Hard row-wise filter fusion attributes empties to the hard filter when healthy rows exist.
    let hard_seen = Arc::new(Mutex::new(Vec::new()));
    let hard_profile = Profile {
        name: "unfolded-hard".into(),
        filters: vec![Box::new(SeesHealthy {
            seen: Arc::clone(&hard_seen),
            soft: false,
        })],
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let hard_engine = session_engine_of(hard_profile, SESSIONS);
    let mut pool = [candidate(0, 0), candidate(1, 9)];
    pool[0].health.healthy = false;
    let hard_shed = decide_keyed(&hard_engine, &pool, 10, 40);
    assert!(matches!(
        hard_shed,
        Decision::Shed(ref s) if s.emptied_by == "sees-healthy"
    ));
    assert_eq!(*hard_seen.lock().unwrap(), vec![1]);
}

#[test]
fn indexed_not_tried_followed_by_has_room_rule_fuses_health_with_exclusion_index() {
    use crate::{
        engine::id_set::id_set_fill_count,
        stages::{
            cost_terms::CostTerm,
            filters::{HasRoomRule, NotTried},
        },
    };
    let room = HasRoomRule::new(&[(CostTerm::InFlight, 1.0)], 0.0, 0.0, 5.0, 0.0, None);
    let profile = Profile {
        name: "not-tried-room".into(),
        filters: vec![Box::new(NotTried), Box::new(room)],
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let engine = session_engine_of(profile, SESSIONS);
    let mut pool: Vec<Candidate> = (0..10).map(|i| candidate(i, 0)).collect();
    pool[0].health.healthy = false;
    let tried: Vec<WorkerId> = (1..=5).map(|i| pool[i].id).collect();
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(21),
        now_micros: 100,
        tried: &tried,
        ..RequestFacts::default()
    };
    let fills_before = id_set_fill_count();
    let standalone_before = standalone_healthy_retains();
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(
        standalone_healthy_retains(),
        standalone_before,
        "indexed NotTried must fuse health without invoking standalone health pass"
    );
    assert_eq!(
        id_set_fill_count(),
        fills_before + 1,
        "indexed NotTried must prepare the exclusion set exactly once inside fused health pass"
    );
    let pick = decision.pick().expect("healthy untried workers stand");
    assert!(pick.targets.iter().all(|t| t.position >= 6));
    // Soft fallback when all healthy rows are tried restores only healthy rows, never dead 0.
    let all_healthy: Vec<WorkerId> = (1..10).map(|i| pool[i].id).collect();
    let facts_all = RequestFacts {
        tried: &all_healthy,
        session_key: Identity::hashed(22),
        ..facts
    };
    let stepped = engine.decide(
        &facts_all,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let pick = stepped.pick().expect("soft fallback restores healthy rows");
    assert!(pick.targets.iter().all(|t| t.position != 0));
    // Host exclusions with empty `tried` must not skip leading `NotTried`.
    let facts_excl = RequestFacts {
        tried: &[],
        session_key: Identity::hashed(23),
        ..facts
    };
    let cx_excl = Constraints {
        excluded: &tried,
        ..Constraints::default()
    };
    let fills_before_excl = id_set_fill_count();
    let excluded_only = engine.decide(
        &facts_excl,
        &PoolFacts::default(),
        &pool,
        &cx_excl,
        &mut Scratch::new(),
    );
    assert_eq!(standalone_healthy_retains(), standalone_before);
    assert_eq!(id_set_fill_count(), fills_before_excl + 1);
    let pick = excluded_only
        .pick()
        .expect("healthy non-excluded workers stand");
    assert!(pick.targets.iter().all(|t| t.position >= 6));
    for row in &mut pool {
        row.health.healthy = false;
    }
    let fills_before_dead = id_set_fill_count();
    let shed = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(
        standalone_healthy_retains(),
        standalone_before,
        "all-unhealthy indexed NotTried must stay on fused pass"
    );
    assert_eq!(
        id_set_fill_count(),
        fills_before_dead,
        "all-unhealthy pool must not fill exclusion index"
    );
    assert!(matches!(
        shed,
        Decision::Shed(ref s) if s.reason == ShedReason::NoEndpoints && s.emptied_by == "healthy"
    ));
}

#[test]
fn empty_not_tried_ahead_of_row_wise_soft_filter_skips_no_op_and_fuses_health_with_next_stage() {
    use crate::stages::filters::NotTried;
    #[derive(Debug)]
    struct Probe(Arc<Mutex<Vec<u32>>>);
    impl Filter for Probe {
        fn name(&self) -> &'static str {
            "probe"
        }
        fn row_wise(&self) -> bool {
            true
        }
        fn soft(&self) -> bool {
            true
        }
        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            self.0.lock().unwrap().push(c.position);
            c.in_flight < 5
        }
        fn retain(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &Constraints<'_>,
            _: &mut Vec<u32>,
        ) {
            panic!("empty leading NotTried must skip no-op so health fuses with next soft filter");
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let profile = Profile {
        name: "not-tried-probe".into(),
        filters: vec![Box::new(NotTried), Box::new(Probe(Arc::clone(&seen)))],
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let engine = session_engine_of(profile, SESSIONS);
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 9)];
    pool[0].health.healthy = false;
    let standalone_before = standalone_healthy_retains();
    let decision = decide_keyed(&engine, &pool, 31, 100);
    assert_eq!(standalone_healthy_retains(), standalone_before);
    let pick = decision.pick().expect("healthy worker with room stands");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(*seen.lock().unwrap(), vec![1, 2]);
}

#[test]
fn has_room_rule_with_sent_credit_and_no_healthy_filter_skips_unhealthy_pins_and_preserves_soft_fallback(
) {
    use crate::{
        stages::{cost_terms::CostTerm, filters::HasRoomRule},
        tracking::dispatch_credit::{DispatchCredit, SentSettings},
    };
    let credit = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = HasRoomRule::new(
        &[(CostTerm::SentRequests, 1.0)],
        0.0,
        0.0,
        0.5,
        0.0,
        Some(Arc::clone(&credit)),
    );
    let profile = Profile {
        name: "room-sent".into(),
        filters: vec![Box::new(room)],
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let engine = session_engine_of(profile, SESSIONS);
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let pinned = place_keyed(&engine, &pool, 7, 100).position;
    let others: Vec<u32> = (0..3).filter(|&p| p != pinned).collect();
    let (busy, free) = (others[0], others[1]);
    pool[pinned as usize].health.healthy = false;
    let record_send = |pos: u32| {
        let lease = Lease {
            issued_micros: 150,
            ..Lease::default()
        };
        let target = Target {
            position: pos,
            id: pool[pos as usize].id,
            dp_rank: 0,
            pair: None,
        };
        credit.dispatched(&lease, &target, Side::Single, 0, || true);
    };
    record_send(busy);
    let moved = decide_keyed(&engine, &pool, 7, 200);
    let pick = moved.pick().expect("live worker with room is picked");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(free));
    // Once every healthy worker has a send, soft fallback keeps both healthy workers and skips dead.
    record_send(free);
    let stepped = decide_keyed(&engine, &pool, 8, 250);
    let pick = stepped.pick().expect("soft fallback restores healthy rows");
    let mut kept: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    kept.sort_unstable();
    assert_eq!(kept, others);
    for row in &mut pool {
        row.health.healthy = false;
    }
    let shed = decide_keyed(&engine, &pool, 9, 300);
    assert!(matches!(
        shed,
        Decision::Shed(ref s) if s.reason == ShedReason::NoEndpoints && s.emptied_by == "healthy"
    ));
}

#[test]
fn has_room_forms_without_healthy_match_declared_healthy_filter() {
    use crate::{
        document::spec::{PolicySpec, API_VERSION},
        engine::view::LoadRow,
        load::{SignalCell, SignalCells},
    };
    const NOW: u64 = 10_000_000;
    let build = |top_extra: &str, filters: &str| -> Engine {
        let yaml = format!(
            "apiVersion: {API_VERSION}
view:
  headers: [x-session-id]
  routing_key:
    sources:
      - header: x-session-id
{top_extra}
profiles:
  p:
    filter: [{filters}]
    score: [least-requests]
    pick: best
sessions:
  sticky: {{}}
bindings:
  - match: {{ model: \"*\" }}
    profile: p
    sessions: sticky
"
        );
        let spec: PolicySpec = serde_yaml::from_str(&yaml).expect("valid policy spec");
        spec.validate().expect("validated engine")
    };
    let targets = |engine: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]| -> Vec<u32> {
        let pool = PoolFacts {
            pool_size: rows.len() as u32,
            ..PoolFacts::default()
        };
        match engine.decide(
            facts,
            &pool,
            rows,
            &Constraints::default(),
            &mut Scratch::new(),
        ) {
            Decision::Pick(pick) => pick.targets.iter().map(|t| t.position).collect(),
            Decision::Shed(_) | Decision::Queue(_) => Vec::new(),
        }
    };
    let set_report = |row: &mut Candidate, queued: u32| {
        row.load = Some(LoadRow {
            queued,
            ..LoadRow::default()
        });
    };
    // 1. Plain HasRoomRule.
    let plain_rule = "{has-room: {used: {load.queued: 1}, capacity_per_worker: 5}}";
    let with_h = build("", &format!("healthy, {plain_rule}"));
    let no_h = build("", plain_rule);
    let mut rows = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    rows[0].health.healthy = false;
    set_report(&mut rows[0], 0);
    set_report(&mut rows[1], 8);
    set_report(&mut rows[2], 1);
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(51),
        now_micros: NOW,
        ..RequestFacts::default()
    };
    let standalone_before = standalone_healthy_retains();
    assert_eq!(targets(&no_h, &facts, &rows), vec![2]);
    assert_eq!(
        targets(&no_h, &facts, &rows),
        targets(&with_h, &facts, &rows)
    );
    // Soft fallback when both healthy rows fail room restores only healthy rows [1, 2], never dead 0.
    set_report(&mut rows[2], 8);
    let fallback_facts = RequestFacts {
        session_key: Identity::hashed(52),
        ..facts
    };
    let got = targets(&no_h, &fallback_facts, &rows);
    assert_eq!(got, targets(&with_h, &fallback_facts, &rows));
    assert_eq!(got.len(), 2);
    assert!(!got.contains(&0));
    // 2. HasRoomSignals (signal term + signal capacity).
    let signals = "signals:\n  kv_used: { unit: tokens }\n  kv_cap: { unit: tokens }";
    let sig_rule =
        "{has-room: {used: {signal.kv_used: 1, load.queued: 1}, capacity_per_worker: signal.kv_cap, headroom: 0.25}}";
    let with_h = build(signals, &format!("healthy, {sig_rule}"));
    let no_h = build(signals, sig_rule);
    set_report(&mut rows[0], 0);
    set_report(&mut rows[1], 0);
    set_report(&mut rows[2], 0);
    let fresh = |v| SignalCell::of(v, NOW);
    // Alphabetical signal columns: 0 = kv_cap, 1 = kv_used.
    // Row 0 dead (plenty of room), row 1 over bound (900 > 750), row 2 within bound (400 <= 750).
    let cells = SignalCells::new(
        vec![
            fresh(1000.0),
            fresh(100.0),
            fresh(1000.0),
            fresh(900.0),
            fresh(1000.0),
            fresh(400.0),
        ],
        2,
    );
    let sig_facts = RequestFacts {
        signal_cells: Some(&cells),
        session_key: Identity::hashed(53),
        ..facts
    };
    assert_eq!(targets(&no_h, &sig_facts, &rows), vec![2]);
    assert_eq!(
        targets(&no_h, &sig_facts, &rows),
        targets(&with_h, &sig_facts, &rows)
    );
    // All-unhealthy parity on HasRoomSignals: both profiles must shed NoEndpoints/healthy.
    for row in &mut rows {
        row.health.healthy = false;
    }
    let pool_facts = PoolFacts {
        pool_size: rows.len() as u32,
        ..PoolFacts::default()
    };
    for (label, engine) in [("without healthy", &no_h), ("with healthy", &with_h)] {
        let decision = engine.decide(
            &sig_facts,
            &pool_facts,
            &rows,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert!(
            matches!(
                decision,
                Decision::Shed(ref s)
                    if s.reason == ShedReason::NoEndpoints && s.emptied_by == "healthy"
            ),
            "{label}: expected NoEndpoints/healthy, got {decision:?}"
        );
    }
    assert_eq!(
        standalone_healthy_retains(),
        standalone_before,
        "has-room forms must fuse health without invoking standalone health pass"
    );
}
