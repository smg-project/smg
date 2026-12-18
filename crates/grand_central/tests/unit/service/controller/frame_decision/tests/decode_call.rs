//! Decode calls on held pairs without a sessions rule. See `sessions` for session rules and
//! `encode::sessions` for calls after encode.
//!
//! `decide_decode` applies the gateway's reach and vetoes only to decodes. When deciding over
//! both lists, the engine looks for the dispatched prefill even under a gateway hold.
//! Stages hear no end for a chosen decode whose issue they never heard.
//!
//! Where these tests install `lifecycle::tells`, the hand applies frames directly because no
//! decider is at work. The engine receives the resulting notifications.

use super::*;
use crate::document::spec::Bounds;

/// `index` selects the prefill dispatch target. The lease is the prefill's, with decode deferred.
fn held_pair_at(
    store: &MemoryStore,
    objects: &Objects<Members>,
    (n, index): (u8, u8),
    now: Instant,
) -> (Decision, Lease) {
    let mut frame = at_prefill(n, WireModes::NONE, None);
    frame.decode_later = true;
    let (decision, prefill, decode) = leased_pair(store, objects, frame, now);
    assert_eq!(decode, None, "the decode side stands chosen");
    let sent = Dispatch {
        side: Side::Prefill,
        target_index: index,
        since_decision_micros: 0,
    };
    assert!(MemoryStore::dispatched(
        store, GATEWAY, prefill.id, sent, now
    ));
    (decision, prefill)
}

#[test]
fn a_decode_call_takes_the_decode_side_alone_and_finds_its_prefill_under_a_hold() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let decodes = [
        side_member(&store, &objects, "d0", Role::Decode, None),
        side_member(&store, &objects, "d1", Role::Decode, None),
        side_member(&store, &objects, "d2", Role::Decode, Some(OTHER)),
    ];
    let now = Instant::now();
    let until = Some(now + Duration::from_secs(60));
    store.gateway_veto(GATEWAY, p, until);
    store.gateway_veto(GATEWAY, decodes[0], until);
    let frame = at_prefill(1, WireModes::NONE, None);
    let pair = served_pair(&store, &objects, frame, GATEWAY, now);
    let at_health = Some((ShedReason::NoEndpoints, "healthy"));
    assert_eq!(shed_of(&pair), at_health, "a pair at its prefill");
    let unread = Arc::new(LoadSnapshot::default());
    let named = |gateway: GatewayId| -> BTreeSet<(WorkerId, WorkerId)> {
        let mut named = BTreeSet::new();
        for n in 1..=32 {
            let frame = at_call(n, LeaseId(1), WireModes::NONE, None);
            let (asked, given) = ((gateway, now), (&unread, None));
            let answer = served_call(&store, &objects, frame, asked, (p, None), given);
            let Decision::Pick(pick) = &answer else {
                panic!("call {n} is answered no pick: {answer:?}");
            };
            let pairs = pairs_of(&answer);
            assert_eq!(pairs.len(), pick.targets.len(), "a decode a target");
            named.extend(pairs);
        }
        named
    };
    assert_eq!(named(GATEWAY), BTreeSet::from([(p, decodes[1])]));
    let every: BTreeSet<(WorkerId, WorkerId)> = decodes.iter().map(|&d| (p, d)).collect();
    assert_eq!(named(OTHER), every);
}

/// With no decode or none the gateway dials, the engine gets no list regardless of wires or hint.
#[test]
fn a_decode_call_answers_no_decode_then_the_decodes_emptied_then_none_dialed() {
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    // Each `Some` names the only gateway that dials that worker.
    type Fleet<'a> = (Option<GatewayId>, &'a [Option<GatewayId>]);
    let answered = |(prefill, decodes): Fleet<'_>, wires, hint: Option<u32>| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(stock_pair_plan())
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, prefill);
        for (n, &only) in decodes.iter().enumerate() {
            side_member(&store, &objects, &format!("d{n}"), Role::Decode, only);
        }
        let frame = at_call(1, LeaseId(1), wires, hint);
        let request = Checked::new(frame.clone()).expect("a frame the record holds");
        let (over_none, traced) = store.deciding(|world| {
            let mut lists = Lists::default();
            let read = lists.of(&request);
            let maker = FrameRequest::new(&request, &read, BUDGET, WorkerLists::None);
            let held = Target {
                id: p,
                ..Target::default()
            };
            let decided = world.front().decide_decode_without_lease(
                &maker,
                &held,
                Default::default(),
                0,
                now,
            );
            let decided = decided.expect("the engine decides");
            let trace = decided.trace();
            (shed_of(&decided), (trace.seed, trace.generation))
        });
        assert!(over_none.is_some(), "no worker is no pick");
        assert_eq!(traced.0, 1, "the frame's own seed");
        let (asked, given) = ((GATEWAY, now), (&unread, None));
        let answer = served_call(&store, &objects, frame, asked, (p, None), given);
        // A controller shed must match the engine's seed and generation for this frame.
        if shed_of(&answer).is_some() {
            let trace = answer.trace();
            assert_eq!((trace.seed, trace.generation), traced);
        }
        (answer, over_none)
    };
    let (http, grpc) = (WireModes::HTTP, WireModes::GRPC);
    let stated = [(WireModes::NONE, None), (grpc, None), (http, Some(0))];
    for (wires, hint) in stated {
        let (answer, over_none) = answered((None, &[]), wires, hint);
        assert_eq!(shed_of(&answer), over_none, "{wires:?}, a hint of {hint:?}");
    }
    // As for pairs, the stage that removes the last dialable decode sheds (wires or a zero hint).
    let wires = Some((ShedReason::NoEndpoints, WIRES));
    let hinted = Some((ShedReason::NoEndpoints, SUBSET_HINT));
    for prefill in [None, Some(OTHER)] {
        let fleet: Fleet<'_> = (prefill, &[None]);
        assert_eq!(shed_of(&answered(fleet, grpc, None).0), wires);
        assert_eq!(shed_of(&answered(fleet, http, Some(0)).0), hinted);
    }
    for (wires, hint) in stated {
        let (answer, over_none) = answered((None, &[Some(OTHER)]), wires, hint);
        assert_eq!(shed_of(&answer), over_none, "{wires:?}, a hint of {hint:?}");
    }
    for prefill in [None, Some(OTHER)] {
        let (answer, _) = answered((prefill, &[None]), http, None);
        assert!(matches!(answer, Decision::Pick(_)), "{answer:?}");
    }
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let frame = at_call(1, LeaseId(1), WireModes::NONE, None);
    let (asked, given) = ((GATEWAY, now), (&unread, None));
    let held = (WorkerId(7), None);
    let answer = served_call(&store, &objects, frame, asked, held, given);
    assert!(shed_of(&answer).is_some(), "{answer:?}");
}

/// Issue counts the send before dispatch. With one send each, d0 wins by one queued token.
#[test]
fn a_decode_call_ahead_of_the_last_calls_dispatch_frame_takes_another_decode() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(least_load_pair_plan())
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    side_member(&store, &objects, "p0", Role::Prefill, None);
    let decodes = ["d0", "d1"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
    let reports = [("p0", 0), ("d0", 0), ("d1", 1)].map(|(name, queued)| {
        (
            format!("http://{name}:8000"),
            one_rank_load(queued, 0.1, 10.0),
        )
    });
    let loads = LoadSnapshot::from_loads_for_test(reports.into_iter().collect());
    lifecycle::tells(&store, &objects);
    let hand = Hand::new(GATEWAY);
    // This single sample predates all calls, so it retires none of their sends.
    let now = Instant::now() + Duration::from_millis(10);
    let called = |n: u8| -> (Lease, WorkerId) {
        let (_, pair) = held_pair_at(&store, &objects, (n, 0), now);
        let frame = at_call(n, pair.id, WireModes::NONE, None);
        let (decision, issued) = leased_call_reading(&store, &objects, frame, now, &loads);
        issued.expect("a pick's issue");
        (pair, pairs_of(&decision).first().expect("a pick").1)
    };
    let (first, decode) = called(1);
    assert_eq!(decode, decodes[0]);
    assert_eq!(called(2).1, decodes[1]);
    let frame = sent(&first, proto::Side::Decode, 0);
    lifecycle::dispatched(&store, &hand, &frame, now).expect("the frame reads");
    assert_eq!(called(3).1, decodes[0], "the dispatch frame adds nothing");
}

/// As for the initial pair, the call uses the load monitor's snapshot under least load.
#[test]
fn a_decode_calls_request_reads_the_reports_of_the_snapshot_it_is_given() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(least_load_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let decodes =
        ["d0", "d1", "d2"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
    let now = Instant::now();
    let reports = ["p0", "d0", "d1", "d2"].map(|name| {
        let load = if name == "d1" {
            one_rank_load(0, 0.1, 10.0)
        } else {
            one_rank_load(900_000, 0.9, 10.0)
        };
        (format!("http://{name}:8000"), load)
    });
    let published = LoadSnapshot::from_loads_for_test(reports.into_iter().collect());
    let unread = Arc::new(LoadSnapshot::default());
    let firsts = |loads: &Arc<LoadSnapshot>| -> BTreeSet<WorkerId> {
        let calls = (1..=32).map(|n| at_call(n, LeaseId(1), WireModes::NONE, None));
        let picks = calls.map(|frame| {
            let (asked, given) = ((GATEWAY, now), (loads, None));
            served_call(&store, &objects, frame, asked, (p, None), given)
        });
        let firsts = picks.map(|pick| pairs_of(&pick).first().expect("a pick").1);
        firsts.collect()
    };
    assert_eq!(firsts(&published), BTreeSet::from([decodes[1]]));
    assert!(firsts(&unread).len() > 1, "no report, and one decode alone");
}

#[test]
fn a_decode_call_whose_decode_side_may_refuse_by_reports_applies_what_waits_at_the_other_files() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("by-reports", || Box::new(ByReports))
        .expect("a free name");
    let cases = [
        (["random", "by-reports"], LookOutcome::Quiet),
        (["by-reports", "random"], LookOutcome::Fed),
        (["random", "random"], LookOutcome::Fed),
    ];
    for (picks, waited) in cases {
        let store = Arc::new(MemoryStore::new().with_decision_slots(2));
        let objects = holder(&store);
        store
            .apply(pair_plan(&catalog, "[]", picks))
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, None);
        side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let mut watch = a_frame_under_the_second_files_watch(&store, p);
        // With a place lent, apply other files' waiting frames before a decode stage that may
        // refuse by lease reports. No prefill stage runs, so its checks cannot trigger that work.
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let frame = at_call(1, LeaseId(1), WireModes::NONE, None);
        let unread = Arc::new(LoadSnapshot::default());
        let (asked, given) = ((GATEWAY, Instant::now()), (&unread, Some(&place)));
        let decision = served_call(&store, &objects, frame, asked, (p, None), given);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        assert_eq!(watch.look(), waited, "{picks:?}");
    }
}

/// Round-robin keeps the dispatched target's decode here. Taking another turn would change it.
#[test]
fn a_decode_call_starts_from_the_decode_of_the_target_its_prefills_dispatch_took() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let turns = ["random", "round-robin"];
    store
        .apply(pair_plan(&StageRegistry::builtin(), "[]", turns))
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1", "d2"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    for (n, index) in [(1, 0), (2, 1)] {
        let (first, prefill) = held_pair_at(&store, &objects, (n, index), now);
        let chosen = pairs_of(&first);
        assert!(chosen.len() > 1 && chosen[0].1 != chosen[1].1, "{first:?}");
        let took = chosen[usize::from(index)].1;
        let held = store.held_pair(GATEWAY, prefill.id);
        assert_eq!(
            held.map(|held| (held.prefill, held.decode.map(|at| at.0))),
            Ok((p, Some(took)))
        );
        let frame = at_call(n + 10, prefill.id, WireModes::NONE, None);
        let (again, issued) = leased_call(&store, &objects, frame, now);
        let named = pairs_of(&again);
        assert_eq!(named.first(), Some(&(p, took)), "the target at {index}");
        let (side, _) = issued.expect("a pick's issue");
        let lease = (side.id, side.side, side.booked);
        assert_eq!(lease, (prefill.id, Side::Decode, took));
        // The side keeps the call's own pick, for a dispatch by its index.
        let on_file = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let targets = &again.pick().expect("a pick").targets;
        assert!(targets.len() > 1, "a target behind the first: {again:?}");
        for (at, target) in (0u8..).zip(targets.iter()) {
            let pair = target.pair.expect("a decode a target");
            let kept = on_file.target_of(Side::Decode, at);
            let named = (pair.decode_id, pair.decode_dp_rank);
            assert_eq!(kept, Some(named), "the call's target at {at}");
        }
    }
}

/// When all decodes are in doubt, the engine may lift doubts as a last resort. Holds still apply.
#[test]
fn a_hold_on_the_only_decode_sheds_a_decode_call_under_the_health_filter() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    let answered = |gateway| {
        let frame = at_call(1, LeaseId(1), WireModes::NONE, None);
        let (asked, given) = ((gateway, now), (&unread, None));
        served_call(&store, &objects, frame, asked, (p, None), given)
    };
    assert_eq!(pairs_of(&answered(GATEWAY)), [(p, d)]);
    store.gateway_veto(GATEWAY, d, Some(now + Duration::from_secs(60)));
    let shed = Some((ShedReason::NoEndpoints, "healthy"));
    assert_eq!(shed_of(&answered(GATEWAY)), shed);
    assert_eq!(pairs_of(&answered(OTHER)), [(p, d)]);
}

/// The returned lease keeps the pair's issue time. Stages hear the decode issue at call time.
#[test]
fn a_decode_calls_pick_is_issued_under_its_pairs_lease_and_told_dated_at_the_call() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let told = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&told);
    let mut catalog = StageRegistry::builtin();
    let stage = move || -> Box<dyn Picker> { Box::new(Told(Arc::clone(&kept))) };
    catalog.picker("told", stage).expect("a free name");
    store
        .apply(pair_plan(&catalog, r#"["healthy"]"#, ["random", "told"]))
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let (_, prefill) = held_pair_at(&store, &objects, (1, 0), now);
    assert_eq!(*told.lock(), [prefill], "the prefill side's issue alone");
    let booked = || {
        let load = |name: &str| {
            let url = format!("http://{name}:8000");
            let object = objects.registry().get_by_url(&url).expect("its object");
            object.load()
        };
        [load("p0"), load("d0")]
    };
    let side_on_file = || {
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        sides.decode.map(|side| (side.state, side.target))
    };
    let chosen = Some((LeaseState::Chosen, d));
    assert_eq!((side_on_file(), booked()), (chosen, [1, 0]));
    let deadline = || {
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        sides.record.dispatch_deadline
    };
    let pairs = deadline();
    // Use a plain key so the reader derives the session from the effective phase.
    let framed = |phase: proto::Phase| {
        let mut frame = at_call(2, prefill.id, WireModes::NONE, None);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        (facts.phase, facts.prompt_tokens) = (phase.into(), 300);
        facts.session_key = Some(proto::Identity {
            form: Some(proto::identity::Form::Plain("conversation-7".to_owned())),
        });
        frame
    };
    // A standalone decode frame gives the expected session for the call.
    let session = {
        let mut stated = framed(proto::Phase::Decode);
        stated.decode_of = None;
        let request = Checked::new(stated).expect("a frame the record holds");
        let mut lists = Lists::default();
        let read = lists.of(&request);
        request.facts(&read, 0, 0).session()
    };
    let call = now + Duration::from_secs(3);

    let hinted = at_call(3, prefill.id, WireModes::HTTP, Some(0));
    let (decision, issued) = leased_call(&store, &objects, hinted, call);
    let at_hint = Some((ShedReason::NoEndpoints, SUBSET_HINT));
    assert_eq!((shed_of(&decision), issued.is_none()), (at_hint, true));
    assert_eq!((side_on_file(), booked()), (chosen, [1, 0]));
    assert_eq!(told.lock().len(), 1);
    assert_eq!(deadline(), pairs, "a shed starts no deadline");

    // With `decode_of`, the reader uses the decode phase regardless of the stated phase.
    let (decision, issued) = leased_call(&store, &objects, framed(proto::Phase::Prefill), call);
    assert_eq!(pairs_of(&decision), [(p, d)]);
    let (side, issue) = issued.expect("a pick's issue");
    let beside = Lease {
        side: Side::Decode,
        booked: d,
        session,
        tokens: 300,
        ..prefill
    };
    assert_eq!(side, beside, "the pair's own id, generation and instant");
    let dated = Lease {
        issued_micros: prefill.issued_micros + 3_000_000,
        ..side
    };
    assert_eq!(*told.lock(), [prefill, dated], "dated at the call");
    let issued = Some((LeaseState::ISSUED, d));
    assert_eq!((side_on_file(), booked()), (issued, [1, 1]));
    // The decode's five-second dispatch window starts at the call.
    assert_eq!(deadline(), call + DISPATCH_TTL);
    assert_ne!(deadline(), pairs);

    assert!(store.unissue_decode(GATEWAY, prefill.id, issue, ReleaseReason::Abandoned));
    assert_eq!((side_on_file(), booked()), (chosen, [1, 0]));
    assert_eq!(deadline(), pairs, "the deadline the call found");
}

/// If the decision's world lists the decode, `issue_decode` skips the `filed_decode` fallback.
#[test]
fn a_decode_calls_pick_under_a_world_that_lists_its_decode_is_issued_behind_the_rows_leave() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let (_, prefill) = held_pair_at(&store, &objects, (1, 0), now);
    let frame = at_call(2, prefill.id, WireModes::NONE, None);
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let held = store.held_pair(GATEWAY, prefill.id);
    let held = held.expect("the lease takes a decode side");
    let issued = store.deciding(|world| {
        let decided = decide_decode(
            &store,
            world,
            &objects,
            &taken,
            held,
            &mut frames,
            &loads,
            &own,
        );
        let (decision, booked) = decided.expect("the engine decides");
        assert_eq!(pairs_of(&decision), [(p, d)], "its one pair");
        // Remove the row outside the holder so a fresh store lookup would miss.
        let row = objects.read_row(d).expect("the row");
        store.remove_handed(row).expect("removed");
        assert!(!store.lists(d), "the store lists it");
        assert!(world.lists(d), "the decision's world");
        assert_eq!(load_of(&objects, d), 0, "a chosen side books a count");
        issue_decode(
            &store, world, &objects, &taken, prefill.id, &decision, booked,
        )
    });
    let (side, _) = issued.expect("the store issues it").expect("a pick");
    assert_eq!((side.side, side.booked), (Side::Decode, d));
    assert_eq!(load_of(&objects, d), 1);
}

/// Catch the payload's own panic on drop too. A normal issue notification ends the fault streak.
#[test]
fn a_stage_that_panics_at_a_decode_calls_issue_is_held_and_the_side_stands_issued() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("faulty", || Box::new(Faulty))
        .expect("a free name");
    store
        .apply(pair_plan(&catalog, "[]", ["random", "faulty"]))
        .expect("above the unbound start");
    side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let (_, prefill) = held_pair_at(&store, &objects, (1, 0), now);
    assert_eq!(store.lifecycle_faults(), 0);
    let called = |n: u8, tokens: u32| {
        let mut frame = at_call(n, prefill.id, WireModes::NONE, None);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        let (_, issued) = leased_call(&store, &objects, frame, now);
        issued.expect("the pick the file holds")
    };
    let (side, issue) = called(2, FAULTY_TOKENS);
    assert_eq!((side.side, side.booked), (Side::Decode, d));
    assert_eq!(store.lifecycle_faults(), 1);
    let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
    let on_file = sides.decode.map(|side| (side.state, side.target));
    assert_eq!(on_file, Some((LeaseState::ISSUED, d)));
    assert!(store.unissue_decode(GATEWAY, prefill.id, issue, ReleaseReason::Abandoned));
    called(3, 1);
    assert_eq!(store.lifecycle_faults(), 1);
    assert!(store.call_faulted(), "the first fault of a new streak");
}

/// After a bad index, a valid dispatch of the chosen decode reports issue then dispatch once each.
#[test]
fn a_dispatched_frame_at_an_index_its_pick_does_not_hold_leaves_a_chosen_side_as_it_stood() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let told = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&told);
    let mut catalog = StageRegistry::builtin();
    let stage = move || -> Box<dyn Picker> { Box::new(SideWords(Arc::clone(&kept))) };
    catalog.picker("side-words", stage).expect("a free name");
    store
        .apply(pair_plan(
            &catalog,
            r#"["healthy"]"#,
            ["random", "side-words"],
        ))
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    lifecycle::tells(&store, &objects);
    let hand = Hand::new(GATEWAY);
    let now = Instant::now();
    let sent = |lease: LeaseId, index: u32| {
        let frame = proto::Dispatched {
            lease_id: lease.0,
            target_index: index,
            side: proto::Side::Decode.into(),
            since_decision_micros: 0,
        };
        lifecycle::dispatched(&store, &hand, &frame, now).expect("the frame reads");
    };
    let heard = || mem::take(&mut *told.lock());
    let booked = || {
        let load = |name: &str| {
            let url = format!("http://{name}:8000");
            let object = objects.registry().get_by_url(&url).expect("its object");
            object.load()
        };
        [load("p0"), load("d0")]
    };
    let side_on_file = |lease: LeaseId| {
        let sides = MemoryStore::sides(&store, GATEWAY, lease).expect("on file");
        sides.decode.map(|side| (side.state, side.target))
    };
    let chosen = Some((LeaseState::Chosen, d));

    // Try the first index past the sole target and the largest byte index.
    let (_, first) = held_pair_at(&store, &objects, (1, 0), now);
    assert_eq!(heard(), [("issued", Side::Prefill, p)]);
    for index in [1, 255] {
        sent(first.id, index);
    }
    assert_eq!((side_on_file(first.id), booked()), (chosen, [1, 0]));
    assert!(
        heard().is_empty(),
        "no stage hears a frame that names no worker"
    );
    let call = at_call(2, first.id, WireModes::NONE, None);
    let (decision, issued) = leased_call(&store, &objects, call, now);
    assert_eq!(pairs_of(&decision), [(p, d)]);
    let (side, _) = issued.expect("a pick's issue");
    assert_eq!(
        (side.id, side.side, side.booked),
        (first.id, Side::Decode, d)
    );
    assert_eq!(heard(), [("issued", Side::Decode, d)]);
    let issued = Some((LeaseState::ISSUED, d));
    assert_eq!((side_on_file(first.id), booked()), (issued, [1, 1]));

    let (_, second) = held_pair_at(&store, &objects, (3, 0), now);
    told.lock().clear();
    sent(second.id, 1);
    let ended = proto::Completed {
        lease_id: second.id.0,
        side: proto::Side::Decode.into(),
        served: d.0,
        status: 200,
        class: proto::completed::Class::Ok.into(),
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    lifecycle::tests::completed(&store, &hand, &ended).expect("the frame reads");
    assert!(heard().is_empty(), "a side no stage heard issued");
    let complete = Some((LeaseState::Completed, d));
    assert_eq!((side_on_file(second.id), booked()), (complete, [2, 1]));
    let gone = proto::Released {
        what: Some(proto::released::What::LeaseId(second.id.0)),
        reason: proto::released::Reason::ClientGone.into(),
        side: proto::Side::Unspecified.into(),
    };
    lifecycle::released(&store, &hand, &gone).expect("the frame reads");
    assert_eq!(heard(), [("released", Side::Prefill, p)]);
    assert_eq!(booked(), [1, 1]);

    let (_, third) = held_pair_at(&store, &objects, (4, 0), now);
    told.lock().clear();
    for index in [1, 0] {
        sent(third.id, index);
    }
    let words = [("issued", Side::Decode, d), ("dispatched", Side::Decode, d)];
    assert_eq!(heard(), words);
    sent(third.id, 0);
    assert!(heard().is_empty(), "the same frame again");
    let sent_to = Some((LeaseState::Dispatched { at: now }, d));
    assert_eq!((side_on_file(third.id), booked()), (sent_to, [2, 2]));
}

/// With prefill in flight, stages must hear a new issue before the expired decode's late dispatch.
#[test]
fn a_calls_decode_taken_up_again_is_told_to_its_end_in_balance() {
    for by_release in [false, true] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let told = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&told);
        let mut catalog = StageRegistry::builtin();
        let stage = move || -> Box<dyn Picker> { Box::new(SideWords(Arc::clone(&kept))) };
        catalog.picker("side-words", stage).expect("a free name");
        store
            .apply(pair_plan(
                &catalog,
                r#"["healthy"]"#,
                ["random", "side-words"],
            ))
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, None);
        let d = side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        lifecycle::tells(&store, &objects);
        let hand = Hand::new(GATEWAY);
        let now = Instant::now();
        let mut words = Vec::new();
        let mut heard = || {
            let since = mem::take(&mut *told.lock());
            words.extend(since.iter().copied());
            since
        };
        let booked = || {
            let load = |name: &str| {
                let url = format!("http://{name}:8000");
                let object = objects.registry().get_by_url(&url).expect("its object");
                object.load()
            };
            [load("p0"), load("d0")]
        };
        let ended = |id: LeaseId, side: proto::Side, worker: WorkerId| proto::Completed {
            lease_id: id.0,
            side: side.into(),
            served: worker.0,
            status: 200,
            class: proto::completed::Class::Ok.into(),
            ttft_micros: 0,
            tokens_in: 0,
            tokens_out: 0,
            duration_micros: 0,
            tokens_cached: 0,
        };

        let (_, pair) = held_pair_at(&store, &objects, (1, 0), now);
        let call = at_call(2, pair.id, WireModes::NONE, None);
        let (_, issued) = leased_call(&store, &objects, call, now);
        issued.expect("a pick's issue");
        let issues = [("issued", Side::Prefill, p), ("issued", Side::Decode, d)];
        assert_eq!((heard(), booked()), (issues.to_vec(), [1, 1]));

        let due = now + DISPATCH_TTL + Duration::from_secs(1);
        MemoryStore::expire(&store, due);
        let given_up = [("released", Side::Decode, d)];
        assert_eq!((heard(), booked()), (given_up.to_vec(), [1, 0]));

        let sent = proto::Dispatched {
            lease_id: pair.id.0,
            target_index: 0,
            side: proto::Side::Decode.into(),
            since_decision_micros: 0,
        };
        let late = due + Duration::from_secs(30);
        lifecycle::dispatched(&store, &hand, &sent, late).expect("the frame reads");
        let taken_up = [("issued", Side::Decode, d), ("dispatched", Side::Decode, d)];
        assert_eq!((heard(), booked()), (taken_up.to_vec(), [1, 1]));

        // Releasing this revived decode also ends the unissued choice the call replaced.
        let end = if by_release {
            let gone = proto::Released {
                what: Some(proto::released::What::LeaseId(pair.id.0)),
                reason: proto::released::Reason::ClientGone.into(),
                side: proto::Side::Decode.into(),
            };
            lifecycle::released(&store, &hand, &gone).expect("the frame reads");
            "released"
        } else {
            let done = ended(pair.id, proto::Side::Decode, d);
            lifecycle::tests::completed(&store, &hand, &done).expect("the frame reads");
            "completed"
        };
        let one_end = [(end, Side::Decode, d)];
        assert_eq!((heard(), booked()), (one_end.to_vec(), [1, 0]), "{end}");

        let done = ended(pair.id, proto::Side::Prefill, p);
        lifecycle::tests::completed(&store, &hand, &done).expect("the frame reads");
        let last = [("completed", Side::Prefill, p)];
        assert_eq!((heard(), booked()), (last.to_vec(), [0, 0]), "{end}");

        let holds = |side: Side| -> i32 {
            let of_side = words.iter().filter(|word| word.1 == side);
            let sides = of_side.map(|word| match word.0 {
                "issued" => 1,
                "dispatched" => 0,
                _ => -1,
            });
            sides.sum()
        };
        assert_eq!([holds(Side::Prefill), holds(Side::Decode)], [0, 0], "{end}");
    }
}

/// Count a shadowed pick separately from the pair's sides, only after the store accepts the issue.
#[test]
fn a_served_decode_calls_shadow_is_counted_behind_its_issue_and_a_shed() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(pair::shadowed_pair(["random", "random"]))
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    let now = Instant::now();
    let (_, first) = held_pair_at(&store, &objects, (1, 0), now);
    let (_, second) = held_pair_at(&store, &objects, (2, 0), now);
    let pairs = [2, 0, 0, 0];
    let again = || {
        let [prefill, decode, again] = pair::shadow_kinds(&store);
        assert_eq!([prefill, decode], [pairs; 2], "the pairs' own counts stand");
        again
    };
    assert_eq!(again(), [0; 4]);

    let frame = at_call(3, first.id, WireModes::NONE, None);
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let unread = Arc::new(LoadSnapshot::default());
    let held = store.held_pair(GATEWAY, first.id);
    let held = held.expect("the lease takes a decode side");
    let decided = store.deciding(|world| {
        decide_decode(
            &store,
            world,
            &objects,
            &taken,
            held,
            &mut frames,
            &unread,
            &own,
        )
    });
    let (decision, booked) = decided.expect("the engine decides");
    assert_eq!(pairs_of(&decision), [(p, d)]);
    assert_eq!(again(), [0; 4]);
    // With one decode, the shadow agrees with the live pick it follows.
    // Issuing another call first makes the pending issue stale.
    let frame = at_call(4, first.id, WireModes::NONE, None);
    let (_, issued) = leased_call(&store, &objects, frame, now);
    assert!(issued.is_some(), "a pick's issue");
    assert_eq!(again(), [1, 0, 0, 0]);
    let refused = store.deciding(|world| {
        issue_decode(&store, world, &objects, &taken, first.id, &decision, booked)
    });
    assert!(refused.is_err(), "{refused:?}");
    assert_eq!(again(), [1, 0, 0, 0]);

    // A zero hint here bypasses the engine, so the shadow gets no buffer and no count.
    let hinted = at_call(5, second.id, WireModes::HTTP, Some(0));
    let (shed, issued) = leased_call(&store, &objects, hinted, now);
    let at_hint = Some((ShedReason::NoEndpoints, SUBSET_HINT));
    assert_eq!((shed_of(&shed), issued.is_none()), (at_hint, true));
    assert_eq!(again(), [1, 0, 0, 0]);
    // A shed by this profile counts as a skip without running the shadow.
    store.gateway_veto(GATEWAY, d, Some(now + Duration::from_secs(60)));
    let frame = at_call(6, second.id, WireModes::NONE, None);
    let (shed, issued) = leased_call(&store, &objects, frame, now);
    let at_health = Some((ShedReason::NoEndpoints, "healthy"));
    assert_eq!((shed_of(&shed), issued.is_none()), (at_health, true));
    assert_eq!(again(), [1, 0, 0, 1]);
}

#[test]
fn a_served_decode_call_under_a_document_that_names_no_shadow_counts_none() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    let now = Instant::now();
    let (_, prefill) = held_pair_at(&store, &objects, (1, 0), now);
    let frame = at_call(2, prefill.id, WireModes::NONE, None);
    let (decision, issued) = leased_call(&store, &objects, frame, now);
    assert_eq!(pairs_of(&decision), [(p, d)]);
    assert!(issued.is_some(), "a pick's issue");
    assert_eq!(pair::shadow_kinds(&store), [[0; 4]; 3]);
}

/// As in the host process, each frame selects its own binding, which counts the shadows it names.
#[test]
fn a_served_pair_beside_a_match_asks_the_shadows_of_its_frames_binding() {
    const LONG: u32 = 2_048;
    // With one worker per side the shadows agree here. The gap leaves some calls unmatched.
    let short = Bounds {
        min: None,
        max: Some(99),
    };
    for (named, at, [own, other]) in [
        ([true, false], 0, [LONG, 16]),
        ([false, true], 1, [16, LONG]),
    ] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let spec = pair::shadowed_by_size(named, LONG, Some(short.clone()));
        store.apply(spec).expect("above the unbound start");
        MemoryStore::set_term(&store, 1);
        side_member(&store, &objects, "p0", Role::Prefill, None);
        side_member(&store, &objects, "d0", Role::Decode, None);
        let now = Instant::now();
        let pair = |n: u8, tokens: u32| {
            let mut frame = at_prefill(n, WireModes::NONE, None);
            frame.decode_later = true;
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            let (_, prefill, _) = leased_pair(&store, &objects, frame, now);
            let sent = Dispatch {
                side: Side::Prefill,
                target_index: 0,
                since_decision_micros: 0,
            };
            assert!(MemoryStore::dispatched(
                &store, GATEWAY, prefill.id, sent, now
            ));
            prefill.id
        };
        let call = |n: u8, lease: LeaseId, tokens: u32| {
            let mut frame = at_call(n, lease, WireModes::NONE, None);
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            let (_, issued) = leased_call(&store, &objects, frame, now);
            assert!(issued.is_some(), "{named:?}: a pick's issue");
        };
        let kinds = || pair::shadow_kinds_of(&store, at);
        let agreed = |n: u64| [n, 0, 0, 0];

        let plain = pair(1, other);
        assert_eq!(kinds(), [[0; 4]; 3], "{named:?}");
        let shadowed = pair(2, own);
        assert_eq!(kinds(), [agreed(1), agreed(1), [0; 4]], "{named:?}");
        call(3, plain, own);
        assert_eq!(kinds()[2], agreed(1), "{named:?}");
        call(4, shadowed, other);
        assert_eq!(kinds()[2], agreed(1), "{named:?}: the other binding's");
        // A call matching neither pair binding runs under the first.
        let third = pair(5, own);
        call(6, third, 1_000);
        let first = u64::from(named[0]);
        let pairs = [agreed(2), agreed(2), agreed(1 + first)];
        assert_eq!(kinds(), pairs, "{named:?}");
    }
}

/// A decode asked after a departed prefill reaches the engine's `prefill-gone` without walking prefills.
#[test]
fn a_decode_call_after_a_departed_prefill_reaches_prefill_gone_without_walking_prefills() {
    use crate::{
        engine::decision::{PairSide, Trace, PREFILL_GONE},
        store::WorkerPatch,
        worker_host::take_row_lent_reads,
    };

    let now = Instant::now();
    let reads = [8usize, 512].map(|remaining| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(stock_pair_plan())
            .expect("above the unbound start");
        MemoryStore::set_term(&store, 1);
        for i in 0..=remaining {
            side_member(&store, &objects, &format!("p{i}"), Role::Prefill, None);
        }
        let d = side_member(&store, &objects, "d0", Role::Decode, None);

        let (first, prefill) = held_pair_at(&store, &objects, (1, 0), now);
        let gone = pairs_of(&first)[0].0;
        let row = objects.read_row(gone).expect("the leased prefill's row");
        assert!(
            objects.remove(&store, gone, row.revision).is_some(),
            "{remaining} prefills: leased prefill leaves"
        );

        let _ = take_row_lent_reads();
        let frame = at_call(2, prefill.id, WireModes::NONE, None);
        let (decision, issued) = leased_call(&store, &objects, frame, now);
        let departed_reads = take_row_lent_reads();
        assert!(issued.is_none(), "{remaining} prefills: no decode issued");
        let Decision::Shed(shed) = decision else {
            panic!("{remaining} prefills: expected shed, got {decision:?}");
        };
        assert_eq!(
            (shed.reason, shed.emptied_by, shed.side),
            (
                ShedReason::NoEndpoints,
                PREFILL_GONE,
                Some(PairSide::Prefill)
            )
        );
        assert_ne!(
            shed.trace.profile,
            Trace::NO_PROFILE,
            "{remaining} prefills: answer must come from the engine with a resolved profile"
        );

        // A still-present prefill and a patched prefill each check only their one row.
        let (kept_first, kept) = held_pair_at(&store, &objects, (3, 0), now);
        let kept_p = pairs_of(&kept_first)[0].0;
        let _ = take_row_lent_reads();
        let (picked, issued) = leased_call(
            &store,
            &objects,
            at_call(4, kept.id, WireModes::NONE, None),
            now,
        );
        assert_eq!(
            take_row_lent_reads(),
            1,
            "{remaining} prefills: present row"
        );
        assert_eq!(pairs_of(&picked), [(kept_p, d)]);
        assert!(issued.is_some());

        let (moved_first, moved) = held_pair_at(&store, &objects, (5, 0), now);
        let moved_p = pairs_of(&moved_first)[0].0;
        let moved_row = objects.read_row(moved_p).expect("the moved prefill's row");
        let patch = WorkerPatch {
            priority: Some(7),
            ..WorkerPatch::default()
        };
        assert!(objects
            .patch(&store, moved_p, patch, moved_row.revision)
            .is_some());
        let _ = take_row_lent_reads();
        let (shed, issued) = leased_call(
            &store,
            &objects,
            at_call(6, moved.id, WireModes::NONE, None),
            now,
        );
        assert_eq!(take_row_lent_reads(), 1, "{remaining} prefills: moved row");
        assert_eq!(
            (shed_of(&shed), issued.is_none()),
            (Some((ShedReason::NoEndpoints, PREFILL_GONE)), true)
        );
        assert_eq!(shed.trace().profile, Trace::NO_PROFILE);
        departed_reads
    });
    assert_eq!(
        reads,
        [0, 0],
        "departed prefill must not walk remaining prefills at [8, 512]"
    );
}
