//! The sides of a pair a sessions rule names, and what it does on a side it leaves out.
//! The gateway applies sticky overrides per role: `sticky_for` leaves routing keys to
//! policies that handle them directly, including `manual` and `consistent_hashing`.

use super::*;

/// An uncapped rule with least requests on both sides. Times are idle TTL and sweep
/// interval in microseconds, in that order.
fn sided_engine(sides: SessionSides, times: Option<(u64, u64)>) -> Engine {
    sided_engine_under(Plan::PdPair, sides, times)
}

/// Like [`sided_engine`], with the same profile for encode under the three-side plan.
fn sided_engine_under(plan: Plan, sides: SessionSides, times: Option<(u64, u64)>) -> Engine {
    let rule = SessionRule {
        sides,
        inflight_cap: 0,
        ttl_micros: times.map(|(idle, _)| idle),
        sweep_micros: times.map_or(0, |(_, sweep)| sweep),
        ..SESSIONS
    };
    let binding = Binding {
        plan,
        sessions: Some(rule),
        ..pair_binding()
    };
    let profiles = vec![least_requests_profile()];
    Engine::new(profiles, vec![binding], 1, Needs::default())
}

/// Each rule is paired with the index it leaves to the profile (0 prefill, 1 decode).
const ONE_SIDE: [(SessionSides, usize); 2] =
    [(SessionSides::Decode, 0), (SessionSides::Prefill, 1)];

/// An earlier spec may have left pins on both sides. Here only the named side's expiry moves.
#[test]
fn a_rule_reads_no_pin_on_a_side_of_a_pair_it_does_not_name() {
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    for (sides, left) in ONE_SIDE {
        let engine = sided_engine(sides, Some((100, 10)));
        let rule = engine.binding("m", Phase::Prefill);
        let rule = rule.and_then(|binding| binding.sessions).expect("the rule");
        let rows = two_sides(&[5, 0, 5], &[5, 0, 5]);
        let sessions = side_sessions(&pair_request(Some(7)));
        for (session, side) in sessions.iter().zip(&rows) {
            engine.sessions.lookup(*session, 10, &rule);
            let pinned = SessionVerdict::Pinned;
            engine.sessions.dispatched(*session, pinned, side[2].id, 0);
        }
        let held = |side: usize| engine.sessions.held(sessions[side]);
        let pinned = |side: usize, ends| {
            let pins = [rows[side][2].id, WorkerId(0)];
            Some((pins, SessionExpiry::At(ends)))
        };
        assert_eq!([held(0), held(1)], [pinned(0, 110), pinned(1, 110)]);
        let keyed = RequestFacts {
            now_micros: 20,
            ..pair_request(Some(7))
        };
        let [prefills, decodes] = &rows;
        let pools = PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        };
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
        let pick = decision.pick().expect("a pair");
        let target = *pick.targets.first().expect("a target");
        let pair = target.pair.expect("a decode");
        let mut expected = [2; 2];
        expected[left] = 1;
        let places = [target.position, pair.decode_position];
        assert_eq!(places, expected, "{sides:?}");
        let mut placed = [decision::PlacedBy::Rule; 2];
        placed[left] = decision::PlacedBy::Stages;
        let words = [pick.placed_by(), pair.decode_placing.placed_by()];
        assert_eq!(words, placed, "{sides:?}");
        assert_eq!(held(left), pinned(left, 110), "{sides:?}: as it stood");
        assert_eq!(held(1 - left), pinned(1 - left, 120), "{sides:?}");
        let again = engine.decide_decode(
            &keyed,
            &pool,
            pools,
            (target.id, target.position),
            None,
            &cx,
            &mut scratch,
        );
        let again = again.pick().and_then(|pick| pick.targets.first().copied());
        let again = again.and_then(|target| target.pair);
        let again = again.map(|pair| pair.decode_position);
        assert_eq!(again, Some(expected[1]), "{sides:?}");
        assert_eq!(held(left), pinned(left, 110), "{sides:?}: as it stood");
    }
}

/// The named side's claim is visible before either dispatch.
#[test]
fn a_rule_claims_no_pin_on_a_side_of_a_pair_it_does_not_name() {
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    for (sides, left) in ONE_SIDE {
        let engine = sided_engine(sides, None);
        let rows = two_sides(&[5, 0, 5], &[5, 5, 0]);
        let [prefills, decodes] = &rows;
        let pools = PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        };
        let keyed = pair_request(Some(7));
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
        let pick = decision.pick().expect("a pair");
        let pair = pick.targets.first().and_then(|target| target.pair);
        let verdicts = (pick.session_verdict, pair.expect("a decode").decode_verdict);
        let stated = [
            (SessionVerdict::Claimed(prefills[1].id), DecodeVerdict::NONE),
            (SessionVerdict::None, DecodeVerdict::CLAIMED),
        ];
        assert_eq!(verdicts, stated[1 - left], "{sides:?}");
        let sessions = side_sessions(&keyed);
        assert_eq!(engine.sessions.pins(sessions[left]), None, "{sides:?}");
        assert!(engine.sessions.pins(sessions[1 - left]).is_some());
        assert_eq!(engine.sessions.len(), 1, "{sides:?}");
    }
}

#[test]
fn a_rule_writes_no_pin_on_a_side_of_a_pair_it_does_not_name() {
    for (sides, left) in ONE_SIDE {
        let engine = sided_engine(sides, None);
        let mut scratch = Scratch::new();
        let keyed = pair_request(Some(7));
        let first = two_sides(&[5, 0, 5], &[5, 0, 5]);
        let (places, _) = pair_placed(&engine, &keyed, &first, &mut scratch);
        assert_eq!(places, (1, 1), "{sides:?}");
        let moved = two_sides(&[9, 9, 0], &[9, 9, 0]);
        let (places, _) = pair_placed(&engine, &keyed, &moved, &mut scratch);
        let mut expected = [1; 2];
        expected[left] = 2;
        assert_eq!([places.0, places.1], expected, "{sides:?}");
        let sessions = side_sessions(&keyed);
        let pin = |side: usize| engine.sessions.pins(sessions[side]).map(|pins| pins[0]);
        assert_eq!(pin(left), None, "{sides:?}");
        assert_eq!(pin(1 - left), Some(first[1 - left][1].id), "{sides:?}");
        assert_eq!(engine.sessions.len(), 1, "{sides:?}");
    }
}

/// The same side selection applies to the pair in an EPD plan, including a later decode.
#[test]
fn a_rule_names_the_side_of_the_pair_it_covers_under_the_plan_of_three_sides() {
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    for (sides, left) in ONE_SIDE {
        let engine = sided_engine_under(Plan::Epd { encode: 0 }, sides, None);
        let mut scratch = Scratch::new();
        let keyed = pair_request(Some(7));
        let first = two_sides(&[5, 0, 5], &[5, 0, 5]);
        let (places, _) = pair_placed(&engine, &keyed, &first, &mut scratch);
        assert_eq!(places, (1, 1), "{sides:?}");
        let moved = two_sides(&[9, 9, 0], &[9, 9, 0]);
        let (places, _) = pair_placed(&engine, &keyed, &moved, &mut scratch);
        let mut expected = [1; 2];
        expected[left] = 2;
        assert_eq!([places.0, places.1], expected, "{sides:?}");
        let sessions = side_sessions(&keyed);
        let pin = |side: usize| engine.sessions.pins(sessions[side]).map(|pins| pins[0]);
        assert_eq!(pin(left), None, "{sides:?}");
        assert_eq!(pin(1 - left), Some(first[1 - left][1].id), "{sides:?}");
        assert_eq!(engine.sessions.len(), 1, "{sides:?}");
        let [prefills, decodes] = &moved;
        let pools = PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        };
        let prefill = &prefills[expected[0] as usize];
        let prefill = (prefill.id, prefill.position);
        let again = engine.decide_decode(&keyed, &pool, pools, prefill, None, &cx, &mut scratch);
        let again = again.pick().and_then(|pick| pick.targets.first().copied());
        let again = again.and_then(|target| target.pair);
        let again = again.map(|pair| pair.decode_position);
        assert_eq!(again, Some(expected[1]), "{sides:?}");
    }
}

/// Delegation lets the profile place this fresh key in either pass. Only the named side claims it.
#[test]
fn a_side_the_rule_does_not_name_is_its_profiles_in_both_prefill_runs() {
    // Only prefill class 1 has a first partner, decode class 1.
    let table = PairTable::new(&[2, 3], &[1, 2, 2]);
    let first = FirstPartners::new(&[1, 1], &[1]);
    let rows = |first_id: u64| -> Vec<Candidate> {
        let mut rows = classed_rows(&[1, 2]);
        for row in &mut rows {
            row.id = WorkerId(first_id + u64::from(row.position));
        }
        rows
    };
    let (mut prefills, decodes) = (rows(100), rows(200));
    // An unhealthy class 1 prefill forces a second pass over all open partners.
    for (healthy, place) in [(true, 0), (false, 1)] {
        prefills[0].health.healthy = healthy;
        let claimed = SessionVerdict::Claimed(WorkerId(100 + u64::from(place)));
        for (sides, verdicts) in [
            (SessionSides::Prefill, (claimed, DecodeVerdict::NONE)),
            (
                SessionSides::Decode,
                (SessionVerdict::None, DecodeVerdict::CLAIMED),
            ),
        ] {
            let engine = sided_engine(sides, None);
            let pools = PairPools {
                prefills: &prefills,
                decodes: &decodes,
                table,
                first,
                ..PairPools::default()
            };
            let keyed = pair_request(Some(8));
            let answer = pair_placed_in(&engine, &keyed, pools, &mut Scratch::new());
            assert_eq!(answer, ((place, place), verdicts), "{sides:?}, {healthy}");
        }
    }
}

/// For one manual side, routing settings give it the rule even without a key. The other
/// side uses its own profile, as in the gateway's per-role routing (`set_side_policy`).
#[test]
fn a_manual_side_the_rule_names_stands_beside_a_side_left_to_its_profile() {
    for (sides, left) in ONE_SIDE {
        let mut profiles = vec![manual_profile(), manual_profile()];
        profiles[left] = least_requests_profile();
        let rule = SessionRule {
            sides,
            assignment: Assignment::MinLoad,
            inflight_cap: 0,
            ..SESSIONS
        };
        let binding = Binding {
            decode_profile: Some(1),
            sessions: Some(rule),
            ..pair_binding()
        };
        let engine = Engine::new(profiles, vec![binding], 1, Needs::default());
        let mut scratch = Scratch::new();
        let first = two_sides(&[3, 1, 2], &[2, 3, 1]);
        let keyed = pair_request(Some(7));
        let (places, verdicts) = pair_placed(&engine, &keyed, &first, &mut scratch);
        assert_eq!(places, (1, 2), "{sides:?}");
        let claims = [
            (SessionVerdict::None, DecodeVerdict::CLAIMED),
            (SessionVerdict::Claimed(first[0][1].id), DecodeVerdict::NONE),
        ];
        assert_eq!(verdicts, claims[left], "{sides:?}");
        let moved = two_sides(&[0, 5, 2], &[1, 3, 9]);
        let (places, verdicts) = pair_placed(&engine, &keyed, &moved, &mut scratch);
        assert_eq!(places, [(0, 2), (1, 0)][left], "{sides:?}");
        let pins = [
            (SessionVerdict::None, DecodeVerdict::PINNED),
            (SessionVerdict::Pinned, DecodeVerdict::NONE),
        ];
        assert_eq!(verdicts, pins[left], "{sides:?}");
        let plain = pair_request(None);
        let (places, verdicts) = pair_placed(&engine, &plain, &moved, &mut scratch);
        assert_eq!(places, (0, 0), "{sides:?}");
        let none = (SessionVerdict::None, DecodeVerdict::NONE);
        assert_eq!(verdicts, none, "{sides:?}");
    }
}

/// If the host shares the table across specs, the omitted side keeps its last expiry.
#[cfg(feature = "in-process")]
#[test]
fn a_side_taken_out_of_the_rules_list_leaves_its_pins_to_the_sweep() {
    let before = sided_engine(SessionSides::Any, Some((100, 10)));
    let at = |now_micros| RequestFacts {
        now_micros,
        ..pair_request(Some(7))
    };
    let [prefill_session, decode_session] = side_sessions(&at(0));
    let mut scratch = Scratch::new();
    let first = two_sides(&[5, 0, 5], &[5, 0, 5]);
    let (places, _) = pair_placed(&before, &at(10), &first, &mut scratch);
    assert_eq!(places, (1, 1));
    let held = before.sessions.held(prefill_session);
    let pins = [first[0][1].id, WorkerId(0)];
    assert_eq!(held, Some((pins, SessionExpiry::At(110))));
    let mut after = sided_engine(SessionSides::Decode, Some((100, 10)));
    after.share_sessions(Arc::clone(&before.sessions));
    let moved = two_sides(&[9, 9, 0], &[9, 9, 0]);
    let (places, verdicts) = pair_placed(&after, &at(50), &moved, &mut scratch);
    assert_eq!(places, (2, 1), "the prefill's profile, the decode's pin");
    assert_eq!(verdicts, (SessionVerdict::None, DecodeVerdict::PINNED));
    assert_eq!(after.sessions.held(prefill_session), held, "not renewed");
    // Reading the decode key triggers the sweep that removes the expired prefill entry.
    let (places, _) = pair_placed(&after, &at(120), &moved, &mut scratch);
    assert_eq!(places, (2, 1));
    assert_eq!(after.sessions.pins(prefill_session), None);
    assert!(after.sessions.pins(decode_session).is_some());
    assert_eq!(after.sessions.len(), 1);
}

/// Spec validation rejects an omitted side that needs the rule. A binding built in code
/// can bypass validation, so construction checks both sides in debug builds.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "on a side the rule's sides leave out")]
fn a_side_left_out_under_a_picker_that_waits_for_the_rule_stops_a_debug_build() {
    let rule = SessionRule {
        sides: SessionSides::Decode,
        ..SESSIONS
    };
    let binding = Binding {
        sessions: Some(rule),
        ..pair_binding()
    };
    let _ = Engine::new(vec![manual_profile()], vec![binding], 1, Needs::default());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "on a side the rule's sides leave out")]
fn a_decode_side_left_out_under_a_picker_that_waits_for_the_rule_stops_a_debug_build() {
    let rule = SessionRule {
        sides: SessionSides::Prefill,
        ..SESSIONS
    };
    let binding = Binding {
        sessions: Some(rule),
        ..pair_binding()
    };
    let _ = Engine::new(vec![manual_profile()], vec![binding], 1, Needs::default());
}

/// Without debug assertions the rule still places the omitted manual side because its
/// picker cannot. Here `Delegate` uses the same in-flight count as `MinLoad`.
#[test]
#[cfg_attr(
    debug_assertions,
    should_panic(expected = "on a side the rule's sides leave out")
)]
fn a_side_left_out_under_a_picker_that_waits_for_the_rule_is_the_rules_with_no_debug_stop() {
    // No hosted job builds with debug assertions off, so past the first `Engine::new` this body
    // runs only by hand, under
    // `--config profile.dev.package.smg-grand-central.debug-assertions=false`.
    for assignment in [Assignment::Delegate, Assignment::MinLoad] {
        for (sides, _) in ONE_SIDE {
            let rule = SessionRule {
                sides,
                assignment,
                inflight_cap: 0,
                ..SESSIONS
            };
            let binding = Binding {
                sessions: Some(rule),
                ..pair_binding()
            };
            let engine = Engine::new(vec![manual_profile()], vec![binding], 1, Needs::default());
            let mut scratch = Scratch::new();
            let case = format!("{sides:?}, {assignment:?}");
            let first = two_sides(&[3, 1, 2], &[2, 3, 1]);
            let keyed = pair_request(Some(7));
            let (places, verdicts) = pair_placed(&engine, &keyed, &first, &mut scratch);
            assert_eq!(places, (1, 2), "{case}");
            let claimed = SessionVerdict::Claimed(first[0][1].id);
            assert_eq!(verdicts, (claimed, DecodeVerdict::CLAIMED), "{case}");
            let pins = side_sessions(&keyed).map(|session| engine.sessions.pins(session));
            let held = [first[0][1].id, first[1][2].id].map(|id| Some([id, WorkerId(0)]));
            assert_eq!(pins, held, "{case}: a pin for each side");
            let moved = two_sides(&[0, 5, 2], &[1, 3, 9]);
            let (places, verdicts) = pair_placed(&engine, &keyed, &moved, &mut scratch);
            assert_eq!(places, (1, 2), "{case}");
            let pinned = (SessionVerdict::Pinned, DecodeVerdict::PINNED);
            assert_eq!(verdicts, pinned, "{case}: both pins followed");
            let plain = pair_request(None);
            let (places, verdicts) = pair_placed(&engine, &plain, &moved, &mut scratch);
            assert_eq!(places, (0, 0), "{case}");
            assert_eq!(verdicts, (SessionVerdict::None, DecodeVerdict::NONE));
            assert_eq!(engine.sessions.len(), 2, "{case}: the key's two entries");
        }
    }
}
