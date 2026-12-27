use super::*;
use crate::policies::consistent_hashing::tests::InOrder;

mod claims;
mod named_sides;
mod shadows;

#[test]
fn a_pairs_dispatch_pins_the_worker_of_its_side() {
    let engine = session_engine(SESSIONS);
    let target = Target {
        id: WorkerId(3),
        pair: Some(Pair {
            decode_id: WorkerId(5),
            ..Pair::default()
        }),
        ..Target::default()
    };
    let lease = |key| Lease {
        session: session(key),
        session_verdict: SessionVerdict::Pinned,
        ..Lease::default()
    };
    engine.on_dispatched(&lease(7), &target, Side::Decode, 0);
    engine.on_dispatched(&lease(8), &target, Side::Prefill, 0);
    let pin = |key| engine.sessions.pins(session(key)).map(|pins| pins[0]);
    assert_eq!((pin(7), pin(8)), (Some(WorkerId(5)), Some(WorkerId(3))));
}

/// The first profile handles prefill, the last handles decode. Zero disables the in-flight cap.
fn pair_session_engine(profiles: Vec<Profile>, assignment: Assignment) -> Engine {
    let rule = SessionRule {
        assignment,
        inflight_cap: 0,
        ..SESSIONS
    };
    let binding = Binding {
        decode_profile: Some(profiles.len() as u16 - 1),
        sessions: Some(rule),
        ..pair_binding()
    };
    Engine::new(profiles, vec![binding], 1, Needs::default())
}

fn pair_request(key: Option<u64>) -> RequestFacts<'static> {
    RequestFacts {
        session_key: key.map_or(Identity::NONE, Identity::hashed),
        ..request(7)
    }
}

fn side_sessions(facts: &RequestFacts<'_>) -> [Session; 2] {
    [Phase::Prefill, Phase::Decode].map(|phase| RequestFacts { phase, ..*facts }.session())
}

fn two_sides(prefill_loads: &[u32], decode_loads: &[u32]) -> [Vec<Candidate>; 2] {
    let side = |loads: &[u32], first: u64| -> Vec<Candidate> {
        let mut rows = classed_rows(&vec![1; loads.len()]);
        for (row, &load) in rows.iter_mut().zip(loads) {
            (row.id, row.in_flight) = (WorkerId(first + u64::from(row.position)), load);
        }
        rows
    };
    [side(prefill_loads, 100), side(decode_loads, 200)]
}

fn pair_placed(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    [prefills, decodes]: &[Vec<Candidate>; 2],
    scratch: &mut Scratch,
) -> ((u32, u32), (SessionVerdict, DecodeVerdict)) {
    let pools = PairPools {
        prefills,
        decodes,
        ..PairPools::default()
    };
    pair_placed_in(engine, facts, pools, scratch)
}

fn pair_placed_in(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    pools: PairPools<'_>,
    scratch: &mut Scratch,
) -> ((u32, u32), (SessionVerdict, DecodeVerdict)) {
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let decision = engine.decide_pair(facts, &pool, pools, &cx, &cx, scratch);
    pair_committed(engine, facts, decision.pick().expect("a pair"))
}

fn pair_committed(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    pick: &Pick,
) -> ((u32, u32), (SessionVerdict, DecodeVerdict)) {
    let target = *pick.targets.first().expect("a target");
    let pair = target.pair.expect("a decode");
    let [prefill_session, decode_session] = side_sessions(facts);
    let prefill = Lease {
        session: prefill_session,
        session_verdict: pick.session_verdict,
        ..Lease::default()
    };
    let went = Target {
        pair: None,
        ..target
    };
    engine.on_dispatched(&prefill, &went, Side::Prefill, 0);
    let decode = Lease {
        session: decode_session,
        session_verdict: pair.decode_verdict.on(pair.decode_id),
        ..Lease::default()
    };
    let went = Target {
        position: pair.decode_position,
        id: pair.decode_id,
        dp_rank: pair.decode_dp_rank,
        pair: None,
    };
    engine.on_dispatched(&decode, &went, Side::Decode, 0);
    (
        (target.position, pair.decode_position),
        (pick.session_verdict, pair.decode_verdict),
    )
}

#[test]
fn each_side_of_a_pair_follows_its_keys_pin_by_its_own_session() {
    let engine = pair_session_engine(vec![least_requests_profile()], Assignment::Delegate);
    let mut scratch = Scratch::new();
    let first = two_sides(&[5, 0, 5], &[5, 5, 0]);
    let keyed = pair_request(Some(7));
    let (places, verdicts) = pair_placed(&engine, &keyed, &first, &mut scratch);
    assert_eq!(places, (1, 2));
    let claimed = SessionVerdict::Claimed(first[0][1].id);
    assert_eq!(verdicts, (claimed, DecodeVerdict::CLAIMED));
    let [prefill_session, decode_session] = side_sessions(&keyed);
    assert_ne!(prefill_session, decode_session);
    let pinned = |session| engine.sessions.pins(session).map(|pins| pins[0]);
    assert_eq!(pinned(prefill_session), Some(first[0][1].id));
    assert_eq!(pinned(decode_session), Some(first[1][2].id));
    let moved = two_sides(&[0, 9, 9], &[0, 9, 9]);
    let (places, verdicts) = pair_placed(&engine, &keyed, &moved, &mut scratch);
    assert_eq!(places, (1, 2));
    assert_eq!(verdicts, (SessionVerdict::Pinned, DecodeVerdict::PINNED));
    let plain = pair_request(None);
    let (places, verdicts) = pair_placed(&engine, &plain, &moved, &mut scratch);
    assert_eq!(places, (0, 0));
    assert_eq!(verdicts, (SessionVerdict::None, DecodeVerdict::NONE));
    let unruled = pair_engine(least_requests_profile());
    let (same, _) = pair_placed(&unruled, &plain, &moved, &mut Scratch::new());
    assert_eq!(same, places);
    let (same, none) = pair_placed(&unruled, &keyed, &moved, &mut Scratch::new());
    assert_eq!(same, places);
    assert_eq!(none, (SessionVerdict::None, DecodeVerdict::NONE));
    let by_keys = pair_session_engine(vec![least_requests_profile()], Assignment::MinGroup);
    let mut keyed_rows = two_sides(&[0, 9, 9], &[0, 9, 9]);
    for side in &mut keyed_rows {
        side[0].active_sessions = 5;
    }
    let (same, none) = pair_placed(&by_keys, &plain, &keyed_rows, &mut Scratch::new());
    assert_eq!(same, places);
    assert_eq!(none, (SessionVerdict::None, DecodeVerdict::NONE));
    for side in &mut keyed_rows {
        side[1].active_sessions = 1;
    }
    let (by_rule, claims) = pair_placed(&by_keys, &keyed, &keyed_rows, &mut Scratch::new());
    assert_eq!(by_rule, (2, 2));
    let claimed = SessionVerdict::Claimed(keyed_rows[0][2].id);
    assert_eq!(claims, (claimed, DecodeVerdict::CLAIMED));
}

#[test]
fn a_side_of_a_pair_a_full_table_gave_no_room_says_no_verdict() {
    let engine = pair_session_engine(vec![least_requests_profile()], Assignment::Delegate);
    let mut scratch = Scratch::new();
    let sides = two_sides(&[5, 0, 5], &[5, 5, 0]);
    let pinned = |facts: &RequestFacts<'_>| {
        side_sessions(facts).map(|session| engine.sessions.pins(session).map(|pins| pins[0]))
    };
    // Prefill takes the last slot before decode asks.
    engine.sessions().one_room_left();
    let first = pair_request(Some(7));
    let (places, verdicts) = pair_placed(&engine, &first, &sides, &mut scratch);
    assert_eq!(places, (1, 2));
    let claimed = SessionVerdict::Claimed(sides[0][1].id);
    assert_eq!(verdicts, (claimed, DecodeVerdict::NONE));
    assert_eq!(pinned(&first), [Some(sides[0][1].id), None]);
    let next = pair_request(Some(8));
    let (places, verdicts) = pair_placed(&engine, &next, &sides, &mut scratch);
    assert_eq!(places, (1, 2));
    assert_eq!(verdicts, (SessionVerdict::None, DecodeVerdict::NONE));
    assert_eq!(pinned(&next), [None, None]);
}

#[test]
fn a_manual_side_of_a_pair_is_placed_by_the_rules_assignment() {
    let engine = pair_session_engine(vec![manual_profile()], Assignment::MinLoad);
    let mut scratch = Scratch::new();
    let first = two_sides(&[3, 1, 2], &[2, 3, 1]);
    let keyed = pair_request(Some(7));
    let (places, verdicts) = pair_placed(&engine, &keyed, &first, &mut scratch);
    assert_eq!(places, (1, 2));
    let claimed = SessionVerdict::Claimed(first[0][1].id);
    assert_eq!(verdicts, (claimed, DecodeVerdict::CLAIMED));
    let moved = two_sides(&[0, 5, 2], &[1, 3, 9]);
    let (places, verdicts) = pair_placed(&engine, &keyed, &moved, &mut scratch);
    assert_eq!(places, (1, 2));
    assert_eq!(verdicts, (SessionVerdict::Pinned, DecodeVerdict::PINNED));
    let plain = pair_request(None);
    let (places, verdicts) = pair_placed(&engine, &plain, &moved, &mut scratch);
    assert_eq!(places, (0, 0));
    assert_eq!(verdicts, (SessionVerdict::None, DecodeVerdict::NONE));
    let unruled = Engine::new(
        vec![manual_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    for facts in [&plain, &keyed] {
        let (places, verdicts) = pair_placed(&unruled, facts, &moved, &mut Scratch::new());
        assert_eq!(places, (0, 0));
        assert_eq!(verdicts, (SessionVerdict::None, DecodeVerdict::NONE));
    }
    for profiles in [
        vec![least_requests_profile(), manual_profile()],
        vec![manual_profile(), least_requests_profile()],
    ] {
        let one_side = Engine::new(
            profiles,
            vec![Binding {
                decode_profile: Some(1),
                ..pair_binding()
            }],
            1,
            Needs::default(),
        );
        let (places, _) = pair_placed(&one_side, &plain, &moved, &mut Scratch::new());
        assert_eq!(places, (0, 0));
    }
}

#[test]
fn a_prefill_pickers_decline_passes_through_among_first_partners() {
    let declining = Profile {
        name: "prefill".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![],
        picker: Box::new(RefusesClass(1)),
    };
    let engine = pair_engine(declining);
    let mut prefill = candidate(0, 0);
    prefill.pair_class = 1;
    let mut decode = candidate(0, 0);
    decode.pair_class = 1;
    let (prefills, decodes) = ([prefill], [decode]);
    let first = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: PairTable::new(&[1], &[1]),
        first: FirstPartners::new(&[1], &[1]),
        ..PairPools::default()
    };
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let among = engine.decide_pair(&facts, &pool, first, &cx, &cx, &mut Scratch::new());
    for decision in [decide_pair(&engine, &prefills, &decodes), among] {
        match decision {
            Decision::Shed(shed) => {
                assert_eq!(shed.reason, ShedReason::PolicyDeclined);
                assert_eq!(shed.emptied_by, "refuses-class");
                assert_eq!(shed.side, Some(PairSide::Prefill));
            }
            other => panic!("a prefill picker that declines answered {other:?}"),
        }
    }
}

#[test]
fn a_rule_places_a_pairs_prefill_among_first_partners_then_over_every_partner() {
    let engine = pair_session_engine(vec![least_requests_profile()], Assignment::Delegate);
    let mut scratch = Scratch::new();
    let table = PairTable::new(&[2, 3], &[1, 2, 2]);
    let first = FirstPartners::new(&[1, 1], &[1]);
    assert_eq!(first.within(&table), Ok(()));
    let rows = |loads: [u32; 2], first_id: u64| -> Vec<Candidate> {
        let mut rows = classed_rows(&[1, 2]);
        for (row, load) in rows.iter_mut().zip(loads) {
            (row.id, row.in_flight) = (WorkerId(first_id + u64::from(row.position)), load);
        }
        rows
    };
    let (mut prefills, mut decodes) = (rows([5, 0], 100), rows([5, 0], 200));
    let placed = |key, prefills: &[Candidate], decodes: &[Candidate], scratch: &mut Scratch| {
        let pools = PairPools {
            prefills,
            decodes,
            table,
            first,
            ..PairPools::default()
        };
        let answer = pair_placed_in(&engine, &pair_request(Some(key)), pools, scratch);
        (answer, scratch.classes.clone())
    };
    let claim = DecodeVerdict::CLAIMED;
    let claimed = |id| (SessionVerdict::Claimed(WorkerId(id)), claim);
    decodes[0].health.healthy = false;
    let (answer, shown) = placed(7, &prefills, &decodes, &mut scratch);
    assert_eq!((answer, shown), (((1, 1), claimed(101)), vec![1, 2]));
    // A pin pick offers only the pin. Including class 2 here would strand the key.
    decodes[0].health.healthy = true;
    let (answer, shown) = placed(7, &prefills, &decodes, &mut scratch);
    assert_eq!((answer, shown), (((0, 0), claimed(100)), vec![1]));
    prefills[0].health.healthy = false;
    let (answer, shown) = placed(8, &prefills, &decodes, &mut scratch);
    assert_eq!((answer, shown), (((1, 1), claimed(101)), vec![1, 2]));
}

/// Without first partners, both rule and profile consider only classes with an open partner,
/// as in the gateway. Following a pin outside those classes would leave the key without a pair.
#[test]
fn a_rule_places_a_pairs_prefill_among_the_classes_with_an_open_partner() {
    let engine = pair_session_engine(vec![least_requests_profile()], Assignment::Delegate);
    let mut scratch = Scratch::new();
    let table = PairTable::new(&[1, 2], &[1, 2]);
    let rows = |loads: [u32; 2], first_id: u64| -> Vec<Candidate> {
        let mut rows = classed_rows(&[1, 2]);
        for (row, load) in rows.iter_mut().zip(loads) {
            (row.id, row.in_flight) = (WorkerId(first_id + u64::from(row.position)), load);
        }
        rows
    };
    let (prefills, mut decodes) = (rows([0, 5], 100), rows([0, 5], 200));
    let placed = |key, decodes: &[Candidate], scratch: &mut Scratch| {
        let pools = PairPools {
            prefills: &prefills,
            decodes,
            table,
            ..PairPools::default()
        };
        let answer = pair_placed_in(&engine, &pair_request(Some(key)), pools, scratch);
        (answer, scratch.classes.clone())
    };
    let claim = DecodeVerdict::CLAIMED;
    let claimed = |id| (SessionVerdict::Claimed(WorkerId(id)), claim);
    let (answer, shown) = placed(7, &decodes, &mut scratch);
    assert_eq!((answer, shown), (((0, 0), claimed(100)), vec![1, 2]));
    // Losing its only decode excludes even the idle, pinned prefill.
    decodes[0].health.healthy = false;
    let (answer, shown) = placed(7, &decodes, &mut scratch);
    assert_eq!((answer, shown), (((1, 1), claimed(101)), vec![2]));
    let (answer, shown) = placed(8, &decodes, &mut scratch);
    assert_eq!((answer, shown), (((1, 1), claimed(101)), vec![2]));
}

#[test]
fn a_new_session_on_a_pairs_side_takes_the_survivors_rotation() {
    let rows = DRAW_FROM + 4;
    let engine = pair_session_engine(
        vec![round_robin_profile(), round_robin_profile()],
        Assignment::Delegate,
    );
    let sides = two_sides(&vec![0; rows], &vec![0; rows]);
    let mut scratch = Scratch::new();
    let keys = [None, Some(1), None, Some(2), Some(3), None];
    let places: Vec<(u32, u32)> = keys
        .into_iter()
        .map(|key| pair_placed(&engine, &pair_request(key), &sides, &mut scratch).0)
        .collect();
    let (prefill, decode) = places[0];
    let in_turn: Vec<(u32, u32)> = (0..keys.len() as u32)
        .map(|step| {
            (
                (prefill + step) % rows as u32,
                (decode + step) % rows as u32,
            )
        })
        .collect();
    assert_eq!(places, in_turn);
}

fn capped_pair_engine(profiles: Vec<Profile>) -> Engine {
    let binding = Binding {
        decode_profile: Some(profiles.len() as u16 - 1),
        sessions: Some(SESSIONS),
        ..pair_binding()
    };
    Engine::new(profiles, vec![binding], 1, Needs::default())
}

#[derive(Debug, Default)]
struct Beside {
    staged: Option<(Arc<SessionTable>, Session, WorkerId)>,
    read: Option<[WorkerId; 2]>,
}

#[derive(Debug)]
struct DecidesBeside(RefusesClass, Arc<Mutex<Beside>>);

impl Lifecycle for DecidesBeside {}

impl Picker for DecidesBeside {
    fn name(&self) -> &'static str {
        "decides-beside"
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
        self.0.pick(facts, candidates, kept, scores, band, out);
        if !out.is_empty() {
            return;
        }
        let mut beside = self.1.lock().expect("the staged request");
        if let Some((table, session, worker)) = beside.staged.take() {
            beside.read = Some(table.lookup(session, facts.now_micros, &SESSIONS));
            table.respilled(session, worker, 0);
            table.dispatched(session, SessionVerdict::Respill, worker, 0);
        }
    }
}

#[test]
fn a_decode_side_at_its_cap_respills_among_its_partners_where_it_is_decided() {
    let profiles = vec![least_requests_profile(), least_requests_profile()];
    let engine = capped_pair_engine(profiles);
    let keyed = pair_request(Some(7));
    let [_, decode_session] = side_sessions(&keyed);
    let mut sides = two_sides(&[0, 5], &[9, 5]);
    let (served, taken) = (sides[1][0].id, sides[1][1].id);
    engine
        .sessions
        .lookup(decode_session, keyed.now_micros, &SESSIONS);
    engine
        .sessions
        .dispatched(decode_session, SessionVerdict::Pinned, served, 0);
    sides[1][0].session_in_flight = SESSIONS.inflight_cap;
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let pick = decision.pick().expect("a pair");
    assert_eq!(
        pick.targets.len(),
        1,
        "the decode at its cap is not offered"
    );
    let pair = pick.targets.first().and_then(|target| target.pair);
    let pair = pair.expect("a decode");
    assert_eq!(pair.decode_id, taken);
    assert_eq!(pair.decode_verdict, DecodeVerdict::RESPILL);
    let moved = Some([taken, served]);
    assert_eq!(engine.sessions.pins(decode_session), moved);
}

#[test]
fn a_decode_side_under_a_rule_leaves_the_prefills_buffer_to_the_prefill() {
    let engine = |sessions: Option<SessionRule>| {
        let binding = Binding {
            shadow: Some(1),
            sessions,
            ..pair_binding()
        };
        let profiles = vec![strict_profile(), strict_profile()];
        Engine::new(profiles, vec![binding], 1, Needs::default())
    };
    let [prefills, mut decodes] = two_sides(&[0, 0], &[0, 0]);
    for decode in &mut decodes {
        decode.health.overloaded = true;
    }
    let rule = SessionRule {
        inflight_cap: 0,
        ..SESSIONS
    };
    for (sessions, key) in [(None, None), (Some(rule), Some(7))] {
        let (engine, facts) = (engine(sessions), pair_request(key));
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let mut scratch = Scratch::new();
        let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        let pick = live.pick().expect("a pair");
        assert_eq!(pick.trace.lifted, LiftedVeto::Overload, "{key:?}");
        assert_eq!(scratch.single.lifted, LiftedVeto::None, "{key:?}");
        let side = PairSide::Prefill;
        let shadow = engine.shadow_side(
            0,
            side,
            &facts,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            &mut scratch,
            &|_| None,
        );
        let speaks = shadow.is_some_and(|shadow| shadow.pick().is_some());
        assert!(speaks, "{key:?}");
    }
}

#[test]
fn a_later_decode_follows_its_keys_pin_and_states_it_in_its_pair() {
    let engine = pair_session_engine(vec![least_requests_profile()], Assignment::Delegate);
    let mut scratch = Scratch::new();
    let first = two_sides(&[0], &[5, 0, 5]);
    let keyed = pair_request(Some(7));
    let (places, _) = pair_placed(&engine, &keyed, &first, &mut scratch);
    assert_eq!(places, (0, 1));
    let [prefills, decodes] = two_sides(&[0], &[5, 9, 0]);
    let named = (decodes[1].id, decodes[1].dp_rank);
    for held in [Some(named), None] {
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let again = engine.decide_decode(
            &keyed,
            &pool,
            pools,
            (prefills[0].id, prefills[0].position),
            held,
            &cx,
            &mut scratch,
        );
        let again = again.pick().expect("a decode decided again");
        let pair = again.targets.first().and_then(|target| target.pair);
        let pair = pair.expect("a decode");
        assert_eq!(
            (pair.decode_position, pair.decode_verdict),
            (1, DecodeVerdict::PINNED)
        );
        assert_eq!(again.session_verdict, SessionVerdict::None);
    }
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let plain = pair_request(None);
    let again = engine.decide_decode(
        &plain,
        &pool,
        pools,
        (prefills[0].id, prefills[0].position),
        None,
        &cx,
        &mut scratch,
    );
    let pair = again.pick().and_then(|pick| pick.targets.first()?.pair);
    let pair = pair.expect("a decode");
    assert_eq!(
        (pair.decode_position, pair.decode_verdict),
        (2, DecodeVerdict::NONE)
    );
}

#[test]
fn each_side_of_a_pair_states_who_placed_it_under_the_rules_word() {
    use decision::PlacedBy;

    let words = |decision: &Decision| {
        let pick = decision.pick().expect("a pair");
        let mut pairs = pick.targets.iter().filter_map(|target| target.pair);
        let decode = pairs.next().expect("a decode").decode_placing;
        assert!(pairs.all(|pair| pair.decode_placing == decode));
        assert_eq!(pick.decode_untold(), decode.untold());
        [
            (pick.placed_by(), pick.untold()),
            (decode.placed_by(), decode.untold()),
        ]
    };
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let rule = SessionRule {
            rule_placed: kept,
            inflight_cap: 0,
            ..SESSIONS
        };
        let binding = Binding {
            sessions: Some(rule),
            ..pair_binding()
        };
        let profiles = vec![least_requests_profile()];
        let engine = Engine::new(profiles, vec![binding], 1, Needs::default());
        let mut scratch = Scratch::new();
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let stages = (PlacedBy::Stages, false);
        let ruled = (PlacedBy::Rule, kept == RulePlaced::Untold);
        let mut rows = two_sides(&[5, 0, 5], &[5, 5, 0]);
        let new = pair_request(Some(6));
        let [prefills, decodes] = &rows;
        let pools = PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        };
        let first = engine.decide_pair(&new, &pool, pools, &cx, &cx, &mut scratch);
        assert_eq!(words(&first), [stages; 2], "{kept:?}: a new key");
        // Use a separate key per case because a side placed by the stages can claim a new worker.
        let downs = [None, Some(0), Some(1)];
        let forms = downs
            .into_iter()
            .flat_map(|down| [(down, false), (down, true)]);
        for (nth, (down, again)) in forms.enumerate() {
            let case = format!("{kept:?}, side {down:?} down, again {again}");
            let keyed = pair_request(Some(7 + nth as u64));
            let (pinned, _) = pair_placed(&engine, &keyed, &rows, &mut scratch);
            assert_eq!(pinned, (1, 2), "{case}");
            if let Some(side) = down {
                rows[side][[1, 2][side]].health.healthy = false;
            }
            let [prefills, decodes] = &rows;
            let pools = PairPools {
                prefills,
                decodes,
                ..PairPools::default()
            };
            let by = |side: usize| if down == Some(side) { stages } else { ruled };
            let (held, scratch) = ((prefills[1].id, prefills[1].position), &mut scratch);
            let (decided, prefill) = if again {
                let decided = engine.decide_decode(&keyed, &pool, pools, held, None, &cx, scratch);
                (decided, stages)
            } else {
                let decided = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, scratch);
                (decided, by(0))
            };
            assert_eq!(words(&decided), [prefill, by(1)], "{case}");
            if let Some(side) = down {
                rows[side][[1, 2][side]].health.healthy = true;
            }
        }
        let [prefills, decodes] = &rows;
        let pools = PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        };
        let plain = pair_request(None);
        let unkeyed = engine.decide_pair(&plain, &pool, pools, &cx, &cx, &mut scratch);
        assert_eq!(words(&unkeyed), [stages; 2], "{kept:?}: no key");
    }
}

#[test]
fn an_unhealthy_decode_does_not_strand_a_pinned_pair_without_a_healthy_filter() {
    let unfiltered = || Profile {
        name: "rr".into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let engine = pair_session_engine(vec![unfiltered(), unfiltered()], Assignment::Delegate);
    let prefills = classed_rows(&[1, 2]);
    let mut decodes = classed_rows(&[1, 2]);
    for row in &mut decodes {
        row.id = WorkerId(200 + u64::from(row.position));
    }
    let disjoint = PairTable::new(&[1, 2], &[1, 2]);
    assert_eq!(disjoint.validate(), Ok(()));
    let mut scratch = Scratch::new();
    let facts = pair_request(Some(7));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: disjoint,
        ..PairPools::default()
    };
    let (pinned, _) = pair_placed_in(&engine, &facts, pools, &mut scratch);
    let (pinned_p, pinned_d) = pinned;
    assert_eq!(pinned_p, pinned_d, "disjoint classes pin matching pair");
    let other = 1 - pinned_p;
    decodes[pinned_d as usize].health.healthy = false;
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: disjoint,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let next = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let pick = next
        .pick()
        .expect("dead pinned decode must select viable replacement pair instead of shedding");
    let first = pick.targets.first().expect("a pair target");
    let pair = first.pair.expect("decode side");
    assert_eq!((first.position, pair.decode_position), (other, other));
    // Decode replay with preferred partner D1 down must fall back to class 2 (D2).
    for d in &mut decodes {
        d.health.healthy = true;
    }
    decodes[0].health.healthy = false;
    let fallback_table = PairTable::new(&[2, 3], &[1, 2, 2]);
    let prefer_class1 = FirstPartners::new(&[1, 1], &[1]);
    assert_eq!(prefer_class1.within(&fallback_table), Ok(()));
    let replay_pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: fallback_table,
        first: prefer_class1,
        ..PairPools::default()
    };
    let held = (prefills[0].id, prefills[0].position);
    let replayed = engine.decide_decode(&facts, &pool, replay_pools, held, None, &cx, &mut scratch);
    let replay_pick = replayed
        .pick()
        .expect("decode replay must fall back from dead preferred D1 to live D2");
    assert_eq!(
        replay_pick
            .targets
            .first()
            .and_then(|t| t.pair)
            .map(|p| p.decode_position),
        Some(1)
    );
    // Standing veto mask on D1 behaves identically through the AscendingMask cursor.
    decodes[0].health.healthy = true;
    let masked = Constraints {
        stalled: &[0],
        held: &[0],
        ..Constraints::default()
    };
    let replay_pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: fallback_table,
        first: prefer_class1,
        ..PairPools::default()
    };
    let masked_replay = engine.decide_decode(
        &facts,
        &pool,
        replay_pools,
        held,
        None,
        &masked,
        &mut scratch,
    );
    assert_eq!(
        masked_replay
            .pick()
            .and_then(|p| p.targets.first().and_then(|t| t.pair))
            .map(|p| p.decode_position),
        Some(1)
    );
}

#[test]
fn a_dead_prefill_without_a_healthy_filter_is_not_reported_as_prefills_full_and_falls_back_from_first_partners(
) {
    let unfiltered = || Profile {
        name: "rr".into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let engine = pair_session_engine(vec![unfiltered(), unfiltered()], Assignment::Delegate);
    let mut prefills = classed_rows(&[1]);
    let mut decodes = classed_rows(&[1]);
    decodes[0].id = WorkerId(200);
    prefills[0].health.healthy = false;
    let table = PairTable::new(&[1], &[1]);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let facts = pair_request(Some(7));
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    assert!(
        matches!(
            decision,
            Decision::Shed(ref s)
                if s.reason == ShedReason::NoEndpoints && s.emptied_by == "healthy"
        ),
        "dead prefill must shed NoEndpoints/healthy, not PrefillsFull; got {decision:?}"
    );
    // Dead prefill in preferred class 1 must fall back to live class 2 instead of PrefillsFull.
    let mut prefills = classed_rows(&[1, 2]);
    let mut decodes = classed_rows(&[1, 2]);
    for row in &mut decodes {
        row.id = WorkerId(200 + u64::from(row.position));
    }
    prefills[0].health.healthy = false;
    let table = PairTable::new(&[1, 2], &[1, 2]);
    let first = FirstPartners::new(&[1, 1], &[1]);
    assert_eq!(first.within(&table), Ok(()));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table,
        first,
        ..PairPools::default()
    };
    let fallback = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let pick = fallback
        .pick()
        .expect("dead preferred prefill P1 must fall back to live P2/D2");
    let target = pick.targets.first().expect("a pair target");
    assert_eq!(
        (
            target.position,
            target.pair.expect("decode").decode_position
        ),
        (1, 1)
    );
}

#[test]
fn a_weighing_prefill_profile_without_healthy_marks_overload_lift_when_only_dead_prefill_is_unloaded(
) {
    use crate::{
        document::spec::PrefixAffinityParams,
        policies::cache_aware::{Gates, PrefixAffinity},
        stages::{filters::NotOverloaded, pickers::Best},
    };
    let params = PrefixAffinityParams::default();
    let prefill = Profile {
        name: "weighing".into(),
        filters: vec![Box::new(NotOverloaded)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(PrefixAffinity::new(
                &params,
                Gates::of(Some(&params), None, None),
            )),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let decode = Profile {
        name: "rr".into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let mut engine = pair_session_engine(vec![prefill, decode], Assignment::Delegate);
    engine.set_overload_refusal(0, false, false);
    let mut prefills = classed_rows(&[1, 1]);
    prefills[0].health.healthy = false;
    prefills[1].health.overloaded = true;
    let mut decodes = classed_rows(&[1]);
    decodes[0].id = WorkerId(200);
    let table = PairTable::new(&[1], &[1]);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let facts = pair_request(Some(7));
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let pick = decision.pick().expect("live overloaded prefill is picked");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(
        pick.trace.lifted,
        LiftedVeto::Overload,
        "dead non-overloaded prefill must not suppress LiftedVeto::Overload"
    );
}

#[test]
fn decode_replay_under_shed_reaches_doubted_fallback_when_preferred_decode_is_overloaded() {
    use crate::stages::filters::NotOverloaded;
    let prefill = Profile {
        name: "rr-p".into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let decode = Profile {
        name: "rr-d".into(),
        filters: vec![Box::new(NotOverloaded)],
        scorers: Vec::new(),
        picker: Box::new(RoundRobin::new()),
    };
    let mut engine = pair_session_engine(vec![prefill, decode], Assignment::Delegate);
    engine.shed_when_all_vetoed(0);
    let prefills = classed_rows(&[1]);
    let mut decodes = classed_rows(&[1, 2]);
    for row in &mut decodes {
        row.id = WorkerId(200 + u64::from(row.position));
    }
    decodes[0].health.overloaded = true;
    decodes[1].health.stalled = true;
    let table = PairTable::new(&[2, 3], &[1, 2, 2]);
    let first = FirstPartners::new(&[1, 1], &[1]);
    assert_eq!(first.within(&table), Ok(()));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table,
        first,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let facts = pair_request(Some(7));
    let held = (prefills[0].id, prefills[0].position);
    let mut scratch = Scratch::new();
    let replayed = engine.decide_decode(&facts, &pool, pools, held, None, &cx, &mut scratch);
    let pick = replayed
        .pick()
        .expect("Shed decode replay must reach doubted non-overloaded fallback D2");
    assert_eq!(
        pick.targets
            .first()
            .and_then(|t| t.pair)
            .map(|p| p.decode_position),
        Some(1)
    );
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
}
