//! Pair shadows use their own profiles under the applicable session rule, as in the
//! single plan. A shadow can follow a pin but never claims one or writes the session table.

use super::*;

/// Whether each shadow decides, in order `([prefill, decode], later_decode)`.
type ShadowsDeciding = ([bool; 2], bool);

/// Records each lender query as (run index, profile) in [`ShadowsDeciding`] order.
/// The lender returns nothing. The later shadow uses the first target's prefill
/// without another live decode decision.
fn shadows_asked(engine: &Engine, key: Option<u64>) -> (ShadowsDeciding, Vec<(usize, u16)>) {
    let [prefills, decodes] = two_sides(&[0, 5], &[0, 5]);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let (run, asked) = (std::cell::Cell::new(0), std::cell::RefCell::new(Vec::new()));
    let lends: &dyn Fn(u16) -> Option<(&'static dyn LentRing, &'static [u64])> = &|profile| {
        asked.borrow_mut().push((run.get(), profile));
        None
    };
    let facts = pair_request(key);
    let mut scratch = Scratch::new();
    let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let pick = live.pick().expect("a pair");
    let first = pick.targets.first().expect("the pair's first target");
    let held = (first.id, first.position);
    let sides = PairSide::BOTH.map(|side| {
        run.set(side.index());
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
            lends,
        );
        shadow.is_some()
    });
    run.set(2);
    let later = engine.shadow_decode_later(
        0,
        &facts,
        &pool,
        pools,
        held,
        None,
        &cx,
        &mut scratch,
        lends,
    );
    ((sides, later.is_some()), asked.take())
}

fn deciding(engine: &Engine, key: Option<u64>) -> ShadowsDeciding {
    shadows_asked(engine, key).0
}

/// Here keyless requests use the profiles. So does an omitted side even with a key.
#[test]
fn a_side_its_sessions_rule_placed_is_run_its_shadow() {
    let rule = SessionRule {
        inflight_cap: 0,
        ..SESSIONS
    };
    let ruled = Binding {
        shadow: Some(1),
        decode_shadow: Some(2),
        sessions: Some(rule),
        ..pair_binding()
    };
    let profiles = (0..3).map(|_| least_requests_profile()).collect();
    let engine = Engine::new(profiles, vec![ruled], 1, Needs::default());
    assert_eq!(deciding(&engine, Some(7)), ([true; 2], true));
    assert_eq!(deciding(&engine, None), ([true; 2], true));
    for sides in [SessionSides::Prefill, SessionSides::Decode] {
        let one_side = Binding {
            shadow: Some(1),
            decode_shadow: Some(2),
            sessions: Some(SessionRule { sides, ..rule }),
            ..pair_binding()
        };
        let profiles = (0..3).map(|_| least_requests_profile()).collect();
        let engine = Engine::new(profiles, vec![one_side], 1, Needs::default());
        assert_eq!(deciding(&engine, Some(7)), ([true; 2], true), "{sides:?}");
        assert_eq!(deciding(&engine, None), ([true; 2], true), "{sides:?}");
    }
}

/// Without a key, a manual shadow needs the assignment because its bare picker would decline.
/// A shadow with its own picker can instead prefer fewer sessions to fewer requests.
#[test]
fn a_side_its_pickers_assignment_placed_is_run_its_shadow() {
    let rule = SessionRule {
        assignment: Assignment::MinLoad,
        inflight_cap: 0,
        ..SESSIONS
    };
    // The idle prefill holds the most sessions.
    let [mut prefills, decodes] = two_sides(&[5, 0], &[0, 5]);
    prefills[1].active_sessions = 17;
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let facts = pair_request(None);
    let said = |shadow: Profile| {
        let binding = Binding {
            decode_profile: Some(3),
            shadow: Some(1),
            decode_shadow: Some(2),
            sessions: Some(rule),
            ..pair_binding()
        };
        let mut profiles = vec![manual_profile(), shadow];
        profiles.extend((0..2).map(|_| least_requests_profile()));
        let engine = Engine::new(profiles, vec![binding], 1, Needs::default());
        assert!(engine.shadows_side(0, PairSide::Prefill), "named and free");
        let mut scratch = Scratch::new();
        let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        let (pick, side) = (live.pick().expect("a pair"), PairSide::Prefill);
        let placed = pick.targets.first().map(|target| target.id);
        assert_eq!(placed, Some(prefills[1].id), "the fewest requests");
        side_said(&engine, side, &facts, pools, pick, &mut scratch)
    };
    let none = SessionVerdict::None;
    assert_eq!(said(manual_profile()), Some((101, none)));
    assert_eq!(said(fewest_sessions_profile()), Some((100, none)));
}

fn fewest_sessions_profile() -> Profile {
    Profile {
        name: "by-sessions".into(),
        scorers: vec![WeightedScorer {
            scorer: Box::new(FewestSessions),
            weight: 1.0,
        }],
        ..least_requests_profile()
    }
}

/// Uncapped sessions with least requests on both live sides and separate shadow profiles.
fn shadowed_sessions_engine(shadow: fn() -> Profile) -> Engine {
    let rule = SessionRule {
        inflight_cap: 0,
        ..SESSIONS
    };
    let binding = Binding {
        shadow: Some(1),
        decode_shadow: Some(2),
        sessions: Some(rule),
        ..pair_binding()
    };
    let profiles = vec![least_requests_profile(), shadow(), shadow()];
    Engine::new(profiles, vec![binding], 1, Needs::default())
}

fn first_said(shadow: Option<Decision>) -> Option<(u64, SessionVerdict)> {
    let shadow = shadow?;
    let pick = shadow.pick()?;
    Some((pick.targets.first()?.id.0, pick.session_verdict))
}

fn side_said(
    engine: &Engine,
    side: PairSide,
    facts: &RequestFacts<'_>,
    pools: PairPools<'_>,
    pick: &Pick,
    scratch: &mut Scratch,
) -> Option<(u64, SessionVerdict)> {
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let lends: &dyn Fn(u16) -> Option<(&'static dyn LentRing, &'static [u64])> = &|_| None;
    first_said(engine.shadow_side(0, side, facts, &pool, pools, &cx, &cx, pick, scratch, lends))
}

/// Each side saves its own read as decode runs after prefill. Rereading after dispatch
/// would make a fresh key's shadow follow the live claim.
#[test]
fn a_placed_sides_shadow_starts_from_the_pins_its_own_live_side_read() {
    let engine = shadowed_sessions_engine(fewest_sessions_profile);
    // Requests favor the first row and sessions favor the second on both sides.
    let [mut prefills, mut decodes] = two_sides(&[0, 5], &[0, 5]);
    (prefills[0].active_sessions, decodes[0].active_sessions) = (17, 17);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let facts = pair_request(Some(7));
    let mut scratch = Scratch::new();
    let mut next = || {
        let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        let pick = live.pick().expect("a pair");
        let (places, verdicts) = pair_committed(&engine, &facts, pick);
        assert_eq!(places, (0, 0));
        let held = || side_sessions(&facts).map(|session| engine.sessions.held(session));
        let left = held();
        let shadows =
            PairSide::BOTH.map(|side| side_said(&engine, side, &facts, pools, pick, &mut scratch));
        assert_eq!(held(), left, "a shadow wrote the table");
        (verdicts, shadows)
    };
    let (pinned, none) = (SessionVerdict::Pinned, SessionVerdict::None);
    let claimed = SessionVerdict::Claimed(WorkerId(100));
    let claims = (claimed, DecodeVerdict::CLAIMED);
    assert_eq!(next(), (claims, [Some((101, none)), Some((201, none))]));
    let pins = (pinned, DecodeVerdict::PINNED);
    assert_eq!(next(), (pins, [Some((100, pinned)), Some((200, pinned))]));
}

#[derive(Debug)]
struct OutsideClass(u32);

impl Filter for OutsideClass {
    fn name(&self) -> &'static str {
        "outside-class"
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        row.pair_class != self.0
    }
}

/// The shadow starts with the successful live pass's pins and classes. If its first-partner
/// pass sheds here, it retries under the rule across all open classes.
#[test]
fn a_placed_prefills_shadow_starts_from_what_the_run_that_stood_read() {
    // Prefill class 1 pairs with decode classes 1 and 2, and its first partner is decode
    // class 1. Prefill class 2 pairs with decode class 2 alone and has no first partner.
    let table = PairTable::new(&[2, 3], &[1, 2, 2]);
    let first = FirstPartners::new(&[1, 1], &[1]);
    assert_eq!(first.within(&table), Ok(()));
    let claim = DecodeVerdict::CLAIMED;
    let claimed = |id| (SessionVerdict::Claimed(WorkerId(id)), claim);
    let staged = |id| Some((id, SessionVerdict::None));
    let outside = || {
        let mut profile = fewest_sessions_profile();
        profile.filters.push(Box::new(OutsideClass(1)));
        profile
    };
    // Rejecting class 1 exposes the old class 2 pin on the shadow's second pass.
    let pinned = Some((101, SessionVerdict::Pinned));
    let shadows: [(fn() -> Profile, _); 2] =
        [(fewest_sessions_profile, staged(100)), (outside, pinned)];
    for (shadow, among_first) in shadows {
        let engine = shadowed_sessions_engine(shadow);
        let mut scratch = Scratch::new();
        // Within class 2, requests favor worker 101 and sessions favor 102.
        let mut prefills = classed_rows(&[1, 2, 2]);
        for (row, held) in prefills.iter_mut().zip([(5, 9), (0, 17), (5, 0)]) {
            (row.in_flight, row.active_sessions) = held;
        }
        let mut decodes = classed_rows(&[1, 2]);
        for row in &mut decodes {
            row.id = WorkerId(200 + u64::from(row.position));
        }
        let placed = |key, prefills: &[Candidate], decodes: &[Candidate], scratch: &mut Scratch| {
            let pools = PairPools {
                prefills,
                decodes,
                table,
                first,
                ..PairPools::default()
            };
            let (pool, cx) = (PoolFacts::default(), Constraints::default());
            let facts = pair_request(Some(key));
            let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx, scratch);
            let pick = live.pick().expect("a pair");
            let answer = pair_committed(&engine, &facts, pick);
            let shadow = side_said(&engine, PairSide::Prefill, &facts, pools, pick, scratch);
            (answer, shadow)
        };
        // No first partner is open: decode class 1 has no healthy worker.
        decodes[0].health.healthy = false;
        let said = placed(7, &prefills, &decodes, &mut scratch);
        assert_eq!(said, (((1, 1), claimed(101)), staged(102)));
        // With the first partner open, the live pass excludes the old pin.
        decodes[0].health.healthy = true;
        let said = placed(7, &prefills, &decodes, &mut scratch);
        assert_eq!(said, (((0, 0), claimed(100)), among_first));
        // A live fallback must preserve its own read from before the claim.
        prefills[0].health.healthy = false;
        let said = placed(8, &prefills, &decodes, &mut scratch);
        assert_eq!(said, (((1, 1), claimed(101)), staged(102)));
    }
}

/// The unfiltered shadow can follow a down worker's pin despite a new live claim.
#[test]
fn a_later_decodes_shadow_starts_from_the_pins_its_call_read() {
    let unfiltered = || Profile {
        filters: vec![],
        ..fewest_sessions_profile()
    };
    let engine = shadowed_sessions_engine(unfiltered);
    let mut scratch = Scratch::new();
    let facts = pair_request(Some(7));
    let [prefills, mut decodes] = two_sides(&[0], &[0, 5, 9]);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (places, _) = pair_placed_in(&engine, &facts, pools, &mut scratch);
    assert_eq!(places, (0, 0));
    let again = |decodes: &[Candidate], scratch: &mut Scratch| {
        let pools = PairPools {
            prefills: &prefills,
            decodes,
            ..PairPools::default()
        };
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let held = (prefills[0].id, prefills[0].position);
        let live = engine.decide_decode(&facts, &pool, pools, held, None, &cx, scratch);
        let pair = live.pick().and_then(|pick| pick.targets.first()?.pair);
        let named = pair.map(|pair| (pair.decode_position, pair.decode_verdict));
        let lends: &dyn Fn(u16) -> Option<(&'static dyn LentRing, &'static [u64])> = &|_| None;
        let shadow =
            engine.shadow_decode_later(0, &facts, &pool, pools, held, None, &cx, scratch, lends);
        (named, first_said(shadow))
    };
    let pinned = |id| Some((id, SessionVerdict::Pinned));
    decodes[0].health.healthy = false;
    let said = again(&decodes, &mut scratch);
    assert_eq!(said, (Some((1, DecodeVerdict::CLAIMED)), pinned(200)));
    // If filters drop every decode before lookup, the shadow reads current pins,
    // even if an earlier call saved a different reading.
    for decode in &mut decodes {
        decode.health.healthy = false;
    }
    let said = again(&decodes, &mut scratch);
    assert_eq!(said, (None, pinned(201)));
}

#[derive(Debug)]
struct AsksTheRing;

impl Filter for AsksTheRing {
    fn name(&self) -> &'static str {
        "asks-the-ring"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: true,
            ..Needs::default()
        }
    }
}

fn ring_profile() -> Profile {
    use crate::policies::consistent_hashing::ConsistentHash;

    Profile {
        name: "ring".into(),
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None)),
            weight: 1.0,
        }],
        ..least_requests_profile()
    }
}

/// Even with no live ring reader, a shadow whose filter or scorer needs a ring asks for
/// its place once per run under its own profile, before scoring or filtering.
#[test]
fn a_shadow_that_reads_a_ring_is_asked_its_place_under_its_sides_rule() {
    use SessionSides::{Any, Decode, Prefill};

    let asking = || {
        let mut profile = least_requests_profile();
        profile.filters.push(Box::new(AsksTheRing));
        profile
    };
    let every = (([true; 2], true), vec![(0, 1), (1, 2), (2, 2)]);
    let shadows: [(fn() -> Profile, bool); 2] = [(asking, true), (ring_profile, false)];
    for (shadow, filtered) in shadows {
        for assignment in [Assignment::Delegate, Assignment::MinLoad] {
            for sides in [Any, Prefill, Decode] {
                let rule = SessionRule {
                    sides,
                    assignment,
                    inflight_cap: 0,
                    ..SESSIONS
                };
                let binding = Binding {
                    shadow: Some(1),
                    decode_shadow: Some(2),
                    sessions: Some(rule),
                    ..pair_binding()
                };
                let profiles = vec![least_requests_profile(), shadow(), shadow()];
                let engine = Engine::new(profiles, vec![binding], 1, Needs::default());
                let marked = [0, 1, 2].map(|profile: usize| engine.marks[profile].ring_filter());
                assert_eq!(marked, [false, filtered, filtered], "the shadows' filter");
                let case = format!("{sides:?}, {assignment:?}, a filter: {filtered}");
                assert_eq!(shadows_asked(&engine, Some(7)), every, "{case}");
                assert_eq!(shadows_asked(&engine, None), every, "{case}");
            }
        }
    }
}

/// A lender that lends `ring` and its first place to every profile.
fn lending<'l>(ring: &'l InOrder) -> impl Fn(u16) -> Option<(&'l dyn LentRing, &'l [u64])> {
    move |_| Some((ring as &dyn LentRing, &[0][..]))
}

/// Under delegation, reversing which worker comes first distinguishes the lent ring from
/// the shadow's own ring, which would pick the same worker both times.
#[test]
fn a_placed_sides_shadow_places_a_new_key_on_the_ring_its_request_lends() {
    let engine = shadowed_sessions_engine(ring_profile);
    let [mut prefills, mut decodes] = two_sides(&[0, 5, 9], &[0, 5, 9]);
    for (side, rows) in [("p", &mut prefills), ("d", &mut decodes)] {
        for (at, row) in rows.iter_mut().enumerate() {
            row.id = WorkerId::from_address(&format!("{side}{at}"));
        }
    }
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    for (key, first) in [(7, 2usize), (8, 1)] {
        let order = [first, 0, 3 - first].map(|at| [format!("p{at}"), format!("d{at}")]);
        let ring = InOrder(order.concat());
        let lends = lending(&ring);
        let facts = pair_request(Some(key));
        let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        let pick = live.pick().expect("a pair");
        let shadows = PairSide::BOTH.map(|side| {
            let (cx, scratch) = (&cx, &mut scratch);
            let shadow =
                engine.shadow_side(0, side, &facts, &pool, pools, cx, cx, pick, scratch, &lends);
            first_said(shadow)
        });
        let reached = |rows: &[Candidate]| Some((rows[first].id.0, SessionVerdict::None));
        assert_eq!(shadows, [reached(&prefills), reached(&decodes)], "{key}");
    }
}

/// When both profiles filter out the down worker, the shadow uses its ring scorer again.
/// Without the lent place it would use its own ring.
#[test]
fn a_later_decodes_shadow_places_its_key_again_on_the_ring_its_request_lends() {
    let engine = shadowed_sessions_engine(ring_profile);
    let mut scratch = Scratch::new();
    let [prefills, mut decodes] = two_sides(&[0], &[0, 5, 9]);
    for (at, row) in decodes.iter_mut().enumerate() {
        row.id = WorkerId::from_address(&format!("d{at}"));
    }
    for key in [7, 8] {
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let facts = pair_request(Some(key));
        let (places, _) = pair_placed_in(&engine, &facts, pools, &mut scratch);
        assert_eq!(places, (0, 0), "{key}");
    }
    // The live profile prefers the second decode by request count in both orders.
    decodes[0].health.healthy = false;
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let held = (prefills[0].id, prefills[0].position);
    for (key, first) in [(7, 2usize), (8, 1)] {
        let ring = InOrder([first, 0, 3 - first].map(|at| format!("d{at}")).to_vec());
        let lends = lending(&ring);
        let facts = pair_request(Some(key));
        let live = engine.decide_decode(&facts, &pool, pools, held, None, &cx, &mut scratch);
        let pair = live.pick().and_then(|pick| pick.targets.first()?.pair);
        let named = pair.map(|pair| (pair.decode_position, pair.decode_verdict));
        assert_eq!(named, Some((1, DecodeVerdict::CLAIMED)), "{key}");
        let scratch = &mut scratch;
        let shadow =
            engine.shadow_decode_later(0, &facts, &pool, pools, held, None, &cx, scratch, &lends);
        let reached = Some((decodes[first].id.0, SessionVerdict::None));
        assert_eq!(first_said(shadow), reached, "{key}");
    }
}
