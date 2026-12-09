//! A pair side's shadow: which side is run one, the pins it starts from, and
//! the ring it reads.

use super::*;

/// Which shadows of a pair's binding give a decision: each side's at the
/// pair's decision, the prefill's first, then the decode's by the entry
/// of a decode decided again.
type ShadowsDeciding = ([bool; 2], bool);

/// [`ShadowsDeciding`] for a request under `key`, and what the shadows'
/// runs ask the lender: each ask as the place of its run in that order
/// and the profile it names. The pair is decided over two prefills and
/// two decodes that pair all with all. The last entry is asked itself,
/// behind the first target's prefill: no live decode is decided again.
/// The lender lends nothing.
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
    let held = pick.targets.first().expect("the pair's first target").id;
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

/// [`ShadowsDeciding`] alone, of [`shadows_asked`].
fn deciding(engine: &Engine, key: Option<u64>) -> ShadowsDeciding {
    shadows_asked(engine, key).0
}

/// Beside a side its binding's sessions rule placed, the engine runs
/// that side's shadow too, at the pair's decision and at a decode
/// decided again: the shadow is put to the rule as the single plan's
/// shadow is, so it speaks of its profile under the rule and not of its
/// bare profile beside a key's pin. A request with no key under the
/// same rule is its profiles', and each run speaks. A side the rule
/// does not name (the rule's `sides`) is its profile's with a key too, and
/// its shadow's run speaks.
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
    // A rule that names one side leaves the other to its profile: each
    // side's shadow speaks beside a keyed request, the decode's at a
    // decode decided again too.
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

/// Beside a prefill its picker's assignment places, a shadow whose own
/// picker leaves the placement to the assignment is placed by it too:
/// on the prefill of the fewest requests, where its bare picker would
/// decline. A shadow with a picker of its own runs its own profile, as
/// beside any other side: the fewest sessions name another prefill than
/// the assignment would. The request states no key, under a rule that
/// places a new key by the fewest requests.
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
    // What the prefill's shadow says where it is `shadow`, beside the
    // picker that leaves its placement to the assignment.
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

/// A profile of the fewest sessions: over rows that differ in them it
/// prefers another row than the fewest requests do.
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

/// A pair's binding under a sessions rule with no cap: the least-requests
/// profile decides both sides, each beside a shadow that `shadow` makes,
/// the prefill's at 1 and the decode's at 2.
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

/// What a shadow's decision says of its first target: the worker, and
/// its pick's verdict. A shadow that follows a pin says the pin's, and
/// one that its own stages place says none: it claims nothing.
fn first_said(shadow: Option<Decision>) -> Option<(u64, SessionVerdict)> {
    let shadow = shadow?;
    let pick = shadow.pick()?;
    Some((pick.targets.first()?.id.0, pick.session_verdict))
}

/// [`first_said`] of a side's shadow beside the live `pick`, lent nothing.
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

/// A side its rule places claims its key's pin where the pair is decided,
/// and its dispatch settles the claim. Each side's shadow is asked behind
/// both, and starts from the pins its own live side read: the two sides
/// decide under sessions of their own, the decode behind the prefill, and
/// each keeps its reading apart. A key no pin held is placed by each
/// shadow's own stages, on another row than its live side's: a shadow
/// that read the table again would follow the claim its live side made.
/// The key's next pair reads the two pins, and each shadow follows its
/// side's, as the live side does. No shadow writes the table.
#[test]
fn a_placed_sides_shadow_starts_from_the_pins_its_own_live_side_read() {
    let engine = shadowed_sessions_engine(fewest_sessions_profile);
    // On each side the live profile prefers the first row, of the fewest
    // requests, and the shadow's the second, of the fewest sessions.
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
    // The key's next pair on the first row of each side, committed: its
    // two verdicts, and what each side's shadow says behind the commit,
    // the prefill's then the decode's.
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
    // The key's first pair: each side claims, and its shadow starts from
    // a reading of no pin.
    let claimed = SessionVerdict::Claimed(WorkerId(100));
    let claims = (claimed, DecodeVerdict::CLAIMED);
    assert_eq!(next(), (claims, [Some((101, none)), Some((201, none))]));
    // The key's next pair: the two pins stood before its decision.
    let pins = (pinned, DecodeVerdict::PINNED);
    assert_eq!(next(), (pins, [Some((100, pinned)), Some((200, pinned))]));
}

/// A hard filter that keeps the rows outside one pair class.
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

/// A prefill side its rule places may run twice, among first partners
/// and then over every open partner, and so may its shadow. The shadow
/// starts from what the live run that stood read, over the classes that
/// run was shown, and where its own run among those sheds it runs again
/// over every open class, by the rule too.
///
/// Prefill class 1 pairs with both decode classes and its first partner
/// is decode class 1, and prefill class 2 pairs with decode class 2 and
/// has none, as in the case of the two runs above. Of the two prefills
/// of class 2 the live profile prefers the first and each shadow's
/// stages the second. While no first partner is open a new key's shadow
/// is placed by its own stages over every class. Once one opens, the
/// live side is shown class 1 alone and places the key again there. Its
/// shadow reads the pin that run read, outside the class it is shown
/// too, and its stages place it. A shadow whose filter refuses class 1
/// sheds among the first partners: its second run is shown the pin, and
/// follows it. Where the live side's first run sheds, the second run's
/// reading stands: a new key's shadow is placed by its stages again, and
/// follows no claim of that run.
#[test]
fn a_placed_prefills_shadow_starts_from_what_the_run_that_stood_read() {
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
    // Each shadow, and what it says once the first partner opens.
    let pinned = Some((101, SessionVerdict::Pinned));
    let shadows: [(fn() -> Profile, _); 2] =
        [(fewest_sessions_profile, staged(100)), (outside, pinned)];
    for (shadow, among_first) in shadows {
        let engine = shadowed_sessions_engine(shadow);
        let mut scratch = Scratch::new();
        // The prefills, each with its requests and its sessions, and a
        // decode of each class.
        let mut prefills = classed_rows(&[1, 2, 2]);
        for (row, held) in prefills.iter_mut().zip([(5, 9), (0, 17), (5, 0)]) {
            (row.in_flight, row.active_sessions) = held;
        }
        let mut decodes = classed_rows(&[1, 2]);
        for row in &mut decodes {
            row.id = WorkerId(200 + u64::from(row.position));
        }
        // The pair of `key`'s next request, committed, and what its
        // prefill's shadow says behind the commit.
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
        // The first partner opens, and the key's pin is not among the
        // prefills that have one.
        decodes[0].health.healthy = true;
        let said = placed(7, &prefills, &decodes, &mut scratch);
        assert_eq!(said, (((0, 0), claimed(100)), among_first));
        // The one prefill with a first partner open is not healthy: the
        // first run sheds, and the second is the rule's too.
        prefills[0].health.healthy = false;
        let said = placed(8, &prefills, &decodes, &mut scratch);
        assert_eq!(said, (((1, 1), claimed(101)), staged(102)));
    }
}

/// A decode decided again under its rule keeps what that call read of
/// the key, and its shadow starts from it. The shadow here holds no
/// filter, so it keeps a decode that is down. With the pin's worker down
/// the call places the key again and claims another decode: its shadow
/// follows the pin the call read, and a shadow that read the table again
/// would follow that claim. A call whose filters keep no decode ends
/// ahead of its read and keeps no reading, whatever an earlier call of
/// the same request kept: its shadow reads the pins as they stand.
#[test]
fn a_later_decodes_shadow_starts_from_the_pins_its_call_read() {
    let unfiltered = || Profile {
        filters: vec![],
        ..fewest_sessions_profile()
    };
    let engine = shadowed_sessions_engine(unfiltered);
    let mut scratch = Scratch::new();
    let facts = pair_request(Some(7));
    // The key's pair claims the first decode, and its dispatch pins it.
    let [prefills, mut decodes] = two_sides(&[0], &[0, 5, 9]);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (places, _) = pair_placed_in(&engine, &facts, pools, &mut scratch);
    assert_eq!(places, (0, 0));
    // The call decided again over `decodes`: the place and the verdict
    // of the decode it names, and what its shadow says behind it.
    let again = |decodes: &[Candidate], scratch: &mut Scratch| {
        let pools = PairPools {
            prefills: &prefills,
            decodes,
            ..PairPools::default()
        };
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let held = prefills[0].id;
        let live = engine.decide_decode(&facts, &pool, pools, held, None, &cx, scratch);
        let pair = live.pick().and_then(|pick| pick.targets.first()?.pair);
        let named = pair.map(|pair| (pair.decode_position, pair.decode_verdict));
        let lends: &dyn Fn(u16) -> Option<(&'static dyn LentRing, &'static [u64])> = &|_| None;
        let shadow =
            engine.shadow_decode_later(0, &facts, &pool, pools, held, None, &cx, scratch, lends);
        (named, first_said(shadow))
    };
    let pinned = |id| Some((id, SessionVerdict::Pinned));
    // The pin's worker is down: the call claims the second decode.
    decodes[0].health.healthy = false;
    let said = again(&decodes, &mut scratch);
    assert_eq!(said, (Some((1, DecodeVerdict::CLAIMED)), pinned(200)));
    // Every decode is down: the call names none and reads no pin.
    for decode in &mut decodes {
        decode.health.healthy = false;
    }
    let said = again(&decodes, &mut scratch);
    assert_eq!(said, (None, pinned(201)));
}

/// A filter that declares the ring need and keeps every row.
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

/// A profile that scores by the ring its request lends.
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

/// A shadow that reads a ring, beside live sides that read none, is
/// stated a place of its own on the ring its request lends: one with a
/// filter that declares the ring need, and one that scores by the ring.
/// Put to its side's sessions rule it is asked for that place ahead of
/// the run, as a single binding's shadow is: once a run, under its own
/// profile. So it is at the pair's decision and at the entry of a decode
/// decided again, under a rule that hands a new key to the profile and
/// under one that places it by a count, whichever sides the rule names.
/// A request with no key asks the same: its sides are their profiles'.
#[test]
fn a_shadow_that_reads_a_ring_is_asked_its_place_under_its_sides_rule() {
    use SessionSides::{Any, Decode, Prefill};

    let asking = || {
        let mut profile = least_requests_profile();
        profile.filters.push(Box::new(AsksTheRing));
        profile
    };
    // Each ask of the lender as its run's place and the profile it
    // names: the prefill's shadow is profile 1, and the decode's is 2.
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

/// Stated that place, a shadow that scores by the ring places a new key
/// on the ring its request lends, where its side's rule hands a new key
/// to the profile: on the worker of its side that the ring reaches
/// first, whichever order the ring holds. Stated no place it would score
/// by a ring of its own, and name one worker under both orders.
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
    // A new key under each order: the ring reaches the worker at `first`
    // of each side ahead of that side's others.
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

/// A decode decided again states its shadow that place too. With the
/// pin's worker down the call places the key again, and a shadow whose
/// filters drop that worker places it by its own stages: one that scores
/// by the ring names the decode the lent ring reaches first, whichever
/// order the ring holds, where the call names one decode under both.
/// Stated no place it would score by a ring of its own.
#[test]
fn a_later_decodes_shadow_places_its_key_again_on_the_ring_its_request_lends() {
    let engine = shadowed_sessions_engine(ring_profile);
    let mut scratch = Scratch::new();
    let [prefills, mut decodes] = two_sides(&[0], &[0, 5, 9]);
    for (at, row) in decodes.iter_mut().enumerate() {
        row.id = WorkerId::from_address(&format!("d{at}"));
    }
    // Each key's pair claims the first decode, and its dispatch pins it.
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
    // The pin's worker is down: the call claims the second decode, of the
    // fewest requests left, and the shadow's filters drop the pin's too.
    decodes[0].health.healthy = false;
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let held = prefills[0].id;
    // Each key under an order of its own: the ring reaches the decode at
    // `first` ahead of the others.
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
