//! A pair's claim and respill on its prefill: what a shed, a pass-over and a
//! release do to each.

use super::*;

/// A decode profile whose picker declines the partners of a prefill
/// where the first of them is of pair class 7.
fn declining_decode_profile() -> Profile {
    Profile {
        name: "decode".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![],
        picker: Box::new(RefusesClass(7)),
    }
}

/// A prefill the decode side declines is passed over under a rule too,
/// and the claim its side's run made moves with the pair. The pick
/// states the claim of the prefill that paired, and the key's pin names
/// that prefill before any dispatch. So a second decision of the key,
/// made before the first is dispatched, follows the prefill that pairs.
/// The first decision's dispatch there settles the claim.
#[test]
fn a_claim_on_a_prefill_that_is_passed_over_moves_to_the_one_that_pairs() {
    // The idle prefill's decode is refused; the busy prefill's is not.
    let mut sides = two_sides(&[0, 5], &[0, 0]);
    for side in &mut sides {
        (side[0].pair_class, side[1].pair_class) = (7, 8);
    }
    let profiles = vec![least_requests_profile(), declining_decode_profile()];
    let engine = pair_session_engine(profiles, Assignment::Delegate);
    let keyed = pair_request(Some(7));
    let [prefill_session, _] = side_sessions(&keyed);
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let paired = sides[0][1].id;
    // Two decisions of the key, neither dispatched: the first claims
    // the prefill that pairs, and the second follows that claim.
    let first = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let first = first.pick().expect("a pair");
    let went = *first.targets.first().expect("a target");
    assert_eq!(went.id, paired);
    assert_eq!(first.session_verdict, SessionVerdict::Claimed(paired));
    let pinned = Some([paired, WorkerId(0)]);
    assert_eq!(engine.sessions.pins(prefill_session), pinned);
    let second = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let second = second.pick().expect("the key's second pair");
    assert_eq!(second.targets.first().map(|target| target.id), Some(paired));
    assert_eq!(second.session_verdict, SessionVerdict::Pinned);
    // The first decision's dispatch on the prefill settles its claim.
    let lease = Lease {
        session: prefill_session,
        session_verdict: first.session_verdict,
        ..Lease::default()
    };
    let went = Target { pair: None, ..went };
    engine.on_dispatched(&lease, &went, Side::Prefill, 0);
    assert_eq!(engine.sessions.pins(prefill_session), pinned);
}

/// A pair's decision that forms no pair leaves no claim. Where the
/// decode side declines the partners of every prefill placed, the claim
/// the prefill side's run made is withdrawn, and the key holds no pin.
/// Its next request is placed again, and pairs with a prefill whose
/// decode is usable by then.
#[test]
fn a_pair_that_sheds_withdraws_the_claim_its_prefill_side_made() {
    // Every decode is of the refused class: no prefill pairs.
    let mut sides = two_sides(&[0, 5], &[0, 0]);
    for row in sides.iter_mut().flatten() {
        row.pair_class = 7;
    }
    let profiles = vec![least_requests_profile(), declining_decode_profile()];
    let engine = pair_session_engine(profiles, Assignment::Delegate);
    let keyed = pair_request(Some(7));
    let [prefill_session, _] = side_sessions(&keyed);
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let declined = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    assert!(declined.pick().is_none(), "{declined:?}");
    let none = Some([WorkerId(0); 2]);
    assert_eq!(engine.sessions.pins(prefill_session), none);
    // The busy prefill's decode is usable by the key's next request.
    for side in &mut sides {
        side[1].pair_class = 8;
    }
    let (places, verdicts) = pair_placed(&engine, &keyed, &sides, &mut scratch);
    assert_eq!(places, (1, 1));
    assert_eq!(verdicts.0, SessionVerdict::Claimed(sides[0][1].id));
}

/// A pair's release tells the session table both sides it ends ahead
/// of any stage: where a stage unwinds at the prefill's release under
/// a commit that refused every target, neither side keeps the worker
/// its decision claimed.
#[cfg(feature = "in-process")]
#[test]
fn a_stage_that_unwinds_at_a_pairs_release_leaves_no_claim_behind() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::{
        engine::{
            decision_engine::{HeldDecision, HeldDecode},
            lease_events,
        },
        tracking::lease::Said,
    };

    #[derive(Debug)]
    struct Unwinds;

    impl Lifecycle for Unwinds {
        fn on_released(&self, _: &Lease, _: ReleaseReason) {
            panic!("this stage unwinds at a release");
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Released])
        }
    }

    impl Scorer for Unwinds {
        fn name(&self) -> &'static str {
            "unwinds"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            for (score, _) in out.iter_mut().zip(kept) {
                *score = 1.0;
            }
            TieBand::NORMALIZED
        }
    }

    let sides = two_sides(&[5, 0, 5], &[5, 5, 0]);
    let profile = Profile {
        scorers: vec![WeightedScorer {
            scorer: Box::new(Unwinds),
            weight: 1.0,
        }],
        ..least_requests_profile()
    };
    let engine = pair_session_engine(vec![profile], Assignment::Delegate);
    let keyed = pair_request(Some(7));
    let sessions = side_sessions(&keyed);
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let pick = decision.pick().expect("a pair");
    let target = *pick.targets.first().expect("a target");
    let pins = || sessions.map(|side| engine.sessions.pins(side));
    let none = Some([WorkerId(0); 2]);
    assert!(pins().iter().all(|side| *side != none), "each side claims");
    // Both sides are issued: the decode's lease is the target's.
    let prefill = Lease {
        side: Side::Prefill,
        session: sessions[0],
        session_verdict: pick.session_verdict,
        ..Lease::default()
    };
    let held = HeldDecision {
        decision: &decision,
        lease: &prefill,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: sessions[1],
            tokens: 0,
            chars: 0,
            bytes: 0,
            chosen: false,
        },
    };
    let refused = Said::Released(None, ReleaseReason::CommitFailed);
    let told = catch_unwind(AssertUnwindSafe(|| {
        let hearers = lease_events::of_host(&engine, &engine);
        lease_events::pair(&hearers, &held, refused, |_| 0);
    }));
    assert!(told.is_err(), "the stage unwound");
    assert_eq!(pins(), [none; 2]);
}

/// A pair whose request names its decode is made behind one prefill
/// and no other. Where the decode its number reaches cannot be named,
/// the pair is shed under `target-worker` and leaves no claim: the
/// claim the prefill side's run made is withdrawn, as for any pair
/// that formed none, and the key holds no pin.
#[test]
fn a_pair_whose_named_decode_is_shed_withdraws_the_claim_too() {
    let sides = two_sides(&[0, 5], &[0, 0]);
    let profiles = vec![least_requests_profile(), least_requests_profile()];
    let engine = pair_session_engine(profiles, Assignment::Delegate);
    let keyed = pair_request(Some(7));
    let [prefill_session, _] = side_sessions(&keyed);
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    // Two decodes stand at the places, and the number asks a third.
    let places = [0, 1];
    let decode_cx = Constraints {
        places: Some(&places[..]),
        target_worker: Some(2),
        ..Constraints::default()
    };
    let mut scratch = Scratch::new();
    let missed = engine.decide_pair(&keyed, &pool, pools, &cx, &decode_cx, &mut scratch);
    assert!(
        matches!(&missed, Decision::Shed(shed) if shed.emptied_by == TARGET_WORKER),
        "{missed:?}"
    );
    let none = Some([WorkerId(0); 2]);
    assert_eq!(engine.sessions.pins(prefill_session), none);
}

/// Three prefills and two decodes for a key at its cap on the prefill
/// side. The key was served on the first prefill, the busiest, which
/// carries the rule's cap of the key's requests. The idle prefill is of
/// pair class 7 and the other two of class 8, as the two decodes are
/// in turn: a respill places the idle prefill first, and a decode
/// profile that declines class 7 ([`declining_decode_profile`]) pairs
/// the third.
fn capped_prefill_sides(engine: &Engine, keyed: &RequestFacts<'_>) -> [Vec<Candidate>; 2] {
    let mut sides = two_sides(&[9, 0, 3], &[0, 0]);
    let [prefills, decodes] = &mut sides;
    for (row, class) in prefills.iter_mut().zip([8, 7, 8]) {
        row.pair_class = class;
    }
    for (row, class) in decodes.iter_mut().zip([7, 8]) {
        row.pair_class = class;
    }
    let [prefill_session, _] = side_sessions(keyed);
    engine
        .sessions
        .lookup(prefill_session, keyed.now_micros, &SESSIONS);
    let served = prefills[0].id;
    engine
        .sessions
        .dispatched(prefill_session, SessionVerdict::Pinned, served, 0);
    prefills[0].session_in_flight = SESSIONS.inflight_cap;
    sides
}

/// A prefill a capped pin's respill placed first and the decode side
/// declines is passed over under a cap too, and the pin's one move
/// goes with the pair. The side's run moves no pin. The pair forms on
/// the next prefill, and that one leads the key's pins where the pair
/// forms, ahead of the pin the key left and ahead of any dispatch. The
/// prefill passed over is no pin. So the key's second request, decided
/// before the first is dispatched, follows a prefill that pairs. The
/// first one's dispatch there moves nothing more. A pair that forms on
/// a pin taken as a pin moves none: the key's failover, taken while
/// the prefill that leads is not ready, stays the failover.
#[test]
fn a_respill_on_a_prefill_that_is_passed_over_moves_to_the_one_that_pairs() {
    let profiles = vec![least_requests_profile(), declining_decode_profile()];
    let engine = capped_pair_engine(profiles);
    let keyed = pair_request(Some(7));
    let [prefill_session, _] = side_sessions(&keyed);
    let mut sides = capped_prefill_sides(&engine, &keyed);
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let (left, paired) = (sides[0][0].id, sides[0][2].id);
    let first = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let first = first.pick().expect("a pair");
    let went = *first.targets.first().expect("a target");
    assert_eq!(went.id, paired);
    assert_eq!(first.session_verdict, SessionVerdict::Respill);
    let moved = Some([paired, left]);
    assert_eq!(engine.sessions.pins(prefill_session), moved);
    let second = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let second = second.pick().expect("the key's second pair");
    assert_eq!(second.targets.first().map(|target| target.id), Some(paired));
    assert_eq!(second.session_verdict, SessionVerdict::Pinned);
    // The first decision's dispatch on the prefill that paired.
    let lease = Lease {
        session: prefill_session,
        session_verdict: first.session_verdict,
        ..Lease::default()
    };
    let went = Target { pair: None, ..went };
    engine.on_dispatched(&lease, &went, Side::Prefill, 0);
    assert_eq!(engine.sessions.pins(prefill_session), moved);
    // The prefill that leads is not ready, and the pin the key left
    // is under its cap again.
    sides[0][2].health.healthy = false;
    sides[0][0].session_in_flight = 0;
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let third = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let third = third.pick().expect("the key's third pair");
    assert_eq!(third.targets.first().map(|target| target.id), Some(left));
    assert_eq!(third.session_verdict, SessionVerdict::Pinned);
    assert_eq!(engine.sessions.pins(prefill_session), moved);
}

/// A pair's decision that forms no pair moves no pin. Its prefill
/// side's respill placed a prefill, which took no request: the key's
/// pins stand as the decision read them, and the key's next request
/// meets the pin at its cap again.
#[test]
fn a_pair_that_sheds_moves_no_pin_for_its_prefill_sides_respill() {
    let profiles = vec![least_requests_profile(), declining_decode_profile()];
    let engine = capped_pair_engine(profiles);
    let keyed = pair_request(Some(7));
    let [prefill_session, _] = side_sessions(&keyed);
    let mut sides = capped_prefill_sides(&engine, &keyed);
    // Every decode is of the refused class: no prefill pairs.
    for row in sides.iter_mut().flatten() {
        row.pair_class = 7;
    }
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let declined = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    assert!(declined.pick().is_none(), "{declined:?}");
    let stands = Some([sides[0][0].id, WorkerId(0)]);
    assert_eq!(engine.sessions.pins(prefill_session), stands);
}

/// The hole a move written ahead of the pair's forming leaves. A
/// second request of the session is decided and sent inside the
/// pair's decision, between the prefill side's run and the forming.
/// It reads the pins as they stood, with no pin on the prefill the
/// side placed first, and takes that prefill by a move of its own.
/// The pair forms on the next prefill and fronts it as a respill's
/// move does. Nothing is withdrawn behind the second request: the
/// prefill it was sent to stands behind the one that paired.
#[test]
fn a_request_decided_inside_a_pairs_decision_reads_no_move_and_keeps_its_pin() {
    let beside = Arc::new(Mutex::new(Beside::default()));
    let decode = Profile {
        picker: Box::new(DecidesBeside(RefusesClass(7), Arc::clone(&beside))),
        ..declining_decode_profile()
    };
    let engine = capped_pair_engine(vec![least_requests_profile(), decode]);
    let keyed = pair_request(Some(7));
    let [prefill_session, _] = side_sessions(&keyed);
    let sides = capped_prefill_sides(&engine, &keyed);
    let [left, passed_over, paired] = [0, 1, 2].map(|at: usize| sides[0][at].id);
    let staged = (Arc::clone(&engine.sessions), prefill_session, passed_over);
    beside.lock().expect("the staged request").staged = Some(staged);
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let pick = decision.pick().expect("a pair");
    assert_eq!(pick.targets.first().map(|target| target.id), Some(paired));
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    let read = beside.lock().expect("the staged request").read;
    assert_eq!(
        read,
        Some([left, WorkerId(0)]),
        "no pin ahead of the forming"
    );
    let behind = Some([paired, passed_over]);
    assert_eq!(engine.sessions.pins(prefill_session), behind);
}

/// A sessions rule whose keys idle out: a claim made at 10 has ended by
/// 1,200.
const IDLES: SessionRule = SessionRule {
    inflight_cap: 0,
    ttl_micros: Some(1_000),
    sweep_micros: 100,
    ..SESSIONS
};

/// The table, the session, the worker and the instant of a later
/// decision that [`ClaimsBeside`] stages.
type LaterClaim = (Arc<SessionTable>, Session, WorkerId, u64);

/// [`RefusesClass`], with a later decision of the session made inside a
/// pair's decision. Where the picker declines, between the prefill
/// side's run and the pair's forming, the key has idled out and the
/// staged decision claims its worker at its own instant. It is staged
/// once.
#[derive(Debug)]
struct ClaimsBeside(RefusesClass, Arc<Mutex<Option<LaterClaim>>>);

impl Lifecycle for ClaimsBeside {}

impl Picker for ClaimsBeside {
    fn name(&self) -> &'static str {
        "claims-beside"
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
        let staged = self.1.lock().expect("the staged decision").take();
        if let Some((table, session, worker, later)) = staged {
            let seen = table.lookup(session, later, &IDLES);
            assert_eq!(seen, [WorkerId(0); 2], "the key idled out");
            assert_eq!(
                table.claim(session, seen, worker, later, &IDLES),
                Claim::Made(worker)
            );
        }
    }
}

/// A pair decided at 10 under [`IDLES`], whose decode picker stages a
/// later decision's claim of the idle prefill at 1,200
/// ([`ClaimsBeside`]). The two prefills and their decodes are of the
/// pair classes given: class 7 is declined. The engine, the two sides
/// and the request.
fn pair_with_a_later_claim(
    classes: [u32; 2],
) -> (Engine, [Vec<Candidate>; 2], RequestFacts<'static>) {
    let mut sides = two_sides(&[0, 5], &[0, 0]);
    for side in &mut sides {
        (side[0].pair_class, side[1].pair_class) = (classes[0], classes[1]);
    }
    let keyed = RequestFacts {
        now_micros: 10,
        ..pair_request(Some(7))
    };
    let [prefill_session, _] = side_sessions(&keyed);
    let staged = Arc::new(Mutex::new(None));
    let decode = Profile {
        picker: Box::new(ClaimsBeside(RefusesClass(7), Arc::clone(&staged))),
        ..declining_decode_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        sessions: Some(IDLES),
        ..pair_binding()
    };
    let profiles = vec![least_requests_profile(), decode];
    let engine = Engine::new(profiles, vec![binding], 1, Needs::default());
    let later = (
        Arc::clone(&engine.sessions),
        prefill_session,
        sides[0][0].id,
        1_200,
    );
    *staged.lock().expect("the staged decision") = Some(later);
    (engine, sides, keyed)
}

/// A pair that sheds withdraws its own claim alone. A later decision
/// claims the same prefill inside the pair's decision, behind the key's
/// idle end. The pair then forms on no prefill, and its withdrawal
/// leaves the later claim: the key's pin stands for that decision. The
/// later decision's own refusal takes it back.
#[test]
fn a_pair_that_sheds_leaves_a_later_decisions_claim_on_its_prefill() {
    let (engine, sides, keyed) = pair_with_a_later_claim([7, 7]);
    let [prefill_session, _] = side_sessions(&keyed);
    let claimed = sides[0][0].id;
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let declined = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    assert!(declined.pick().is_none(), "{declined:?}");
    let pins = || engine.sessions.pins(prefill_session);
    assert_eq!(pins(), Some([claimed, WorkerId(0)]), "the later claim");
    let none = WorkerId(0);
    engine
        .sessions
        .move_claim(prefill_session, claimed, none, 1_200);
    assert_eq!(pins(), Some([none; 2]), "its own decision's refusal");
}

/// A pair that passes over the prefill it claimed moves its own claim
/// alone. A later decision claims that prefill inside the pair's
/// decision, behind the key's idle end. The pair forms on the next
/// prefill and moves nothing: the later claim stands where it was made,
/// and the pair states the key as pinned.
#[test]
fn a_pair_that_passes_over_its_prefill_leaves_a_later_decisions_claim_there() {
    let (engine, sides, keyed) = pair_with_a_later_claim([7, 8]);
    let [prefill_session, _] = side_sessions(&keyed);
    let (claimed, paired) = (sides[0][0].id, sides[0][1].id);
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let pick = decision.pick().expect("a pair");
    assert_eq!(pick.targets.first().map(|target| target.id), Some(paired));
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    let stands = Some([claimed, WorkerId(0)]);
    assert_eq!(engine.sessions.pins(prefill_session), stands);
}
