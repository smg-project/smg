//! A pair can move or withdraw only its own prefill claim. A prefill respill moves the pin once,
//! when the pair forms, before dispatch. A respill that sheds leaves the pins in place.

use super::*;

/// Declines when the first surviving decode partner has class 7.
fn declining_decode_profile() -> Profile {
    Profile {
        name: "decode".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![],
        picker: Box::new(RefusesClass(7)),
    }
}

/// The next decision sees the claim on the paired prefill before dispatch settles it.
#[test]
fn a_claim_on_a_prefill_that_is_passed_over_moves_to_the_one_that_pairs() {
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
    let lease = Lease {
        session: prefill_session,
        session_verdict: first.session_verdict,
        ..Lease::default()
    };
    let went = Target { pair: None, ..went };
    engine.on_dispatched(&lease, &went, Side::Prefill, 0);
    assert_eq!(engine.sessions.pins(prefill_session), pinned);
}

#[test]
fn a_full_table_counts_a_declined_decode_fallback_once() {
    let mut sides = two_sides(&[0, 5], &[0, 0]);
    for side in &mut sides {
        (side[0].pair_class, side[1].pair_class) = (7, 8);
    }
    let profiles = vec![least_requests_profile(), declining_decode_profile()];
    let engine = pair_session_engine(profiles, Assignment::Delegate);
    let keyed = pair_request(Some(7));
    let pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    // Prefill takes the last slot; decode then meets a full table on both prefill targets.
    engine.sessions.one_room_left();
    let first = engine.decide_pair(&keyed, &pool, pools, &cx, &cx, &mut scratch);
    let first = first.pick().expect("a pair");
    assert_eq!(
        first.targets.first().map(|target| target.id),
        Some(sides[0][1].id)
    );
    assert_eq!(engine.sessions.turned_away(), 1);

    // When every prefill target's decode declines, the shed pair still counts each side once.
    for side in &mut sides {
        side[1].pair_class = 7;
    }
    let shed_pools = PairPools {
        prefills: &sides[0],
        decodes: &sides[1],
        ..PairPools::default()
    };
    let fresh = pair_request(Some(8));
    let declined = engine.decide_pair(&fresh, &pool, shed_pools, &cx, &cx, &mut scratch);
    assert!(declined.pick().is_none(), "{declined:?}");
    assert_eq!(engine.sessions.turned_away(), 3);
}

#[test]
fn a_pair_that_sheds_withdraws_the_claim_its_prefill_side_made() {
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
    for side in &mut sides {
        side[1].pair_class = 8;
    }
    let (places, verdicts) = pair_placed(&engine, &keyed, &sides, &mut scratch);
    assert_eq!(places, (1, 1));
    assert_eq!(verdicts.0, SessionVerdict::Claimed(sides[0][1].id));
}

/// If a commit refuses every target, release both sides in the session table before calling stages.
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

/// Naming a decode limits the attempt to one prefill.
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

/// The first pin is capped. A respill tries the idle prefill first, but `declining_decode_profile`
/// rejects its class, leaving the third prefill to pair.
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

/// Using the failover pin while the leading prefill is down must preserve pin order.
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
    let lease = Lease {
        session: prefill_session,
        session_verdict: first.session_verdict,
        ..Lease::default()
    };
    let went = Target { pair: None, ..went };
    engine.on_dispatched(&lease, &went, Side::Prefill, 0);
    assert_eq!(engine.sessions.pins(prefill_session), moved);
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

#[test]
fn a_pair_that_sheds_moves_no_pin_for_its_prefill_sides_respill() {
    let profiles = vec![least_requests_profile(), declining_decode_profile()];
    let engine = capped_pair_engine(profiles);
    let keyed = pair_request(Some(7));
    let [prefill_session, _] = side_sessions(&keyed);
    let mut sides = capped_prefill_sides(&engine, &keyed);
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

/// A dispatch during pairing can pin the skipped prefill. The pair must keep it as the second pin.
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

/// A claim at 10 µs has expired by 1,200 µs.
const IDLES: SessionRule = SessionRule {
    inflight_cap: 0,
    ttl_micros: Some(1_000),
    sweep_micros: 100,
    ..SESSIONS
};

/// The last field is the later decision's timestamp in microseconds.
type LaterClaim = (Arc<SessionTable>, Session, WorkerId, u64);

/// On the first refusal, stage the later claim after idle expiry but before the pair forms.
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

/// The later decision claims the same idle prefill, so only the timestamp distinguishes the claims.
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
