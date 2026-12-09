//! A draw that claims a session's key: a claim lost to another request, the
//! claim's date, and the room a shed gives back.

use super::*;

/// A claim another request of the session took between a draw's read of
/// the key and its own claim, as `decide_claimed` settles it: the
/// claimed worker leads the draw's own turn, a worker of that turn at
/// the rule's cap is dropped behind it, and with the claimed worker at
/// the cap the draw answers nothing, so the whole decision hands the
/// key on.
#[cfg(feature = "in-process")]
#[test]
fn a_draw_that_loses_its_claim_leads_with_the_claimed_worker_or_answers_nothing() {
    let rule = SessionRule {
        inflight_cap: 1,
        ..SESSIONS
    };
    let fixed = pool_of(20, |_| false);
    let other = fixed[12].id;
    // The key's requests in flight on the claimed worker, a worker of
    // the turn at the cap, and the places the draw hands out.
    let cases = [
        (0, None, Some(vec![12, 3, 4, 5])),
        (0, Some(5), Some(vec![12, 3, 4])),
        (1, None, None),
    ];
    for (in_flight, capped, placed) in cases {
        let engine = session_engine_of(round_robin_profile(), rule);
        let word = AtomicU64::new(3);
        let pool = PoolFacts {
            word: Some(&word),
            ..PoolFacts::default()
        };
        let facts = RequestFacts {
            session_key: Identity::hashed(41),
            ..request(0)
        };
        let key = facts.session();
        let drawn = engine.drawn_for(&facts, &pool, fixed.len());
        let mut rows = vec![Candidate::default(); fixed.len()];
        let mut asked = 0;
        // The other request claims behind this one's read of the key:
        // at the second row the draw asks about.
        let mut write = |head: &Candidate, row: &mut Candidate| {
            *row = *head;
            if head.id == other {
                row.session_in_flight = in_flight;
            }
            if Some(head.position) == capped {
                row.session_in_flight = 1;
            }
            asked += 1;
            if asked == 2 {
                let claim = engine
                    .sessions
                    .claim(key, [WorkerId(0); 2], other, 0, &rule);
                assert_eq!(claim, Claim::Made(other));
            }
        };
        let decision = engine.decide_claimed(
            drawn.expect("a draw that claims"),
            &facts,
            &pool,
            &fixed,
            &mut rows,
            &mut write,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert_eq!(decision.as_ref().map(positions), placed);
        if let Some(Decision::Pick(pick)) = &decision {
            assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        }
    }
}

/// A draw that claims dates its claim by its decision's instant, as the
/// whole decision does. The refusal of a lease issued at another instant
/// leaves the claim, and the refusal of the decision's own lease takes it
/// back.
#[cfg(feature = "in-process")]
#[test]
fn a_draw_that_claims_dates_its_claim_by_its_decisions_instant() {
    let engine = session_engine_of(round_robin_profile(), SESSIONS);
    let fixed = pool_of(20, |_| false);
    let word = AtomicU64::new(3);
    let pool = PoolFacts {
        word: Some(&word),
        ..PoolFacts::default()
    };
    let facts = RequestFacts {
        session_key: Identity::hashed(41),
        now_micros: 500,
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
    let pick = decision.as_ref().and_then(Decision::pick).expect("a pick");
    let claimed = pick.targets.first().expect("a target").id;
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(claimed));
    let pins = || engine.sessions().pins(facts.session());
    let lease = |issued_micros: u64| Lease {
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros,
        ..Lease::default()
    };
    engine.on_released(&lease(501), ReleaseReason::CommitFailed);
    assert_eq!(pins(), Some([claimed, WorkerId(0)]), "another instant");
    engine.on_released(&lease(500), ReleaseReason::CommitFailed);
    assert_eq!(pins(), None, "its own lease");
}

/// The give-back behind a draw that claims and sheds: under a rule without
/// a TTL the key keeps no row, as behind the whole decision that names no
/// worker, and under a TTL the row stays to its end. The engine hands a
/// host that keeps [`Engine::new`]'s word no draw that claims and sheds, so
/// such a host reaches this give-back by none. For such a host a draw that
/// claims is the stock rotation's ([`Engine::drawn_for`]), asked behind a
/// turn's row that the filters kept: the rotation or the whole pass behind
/// it names a worker. So the case makes the draw itself, for a picker that
/// takes no turn and declines a pool whose first survivor is of the
/// refused pair class.
#[cfg(feature = "in-process")]
#[test]
fn a_draw_that_claims_and_sheds_gives_its_keys_room_back_under_no_ttl() {
    let ttl = SessionRule {
        ttl_micros: Some(1_000),
        sweep_micros: 100,
        ..SESSIONS
    };
    for (rule, held, site) in [(SESSIONS, 0, "no TTL"), (ttl, 1, "a TTL")] {
        let profile = Profile {
            picker: Box::new(RefusesClass(7)),
            ..round_robin_profile()
        };
        let engine = session_engine_of(profile, rule);
        // Every row is ready, the turn's row among them. The pool's first
        // row is of the class the picker declines.
        let mut fixed = pool_of(20, |_| false);
        fixed[0].pair_class = 7;
        let word = AtomicU64::new(3);
        let pool = PoolFacts {
            word: Some(&word),
            ..PoolFacts::default()
        };
        let facts = RequestFacts {
            session_key: Identity::hashed(41),
            now_micros: 500,
            ..request(0)
        };
        // The engine answers no draw for this picker.
        let none = engine.drawn_for(&facts, &pool, fixed.len());
        assert!(none.is_none(), "{site}");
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
            &fixed,
            &mut rows,
            &mut |head: &Candidate, row: &mut Candidate| *row = *head,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let shed = decision.expect("the draw decides");
        assert_eq!(
            shed_of(&shed),
            Some((ShedReason::PolicyDeclined, "refuses-class")),
            "{site}"
        );
        assert_eq!(engine.sessions().len(), held, "{site}");
    }
}
