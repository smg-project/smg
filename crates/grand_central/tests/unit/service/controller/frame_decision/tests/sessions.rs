//! Under a sessions rule, each side's lease keeps its own verdict. A chosen decode can hold
//! a claim without carrying a request. At filing the prefill counts its frame's key if present.
//! The worker a call picks counts the call's key at issue, even after a keyless first frame.

use super::*;
use crate::{document::spec::SpecError, service::controller::Controller};

/// Each side settles its own claim. Dispatch to another decode leaves the prefill claim intact.
#[test]
fn a_served_pairs_decode_dispatch_elsewhere_withdraws_the_decode_sides_own_claim() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let leased = |n: u8| {
        let frame = keyed(at_prefill(n, WireModes::NONE, None), 7);
        let (decision, prefill, decode) = leased_pair(&store, &objects, frame, now);
        let decode = decode.expect("issued with its prefill");
        (pairs_of(&decision), prefill, decode)
    };
    let (chosen, prefill, decode) = leased(1);
    assert!(chosen.len() > 1 && chosen[0].1 != chosen[1].1, "{chosen:?}");
    let (first, second) = (chosen[0].1, chosen[1].1);
    let pins = || [prefill.session, decode.session].map(|session| pins_of(&store, session));
    let alone = |id| Some([id, WorkerId(0)]);
    assert_eq!(pins(), [alone(p), alone(first)], "a claim a side");
    let hand = open(&store, GATEWAY);
    let elsewhere = sent(&prefill, proto::Side::Decode, 1);
    lifecycle::dispatched(&store, &hand, &elsewhere, now).expect("the frame reads");
    assert_eq!(pins(), [alone(p), alone(second)], "the decode's claim left");
    let claims = (prefill.session_verdict, decode.session_verdict);
    let own = (SessionVerdict::Claimed(p), SessionVerdict::Claimed(first));
    assert_eq!(claims, own, "each side's lease states its own claim");
    let (next, prefill, decode) = leased(2);
    assert_eq!(next, [(p, second)]);
    let followed = (prefill.session_verdict, decode.session_verdict);
    assert_eq!(followed, (SessionVerdict::Pinned, SessionVerdict::Pinned));
}

/// Here the call follows a claim as a pin. Undo restores the chosen side's original verdict.
#[test]
fn a_served_decode_calls_side_keeps_the_calls_own_session_verdict() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let mut frame = keyed(at_prefill(1, WireModes::NONE, None), 7);
    frame.decode_later = true;
    let (decision, prefill, decode) = leased_pair(&store, &objects, frame, now);
    assert_eq!(decode, None, "the decode side stands chosen");
    let first = pairs_of(&decision)[0].1;
    let on_file = || {
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let side = sides.decode.expect("a pair's lease");
        (side.state, side.session_verdict)
    };
    let claimed = (LeaseState::Chosen, SessionVerdict::Claimed(first));
    assert_eq!(on_file(), claimed);
    let hand = open(&store, GATEWAY);
    let own = sent(&prefill, proto::Side::Prefill, 0);
    lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
    let call = keyed(at_call(2, prefill.id, WireModes::NONE, None), 7);
    let (again, issued) = leased_call(&store, &objects, call, now);
    assert_eq!(pairs_of(&again), [(p, first)], "the call follows the claim");
    let (side, issue) = issued.expect("a pick's issue");
    assert_eq!(side.session_verdict, SessionVerdict::Pinned);
    assert_eq!(on_file(), (LeaseState::ISSUED, SessionVerdict::Pinned));
    assert!(store.unissue_decode(GATEWAY, prefill.id, issue, ReleaseReason::Abandoned));
    assert_eq!(on_file(), claimed);
}

/// A chosen decode has no issue for stages to undo. If all targets fail at commit, releasing
/// the pair or just the decode withdraws its claim. `ClientGone` preserves both claims.
#[test]
fn a_served_refused_pair_keeps_no_claim_on_a_decode_that_stood_chosen() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let later = |n: u8, key: u64| {
        let mut frame = keyed(at_prefill(n, WireModes::NONE, None), key);
        frame.decode_later = true;
        let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let decode = sides.decode.expect("a pair's lease");
        (pairs_of(&decision), prefill, decode)
    };
    let (chosen, prefill, decode) = later(1, 7);
    assert_eq!(decode.state, LeaseState::Chosen);
    let pins = |keys: [Session; 2]| keys.map(|session| pins_of(&store, session));
    let alone = |id| Some([id, WorkerId(0)]);
    let none = Some([WorkerId(0); 2]);
    let keys = [prefill.session, decode.session];
    assert_eq!(pins(keys), [alone(p), alone(chosen[0].1)], "a claim a side");
    let hand = open(&store, GATEWAY);
    let release = |lease: &Lease, side: proto::Side, reason: proto::released::Reason| {
        let word = proto::Released {
            what: Some(proto::released::What::LeaseId(lease.id.0)),
            reason: reason.into(),
            side: side.into(),
        };
        lifecycle::released(&store, &hand, &word).expect("the frame reads");
    };
    let whole = proto::Side::Unspecified;
    let refused = proto::released::Reason::CommitFailed;
    release(&prefill, whole, refused);
    assert_eq!(pins(keys), [none; 2], "neither claim stays");
    let (next, again, decode) = later(2, 7);
    assert_eq!(next.len(), 2, "{next:?}");
    assert!(matches!(decode.session_verdict, SessionVerdict::Claimed(_)));
    release(&again, whole, proto::released::Reason::ClientGone);
    assert_eq!(pins(keys), [alone(p), alone(next[0].1)]);
    let (other, prefill, decode) = later(3, 8);
    let keys = [prefill.session, decode.session];
    assert_eq!(pins(keys), [alone(p), alone(other[0].1)], "a claim a side");
    release(&prefill, proto::Side::Decode, refused);
    assert_eq!(pins(keys), [alone(p), none], "the decode's claim goes");
    release(&prefill, whole, refused);
    assert_eq!(pins(keys), [none; 2]);
}

/// No host used a late decision, so even a chosen decode loses its claim. Abandonment keeps both.
#[test]
fn a_served_pair_released_as_a_late_decision_keeps_no_claim_on_either_side() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let alone = |id| Some([id, WorkerId(0)]);
    let none = Some([WorkerId(0); 2]);
    let late = proto::released::Reason::LateDecision;
    let pairs = [
        (1, 7, false, late, false),
        (2, 8, true, late, false),
        (3, 9, false, proto::released::Reason::Abandoned, true),
    ];
    for (n, key, later, reason, stay) in pairs {
        let mut frame = keyed(at_prefill(n, WireModes::NONE, None), key);
        frame.decode_later = later;
        let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let decode = sides.decode.expect("a pair's lease");
        let filed = if later {
            LeaseState::Chosen
        } else {
            LeaseState::ISSUED
        };
        assert_eq!(decode.state, filed, "pair {n}: its decode side");
        let pins = || [prefill.session, decode.session].map(|session| pins_of(&store, session));
        let claimed = [alone(p), alone(pairs_of(&decision)[0].1)];
        assert_eq!(pins(), claimed, "pair {n}: a claim a side");
        let word = proto::Released {
            what: Some(proto::released::What::LeaseId(prefill.id.0)),
            reason: reason.into(),
            side: proto::Side::Unspecified.into(),
        };
        lifecycle::released(&store, &hand, &word).expect("the frame reads");
        let left = if stay { claimed } else { [none; 2] };
        assert_eq!(pins(), left, "pair {n}: {reason:?}");
    }
}

/// If the call follows the original claim, a commit failure release for the pair or decode
/// ends the chosen side along with its replacement. Dispatch confirmed the prefill pin.
#[test]
fn a_served_refused_pair_keeps_no_claim_behind_a_decode_call() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let alone = |id| Some([id, WorkerId(0)]);
    let none = Some([WorkerId(0); 2]);
    let refused = |lease: &Lease, side: proto::Side| {
        let word = proto::Released {
            what: Some(proto::released::What::LeaseId(lease.id.0)),
            reason: proto::released::Reason::CommitFailed.into(),
            side: side.into(),
        };
        lifecycle::released(&store, &hand, &word).expect("the frame reads");
    };
    for (n, key, decode_first) in [(1, 7, false), (3, 8, true)] {
        let mut frame = keyed(at_prefill(n, WireModes::NONE, None), key);
        frame.decode_later = true;
        let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
        let first = pairs_of(&decision)[0].1;
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let decode = sides.decode.expect("a pair's lease");
        let pins = || [prefill.session, decode.session].map(|session| pins_of(&store, session));
        let own = sent(&prefill, proto::Side::Prefill, 0);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
        let call = keyed(at_call(n + 1, prefill.id, WireModes::NONE, None), key);
        let (_, issued) = leased_call(&store, &objects, call, now);
        let (side, _) = issued.expect("a pick's issue");
        assert_eq!(side.session_verdict, SessionVerdict::Pinned);
        assert_eq!(
            pins(),
            [alone(p), alone(first)],
            "the call follows the claim"
        );
        // Releasing a side outside this lease ends neither side and withdraws no claim.
        for other in [proto::Side::Single, proto::Side::Encode] {
            refused(&prefill, other);
            assert_eq!(
                pins(),
                [alone(p), alone(first)],
                "a release of another side leaves the claim"
            );
        }
        if decode_first {
            refused(&prefill, proto::Side::Decode);
            assert_eq!(
                pins(),
                [alone(p), none],
                "the claim goes at the decode's word"
            );
        }
        refused(&prefill, proto::Side::Unspecified);
        assert_eq!(pins(), [alone(p), none], "the first decision's claim goes");
    }
}

#[test]
fn a_served_pairs_late_refusal_leaves_a_newer_pairs_claims() {
    told_late_under(proto::released::Reason::CommitFailed);
}

#[test]
fn a_served_pairs_late_decision_told_late_leaves_a_newer_pairs_claims() {
    told_late_under(proto::released::Reason::LateDecision);
}

/// The worker and lease issue time distinguish these claims. Reusing both workers must not
/// let an older release withdraw the newer pair's claims.
fn told_late_under(reason: proto::released::Reason) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let idle = ruled_pair_plan_with(|rule| (rule.ttl_s, rule.sweep_s) = (1, 1));
    store.apply(idle).expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let alone = |id| Some([id, WorkerId(0)]);
    let claimed = (SessionVerdict::Claimed(p), SessionVerdict::Claimed(d));
    let pinned = (SessionVerdict::Pinned, SessionVerdict::Pinned);
    let mut frame = keyed(at_prefill(1, WireModes::NONE, None), 7);
    frame.decode_later = true;
    let (_, first, _) = leased_pair(&store, &objects, frame, now);
    let sides = MemoryStore::sides(&store, GATEWAY, first.id).expect("on file");
    let chosen = sides.decode.expect("a pair's lease");
    assert_eq!((first.session_verdict, chosen.session_verdict), claimed);
    let pins = || [first.session, chosen.session].map(|session| pins_of(&store, session));
    assert_eq!(pins(), [alone(p), alone(d)], "a claim a side");
    let own = sent(&first, proto::Side::Prefill, 0);
    lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
    // Let both keys expire while the old lease lives. Keep the new pair undispatched.
    let later = now + Duration::from_secs(3);
    let newer = keyed(at_prefill(2, WireModes::NONE, None), 7);
    let (_, prefill, decode) = leased_pair(&store, &objects, newer, later);
    let decode = decode.expect("issued with its prefill");
    assert_eq!((prefill.session_verdict, decode.session_verdict), claimed);
    // The older pair's call follows the newer claim.
    let call = keyed(at_call(3, first.id, WireModes::NONE, None), 7);
    let (_, issued) = leased_call(&store, &objects, call, later);
    let (side, _) = issued.expect("a pick's issue");
    assert_eq!(side.session_verdict, SessionVerdict::Pinned);
    let word = proto::Released {
        what: Some(proto::released::What::LeaseId(first.id.0)),
        reason: reason.into(),
        side: proto::Side::Unspecified.into(),
    };
    lifecycle::released(&store, &hand, &word).expect("the frame reads");
    assert_eq!(
        pins(),
        [alone(p), alone(d)],
        "the newer pair's claims stand"
    );
    let other = side_member(&store, &objects, "d1", Role::Decode, None);
    let third = keyed(at_prefill(4, WireModes::NONE, None), 7);
    let (decision, prefill, decode) = leased_pair(&store, &objects, third, later);
    assert_eq!(pairs_of(&decision), [(p, d)], "no pair on {other:?}");
    let decode = decode.expect("issued with its prefill");
    assert_eq!((prefill.session_verdict, decode.session_verdict), pinned);
}

/// The call dates its new claim by the pair's lease, so refusal can withdraw it even though
/// the veto forced a new choice three seconds later.
#[test]
fn a_served_decode_calls_claim_leaves_at_its_own_release() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let mut frame = keyed(at_prefill(1, WireModes::NONE, None), 7);
    frame.decode_later = true;
    let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
    let chosen = pairs_of(&decision);
    assert!(chosen.len() > 1 && chosen[0].1 != chosen[1].1, "{chosen:?}");
    let (first, second) = (chosen[0].1, chosen[1].1);
    let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
    let decode = sides.decode.expect("a pair's lease");
    let pins = || pins_of(&store, decode.session);
    assert_eq!(pins(), Some([first, WorkerId(0)]), "the first claim");
    let own = sent(&prefill, proto::Side::Prefill, 0);
    lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
    let later = now + Duration::from_secs(3);
    store.gateway_veto(GATEWAY, first, Some(later + Duration::from_secs(60)));
    let call = keyed(at_call(2, prefill.id, WireModes::NONE, None), 7);
    let (again, issued) = leased_call(&store, &objects, call, later);
    assert_eq!(pairs_of(&again), [(p, second)], "the other decode");
    let (side, _) = issued.expect("a pick's issue");
    assert_eq!(side.session_verdict, SessionVerdict::Claimed(second));
    assert_eq!(pins(), Some([first, second]), "the call's claim");
    let word = proto::Released {
        what: Some(proto::released::What::LeaseId(prefill.id.0)),
        reason: proto::released::Reason::CommitFailed.into(),
        side: proto::Side::Unspecified.into(),
    };
    lifecycle::released(&store, &hand, &word).expect("the frame reads");
    assert_eq!(pins(), Some([first, WorkerId(0)]), "the call's claim left");
}

/// As in the classic router, a keyed pair issued together counts its key on both workers.
/// `MinGroup` places new keys on workers with the fewest keys in flight on each side.
#[test]
fn a_served_pairs_keyed_lease_counts_its_key_on_each_sides_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan_of(Assignment::MinGroup))
        .expect("above the unbound start");
    let [p0, p1] =
        ["p0", "p1"].map(|name| side_member(&store, &objects, name, Role::Prefill, None));
    let [d0, d1] = ["d0", "d1"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let keys = || keys_on(&objects, ["p0", "p1", "d0", "d1"]);
    let made = |pairs: &[(WorkerId, WorkerId)]| {
        let carried = |id| {
            let carrying = pairs.iter().filter(|pair| pair.0 == id || pair.1 == id);
            carrying.count()
        };
        [p0, p1, d0, d1].map(carried)
    };
    let leased = |n: u8, key: Option<u64>| {
        let frame = at_prefill(n, WireModes::NONE, None);
        let frame = match key {
            Some(key) => keyed(frame, key),
            None => frame,
        };
        let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
        (pairs_of(&decision)[0], prefill.id)
    };
    let released = |lease: LeaseId| {
        let gone = ReleaseReason::ClientGone;
        assert!(MemoryStore::released(&store, GATEWAY, lease, None, gone));
    };
    let (_, keyless) = leased(1, None);
    assert_eq!(keys(), [0; 4], "a pair with no key counts for none");
    released(keyless);
    let (first, held) = leased(2, Some(7));
    assert_eq!(keys(), made(&[first]), "a key on each side's worker");
    let (second, _) = leased(3, Some(8));
    let apart = second.0 != first.0 && second.1 != first.1;
    assert!(apart, "{first:?} {second:?}");
    assert_eq!(keys(), [1; 4]);
    released(held);
    assert_eq!(keys(), made(&[second]), "the released pair's key left");
    let (third, _) = leased(4, Some(9));
    assert_eq!(third, first);
}

/// Leases count in-flight requests per worker under each side's session. At the cap, respill
/// moves the pins at decision time so the next pair can follow them before dispatch.
#[test]
fn a_served_pair_hands_each_sides_key_on_at_its_rules_cap() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    // `MinLoad` favors the worker with fewer requests when the key reaches its cap here.
    store
        .apply(ruled_pair_plan_under(Assignment::MinLoad, 2))
        .expect("above the unbound start");
    for (role, names) in [(Role::Prefill, ["p0", "p1"]), (Role::Decode, ["d0", "d1"])] {
        for name in names {
            side_member(&store, &objects, name, role, None);
        }
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let leased = |n: u8| {
        let frame = keyed(at_prefill(n, WireModes::NONE, None), 7);
        let (decision, prefill, decode) = leased_pair(&store, &objects, frame, now);
        let decode = decode.expect("issued with its prefill");
        let verdicts = (prefill.session_verdict, decode.session_verdict);
        (pairs_of(&decision)[0], verdicts, prefill, decode)
    };
    let (first, claims, prefill, _) = leased(1);
    let claimed = (
        SessionVerdict::Claimed(first.0),
        SessionVerdict::Claimed(first.1),
    );
    assert_eq!(claims, claimed);
    let hand = open(&store, GATEWAY);
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        let own = sent(&prefill, side, 0);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
    }
    let pinned = (SessionVerdict::Pinned, SessionVerdict::Pinned);
    let (second, stays, ..) = leased(2);
    assert_eq!((second, stays), (first, pinned));
    let (third, respills, prefill, decode) = leased(3);
    assert!(
        third.0 != first.0 && third.1 != first.1,
        "{first:?} {third:?}"
    );
    assert_eq!(respills, (SessionVerdict::Respill, SessionVerdict::Respill));
    let pins = [prefill.session, decode.session].map(|session| pins_of(&store, session));
    let moved = [Some([third.0, first.0]), Some([third.1, first.1])];
    assert_eq!(
        pins, moved,
        "each side's pin, moved where the pair is decided"
    );
    let (fourth, follows, ..) = leased(4);
    assert_eq!((fourth, follows), (third, pinned));
}

/// The call's decision step issues no lease. Its cap check must use the decode session the
/// filed leases count. A respill moves the pin at decision time here too.
#[test]
fn a_served_decode_call_hands_its_sides_key_on_at_its_rules_cap() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan_under(Assignment::MinLoad, 2))
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let decodes = ["d0", "d1"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let leased = |n: u8, later: bool| {
        let mut frame = keyed(at_prefill(n, WireModes::NONE, None), 7);
        frame.decode_later = later;
        let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
        (pairs_of(&decision)[0], prefill)
    };
    let (first, whole) = leased(1, false);
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        let own = sent(&whole, side, 0);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
    }
    let (second, held) = leased(2, true);
    assert_eq!(second, first);
    let own = sent(&held, proto::Side::Prefill, 0);
    lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
    // Only pairs one and three count toward the decode cap when pair two calls.
    let (third, _) = leased(3, false);
    assert_eq!(third, first);
    let call = keyed(at_call(4, held.id, WireModes::NONE, None), 7);
    let (again, issued) = leased_call(&store, &objects, call, now);
    let other = if first.1 == decodes[0] {
        decodes[1]
    } else {
        decodes[0]
    };
    assert_eq!(pairs_of(&again), [(p, other)], "the call is placed again");
    let (side, _) = issued.expect("a pick's issue");
    assert_eq!(side.session_verdict, SessionVerdict::Respill);
    let moved = Some([other, first.1]);
    assert_eq!(pins_of(&store, side.session), moved);
}

/// Undoing the decode issue must leave the prefill count intact.
#[test]
fn a_served_pairs_later_decode_counts_its_key_from_its_calls_issue() {
    for first_key in [Some(7), None] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(ruled_pair_plan())
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, None);
        let decodes =
            ["d0", "d1"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let keys = || keys_on(&objects, ["p0", "d0", "d1"]);
        let frame = at_prefill(1, WireModes::NONE, None);
        let mut frame = match first_key {
            Some(key) => keyed(frame, key),
            None => frame,
        };
        frame.decode_later = true;
        let (decision, prefill, decode) = leased_pair(&store, &objects, frame, now);
        let held = usize::from(first_key.is_some());
        assert_eq!((decode, keys()), (None, [held, 0, 0]), "a chosen side");
        let hand = open(&store, GATEWAY);
        let own = sent(&prefill, proto::Side::Prefill, 0);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
        let first = pairs_of(&decision)[0].1;
        stand(&objects, &store, first, WorkerStatus::NotReady);
        let call = keyed(at_call(2, prefill.id, WireModes::NONE, None), 7);
        let (again, issued) = leased_call(&store, &objects, call, now);
        let other = if first == decodes[0] { 1 } else { 0 };
        assert_eq!(pairs_of(&again), [(p, decodes[other])], "it picks again");
        let (_, issue) = issued.expect("a pick's issue");
        let mut counted = [held, 0, 0];
        counted[1 + other] = 1;
        assert_eq!(keys(), counted, "the call's issue, on the decode it picked");
        assert!(store.unissue_decode(GATEWAY, prefill.id, issue, ReleaseReason::Abandoned));
        assert_eq!(keys(), [held, 0, 0], "the issue taken back");
    }
}

/// With no cap, each side draws among healthy workers for a new key. Its first claim guides
/// later requests on that side.
fn ruled_pair_plan() -> AppliedSpec {
    ruled_pair_plan_of(Assignment::Delegate)
}

fn ruled_pair_plan_of(assignment: Assignment) -> AppliedSpec {
    ruled_pair_plan_under(assignment, u16::MAX)
}

/// [`ruled_pair_plan_of`] under the in-flight cap `cap`, 65535 for none.
fn ruled_pair_plan_under(assignment: Assignment, cap: u16) -> AppliedSpec {
    ruled_pair_plan_with(|rule| (rule.assignment, rule.inflight_cap) = (assignment, cap))
}

fn ruled_pair_plan_with(set: impl FnOnce(&mut SessionsSpec)) -> AppliedSpec {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "view": { "headers": ["x-session-id"] },
      "profiles": {
        "prefills": { "filter": ["healthy"], "pick": "random" },
        "decodes": { "filter": ["healthy"], "pick": "random" }
      },
      "sessions": { "sticky": { "sticky_header": "x-session-id", "inflight_cap": 65535 } },
      "bindings": [
        { "plan": "pd-pair",
          "profile": { "prefill": "prefills", "decode": "decodes" },
          "sessions": "sticky" },
        { "profile": "prefills" }
      ]
    }"#;
    let mut document: PolicySpec =
        serde_json::from_str(document).expect("a document of this build");
    let rule = document.rule_mut(0);
    set(rule.expect("the pair's rule"));
    staged(&document, &StageRegistry::builtin())
}

/// Dispatch to a newly claimed decode withdraws this pair's original claim. If the call
/// follows an older pin instead, it makes no claim and dispatch leaves both pins intact.
#[test]
fn a_served_decode_call_on_another_decode_takes_the_keys_pin_with_it() {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Ends {
        Refused,
        DecodeReleasedFirst,
        DecodeDispatched,
    }
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let alone = |id| Some([id, WorkerId(0)]);
    let refused = |lease: &Lease, side: proto::Side| {
        let word = proto::Released {
            what: Some(proto::released::What::LeaseId(lease.id.0)),
            reason: proto::released::Reason::CommitFailed.into(),
            side: side.into(),
        };
        lifecycle::released(&store, &hand, &word).expect("the frame reads");
    };
    // `taken` selects the prefill target. Even the second target must leave decode pins alone.
    let pairs = [
        (1, 7, 0, Ends::Refused, false),
        (3, 8, 0, Ends::DecodeReleasedFirst, false),
        (5, 9, 0, Ends::DecodeDispatched, true),
        (9, 10, 0, Ends::DecodeDispatched, false),
        (11, 11, 1, Ends::DecodeDispatched, false),
    ];
    for (n, key, taken, ends, older) in pairs {
        // Make the older pin unavailable for the initial pick but available for the call.
        let older = older.then(|| {
            let frame = keyed(at_prefill(n + 2, WireModes::NONE, None), key);
            let (decision, earlier, _) = leased_pair(&store, &objects, frame, now);
            for side in [proto::Side::Prefill, proto::Side::Decode] {
                let word = sent(&earlier, side, 0);
                lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
            }
            let pinned = pairs_of(&decision)[0].1;
            stand(&objects, &store, pinned, WorkerStatus::NotReady);
            pinned
        });
        let mut frame = keyed(at_prefill(n, WireModes::NONE, None), key);
        frame.decode_later = true;
        let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
        let first = pairs_of(&decision)[0].1;
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let chosen = sides.decode.expect("a pair's lease").session;
        let pins = || [prefill.session, chosen].map(|session| pins_of(&store, session));
        let own = sent(&prefill, proto::Side::Prefill, taken);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
        let held = older.map_or_else(|| alone(first), |pinned| Some([pinned, first]));
        assert_eq!(pins(), [alone(p), held], "pair {n}: the first claim");
        stand(&objects, &store, first, WorkerStatus::NotReady);
        if let Some(pinned) = older {
            stand(&objects, &store, pinned, WorkerStatus::Ready);
        }
        let call = keyed(at_call(n + 1, prefill.id, WireModes::NONE, None), key);
        let (again, issued) = leased_call(&store, &objects, call, now);
        let other = pairs_of(&again)[0].1;
        assert_ne!(other, first, "pair {n}: the call names the other decode");
        let (side, _) = issued.expect("a pick's issue");
        let (verdict, called) = match older {
            Some(_) => (SessionVerdict::Pinned, held),
            None => (SessionVerdict::Claimed(other), Some([first, other])),
        };
        assert_eq!(side.session_verdict, verdict, "pair {n}: the verdict");
        assert_eq!(
            pins_of(&store, side.session),
            called,
            "pair {n}: the call's claim"
        );
        assert_eq!(
            pins(),
            [alone(p), called],
            "pair {n}: behind the call's issue"
        );
        let left = match ends {
            Ends::Refused | Ends::DecodeReleasedFirst => {
                // Either path withdraws the call's claim and leaves the first. A decode-side
                // release withdraws it at that release.
                if ends == Ends::DecodeReleasedFirst {
                    refused(&prefill, proto::Side::Decode);
                    assert_eq!(
                        pins(),
                        [alone(p), alone(first)],
                        "pair {n}: the decode released"
                    );
                }
                refused(&prefill, proto::Side::Unspecified);
                alone(first)
            }
            Ends::DecodeDispatched => {
                let to = sent(&prefill, proto::Side::Decode, 0);
                lifecycle::dispatched(&store, &hand, &to, now).expect("the frame reads");
                assert_eq!(store.lifecycle_faults(), 0, "pair {n}: no fault");
                older.map_or_else(|| alone(other), |_| held)
            }
        };
        assert_eq!(pins(), [alone(p), left], "pair {n}: at the end");
        stand(&objects, &store, first, WorkerStatus::Ready);
        assert_eq!(pins(), [alone(p), left], "pair {n}: the first decode ready");
    }
}

/// Failed commits and late decisions withdraw the call's claim immediately. Abandonment leaves
/// both pins until the pair's next event.
#[test]
fn a_served_decode_call_taken_back_takes_the_keys_pin_with_it_to_its_first_decode() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_pair_plan())
        .expect("above the unbound start");
    side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let alone = |id| Some([id, WorkerId(0)]);
    // `second` gives the original decode's readiness at a retry, or `None` for no retry.
    let pairs = [
        (1, 7, ReleaseReason::CommitFailed, None, "commit failed"),
        (3, 8, ReleaseReason::Abandoned, None, "abandoned"),
        (5, 9, ReleaseReason::LateDecision, None, "late decision"),
        (7, 10, ReleaseReason::Abandoned, Some(false), "called again"),
        (
            10,
            11,
            ReleaseReason::Abandoned,
            Some(true),
            "called again, ready",
        ),
    ];
    for (n, key, reason, second, name) in pairs {
        let mut frame = keyed(at_prefill(n, WireModes::NONE, None), key);
        frame.decode_later = true;
        let (decision, prefill, _) = leased_pair(&store, &objects, frame, now);
        let first = pairs_of(&decision)[0].1;
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let chosen = sides.decode.expect("a pair's lease").session;
        let own = sent(&prefill, proto::Side::Prefill, 0);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
        stand(&objects, &store, first, WorkerStatus::NotReady);
        let call = keyed(at_call(n + 1, prefill.id, WireModes::NONE, None), key);
        let (again, _) = leased_call(&store, &objects, call, now);
        let other = pairs_of(&again)[0].1;
        assert_ne!(other, first, "{name}: the other decode");
        assert!(
            store.take_back_decode(GATEWAY, prefill.id, reason),
            "{name}: the call's issue is taken back"
        );
        let taken = matches!(
            reason,
            ReleaseReason::CommitFailed | ReleaseReason::LateDecision
        );
        let behind = if taken {
            alone(first)
        } else {
            Some([first, other])
        };
        assert_eq!(pins_of(&store, chosen), behind, "{name}: taken back");
        // A retry after abandonment follows a pin without making a claim.
        let second = second.map(|ready| {
            if ready {
                stand(&objects, &store, first, WorkerStatus::Ready);
            }
            let call = keyed(at_call(n + 2, prefill.id, WireModes::NONE, None), key);
            let (again, issued) = leased_call(&store, &objects, call, now);
            let (side, _) = issued.expect("a pick's issue");
            let verdict = side.session_verdict;
            assert_eq!(verdict, SessionVerdict::Pinned, "{name}: a pin followed");
            let decode = pairs_of(&again)[0].1;
            assert_eq!(decode, if ready { first } else { other }, "{name}: the pin");
            assert_eq!(pins_of(&store, chosen), behind, "{name}: called again");
            decode
        });
        // Without a retry, dispatch keeps only the original pin. Dispatch to the abandoned call's
        // decode keeps only its pin because that lease claimed it. A retry to the original made
        // no claim there, so its dispatch leaves both pins.
        let to = sent(&prefill, proto::Side::Decode, 0);
        lifecycle::dispatched(&store, &hand, &to, now).expect("the frame reads");
        let left = match second {
            None => alone(first),
            Some(decode) if decode == other => alone(other),
            Some(_) => Some([first, other]),
        };
        assert_eq!(pins_of(&store, chosen), left, "{name}: dispatched");
        stand(&objects, &store, first, WorkerStatus::Ready);
    }
}

/// After idle expiry, the second request owns a fresh claim on the same decode. The older
/// pair's dispatch can replace only its own claim, so the newer claim stays first.
#[test]
fn a_served_decode_call_leaves_the_claim_of_a_later_request_of_its_key() {
    for dispatched in [true, false] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let idle = ruled_pair_plan_with(|rule| (rule.ttl_s, rule.sweep_s) = (1, 1));
        store.apply(idle).expect("above the unbound start");
        side_member(&store, &objects, "p0", Role::Prefill, None);
        let d0 = side_member(&store, &objects, "d0", Role::Decode, None);
        let d1 = side_member(&store, &objects, "d1", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let later = now + Duration::from_secs(3);
        let hand = open(&store, GATEWAY);
        let alone = |id| Some([id, WorkerId(0)]);
        let pair = |n: u8, at: Instant| {
            let mut frame = keyed(at_prefill(n, WireModes::NONE, None), 7);
            frame.decode_later = true;
            let (_, prefill, _) = leased_pair(&store, &objects, frame, at);
            let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
            (prefill, sides.decode.expect("a pair's lease").session)
        };
        stand(&objects, &store, d1, WorkerStatus::NotReady);
        let (first, key) = pair(1, now);
        let own = sent(&first, proto::Side::Prefill, 0);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
        assert_eq!(pins_of(&store, key), alone(d0), "the first claim");
        let (second, again) = pair(3, later);
        assert_eq!(again, key, "one key");
        assert_eq!(pins_of(&store, key), alone(d0), "the second claim");
        stand(&objects, &store, d0, WorkerStatus::NotReady);
        stand(&objects, &store, d1, WorkerStatus::Ready);
        let call = keyed(at_call(2, first.id, WireModes::NONE, None), 7);
        let (_, issued) = leased_call(&store, &objects, call, later);
        let (side, _) = issued.expect("a pick's issue");
        assert_eq!(
            side.session_verdict,
            SessionVerdict::Claimed(d1),
            "the call's verdict"
        );
        let both = Some([d0, d1]);
        assert_eq!(pins_of(&store, key), both, "the call's claim");
        let to = sent(&first, proto::Side::Decode, 0);
        lifecycle::dispatched(&store, &hand, &to, later).expect("the frame reads");
        assert_eq!(pins_of(&store, key), both, "the call's decode sent");
        if dispatched {
            let to = sent(&second, proto::Side::Decode, 0);
            lifecycle::dispatched(&store, &hand, &to, later).expect("the frame reads");
        } else {
            let word = proto::Released {
                what: Some(proto::released::What::LeaseId(second.id.0)),
                reason: proto::released::Reason::CommitFailed.into(),
                side: proto::Side::Unspecified.into(),
            };
            lifecycle::released(&store, &hand, &word).expect("the frame reads");
        }
        assert_eq!(
            pins_of(&store, key),
            both,
            "the second request's end, dispatched {dispatched}"
        );
    }
}

/// Here the key stays active. Dispatching the second request restores the pin it followed
/// ahead of the call's pin because both served the key. Refusal leaves just the call's pin.
#[test]
fn a_served_decode_calls_dispatch_keeps_the_decode_a_later_request_followed() {
    for dispatched in [true, false] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let plan = ruled_pair_plan_with(|_| ());
        store.apply(plan).expect("above the unbound start");
        side_member(&store, &objects, "p0", Role::Prefill, None);
        let d0 = side_member(&store, &objects, "d0", Role::Decode, None);
        let d1 = side_member(&store, &objects, "d1", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let later = now + Duration::from_secs(3);
        let hand = open(&store, GATEWAY);
        let alone = |id| Some([id, WorkerId(0)]);
        let pair = |n: u8, at: Instant| {
            let mut frame = keyed(at_prefill(n, WireModes::NONE, None), 7);
            frame.decode_later = true;
            let (_, prefill, _) = leased_pair(&store, &objects, frame, at);
            let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
            (prefill, sides.decode.expect("a pair's lease"))
        };
        stand(&objects, &store, d1, WorkerStatus::NotReady);
        let (first, side) = pair(1, now);
        let key = side.session;
        let own = sent(&first, proto::Side::Prefill, 0);
        lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
        assert_eq!(pins_of(&store, key), alone(d0), "the first claim");
        let (second, side) = pair(3, later);
        assert_eq!(side.session, key, "one key");
        assert_eq!(side.session_verdict, SessionVerdict::Pinned, "it follows");
        assert_eq!(pins_of(&store, key), alone(d0), "no second claim");
        stand(&objects, &store, d0, WorkerStatus::NotReady);
        stand(&objects, &store, d1, WorkerStatus::Ready);
        let call = keyed(at_call(2, first.id, WireModes::NONE, None), 7);
        let (_, issued) = leased_call(&store, &objects, call, later);
        let (side, _) = issued.expect("a pick's issue");
        assert_eq!(
            side.session_verdict,
            SessionVerdict::Claimed(d1),
            "the call's verdict"
        );
        let both = Some([d0, d1]);
        assert_eq!(pins_of(&store, key), both, "the call's claim");
        let to = sent(&first, proto::Side::Decode, 0);
        lifecycle::dispatched(&store, &hand, &to, later).expect("the frame reads");
        assert_eq!(pins_of(&store, key), alone(d1), "the call's decode sent");
        if dispatched {
            let to = sent(&second, proto::Side::Decode, 0);
            lifecycle::dispatched(&store, &hand, &to, later).expect("the frame reads");
            assert_eq!(pins_of(&store, key), both, "where it stood");
        } else {
            let word = proto::Released {
                what: Some(proto::released::What::LeaseId(second.id.0)),
                reason: proto::released::Reason::CommitFailed.into(),
                side: proto::Side::Unspecified.into(),
            };
            lifecycle::released(&store, &hand, &word).expect("the frame reads");
            assert_eq!(pins_of(&store, key), alone(d1), "sent nowhere");
        }
    }
}

/// Clients that issue IDs put them in the frame. The controller uses that key and issues no
/// ID itself. A host lacking the capability rejects the pushed spec at `issue_session_id`.
#[test]
fn a_controller_takes_a_rule_that_issues_a_session_id_over_any_catalog() {
    let spec: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "view": { "headers": ["x-session-id"] },
          "profiles": { "live": { "pick": "random" } },
          "sessions": { "sticky": { "sticky_header": "x-session-id", "issue_session_id": true } },
          "bindings": [
            { "match": { "model": "*" }, "profile": "live",
              "sessions": "sticky" }
          ]
        }"#,
    )
    .expect("a policy document");
    let says = StageRegistry::builtin().issuing_session_ids();
    for handed in [StageRegistry::builtin(), says] {
        let served = Controller::served_catalog(handed);
        assert!(spec.validate_in(&served, &[]).is_ok());
    }
    let refused = match spec.validate_in(&StageRegistry::builtin(), &[]) {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("not refused as lacking: {:?}", other.err()),
    };
    let at = "sessions.sticky.issue_session_id".to_owned();
    assert_eq!(refused, (at, "issuing a session id"));
}
