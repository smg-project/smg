use super::{
    super::put_out::{counted_out, granting, granting_at, pass, session_of, tries, turned},
    *,
};
use crate::{service::proto::completed::Class, store::Hand};

fn full_at_two_pairs() -> Bed {
    full_at([1, 4])
}

fn full_at_two_decodes() -> Bed {
    full_at([4, 1])
}

fn full_at(sends: [u32; 2]) -> Bed {
    pair_bed(full_document(sends))
}

/// Doubling the per-worker limits preserves each pool's capacity.
fn one_each_full_at(sends: [u32; 2]) -> Bed {
    one_each_bed(full_document(sends.map(|sends| sends * 2)))
}

fn full_document(sends: [u32; 2]) -> AppliedSpec {
    full_document_at(sends, 1)
}

fn full_document_at(sends: [u32; 2], generation: u64) -> AppliedSpec {
    let presets = PolicySpec::pair_presets(TURNS, TURNS);
    let load_limits = serde_json::json!({
        "prefill": [{
            "limit": sends[0],
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 25,
        }],
        "decode": [{
            "limit": sends[1],
            "metrics": [{ "name": "sent.requests" }],
        }],
    });
    let document = presets.expect("presets of this build");
    granting_at(document, load_limits, true, generation)
}

pub(super) fn arrival(n: u8) -> proto::DecideRequest {
    let mut frame = pair_frame(n, false);
    frame.facts.as_mut().expect("the frame's facts").priority = -5;
    frame
}

fn pair_of(bed: &Bed, n: u8, later: bool) -> (Lease, Option<Lease>) {
    let filed = filed_pair(bed, (n, later), 1).expect("the store files the leases");
    filed.expect("a pick")
}

fn send(bed: &Bed, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = sent(lease, side, 0);
    lifecycle::dispatched(&bed.0, hand, &frame, Instant::now()).expect("the frame reads");
}

/// Send in order so pair 2 is the most recent prefill.
fn two_sent(bed: &Bed, hand: &Hand, later: bool) -> [(Lease, Option<Lease>); 2] {
    [1, 2].map(|n| {
        let pair = pair_of(bed, n, later);
        send(bed, hand, &pair.0, proto::Side::Prefill);
        pair
    })
}

fn given_up(lease: &Lease, side: proto::Side, served: WorkerId) -> proto::Completed {
    proto::Completed {
        side: side.into(),
        status: 499,
        class: Class::Cancelled.into(),
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        ..a_completed(lease.id.0, served)
    }
}

#[test]
fn an_arrival_names_a_pair_once_by_the_send_heard_of_it() {
    let bed = full_at_two_pairs();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let (first, _) = pair_of(&bed, 1, false);
    send(&bed, &hand, &first, proto::Side::Prefill);
    let _unsent = pair_of(&bed, 2, false);

    let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(session.take_named(), [first.id.0], "the pair's one lease");
    assert_eq!(counted_out(store), None, "named, and not put out yet");
}

#[test]
fn a_pair_put_out_between_its_sends_is_counted_at_its_last_word() {
    let bed = full_at_two_pairs();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let [_, (named, _)] = two_sent(&bed, &hand, false);
    let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(session.take_named(), [named.id.0], "the send heard last");

    let prefill = given_up(&named, proto::Side::Prefill, named.booked);
    completed(store, &hand, &prefill).expect("the frame reads");
    assert_eq!(counted_out(store), None, "its decode stands issued");
    assert_eq!(tries(store), [0, 0, 0], "the pair has not ended");

    let decode = proto::Released {
        reason: Reason::Abandoned.into(),
        ..released_side(&named, proto::Side::Decode)
    };
    lifecycle::released(store, &hand, &decode).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "one pair, counted once");
    assert_eq!(tries(store), [0, 1, 0], "the try put the pair out");
    assert_eq!(
        turned(store, GATEWAY),
        [ticket],
        "the room goes on in the call that hears the last word"
    );
    assert!(session.take_named().is_empty(), "one arrival names one");
}

#[test]
fn a_pair_whose_decode_sent_a_byte_is_put_out_by_nobody() {
    let bed = full_at_two_pairs();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let [_, (named, decode)] = two_sent(&bed, &hand, false);
    let decode = decode.expect("the decode is issued with its prefill");
    send(&bed, &hand, &named, proto::Side::Decode);
    let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(session.take_named(), [named.id.0]);

    let ran = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(named.id.0, decode.booked)
    };
    completed(store, &hand, &ran).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 1], "the try was lost to a first byte");
    assert!(session.take().is_empty(), "both prefills are full");
    let prefill = given_up(&named, proto::Side::Prefill, named.booked);
    completed(store, &hand, &prefill).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 1], "the pair left the list before");
    assert_eq!(counted_out(store), None, "a byte of its answer went");
    assert_eq!(session.take(), [ticket], "one prefill has room again");
    pass(store);
    assert!(session.take().is_empty());
}

#[test]
fn a_pair_whose_decode_stands_chosen_ends_at_its_prefills_word() {
    let bed = full_at_two_pairs();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let [_, (named, chosen)] = two_sent(&bed, &hand, true);
    assert_eq!(chosen, None, "the decode side stands chosen");
    let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(session.take_named(), [named.id.0]);

    let prefill = given_up(&named, proto::Side::Prefill, named.booked);
    completed(store, &hand, &prefill).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "the pair's last word");
    assert_eq!(tries(store), [0, 1, 0], "the try put the pair out");
    assert_eq!(
        turned(store, GATEWAY),
        [ticket],
        "the room goes on in the call that hears that word"
    );
}

#[test]
fn a_pair_given_up_a_side_at_a_time_frees_its_prefill_first_and_counts_at_its_last_word() {
    let bed = full_at_two_pairs();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let [_, (named, decode)] = two_sent(&bed, &hand, false);
    let decode = decode.expect("the decode is issued with its prefill");
    send(&bed, &hand, &named, proto::Side::Decode);
    let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(session.take_named(), [named.id.0]);

    let prefill = given_up(&named, proto::Side::Prefill, named.booked);
    completed(store, &hand, &prefill).expect("the frame reads");
    assert_eq!(counted_out(store), None, "its decode is in flight");
    assert_eq!(
        turned(store, GATEWAY),
        [ticket],
        "ending the prefill frees its worker immediately"
    );

    let last = given_up(&named, proto::Side::Decode, decode.booked);
    completed(store, &hand, &last).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "the pair's last word");
    assert_eq!(tries(store), [0, 1, 0], "the try put the pair out");
}

fn call_decode((store, objects): &Bed, lease: LeaseId, tokens: u32) -> DecodeIssue {
    let mut call = at_call(2, lease, WireModes::NONE, None);
    let facts = call.facts.as_mut().expect("the frame's facts");
    facts.priority = -100;
    facts.prompt_tokens = tokens;
    call.holds_requests = true;
    let (_, issued) = leased_call(store, objects, call, Instant::now());
    let (side, issue) = issued.expect("the call issues the side");
    assert_eq!(side.tokens, tokens);
    issue
}

#[derive(Clone, Copy, Debug)]
enum Decodes {
    Nowhere,
    Sent,
    Called,
    TakenBack,
    Late,
}

#[test]
fn a_listed_pair_holds_the_decodes_while_the_counts_hold_its_decode() {
    use Decodes::{Called, Late, Nowhere, Sent, TakenBack};
    // Whether the decode is issued with its prefill, its side's words, whether the counts hold it.
    let rows: [(bool, &[Decodes], bool); 16] = [
        (true, &[], true),
        (true, &[Sent], true),
        (true, &[Nowhere], true),
        (false, &[], true),
        (false, &[Sent], true),
        (false, &[Nowhere], false),
        (false, &[Nowhere, Sent], true),
        (false, &[Nowhere, Called], true),
        (false, &[Called], true),
        (false, &[Called, Sent], true),
        (false, &[Called, Nowhere], true),
        (false, &[Called, TakenBack], false),
        (false, &[Nowhere, Called, TakenBack], false),
        (false, &[Nowhere, Called, Late], false),
        (false, &[Called, TakenBack, Sent], true),
        (false, &[Called, Late, Called], true),
    ];
    for (issued, words, held) in rows {
        let bed = one_each_full_at([4, 1]);
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);
        let [(older, _), (newer, _)] = two_sent(&bed, &hand, !issued);
        send(&bed, &hand, &older, proto::Side::Decode);
        let mut issue = None;
        for word in words {
            match word {
                Nowhere => {
                    let frame = sent(&newer, proto::Side::Decode, 5);
                    let read = lifecycle::dispatched(store, &hand, &frame, Instant::now());
                    read.expect("the frame reads");
                }
                Sent => send(&bed, &hand, &newer, proto::Side::Decode),
                Called => issue = Some(call_decode(&bed, newer.id, newer.tokens)),
                TakenBack => {
                    assert!(store.take_back_decode(GATEWAY, newer.id, ReleaseReason::Abandoned));
                    pass(store);
                }
                Late => {
                    let issue = issue.take().expect("a call to undo");
                    assert!(store.unissue_decode(
                        GATEWAY,
                        newer.id,
                        issue,
                        ReleaseReason::LateDecision
                    ));
                    pass(store);
                }
            }
        }

        let decodes = if held { 2.0 } else { 1.0 };
        assert_eq!(booked_on(store).0, [2.0, decodes], "{issued} {words:?}");
        let (next, victim) = if held {
            (3, newer)
        } else {
            let _unsent = pair_of(&bed, 3, false);
            (4, older)
        };
        let _ticket = ticket_of(&pair_answered(&bed, arrival(next), false));
        assert_eq!(session.take_named(), [victim.id.0], "{issued} {words:?}");
    }
}

#[test]
fn a_counted_decode_frees_the_tokens_of_its_call_before_and_after_dispatch() {
    for dispatched in [false, true] {
        let document = PolicySpec::pair_presets(TURNS, TURNS).expect("the pair");
        let limits = serde_json::json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 256, "metrics": [{ "name": "sent.tokens" }] }],
        });
        let bed = one_each_bed(granting(document, limits, true));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);
        let (pair, _) = pair_of(&bed, 1, true);
        assert_eq!(pair.tokens, 0);
        send(&bed, &hand, &pair, proto::Side::Prefill);
        let _issue = call_decode(&bed, pair.id, 512);
        if dispatched {
            send(&bed, &hand, &pair, proto::Side::Decode);
        }
        pass(store);
        assert_eq!(booked_on(store).0, [1.0, 512.0]);
        let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
        assert_eq!(session.take_named(), [pair.id.0], "dispatched {dispatched}");
    }
}

#[test]
fn a_pair_whose_prefill_ended_can_free_only_decode_room() {
    for (prefills, sent_first) in [(true, true), (false, true), (true, false), (false, false)] {
        let bed = full_at(if prefills { [1, 4] } else { [4, 1] });
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);
        let (older, _) = pair_of(&bed, 1, false);
        send(&bed, &hand, &older, proto::Side::Prefill);
        let (newer, _) = pair_of(&bed, 2, false);
        if sent_first {
            send(&bed, &hand, &newer, proto::Side::Prefill);
        }
        completed(store, &hand, &prefill_ended(&newer)).expect("the prefill ends");
        if !sent_first {
            send(&bed, &hand, &newer, proto::Side::Decode);
        }
        pass(store);
        assert_eq!(booked_on(store).0, [1.0, 2.0]);
        let answer = pair_answered(&bed, arrival(3), false);
        let case = format!("prefills {prefills}, sent first {sent_first}");
        if prefills {
            assert!(matches!(answer, Decision::Pick(_)), "{case}: {answer:?}");
            assert!(session.take_named().is_empty(), "{case}");
        } else {
            let _ticket = ticket_of(&answer);
            assert_eq!(session.take_named(), [newer.id.0], "{case}");
        }
    }
}

#[test]
fn a_pair_put_out_frees_its_decodes_room_at_its_last_word() {
    let bed = full_at_two_decodes();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let pairs = two_sent(&bed, &hand, false);
    for (lease, _) in &pairs {
        send(&bed, &hand, lease, proto::Side::Decode);
    }
    let [_, (named, decode)] = pairs;
    let decode = decode.expect("the decode is issued with its prefill");
    let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(session.take_named(), [named.id.0], "the pair listed last");

    let prefill = given_up(&named, proto::Side::Prefill, named.booked);
    completed(store, &hand, &prefill).expect("the frame reads");
    pass(store);
    assert!(turned(store, GATEWAY).is_empty(), "the decodes stand full");

    let last = given_up(&named, proto::Side::Decode, decode.booked);
    completed(store, &hand, &last).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "the pair's last word");
    assert_eq!(
        turned(store, GATEWAY),
        [ticket],
        "the decode's worker is restated at its own word"
    );
}

pub(super) fn kept_outs(store: &MemoryStore) -> usize {
    use crate::engine::framework::admission::booked::tests::outs;

    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted().expect("admission is on");
        outs(admitted)
    })
}

#[test]
fn a_pair_whose_both_issued_sides_expire_together_drops_its_preemption_offer() {
    let mut leaked = [0usize; 2];
    for (at, via_asked_again) in [false, true].into_iter().enumerate() {
        let bed = full_at_two_pairs();
        let store = &bed.0;
        let _hand = open(store, GATEWAY);
        let (lease, decode) = pair_of(&bed, 1, false);
        assert!(decode.is_some(), "both sides stand issued");
        assert_eq!(kept_outs(store), 1, "offer kept after filing");

        let sides = store.sides(GATEWAY, lease.id).expect("pair on file");
        if via_asked_again {
            assert!(store.asked_again(GATEWAY, sides.record.request));
        } else {
            let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
            assert_eq!(store.expire(after_ttl).len(), 1);
        }
        leaked[at] = kept_outs(store);
    }
    assert_eq!(leaked, [0, 0], "both expiry and asked_again drop the offer");
}

#[test]
fn a_duplicate_single_side_release_keeps_an_issued_pairs_preemption_offer_alive() {
    let bed = full_at_two_decodes();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);

    let (older, _) = pair_of(&bed, 1, false);
    send(&bed, &hand, &older, proto::Side::Prefill);
    send(&bed, &hand, &older, proto::Side::Decode);
    let (newer, decode) = pair_of(&bed, 2, false);
    assert!(decode.is_some(), "both sides stand issued");
    assert_eq!(kept_outs(store), 2, "older listed and newer offered");

    let prefill = proto::Released {
        reason: Reason::Abandoned.into(),
        ..released_side(&newer, proto::Side::Prefill)
    };
    lifecycle::released(store, &hand, &prefill).expect("first release reads");
    lifecycle::released(store, &hand, &prefill).expect("duplicate release reads");
    assert_eq!(kept_outs(store), 2, "duplicate prefill release keeps offer");

    send(&bed, &hand, &newer, proto::Side::Decode);
    pass(store);
    let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(
        session.take_named(),
        [newer.id.0],
        "surviving offer lists and preempts the live decode side"
    );

    let last = proto::Released {
        reason: Reason::Abandoned.into(),
        ..released_side(&newer, proto::Side::Decode)
    };
    lifecycle::released(store, &hand, &last).expect("decode release reads");
    assert_eq!(kept_outs(store), 1, "ending the live decode drops listing");
}

#[test]
fn a_late_prefill_dispatch_restores_an_expired_pairs_preemption_offer_in_the_same_generation() {
    for sends in [[1, 4], [4, 1]] {
        let bed = one_each_bed(full_document(sends));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let (lease, decode) = pair_of(&bed, 1, false);
        assert!(decode.is_some(), "{sends:?}: both sides stand issued");
        assert_eq!(kept_outs(store), 1, "{sends:?}: offer kept after filing");

        let sides = store.sides(GATEWAY, lease.id).expect("pair on file");
        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(store.expire(after_ttl).len(), 1, "{sends:?}: pair expires");
        assert_eq!(kept_outs(store), 0, "{sends:?}: expiry drops offer");

        let frame = sent(&lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(store, &hand, &frame, after_ttl + Duration::from_secs(1))
            .expect("late prefill dispatch reads");
        pass(store);
        let ticket = ticket_of(&pair_answered(&bed, arrival(2), false));
        assert_eq!(
            session.take_named(),
            [lease.id.0],
            "{sends:?}: higher-priority arrival evicts the revived pair"
        );
        assert_eq!(
            kept_outs(store),
            1,
            "{sends:?}: revived pair stays listed until its last word"
        );

        let prefill = given_up(&lease, proto::Side::Prefill, lease.booked);
        completed(store, &hand, &prefill).expect("prefill cancels");
        let decode = proto::Released {
            reason: Reason::Abandoned.into(),
            ..released_side(&lease, proto::Side::Decode)
        };
        lifecycle::released(store, &hand, &decode).expect("decode abandons");
        assert_eq!(counted_out(store), Some(1), "{sends:?}: eviction counted");
        assert_eq!(
            turned(store, GATEWAY),
            [ticket],
            "{sends:?}: evicting the revived pair hands the turn to the arrival"
        );
        assert_eq!(kept_outs(store), 0, "{sends:?}: no offer left behind");
    }

    let bed = one_each_bed(full_document([1, 4]));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (lease, _) = pair_of(&bed, 1, false);
    let sides = store.sides(GATEWAY, lease.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(after_ttl).len(), 1);
    assert_eq!(kept_outs(store), 0);

    let first_room = store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted().expect("admission is on");
        admitted
            .load_limits(0, PAIRED)
            .expect("generation 1 load-limits room")
    });
    store
        .apply(full_document_at([1, 4], 2))
        .expect("generation 2 applies");

    let frame = sent(&lease, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &frame, after_ttl + Duration::from_secs(1))
        .expect("cross-generation late dispatch reads");
    pass(store);
    assert_eq!(
        kept_outs(store),
        0,
        "stale-generation offer is not restored into a newer generation"
    );
    drop(first_room);
}

#[test]
fn a_revived_decode_later_prefill_holds_no_decode_preemption_credit() {
    let bed = one_each_bed(full_document([4, 1]));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);

    let (later, decode) = pair_of(&bed, 1, true);
    assert!(decode.is_none(), "decode stays chosen");
    assert_eq!(kept_outs(store), 1, "offer kept after filing");

    let sides = store.sides(GATEWAY, later.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(
        store.expire(after_ttl).len(),
        1,
        "decode_later pair expires"
    );
    assert_eq!(kept_outs(store), 0, "expiry drops offer");
    pass(store);
    assert_eq!(booked_on(store).0, [0.0, 0.0], "expiry clears both pools");

    let (holder, holder_decode) = pair_of(&bed, 2, false);
    assert!(holder_decode.is_some(), "holder issues decode with prefill");
    send(&bed, &hand, &holder, proto::Side::Prefill);
    send(&bed, &hand, &holder, proto::Side::Decode);
    pass(store);
    assert_eq!(
        booked_on(store).0,
        [1.0, 1.0],
        "holder occupies sole decode slot"
    );

    let frame = sent(&later, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &frame, after_ttl + Duration::from_secs(1))
        .expect("late prefill dispatch reads");
    pass(store);
    assert_eq!(
        booked_on(store).0,
        [2.0, 1.0],
        "revived prefill holds only prefill capacity"
    );

    let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    let named = session.take_named();
    assert_eq!(
        named,
        [holder.id.0],
        "revived decode_later prefill is not evicted for decode capacity it does not hold"
    );

    let bed = one_each_bed(full_document([4, 1]));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let (later, _) = pair_of(&bed, 1, true);
    let sides = store.sides(GATEWAY, later.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(after_ttl).len(), 1);
    let frame = sent(&later, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &frame, after_ttl + Duration::from_secs(1))
        .expect("late prefill dispatch reads");
    let _issue = call_decode(&bed, later.id, 16);
    pass(store);
    assert_eq!(
        booked_on(store).0,
        [1.0, 1.0],
        "decode call recounts decode"
    );
    let _ticket = ticket_of(&pair_answered(&bed, arrival(2), false));
    assert_eq!(
        session.take_named(),
        [later.id.0],
        "recounted decode restores decode preemption eligibility"
    );

    let bed = one_each_bed(full_document([1, 4]));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let (later, _) = pair_of(&bed, 1, true);
    let sides = store.sides(GATEWAY, later.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(after_ttl).len(), 1);
    let frame = sent(&later, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &frame, after_ttl + Duration::from_secs(1))
        .expect("late prefill dispatch reads");
    pass(store);
    let _ticket = ticket_of(&pair_answered(&bed, arrival(2), false));
    assert_eq!(
        session.take_named(),
        [later.id.0],
        "revived decode_later prefill still frees prefill capacity"
    );
}
