use std::sync::atomic::AtomicBool;

use super::{
    super::put_out::{
        counted_out, granting, granting_at, pass, ranked_facts, session_of, tries, turned,
    },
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

fn call_decode_reading(
    (store, objects): &Bed,
    lease: LeaseId,
    tokens: u32,
    loads: &Arc<LoadSnapshot>,
) -> (Lease, DecodeIssue) {
    let mut call = at_call(2, lease, WireModes::NONE, None);
    let facts = call.facts.as_mut().expect("the frame's facts");
    facts.priority = -100;
    facts.prompt_tokens = tokens;
    call.holds_requests = true;
    let (_, issued) = leased_call_reading(store, objects, call, Instant::now(), loads);
    let (side, issue) = issued.expect("the call issues the side");
    assert_eq!(side.tokens, tokens);
    (side, issue)
}

fn call_decode(bed: &Bed, lease: LeaseId, tokens: u32) -> DecodeIssue {
    let unread = Arc::new(LoadSnapshot::default());
    call_decode_reading(bed, lease, tokens, &unread).1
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

#[test]
fn a_decode_first_revived_pair_holds_no_prefill_preemption_credit() {
    for later in [false, true] {
        let bed = one_each_bed(full_document([1, 4]));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let (revived, decode) = pair_of(&bed, 1, later);
        assert_eq!(
            decode.is_none(),
            later,
            "later={later}: initial decode state"
        );
        assert_eq!(
            kept_outs(store),
            1,
            "later={later}: offer kept after filing"
        );

        let sides = store.sides(GATEWAY, revived.id).expect("pair on file");
        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(
            store.expire(after_ttl).len(),
            1,
            "later={later}: pair expires"
        );
        assert_eq!(kept_outs(store), 0, "later={later}: expiry drops offer");
        pass(store);
        assert_eq!(
            booked_on(store).0,
            [0.0, 0.0],
            "later={later}: expiry clears both pools"
        );

        let (holder, holder_decode) = pair_of(&bed, 2, false);
        assert!(holder_decode.is_some(), "holder issues decode with prefill");
        send(&bed, &hand, &holder, proto::Side::Prefill);
        send(&bed, &hand, &holder, proto::Side::Decode);
        pass(store);
        assert_eq!(
            booked_on(store).0,
            [1.0, 1.0],
            "later={later}: holder occupies sole prefill slot"
        );

        let frame = sent(&revived, proto::Side::Decode, 0);
        lifecycle::dispatched(store, &hand, &frame, after_ttl + Duration::from_secs(1))
            .expect("late decode-first dispatch reads");
        pass(store);
        assert_eq!(
            booked_on(store).0,
            [1.0, 2.0],
            "later={later}: decode-first replay holds only decode capacity"
        );

        let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
        assert_eq!(
            session.take_named(),
            [holder.id.0],
            "later={later}: decode-first revived pair is not evicted for prefill capacity it does not hold"
        );
    }

    for later in [false, true] {
        let bed = one_each_bed(full_document([1, 4]));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let (revived, _) = pair_of(&bed, 1, later);
        let sides = store.sides(GATEWAY, revived.id).expect("pair on file");
        let decode_worker = sides.decode.expect("decode side").target;
        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(store.expire(after_ttl).len(), 1);

        let decode_sent = sent(&revived, proto::Side::Decode, 0);
        lifecycle::dispatched(
            store,
            &hand,
            &decode_sent,
            after_ttl + Duration::from_secs(1),
        )
        .expect("late decode-first dispatch reads");
        let prefill_sent = sent(&revived, proto::Side::Prefill, 0);
        lifecycle::dispatched(
            store,
            &hand,
            &prefill_sent,
            after_ttl + Duration::from_secs(2),
        )
        .expect("subsequent prefill dispatch reads");
        pass(store);
        assert_eq!(
            booked_on(store).0,
            [1.0, 1.0],
            "later={later}: subsequent prefill dispatch counts prefill"
        );

        let ticket = ticket_of(&pair_answered(&bed, arrival(2), false));
        assert_eq!(
            session.take_named(),
            [revived.id.0],
            "later={later}: prefill dispatch restores prefill preemption eligibility"
        );

        let prefill = given_up(&revived, proto::Side::Prefill, revived.booked);
        completed(store, &hand, &prefill).expect("prefill cancels");
        let decode = given_up(&revived, proto::Side::Decode, decode_worker);
        completed(store, &hand, &decode).expect("decode cancels");
        assert_eq!(
            counted_out(store),
            Some(1),
            "later={later}: eviction counted"
        );
        assert_eq!(
            turned(store, GATEWAY),
            [ticket],
            "later={later}: evicting the revived pair hands the turn to the arrival"
        );
        assert_eq!(kept_outs(store), 0, "later={later}: no offer left behind");
    }

    for later in [false, true] {
        let bed = one_each_bed(full_document([4, 1]));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let (revived, _) = pair_of(&bed, 1, later);
        let sides = store.sides(GATEWAY, revived.id).expect("pair on file");
        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(store.expire(after_ttl).len(), 1);

        let frame = sent(&revived, proto::Side::Decode, 0);
        lifecycle::dispatched(store, &hand, &frame, after_ttl + Duration::from_secs(1))
            .expect("late decode-first dispatch reads");
        pass(store);
        assert_eq!(
            booked_on(store).0,
            [0.0, 1.0],
            "later={later}: decode-first replay counts decode only"
        );

        let _ticket = ticket_of(&pair_answered(&bed, arrival(2), false));
        assert_eq!(
            session.take_named(),
            [revived.id.0],
            "later={later}: decode-first revived pair still frees decode capacity"
        );
    }
}

fn filed_pair_frame(bed: &Bed, frame: proto::DecideRequest) -> (Lease, Option<Lease>) {
    filed_frame(bed, frame, 1)
        .expect("the store files the leases")
        .expect("a pick")
}

fn call_decode_away(
    bed: &Bed,
    lease: LeaseId,
    tokens: u32,
    (away_from, toward): (WorkerId, WorkerId),
) -> WorkerId {
    let objects = &bed.1;
    let busy_row = objects.read_row(away_from).expect("row").facts;
    let idle_row = objects.read_row(toward).expect("row").facts;
    let mut busy = one_rank_load(5, 0.1, 10.0);
    busy.loads[0].dp_rank = i32::from(busy_row.dp_rank);
    let mut idle = one_rank_load(0, 0.1, 10.0);
    idle.loads[0].dp_rank = i32::from(idle_row.dp_rank);
    let loads = LoadSnapshot::from_loads_for_test(
        [(busy_row.key, busy), (idle_row.key, idle)]
            .into_iter()
            .collect(),
    );
    call_decode_reading(bed, lease, tokens, &loads).0.booked
}

fn abandoned_decode(lease: &Lease) -> proto::Released {
    proto::Released {
        reason: Reason::Abandoned.into(),
        ..released_side(lease, proto::Side::Decode)
    }
}

#[derive(Clone, Copy, Debug)]
enum DecodeMove {
    IssuedFallback,
    ChosenFallback,
    DeferredCall { dispatched: bool },
    IssuedFallbackBeforePrefill,
}

#[test]
fn a_moved_controller_decode_updates_its_preemption_listing_worker() {
    use DecodeMove::{ChosenFallback, DeferredCall, IssuedFallback, IssuedFallbackBeforePrefill};

    let cases = [
        IssuedFallback,
        ChosenFallback,
        DeferredCall { dispatched: false },
        DeferredCall { dispatched: true },
        IssuedFallbackBeforePrefill,
    ];
    for kind in cases {
        for block_original in [true, false] {
            let bed = if matches!(kind, DeferredCall { .. }) {
                let document = PolicySpec::pair_presets(TURNS, "least_load").expect("the pair");
                let limits = serde_json::json!({
                    "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                });
                pair_bed(granting(document, limits, true))
            } else {
                full_at_two_decodes()
            };
            let (store, objects) = &bed;
            let hand = open(store, GATEWAY);
            let session = session_of(store, GATEWAY);
            let later = matches!(kind, ChosenFallback | DeferredCall { .. });
            let (moved, _) = pair_of(&bed, 1, later);
            let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
            let decode = sides.decode.expect("decode side");
            let (d0, _) = decode.target_at(0).expect("first decode");
            let (d1, _) = decode.target_at(1).expect("fallback decode");
            assert_ne!(d0, d1, "two distinct decode workers");

            match kind {
                IssuedFallback | ChosenFallback => {
                    send(&bed, &hand, &moved, proto::Side::Prefill);
                    let fallback = sent(&moved, proto::Side::Decode, 1);
                    lifecycle::dispatched(store, &hand, &fallback, Instant::now())
                        .expect("the frame reads");
                    completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");
                }
                DeferredCall { dispatched } => {
                    send(&bed, &hand, &moved, proto::Side::Prefill);
                    let current = call_decode_away(&bed, moved.id, 128, (d0, d1));
                    assert_eq!(current, d1, "deferred call moved decode to d1");
                    if dispatched {
                        send(&bed, &hand, &moved, proto::Side::Decode);
                    }
                    completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");
                }
                IssuedFallbackBeforePrefill => {
                    completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");
                    let fallback = sent(&moved, proto::Side::Decode, 1);
                    lifecycle::dispatched(store, &hand, &fallback, Instant::now())
                        .expect("the frame reads");
                }
            }
            pass(store);

            let label = format!("{kind:?}, block_original={block_original}");
            if block_original {
                stand(objects, store, d1, WorkerStatus::NotReady);
                pass(store);
                if matches!(kind, ChosenFallback | DeferredCall { .. }) {
                    let (blocker, blocker_decode) = filed_pair_frame(&bed, arrival(2));
                    assert_eq!(
                        blocker_decode.expect("issued decode").booked,
                        d0,
                        "{label}: blocker fills original decode worker"
                    );
                    send(&bed, &hand, &blocker, proto::Side::Prefill);
                    send(&bed, &hand, &blocker, proto::Side::Decode);
                    pass(store);
                }
                let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
                assert!(
                    session.take_named().is_empty(),
                    "{label}: arrival blocked on original d0 must not evict decode moved to d1"
                );
            } else {
                stand(objects, store, d0, WorkerStatus::NotReady);
                pass(store);
                let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
                assert_eq!(
                    session.take_named(),
                    [moved.id.0],
                    "{label}: arrival blocked on actual d1 must evict the moved decode"
                );
                if matches!(kind, DeferredCall { dispatched: false }) {
                    let released = abandoned_decode(&moved);
                    lifecycle::released(store, &hand, &released).expect("the frame reads");
                } else {
                    let last = given_up(&moved, proto::Side::Decode, d1);
                    completed(store, &hand, &last).expect("the frame reads");
                }
                assert_eq!(counted_out(store), Some(1), "{label}: counted once");
                assert_eq!(
                    turned(store, GATEWAY),
                    [ticket],
                    "{label}: ending the moved decode reopens d1 for the waiting ticket"
                );
            }
        }
    }
}

#[test]
fn an_index_zero_decode_dispatch_after_resize_does_not_rebind_discarded_credit() {
    use crate::store::{MembershipChange, Registrant};

    for (deferred, chosen) in [(false, false), (true, false), (false, true)] {
        let document = PolicySpec::pair_presets(TURNS, "least_load").expect("the pair");
        let limits = serde_json::json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(granting(document, limits, true))
            .expect("above the unbound start");
        for name in ["p0", "p1"] {
            side_member(&store, &objects, name, Role::Prefill, None);
        }
        let d0_facts = ranked_facts("d0", Role::Decode, PAIRED, 2, 0);
        let d1_facts = ranked_facts("d1", Role::Decode, PAIRED, 2, 0);
        let d0 = written_ready(&store, &objects, d0_facts.clone());
        let _d1 = written_ready(&store, &objects, d1_facts.clone());
        MemoryStore::set_term(&store, 1);
        let bed = (store, objects);
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let (moved, _) = pair_of(&bed, 1, deferred || chosen);
        let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
        let decode = sides.decode.expect("decode side");
        let (first, second) = (
            decode.target_at(0).expect("first decode").0,
            decode.target_at(1).expect("second decode").0,
        );
        send(&bed, &hand, &moved, proto::Side::Prefill);
        let (resized_id, other_id) = if deferred {
            let current = call_decode_away(&bed, moved.id, 128, (first, second));
            assert_eq!(current, second, "deferred call moved decode to second");
            (second, first)
        } else {
            (first, second)
        };
        pass(store);

        let base_facts = if resized_id == d0 { d0_facts } else { d1_facts };
        let resized = WorkerFacts {
            dp_size: 1,
            dp_rank: 0,
            ..base_facts
        };
        let change = objects.upsert(store, resized, Registrant::Control);
        assert_eq!(change, Some(MembershipChange::Resized { id: resized_id }));
        stand(objects, store, other_id, WorkerStatus::NotReady);
        pass(store);

        let (other_pair, other_decode) = filed_pair_frame(&bed, arrival(2));
        assert_eq!(
            other_decode.expect("issued decode").booked,
            resized_id,
            "decision after resize joins the replacement worker load"
        );
        if chosen {
            let drop_probe = a_released(other_pair.id.0);
            lifecycle::released(store, &hand, &drop_probe).expect("the frame reads");
        } else {
            send(&bed, &hand, &other_pair, proto::Side::Prefill);
            send(&bed, &hand, &other_pair, proto::Side::Decode);
        }
        pass(store);

        send(&bed, &hand, &moved, proto::Side::Decode);
        completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");
        pass(store);

        let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
        let named = session.take_named();
        if chosen {
            assert_eq!(
                named,
                [moved.id.0],
                "chosen decode dispatch after resize adds new credit and binds to the replacement load"
            );
            let last = given_up(&moved, proto::Side::Decode, resized_id);
            completed(store, &hand, &last).expect("the frame reads");
            assert_eq!(counted_out(store), Some(1), "chosen eviction counted once");
        } else {
            assert!(
                named.is_empty(),
                "deferred={deferred}: index-zero dispatch of issue-counted decode after resize must not rebind to replacement load"
            );
        }
    }
}

#[test]
fn an_undispatched_moved_decode_on_a_nonzero_dp_rank_frees_that_rank_on_release() {
    let document = PolicySpec::pair_presets(TURNS, "least_load").expect("the pair");
    let limits = serde_json::json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(granting(document, limits, true))
        .expect("above the unbound start");
    for name in ["p0", "p1"] {
        side_member(&store, &objects, name, Role::Prefill, None);
    }
    let d0 = written_ready(
        &store,
        &objects,
        ranked_facts("d0", Role::Decode, PAIRED, 1, 0),
    );
    let d1 = written_ready(
        &store,
        &objects,
        ranked_facts("d1", Role::Decode, PAIRED, 2, 1),
    );
    MemoryStore::set_term(&store, 1);
    let bed = (store, objects);
    let (store, objects) = &bed;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);

    stand(objects, store, d1, WorkerStatus::NotReady);
    pass(store);
    let (moved, _) = pair_of(&bed, 1, true);
    send(&bed, &hand, &moved, proto::Side::Prefill);
    stand(objects, store, d1, WorkerStatus::Ready);
    pass(store);

    let current = call_decode_away(&bed, moved.id, 128, (d0, d1));
    assert_eq!(current, d1, "deferred call moved decode to nonzero rank d1");
    let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
    assert_eq!(
        sides.decode.expect("decode side").target_at(0),
        Some((d1, 1)),
        "decode stands on nonzero DP rank 1"
    );
    completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");
    stand(objects, store, d0, WorkerStatus::NotReady);
    pass(store);

    let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(
        session.take_named(),
        [moved.id.0],
        "arrival blocked on (d1, rank 1) evicts the undispatched decode"
    );
    let released = abandoned_decode(&moved);
    lifecycle::released(store, &hand, &released).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "counted once");
    assert_eq!(
        turned(store, GATEWAY),
        [ticket],
        "releasing the undispatched decode frees nonzero DP rank 1 for the waiting ticket"
    );
}

#[test]
fn a_moved_controller_decode_updates_worker_and_token_credit_together() {
    for (initial_tokens, moved_tokens, expect_evict) in [(10, 60, true), (90, 20, false)] {
        let document = PolicySpec::pair_presets(TURNS, "least_load").expect("the pair");
        let limits = serde_json::json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{
                "limit": 100,
                "metrics": [{ "name": "sent.tokens" }],
                "reopen_at_percent": 50,
            }],
        });
        let bed = pair_bed(granting(document, limits, true));
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let mut first = pair_frame(1, true);
        first.facts.as_mut().expect("facts").prompt_tokens = initial_tokens;
        let (moved, _) = filed_pair_frame(&bed, first);
        let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
        let decode = sides.decode.expect("decode side");
        let (d0, _) = decode.target_at(0).expect("first decode");
        let (d1, _) = decode.target_at(1).expect("second decode");
        assert_ne!(d0, d1);

        send(&bed, &hand, &moved, proto::Side::Prefill);
        let current = call_decode_away(&bed, moved.id, moved_tokens, (d0, d1));
        assert_eq!(current, d1, "deferred call moved decode to d1");
        send(&bed, &hand, &moved, proto::Side::Decode);
        completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");

        stand(objects, store, d0, WorkerStatus::NotReady);
        pass(store);
        let mut fill = arrival(2);
        fill.facts.as_mut().expect("facts").prompt_tokens = 105 - moved_tokens;
        let (filler, filler_decode) = filed_pair_frame(&bed, fill);
        assert_eq!(filler_decode.expect("issued decode").booked, d1);
        send(&bed, &hand, &filler, proto::Side::Prefill);
        send(&bed, &hand, &filler, proto::Side::Decode);
        pass(store);

        let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
        let named = session.take_named();
        if expect_evict {
            assert_eq!(
                named,
                [moved.id.0],
                "moved {moved_tokens}-token decode on d1 reopens d1 to 50"
            );
        } else {
            assert!(
                named.is_empty(),
                "moved {moved_tokens}-token decode on d1 cannot reopen d1 using old {initial_tokens}-token credit"
            );
        }
    }
}

#[test]
fn a_replayed_deferred_decode_after_relabel_can_be_evicted() {
    use crate::{
        store::{LeaseState, MembershipChange, Registrant},
        tracking::lease::ReleaseReason,
    };

    let document = PolicySpec::pair_presets(TURNS, "least_load").expect("the pair");
    let limits = serde_json::json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let bed = pair_bed(granting(document, limits, true));
    let (store, objects) = &bed;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);

    let (moved, _) = pair_of(&bed, 1, true);
    let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
    let decode = sides.decode.expect("decode side");
    let (d0, _) = decode.target_at(0).expect("first decode");
    let (d1, _) = decode.target_at(1).expect("second decode");
    assert_ne!(d0, d1, "two distinct decode workers");

    send(&bed, &hand, &moved, proto::Side::Prefill);
    let current = call_decode_away(&bed, moved.id, 128, (d0, d1));
    assert_eq!(current, d1, "deferred call moved decode to d1");
    pass(store);

    let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    let ended = store.expire(after_ttl);
    assert_eq!(
        ended.len(),
        1,
        "deferred decode expires while prefill stays live"
    );
    let sides = store
        .sides(GATEWAY, moved.id)
        .expect("prefill keeps pair on file");
    assert!(
        matches!(sides.record.state, LeaseState::Dispatched { .. }),
        "prefill remains live"
    );
    assert_eq!(
        sides.decode.expect("decode side").state,
        LeaseState::Released(ReleaseReason::Abandoned),
        "expired deferred decode stands abandoned"
    );
    pass(store);

    let mut relabelled = objects.read_row(d1).expect("d1 row").facts;
    relabelled.zone = Some("relabelled".to_owned());
    let change = objects.upsert(store, relabelled, Registrant::Control);
    assert_eq!(change, Some(MembershipChange::Relabelled { id: d1 }));
    stand(objects, store, d0, WorkerStatus::NotReady);
    pass(store);

    let (probe, probe_decode) = filed_pair_frame(&bed, arrival(2));
    assert_eq!(
        probe_decode.expect("issued decode").booked,
        d1,
        "decision after relabel joins the replacement worker load"
    );
    let drop_probe = a_released(probe.id.0);
    lifecycle::released(store, &hand, &drop_probe).expect("the frame reads");
    pass(store);

    let late = sent(&moved, proto::Side::Decode, 0);
    lifecycle::dispatched(store, &hand, &late, after_ttl).expect("the frame reads");
    completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");
    pass(store);

    let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(
        session.take_named(),
        [moved.id.0],
        "blocked arrival evicts the freshly charged decode after expiry replay and relabel"
    );
    let last = given_up(&moved, proto::Side::Decode, d1);
    completed(store, &hand, &last).expect("the frame reads");
    assert_eq!(
        counted_out(store),
        Some(1),
        "replayed decode eviction counted once"
    );
    assert_eq!(
        turned(store, GATEWAY),
        [ticket],
        "ending the replayed decode reopens d1 for the waiting ticket"
    );
}

#[derive(Debug)]
struct PanicOnReplay(Arc<AtomicBool>);

impl Lifecycle for PanicOnReplay {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        assert!(
            !(lease.side == Side::Decode && self.0.load(Ordering::Relaxed)),
            "simulated panic in decode issue replay callback"
        );
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Picker for PanicOnReplay {
    fn name(&self) -> &'static str {
        "panic-on-replay"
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
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[test]
fn a_late_fallback_decode_replay_that_panics_on_issue_does_not_bind_first_worker() {
    for panics in [true, false] {
        let armed = Arc::new(AtomicBool::new(false));
        let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("the pair");
        document.generation = 1;
        document
            .profiles
            .get_mut("decode")
            .expect("decode profile")
            .pick = "panic-on-replay".into();
        let written = serde_json::json!({
            "load_limits": {
                "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
                "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "size": 8,
                "queues": [
                    { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
                    { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
                ],
            },
        });
        let admission = serde_json::from_value(written).expect("well-formed admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let mut catalog = StageRegistry::builtin().holding_requests();
        let flag = Arc::clone(&armed);
        catalog
            .picker("panic-on-replay", move || {
                Box::new(PanicOnReplay(Arc::clone(&flag)))
            })
            .expect("a free name");
        let spec =
            AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates");
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(spec).expect("above the unbound start");
        for name in ["p0", "p1"] {
            side_member(&store, &objects, name, Role::Prefill, None);
        }
        let decodes =
            ["d0", "d1", "d2"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
        MemoryStore::set_term(&store, 1);
        let bed = (store, objects);
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let (moved, _) = pair_of(&bed, 1, true);
        send(&bed, &hand, &moved, proto::Side::Prefill);
        call_decode(&bed, moved.id, 128);
        let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
        let decode = sides.decode.expect("decode side");
        let (first, _) = decode.target_at(0).expect("first decode");
        let (second, _) = decode.target_at(1).expect("second decode");
        assert_ne!(first, second, "two distinct decode targets");
        let third = decodes
            .into_iter()
            .find(|&id| id != first && id != second)
            .expect("unused third decode worker");
        stand(objects, store, third, WorkerStatus::NotReady);
        pass(store);

        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        let ended = store.expire(after_ttl);
        assert_eq!(
            ended.len(),
            1,
            "deferred decode expires while prefill stays live"
        );
        pass(store);

        armed.store(panics, Ordering::Relaxed);
        let fallback = sent(&moved, proto::Side::Decode, 1);
        lifecycle::dispatched(store, &hand, &fallback, after_ttl).expect("the frame reads");
        armed.store(false, Ordering::Relaxed);
        assert_eq!(
            store.stats().lifecycle_faults,
            u64::from(panics),
            "panics={panics}"
        );
        let committed = store
            .sides(GATEWAY, moved.id)
            .expect("pair on file")
            .decode
            .expect("decode side");
        assert_eq!(committed.target, second, "store committed fallback target");
        completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");

        if panics {
            stand(objects, store, second, WorkerStatus::NotReady);
            pass(store);
            let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
            assert!(
                session.take_named().is_empty(),
                "panicked late fallback replay must not advertise target 0 as reclaimable"
            );
        } else {
            stand(objects, store, first, WorkerStatus::NotReady);
            pass(store);
            let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
            assert_eq!(
                session.take_named(),
                [moved.id.0],
                "non-panicking late fallback replay binds fallback worker via OutWord"
            );
            let last = given_up(&moved, proto::Side::Decode, second);
            completed(store, &hand, &last).expect("the frame reads");
            assert_eq!(counted_out(store), Some(1), "fallback replay counted once");
            assert_eq!(
                turned(store, GATEWAY),
                [ticket],
                "ending fallback replay frees fallback worker"
            );
        }
    }
}

#[test]
fn a_replayed_deferred_decode_after_dp_resize_frees_surviving_rank_on_eviction() {
    use crate::{
        store::{LeaseState, MembershipChange, Registrant},
        tracking::lease::ReleaseReason,
    };

    for by_release in [false, true] {
        let document = PolicySpec::pair_presets(TURNS, "least_load").expect("the pair");
        let limits = serde_json::json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(granting(document, limits, true))
            .expect("above the unbound start");
        for name in ["p0", "p1"] {
            side_member(&store, &objects, name, Role::Prefill, None);
        }
        let d0_facts = ranked_facts("d0", Role::Decode, PAIRED, 2, 0);
        let d1_facts = ranked_facts("d1", Role::Decode, PAIRED, 2, 0);
        let d0 = written_ready(&store, &objects, d0_facts.clone());
        let _d1 = written_ready(&store, &objects, d1_facts.clone());
        MemoryStore::set_term(&store, 1);
        let bed = (store, objects);
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let (moved, _) = pair_of(&bed, 1, true);
        let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
        let decode = sides.decode.expect("decode side");
        let (first, second) = (
            decode.target_at(0).expect("first decode").0,
            decode.target_at(1).expect("second decode").0,
        );
        send(&bed, &hand, &moved, proto::Side::Prefill);
        let current = call_decode_away(&bed, moved.id, 128, (first, second));
        assert_eq!(current, second, "deferred call moved decode to second");
        pass(store);

        let sides = store.sides(GATEWAY, moved.id).expect("pair on file");
        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        let ended = store.expire(after_ttl);
        assert_eq!(
            ended.len(),
            1,
            "deferred decode expires while prefill stays live"
        );
        let sides = store
            .sides(GATEWAY, moved.id)
            .expect("prefill keeps pair on file");
        assert!(
            matches!(sides.record.state, LeaseState::Dispatched { .. }),
            "prefill remains live"
        );
        assert_eq!(
            sides.decode.expect("decode side").state,
            LeaseState::Released(ReleaseReason::Abandoned),
            "expired deferred decode stands abandoned"
        );
        pass(store);

        let base_facts = if second == d0 { d0_facts } else { d1_facts };
        let resized = WorkerFacts {
            dp_size: 1,
            dp_rank: 0,
            ..base_facts
        };
        let change = objects.upsert(store, resized, Registrant::Control);
        assert_eq!(change, Some(MembershipChange::Resized { id: second }));
        stand(objects, store, first, WorkerStatus::NotReady);
        pass(store);

        let (probe, probe_decode) = filed_pair_frame(&bed, pair_frame(2, true));
        assert!(
            probe_decode.is_none(),
            "chosen probe joins replacement worker load without charging rank credit"
        );
        let drop_probe = a_released(probe.id.0);
        lifecycle::released(store, &hand, &drop_probe).expect("the frame reads");
        pass(store);

        let late = sent(&moved, proto::Side::Decode, 0);
        lifecycle::dispatched(store, &hand, &late, after_ttl).expect("the frame reads");
        completed(store, &hand, &prefill_ended(&moved)).expect("the prefill ends");
        pass(store);

        let ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
        assert_eq!(
            session.take_named(),
            [moved.id.0],
            "by_release={by_release}: blocked arrival evicts replayed decode after DP resize"
        );
        if by_release {
            let released = abandoned_decode(&moved);
            lifecycle::released(store, &hand, &released).expect("the frame reads");
        } else {
            let last = given_up(&moved, proto::Side::Decode, second);
            completed(store, &hand, &last).expect("the frame reads");
        }
        assert_eq!(
            counted_out(store),
            Some(1),
            "by_release={by_release}: replayed decode eviction counted once"
        );
        assert_eq!(
            turned(store, GATEWAY),
            [ticket],
            "by_release={by_release}: ending replayed decode after DP resize frees surviving rank"
        );
    }
}

fn file_pair_at(bed: &Bed, n: u8, later: bool, at: Instant) -> (Lease, Option<Lease>) {
    filed_frame_at(bed, pair_frame(n, later), 1, at)
        .expect("the store files the leases")
        .expect("a pick")
}

fn swept_booked_on(store: &MemoryStore, at: Instant) -> (Vec<f64>, usize) {
    store.with_snapshot(|world| world.applied().sweep(at));
    booked_on(store)
}

#[test]
fn a_restored_chosen_decode_does_not_deduct_another_send_on_the_same_rank() {
    use crate::{
        service::controller::hello_pages::{
            restore,
            tests::{counted, page, sided},
        },
        store::LeaseState,
    };

    for by_release in [false, true] {
        let bed = one_each_bed(full_document([4, 1]));
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);

        let t0 = Instant::now() + Duration::from_secs(1);
        let (first, first_decode) = file_pair_at(&bed, 1, true, t0);
        assert!(first_decode.is_none(), "first decode starts chosen");
        let sides = store.sides(GATEWAY, first.id).expect("pair on file");
        let decode_side = sides.decode.expect("decode side");
        assert!(decode_side.state.is_chosen(), "decode stands chosen");
        let decode_worker = decode_side.target;
        let decode_key = objects.read_row(decode_worker).expect("row").facts.key;

        let t_expire = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(store.expire(t_expire).len(), 1, "first pair expires");
        assert!(
            store.sides(GATEWAY, first.id).is_none(),
            "expired pair moves to remembered"
        );

        let t_report = t_expire + Duration::from_secs(1);
        let t_restore = t_report + Duration::from_secs(1);
        let mut asserted = sided(first.id.0, proto::Side::Decode);
        asserted.worker_id = decode_worker.0;
        asserted.dispatched = true;
        asserted.lease.as_mut().expect("lease").tokens = first.tokens;
        let mut pages = counted(1, 0);
        pages
            .page(&page(vec![asserted], true))
            .expect("the page reads");
        for step in pages.steps() {
            assert_eq!(
                restore(store, &hand, |_, _| true, step, t_restore),
                1,
                "decode-only Hello restores the remembered Chosen decode"
            );
        }
        let restored = store.sides(GATEWAY, first.id).expect("restored on file");
        assert_eq!(restored.record.state, LeaseState::Completed);
        assert_eq!(
            restored.decode.expect("decode side").state,
            LeaseState::Dispatched { at: t_restore }
        );
        assert_eq!(
            swept_booked_on(store, t_restore),
            (vec![0.0, 1.0], 0),
            "restored Chosen decode credits its rank at original issue time"
        );

        let mut report = one_rank_load(0, 0.0, 0.0);
        report.sampled_at = Some(t_report);
        let loads = LoadSnapshot::from_loads_for_test(vec![(decode_key, report)]);
        store.with_snapshot(|world| world.applied().reported(&loads, t_restore));
        assert_eq!(
            booked_on(store),
            (vec![0.0, 0.0], 0),
            "intervening report past t0 releases the restored Chosen credit"
        );

        let t_second = t_restore + Duration::from_secs(1);
        let (second, second_decode) = file_pair_at(&bed, 2, false, t_second);
        assert_eq!(
            second_decode.expect("second decode issued").booked,
            decode_worker
        );
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            lifecycle::dispatched(store, &hand, &sent(&second, side, 0), t_second)
                .expect("the frame reads");
        }
        assert_eq!(
            swept_booked_on(store, t_second),
            (vec![1.0, 1.0], 0),
            "second send is counted on the same rank"
        );

        if by_release {
            let released = abandoned_decode(&first);
            lifecycle::released(store, &hand, &released).expect("the frame reads");
        } else {
            let ended = given_up(&first, proto::Side::Decode, decode_worker);
            completed(store, &hand, &ended).expect("the frame reads");
        }
        assert_eq!(
            swept_booked_on(store, t_second),
            (vec![1.0, 1.0], 0),
            "by_release={by_release}: ending restored Chosen decode must not deduct another send on the same rank"
        );
        let third_req = Checked::new(pair_frame(3, false)).expect("frame");
        let mut third_taken = taken_at(&third_req, GATEWAY, (t_second, t_second), None);
        third_taken.term = TERM;
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let empty = Arc::new(LoadSnapshot::default());
        let third = store
            .deciding(|world| {
                decide_pair(
                    store,
                    world,
                    objects,
                    &third_taken,
                    &mut frames,
                    &empty,
                    &own,
                )
            })
            .expect("the engine decides")
            .0;
        assert!(
            matches!(third, Decision::Queue(_)),
            "by_release={by_release}: third request stays held while second send remains counted: {third:?}"
        );
    }
}

#[test]
fn a_filed_again_issued_decode_clears_its_replayed_credit_past_an_intervening_report() {
    use crate::store::LeaseState;

    for by_release in [false, true] {
        let bed = one_each_bed(full_document([4, 1]));
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);

        let t0 = Instant::now() + Duration::from_secs(1);
        let (first, first_decode) = file_pair_at(&bed, 1, false, t0);
        let decode_worker = first_decode.expect("first decode starts issued").booked;
        let decode_key = objects.read_row(decode_worker).expect("row").facts.key;
        let sides = store.sides(GATEWAY, first.id).expect("pair on file");
        assert!(
            sides.decode.expect("decode side").state.is_issued(),
            "decode stands issued"
        );

        lifecycle::dispatched(store, &hand, &sent(&first, proto::Side::Prefill, 0), t0)
            .expect("the frame reads");
        completed(store, &hand, &prefill_ended(&first)).expect("the prefill ends");
        let after_prefill = store.sides(GATEWAY, first.id).expect("pair stays on file");
        assert_eq!(after_prefill.record.state, LeaseState::Completed);
        assert!(
            after_prefill.decode.expect("decode side").state.is_issued(),
            "decode still waits issued after prefill ends"
        );

        let t_renew = after_prefill.record.dispatch_deadline + Duration::from_secs(1);
        assert!(
            store.expire(t_renew).is_empty(),
            "unsent decode renews its deadline once after prefill completes"
        );
        let renewed = store
            .sides(GATEWAY, first.id)
            .expect("pair stays on file during renewed deadline");
        let t_expire = renewed.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(
            store.expire(t_expire).len(),
            1,
            "decode expires past its renewed deadline"
        );
        assert!(
            store.sides(GATEWAY, first.id).is_none(),
            "expired pair leaves the file into remembered"
        );
        assert_eq!(
            swept_booked_on(store, t_expire),
            (vec![0.0, 0.0], 0),
            "expired pair leaves no decode credit"
        );

        let t_report = t_expire + Duration::from_secs(1);
        let mut report = one_rank_load(0, 0.0, 0.0);
        report.sampled_at = Some(t_report);
        let loads = LoadSnapshot::from_loads_for_test(vec![(decode_key, report)]);
        store.with_snapshot(|world| world.applied().reported(&loads, t_report));

        let t_replay = t_report + Duration::from_secs(1);
        lifecycle::dispatched(
            store,
            &hand,
            &sent(&first, proto::Side::Decode, 0),
            t_replay,
        )
        .expect("the frame reads");
        let replayed = store
            .sides(GATEWAY, first.id)
            .expect("late decode dispatch files pair again");
        assert_eq!(replayed.record.state, LeaseState::Completed);
        assert_eq!(
            replayed.decode.expect("decode side").state,
            LeaseState::Dispatched { at: t_replay }
        );
        assert_eq!(
            swept_booked_on(store, t_replay),
            (vec![0.0, 1.0], 0),
            "by_release={by_release}: replayed decode credits its rank at replay time"
        );

        if by_release {
            let released = abandoned_decode(&first);
            lifecycle::released(store, &hand, &released).expect("the frame reads");
        } else {
            let ended = given_up(&first, proto::Side::Decode, decode_worker);
            completed(store, &hand, &ended).expect("the frame reads");
        }
        assert_eq!(
            swept_booked_on(store, t_replay),
            (vec![0.0, 0.0], 0),
            "by_release={by_release}: ending filed-again issued decode drops decode limit used back to 0.0"
        );
    }
}

#[derive(Debug)]
struct PanicOnPrefillReplay(Arc<AtomicBool>);

impl Lifecycle for PanicOnPrefillReplay {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        assert!(
            !(lease.side == Side::Prefill && self.0.load(Ordering::Relaxed)),
            "simulated panic in prefill issue replay callback"
        );
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Picker for PanicOnPrefillReplay {
    fn name(&self) -> &'static str {
        "panic-on-prefill-replay"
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
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[test]
fn a_chosen_decode_replay_that_panics_on_prefill_issue_keeps_another_requests_credit() {
    use crate::store::LeaseState;

    for panics in [true, false] {
        let armed = Arc::new(AtomicBool::new(false));
        let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("the pair");
        document.generation = 1;
        document
            .profiles
            .get_mut("prefill")
            .expect("prefill profile")
            .pick = "panic-on-prefill-replay".into();
        let written = serde_json::json!({
            "load_limits": {
                "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
                "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "size": 8,
                "queues": [
                    { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
                    { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
                ],
            },
        });
        let admission = serde_json::from_value(written).expect("well-formed admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let mut catalog = StageRegistry::builtin().holding_requests();
        let flag = Arc::clone(&armed);
        catalog
            .picker("panic-on-prefill-replay", move || {
                Box::new(PanicOnPrefillReplay(Arc::clone(&flag)))
            })
            .expect("a free name");
        let spec =
            AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates");
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(spec).expect("above the unbound start");
        side_member(&store, &objects, "p0", Role::Prefill, None);
        let decode_worker = side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let bed = (store, objects);
        let (store, _) = &bed;
        let hand = open(store, GATEWAY);

        let t0 = Instant::now() + Duration::from_secs(1);
        let (first, first_decode) = file_pair_at(&bed, 1, true, t0);
        assert!(first_decode.is_none(), "first decode starts chosen");
        let sides = store.sides(GATEWAY, first.id).expect("pair on file");
        let t_expire = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(store.expire(t_expire).len(), 1, "first pair expires");
        assert_eq!(swept_booked_on(store, t_expire), (vec![0.0, 0.0], 0));

        let t_live = t_expire + Duration::from_secs(1);
        let (live, live_decode) = file_pair_at(&bed, 2, false, t_live);
        assert_eq!(
            live_decode.expect("live decode issued").booked,
            decode_worker
        );
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            lifecycle::dispatched(store, &hand, &sent(&live, side, 0), t_live)
                .expect("the frame reads");
        }
        assert_eq!(
            swept_booked_on(store, t_live),
            (vec![1.0, 1.0], 0),
            "live request occupies 1 decode send on the shared rank"
        );

        let t_replay = t_live + Duration::from_secs(1);
        armed.store(panics, Ordering::Relaxed);
        lifecycle::dispatched(
            store,
            &hand,
            &sent(&first, proto::Side::Decode, 0),
            t_replay,
        )
        .expect("the frame reads");
        armed.store(false, Ordering::Relaxed);
        assert_eq!(
            store.stats().lifecycle_faults,
            u64::from(panics),
            "panics={panics}"
        );
        let replayed = store.sides(GATEWAY, first.id).expect("replayed on file");
        assert_eq!(
            replayed.decode.expect("decode side").state,
            LeaseState::Dispatched { at: t_replay }
        );
        assert_eq!(
            swept_booked_on(store, t_replay),
            (vec![1.0, 2.0], 0),
            "panics={panics}: chosen-decode replay must count dispatch exactly once"
        );

        let ended = given_up(&first, proto::Side::Decode, decode_worker);
        completed(store, &hand, &ended).expect("the frame reads");
        assert_eq!(
            swept_booked_on(store, t_replay),
            (vec![1.0, 1.0], 0),
            "panics={panics}: completing replayed decode must not deduct the other live request's credit"
        );

        let live_done = given_up(&live, proto::Side::Decode, decode_worker);
        completed(store, &hand, &live_done).expect("the frame reads");
        assert_eq!(
            swept_booked_on(store, t_replay),
            (vec![1.0, 0.0], 0),
            "panics={panics}: completing the live decode returns decode credit to 0.0"
        );
    }
}

#[test]
fn a_late_decode_first_dispatch_revives_only_decode_preemption_credit_until_prefill_dispatches() {
    let bed = one_each_bed(full_document([1, 4]));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);

    let (revived, decode) = pair_of(&bed, 1, false);
    assert!(decode.is_some(), "decode issued with prefill");
    assert_eq!(kept_outs(store), 1, "offer kept after filing");
    let sides = store.sides(GATEWAY, revived.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(after_ttl).len(), 1, "pair expires");
    assert_eq!(kept_outs(store), 0, "expiry drops offer");
    pass(store);

    let (holder, holder_decode) = pair_of(&bed, 2, false);
    assert!(holder_decode.is_some(), "holder decode issued");
    send(&bed, &hand, &holder, proto::Side::Prefill);
    send(&bed, &hand, &holder, proto::Side::Decode);
    pass(store);
    assert_eq!(booked_on(store).0, [1.0, 1.0]);

    let t_revive = after_ttl + Duration::from_secs(1);
    lifecycle::dispatched(
        store,
        &hand,
        &sent(&revived, proto::Side::Decode, 0),
        t_revive,
    )
    .expect("late decode-first dispatch reads");
    pass(store);
    assert_eq!(kept_outs(store), 2, "revived pair is listed");
    assert_eq!(
        booked_on(store).0,
        [1.0, 2.0],
        "decode-first revival holds only decode capacity while prefill waits"
    );

    let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(
        session.take_named(),
        [holder.id.0],
        "prefill arrival must not evict decode-first revived pair while its prefill still waits"
    );

    let bed = one_each_bed(full_document([1, 4]));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let (revived, decode) = pair_of(&bed, 1, false);
    let decode = decode.expect("decode issued with prefill");
    let sides = store.sides(GATEWAY, revived.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(after_ttl).len(), 1);
    let t_revive = after_ttl + Duration::from_secs(1);
    lifecycle::dispatched(
        store,
        &hand,
        &sent(&revived, proto::Side::Decode, 0),
        t_revive,
    )
    .expect("late decode-first dispatch reads");
    lifecycle::dispatched(
        store,
        &hand,
        &sent(&revived, proto::Side::Prefill, 0),
        t_revive + Duration::from_millis(100),
    )
    .expect("subsequent prefill dispatch reads");
    pass(store);
    assert_eq!(
        booked_on(store).0,
        [1.0, 1.0],
        "prefill dispatch restores prefill capacity"
    );
    let ticket = ticket_of(&pair_answered(&bed, arrival(2), false));
    assert_eq!(
        session.take_named(),
        [revived.id.0],
        "prefill dispatch restores revived pair to the prefill eviction listing"
    );
    completed(
        store,
        &hand,
        &given_up(&revived, proto::Side::Prefill, revived.booked),
    )
    .expect("revived prefill ends");
    completed(
        store,
        &hand,
        &given_up(&revived, proto::Side::Decode, decode.booked),
    )
    .expect("revived decode ends");
    assert_eq!(counted_out(store), Some(1));
    assert_eq!(turned(store, GATEWAY), [ticket]);
    assert_eq!(kept_outs(store), 0);

    let bed = one_each_bed(full_document([4, 1]));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let (revived, _) = pair_of(&bed, 1, false);
    let sides = store.sides(GATEWAY, revived.id).expect("pair on file");
    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(after_ttl).len(), 1);
    lifecycle::dispatched(
        store,
        &hand,
        &sent(&revived, proto::Side::Decode, 0),
        after_ttl + Duration::from_secs(1),
    )
    .expect("late decode-first dispatch reads");
    pass(store);
    assert_eq!(booked_on(store).0, [0.0, 1.0]);
    let _ticket = ticket_of(&pair_answered(&bed, arrival(2), false));
    assert_eq!(
        session.take_named(),
        [revived.id.0],
        "decode-first revival keeps decode preemption eligibility"
    );
}

#[test]
fn a_restored_waiting_pair_filed_by_prefill_clears_its_decode_credit_past_an_intervening_report() {
    use crate::{
        service::controller::hello_pages::{
            restore,
            tests::{counted, page, sided},
        },
        store::LeaseState,
    };

    for by_release in [false, true] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(full_document([4, 1]))
            .expect("above the unbound start");
        let prefill_worker = side_member(&store, &objects, "p0", Role::Prefill, None);
        let decode_worker = side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let decode_key = objects.read_row(decode_worker).expect("row").facts.key;
        let bed = (store, objects);
        let (store, _) = &bed;
        let hand = open(store, GATEWAY);

        let t_warm = Instant::now();
        let (warm, _) = file_pair_at(&bed, 99, false, t_warm);
        lifecycle::released(store, &hand, &a_released(warm.id.0)).expect("warmup release reads");
        assert_eq!(swept_booked_on(store, t_warm), (vec![0.0, 0.0], 0));

        let t_restore = t_warm + Duration::from_secs(1);
        let mut prefill_page = sided(1, proto::Side::Prefill);
        prefill_page.worker_id = prefill_worker.0;
        prefill_page.dispatched = false;
        let mut decode_page = sided(1, proto::Side::Decode);
        decode_page.worker_id = decode_worker.0;
        decode_page.dispatched = false;
        let mut pages = counted(2, 0);
        pages
            .page(&page(vec![prefill_page, decode_page], true))
            .expect("the page reads");
        for step in pages.steps() {
            assert_eq!(
                restore(store, &hand, |_, _| true, step, t_restore),
                2,
                "waiting pair restored into remembered"
            );
        }
        assert!(store.sides(GATEWAY, LeaseId(1)).is_none());
        assert_eq!(swept_booked_on(store, t_restore), (vec![0.0, 0.0], 0));

        let t_report = t_restore + Duration::from_secs(1);
        let mut report = one_rank_load(0, 0.0, 0.0);
        report.sampled_at = Some(t_report);
        let loads = LoadSnapshot::from_loads_for_test(vec![(decode_key, report)]);
        store.with_snapshot(|world| world.applied().reported(&loads, t_report));

        let t_prefill = t_report + Duration::from_secs(1);
        let prefill_sent = proto::Dispatched {
            lease_id: 1,
            side: proto::Side::Prefill.into(),
            target_index: 0,
            since_decision_micros: 0,
        };
        lifecycle::dispatched(store, &hand, &prefill_sent, t_prefill).expect("the frame reads");
        assert_eq!(
            swept_booked_on(store, t_prefill),
            (vec![1.0, 1.0], 0),
            "by_release={by_release}: prefill replay counts decode at t_prefill"
        );

        let t_decode = t_prefill + Duration::from_millis(100);
        if by_release {
            let release = proto::Released {
                side: proto::Side::Decode.into(),
                reason: Reason::Abandoned.into(),
                ..a_released(1)
            };
            lifecycle::released(store, &hand, &release).expect("the frame reads");
        } else {
            let decode_sent = proto::Dispatched {
                lease_id: 1,
                side: proto::Side::Decode.into(),
                target_index: 0,
                since_decision_micros: 0,
            };
            lifecycle::dispatched(store, &hand, &decode_sent, t_decode).expect("the frame reads");
            let sides = store.sides(GATEWAY, LeaseId(1)).expect("pair on file");
            assert_eq!(
                sides.decode.expect("decode side").state,
                LeaseState::Dispatched { at: t_decode }
            );
            let ended = proto::Completed {
                side: proto::Side::Decode.into(),
                status: 499,
                class: Class::Cancelled.into(),
                ttft_micros: 0,
                tokens_in: 0,
                tokens_out: 0,
                ..a_completed(1, decode_worker)
            };
            completed(store, &hand, &ended).expect("the frame reads");
        }
        assert_eq!(
            swept_booked_on(store, t_decode),
            (vec![1.0, 0.0], 0),
            "by_release={by_release}: ending decode counted at t_prefill clears its credit past report at t_report"
        );
    }
}
