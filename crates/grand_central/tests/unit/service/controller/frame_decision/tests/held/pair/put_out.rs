//! The controller lists an eligible pair once by lease ID on its first reported send. A decode
//! completion that fails `sent_no_byte` removes it even if the prefill is still running.
//! Successful preemption counts once at the pair's last event. The controller must refresh both
//! workers' sums before offering the first ticket room in that call. One sum may still include
//! a send that ended earlier on the other side.

use super::{
    super::put_out::{counted_out, granting, pass, session_of, tries, turned},
    *,
};
use crate::{service::proto::completed::Class, store::Hand};

/// Two pairs fill the prefill pool. The prefill limit reopens at 25% of its ceiling.
fn full_at_two_pairs() -> Bed {
    full_at([1, 4])
}

/// Two pairs fill the decode pool instead.
fn full_at_two_decodes() -> Bed {
    full_at([4, 1])
}

/// `sends` gives per-worker limits in prefill, decode order. `granting` sets the priorities.
fn full_at(sends: [u32; 2]) -> Bed {
    pair_bed(full_document(sends))
}

/// Doubling the per-worker limits preserves each pool's capacity.
fn one_each_full_at(sends: [u32; 2]) -> Bed {
    one_each_bed(full_document(sends.map(|sends| sends * 2)))
}

fn full_document(sends: [u32; 2]) -> AppliedSpec {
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
    granting(document, load_limits, true)
}

/// Priority -5 falls in the queue that can preempt under `granting` with `right` set.
pub(super) fn arrival(n: u8) -> proto::DecideRequest {
    let mut frame = pair_frame(n, false);
    frame.facts.as_mut().expect("the frame's facts").priority = -5;
    frame
}

/// With `later`, the decode is chosen but has no lease yet.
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

/// Cancellation with zero time to first token represents giving up after dispatch.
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

/// Between sends, cancelling the prefill leaves the issued decode on the list.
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
    assert!(session.take().is_empty(), "the last word owes no turn");
    pass(store);
    assert_eq!(session.take(), [ticket], "one prefill has room again");
}

/// With the decode still chosen, cancelling the prefill before its first byte ends the pair.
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
fn a_pair_given_up_a_side_at_a_time_hands_its_room_on_at_its_last_word() {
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
    assert!(turned(store, GATEWAY).is_empty(), "the pair runs on");

    let last = given_up(&named, proto::Side::Decode, decode.booked);
    completed(store, &hand, &last).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "the pair's last word");
    assert_eq!(tries(store), [0, 1, 0], "the try put the pair out");
    assert_eq!(
        turned(store, GATEWAY),
        [ticket],
        "the prefill's worker is restated at the decode's word"
    );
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
    /// A dispatch under an index its pick holds no target at.
    Nowhere,
    /// A dispatch to the pick's first target.
    Sent,
    /// A decode call that issues the side.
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
