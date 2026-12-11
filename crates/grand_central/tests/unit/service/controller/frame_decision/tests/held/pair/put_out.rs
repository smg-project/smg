//! The cases of a pair that its controller puts out (`can_preempt`). A
//! pair stands on its controller's list once, under its lease's one id,
//! from the first send heard of it to its last word. They cover the
//! arrival that names it, a side's word that leaves the other in flight,
//! the decode's completion that is no giving-up, a decode that stands
//! chosen, and a pair given up a side at a time: its last word restates
//! the workers of both its sides.

use super::{
    super::put_out::{counted_out, granting, pass, session_of, tries, turned},
    *,
};
use crate::{service::proto::completed::Class, store::Hand};

/// A store of two prefills and two decodes ([`pair_bed`]) under the stock
/// pair of the presets that take turns, as generation 1. Its admission
/// holds every band under zero, and a queue of its scheduler gives the
/// bands from -10 to -1 the right to put a placed request of a lower band
/// out ([`granting`]). A prefill counts one send, under a load limit that
/// reopens at a quarter of its ceiling, and a decode four: two pairs fill
/// the prefills.
fn full_at_two_pairs() -> Bed {
    full_at([1, 4])
}

/// [`full_at_two_pairs`] with the two ceilings turned: a prefill counts
/// four sends and a decode one, so two pairs fill the decodes.
fn full_at_two_decodes() -> Bed {
    full_at([4, 1])
}

/// The store of [`full_at_two_pairs`] under load limits that count
/// `sends[0]` sends a prefill and `sends[1]` a decode.
fn full_at(sends: [u32; 2]) -> Bed {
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
    pair_bed(granting(document, load_limits, true))
}

/// The frame of the pair `n` at its prefill in the band -5: an arrival of
/// a band that the first queue of [`full_at_two_pairs`] holds.
fn arrival(n: u8) -> proto::DecideRequest {
    let mut frame = pair_frame(n, false);
    frame.facts.as_mut().expect("the frame's facts").priority = -5;
    frame
}

/// The pair `n` of the band -100 as a deciding thread files it: the
/// prefill side's lease, and the decode side's where it was issued. Where
/// `later`, the decode side stands chosen and no lease comes for it.
fn pair_of(bed: &Bed, n: u8, later: bool) -> (Lease, Option<Lease>) {
    let filed = filed_pair(bed, (n, later), 1).expect("the store files the leases");
    filed.expect("a pick")
}

/// The send of `side` of the pair's lease `lease`, as its gateway's frame
/// says it.
fn send(bed: &Bed, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = sent(lease, side, 0);
    lifecycle::dispatched(&bed.0, hand, &frame, Instant::now()).expect("the frame reads");
}

/// The pairs 1 and 2 of the band -100, each filed and its prefill then
/// sent, in that order: the prefills' load limit is full.
fn two_sent(bed: &Bed, hand: &Hand, later: bool) -> [(Lease, Option<Lease>); 2] {
    [1, 2].map(|n| {
        let pair = pair_of(bed, n, later);
        send(bed, hand, &pair.0, proto::Side::Prefill);
        pair
    })
}

/// The end of `side` of the pair's lease `lease` on `served`, as its host
/// says a side that it gave up behind its send: cancelled, with no time to
/// a first token.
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

/// A pair stands on its controller's list from the first send heard of
/// it, under its lease's one id. Of two pairs that fill the prefills, one
/// sent its prefill and the other was only filed. An arrival of a band
/// with the right names the one that was sent, once, and nobody is
/// counted as put out yet.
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

/// A pair that its host gives up between its two sends says two words:
/// its prefill ends cancelled, and its decode is released as abandoned.
/// The first leaves the decode issued, and moves nothing. The second is
/// the pair's last word. The pair is counted as put out there, once, and
/// its room goes to the arrival's ticket in that call. The prefill's send
/// ended a word before, and stood in its worker's sums since: the last
/// word restates the workers of both sides, the prefill's too.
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

/// A pair whose decode ends as a request that ran leaves the list at that
/// word: a byte of its answer went, and nobody puts it out from there. A
/// try that named it is lost. Its host then ends the prefill by a
/// completion of the class cancelled, which is the pair's last word:
/// nothing is counted as put out, and no room is owed.
#[test]
fn a_pair_whose_decode_sent_a_byte_is_put_out_by_nobody() {
    let bed = full_at_two_pairs();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let [_, (named, decode)] = two_sent(&bed, &hand, false);
    let decode = decode.expect("the decode is issued with its prefill");
    send(&bed, &hand, &named, proto::Side::Decode);
    let _ticket = ticket_of(&pair_answered(&bed, arrival(3), false));
    assert_eq!(session.take_named(), [named.id.0]);

    let ran = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(named.id.0, decode.booked)
    };
    completed(store, &hand, &ran).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 1], "the try was lost to a first byte");
    let prefill = given_up(&named, proto::Side::Prefill, named.booked);
    completed(store, &hand, &prefill).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 1], "the pair left the list before");
    assert_eq!(counted_out(store), None, "a byte of its answer went");
    pass(store);
    assert!(turned(store, GATEWAY).is_empty(), "no room is owed");
}

/// A pair that sends its decode later stands chosen on that side. Its
/// prefill's end takes the chosen decode with it, so that end is the
/// pair's last word: a named pair whose prefill ends cancelled, with no
/// time to a first token, was put out. The pair's whole part leaves with
/// that word, so the arrival's ticket takes the room in the call that
/// hears it.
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

/// A pair that its host gives up behind both its sends ends a side at a
/// time: its prefill ends cancelled beside a decode in flight, and its
/// decode then ends cancelled with no time to a first token. The second
/// is the pair's last word, and the pair is counted as put out there. The
/// prefill's send ended a word before, and stands in its worker's sums
/// until a restate. The last word restates the workers of both sides, so
/// the arrival's ticket takes the room in that call: here over the
/// prefills, which the two pairs filled.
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

/// A word or a call of a pair's decode side.
#[derive(Clone, Copy, Debug)]
enum Decodes {
    /// A dispatch under an index its pick holds no target at.
    Nowhere,
    /// A dispatch to the pick's first target.
    Sent,
    /// A decode call that issues the side.
    Called,
}

/// Of two pairs, an arrival names the newer where its row left its decode counted, else has room.
#[test]
fn a_listed_pair_holds_the_decodes_while_the_counts_hold_its_decode() {
    use Decodes::{Called, Nowhere, Sent};
    // Whether the decode is issued with its prefill, its side's words, whether the counts hold it.
    let rows: [(bool, &[Decodes], bool); 11] = [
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
    ];
    for (issued, words, held) in rows {
        let bed = full_at_two_decodes();
        let (store, objects) = (&bed.0, &bed.1);
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);
        let [(older, _), (newer, _)] = two_sent(&bed, &hand, !issued);
        send(&bed, &hand, &older, proto::Side::Decode);
        for word in words {
            match word {
                Nowhere => {
                    let frame = sent(&newer, proto::Side::Decode, 5);
                    let read = lifecycle::dispatched(store, &hand, &frame, Instant::now());
                    read.expect("the frame reads");
                }
                Sent => send(&bed, &hand, &newer, proto::Side::Decode),
                Called => {
                    let mut call = at_call(2, newer.id, WireModes::NONE, None);
                    call.facts.as_mut().expect("the frame's facts").priority = -100;
                    call.holds_requests = true;
                    let (_, side) = leased_call(store, objects, call, Instant::now());
                    assert!(side.is_some(), "{words:?}: the call issues the side");
                }
            }
        }

        let answer = pair_answered(&bed, arrival(3), false);
        let named = session.take_named();
        if held {
            assert_eq!(named, [newer.id.0], "{issued} {words:?}: {answer:?}");
        } else {
            assert!(answer.pick().is_some(), "{issued} {words:?}: {answer:?}");
            assert!(named.is_empty(), "{issued} {words:?}: {named:?}");
        }
    }
}

/// The last word of a pair that was put out restates its decode's worker
/// too. Two pairs fill the decodes here, each sent on both its sides. The
/// pair that the arrival names is given up a side at a time, and its
/// decode's end is its last word: that send leaves its worker's sums at
/// the word's restate, and the arrival's ticket takes the room in that
/// call.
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
