//! An encode request under a limit of tokens of its binding's admission, in
//! a host's own process. The limits' step keeps the word of the request's
//! charge under its pair's lease, and the good end of the pair's decode
//! settles each limit that charged it: the output's tokens and the prompt's
//! true count, less the charge. A pair's own cases stand with the limits'
//! (tests/unit/engine/in_process/admitted/limits).

use serde_json::{json, Value};

use super::{
    admitted::{admitting, by_turns, load_limited},
    *,
};
use crate::{
    engine::{
        decision::ADMISSION_LIMIT,
        framework::admission::booked::tests::{booked, charged},
    },
    tracking::lease::{Outcome, Side},
};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// What the caller says of its one encoder and of its two prefills.
const SAID: Said<'static> = (&[PLAIN; 1], &[1; 2]);

/// An admission that is on, with one limit by admission in `enforce`: sixty
/// tokens a minute, so a token fills again in a second.
fn sixty() -> Value {
    let limits = json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]);
    json!({ "enabled": true, "rate_limits": limits })
}

/// The request's one item.
fn item() -> EncodeItems<'static> {
    EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    }
}

/// A good end that states `tokens_in` tokens of its prompt, `tokens_cached`
/// of them from a cache, and `tokens_out` of its answer.
fn good(tokens_in: u32, tokens_cached: u32, tokens_out: u32) -> Outcome {
    Outcome {
        tokens_in,
        tokens_out,
        tokens_cached,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// One request over the lists of `three`, of a body that its host sizes at
/// `body_tokens` tokens, with `encode` its items.
fn sized<'a>(
    three: &'a Three,
    body_tokens: u32,
    encode: Option<EncodeItems<'static>>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        priority: -100,
        body_tokens,
        encode,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three.lists(SAID)))
    }
}

/// The tokens that the first limit of the admission `batch` has spent, how
/// many requests its engine keeps the word of a charge for, and how many
/// book a part.
fn stands(engine: &InProcess) -> (f64, usize, usize) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    let spent = admitted.limits_of(0)[0].spent(0);
    let spent = spent.expect("a limit by admission");
    (spent, charged(admitted), booked(admitted))
}

/// Holds that `spent` stands at `tokens`, less what the refill gave back
/// since: these cases run on the engine's own clock, and five seconds of it
/// give five tokens back.
#[track_caller]
fn about(spent: f64, tokens: f64) {
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

/// Whether a call answered the limits' shed.
fn limited(answer: Result<Placement<'_>, Unplaced>) -> bool {
    let shed = answer.map(drop).err();
    matches!(shed, Some(Unplaced::Shed { emptied_by, .. }) if emptied_by == ADMISSION_LIMIT)
}

/// An encode request is charged once and trued up once, at its pair's
/// decode side's end: that side states the request's tokens. The prefill's
/// end leaves the word where it stands, under the pair's lease. So it is
/// with an item as with none: three lists with no item take the pair's
/// road.
#[test]
fn an_encode_request_is_trued_up_at_its_decodes_end() {
    for encode in [Some(item()), None] {
        let engine = admitting(by_turns(), sixty());
        let three = Three::of([2, 2, 1], |_, _| false);
        let request = sized(&three, 40, encode);
        let mut placed = engine.place(&request).expect("the budget has room");
        let (spent, kept, _) = stands(engine);
        about(spent, 40.0);
        assert_eq!(kept, 1, "one word a request");
        placed.sent(Side::Prefill);
        placed.ended(Side::Prefill, good(10, 0, 0));
        let (spent, kept, _) = stands(engine);
        about(spent, 40.0);
        assert_eq!(kept, 1, "the prefill states no token of the request");
        placed.sent(Side::Decode);
        // A prompt of ten tokens and an answer of five: 25 under the charge.
        placed.ended(Side::Decode, good(10, 0, 5));
        let (spent, kept, _) = stands(engine);
        about(spent, 15.0);
        assert_eq!(kept, 0, "the decode's end took the word");
    }
}

/// The charge stands at every other end, as a pair's does: a decode's end
/// that failed keeps it, and so does a request given up ahead of its send.
/// Each takes the word, and no record is left.
#[test]
fn an_encode_requests_end_that_is_not_good_keeps_its_charge() {
    let after = |ends: fn(Placement<'_>)| {
        let engine = admitting(by_turns(), sixty());
        let three = Three::of([2, 2, 1], |_, _| false);
        let request = sized(&three, 40, Some(item()));
        ends(engine.place(&request).expect("the budget has room"));
        stands(engine)
    };
    let (spent, kept, _) = after(|mut placed| {
        placed.sent(Side::Prefill);
        placed.sent(Side::Decode);
        let failed = Outcome {
            tokens_in: 10,
            tokens_out: 5,
            ..Outcome::reported(500, TransportClass::ServerError)
        };
        placed.ended(Side::Decode, failed);
    });
    about(spent, 40.0);
    assert_eq!(kept, 0, "a failed end takes the word untrued");
    let (spent, kept, _) = after(|_given_up| {});
    about(spent, 40.0);
    assert_eq!(kept, 0, "a release takes the word untrued");
}

/// A call that decides again charges its request once. The first decision
/// takes an encoder whose breaker is open, so the call gives it up, and its
/// word goes with its lease. The later decision takes the word made again,
/// and the end of the pair that is sent trues the request up.
#[test]
fn an_encode_requests_call_that_decides_again_is_trued_up_once() {
    let engine = admitting(keeping(), sixty());
    let three = Three::of([1, 1, 2], |_, _| false);
    // The first encoder holds fewer requests, and its breaker is open.
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let request = PlaceRequest {
        body_tokens: 40,
        ..asking(three.lists((&[PLAIN; 2], &[1])), item())
    };
    let mut placed = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placed), (0, 0, vec![1]), "decided again");
    let (spent, kept, _) = stands(engine);
    about(spent, 40.0);
    assert_eq!(kept, 1, "two decisions, one charge and one word");
    placed.sent(Side::Prefill);
    placed.sent(Side::Decode);
    placed.ended(Side::Decode, good(10, 0, 5));
    let (spent, kept, _) = stands(engine);
    about(spent, 15.0);
    assert_eq!(kept, 0);
}

/// An encode request that books its part keeps the word of its charge with
/// its booking, under its pair's lease: at a `share` under 1 an admission
/// under `count-only` keeps a booking. The prefill's send ends the booking
/// and leaves the word, and the decode's end trues the limit up.
#[test]
fn a_booked_encode_request_keeps_its_word_with_its_booking() {
    // Two prefills of two sends each: this host's half of that room is two.
    let load_limits = json!([{ "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 2 }]);
    let mut written = load_limited(load_limits);
    written["share"] = json!(0.5);
    // A hundred and twenty tokens a minute: this host's half is sixty.
    written["rate_limits"] =
        json!([{ "by": "admission", "tokens_per_minute": 120, "mode": "enforce" }]);
    let engine = admitting(by_turns(), written);
    let three = Three::of([2, 2, 1], |_, _| false);
    let request = sized(&three, 40, Some(item()));
    let mut placed = engine.place(&request).expect("room in both");
    let (spent, kept, booked) = stands(engine);
    about(spent, 40.0);
    assert_eq!((kept, booked), (1, 1), "the word beside the booking");
    placed.sent(Side::Prefill);
    assert_eq!(stands(engine).1, 1, "the word outlasts the booking");
    placed.sent(Side::Decode);
    placed.ended(Side::Decode, good(10, 0, 5));
    let (spent, kept, booked) = stands(engine);
    about(spent, 15.0);
    assert_eq!((kept, booked), (0, 0));
}

/// A kind's budget of an admission that an `epd` binding names is corrected
/// at an encode request's end, by the three counts that end states. The
/// body is charged to the uncached budget whole, and a second body has no
/// room. The first end states that most of its prompt came from a cache:
/// the uncached budget gets that part back, and the same body is placed. A
/// long answer then takes the output's budget into debt, and the next
/// request is refused.
#[test]
fn a_kinds_budget_is_corrected_at_an_encode_requests_end() {
    // A minute's budgets: a hundred uncached tokens, a thousand cached,
    // thirty of output.
    let limits = json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 100,
        "cached_tokens_per_minute": 1000,
        "output_tokens_per_minute": 30,
        "mode": "enforce"
    }]);
    let engine = admitting(
        by_turns(),
        json!({ "enabled": true, "rate_limits": limits }),
    );
    let three = Three::of([2, 2, 1], |_, _| false);
    let place = |body_tokens: u32| engine.place(&sized(&three, body_tokens, Some(item())));
    let ends = |mut placed: Placement<'_>, outcome: Outcome| {
        placed.sent(Side::Prefill);
        placed.sent(Side::Decode);
        placed.ended(Side::Decode, outcome);
    };
    let first = place(60).expect("room");
    // Forty uncached tokens are left: a second body of sixty has none.
    assert!(limited(place(60)), "the uncached budget has no room");
    // Fifty-five of the first prompt's sixty tokens were cached.
    ends(first, good(60, 55, 5));
    let second = place(60).expect("the cached part came back");
    // An answer of a hundred tokens: over seventy of debt, on thirty a
    // minute.
    ends(second, good(60, 0, 100));
    assert!(limited(place(1)), "the output budget is in debt");
}
