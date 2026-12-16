//! In process, the pair lease keeps the request's charge record. A successful decode
//! settles each limit that charged it against actual prompt and output tokens. The prefill
//! end leaves the record intact even when it reports tokens, with or without items.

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

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

const SAID: Said<'static> = (&[PLAIN; 1], &[1; 2]);

fn sixty() -> Value {
    let limits = json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]);
    json!({ "rate_limits": limits })
}

fn item() -> EncodeItems<'static> {
    EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    }
}

/// `tokens_cached` is part of `tokens_in`.
fn good(tokens_in: u32, tokens_cached: u32, tokens_out: u32) -> Outcome {
    Outcome {
        tokens_in,
        tokens_out,
        tokens_cached,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// `body_tokens` is the host's estimate.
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

/// Tokens spent in the first limit, requests with charge records and requests with bookings.
fn stands(engine: &InProcess) -> (f64, usize, usize) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    let spent = admitted.limits_of(0)[0].spent(0);
    let spent = spent.expect("a limit by admission");
    (spent, charged(admitted), booked(admitted))
}

/// Allow five seconds of refill on the engine clock at one token per second.
#[track_caller]
fn about(spent: f64, tokens: f64) {
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

fn limited(answer: Result<Placement<'_>, Unplaced>) -> bool {
    let shed = answer.map(drop).err();
    matches!(shed, Some(Unplaced::Shed { emptied_by, .. }) if emptied_by == ADMISSION_LIMIT)
}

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
        placed.ended(Side::Decode, good(10, 0, 5));
        let (spent, kept, _) = stands(engine);
        about(spent, 15.0);
        assert_eq!(kept, 0, "the decode's end took the word");
    }
}

/// A failed decode and a release before send both clear the record without refunding the charge.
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

/// Giving up the first decision on the lighter encoder's open breaker releases its lease
/// and record. The next decision recreates the record for the same charge.
#[test]
fn an_encode_requests_call_that_decides_again_is_trued_up_once() {
    let engine = admitting(keeping(), sixty());
    let three = Three::of([1, 1, 2], |_, _| false);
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

/// With a share below one, even `count-only` can book room. The prefill send ends the
/// booking while the charge record stays with the lease.
#[test]
fn a_booked_encode_request_keeps_its_word_with_its_booking() {
    // This host's half covers two prefill sends.
    let load_limits =
        json!({ "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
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

/// The full body starts in the uncached budget. Decode usage moves cached tokens to their
/// own budget and can put output into debt, blocking even a one-token request.
#[test]
fn a_kinds_budget_is_corrected_at_an_encode_requests_end() {
    let limits = json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 100,
        "cached_tokens_per_minute": 1000,
        "output_tokens_per_minute": 30,
        "mode": "enforce"
    }]);
    let engine = admitting(by_turns(), json!({ "rate_limits": limits }));
    let three = Three::of([2, 2, 1], |_, _| false);
    let place = |body_tokens: u32| engine.place(&sized(&three, body_tokens, Some(item())));
    let ends = |mut placed: Placement<'_>, outcome: Outcome| {
        placed.sent(Side::Prefill);
        placed.sent(Side::Decode);
        placed.ended(Side::Decode, outcome);
    };
    let first = place(60).expect("room");
    assert!(limited(place(60)), "the uncached budget has no room");
    ends(first, good(60, 55, 5));
    let second = place(60).expect("the cached part came back");
    ends(second, good(60, 0, 100));
    assert!(limited(place(1)), "the output budget is in debt");
}
