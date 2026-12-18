//! Here the profile places a new key's decode. Later decodes follow the pin without notifying
//! the profile. A kept decode issued with the prefill or by a call stays booked until its own
//! dispatch, completion or release, even if the prefill ends first.
//! Admission counts the send on dispatch to a picked target. For a still-chosen decode that
//! dispatch also issues it. An invalid index can mark an issued decode dispatched without a
//! counted send. Completion and release must check the side's record to spare other sends.

use super::*;
use crate::{
    document::{Assignment, RulePlaced},
    service::controller::hello_pages,
    store::{Hand, LeaseState},
};

const KEY: u64 = 7;

/// Negative priorities can wait. The session rule applies only to the decode.
fn kept_document(generation: u64, capacity: u32) -> AppliedSpec {
    kept_under(generation, pool_load_limits(capacity))
}

fn kept_under(generation: u64, load_limits: serde_json::Value) -> AppliedSpec {
    holding_with(
        kept_policy(generation),
        load_limits,
        StageRegistry::builtin(),
    )
}

fn kept_policy(generation: u64) -> PolicySpec {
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
    let rule = rule.expect("the pair's rule");
    rule.assignment = Assignment::Delegate;
    rule.rule_placed = RulePlaced::Untold;
    rule.sides = Some(vec!["decode".to_owned()]);
    document.generation = generation;
    document
}

fn kept_pairs(capacity: u32) -> Bed {
    pair_bed(kept_document(1, capacity))
}

/// Lease order matches `filed_pair`.
fn filed_keyed((store, objects): &Bed, (n, later): (u8, bool)) -> (Lease, Option<Lease>) {
    let frame = keyed(pair_frame(n, later), KEY);
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide_pair(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(store, world, objects, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the leases").expect("a pick")
}

fn goes(store: &MemoryStore, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = sent(lease, side, 0);
    lifecycle::dispatched(store, hand, &frame, Instant::now()).expect("the frame reads");
}

/// Establish the decode pin with one send per pool and no outstanding booking.
fn pinned(bed: &Bed, hand: &Hand) {
    let store = &bed.0;
    let (first, decode) = filed_keyed(bed, (1, false));
    assert!(decode.is_some(), "the decode is issued with its prefill");
    let told = store
        .sides(GATEWAY, first.id)
        .and_then(|sides| sides.decode);
    assert!(!told.expect("a pair's lease").untold, "a new key");
    goes(store, hand, &first, proto::Side::Prefill);
    goes(store, hand, &first, proto::Side::Decode);
    assert_eq!(
        booked_on(store),
        (vec![1.0, 1.0], 0),
        "the key's first pair"
    );
}

/// The flag says whether the session rule kept this decode from the profile.
fn decode_of(store: &MemoryStore, lease: &Lease) -> (bool, LeaseState) {
    let sides = store
        .sides(GATEWAY, lease.id)
        .expect("the lease is on file");
    let decode = sides.decode.expect("a pair's lease");
    (decode.untold, decode.state)
}

#[test]
fn a_kept_decode_a_call_issues_books_on_to_its_dispatch() {
    let bed = kept_pairs(4);
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (pair, decode) = filed_keyed(&bed, (2, true));
    assert_eq!(decode, None, "the decode side stands chosen");
    assert_eq!(decode_of(store, &pair), (true, LeaseState::Chosen));
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 1), "both parts book");
    goes(store, &hand, &pair, proto::Side::Prefill);
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 1),
        "the prefill is a send"
    );

    let call = keyed(at_call(2, pair.id, WireModes::NONE, None), KEY);
    let (_, issued) = leased_call(store, objects, call, Instant::now());
    assert!(issued.is_some(), "the call issues the side");
    assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 1),
        "no count took the kept side: its part books on"
    );

    goes(store, &hand, &pair, proto::Side::Decode);
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 0),
        "the send is read once, in the admissions' own count"
    );
}

#[test]
fn a_kept_decode_issued_with_its_prefill_books_on_past_its_prefills_end() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (pair, decode) = filed_keyed(&bed, (2, false));
    assert!(decode.is_some(), "the decode is issued with its prefill");
    assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 1), "both parts book");
    goes(store, &hand, &pair, proto::Side::Prefill);
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 1),
        "the prefill is a send"
    );

    completed(store, &hand, &prefill_ended(&pair)).expect("the frame reads");
    let (load_limits, parts) = booked_on(store);
    assert_eq!(
        (load_limits[1], parts),
        (2.0, 1),
        "the decode waits for its dispatch: its part stays"
    );

    goes(store, &hand, &pair, proto::Side::Decode);
    let (load_limits, parts) = booked_on(store);
    assert_eq!((load_limits[1], parts), (2.0, 0), "the send is read once");
}

#[test]
fn a_kept_decode_books_on_past_the_release_of_its_prefill_alone() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (pair, _) = filed_keyed(&bed, (2, false));
    assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 1), "both parts book");
    let release = |side: proto::Side| {
        let frame = released_side(&pair, side);
        lifecycle::released(store, &hand, &frame).expect("the frame reads");
    };
    release(proto::Side::Prefill);
    assert_eq!(
        booked_on(store),
        (vec![1.0, 2.0], 1),
        "the prefills' part ends, and the decode still waits"
    );
    release(proto::Side::Decode);
    assert_eq!(booked_on(store), (vec![1.0, 1.0], 0), "its own release");
}

/// A release without a side ends both parts of the booking, even for an issued kept decode.
#[test]
fn a_kept_decode_leaves_with_a_whole_release_and_a_chosen_one_with_its_prefill() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (whole, _) = filed_keyed(&bed, (2, false));
    assert_eq!(decode_of(store, &whole), (true, LeaseState::ISSUED));
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 1));
    lifecycle::released(store, &hand, &a_released(whole.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0, 1.0], 0), "given up whole");

    let (chosen, _) = filed_keyed(&bed, (3, true));
    assert_eq!(decode_of(store, &chosen), (true, LeaseState::Chosen));
    goes(store, &hand, &chosen, proto::Side::Prefill);
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 1),
        "the chosen decode books"
    );
    completed(store, &hand, &prefill_ended(&chosen)).expect("the frame reads");
    let (load_limits, parts) = booked_on(store);
    assert_eq!(
        (load_limits[1], parts),
        (1.0, 0),
        "it leaves with its prefill"
    );
}

/// The file reports a take-back as a release. The decode returns to `Chosen` without a booking.
#[test]
fn a_kept_decodes_issue_the_file_takes_back_ends_its_part() {
    let bed = kept_pairs(4);
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (pair, _) = filed_keyed(&bed, (2, true));
    goes(store, &hand, &pair, proto::Side::Prefill);
    let call = keyed(at_call(2, pair.id, WireModes::NONE, None), KEY);
    let (_, issued) = leased_call(store, objects, call, Instant::now());
    assert!(issued.is_some(), "the call issues the side");
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 1),
        "the kept side's part books on"
    );

    assert!(
        store.take_back_decode(GATEWAY, pair.id, ReleaseReason::Abandoned),
        "the call's issue is taken back"
    );
    assert_eq!(decode_of(store, &pair), (true, LeaseState::Chosen));
    assert_eq!(
        booked_on(store),
        (vec![2.0, 1.0], 0),
        "the side's release ends its part"
    );
}

/// After prefill completion the first expiry pass gives the unsent, issued decode a deadline.
#[test]
fn a_kept_decode_that_is_never_sent_leaves_at_its_own_deadline() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (pair, _) = filed_keyed(&bed, (2, false));
    assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
    goes(store, &hand, &pair, proto::Side::Prefill);
    completed(store, &hand, &prefill_ended(&pair)).expect("the frame reads");
    let waits = |why: &str| {
        let (load_limits, parts) = booked_on(store);
        assert_eq!((load_limits[1], parts), (2.0, 1), "{why}");
    };
    waits("the decode waits for its dispatch: its part stays");

    let first = Instant::now() + DISPATCH_TTL;
    assert!(
        store.expire(first).is_empty(),
        "the side takes one deadline of its own"
    );
    waits("inside its own deadline");
    let ended = store.expire(first + DISPATCH_TTL);
    assert_eq!(ended.len(), 1, "the deadline ends the side that waited");
    let (load_limits, parts) = booked_on(store);
    assert_eq!(
        (load_limits[1], parts),
        (1.0, 0),
        "its release ends its part"
    );
}

#[test]
fn a_kept_decode_that_ends_ahead_of_its_dispatch_ends_its_part() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (pair, decode) = filed_keyed(&bed, (2, false));
    let decode = decode.expect("the decode is issued with its prefill");
    goes(store, &hand, &pair, proto::Side::Prefill);
    let (load_limits, parts) = booked_on(store);
    assert_eq!((load_limits[1], parts), (2.0, 1), "the decode waits");

    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(pair.id.0, decode.booked)
    };
    completed(store, &hand, &ended).expect("the frame reads");
    let (load_limits, parts) = booked_on(store);
    assert_eq!((load_limits[1], parts), (1.0, 0), "its own end");
}

#[test]
fn a_kept_decodes_end_behind_its_dispatch_leaves_the_decodes_load_limit() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (pair, decode) = filed_keyed(&bed, (2, false));
    let decode = decode.expect("the decode is issued with its prefill");
    assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
    goes(store, &hand, &pair, proto::Side::Prefill);
    goes(store, &hand, &pair, proto::Side::Decode);
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 0),
        "each side of both pairs, once"
    );

    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(pair.id.0, decode.booked)
    };
    completed(store, &hand, &ended).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![2.0, 1.0], 0),
        "the kept decode's end takes the decodes'"
    );

    let (later, unissued) = filed_keyed(&bed, (3, true));
    assert_eq!(unissued, None, "the decode side stands chosen");
    assert_eq!(decode_of(store, &later), (true, LeaseState::Chosen));
    goes(store, &hand, &later, proto::Side::Prefill);
    goes(store, &hand, &later, proto::Side::Decode);
    assert_eq!(
        booked_on(store),
        (vec![3.0, 2.0], 0),
        "the chosen decode went, and the own count took it"
    );
    let went = store.sides(GATEWAY, later.id);
    let went = went.and_then(|sides| sides.decode);
    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(later.id.0, went.expect("a pair's lease").target)
    };
    completed(store, &hand, &ended).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![3.0, 1.0], 0),
        "and its end takes the decodes' too"
    );
}

/// Matching `SentSettings` let admission share the same pool's send entries across a spec push.
#[test]
fn a_kept_decode_in_flight_at_a_stores_push_counts_on_and_ends_behind_it() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);
    let (pair, decode) = filed_keyed(&bed, (2, false));
    let decode = decode.expect("the decode is issued with its prefill");
    goes(store, &hand, &pair, proto::Side::Prefill);
    goes(store, &hand, &pair, proto::Side::Decode);
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 0));

    let next = kept_document(2, 4);
    store.apply(next).expect("above the first document");
    // Read after a new decision. Both `succeed` and `succeed_again` must preserve the count.
    filed_keyed(&bed, (3, false));
    assert_eq!(
        booked_on(store),
        (vec![3.0, 3.0], 1),
        "the kept decode in flight counts on"
    );
    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(pair.id.0, decode.booked)
    };
    completed(store, &hand, &ended).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![3.0, 2.0], 1),
        "its end under the next document takes it out"
    );
}

#[test]
fn a_kept_decodes_end_ahead_of_its_dispatch_takes_nothing_of_a_kept_send_in_flight() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (flying, _) = filed_keyed(&bed, (2, false));
    goes(store, &hand, &flying, proto::Side::Prefill);
    goes(store, &hand, &flying, proto::Side::Decode);
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 0));

    let (pair, decode) = filed_keyed(&bed, (3, false));
    let decode = decode.expect("the decode is issued with its prefill");
    goes(store, &hand, &pair, proto::Side::Prefill);
    let (load_limits, parts) = booked_on(store);
    assert_eq!((load_limits[1], parts), (3.0, 1), "the third decode waits");
    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(pair.id.0, decode.booked)
    };
    completed(store, &hand, &ended).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![3.0, 2.0], 0),
        "the kept decode in flight counts on"
    );
}

#[test]
fn a_kept_decodes_end_behind_a_dispatch_of_no_target_takes_nothing_of_a_send_in_flight() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (flying, _) = filed_keyed(&bed, (2, false));
    goes(store, &hand, &flying, proto::Side::Prefill);
    goes(store, &hand, &flying, proto::Side::Decode);
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 0));

    let (pair, decode) = filed_keyed(&bed, (3, false));
    let decode = decode.expect("the decode is issued with its prefill");
    goes(store, &hand, &pair, proto::Side::Prefill);
    let unnamed = sent(&pair, proto::Side::Decode, 7);
    lifecycle::dispatched(store, &hand, &unnamed, Instant::now()).expect("the frame reads");
    let (kept, state) = decode_of(store, &pair);
    assert!(kept, "the key's third decode is kept from the profile");
    assert!(matches!(state, LeaseState::Dispatched { .. }), "{state:?}");
    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(pair.id.0, decode.booked)
    };
    completed(store, &hand, &ended).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![3.0, 2.0], 0),
        "the kept decode in flight counts on"
    );
}

/// Release must end a counted send because no completion will follow.
#[test]
fn a_kept_decode_released_behind_its_dispatch_leaves_the_decodes_load_limit() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);
    let swept = || {
        store.with_snapshot(|world| world.applied().sweep(Instant::now()));
        booked_on(store)
    };
    let in_flight = |n: u8| {
        let (pair, _) = filed_keyed(&bed, (n, false));
        assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
        goes(store, &hand, &pair, proto::Side::Prefill);
        goes(store, &hand, &pair, proto::Side::Decode);
        pair
    };
    let named = in_flight(2);
    in_flight(3);
    assert_eq!(swept(), (vec![3.0, 3.0], 0), "three pairs in flight");

    let frame = released_side(&named, proto::Side::Decode);
    lifecycle::released(store, &hand, &frame).expect("the frame reads");
    assert_eq!(swept(), (vec![3.0, 2.0], 0), "the named kept decode's send");

    assert_eq!(store.drop_gateways(&[GATEWAY]), [3]);
    assert_eq!(swept(), (vec![0.0, 0.0], 0), "every send of the gateway");
}

/// The dispatched prefill makes the file report the release even though the decode never went.
#[test]
fn a_kept_decodes_release_ahead_of_its_dispatch_takes_nothing_of_a_kept_send_in_flight() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (flying, _) = filed_keyed(&bed, (2, false));
    goes(store, &hand, &flying, proto::Side::Prefill);
    goes(store, &hand, &flying, proto::Side::Decode);
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 0));

    let (pair, _) = filed_keyed(&bed, (3, false));
    goes(store, &hand, &pair, proto::Side::Prefill);
    assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
    let (load_limits, parts) = booked_on(store);
    assert_eq!((load_limits[1], parts), (3.0, 1), "the third decode waits");
    let frame = released_side(&pair, proto::Side::Decode);
    lifecycle::released(store, &hand, &frame).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![3.0, 2.0], 0),
        "the kept decode in flight counts on"
    );
}

#[test]
fn a_kept_decode_released_behind_a_dispatch_of_no_target_ends_no_send() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);

    let (flying, _) = filed_keyed(&bed, (2, false));
    goes(store, &hand, &flying, proto::Side::Prefill);
    goes(store, &hand, &flying, proto::Side::Decode);
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 0));

    let (pair, _) = filed_keyed(&bed, (3, false));
    goes(store, &hand, &pair, proto::Side::Prefill);
    let unnamed = sent(&pair, proto::Side::Decode, 7);
    lifecycle::dispatched(store, &hand, &unnamed, Instant::now()).expect("the frame reads");
    let (kept, state) = decode_of(store, &pair);
    assert!(kept, "the key's third decode is kept from the profile");
    assert!(matches!(state, LeaseState::Dispatched { .. }), "{state:?}");
    let frame = released_side(&pair, proto::Side::Decode);
    lifecycle::released(store, &hand, &frame).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![3.0, 2.0], 0),
        "the kept decode in flight counts on"
    );
}

/// If a current `Hello` reports holding nothing, the gateway's dispatched sides are released.
#[test]
fn a_kept_decode_leaves_the_decodes_load_limit_at_a_hello_that_holds_nothing() {
    let bed = kept_pairs(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    pinned(&bed, &hand);
    let swept = || {
        store.with_snapshot(|world| world.applied().sweep(Instant::now()));
        booked_on(store)
    };
    for n in 2..=3 {
        let (pair, _) = filed_keyed(&bed, (n, false));
        assert_eq!(decode_of(store, &pair), (true, LeaseState::ISSUED));
        goes(store, &hand, &pair, proto::Side::Prefill);
        goes(store, &hand, &pair, proto::Side::Decode);
    }
    assert_eq!(swept(), (vec![3.0, 3.0], 0), "three pairs in flight");

    hello_pages::release_held(store, &hand, || false);
    assert_eq!(swept(), (vec![0.0, 0.0], 0), "every send of the gateway");
}

/// Release must use the decode call's stored token count, the same size charged at dispatch.
#[test]
fn a_kept_decode_released_behind_its_dispatch_leaves_by_the_tokens_its_call_stated() {
    use super::super::put_out::{granting, session_of};

    const CALLED: u32 = 512;
    let load_limits = serde_json::json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 256, "metrics": [{ "name": "sent.tokens" }] }],
    });
    let bed = one_each_bed(granting(kept_policy(1), load_limits, true));
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let decodes = || {
        store.with_snapshot(|world| world.applied().sweep(Instant::now()));
        booked_on(store).0[1]
    };
    let (first, _) = filed_keyed(&bed, (1, false));
    goes(store, &hand, &first, proto::Side::Prefill);
    goes(store, &hand, &first, proto::Side::Decode);
    let stood = decodes();

    let (pair, _) = filed_keyed(&bed, (2, true));
    assert_eq!(pair.tokens, 0, "the pair's first frame states no tokens");
    goes(store, &hand, &pair, proto::Side::Prefill);
    let mut call = keyed(at_call(2, pair.id, WireModes::NONE, None), KEY);
    let facts = call.facts.as_mut().expect("the frame's facts");
    facts.prompt_tokens = CALLED;
    let (_, issued) = leased_call(store, objects, call, Instant::now());
    assert!(issued.is_some(), "the call issues the side");
    let side = store.sides(GATEWAY, pair.id).and_then(|sides| sides.decode);
    let side = side.expect("a pair's lease");
    assert_eq!((side.untold, side.tokens), (true, CALLED));
    assert_eq!([decodes()], [stood], "the call alone counts no send");

    goes(store, &hand, &pair, proto::Side::Decode);
    assert_eq!([decodes()], [stood + f64::from(CALLED)], "the send's size");
    let _ticket = ticket_of(&pair_answered(&bed, put_out::arrival(3), false));
    assert_eq!(
        session.take_named(),
        [pair.id.0],
        "only its send frees room"
    );

    let frame = released_side(&pair, proto::Side::Decode);
    lifecycle::released(store, &hand, &frame).expect("the frame reads");
    assert_eq!([decodes()], [stood], "the side's own tokens leave");
}
