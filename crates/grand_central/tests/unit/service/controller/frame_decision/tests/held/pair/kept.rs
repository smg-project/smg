//! The cases of a held pair whose decode side its sessions rule keeps
//! from the profile. No count of sends takes such a side at its issue:
//! the admissions' own count takes its send at its dispatch. So its part
//! books on from its issue to that dispatch, or to its own end or release.

use super::*;
use crate::{
    document::{Assignment, RulePlaced},
    store::{Hand, LeaseState},
};

/// The session key every pair of these cases states.
const KEY: u64 = 7;

/// A pair plan as generation `generation` whose admission holds every
/// band under zero ([`holding_with`]) with [`pool_load_limits`] of `capacity`.
/// Its sessions rule covers the decode side alone, leaves a new key to
/// the side's profile and keeps what it places from the profile: the
/// decode of a key's later pair follows the key's pin, and is filed
/// under that word.
fn kept_document(generation: u64, capacity: u32) -> AppliedSpec {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "view": { "headers": ["x-session-id"] },
      "profiles": {
        "prefills": { "filter": ["healthy"], "pick": "random" },
        "decodes": { "filter": ["healthy"], "pick": "random" }
      },
      "bindings": [
        { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair",
          "profiles": { "prefill": "prefills", "decode": "decodes" },
          "sessions": { "sticky_header": "x-session-id", "inflight_cap": 65535 } },
        { "profile": "prefills" }
      ]
    }"#;
    let mut document: PolicySpec =
        serde_json::from_str(document).expect("a document of this build");
    let rule = document.bindings[0].sessions.as_mut();
    let rule = rule.expect("the pair's rule");
    rule.assignment = Assignment::Delegate;
    rule.rule_placed = RulePlaced::Untold;
    rule.sides = Some(vec!["decode".to_owned()]);
    document.generation = generation;
    holding_with(
        document,
        pool_load_limits(capacity),
        StageRegistry::builtin(),
    )
}

/// [`pair_bed`] under [`kept_document`] as its first generation.
fn kept_pairs(capacity: u32) -> Bed {
    pair_bed(kept_document(1, capacity))
}

/// The pair `n` of [`KEY`] decided and filed under term 1, as
/// [`filed_pair`] files one: the prefill side's lease, and the decode
/// side's where it was issued with it.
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
        issue_pair(store, world, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the leases").expect("a pick")
}

/// A `Dispatched` frame of `lease` on `side`, read by `hand`'s store.
fn goes(store: &MemoryStore, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = sent(lease, side, 0);
    lifecycle::dispatched(store, hand, &frame, Instant::now()).expect("the frame reads");
}

/// The key's first pair, which each side's profile places: filed with its
/// decode and sent on both sides, so the key's pin stands on its decode.
/// Each load limit reads that pair once from here, and nothing stands booked.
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

/// The decode side of `lease` as its file holds it: whether its sessions
/// rule keeps it from the profile, and where it stands.
fn decode_of(store: &MemoryStore, lease: &Lease) -> (bool, LeaseState) {
    let sides = store
        .sides(GATEWAY, lease.id)
        .expect("the lease is on file");
    let decode = sides.decode.expect("a pair's lease");
    (decode.untold, decode.state)
}

/// A kept decode that a decode call issues keeps its part booked behind
/// the call: no count of sends took the side there. The decodes' load limit
/// reads the pair once from its decision to its decode's dispatch, where
/// the admissions' own count takes the send and the part ends behind it.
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

/// A kept decode issued with its prefill goes at its own instant. Its
/// prefill's dispatch and end leave its part booked: the decodes' load limit
/// reads the decode until its own dispatch takes it into the admissions'
/// own count.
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

/// The release of a prefill that never went, by name, leaves the part of
/// a kept decode that was issued with it. The decode's own release ends
/// that part.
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

/// What stays as it was under the same rule. A release that names no side
/// ends both parts of a pair whose kept decode waits. A kept decode that
/// stands chosen leaves with its prefill's end: no call issued it.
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

/// An issue of a kept decode that the file takes back ends its part. The
/// file tells the take-back as the side's release, and no other word ends
/// what that issue left booked. The side stands chosen again, and no part
/// books it from there.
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

/// A kept decode issued with its prefill that is never sent leaves at its
/// own deadline. Its prefill's end leaves its part booked. The store's
/// first pass behind that end gives the side one deadline of its own, and
/// the pass behind that one ends it: the file tells the side's release,
/// and the part ends behind that word. No part stays for good.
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

/// A kept decode whose end is said ahead of its dispatch ends its part
/// there: an end is a word of its own side, as its release is.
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

/// A kept decode's end behind its dispatch leaves the decodes' load limit.
/// The file lends the side's own word with its completion, as with its
/// dispatch: the admissions' own count took the send there, and takes
/// its end here. The prefills' load limit does not move by it. A kept decode
/// that stood chosen goes with no call: its dispatch is its issue, the
/// own count takes it there, and its completion ends it the same way.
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

/// A store's push takes over twice, as an engine's in its host's
/// process does: where the next engine takes over, and as the push's
/// last step (`Engine::succeed`, `Engine::succeed_again`). The
/// admissions' own count of the next document goes on with the
/// standing count's entries from the first, under the same two
/// settings. So a kept decode in flight at the push counts on, and
/// its end under the next document takes it out.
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
    // A load limit is read behind a decision of its document: the key's third
    // pair is filed under the next one, and books a part a side.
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

/// An end that no dispatch came ahead of ends no send. The admissions'
/// own count takes a kept decode at its dispatch, and this one never
/// went: its end leaves its part alone. Another kept decode of the
/// worker, in flight, counts on across the upkeep's pass.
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

/// Neither does an end behind a dispatch that named no target of the
/// pick. The file marks such a decode dispatched and tells nothing of
/// the dispatch, so the admissions' own count took no send of it, and
/// the side's record keeps that word. Its end leaves the count alone:
/// another kept decode of the worker, in flight, counts on across the
/// upkeep's pass.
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
    // The decode is sent under an index its pick holds no target at.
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
