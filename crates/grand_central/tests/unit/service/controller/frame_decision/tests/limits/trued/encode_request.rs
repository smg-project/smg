//! The pair's lease holds any charge record even for a pick with zero items. A later decode
//! call names the lease and carries no items. It keeps the record without charging again.
//! If the prefill ends with the decode still chosen, the record is discarded and the charge stands.

use super::{
    pair::{band_counts, side_ended, side_sent},
    *,
};
use crate::{engine::decision::DECODE_LATER, service::controller::frame_decision::decide_encode};

fn encode_bed_of(spec: &PolicySpec, each: u8) -> Bed {
    let store = store_serving(spec);
    let objects = holder(&store);
    member_of(&store, &objects, ENCODED, "e0", Role::Encode, PUSHING);
    for n in 0..each {
        for (side, role) in [("p", Role::Prefill), ("d", Role::Decode)] {
            let name = format!("{side}{n}");
            member_of(&store, &objects, ENCODED, &name, role, PUSHING);
        }
    }
    (store, objects)
}

/// One encoder and two workers per pair side, with no queue.
pub(super) fn encode_bed(limits: &Value) -> Bed {
    encode_bed_of(&encoding(1, limits), 2)
}

/// `keys` counts items and `size` counts body tokens.
pub(super) fn encode_asking(n: u8, keys: u64, size: u32, later: bool) -> proto::DecideRequest {
    let mut frame = sized(frame_of(ENCODED, n, keys, WireModes::NONE, None), size, 0);
    frame.decode_later = later;
    frame
}

pub(super) type Filed = Result<Option<(Lease, Option<Lease>)>, LeaseRefused>;

/// `between` runs after the decision and before filing, within the same snapshot.
pub(super) fn asked_encode(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
    term: u64,
    between: &dyn Fn(),
) -> (Decision, Filed) {
    let request = Checked::new(frame).expect("a frame the record holds");
    assert!(request.carries_items(), "an encode request's frame");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide_encode(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        between();
        let filed = issue_pair(store, world, objects, &taken, term, &decision, booked);
        (decision, filed)
    })
}

/// Requires a pick. Returns the prefill lease and the decode lease if issued with it.
pub(super) fn filed_encode(bed: &Bed, frame: proto::DecideRequest) -> (Lease, Option<Lease>) {
    let (decision, filed) = asked_encode(bed, frame, 1, &|| ());
    let filed = filed.expect("the store's own term");
    filed.unwrap_or_else(|| panic!("no pick: {decision:?}"))
}

#[test]
fn an_encode_request_is_trued_up_at_its_decodes_end_and_never_at_its_prefills() {
    for keys in [1, 0] {
        let bed = encode_bed(&sixty());
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let (prefill, decode) = filed_encode(&bed, encode_asking(1, keys, 40, false));
        let decode = decode.expect("issued with its prefill");
        let (charged, at_filing) = stands(store);
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);

        let ended = (&prefill, proto::Side::Prefill);
        side_ended(store, &hand, ended, prefill.booked, (10, 0));
        let (at_prefill, kept_past_it) = stands(store);
        let ended = (&prefill, proto::Side::Decode);
        side_ended(store, &hand, ended, decode.booked, (10, 5));
        let (trued, at_end) = stands(store);

        about(charged, 40.0);
        about(at_prefill, 40.0);
        about(trued, 15.0);
        assert_eq!(
            [at_filing, kept_past_it, at_end],
            [1, 1, 0],
            "{keys} items: one word a request, to its decode's end"
        );
    }
}

#[test]
fn an_encode_request_whose_decode_never_went_keeps_its_charge() {
    let bed = encode_bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (prefill, decode) = filed_encode(&bed, encode_asking(1, 1, 40, true));
    assert_eq!(decode, None, "the decode stands chosen");
    assert_eq!(kept(store), 1, "the word stands under the pair's lease");
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    let ended = (&prefill, proto::Side::Prefill);
    side_ended(store, &hand, ended, prefill.booked, (10, 5));
    let (spent, kept) = stands(store);
    about(spent, 40.0);
    assert_eq!(kept, 0, "the prefill's end takes the word untrued");
}

#[test]
fn an_encode_requests_decode_that_a_call_issues_settles_at_its_end() {
    let bed = encode_bed(&sixty());
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let (prefill, decode) = filed_encode(&bed, encode_asking(1, 1, 25, true));
    assert_eq!(decode, None, "the decode stands chosen");
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    let mut call = frame_of(ENCODED, 2, 0, WireModes::NONE, None);
    (call.encode, call.decode_of) = (None, Some(prefill.id.0));
    let (_, issued) = leased_call(store, objects, call, Instant::now());
    let (side, _) = issued.expect("the call issues the side");
    assert_eq!(kept(store), 1, "behind the call");

    side_sent(store, &hand, &prefill, proto::Side::Decode);
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, side.booked, (10, 5));
    let (trued, kept_past_it) = stands(store);
    about(trued, 15.0);
    assert_eq!(kept_past_it, 0, "the decode's end takes the word");
}

#[test]
fn an_encode_requests_pick_that_is_filed_no_lease_keeps_no_word() {
    let bed = encode_bed(&sixty());
    let store = &bed.0;
    let ahead = Cell::new(0);
    let frame = encode_asking(1, 1, 40, false);
    let (decision, refused) = asked_encode(&bed, frame, 9, &|| ahead.set(kept(store)));
    assert!(!pairs_of(&decision).is_empty(), "no pick: {decision:?}");
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    let (spent, behind) = stands(store);
    about(spent, 40.0);
    assert_eq!([ahead.get(), behind], [0, 0], "no word waits under a key");
    let waits = take_unfiled();
    assert!(!waits.any(), "the refused filing took the word: {waits:?}");
}

/// The rate check must honor the early rejection of a request requiring images on a later decode.
#[test]
fn an_encode_request_that_its_decision_declines_ahead_is_charged_nothing() {
    let bed = encode_bed(&sixty());
    let store = &bed.0;
    let mut frame = encode_asking(1, 1, 40, true);
    let items = frame.encode.as_mut().expect("the frame's items");
    items.decode_images = true;
    let (decision, filed) = asked_encode(&bed, frame, 1, &|| ());
    let stage = shed_of(&decision).map(|(_, stage)| stage);
    assert_eq!(stage, Some(DECODE_LATER), "{decision:?}");
    assert!(matches!(filed, Ok(None)), "a decline files no lease");
    let (spent, words) = stands(store);
    about(spent, 0.0);
    assert_eq!(words, 0, "a declined request keeps no word");
    assert!(!take_unfiled().any(), "and none waits with its thread");
}

fn encodes_admitting(admission: &Value) -> PolicySpec {
    let sides = json!({ "encode": "p", "prefill": "p", "decode": "p" });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "max_report_age_ms": 60000 },
        "profiles": { "p": { "pick": "random" } },
        "admissions": { "batch": admission },
        "bindings": [{ "plan": "epd", "admission": "batch", "profile": sides }]
    });
    serde_json::from_value(written).expect("a well-formed document")
}

/// Priority zero can wait when one send per worker fills either pool.
fn holding_encodes() -> PolicySpec {
    encodes_admitting(&json!({
        "load_limits": {
            "prefill": [{ "limit": 1.0, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1.0, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 2, "timeout_ms": 60000 }],
        },
        "rate_limits": sixty()
    }))
}

fn held_encode(n: u8, size: u32, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = encode_asking(n, 1, size, false);
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// The record rebuilt at the turn (see `turned`) shares the pair's lease with the booking.
#[test]
fn a_held_encode_requests_turn_keeps_the_word_made_again_under_its_lease() {
    let bed = encode_bed_of(&holding_encodes(), 1);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // With one worker per side, a zero-token request fills both pools without spending tokens.
    let (fitted, _) = filed_encode(&bed, held_encode(1, 0, None));
    let ahead = kept(store);
    let (waits, _) = asked_encode(&bed, held_encode(2, 40, None), 1, &|| ());
    let Decision::Queue(queue) = &waits else {
        panic!("the load limit is full: {waits:?}");
    };
    let (charged, waiting) = stands(store);
    say_given_up(store, &hand, &fitted);
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let turn = held_encode(2, 40, Some(queue.ticket));
    let (prefill, decode) = filed_encode(&bed, turn);
    let decode = decode.expect("issued with its prefill");
    let (at_turn, at_filing) = stands(store);
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    side_sent(store, &hand, &prefill, proto::Side::Decode);
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, decode.booked, (10, 5));
    let (spent, at_end) = stands(store);

    about(charged, 40.0);
    about(at_turn, 40.0);
    about(spent, 15.0);
    assert_eq!(waiting, ahead, "a ticket's wait keeps no word");
    assert_eq!(
        [at_filing, at_end],
        [1, 0],
        "the turn's word, which the decode's end takes"
    );
}

/// The scheduler defaults to count-only and must judge priority zero once after the rate check.
#[test]
fn a_charged_encode_request_is_judged_once_behind_its_charge() {
    let admission = json!({
        "load_limits": { "prefill": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": sixty()
    });
    let bed = encode_bed_of(&encodes_admitting(&admission), 2);
    let (decision, filed) = asked_encode(&bed, encode_asking(1, 1, 40, false), 1, &|| ());
    assert!(matches!(filed, Ok(Some(_))), "no pick: {decision:?}");
    assert_eq!(band_counts(&bed.0), [1, 0], "the judge counted it once");
    let (spent, words) = stands(&bed.0);
    about(spent, 40.0);
    assert_eq!(words, 1, "and its word is kept under its lease");
}

#[test]
fn two_encode_requests_of_one_seed_filed_crossed_each_true_up_their_own_tenant() {
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let bed = encode_bed(&limits);
    let (store, objects) = (&bed.0, &bed.1);
    for (name, role) in [
        ("f0", Role::Encode),
        ("q0", Role::Prefill),
        ("g0", Role::Decode),
    ] {
        member_of(store, objects, SECOND, name, role, PUSHING);
    }
    let turn = |model: &str, size: u32, tenant: &str, between: &dyn Fn()| {
        let frame = sized(frame_of(model, 7, 1, WireModes::NONE, None), size, 0);
        let (decision, filed) = asked_encode(&bed, of_tenant(frame, tenant), 1, between);
        let filed = filed.expect("the store's own term");
        let (prefill, decode) = filed.unwrap_or_else(|| panic!("no pick: {decision:?}"));
        (prefill, decode.expect("issued with its prefill").booked)
    };
    // As in `trued`, both decisions must precede either filing. File in reverse order.
    let (decided, deciding) = mpsc::channel::<()>();
    let (file, filing) = mpsc::channel::<()>();
    let wait = Duration::from_secs(30);
    let ahead = Cell::new(0);
    let (ours, theirs) = thread::scope(|scope| {
        let turn = &turn;
        let first = scope.spawn(move || {
            turn(ENCODED, 40, "acme", &|| {
                decided.send(()).expect("the case's thread listens");
                filing.recv_timeout(wait).expect("the case's thread filed");
            })
        });
        deciding
            .recv_timeout(wait)
            .expect("the first thread decided");
        let theirs = turn(SECOND, 20, "zeta", &|| ahead.set(kept(store)));
        file.send(()).expect("the first thread waits");
        (first.join().expect("the first thread files"), theirs)
    });
    let ahead = ahead.get();
    let spent = |tenant: &str| spent_of(store, fingerprint(tenant.as_bytes()));
    let both = kept(store);
    let hand = open(store, GATEWAY);
    for (lease, _) in [&ours, &theirs] {
        side_sent(store, &hand, lease, proto::Side::Prefill);
        side_sent(store, &hand, lease, proto::Side::Decode);
    }
    let (lease, decode) = &theirs;
    side_ended(store, &hand, (lease, proto::Side::Decode), *decode, (5, 0));
    let one = kept(store);
    about(spent("zeta"), 5.0);
    about(spent("acme"), 40.0);
    let (lease, decode) = &ours;
    side_ended(store, &hand, (lease, proto::Side::Decode), *decode, (10, 5));
    about(spent("acme"), 15.0);
    about(spent("zeta"), 5.0);
    assert_eq!(
        [ahead, both, one, kept(store)],
        [0, 2, 1, 0],
        "no word under the seed, and a word a lease"
    );
}
