//! The deciding thread checks `epd` admission once per request before placement.
//! `count-only` records the result and proceeds. Under `enforce`, a request that would wait
//! is shed if the frame declares no hold support or the session cannot accept tickets.
//! A queued request books neither side and gets no encoder.

use super::{
    super::held::{booked_on, ticket_of},
    *,
};
use crate::{
    engine::{decision::ADMISSION, AdmissionResult},
    service::controller::{
        decision_slots::tests::admitted::admitting,
        lifecycle::{
            self,
            tests::{a_dispatched, a_released, open},
        },
    },
    tracking::lease::Lease,
};

/// Priority 0 counts in `passed`, `would hold` order.
fn judged(store: &MemoryStore) -> [u64; 2] {
    let mut judged = [0; 2];
    store.deciding(|world| {
        let admitted = world.spec().engine().admitted();
        let admitted = admitted.expect("an admission that is on");
        admitted.counts(|count| {
            if count.band == Some(0) {
                judged[usize::from(count.result == AdmissionResult::WouldHold)] = count.count;
            }
        });
    });
    judged
}

#[test]
fn an_encode_requests_frame_is_asked_of_its_bindings_admission() {
    let line = r#"{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }"#;
    let binding = r#"{ "plan": "epd", "admission": "batch",
        "profile": { "encode": "p", "prefill": "p", "decode": "p" } }"#;
    let store = Arc::new(MemoryStore::new());
    let applied = store.apply(admitting("prefill", line, binding));
    applied.expect("above the unbound start");
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    let now = Instant::now();
    for n in 1..=2 {
        let frame = encode_frame(n, 1);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert_eq!(pairs_of(&answer), [(p, d)], "frame {n}: {answer:?}");
        assert_eq!(encoders_of(placed.as_ref()), [e], "frame {n}");
    }
    assert_eq!(judged(&store), [2, 0], "each request is asked once");
}

/// The queue covers priorities at or below zero. Each pair side allows `capacity` sends per worker.
fn holding_document(capacity: u32) -> PolicySpec {
    let document = format!(
        r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "view": {{ "max_report_age_ms": 60000 }},
              "profiles": {{ "p": {{ "pick": "random" }} }},
              "admissions": {{ "batch": {{
                "load_limits": {{
                    "prefill": [{{
                        "limit": {capacity},
                        "metrics": [{{ "name": "sent.requests" }}]
                    }}],
                    "decode": [{{
                        "limit": {capacity},
                        "metrics": [{{ "name": "sent.requests" }}]
                    }}]
                }},
                "scheduler": {{
                  "mode": "enforce",
                  "retry_after_s": {{ "min": 1, "max": 2 }},
                  "queues": [{{
                    "priority": 0, "size": 2, "timeout_ms": 60000
                  }}]
                }}
              }} }},
              "bindings": [{{ "plan": "epd", "admission": "batch",
                "profile": {{ "encode": "p", "prefill": "p", "decode": "p" }} }}]
            }}"#
    );
    serde_json::from_str(&document).expect("a document of this build")
}

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// One worker per pool makes the per-worker limit the pool limit.
fn holding(capacity: u32) -> (Bed, [WorkerId; 3]) {
    holding_under(&holding_document(capacity))
}

/// Use an `epd` binding with `enforce`. IDs are in prefill, decode, encode order.
fn holding_under(document: &PolicySpec) -> (Bed, [WorkerId; 3]) {
    let served = Controller::served_catalog(StageRegistry::builtin());
    let applied = AppliedSpec::validate_in(document, &served, &[]);
    let store = Arc::new(MemoryStore::new());
    let applied = applied.expect("the service takes `enforce` on an `epd` binding");
    store.apply(applied).expect("above the unbound start");
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    ((store, objects), [p, d, e])
}

/// The frame defaults to priority 0.
fn held_frame(n: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = encode_frame(n, 1);
    frame.holds_requests = true;
    frame.ticket = ticket;
    frame
}

fn answered(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
) -> (Decision, Option<proto::EncodePlaced>) {
    served_encode(store, objects, frame, GATEWAY, Instant::now())
}

fn answered_older((store, objects): &Bed, frame: proto::DecideRequest) -> Decision {
    let mut request = Checked::new(frame).expect("a frame the record holds");
    request.say_no_ticket();
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided = store
        .deciding(|world| decide_encode(store, world, objects, &taken, &mut frames, &loads, &own));
    decided.expect("the engine decides").0
}

/// Requires a pick under term 1. Returns its prefill lease.
fn filed((store, objects): &Bed, frame: proto::DecideRequest) -> Lease {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide_encode(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(store, world, objects, &taken, 1, &decision, booked)
    });
    let filed = filed.expect("the store files the leases");
    filed.expect("a pick").0
}

#[test]
fn the_services_door_takes_enforce_on_an_epd_binding() {
    let document = holding_document(1);
    let served = Controller::served_catalog(StageRegistry::builtin());
    let taken = AppliedSpec::validate_in(&document, &served, &[]);
    assert!(taken.is_ok(), "the service holds such a request: {taken:?}");
    let own = StageRegistry::builtin().holding_requests();
    let taken = AppliedSpec::validate_in(&document, &own, &[]);
    assert!(taken.is_ok(), "a host's own process holds such a request");
}

/// Both sides book under the seed until filing. A decode issued with its prefill counts as
/// a send from then on. Here the prefill booking stays under the lease until release.
#[test]
fn an_encode_request_that_fits_books_its_pairs_parts_under_its_lease() {
    let (bed, _) = holding(4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let first = filed(&bed, held_frame(1, None));
    assert_eq!(
        booked_on(store),
        (vec![1.0, 1.0], 1),
        "the prefill books, and the decode is a send"
    );
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![0.0, 1.0], 0), "given up whole");

    let (unfiled, placed) = answered(&bed, held_frame(2, None));
    assert!(unfiled.pick().is_some(), "{unfiled:?}");
    assert_eq!(encoders_of(placed.as_ref()).len(), 1, "its item is placed");
    assert_eq!(
        booked_on(store),
        (vec![1.0, 2.0], 1),
        "the decode books until its issue"
    );
}

#[test]
fn a_held_encode_request_takes_a_ticket_and_no_encoder() {
    let (bed, [p, d, e]) = holding(1);
    let (fits, placed) = answered(&bed, held_frame(1, None));
    assert_eq!(pairs_of(&fits), [(p, d)], "one request fits: {fits:?}");
    assert_eq!(encoders_of(placed.as_ref()), [e]);

    let (held, placed) = answered(&bed, held_frame(2, None));
    let ticket = ticket_of(&held);
    assert_eq!(
        encoders_of(placed.as_ref()),
        [],
        "a held request is placed nowhere"
    );
    let (again, _) = answered(&bed, held_frame(2, Some(ticket)));
    assert_eq!(ticket_of(&again), ticket, "the same ticket while it waits");
    assert_eq!(booked_on(&bed.0).1, 1, "a held request books none");

    let shed = Some((ShedReason::FlowLimit, ADMISSION));
    let older = answered_older(&bed, held_frame(3, None));
    assert_eq!(shed_of(&older), shed, "a session that takes no ticket");
    let mut states_none = held_frame(4, None);
    states_none.holds_requests = false;
    let (unheld, _) = answered(&bed, states_none);
    assert_eq!(shed_of(&unheld), shed, "a host that holds no request");
}

#[test]
fn a_held_encode_request_is_placed_at_its_tickets_turn() {
    let (bed, [p, d, e]) = holding(1);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = filed(&bed, held_frame(1, None));
    let ticket = ticket_of(&answered(&bed, held_frame(2, None)).0);

    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    // Time is no event of a load limit: the controller's tick wakes the order.
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let (turned, placed) = answered(&bed, held_frame(2, Some(ticket)));
    assert_eq!(pairs_of(&turned), [(p, d)], "its turn: {turned:?}");
    assert_eq!(encoders_of(placed.as_ref()), [e]);
    assert_eq!(booked_on(store).1, 1, "the turn's part books");
}

#[test]
fn a_held_encode_request_with_no_item_takes_a_ticket_too() {
    let (bed, [p, d, _]) = holding(1);
    let no_item = |n: u8| {
        let mut frame = encode_frame(n, 0);
        frame.holds_requests = true;
        frame
    };
    let (fits, placed) = answered(&bed, no_item(1));
    assert_eq!(pairs_of(&fits), [(p, d)], "one request fits: {fits:?}");
    assert_eq!(encoders_of(placed.as_ref()), [], "no item, no encoder");
    assert_eq!(booked_on(&bed.0).1, 1, "its part books");

    let (held, placed) = answered(&bed, no_item(2));
    assert!(matches!(held, Decision::Queue(_)), "no room: {held:?}");
    assert_eq!(encoders_of(placed.as_ref()), []);
    assert_eq!(booked_on(&bed.0).1, 1, "a held request books none");
}

/// At the cap, a retry that presents its existing ticket keeps it.
#[test]
fn an_encode_request_that_would_wait_at_the_admissions_cap_is_shed() {
    let (bed, _) = holding(1);
    let (fits, _) = answered(&bed, held_frame(1, None));
    assert!(fits.pick().is_some(), "one request fits: {fits:?}");
    let held = |n: u8| ticket_of(&answered(&bed, held_frame(n, None)).0);
    let tickets = [held(2), held(3)];
    let (over, _) = answered(&bed, held_frame(4, None));
    let shed = Some((ShedReason::FlowLimit, ADMISSION));
    assert_eq!(shed_of(&over), shed, "the third is shed");
    let (stands, _) = answered(&bed, held_frame(2, Some(tickets[0])));
    assert_eq!(ticket_of(&stands), tickets[0], "a ticket it holds stands");
}

const RING: &str = "consistent_hashing";

/// A plain hash ring sets the view's target source. Two rings target the pair. With just
/// a decode ring the number indexes the decodes. Both paths honor the gateway's hold settings.
fn holding_under_pair(prefill: &str, decode: &str) -> (Bed, [WorkerId; 3]) {
    let document = PolicySpec::epd_presets("random", prefill, decode);
    let mut document = document.expect("presets of this build");
    let held = holding_document(1);
    document.generation = held.generation;
    document.bindings[0]
        .admission
        .clone_from(&held.bindings[0].admission);
    document.admissions = held.admissions;
    holding_under(&document)
}

/// These named frames with keys use three lists. Without keys they use the pair entry.
/// Neither side reads the number in the case without a ring.
#[test]
fn a_held_frame_that_names_its_worker_takes_a_ticket_too() {
    let roads = [
        (None, 1),
        (Some((RING, RING)), 1),
        (Some((RING, RING)), 0),
        (Some(("round_robin", RING)), 1),
    ];
    for (rings, keys) in roads {
        let (bed, [p, d, _]) = match rings {
            Some((prefill, decode)) => holding_under_pair(prefill, decode),
            None => holding(1),
        };
        let named = |n: u8| {
            let mut frame = encode_frame(n, keys);
            frame.holds_requests = true;
            frame.named_worker = Some(0);
            frame
        };
        let (fits, _) = answered(&bed, named(1));
        assert_eq!(pairs_of(&fits), [(p, d)], "{rings:?}, {keys}: {fits:?}");
        let (held, placed) = answered(&bed, named(2));
        assert!(
            matches!(held, Decision::Queue(_)),
            "{rings:?}, {keys}: {held:?}"
        );
        assert_eq!(encoders_of(placed.as_ref()), [], "{rings:?}, {keys}");
        let booked = booked_on(&bed.0).1;
        assert_eq!(booked, 1, "{rings:?}, {keys}: a held request books none");
    }
}

/// Once the only prefill exceeds its thresholds, both ring configurations below leave
/// the number unread and handle admission as for an unnamed frame.
fn left_unread_takes_a_ticket(prefill: &str, keys: u64) {
    let (bed, [p, d, _]) = holding_under_pair(prefill, RING);
    let named = |n: u8| {
        let mut frame = encode_frame(n, keys);
        frame.holds_requests = true;
        frame.named_worker = Some(0);
        frame
    };
    let (fits, _) = answered(&bed, named(1));
    assert_eq!(pairs_of(&fits), [(p, d)], "one request fits: {fits:?}");
    named::overload(&bed.1, "p0");
    let (held, placed) = answered(&bed, named(2));
    assert!(matches!(held, Decision::Queue(_)), "no room: {held:?}");
    assert_eq!(
        encoders_of(placed.as_ref()),
        [],
        "a held request, no encoder"
    );
    assert_eq!(booked_on(&bed.0).1, 1, "a held request books none");
}

/// With two rings the overloaded prefill drops out of the count.
#[test]
fn a_held_frame_no_prefill_is_counted_for_takes_a_ticket_too() {
    left_unread_takes_a_ticket(RING, 0);
}

/// With a decode ring alone, no prefill opens the pair here.
#[test]
fn a_held_frame_whose_pair_no_prefill_opens_takes_a_ticket_too() {
    left_unread_takes_a_ticket("round_robin", 0);
    left_unread_takes_a_ticket("round_robin", 1);
}

/// Both queues share two waiting places for priorities below zero.
/// Priorities -10 through -1 may preempt a placed request below -10 before its first byte.
fn granting_document() -> PolicySpec {
    let mut document = holding_document(1);
    let written = serde_json::json!({
        "load_limits": {
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 2,
            "queues": [
                {
                    "priority": -1,
                    "size": 2,
                    "timeout_ms": 60000,
                    "can_preempt": true,
                },
                { "priority": -11, "size": 2, "timeout_ms": 60000, "preemptible": "before_first_byte" },
            ],
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document
}

/// The prefill send puts this pair on the preemption list. The earlier encode send does not.
/// When prefills are full, an eligible arrival names the lease once to the gateway holding it.
#[test]
fn an_encode_request_is_named_by_its_pairs_one_lease() {
    let (bed, _) = holding_under(&granting_document());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = store.with_snapshot(|world| world.front().turned_of(GATEWAY));
    let of_band = |n: u8, band: i32| {
        let mut frame = held_frame(n, None);
        frame.facts.as_mut().expect("the frame's facts").priority = band;
        frame
    };
    let lease = filed(&bed, of_band(1, -100));
    for side in [proto::Side::Encode, proto::Side::Prefill] {
        let sent = proto::Dispatched {
            side: side.into(),
            ..a_dispatched(lease.id.0)
        };
        lifecycle::dispatched(store, &hand, &sent, Instant::now()).expect("the frame reads");
    }

    let (held, placed) = answered(&bed, of_band(2, -5));
    let _ticket = ticket_of(&held);
    assert_eq!(encoders_of(placed.as_ref()), [], "it is placed nowhere");
    assert_eq!(session.take_named(), [lease.id.0], "the pair's one lease");
}
