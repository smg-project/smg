//! An encode request's frame under an admission of its `epd` binding, in
//! the standalone service. The deciding thread's entry asks the admission
//! ahead of the decision. Under `count-only` the request is counted, and
//! decided all the same. Under `enforce` the request takes the pair's
//! step by its gateway's word: it books its pair's parts, or it takes a
//! ticket and no encoder.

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

/// What the store's admission counted of band 0: the requests that
/// passed, then those it would hold.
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

/// A frame with items under an `epd` binding whose admission is on. The
/// service asks the admission once a request, at the deciding thread's
/// entry, and decides the request for its pair and its item's encoder.
/// The load limit counts the prefills' sends against a limit the case does
/// not reach, so each request is counted `passed`.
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

/// A document of generation 1 whose `epd` binding names the admission
/// `batch`: on under `enforce`, holding band 0 alone, with one load limit a
/// side of the pair, of `capacity` sends a worker.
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
                    "priority": {{ "min": 0, "max": 0 }}, "size": 2, "timeout_ms": 60000
                  }}]
                }}
              }} }},
              "bindings": [{{ "plan": "epd", "admission": "batch",
                "profile": {{ "encode": "p", "prefill": "p", "decode": "p" }} }}]
            }}"#
    );
    serde_json::from_str(&document).expect("a document of this build")
}

/// A store and the holder of its worker objects.
type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// A store under [`holding_document`] of `capacity`, validated over the
/// catalog a controller serves, which mints its leases under term 1. It
/// holds one prefill, one decode and one encoder, in that order: as many
/// requests as `capacity` fit a pool.
fn holding(capacity: u32) -> (Bed, [WorkerId; 3]) {
    holding_under(&holding_document(capacity))
}

/// [`holding`] under `document`, whose `epd` binding names an admission
/// under `enforce`.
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

/// The frame of the encode request `n` with one item, in band 0, which
/// says that its host holds requests and states `ticket`.
fn held_frame(n: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = encode_frame(n, 1);
    frame.holds_requests = true;
    frame.ticket = ticket;
    frame
}

/// What `frame` is answered as [`GATEWAY`]'s, and where its answer puts
/// its items.
fn answered(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
) -> (Decision, Option<proto::EncodePlaced>) {
    served_encode(store, objects, frame, GATEWAY, Instant::now())
}

/// What `frame` is answered over a session that takes no ticket.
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

/// The request of `frame` decided and filed under term 1, as a deciding
/// thread does behind [`decide_encode`]: the prefill side's lease of its
/// pair.
fn filed((store, objects): &Bed, frame: proto::DecideRequest) -> Lease {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide_encode(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(store, world, &taken, 1, &decision, booked)
    });
    let filed = filed.expect("the store files the leases");
    filed.expect("a pick").0
}

/// The service's door takes an admission with a load limit under `enforce` on
/// an `epd` binding, as a host that holds requests in its own process
/// takes it. A frame with an item takes the pair's step at the deciding
/// thread's entry, so the service keeps the hold of such a spec.
#[test]
fn the_services_door_takes_enforce_on_an_epd_binding() {
    let document = holding_document(1);
    let served = Controller::served_catalog(StageRegistry::builtin());
    let taken = AppliedSpec::validate_in(&document, &served, &[]);
    assert!(taken.is_ok(), "the service holds such a request: {taken:?}");
    let own = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let taken = AppliedSpec::validate_in(&document, &own, &[]);
    assert!(taken.is_ok(), "a host's own process holds such a request");
}

/// An encode request that fits books its part on the load limits of its
/// prefills and of its decodes, under its pair's lease from the filing
/// on. The decode issued with its prefill is in the count of sends from
/// that issue, so the decodes' part ends at the filing. A release of the
/// lease ends the prefills' part. A request that is decided and not yet
/// filed books both parts: the booking stands under its seed.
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

/// An encode request with no room on a pool is answered a queue ticket,
/// and the same ticket while it waits. No encoder is placed for it, and
/// it books no part. Over a session that takes no ticket the request is
/// shed where it would be held, under the admission's name, and so is one
/// whose frame states no hold.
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

/// A held encode request is placed at its ticket's turn. The turn comes
/// where the part of the request ahead of it ends, at the controller's
/// tick. Asked again with its ticket, the request takes its pair and its
/// item's encoder, and books its part.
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

/// A request with no item is held the same way. It is its pair's one
/// request, asked over its pair's two lists: it books its part where the
/// pools have room, and takes a ticket where one has none. No encoder is
/// placed for it at either answer.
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

/// The admission's cap bounds an encode request's tickets as it bounds a
/// pair's. A request that would wait where the admission holds its two
/// tickets is shed, under the admission's name. A request that states the
/// ticket it holds is answered that ticket still.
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

/// The plain hash ring's preset.
const RING: &str = "consistent_hashing";

/// [`holding`] of one request a pool, under the encode plan whose pair's
/// two sides are the presets `prefill` and `decode`. A side that is the
/// plain hash ring's brings the binding its target source, and reads the
/// number a frame names its worker by. The admission is the one of
/// [`holding_document`].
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

/// A frame that names its worker is asked of its admission as one that
/// names none is, whichever entry decides it: each decision the frame is
/// given states what its gateway says of the admission step. Under a
/// binding no side of which reads the number, the frame is decided as one
/// that names no worker. Under two hash rings a frame with a key is held
/// to the pair its number reaches by the entry for three lists, and a
/// frame with no key by its pair's entry. Under a ring on the decode's
/// side alone a frame with a key is lent the decodes its number counts,
/// by the entry for three lists too. On each road one request fits a
/// pool. The next takes a ticket and no encoder, and books no part.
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

/// A named frame of `keys` keys under the pair's presets `prefill` and the
/// hash ring, whose number is left unread once its one prefill is over
/// its thresholds: the frame is then decided as one that names no worker.
/// With no key that is its pair's entry, over the pair's two lists, and
/// with a key the entry for three lists. One request fits a pool while
/// the prefill is under its thresholds. The next finds the pools full: it
/// takes a ticket and no encoder, and books no part.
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

/// A named frame the encode pass is not laid for is asked of its admission
/// where no prefill is counted: under two hash rings, with its one prefill
/// over its thresholds ([`left_unread_takes_a_ticket`]).
#[test]
fn a_held_frame_no_prefill_is_counted_for_takes_a_ticket_too() {
    left_unread_takes_a_ticket(RING, 0);
}

/// So is one whose pair no prefill opens: under a ring on the decode's
/// side alone, with its one prefill over its thresholds
/// ([`left_unread_takes_a_ticket`]). A frame with a key is asked there
/// too, by the entry for three lists.
#[test]
fn a_held_frame_whose_pair_no_prefill_opens_takes_a_ticket_too() {
    left_unread_takes_a_ticket("round_robin", 0);
    left_unread_takes_a_ticket("round_robin", 1);
}

/// [`holding_document`] of one send a worker, whose admission holds the
/// bands from -100 to -1 in the place of band 0. Its first queue gives
/// the bands from -10 to -1 the right to put a placed request of a lower
/// band out (`can_preempt`), and its second holds the bands under them.
/// Two requests wait at the most.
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
                    "priority": { "min": -10, "max": -1 },
                    "size": 2,
                    "timeout_ms": 60000,
                    "can_preempt": true,
                },
                { "priority": { "min": -100, "max": -11 }, "size": 2, "timeout_ms": 60000 },
            ],
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document
}

/// An encode request stands on its controller's list as its pair does,
/// under its pair's one lease, from its prefill's send. The word that its
/// items went out to their encoder comes first, and the file tells it to
/// nobody: it lists nothing. An arrival of a band with the right that
/// finds the prefills full names the lease, once, to the gateway that
/// holds it.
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
