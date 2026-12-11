//! The cases of a request that its controller puts out (`can_preempt`). An
//! arrival of a band with the right takes a ticket, and its controller
//! names the lease of a lower band whose send it heard last. Where that
//! lease ends with no byte sent, its room goes to the order's first
//! ticket. Each case decides and files as a deciding thread does, and
//! tells the leases' words through the file.

use super::*;
use crate::{engine::in_process::Turned, service::proto::completed::Class};

/// A store and the holder of its worker objects.
type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// [`full_at_two`] under a load limit that reopens at a quarter of a
/// worker's limit: a worker that one send filled has room again where a
/// restate reads no send of it.
fn crossed_at_two(right: bool) -> AppliedSpec {
    full_at_two(right, serde_json::json!(25))
}

/// The `round_robin` preset as generation 1 with an admission that holds
/// every band under zero. Its load limit of one send a worker reopens at
/// `reopen` percent of its ceiling. With `right`, a scheduler queue gives
/// the bands from -10 to -1 the right to put a placed request of a lower
/// band out. Over two workers two requests fill the load limit.
fn full_at_two(right: bool, reopen: serde_json::Value) -> AppliedSpec {
    let document = PolicySpec::preset("round_robin").expect("a preset of this build");
    let load_limit = serde_json::json!({
        "limit": 1,
        "metrics": [{ "name": "sent.requests" }],
        "reopen_at_percent": reopen,
    });
    granting(
        document,
        serde_json::json!({ "single": [load_limit] }),
        right,
    )
}

/// `document` as generation 1, whose first binding names an admission that
/// holds every band under zero, under `load_limits`. With `right`, its
/// first queue gives the bands from -10 to -1 the right to put a placed
/// request of a lower band out, and its second holds the bands under
/// them. With none, its one queue holds every band under zero. Eight
/// requests wait at the most, a second each. It is validated for a host
/// that states bands and holds requests. The one text of these cases'
/// admission: a pair's cases lay their document by it too.
pub(super) fn granting(
    mut document: PolicySpec,
    load_limits: serde_json::Value,
    right: bool,
) -> AppliedSpec {
    document.generation = 1;
    let queues = if right {
        serde_json::json!([
            {
                "priority": -1,
                "size": 8,
                "timeout_ms": 1000,
                "can_preempt": true,
            },
            { "priority": -11, "size": 8, "timeout_ms": 1000 },
        ])
    } else {
        serde_json::json!([{ "priority": -1, "size": 8, "timeout_ms": 1000 }])
    };
    let written = serde_json::json!({
        "load_limits": load_limits,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 8,
            "queues": queues,
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates for a host that holds requests")
}

/// The frame of request `id` in the band -5, which states `ticket`: an
/// arrival of a band that the first queue of [`crossed_at_two`] holds.
fn arrival(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame_of(id, ticket);
    frame.facts.as_mut().expect("the frame's facts").priority = -5;
    frame
}

/// The lease of request `id` of the band -100, filed as a deciding thread
/// files it.
fn leased(bed: &Bed, id: u8) -> Lease {
    let filed = filed(bed, id, 1).expect("the store files the lease");
    filed.expect("a pick")
}

/// The lease of request `id` of the band -100 whose frame names the worker
/// `number`, filed as a deciding thread files it: [`leased`] on the road
/// of a frame that names its worker.
fn leased_naming(bed: &Bed, id: u8, number: u32) -> Lease {
    let (store, objects) = bed;
    let mut frame = frame_of(id, None);
    frame.named_worker = Some(number);
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue(store, world, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the lease").expect("a pick")
}

/// The lease of request `id` of the band `band`, filed as a deciding thread files it.
fn leased_in(bed: &Bed, id: u8, band: i32) -> Lease {
    let (store, objects) = bed;
    let mut frame = frame_of(id, None);
    frame.facts.as_mut().expect("the frame's facts").priority = band;
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue(store, world, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the lease").expect("a pick")
}

/// The send of `lease`, as its gateway's frame says it.
fn send(bed: &Bed, hand: &Hand, lease: &Lease) {
    let frame = a_dispatched(lease.id.0);
    lifecycle::dispatched(&bed.0, hand, &frame, Instant::now()).expect("the frame reads");
}

/// The leases of the requests 1 and 2 of the band -100, each filed and
/// then sent, in that order: the load limit is full.
fn two_sent(bed: &Bed, hand: &Hand) -> [Lease; 2] {
    [1, 2].map(|id| {
        let lease = leased(bed, id);
        send(bed, hand, &lease);
        lease
    })
}

/// The end of `lease` as its gateway reports a request that it put out
/// behind its send, with no byte of the answer sent: cancelled, with no
/// time to a first token.
fn ended_with_no_byte(lease: &Lease) -> proto::Completed {
    proto::Completed {
        status: 499,
        class: Class::Cancelled.into(),
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        ..a_completed(lease.id.0, lease.booked)
    }
}

/// The list that `gateway`'s session takes at its start: the turns of its
/// tickets, and its leases that an arrival named to be put out.
pub(super) fn session_of(store: &MemoryStore, gateway: GatewayId) -> Arc<Turned> {
    store.with_snapshot(|world| world.front().turned_of(gateway))
}

/// The tickets of `gateway` whose turn stands, as a session that starts
/// is told them.
pub(super) fn turned(store: &MemoryStore, gateway: GatewayId) -> Vec<u64> {
    session_of(store, gateway).take()
}

/// One pass of the engine's upkeep, which a controller's tick runs.
pub(super) fn pass(store: &MemoryStore) {
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
}

/// How many requests of the band -100 the store's engine counted as put
/// out by an arrival of a band outside the contract's four: `None` while
/// it counted none.
pub(super) fn counted_out(store: &MemoryStore) -> Option<u64> {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        let mut count = None;
        admitted.expect("an admission is on").put_outs(|row| {
            if row.admission == "batch" && row.band == Some(-100) && row.by.is_none() {
                count = Some(row.count);
            }
        });
        count
    })
}

/// What the store's engine counted of the leases it named, for its log:
/// the frames sent, the requests put out, the tries lost.
pub(super) fn tries(store: &MemoryStore) -> [u64; 3] {
    store.with_snapshot(|world| world.front().tries())
}

/// The names that the store's engine counted as carried by no frame.
fn untold(store: &MemoryStore) -> u64 {
    store.with_snapshot(|world| world.front().untold())
}

/// An arrival of a band with the right finds the load limit full under a
/// controller, and takes a ticket. Its controller names the lease whose
/// send it heard last to the gateway that holds it, and counts nobody as
/// put out yet. That lease then ends with no byte sent, as its gateway
/// reports a request that it put out. The end counts the request as put
/// out, by its band and the arrival's, and hands its room to the arrival's
/// ticket in that call, over a load limit that still stands crossed.
///
/// The end of a send moves no load limit's use: the upkeep's pass ahead of
/// that end reads both sends, and so would the sums behind it. The end is
/// read behind its telling, and restates the lease's own worker first. So
/// the ticket's one booking is tried against sums that read that send no
/// more, and fits only so.
#[test]
fn the_room_of_a_lease_put_out_goes_to_the_arrivals_ticket_over_a_crossed_load_limit() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    assert_eq!(counted_out(store), None, "nobody was put out yet");

    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(
        session.take_named(),
        [sent[1].id.0],
        "the lease whose send was heard last"
    );
    assert_eq!(counted_out(store), None, "named, and not put out yet");
    assert_eq!(tries(store), [0, 0, 0], "its lease has not ended");
    assert_eq!(untold(store), 0, "its gateway's list took the name");
    pass(store);
    assert!(turned(store, OTHER).is_empty(), "the load limit is full");

    completed(store, &hand, &ended_with_no_byte(&sent[1])).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "counted at the lease's end");
    assert_eq!(tries(store), [0, 1, 0], "the try put a request out");
    assert_eq!(
        turned(store, OTHER),
        [ticket],
        "the room goes to the ticket in the call that hears the end"
    );
    let placed = answered(&bed, arrival(3, Some(ticket)), OTHER, false);
    assert!(placed.pick().is_some(), "its turn came: {placed:?}");
    assert!(session.take_named().is_empty(), "one arrival names one");
}

/// A lease that was named and ends behind its first byte was put out by
/// nobody: its gateway sent a byte first. The try is counted as lost,
/// nothing is counted as put out and no room is owed: the call that hears
/// the end tells no turn. The ticket waits on as any held request does,
/// until the upkeep reads no send on that lease's worker, which has room
/// again from there.
#[test]
fn a_named_lease_that_ends_behind_its_first_byte_leaves_no_room_owed() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [sent[1].id.0]);
    let turns = session_of(store, OTHER);

    let ended = a_completed(sent[1].id.0, sent[1].booked);
    completed(store, &hand, &ended).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 1], "the try was lost to a first byte");
    assert!(turns.take().is_empty(), "the end owes no turn");
    pass(store);
    assert_eq!(counted_out(store), None, "its first byte went");
    assert_eq!(turns.take(), [ticket], "one worker has room again");
}

/// A lease that no arrival named ends as any lease does: it leaves the
/// list, and nothing is counted of it. Of the two leases that were sent,
/// the one heard last ends so. A request that is filed and not sent then
/// takes the room on that lease's worker, and an arrival names the one
/// lease that stands listed: the other one.
#[test]
fn a_lease_that_nobody_named_leaves_the_list_at_its_end() {
    // The load limit reopens under its ceiling, as by default.
    let bed = bed_of(full_at_two(true, serde_json::json!(90)));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    // Round robin comes back to its first pick's worker at its third
    // pick. That first lease is sent last and ends, so the request that
    // is filed behind its end lands on the worker that has room again.
    let ends = leased(&bed, 1);
    let stays = leased(&bed, 2);
    send(&bed, &hand, &stays);
    send(&bed, &hand, &ends);
    let ended = ended_with_no_byte(&ends);
    completed(store, &hand, &ended).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 0], "nobody named it");
    assert_eq!(counted_out(store), None);

    pass(store);
    let unsent = leased(&bed, 4);
    assert_eq!(unsent.booked, ends.booked, "the worker that reopened");
    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(
        session.take_named(),
        [stays.id.0],
        "the lease that ended stands on no list"
    );
}

/// A controller lists a lease where it hears the request's send, and not
/// before. Of two leases that fill the load limit, one was sent and the
/// other was only filed: the arrival names the one that was sent.
#[test]
fn an_arrival_names_no_lease_whose_send_was_not_heard() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let first = leased(&bed, 1);
    send(&bed, &hand, &first);
    let _unsent = leased(&bed, 2);

    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [first.id.0], "the one that was sent");
}

/// A dispatch whose index names no target of its pick is counted nowhere, and its booking ends:
/// its lease holds nothing of the sums, and an arrival that needs room puts it out for none.
/// The request of the band -100 is dispatched so, under each side a frame may name, and two of
/// the band -50 fill the load limit. The arrival names the newest of those, whose end frees one
/// send.
#[test]
fn an_arrival_names_no_lease_whose_dispatch_named_no_target_under_any_side() {
    let sides = [
        proto::Side::Single,
        proto::Side::Prefill,
        proto::Side::Decode,
        proto::Side::Encode,
    ];
    for side in sides {
        let bed = bed_of(crossed_at_two(true));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);
        let untaken = leased(&bed, 1);
        let frame = proto::Dispatched {
            target_index: 5,
            side: side.into(),
            ..a_dispatched(untaken.id.0)
        };
        lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("the frame reads");
        let fillers = [2, 3].map(|id| {
            let lease = leased_in(&bed, id, -50);
            send(&bed, &hand, &lease);
            lease
        });

        let _ticket = ticket_of(&answered(&bed, arrival(4, None), OTHER, false));
        assert_eq!(
            session.take_named(),
            [fillers[1].id.0],
            "{side:?}: the send heard last that the counts hold"
        );
    }
}

/// A frame that names its worker is decided on a road of its own. Under a
/// document that states the right its request is listed as any other: of
/// two leases that fill the load limit, the one whose frame named its
/// worker was sent last, and the arrival names it.
#[test]
fn a_request_whose_frame_names_its_worker_is_listed_as_any_other() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let first = leased(&bed, 1);
    send(&bed, &hand, &first);
    let naming = leased_naming(&bed, 2, 0);
    send(&bed, &hand, &naming);

    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [naming.id.0], "the send heard last");
}

/// A named lease that its gateway releases as abandoned sent no byte
/// either: the request was put out, and it is counted so. The counts hear
/// the end of its send ahead of the release's word, and the word's read
/// restates the lease's worker: the room goes to the arrival's ticket in
/// the call that hears the release, as at an end.
#[test]
fn a_named_lease_released_as_abandoned_was_put_out() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [sent[1].id.0]);

    let abandoned = proto::Released {
        reason: Reason::Abandoned.into(),
        ..a_released(sent[1].id.0)
    };
    lifecycle::released(store, &hand, &abandoned).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1));
    assert_eq!(tries(store), [0, 1, 0]);
    assert_eq!(
        turned(store, OTHER),
        [ticket],
        "the room goes on in the call that hears the release"
    );
}

/// A gateway whose session never took its list is told no lease: such a
/// session is older than the first that takes tickets, and its build reads
/// no such frame. The arrival takes its ticket and waits as any held
/// request does. The name is counted as one that no frame carried.
#[test]
fn a_gateway_whose_session_took_no_list_is_told_no_lease() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let _sent = two_sent(&bed, &hand);
    assert_eq!(untold(store), 0, "nobody is named yet");
    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(untold(store), 1, "the name that no list took");
    assert!(session_of(store, GATEWAY).take_named().is_empty());
}

/// Under a document whose admission states no right nobody is named. A
/// lease that ends cancelled with no byte sent is any request's end there:
/// nothing is counted and no room is owed, so the call that hears the end
/// tells no turn. The ticket's turn comes at the upkeep, which reads no
/// send on that lease's worker.
#[test]
fn under_a_document_that_states_no_right_nobody_is_named() {
    let bed = bed_of(crossed_at_two(false));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert!(session.take_named().is_empty(), "no entry states the right");
    let turns = session_of(store, OTHER);

    completed(store, &hand, &ended_with_no_byte(&sent[1])).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 0]);
    assert_eq!(counted_out(store), None);
    assert!(turns.take().is_empty(), "no turn at an unnamed lease's end");
    pass(store);
    assert_eq!(turns.take(), [ticket], "one worker has room again");
}
