//! The cases of a send's end on a controller's load limit. A load limit
//! counts a request from its send on, and lets it go where the lease it was
//! sent under ends: at its gateway's `Completed` frame, or at a release
//! that finds the lease dispatched. Each case files its leases as a
//! deciding thread does ([`filed`]), tells their words through the file,
//! and reads the load limit behind the engine's upkeep ([`swept`]): an end
//! restates nothing by itself.

use super::*;
use crate::service::controller::hello_pages::{
    release_held, release_unlisted,
    tests::{counted, page, single},
};

/// A store and the holder of its worker objects.
type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// The lease of request `id`, filed and then dispatched by its gateway's
/// frame: a request in flight.
fn in_flight(bed: &Bed, hand: &Hand, id: u8) -> Lease {
    let filed = filed(bed, id, 1).expect("the store files the lease");
    let lease = filed.expect("a pick");
    let frame = a_dispatched(lease.id.0);
    lifecycle::dispatched(&bed.0, hand, &frame, Instant::now()).expect("the frame reads");
    lease
}

/// What the load limit reads behind the engine's upkeep, which a controller's
/// tick runs: it restates each worker's part.
fn swept(store: &MemoryStore) -> (Vec<f64>, usize) {
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    booked_on(store)
}

/// A send leaves a controller's load limit at its lease's end. The load
/// limit counts the request from its `Dispatched` frame. Its `Completed`
/// frame restates nothing, and the upkeep behind it reads the load limit
/// less that send.
#[test]
fn a_send_leaves_the_load_limit_at_its_leases_end() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = in_flight(&bed, &hand, 1);
    assert_eq!(swept(store), (vec![1.0], 0), "in flight behind an upkeep");

    completed(store, &hand, &a_completed(lease.id.0, lease.booked)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0], 0), "an end restates nothing");
    assert_eq!(swept(store), (vec![0.0], 0), "the upkeep reads the end");
}

/// A held request passes at the end of the request ahead, with no report
/// between. Two requests fill the load limit and are sent. A third takes a
/// ticket, which waits on behind an upkeep. The first lease's `Completed`
/// frame and one upkeep later, the same ticket is answered a pick.
#[test]
fn a_held_request_passes_at_the_end_of_the_request_ahead() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = in_flight(&bed, &hand, 1);
    in_flight(&bed, &hand, 2);
    let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
    assert_eq!(swept(store), (vec![2.0], 0), "both are in flight");
    let waits = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert_eq!(ticket_of(&waits), ticket, "the ticket waits on");

    completed(store, &hand, &a_completed(first.id.0, first.booked)).expect("the frame reads");
    swept(store);
    let turned = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert!(turned.pick().is_some(), "its turn came: {turned:?}");
}

/// A gateway that is let go past its grace ends the sends of its leases.
/// The controller releases each of its leases as expired, by its own
/// word. One it finds dispatched was counted as a send, and no
/// `Completed` frame will follow: the release ends that send.
#[test]
fn a_gateway_that_is_let_go_ends_the_sends_of_its_dispatched_leases() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    in_flight(&bed, &hand, 1);
    in_flight(&bed, &hand, 2);
    assert_eq!(swept(store), (vec![2.0], 0), "both are in flight");

    assert_eq!(store.drop_gateways(&[GATEWAY]), [2]);
    assert_eq!(store.live(GATEWAY), 0, "both leases left the file");
    assert_eq!(swept(store), (vec![0.0], 0), "and both sends the line");
}

/// A release ends a send only where it finds its lease dispatched. A
/// gateway's `Released` frame behind its own `Dispatched` ends the send.
/// One said in the place of a dispatch ends none: no count took a send of
/// its request, and the send another request holds on its worker stays.
#[test]
fn a_release_ends_a_send_only_behind_its_dispatch() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let release = |lease: &Lease| {
        let frame = a_released(lease.id.0);
        lifecycle::released(store, &hand, &frame).expect("the frame reads");
    };
    let (first, second) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    release(&first);
    assert_eq!(swept(store), (vec![1.0], 0), "the first request's send");

    // One request is given up ahead of its send on each worker: on the
    // one that holds the second request's send too.
    let mut stood = Vec::new();
    for id in 3..=4 {
        let waiting = filed(&bed, id, 1).expect("the store files the lease");
        let waiting = waiting.expect("a pick");
        assert_eq!(booked_on(store), (vec![2.0], 1), "booked, and not sent");
        release(&waiting);
        stood.push(waiting.booked);
    }
    assert!(stood.contains(&second.booked), "{stood:?}");
    assert_eq!(swept(store), (vec![1.0], 0), "no send ended with them");
}

/// A release ends no send behind a dispatch that named no target of its
/// pick. The file marks such a lease dispatched, and tells nothing of
/// that dispatch: no count took a send of the request. So its release
/// ends none, and the send another request holds on its worker stays.
#[test]
fn a_release_behind_a_dispatch_that_named_no_target_ends_no_send() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (first, second) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(swept(store), (vec![1.0], 0), "the second request's send");

    // One request on each worker is sent under an index its pick holds no
    // target at, and then released: on the worker that holds the second
    // request's send too.
    let mut stood = Vec::new();
    for id in 3..=4 {
        let unnamed = filed(&bed, id, 1).expect("the store files the lease");
        let unnamed = unnamed.expect("a pick");
        let mut frame = a_dispatched(unnamed.id.0);
        frame.target_index = 7;
        lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("the frame reads");
        let on_file = MemoryStore::get(store, GATEWAY, unnamed.id).expect("on file");
        assert!(
            matches!(on_file.state, LeaseState::Dispatched { .. }),
            "{on_file:?}"
        );
        assert_eq!(swept(store), (vec![1.0], 0), "no count took its send");
        lifecycle::released(store, &hand, &a_released(unnamed.id.0)).expect("the frame reads");
        stood.push(unnamed.booked);
    }
    assert!(stood.contains(&second.booked), "{stood:?}");
    assert_eq!(swept(store), (vec![1.0], 0), "no send ended with them");
}

/// Neither does a completion end a send behind such a dispatch. The
/// file lends that end with the lease's own target, and the lease stands
/// dispatched: its teller answers the rule that no count took the send
/// of the request. So the send another request holds on its worker
/// stays.
#[test]
fn an_end_behind_a_dispatch_that_named_no_target_ends_no_send() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (first, second) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(swept(store), (vec![1.0], 0), "the second request's send");

    // One request on each worker is sent under an index its pick holds no
    // target at, and then ends: on the worker that holds the second
    // request's send too.
    let mut stood = Vec::new();
    for id in 3..=4 {
        let unnamed = filed(&bed, id, 1).expect("the store files the lease");
        let unnamed = unnamed.expect("a pick");
        let mut frame = a_dispatched(unnamed.id.0);
        frame.target_index = 7;
        lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("the frame reads");
        assert_eq!(swept(store), (vec![1.0], 0), "no count took its send");
        let frame = a_completed(unnamed.id.0, unnamed.booked);
        completed(store, &hand, &frame).expect("the frame reads");
        stood.push(unnamed.booked);
    }
    assert!(stood.contains(&second.booked), "{stood:?}");
    assert_eq!(swept(store), (vec![1.0], 0), "no send ended with them");
}

/// A gateway that says `Hello` again lists the leases it holds. A lease
/// on file that stands dispatched and that its pages do not list is
/// released by the controller: its gateway holds the request no more, and
/// its send leaves the load limit with it. The send of a lease the pages list
/// stays.
#[test]
fn a_hello_that_lists_no_such_lease_ends_its_send() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (gone, kept) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    let mut listed = single(kept.id.0);
    listed.dispatched = true;
    let mut pages = counted(1, 0);
    pages
        .page(&page(vec![listed], true))
        .expect("the page reads");

    release_unlisted(store, &hand, &pages, false, || false);
    let state = |lease: &Lease| {
        let record = MemoryStore::get(store, GATEWAY, lease.id);
        record.map(|record| record.state)
    };
    assert_eq!(state(&gone), None, "no page lists it: it left the file");
    assert!(matches!(state(&kept), Some(LeaseState::Dispatched { .. })));
    assert_eq!(swept(store), (vec![1.0], 0), "the listed lease's send");
}

/// A frame under a gateway's own id names no lease on file: the gateway
/// placed that request itself, and told its controller no send of it. A
/// `Completed` or a `Released` under such an id moves no load limit, though the
/// id reads as a filed lease's beside its own bit.
#[test]
fn an_end_under_a_gateways_own_id_moves_no_load_limit() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = in_flight(&bed, &hand, 1);
    let own = LeaseId::OWN | lease.id.0;

    completed(store, &hand, &a_completed(own, lease.booked)).expect("the frame reads");
    lifecycle::released(store, &hand, &a_released(own)).expect("the frame reads");
    assert_eq!(store.live(GATEWAY), 1, "the lease on file stands");
    assert_eq!(swept(store), (vec![1.0], 0), "and its send on the line");
}

/// Two requests of [`GATEWAY`] in flight on a load limit they fill, two
/// more of its requests on tickets, and a request of [`OTHER`] on a ticket
/// behind those two: the gateway's two tickets, then that last one.
fn behind_two_held(bed: &Bed, hand: &Hand) -> ([u64; 2], u64) {
    in_flight(bed, hand, 1);
    in_flight(bed, hand, 2);
    let own = [3, 4].map(|id| ticket_of(&asked(bed, (id, GATEWAY), None, false)));
    let theirs = ticket_of(&asked(bed, (5, OTHER), None, false));
    assert_eq!(swept(&bed.0), (vec![2.0], 0), "both are in flight");
    (own, theirs)
}

/// A process that starts again under its gateway's name holds no request,
/// so no ticket of that gateway stands ahead of another's. Its `Hello`
/// says that it holds nothing: the controller drops the gateway's two
/// tickets, and then releases its two sends. The room they leave goes to
/// the other gateway's held request. Its turn is told at the upkeep
/// behind that `Hello`, where each worker reads no send, and it is
/// answered a worker: a turn is no load, and its pick is one. With the
/// two tickets left on file the two workers' room would go to them: the
/// other request would wait a lease's dispatch deadline and one upkeep
/// more, behind two turns that nobody takes up.
#[test]
fn a_gateway_that_starts_again_leaves_no_ticket_ahead_of_anothers() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (_, theirs) = behind_two_held(&bed, &hand);
    let turns = put_out::session_of(store, OTHER);

    release_held(store, &hand, || false);
    assert_eq!(store.live(GATEWAY), 0, "no lease of the gateway stands");
    assert_eq!(swept(store), (vec![0.0], 0), "a turn adds no load");
    assert!(
        put_out::turned(store, GATEWAY).is_empty(),
        "both of the gateway's tickets left"
    );
    assert_eq!(turns.take(), [theirs], "the other gateway gets its turn");
    let placed = asked(&bed, (5, OTHER), Some(theirs), false);
    assert!(placed.pick().is_some(), "its turn came: {placed:?}");
    assert_eq!(booked_on(store), (vec![1.0], 1), "one part on the pick");
}

/// A session that a newer one replaced lets nothing go, whatever its
/// `Hello` said: the newer session's requests may hold what the file
/// holds. Both sends stand, and so do the gateway's two tickets, each in
/// its place: the other gateway's request waits on behind them.
#[test]
fn a_replaced_sessions_hello_drops_no_ticket() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (own, theirs) = behind_two_held(&bed, &hand);

    release_held(store, &hand, || true);
    assert_eq!(store.live(GATEWAY), 2, "both leases stand");
    assert_eq!(swept(store), (vec![2.0], 0), "and both sends");
    let again = |id, gateway, ticket| ticket_of(&asked(&bed, (id, gateway), Some(ticket), false));
    let waits = [
        again(3, GATEWAY, own[0]),
        again(4, GATEWAY, own[1]),
        again(5, OTHER, theirs),
    ];
    assert_eq!(waits, [own[0], own[1], theirs], "each ticket waits on");
}
