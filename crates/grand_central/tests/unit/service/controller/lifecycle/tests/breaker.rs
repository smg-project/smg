//! A request's end on the circuit breaker of the worker that served it:
//! what a `Completed` frame of a lease on file records on the replica's
//! worker object, and which ends record nothing. And the end of a request
//! its gateway placed itself, which comes under the gateway's own id:
//! what stands in the lease's place there, and that no file is handed a
//! frame under such an id.
//!
//! Each case runs over a store that holds the controller's word with its
//! worker objects ([`tells`]) and reads the breaker as a decision's
//! record of the worker reads it. The breaker's numbers are the worker
//! crate's own: five failures in a row open it.

use std::{cell::Cell, sync::Arc, time::Instant};

use tonic::{Code, Status};

use super::{
    super::{completed as completed_here, dispatched, released, tells},
    a_completed, a_dispatched, a_released, completed, counting, issued_on, issued_pair, state, A,
    COUNTED,
};
use crate::{
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::decision_slots::tests::{holder, ready},
        proto::{self, completed::Class},
    },
    store::{Hand, LeaseState, MemoryStore},
    tracking::lease::LeaseId,
    worker_host::{Members, Objects},
};

/// A store under the controller's word over its worker objects, with the
/// least-load preset in force and two ready workers.
fn bed() -> (Arc<MemoryStore>, Arc<Objects<Members>>, [WorkerId; 2]) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    assert!(tells(&store, &objects), "the store's first word is kept");
    let workers = ["a", "b"].map(|key| {
        ready(
            &store,
            &objects,
            key,
            COUNTED,
            Role::Single,
            WireModes::HTTP,
        )
    });
    drop(counting(&store, 1));
    (store, objects, workers)
}

/// Whether the breaker of `worker`'s object lets a request pass, as a
/// decision's record of the worker reads it.
fn passes(objects: &Objects<Members>, worker: WorkerId) -> bool {
    let object = objects.object_of(worker).expect("the worker's object");
    object.routing_state().can_execute
}

/// One request the controller placed on `booked`, from its lease's issue
/// to its end: the gateway's `Completed` names `served` and states
/// `status` under `class`. The lease `id` leaves the file whatever is
/// recorded.
fn ends(
    store: &MemoryStore,
    id: u64,
    (booked, served): (WorkerId, WorkerId),
    (status, class): (u32, Class),
) {
    let t0 = Instant::now();
    issued_on(store, id, 1, booked, t0);
    let hand = Hand::new(A);
    dispatched(store, &hand, &a_dispatched(id), t0).expect("the frame reads");
    let frame = proto::Completed {
        status,
        class: class.into(),
        ..a_completed(id, served)
    };
    completed(store, &hand, &frame).expect("the frame reads");
    assert_eq!(state(store, A, id), None, "the lease {id} ended");
}

/// Five failed ends in a row open the breaker of the worker that served
/// them, and of no other. A good end between them starts the row again.
#[test]
fn five_failed_ends_in_a_row_open_the_served_workers_breaker() {
    let (store, objects, [a, b]) = bed();
    let failed = |id| ends(&store, id, (a, a), (500, Class::ServerError));
    (1..=4).for_each(failed);
    assert!(passes(&objects, a), "four failures in a row");
    ends(&store, 5, (a, a), (200, Class::Ok));
    (6..=9).for_each(failed);
    assert!(passes(&objects, a), "four failures behind a good end");
    failed(10);
    assert!(!passes(&objects, a), "the fifth failure in a row");
    assert!(passes(&objects, b), "a worker that served none of them");
}

/// A failed connect and a cancel record nothing, whatever status the
/// gateway states beside the class. Neither is a failure, which would
/// open the breaker at the fifth end, nor a success, which would start
/// the row again. Nor is a status the worker counts as capacity pushback.
#[test]
fn a_failed_connect_a_cancel_and_a_capacity_status_record_nothing() {
    let (store, objects, [a, _]) = bed();
    (1..=4).for_each(|id| ends(&store, id, (a, a), (502, Class::ServerError)));
    let silent = [
        (502, Class::ConnectFailed),
        (200, Class::ConnectFailed),
        (500, Class::Cancelled),
        (200, Class::Cancelled),
        (0, Class::Cancelled),
        (429, Class::ClientError),
    ];
    for (id, said) in (5..).zip(silent) {
        ends(&store, id, (a, a), said);
        assert!(passes(&objects, a), "an end said {said:?} opens nothing");
    }
    ends(&store, 11, (a, a), (504, Class::Timeout));
    assert!(
        !passes(&objects, a),
        "the fifth failure: no end between started the row again"
    );
}

/// A status under 100 is no HTTP status: a frame may state a gRPC code,
/// or none. Such an end is read by its class. A server's error and a
/// timeout are failures, and an end the worker answered is a success.
#[test]
fn a_status_under_100_is_read_by_the_frames_class() {
    let (store, objects, workers) = bed();
    // A good end with no status, and a client's error under a gRPC code.
    let answered = [(0, Class::Ok), (3, Class::ClientError)];
    for ((worker, good), first) in workers.into_iter().zip(answered).zip([1, 101]) {
        let ended = |id, said| ends(&store, id, (worker, worker), said);
        // gRPC's UNAVAILABLE is 14: read as a status it is a success.
        (first..first + 4).for_each(|id| ended(id, (14, Class::ServerError)));
        ended(first + 4, good);
        (first + 5..first + 9).for_each(|id| ended(id, (0, Class::Timeout)));
        assert!(passes(&objects, worker), "four failures behind {good:?}");
        ended(first + 9, (13, Class::ServerError));
        assert!(!passes(&objects, worker), "five failures in a row");
    }
}

/// The worker a frame says served must be the one the lease books on
/// that side: a breaker closes its worker for every gateway. An end that
/// names another worker records on neither, and its lease ends all the
/// same.
#[test]
fn an_end_that_names_a_worker_its_lease_does_not_book_records_nothing() {
    let (store, objects, [a, b]) = bed();
    (1..=5).for_each(|id| ends(&store, id, (a, b), (500, Class::ServerError)));
    assert!(passes(&objects, a) && passes(&objects, b));
    // The same ends that name the worker the lease books open it.
    (6..=10).for_each(|id| ends(&store, id, (a, a), (500, Class::ServerError)));
    assert!(!passes(&objects, a) && passes(&objects, b));
}

/// A pair's lease is recorded by side: the end of its decode side counts
/// on the decode's worker, and the prefill's on the prefill's.
#[test]
fn a_pairs_end_is_recorded_on_the_worker_of_the_side_it_names() {
    let (store, objects, [prefill, decode]) = bed();
    let (t0, hand) = (Instant::now(), Hand::new(A));
    for id in 1..=5 {
        issued_pair(&store, (id, 1), (prefill, decode), LeaseState::ISSUED, t0);
        let sides = [
            (proto::Side::Decode, decode, 503, Class::ServerError),
            (proto::Side::Prefill, prefill, 200, Class::Ok),
        ];
        for (side, served, status, class) in sides {
            let sent = proto::Dispatched {
                side: side.into(),
                ..a_dispatched(id)
            };
            dispatched(&store, &hand, &sent, t0).expect("the frame reads");
            let ended = proto::Completed {
                side: side.into(),
                status,
                class: class.into(),
                ..a_completed(id, served)
            };
            completed(&store, &hand, &ended).expect("the frame reads");
        }
        assert_eq!(state(&store, A, id), None, "both sides of {id} ended");
    }
    assert!(passes(&objects, prefill), "the prefill's ends were good");
    assert!(!passes(&objects, decode), "the decode's five ends failed");
}

/// A pair's file answers a frame for a side that ended before, while its
/// other side lives. Only the frame that ends a live side is the
/// request's end: one failed completion said five times records one
/// failure. Three more requests that fail leave the breaker closed, and
/// the fourth opens it.
#[test]
fn a_pairs_side_that_ended_before_records_nothing_again() {
    let (store, objects, [prefill, decode]) = bed();
    let (t0, hand) = (Instant::now(), Hand::new(A));
    issued_pair(&store, (1, 1), (prefill, decode), LeaseState::ISSUED, t0);
    let sent = proto::Dispatched {
        side: proto::Side::Decode.into(),
        ..a_dispatched(1)
    };
    dispatched(&store, &hand, &sent, t0).expect("the frame reads");
    let failed = proto::Completed {
        side: proto::Side::Decode.into(),
        status: 503,
        class: Class::ServerError.into(),
        ..a_completed(1, decode)
    };
    for _ in 0..5 {
        completed(&store, &hand, &failed).expect("the frame reads");
    }
    assert!(state(&store, A, 1).is_some(), "the prefill side lives");
    assert!(passes(&objects, decode), "one request failed once");
    (2..=4).for_each(|id| ends(&store, id, (decode, decode), (503, Class::ServerError)));
    assert!(passes(&objects, decode), "four failures in a row");
    ends(&store, 5, (decode, decode), (503, Class::ServerError));
    assert!(!passes(&objects, decode), "the fifth failure in a row");
    assert!(
        passes(&objects, prefill),
        "a worker that served none of them"
    );
}

/// The id of a request its gateway placed itself: the bit of a gateway's
/// own ids over a count of the gateway's own.
const fn own(count: u64) -> u64 {
    LeaseId::OWN | count
}

/// A gateway's ends under its own ids, one frame an end, each under an id
/// of its own: no lease is issued for any. The arm is handed the replica's
/// worker objects, as a session hands it.
struct OwnEnds<'a> {
    store: &'a MemoryStore,
    objects: &'a Objects<Members>,
    hand: Hand,
    count: Cell<u64>,
}

impl<'a> OwnEnds<'a> {
    fn of(store: &'a MemoryStore, objects: &'a Objects<Members>) -> Self {
        Self {
            store,
            objects,
            hand: Hand::new(A),
            count: Cell::new(0),
        }
    }

    /// One end on `side` that names `served` and states `status` under
    /// `class`.
    fn ends(&self, side: proto::Side, served: WorkerId, (status, class): (u32, Class)) {
        self.count.set(self.count.get() + 1);
        let frame = proto::Completed {
            side: side.into(),
            status,
            class: class.into(),
            ..a_completed(own(self.count.get()), served)
        };
        completed_here(self.store, &self.hand, self.objects, &frame).expect("the frame reads");
    }

    /// One end of a single request on `served`.
    fn single(&self, served: WorkerId, said: (u32, Class)) {
        self.ends(proto::Side::Single, served, said);
    }
}

/// Whether `hand` handed a frame to a file: a hand notes each file it
/// handed to, and its debug form shows the notes.
fn handed(hand: &Hand) -> bool {
    format!("{hand:?}") != format!("{:?}", Hand::new(hand.gateway()))
}

/// A request its gateway placed itself ends under the gateway's own id,
/// which names no lease. Five such failed ends in a row open the breaker
/// of the worker that served them, and of no other. A good end between
/// them starts the row again, and so does a good end under a lease: one
/// breaker hears both.
#[test]
fn five_failed_ends_under_own_ids_open_the_served_workers_breaker() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed = |_| told.single(a, (500, Class::ServerError));
    (0..4).for_each(failed);
    assert!(passes(&objects, a), "four failures in a row");
    told.single(a, (200, Class::Ok));
    (0..4).for_each(failed);
    assert!(passes(&objects, a), "four failures behind a good end");
    ends(&store, 1, (a, a), (200, Class::Ok));
    (0..4).for_each(failed);
    assert!(
        passes(&objects, a),
        "four failures behind a leased good end"
    );
    failed(4);
    assert!(!passes(&objects, a), "the fifth failure in a row");
    assert!(passes(&objects, b), "a worker that served none of them");
}

/// An end under an own id is read by the rules of a leased one. A failed
/// connect, a cancel and a capacity status record nothing, whatever status
/// stands beside the class. A status under 100 is read by the class.
#[test]
fn an_end_under_an_own_id_is_read_by_the_rules_of_a_leased_end() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    (0..4).for_each(|_| told.single(a, (502, Class::ServerError)));
    let silent = [
        (502, Class::ConnectFailed),
        (200, Class::ConnectFailed),
        (500, Class::Cancelled),
        (200, Class::Cancelled),
        (0, Class::Cancelled),
        (429, Class::ClientError),
    ];
    for said in silent {
        told.single(a, said);
        assert!(passes(&objects, a), "an end said {said:?} opens nothing");
    }
    told.single(a, (504, Class::Timeout));
    assert!(
        !passes(&objects, a),
        "the fifth failure: no end between started the row again"
    );

    // gRPC's UNAVAILABLE is 14: read as a status it is a success.
    (0..4).for_each(|_| told.single(b, (14, Class::ServerError)));
    told.single(b, (0, Class::Ok));
    (0..4).for_each(|_| told.single(b, (0, Class::Timeout)));
    assert!(passes(&objects, b), "four failures behind a good end");
    told.single(b, (13, Class::ServerError));
    assert!(!passes(&objects, b), "five failures in a row");
}

/// What stands in the lease's place under an own id: the worker the frame
/// says served has an object here, and its role is the frame's side. An
/// end that names a worker with no object, or a side that is not its
/// worker's role, records nothing and is not refused. Nor does the encode
/// side, of an encoder or of any worker: no lease's end records one.
#[test]
fn an_end_under_an_own_id_is_held_to_its_workers_object_and_role() {
    let (store, objects, [single, _]) = bed();
    let of = |key, role| ready(&store, &objects, key, COUNTED, role, WireModes::HTTP);
    let (prefill, decode) = (of("p", Role::Prefill), of("d", Role::Decode));
    let encoder = of("e", Role::Encode);
    let told = OwnEnds::of(&store, &objects);
    let failed = |side, served| {
        (0..5).for_each(|_| told.ends(side, served, (500, Class::ServerError)));
    };

    failed(proto::Side::Single, WorkerId(u64::MAX));
    let other_role = [
        (proto::Side::Prefill, single),
        (proto::Side::Decode, single),
        (proto::Side::Single, prefill),
        (proto::Side::Decode, prefill),
        (proto::Side::Single, decode),
        (proto::Side::Prefill, decode),
        (proto::Side::Single, encoder),
    ];
    for (side, served) in other_role {
        failed(side, served);
        assert!(passes(&objects, served), "{side:?} is not its role");
    }
    for served in [encoder, single, prefill, decode] {
        failed(proto::Side::Encode, served);
        assert!(passes(&objects, served), "the encode side records none");
    }

    // The same ends on the side each worker's role names open its breaker.
    let own_role = [
        (proto::Side::Single, single),
        (proto::Side::Prefill, prefill),
        (proto::Side::Decode, decode),
    ];
    for (side, served) in own_role {
        failed(side, served);
        assert!(!passes(&objects, served), "{side:?} is its role");
    }
    assert!(passes(&objects, encoder));
}

/// A pair its gateway placed itself ends under one own id, one completion
/// a side. Each is recorded on the worker of its own side.
#[test]
fn a_self_placed_pairs_two_ends_come_under_one_own_id() {
    let (store, objects, _) = bed();
    let of = |key, role| ready(&store, &objects, key, COUNTED, role, WireModes::HTTP);
    let (prefill, decode) = (of("p", Role::Prefill), of("d", Role::Decode));
    let hand = Hand::new(A);
    for count in 1..=5 {
        let sides = [
            (proto::Side::Decode, decode, 503, Class::ServerError),
            (proto::Side::Prefill, prefill, 200, Class::Ok),
        ];
        for (side, served, status, class) in sides {
            let ended = proto::Completed {
                side: side.into(),
                status,
                class: class.into(),
                ..a_completed(own(count), served)
            };
            completed_here(&store, &hand, &objects, &ended).expect("the frame reads");
        }
    }
    assert!(passes(&objects, prefill), "the prefill's ends were good");
    assert!(!passes(&objects, decode), "the decode's five ends failed");
}

/// No file is handed a frame under an own id: not a dispatch, a
/// completion or a release. None could find a lease there, and each would
/// take a slot of a file's ring. A frame under a controller's id is
/// handed to its file as before, also where the file holds no such lease.
#[test]
fn no_file_is_handed_a_frame_under_an_own_id() {
    let (store, objects, [a, _]) = bed();
    let (t0, hand) = (Instant::now(), Hand::new(A));
    dispatched(&store, &hand, &a_dispatched(own(1)), t0).expect("the frame reads");
    assert!(!handed(&hand), "a dispatch under an own id");
    completed_here(&store, &hand, &objects, &a_completed(own(1), a)).expect("the frame reads");
    assert!(!handed(&hand), "a completion under an own id");
    released(&store, &hand, &a_released(own(1))).expect("the frame reads");
    assert!(!handed(&hand), "a release under an own id");

    let hands = [Hand::new(A), Hand::new(A), Hand::new(A)];
    dispatched(&store, &hands[0], &a_dispatched(77), t0).expect("the frame reads");
    completed_here(&store, &hands[1], &objects, &a_completed(77, a)).expect("the frame reads");
    released(&store, &hands[2], &a_released(77)).expect("the frame reads");
    assert!(
        hands.iter().all(handed),
        "a controller's id, on file or not"
    );
}

/// A frame under an own id is read whole before anything else, as one
/// under a lease is: one that reads wrong is refused by its field's name.
#[test]
fn a_frame_under_an_own_id_that_reads_wrong_is_refused_by_its_fields_name() {
    let (store, objects, [a, _]) = bed();
    let (t0, hand) = (Instant::now(), Hand::new(A));
    let refused = |result: Result<(), Status>, message: &str| {
        let status = result.expect_err("the frame is refused");
        assert_eq!(
            (status.code(), status.message()),
            (Code::InvalidArgument, message)
        );
    };
    let none = |field: &str| format!("{field} is 99, which names none this version knows");

    let frame = proto::Dispatched {
        side: 99,
        ..a_dispatched(own(1))
    };
    let read = dispatched(&store, &hand, &frame, t0);
    refused(read, &none("Dispatched.side"));
    let frame = proto::Dispatched {
        target_index: 256,
        ..a_dispatched(own(1))
    };
    let read = dispatched(&store, &hand, &frame, t0);
    refused(
        read,
        "Dispatched.target_index is 256: 255 is the most it holds",
    );

    let frame = proto::Completed {
        side: 99,
        ..a_completed(own(1), a)
    };
    let read = completed_here(&store, &hand, &objects, &frame);
    refused(read, &none("Completed.side"));
    let frame = proto::Completed {
        class: 99,
        ..a_completed(own(1), a)
    };
    let read = completed_here(&store, &hand, &objects, &frame);
    refused(read, &none("Completed.class"));
    let frame = proto::Completed {
        status: 65_536,
        ..a_completed(own(1), a)
    };
    let read = completed_here(&store, &hand, &objects, &frame);
    refused(
        read,
        "Completed.status is 65536: 65535 is the most it holds",
    );

    let frame = proto::Released {
        reason: 99,
        ..a_released(own(1))
    };
    refused(released(&store, &hand, &frame), &none("Released.reason"));
    let frame = proto::Released {
        side: 99,
        ..a_released(own(1))
    };
    refused(released(&store, &hand, &frame), &none("Released.side"));
    assert!(!handed(&hand), "a refused frame is handed nowhere");
}

/// The two halves meet. What a host's link writes of a request the host
/// placed itself is what this door counts: five failed ends of one worker,
/// each the frame the link's writer makes of an outcome, open that
/// worker's breaker, and no other's.
#[cfg(feature = "follower")]
#[test]
fn the_ends_a_hosts_link_writes_open_the_served_workers_breaker() {
    use crate::{
        service::client::wire,
        tracking::lease::{Outcome, Said, Side, TransportClass},
    };

    let (store, objects, [a, b]) = bed();
    let hand = Hand::new(A);
    for count in 0..5 {
        assert!(passes(&objects, a), "{count} failed ends in a row");
        let outcome = Outcome {
            side: Side::Single,
            served: a,
            ..Outcome::reported(503, TransportClass::ServerError)
        };
        let said = wire::frame(LeaseId(own(count)), Side::Single, Said::Completed(outcome));
        let proto::gateway_frame::Frame::Completed(frame) = said else {
            panic!("a completion");
        };
        completed_here(&store, &hand, &objects, &frame).expect("the frame reads");
    }
    assert!(!passes(&objects, a), "the fifth failed end in a row");
    assert!(passes(&objects, b), "a worker the host named in none");
}
