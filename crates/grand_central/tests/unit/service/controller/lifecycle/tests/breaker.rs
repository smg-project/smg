//! A request's end on the circuit breaker of the worker that served it:
//! what a `Completed` frame of a lease on file records on the replica's
//! worker object, and which ends record nothing.
//!
//! Each case runs over a store that holds the controller's word with its
//! worker objects ([`tells`]) and reads the breaker as a decision's
//! record of the worker reads it. The breaker's numbers are the worker
//! crate's own: five failures in a row open it.

use std::{sync::Arc, time::Instant};

use super::{
    super::{completed, dispatched, tells},
    a_completed, a_dispatched, counting, issued_on, issued_pair, state, A, COUNTED,
};
use crate::{
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::decision_slots::tests::{holder, ready},
        proto::{self, completed::Class},
    },
    store::{Hand, LeaseState, MemoryStore},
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
