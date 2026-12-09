//! A request's end on the circuit breaker of the worker that served it:
//! what a `Completed` frame of a lease on file records on the replica's
//! worker object, and which ends record nothing. And the end of a request
//! its gateway placed itself, which comes under the gateway's own id:
//! what stands in the lease's place there, the bound its session keeps,
//! and that no file is handed a frame under such an id.
//!
//! Each case runs over a store that holds the controller's word with its
//! worker objects ([`tells`]) and reads the breaker as a decision's
//! record of the worker reads it. The breaker's numbers are the worker
//! crate's own: five failures in a row open it.

use std::{
    cell::{Cell, RefCell},
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::{
        basic::{BasicWorker, Worker},
        builder::BasicWorkerBuilder,
    },
};
use tonic::{Code, Status};

use super::{
    super::{completed as completed_here, dispatched, released, tells, OwnFailed},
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

/// One session's ends under its gateway's own ids, one frame an end, each
/// under an id of its own: no lease is issued for any. The arm is handed
/// the replica's worker objects and the session's count, as a session
/// hands them.
struct OwnEnds<'a> {
    store: &'a MemoryStore,
    objects: &'a Objects<Members>,
    hand: Hand,
    count: Cell<u64>,
    said: RefCell<OwnFailed>,
}

impl<'a> OwnEnds<'a> {
    fn of(store: &'a MemoryStore, objects: &'a Objects<Members>) -> Self {
        Self {
            store,
            objects,
            hand: Hand::new(A),
            count: Cell::new(0),
            said: RefCell::default(),
        }
    }

    /// One end on `side` that names `served` and states `status` under
    /// `class`: the arm's answer, the worker whose failed end is the first
    /// the session's bound keeps from a breaker.
    fn says(
        &self,
        side: proto::Side,
        served: WorkerId,
        (status, class): (u32, Class),
    ) -> Option<WorkerId> {
        self.count.set(self.count.get() + 1);
        let frame = proto::Completed {
            side: side.into(),
            status,
            class: class.into(),
            ..a_completed(own(self.count.get()), served)
        };
        let said = &mut self.said.borrow_mut();
        completed_here(self.store, &self.hand, self.objects, said, &frame).expect("the frame reads")
    }

    /// [`Self::says`], for a case that reads the breaker alone.
    fn ends(&self, side: proto::Side, served: WorkerId, said: (u32, Class)) {
        let _named = self.says(side, served, said);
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
/// which names no lease. One session's failed ends of a worker are
/// recorded one short of the five that open its breaker: four in a row,
/// and none behind them. A failure under a lease is then the fifth. A good
/// end of the session for the worker starts its count again, as it starts
/// the breaker's row: four more are recorded.
#[test]
fn one_sessions_failed_ends_under_own_ids_stop_one_short_of_the_breaker() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed = |served| (0..9).for_each(|_| told.single(served, (500, Class::ServerError)));
    failed(a);
    assert!(passes(&objects, a), "nine failed ends of one session");
    ends(&store, 1, (a, a), (500, Class::ServerError));
    assert!(
        !passes(&objects, a),
        "four were recorded: a failure under a lease is the fifth"
    );
    assert!(passes(&objects, b), "a worker that served none of them");

    failed(b);
    told.single(b, (200, Class::Ok));
    failed(b);
    assert!(
        passes(&objects, b),
        "nine failed ends behind the session's good end"
    );
    ends(&store, 2, (b, b), (500, Class::ServerError));
    assert!(
        !passes(&objects, b),
        "four were recorded behind the good end: a failure under a lease is the fifth"
    );
}

/// The count is one session's, of what it recorded. Another session's
/// failed end is the fifth that opens the breaker: a gateway whose session
/// starts again counts from nothing. And a good end under a lease starts
/// the breaker's row again, not the session's count: it is applied at its
/// file, away from the session, whose next failed ends stay past its
/// bound.
#[test]
fn the_count_of_failed_ends_under_own_ids_is_one_sessions() {
    let (store, objects, [a, b]) = bed();
    let (one, other) = (OwnEnds::of(&store, &objects), OwnEnds::of(&store, &objects));
    let failed = |told: &OwnEnds<'_>, served| told.single(served, (500, Class::ServerError));
    (0..6).for_each(|_| failed(&one, a));
    assert!(passes(&objects, a), "six failed ends of one session");
    failed(&other, a);
    assert!(
        !passes(&objects, a),
        "another session's failed end is the fifth"
    );

    (0..4).for_each(|_| failed(&one, b));
    ends(&store, 1, (b, b), (200, Class::Ok));
    (0..4).for_each(|_| failed(&one, b));
    (2..=5).for_each(|id| ends(&store, id, (b, b), (500, Class::ServerError)));
    assert!(
        passes(&objects, b),
        "four leased failures behind a leased good end: the session's four were not recorded"
    );
    ends(&store, 6, (b, b), (500, Class::ServerError));
    assert!(!passes(&objects, b), "the fifth leased failure in a row");
}

/// The arm names a worker once a session: at the first failed end the
/// session's bound keeps from a breaker. Its session writes one warning
/// there, and none at a later end, of that worker or of another. The count
/// is each worker's own: four of the second worker's were recorded beside
/// the first's.
#[test]
fn the_first_failed_end_past_a_sessions_bound_is_named_once() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed = |served| told.says(proto::Side::Single, served, (500, Class::ServerError));
    assert!((0..4).all(|_| failed(a).is_none()), "four are recorded");
    assert_eq!(failed(a), Some(a), "the first failed end past the bound");
    assert!(
        (0..6).all(|_| failed(a).is_none() && failed(b).is_none()),
        "named once a session"
    );
    assert!(passes(&objects, a) && passes(&objects, b));
    ends(&store, 1, (b, b), (500, Class::ServerError));
    assert!(
        !passes(&objects, b),
        "four of the second worker's were recorded: a failure under a lease is the fifth"
    );
}

/// An end under an own id moves no breaker that is not closed. One failure
/// opens a breaker on trial again and two good ends close it: neither is
/// one gateway's to say of a worker the controller did not pick. At an
/// open breaker and at one on trial, a failed end and a good end under an
/// own id record nothing. The same ends under a lease move it. And the
/// session counts nothing of an end the breaker did not take: once the
/// breaker is closed again, four of its failed ends are recorded.
#[test]
fn an_end_under_an_own_id_moves_no_breaker_that_is_not_closed() {
    let (store, objects, [a, b]) = bed();
    let object = |worker| objects.object_of(worker).expect("the worker's object");
    let breaker = |worker| object(worker).circuit_breaker_state();
    let told = OwnEnds::of(&store, &objects);
    for (worker, first) in [(a, 1), (b, 101)] {
        let failed = |id| ends(&store, id, (worker, worker), (500, Class::ServerError));
        (first..first + 5).for_each(failed);
        assert_eq!(breaker(worker), CircuitState::Open);
        told.single(worker, (200, Class::Ok));
        told.single(worker, (500, Class::ServerError));
        assert_eq!(breaker(worker), CircuitState::Open);
        // On trial, as the breaker's own timeout puts it.
        assert!(object(worker).readmit_circuit_breaker());
        assert_eq!(breaker(worker), CircuitState::HalfOpen);
    }

    told.single(a, (500, Class::ServerError));
    assert_eq!(
        breaker(a),
        CircuitState::HalfOpen,
        "a failed end under an own id"
    );
    ends(&store, 6, (a, a), (500, Class::ServerError));
    assert_eq!(
        breaker(a),
        CircuitState::Open,
        "a failed end under a lease opens it again"
    );

    (0..2).for_each(|_| told.single(b, (200, Class::Ok)));
    assert_eq!(
        breaker(b),
        CircuitState::HalfOpen,
        "two good ends under own ids"
    );
    (106..=107).for_each(|id| ends(&store, id, (b, b), (200, Class::Ok)));
    assert_eq!(
        breaker(b),
        CircuitState::Closed,
        "two good ends under leases close it"
    );

    (0..9).for_each(|_| told.single(b, (500, Class::ServerError)));
    assert_eq!(
        breaker(b),
        CircuitState::Closed,
        "nine failed ends of one session"
    );
    ends(&store, 108, (b, b), (500, Class::ServerError));
    assert_eq!(
        breaker(b),
        CircuitState::Open,
        "its failed end at the open breaker was not counted: four were recorded"
    );
}

/// The breaker's state is read as it is stored. A decision's read puts an
/// open breaker whose timeout ran out on trial, and an end under an own id
/// never does: failed or good, it leaves that breaker open.
#[test]
fn an_end_under_an_own_id_puts_no_open_breaker_on_trial() {
    let settings = CircuitBreakerConfig {
        timeout_duration: Duration::ZERO,
        ..CircuitBreakerConfig::default()
    };
    let worker = <BasicWorkerBuilder>::new("http://own.fleet:8000")
        .circuit_breaker_config(settings)
        .build();
    (0..5).for_each(|_| worker.record_outcome(500));
    let stored = || worker.circuit_breaker.load().peek_state();
    assert_eq!(stored(), CircuitState::Open, "five failures in a row");
    let (mut said, id) = (OwnFailed::default(), WorkerId(1));
    assert_eq!(said.record(&worker, id, 200), None);
    assert_eq!(said.record(&worker, id, 500), None);
    assert_eq!(
        stored(),
        CircuitState::Open,
        "its timeout ran out, and no end under an own id moved it"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::HalfOpen,
        "a decision's read puts it on trial"
    );
}

/// The bound is one short of what opens the worker's own breaker, read on
/// its object and stated nowhere beside it. Two failed ends are recorded
/// where three open the breaker, four where five do, and none where one
/// does: one failure more, not the session's, then opens it. Each session
/// names its worker once, at its first failed end past the bound.
#[test]
fn the_bound_is_one_short_of_what_opens_the_workers_own_breaker() {
    for opens_at in [1, 3, 5] {
        let settings = CircuitBreakerConfig {
            failure_threshold: opens_at,
            ..CircuitBreakerConfig::default()
        };
        let worker = <BasicWorkerBuilder>::new("http://own.fleet:8000")
            .circuit_breaker_config(settings)
            .build();
        let (mut said, id) = (OwnFailed::default(), WorkerId(1));
        let named: Vec<_> = (0..9)
            .filter_map(|_| said.record(&worker, id, 500))
            .collect();
        assert_eq!(named, [id], "a breaker that opens at {opens_at}");
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Closed,
            "one session's failed ends alone, where {opens_at} open the breaker"
        );
        worker.record_outcome(500);
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Open,
            "one failure more: the session's were one short of {opens_at}"
        );
    }
}

/// A row of the count is of one life of a worker. A worker whose failed
/// ends met its session's bound leaves the holder and comes back under its
/// id: another object, with a breaker of its own. The session's failed
/// ends of it count from nothing, and four are recorded again.
#[test]
fn a_worker_that_left_and_came_back_counts_from_nothing() {
    let (store, objects, [a, _]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed = |served| (0..9).for_each(|_| told.single(served, (500, Class::ServerError)));
    failed(a);
    let row = objects.read_row(a).expect("the row");
    let left = objects.remove(&store, a, row.revision);
    assert!(left.is_some(), "the row leaves");
    let back = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    assert_eq!(back, a, "the worker comes back under its id");

    failed(back);
    assert!(passes(&objects, back), "nine failed ends of one session");
    ends(&store, 1, (back, back), (500, Class::ServerError));
    assert!(
        !passes(&objects, back),
        "four were recorded of its new life: a failure under a lease is the fifth"
    );
}

/// The count holds no more rows than the holder has objects, where a row
/// is added: the rows of workers that left are let go there. A worker that
/// stays keeps its row, so its failed ends stay past its session's bound.
#[test]
fn the_count_holds_no_more_rows_than_the_holder_has_objects() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed = |served| (0..9).for_each(|_| told.single(served, (500, Class::ServerError)));
    let rows = || told.said.borrow().in_a_row.len();
    failed(a);
    failed(b);
    assert_eq!((rows(), objects.len()), (2, 2));

    let row = objects.read_row(a).expect("the row");
    let left = objects.remove(&store, a, row.revision);
    assert!(left.is_some(), "the row leaves");
    assert_eq!(rows(), 2, "no end added a row since: its row stands");
    let c = ready(
        &store,
        &objects,
        "c",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    failed(c);
    assert_eq!(
        (rows(), objects.len()),
        (2, 2),
        "the row of the worker that left is let go"
    );

    failed(b);
    assert!(
        passes(&objects, b),
        "the worker that stayed kept its row: none more is recorded"
    );
    ends(&store, 1, (b, b), (500, Class::ServerError));
    assert!(
        !passes(&objects, b),
        "its four stand: a failure under a lease is the fifth"
    );
}

/// While the breaker a row counts for lives, the session records no failed
/// end of the worker on a second. An object laid in a standing one's place
/// stands with a breaker of its own for a moment, before it takes its
/// predecessor's over. A failed end said in that moment is recorded
/// nowhere, and a good end starts no count again: once the breaker is
/// taken over, the session's failed ends are still past its bound.
#[test]
fn an_object_that_has_not_taken_its_breaker_over_starts_no_count_again() {
    let worker = || <BasicWorkerBuilder>::new("http://own.fleet:8000").build();
    let streak = |worker: &BasicWorker| worker.circuit_breaker.load().consecutive_failures();
    let (first, second) = (worker(), worker());
    let (mut said, id) = (OwnFailed::default(), WorkerId(1));
    let named: Vec<_> = (0..9)
        .filter_map(|_| said.record(&first, id, 500))
        .collect();
    assert_eq!(named, [id], "the bound is met");
    assert_eq!(streak(&first), 4, "four were recorded");

    // The second object stands under the id with its own breaker.
    assert_eq!(said.record(&second, id, 500), None);
    assert_eq!(said.record(&second, id, 200), None);
    assert_eq!(
        streak(&second),
        0,
        "no failed end is recorded beside a breaker that holds the session's four"
    );

    // It takes its predecessor's breaker over, as a replacement does.
    second
        .circuit_breaker
        .store(first.circuit_breaker.load_full());
    assert_eq!(said.record(&second, id, 500), None);
    assert_eq!(streak(&second), 4, "still past the session's bound");
    second.record_outcome(500);
    assert_eq!(
        second.circuit_breaker_state(),
        CircuitState::Open,
        "one failure more, not the session's, opens it"
    );
}

/// An end reads its worker's breaker once, and its row and its record are
/// of the one read. Here an object takes its predecessor's breaker over
/// between an end's read and its record. A good end is then said of the
/// breaker that goes, and the row of the one taken over stays. A failed
/// end is recorded on the breaker that goes, and the session's next count
/// from nothing on the one taken over: four of them, and no fifth.
#[test]
fn an_end_is_recorded_on_the_breaker_it_read() {
    let worker = || <BasicWorkerBuilder>::new("http://own.fleet:8000").build();
    let streak = |worker: &BasicWorker| worker.circuit_breaker.load().consecutive_failures();
    let id = WorkerId(1);

    // A good end, of a session whose four stand on the first breaker.
    let (first, second) = (worker(), worker());
    let mut said = OwnFailed::default();
    (0..4).for_each(|_| assert_eq!(said.record(&first, id, 500), None));
    let read = second.circuit_breaker.load_full();
    second
        .circuit_breaker
        .store(first.circuit_breaker.load_full());
    assert_eq!(said.record_on(&second, &read, id, 200), None);
    assert_eq!(
        streak(&second),
        4,
        "the good end was said of the breaker that went: the four stand"
    );
    assert_eq!(
        said.record(&second, id, 500),
        Some(id),
        "and the session's row with them: its next failed end is past the bound"
    );
    assert_eq!(streak(&second), 4);
    drop(read);

    // A failed end, of a session that holds no row.
    let (first, second) = (worker(), worker());
    let mut said = OwnFailed::default();
    let read = second.circuit_breaker.load_full();
    second
        .circuit_breaker
        .store(first.circuit_breaker.load_full());
    assert_eq!(said.record_on(&second, &read, id, 500), None);
    assert_eq!(
        (read.consecutive_failures(), streak(&second)),
        (1, 0),
        "the failed end is recorded on the breaker it read"
    );
    drop(read);
    let named: Vec<_> = (0..9)
        .filter_map(|_| said.record(&second, id, 500))
        .collect();
    assert_eq!(named, [id], "the bound is met on the breaker taken over");
    assert_eq!(streak(&second), 4, "four of the session's, and no fifth");
    assert_eq!(second.circuit_breaker_state(), CircuitState::Closed);
}

/// An end under an own id is read by the rules of a leased one. A failed
/// connect, a cancel and a capacity status record nothing, whatever status
/// stands beside the class: none starts the breaker's row again, nor the
/// session's count. A status under 100 is read by the class.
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
        passes(&objects, a),
        "the session's fifth: no end between started its count again"
    );
    ends(&store, 1, (a, a), (504, Class::Timeout));
    assert!(
        !passes(&objects, a),
        "the fifth failure, under a lease: no end between started the row again"
    );

    // gRPC's UNAVAILABLE is 14: read as a status it is a success.
    (0..4).for_each(|_| told.single(b, (14, Class::ServerError)));
    told.single(b, (0, Class::Ok));
    (0..4).for_each(|_| told.single(b, (0, Class::Timeout)));
    assert!(passes(&objects, b), "four failures behind a good end");
    ends(&store, 2, (b, b), (13, Class::ServerError));
    assert!(!passes(&objects, b), "five failures in a row");
}

/// What stands in the lease's place under an own id: the worker the frame
/// says served has an object here, and its role is the frame's side. An
/// end that names a worker with no object, or a side that is not its
/// worker's role, records nothing and is not refused. Nor does the encode
/// side, of an encoder or of any worker: no lease's end records one.
///
/// The ends are two sessions', five of each: one session's alone stop one
/// short of a breaker, so they would open none where they were recorded.
#[test]
fn an_end_under_an_own_id_is_held_to_its_workers_object_and_role() {
    let (store, objects, [single, _]) = bed();
    let of = |key, role| ready(&store, &objects, key, COUNTED, role, WireModes::HTTP);
    let (prefill, decode) = (of("p", Role::Prefill), of("d", Role::Decode));
    let encoder = of("e", Role::Encode);
    let sessions = [OwnEnds::of(&store, &objects), OwnEnds::of(&store, &objects)];
    let failed = |side, served| {
        for told in &sessions {
            (0..5).for_each(|_| told.ends(side, served, (500, Class::ServerError)));
        }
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
/// a side. Each is recorded on the worker of its own side. The pairs are
/// one session's but the last, which is another's: one session's failed
/// ends stop one short of the decode's breaker.
#[test]
fn a_self_placed_pairs_two_ends_come_under_one_own_id() {
    let (store, objects, _) = bed();
    let of = |key, role| ready(&store, &objects, key, COUNTED, role, WireModes::HTTP);
    let (prefill, decode) = (of("p", Role::Prefill), of("d", Role::Decode));
    let hand = Hand::new(A);
    let (mut one, mut other) = (OwnFailed::default(), OwnFailed::default());
    for count in 1..=6 {
        assert!(
            passes(&objects, decode),
            "{count} pairs: five of them one session's"
        );
        let said = if count < 6 { &mut one } else { &mut other };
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
            completed_here(&store, &hand, &objects, said, &ended).expect("the frame reads");
        }
    }
    assert!(passes(&objects, prefill), "the prefill's ends were good");
    assert!(!passes(&objects, decode), "the decode's ends failed");
}

/// No file is handed a frame under an own id: not a dispatch, a
/// completion or a release. None could find a lease there, and each would
/// take a slot of a file's ring. A frame under a controller's id is
/// handed to its file as before, also where the file holds no such lease.
#[test]
fn no_file_is_handed_a_frame_under_an_own_id() {
    let (store, objects, [a, _]) = bed();
    let (t0, hand) = (Instant::now(), Hand::new(A));
    let said = &mut OwnFailed::default();
    dispatched(&store, &hand, &a_dispatched(own(1)), t0).expect("the frame reads");
    assert!(!handed(&hand), "a dispatch under an own id");
    completed_here(&store, &hand, &objects, said, &a_completed(own(1), a))
        .expect("the frame reads");
    assert!(!handed(&hand), "a completion under an own id");
    released(&store, &hand, &a_released(own(1))).expect("the frame reads");
    assert!(!handed(&hand), "a release under an own id");

    let hands = [Hand::new(A), Hand::new(A), Hand::new(A)];
    dispatched(&store, &hands[0], &a_dispatched(77), t0).expect("the frame reads");
    completed_here(&store, &hands[1], &objects, said, &a_completed(77, a))
        .expect("the frame reads");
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

    let mut said = OwnFailed::default();
    let mut ended = |frame| completed_here(&store, &hand, &objects, &mut said, &frame).map(drop);
    let frame = proto::Completed {
        side: 99,
        ..a_completed(own(1), a)
    };
    let read = ended(frame);
    refused(read, &none("Completed.side"));
    let frame = proto::Completed {
        class: 99,
        ..a_completed(own(1), a)
    };
    let read = ended(frame);
    refused(read, &none("Completed.class"));
    let frame = proto::Completed {
        status: 65_536,
        ..a_completed(own(1), a)
    };
    let read = ended(frame);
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
/// worker's breaker, and no other's. Four are one session's and the fifth
/// another's: one session's stop one short.
#[cfg(feature = "follower")]
#[test]
fn the_ends_a_hosts_link_writes_open_the_served_workers_breaker() {
    use crate::{
        service::client::wire,
        tracking::lease::{Outcome, Said, Side, TransportClass},
    };

    let (store, objects, [a, b]) = bed();
    let hand = Hand::new(A);
    let (mut one, mut other) = (OwnFailed::default(), OwnFailed::default());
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
        let session = if count < 4 { &mut one } else { &mut other };
        completed_here(&store, &hand, &objects, session, &frame).expect("the frame reads");
    }
    assert!(!passes(&objects, a), "the fifth failed end in a row");
    assert!(passes(&objects, b), "a worker the host named in none");
}
