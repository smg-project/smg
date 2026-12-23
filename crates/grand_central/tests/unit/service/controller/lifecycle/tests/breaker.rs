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
    registry::WorkerId as ObjectId,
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
        controller::{
            decision_slots::tests::{holder, ready},
            frame_loads::tests::silent,
        },
        proto::{self, completed::Class},
    },
    store::{Hand, LeaseState, MemoryStore},
    tracking::lease::LeaseId,
    worker_host::{Members, Objects},
};

const OPEN: u32 = CircuitBreakerConfig::DEFAULT.failure_threshold;
const OWN_CAP: u32 = OPEN - 1;
const CLOSE: u32 = CircuitBreakerConfig::DEFAULT.success_threshold;
const OPEN_ID: u64 = OPEN as u64;
const OWN_CAP_ID: u64 = OWN_CAP as u64;
const CLOSE_ID: u64 = CLOSE as u64;

fn bed() -> (Arc<MemoryStore>, Arc<Objects<Members>>, [WorkerId; 2]) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    assert!(
        tells(&store, &objects, silent()),
        "the store's first word is kept"
    );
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

fn passes(objects: &Objects<Members>, worker: WorkerId) -> bool {
    let object = objects.object_of(worker).expect("the worker's object");
    object.routing_state().can_execute
}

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

#[test]
fn ten_failed_ends_in_a_row_open_the_served_workers_breaker() {
    let (store, objects, [a, b]) = bed();
    let failed = |id| ends(&store, id, (a, a), (500, Class::ServerError));
    (1..OPEN_ID).for_each(failed);
    assert!(passes(&objects, a), "{OWN_CAP} failures in a row");
    ends(&store, OPEN_ID, (a, a), (200, Class::Ok));
    (OPEN_ID + 1..2 * OPEN_ID).for_each(failed);
    assert!(passes(&objects, a), "{OWN_CAP} failures behind a good end");
    failed(2 * OPEN_ID);
    assert!(!passes(&objects, a), "the {OPEN}th failure in a row");
    assert!(passes(&objects, b), "a worker that served none of them");
}

#[test]
fn a_failed_connect_a_cancel_and_a_capacity_status_record_nothing() {
    let (store, objects, [a, _]) = bed();
    (1..OPEN_ID).for_each(|id| ends(&store, id, (a, a), (502, Class::ServerError)));
    let silent = [
        (502, Class::ConnectFailed),
        (200, Class::ConnectFailed),
        (500, Class::Cancelled),
        (200, Class::Cancelled),
        (0, Class::Cancelled),
        (429, Class::ClientError),
    ];
    for (id, said) in (OPEN_ID..).zip(silent) {
        ends(&store, id, (a, a), said);
        assert!(passes(&objects, a), "an end said {said:?} opens nothing");
    }
    ends(&store, OPEN_ID + 20, (a, a), (504, Class::Timeout));
    assert!(
        !passes(&objects, a),
        "the {OPEN}th failure: no end between started the row again"
    );
}

#[test]
fn a_status_under_100_is_read_by_the_frames_class() {
    let (store, objects, workers) = bed();
    let answered = [(0, Class::Ok), (3, Class::ClientError)];
    for ((worker, good), first) in workers.into_iter().zip(answered).zip([1, 101]) {
        let ended = |id, said| ends(&store, id, (worker, worker), said);
        // gRPC's UNAVAILABLE is 14: read as a status it is a success.
        (first..first + OWN_CAP_ID).for_each(|id| ended(id, (14, Class::ServerError)));
        ended(first + OWN_CAP_ID, good);
        (first + OPEN_ID..first + OPEN_ID + OWN_CAP_ID)
            .for_each(|id| ended(id, (0, Class::Timeout)));
        assert!(
            passes(&objects, worker),
            "{OWN_CAP} failures behind {good:?}"
        );
        ended(first + OPEN_ID + OWN_CAP_ID, (13, Class::ServerError));
        assert!(!passes(&objects, worker), "{OPEN} failures in a row");
    }
}

#[test]
fn an_end_that_names_a_worker_its_lease_does_not_book_records_nothing() {
    let (store, objects, [a, b]) = bed();
    (1..=OPEN_ID).for_each(|id| ends(&store, id, (a, b), (500, Class::ServerError)));
    assert!(passes(&objects, a) && passes(&objects, b));
    (OPEN_ID + 1..=2 * OPEN_ID).for_each(|id| ends(&store, id, (a, a), (500, Class::ServerError)));
    assert!(!passes(&objects, a) && passes(&objects, b));
}

#[test]
fn a_pairs_end_is_recorded_on_the_worker_of_the_side_it_names() {
    let (store, objects, [prefill, decode]) = bed();
    let (t0, hand) = (Instant::now(), Hand::new(A));
    for id in 1..=OPEN_ID {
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
    assert!(!passes(&objects, decode), "the decode's {OPEN} ends failed");
}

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
    for _ in 0..OPEN {
        completed(&store, &hand, &failed).expect("the frame reads");
    }
    assert!(state(&store, A, 1).is_some(), "the prefill side lives");
    assert!(passes(&objects, decode), "one request failed once");
    (2..OPEN_ID).for_each(|id| ends(&store, id, (decode, decode), (503, Class::ServerError)));
    assert!(passes(&objects, decode), "{OWN_CAP} failures in a row");
    ends(&store, OPEN_ID, (decode, decode), (503, Class::ServerError));
    assert!(!passes(&objects, decode), "the {OPEN}th failure in a row");
    assert!(
        passes(&objects, prefill),
        "a worker that served none of them"
    );
}

const fn own(count: u64) -> u64 {
    LeaseId::OWN | count
}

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

    fn ends(&self, side: proto::Side, served: WorkerId, said: (u32, Class)) {
        let _named = self.says(side, served, said);
    }

    fn single(&self, served: WorkerId, said: (u32, Class)) {
        self.ends(proto::Side::Single, served, said);
    }
}

fn handed(hand: &Hand) -> bool {
    format!("{hand:?}") != format!("{:?}", Hand::new(hand.gateway()))
}

#[test]
fn one_sessions_failed_ends_under_own_ids_stop_one_short_of_the_breaker() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed =
        |served| (0..OPEN + 4).for_each(|_| told.single(served, (500, Class::ServerError)));
    failed(a);
    assert!(
        passes(&objects, a),
        "failed ends of one session past the cap"
    );
    ends(&store, 1, (a, a), (500, Class::ServerError));
    assert!(
        !passes(&objects, a),
        "{OWN_CAP} were recorded: a failure under a lease is the {OPEN}th"
    );
    assert!(passes(&objects, b), "a worker that served none of them");

    failed(b);
    told.single(b, (200, Class::Ok));
    failed(b);
    assert!(
        passes(&objects, b),
        "failed ends behind the session's good end"
    );
    ends(&store, 2, (b, b), (500, Class::ServerError));
    assert!(
        !passes(&objects, b),
        "{OWN_CAP} were recorded behind the good end: a failure under a lease is the {OPEN}th"
    );
}

#[test]
fn the_count_of_failed_ends_under_own_ids_is_one_sessions() {
    let (store, objects, [a, b]) = bed();
    let (one, other) = (OwnEnds::of(&store, &objects), OwnEnds::of(&store, &objects));
    let failed = |told: &OwnEnds<'_>, served| told.single(served, (500, Class::ServerError));
    (0..OPEN + 1).for_each(|_| failed(&one, a));
    assert!(
        passes(&objects, a),
        "failed ends of one session past the cap"
    );
    failed(&other, a);
    assert!(
        !passes(&objects, a),
        "another session's failed end is the {OPEN}th"
    );

    (0..OWN_CAP).for_each(|_| failed(&one, b));
    ends(&store, 1, (b, b), (200, Class::Ok));
    (0..OWN_CAP).for_each(|_| failed(&one, b));
    (2..=OWN_CAP_ID + 1).for_each(|id| ends(&store, id, (b, b), (500, Class::ServerError)));
    assert!(
        passes(&objects, b),
        "{OWN_CAP} leased failures behind a leased good end: the session's were not recorded"
    );
    ends(&store, OWN_CAP_ID + 2, (b, b), (500, Class::ServerError));
    assert!(!passes(&objects, b), "the {OPEN}th leased failure in a row");
}

#[test]
fn the_first_failed_end_past_a_sessions_bound_is_named_once() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed = |served| told.says(proto::Side::Single, served, (500, Class::ServerError));
    assert!(
        (0..OWN_CAP).all(|_| failed(a).is_none()),
        "{OWN_CAP} are recorded"
    );
    assert_eq!(failed(a), Some(a), "the first failed end past the bound");
    assert!(
        (0..OPEN + 1).all(|_| failed(a).is_none() && failed(b).is_none()),
        "named once a session"
    );
    assert!(passes(&objects, a) && passes(&objects, b));
    ends(&store, 1, (b, b), (500, Class::ServerError));
    assert!(
        !passes(&objects, b),
        "{OWN_CAP} of the second worker's were recorded: a failure under a lease is the {OPEN}th"
    );
}

#[test]
fn an_end_under_an_own_id_moves_no_breaker_that_is_not_closed() {
    let (store, objects, [a, b]) = bed();
    let object = |worker| objects.object_of(worker).expect("the worker's object");
    let breaker = |worker| object(worker).circuit_breaker_state();
    let told = OwnEnds::of(&store, &objects);
    for (worker, first) in [(a, 1), (b, 101)] {
        let failed = |id| ends(&store, id, (worker, worker), (500, Class::ServerError));
        (first..first + OPEN_ID).for_each(failed);
        assert_eq!(breaker(worker), CircuitState::Open);
        told.single(worker, (200, Class::Ok));
        told.single(worker, (500, Class::ServerError));
        assert_eq!(breaker(worker), CircuitState::Open);
        assert!(object(worker).readmit_circuit_breaker());
        assert_eq!(breaker(worker), CircuitState::HalfOpen);
    }

    told.single(a, (500, Class::ServerError));
    assert_eq!(
        breaker(a),
        CircuitState::HalfOpen,
        "a failed end under an own id"
    );
    ends(&store, OPEN_ID + 1, (a, a), (500, Class::ServerError));
    assert_eq!(
        breaker(a),
        CircuitState::Open,
        "a failed end under a lease opens it again"
    );

    (0..CLOSE).for_each(|_| told.single(b, (200, Class::Ok)));
    assert_eq!(
        breaker(b),
        CircuitState::HalfOpen,
        "{CLOSE} good ends under own ids"
    );
    (101 + OPEN_ID..101 + OPEN_ID + CLOSE_ID)
        .for_each(|id| ends(&store, id, (b, b), (200, Class::Ok)));
    assert_eq!(
        breaker(b),
        CircuitState::Closed,
        "{CLOSE} good ends under leases close it"
    );

    (0..OPEN + 4).for_each(|_| told.single(b, (500, Class::ServerError)));
    assert_eq!(
        breaker(b),
        CircuitState::Closed,
        "failed ends of one session past the cap"
    );
    ends(
        &store,
        101 + OPEN_ID + CLOSE_ID,
        (b, b),
        (500, Class::ServerError),
    );
    assert_eq!(
        breaker(b),
        CircuitState::Open,
        "its failed end at the open breaker was not counted: {OWN_CAP} were recorded"
    );
}

/// Read stored state directly. A routing read can put a timed-out open breaker on trial.
#[test]
fn an_end_under_an_own_id_puts_no_open_breaker_on_trial() {
    let settings = CircuitBreakerConfig {
        timeout_duration: Duration::ZERO,
        ..CircuitBreakerConfig::default()
    };
    let worker = <BasicWorkerBuilder>::new("http://own.fleet:8000")
        .circuit_breaker_config(settings)
        .build();
    (0..OPEN).for_each(|_| worker.record_outcome(500));
    let stored = || worker.circuit_breaker.load().peek_state();
    assert_eq!(stored(), CircuitState::Open, "{OPEN} failures in a row");
    let (mut said, id, object) = (OwnFailed::default(), WorkerId(1), ObjectId::new());
    assert_eq!(said.record(&worker, id, &object, 200), None);
    assert_eq!(said.record(&worker, id, &object, 500), None);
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
        let (mut said, id, object) = (OwnFailed::default(), WorkerId(1), ObjectId::new());
        let named: Vec<_> = (0..9)
            .filter_map(|_| said.record(&worker, id, &object, 500))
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

#[test]
fn a_worker_that_left_and_came_back_counts_from_nothing() {
    let (store, objects, [a, _]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed =
        |served| (0..OPEN + 4).for_each(|_| told.single(served, (500, Class::ServerError)));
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
    assert!(
        passes(&objects, back),
        "failed ends of one session past the cap"
    );
    ends(&store, 1, (back, back), (500, Class::ServerError));
    assert!(
        !passes(&objects, back),
        "{OWN_CAP} were recorded of its new life: a failure under a lease is the {OPEN}th"
    );
}

#[test]
fn a_worker_that_left_and_came_back_counts_from_nothing_with_a_retired_snapshot() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed =
        |served| (0..OPEN + 4).for_each(|_| told.single(served, (500, Class::ServerError)));
    let weak_breaker = |worker: WorkerId| {
        let obj = objects.object_of(worker).expect("worker object");
        let basic = obj
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic worker");
        Arc::downgrade(&basic.circuit_breaker.load_full())
    };

    failed(a);
    assert_eq!(
        objects.retired_len(),
        0,
        "no snapshot is retired when publications are uncontended"
    );
    let old_a_breaker = weak_breaker(a);
    let guard = objects.borrow_published();
    let row = objects.read_row(a).expect("the row");
    assert!(objects.remove(&store, a, row.revision).is_some());
    let back_a = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    assert_eq!(back_a, a, "the worker comes back under its id");
    drop(guard);
    assert_eq!(
        objects.retired_len(),
        1,
        "retired snapshot stays parked until a later publication"
    );
    assert!(
        old_a_breaker.strong_count() > 0,
        "retired snapshot still holds the departed worker's breaker alive"
    );

    failed(back_a);
    assert!(
        passes(&objects, back_a),
        "failed ends of one session past the cap"
    );
    ends(&store, 1, (back_a, back_a), (500, Class::ServerError));
    assert!(
        !passes(&objects, back_a),
        "{OWN_CAP} were recorded of its new life despite the retired snapshot: a leased failure is the {OPEN}th"
    );

    failed(b);
    let old_b_breaker = weak_breaker(b);
    let guard = objects.borrow_published();
    let row = objects.read_row(b).expect("the row");
    assert!(objects.remove(&store, b, row.revision).is_some());
    let back_b = ready(
        &store,
        &objects,
        "b",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    assert_eq!(back_b, b, "the worker comes back under its id");
    assert!(
        old_b_breaker.strong_count() > 0,
        "borrowed snapshot keeps departed worker's breaker alive"
    );
    told.single(back_b, (200, Class::Ok));
    assert!(
        !told.said.borrow().in_a_row.contains_key(&back_b),
        "a good end on the new registration clears the old registration's row"
    );
    failed(back_b);
    assert!(passes(&objects, back_b));
    ends(&store, 2, (back_b, back_b), (500, Class::ServerError));
    assert!(
        !passes(&objects, back_b),
        "{OWN_CAP} were recorded while the prior snapshot remained borrowed"
    );
    drop(guard);
    let row = objects.read_row(back_b).expect("the row");
    assert!(objects.remove(&store, back_b, row.revision).is_some());
    assert_eq!(
        objects.retired_len(),
        0,
        "a later publication reclaims the unborrowed retired snapshot"
    );
}

#[test]
fn the_count_holds_no_more_rows_than_the_holder_has_objects() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    let failed =
        |served| (0..OPEN + 4).for_each(|_| told.single(served, (500, Class::ServerError)));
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
        "its {OWN_CAP} stand: a failure under a lease is the {OPEN}th"
    );
}

/// During replacement, the new object may briefly have its own breaker. While the tracked
/// breaker lives, ignore failures on that separate breaker and keep the old count on success.
#[test]
fn an_object_that_has_not_taken_its_breaker_over_starts_no_count_again() {
    let worker = || <BasicWorkerBuilder>::new("http://own.fleet:8000").build();
    let streak = |worker: &BasicWorker| worker.circuit_breaker.load().consecutive_failures();
    let (first, second) = (worker(), worker());
    let (mut said, id, object) = (OwnFailed::default(), WorkerId(1), ObjectId::new());
    let named: Vec<_> = (0..OPEN + 4)
        .filter_map(|_| said.record(&first, id, &object, 500))
        .collect();
    assert_eq!(named, [id], "the bound is met");
    assert_eq!(streak(&first), OWN_CAP, "{OWN_CAP} were recorded");

    assert_eq!(said.record(&second, id, &object, 500), None);
    assert_eq!(said.record(&second, id, &object, 200), None);
    assert_eq!(
        streak(&second),
        0,
        "no failed end is recorded beside a breaker that holds the session's {OWN_CAP}"
    );

    second
        .circuit_breaker
        .store(first.circuit_breaker.load_full());
    assert_eq!(said.record(&second, id, &object, 500), None);
    assert_eq!(streak(&second), OWN_CAP, "still past the session's bound");
    second.record_outcome(500);
    assert_eq!(
        second.circuit_breaker_state(),
        CircuitState::Open,
        "one failure more, not the session's, opens it"
    );
}

#[test]
fn an_end_is_recorded_on_the_breaker_it_read() {
    let worker = || <BasicWorkerBuilder>::new("http://own.fleet:8000").build();
    let streak = |worker: &BasicWorker| worker.circuit_breaker.load().consecutive_failures();
    let (id, object) = (WorkerId(1), ObjectId::new());

    let (first, second) = (worker(), worker());
    let mut said = OwnFailed::default();
    (0..OWN_CAP).for_each(|_| assert_eq!(said.record(&first, id, &object, 500), None));
    let read = second.circuit_breaker.load_full();
    second
        .circuit_breaker
        .store(first.circuit_breaker.load_full());
    assert_eq!(said.record_on(&second, &read, id, &object, 200), None);
    assert_eq!(
        streak(&second),
        OWN_CAP,
        "the good end was said of the breaker that went: the {OWN_CAP} stand"
    );
    assert_eq!(
        said.record(&second, id, &object, 500),
        Some(id),
        "and the session's row with them: its next failed end is past the bound"
    );
    assert_eq!(streak(&second), OWN_CAP);
    drop(read);

    let (first, second) = (worker(), worker());
    let mut said = OwnFailed::default();
    let read = second.circuit_breaker.load_full();
    second
        .circuit_breaker
        .store(first.circuit_breaker.load_full());
    assert_eq!(said.record_on(&second, &read, id, &object, 500), None);
    assert_eq!(
        (read.consecutive_failures(), streak(&second)),
        (1, 0),
        "the failed end is recorded on the breaker it read"
    );
    drop(read);
    let named: Vec<_> = (0..OPEN + 4)
        .filter_map(|_| said.record(&second, id, &object, 500))
        .collect();
    assert_eq!(named, [id], "the bound is met on the breaker taken over");
    assert_eq!(
        streak(&second),
        OWN_CAP,
        "{OWN_CAP} of the session's, and no {OPEN}th"
    );
    assert_eq!(second.circuit_breaker_state(), CircuitState::Closed);
}

#[test]
fn an_end_under_an_own_id_is_read_by_the_rules_of_a_leased_end() {
    let (store, objects, [a, b]) = bed();
    let told = OwnEnds::of(&store, &objects);
    (0..OWN_CAP).for_each(|_| told.single(a, (502, Class::ServerError)));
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
        "the session's {OPEN}th: no end between started its count again"
    );
    ends(&store, 1, (a, a), (504, Class::Timeout));
    assert!(
        !passes(&objects, a),
        "the {OPEN}th failure, under a lease: no end between started the row again"
    );

    (0..OWN_CAP).for_each(|_| told.single(b, (14, Class::ServerError)));
    told.single(b, (0, Class::Ok));
    (0..OWN_CAP).for_each(|_| told.single(b, (0, Class::Timeout)));
    assert!(passes(&objects, b), "{OWN_CAP} failures behind a good end");
    ends(&store, 2, (b, b), (13, Class::ServerError));
    assert!(!passes(&objects, b), "{OPEN} failures in a row");
}

#[test]
fn an_end_under_an_own_id_is_held_to_its_workers_object_and_role() {
    let (store, objects, [single, _]) = bed();
    let of = |key, role| ready(&store, &objects, key, COUNTED, role, WireModes::HTTP);
    let (prefill, decode) = (of("p", Role::Prefill), of("d", Role::Decode));
    let encoder = of("e", Role::Encode);
    let sessions = [OwnEnds::of(&store, &objects), OwnEnds::of(&store, &objects)];
    let failed = |side, served| {
        for told in &sessions {
            (0..OPEN).for_each(|_| told.ends(side, served, (500, Class::ServerError)));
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

#[test]
fn a_self_placed_pairs_two_ends_come_under_one_own_id() {
    let (store, objects, _) = bed();
    let of = |key, role| ready(&store, &objects, key, COUNTED, role, WireModes::HTTP);
    let (prefill, decode) = (of("p", Role::Prefill), of("d", Role::Decode));
    let hand = Hand::new(A);
    let (mut one, mut other) = (OwnFailed::default(), OwnFailed::default());
    for count in 1..=OPEN_ID + 1 {
        assert!(
            passes(&objects, decode),
            "{count} pairs: {OPEN} of them one session's"
        );
        let said = if count <= OPEN_ID {
            &mut one
        } else {
            &mut other
        };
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
    for count in 0..OPEN_ID {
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
        let session = if count < OWN_CAP_ID {
            &mut one
        } else {
            &mut other
        };
        completed_here(&store, &hand, &objects, session, &frame).expect("the frame reads");
    }
    assert!(!passes(&objects, a), "the {OPEN}th failed end in a row");
    assert!(passes(&objects, b), "a worker the host named in none");
}
