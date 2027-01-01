use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use serde_json::json;
use smg_worker::{
    identity::basic::Worker,
    test_support::{count_worker_reads, ready_worker},
};

use super::RequestHold;
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        decision::{ShedReason, ADMISSION},
        in_process::{
            lists::PublishedList,
            task::tests::{url, MODEL},
            tickets::tests::take_wake,
            InProcess, WorkerLists,
        },
        DecisionEngine, PlaceRequest, Prompt, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Side, DISPATCH_TTL},
        Placement,
    },
};

/// The queue covers all negative priorities. The load limit allows one send per worker.
fn holding(queue_size: u16, wait_ms: u32) -> &'static InProcess {
    let written = json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 3, "max": 3 },
            "queues": [{ "priority": -1, "size": queue_size, "timeout_ms": wait_ms }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

fn one_worker() -> PublishedList {
    let workers = [ready_worker(&url(0), MODEL)];
    PublishedList::new(Arc::from(workers))
}

fn ask<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    hold: Option<&RequestHold>,
) -> Result<Placement<'a>, Unplaced> {
    let request = PlaceRequest {
        priority: -100,
        ticket: hold.and_then(RequestHold::stated),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let answer = engine.place(&request);
    if let Err(unplaced) = &answer {
        RequestHold::keep(hold, engine, unplaced);
    }
    answer
}

fn held(answer: Result<Placement<'_>, Unplaced>) -> Ticket {
    match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the admission holds the request: {other:?}"),
    }
}

#[tokio::test]
async fn a_hold_keeps_the_ticket_of_its_ask_and_states_it_at_the_turn() {
    let engine = holding(1, 60_000);
    let members = one_worker();
    let first = ask(engine, &members, None).expect("the load limit has room");
    let hold = RequestHold::default();
    assert!(hold.stated().is_none() && !hold.waits(), "{hold:?}");
    let ticket = held(ask(engine, &members, Some(&hold)));
    assert!(hold.waits(), "the hold keeps the ticket: {hold:?}");
    let wait = hold.turn().expect("the request waits");
    drop(first);
    engine.sweep(Instant::now());
    let hold = wait.await.expect("the turn comes");
    assert!(!hold.waits(), "the next ask has no answer yet: {hold:?}");
    let stated = hold.stated().expect("the ticket is stated");
    assert_eq!(stated.id, ticket.id);
    let left = 1..=ticket.max_wait_micros;
    assert!(left.contains(&stated.max_wait_micros), "{stated:?}");
    let placed = ask(engine, &members, Some(&hold));
    assert!(placed.is_ok(), "the request is placed at its turn");
    assert!(hold.turn().is_none(), "a placed request waits no more");
}

#[test]
fn a_ticket_that_no_hold_takes_is_given_up_at_once() {
    let engine = holding(2, 60_000);
    let members = one_worker();
    let _first = ask(engine, &members, None).expect("the load limit has room");
    for _ in 0..3 {
        held(ask(engine, &members, None));
    }
    let hold = RequestHold::default();
    let kept = held(ask(engine, &members, Some(&hold)));
    for _ in 0..3 {
        assert_ne!(held(ask(engine, &members, Some(&hold))), kept);
    }
    assert!(hold.waits());
    let other = RequestHold::default();
    held(ask(engine, &members, Some(&other)));
    let full = ask(engine, &members, None).map(|_| ());
    let refused = Unplaced::Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION,
        retry_after_secs: 3,
        side: None,
    };
    assert_eq!(full, Err(refused), "two tickets stand on file");
}

#[tokio::test]
async fn a_request_that_is_held_again_states_no_longer_wait() {
    let engine = holding(1, 60_000);
    let members = one_worker();
    let first = ask(engine, &members, None).expect("the load limit has room");
    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    let wait = hold.turn().expect("the request waits");
    drop(first);
    engine.sweep(Instant::now());
    let hold = wait.await.expect("the turn comes");
    let once = hold.stated().expect("the ticket is stated");

    // Advance only the ticket sweep to expire the turn. Read load limits at the current
    // time so worker reports don't age past their limit.
    let later = Instant::now() + DISPATCH_TTL;
    engine.tickets.sweep(&*engine.in_force(), later);
    engine.sweep(Instant::now());
    let second = ask(engine, &members, None).expect("the lapsed turn left its room");
    let again = held(ask(engine, &members, Some(&hold)));
    assert_ne!(again.id, once.id, "a new arrival takes a new ticket");
    assert!(again.max_wait_micros <= once.max_wait_micros, "{again:?}");
    let wait = hold.turn().expect("the request waits again");
    drop(second);
    engine.sweep(Instant::now());
    let hold = wait.await.expect("the second turn comes");
    let twice = hold.stated().expect("the second ticket is stated");
    assert_eq!(twice.id, again.id);
    assert!(twice.max_wait_micros <= once.max_wait_micros, "{twice:?}");
}

#[tokio::test(start_paused = true)]
async fn a_wait_with_no_turn_answers_the_engines_word() {
    let engine = holding(2, 50);
    let members = one_worker();
    let _first = ask(engine, &members, None).expect("the load limit has room");
    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    let late = hold.turn().expect("the request waits").await;
    let waited = Turn::Waited {
        retry_after_secs: 3,
    };
    assert_eq!(late.err(), Some(waited), "the longest wait passed");

    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    let wait = hold.turn().expect("the request waits");
    engine.close_admission();
    let closed = Turn::Closed {
        retry_after_secs: 3,
    };
    assert_eq!(wait.await.err(), Some(closed), "the step was closed");
}

#[tokio::test(start_paused = true)]
async fn a_wait_dropped_ahead_of_its_end_gives_the_ticket_up() {
    let engine = holding(1, 60_000);
    let members = one_worker();
    let _first = ask(engine, &members, None).expect("the load limit has room");
    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    let wait = hold.turn().expect("the request waits");
    let left = tokio::time::timeout(std::time::Duration::from_millis(5), wait).await;
    assert!(left.is_err(), "no turn came in five milliseconds");
    held(ask(engine, &members, None));
}

#[test]
fn a_ticket_nobody_waited_on_is_given_up_where_its_holder_is_dropped() {
    let engine = holding(1, 60_000);
    let members = one_worker();
    let _first = ask(engine, &members, None).expect("the load limit has room");
    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    drop(hold);
    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    drop(hold.turn().expect("the request waits"));
    held(ask(engine, &members, None));
}

#[tokio::test]
async fn a_hold_dropped_behind_its_turn_gives_the_turned_ticket_up() {
    let engine = holding(1, 60_000);
    let members = one_worker();
    let first = ask(engine, &members, None).expect("the load limit has room");
    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    let wait = hold.turn().expect("the request waits");
    drop(first);
    engine.sweep(Instant::now());
    let hold = wait.await.expect("the turn comes");
    held(ask(engine, &members, None));
    drop(hold);
    engine.sweep(Instant::now());
    let next = ask(engine, &members, None).expect("the turned ticket left its place");

    let hold = RequestHold::default();
    held(ask(engine, &members, Some(&hold)));
    let wait = hold.turn().expect("the request waits");
    drop(next);
    engine.sweep(Instant::now());
    let hold = wait.await.expect("the turn comes");
    let placed = ask(engine, &members, Some(&hold)).expect("placed at its turn");
    drop(hold);
    engine.sweep(Instant::now());
    held(ask(engine, &members, None));
    drop(placed);
}

#[test]
fn a_hold_is_two_words_in_its_host_whatever_it_keeps() {
    let words = 2 * size_of::<usize>();
    assert!(size_of::<RequestHold>() <= words);
    assert!(RequestHold::default().turn().is_none());
}

#[tokio::test]
async fn rejected_local_best_fit_ticket_unfiles_immediately_and_defers_sized_wake_off_path() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 10, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 100 },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }], "reopen_at_percent": 100 }
                    ]
                },
                "scheduler": {
                    "size": 5,
                    "retry_after_s": { "min": 3, "max": 3 },
                    "queues": [
                        { "priority": -10, "size": 3, "timeout_ms": 60_000, "order": "best-fit" },
                        { "priority": -100, "size": 2, "timeout_ms": 60_000, "limit_percent": 50, "order": "fifo" }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("best-fit spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let reads = Arc::new(AtomicUsize::new(0));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        count_worker_reads(ready_worker(&url(0), MODEL), Arc::clone(&reads)),
        count_worker_reads(ready_worker(&url(1), MODEL), Arc::clone(&reads)),
    ]);
    let members = PublishedList::new(workers);
    let ids = [7_u32; 10];
    let place = |priority: i32, tokens: usize, hold: Option<&RequestHold>| {
        let req = PlaceRequest {
            priority,
            ticket: hold.and_then(RequestHold::stated),
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let answer = engine.place(&req);
        if let Err(unplaced) = &answer {
            RequestHold::keep(hold, engine, unplaced);
        }
        answer
    };

    let s0 = place(-10, 6, None).expect("w0 6/10").kept();
    let s1 = place(-10, 6, None).expect("w1 6/10").kept();
    let f0 = place(-10, 4, None).expect("w0 10/10").kept();
    let f1 = place(-10, 4, None).expect("w1 10/10").kept();

    let h_turn = RequestHold::default();
    assert!(place(-10, 4, Some(&h_turn)).is_err());
    let wait_turn = h_turn.turn().expect("t_turn waits");

    let h1 = RequestHold::default();
    assert!(place(-10, 8, Some(&h1)).is_err());
    let wait1 = h1.turn().expect("v1 waits");

    let h2 = RequestHold::default();
    assert!(place(-10, 8, Some(&h2)).is_err());
    let wait2 = h2.turn().expect("v2 waits");

    drop((f0, f1));
    let h_turn = wait_turn
        .await
        .expect("t_turn gets one of two open workers");
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 2)]);

    let wake_orders = engine.tickets.orders_wake();

    let rejected = RequestHold::default();
    assert!(place(-10, 8, Some(&rejected)).is_err());
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 3)]);
    let _ = take_wake(&wake_orders);
    reads.store(0, Ordering::SeqCst);

    drop(rejected);
    assert_eq!(
        engine.tickets.waiting(),
        vec![(Arc::from("batch"), 2)],
        "rejected best-fit ticket must unfile immediately"
    );
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "dropping rejected best-fit ticket must not synchronously scan workers via BestFit::next"
    );
    assert!(
        take_wake(&wake_orders),
        "dropping rejected best-fit ticket must defer sized wake to upkeep"
    );

    let rejected_fifo = RequestHold::default();
    assert!(place(-100, 4, Some(&rejected_fifo)).is_err());
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 3)]);
    let _ = take_wake(&wake_orders);
    reads.store(0, Ordering::SeqCst);

    drop(rejected_fifo);
    assert_eq!(
        engine.tickets.waiting(),
        vec![(Arc::from("batch"), 2)],
        "rejected lower-band fifo ticket behind best-fit waiters must unfile immediately"
    );
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "dropping rejected fifo ticket behind waiting best-fit head must not scan workers inline"
    );
    assert!(
        take_wake(&wake_orders),
        "dropping rejected fifo ticket behind waiting best-fit head must defer wake to upkeep"
    );

    engine.wake_tickets(Instant::now());
    assert!(
        reads.load(Ordering::SeqCst) > 0,
        "deferred upkeep pass runs the queued best-fit wake off the rejecting request path"
    );

    drop((wait1, wait2, h_turn, s0, s1));

    let place_on = |idx: usize, priority: i32, tokens: usize| {
        let target = members.workers()[idx].url().to_owned();
        let only = |w: &dyn Worker| w.url() == target;
        let req = PlaceRequest {
            priority,
            admits: Some(&only),
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&req).expect("pinned worker has room").kept()
    };
    let a0 = place_on(0, -10, 6);
    let a1 = place_on(1, -10, 6);
    let b0 = place_on(0, -10, 4);
    let b1 = place_on(1, -10, 4);

    let h_fifo = RequestHold::default();
    assert!(place(-100, 2, Some(&h_fifo)).is_err());
    let wait_fifo = h_fifo.turn().expect("fifo waits");
    drop((a0, b0));
    let h_fifo = wait_fifo.await.expect("fifo turns on open w0");

    let mut r0 = place_on(0, 0, 6);
    r0.sent(Side::Single);
    let mut r0b = place_on(0, 0, 4);
    r0b.sent(Side::Single);

    let h_bf1 = RequestHold::default();
    assert!(place(-10, 8, Some(&h_bf1)).is_err());
    let wait_bf1 = h_bf1.turn().expect("bf1 waits");
    let h_bf2 = RequestHold::default();
    assert!(place(-10, 8, Some(&h_bf2)).is_err());
    let wait_bf2 = h_bf2.turn().expect("bf2 waits");

    drop((r0b, b1));
    let _ = take_wake(&wake_orders);
    reads.store(0, Ordering::SeqCst);

    assert!(place(-100, 2, Some(&h_fifo)).is_err());
    assert!(
        h_fifo.waits(),
        "returning fifo turn at 60% load must requeue under 50% ceiling"
    );
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "waits_again on returning fifo turn behind best-fit head must not scan workers inline"
    );
    assert!(
        take_wake(&wake_orders),
        "waits_again on returning fifo turn behind best-fit head must defer wake to upkeep"
    );

    drop((wait_bf1, wait_bf2, h_fifo, r0, a1));
}
