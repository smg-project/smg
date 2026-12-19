//! Keep at most one held answer per attempt. Immediately release tickets no hold accepts.
//! Dropping a hold releases its ticket, including an unused turn. Dropping an unfinished
//! wait releases its ticket even before the first poll. A full queue sheds the next
//! request needing a ticket.

use std::{sync::Arc, time::Instant};

use serde_json::json;
use smg_worker::test_support::ready_worker;

use super::RequestHold;
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        decision::{ShedReason, ADMISSION},
        in_process::{
            lists::PublishedList,
            task::tests::{url, MODEL},
            InProcess, WorkerLists,
        },
        DecisionEngine, PlaceRequest, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, Side, TransportClass, DISPATCH_TTL},
        Placement,
    },
};

/// The queue covers all negative priorities. The load limit allows one send per worker.
fn holding(queue_size: u16, wait_ms: u32) -> &'static InProcess {
    let written = json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": "enforce",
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

/// As in the host, use the same hold to state a ticket and to keep an unplaced answer.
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

/// After the earlier request releases its place, upkeep grants the turn.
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

/// With two slots, a third ticket requires that at least one of the first two was released.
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

/// If the turn lapses and another request takes the slot, the new ticket inherits the wait left.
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

/// A turn that comes back to a worker full again is held again under its own number: the hold
/// keeps that ticket for a second wait, of no longer a wait, and states it at the second turn.
#[tokio::test]
async fn a_hold_waits_again_on_the_ticket_of_a_turn_that_stands_no_more() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Waker},
    };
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

    // A send of a band that no queue holds fills the worker ahead of the next ask.
    let unheld = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut sent = engine.place(&unheld).expect("its band is not held");
    sent.sent(Side::Single);
    let again = held(ask(engine, &members, Some(&hold)));
    assert_eq!(again.id, once.id, "its own ticket");
    assert!(again.max_wait_micros <= once.max_wait_micros, "{again:?}");
    // Its wait stands open again: it reads no turn ahead of room.
    let mut wait = pin!(hold.turn().expect("the request waits again"));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(wait.as_mut().poll(&mut cx).is_pending(), "it waits again");
    sent.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    engine.sweep(Instant::now());
    let hold = wait.await.expect("the second turn comes");
    assert_eq!(hold.stated().map(|ticket| ticket.id), Some(once.id));
    let placed = ask(engine, &members, Some(&hold));
    assert!(placed.is_ok(), "the request is placed at its second turn");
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

/// The timeout simulates a client disconnect while the host waits.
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

/// Both parts share a box allocated only when the request is held.
#[test]
fn a_hold_is_two_words_in_its_host_whatever_it_keeps() {
    let words = 2 * size_of::<usize>();
    assert!(size_of::<RequestHold>() <= words);
    assert!(RequestHold::default().turn().is_none());
}
