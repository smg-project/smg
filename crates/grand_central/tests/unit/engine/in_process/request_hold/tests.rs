//! The cases of one request's hold in its host. A hold keeps the ticket of
//! the ask it was lent to, and gives up a ticket it cannot take. Dropped
//! while it keeps a ticket, it gives that one up too. Its wait
//! answers the hold of the next ask, which states the ticket with the wait
//! left, or the engine's word where no turn came. A request that is held
//! again states no longer wait than its first ticket allowed. Dropped
//! behind its turn, a hold gives the turned ticket up.

use std::{sync::Arc, time::Instant};

use serde_json::json;
use smg_worker::test_support::ready_worker;

use super::RequestHold;
use crate::{
    document::spec::{Admission, AppliedSpec, BindingAdmission, PolicySpec},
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
    tracking::{lease::DISPATCH_TTL, Placement},
};

/// An engine under a host that holds requests. Its admission `batch`
/// holds every band under zero behind one load limit of one send a worker. It
/// keeps `queue_size` tickets, each `wait_ms` at the longest, and hints
/// three seconds.
fn holding(queue_size: u16, wait_ms: u32) -> &'static InProcess {
    let written = json!({
        "load_limits": [{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 3, "max": 3 },
            "queues": [{ "priority": { "max": -1 }, "size": queue_size, "timeout_ms": wait_ms }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// The list of the model's one worker: the admission's load limit has room for
/// one request.
fn one_worker() -> PublishedList {
    let workers = [ready_worker(&url(0), MODEL)];
    PublishedList::new(Arc::from(workers))
}

/// One ask of `engine` for a request of the band -100, which the
/// admission holds, as a host makes it that lends `hold`: the request
/// states the hold's ticket, and the hold reads an answer that placed the
/// request nowhere.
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

/// The ticket of an ask that the admission held.
fn held(answer: Result<Placement<'_>, Unplaced>) -> Ticket {
    match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the admission holds the request: {other:?}"),
    }
}

/// An empty hold states no ticket and waits for none. A request that
/// finds no room leaves its ticket in the hold lent to its ask, and the
/// hold then waits. Room opens where the request ahead is given up, and
/// the turn comes at the engine's upkeep. The wait answers the hold of the
/// next ask, which states the ticket with no more wait than it was issued.
/// The request is placed at its turn, and its hold then waits no more.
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

/// A ticket that no hold takes is given up at once. The admission keeps
/// two tickets, so a third ask is held only where an earlier ticket left
/// the file. An ask that lent no hold leaves none there. A hold keeps one
/// ticket an ask, and gives up a second it is handed. The ticket it kept
/// stays on file: with one more, the admission's hold is full.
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

/// A request that is held again states no longer wait. Its first turn
/// lapses with no ask behind it, and another request takes the room. The
/// ask that states the first ticket is then a new arrival: the engine
/// cuts its second ticket's wait to the wait stated. At the second turn
/// the hold states that ticket, with no more wait than the first one had
/// left: the first ticket's end stands.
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

    // The file's own pass, a lease's dispatch deadline later: the turn
    // lapses. The upkeep then reads the load limits again, at this hour, so no
    // worker's report grows stale.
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

/// A wait that ends with no turn answers the engine's word for that end,
/// with its retry hint: the longest wait passed, or the step was closed.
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

/// A wait dropped ahead of its end gives the ticket up, as a host's is
/// whose client left: the admission's one ticket is free for the next
/// request.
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

/// A ticket that nobody waited to its turn is given up where its holder
/// is dropped: a hold dropped behind its ask, and a wait that was built
/// and never polled. The admission's one ticket is free for the next
/// request each time: an ask that found the hold full would be shed, and
/// not held.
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

/// A hold dropped behind its turn gives the turned ticket up, as a host's
/// is whose client left between the turn and the next ask. The turn booked
/// the load limit's one place, so a request that arrives then is held, and
/// the load limit is crossed. Behind the drop the place is free where the
/// load limit is read again, at the engine's next upkeep: a turn nobody
/// gave up keeps its place across that upkeep, five seconds long. A hold
/// dropped behind the ask that placed its request gives nothing up: the
/// request keeps the place across an upkeep, and the next arrival is held.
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

/// A hold costs its host two words, whatever it keeps: its parts stand in
/// one box, made for a request the admission step held. A hold that kept
/// nothing has no turn.
#[test]
fn a_hold_is_two_words_in_its_host_whatever_it_keeps() {
    let words = 2 * size_of::<usize>();
    assert!(size_of::<RequestHold>() <= words);
    assert!(RequestHold::default().turn().is_none());
}
