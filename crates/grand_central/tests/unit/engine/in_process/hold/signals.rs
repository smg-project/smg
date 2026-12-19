//! The cases of an admission that keeps a booking under a load limit that names
//! a signal, fed by the engine's own task.

use std::{collections::HashMap, time::Duration};

use smg_worker::{
    load::state::{one_rank_load_reqs_only, TestFeed},
    worker::{NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::engine::in_process::task::tests::{monitor, publish_reports, settle, spawned};

/// One report a worker of the list, sampled now: the worker at each place
/// states the signal `held` at that value, in tokens. Each states `ahead`
/// too, a signal that no load limit names.
fn stating(held: &[f64]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let value = |name: &str, value: f64| NamedValue {
        name: name.into(),
        unit: "tokens".into(),
        value,
        age_ms: None,
    };
    let report = |&held: &f64| {
        let mut report = WorkerLoadResponse {
            sampled_at,
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].values = vec![value("ahead", 1.0), value("held", held)];
        report
    };
    let stated = held.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

/// `document` with two declared signals, `ahead` and `held`, each in
/// tokens and fresh for a minute.
fn declaring(mut document: PolicySpec) -> PolicySpec {
    for name in ["ahead", "held"] {
        let signal = json!({ "unit": "tokens", "max_age_ms": 60_000 });
        let signal = serde_json::from_value(signal).expect("a well-formed signal");
        document.signals.insert(name.to_owned(), signal);
    }
    document
}

#[tokio::test(start_paused = true)]
async fn a_value_that_lands_gives_a_worker_room_again_and_a_ticket_its_turn() {
    // Each worker closes at 100 and reopens at 90. The load limit reads
    // the second declared signal. Both workers state at least 100.
    let load_limits = json!({
        "single": [
            { "limit": 100, "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }] },
        ],
    });
    let document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating(&[150.0, 100.0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("each worker is overloaded: {waits:?}");
    };
    assert_eq!(held(engine), (vec![250.0], 0), "150 + 100");
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    // The second worker stays overloaded at 91. At 90 it has room even
    // while the first still holds 150.
    feed.publish(&stating(&[150.0, 91.0]));
    settle().await;
    assert_eq!(held(engine).0, [241.0]);
    assert!(!engine.tickets.turned_for(ticket.id, MODEL, FIRST));
    feed.publish(&stating(&[150.0, 90.0]));
    settle().await;
    assert!(engine.tickets.turned_for(ticket.id, MODEL, FIRST));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine), (vec![240.0], 0), "150 + 90 at the turn");
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(held(engine), (vec![241.0], 1), "the pick adds one");
    drop(placed);
    assert_eq!(held(engine), (vec![240.0], 0));
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_load_limit_of_signals_alone_is_fed_by_the_reports_its_admission_asks() {
    // Each worker has room for 1,000 sends. Both have zero sends, but
    // their signals of 150 and 100 each reach the second limit's mark of 100.
    let load_limits = json!({
        "single": [{ "limit": 100, "metrics": [{ "name": "signal.held" }] }],
    });
    let mut document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    document
        .admissions
        .get_mut("batch")
        .expect("admission")
        .scheduler = None;
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating(&[150.0, 100.0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(
        engine
            .place(&request)
            .expect("signals alone never hold a request"),
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 0);
    assert_eq!(held(engine), (vec![250.0], 0));
    feed.publish(&stating(&[150.0, 90.0]));
    settle().await;
    let placed = engine.place(&request).expect("the second worker reopened");
    assert!(Arc::ptr_eq(&placed.worker, &list[1]));
    assert_eq!(held(engine), (vec![240.0], 0));
    drop(placed);
    task.abort();
}

/// Under `count-only` at a `share` under 1, this host's share is a part of
/// the room that the workers' values leave on a load limit that names a signal.
/// What the workers state is the reports' part of the load limit, and each pass
/// books beside it: this host places its share of the room and one part
/// more. A value that lands moves that room: the next requests are judged
/// against it, and none waits on a ticket.
#[tokio::test(start_paused = true)]
async fn a_share_under_one_is_a_part_of_the_room_a_signals_values_leave() {
    // Two workers of 100 each: the load limit's ceiling is 200, and a
    // request adds 10. The workers state 120, so 80 is left: this host's
    // half is 40. Four parts fill it, and a fifth passes beside them.
    let load_limits = json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests", "multiplier": 10 }, { "name": "signal.held" }] }] });
    let document = declaring(logging(stock("round_robin"), 1, load_limits, 0.5));
    let engine = log_hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, &stating(&[80.0, 40.0]));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let passed = [place(), place(), place(), place()];
    let over = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(held(engine), (vec![160.0], 4));
    assert_eq!(stood(engine), (vec![vec![90.0, 70.0]], 0));

    // The first worker gains two places.
    tokio::time::advance(Duration::from_millis(1)).await;
    publish_reports(engine, &stating(&[40.0, 40.0]));
    let fits = [place(), place()];
    let over_again = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 2);
    assert_eq!(held(engine), (vec![140.0], 6));
    assert_eq!(stood(engine), (vec![vec![70.0, 70.0]], 0));
    drop((passed, over, fits, over_again));
    assert_eq!(held(engine), (vec![80.0], 0), "the values alone");
}

/// Added in the list's order, 1 and 0.4 and 0.2 read a step under the ceiling of 1.6.
#[tokio::test(start_paused = true)]
async fn the_signals_of_a_load_limit_add_up_in_the_order_of_their_names() {
    let metrics = json!([
        { "name": "signal.ahead" },
        { "name": "signal.more", "multiplier": 0.4 },
        { "name": "signal.held", "multiplier": 0.2 },
        { "name": "sent.requests" },
    ]);
    let load_limits = json!({
        "single": [
            { "limit": 1000, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1.6, "metrics": metrics },
        ],
    });
    let mut document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    let more = json!({ "unit": "tokens", "max_age_ms": 60_000 });
    let more = serde_json::from_value(more).expect("a well-formed signal");
    document.signals.insert("more".to_owned(), more);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(1));
    // The one worker states `ahead` and `held` at 1, and `more` beside them.
    let mut stated = stating(&[1.0]);
    for report in stated.values_mut() {
        report.loads[0].values.push(NamedValue {
            name: "more".into(),
            unit: "tokens".into(),
            value: 1.0,
            age_ms: None,
        });
    }
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let waits = engine.place(&request).map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the second load limit is crossed: {waits:?}"
    );
    assert_eq!(held(engine), (vec![0.0, 1.6], 0));
    task.abort();
}

/// One report a worker of the list, sampled now: each states that many requests running.
fn running(counts: &[i32]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let report = |&running: &i32| {
        let mut report = WorkerLoadResponse {
            sampled_at,
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].num_running_reqs = running;
        report
    };
    let stated = counts.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

/// Each worker's next report lands, sampled behind its last one, and the engine's task reads it.
async fn lands(feed: &TestFeed, counts: &[i32]) {
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(counts));
    settle().await;
}

/// A load limit of two requests a worker, counted by its report and this host's sends.
fn two_running() -> Value {
    json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    })
}

/// The ticket of a request that no worker has room for.
#[track_caller]
fn waits<T>(answer: Result<T, Unplaced>) -> Ticket {
    match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no worker has room for it: {other:?}"),
    }
}

/// A report fills the worker that a ticket's turn was given for, ahead of the request's next ask:
/// the request waits again on its own ticket, at its place, and is counted held once.
#[tokio::test(start_paused = true)]
async fn a_turn_that_comes_back_to_a_pool_closed_again_waits_on_its_own_ticket() {
    let engine = hosted(&holding(stock("round_robin"), 1, two_running(), 2));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = waits(place(None));
    let second = waits(place(None));
    assert_eq!(counted(engine, AdmissionResult::Held), 2);

    // The first worker has room for one request: the first ticket's turn.
    lands(&feed, &[1, 2]).await;
    assert_eq!(engine.turn(first).await, Turn::Now);
    assert_eq!(stood(engine).1, 1, "one turn is out");

    // That worker is full again ahead of the request's next ask.
    lands(&feed, &[2, 2]).await;
    let again = waits(place(Some(first)));
    assert_eq!(again.id, first.id, "its own ticket");
    assert_eq!(stood(engine).1, 0, "the turn is given back");
    assert_eq!(held(engine).1, 0, "no worker took its part");
    assert_eq!(counted(engine, AdmissionResult::Held), 2, "held once");
    assert!(!engine.tickets.turned_for(first.id, MODEL, FIRST));

    // Room opens again: it goes ahead of the ticket that was filed behind it.
    lands(&feed, &[1, 2]).await;
    assert_eq!(engine.turn(again).await, Turn::Now);
    assert!(!engine.tickets.turned_for(second.id, MODEL, FIRST));
    let placed = place(Some(again)).expect("its turn came, and the worker has room");
    assert!(Arc::ptr_eq(&placed.worker, &list[0]));
    assert_eq!(counted(engine, AdmissionResult::Passed), 0, "the ticket's");
    drop(placed);
    task.abort();
}

/// Two turns are out and a report fills one of their two workers: the request that comes back
/// first waits again, and the other takes the one worker that has room.
#[tokio::test(start_paused = true)]
async fn of_two_turns_out_over_one_open_worker_the_first_back_waits_again() {
    let engine = hosted(&holding(stock("round_robin"), 1, two_running(), 2));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = waits(place(None));
    let second = waits(place(None));
    lands(&feed, &[1, 1]).await;
    assert_eq!(engine.turn(first).await, Turn::Now);
    assert_eq!(engine.turn(second).await, Turn::Now);
    assert_eq!(stood(engine).1, 2, "a turn for each worker that has room");

    lands(&feed, &[2, 1]).await;
    let again = waits(place(Some(first)));
    assert_eq!(again.id, first.id, "its own ticket");
    assert_eq!(stood(engine).1, 1, "the other turn stands");
    let placed = place(Some(second)).expect("one worker has room for the one turn out");
    assert!(Arc::ptr_eq(&placed.worker, &list[1]));
    assert_eq!((held(engine).1, stood(engine).1), (1, 0));
    assert!(
        !engine.tickets.turned_for(again.id, MODEL, FIRST),
        "both workers are full"
    );
    drop(placed);
    task.abort();
}

/// A worker with no report is refused by no load limit that reads one: a turn that comes back
/// while every worker with a report is full is placed on it, and waits for no report.
#[tokio::test(start_paused = true)]
async fn a_turn_that_comes_back_to_a_worker_with_no_report_is_placed_on_it() {
    let engine = hosted(&holding(stock("round_robin"), 1, two_running(), 2));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    // The third worker states no report.
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = waits(place(None));
    lands(&feed, &[1, 2]).await;
    assert_eq!(engine.turn(first).await, Turn::Now);

    lands(&feed, &[2, 2]).await;
    let placed = place(Some(first)).expect("the worker with no report takes it");
    assert!(Arc::ptr_eq(&placed.worker, &list[2]));
    assert_eq!(stood(engine).1, 0);
    drop(placed);
    task.abort();
}

/// No report lands while a turn is out, until each worker's last one is too old: the load limit
/// counts no worker then, and no load rose. The turn waits on no report: it is taken up.
#[tokio::test(start_paused = true)]
async fn a_turn_that_comes_back_to_reports_grown_old_is_taken_up() {
    let mut document = holding(stock("round_robin"), 1, two_running(), 2);
    document.view.max_report_age_ms = Some(300);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = waits(place(None));
    lands(&feed, &[1, 2]).await;
    assert_eq!(engine.turn(first).await, Turn::Now);

    // The upkeep's pass finds both reports older than a report may be.
    engine.sweep(Instant::now() + Duration::from_millis(400));
    let counted = stood(engine).0;
    assert!(counted.iter().all(Vec::is_empty), "no worker: {counted:?}");
    let placed = place(Some(first)).expect("the turn waits on no report");
    assert_eq!(stood(engine).1, 0, "the turn was taken up");
    drop(placed);
    task.abort();
}

/// A profile that keeps the healthy workers alone reads no load: the turn
/// of its request is judged again by the admission's own count.
#[tokio::test(start_paused = true)]
async fn a_turn_under_a_profile_that_reads_no_load_waits_again_once() {
    let healthy_alone: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "random" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("a well-formed document");
    let engine = hosted(&holding(healthy_alone, 1, two_running(), 2));
    let members = PublishedList::new(pool(2));
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = waits(place(None));
    lands(&feed, &[1, 2]).await;
    assert_eq!(engine.turn(first).await, Turn::Now);

    lands(&feed, &[2, 2]).await;
    let again = waits(place(Some(first)));
    assert_eq!(again.id, first.id, "its own ticket");
    assert_eq!(stood(engine).1, 0, "the turn is given back");
    assert_eq!(counted(engine, AdmissionResult::Held), 1, "held once");
    assert!(
        !engine.tickets.turned_for(again.id, MODEL, FIRST),
        "no turn comes while both workers are full"
    );

    lands(&feed, &[1, 2]).await;
    assert_eq!(engine.turn(again).await, Turn::Now);
    drop(place(Some(again)).expect("its turn came"));
    task.abort();
}

/// A load limit that reads a report alone holds no queue. A turn is judged again by the limits
/// that count sends: it passes where the report's limit alone is full, and waits where theirs is.
#[tokio::test(start_paused = true)]
async fn a_turn_is_judged_again_by_the_load_limits_that_count_sends() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }] },
            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        ],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 2));
    let members = PublishedList::new(pool(1));
    let (feed, channel) = monitor(&running(&[0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let stays = place(-100, None).expect("room for one send");
    let first = waits(place(-100, None));
    let second = waits(place(-100, None));
    drop(stays);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);

    // The worker reports itself full: the load limit of its report alone.
    lands(&feed, &[2]).await;
    let placed = place(-100, Some(first)).expect("the load limit of sends has room");
    assert_eq!(stood(engine).1, 0, "the turn was taken up once");
    drop(placed);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(second).await, Turn::Now);

    // A send of a band that is not held: the load limit of sends is full.
    let mut sent = place(0, None).expect("no admission holds its band");
    sent.sent(Side::Single);
    let again = waits(place(-100, Some(second)));
    assert_eq!(again.id, second.id, "its own ticket");
    assert_eq!(stood(engine).1, 0, "the turn is given back");
    assert_eq!(counted(engine, AdmissionResult::Held), 2, "each held once");
    drop(sent);
    task.abort();
}
