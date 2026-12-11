//! The cases of an admission that keeps a booking under a load limit that names
//! a signal, fed by the engine's own task.

use std::collections::HashMap;

use smg_worker::{
    load::state::one_rank_load_reqs_only,
    worker::{NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::engine::in_process::task::tests::{monitor, settle, spawned};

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

/// Under `enforce`, a worker is overloaded under a load limit that names a
/// signal by what it states itself, and a request of a held band waits on
/// a ticket while every worker is. A later snapshot the engine's task
/// takes states less of one worker. Its restate gives that worker room at
/// its reopen mark and the ticket its turn, with no request and no pass of
/// the upkeep between. The document declares two signals and the load
/// limit names the second by name: each worker's values are made under the
/// document's whole list.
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

/// A load limit may name signals alone. The validator holds every admission
/// with load limits to one load limit that counts the engine's own sends,
/// so the engine asks its host the load reports whatever its other load
/// limits read, and a worker's values come with them. Here the first load
/// limit counts sends alone, and every worker has room under it. The
/// second reads the signal alone: each worker is overloaded by what it
/// states, and the next snapshot the engine's task takes gives one worker
/// room and the waiting ticket its turn. The turn puts nothing on a
/// worker. The pick puts the request's part on its worker under the load
/// limit that counts sends, and none under the other.
#[tokio::test(start_paused = true)]
async fn a_load_limit_of_signals_alone_is_fed_by_the_reports_its_admission_asks() {
    // Each worker has room for 1,000 sends. Both have zero sends, but
    // their signals of 150 and 100 each reach the second limit's mark of 100.
    let load_limits = json!({
        "single": [
            { "limit": 1000, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 100, "metrics": [{ "name": "signal.held" }] },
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
        panic!("each worker is overloaded under the second load limit: {waits:?}");
    };
    assert_eq!(held(engine), (vec![0.0, 250.0], 0));

    // At 90 the second worker reopens. The turn leaves zero sends and
    // 150 + 90 tokens. The pick adds one send and leaves the signals alone.
    feed.publish(&stating(&[150.0, 90.0]));
    settle().await;
    assert!(engine.tickets.turned_for(ticket.id, MODEL, FIRST));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine), (vec![0.0, 240.0], 0));
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(held(engine), (vec![1.0, 240.0], 1));
    drop(placed);
    assert_eq!(held(engine), (vec![0.0, 240.0], 0));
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
    let (feed, channel) = monitor(&stating(&[80.0, 40.0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let passed = [place(), place(), place(), place(), place()];
    let over = place();
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        5,
        "its half and one part more"
    );
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(
        held(engine),
        (vec![170.0], 5),
        "the values, and each pass ahead of its send"
    );

    // The workers state 40 less: 120 is left, and this host's half is 60.
    // Its five parts stand inside that half, and so do six: two more pass,
    // the second as the one part more.
    feed.publish(&stating(&[40.0, 40.0]));
    settle().await;
    let fits = [place(), place()];
    let over_again = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 7);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 2);
    assert_eq!(held(engine), (vec![150.0], 7));
    drop((passed, over, fits, over_again));
    assert_eq!(held(engine), (vec![80.0], 0), "the values alone");
    task.abort();
}

/// Added in the list's order, 1 and 0.4 and 0.2 read a step under the ceiling of 1.6.
#[tokio::test(start_paused = true)]
async fn the_signals_of_a_load_limit_add_up_in_the_order_of_their_names() {
    let metrics = json!([
        { "name": "signal.ahead" },
        { "name": "signal.more", "multiplier": 0.4 },
        { "name": "signal.held", "multiplier": 0.2 },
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
