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

/// Under `enforce`, a load limit that names a signal is crossed by what its
/// workers state, and a request of a held band then waits on a ticket. The
/// next snapshot the engine's task takes states less. Its restate clears
/// the load limit at its reopen mark and gives the ticket its turn, with no
/// request and no pass of the upkeep between. The document declares two
/// signals and the load limit names the second by name: each worker's
/// values are made under the document's whole list.
#[tokio::test(start_paused = true)]
async fn a_value_that_lands_clears_a_crossed_load_limit_and_gives_a_ticket_its_turn() {
    // Two workers of 100 tokens each: the load limit's ceiling is 200.
    let load_limits = json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }] }] });
    let document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating(&[150.0, 60.0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is crossed: {waits:?}");
    };
    assert_eq!(held(engine), (vec![210.0], 0), "what the two workers state");
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    feed.publish(&stating(&[20.0, 60.0]));
    settle().await;
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        held(engine).0,
        [81.0],
        "the values that landed, and the part the turn books"
    );
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(held(engine), (vec![81.0], 1));
    drop(placed);
    assert_eq!(held(engine), (vec![80.0], 0));
    task.abort();
}

/// A load limit may name signals alone. The validator holds every admission
/// with load limits to one load limit that counts the engine's own sends,
/// so the engine asks its host the load reports whatever its other load
/// limits read, and a worker's values come with them. Here the first load
/// limit counts sends alone and stays open. The second reads the signal
/// alone: what its workers state crosses it, and the next snapshot the
/// engine's task takes clears it and gives the waiting ticket its turn. The
/// turn books the request's part on the load limit that counts sends, and
/// none on the other.
#[tokio::test(start_paused = true)]
async fn a_load_limit_of_signals_alone_is_fed_by_the_reports_its_admission_asks() {
    // Two workers: the first load limit's ceiling is 2000 sends, the
    // second's 200 tokens.
    let load_limits = json!({
        "single": [{ "limit": 1000, "metrics": [{ "name": "sent.requests" }] }, { "limit": 100, "metrics": [{ "name": "signal.held" }] }],
    });
    let document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating(&[150.0, 60.0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the second load limit is crossed: {waits:?}");
    };
    assert_eq!(held(engine), (vec![0.0, 210.0], 0));

    feed.publish(&stating(&[20.0, 60.0]));
    settle().await;
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        held(engine).0,
        [1.0, 80.0],
        "the part the turn books, on the first load limit alone"
    );
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(held(engine), (vec![1.0, 80.0], 1));
    drop(placed);
    assert_eq!(held(engine), (vec![0.0, 80.0], 0));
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

/// The signals of a load limit add up in the order of their names, whatever
/// order its metrics list them in. One worker states 1 of each of three
/// signals, and the second load limit multiplies them by 1, by -1 and by 0.2
/// in the order of their names. That makes 0.2, which is its ceiling: it is
/// crossed, and a request waits. Its list writes the third signal ahead of
/// the second. Added in the list's order, 1 and 0.2 less 1 stand a step
/// under 0.2, and the load limit would stand open.
#[tokio::test(start_paused = true)]
async fn the_signals_of_a_load_limit_add_up_in_the_order_of_their_names() {
    let metrics = json!([
        { "name": "signal.ahead" },
        { "name": "signal.more", "multiplier": 0.2 },
        { "name": "signal.held", "multiplier": -1 },
    ]);
    let load_limits = json!({
        "single": [
            { "limit": 1000, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 0.2, "metrics": metrics },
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
    assert_eq!(held(engine), (vec![0.0, 0.2], 0));
    task.abort();
}
