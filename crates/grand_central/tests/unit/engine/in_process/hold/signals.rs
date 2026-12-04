//! The cases of an admission that holds requests under a line that names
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
/// too, a signal that no line names.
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

/// Under `enforce`, a line that names a signal is crossed by what its
/// workers state, and a request of a held band then waits on a ticket.
/// The next snapshot the engine's task takes states less. Its restate
/// clears the line at its reopen mark and gives the ticket its turn, with
/// no request and no pass of the upkeep between. The document declares two
/// signals and the line names the second by name: each worker's values are
/// made under the document's whole list.
#[tokio::test(start_paused = true)]
async fn a_value_that_lands_clears_a_crossed_line_and_gives_a_ticket_its_turn() {
    // Two workers of 100 tokens each: the line's limit is 200.
    let lines = json!([{ "used": { "sent.requests": 1, "signal.held": 1 }, "capacity": 100 }]);
    let document = declaring(holding(stock("round_robin"), 1, lines, 1));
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
        panic!("the line is crossed: {waits:?}");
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

/// A line may name signals alone. The validator holds every admission
/// with lines to one line that counts the engine's own sends, so the
/// engine asks its host the load reports whatever its other lines read,
/// and a worker's values come with them. Here the first line counts sends
/// alone and stays open. The second reads the signal alone: what its
/// workers state crosses it, and the next snapshot the engine's task
/// takes clears it and gives the waiting ticket its turn. The turn books
/// the request's part on the line that counts sends, and none on the
/// other.
#[tokio::test(start_paused = true)]
async fn a_line_of_signals_alone_is_fed_by_the_reports_its_admission_asks() {
    // Two workers: the first line's limit is 2000 sends, the second's 200
    // tokens.
    let lines = json!([
        { "used": { "sent.requests": 1 }, "capacity": 1000 },
        { "used": { "signal.held": 1 }, "capacity": 100 },
    ]);
    let document = declaring(holding(stock("round_robin"), 1, lines, 1));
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
        panic!("the second line is crossed: {waits:?}");
    };
    assert_eq!(held(engine), (vec![0.0, 210.0], 0));

    feed.publish(&stating(&[20.0, 60.0]));
    settle().await;
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        held(engine).0,
        [1.0, 80.0],
        "the part the turn books, on the first line alone"
    );
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(held(engine), (vec![1.0, 80.0], 1));
    drop(placed);
    assert_eq!(held(engine), (vec![0.0, 80.0], 0));
    task.abort();
}
