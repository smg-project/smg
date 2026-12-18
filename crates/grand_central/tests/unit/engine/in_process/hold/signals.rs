//! The cases of an admission that keeps a booking under a load limit that names
//! a signal, fed by the engine's own task.

use std::{collections::HashMap, time::Duration};

use smg_worker::{
    load::state::one_rank_load_reqs_only,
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

/// One report per worker of the list, sampled now, stating `load.running`.
fn running(counts: &[i32]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    counts
        .iter()
        .enumerate()
        .map(|(at, &reqs)| {
            let mut report = WorkerLoadResponse {
                sampled_at,
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = reqs;
            (url(at), report)
        })
        .collect()
}

/// A granted turn whose capacity closes before the caller returns must wait
/// again at the head of its queue instead of lifting overload onto a full
/// worker.
#[tokio::test(start_paused = true)]
async fn a_returning_turn_waits_again_when_capacity_closes_before_it_returns() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 2);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let Err(Unplaced::Held(first)) = place(None).map(|_| ()) else {
        panic!("both workers are at limit");
    };
    let Err(Unplaced::Held(second)) = place(None).map(|_| ()) else {
        panic!("second ticket should queue behind first");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 2);

    // Worker 0 opens for one turn; first ticket receives its turn.
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1, 2]));
    settle().await;
    assert_eq!(engine.turn(first).await, Turn::Now);
    assert_eq!(stood(engine).1, 1, "one turn is out");

    // Before first returns, a report closes worker 0 again.
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[2, 2]));
    settle().await;
    let again = place(Some(first)).map(|_| ());
    let Err(Unplaced::Held(reheld)) = again else {
        panic!("capacity closed before turn returned; must not over-admit: {again:?}");
    };
    assert_eq!(reheld.id, first.id, "keeps original ticket number");
    assert_eq!(stood(engine).1, 0, "stale turn released");
    assert_eq!(
        counted(engine, AdmissionResult::Held),
        2,
        "re-holding must not count Held twice"
    );
    assert!(
        !engine.tickets.turned_for(reheld.id, MODEL, FIRST),
        "re-held ticket is waiting, not turned"
    );

    // When capacity reopens, first wakes ahead of second and places on worker 0.
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1, 2]));
    settle().await;
    assert_eq!(engine.turn(reheld).await, Turn::Now);
    assert!(!engine.tickets.turned_for(second.id, MODEL, FIRST));
    let placed = place(Some(reheld)).expect("room reopened for first");
    assert!(Arc::ptr_eq(&placed.worker, &list[0]));
    drop(placed);
    task.abort();
}

/// An arrival that passed the open latch must wait rather than lift overload
/// when a load report closes every worker before placement runs.
#[tokio::test(start_paused = true)]
async fn an_open_gate_arrival_waits_when_capacity_closes_before_placement() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 2);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, &running(&[1, 2]));
    // Register the list on the load limits first so the latch is open.
    let warm = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&warm).expect("worker 0 has room"));
    assert_eq!(counted(engine, AdmissionResult::Passed), 1);

    // Close both workers right after `step()` sees the open latch and before
    // `binding_labels::decide()` reads worker verdicts.
    tokio::time::advance(Duration::from_millis(10)).await;
    let closed = running(&[2, 2]);
    after_step(move || publish_reports(engine, &closed));
    let arrival = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&arrival).map(|_| ()) else {
        panic!("workers closed behind open gate; must hold instead of lifting overload");
    };
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        1,
        "cancelled open-gate pass must not increment Passed"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    // When room reopens, the held request gets its turn and places on worker 0.
    tokio::time::advance(Duration::from_millis(10)).await;
    publish_reports(engine, &running(&[1, 2]));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(members.lent()),
        ))
        .expect("room reopened");
    assert!(Arc::ptr_eq(&placed.worker, &list[0]));
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn a_returning_turn_keeps_its_id_order_and_held_count_when_capacity_closes_after_step() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let Err(Unplaced::Held(first)) = place(None).map(|_| ()) else {
        panic!("both workers are at limit");
    };
    let Err(Unplaced::Held(second)) = place(None).map(|_| ()) else {
        panic!("second ticket should queue behind first");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 2);

    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1, 2]));
    settle().await;
    assert_eq!(engine.turn(first).await, Turn::Now);

    // Close capacity after `step()` takes up `first`'s turn and before `decide()`.
    tokio::time::advance(Duration::from_millis(10)).await;
    let closed = running(&[2, 2]);
    after_step(move || publish_reports(engine, &closed));
    let again = place(Some(first)).map(|_| ());
    let Err(Unplaced::Held(reheld)) = again else {
        panic!("capacity closed after step; must re-hold instead of lifting overload: {again:?}");
    };
    assert_eq!(reheld.id, first.id, "must keep original ticket id");
    assert_eq!(
        counted(engine, AdmissionResult::Held),
        2,
        "must not count Held a second time"
    );
    assert_eq!(stood(engine).1, 0, "stale turn must be released");

    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1, 2]));
    settle().await;
    assert_eq!(engine.turn(reheld).await, Turn::Now);
    assert!(
        !engine.tickets.turned_for(second.id, MODEL, FIRST),
        "first must keep head-of-line order ahead of second"
    );
    let placed = place(Some(reheld)).expect("room reopened for first");
    assert!(Arc::ptr_eq(&placed.worker, &list[0]));
    drop(placed);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn reholding_a_low_band_turn_wakes_a_higher_band_ticket_that_now_fits() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 1000, "reserved_share": 0.5 },
        { "priority": -100, "size": 4, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 4), queues);
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let Err(Unplaced::Held(low)) = place(-100, None).map(|_| ()) else {
        panic!("low band must queue at load 2");
    };

    // Open worker at load 0: low band receives its turn (`turns_out == 1`).
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[0]));
    settle().await;
    assert_eq!(engine.turn(low).await, Turn::Now);
    assert_eq!(stood(engine).1, 1);

    // Raise load to 1: low band's 50% ceiling (1) is now closed, while high band's
    // ceiling (2) still has room, blocked only by the low band's outstanding turn.
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1]));
    settle().await;
    let Err(Unplaced::Held(high)) = place(-1, None).map(|_| ()) else {
        panic!("high band must queue behind low band's outstanding turn");
    };
    assert!(!engine.tickets.turned_for(high.id, MODEL, FIRST));

    // Returning low band re-holds and releases its turn; high band must wake immediately.
    let Err(Unplaced::Held(reheld)) = place(-100, Some(low)).map(|_| ()) else {
        panic!("low band must re-hold at load 1");
    };
    assert_eq!(reheld.id, low.id);
    assert!(
        engine.tickets.turned_for(high.id, MODEL, FIRST),
        "releasing low-band turn must wake waiting high-band ticket"
    );
    assert_eq!(engine.turn(high).await, Turn::Now);
    let placed = place(-1, Some(high)).expect("high band fits at load 1");
    drop(placed);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn reholding_a_returning_turn_enforces_queue_and_band_caps() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    // Case 1: scheduler queue_size == 1.
    let document = holding(stock("round_robin"), 1, load_limits.clone(), 1);
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let Err(Unplaced::Held(first)) = place(-100, None).map(|_| ()) else {
        panic!("first must queue");
    };
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1]));
    settle().await;
    assert_eq!(engine.turn(first).await, Turn::Now);

    // While first's turn is out, second fills the size-1 queue.
    let Err(Unplaced::Held(_second)) = place(-100, None).map(|_| ()) else {
        panic!("second fills size-1 queue while first's turn is out");
    };
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[2]));
    settle().await;
    let again = place(-100, Some(first)).map(|_| ());
    assert!(
        matches!(
            again,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                ..
            })
        ),
        "re-holding into a full scheduler queue must refuse with FlowLimit, got {again:?}"
    );
    task.abort();

    // Case 2: band queue_size == 1 inside a larger scheduler queue (size == 4).
    let queues = json!([
        { "priority": -1, "size": 2, "timeout_ms": 1000 },
        { "priority": -100, "size": 1, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 4), queues);
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let Err(Unplaced::Held(first)) = place(-100, None).map(|_| ()) else {
        panic!("first must queue in low band");
    };
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1]));
    settle().await;
    assert_eq!(engine.turn(first).await, Turn::Now);

    let Err(Unplaced::Held(_second)) = place(-100, None).map(|_| ()) else {
        panic!("second fills low band's size-1 queue");
    };
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[2]));
    settle().await;
    let again = place(-100, Some(first)).map(|_| ());
    assert!(
        matches!(
            again,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                ..
            })
        ),
        "re-holding into a full band queue must refuse with FlowLimit, got {again:?}"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_returning_turn_places_when_load_reports_are_withdrawn() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 2);
    let engine = hosted(&document);
    // Workers 0 and 1 report load; worker 2 has no report (`UNREPORTED | uncounted_bit`),
    // so `free` drops to 0 when workers 0 and 1 hit limit 2 even though worker 2 is not overloaded.
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[2, 2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let Err(Unplaced::Held(first)) = place(None).map(|_| ()) else {
        panic!("reported workers are at limit and worker 2 is uncounted");
    };

    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1, 2]));
    settle().await;
    assert_eq!(engine.turn(first).await, Turn::Now);

    // Worker 0 closes while worker 2 remains unreported (not overloaded under Verdicts).
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[2, 2]));
    settle().await;
    let placed = place(Some(first))
        .expect("unreported worker is not overloaded and must not re-hold a granted turn");
    assert!(Arc::ptr_eq(&placed.worker, &list[2]));
    drop(placed);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn cancelling_an_overloaded_delegated_session_pick_leaves_no_session_claim() {
    use crate::{
        document::{
            spec::{Assignment, RulePlaced},
            MANUAL_SESSION_HEADER,
        },
        engine::view::Identity,
    };

    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let mut base = PolicySpec::preset("manual").expect("manual preset");
    let ch = stock("consistent_hashing");
    base.profiles = ch.profiles;
    base.view.routing_key = ch.view.routing_key;
    base.bindings[0].profile = Some("consistent_hashing".into());
    let rule = base.rule_mut(0).expect("manual sessions rule");
    rule.sticky_header.clear();
    rule.assignment = Assignment::Delegate;
    rule.rule_placed = RulePlaced::Told;
    let document = holding(base, 1, load_limits, 4);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, &running(&[1, 2]));

    // Register list with open latch.
    let warm = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&warm).expect("worker 0 has room"));

    tokio::time::advance(Duration::from_millis(10)).await;
    let closed = running(&[2, 2]);
    after_step(move || publish_reports(engine, &closed));
    let headers = [(MANUAL_SESSION_HEADER, "sess-unplaced")];
    let arrival = PlaceRequest {
        headers: &headers,
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    };
    let Err(Unplaced::Held(_ticket)) = engine.place(&arrival).map(|_| ()) else {
        panic!("closed behind open gate must hold");
    };
    let now_micros = engine.clock.micros(Instant::now());
    let in_force = engine.in_force();
    let sessions = in_force.spec.engine().sessions();
    let key = RequestFacts {
        model: MODEL,
        session_key: Identity::plain("sess-unplaced"),
        ..RequestFacts::default()
    }
    .session();
    assert!(
        sessions.pins_and_idle_at(key, now_micros).is_none(),
        "re-held delegated session request must not leave a session claim behind"
    );
}

#[tokio::test(start_paused = true)]
async fn cancelling_an_overloaded_cache_aware_pick_records_no_prefix() {
    use std::borrow::Cow;

    use crate::engine::{
        in_process::single::tests::{keyed_by_block, recorded},
        PromptEntry, TokenKey,
    };

    struct Tokens<'a>(&'a [u32]);
    impl PromptEntry for Tokens<'_> {
        fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
            Some(TokenKey::of(Cow::Borrowed(self.0), 0))
        }
    }

    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let document = holding(keyed_by_block(stock("cache_aware")), 1, load_limits, 4);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, &running(&[1, 2]));
    let warm = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&warm).expect("worker 0 has room"));

    let prompt_tokens: Vec<u32> = (100..228).collect();
    let entry = Tokens(&prompt_tokens);
    assert_eq!(recorded(engine, &list, &prompt_tokens), vec![0, 0]);

    tokio::time::advance(Duration::from_millis(10)).await;
    let closed = running(&[2, 2]);
    after_step(move || publish_reports(engine, &closed));
    let arrival = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&prompt_tokens),
            entry: Some(&entry),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    };
    let Err(Unplaced::Held(_ticket)) = engine.place(&arrival).map(|_| ()) else {
        panic!("closed behind open gate must hold");
    };
    assert_eq!(
        recorded(engine, &list, &prompt_tokens),
        vec![0, 0],
        "re-held cache-aware arrival must not record an unsent prefix"
    );
}

#[tokio::test(start_paused = true)]
async fn cancelling_a_speculative_admission_returns_the_auto_share_first_pass() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let mut document = holding(stock("round_robin"), 1, load_limits, 4);
    document
        .admissions
        .get_mut("batch")
        .expect("admission")
        .share = 0.0;
    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, &running(&[1, 2]));
    // Register the list via an unheld priority so the latch opens while `BEFORE_COUNT`
    // remains set and `FirstPass` is still unspent.
    drop(
        engine
            .place(&request(0, 0, None, WorkerLists::Single(members.lent())))
            .expect("unheld priority registers worker list"),
    );

    // Close both workers right after `open()` speculatively takes the gateway's first pass.
    tokio::time::advance(Duration::from_millis(10)).await;
    let closed = running(&[2, 2]);
    after_step(move || publish_reports(engine, &closed));
    let arrival = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&arrival).map(|_| ()) else {
        panic!("closed behind speculative first pass must hold");
    };

    // Reopen capacity without supplying any host count yet: the returned first pass must
    // let the held ticket take its turn and place.
    tokio::time::advance(Duration::from_millis(10)).await;
    publish_reports(engine, &running(&[1, 2]));
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "returned first pass must wake the held ticket once capacity reopens"
    );
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(members.lent()),
        ))
        .expect("first pass returned on cancellation lets ticket place");
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn dropping_old_preemptible_after_reholding_a_put_back_keeps_the_wait() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let document = put_out::putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&running(&[1]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;

    // Place a preemptible low-band request so worker 0 is at limit (1 running + 1 booked = 2).
    let (victim, victim_wait) = engine.preemptible(|| {
        let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&req)
    });
    let victim = victim.expect("victim places");
    let victim_wait = victim_wait.expect("victim is preemptible");

    // High-band arrival queues and preempts the victim.
    let high_req = request(-1, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(high)) = engine.place(&high_req).map(|_| ()) else {
        panic!("high band queues and seeks victim");
    };
    let Some(Unplaced::Held(backed)) = put_out::put_out(&victim_wait) else {
        panic!("victim must be put back with a ticket");
    };
    // Release victim placement, wait for high to place, then free room for backed.
    drop(victim);
    assert_eq!(engine.turn(high).await, Turn::Now);
    let high_placed = engine
        .place(&request(
            -1,
            0,
            Some(high),
            WorkerLists::Single(members.lent()),
        ))
        .expect("high places");
    drop(high_placed);

    // Backed put-back gets its turn and host takes it (`taken = true`).
    assert_eq!(engine.turn(backed).await, Turn::Now);

    // Capacity closes before host retries; host returns with `backed` and is re-held.
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[2]));
    settle().await;
    let reheld_req = request(-100, 0, Some(backed), WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(reheld)) = engine.place(&reheld_req).map(|_| ()) else {
        panic!("capacity closed; put-back must re-hold");
    };
    assert_eq!(reheld.id, backed.id);

    // Drop the old `Preemptible` guard BEFORE the host starts its second `engine.turn(reheld)`.
    drop(victim_wait);

    // Reopen capacity: the re-held put-back must STILL be waiting and receive its turn.
    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&running(&[1]));
    settle().await;
    assert!(
        engine.tickets.turned_for(reheld.id, MODEL, FIRST),
        "dropping old Preemptible must not cancel a re-held put-back the host already took"
    );
    assert_eq!(engine.turn(reheld).await, Turn::Now);
    let placed = engine
        .place(&request(
            -100,
            0,
            Some(reheld),
            WorkerLists::Single(members.lent()),
        ))
        .expect("re-held put-back places once capacity reopens");
    drop(placed);
    task.abort();
}
