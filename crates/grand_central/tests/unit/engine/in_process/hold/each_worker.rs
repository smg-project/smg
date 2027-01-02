use std::{collections::HashMap, time::Duration};

use smg_worker::{
    load::state::one_rank_load_reqs_only,
    worker::{NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::engine::in_process::task::tests::{asks, monitor, publish_reports, settle, spawned};

/// One report a worker, under the worker's address.
type Reports = HashMap<String, WorkerLoadResponse>;

fn single(limits: &[Value]) -> Value {
    json!({ "single": limits })
}

fn limit(limit: u64, metrics: &[&str]) -> Value {
    let metrics: Vec<Value> = metrics.iter().map(|name| json!({ "name": name })).collect();
    json!({ "limit": limit, "metrics": metrics, "reopen_at_percent": 100 })
}

fn engine_of(load_limits: Value) -> &'static InProcess {
    hosted(&holding(stock("round_robin"), 1, load_limits, 8))
}

fn stating<T>(loads: &[T], report: impl Fn(&T) -> WorkerLoadResponse) -> Reports {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let stated = loads.iter().map(report).enumerate();
    stated
        .map(|(at, mut report)| {
            report.sampled_at = sampled_at;
            (url(at), report)
        })
        .collect()
}

fn stating_queued_and_running(loads: &[(i32, i32)]) -> Reports {
    stating(loads, |&(queued, running)| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.loads[0].num_running_reqs = running;
        report
    })
}

fn stating_queued(queued: &[i32]) -> Reports {
    let loads: Vec<_> = queued.iter().map(|&queued| (queued, 0)).collect();
    stating_queued_and_running(&loads)
}

fn stating_tokens(tokens: &[i64]) -> Reports {
    stating(tokens, |&tokens| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.loads[0].num_resident_tokens = Some(tokens);
        report
    })
}

fn arrived_at_once<R>(
    engine: &InProcess,
    count: usize,
    read: impl FnOnce() -> R,
) -> (Vec<bool>, R) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let load_limits = admitted.expect("an admission is on").load_limits(0, MODEL);
    let load_limits = load_limits.expect("the admission's load limits for the model");
    let facts = RequestFacts {
        model: MODEL,
        priority: -100,
        ..RequestFacts::default()
    };
    let now = Instant::now();
    let step = |_| {
        let own = engine.under(&document);
        super::super::step(own, &load_limits, &facts, FIRST, None, None, now, true)
    };
    let steps: Vec<_> = (0..count).map(step).collect();
    let passed = |step: &super::super::Step<'_>| matches!(step, super::super::Step::Booked(_));
    (steps.iter().map(passed).collect(), read())
}

fn roomy(workers: usize, capacity: u64) -> (&'static InProcess, PublishedList) {
    let load_limits = single(&[limit(capacity, &["sent.requests"])]);
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 1));
    let members = PublishedList::new(pool(workers));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&request).expect("a worker has room"));
    (engine, members)
}

fn picks(name: &str, limits: &[Value], loads: &Reports, priority: i32, count: u32) -> Vec<u32> {
    let mut document = holding(stock(name), 1, single(limits), 8);
    let admission = document.admissions.get_mut("batch").expect("admission");
    let scheduled = admission
        .load_limits_listed()
        .flat_map(|(_, _, rule)| &rule.metrics)
        .any(|metric| metric.name.starts_with("sent."));
    if !scheduled {
        admission.scheduler = None;
    }
    for profile in document.profiles.values_mut() {
        profile.filter = vec!["healthy".into(), "has-capacity".into()];
    }
    let engine = hosted(&document);
    let list = pool(loads.len());
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, loads);
    let mut totals = vec![0; list.len()];
    for _ in 0..count {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        let placed = engine.place(&request).expect("no ticket");
        let at = list.iter().position(|w| Arc::ptr_eq(w, &placed.worker));
        totals[at.expect("a worker in the pool")] += 1;
    }
    assert!(list.iter().all(|w| !w.is_overloaded()));
    assert_eq!(counted(engine, AdmissionResult::Held), 0);
    assert_eq!(held(engine).1, 0);
    assert_eq!(stood(engine).1, 0);
    if !scheduled {
        let mut page = String::new();
        engine.render_series(&mut page);
        assert!(page.contains("smg_policy_admission_load_limit_workers{"));
        for name in ["tickets_total", "held", "wait_seconds_count"] {
            assert!(!page.contains(&format!("smg_policy_admission_{name}{{")));
        }
    }
    totals
}

#[test]
fn capacity_reads_the_limit_with_the_worker_flag_clear() {
    let limits = [limit(3, &["load.queued", "sent.requests"])];
    let loads = stating_queued(&[3, 2]);
    assert_eq!(picks("round_robin", &limits, &loads, -100, 2), [0, 2]);
}

#[test]
fn capacity_is_read_above_the_last_queue_band() {
    let limits = [limit(3, &["load.queued", "sent.requests"])];
    let loads = stating_queued(&[3, 2]);
    assert_eq!(picks("round_robin", &limits, &loads, 1, 2), [0, 2]);
}

#[test]
fn one_closed_limit_is_enough_for_that_worker() {
    let limits = [
        limit(3, &["load.queued"]),
        limit(800, &["load.active_kv_permille"]),
    ];
    let loads = stating(&[(3, 0.0), (2, 0.8), (2, 0.7)], |&(queued, kv)| {
        one_rank_load_reqs_only(queued, kv, 0.0)
    });
    let totals = picks("round_robin", &limits, &loads, -100, 3);
    assert_eq!(totals, [0, 0, 3]);
}

#[test]
fn reports_steer_without_holding_a_ticket() {
    let limits = [limit(3, &["load.queued"]), limit(1, &["sent.requests"])];
    let loads = stating_queued(&[3, 3]);
    let totals = picks("round_robin", &limits, &loads, -100, 1);
    assert_eq!(totals.iter().sum::<u32>(), 1);
}

#[test]
fn random_draws_are_uniform_across_workers_with_room() {
    let limits = [limit(3, &["load.queued"])];
    let loads = stating_queued(&[3, 0, 3, 0, 3, 0, 3, 0]);
    let totals = picks("random", &limits, &loads, 0, 4096);
    for &[closed, open] in totals.as_chunks::<2>().0 {
        assert_eq!(closed, 0);
        // Six standard deviations for 4096 draws with probability 1/4.
        assert!(open.abs_diff(1024) <= 167, "{totals:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_request_passes_where_a_worker_has_room_and_goes_to_such_a_worker() {
    let engine = engine_of(single(&[limit(8, &["load.queued", "sent.requests"])]));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (_feed, channel) = monitor(&stating_queued(&[12, 12, 4, 4]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    for _ in 0..2 {
        let mut placed = place().expect("a worker has room");
        assert!(
            Arc::ptr_eq(&placed.worker, &list[2]) || Arc::ptr_eq(&placed.worker, &list[3]),
            "a worker with room"
        );
        placed.sent(Side::Single);
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn one_request_goes_where_one_worker_has_room() {
    let engine = engine_of(single(&[limit(8, &["load.queued", "sent.requests"])]));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating_queued(&[8, 8, 8, 8]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("every worker is overloaded: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    let tickets = [(); 4].map(|()| waits(place(None)));

    // The total stays at 32: only the third worker has room.
    feed.publish(&stating_queued(&[8, 8, 7, 9]));
    settle().await;
    assert_eq!(
        tickets.map(turned),
        [true, false, false, false],
        "one worker has room: one request goes"
    );
    assert_eq!(engine.turn(tickets[0]).await, Turn::Now);
    let mut placed = place(Some(tickets[0])).expect("its turn came");
    assert!(
        Arc::ptr_eq(&placed.worker, &list[2]),
        "the worker that has room"
    );
    placed.sent(Side::Single);
    assert_eq!(
        [tickets[1], tickets[2], tickets[3]].map(turned),
        [false, false, false],
        "the worker stands at its limit again: nobody goes"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_worker_under_its_limit_again_takes_a_request_with_no_rest() {
    let engine = engine_of(single(&[limit(20, &["load.running", "sent.requests"])]));
    let members = PublishedList::new(pool(2));
    let (feed, channel) = monitor(&stating_queued_and_running(&[(0, 20), (0, 20)]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("every worker is overloaded: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    let tickets = [(); 2].map(|()| waits(place(None)));

    feed.publish(&stating_queued_and_running(&[(0, 20), (0, 20)]));
    settle().await;
    assert_eq!(
        tickets.map(turned),
        [false, false],
        "a load at the limit is overloaded"
    );
    feed.publish(&stating_queued_and_running(&[(0, 19), (0, 21)]));
    settle().await;
    assert_eq!(
        tickets.map(turned),
        [true, false],
        "19 stands under 20: one request goes"
    );
    assert_eq!(engine.turn(tickets[0]).await, Turn::Now);
    let placed = place(Some(tickets[0])).expect("its turn came");
    drop(placed);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn one_turn_goes_out_for_each_worker_that_has_room() {
    let engine = engine_of(single(&[limit(8, &["load.queued", "sent.requests"])]));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating_queued(&[8, 8, 8, 8]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("every worker is overloaded: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    let tickets = [(); 6].map(|()| waits(place(None)));

    feed.publish(&stating_queued(&[8, 8, 8, 8]));
    settle().await;
    assert_eq!(
        tickets.map(turned),
        [false; 6],
        "no worker has room: nobody goes"
    );
    feed.publish(&stating_queued(&[0, 0, 8, 8]));
    settle().await;
    assert_eq!(
        tickets.map(turned),
        [true, true, false, false, false, false],
        "two workers have room: two requests go"
    );
    assert_eq!(engine.turn(tickets[0]).await, Turn::Now);
    let mut placed = place(Some(tickets[0])).expect("its turn came");
    assert!(
        Arc::ptr_eq(&placed.worker, &list[0]) || Arc::ptr_eq(&placed.worker, &list[1]),
        "a worker with room"
    );
    placed.sent(Side::Single);
    assert_eq!(
        [tickets[1], tickets[2], tickets[3]].map(turned),
        [true, true, false],
        "one was placed: the next goes"
    );
    assert_eq!(engine.turn(tickets[1]).await, Turn::Now);
    let given_up = place(Some(tickets[1])).expect("its turn came");
    drop(given_up);
    assert_eq!(
        [tickets[2], tickets[3], tickets[4], tickets[5]].map(turned),
        [true, true, false, false],
        "a turn given up frees the next"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_worker_over_one_of_two_limits_takes_nothing_while_another_takes_the_request() {
    let engine = engine_of(single(&[
        limit(4, &["load.running", "sent.requests"]),
        limit(8, &["load.queued", "sent.requests"]),
    ]));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating_queued_and_running(&[(9, 1), (2, 1)]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let mut placed = place().expect("the second worker has room");
    assert!(
        Arc::ptr_eq(&placed.worker, &list[1]),
        "the worker under both limits"
    );
    placed.sent(Side::Single);

    feed.publish(&stating_queued_and_running(&[(9, 1), (2, 4)]));
    settle().await;
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "each worker is over one of its limits: {waits:?}"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_limit_in_tokens_opens_as_soon_as_a_worker_stands_under_it() {
    let tokens = limit(200_000, &["load.resident_tokens", "sent.tokens"]);
    let engine = engine_of(single(&[tokens]));
    let members = PublishedList::new(pool(2));
    let (feed, channel) = monitor(&stating_tokens(&[200_000, 200_000]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let ids = [7_u32; 150];
    let place = |ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..]),
            ..Prompt::NONE
        };
        engine.place(&PlaceRequest {
            prompt,
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("every worker is overloaded: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    let tickets = [(); 2].map(|()| waits(place(None)));

    feed.publish(&stating_tokens(&[200_000, 200_000]));
    settle().await;
    assert_eq!(
        tickets.map(turned),
        [false, false],
        "a load at the limit is overloaded"
    );
    feed.publish(&stating_tokens(&[199_999, 200_000]));
    settle().await;
    assert_eq!(
        tickets.map(turned),
        [true, false],
        "one token under its limit: one request goes"
    );
    assert_eq!(engine.turn(tickets[0]).await, Turn::Now);
    let placed = place(Some(tickets[0])).expect("its size plays no part");
    drop(placed);
    task.abort();
}

#[test]
fn sixteen_arrivals_at_once_on_eight_workers_with_room_all_pass() {
    let (engine, _members) = roomy(8, 1);
    let (passed, out) = arrived_at_once(engine, 16, || stood(engine).1);
    assert_eq!(passed, [true; 16], "every arrival passes");
    assert_eq!(out, 0, "no arrival's turn is out");
    assert_eq!(counted(engine, AdmissionResult::Passed), 17);
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket");
}

#[test]
fn a_queue_of_one_ticket_refuses_no_arrival_while_a_worker_has_room() {
    let (engine, members) = roomy(1, 2);
    let (passed, ()) = arrived_at_once(engine, 4, || ());
    assert_eq!(passed, [true; 4], "nobody waits, and nobody is refused");
    for _ in 0..2 {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        let mut placed = engine.place(&request).expect("a worker has room");
        placed.sent(Side::Single);
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 7);
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket");
}

#[tokio::test(start_paused = true)]
async fn an_arrival_waits_while_a_turn_is_out_for_the_one_worker_with_room() {
    let queues = json!([
        { "priority": -100, "size": 8, "timeout_ms": 1000 },
        { "priority": -1, "size": 8, "timeout_ms": 1000 },
    ]);
    let load_limits = single(&[limit(8, &["load.queued", "sent.requests"])]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating_queued(&[8, 8]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no worker has room beyond the turns out: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    let (first, second) = (waits(place(-100, None)), waits(place(-100, None)));

    feed.publish(&stating_queued(&[0, 8]));
    settle().await;
    assert_eq!(
        [first, second].map(turned),
        [true, false],
        "one worker has room: one request goes"
    );
    assert_eq!(stood(engine).1, 1, "its turn is out");
    let arrival = waits(place(-50, None));
    assert_eq!(
        [second, arrival].map(turned),
        [false, false],
        "the turn that is out keeps the worker"
    );

    assert_eq!(engine.turn(first).await, Turn::Now);
    let mut placed = place(-100, Some(first)).expect("its turn came");
    assert!(
        Arc::ptr_eq(&placed.worker, &list[0]),
        "the worker that has room"
    );
    placed.sent(Side::Single);
    assert_eq!(
        [arrival, second].map(turned),
        [true, false],
        "the next turn is the higher priority's"
    );
    assert_eq!(engine.turn(arrival).await, Turn::Now);
    let mut placed = place(-50, Some(arrival)).expect("its turn came");
    placed.sent(Side::Single);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn an_own_count_still_holds_beside_a_report_limit() {
    let engine = engine_of(single(&[
        limit(1, &["sent.requests"]),
        limit(3, &["load.queued"]),
    ]));
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    drop(place(None).expect("the worker is counted from here"));
    let (_feed, channel) = monitor(&stating_queued(&[3]));
    engine.reported(&channel.borrow(), tokio::time::Instant::now().into_std());
    let placed = place(None).expect("the count of sends has room");
    assert_eq!(held(engine), (vec![1.0, 3.0], 1));
    let ticket = match place(None).map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the worker holds a part at its limit: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    assert!(!turned(ticket), "the part stands on the worker");
    drop(placed);
    assert!(turned(ticket), "the release is the call that wakes it");
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let next = place(Some(ticket)).expect("no new report is needed");
    assert_eq!(held(engine), (vec![1.0, 3.0], 1));
    drop(next);
}

#[tokio::test(start_paused = true)]
async fn a_decision_expires_only_the_older_signal_between_sweeps() {
    let load_limits = single(&[limit(3, &["load.queued", "signal.held", "sent.requests"])]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 2_000 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let mut loads = stating_queued(&[1, 2]);
    let start = tokio::time::Instant::now().into_std();
    let held_value = || NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    };
    for report in loads.values_mut() {
        report.loads[0].values = vec![held_value()];
    }
    loads.get_mut(&url(1)).expect("second worker").sampled_at =
        Some(start + Duration::from_secs(1));
    let (_feed, channel) = monitor(&loads);
    let request = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    let end = start + Duration::from_secs(2);
    let decide = |at| {
        let answer = engine.decide_at(&request, || at).expect("a decision");
        let (outcome, _) = answer.whole().expect("a decision over the pool");
        let pick = outcome.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    assert_eq!([decide(end), decide(end)], [1, 0]);
    assert_eq!(held(engine).0, [3.0]);
    let past = end + Duration::from_micros(1);
    assert_eq!([decide(past), decide(past)], [1, 1]);
    assert_eq!(held(engine).0, [2.0]);
}

#[tokio::test(start_paused = true)]
async fn all_vetoed_worker_veto_lift_records_overload_fallback_telemetry() {
    use std::cell::Cell;

    use crate::engine::{decision::LiftedVeto, records::worker_id};

    let make_engine = |load_limits: Value| {
        let mut doc = holding(stock("round_robin"), 1, load_limits, 8);
        doc.admissions
            .get_mut("batch")
            .and_then(|a| a.scheduler.as_mut())
            .expect("scheduler")
            .queues[0]
            .timeout_ms = Some(60_000);
        hosted(&doc)
    };

    let engine = make_engine(single(&[limit(4, &["load.running", "sent.requests"])]));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let (_feed, channel) = monitor(&stating_queued_and_running(&[(0, 0)]));
    engine.set_loads(channel.clone());
    let task = spawned(engine.run()).await;
    let place = || {
        let lifted = Cell::new(LiftedVeto::None);
        let mut req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        req.lifted_veto_kept = Some(&lifted);
        let worker = engine.place(&req).map(|p| Arc::clone(&p.worker));
        (worker, req.lifted_veto())
    };

    let (worker, lifted) = place();
    worker.expect("unvetoed single worker places");
    assert_eq!(lifted, LiftedVeto::None);

    assert!(list[0].set_overloaded(true));
    let (worker, lifted) = place();
    let worker = worker.expect("single vetoed worker under ceiling places");
    assert!(Arc::ptr_eq(&worker, &list[0]));
    assert_eq!(lifted, LiftedVeto::Overload);

    let ask = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    let decided = engine
        .decide_at(&ask, || tokio::time::Instant::now().into_std())
        .expect("decision");
    let (outcome, _) = decided.whole().expect("whole decision");
    assert_eq!(outcome.decision.trace().lifted, LiftedVeto::Overload);
    task.abort();

    let two_engine = make_engine(single(&[limit(4, &["load.running", "sent.requests"])]));
    let two = pool(2);
    let two_members = PublishedList::new(Arc::clone(&two));
    let (_feed2, channel2) = monitor(&stating_queued_and_running(&[(0, 0), (0, 4)]));
    two_engine.set_loads(channel2);
    let task2 = spawned(two_engine.run()).await;
    let place2 = || {
        let lifted = Cell::new(LiftedVeto::None);
        let mut req = request(-100, 0, None, WorkerLists::Single(two_members.lent()));
        req.lifted_veto_kept = Some(&lifted);
        let worker = two_engine.place(&req).map(|p| Arc::clone(&p.worker));
        (worker, req.lifted_veto())
    };
    place2().0.expect("prime");
    assert!(two[0].set_overloaded(true));
    assert!(two[1].set_overloaded(true));
    for _ in 0..4 {
        let (worker, lifted) = place2();
        let worker = worker.expect("all-vetoed pool places on worker 0");
        assert!(Arc::ptr_eq(&worker, &two[0]));
        assert_eq!(lifted, LiftedVeto::Overload);
    }

    assert!(two[0].set_overloaded(false));
    let (worker, lifted) = place2();
    let worker = worker.expect("recovered worker 0 places without fallback");
    assert!(Arc::ptr_eq(&worker, &two[0]));
    assert_eq!(lifted, LiftedVeto::None);

    let full_engine = make_engine(single(&[limit(4, &["load.running", "sent.requests"])]));
    let full = pool(2);
    let full_members = PublishedList::new(Arc::clone(&full));
    let (_feed3, channel3) = monitor(&stating_queued_and_running(&[(0, 4), (0, 4)]));
    full_engine.set_loads(channel3);
    let task3 = spawned(full_engine.run()).await;
    let lifted = Cell::new(LiftedVeto::None);
    let mut held_req = request(-100, 0, None, WorkerLists::Single(full_members.lent()));
    held_req.lifted_veto_kept = Some(&lifted);
    assert!(full[0].set_overloaded(true));
    assert!(full[1].set_overloaded(true));
    let held_res = full_engine.place(&held_req);
    assert!(matches!(held_res, Err(Unplaced::Held(_))));
    assert_eq!(held_req.lifted_veto(), LiftedVeto::None);
    task3.abort();
    task2.abort();

    let alt_engine = make_engine(single(&[limit(4, &["load.running", "sent.requests"])]));
    let alt = pool(2);
    assert!(alt[0].set_overloaded(true));
    assert!(alt[1].set_overloaded(true));
    let alt_members = PublishedList::new(Arc::clone(&alt));
    let (_feed4, channel4) = monitor(&stating_queued_and_running(&[(0, 0), (0, 0)]));
    alt_engine.set_loads(channel4);
    let task4 = spawned(alt_engine.run()).await;
    let lifted = Cell::new(LiftedVeto::None);
    let mut req = request(-100, 0, None, WorkerLists::Single(alt_members.lent()));
    req.lifted_veto_kept = Some(&lifted);
    let first_id = worker_id(&*alt_engine.place(&req).expect("first").worker);
    let alt_lifted = Cell::new(LiftedVeto::None);
    let reject = |w: &dyn Worker| worker_id(w) != first_id;
    let mut alt_req = request(-100, 0, None, WorkerLists::Single(alt_members.lent()));
    alt_req.admits = Some(&reject);
    alt_req.lifted_veto_kept = Some(&alt_lifted);
    let placed = alt_engine.place(&alt_req).expect("alternate places");
    assert_ne!(worker_id(&*placed.worker), first_id);
    assert_eq!(alt_req.lifted_veto(), LiftedVeto::Overload);

    assert!(alt[0].set_overloaded(false));
    let mixed_lifted = Cell::new(LiftedVeto::None);
    let zero_id = worker_id(&*alt[0]);
    let reject_zero = |w: &dyn Worker| worker_id(w) != zero_id;
    let mut mixed_req = request(-100, 0, None, WorkerLists::Single(alt_members.lent()));
    mixed_req.admits = Some(&reject_zero);
    mixed_req.lifted_veto_kept = Some(&mixed_lifted);
    let mixed_placed = alt_engine
        .place(&mixed_req)
        .expect("mixed alternate places");
    assert!(Arc::ptr_eq(&mixed_placed.worker, &alt[1]));
    assert_eq!(mixed_req.lifted_veto(), LiftedVeto::None);
    task4.abort();
}

#[test]
fn all_vetoed_load_limit_respects_shed_and_negative_mixed_pool() {
    use std::cell::Cell;

    use smg_worker::runtime::PoolRoutingSummary;

    use crate::{
        document::{PolicySettings, RoutingSettings},
        engine::decision::{LiftedVeto, ShedReason},
    };

    for shed in [false, true] {
        let mut doc = stock("round_robin");
        doc.generation = 1;
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": single(&[limit(1, &["sent.requests"])])
        }))
        .expect("unscheduled admission");
        doc.admissions.insert("batch".to_owned(), admission);
        doc.bindings[0].admission = Some("batch".to_owned());
        doc.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = shed;
        let engine = hosted(&doc);
        let list = pool(2);
        let members =
            PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
        let lifted = Cell::new(LiftedVeto::None);
        let place = || {
            lifted.set(LiftedVeto::None);
            let mut req = request(0, 0, None, WorkerLists::Single(members.lent()));
            req.lifted_veto_kept = Some(&lifted);
            let res = engine.place(&req);
            (res, req.lifted_veto())
        };

        assert!(list[0].set_overloaded(true));
        let (mixed, lifted) = place();
        drop(mixed.expect("non-overloaded peer keeps pool open"));
        assert_eq!(lifted, LiftedVeto::None);

        assert!(list[1].set_overloaded(true));
        let (first, lifted) = place();
        let mut first = first.expect("under load limit admits worker");
        first.sent(Side::Single);
        assert_eq!(
            lifted,
            if shed {
                LiftedVeto::None
            } else {
                LiftedVeto::Overload
            }
        );
        let (second, _) = place();
        let mut second = second.expect("second worker still under load limit");
        second.sent(Side::Single);
        let (full, full_lifted) = place();
        if shed {
            assert!(matches!(
                full,
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ));
            assert_eq!(full_lifted, LiftedVeto::None);
        } else {
            drop(full.expect("steering falls back once all workers hit load limit"));
            assert_eq!(full_lifted, LiftedVeto::Overload);
        }
        drop((first, second));
    }

    for shed in [false, true] {
        let settings = RoutingSettings {
            policy: PolicySettings::of_label("power_of_two").expect("policy"),
            worker_overload_stated: (true, true),
            worker_overload_shed: shed,
            ..RoutingSettings::default()
        };
        let mut doc = settings.policy_document().expect("doc");
        doc.generation = 1;
        let engine = hosted(&doc);
        let list = pool(4);
        let members =
            PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
        let place = || {
            let lifted = Cell::new(LiftedVeto::None);
            let mut req = request(0, 0, None, WorkerLists::Single(members.lent()));
            req.lifted_veto_kept = Some(&lifted);
            let res = engine.place(&req).map(|p| Arc::clone(&p.worker));
            (res, req.lifted_veto())
        };

        for worker in &list[..3] {
            assert!(worker.set_overloaded(true));
        }
        let (mixed, lifted) = place();
        mixed.expect("one unvetoed worker keeps drawn pool open");
        assert_eq!(lifted, LiftedVeto::None);

        assert!(list[3].set_overloaded(true));
        let (all, lifted) = place();
        all.expect("under report limits admits worker");
        assert_eq!(
            lifted,
            if shed {
                LiftedVeto::None
            } else {
                LiftedVeto::Overload
            }
        );
        let at = Instant::now();
        let over_reports: Reports = (0..4)
            .map(|i| {
                let mut report = one_rank_load_reqs_only(100, 0.0, 0.0);
                report.sampled_at = Some(at);
                (url(i), report)
            })
            .collect();
        let loads = LoadSnapshot::from_loads_for_test(over_reports.into_iter().collect());
        engine.reported(&loads, at);
        let (over, over_lifted) = place();
        if shed {
            assert!(matches!(
                over,
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ));
            assert_eq!(over_lifted, LiftedVeto::None);
        } else {
            over.expect("drawn steering falls back when all workers exceed report limit");
            assert_eq!(over_lifted, LiftedVeto::Overload);
        }
    }

    for shed in [false, true] {
        let load_limits = json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let mut presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        presets.generation = 1;
        let admission: Admission =
            serde_json::from_value(json!({ "load_limits": load_limits })).expect("pair admission");
        presets.admissions.insert("batch".to_owned(), admission);
        presets.bindings[0].admission = Some("batch".to_owned());
        presets.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = shed;
        let engine = hosted(&presets);
        let sides = Sides::two();
        let lifted = Cell::new(LiftedVeto::None);
        let place = || {
            lifted.set(LiftedVeto::None);
            let mut req = sides.request(false);
            req.lifted_veto_kept = Some(&lifted);
            let res = engine.place(&req);
            (res, req.lifted_veto())
        };

        assert!(sides.published[1].workers()[0].set_overloaded(true));
        let (mixed, lifted) = place();
        drop(mixed.expect("unvetoed decode peer keeps pair open"));
        assert_eq!(lifted, LiftedVeto::None);

        assert!(sides.published[1].workers()[1].set_overloaded(true));
        let (first, lifted) = place();
        let mut first = first.expect("under decode load limit admits pair");
        first.sent(Side::Prefill);
        first.sent(Side::Decode);
        assert_eq!(
            lifted,
            if shed {
                LiftedVeto::None
            } else {
                LiftedVeto::Overload
            }
        );
        let (second, _) = place();
        let mut second = second.expect("second decode still under limit");
        second.sent(Side::Prefill);
        second.sent(Side::Decode);
        let (full, full_lifted) = place();
        if shed {
            assert!(matches!(
                full,
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ));
            assert_eq!(full_lifted, LiftedVeto::None);
        } else {
            drop(full.expect("all-vetoed decode side falls back once full"));
            assert_eq!(full_lifted, LiftedVeto::Overload);
        }
        drop((first, second));
    }
}
