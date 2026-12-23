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
async fn an_overload_vetoed_worker_holds_requests_and_clearing_the_veto_wakes_them() {
    let engine = engine_of(single(&[limit(4, &["load.running", "sent.requests"])]));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating_queued_and_running(&[(0, 0), (0, 4)]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let read_limit = || {
        let mut out = None;
        engine.admission_load_limits(|l| out = Some((l.used, l.ceiling, l.workers)));
        out.expect("one load limit")
    };

    drop(place(None).expect("worker 0 has room initially"));
    assert_eq!(read_limit(), (4.0, 8.0, 2));

    assert!(list[0].set_overloaded(true));
    engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(1));
    assert_eq!(read_limit(), (4.0, 4.0, 1));

    let ticket = match place(None).map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => {
            panic!("overload-vetoed worker must not pass a request onto full worker 1: {other:?}")
        }
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    assert!(!turned(ticket));

    assert!(list[0].set_overloaded(false));
    engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(2));
    assert_eq!(read_limit(), (4.0, 8.0, 2));
    assert!(
        turned(ticket),
        "clearing overload veto on upkeep wakes the held ticket"
    );
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(Some(ticket)).expect("turn places on recovered worker 0");
    assert!(Arc::ptr_eq(&placed.worker, &list[0]));
    drop(placed);

    assert!(list[0].set_overloaded(true));
    feed.publish(&stating_queued_and_running(&[(0, 0), (0, 4)]));
    settle().await;
    assert_eq!(read_limit(), (4.0, 4.0, 1));
    let ticket2 = match place(None).map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("overload veto seen via publication must hold request: {other:?}"),
    };
    assert!(!turned(ticket2));

    assert!(list[0].set_overloaded(false));
    feed.publish(&stating_queued_and_running(&[(0, 0), (0, 4)]));
    settle().await;
    assert_eq!(read_limit(), (4.0, 8.0, 2));
    assert!(
        turned(ticket2),
        "clearing overload veto via publication wakes the held ticket"
    );
    assert_eq!(engine.turn(ticket2).await, Turn::Now);
    drop(place(Some(ticket2)).expect("second turn places on worker 0"));
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn overload_veto_agrees_with_selection_for_partial_and_all_vetoed_pools() {
    let engine = engine_of(single(&[limit(4, &["load.running", "sent.requests"])]));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating_queued_and_running(&[(0, 0), (0, 0)]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let read_limit = || {
        let mut out = None;
        engine.admission_load_limits(|l| out = Some((l.used, l.ceiling, l.workers)));
        out.expect("one load limit")
    };

    drop(place(None).expect("initial placement"));
    assert_eq!(read_limit(), (0.0, 8.0, 2));

    assert!(list[0].set_overloaded(true));
    engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(1));
    assert_eq!(read_limit(), (0.0, 4.0, 1));
    for _ in 0..4 {
        let placed = place(None).expect("unvetoed worker 1 has room");
        assert!(
            Arc::ptr_eq(&placed.worker, &list[1]),
            "selection must skip overload-vetoed worker 0 even while under its load limit"
        );
        drop(placed);
    }

    assert!(list[1].set_overloaded(true));
    engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(2));
    assert_eq!(
        read_limit(),
        (0.0, 8.0, 2),
        "all-vetoed pool counts all ready workers again"
    );
    drop(place(None).expect("all-vetoed pool under limit lifts veto instead of holding"));

    assert!(list[1].set_overloaded(false));
    feed.publish(&stating_queued_and_running(&[(0, 0), (0, 4)]));
    settle().await;
    assert_eq!(read_limit(), (4.0, 4.0, 1));
    let ticket = match place(None).map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("partial veto with full unvetoed worker must hold: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
    assert!(!turned(ticket));

    assert!(list[1].set_overloaded(true));
    engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(3));
    assert_eq!(read_limit(), (4.0, 8.0, 2));
    assert!(
        turned(ticket),
        "transitioning to all-vetoed reopens room and wakes held ticket"
    );
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed =
        place(Some(ticket)).expect("woken ticket places when all-vetoed pool counts again");
    assert!(
        Arc::ptr_eq(&placed.worker, &list[0]),
        "woken ticket in all-vetoed pool must land on worker 0 under its limit, not full worker 1"
    );
    drop(placed);
    for _ in 0..4 {
        let placed = place(None).expect("all-vetoed pool with worker 0 under limit must place");
        assert!(
            Arc::ptr_eq(&placed.worker, &list[0]),
            "all-vetoed selection must place on worker 0 under its limit, not full worker 1"
        );
        drop(placed);
    }
    task.abort();

    let mut shed_spec = holding(
        stock("round_robin"),
        1,
        single(&[limit(4, &["load.running", "sent.requests"])]),
        8,
    );
    shed_spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let shed_engine = hosted(&shed_spec);
    let shed_list = pool(2);
    let shed_members = PublishedList::new(Arc::clone(&shed_list));
    let (shed_feed, shed_channel) = monitor(&stating_queued_and_running(&[(0, 0), (0, 4)]));
    shed_engine.set_loads(shed_channel);
    let shed_task = spawned(shed_engine.run()).await;
    let shed_place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(shed_members.lent()));
        shed_engine.place(&request)
    };
    drop(shed_place(-100).expect("initial placement before all-vetoed"));
    assert!(shed_list[0].set_overloaded(true));
    assert!(shed_list[1].set_overloaded(true));
    shed_engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(1));
    for _ in 0..4 {
        let placed = shed_place(-100)
            .expect("all-vetoed pool with worker 0 under its limit must place rather than shed");
        assert!(
            Arc::ptr_eq(&placed.worker, &shed_list[0]),
            "shed_when_all_vetoed pool must place on worker 0 under its limit"
        );
        drop(placed);
    }
    shed_feed.publish(&stating_queued_and_running(&[(0, 4), (0, 4)]));
    settle().await;
    match shed_place(-100).map(|_| ()) {
        Err(Unplaced::Held(_)) => {}
        other => panic!("held band with every worker over its limit must hold: {other:?}"),
    }
    match shed_place(0).map(|_| ()) {
        Err(Unplaced::Shed { .. }) => {}
        other => panic!(
            "shed_when_all_vetoed must shed once every worker is also over its limit: {other:?}"
        ),
    }
    shed_task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_partially_counted_joining_worker_keeps_all_vetoed_routing_under_limits() {
    let held_value = || NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    };
    let report = |running: i32, with_signal: bool| {
        let mut r = one_rank_load_reqs_only(0, 0.0, 0.0);
        r.loads[0].num_running_reqs = running;
        r.sampled_at = Some(tokio::time::Instant::now().into_std());
        if with_signal {
            r.loads[0].values = vec![held_value()];
        }
        r
    };
    for shed in [false, true] {
        let load_limits = single(&[
            limit(4, &["load.running", "sent.requests"]),
            limit(4, &["signal.held"]),
        ]);
        let mut document = holding(stock("round_robin"), 1, load_limits, 8);
        let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 60_000 }))
            .expect("valid signal");
        document.signals.insert("held".to_owned(), signal);
        if shed {
            document.bindings[0]
                .overload
                .get_or_insert_default()
                .shed_when_all_vetoed = true;
        }
        let engine = hosted(&document);
        let initial = pool(2);
        assert!(initial[0].set_overloaded(true));
        assert!(initial[1].set_overloaded(true));
        let members = PublishedList::new(Arc::clone(&initial));
        let mut loads = Reports::new();
        loads.insert(url(0), report(0, true));
        loads.insert(url(1), report(4, true));
        let (feed, channel) = monitor(&loads);
        engine.set_loads(channel);
        let task = spawned(engine.run()).await;
        let place = |list: &PublishedList| {
            let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
            engine.place(&req).map(|p| Arc::clone(&p.worker))
        };

        let worker = place(&members).expect("all-vetoed pool places on worker 0 under limit");
        assert!(Arc::ptr_eq(&worker, &initial[0]));

        let joined: Arc<[Arc<dyn Worker>]> = Arc::from([
            Arc::clone(&initial[0]),
            Arc::clone(&initial[1]),
            ready_worker(&url(2), MODEL),
        ]);
        let joined_members = PublishedList::new(Arc::clone(&joined));
        loads.insert(url(2), report(0, false));
        feed.publish(&loads);
        settle().await;

        for _ in 0..4 {
            let worker = place(&joined_members)
                .expect("partially counted join must keep routing to worker 0");
            assert!(
                Arc::ptr_eq(&worker, &joined[0]),
                "must stay on worker 0 under limit rather than lifting onto full worker 1 (shed={shed})"
            );
        }

        loads.insert(url(2), report(0, true));
        feed.publish(&loads);
        settle().await;
        let worker = place(&joined_members).expect("fully counted joining worker takes traffic");
        assert!(Arc::ptr_eq(&worker, &joined[2]));
        task.abort();
    }
}

#[tokio::test]
async fn withdrawing_report_only_samples_preserves_controller_veto_in_placement() {
    use axum::{routing::get, Json, Router};
    use smg_worker::{
        load::{
            monitor::{LoadConsumer, OverloadWriter},
            state::LoadSnapshot,
        },
        test_support::{WorkerMonitor, WorkerRegistry},
    };
    use tokio::{net::TcpListener, task::JoinSet};

    struct ControllerVeto(Arc<WorkerRegistry>);
    impl OverloadWriter for ControllerVeto {
        fn version(&self) -> Option<(u64, u64)> {
            Some((1, 1))
        }
        fn write(&self, worker: &Arc<dyn Worker>, overloaded: bool, _: (u64, u64)) -> bool {
            self.0.set_worker_overloaded(worker, overloaded)
        }
    }
    impl LoadConsumer for ControllerVeto {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let mut servers = JoinSet::new();
    let mut workers = Vec::new();
    for _ in 0..2 {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let addr = format!("http://{}", listener.local_addr().expect("address"));
        let empty = get(|| async { Json(WorkerLoadResponse::default()) });
        let routes = Router::new().route("/v1/loads", empty);
        servers.spawn(async move { axum::serve(listener, routes).await });
        workers.push(ready_worker(&addr, MODEL));
    }
    assert!(workers[1].set_overloaded(true));
    let list: Arc<[Arc<dyn Worker>]> = workers.into();
    let members = PublishedList::new(Arc::clone(&list));

    let mut document = stock("round_robin");
    document.generation = 1;
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": single(&[limit(4, &["load.queued"])])
    }))
    .expect("report-only admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let engine = hosted(&document);
    let t0 = Instant::now();
    let initial = LoadSnapshot::from_loads_with_sources_for_test(
        list.iter()
            .map(|w| {
                let mut r = one_rank_load_reqs_only(0, 0.0, 0.0);
                r.sampled_at = Some(t0);
                (w.url().to_owned(), r)
            })
            .collect(),
        |addr| list.iter().find(|w| w.url() == addr).cloned(),
    );
    engine.reported(&initial, t0);
    let place = || {
        let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&req).expect("unvetoed worker A is routable")
    };
    for _ in 0..4 {
        let placed = place();
        assert!(Arc::ptr_eq(&placed.worker, &list[0]));
        drop(placed);
    }

    let registry = Arc::new(WorkerRegistry::new());
    for worker in list.iter() {
        registry.register(Arc::clone(worker)).expect("registered");
    }
    let mon = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(ControllerVeto(Arc::clone(&registry))),
        3600,
        false,
        false,
    ));
    let mut feed = mon.subscribe();
    mon.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if list
            .iter()
            .all(|w| snap.report_for(w).is_none() && snap.update_for(w).is_some())
        {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };
    assert!(list[1].is_overloaded());
    engine.reported(&withdrawn, t0 + Duration::from_millis(10));

    for _ in 0..4 {
        let placed = place();
        assert!(
            Arc::ptr_eq(&placed.worker, &list[0]),
            "withdrawn report-only pool must keep routing exclusively to unvetoed worker A"
        );
        drop(placed);
    }
    mon.stop().await;
}

#[tokio::test(start_paused = true)]
async fn all_vetoed_worker_veto_lift_records_overload_fallback_telemetry() {
    use std::cell::Cell;

    use crate::engine::decision::LiftedVeto;

    let engine = engine_of(single(&[limit(4, &["load.running", "sent.requests"])]));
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
    engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(1));

    let (worker, lifted) = place();
    let worker = worker.expect("single controller-vetoed worker under ceiling places");
    assert!(Arc::ptr_eq(&worker, &list[0]));
    assert_eq!(
        lifted,
        LiftedVeto::Overload,
        "accepted pick on controller-vetoed worker under ceiling must record overload fallback"
    );

    let ask = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    let decided = engine
        .decide_at(&ask, || tokio::time::Instant::now().into_std())
        .expect("decision");
    let (outcome, _) = decided.whole().expect("whole decision");
    assert_eq!(outcome.decision.trace().lifted, LiftedVeto::Overload);
    task.abort();

    let two_engine = engine_of(single(&[limit(4, &["load.running", "sent.requests"])]));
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
    two_engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(1));
    for _ in 0..4 {
        let (worker, lifted) = place2();
        let worker = worker.expect("all-vetoed two-worker pool places on worker 0");
        assert!(
            Arc::ptr_eq(&worker, &two[0]),
            "must still respect load-limit verdicts and skip full worker 1"
        );
        assert_eq!(lifted, LiftedVeto::Overload);
    }
    assert!(two[0].set_overloaded(false));
    two_engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(2));
    let (worker, lifted) = place2();
    let worker = worker.expect("recovered worker 0 places without fallback");
    assert!(Arc::ptr_eq(&worker, &two[0]));
    assert_eq!(lifted, LiftedVeto::None);

    assert!(two[0].set_overloaded(true));
    assert!(two[1].set_overloaded(false));
    two_engine.upkeep(tokio::time::Instant::now().into_std() + Duration::from_secs(3));
    let (held_res, held_lifted) = place2();
    assert!(matches!(held_res, Err(Unplaced::Held(_))));
    assert_eq!(held_lifted, LiftedVeto::None);
    task2.abort();
}

#[tokio::test(start_paused = true)]
async fn accepted_alternate_target_records_its_own_veto_lift_mark() {
    use std::cell::Cell;

    use crate::engine::{decision::LiftedVeto, records::worker_id, view::WorkerId};

    let mut document = stock("round_robin");
    document.generation = 1;
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": single(&[limit(4, &["load.queued"])])
    }))
    .expect("report-only admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let engine = hosted(&document);
    let list = pool(2);
    assert!(list[1].set_overloaded(true));
    let members = PublishedList::new(Arc::clone(&list));
    let mut loads = Reports::new();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(tokio::time::Instant::now().into_std());
    loads.insert(url(1), report);
    let (_feed, channel) = monitor(&loads);
    engine.set_loads(channel.clone());
    let task = spawned(engine.run()).await;
    let (id_a, id_b) = (worker_id(&*list[0]), worker_id(&*list[1]));

    let probe = || {
        let lifted = Cell::new(LiftedVeto::None);
        let mut req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        req.lifted_veto_kept = Some(&lifted);
        let placed = engine.place(&req).expect("places");
        (worker_id(&*placed.worker), req.lifted_veto())
    };
    let (first_id, first_lifted) = probe();
    assert_eq!(
        first_lifted,
        if first_id == id_b {
            LiftedVeto::Overload
        } else {
            LiftedVeto::None
        }
    );

    let place_alt = |reject_first: WorkerId| {
        let lifted = Cell::new(LiftedVeto::None);
        let calls = Cell::new(0_usize);
        let rule = |w: &dyn Worker| {
            let n = calls.get() + 1;
            calls.set(n);
            n <= 2 || worker_id(w) != reject_first
        };
        let mut req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        req.admits = Some(&rule);
        req.lifted_veto_kept = Some(&lifted);
        let placed = engine.place(&req).expect("alternate places");
        (worker_id(&*placed.worker), req.lifted_veto(), calls.get())
    };

    let next_first = if first_id == id_a { id_b } else { id_a };
    let (got1, lifted1, calls1) = place_alt(next_first);
    assert_eq!(got1, first_id, "must accept alternate target");
    assert_eq!(
        calls1, 4,
        "must reject target 0 and accept target 1 in walk"
    );
    assert_eq!(
        lifted1,
        if got1 == id_b {
            LiftedVeto::Overload
        } else {
            LiftedVeto::None
        },
        "accepted alternate must record its own lift mark (got={got1:?}, first={next_first:?})"
    );

    let (got2, lifted2, calls2) = place_alt(first_id);
    assert_eq!(got2, next_first, "must accept opposite alternate target");
    assert_eq!(
        calls2, 4,
        "must reject target 0 and accept target 1 in walk"
    );
    assert_eq!(
        lifted2,
        if got2 == id_b {
            LiftedVeto::Overload
        } else {
            LiftedVeto::None
        },
        "accepted alternate must record its own lift mark (got={got2:?}, first={first_id:?})"
    );
    task.abort();
}
