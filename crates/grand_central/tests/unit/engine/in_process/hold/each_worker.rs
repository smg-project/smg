use std::{
    collections::HashMap,
    sync::atomic::{AtomicUsize, Ordering::SeqCst},
    time::Duration,
};

use smg_worker::{
    load::state::one_rank_load_reqs_only,
    model_card::ModelCard,
    worker::{ConnectionMode, NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::engine::{
    framework::admission::at_the_put_out_look,
    in_process::task::tests::{asks, monitor, publish_reports, settle, spawned},
};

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

fn signal_report(val: f64, at: Instant) -> WorkerLoadResponse {
    let mut r = one_rank_load_reqs_only(0, 0.0, 0.0);
    r.sampled_at = Some(at);
    r.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: val,
        age_ms: None,
    }];
    r
}

fn placement_signal_doc(max_age_ms: u32) -> PolicySpec {
    let load_limits = single(&[limit(5, &["signal.held"])]);
    let mut doc = holding(stock("round_robin"), 1, load_limits, 8);
    doc.admissions.get_mut("batch").expect("batch").scheduler = None;
    let sig = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": max_age_ms }))
        .expect("signal");
    doc.signals.insert("held".to_owned(), sig);
    doc
}

fn count_restates(run: impl FnOnce()) -> usize {
    let n = Arc::new(AtomicUsize::new(0));
    let hit = Arc::clone(&n);
    at_the_put_out_look(move || {
        hit.fetch_add(1, SeqCst);
    });
    run();
    at_the_put_out_look(|| {});
    n.load(SeqCst)
}

#[tokio::test(start_paused = true)]
async fn placement_only_signal_expiry_does_not_restate_on_request_path() {
    let engine = hosted(&placement_signal_doc(50));
    let members = PublishedList::new(pool(16));
    let start = tokio::time::Instant::now().into_std();
    let fresh_at = start + Duration::from_millis(30);
    let mut loads: Reports = (0..15)
        .map(|i| (url(i), signal_report(1.0, start)))
        .collect();
    loads.insert(url(15), signal_report(1.0, fresh_at));
    let (_feed, channel) = monitor(&loads);
    let req = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    let decide = |at| {
        let answer = engine.decide_at(&req, || at).expect("decision");
        let (outcome, _) = answer.whole().expect("whole");
        let pick = outcome.decision.pick().expect("pick");
        pick.targets.first().expect("target").position
    };
    let _ = decide(start);
    let past = start + Duration::from_millis(60);
    let restates = count_restates(|| {
        for _ in 0..8 {
            assert_eq!(decide(past), 15, "only the one fresh worker is eligible");
        }
    });
    assert_eq!(restates, 0, "request path must not restate expired workers");
}

#[tokio::test(start_paused = true)]
async fn load_only_and_local_queue_with_placement_signal_skip_request_path_refresh() {
    let mut doc = placement_signal_doc(50);
    let local_and_signal = serde_json::from_value(json!({
        "load_limits": single(&[
            limit(4, &["sent.requests"]),
            limit(5, &["signal.held"]),
        ]),
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("admission");
    doc.admissions.insert("mixed".to_owned(), local_and_signal);
    let mut b_mixed = doc.bindings[0].clone();
    "model-b".clone_into(&mut b_mixed.matcher.model);
    b_mixed.admission = Some("mixed".to_owned());
    doc.bindings.insert(0, b_mixed);
    let engine = hosted(&doc);

    let list_a = PublishedList::new(pool(4));
    let list_b_raw: Arc<[Arc<dyn Worker>]> = (4..6)
        .map(|i| ready_worker(&url(i), "model-b") as Arc<dyn Worker>)
        .collect();
    let list_b = PublishedList::new(list_b_raw);
    let start = tokio::time::Instant::now().into_std();
    let fresh_at = start + Duration::from_millis(30);
    let mut loads: Reports = (0..4)
        .map(|i| (url(i), signal_report(1.0, start)))
        .collect();
    loads.insert(url(4), signal_report(1.0, start));
    loads.insert(url(5), signal_report(1.0, fresh_at));
    let (_feed, channel) = monitor(&loads);
    let snap = Some(Arc::clone(&channel.borrow()));

    let req_a = asks(1, &list_a, snap.clone());
    let _ = engine.decide_at(&req_a, || start).expect("staffs model A");
    let mut req_b = asks(1, &list_b, snap);
    req_b.request.facts.model = "model-b";
    req_b.request.facts.priority = -100;
    let _ = engine.decide_at(&req_b, || start).expect("staffs model B");

    let past = start + Duration::from_millis(60);
    let restates = count_restates(|| {
        let out = engine
            .decide_at(&req_b, || past)
            .expect("model B decides")
            .whole()
            .expect("whole");
        let pick = out.0.decision.pick().expect("fresh worker admits");
        assert_eq!(pick.targets.first().expect("target").position, 1);
    });
    assert_eq!(restates, 0, "non-expiring queue room skips request refresh");
}

#[tokio::test(start_paused = true)]
async fn upkeep_expires_fleet_in_batches_driven_by_earliest_bound() {
    let engine = hosted(&placement_signal_doc(50));
    let members = PublishedList::new(pool(130));
    let start = tokio::time::Instant::now().into_std();
    let loads: Reports = (0..130)
        .map(|i| (url(i), signal_report(1.0, start)))
        .collect();
    let (_feed, channel) = monitor(&loads);
    let snap = Arc::clone(&channel.borrow());
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let req = asks(1, &members, Some(snap));
    let _ = engine
        .decide_at(&req, || start)
        .expect("staffs all 130 workers");
    settle().await;
    assert_eq!(held(engine).0, [130.0]);

    tokio::time::advance(Duration::from_millis(60)).await;
    settle().await;
    assert_eq!(
        held(engine).0,
        [0.0],
        "upkeep must drain all 130 expired workers before the 100 ms recheck tick"
    );
    task.abort();
}

#[cfg(feature = "follower")]
#[tokio::test(start_paused = true)]
async fn hear_no_report_needs_reports_fleet_skips_request_path_refresh() {
    let engine = engine_of(single(&[limit(4, &["load.queued", "sent.requests"])]));
    let members = PublishedList::new(pool(8));
    let start = tokio::time::Instant::now().into_std();
    let (_feed, channel) = monitor(&stating_queued(&[4; 8]));
    engine.reported(&channel.borrow(), start);
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    assert!(matches!(engine.place(&req), Err(Unplaced::Held(_))));

    engine.asks_a_controller();
    let restates = count_restates(|| {
        drop(
            engine
                .place(&req)
                .expect("bypasses reports without restating"),
        );
    });
    assert_eq!(
        restates, 0,
        "hear_no_report must not restate on request path"
    );
}

#[cfg(feature = "follower")]
#[tokio::test(start_paused = true)]
async fn hear_no_report_publishes_local_only_capacity_before_first_refresh_batch() {
    let engine = engine_of(single(&[
        limit(2, &["sent.requests"]),
        limit(4, &["load.queued", "sent.requests"]),
    ]));
    let members = PublishedList::new(pool(1));
    let start = tokio::time::Instant::now().into_std();
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&req).expect("staffs worker"));
    let (_feed, channel) = monitor(&stating_queued(&[4]));
    engine.reported(&channel.borrow(), start);

    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("mixed rule must close the pool before controller handoff");
    };
    engine.asks_a_controller();
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, 1),
        "handoff must reopen local-only capacity and wake held ticket without upkeep"
    );
    let turn_req = request(-100, 0, Some(ticket), WorkerLists::Single(members.lent()));
    let _placed = engine.place(&turn_req).expect("admitted on local limit");
}

#[cfg(feature = "follower")]
#[tokio::test(start_paused = true)]
async fn hear_no_report_recomputes_running_window_before_reopening_queue() {
    let limits = json!({
        "single": [
            { "limit": "load.max_running", "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 100 },
            limit(4, &["load.queued", "sent.requests"]),
        ]
    });
    let engine = engine_of(limits);
    let worker = Arc::new(
        <BasicWorkerBuilder>::new(url(0))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .label("max_running_requests", "1")
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker as Arc<dyn Worker>]);
    let members = PublishedList::new(list);
    let start = tokio::time::Instant::now().into_std();
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&req).expect("staffs worker"));

    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(start);
    report.loads[0].max_running_requests = 8;
    let (feed, ch) = monitor(&HashMap::from([(url(0), report.clone())]));
    engine.reported(&ch.borrow(), start);
    let first = engine.place(&req).expect("first send under window 8");

    report.loads[0].num_waiting_reqs = 4;
    report.sampled_at = Some(start + Duration::from_millis(10));
    feed.publish(&HashMap::from([(url(0), report)]));
    engine.reported(&ch.borrow(), start + Duration::from_millis(10));
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("mixed rule must hold arrival before handoff");
    };

    engine.asks_a_controller();
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, 1),
        "controller handoff must not wake ticket against stale reported window 8"
    );
    assert!(
        matches!(engine.place(&req), Err(Unplaced::Held(_))),
        "controller handoff must revert running window from reported 8 to registration 1"
    );
    drop(first);
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, 1),
        "releasing the single send must wake the waiting ticket"
    );
    let turn_req = request(-100, 0, Some(ticket), WorkerLists::Single(members.lent()));
    drop(
        engine
            .place(&turn_req)
            .expect("reopens once the single send completes"),
    );
}

#[tokio::test(start_paused = true)]
async fn expire_next_backs_off_on_repeating_unwind() {
    let engine = hosted(&placement_signal_doc(50));
    let members = PublishedList::new(pool(1));
    let start = tokio::time::Instant::now().into_std();
    let loads = HashMap::from([(url(0), signal_report(1.0, start))]);
    let (_feed, ch) = monitor(&loads);
    let req = asks(1, &members, Some(Arc::clone(&ch.borrow())));
    let _ = engine.decide_at(&req, || start).expect("staffs worker");

    let calls = Arc::new(AtomicUsize::new(0));
    let rearm = |calls: Arc<AtomicUsize>| {
        fn arm(calls: Arc<AtomicUsize>) {
            let next = Arc::clone(&calls);
            at_the_put_out_look(move || {
                if calls.fetch_add(1, SeqCst) < 5 {
                    arm(next);
                    std::panic::resume_unwind(Box::new("planted unwind"));
                }
            });
        }
        arm(calls);
    };
    rearm(Arc::clone(&calls));

    let driver = spawned(async move {
        let mut backoff = None;
        loop {
            engine.expire_next(&mut backoff).await;
        }
    })
    .await;
    tokio::time::advance(Duration::from_millis(60)).await;
    settle().await;
    assert_eq!(
        calls.load(SeqCst),
        1,
        "repeating unwind must back off instead of spinning"
    );
    tokio::time::advance(Duration::from_millis(50)).await;
    settle().await;
    assert_eq!(calls.load(SeqCst), 1, "still inside 100 ms RECHECK backoff");
    tokio::time::advance(Duration::from_millis(60)).await;
    settle().await;
    assert_eq!(calls.load(SeqCst), 2, "retries once RECHECK backoff ends");
    driver.abort();
    at_the_put_out_look(|| {});
}
