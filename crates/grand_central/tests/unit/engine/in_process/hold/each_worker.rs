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
    assert_eq!(held(engine).0, [3.0]);
    assert_eq!(engine.expire_batch(past), Some(false));
    assert_eq!(held(engine).0, [2.0]);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_decision_past_signal_expiry_does_not_restate_workers_under_admission_lock() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use crate::engine::framework::admission::at_the_put_out_look;

    let load_limits = single(&[limit(3, &["load.queued", "signal.held", "sent.requests"])]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 2_000 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(16));
    let mut loads = stating_queued(&[1; 16]);
    let start = tokio::time::Instant::now().into_std();
    for report in loads.values_mut() {
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
    }
    loads.get_mut(&url(15)).expect("last worker").sampled_at = Some(start + Duration::from_secs(1));
    let (_feed, channel) = monitor(&loads);
    let request = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    let decide = |at| {
        let answer = engine.decide_at(&request, || at).expect("a decision");
        let (outcome, _) = answer.whole().expect("a decision over the pool");
        let pick = outcome.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let _ = decide(start);

    let restates = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&restates);
    at_the_put_out_look(move || {
        counted.fetch_add(1, SeqCst);
    });
    let past = start + Duration::from_secs(2) + Duration::from_micros(1);
    let picked = [decide(past), decide(past), decide(past)];
    at_the_put_out_look(|| {});
    assert_eq!(picked, [15, 15, 15]);
    assert_eq!(
        restates.load(SeqCst),
        0,
        "a request past signal expiry must not restate expired workers under the admission lock"
    );

    let admitted = engine
        .standing_spec()
        .engine()
        .admitted()
        .expect("admission");
    admitted.hear_no_report();
    restates.store(0, SeqCst);
    let counted = Arc::clone(&restates);
    at_the_put_out_look(move || {
        counted.fetch_add(1, SeqCst);
    });
    let _ = decide(past + Duration::from_micros(1));
    at_the_put_out_look(|| {});
    assert_eq!(
        restates.load(SeqCst),
        0,
        "a request after hear_no_report must not restate the fleet under the admission lock"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn upkeep_expires_fleet_in_batches_driven_by_earliest_bound() {
    let load_limits = single(&[limit(3, &["load.queued", "signal.held", "sent.requests"])]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 50 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(130));
    let mut loads = stating_queued(&[1; 130]);
    for report in loads.values_mut() {
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
    }
    let (feed, channel) = monitor(&loads);
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let first = asks(1, &members, None);
    let at_start = tokio::time::Instant::now().into_std();
    assert!(engine.decide_at(&first, || at_start).is_ok());
    assert_eq!(held(engine).0, [130.0]);

    tokio::time::advance(Duration::from_millis(50) + Duration::from_micros(1)).await;
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        held(engine).0,
        [0.0],
        "upkeep must drain all 130 expired workers in batches ahead of the 100ms recheck tick"
    );
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("expired fleet must hold incoming requests once upkeep closes the room");
    };

    let fresh_at = Some(tokio::time::Instant::now().into_std());
    for report in loads.values_mut() {
        report.sampled_at = fresh_at;
    }
    feed.publish(&loads);
    settle().await;
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    task.abort();
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn expire_batch_requests_yield_on_caught_unwind() {
    use std::sync::atomic::Ordering::Acquire;

    use crate::engine::framework::admission::at_the_put_out_look;

    let load_limits = single(&[limit(3, &["load.queued", "signal.held", "sent.requests"])]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 50 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let mut loads = stating_queued(&[1, 1]);
    let start = tokio::time::Instant::now().into_std();
    for report in loads.values_mut() {
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
    }
    let (_feed, channel) = monitor(&loads);
    let req = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    assert!(engine.decide_at(&req, || start).is_ok());

    let admitted = engine
        .standing_spec()
        .engine()
        .admitted()
        .expect("admission");
    admitted.hear_no_report();
    assert_eq!(admitted.valid_through.load(Acquire), 0);

    at_the_put_out_look(|| panic!("planted expire_batch unwind"));
    let step = engine.expire_batch(start + Duration::from_millis(1));
    at_the_put_out_look(|| {});
    assert_eq!(
        step, None,
        "expire_batch must return None on a caught unwind so expire_next backs off instead of spinning"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn expired_fleet_holds_before_and_between_upkeep_batches() {
    let load_limits = single(&[limit(3, &["signal.held", "sent.requests"])]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 50 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let origin = Instant::now() - Duration::from_secs(10);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::with_origin(
        validated(&document),
        origin,
    )));
    let members = PublishedList::new(pool(65));
    let mut loads = stating_queued(&[0; 65]);
    for report in loads.values_mut() {
        report.sampled_at = Some(origin);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 1.0,
            age_ms: None,
        }];
    }
    let snapshot = LoadSnapshot::from_loads_for_test(loads.clone().into_iter().collect());
    let init = asks(1, &members, Some(snapshot));
    assert!(engine.decide_at(&init, || origin).is_ok());
    assert_eq!(held(engine).0, [65.0]);

    let expired = Instant::now();
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(t1)) = engine.place(&req) else {
        panic!("scheduled arrival before batch 1 must be held, not bypass or shed");
    };

    let _ = engine.expire_batch(expired);
    assert_eq!(held(engine).0, [1.0], "batch 1 leaves one expired worker");
    engine.tickets.reported(&*engine.in_force(), expired);
    assert!(
        !engine.tickets.turned_for(t1.id, MODEL, FIRST),
        "ticket must not wake on the un-restated expired worker between batches"
    );
    let Err(Unplaced::Held(t2)) = engine.place(&req) else {
        panic!("scheduled arrival between batches must be held, not bypass or shed");
    };

    let _ = engine.expire_batch(expired);
    assert_eq!(held(engine).0, [0.0], "batch 2 drains the 65th worker");

    let fresh_at = Instant::now();
    for report in loads.values_mut() {
        report.sampled_at = Some(fresh_at);
    }
    let fresh = LoadSnapshot::from_loads_for_test(loads.into_iter().collect());
    engine.reported(&fresh, fresh_at);
    assert_eq!(engine.turn(t1).await, Turn::Now);
    assert_eq!(engine.turn(t2).await, Turn::Now);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn hear_no_report_publishes_local_only_capacity_before_first_refresh_batch() {
    let load_limits = single(&[
        limit(3, &["load.queued", "sent.requests"]),
        limit(10, &["sent.requests"]),
    ]);
    let document = holding(stock("round_robin"), 1, load_limits, 8);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let loads = stating_queued(&[3, 3]);
    let start = tokio::time::Instant::now().into_std();
    let snapshot = LoadSnapshot::from_loads_for_test(loads.into_iter().collect());
    engine.reported(&snapshot, start);
    let init = asks(1, &members, None);
    assert!(engine.decide_at(&init, || start).is_ok());
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(t0)) = engine.place(&req) else {
        panic!("mixed report rule closes the pool before controller switch");
    };
    engine.given_up(t0.id);

    let admitted = engine
        .standing_spec()
        .engine()
        .admitted()
        .expect("admission");
    admitted.hear_no_report();
    assert!(
        engine.place(&req).is_ok(),
        "local-only capacity must pass an arrival before the first refresh batch"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn expire_next_backs_off_on_repeating_unwind() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    use crate::engine::framework::admission::at_the_put_out_look;

    fn arm(on: Arc<AtomicBool>) {
        at_the_put_out_look(move || {
            if on.load(SeqCst) {
                arm(Arc::clone(&on));
                panic!("repeating expire_next unwind");
            }
        });
    }

    let load_limits = single(&[limit(3, &["load.queued", "signal.held", "sent.requests"])]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 50 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let mut loads = stating_queued(&[1, 1]);
    let start = tokio::time::Instant::now().into_std();
    for report in loads.values_mut() {
        report.sampled_at = Some(start);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
    }
    let (_feed, channel) = monitor(&loads);
    let req = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    assert!(engine.decide_at(&req, || start).is_ok());

    let task = spawned(engine.run()).await;
    let on = Arc::new(AtomicBool::new(true));
    arm(Arc::clone(&on));
    let admitted = engine
        .standing_spec()
        .engine()
        .admitted()
        .expect("admission");
    admitted.hear_no_report();
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    tokio::time::advance(Duration::from_millis(50)).await;
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    let faults_during_backoff = engine.held_faults()[2];
    tokio::time::advance(Duration::from_millis(60)).await;
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    let faults_after_backoff = engine.held_faults()[2];
    on.store(false, SeqCst);
    at_the_put_out_look(|| {});
    task.abort();
    assert_eq!(
        faults_during_backoff, 1,
        "repeating unwind must back off instead of spinning"
    );
    assert!(
        faults_after_backoff >= 2,
        "upkeep must retry after the backoff interval"
    );
}
