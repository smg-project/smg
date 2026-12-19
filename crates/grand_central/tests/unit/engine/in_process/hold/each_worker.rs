//! Role limits steer placement. Those that count sends can also hold requests.

use std::{collections::HashMap, time::Duration};

use smg_worker::{
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    worker::WorkerLoadResponse,
};

use super::*;
use crate::engine::{
    framework::admission::ListRefused,
    in_process::task::tests::{asks, monitor, publish_reports, settle, spawned},
};

/// One report a worker, under the worker's address.
type Reports = HashMap<String, WorkerLoadResponse>;

/// The load limits of the role of a request that one worker answers. This
/// function and [`limit`] write a load limit as the spec reads it: no case
/// writes one itself.
fn single(limits: &[Value]) -> Value {
    json!({ "single": limits })
}

/// One load limit: `limit` for each worker, on the sum of `metrics`. It
/// reopens at the limit itself: a worker has room again as soon as its
/// load stands under it.
fn limit(limit: u64, metrics: &[&str]) -> Value {
    let metrics: Vec<Value> = metrics.iter().map(|name| json!({ "name": name })).collect();
    json!({ "limit": limit, "metrics": metrics, "reopen_at_percent": 100 })
}

/// `document` whose reports stay fresh for a minute.
fn fresh(mut document: PolicySpec) -> PolicySpec {
    document.view.max_report_age_ms = Some(60_000);
    document
}

/// The engine of the preset `round_robin` under an admission that holds
/// every priority under zero, with `load_limits` and room for 8 tickets.
fn engine_of(load_limits: Value) -> &'static InProcess {
    hosted(&fresh(holding(stock("round_robin"), 1, load_limits, 8)))
}

/// One report a worker of the list, sampled now: `report` makes the one of
/// the worker at each place from that place's entry of `loads`.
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

/// [`stating_queued_and_running`] where no worker runs a request.
fn stating_queued(queued: &[i32]) -> Reports {
    let loads: Vec<_> = queued.iter().map(|&queued| (queued, 0)).collect();
    stating_queued_and_running(&loads)
}

/// One report a worker of the list, sampled now: the worker at each place
/// states that many resident tokens, and no request.
fn stating_tokens(tokens: &[i64]) -> Reports {
    stating(tokens, |&tokens| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.loads[0].num_resident_tokens = Some(tokens);
        report
    })
}

/// Has `count` requests of the band -100 arrive at once at `engine`: each
/// takes its admission's step, and none has picked a worker when `read`
/// reads the engine. Whether each one passed with a part to put on its
/// worker, and what `read` answers.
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

/// Prime the list, then give up the first placement before any arrivals.
fn roomy(workers: usize, capacity: u64) -> (&'static InProcess, PublishedList) {
    let load_limits = single(&[limit(capacity, &["sent.requests"])]);
    let engine = hosted(&fresh(holding(stock("round_robin"), 1, load_limits, 1)));
    let members = PublishedList::new(pool(workers));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&request).expect("a worker has room"));
    (engine, members)
}

fn picks(name: &str, limits: &[Value], loads: &Reports, priority: i32, count: u32) -> Vec<u32> {
    let mut document = fresh(holding(stock(name), 1, single(limits), 8));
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

#[tokio::test(start_paused = true)]
async fn a_decision_expires_only_the_older_sample_between_sweeps() {
    let engine = engine_of(single(&[limit(3, &["load.queued", "sent.requests"])]));
    let members = PublishedList::new(pool(2));
    let mut loads = stating_queued(&[1, 2]);
    let start = tokio::time::Instant::now().into_std();
    loads.get_mut(&url(1)).expect("second worker").sampled_at =
        Some(start + Duration::from_secs(1));
    let (_feed, channel) = monitor(&loads);
    let request = asks(1, &members, Some(Arc::clone(&channel.borrow())));
    let end = start + Duration::from_secs(60);
    let decide = |at| {
        let answer = engine.decide_at(&request, || at).expect("a decision");
        let (outcome, _) = answer.whole().expect("a decision over the pool");
        let pick = outcome.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    decide(end);
    assert_eq!(held(engine).0, [3.0]);
    assert_eq!(decide(end + Duration::from_micros(1)), 1);
    assert_eq!(held(engine).0, [2.0]);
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

    // The total stays at 32. Only the third worker has room.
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
    // A queue for each of the two priorities: one queue goes by arrival.
    let queues = json!([
        { "priority": -100, "size": 8, "timeout_ms": 1000 },
        { "priority": -1, "size": 8, "timeout_ms": 1000 },
    ]);
    let load_limits = single(&[limit(8, &["load.queued", "sent.requests"])]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = hosted(&fresh(document));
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

fn staff_refused(engine: &InProcess, members: &PublishedList) -> Arc<ListRefused> {
    use crate::engine::records::DecisionClock;

    let in_force = engine.in_force();
    let pool_members = members
        .lent()
        .cell
        .first_under(in_force.applied)
        .expect("list staffed");
    let admitted = in_force.spec.engine().admitted().expect("admitted");
    let limits = admitted.load_limits(0, MODEL).expect("load limits");
    let clock = DecisionClock::new();
    let records = pool_members.records(&in_force.spec, &clock);
    admitted
        .staffed_with_refused(
            &limits,
            0,
            (members.workers(), records.ids(), None),
            None,
            &clock,
            Instant::now(),
        )
        .1
        .expect("list refused")
}

fn open_positions_of(set: &dyn crate::engine::RefusedPlaces) -> Vec<usize> {
    let open = set.list_size().saturating_sub(set.refused_count());
    (0..open)
        .map(|rank| set.open_at(None, rank).expect("open rank"))
        .collect()
}

fn assert_refused_matches_verdicts(
    engine: &InProcess,
    members: &PublishedList,
    refused: &ListRefused,
    band: i32,
    level: usize,
) {
    use crate::engine::{
        records::{DecisionClock, WorkerVerdict},
        view::Role,
        RefusedPlaces,
    };

    let in_force = engine.in_force();
    let pool_members = members
        .lent()
        .cell
        .first_under(in_force.applied)
        .expect("list staffed");
    let admitted = in_force.spec.engine().admitted().expect("admitted");
    let limits = admitted.load_limits(0, MODEL).expect("load limits");
    let set = refused.level_set(level).expect("level set");
    let verdicts = admitted.verdicts(&limits, Some(band));
    let clock = DecisionClock::new();
    let records = pool_members.records(&in_force.spec, &clock);
    let expected_open: Vec<usize> = records
        .ids()
        .iter()
        .enumerate()
        .filter(|(_, &id)| !verdicts.overloaded(Role::Single, (id, 0)).unwrap_or(false))
        .map(|(at, _)| at)
        .collect();
    assert_eq!(
        open_positions_of(set),
        expected_open,
        "band={band} level={level}"
    );
    assert_eq!(
        set.refused_count(),
        members.workers().len() - expected_open.len(),
        "band={band} level={level}"
    );
}

#[test]
fn refused_sets_track_bookings_releases_and_new_list_joins() {
    use crate::engine::RefusedPlaces;

    let workers = 8usize;
    let load_limits = single(&[limit(1, &["sent.requests"])]);
    let engine = hosted(&fresh(holding(stock("power_of_two"), 1, load_limits, 8)));
    let list = pool(workers);
    let members = PublishedList::new(Arc::clone(&list));
    let mut bookings = Vec::with_capacity(workers - 1);

    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    bookings.push(engine.place(&req).expect("a worker has room"));
    let refused = staff_refused(engine, &members);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 1);

    for booked in 2..workers {
        let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        let placed = engine.place(&req).expect("a worker has room");
        bookings.push(placed);
        assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
        assert_eq!(
            refused.level_set(0).expect("level 0").refused_count(),
            booked
        );
    }

    // Fill the last worker, then release an earlier booking to shift the open slot.
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let last = engine.place(&req).expect("last open worker has room");
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert_eq!(
        refused.level_set(0).expect("level 0").refused_count(),
        workers
    );

    let released = bookings.remove(0);
    bookings.push(last);
    drop(released);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert_eq!(
        refused.level_set(0).expect("level 0").refused_count(),
        workers - 1
    );

    // A second list joining while n - 1 workers are already overloaded starts synced.
    let fresh_members = PublishedList::new(Arc::clone(&list));
    let req = request(-100, 0, None, WorkerLists::Single(fresh_members.lent()));
    let on_fresh = engine.place(&req).expect("fresh list sees open worker");
    let fresh_refused = staff_refused(engine, &fresh_members);
    assert_refused_matches_verdicts(engine, &fresh_members, &fresh_refused, -100, 0);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    drop(on_fresh);
    drop(bookings);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 0);
}

#[test]
fn refused_sets_track_load_reports_and_reserved_share_levels() {
    use crate::engine::RefusedPlaces;

    let queues = json!([
        { "priority": -100, "size": 8, "timeout_ms": 1000 },
        { "priority": 0, "size": 8, "timeout_ms": 1000, "reserved_share": 0.5 },
    ]);
    let load_limits = single(&[limit(2, &["load.queued", "sent.requests"])]);
    let document = queued(holding(stock("power_of_two"), 1, load_limits, 8), queues);
    let engine = hosted(&fresh(document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));

    // Seed initial zero reports so the enforced report-based limit admits the prime place.
    publish_reports(engine, &stating_queued(&[0, 0, 0, 0]));
    let req = request(0, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&req).expect("initial place"));
    let refused = staff_refused(engine, &members);

    publish_reports(engine, &stating_queued(&[0, 1, 2, 0]));
    assert_refused_matches_verdicts(engine, &members, &refused, 0, 0);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 1);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 1);
    assert_eq!(refused.level_set(1).expect("level 1").refused_count(), 2);

    // A second list joining while levels diverge syncs each level's refusal bits.
    let joined_members = PublishedList::new(Arc::clone(&list));
    let req = request(0, 0, None, WorkerLists::Single(joined_members.lent()));
    drop(engine.place(&req).expect("room on joined list"));
    let joined_refused = staff_refused(engine, &joined_members);
    assert_refused_matches_verdicts(engine, &joined_members, &joined_refused, 0, 0);
    assert_refused_matches_verdicts(engine, &joined_members, &joined_refused, -100, 1);

    // Flip only level 0 on workers 1 and 2 while keeping level 1 refused on both.
    publish_reports(engine, &stating_queued(&[0, 2, 1, 0]));
    assert_refused_matches_verdicts(engine, &members, &refused, 0, 0);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 1);
    assert_refused_matches_verdicts(engine, &joined_members, &joined_refused, 0, 0);
    assert_refused_matches_verdicts(engine, &joined_members, &joined_refused, -100, 1);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 1);
    assert_eq!(refused.level_set(1).expect("level 1").refused_count(), 2);

    publish_reports(engine, &stating_queued(&[2, 0, 0, 1]));
    assert_refused_matches_verdicts(engine, &members, &refused, 0, 0);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 1);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 1);
    assert_eq!(refused.level_set(1).expect("level 1").refused_count(), 2);

    publish_reports(engine, &stating_queued(&[0, 0, 0, 0]));
    assert_refused_matches_verdicts(engine, &members, &refused, 0, 0);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 1);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 0);
    assert_eq!(refused.level_set(1).expect("level 1").refused_count(), 0);
}

fn publish_sourced_reports(engine: &InProcess, workers: &[Arc<dyn Worker>], reports: Reports) {
    let sourced: Vec<_> = reports
        .into_iter()
        .filter(|(url, _)| workers.iter().any(|w| w.url() == url))
        .collect();
    let loads = LoadSnapshot::from_loads_with_sources_for_test(sourced, |url| {
        workers.iter().find(|w| w.url() == url).cloned()
    });
    engine.admitted_loads(&loads, Instant::now());
}

#[test]
fn refused_sets_track_worker_leaves_and_replacements() {
    use crate::engine::RefusedPlaces;

    let mut document = fresh(logging(
        stock("power_of_two"),
        1,
        single(&[limit(1, &["load.queued"])]),
        1.0,
    ));
    document
        .admissions
        .get_mut("batch")
        .expect("batch")
        .scheduler = None;
    let engine = hosted(&document);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&req).expect("prime"));
    let refused = staff_refused(engine, &members);

    publish_sourced_reports(engine, &list, stating_queued(&[1, 1, 1, 0]));
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 3);

    // Drop worker 0 from the next published list and drop all refs to the old list so sweep removes it.
    let dropped_url = list[0].url().to_string();
    let shrunk: Arc<[Arc<dyn Worker>]> = list
        .iter()
        .filter(|w| w.url() != dropped_url)
        .cloned()
        .collect();
    drop(refused);
    drop(members);
    drop(list);
    let next_members = PublishedList::new(Arc::clone(&shrunk));
    let req = request(-100, 0, None, WorkerLists::Single(next_members.lent()));
    drop(engine.place(&req).expect("open survivor"));
    let next_refused = staff_refused(engine, &next_members);
    engine.admitted_swept(Instant::now());
    assert_refused_matches_verdicts(engine, &next_members, &next_refused, -100, 0);
    assert_eq!(
        next_refused.level_set(0).expect("level 0").refused_count(),
        2
    );

    // Replace overloaded worker 1 with a fresh object at the same URL (`stand_as`).
    // Because snapshots match reports by worker identity, the fresh worker starts unreported.
    let replaced_url = shrunk[0].url().to_string();
    let fresh_worker = ready_worker(&replaced_url, MODEL);
    let replaced: Arc<[Arc<dyn Worker>]> = shrunk
        .iter()
        .map(|w| {
            if w.url() == replaced_url {
                Arc::clone(&fresh_worker)
            } else {
                Arc::clone(w)
            }
        })
        .collect();
    drop(next_refused);
    drop(next_members);
    drop(shrunk);
    let replaced_members = PublishedList::new(Arc::clone(&replaced));
    let req = request(-100, 0, None, WorkerLists::Single(replaced_members.lent()));
    drop(engine.place(&req).expect("room after replacement"));
    let replaced_refused = staff_refused(engine, &replaced_members);
    engine.admitted_swept(Instant::now());
    assert_refused_matches_verdicts(engine, &replaced_members, &replaced_refused, -100, 0);
    assert_eq!(
        replaced_refused
            .level_set(0)
            .expect("level 0")
            .refused_count(),
        1
    );

    // Publishing a busy report from the replacement raises the refused count back to two.
    publish_sourced_reports(engine, &replaced, stating_queued(&[0, 1, 1, 0]));
    assert_refused_matches_verdicts(engine, &replaced_members, &replaced_refused, -100, 0);
    assert_eq!(
        replaced_refused
            .level_set(0)
            .expect("level 0")
            .refused_count(),
        2
    );

    publish_sourced_reports(engine, &replaced, stating_queued(&[0, 0, 1, 0]));
    assert_refused_matches_verdicts(engine, &replaced_members, &replaced_refused, -100, 0);
    assert_eq!(
        replaced_refused
            .level_set(0)
            .expect("level 0")
            .refused_count(),
        1
    );
}

#[test]
fn refused_sets_track_share_limit_changes() {
    use std::num::NonZeroU32;

    use crate::engine::RefusedPlaces;

    let mut document = fresh(holding(
        stock("power_of_two"),
        1,
        single(&[limit(4, &["sent.requests"])]),
        8,
    ));
    document.admissions.get_mut("batch").expect("batch").share = 0.0;
    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("auto-share spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));

    engine.set_hosts(NonZeroU32::new(1).expect("one gateway"));
    engine.admitted_swept(Instant::now());
    let mut bookings = Vec::new();
    // Book 3 requests across 4 workers; none reaches cap 4 at 1 host, at least 1 reaches cap 1 at 4 hosts.
    for _ in 0..3 {
        let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        bookings.push(engine.place(&req).expect("room at share 1"));
    }
    let refused = staff_refused(engine, &members);
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 0);

    // Raising the host count lowers the per-gateway limit from 4 to 1.
    engine.set_hosts(NonZeroU32::new(4).expect("four gateways"));
    engine.admitted_swept(Instant::now());
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert!(refused.level_set(0).expect("level 0").refused_count() >= 1);

    // Lowering the host count back to 1 reopens every booked worker.
    engine.set_hosts(NonZeroU32::new(1).expect("one gateway"));
    engine.admitted_swept(Instant::now());
    assert_refused_matches_verdicts(engine, &members, &refused, -100, 0);
    assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 0);
    drop(bookings);
}
