use std::{collections::HashMap, future::Future, time::Duration};

use smg_worker::{
    load::state::one_rank_load_reqs_only,
    worker::{NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::engine::in_process::task::tests::{monitor, publish_reports, settle, spawned};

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
async fn a_decode_workers_recovery_hands_out_no_turn_on_a_prefill_value_that_aged_out() {
    let load_limits = json!({
        "prefill": [
            { "limit": 100, "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }] },
        ],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    // `place` reads the real clock: seconds, so that a slow machine ages nothing out.
    let queues = json!([{ "priority": -1, "size": 1, "timeout_ms": 60_000 }]);
    let mut document = declaring(queued(holding(presets, 1, load_limits, 1), queues));
    let signal = json!({ "unit": "tokens", "max_age_ms": 10_000 });
    let signal = serde_json::from_value(signal).expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let engine = hosted(&document);
    let published = [
        side("prefill", WorkerType::Prefill, 1),
        side("decode", WorkerType::Decode, 1),
    ];
    let [prefill, decode] = [0, 1].map(|at| Arc::clone(&published[at][0]));
    let sides = Sides {
        published: published.map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let now = || tokio::time::Instant::now().into_std();
    let reports = || {
        let report = stating(&[0.0]).into_values().next().expect("one report");
        let snapshot = LoadSnapshot::from_loads_for_test(vec![(prefill.url().to_owned(), report)]);
        engine.reported(&snapshot, now());
    };
    let place = || engine.place(&sides.request(false)).map(|_| ());
    reports();
    place().expect("both sides are idle");
    decode.set_status(WorkerStatus::NotReady);
    engine.upkeep(now());
    let Err(Unplaced::Held(ticket)) = place() else {
        panic!("no decode worker is ready");
    };
    let mut turn = std::pin::pin!(engine.turn(ticket));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    tokio::time::advance(Duration::from_secs(11)).await;
    decode.set_status(WorkerStatus::Ready);
    engine.recheck();
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    reports();
    assert!(
        turn.as_mut().poll(&mut cx).is_ready(),
        "the decode worker was open: only the prefill's value was missing"
    );
}

/// Each worker takes as many requests as its `held` states, for 10 s behind its sample.
fn sized_by_a_signal(queue_size: u16) -> PolicySpec {
    let load_limits = json!({
        "single": [{ "limit": "signal.held", "metrics": [{ "name": "sent.requests" }] }],
    });
    // `place` reads the real clock: seconds, so that a slow machine ages nothing out.
    let queues = json!([{ "priority": -1, "size": queue_size, "timeout_ms": 60_000 }]);
    let limited = holding(stock("round_robin"), 1, load_limits, queue_size);
    let mut document = declaring(queued(limited, queues));
    let signal = json!({ "unit": "tokens", "max_age_ms": 10_000 });
    let signal = serde_json::from_value(signal).expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    document
}

#[tokio::test(start_paused = true)]
async fn a_request_that_ends_hands_out_no_turn_on_a_capacity_that_aged_out() {
    let document = sized_by_a_signal(1);
    for (age, fresh) in [(9, true), (11, false)] {
        let engine = hosted(&document);
        let members = PublishedList::new(pool(1));
        let place = || {
            let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
            engine.place(&request)
        };
        publish_reports(engine, &stating(&[1.0]));
        let mut running = place().expect("the worker states room for one request");
        running.sent(Side::Single);
        let Err(Unplaced::Held(ticket)) = place() else {
            panic!("the one place is taken");
        };
        let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST);
        tokio::time::advance(Duration::from_secs(age)).await;
        drop(running);
        assert_eq!(turned(), fresh, "a capacity {age} s old, valid for 10 s");
        engine.recheck();
        assert_eq!(turned(), fresh, "the check reads the same age");
        publish_reports(engine, &stating(&[1.0]));
        assert!(turned(), "the next report states the capacity again");
    }
}

#[tokio::test(start_paused = true)]
async fn a_wake_behind_another_workers_expired_signal_comes_with_the_next_request_or_check() {
    let document = sized_by_a_signal(2);
    for by_request in [true, false] {
        let engine = hosted(&document);
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let place = || {
            let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
            engine.place(&request)
        };
        let mut reports = stating(&[1.0, 1.0]);
        let older = reports.get_mut(&url(0)).expect("the first worker's report");
        for value in &mut older.loads[0].values {
            value.age_ms = Some(5_000);
        }
        publish_reports(engine, &reports);
        let mut running = [(); 2].map(|()| {
            let mut placed = place().expect("each worker states room for one request");
            placed.sent(Side::Single);
            placed
        });
        running.sort_by_key(|placed| placed.worker.url() != list[0].url());
        let [on_expired, on_fresh] = running;
        let Err(Unplaced::Held(ticket)) = place() else {
            panic!("both places are taken");
        };
        let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST);
        tokio::time::advance(Duration::from_secs(7)).await;
        drop(on_fresh);
        assert!(!turned(), "the first worker's signal has expired");
        if by_request {
            let mut next = stated();
            next.facts.priority = -100;
            let now = tokio::time::Instant::now().into_std();
            let asks = Asks::of(next, Some(&members));
            let _answer = engine.decide_at(&asks, || now);
        } else {
            engine.recheck();
        }
        assert!(
            turned(),
            "by a request {by_request}: the second worker has room"
        );
        drop(on_expired);
    }
}

#[tokio::test(start_paused = true)]
async fn a_load_limit_of_signals_alone_is_fed_by_the_reports_its_admission_asks() {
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

#[tokio::test(start_paused = true)]
async fn a_share_under_one_is_a_part_of_the_room_a_signals_values_leave() {
    let load_limits = json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests", "multiplier": 10 }, { "name": "signal.held" }] }] });
    let document = declaring(logging(stock("round_robin"), 1, load_limits, 0.5));
    let engine = log_hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, &stating(&[80.0, 40.0]));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let passed = [
        place().expect("1"),
        place().expect("2"),
        place().expect("3"),
        place().expect("4"),
    ];
    let Err(Unplaced::Held(over)) = place() else {
        panic!("fifth request must hold");
    };
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(held(engine), (vec![160.0], 4));
    assert_eq!(stood(engine), (vec![vec![90.0, 70.0]], 0));
    engine.give_up(over, ReleaseReason::ClientGone);

    tokio::time::advance(Duration::from_millis(1)).await;
    publish_reports(engine, &stating(&[40.0, 40.0]));
    let fits = [place().expect("5"), place().expect("6")];
    let Err(Unplaced::Held(over_again)) = place() else {
        panic!("seventh request must hold");
    };
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(counted(engine, AdmissionResult::Held), 2);
    assert_eq!(held(engine), (vec![140.0], 6));
    assert_eq!(stood(engine), (vec![vec![70.0, 70.0]], 0));
    engine.give_up(over_again, ReleaseReason::ClientGone);
    drop((passed, fits));
    assert_eq!(held(engine), (vec![80.0], 0), "the values alone");
}

#[tokio::test(start_paused = true)]
async fn the_signals_of_a_load_limit_add_up_in_the_order_of_their_names() {
    // Added in this list's order the three read a float step under 1.6; in name order, 1.6.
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
