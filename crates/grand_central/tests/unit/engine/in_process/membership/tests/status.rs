//! The ticket task runs the admission's sweep early when a worker may be ready again.

use std::{
    cell::Cell,
    future::Future,
    panic::panic_any,
    pin::pin,
    rc::Rc,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use serde_json::json;
use smg_worker::{
    identity::basic::WorkerLoadGuard, runtime::StallReason, test_support::without_runtime_state,
};

use super::*;
use crate::{
    document::spec::Admission,
    engine::{
        decision::Decision,
        framework::admission::on_rebind,
        in_process::{
            tickets::tests::{at_the_file, take_wake},
            WorkerLists,
        },
        PlaceRequest, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
};

const OTHER: &str = "other";

fn limited(generation: u64, metric: &str, limit: u32, queues: serde_json::Value) -> AppliedSpec {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = generation;
    let written = json!({
        "load_limits": { "single": [{ "limit": limit, "metrics": [{ "name": metric }] }] },
        "scheduler": { "retry_after_s": { "min": 1, "max": 2 }, "queues": queues },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
}

fn one_request(generation: u64) -> AppliedSpec {
    let queues = json!([{ "priority": -1, "size": 32, "timeout_ms": 60_000 }]);
    limited(generation, "sent.requests", 1, queues)
}

fn leaked(spec: AppliedSpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(spec)))
}

fn now() -> Instant {
    tokio::time::Instant::now().into_std()
}

fn asks<'a>(model: &'a str, list: &'a PublishedList, ticket: Option<Ticket>) -> PlaceRequest<'a> {
    PlaceRequest {
        priority: -100,
        ticket,
        ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_held_request_gets_its_turn_when_a_worker_recovers_also_after_a_reload() {
    for reload in [false, true] {
        let (full, back) = (ready_worker(&url(0), MODEL), ready_worker(&url(1), MODEL));
        let list = PublishedList::new(Arc::from([Arc::clone(&full), Arc::clone(&back)]));
        let engine = leaked(one_request(2));
        let mut task = tokio::task::JoinSet::new();
        task.spawn(engine.run());
        tokio::task::yield_now().await;
        if reload {
            engine.apply(one_request(3)).expect("the reload applies");
        }
        drop(
            engine
                .place(&asks(MODEL, &list, None))
                .expect("an idle pool"),
        );

        for stall in [false, true] {
            let turn = |lost: bool| match (stall, lost) {
                (true, _) => assert!(back.set_stall(lost.then_some(StallReason::Unreachable))),
                (false, true) => back.set_status(WorkerStatus::NotReady),
                (false, false) => back.set_status(WorkerStatus::Ready),
            };
            turn(true);
            tokio::time::advance(Duration::from_secs(1)).await;
            tokio::task::yield_now().await;
            let taken = engine
                .place(&asks(MODEL, &list, None))
                .expect("one is idle");
            let Err(Unplaced::Held(ticket)) = engine.place(&asks(MODEL, &list, None)) else {
                panic!("reload={reload} stall={stall}: the pool is full");
            };
            turn(false);
            let waited = tokio::time::timeout(Duration::from_millis(50), engine.turn(ticket));
            assert_eq!(waited.await, Ok(Turn::Now), "reload={reload} stall={stall}");
            let placed = engine.place(&asks(MODEL, &list, Some(ticket)));
            drop((placed.expect("a turn"), taken));
        }
        task.abort_all();
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_worker_that_recovers_right_after_a_request_first_named_it_gives_the_turn_at_once() {
    for (reload, watched) in [(false, false), (false, true), (true, false), (true, true)] {
        let worker = ready_worker(&url(0), MODEL);
        let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));
        let engine = leaked(one_request(2));
        let mut task = tokio::task::JoinSet::new();
        task.spawn(engine.run());
        tokio::task::yield_now().await;
        let held = || match engine.place(&asks(MODEL, &list, None)) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("no worker is ready: {:?}", other.map(|_| ())),
        };
        if reload {
            drop(
                engine
                    .place(&asks(MODEL, &list, None))
                    .expect("an idle pool"),
            );
            tokio::task::yield_now().await;
            engine.apply(one_request(3)).expect("the reload applies");
        }
        worker.set_status(WorkerStatus::NotReady);
        let ticket = held();
        if watched {
            tokio::task::yield_now().await;
        }
        worker.set_status(WorkerStatus::Ready);
        let waited = tokio::time::timeout(Duration::from_millis(50), engine.turn(ticket));
        let case = format!("reload={reload} watched={watched}");
        assert_eq!(waited.await, Ok(Turn::Now), "{case}");
        task.abort_all();
    }
}

#[test]
fn a_recovery_closes_another_worker_that_is_no_longer_ready() {
    let (back, lost) = (ready_worker(&url(0), MODEL), ready_worker(&url(1), MODEL));
    let list = PublishedList::new(Arc::from([Arc::clone(&back), Arc::clone(&lost)]));
    let engine = leaked(one_request(2));
    drop(
        engine
            .place(&asks(MODEL, &list, None))
            .expect("an idle pool"),
    );
    let at = Instant::now() + Duration::from_secs(1);
    back.set_status(WorkerStatus::NotReady);
    engine.upkeep(at);
    lost.set_status(WorkerStatus::NotReady);
    back.set_status(WorkerStatus::Ready);
    engine.wake_tickets(at);
    let mut counted = 0;
    engine.admission_load_limits(|told| counted += told.workers);
    assert_eq!(counted, 1, "the worker that is back, and not the lost one");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_early_sweep_that_panics_still_wakes_the_deferred_orders() {
    let queues = json!([
        { "priority": -10, "size": 8, "timeout_ms": 60_000, "limit_percent": 100 },
        {
            "priority": -100,
            "size": 8,
            "timeout_ms": 100,
            "starvation_threshold_ms": 60,
            "limit_percent": 50
        }
    ]);
    let engine = leaked(limited(2, "candidate.in_flight", 2, queues));
    // A worker without a runtime puts its order's wake off to the task.
    let [a0, a1] = [0, 1].map(|at| without_runtime_state(ready_worker(&url(at), MODEL)));
    let list = PublishedList::new(Arc::from([Arc::clone(&a0), Arc::clone(&a1)]));
    let staffs = |model, list| {
        let first = PlaceRequest {
            priority: -10,
            ..asks(model, list, None)
        };
        drop(engine.place(&first).expect("an idle pool"));
    };
    staffs(MODEL, &list);
    let busy = [&a0, &a1].map(|worker| WorkerLoadGuard::with_key(Arc::clone(worker), None));

    // The other model's worker recovers, and the pass that this starts meets a rebind that panics.
    let (older, newer) = (ready_worker(&url(2), OTHER), ready_worker(&url(2), OTHER));
    let survives = PublishedList::new(Arc::from([Arc::clone(&older)]));
    let goes = PublishedList::new(Arc::from([Arc::clone(&newer)]));
    staffs(OTHER, &survives);
    staffs(OTHER, &goes);
    newer.set_status(WorkerStatus::NotReady);
    engine.upkeep(now());
    take_wake(&engine.ticket_wake());

    let held = |seed: u64| {
        let mut asked = request();
        (asked.facts.priority, asked.facts.seed) = (-100, seed);
        let at = now();
        let answer = engine.decide_at(&Asks::of(asked, Some(&list)), || at);
        let answer = answer.expect("a decision");
        match answer.whole().expect("a whole decision").0.decision {
            Decision::Queue(queue) => Ticket {
                id: queue.ticket,
                max_wait_micros: queue.max_wait_micros,
            },
            other => panic!("the pool is full: {other:?}"),
        }
    };
    let wake = engine.ticket_wake();
    let _first = held(1);
    tokio::time::advance(Duration::from_millis(40)).await;
    let second = held(2);
    tokio::time::advance(Duration::from_millis(20)).await;
    let _third = held(3);
    assert!(
        take_wake(&wake),
        "the first turned starved: its order is owed a wake"
    );
    drop(busy);
    drop(goes);
    newer.set_status(WorkerStatus::Ready);
    assert!(take_wake(&wake), "the recovery wakes the task as well");

    let mut turn = pin!(engine.turn(second));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
    let faults = engine.upkeep_faults();
    on_rebind(|_| panic_any("a rebind"));
    engine.wake_tickets(now());
    assert_eq!(engine.upkeep_faults(), faults + 1, "the pass panicked");
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

#[test]
fn a_sweep_takes_the_recovery_that_it_covers() {
    let worker = ready_worker(&url(0), MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let engine = leaked(one_request(2));
    drop(
        engine
            .place(&asks(MODEL, &list, None))
            .expect("an idle pool"),
    );
    let start = Instant::now();
    worker.set_status(WorkerStatus::NotReady);
    engine.upkeep(start + Duration::from_secs(1));
    worker.set_status(WorkerStatus::Ready);
    engine.upkeep(start + Duration::from_secs(2));
    assert!(
        !engine.recovery.take(),
        "the next recovery wakes the task again"
    );
}

fn count_order_wakes(count: &Rc<Cell<usize>>) {
    let count = Rc::clone(count);
    at_the_file(move || {
        count.set(count.get() + 1);
        count_order_wakes(&count);
    });
}

#[test]
fn an_early_sweep_wakes_every_order_only_if_it_opened_a_worker() {
    let (lost, full) = (ready_worker(&url(0), MODEL), ready_worker(&url(1), MODEL));
    let list = PublishedList::new(Arc::from([Arc::clone(&lost), Arc::clone(&full)]));
    let engine = leaked(one_request(2));
    drop(
        engine
            .place(&asks(MODEL, &list, None))
            .expect("an idle pool"),
    );
    let start = Instant::now();
    lost.set_status(WorkerStatus::NotReady);
    engine.upkeep(start + Duration::from_secs(1));
    let _taken = engine
        .place(&asks(MODEL, &list, None))
        .expect("one is idle");
    let Err(Unplaced::Held(_ticket)) = engine.place(&asks(MODEL, &list, None)) else {
        panic!("the pool is full");
    };
    let wakes = Rc::new(Cell::new(0));
    count_order_wakes(&wakes);
    engine.wake_tickets(start + Duration::from_secs(1));
    let deferred = wakes.take();
    // Another model's first request starts a sweep that opens nothing here.
    let other = PublishedList::new(Arc::from([ready_worker(&url(2), OTHER)]));
    drop(
        engine
            .place(&asks(OTHER, &other, None))
            .expect("an idle pool"),
    );
    wakes.take();
    engine.wake_tickets(start + Duration::from_secs(1));
    assert_eq!(wakes.take(), deferred, "that sweep opened nothing");
    lost.set_status(WorkerStatus::Ready);
    engine.wake_tickets(start + Duration::from_secs(1));
    assert!(wakes.take() > deferred);
}
