use std::{
    future::Future,
    pin::pin,
    task::{Context, Poll, Waker},
    time::Duration,
};

use serde_json::json;
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    runtime::StallReason,
    test_support::{no_health_check, without_runtime_state},
};

use super::*;
use crate::{
    document::spec::Admission,
    engine::{in_process::WorkerLists, PlaceRequest, Turn, Unplaced},
    stages::registry::StageRegistry,
};

fn enforced_engine(metric: &str) -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 1,
                "metrics": [{ "name": metric }],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]
        }
    });
    let admission: Admission = serde_json::from_value(written).expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    Box::leak(Box::new(InProcess::new(spec)))
}

fn breaker_basic_worker(url: &str) -> Arc<dyn Worker> {
    let cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(60),
        window_duration: Duration::from_secs(60),
    };
    let worker = <BasicWorkerBuilder>::new(url)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(cb)
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

#[tokio::test]
async fn basic_worker_drain_and_ready_hold_and_wake_synchronously_without_upkeep() {
    let reg = registry(2);
    let engine = enforced_engine("sent.requests");

    let list = PublishedList::new(reg.get_all().into());
    let mut first_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    first_req.priority = -100;
    let placed = engine.place(&first_req).expect("first worker is free");
    let busy_url = placed.worker.url().to_owned();
    let idle = reg
        .get_all()
        .into_iter()
        .find(|w| w.url() != busy_url)
        .expect("second worker");

    idle.set_status(WorkerStatus::Draining);

    let mut second_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    second_req.priority = -100;
    let ticket = match engine.place(&second_req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held immediately after draining idle worker, got {other:?}"),
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    idle.set_status(WorkerStatus::Ready);
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "returning worker to Ready must wake waiting ticket synchronously without upkeep"
    );
    drop(placed);
}

#[tokio::test]
async fn basic_worker_breaker_and_stall_hold_and_wake_synchronously() {
    let engine = enforced_engine("sent.requests");
    let w0 = breaker_basic_worker("http://cb-live-0:8000");
    let w1 = breaker_basic_worker("http://cb-live-1:8000");
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));

    let mut first_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    first_req.priority = -100;
    let placed = engine.place(&first_req).expect("first worker is free");
    let idle = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };

    idle.record_circuit_breaker_outcome(false);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held immediately on breaker open, got {other:?}"),
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    idle.reset_circuit_breaker();
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "resetting breaker must wake held ticket synchronously"
    );
    let mut use_turn = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    use_turn.priority = -100;
    use_turn.ticket = Some(ticket);
    drop(
        engine
            .place(&use_turn)
            .expect("ticket takes recovered worker"),
    );

    assert!(idle.set_stall(Some(StallReason::Wedged)));
    let ticket2 = match engine.place(&req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held immediately on stall, got {other:?}"),
    };
    let mut wait2 = pin!(engine.turn(ticket2));
    assert_eq!(wait2.as_mut().poll(&mut cx), Poll::Pending);

    assert!(idle.set_stall(None));
    assert_eq!(
        wait2.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "clearing stall must wake held ticket synchronously"
    );
    drop(placed);
}

#[tokio::test]
async fn custom_worker_without_runtime_reconciles_on_status_event_and_lag() {
    let reg = Arc::new(Registry::new());
    for at in 0..2 {
        reg.register(without_runtime_state(ready_worker(&url(at), MODEL)))
            .expect("free url");
    }
    let engine = enforced_engine("sent.requests");
    engine.set_registry(handed(&reg));
    let mut follow = started(engine).expect("follows registry");

    let list = PublishedList::new(reg.get_all().into());
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let busy_url = placed.worker.url().to_owned();
    let idle_url = reg
        .get_all()
        .into_iter()
        .map(|w| w.url().to_owned())
        .find(|u| u != &busy_url)
        .expect("second worker");
    let idle_id = reg.get_id_by_url(&idle_url).expect("idle id");
    let idle_rev = reg.get(&idle_id).expect("idle worker").revision();

    let moved = reg.apply_if_revision(&idle_id, idle_rev, |_| ((), Some(WorkerStatus::Draining)));
    assert!(moved.and_then(|((), m)| m).is_some());
    drain(engine, &mut follow);

    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held after StatusChanged for custom worker, got {other:?}"),
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    for turn in 0..1_100 {
        let status = if turn % 2 == 0 {
            WorkerStatus::NotReady
        } else {
            WorkerStatus::Ready
        };
        assert!(reg.transition_status(&idle_id, status).is_some());
    }
    drain(engine, &mut follow);
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "Lagged recovery must reconcile custom worker back to Ready and wake waiters"
    );
    drop(placed);
}
