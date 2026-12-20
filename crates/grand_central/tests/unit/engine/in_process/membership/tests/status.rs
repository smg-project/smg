use std::{
    future::Future,
    pin::pin,
    task::{Context, Poll, Waker},
};

use serde_json::json;

use super::*;
use crate::{
    document::spec::Admission,
    engine::{in_process::WorkerLists, PlaceRequest, Turn, Unplaced},
    stages::registry::StageRegistry,
};

fn enforced_engine() -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.requests" }],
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
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    Box::leak(Box::new(InProcess::new(spec)))
}

#[tokio::test]
async fn status_changed_event_immediately_closes_and_reopens_enforced_load_limit() {
    let reg = registry(2);
    let engine = enforced_engine();
    engine.set_registry(handed(&reg));
    let mut follow = started(engine).expect("follows registry");

    let list = PublishedList::new(reg.get_all().into());
    let mut first_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    first_req.priority = -100;
    let placed = engine.place(&first_req).expect("first worker is free");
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
    assert!(
        moved.and_then(|((), m)| m).is_some(),
        "transitioned to draining"
    );
    drain(engine, &mut follow);

    let mut second_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    second_req.priority = -100;
    let ticket = match engine.place(&second_req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held after draining idle worker without sweep, got {other:?}"),
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Pending,
        "ticket waits while survivor is saturated"
    );

    let moved = reg.apply_if_revision(&idle_id, idle_rev, |_| ((), Some(WorkerStatus::Ready)));
    assert!(
        moved.and_then(|((), m)| m).is_some(),
        "transitioned back to ready"
    );
    drain(engine, &mut follow);

    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "returning worker to Ready immediately wakes waiting ticket"
    );
    drop(placed);
}
