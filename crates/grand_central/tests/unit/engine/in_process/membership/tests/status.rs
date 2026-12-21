use std::{
    future::Future,
    pin::pin,
    task::{Context, Poll, Waker},
    time::Duration,
};

use serde_json::json;
use smg_worker::test_support::without_runtime_state;

use super::*;
use crate::{
    document::spec::Admission,
    engine::{
        framework::admission::on_worker_load,
        in_process::{tickets::tests::at_the_file, WorkerLists},
        PlaceRequest, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
};

fn enforced_engine_for(metric: &str, queues: serde_json::Value) -> &'static InProcess {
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
            "queues": queues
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

fn enforced_engine_with(queues: serde_json::Value) -> &'static InProcess {
    enforced_engine_for("sent.requests", queues)
}

fn enforced_engine() -> &'static InProcess {
    enforced_engine_with(json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]))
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

#[tokio::test(start_paused = true)]
async fn status_changed_ages_waiters_against_paused_tokio_clock() {
    let reg = registry(2);
    let engine = enforced_engine_with(json!([
        { "priority": -100, "size": 8, "timeout_ms": 60_000, "starvation_threshold_ms": 1_000 },
        { "priority": -1, "size": 8, "timeout_ms": 60_000 }
    ]));
    engine.set_registry(handed(&reg));
    let mut follow = started(engine).expect("follows registry");

    let list = PublishedList::new(reg.get_all().into());
    let mut first_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    first_req.priority = -1;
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
    assert!(moved.and_then(|((), m)| m).is_some());
    drain(engine, &mut follow);

    let mut low_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    low_req.priority = -100;
    let Err(Unplaced::Held(low_ticket)) = engine.place(&low_req) else {
        panic!("expected low-priority ticket to be held");
    };
    let mut high_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    high_req.priority = -1;
    let Err(Unplaced::Held(high_ticket)) = engine.place(&high_req) else {
        panic!("expected high-priority ticket to be held");
    };
    let mut low_wait = pin!(engine.turn(low_ticket));
    let mut high_wait = pin!(engine.turn(high_ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(low_wait.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(high_wait.as_mut().poll(&mut cx), Poll::Pending);

    tokio::time::advance(Duration::from_secs(5)).await;

    let moved = reg.apply_if_revision(&idle_id, idle_rev, |_| ((), Some(WorkerStatus::Ready)));
    assert!(moved.and_then(|((), m)| m).is_some());
    drain(engine, &mut follow);

    assert_eq!(
        low_wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "status_changed must read Tokio clock so aged low-priority ticket wakes ahead of higher band"
    );
    assert_eq!(high_wait.as_mut().poll(&mut cx), Poll::Pending);
    drop(placed);
}

#[tokio::test]
async fn lagged_status_recovery_wakes_ticket_after_dropped_ready_event() {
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
    let busy_id = reg.get_id_by_url(&busy_url).expect("busy id");
    let idle_id = reg.get_id_by_url(&idle_url).expect("idle id");
    let idle_rev = reg.get(&idle_id).expect("idle worker").revision();

    let moved = reg.apply_if_revision(&idle_id, idle_rev, |_| ((), Some(WorkerStatus::Draining)));
    assert!(moved.and_then(|((), m)| m).is_some());
    drain(engine, &mut follow);

    let mut second_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    second_req.priority = -100;
    let Err(Unplaced::Held(ticket)) = engine.place(&second_req) else {
        panic!("expected Held after draining idle worker");
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    // Restore idle worker to Ready, then flood the broadcast channel on the busy worker so the
    // Ready StatusChanged event is dropped and `drain` hits `RecvError::Lagged`.
    let mut witness = reg.subscribe_events();
    let moved = reg.apply_if_revision(&idle_id, idle_rev, |_| ((), Some(WorkerStatus::Ready)));
    assert!(moved.and_then(|((), m)| m).is_some());
    for turn in 0..4 * 1024 {
        let status = if turn % 2 == 0 {
            WorkerStatus::NotReady
        } else {
            WorkerStatus::Ready
        };
        assert!(reg.transition_status(&busy_id, status).is_some());
    }
    assert!(
        matches!(witness.try_recv(), Err(TryRecvError::Lagged(_))),
        "broadcast channel must drop the Ready event before draining"
    );
    drain(engine, &mut follow);

    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "lag recovery must reconcile admitted readiness and wake waiting tickets"
    );
    drop(placed);
}

#[tokio::test]
async fn lagged_status_recovery_refreshes_unobservable_worker_under_ticket_lock() {
    let reg = Arc::new(Registry::new());
    for at in 0..2 {
        let worker = without_runtime_state(ready_worker(&url(at), MODEL));
        reg.register(worker).expect("free address");
    }
    let engine = enforced_engine_for(
        "sent.in_flight",
        json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]),
    );
    engine.set_registry(handed(&reg));
    let mut follow = started(engine).expect("follows registry");

    let list = PublishedList::new(reg.get_all().into());
    let mut first_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    first_req.priority = -100;
    let placed = engine.place(&first_req).expect("first worker is free");
    let busy_url = placed.worker.url().to_owned();
    let idle_worker = reg
        .get_all()
        .into_iter()
        .find(|w| w.url() != busy_url)
        .expect("second worker");
    let busy_id = reg.get_id_by_url(&busy_url).expect("busy id");
    let idle_id = reg.get_id_by_url(idle_worker.url()).expect("idle id");
    let idle_rev = idle_worker.revision();

    let moved = reg.apply_if_revision(&idle_id, idle_rev, |_| ((), Some(WorkerStatus::Draining)));
    assert!(moved.and_then(|((), m)| m).is_some());
    drain(engine, &mut follow);

    let mut second_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    second_req.priority = -100;
    let Err(Unplaced::Held(ticket)) = engine.place(&second_req) else {
        panic!("expected Held after draining idle worker");
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    let mut witness = reg.subscribe_events();
    let moved = reg.apply_if_revision(&idle_id, idle_rev, |_| ((), Some(WorkerStatus::Ready)));
    assert!(moved.and_then(|((), m)| m).is_some());
    for turn in 0..4 * 1024 {
        let status = if turn % 2 == 0 {
            WorkerStatus::NotReady
        } else {
            WorkerStatus::Ready
        };
        assert!(reg.transition_status(&busy_id, status).is_some());
    }
    assert!(matches!(witness.try_recv(), Err(TryRecvError::Lagged(_))));

    let fill = Arc::clone(&idle_worker);
    at_the_file(move || {
        fill.increment_load();
    });
    drain(engine, &mut follow);

    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Pending,
        "lag recovery must refresh unobservable workers under the ticket lock before granting a turn"
    );
    idle_worker.decrement_load();
    drop(placed);
}

#[test]
fn tickets_reported_defers_unobservable_panic_drop_until_both_locks_release() {
    use std::{
        panic::panic_any,
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc,
        },
        thread,
        time::Instant,
    };

    let engine = enforced_engine_for(
        "sent.in_flight",
        json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]),
    );
    let w0 = without_runtime_state(ready_worker(&url(0), MODEL));
    let w1 = without_runtime_state(ready_worker(&url(1), MODEL));
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let idle = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };
    let now = Instant::now();
    idle.set_status(WorkerStatus::Draining);
    engine.status_changed(Some(idle.url()), now);

    let mut held_req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    held_req.priority = -100;
    let Err(Unplaced::Held(_ticket)) = engine.place(&held_req) else {
        panic!("expected Held ticket");
    };

    struct ReenterEngine {
        engine: &'static InProcess,
        at: Instant,
        reentered: Arc<AtomicBool>,
    }
    impl Drop for ReenterEngine {
        fn drop(&mut self) {
            let (tx, rx) = mpsc::channel();
            let engine = self.engine;
            let at = self.at;
            let probe = thread::spawn(move || {
                engine.upkeep(at);
                let _ = tx.send(());
            });
            if rx.recv_timeout(Duration::from_millis(200)).is_ok() {
                let _ = probe.join();
                self.engine.upkeep(self.at);
                self.reentered.store(true, SeqCst);
            }
        }
    }

    let reentered = Arc::new(AtomicBool::new(false));
    let reentered_cb = Arc::clone(&reentered);
    let armed = Arc::new(AtomicBool::new(false));
    let armed_cb = Arc::clone(&armed);
    let t1 = now + Duration::from_millis(5);
    let t2 = t1 + Duration::from_millis(5);
    let _hook = on_worker_load(move |_| {
        if armed_cb.swap(false, SeqCst) {
            panic_any(ReenterEngine {
                engine,
                at: t2,
                reentered: Arc::clone(&reentered_cb),
            });
        }
    });
    at_the_file(move || {
        armed.store(true, SeqCst);
    });
    idle.set_status(WorkerStatus::Ready);
    engine.status_changed(Some(idle.url()), t1);
    drop(_hook);
    assert!(
        reentered.load(SeqCst),
        "panic payload from refresh_unobservable under ticket lock must defer until both kept and ticket locks release"
    );
    drop(placed);
}
