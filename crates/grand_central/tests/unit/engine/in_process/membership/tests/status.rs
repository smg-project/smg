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

#[tokio::test(start_paused = true)]
async fn basic_worker_drain_and_ready_hold_and_wake_synchronously_without_upkeep() {
    use crate::engine::in_process::task::tests::{settle, spawned};

    let reg = registry(2);
    let engine = enforced_engine("sent.requests");
    let task = spawned(engine.run()).await;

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
        Poll::Pending,
        "observer must not lock Tickets::file inline on the readiness transition thread"
    );
    settle().await;
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "returning worker to Ready must wake waiting ticket promptly via coalesced readiness wake without waiting for the 1s upkeep tick"
    );
    drop(placed);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn basic_worker_breaker_and_stall_hold_and_wake_synchronously() {
    use crate::engine::in_process::task::tests::{settle, spawned};

    let engine = enforced_engine("sent.requests");
    let task = spawned(engine.run()).await;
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
    settle().await;
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "resetting breaker must wake held ticket promptly via coalesced readiness wake"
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
    settle().await;
    assert_eq!(
        wait2.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "clearing stall must wake held ticket promptly via coalesced readiness wake"
    );
    drop(placed);
    task.abort();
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
    let lagged = match follow.events.as_mut().expect("a subscription").try_recv() {
        Err(TryRecvError::Lagged(skipped)) => Err(RecvError::Lagged(skipped)),
        other => panic!("expected Lagged after flooding 1,100 status events, got {other:?}"),
    };
    assert!(engine.tells(&mut follow, lagged));
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "Lagged recovery must reconcile custom worker back to Ready and wake waiters before retained StatusChanged events are drained"
    );
    drain(engine, &mut follow);
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn readiness_recovery_does_not_grant_turn_against_expired_signal() {
    use std::collections::HashMap;

    use smg_worker::{
        load::state::one_rank_load_reqs_only,
        worker::{NamedValue, WorkerLoadResponse},
    };

    use crate::engine::in_process::task::tests::{monitor, settle, spawned};

    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 500 }))
        .expect("valid signal");
    document.signals.insert("held".to_owned(), signal);
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 100,
                "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }],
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
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let w0 = ready_worker("http://sig-0:8000", MODEL);
    let w1 = ready_worker("http://sig-1:8000", MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));

    let report_of = |w0_held: f64, w1_held: f64| {
        let sampled_at = Some(tokio::time::Instant::now().into_std());
        let mk = |val: f64| {
            let mut r = WorkerLoadResponse {
                sampled_at,
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            r.loads[0].values = vec![NamedValue {
                name: "held".into(),
                unit: "tokens".into(),
                value: val,
                age_ms: None,
            }];
            r
        };
        HashMap::from([
            (w0.url().to_owned(), mk(w0_held)),
            (w1.url().to_owned(), mk(w1_held)),
        ])
    };

    let (feed, channel) = monitor(&report_of(100.0, 0.0));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;

    let counted_ceiling = || {
        let mut rows = Vec::new();
        engine.admission_load_limits(|limit| rows.push((limit.workers, limit.ceiling)));
        rows
    };

    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    drop(engine.place(&req).expect("w1 has fresh signal room"));
    assert_eq!(counted_ceiling(), vec![(2, 200.0)]);

    assert!(w1.set_stall(Some(StallReason::Unreachable)));
    assert_eq!(counted_ceiling(), vec![(1, 100.0)]);
    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held after stalling sole open worker, got {other:?}"),
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    tokio::time::advance(Duration::from_millis(600)).await;
    assert!(w1.set_stall(None));
    assert_eq!(
        counted_ceiling(),
        vec![(1, 100.0)],
        "aged-signal recovery must keep w1 excluded before upkeep reconciles expiry"
    );
    settle().await;
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Pending,
        "readiness recovery must not grant a queued turn against an expired signal"
    );

    feed.publish(&report_of(100.0, 0.0));
    settle().await;
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "fresh signal report after recovery must wake waiting ticket"
    );
    let mut use_turn = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    use_turn.priority = -100;
    use_turn.ticket = Some(ticket);
    drop(engine.place(&use_turn).expect("uses fresh turn"));

    assert!(w1.set_stall(Some(StallReason::Unreachable)));
    let ticket2 = match engine.place(&req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held on second stall, got {other:?}"),
    };
    let mut wait2 = pin!(engine.turn(ticket2));
    assert_eq!(wait2.as_mut().poll(&mut cx), Poll::Pending);
    tokio::time::advance(Duration::from_millis(100)).await;
    assert!(w1.set_stall(None));
    assert_eq!(
        counted_ceiling(),
        vec![(1, 100.0)],
        "aged-signal recovery must stay excluded until upkeep reconciles signal age"
    );
    settle().await;
    assert_eq!(
        counted_ceiling(),
        vec![(2, 200.0)],
        "upkeep readiness wake must restore w1 ceiling when signal is fresh"
    );
    assert_eq!(
        wait2.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "readiness recovery while signal is still fresh must wake waiting ticket"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn readiness_observer_does_not_lock_tickets_or_scan_unrelated_pools_inline() {
    use crate::{
        engine::{
            framework::admission::on_worker_load,
            in_process::{
                request::Prompt,
                task::tests::{settle, spawned},
                tickets::tests::at_the_file,
            },
        },
        tracking::lease::ReleaseReason,
    };

    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [
                    { "name": "candidate.in_flight" },
                    { "name": "sent.tokens" }
                ],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "priority": -1,
                "size": 8,
                "timeout_ms": 60_000,
                "order": "first-fit",
                "starvation_threshold_ms": 59_000
            }]
        }
    });
    let admission: Admission = serde_json::from_value(written).expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let task = spawned(engine.run()).await;

    let short_cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_millis(15),
        window_duration: Duration::from_secs(60),
    };
    let make_cb = |u: &str| -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::new(u)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .circuit_breaker_config(short_cb.clone())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let w0_a = make_cb("http://obs-a-0:8000");
    let w1_a = make_cb("http://obs-a-1:8000");
    let list_a = PublishedList::new(Arc::from([Arc::clone(&w0_a), Arc::clone(&w1_a)]));

    let other_model = "model-b";
    let w_b = ready_worker("http://obs-b-0:8000", other_model);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));

    let ten = [1_u32; 10];
    let eight = [1_u32; 8];
    let five = [1_u32; 5];
    let prompt_10 = Prompt {
        tokens: Some(&ten),
        ..Prompt::NONE
    };
    let prompt_8 = Prompt {
        tokens: Some(&eight),
        ..Prompt::NONE
    };
    let prompt_5 = Prompt {
        tokens: Some(&five),
        ..Prompt::NONE
    };

    // Saturate model-b, hold an oversized ticket, then free half so free == 1 while ticket_b still waits;
    // any wake_all pass now scans model-b's sizing pool and calls w_b.load().
    let mut req_b = PlaceRequest::of(other_model, WorkerLists::Single(list_b.lent()));
    req_b.priority = -100;
    req_b.prompt = prompt_5;
    let placed_b = engine.place(&req_b).expect("first half on model-b");
    let placed_b2 = engine.place(&req_b).expect("saturates model-b");
    let mut req_b_wait = PlaceRequest::of(other_model, WorkerLists::Single(list_b.lent()));
    req_b_wait.priority = -100;
    req_b_wait.prompt = prompt_8;
    let ticket_b = match engine.place(&req_b_wait) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-b, got {other:?}"),
    };
    drop(placed_b2);

    // Saturate one worker on model-a, trip the idle worker's breaker, and hold a ticket on model-a.
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.priority = -100;
    req_a.prompt = prompt_10;
    let placed_a = engine
        .place(&req_a)
        .expect("saturates one worker on model-a");
    let idle_a = if placed_a.worker.url() == w0_a.url() {
        Arc::clone(&w1_a)
    } else {
        Arc::clone(&w0_a)
    };
    idle_a.record_circuit_breaker_outcome(false);
    let ticket_a = match engine.place(&req_a) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-a after breaker open, got {other:?}"),
    };
    let mut wait_a = pin!(engine.turn(ticket_a));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait_a.as_mut().poll(&mut cx), Poll::Pending);

    std::thread::sleep(Duration::from_millis(30));

    let touched_file = Arc::new(AtomicUsize::new(0));
    let touched_file_cb = Arc::clone(&touched_file);
    at_the_file(move || {
        touched_file_cb.fetch_add(1, Ordering::SeqCst);
    });
    let other_loads = Arc::new(AtomicUsize::new(0));
    let other_loads_cb = Arc::clone(&other_loads);
    let b_url = w_b.url().to_owned();
    let _load_hook = on_worker_load(move |w| {
        if w.url() == b_url {
            other_loads_cb.fetch_add(1, Ordering::SeqCst);
        }
    });

    // Routing read republishes expired Open -> HalfOpen synchronously.
    let _ = idle_a.routing_state();

    assert_eq!(
        (
            touched_file.load(Ordering::SeqCst),
            other_loads.load(Ordering::SeqCst)
        ),
        (0, 0),
        "WorkerReadinessObserver must not lock Tickets::file or scan unrelated model-b sized pool inline on the routing-read thread"
    );
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Pending,
        "ticket wake must be dispatched asynchronously off the routing-read thread"
    );

    drop(_load_hook);
    settle().await;
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "coalesced upkeep wake must promptly wake waiting ticket after routing read returns"
    );

    engine.give_up(ticket_b, ReleaseReason::ClientGone);
    drop(placed_a);
    drop(placed_b);
    task.abort();
}

#[tokio::test]
async fn status_not_ready_for_custom_worker_does_not_wake_sized_waiters_or_deadlock_upkeep() {
    use std::{
        panic::panic_any,
        sync::{mpsc, Mutex},
    };

    use crate::{
        engine::{
            framework::admission::on_worker_load,
            in_process::{request::Prompt, tickets::tests::at_the_file},
        },
        tracking::lease::ReleaseReason,
    };

    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [
                    { "name": "candidate.in_flight" },
                    { "name": "sent.tokens" }
                ],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "priority": -1,
                "size": 8,
                "timeout_ms": 60_000,
                "order": "first-fit",
                "starvation_threshold_ms": 59_000
            }]
        }
    });
    let admission: Admission = serde_json::from_value(written).expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let reg = Arc::new(Registry::new());
    for at in 0..2 {
        reg.register(without_runtime_state(ready_worker(
            &format!("http://notready-a-{at}:8000"),
            MODEL,
        )))
        .expect("free url");
    }
    engine.set_registry(handed(&reg));
    let follow = started(engine).expect("follows registry");
    let list_a = PublishedList::new(reg.get_all().into());

    let other_model = "model-b";
    let w_b = ready_worker("http://notready-b-0:8000", other_model);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));

    let ten = [1_u32; 10];
    let eight = [1_u32; 8];
    let five = [1_u32; 5];
    let prompt_10 = Prompt {
        tokens: Some(&ten),
        ..Prompt::NONE
    };
    let prompt_8 = Prompt {
        tokens: Some(&eight),
        ..Prompt::NONE
    };
    let prompt_5 = Prompt {
        tokens: Some(&five),
        ..Prompt::NONE
    };

    // Unrelated first-fit queue on model-b with free room and a waiting oversized ticket;
    // any global wake_all locks tickets.file and reads w_b.load() under that mutex.
    let mut req_b = PlaceRequest::of(other_model, WorkerLists::Single(list_b.lent()));
    req_b.priority = -100;
    req_b.prompt = prompt_5;
    let placed_b = engine.place(&req_b).expect("first half on model-b");
    let placed_b2 = engine.place(&req_b).expect("saturates model-b");
    let mut req_b_wait = PlaceRequest::of(other_model, WorkerLists::Single(list_b.lent()));
    req_b_wait.priority = -100;
    req_b_wait.prompt = prompt_8;
    let ticket_b = match engine.place(&req_b_wait) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-b, got {other:?}"),
    };
    let ticket_drop = match engine.place(&req_b_wait) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected second Held on model-b, got {other:?}"),
    };
    drop(placed_b2);

    // Saturate both runtime-less workers on model-a, hold an 8-token ticket, then free half of
    // the second worker so it stays Ready while ticket_a still waits (WAITS set on model-a).
    let mut req_a_full = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a_full.priority = -100;
    req_a_full.prompt = prompt_10;
    let placed_a0 = engine.place(&req_a_full).expect("saturates first worker");
    let mut req_a_half = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a_half.priority = -100;
    req_a_half.prompt = prompt_5;
    let placed_a1 = engine.place(&req_a_half).expect("half-fills second worker");
    let placed_a2 = engine.place(&req_a_half).expect("saturates second worker");
    assert_ne!(placed_a0.worker.url(), placed_a1.worker.url());
    assert_eq!(placed_a1.worker.url(), placed_a2.worker.url());
    let mut req_a_wait = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a_wait.priority = -100;
    req_a_wait.prompt = prompt_8;
    let ticket_a = match engine.place(&req_a_wait) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-a, got {other:?}"),
    };
    drop(placed_a2);

    let second_url = placed_a1.worker.url().to_owned();
    let second_id = reg.get_id_by_url(&second_url).expect("second worker id");
    assert!(reg
        .transition_status(&second_id, WorkerStatus::NotReady)
        .is_some());

    let touched_file = Arc::new(AtomicUsize::new(0));
    let touched_file_cb = Arc::clone(&touched_file);
    let other_loads = Arc::new(AtomicUsize::new(0));
    let other_loads_cb = Arc::clone(&other_loads);
    let b_url = w_b.url().to_owned();
    let pending_turn = Arc::new(Mutex::new(Some(Box::pin(engine.turn(ticket_drop)))));
    let pending_turn_cb = Arc::clone(&pending_turn);
    let rt_handle = tokio::runtime::Handle::current();
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _enter = rt_handle.enter();
        at_the_file(move || {
            touched_file_cb.fetch_add(1, Ordering::SeqCst);
        });
        let _load_hook = on_worker_load(move |w| {
            if w.url() == b_url {
                other_loads_cb.fetch_add(1, Ordering::SeqCst);
                if let Some(turn) = pending_turn_cb.lock().expect("turn lock").take() {
                    panic_any(turn);
                }
            }
        });
        let mut follow = follow;
        drain(engine, &mut follow);
        let _ = tx.send(follow);
    });
    let Ok(mut follow) = rx.recv_timeout(Duration::from_secs(2)) else {
        std::mem::forget((placed_a0, placed_a1, placed_b, pending_turn));
        panic!(
            "NotReady StatusChanged on runtime-less worker must not wake sized waiters or deadlock upkeep"
        );
    };
    handle.join().expect("upkeep thread must not unwind");
    assert_eq!(
        (
            touched_file.load(Ordering::SeqCst),
            other_loads.load(Ordering::SeqCst),
        ),
        (0, 0),
        "NotReady status reconciliation must not lock tickets.file or scan unrelated sized pools"
    );

    // Free the second worker while NotReady (ticket stays Pending), then recover Ready and wake it.
    let mut wait_a = pin!(engine.turn(ticket_a));
    let mut cx = Context::from_waker(Waker::noop());
    drop(placed_a1);
    assert_eq!(wait_a.as_mut().poll(&mut cx), Poll::Pending);
    assert!(reg
        .transition_status(&second_id, WorkerStatus::Ready)
        .is_some());
    drain(engine, &mut follow);
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "Ready status recovery on runtime-less worker must still wake sized waiters"
    );

    drop(pending_turn);
    engine.give_up(ticket_b, ReleaseReason::ClientGone);
    drop(placed_a0);
    drop(placed_b);
}

#[tokio::test]
async fn custom_worker_unbound_max_running_recovery_wakes_fifo_waiter_after_late_load_panic() {
    use std::{
        panic::panic_any,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use crate::engine::framework::admission::on_worker_load;

    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": "load.max_running",
                "metrics": [{ "name": "candidate.in_flight" }],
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
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let reg = Arc::new(Registry::new());
    let w0 = without_runtime_state(ready_worker(&url(0), MODEL));
    let w0_url = w0.url().to_owned();
    let id = reg.register(w0).expect("free url");
    engine.set_registry(handed(&reg));
    let mut follow = started(engine).expect("follows registry");

    let list = PublishedList::new(reg.get_all().into());
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    drop(
        engine
            .place(&req)
            .expect("initial ready worker staffs admission"),
    );

    assert!(reg.transition_status(&id, WorkerStatus::NotReady).is_some());
    drain(engine, &mut follow);

    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held while runtime-less worker is NotReady, got {other:?}"),
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    assert!(reg.transition_status(&id, WorkerStatus::Ready).is_some());
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let url_cb = w0_url.clone();
    let hook = on_worker_load(move |worker| {
        if worker.url() == url_cb {
            let n = calls_cb.fetch_add(1, Ordering::SeqCst);
            if n == 1 {
                panic_any("second worker.load() panics during restate recheck");
            }
        }
    });
    drain(engine, &mut follow);
    drop(hook);

    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "restate reads load() once and panics on the post-CAS judged_with recheck"
    );
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "unbound load.max_running readiness recovery must wake FIFO waiter despite late load panic"
    );

    let mut use_turn = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    use_turn.priority = -100;
    use_turn.ticket = Some(ticket);
    let placed = engine
        .place(&use_turn)
        .expect("granted turn places on recovered worker");
    assert_eq!(placed.worker.url(), w0_url);
    drop(placed);
}
