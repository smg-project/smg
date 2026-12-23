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

#[tokio::test(start_paused = true)]
async fn unrelated_placement_wake_owed_does_not_steal_readiness_wake_or_skip_unobservable_refresh()
{
    use smg_worker::{identity::basic::WorkerType, load::inflight::WorkerLoadGuard};

    use crate::{
        engine::{
            in_process::task::tests::{settle, spawned},
            PairAdmission, PairLists, PartnerClasses,
        },
        tracking::lease::ReleaseReason,
    };

    #[derive(Debug)]
    struct Open;
    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }
        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    let typed_worker = |url: &str, model: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(url)
            .worker_type(worker_type)
            .model(ModelCard::new(model))
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "prefill": [{
                "limit": 1,
                "metrics": [{ "name": "candidate.in_flight" }],
                "reopen_at_percent": 100
            }],
            "decode": [{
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
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let task = spawned(engine.run()).await;

    let prefill_a = without_runtime_state(typed_worker(
        "http://pair-a-prefill-0:8000",
        MODEL,
        WorkerType::Prefill,
    ));
    let decode_a = typed_worker("http://pair-a-decode-0:8000", MODEL, WorkerType::Decode);
    let prefills_a = PublishedList::new(Arc::from([Arc::clone(&prefill_a)]));
    let decodes_a = PublishedList::new(Arc::from([Arc::clone(&decode_a)]));

    let other_model = "model-b";
    let prefill_b = typed_worker(
        "http://pair-b-prefill-0:8000",
        other_model,
        WorkerType::Prefill,
    );
    let decode_b = typed_worker(
        "http://pair-b-decode-0:8000",
        other_model,
        WorkerType::Decode,
    );
    let prefills_b = PublishedList::new(Arc::from([Arc::clone(&prefill_b)]));
    let decodes_b = PublishedList::new(Arc::from([Arc::clone(&decode_b)]));

    let classes = PartnerClasses::number(1, [[0_u32].as_slice()]);
    let req_a = || {
        let mut req = PlaceRequest::of(
            MODEL,
            WorkerLists::Pair(PairLists::of(
                prefills_a.lent(),
                decodes_a.lent(),
                &classes,
                &Open,
            )),
        );
        req.priority = -100;
        req
    };
    let req_b = || {
        let mut req = PlaceRequest::of(
            other_model,
            WorkerLists::Pair(PairLists::of(
                prefills_b.lent(),
                decodes_b.lent(),
                &classes,
                &Open,
            )),
        );
        req.priority = -100;
        req
    };

    // Staff model-a and model-b pairs.
    drop(engine.place(&req_a()).expect("staffs model-a pair"));
    drop(engine.place(&req_b()).expect("staffs model-b pair"));

    // Drain model-a decode so model-a queues a FIFO pair ticket.
    decode_a.set_status(WorkerStatus::Draining);
    let ticket_a = match engine.place(&req_a()) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-a while decode is draining, got {other:?}"),
    };
    let mut wait_a = pin!(engine.turn(ticket_a));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait_a.as_mut().poll(&mut cx), Poll::Pending);

    // Runtime-less prefill acquires an external candidate.in_flight guard (unobservable).
    let external_prefill_load = WorkerLoadGuard::with_key(Arc::clone(&prefill_a), None);

    // Decode recovers Ready -> signals coalesced readiness wake (upkeep has not run yet).
    decode_a.set_status(WorkerStatus::Ready);

    // Unrelated model-b pair placement runs wake_owed inline: must NOT consume the
    // readiness wake bit or call tickets.woken (refresh=false) against stale prefill_a.
    drop(engine.place(&req_b()).expect("unrelated model-b placement"));
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Pending,
        "unrelated placement wake_owed must not consume readiness wake and grant a pair turn against stale unobservable prefill load"
    );

    // Upkeep now runs admitted_readiness_wake -> tickets.reported (refresh=true), which
    // refreshes unobservable prefill_a and still keeps ticket_a Pending while prefill is full.
    settle().await;
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Pending,
        "admitted_readiness_wake must refresh unobservable prefill load before granting turn"
    );

    // Dropping the external prefill load and running sweep/reported grants ticket_a.
    drop(external_prefill_load);
    engine.sweep(tokio::time::Instant::now().into_std());
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "ticket_a must wake once external prefill load clears"
    );
    engine.give_up(ticket_a, ReleaseReason::ClientGone);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn manually_driven_engine_wakes_ticket_on_readiness_recovery_before_timeout() {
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
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 100 }]
        }
    });
    let admission: Admission = serde_json::from_value(written).expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    // Manually driven engine: no `engine.run()` task is spawned.
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let w0 = ready_worker("http://manual-0:8000", MODEL);
    let w1 = ready_worker("http://manual-1:8000", MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let idle = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };
    idle.set_status(WorkerStatus::Draining);

    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held while idle worker is draining, got {other:?}"),
    };
    let start = tokio::time::Instant::now();
    let recover = async {
        sleep(Duration::from_millis(10)).await;
        idle.set_status(WorkerStatus::Ready);
    };
    let (turn, ()) = tokio::join!(engine.turn(ticket), recover);
    assert_eq!(
        turn,
        Turn::Now,
        "manually driven engine without engine.run() must wake waiting local turn on readiness recovery before timeout"
    );
    assert!(
        start.elapsed() < Duration::from_millis(100),
        "turn must wake at 10ms recovery rather than waiting for 100ms timeout (elapsed={:?})",
        start.elapsed()
    );
    drop(placed);
}

#[tokio::test]
async fn tickets_wake_orders_and_wake_one_defer_load_panic_payload_drops_until_file_unlocks() {
    use std::{
        panic::panic_any,
        sync::{mpsc, Mutex},
    };

    use crate::{
        engine::{framework::admission::on_worker_load, in_process::request::Prompt},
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

    let w0 = ready_worker("http://file-defer-0:8000", MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let five = [1_u32; 5];
    let eight = [1_u32; 8];
    let mut req_5 = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req_5.priority = -100;
    req_5.prompt = Prompt {
        tokens: Some(&five),
        ..Prompt::NONE
    };
    let mut req_8 = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req_8.priority = -100;
    req_8.prompt = Prompt {
        tokens: Some(&eight),
        ..Prompt::NONE
    };

    let p1 = engine.place(&req_5).expect("half-fills worker");
    let p2 = engine.place(&req_5).expect("saturates worker");
    let ticket_wait = match engine.place(&req_8) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held waiter, got {other:?}"),
    };
    let ticket_drop_orders = match engine.place(&req_8) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held drop-orders ticket, got {other:?}"),
    };
    let id_orders = ticket_drop_orders.id;
    let ticket_drop_one = match engine.place(&req_8) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held drop-one ticket, got {other:?}"),
    };
    let id_one = ticket_drop_one.id;
    drop(p2);

    let rt_handle = tokio::runtime::Handle::current();

    // 1. Tickets::wake_orders (via tickets.reported) must defer load panic payload drop past file unlock.
    assert!(engine.tickets.waiter(id_orders).is_some());
    let pending_orders = Arc::new(Mutex::new(Some(Box::pin(engine.turn(ticket_drop_orders)))));
    let pending_orders_cb = Arc::clone(&pending_orders);
    let url_orders = w0.url().to_owned();
    let (tx1, rx1) = mpsc::channel();
    let h1 = std::thread::spawn(move || {
        let _enter = rt_handle.enter();
        let _hook = on_worker_load(move |w| {
            if w.url() == url_orders {
                let turn = pending_orders_cb.lock().expect("lock").take();
                if let Some(turn) = turn {
                    panic_any(turn);
                }
            }
        });
        let doc = engine.in_force();
        engine.tickets.reported(&*doc, std::time::Instant::now());
        let _ = tx1.send(());
    });
    if rx1.recv_timeout(Duration::from_secs(2)).is_err() {
        std::mem::forget((p1, pending_orders));
        panic!("Tickets::wake_orders deadlocked dropping load-panic payload while holding file");
    }
    h1.join().expect("wake_orders thread must not unwind");
    assert!(
        pending_orders.lock().expect("lock").is_none(),
        "panic payload must have been triggered and dropped after file unlock"
    );
    assert!(
        engine.tickets.waiter(id_orders).is_none(),
        "deferred wake_orders panic payload must be dropped so Leaving unfiles its ticket"
    );

    // Clear the latched load_panicked flag before testing wake_one.
    engine.sweep(std::time::Instant::now());

    // 2. Tickets::wake_one must likewise defer load panic payload drop past file unlock.
    assert!(engine.tickets.waiter(id_one).is_some());
    let rt_handle2 = tokio::runtime::Handle::current();
    let pending_one = Arc::new(Mutex::new(Some(Box::pin(engine.turn(ticket_drop_one)))));
    let pending_one_cb = Arc::clone(&pending_one);
    let url_one = w0.url().to_owned();
    let (tx2, rx2) = mpsc::channel();
    let h2 = std::thread::spawn(move || {
        let _enter = rt_handle2.enter();
        let _hook = on_worker_load(move |w| {
            if w.url() == url_one {
                let turn = pending_one_cb.lock().expect("lock").take();
                if let Some(turn) = turn {
                    panic_any(turn);
                }
            }
        });
        let doc = engine.in_force();
        let room = doc
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .load_limits(0, MODEL)
            .expect("room");
        engine
            .tickets
            .wake_one((&room, MODEL), &*doc, std::time::Instant::now());
        let _ = tx2.send(());
    });
    if rx2.recv_timeout(Duration::from_secs(2)).is_err() {
        std::mem::forget((p1, pending_one));
        panic!("Tickets::wake_one deadlocked dropping load-panic payload while holding file");
    }
    h2.join().expect("wake_one thread must not unwind");
    assert!(
        pending_one.lock().expect("lock").is_none(),
        "wake_one panic payload must have been triggered and dropped after file unlock"
    );
    assert!(
        engine.tickets.waiter(id_one).is_none(),
        "deferred wake_one panic payload must be dropped so Leaving unfiles its ticket"
    );

    engine.give_up(ticket_wait, ReleaseReason::ClientGone);
    drop(p1);
}

fn sent_engine_with_timeout(timeout_ms: u32) -> &'static InProcess {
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
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": timeout_ms }]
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

#[tokio::test]
async fn manual_turn_synchronous_waker_calling_admission_load_limits_does_not_deadlock_sweep() {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        task::Wake,
        time::Instant,
    };

    struct LimitWaker {
        engine: &'static InProcess,
        wakes: Arc<AtomicUsize>,
    }

    impl Wake for LimitWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.wakes.fetch_add(1, Ordering::SeqCst);
            self.engine.admission_load_limits(|_| {});
        }
    }

    let engine = enforced_engine("sent.requests");
    let short_cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_millis(15),
        window_duration: Duration::from_secs(60),
    };
    let make_cb = |url: &str| -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::new(url)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .circuit_breaker_config(short_cb.clone())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let w0 = make_cb("http://sync-wake-0:8000");
    let w1 = make_cb("http://sync-wake-1:8000");
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let idle = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };
    idle.record_circuit_breaker_outcome(false);
    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held while breaker is open, got {other:?}"),
    };

    let wakes = Arc::new(AtomicUsize::new(0));
    let waker = Waker::from(Arc::new(LimitWaker {
        engine,
        wakes: Arc::clone(&wakes),
    }));
    let mut cx = Context::from_waker(&waker);
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    std::thread::sleep(Duration::from_millis(30));

    let rt_handle = tokio::runtime::Handle::current();
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _enter = rt_handle.enter();
        engine.sweep(Instant::now());
        let _ = tx.send(());
    });
    if rx.recv_timeout(Duration::from_secs(2)).is_err() {
        std::mem::forget((placed, turn));
        panic!("manual sweep deadlocked invoking synchronous turn waker while holding kept");
    }
    handle.join().expect("sweep thread must not unwind");
    assert!(
        wakes.load(Ordering::SeqCst) >= 1,
        "synchronous turn waker must run outside kept"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn run_start_takes_over_readiness_notifications_from_prior_manual_turn() {
    use crate::engine::in_process::task::tests::{settle, spawned};

    let engine = enforced_engine("sent.requests");
    let w0_a = ready_worker("http://handoff-start-a0:8000", MODEL);
    let w1_a = ready_worker("http://handoff-start-a1:8000", MODEL);
    let list_a = PublishedList::new(Arc::from([Arc::clone(&w0_a), Arc::clone(&w1_a)]));
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.priority = -100;
    let placed_a = engine.place(&req_a).expect("model-a first worker free");
    let idle_a = if placed_a.worker.url() == w0_a.url() {
        Arc::clone(&w1_a)
    } else {
        Arc::clone(&w0_a)
    };
    idle_a.set_status(WorkerStatus::Draining);
    let ticket_a = match engine.place(&req_a) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-a, got {other:?}"),
    };

    let mut cx = Context::from_waker(Waker::noop());
    let mut wait_a = pin!(engine.turn(ticket_a));
    assert_eq!(wait_a.as_mut().poll(&mut cx), Poll::Pending);
    settle().await;

    let run_task = spawned(engine.run()).await;

    let other_model = "model-b";
    let w0_b = ready_worker("http://handoff-start-b0:8000", other_model);
    let w1_b = ready_worker("http://handoff-start-b1:8000", other_model);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w0_b), Arc::clone(&w1_b)]));
    let mut req_b = PlaceRequest::of(other_model, WorkerLists::Single(list_b.lent()));
    req_b.priority = -100;
    let placed_b = engine.place(&req_b).expect("model-b first worker free");
    let idle_b = if placed_b.worker.url() == w0_b.url() {
        Arc::clone(&w1_b)
    } else {
        Arc::clone(&w0_b)
    };
    idle_b.set_status(WorkerStatus::Draining);
    let ticket_b = match engine.place(&req_b) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-b, got {other:?}"),
    };
    let mut wait_b = pin!(engine.turn(ticket_b));
    assert_eq!(wait_b.as_mut().poll(&mut cx), Poll::Pending);

    // Recover model-b without ever polling wait_a again or advancing paused time to the 1s tick.
    idle_b.set_status(WorkerStatus::Ready);
    settle().await;
    assert_eq!(
        wait_b.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "starting engine.run() must take over readiness notifications from a prior manual turn"
    );

    drop(placed_a);
    drop(placed_b);
    run_task.abort();
}

#[tokio::test(start_paused = true)]
async fn run_stop_rearms_readiness_relay_for_already_parked_turns() {
    use crate::engine::in_process::task::tests::{settle, spawned};

    let engine = sent_engine_with_timeout(100);
    let run_task = spawned(engine.run()).await;

    let w0 = ready_worker("http://handoff-stop-0:8000", MODEL);
    let w1 = ready_worker("http://handoff-stop-1:8000", MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let idle = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };
    idle.set_status(WorkerStatus::Draining);
    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held while idle worker is draining, got {other:?}"),
    };

    let start = tokio::time::Instant::now();
    #[expect(clippy::disallowed_methods, reason = "joined before test end")]
    let turn_task = tokio::spawn(engine.turn(ticket));
    settle().await;

    run_task.abort();
    let _ = run_task.await;

    sleep(Duration::from_millis(10)).await;
    idle.set_status(WorkerStatus::Ready);
    let turn = turn_task.await.expect("turn task joins");
    assert_eq!(
        turn,
        Turn::Now,
        "stopping engine.run() must hand off readiness listening so already-parked turns still wake"
    );
    assert!(
        start.elapsed() < Duration::from_millis(100),
        "turn must wake at 10ms recovery rather than timing out at 100ms (elapsed={:?})",
        start.elapsed()
    );
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn expired_manual_turn_returns_waited_even_when_readiness_recovers_before_poll() {
    let engine = sent_engine_with_timeout(100);
    let w0 = ready_worker("http://expired-manual-0:8000", MODEL);
    let w1 = ready_worker("http://expired-manual-1:8000", MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let idle = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };
    idle.set_status(WorkerStatus::Draining);

    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held ticket, got {other:?}"),
    };
    let mut cx = Context::from_waker(Waker::noop());
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    tokio::time::advance(Duration::from_millis(150)).await;
    idle.set_status(WorkerStatus::Ready);
    assert!(
        matches!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Waited { .. })),
        "expired ticket with no prior grant must return Turn::Waited instead of granting itself a turn"
    );
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn granted_manual_turn_preserves_turn_now_after_deadline_passes() {
    use crate::engine::in_process::task::tests::settle;

    let engine = sent_engine_with_timeout(100);
    let w0 = ready_worker("http://granted-manual-0:8000", MODEL);
    let w1 = ready_worker("http://granted-manual-1:8000", MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let idle = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };
    idle.set_status(WorkerStatus::Draining);

    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held ticket, got {other:?}"),
    };
    let mut cx = Context::from_waker(Waker::noop());
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    tokio::time::advance(Duration::from_millis(10)).await;
    idle.set_status(WorkerStatus::Ready);
    settle().await;
    tokio::time::advance(Duration::from_millis(150)).await;
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "already-recorded grant must be preserved even after deadline passes"
    );
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn manual_turn_poll_dispatches_readiness_off_request_path_without_inline_scan() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::{
        engine::{
            framework::admission::on_worker_load,
            in_process::{request::Prompt, task::tests::settle, tickets::tests::at_the_file},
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

    let other_model = "model-b";
    let w_b = ready_worker("http://manual-offpath-b0:8000", other_model);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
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

    let w0_a = ready_worker("http://manual-offpath-a0:8000", MODEL);
    let w1_a = ready_worker("http://manual-offpath-a1:8000", MODEL);
    let list_a = PublishedList::new(Arc::from([Arc::clone(&w0_a), Arc::clone(&w1_a)]));
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.priority = -100;
    req_a.prompt = prompt_10;
    let placed_a = engine.place(&req_a).expect("saturates one model-a worker");
    let idle_a = if placed_a.worker.url() == w0_a.url() {
        Arc::clone(&w1_a)
    } else {
        Arc::clone(&w0_a)
    };
    idle_a.set_status(WorkerStatus::Draining);
    let ticket_a = match engine.place(&req_a) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-a, got {other:?}"),
    };

    let mut cx = Context::from_waker(Waker::noop());
    let mut wait_a = pin!(engine.turn(ticket_a));
    assert_eq!(wait_a.as_mut().poll(&mut cx), Poll::Pending);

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

    idle_a.set_status(WorkerStatus::Ready);
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Pending,
        "polling a manual turn must not run wake_readiness inline on the caller's poll"
    );
    assert_eq!(
        (
            touched_file.load(Ordering::SeqCst),
            other_loads.load(Ordering::SeqCst)
        ),
        (0, 0),
        "polling a manual turn must not lock Tickets::file or scan unrelated model-b loads inline"
    );

    drop(_load_hook);
    settle().await;
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "engine-owned readiness relay must wake the manual turn off the request path"
    );

    engine.give_up(ticket_b, ReleaseReason::ClientGone);
    drop(placed_a);
    drop(placed_b);
}

#[tokio::test]
async fn lag_readiness_scan_applies_losses_before_recoveries_for_concurrent_pair_wake() {
    use std::{sync::mpsc, thread};

    use smg_worker::{identity::basic::WorkerType, test_support::count_worker_reads};
    use tokio::runtime::Handle;

    use crate::{
        engine::{
            framework::admission::{clear_set_step, on_set_step},
            PairAdmission, PairLists, PartnerClasses,
        },
        tracking::lease::ReleaseReason,
    };

    #[derive(Debug)]
    struct Open;
    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }
        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    struct ClearSetStep;
    impl Drop for ClearSetStep {
        fn drop(&mut self) {
            clear_set_step();
        }
    }

    let typed_worker = |url: &str, model: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(url)
            .worker_type(worker_type)
            .model(ModelCard::new(model))
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    let other_model = "model-b";
    let prefill_b = typed_worker("http://lag-pair-b-p:8000", other_model, WorkerType::Prefill);
    let decode_b = typed_worker("http://lag-pair-b-d:8000", other_model, WorkerType::Decode);
    let pb_key = (worker_id(&*prefill_b), 0_u16);
    let db_key = (worker_id(&*decode_b), 0_u16);

    // Pick model-a URLs whose FxHashMap iteration order visits decode_a before prefill_a.
    let (raw_prefill_a, raw_decode_a) = (0_u32..1_000)
        .find_map(|suffix| {
            let p = typed_worker(
                &format!("http://lag-pair-a-p-{suffix}:8000"),
                MODEL,
                WorkerType::Prefill,
            );
            let d = typed_worker(
                &format!("http://lag-pair-a-d-{suffix}:8000"),
                MODEL,
                WorkerType::Decode,
            );
            let pa_key = (worker_id(&*p), 0_u16);
            let da_key = (worker_id(&*d), 0_u16);
            let mut probe = FxHashMap::default();
            for key in [pa_key, da_key, pb_key, db_key] {
                probe.insert(key, ());
            }
            let pos = |target| probe.keys().position(|&k| k == target).expect("present");
            (pos(da_key) < pos(pa_key)).then_some((p, d))
        })
        .expect("found URLs with decode_a ordered before prefill_a");

    let decode_reads = Arc::new(AtomicUsize::new(0));
    let prefill_a = without_runtime_state(raw_prefill_a);
    let decode_a = count_worker_reads(
        without_runtime_state(raw_decode_a),
        Arc::clone(&decode_reads),
    );

    let reg = Arc::new(Registry::new());
    let prefill_a_id = reg.register(Arc::clone(&prefill_a)).expect("free url");
    let decode_a_id = reg.register(Arc::clone(&decode_a)).expect("free url");
    reg.register(Arc::clone(&prefill_b)).expect("free url");
    reg.register(Arc::clone(&decode_b)).expect("free url");

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "prefill": [{
                "limit": 1,
                "metrics": [{ "name": "sent.requests" }],
                "reopen_at_percent": 100
            }],
            "decode": [{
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
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    engine.set_registry(handed(&reg));
    let mut follow = started(engine).expect("follows registry");

    let prefills_a = PublishedList::new(Arc::from([Arc::clone(&prefill_a)]));
    let decodes_a = PublishedList::new(Arc::from([Arc::clone(&decode_a)]));
    let prefills_b = PublishedList::new(Arc::from([Arc::clone(&prefill_b)]));
    let decodes_b = PublishedList::new(Arc::from([Arc::clone(&decode_b)]));
    let classes = PartnerClasses::number(1, [[0_u32].as_slice()]);
    let req_a = || {
        let mut req = PlaceRequest::of(
            MODEL,
            WorkerLists::Pair(PairLists::of(
                prefills_a.lent(),
                decodes_a.lent(),
                &classes,
                &Open,
            )),
        );
        req.priority = -100;
        req
    };
    let req_b = || {
        let mut req = PlaceRequest::of(
            other_model,
            WorkerLists::Pair(PairLists::of(
                prefills_b.lent(),
                decodes_b.lent(),
                &classes,
                &Open,
            )),
        );
        req.priority = -100;
        req
    };

    drop(engine.place(&req_a()).expect("staffs model-a pair"));
    let placed_b = engine.place(&req_b()).expect("saturates model-b pair");
    let ticket_b = match engine.place(&req_b()) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on saturated model-b, got {other:?}"),
    };
    let mut wait_b = pin!(engine.turn(ticket_b));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait_b.as_mut().poll(&mut cx), Poll::Pending);

    assert!(reg
        .transition_status(&decode_a_id, WorkerStatus::Draining)
        .is_some());
    drain(engine, &mut follow);
    let ticket_a = match engine.place(&req_a()) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-a while decode drains, got {other:?}"),
    };
    let mut wait_a = pin!(engine.turn(ticket_a));
    assert_eq!(wait_a.as_mut().poll(&mut cx), Poll::Pending);

    assert!(reg
        .transition_status(&prefill_a_id, WorkerStatus::Draining)
        .is_some());
    for turn in 0..1_100 {
        let status = if turn % 2 == 0 {
            WorkerStatus::NotReady
        } else {
            WorkerStatus::Ready
        };
        assert!(reg.transition_status(&decode_a_id, status).is_some());
    }
    let lagged = match follow.events.as_mut().expect("a subscription").try_recv() {
        Err(TryRecvError::Lagged(skipped)) => Err(RecvError::Lagged(skipped)),
        other => panic!("expected Lagged after flooding status events, got {other:?}"),
    };

    decode_reads.store(0, Ordering::SeqCst);

    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let rt_handle = Handle::current();

    let steps = Arc::new(AtomicUsize::new(0));
    let first_decode_reads = Arc::new(AtomicUsize::new(0));
    let wake_triggered = Arc::new(AtomicBool::new(false));
    let steps_cb = Arc::clone(&steps);
    let first_decode_cb = Arc::clone(&first_decode_reads);
    let decode_reads_cb = Arc::clone(&decode_reads);
    let wake_triggered_cb = Arc::clone(&wake_triggered);

    thread::scope(|scope| {
        scope.spawn(move || {
            let _entered = rt_handle.enter();
            if go_rx.recv().is_ok() {
                drop(placed_b);
                let _ = done_tx.send(());
            }
        });

        let _clear = ClearSetStep;
        on_set_step(move || {
            let step = steps_cb.fetch_add(1, Ordering::SeqCst) + 1;
            if step == 1 {
                first_decode_cb.store(decode_reads_cb.load(Ordering::SeqCst), Ordering::SeqCst);
            } else if step == 2 {
                wake_triggered_cb.store(true, Ordering::SeqCst);
                go_tx.send(()).expect("signal concurrent release");
                done_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("concurrent model-b release must not block on Admitted::kept");
            }
        });

        assert!(engine.tells(&mut follow, lagged));
    });

    assert!(
        wake_triggered.load(Ordering::SeqCst),
        "lag scan must restate both changed workers and trigger the concurrent wake"
    );
    assert!(
        first_decode_reads.load(Ordering::SeqCst) >= 1,
        "FxHashMap scan must visit decode_a before prefill_a"
    );
    assert_eq!(
        wait_b.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "concurrent model-b release must run tickets.woken during the lag scan"
    );
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Pending,
        "concurrent FIFO pair wake during lag scan must not book both pools against drained prefill"
    );

    assert!(reg
        .transition_status(&prefill_a_id, WorkerStatus::Ready)
        .is_some());
    drain(engine, &mut follow);
    assert_eq!(
        wait_a.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "model-a pair ticket must wake once prefill recovers Ready"
    );

    engine.give_up(ticket_a, ReleaseReason::ClientGone);
    engine.give_up(ticket_b, ReleaseReason::ClientGone);
}
