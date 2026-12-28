use std::{
    future::Future,
    panic::panic_any,
    pin::pin,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use serde_json::json;
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::basic::{BasicWorker, WorkerLoadGuard},
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    runtime::StallReason,
    test_support::{count_worker_reads, no_health_check, without_runtime_state},
    worker::{NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::{
    document::spec::Admission,
    engine::{
        decision::Decision,
        framework::admission::on_join_runtime_state,
        in_process::{tickets::tests::take_wake, WorkerLists},
        PlaceRequest, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::{Placed, Placement},
};

fn enforced_spec(generation: u64, limit: u32, metric: &str) -> AppliedSpec {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = generation;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": limit,
                "metrics": [{ "name": metric }],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 32, "timeout_ms": 60_000 }]
        }
    });
    let admission: Admission = serde_json::from_value(written).expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec")
}

fn enforced_engine(limit: u32, metric: &str) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(enforced_spec(2, limit, metric))))
}

fn spawn_engine(engine: &'static InProcess) -> tokio::task::JoinSet<()> {
    let mut tasks = tokio::task::JoinSet::new();
    tasks.spawn(engine.run());
    tasks
}

fn breaker_basic_worker(url: &str) -> Arc<BasicWorker> {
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

fn held_signal_snapshot(rows: &[(&Arc<dyn Worker>, f64)], at: Instant) -> Arc<LoadSnapshot> {
    let entries = rows
        .iter()
        .map(|(w, val)| {
            let mut resp = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            resp.loads[0].values = vec![NamedValue {
                name: "held".into(),
                unit: "tokens".into(),
                value: *val,
                age_ms: None,
            }];
            (w.url().to_owned(), resp)
        })
        .collect();
    LoadSnapshot::from_loads_for_test(entries)
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn in_process_off_path_recovery_wakes_held_ticket_without_sweep() {
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = breaker_basic_worker(&url(1));
    let list = PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1) as Arc<dyn Worker>,
    ]));
    let engine = enforced_engine(1, "sent.requests");
    let mut task = spawn_engine(engine);
    tokio::task::yield_now().await;

    let req = || {
        let mut r = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
        r.priority = -100;
        r
    };

    drop(engine.place(&req()).expect("prime"));
    w1.set_status(WorkerStatus::NotReady);
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;

    let held_w0 = engine.place(&req()).expect("w0 takes 1/1");
    let Err(Unplaced::Held(ticket)) = engine.place(&req()) else {
        panic!("second arrival must hold while w1 is NotReady and w0 is at 1/1");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    // Recover w1 without advancing the 1 s sweep timer: orders_wake reopens w1 off-path.
    w1.set_status(WorkerStatus::Ready);
    let woken = tokio::time::timeout(Duration::from_millis(50), turn)
        .await
        .expect("off-path recovery must wake held ticket before the 1 s sweep");
    assert_eq!(woken, Turn::Now);
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(ticket),
                ..req()
            })
            .expect("turned ticket places on recovered w1"),
    );

    // Breaker reset and stall clear also reopen off-path without waiting for the 1 s sweep.
    w1.record_outcome(503);
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;
    let Err(Unplaced::Held(cb_ticket)) = engine.place(&req()) else {
        panic!("must hold while w1 breaker is open");
    };
    let cb_turn = engine.turn(cb_ticket);
    w1.reset_circuit_breaker();
    assert_eq!(
        tokio::time::timeout(Duration::from_millis(50), cb_turn)
            .await
            .expect("breaker recovery must wake off-path"),
        Turn::Now
    );
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(cb_ticket),
                ..req()
            })
            .expect("breaker-recovered ticket places on w1"),
    );

    assert!(w1.set_stall(Some(StallReason::Unreachable)));
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;
    let Err(Unplaced::Held(stall_ticket)) = engine.place(&req()) else {
        panic!("must hold while w1 is stalled");
    };
    let stall_turn = engine.turn(stall_ticket);
    assert!(w1.set_stall(None));
    assert_eq!(
        tokio::time::timeout(Duration::from_millis(50), stall_turn)
            .await
            .expect("stall recovery must wake off-path"),
        Turn::Now
    );
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(stall_ticket),
                ..req()
            })
            .expect("stall-recovered ticket places on w1"),
    );

    drop(held_w0);
    task.abort_all();
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reloaded_spec_off_path_recovery_wakes_held_ticket_without_sweep() {
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    let engine = enforced_engine(1, "sent.requests");
    let mut task = spawn_engine(engine);
    tokio::task::yield_now().await;

    engine
        .apply(enforced_spec(3, 1, "sent.requests"))
        .expect("reload applies");
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let req = || {
        let mut r = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
        r.priority = -100;
        r
    };

    drop(engine.place(&req()).expect("prime"));
    w1.set_status(WorkerStatus::NotReady);
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;

    let held_w0 = engine.place(&req()).expect("w0 1/1");
    let Err(Unplaced::Held(ticket)) = engine.place(&req()) else {
        panic!("must hold after reload");
    };
    let turn = engine.turn(ticket);
    w1.set_status(WorkerStatus::Ready);
    assert_eq!(
        tokio::time::timeout(Duration::from_millis(50), turn)
            .await
            .expect("reloaded Admitted must share orders_wake for off-path recovery"),
        Turn::Now
    );

    drop(held_w0);
    task.abort_all();
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn off_path_recovery_closes_peer_expired_signal_before_waking_tickets() {
    let mut document = PolicySpec::preset("round_robin").expect("preset");
    document.generation = 2;
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 500 }))
        .expect("valid signal");
    document.signals.insert("held".to_owned(), signal);
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 1,
                "metrics": [
                    { "name": "signal.held" },
                    { "name": "sent.requests" }
                ],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 16, "timeout_ms": 60_000 }]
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

    let w_a = ready_worker(&url(0), MODEL);
    let w_b = ready_worker(&url(1), "model-b");
    let list_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    let req_a = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
    };
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
    };

    let t0 = tokio::time::Instant::now().into_std();
    let snap = held_signal_snapshot(&[(&w_a, 0.0), (&w_b, 0.0)], t0);
    engine.reported(&snap, t0);
    drop(engine.place(&req_a).expect("staffs model-a"));
    drop(engine.place(&req_b).expect("staffs model-b"));
    engine.reported(&snap, t0);

    // Close w_b via sweep while w_a remains open with valid_through = t0 + 500ms.
    w_b.set_status(WorkerStatus::NotReady);
    engine.upkeep(t0 + Duration::from_millis(100));

    // Advance past w_a's 500ms max_age_ms, recover w_b, and run wake_tickets:
    // admitted_readiness_wake must refresh due w_a before restated_readiness wakes tickets.
    tokio::time::advance(Duration::from_millis(600)).await;
    w_b.set_status(WorkerStatus::Ready);
    engine.wake_tickets(tokio::time::Instant::now().into_std());

    let mut model_a_workers = None;
    engine.admission_load_limits(|u| {
        if u.model == MODEL {
            model_a_workers = Some(u.workers);
        }
    });
    assert_eq!(
        model_a_workers,
        Some(0),
        "admitted_readiness_wake must call admitted.refresh so expired peer signals close"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn non_reopening_readiness_wake_still_drains_deferred_ticket_orders() {
    const OTHER: &str = "other";
    let mut document = PolicySpec::preset("round_robin").expect("preset");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 2,
                "metrics": [{ "name": "candidate.in_flight" }],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": -10, "size": 8, "timeout_ms": 60_000, "limit_percent": 100 },
                {
                    "priority": -100,
                    "size": 8,
                    "timeout_ms": 100,
                    "starvation_threshold_ms": 60,
                    "limit_percent": 50
                }
            ]
        }
    });
    let admission: Admission = serde_json::from_value(written).expect("admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let a0 = without_runtime_state(ready_worker(&url(0), MODEL));
    let a1 = without_runtime_state(ready_worker(&url(1), MODEL));
    let list_a = PublishedList::new(Arc::from([Arc::clone(&a0), Arc::clone(&a1)]));

    let b0 = ready_worker(&url(2), OTHER);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&b0)]));

    let placed_guard = |p: Placement<'_>| {
        let worker = Arc::clone(&p.worker);
        let side = Box::new(p.kept().sides().0);
        Placed::by_engine(worker, Some(side), None).guard(None)
    };
    let place_a = |priority: i32| {
        engine.place(&PlaceRequest {
            priority,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
        })
    };
    let place_b = || {
        engine.place(&PlaceRequest {
            priority: -10,
            ..PlaceRequest::of(OTHER, WorkerLists::Single(list_b.lent()))
        })
    };

    drop(placed_guard(place_a(-10).expect("staffs model-a")));
    let ga0 = WorkerLoadGuard::with_key(Arc::clone(&a0), None);
    let ga1 = WorkerLoadGuard::with_key(Arc::clone(&a1), None);

    drop(placed_guard(place_b().expect("staffs model-b")));
    let _gb0 = WorkerLoadGuard::with_key(Arc::clone(&b0), None);
    let _gb1 = WorkerLoadGuard::with_key(Arc::clone(&b0), None);
    b0.set_status(WorkerStatus::NotReady);
    engine.upkeep(tokio::time::Instant::now().into_std());

    let decide_held_a = |priority: i32, seed: u64| {
        let mut req = request();
        req.facts.priority = priority;
        req.facts.seed = seed;
        let asks = Asks::of(req, Some(&list_a));
        let now = tokio::time::Instant::now().into_std();
        let answer = engine.decide_at(&asks, || now).expect("a decision");
        let (outcome, _) = answer.whole().expect("a held decision");
        match outcome.decision {
            Decision::Queue(queue) => Ticket {
                id: queue.ticket,
                max_wait_micros: queue.max_wait_micros,
            },
            other => panic!("expected queued ticket, got {other:?}"),
        }
    };

    let wake_orders = engine.ticket_wake();
    let _head = decide_held_a(-100, 1);
    tokio::time::advance(Duration::from_millis(40)).await;
    let follower = decide_held_a(-100, 2);
    tokio::time::advance(Duration::from_millis(20)).await;
    let _third = decide_held_a(-100, 3);
    assert!(take_wake(&wake_orders));

    drop((ga0, ga1));
    // Recover full b0 (still at 2/2 -> restated_readiness returns reopened=false).
    b0.set_status(WorkerStatus::Ready);
    assert!(take_wake(&wake_orders));

    let mut turn = pin!(engine.turn(follower));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    engine.wake_tickets(tokio::time::Instant::now().into_std());
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "wake_tickets must still run wake_deferred_orders when admitted_readiness_wake returns false"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn sweep_replacement_runtime_state_panic_still_runs_tickets_sweep() {
    let engine = enforced_engine(1, "sent.requests");

    let w1 = ready_worker("http://sweep-rebind-ip:8000", MODEL);
    let w2 = ready_worker("http://sweep-rebind-ip:8000", MODEL);
    let list1 = PublishedList::new(Arc::from([Arc::clone(&w1)]));
    let list2 = PublishedList::new(Arc::from([Arc::clone(&w2)]));
    let other = ready_worker("http://unrelated-model:8000", "other");
    let list_other = PublishedList::new(Arc::from([Arc::clone(&other)]));

    let req1 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list1.lent()))
    };
    let req2 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list2.lent()))
    };
    drop(engine.place(&req1).expect("staffs list1"));
    drop(engine.place(&req2).expect("rebinds to list2"));

    let req_other = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("other", WorkerLists::Single(list_other.lent()))
    };
    drop(engine.place(&req_other).expect("staffs other"));
    other.set_status(WorkerStatus::NotReady);
    let t1 = Instant::now() + Duration::from_secs(1);
    engine.upkeep(t1);
    let Err(Unplaced::Held(unrelated)) = engine.place(&req_other) else {
        panic!("unrelated ticket must hold while other is NotReady");
    };
    let mut turn = pin!(engine.turn(unrelated));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    // Recover `other` without spawning `engine.run()` so only `upkeep`'s `tickets.sweep` can wake it.
    other.set_status(WorkerStatus::Ready);
    drop(list2);
    let before = engine.upkeep_faults();
    {
        let _hook = on_join_runtime_state(|_| {
            panic_any("simulated sweep replacement runtime_state panic");
        });
        engine.upkeep(t1 + Duration::from_secs(1));
    }
    assert_eq!(engine.upkeep_faults(), before + 1);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "tickets.sweep must still run and wake unrelated tickets when replacement runtime_state panics"
    );
    drop((list1, list_other));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn expired_signal_recovery_stays_closed_and_request_refresh_stays_due_only() {
    let mut document = PolicySpec::preset("round_robin").expect("preset");
    document.generation = 2;
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 500 }))
        .expect("valid signal");
    document.signals.insert("held".to_owned(), signal);
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 1,
                "metrics": [
                    { "name": "signal.held" },
                    { "name": "sent.requests" }
                ],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 16, "timeout_ms": 60_000 }]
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

    let w0 = ready_worker(&url(0), MODEL);
    let w_other_reads = Arc::new(AtomicUsize::new(0));
    let w_other = count_worker_reads(
        ready_worker(&url(1), "other-model"),
        Arc::clone(&w_other_reads),
    );
    let list = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let list_o = PublishedList::new(Arc::from([Arc::clone(&w_other)]));
    let req = || PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
    };
    let req_o = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("other-model", WorkerLists::Single(list_o.lent()))
    };

    let t0 = tokio::time::Instant::now().into_std();
    let snap = held_signal_snapshot(&[(&w0, 0.0), (&w_other, 0.0)], t0);
    engine.reported(&snap, t0);
    drop(engine.place(&req_o).expect("staffs unrelated model"));
    drop(engine.place(&req()).expect("prime"));
    engine.reported(&snap, t0);

    // Non-due request path does not scan unrelated workers.
    w_other_reads.store(0, Ordering::SeqCst);
    drop(engine.place(&req()).expect("non-due request passes"));
    assert_eq!(w_other_reads.load(Ordering::SeqCst), 0);

    // Close via sweep, expire report, then recover: wake_tickets keeps expired worker closed.
    w0.set_status(WorkerStatus::NotReady);
    engine.upkeep(t0 + Duration::from_millis(100));
    tokio::time::advance(Duration::from_millis(600)).await;
    w0.set_status(WorkerStatus::Ready);
    engine.wake_tickets(tokio::time::Instant::now().into_std());
    assert!(
        matches!(engine.place(&req()), Err(Unplaced::Held(_))),
        "recovering worker with an expired load signal must stay closed after off-path wake"
    );
}
