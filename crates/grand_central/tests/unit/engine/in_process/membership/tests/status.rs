use std::{
    future::Future,
    pin::pin,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use serde_json::json;
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    runtime::StallReason,
    test_support::{count_worker_reads, no_health_check},
    worker::{NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::{
    document::spec::Admission,
    engine::{in_process::WorkerLists, PlaceRequest, Turn, Unplaced},
    stages::registry::StageRegistry,
};

fn enforced_engine(limit: u32, metric: &str) -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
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
async fn basic_worker_drain_immediately_holds_excess_on_survivor_and_sweep_reopens() {
    // Reproduces #13751: 2 workers, limit 2, warm-up staffs both, drain idle worker, then send
    // 20 concurrent requests -> survivor admits exactly 2 and the other 18 are held.
    let reg = registry(2);
    let engine = enforced_engine(2, "sent.requests");
    let list = PublishedList::new(reg.get_all().into());
    let req = || {
        let mut r = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
        r.priority = -100;
        r
    };

    let warm = engine.place(&req()).expect("warm-up staffs both workers");
    drop(warm);

    let all = reg.get_all();
    let draining = Arc::clone(&all[1]);
    let survivor_url = all[0].url().to_owned();
    draining.set_status(WorkerStatus::Draining);

    let mut admitted = Vec::new();
    let mut held = Vec::new();
    for _ in 0..20 {
        match engine.place(&req()) {
            Ok(placed) => {
                assert_eq!(placed.worker.url(), survivor_url);
                admitted.push(placed);
            }
            Err(Unplaced::Held(ticket)) => held.push(ticket),
            Err(other) => panic!("expected placement or hold: {other:?}"),
        }
    }
    assert_eq!(
        admitted.len(),
        2,
        "survivor must admit at most its limit of 2 instead of over-admitting 20"
    );
    assert_eq!(held.len(), 18, "remaining 18 arrivals must be held");

    // Recovery stays on the 1 s sweep: turning draining Ready does not wake before sweep.
    let mut cx = Context::from_waker(Waker::noop());
    let mut turn0 = pin!(engine.turn(held[0]));
    assert_eq!(turn0.as_mut().poll(&mut cx), Poll::Pending);

    draining.set_status(WorkerStatus::Ready);
    assert_eq!(
        turn0.as_mut().poll(&mut cx),
        Poll::Pending,
        "close-only observer leaves recovery to the 1 s sweep"
    );
    engine.upkeep(Instant::now() + Duration::from_secs(1));
    assert_eq!(
        turn0.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "sweep must reopen recovered worker and wake queued ticket"
    );
    drop(admitted);
}

#[tokio::test]
async fn basic_worker_breaker_and_stall_immediately_close_and_sweep_reopens() {
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = breaker_basic_worker(&url(1));
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let engine = enforced_engine(1, "sent.requests");
    let req = || {
        let mut r = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
        r.priority = -100;
        r
    };

    let p_a = engine.place(&req()).expect("fills one worker");
    let p_b = engine.place(&req()).expect("fills second worker");
    let _held_on_w0 = if p_a.worker.url() == w0.url() {
        drop(p_b);
        p_a
    } else {
        drop(p_a);
        p_b
    };
    let mut cx = Context::from_waker(Waker::noop());
    let mut now = Instant::now();

    w1.record_circuit_breaker_outcome(false);
    let Err(Unplaced::Held(t_cb)) = engine.place(&req()) else {
        panic!("breaker open on sole idle worker must hold immediately");
    };
    w1.reset_circuit_breaker();
    let mut wait_cb = pin!(engine.turn(t_cb));
    assert_eq!(wait_cb.as_mut().poll(&mut cx), Poll::Pending);
    now += Duration::from_secs(1);
    engine.upkeep(now);
    assert_eq!(wait_cb.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let mut take_cb = req();
    take_cb.ticket = Some(t_cb);
    drop(engine.place(&take_cb).expect("places after breaker sweep"));

    // Stall on w1 closes immediately and sweep reopens after clear.
    assert!(w1.set_stall(Some(StallReason::Unreachable)));
    let Err(Unplaced::Held(t_stall)) = engine.place(&req()) else {
        panic!("stall on sole idle worker must hold immediately");
    };
    assert!(w1.set_stall(None));
    let mut wait_stall = pin!(engine.turn(t_stall));
    assert_eq!(wait_stall.as_mut().poll(&mut cx), Poll::Pending);
    now += Duration::from_secs(1);
    engine.upkeep(now);
    assert_eq!(wait_stall.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

#[tokio::test]
async fn expired_signal_stays_closed_across_readiness_flap_and_refresh_stays_due_only() {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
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

    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    let w_other_reads = Arc::new(AtomicUsize::new(0));
    let w_other = count_worker_reads(
        ready_worker(&url(2), "other-model"),
        Arc::clone(&w_other_reads),
    );
    let list_m = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let list_o = PublishedList::new(Arc::from([Arc::clone(&w_other)]));

    let snap = |at: Instant, held0: f64, held1: f64| {
        let row = |val: f64| -> WorkerLoadResponse {
            let mut r = WorkerLoadResponse {
                sampled_at: Some(at),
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
        LoadSnapshot::from_loads_for_test(vec![
            (w0.url().to_owned(), row(held0)),
            (w1.url().to_owned(), row(held1)),
            (w_other.url().to_owned(), row(0.0)),
        ])
    };
    let t0 = Instant::now();
    engine.reported(&snap(t0, 1.0, 0.0), t0);

    let req_m = || {
        let mut r = PlaceRequest::of(MODEL, WorkerLists::Single(list_m.lent()));
        r.priority = -100;
        r
    };
    let mut req_o = PlaceRequest::of("other-model", WorkerLists::Single(list_o.lent()));
    req_o.priority = -100;
    drop(engine.place(&req_o).expect("staffs unrelated model"));
    drop(engine.place(&req_m()).expect("staffs model-a on w1"));

    // Stall w1 while w0 is full, then clear stall before and after expiry.
    assert!(w1.set_stall(Some(StallReason::Unreachable)));
    let Err(Unplaced::Held(ticket)) = engine.place(&req_m()) else {
        panic!("stalling w1 while w0 is at limit must hold");
    };
    let mut cx = Context::from_waker(Waker::noop());
    let mut wait = pin!(engine.turn(ticket));
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    // Clear stall before expiry: close-only observer does not reopen, and a request on model-a
    // does NOT scan unrelated workers' routing_state().
    w_other_reads.store(0, Ordering::SeqCst);
    assert!(w1.set_stall(None));
    let _ = engine.place(&req_m());
    assert_eq!(
        w_other_reads.load(Ordering::SeqCst),
        0,
        "request-path refresh stays due-only and must not scan unrelated workers"
    );
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    // After max_age_ms (500 ms), sweep evaluates the expired signal and keeps the ticket held.
    engine.upkeep(t0 + Duration::from_secs(1));
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Pending,
        "expired signal must not grant queued turn on sweep recovery"
    );
}
