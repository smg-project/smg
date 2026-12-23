use std::{
    cell::Cell,
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::{Duration, Instant},
};

use serde_json::json;
use smg_worker::{
    connection::engine::NoConnector,
    identity::{
        basic::{Worker, WorkerLoadGuard},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::{count_worker_reads, without_runtime_state},
    worker::{NamedValue, RuntimeType, WorkerStatus},
};

use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{LimitAmount, ShedReason, ADMISSION, ADMISSION_LIMIT},
        decision_engine::DecisionEngine,
        framework::{
            admission::{at_the_unobservable_recheck, on_between_pools},
            DRAW_FROM,
        },
        in_process::{lists::PublishedList, InProcess, WorkerLists},
        view::fingerprint,
        PlaceRequest, RefusalBlock, Turn, Unplaced,
    },
    same_seeds_each_run,
    stages::StageRegistry,
};

fn host_stages() -> StageRegistry {
    StageRegistry::builtin()
        .stating_tenants()
        .holding_requests()
        .holding_labels()
        .counting_worker_load()
        .answering_refusal_blocks()
}

fn engine_from(spec: serde_json::Value) -> &'static InProcess {
    let document: PolicySpec = serde_json::from_value(spec).expect("valid policy spec JSON");
    let applied = AppliedSpec::validate_in(&document, &host_stages(), &[])
        .expect("spec validates under gateway stages");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn external_list(urls: &[&str]) -> PublishedList {
    let workers: Arc<[Arc<dyn Worker>]> = urls
        .iter()
        .map(|url| {
            let worker = BasicWorkerBuilder::<NoConnector>::new(*url)
                .runtime_type(RuntimeType::External)
                .build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker) as Arc<dyn Worker>
        })
        .collect::<Vec<_>>()
        .into();
    PublishedList::new(workers)
}

#[test]
fn unconstrained_spec_returns_empty_guard_without_workers() {
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    assert!(!engine.has_admissions());
    let req = PlaceRequest::of("gpt-4o", WorkerLists::None);
    let guard = engine.admit(&req).expect("unconstrained request passes");
    assert!(guard.is_empty());
    assert!(!guard.needs_usage());
}

#[test]
fn request_and_token_rate_limits_refuse_and_true_up_without_workers() {
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_rl": {
                "share": 1.0,
                "rate_limits": [
                    {
                        "requests_per_minute": 5,
                        "tokens_per_minute": 100,
                        "mode": "enforce",
                        "refusal": {
                            "status": 503,
                            "headers": { "x-rule": "provider-rl" }
                        }
                    }
                ]
            }
        },
        "bindings": [{
            "match": { "model": "gpt-4o" },
            "profile": "p",
            "admission": "provider_rl"
        }]
    }));
    assert!(engine.has_admissions());

    let unbound = PlaceRequest::of("other-model", WorkerLists::None);
    let guard = engine.admit(&unbound).expect("unmatched model passes");
    assert!(guard.is_empty());

    let alice = fingerprint(b"auth:alice");
    let bob = fingerprint(b"auth:bob");

    let mut req1 = PlaceRequest::of("gpt-4o", WorkerLists::None);
    req1.tenant_hash = alice;
    req1.body_tokens = 20;
    let guard1 = engine.admit(&req1).expect("first request within budget");
    assert!(guard1.needs_usage());
    guard1.succeeded(20, 120, 0);

    let amount = Cell::new(None);
    let block: Cell<Option<RefusalBlock>> = Cell::new(None);
    let mut req2 = PlaceRequest::of("gpt-4o", WorkerLists::None);
    req2.tenant_hash = alice;
    req2.body_tokens = 10;
    req2.refusal_amount_kept = Some(&amount);
    req2.refusal_block_kept = Some(&block);
    let err = engine
        .admit(&req2)
        .expect_err("true-up of 140 tokens exhausts 100 TPM budget");
    assert!(matches!(
        err,
        Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            emptied_by: ADMISSION_LIMIT,
            ..
        }
    ));
    assert_eq!(amount.get(), Some(LimitAmount::Tokens));
    let block = block.into_inner().expect("custom refusal block set");
    assert_eq!(block.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    let mut series = String::new();
    engine.render_series(&mut series);
    assert!(
        series.contains(r#"smg_policy_sheds_total{reason="flow-limit",name="admission-limit"} 1"#),
        "rate-limit refusal must increment smg_policy_sheds_total:\n{series}"
    );

    let mut req_bob = PlaceRequest::of("gpt-4o", WorkerLists::None);
    req_bob.tenant_hash = bob;
    req_bob.body_tokens = 20;
    let guard_bob = engine
        .admit(&req_bob)
        .expect("other tenant keeps own budget");
    drop(guard_bob);
}

#[tokio::test]
async fn load_limit_hold_queues_sheds_when_full_and_wakes_on_release() {
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 2, "max": 2 },
                    "queues": [{ "priority": 0, "size": 1, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "p",
            "admission": "provider_hold"
        }]
    }));
    let list = external_list(&["https://provider-a.example"]);

    let req1 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    let guard1 = engine.admit(&req1).expect("first request takes the slot");
    assert!(!guard1.is_empty());

    let req2 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    let ticket = match engine.admit(&req2) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("second request must be held, got {other:?}"),
    };
    let mut before_shed = String::new();
    engine.render_series(&mut before_shed);
    assert!(
        !before_shed.contains("smg_policy_sheds_total{"),
        "holding a ticket must not increment smg_policy_sheds_total:\n{before_shed}"
    );

    let req3 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    let full = engine
        .admit(&req3)
        .expect_err("third request must shed when queue size 1 is full");
    assert!(matches!(
        full,
        Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            emptied_by: ADMISSION,
            retry_after_secs: 2,
            ..
        }
    ));
    let mut after_shed = String::new();
    engine.render_series(&mut after_shed);
    assert!(
        after_shed.contains(r#"smg_policy_sheds_total{reason="flow-limit",name="admission"} 1"#),
        "hold-full refusal must increment smg_policy_sheds_total:\n{after_shed}"
    );

    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    guard1.succeeded(0, 0, 0);

    let turn = wait.await;
    assert_eq!(
        turn,
        Turn::Now,
        "releasing the first request wakes the waiting ticket"
    );

    let mut req2_again = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    req2_again.ticket = Some(ticket);
    let guard2 = engine
        .admit(&req2_again)
        .expect("woken ticket passes on second admit");
    assert!(!guard2.is_empty());
    drop(guard2);
}

#[tokio::test]
async fn high_priority_request_books_load_so_held_band_waits() {
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "prio_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 4, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "p",
            "admission": "prio_hold"
        }]
    }));
    let list = external_list(&["https://provider-a.example"]);

    let mut high = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    high.priority = 100;
    let high_guard = engine.admit(&high).expect("high priority passes unheld");
    assert!(!high_guard.is_empty());

    let low = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    let ticket = match engine.admit(&low) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("low priority must wait behind high priority, got {other:?}"),
    };

    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    drop(high_guard);

    assert_eq!(wait.await, Turn::Now);
}

struct ResetBetweenPools;

impl Drop for ResetBetweenPools {
    fn drop(&mut self) {
        on_between_pools(|_| {});
    }
}

fn install_join_counter(joins: Arc<AtomicUsize>) {
    on_between_pools(move |_| {
        joins.fetch_add(1, Ordering::SeqCst);
        install_join_counter(joins);
    });
}

#[test]
fn wildcard_worker_list_enforces_load_limits_across_multiple_models() {
    let _reset = ResetBetweenPools;
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 4, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "p",
            "admission": "provider_hold"
        }]
    }));
    let shared_list = external_list(&["https://provider-wild.example"]);
    let joins = Arc::new(AtomicUsize::new(0));
    install_join_counter(Arc::clone(&joins));

    let req_a1 = PlaceRequest::of("gpt-4o", WorkerLists::Single(shared_list.lent()));
    let req_a2 = PlaceRequest::of("gpt-4o", WorkerLists::Single(shared_list.lent()));
    let guard_a = engine.admit(&req_a1).expect("first model takes its slot");
    assert!(!guard_a.is_empty());
    assert_eq!(joins.load(Ordering::SeqCst), 1);
    let Err(Unplaced::Held(t_a)) = engine.admit(&req_a2) else {
        panic!("second concurrent request for first model on wildcard list must be held");
    };
    assert_eq!(joins.load(Ordering::SeqCst), 1);

    let req_b1 = PlaceRequest::of("gpt-4o-mini", WorkerLists::Single(shared_list.lent()));
    let req_b2 = PlaceRequest::of("gpt-4o-mini", WorkerLists::Single(shared_list.lent()));
    let guard_b1 = engine
        .admit(&req_b1)
        .expect("second model on same wildcard list admits within limit");
    assert!(!guard_b1.is_empty());
    assert_eq!(joins.load(Ordering::SeqCst), 2);
    let Err(Unplaced::Held(t_b)) = engine.admit(&req_b2) else {
        panic!("second concurrent request for second model on same wildcard list must be held");
    };
    assert_eq!(joins.load(Ordering::SeqCst), 2);

    let req_c1 = PlaceRequest::of("gpt-4.1-mini", WorkerLists::Single(shared_list.lent()));
    let req_c2 = PlaceRequest::of("gpt-4.1-mini", WorkerLists::Single(shared_list.lent()));
    let guard_c1 = engine
        .admit(&req_c1)
        .expect("third model on same wildcard list admits within limit");
    assert!(!guard_c1.is_empty());
    assert_eq!(joins.load(Ordering::SeqCst), 3);
    let Err(Unplaced::Held(t_c)) = engine.admit(&req_c2) else {
        panic!("second concurrent request for third model on same wildcard list must be held");
    };
    assert_eq!(joins.load(Ordering::SeqCst), 3);

    drop((guard_c1, guard_b1, guard_a));
    for (model, ticket) in [("gpt-4o", t_a), ("gpt-4o-mini", t_b), ("gpt-4.1-mini", t_c)] {
        let mut req = PlaceRequest::of(model, WorkerLists::Single(shared_list.lent()));
        req.ticket = Some(ticket);
        drop(
            engine
                .admit(&req)
                .expect("woken ticket on cached model succeeds"),
        );
    }
    for model in ["gpt-4o", "gpt-4o-mini", "gpt-4.1-mini"] {
        let req = PlaceRequest::of(model, WorkerLists::Single(shared_list.lent()));
        drop(
            engine
                .admit(&req)
                .expect("repeated admit on cached model succeeds"),
        );
    }
    assert_eq!(
        joins.load(Ordering::SeqCst),
        3,
        "cached models across first and overflow set must not re-staff"
    );
}

#[test]
fn count_only_admission_passes_without_refusing_or_holding() {
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "trial": {
                "share": 1.0,
                "rate_limits": [{ "requests_per_minute": 1, "mode": "count-only" }],
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "count-only",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 1, "timeout_ms": 100 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "p",
            "admission": "trial"
        }]
    }));
    let list = external_list(&["https://provider-a.example"]);
    let alice = fingerprint(b"auth:alice");

    for _ in 0..3 {
        let mut req = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
        req.tenant_hash = alice;
        let guard = engine.admit(&req).expect("count-only never refuses");
        assert!(guard.is_empty());
    }
}

#[tokio::test]
async fn two_worker_external_list_books_both_workers_and_staffs_once() {
    let _reset = ResetBetweenPools;
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "p",
            "admission": "provider_hold"
        }]
    }));
    let list = external_list(&["https://provider-a.example", "https://provider-b.example"]);
    let joins = Arc::new(AtomicUsize::new(0));
    install_join_counter(Arc::clone(&joins));

    let req1 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    let guard1 = engine.admit(&req1).expect("first worker takes first admit");
    assert_eq!(joins.load(Ordering::SeqCst), 1, "first admit staffs once");

    let req2 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    let guard2 = engine
        .admit(&req2)
        .expect("second worker takes second admit");
    assert_eq!(
        joins.load(Ordering::SeqCst),
        1,
        "second admit on two-worker list must not re-run staffing"
    );

    let req3 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    let ticket3 = match engine.admit(&req3) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!(
            "third concurrent admit must be held once both workers reach limit 1, got {other:?}"
        ),
    };
    assert_eq!(
        joins.load(Ordering::SeqCst),
        1,
        "third admit on two-worker list must not re-run staffing"
    );

    let mut wait = pin!(engine.turn(ticket3));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    drop(guard1);
    assert_eq!(wait.await, Turn::Now);

    let mut req3_again = PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    req3_again.ticket = Some(ticket3);
    let guard3 = engine
        .admit(&req3_again)
        .expect("releasing one worker lets held third request take its turn");
    assert_eq!(
        joins.load(Ordering::SeqCst),
        1,
        "woken ticket admit on two-worker list must not re-run staffing"
    );
    drop(guard3);
    drop(guard2);
}

#[test]
fn republished_external_list_for_labeled_binding_is_restaffed() {
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "labels": ["tier=gold"] },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "labels": ["tier=gold"],
            "profile": "p",
            "admission": "provider_hold"
        }]
    }));
    let list1 = external_list(&["https://provider-a.example"]);
    let req1 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list1.lent()));
    let guard1 = engine.admit(&req1).expect("first list admits within limit");
    drop(guard1);
    drop(list1);

    engine.sweep(Instant::now());

    let list2 = external_list(&["https://provider-a.example"]);
    let req2 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list2.lent()));
    let guard2 = engine
        .admit(&req2)
        .expect("republished list admits first request");
    let req3 = PlaceRequest::of("gpt-4o", WorkerLists::Single(list2.lent()));
    assert!(
        matches!(engine.admit(&req3), Err(Unplaced::Held(_))),
        "republished external list must be staffed so bookings continue holding at limit 1"
    );
    drop(guard2);
}

#[tokio::test]
async fn unobservable_worker_enforces_in_flight_limit_and_wakes_on_recheck() {
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "p",
            "admission": "provider_hold"
        }]
    }));
    let base = BasicWorkerBuilder::<NoConnector>::new("https://provider-unobs.example")
        .runtime_type(RuntimeType::External)
        .build();
    base.set_status(WorkerStatus::Ready);
    let worker = without_runtime_state(Arc::new(base) as Arc<dyn Worker>);
    assert!(
        worker.runtime_state().is_none(),
        "wrapped test worker must omit runtime_state()"
    );
    let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));

    let req = || PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    drop(
        engine
            .admit(&req())
            .expect("primes unobservable worker at 0/1"),
    );
    assert_eq!(worker.load(), 0);

    let external_load = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    assert_eq!(worker.load(), 1);

    let ticket = match engine.admit(&req()) {
        Err(Unplaced::Held(ticket)) => ticket,
        Ok(_) => {
            panic!("cached provider admit must recheck unobservable worker and hold at limit 1")
        }
        Err(other) => panic!("expected Held at limit 1, got {other:?}"),
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(wait.as_mut().poll(&mut cx).is_pending());

    drop(external_load);
    assert_eq!(worker.load(), 0);

    let queued = match engine.admit(&req()) {
        Err(Unplaced::Held(other)) => other,
        other => panic!("arrival must queue behind waiting ticket, got {other:?}"),
    };
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "rechecking unobservable worker after load guard drop must wake waiting ticket"
    );

    let mut woken = req();
    woken.ticket = Some(ticket);
    let head_guard = engine
        .admit(&woken)
        .expect("woken ticket admits after load clears");
    let mut queued_wait = pin!(engine.turn(queued));
    assert!(
        queued_wait.as_mut().poll(&mut cx).is_pending(),
        "queued arrival must remain pending while head guard is active"
    );
    drop(head_guard);
    assert_eq!(
        queued_wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "releasing head guard must wake queued arrival"
    );
    let mut next = req();
    next.ticket = Some(queued);
    drop(
        engine
            .admit(&next)
            .expect("queued arrival admits once turn opens"),
    );

    struct PanicWake;
    impl Wake for PanicWake {
        fn wake(self: Arc<Self>) {
            panic!("waiting provider ticket waker panicked");
        }
        fn wake_by_ref(self: &Arc<Self>) {
            panic!("waiting provider ticket waker panicked");
        }
    }

    let external_load2 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    assert_eq!(worker.load(), 1);
    let panic_ticket = match engine.admit(&req()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held at limit 1 before panicking waker, got {other:?}"),
    };
    let panic_waker = Waker::from(Arc::new(PanicWake));
    let mut panic_cx = Context::from_waker(&panic_waker);
    let mut panic_wait = pin!(engine.turn(panic_ticket));
    assert!(panic_wait.as_mut().poll(&mut panic_cx).is_pending());

    drop(external_load2);
    assert_eq!(worker.load(), 0);
    let unheard_before = engine.unheard();
    let queued2 = match engine.admit(&req()) {
        Err(Unplaced::Held(other)) => other,
        other => panic!("arrival must still queue after panicking waker, got {other:?}"),
    };
    assert_eq!(
        engine.unheard(),
        unheard_before + 1,
        "panicking waker during recheck notification must increment unheard()"
    );
    assert_eq!(
        panic_wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "waiting ticket still receives Turn::Now after its waker panicked"
    );
    let mut woken2 = req();
    woken2.ticket = Some(panic_ticket);
    let head_guard2 = engine
        .admit(&woken2)
        .expect("head ticket admits after panicking waker");
    let mut queued2_wait = pin!(engine.turn(queued2));
    assert!(
        queued2_wait.as_mut().poll(&mut cx).is_pending(),
        "queued arrival must remain pending while panicking-waker head guard is active"
    );
    drop(head_guard2);
    assert_eq!(
        queued2_wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "releasing panicking-waker head guard must wake queued arrival"
    );
    let mut next2 = req();
    next2.ticket = Some(queued2);
    drop(
        engine
            .admit(&next2)
            .expect("queued arrival admits after panicking-waker head completes"),
    );
}

struct ResetUnobservableRecheck;

impl Drop for ResetUnobservableRecheck {
    fn drop(&mut self) {
        at_the_unobservable_recheck(|_| {});
    }
}

#[tokio::test]
async fn observable_worker_cached_admit_uses_lock_free_fast_path() {
    let _reset_recheck = ResetUnobservableRecheck;
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "p",
            "admission": "provider_hold"
        }]
    }));
    let reads = Arc::new(AtomicUsize::new(0));
    let base = BasicWorkerBuilder::<NoConnector>::new("https://provider-obs.example")
        .runtime_type(RuntimeType::External)
        .build();
    base.set_status(WorkerStatus::Ready);
    let worker = count_worker_reads(Arc::new(base) as Arc<dyn Worker>, Arc::clone(&reads));
    assert!(
        worker.runtime_state().is_some(),
        "production BasicWorker must expose runtime_state()"
    );
    let list = Arc::new(PublishedList::new(Arc::from([Arc::clone(&worker)])));

    let req = || PlaceRequest::of("gpt-4o", WorkerLists::Single(list.lent()));
    drop(
        engine
            .admit(&req())
            .expect("first admit staffs observable worker"),
    );

    const LARGE_FLEET: usize = 2 * DRAW_FROM;
    let large_reads: Vec<Arc<AtomicUsize>> = (0..LARGE_FLEET)
        .map(|_| Arc::new(AtomicUsize::new(0)))
        .collect();
    let large_workers: Arc<[Arc<dyn Worker>]> = large_reads
        .iter()
        .enumerate()
        .map(|(i, counter)| {
            let base =
                BasicWorkerBuilder::<NoConnector>::new(format!("https://provider-obs-{i}.example"))
                    .runtime_type(RuntimeType::External)
                    .build();
            base.set_status(WorkerStatus::Ready);
            let counted =
                count_worker_reads(Arc::new(base) as Arc<dyn Worker>, Arc::clone(counter));
            assert!(
                counted.runtime_state().is_some(),
                "production BasicWorker must expose runtime_state()"
            );
            counted
        })
        .collect::<Vec<_>>()
        .into();
    let large_list = Arc::new(PublishedList::new(Arc::clone(&large_workers)));
    let large_req = || PlaceRequest::of("gpt-4o-fleet", WorkerLists::Single(large_list.lent()));
    drop(
        engine
            .admit(&large_req())
            .expect("first admit staffs large observable list"),
    );

    let (in_kept_tx, in_kept_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let lock_thread = thread::spawn(move || {
        let _reset = ResetBetweenPools;
        let other_list = external_list(&["https://provider-lock-holder.example"]);
        on_between_pools(move |_| {
            let _ = in_kept_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
        });
        let other = PlaceRequest::of("other-model", WorkerLists::Single(other_list.lent()));
        drop(engine.admit(&other).expect("other model staffs"));
    });
    in_kept_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("other-model staffing holds admitted.kept lock");
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("engine has admitted");
    assert!(
        admitted.kept_locked(),
        "other-model staffing must hold admitted.kept lock during cached observable admit"
    );

    let recheck_called = Arc::new(AtomicBool::new(false));
    let recheck_flag = Arc::clone(&recheck_called);
    let joins = Arc::new(AtomicUsize::new(0));
    let joins_thread = Arc::clone(&joins);
    let reads_thread = Arc::clone(&reads);
    let list_thread = Arc::clone(&list);
    let large_reads_thread = large_reads.clone();
    let large_workers_thread = Arc::clone(&large_workers);
    let large_list_thread = Arc::clone(&large_list);
    let (done_tx, done_rx) = mpsc::channel();
    let rt = tokio::runtime::Handle::current();
    let admit_thread = thread::spawn(move || {
        let _enter = rt.enter();
        let _reset_pools = ResetBetweenPools;
        let _reset_recheck = ResetUnobservableRecheck;
        same_seeds_each_run(1);
        install_join_counter(joins_thread);
        at_the_unobservable_recheck(move |_| {
            recheck_flag.store(true, Ordering::SeqCst);
        });
        let req = || PlaceRequest::of("gpt-4o", WorkerLists::Single(list_thread.lent()));
        reads_thread.store(0, Ordering::SeqCst);
        let guard = engine
            .admit(&req())
            .expect("cached observable admit must not lock admitted.kept");
        let single_admit_reads = reads_thread.swap(0, Ordering::SeqCst);
        let held = match engine.admit(&req()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("second concurrent admit must hold at limit 1, got {other:?}"),
        };
        let held_reads = reads_thread.load(Ordering::SeqCst);

        let large_req = || {
            PlaceRequest::of(
                "gpt-4o-fleet",
                WorkerLists::Single(large_list_thread.lent()),
            )
        };
        let reset_large = || {
            for c in &large_reads_thread {
                c.store(0, Ordering::SeqCst);
            }
        };
        let touched_large = || {
            large_reads_thread
                .iter()
                .filter(|c| c.load(Ordering::SeqCst) > 0)
                .count()
        };
        reset_large();
        let large_guard = engine
            .admit(&large_req())
            .expect("cached observable admit on large list must not lock admitted.kept");
        let large_workers_touched = touched_large();
        drop(large_guard);

        let busy_loads: Vec<_> = large_workers_thread[1..]
            .iter()
            .map(|w| WorkerLoadGuard::with_key(Arc::clone(w), None))
            .collect();
        let mut max_busy_workers_touched = 0usize;
        let mut cx_thread = Context::from_waker(Waker::noop());
        for _ in 0..DRAW_FROM {
            reset_large();
            let busy_guard = engine
                .admit(&large_req())
                .expect("cached observable admit with 1 free slot out of 32 must succeed");
            let touched = touched_large();
            assert!(
                (1..=DRAW_FROM + 1).contains(&touched),
                "successful cached admit on {LARGE_FLEET}-worker list must touch 1..={} workers (probe window + booked worker), got {touched}",
                DRAW_FROM + 1
            );
            max_busy_workers_touched = max_busy_workers_touched.max(touched);
            reset_large();
            let busy_ticket = match engine.admit(&large_req()) {
                Err(Unplaced::Held(ticket)) => ticket,
                Ok(_) => panic!(
                    "admit while the sole free worker out of {LARGE_FLEET} is booked must hold, got Ok(AdmissionGuard)"
                ),
                Err(other) => panic!(
                    "admit while the sole free worker out of {LARGE_FLEET} is booked must hold, got Err({other:?})"
                ),
            };
            assert_eq!(
                touched_large(),
                0,
                "held admit while all {LARGE_FLEET} workers are full must touch 0 workers"
            );
            let mut busy_wait = pin!(engine.turn(busy_ticket));
            assert!(
                busy_wait.as_mut().poll(&mut cx_thread).is_pending(),
                "held ticket on {LARGE_FLEET}-worker list must wait while sole free slot is booked"
            );
            drop(busy_guard);
            assert_eq!(
                busy_wait.as_mut().poll(&mut cx_thread),
                Poll::Ready(Turn::Now),
                "releasing sole free worker on {LARGE_FLEET}-worker list must wake held ticket"
            );
            let mut claim = large_req();
            claim.ticket = Some(busy_ticket);
            drop(
                engine
                    .admit(&claim)
                    .expect("woken ticket on 32-worker list admits cleanly"),
            );
        }
        drop(busy_loads);
        let _ = done_tx.send((
            guard,
            held,
            single_admit_reads,
            held_reads,
            large_workers_touched,
            max_busy_workers_touched,
        ));
    });

    let outcome = done_rx.recv_timeout(Duration::from_secs(2));
    let still_locked = admitted.kept_locked();
    let _ = release_tx.send(());
    lock_thread.join().expect("lock thread joins");
    admit_thread.join().expect("admit thread joins");

    let (
        guard,
        held,
        single_admit_reads,
        held_reads,
        large_workers_touched,
        max_busy_workers_touched,
    ) = outcome.expect("cached observable admit must finish without waiting on admitted.kept lock");
    assert!(still_locked, "admitted.kept stayed locked throughout admit");
    assert!(
        !recheck_called.load(Ordering::SeqCst),
        "observable BasicWorker must skip recheck_unobservable_in_flight"
    );
    assert_eq!(
        joins.load(Ordering::SeqCst),
        0,
        "cached observable admit must not re-staff"
    );
    assert!(
        single_admit_reads > 0,
        "successful cached observable admit must exercise worker lookup before held check"
    );
    assert_eq!(
        held_reads, 0,
        "cached observable held admit must perform 0 worker load scans"
    );
    assert_eq!(
        large_workers_touched, 1,
        "successful cached observable admit on unloaded {LARGE_FLEET}-worker list must touch 1 worker"
    );
    assert_eq!(
        max_busy_workers_touched,
        DRAW_FROM + 1,
        "successful cached observable admit on {LARGE_FLEET}-worker list must cap touches at DRAW_FROM + 1 ({}) workers (probe window + booked free worker)",
        DRAW_FROM + 1
    );
    let mut held_wait = pin!(engine.turn(held));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        held_wait.as_mut().poll(&mut cx).is_pending(),
        "held ticket must remain pending while head guard is active"
    );
    drop(guard);
    assert_eq!(
        held_wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "releasing head guard must wake held ticket"
    );
    let mut woken = req();
    woken.ticket = Some(held);
    drop(engine.admit(&woken).expect("woken ticket admits"));

    let external_load = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    reads.store(0, Ordering::SeqCst);
    let recheck_ext = Arc::new(AtomicBool::new(false));
    let recheck_ext_flag = Arc::clone(&recheck_ext);
    at_the_unobservable_recheck(move |_| {
        recheck_ext_flag.store(true, Ordering::SeqCst);
    });
    let ticket2 = match engine.admit(&req()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("observer-published load must hold cached admit, got {other:?}"),
    };
    assert!(
        !recheck_ext.load(Ordering::SeqCst),
        "observable BasicWorker must not run unobservable recheck on external load"
    );
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "cached observable admit must not scan worker.load() when observer already published load"
    );
    let mut wait = pin!(engine.turn(ticket2));
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    drop(external_load);
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "dropping WorkerLoadGuard on observable worker wakes waiting ticket via runtime observer"
    );
    let mut woken2 = req();
    woken2.ticket = Some(ticket2);
    drop(
        engine
            .admit(&woken2)
            .expect("woken ticket admits after observer wake"),
    );

    let not_ready_reads: Vec<Arc<AtomicUsize>> = (0..LARGE_FLEET)
        .map(|_| Arc::new(AtomicUsize::new(0)))
        .collect();
    let not_ready_workers: Arc<[Arc<dyn Worker>]> = not_ready_reads
        .iter()
        .enumerate()
        .map(|(i, counter)| {
            let base =
                BasicWorkerBuilder::<NoConnector>::new(format!("https://provider-nr-{i}.example"))
                    .runtime_type(RuntimeType::External)
                    .build();
            base.set_status(if i == 25 {
                WorkerStatus::NotReady
            } else {
                WorkerStatus::Ready
            });
            count_worker_reads(Arc::new(base) as Arc<dyn Worker>, Arc::clone(counter))
        })
        .collect::<Vec<_>>()
        .into();
    let nr_list = PublishedList::new(Arc::clone(&not_ready_workers));
    let nr_req = || PlaceRequest::of("gpt-4o-nr-fleet", WorkerLists::Single(nr_list.lent()));
    drop(
        engine
            .admit(&nr_req())
            .expect("staffs 32-worker list with one NotReady"),
    );
    let nr_loads: Vec<_> = not_ready_workers[1..]
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx + 1 != 25)
        .map(|(_, w)| WorkerLoadGuard::with_key(Arc::clone(w), None))
        .collect();
    same_seeds_each_run(1);
    for _ in 0..3 {
        let _ = crate::fresh_seed();
    }
    for c in &not_ready_reads {
        c.store(0, Ordering::SeqCst);
    }
    let nr_guard = engine
        .admit(&nr_req())
        .expect("cold verdict pass must skip NotReady worker and book sole free ready worker");
    let nr_touched = not_ready_reads
        .iter()
        .filter(|c| c.load(Ordering::SeqCst) > 0)
        .count();
    assert_eq!(
        not_ready_reads[25].load(Ordering::SeqCst),
        0,
        "NotReady worker outside probe window must be skipped via verdict with 0 worker reads"
    );
    assert_eq!(
        nr_touched,
        DRAW_FROM + 1,
        "cold verdict pass skipping NotReady worker must touch DRAW_FROM + 1 ({}) workers (probe window + booked free worker)",
        DRAW_FROM + 1
    );
    assert!(
        matches!(engine.admit(&nr_req()), Err(Unplaced::Held(_))),
        "next admit while sole ready free worker is booked must hold even with NotReady worker outside window"
    );
    drop(nr_guard);
    drop(nr_loads);
}

#[test]
fn unrelated_model_expired_signal_does_not_lock_cached_provider_admit() {
    let _reset = ResetBetweenPools;
    let engine = engine_from(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "signals": { "held": { "unit": "tokens", "max_age_ms": 50 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 5000 }]
                }
            },
            "signal_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "gpt-4o" }, "profile": "p", "admission": "provider_hold" },
            { "match": { "model": "*" }, "profile": "p", "admission": "signal_hold" }
        ]
    }));

    let signal_snapshot = |url: &str, value: f64, sampled_at: Instant| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(sampled_at);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(vec![(url.to_owned(), report)])
    };

    let provider_list = Arc::new(external_list(&["https://provider-no-sig.example"]));
    let wild_list = Arc::new(external_list(&["https://provider-wild-sig.example"]));
    let local_url = "http://local-sig:8000";
    let local_base = BasicWorkerBuilder::<NoConnector>::new(local_url).build();
    local_base.set_status(WorkerStatus::Ready);
    let local_list = PublishedList::new(Arc::from([Arc::new(local_base) as Arc<dyn Worker>]));

    let provider_req = || PlaceRequest::of("gpt-4o", WorkerLists::Single(provider_list.lent()));
    let wild_req = || PlaceRequest::of("wild-provider", WorkerLists::Single(wild_list.lent()));
    let local_req = || PlaceRequest::of("local-sig", WorkerLists::Single(local_list.lent()));

    drop(engine.admit(&provider_req()).expect("staffs provider list"));
    assert!(matches!(engine.admit(&wild_req()), Err(Unplaced::Held(_))));
    assert!(matches!(engine.place(&local_req()), Err(Unplaced::Held(_))));

    let t_past = Instant::now()
        .checked_sub(Duration::from_millis(200))
        .expect("monotonic clock past 200ms");
    engine.reported(&signal_snapshot(local_url, 10.0, t_past), t_past);

    let mut local_counted = 0;
    let mut wild_counted = 0;
    engine.admission_load_limits(|u| {
        if u.model == "local-sig" {
            local_counted = u.workers;
        } else if u.model == "wild-provider" {
            wild_counted = u.workers;
        }
    });
    assert_eq!(
        local_counted, 1,
        "unrelated local model must hold a live signal with finite expiry"
    );
    assert_eq!(
        wild_counted, 0,
        "wildcard provider model without signal reports must have 0 counted workers"
    );

    let (in_kept_tx, in_kept_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let lock_thread = thread::spawn(move || {
        let _reset = ResetBetweenPools;
        let lock_list = external_list(&["https://provider-sig-lock.example"]);
        on_between_pools(move |_| {
            let _ = in_kept_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
        });
        let req = PlaceRequest::of("lock-holder", WorkerLists::Single(lock_list.lent()));
        let _ = engine.admit(&req);
    });
    in_kept_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("lock holder enters admitted.kept");
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("engine has admitted");
    assert!(
        admitted.kept_locked(),
        "admitted.kept must be held locked while cached provider admit runs"
    );

    let provider_list_t = Arc::clone(&provider_list);
    let wild_list_t = Arc::clone(&wild_list);
    let (done_tx, done_rx) = mpsc::channel();
    let admit_thread = thread::spawn(move || {
        let p_req = || PlaceRequest::of("gpt-4o", WorkerLists::Single(provider_list_t.lent()));
        let w_req = || PlaceRequest::of("wild-provider", WorkerLists::Single(wild_list_t.lent()));
        let guard = engine
            .admit(&p_req())
            .expect("cached provider admit must not lock admitted.kept on unrelated signal expiry");
        assert!(
            matches!(engine.admit(&p_req()), Err(Unplaced::Held(_))),
            "second concurrent provider admit must still hold at limit 1"
        );
        drop(guard);
        assert!(
            matches!(engine.admit(&w_req()), Err(Unplaced::Held(_))),
            "wildcard provider admit with 0 counted signal workers must not lock admitted.kept"
        );
        let _ = done_tx.send(());
    });

    let outcome = done_rx.recv_timeout(Duration::from_secs(2));
    let still_locked = admitted.kept_locked();
    let _ = release_tx.send(());
    lock_thread.join().expect("lock thread joins");
    let admit_join = admit_thread.join();

    outcome.expect("cached provider admit must complete without waiting on admitted.kept lock");
    admit_join.expect("admit thread joins");
    assert!(still_locked, "admitted.kept stayed locked throughout admit");
    assert!(
        matches!(engine.place(&local_req()), Err(Unplaced::Held(_))),
        "unrelated local model must still hold once its signal expires"
    );

    let own_sig_url = "https://provider-own-sig.example";
    let own_sig_list = external_list(&[own_sig_url]);
    let mut staff_own =
        PlaceRequest::of("own-sig-provider", WorkerLists::Single(own_sig_list.lent()));
    staff_own.priority = 100;
    drop(
        engine
            .admit(&staff_own)
            .expect("high-priority admit staffs without queueing"),
    );
    engine.reported(&signal_snapshot(own_sig_url, 10.0, t_past), t_past);
    let mut own_before = 0;
    engine.admission_load_limits(|u| {
        if u.model == "own-sig-provider" {
            own_before = u.workers;
        }
    });
    assert_eq!(
        own_before, 1,
        "own-signal provider starts with 1 counted worker"
    );
    let own_req = PlaceRequest::of("own-sig-provider", WorkerLists::Single(own_sig_list.lent()));
    assert!(
        matches!(engine.admit(&own_req), Err(Unplaced::Held(_))),
        "provider admission with its own live expiring signal must still refresh and hold on expiry"
    );
    let mut own_after = 1;
    engine.admission_load_limits(|u| {
        if u.model == "own-sig-provider" {
            own_after = u.workers;
        }
    });
    assert_eq!(
        own_after, 0,
        "expired own signal must drop counted workers to 0"
    );
}
