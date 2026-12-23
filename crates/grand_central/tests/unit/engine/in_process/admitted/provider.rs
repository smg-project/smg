use std::{
    cell::Cell,
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll, Waker},
    time::Instant,
};

use serde_json::json;
use smg_worker::{
    connection::engine::NoConnector,
    identity::{
        basic::{Worker, WorkerLoadGuard},
        builder::BasicWorkerBuilder,
    },
    test_support::without_runtime_state,
    worker::{RuntimeType, WorkerStatus},
};

use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{LimitAmount, ShedReason, ADMISSION, ADMISSION_LIMIT},
        decision_engine::DecisionEngine,
        framework::admission::on_between_pools,
        in_process::{lists::PublishedList, InProcess, WorkerLists},
        view::fingerprint,
        PlaceRequest, RefusalBlock, Turn, Unplaced,
    },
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
    drop(
        engine
            .admit(&woken)
            .expect("woken ticket admits after load clears"),
    );

    assert_eq!(engine.turn(queued).await, Turn::Now);
    let mut next = req();
    next.ticket = Some(queued);
    drop(
        engine
            .admit(&next)
            .expect("queued arrival admits once turn opens"),
    );
}
