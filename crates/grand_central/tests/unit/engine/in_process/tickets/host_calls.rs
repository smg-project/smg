use std::{
    pin::pin,
    task::{Context, Waker},
};

use serde_json::json;
use smg_worker::{
    test_support::worker_with_model_aliases,
    worker::{WorkerStatus, WorkerType},
};

use super::*;
use crate::{
    engine::{
        decision_engine::DecisionEngine, in_process::request::Prompt, PublishedList, Unplaced,
    },
    stages::StageRegistry,
    tracking::Side,
};

fn engine() -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn travels<F: Future + Send + 'static>(wait: F) -> F {
    wait
}

#[tokio::test(start_paused = true)]
async fn a_hosts_wait_ends_by_itself_through_the_engines_call() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    assert_eq!(travels(engine.turn(ticket(7))).await, Turn::Now);
    assert!(PlaceRequest::of(MODEL, WorkerLists::None).ticket.is_none());

    let turned = held(
        engine
            .tickets
            .admit(&asked(-10, 1), spec.pool(), &spec, Instant::now()),
    );
    let late = held(
        engine
            .tickets
            .admit(&asked(-100, 3), spec.pool(), &spec, Instant::now()),
    );
    spec.pool().free.set(1);
    let tickets = &engine.tickets;
    wake(tickets, ADMISSION, MODEL, spec.pool(), Instant::now());
    assert_eq!(engine.turn(ticket(turned)).await, Turn::Now);
    assert!(
        engine.tickets.waiter(turned).is_some(),
        "its request is still to ask"
    );

    let waited = engine.turn(ticket(late)).await;
    assert_eq!(
        waited,
        Turn::Waited {
            retry_after_secs: 5
        }
    );
    assert!(engine.tickets.waiter(late).is_none());
}

#[tokio::test(start_paused = true)]
async fn a_dropped_wait_and_the_hosts_call_give_a_ticket_up() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let dropped = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, Instant::now()),
    );
    let given = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );

    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(dropped)));
    tokio::task::yield_now().await;
    assert!(!wait.is_finished());
    wait.abort();
    assert!(wait.await.expect_err("aborted").is_cancelled());
    assert!(
        engine.tickets.waiter(dropped).is_none(),
        "given up at the drop"
    );

    engine.give_up(ticket(given), ReleaseReason::Abandoned);
    assert!(engine.tickets.waiter(given).is_none());
    engine.give_up(ticket(given), ReleaseReason::Abandoned);
}

#[tokio::test(start_paused = true)]
async fn a_ticket_the_engine_never_issued_ends_every_call_at_once() {
    let (engine, unknown) = (engine(), ticket(7));
    assert_eq!(engine.turn(unknown).await, Turn::Now);
    engine.give_up(unknown, ReleaseReason::ClientGone);
    engine.close_admission();
    assert_eq!(engine.turn(unknown).await, Turn::Now, "behind the close");
    engine.give_up(unknown, ReleaseReason::Abandoned);
}

#[tokio::test(start_paused = true)]
async fn the_hosts_close_ends_a_wait_as_closed() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let id = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(id)));
    tokio::task::yield_now().await;
    engine.close_admission();
    let ended = wait.await.expect("the wait's task");
    assert_eq!(
        ended,
        Turn::Closed {
            retry_after_secs: 4
        }
    );
    assert!(engine.tickets.waiter(id).is_none());
    engine.close_admission();
}

#[test]
fn a_wait_dropped_before_any_poll_gives_its_ticket_up() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let now = Instant::now();
    let first = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, now),
    );
    let next = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, now),
    );
    let wait = engine.turn(ticket(first));
    assert!(
        engine.tickets.waiter(first).is_some(),
        "a wait that stands gives nothing up"
    );
    drop(wait);
    assert!(
        engine.tickets.waiter(first).is_none(),
        "given up at the drop, with no poll"
    );

    spec.pool().free.set(1);
    wake(&engine.tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&engine.tickets, next),
        Some(Wait::Now),
        "the next ticket of its band takes the turn"
    );
    assert_eq!(spec.pool().booked.get(), 1);
    drop(engine.turn(ticket(first)));
    assert_eq!(spec.pool().booked.get(), 1, "nothing is given up twice");
}

#[test]
fn a_kept_waiter_serves_the_next_ticket_as_a_new_one() {
    fn turn(engine: &InProcess, spec: &Spec, now: Instant) {
        spec.pool().free.set(1);
        wake(&engine.tickets, ADMISSION, MODEL, spec.pool(), now);
    }
    type Leave = fn(&InProcess, &Spec, u64, Instant);
    let leaves: [(&str, Leave); 4] = [
        ("given up waiting", |engine, spec, id, now| {
            engine.tickets.give_up(id, spec, now);
        }),
        ("given up at its turn", |engine, spec, id, now| {
            turn(engine, spec, now);
            engine.tickets.give_up(id, spec, now);
        }),
        ("its turn taken up", |engine, spec, id, now| {
            turn(engine, spec, now);
            let back = Asked {
                ticket: Some(id),
                ..asked(-100, 1)
            };
            let passed = engine.tickets.admit(&back, spec.pool(), spec, now);
            let booked = Some((PART, 1));
            assert_eq!(passed, Admitted::Passed { booked });
        }),
        ("its turn swept", |engine, spec, _, now| {
            turn(engine, spec, now);
            engine.tickets.sweep(spec, now + DISPATCH_TTL);
        }),
    ];
    let spares = |engine: &InProcess| engine.tickets.file.lock().spare_waiters.count();
    for (how, leave) in leaves {
        let engine = engine();
        let spec = Spec::of(0).under(engine);
        let now = Instant::now();
        let first = held(
            engine
                .tickets
                .admit(&asked(-100, 1), spec.pool(), &spec, now),
        );
        let left = Arc::as_ptr(&engine.tickets.waiter(first).expect("on file"));
        leave(engine, &spec, first, now);
        assert_eq!(spares(engine), 1, "{how}");

        spec.pool().free.set(0);
        let next = Asked {
            wait_left: Some(Duration::from_secs(3)),
            ..asked(-100, 2)
        };
        let next = held(engine.tickets.admit(&next, spec.pool(), &spec, now));
        let taken = engine.tickets.waiter(next).expect("on file");
        assert_eq!(spares(engine), 0, "{how}");
        assert_eq!(Arc::as_ptr(&taken), left, "{how}");
        assert_eq!(taken.read(), None, "{how}");
        assert_eq!(taken.deadline, now + Duration::from_secs(3), "{how}");
        assert_eq!(taken.hint(), 4, "{how}: by the next ticket's own seed");
        let woken = pin!(taken.wake.notified());
        let polled = woken.poll(&mut Context::from_waker(Waker::noop()));
        assert!(polled.is_pending(), "{how}: no wake stored");
    }
}

#[tokio::test(start_paused = true)]
async fn a_waiter_a_host_still_holds_serves_no_later_ticket() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let first = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, Instant::now()),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and awaits the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(first)));
    tokio::task::yield_now().await;
    engine.give_up(ticket(first), ReleaseReason::ClientGone);

    let next = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );
    spec.pool().free.set(1);
    wake(
        &engine.tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        Instant::now(),
    );
    assert_eq!(stands(&engine.tickets, next), Some(Wait::Now));
    assert_eq!(
        wait.await.expect("the wait's task"),
        Turn::Waited {
            retry_after_secs: 3
        },
        "the first ticket's own end and hint"
    );
}

fn deferred_best_fit_spec(generation: u64, retry_after: u16) -> AppliedSpec {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 2,
                        "metrics": [{ "name": "sent.requests" }],
                        "reopen_at_percent": 100
                    }]
                },
                "scheduler": {
                    "size": 4,
                    "retry_after_s": { "min": retry_after, "max": retry_after },
                    "queues": [{
                        "priority": -100,
                        "size": 4,
                        "timeout_ms": 10_000,
                        "starvation_threshold_ms": 8_000,
                        "limit_percent": 50,
                        "order": "best-fit"
                    }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "single",
            "profile": "p",
            "admission": "batch"
        }]
    }))
    .expect("best-fit spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates")
}

fn hold_low(engine: &'static InProcess, members: &PublishedList) -> Ticket {
    let tokens = [1_u32, 2];
    let req = PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    match engine.place(&req) {
        Err(Unplaced::Held(held)) => held,
        other => panic!("expected held ticket, got {}", other.is_ok()),
    }
}

#[tokio::test(start_paused = true)]
async fn deferred_expiry_returns_turn_waited_on_late_turn_and_sweeps_unconsumed() {
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(deferred_best_fit_spec(1, 3))));
    let worker = worker_with_model_aliases("http://w0:8000", MODEL, &[], WorkerType::Regular);
    worker.set_status(WorkerStatus::Ready);
    let members = PublishedList::new(Arc::from([worker]));
    let mut p0 = engine
        .place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(members.lent()),
        ))
        .expect("priority-0 request passes");
    p0.sent(Side::Single);

    let t_late = hold_low(engine, &members);
    let t_unconsumed = hold_low(engine, &members);
    let t_drop = hold_low(engine, &members);
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from(ADMISSION), 3)]);

    engine.given_up_deferred(t_drop.id);
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from(ADMISSION), 2)]);

    let expired_at = Instant::now() + Duration::from_secs(11);
    engine.wake_tickets(expired_at);
    assert!(engine.tickets.waiting().is_empty());

    assert_eq!(
        engine.turn(t_late).await,
        Turn::Waited {
            retry_after_secs: 3
        },
        "late engine.turn after deferred expiry must return Turn::Waited, not Turn::Now"
    );
    assert!(engine.tickets.waiter(t_late.id).is_none());
    assert!(
        engine.tickets.waiter(t_unconsumed.id).is_some(),
        "unconsumed expired ticket stays retained until swept"
    );
    engine.sweep(
        Instant::now() + Duration::from_secs(10) + DISPATCH_TTL - Duration::from_millis(500),
    );
    assert!(engine.tickets.waiter(t_unconsumed.id).is_some());
    engine.sweep(expired_at + DISPATCH_TTL);
    assert!(
        engine.tickets.waiter(t_unconsumed.id).is_none(),
        "unconsumed expired ticket is swept after DISPATCH_TTL"
    );

    let mut rendered = String::new();
    engine.render_admissions(&mut rendered);
    assert!(
        rendered.contains(
            "smg_policy_admission_tickets_total{admission=\"batch\",band=\"-100\",end=\"waited\"} 2"
        ),
        "each expired ticket must count TicketEnd::Waited exactly once:\n{rendered}"
    );
    drop(p0);
}

#[tokio::test(start_paused = true)]
async fn deferred_expiry_sweep_consuming_deferred_wake_excludes_expired_local_waiter() {
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(deferred_best_fit_spec(1, 3))));
    let worker = worker_with_model_aliases("http://w0:8000", MODEL, &[], WorkerType::Regular);
    worker.set_status(WorkerStatus::Ready);
    let members = PublishedList::new(Arc::from([worker]));
    let mut p0 = engine
        .place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(members.lent()),
        ))
        .expect("priority-0 request passes");
    p0.sent(Side::Single);

    let t_swept = hold_low(engine, &members);
    let t_drop = hold_low(engine, &members);
    engine.given_up_deferred(t_drop.id);
    engine.sweep(Instant::now() + Duration::from_secs(11));
    assert!(engine.tickets.waiting().is_empty());
    assert_eq!(
        engine.turn(t_swept).await,
        Turn::Waited {
            retry_after_secs: 3
        },
        "sweep consuming a pending deferred wake must also expire past-deadline local waiters"
    );
    assert!(engine.tickets.waiter(t_swept.id).is_none());
    drop(p0);
}

#[tokio::test(start_paused = true)]
async fn deferred_expiry_uses_updated_retry_after_for_attached_and_late_waiters() {
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(deferred_best_fit_spec(1, 3))));
    let worker = worker_with_model_aliases("http://w0:8000", MODEL, &[], WorkerType::Regular);
    worker.set_status(WorkerStatus::Ready);
    let members = PublishedList::new(Arc::from([worker]));
    let mut p0 = engine
        .place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(members.lent()),
        ))
        .expect("priority-0 request passes");
    p0.sent(Side::Single);

    let t_attached = hold_low(engine, &members);
    let t_late = hold_low(engine, &members);
    let t_drop = hold_low(engine, &members);
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from(ADMISSION), 3)]);

    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and awaits the task"
    )]
    let attached_wait = tokio::spawn(engine.turn(t_attached));
    tokio::task::yield_now().await;
    assert!(!attached_wait.is_finished());

    engine
        .apply(deferred_best_fit_spec(2, 30))
        .expect("apply policy with 30s retry_after");
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from(ADMISSION), 3)]);
    assert!(!attached_wait.is_finished());

    engine.given_up_deferred(t_drop.id);
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from(ADMISSION), 2)]);

    engine.wake_tickets(Instant::now() + Duration::from_secs(11));
    assert!(engine.tickets.waiting().is_empty());

    assert_eq!(
        attached_wait.await.expect("attached wait task"),
        Turn::Waited {
            retry_after_secs: 30
        },
        "attached waiter must receive updated 30s Retry-After instead of original 3s"
    );
    assert_eq!(
        engine.turn(t_late).await,
        Turn::Waited {
            retry_after_secs: 30
        },
        "late engine.turn after deferred expiry must also receive updated 30s Retry-After"
    );
    assert!(engine.tickets.waiter(t_attached.id).is_none());
    assert!(engine.tickets.waiter(t_late.id).is_none());
    drop(p0);
}

#[test]
fn the_hosts_close_is_said_once_with_the_requests_it_refuses() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    for seed in [2, 3] {
        let asked = asked(-100, seed);
        held(
            engine
                .tickets
                .admit(&asked, spec.pool(), &spec, Instant::now()),
        );
    }
    let said = logged(|| engine.close_admission());
    assert_eq!(said.lines().count(), 1, "{said}");
    for word in ["INFO", "the admission step closed", "refused=2"] {
        assert!(said.contains(word), "{word}: {said}");
    }
    assert_eq!(logged(|| engine.close_admission()), "");
}
