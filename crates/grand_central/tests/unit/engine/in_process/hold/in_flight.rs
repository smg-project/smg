use std::{
    borrow::Cow,
    cell::RefCell,
    future::Future,
    num::NonZeroU32,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    pin::pin,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        mpsc, Barrier,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::Duration,
};

use smg_worker::{
    identity::basic::{ConnectionMode, RequestCompletionSink, WorkerLoadGuard},
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
};

use super::{
    put_out::{putting_out, room_is_owed},
    *,
};
use crate::{
    engine::{
        decision::LimitAmount,
        framework::admission::{
            at_the_ahead_join, at_the_ahead_release, at_the_evict, at_the_in_flight_read,
            at_the_put_out_look, at_the_unobservable_recheck,
            booked::tests::charged as kept_charged_words, on_worker_load, LoadLimits,
        },
        in_process::{
            single::tests::lending,
            tickets::{
                tests::{at_the_left_cleanup_unbook, at_the_seek_deferred},
                Rooms, Waited,
            },
        },
        records::worker_id,
        PromptEntry, TokenKey, WorkerId,
    },
    tracking::{Placed, Placement, RequestEnd},
};

mod sizing;

pub(super) struct RecordingWake(pub(super) AtomicBool);

impl Wake for RecordingWake {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

pub(super) fn recording_waker() -> (Arc<RecordingWake>, Waker) {
    let wake = Arc::new(RecordingWake(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&wake));
    (wake, waker)
}

fn counting_catalog() -> StageRegistry {
    StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
}

pub(super) fn counting_validated(document: &PolicySpec) -> AppliedSpec {
    AppliedSpec::validate_in(document, &counting_catalog(), &[]).expect("document validates")
}

pub(super) fn counting_hosted(document: &PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(counting_validated(document))))
}

fn random_spec(generation: u64, load_limits: Value, queue_size: u16) -> PolicySpec {
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("random policy spec");
    holding(document, generation, load_limits, queue_size)
}

pub(super) fn zero_load_snapshot(workers: &[Arc<dyn Worker>]) -> Arc<LoadSnapshot> {
    let entries = workers
        .iter()
        .map(|worker| {
            let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
            load.loads[0].num_running_reqs = 0;
            (worker.url().to_owned(), load)
        })
        .collect();
    LoadSnapshot::from_loads_for_test(entries)
}

pub(super) fn placed_guard(placement: Placement<'_>) -> WorkerLoadGuard {
    let worker = Arc::clone(&placement.worker);
    let side = Box::new(placement.kept().sides().0);
    Placed::by_engine(worker, Some(side), None).guard(None)
}

#[tokio::test]
async fn candidate_in_flight_survives_load_reports_and_reopens_on_guard_drop() {
    let load_limits = json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
    });
    let engine = counting_hosted(&random_spec(1, load_limits, 4));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let guard = placed_guard(place(None).expect("first request passes"));
    assert_eq!(list[0].load(), 1);
    assert_eq!(stood(engine).0, [[1.0]]);

    let t1 = Instant::now();
    engine.reported(&zero_load_snapshot(&list), t1);
    assert_eq!(stood(engine).0, [[1.0]]);

    let ticket = match place(None) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held, got {other:?}"),
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
    assert!(!woke.0.load(Ordering::SeqCst));

    drop(guard);
    assert_eq!(list[0].load(), 0);
    let t2 = Instant::now();
    engine.reported(&zero_load_snapshot(&list), t2);
    assert_eq!(stood(engine).0, [[0.0]]);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "restate must wake the pending ticket before polling again"
    );

    assert_eq!(
        turn.await,
        Turn::Now,
        "ticket should wake after guard drop and restate"
    );
    let _guard2 = placed_guard(place(Some(ticket)).expect("waiting ticket places"));
    assert_eq!(list[0].load(), 1);
}

#[tokio::test]
async fn candidate_in_flight_counts_mixed_classic_and_engine_guards_on_same_worker() {
    let load_limits = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }]
    });
    let engine = counting_hosted(&random_spec(1, load_limits, 4));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let classic_guard = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    assert_eq!(list[0].load(), 1);

    let engine_guard = placed_guard(place(None).expect("engine request passes"));
    assert_eq!(list[0].load(), 2);

    let now = Instant::now();
    engine.reported(&zero_load_snapshot(&list), now);
    assert_eq!(stood(engine).0, [[2.0]]);

    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("expected third request to be held");
    };

    drop(classic_guard);
    let now = Instant::now();
    engine.reported(&zero_load_snapshot(&list), now);
    assert_eq!(stood(engine).0, [[1.0]]);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let _guard3 = placed_guard(place(Some(ticket)).expect("waiting ticket places"));
    drop(engine_guard);
}

#[tokio::test]
async fn candidate_in_flight_persists_across_policy_reload_and_shared_pools() {
    let doc_for = |generation: u64, limit: u32| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": generation,
            "profiles": {
                "p": { "filter": ["healthy"], "pick": "random" }
            },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [{ "limit": limit, "metrics": [{ "name": "candidate.in_flight" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                },
                "other": {
                    "load_limits": {
                        "single": [{ "limit": limit, "metrics": [{ "name": "candidate.in_flight" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "model-a" }, "profile": "p", "admission": "batch" },
                { "match": { "model": "model-b" }, "profile": "p", "admission": "other" }
            ]
        }))
        .expect("multi-admission spec")
    };

    let engine = counting_hosted(&doc_for(1, 1));
    let list = pool(1);
    let members_a = PublishedList::new(Arc::clone(&list));
    let members_b = PublishedList::new(Arc::clone(&list));
    let ask_model = |model: &'static str, members: &PublishedList, ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                ticket,
                ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };

    let guard1 =
        placed_guard(ask_model("model-a", &members_a, None).expect("gen 1 request passes"));
    assert_eq!(list[0].load(), 1);

    let Err(Unplaced::Held(ticket_b_gen1)) = ask_model("model-b", &members_b, None) else {
        panic!("model-b should hold while guard1 is live");
    };

    engine
        .apply(counting_validated(&doc_for(2, 1)))
        .expect("reload applies");
    let mut turn_b_gen1 = pin!(engine.turn(ticket_b_gen1));
    let (woke_b, waker_b) = recording_waker();
    let mut cx_b = Context::from_waker(&waker_b);
    assert!(
        matches!(turn_b_gen1.as_mut().poll(&mut cx_b), Poll::Pending),
        "model-b ticket filed before reload must remain pending while guard1 is live"
    );
    assert!(!woke_b.0.load(Ordering::SeqCst));
    let Err(Unplaced::Held(ticket_a)) = ask_model("model-a", &members_a, None) else {
        panic!("model-a should hold on gen 2 while guard1 is live");
    };
    let Err(Unplaced::Held(_ticket_b_gen2)) = ask_model("model-b", &members_b, None) else {
        panic!("model-b should hold on gen 2 while guard1 is live");
    };

    drop(guard1);
    let now = Instant::now();
    engine.reported(&zero_load_snapshot(&list), now);
    assert_eq!(stood(engine).0, [[0.0], [0.0]]);
    assert!(
        woke_b.0.load(Ordering::SeqCst),
        "restate must wake the surviving pre-reload model-b ticket"
    );
    assert_eq!(engine.turn(ticket_a).await, Turn::Now);
    assert_eq!(turn_b_gen1.await, Turn::Now);
    assert!(ask_model("model-a", &members_a, Some(ticket_a)).is_ok());
    assert!(ask_model("model-b", &members_b, Some(ticket_b_gen1)).is_ok());
}

#[tokio::test]
async fn candidate_in_flight_works_with_load_max_running() {
    let load_limits = json!({
        "single": [{ "limit": "load.max_running", "metrics": [{ "name": "candidate.in_flight" }] }]
    });
    let engine = counting_hosted(&random_spec(1, load_limits, 4));
    let worker = Arc::new(
        <BasicWorkerBuilder>::new(url(0))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .label("max_running_requests", "2")
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker as Arc<dyn Worker>]);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let g1 = placed_guard(place(None).expect("first"));
    let g2 = placed_guard(place(None).expect("second"));
    let now = Instant::now();
    engine.reported(&zero_load_snapshot(&list), now);
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("third request should be held at load.max_running");
    };
    drop(g1);
    let now = Instant::now();
    engine.reported(&zero_load_snapshot(&list), now);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert!(place(Some(ticket)).is_ok());
    drop(g2);
}

#[tokio::test]
async fn candidate_in_flight_preemption_works_with_sent_ttl_and_combined_sent_requests() {
    let mut doc_ttl: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [{ "least-cost": { "weight": 1.0, "terms": { "sent.requests": 1.0 } } }],
                "pick": "best",
                "sent_ttl_ms": 5000
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("spec with sent_ttl_ms");
    doc_ttl = holding(
        doc_ttl,
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine = counting_hosted(&putting_out(doc_ttl));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let victim_guard = placed_guard(victim.expect("low-priority victim places"));
    let preempted = preempted.expect("victim is listed");
    let t1 = Instant::now();
    engine.reported(&zero_load_snapshot(&list), t1);

    let ticket = match place(-5, None) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held, got {other:?}"),
    };
    let mut wait = pin!(preempted.preempted());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        wait.as_mut().poll(&mut cx).is_ready(),
        "victim must be preempted under candidate.in_flight even with sent_ttl_ms"
    );

    let mut turn = pin!(engine.turn(ticket));
    drop(victim_guard);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "high-priority ticket wakes immediately on victim guard drop"
    );

    let combined = holding(
        stock("round_robin"),
        1,
        json!({
            "single": [{
                "limit": 2,
                "metrics": [
                    { "name": "sent.requests", "multiplier": 1.0 },
                    { "name": "candidate.in_flight", "multiplier": 1.0 }
                ]
            }]
        }),
        4,
    );
    let engine2 = counting_hosted(&putting_out(combined));
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = |priority: i32| {
        engine2.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members2.lent()),
        ))
    };

    let (v1, p1) = engine2.preemptible(|| place2(-100).map(Placement::kept));
    let g1 = placed_guard(v1.expect("first victim places"));
    let p1 = p1.expect("first victim listed");
    let t2 = Instant::now();
    engine2.reported(&zero_load_snapshot(&list2), t2);
    let (v2, p2) = engine2.preemptible(|| place2(-100).map(Placement::kept));
    let g2 = placed_guard(v2.expect("second victim places"));
    let p2 = p2.expect("second victim listed");
    let t3 = Instant::now();
    engine2.reported(&zero_load_snapshot(&list2), t3);
    assert_eq!(stood(engine2).0, [[2.0]]);

    let ticket2 = match place2(-5) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held, got {other:?}"),
    };
    let evicted_first = pin!(p1.preempted()).poll(&mut cx).is_ready();
    let evicted_second = pin!(p2.preempted()).poll(&mut cx).is_ready();
    assert!(
        evicted_first ^ evicted_second,
        "exactly one victim should be evicted"
    );
    let mut turn2 = pin!(engine2.turn(ticket2));
    if evicted_first {
        drop(g1);
    } else {
        drop(g2);
    }
    assert_eq!(
        turn2.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "high-priority ticket wakes immediately after combined-rule victim drops"
    );
}

#[tokio::test]
async fn candidate_in_flight_counts_extra_guards_on_same_placed_immediately() {
    let load_limits = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }]
    });
    let engine = counting_hosted(&random_spec(1, load_limits, 4));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));

    let placement = place().expect("batch placement passes").kept();
    let placed = Placed::by_engine(
        Arc::clone(&placement.worker),
        Some(Box::new(placement.sides().0)),
        None,
    );
    let g1 = placed.guard(None);
    let g2 = placed.guard(None);
    assert_eq!(list[0].load(), 2);

    let Err(Unplaced::Held(ticket)) = place() else {
        panic!("expected 3rd request to be held immediately after 2-guard batch");
    };

    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    drop(g1);
    drop(g2);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[0.0]]);
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let engine3 = counting_hosted(&random_spec(
        1,
        json!({ "single": [{ "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    ));
    let list3 = pool(1);
    let members3 = PublishedList::new(Arc::clone(&list3));
    let place3 = || {
        engine3.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members3.lent()),
        ))
    };
    let batch = place3().expect("batch passes").kept();
    let batch_placed = Placed::by_engine(
        Arc::clone(&batch.worker),
        Some(Box::new(batch.sides().0)),
        None,
    );
    let _bg1 = batch_placed.guard(None);
    let _bg2 = batch_placed.guard(None);
    let _sg = placed_guard(place3().expect("3rd guard fits under limit 3"));
    assert_eq!(list3[0].load(), 3);
    assert!(
        matches!(place3(), Err(Unplaced::Held(_))),
        "4th request must be held immediately before any restate"
    );

    let engine_req = counting_hosted(&holding(
        stock("round_robin"),
        1,
        json!({
            "single": [
                { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                { "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] }
            ]
        }),
        4,
    ));
    let list_req = pool(1);
    let members_req = PublishedList::new(Arc::clone(&list_req));
    let place_req = || {
        engine_req.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members_req.lent()),
        ))
    };
    let p_batch = place_req().expect("first batch passes").kept();
    let p_placed = Placed::by_engine(
        Arc::clone(&p_batch.worker),
        Some(Box::new(p_batch.sides().0)),
        None,
    );
    let _rg1 = p_placed.guard(None);
    let _rg2 = p_placed.guard(None);
    let _rg3 = placed_guard(place_req().expect("second request passes; sent.requests is 1"));
    assert!(
        matches!(place_req(), Err(Unplaced::Held(_))),
        "third request is held once sent.requests reaches 2"
    );
}

#[tokio::test]
async fn candidate_in_flight_preemption_caps_cleared_send_credit_at_reported() {
    let spec = holding(
        stock("round_robin"),
        1,
        json!({
            "single": [{
                "limit": 4,
                "reopen_at_percent": 25,
                "metrics": [
                    { "name": "sent.requests", "multiplier": 1.0 },
                    { "name": "candidate.in_flight", "multiplier": 2.0 }
                ]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members.lent()),
        ))
    };

    let (v1, p1) = engine.preemptible(|| place(-100).map(Placement::kept));
    let _g1 = placed_guard(v1.expect("first victim places"));
    let p1 = p1.expect("first victim listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    let (v2, p2) = engine.preemptible(|| place(-100).map(Placement::kept));
    let _g2 = placed_guard(v2.expect("second victim places"));
    let p2 = p2.expect("second victim listed");
    let _extra = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[6.0]]);

    assert!(matches!(place(-5), Err(Unplaced::Held(_))));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(p1.preempted()).poll(&mut cx).is_pending(),
        "first victim must not be preempted when remaining load reaches ceiling"
    );
    assert!(
        pin!(p2.preempted()).poll(&mut cx).is_pending(),
        "second victim must not be preempted when remaining load reaches ceiling"
    );
}

#[tokio::test]
async fn candidate_in_flight_preemption_reopens_mixed_rule_under_finite_sent_ttl() {
    let build = |limit: u32| {
        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": {
                    "filter": ["healthy"],
                    "score": [{ "least-cost": { "weight": 1.0, "terms": { "sent.requests": 1.0 } } }],
                    "pick": "best",
                    "sent_ttl_ms": 5000
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
        }))
        .expect("spec with sent_ttl_ms");
        let doc = holding(
            doc,
            1,
            json!({
                "single": [{
                    "limit": limit,
                    "reopen_at_percent": 50,
                    "metrics": [
                        { "name": "sent.requests", "multiplier": 1.0 },
                        { "name": "candidate.in_flight", "multiplier": 1.0 }
                    ]
                }]
            }),
            4,
        );
        counting_hosted(&putting_out(doc))
    };

    let mut cx = Context::from_waker(Waker::noop());

    let engine = build(2);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members.lent()),
        ))
    };
    let (v, p) = engine.preemptible(|| place(-100).map(Placement::kept));
    let g = placed_guard(v.expect("victim places"));
    let p = p.expect("victim listed");
    engine.sweep(Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    let Err(Unplaced::Held(ticket)) = place(-5) else {
        panic!("expected high-priority arrival to take a ticket");
    };
    assert!(
        pin!(p.preempted()).poll(&mut cx).is_ready(),
        "victim must be preempted when dropping candidate.in_flight drops below ceiling"
    );
    let mut turn = pin!(engine.turn(ticket));
    drop(g);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "high-priority ticket wakes immediately once victim guard drops"
    );

    let engine_tight = build(1);
    let list_tight = pool(1);
    let members_tight = PublishedList::new(Arc::clone(&list_tight));
    let place_tight = |priority: i32| {
        engine_tight.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members_tight.lent()),
        ))
    };
    let (v2, p2) = engine_tight.preemptible(|| place_tight(-100).map(Placement::kept));
    let _g2 = placed_guard(v2.expect("victim places"));
    let p2 = p2.expect("victim listed");
    engine_tight.sweep(Instant::now());
    assert!(matches!(place_tight(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(p2.preempted()).poll(&mut cx).is_pending(),
        "victim must not be preempted when retained TTL credit reaches ceiling"
    );

    let engine_live = build(2);
    let list_live = pool(1);
    let members_live = PublishedList::new(Arc::clone(&list_live));
    let place_live = |priority: i32| {
        engine_live.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members_live.lent()),
        ))
    };
    let (v3, p3) = engine_live.preemptible(|| place_live(-100).map(Placement::kept));
    let g3 = placed_guard(v3.expect("victim places"));
    let p3 = p3.expect("victim listed");
    let Err(Unplaced::Held(ticket3)) = place_live(-5) else {
        panic!("expected high-priority arrival to take a ticket");
    };
    assert!(
        pin!(p3.preempted()).poll(&mut cx).is_ready(),
        "victim still in load.on must be preempted when dropping candidate.in_flight reaches reopen"
    );
    let mut turn3 = pin!(engine_live.turn(ticket3));
    drop(g3);
    assert_eq!(turn3.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let engine_live_tight = build(1);
    let list_live_tight = pool(1);
    let members_live_tight = PublishedList::new(Arc::clone(&list_live_tight));
    let place_live_tight = |priority: i32| {
        engine_live_tight.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members_live_tight.lent()),
        ))
    };
    let (v4, p4) = engine_live_tight.preemptible(|| place_live_tight(-100).map(Placement::kept));
    let _g4 = placed_guard(v4.expect("victim places"));
    let p4 = p4.expect("victim listed");
    assert!(matches!(place_live_tight(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(p4.preempted()).poll(&mut cx).is_pending(),
        "victim still in load.on must not be preempted when TTL credit reaches ceiling"
    );
}

#[tokio::test]
async fn candidate_in_flight_preemption_evicts_two_item_batch_under_tight_reopen() {
    let build = || {
        let spec = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        );
        counting_hosted(&putting_out(spec))
    };
    let mut cx = Context::from_waker(Waker::noop());

    for after_restate in [false, true] {
        let engine = build();
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |priority: i32| {
            engine.place(&request(
                priority,
                0,
                None,
                WorkerLists::Single(members.lent()),
            ))
        };

        let filler = placed_guard(place(-100).map(Placement::kept).expect("filler places"));
        let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
        let victim = victim.expect("batch victim places");
        let placed = Placed::by_engine(
            Arc::clone(&victim.worker),
            Some(Box::new(victim.sides().0)),
            None,
        );
        let g1 = placed.guard(None);
        let g2 = placed.guard(None);
        let preempted = preempted.expect("batch victim is listed");
        assert_eq!(list[0].load(), 3);

        if after_restate {
            engine.reported(&zero_load_snapshot(&list), Instant::now());
            assert_eq!(stood(engine).0, [[3.0]]);
        }

        let Err(Unplaced::Held(ticket)) = place(-5) else {
            panic!(
                "expected high-priority arrival to take a ticket (after_restate={after_restate})"
            );
        };
        assert!(
            pin!(preempted.preempted()).poll(&mut cx).is_ready(),
            "2-guard batch must be preempted (after_restate={after_restate})"
        );

        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut turn_cx = Context::from_waker(&waker);
        drop(g1);
        assert!(
            turn.as_mut().poll(&mut turn_cx).is_pending(),
            "worker still has 2 live guards (>= ceiling 2) before g2 drops"
        );
        assert!(!woke.0.load(Ordering::SeqCst));
        drop(g2);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "dropping g2 must wake the pending ticket before polling again (after_restate={after_restate})"
        );
        assert_eq!(
            turn.as_mut().poll(&mut turn_cx),
            Poll::Ready(Turn::Now),
            "ticket wakes immediately once g2 drops (after_restate={after_restate})"
        );
        drop(filler);
    }
}

#[tokio::test]
async fn candidate_in_flight_preemption_caps_report_credit_by_fractional_share() {
    let build = |limit: u32| {
        let mut spec = holding(
            stock("round_robin"),
            1,
            json!({
                "single": [{
                    "limit": limit,
                    "reopen_at_percent": 20,
                    "metrics": [
                        { "name": "load.queued", "multiplier": 1.0 },
                        { "name": "sent.requests", "multiplier": 1.0 },
                        { "name": "candidate.in_flight", "multiplier": 1.0 }
                    ]
                }]
            }),
            4,
        );
        spec.admissions
            .get_mut("batch")
            .expect("batch admission")
            .share = serde_json::from_value(json!(0.5)).expect("fractional share");
        counting_hosted(&putting_out(spec))
    };
    let queued_four_snapshot = |workers: &[Arc<dyn Worker>]| {
        let entries = workers
            .iter()
            .map(|worker| {
                let mut load = one_rank_load_reqs_only(4, 0.0, 0.0);
                load.loads[0].num_running_reqs = 0;
                (worker.url().to_owned(), load)
            })
            .collect();
        LoadSnapshot::from_loads_for_test(entries)
    };
    let mut cx = Context::from_waker(Waker::noop());

    let engine = build(5);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    let (v1, p1) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let _g1 = placed_guard(v1.expect("first victim places"));
    let p1 = p1.expect("first victim listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    let (v2, p2) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let _g2 = placed_guard(v2.expect("second victim places"));
    let p2 = p2.expect("second victim listed");
    engine.reported(&queued_four_snapshot(&list), Instant::now());

    assert!(matches!(place(-5, None), Err(Unplaced::Held(_))));
    assert!(
        pin!(p1.preempted()).poll(&mut cx).is_pending(),
        "first victim must not be preempted when remaining load reaches fractional ceiling"
    );
    assert!(
        pin!(p2.preempted()).poll(&mut cx).is_pending(),
        "second victim must not be preempted when remaining load reaches fractional ceiling"
    );

    let engine_ok = build(6);
    let list_ok = pool(1);
    let members_ok = PublishedList::new(Arc::clone(&list_ok));
    let place_ok = |priority: i32, ticket: Option<Ticket>| {
        engine_ok.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members_ok.lent()),
        ))
    };
    engine_ok.reported(&zero_load_snapshot(&list_ok), Instant::now());
    let (v3, p3) = engine_ok.preemptible(|| place_ok(-100, None).map(Placement::kept));
    let _g3 = placed_guard(v3.expect("first victim places"));
    let p3 = p3.expect("first victim listed");
    engine_ok.reported(&zero_load_snapshot(&list_ok), Instant::now());
    let (v4, p4) = engine_ok.preemptible(|| place_ok(-100, None).map(Placement::kept));
    let _g4 = placed_guard(v4.expect("second victim places"));
    let p4 = p4.expect("second victim listed");
    engine_ok.reported(&queued_four_snapshot(&list_ok), Instant::now());

    assert!(matches!(place_ok(-5, None), Err(Unplaced::Held(_))));
    assert!(
        pin!(p3.preempted()).poll(&mut cx).is_ready()
            ^ pin!(p4.preempted()).poll(&mut cx).is_ready(),
        "exactly one victim should be preempted when remaining load drops under fractional ceiling"
    );
}

#[tokio::test]
async fn candidate_in_flight_preemption_evicts_unsent_booking_under_finite_sent_ttl() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [{ "least-cost": { "weight": 1.0, "terms": { "sent.requests": 1.0 } } }],
                "pick": "best",
                "sent_ttl_ms": 5000
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("spec with sent_ttl_ms");
    let doc = holding(
        doc,
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [
                    { "name": "sent.requests", "multiplier": 1.0 },
                    { "name": "candidate.in_flight", "multiplier": 1.0 }
                ]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(doc));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members.lent()),
        ))
    };

    let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
    let victim = victim.expect("unsent victim places");
    let preempted = preempted.expect("unsent victim is listed");
    assert_eq!(list[0].load(), 0);

    let Err(Unplaced::Held(ticket)) = place(-5) else {
        panic!("expected high-priority arrival to take a ticket");
    };
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(preempted.preempted()).poll(&mut cx).is_ready(),
        "unsent booking must be preempted even under finite sent_ttl_ms and 25% reopen"
    );

    let mut turn = pin!(engine.turn(ticket));
    drop(victim);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "high-priority ticket wakes immediately when unsent placement drops"
    );
}

#[tokio::test]
async fn candidate_in_flight_preemption_tracks_primary_guard_when_request_end_retained() {
    let mut cx = Context::from_waker(Waker::noop());

    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members.lent()),
        ))
    };

    let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
    let victim = victim.expect("batch victim places");
    let placed = Placed::by_engine(
        Arc::clone(&victim.worker),
        Some(Box::new(victim.sides().0)),
        None,
    );
    let g1 = placed.guard(None);
    let _g2 = placed.guard(None);
    let _end = RequestEnd::of(&g1);
    let preempted = preempted.expect("batch victim is listed");
    assert!(!_end.is_empty(), "RequestEnd must keep the placement alive");

    drop(g1);
    let _other1 = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    let _other2 = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    assert_eq!(list[0].load(), 3);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[3.0]]);

    assert!(matches!(place(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(preempted.preempted()).poll(&mut cx).is_pending(),
        "batch with dropped primary guard must not be credited for 2 guards"
    );

    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine1 = counting_hosted(&putting_out(spec1));
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = |priority: i32| {
        engine1.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members1.lent()),
        ))
    };
    let (v1, p1) = engine1.preemptible(|| place1(-100).map(Placement::kept));
    let g = placed_guard(v1.expect("single victim places"));
    let _end1 = RequestEnd::of(&g);
    let p1 = p1.expect("single victim is listed");
    drop(g);
    let _other1 = WorkerLoadGuard::with_key(Arc::clone(&list1[0]), None);
    engine1.reported(&zero_load_snapshot(&list1), Instant::now());
    assert_eq!(stood(engine1).0, [[1.0]]);
    assert!(matches!(place1(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(p1.preempted()).poll(&mut cx).is_pending(),
        "listed request with 0 live guards must not be preempted under candidate.in_flight"
    );
}

#[tokio::test]
async fn candidate_in_flight_evicted_batch_with_retained_request_end_hands_room_once() {
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let filler = placed_guard(
        place(-100, None)
            .map(Placement::kept)
            .expect("filler places"),
    );
    let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let victim = victim.expect("batch victim places");
    let placed = Placed::by_engine(
        Arc::clone(&victim.worker),
        Some(Box::new(victim.sides().0)),
        None,
    );
    let g1 = placed.guard(None);
    let g2 = placed.guard(None);
    let end = RequestEnd::of(&g1);
    let preempted = preempted.expect("batch victim is listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());

    let Err(Unplaced::Held(ticket1)) = place(-5, None) else {
        panic!("expected first high-priority arrival to wait");
    };
    let Err(Unplaced::Held(ticket2)) = place(-5, None) else {
        panic!("expected second high-priority arrival to wait");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(pin!(preempted.preempted()).poll(&mut noop_cx).is_ready());

    let mut turn1 = pin!(engine.turn(ticket1));
    let (woke1, waker1) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut turn2 = pin!(engine.turn(ticket2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    drop(g1);
    assert!(!woke1.0.load(Ordering::SeqCst));
    drop(g2);
    assert!(woke1.0.load(Ordering::SeqCst), "g2 must wake ticket1");
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    assert!(!woke2.0.load(Ordering::SeqCst), "only one turn is handed");
    assert!(!room_is_owed(engine), "handed turn leaves nothing owed");

    let g_hi1 = placed_guard(place(-5, Some(ticket1)).expect("ticket1 places"));
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert!(
        !woke2.0.load(Ordering::SeqCst),
        "ticket2 must remain pending while capacity is full before RequestEnd drop"
    );
    drop(end);
    assert!(
        !woke2.0.load(Ordering::SeqCst),
        "retained RequestEnd drop must not wake a second ticket"
    );
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    assert!(
        !room_is_owed(engine),
        "retained RequestEnd drop after wake must leave no turn owed"
    );

    drop(filler);
    assert!(
        !woke2.0.load(Ordering::SeqCst),
        "ordinary drop after retained RequestEnd must respect 25% reopen mark at 1/2"
    );
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    drop(g_hi1);
    assert!(
        woke2.0.load(Ordering::SeqCst),
        "dropping to 0/2 must cross 25% reopen mark and wake ticket2"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
}

#[tokio::test]
async fn past_guard_ahead_preserves_rearm_for_unsent_in_flight_victim() {
    for drop_ahead_after_evict in [false, true] {
        let spec = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        );
        let engine = counting_hosted(&putting_out(spec));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |priority: i32, ticket: Option<Ticket>| {
            engine.place(&request(
                priority,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
        };

        let filler = placed_guard(
            place(-100, None)
                .map(Placement::kept)
                .expect("filler places"),
        );
        let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
        let victim = victim.expect("unsent victim places");
        let preempted = preempted.expect("victim is listed");
        let mut g_ahead = Some(victim.guard_ahead(None));
        if !drop_ahead_after_evict {
            drop(g_ahead.take());
        }
        engine.reported(&zero_load_snapshot(&list), Instant::now());
        let Err(Unplaced::Held(ticket1)) = place(-5, None) else {
            panic!("expected ticket1 to wait");
        };
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert!(pin!(preempted.preempted()).poll(&mut noop_cx).is_ready());
        if drop_ahead_after_evict {
            drop(g_ahead.take());
        }
        let mut turn1 = pin!(engine.turn(ticket1));
        drop(filler);
        assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        let _g_hi1 = placed_guard(place(-5, Some(ticket1)).expect("ticket1 refills 2/2"));
        let Err(Unplaced::Held(ticket2)) = place(-5, None) else {
            panic!("expected ticket2 to wait at 2/2");
        };
        let mut turn2 = pin!(engine.turn(ticket2));
        assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
        drop((victim, preempted));
        assert_eq!(
            turn2.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "drop_ahead_after_evict={drop_ahead_after_evict}: dropping unsent victim after past guard_ahead must rearm and wake ticket2 at 1/2"
        );
    }

    // Dropping an unsent guard_ahead while victim stays alive must not rearm for an ordinary drop.
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 3,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };
    let f1 = placed_guard(place(-100, None).map(Placement::kept).expect("f1 places"));
    let f2 = placed_guard(place(-100, None).map(Placement::kept).expect("f2 places"));
    let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let victim = victim.expect("victim places");
    let preempted = preempted.expect("victim listed");
    let g_ahead = victim.guard_ahead(None);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    let Err(Unplaced::Held(t1)) = place(-5, None) else {
        panic!("expected t1 to wait");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(pin!(preempted.preempted()).poll(&mut noop_cx).is_ready());
    let mut turn1 = pin!(engine.turn(t1));
    drop(f1);
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    let _g_hi1 = placed_guard(place(-5, Some(t1)).expect("t1 refills 3/3"));
    let Err(Unplaced::Held(t2)) = place(-5, None) else {
        panic!("expected t2 to wait at 3/3");
    };
    let mut turn2 = pin!(engine.turn(t2));
    drop(g_ahead);
    drop(f2);
    assert!(
        turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "unsent guard_ahead drop must not rearm preempt_reopen for unrelated ordinary drop f2 at 2/3"
    );
    drop((victim, preempted));
    assert_eq!(
        turn2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping unsent victim itself must rearm and wake t2 at 1/3 above 25% mark"
    );
}

#[tokio::test]
async fn last_sent_guard_dropping_between_put_out_and_evict_arm_wakes_ticket() {
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let filler = placed_guard(
        place(-100, None)
            .map(Placement::kept)
            .expect("filler places"),
    );
    let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let g_victim = placed_guard(victim.expect("victim places"));
    let preempted = preempted.expect("victim is listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());

    let (go_tx, go_rx) = mpsc::channel();
    let (restated_tx, restated_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let dropper = thread::spawn(move || {
        go_rx.recv().expect("go signal");
        let sent = Arc::new(AtomicBool::new(false));
        let tx = restated_tx;
        let _hook = on_worker_load(move |w| {
            if w.load() == 1 && !sent.swap(true, Ordering::SeqCst) {
                let _ = tx.send(());
            }
        });
        drop(g_victim);
        let _ = done_tx.send(());
    });
    at_the_evict(move || {
        go_tx.send(()).expect("trigger victim guard drop");
        restated_rx.recv().expect("guard drop reached restate");
        let _ = done_rx.recv_timeout(Duration::from_millis(25));
    });

    let Err(Unplaced::Held(ticket1)) = place(-5, None) else {
        panic!("expected high-priority arrival to wait and evict");
    };
    dropper.join().expect("dropper thread panicked");

    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(pin!(preempted.preempted()).poll(&mut noop_cx).is_ready());
    let mut turn1 = pin!(engine.turn(ticket1));
    assert_eq!(
        turn1.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "last sent guard dropping right after PUT_OUT must reopen at 1/2 and wake ticket1"
    );
    assert!(
        !room_is_owed(engine),
        "completed handoff must leave no owed turn"
    );
    drop((filler, preempted));
}

#[tokio::test]
async fn concurrent_unsent_guard_ahead_releases_rearm_when_unit_freed() {
    #[derive(Debug)]
    struct BarrierSink(Arc<Barrier>);
    impl RequestCompletionSink for BarrierSink {
        fn request_completed(&self, _worker: &dyn Worker) {
            self.0.wait();
        }
    }

    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 3,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let filler = placed_guard(
        place(-100, None)
            .map(Placement::kept)
            .expect("filler places"),
    );
    let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let victim = victim.expect("unsent victim places");
    let preempted = preempted.expect("victim listed");
    let g1 = victim.guard_ahead(None);
    let g2 = victim.guard_ahead(None);
    engine.reported(&zero_load_snapshot(&list), Instant::now());

    let Err(Unplaced::Held(ticket1)) = place(-5, None) else {
        panic!("expected ticket1 to wait at 3/3");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(pin!(preempted.preempted()).poll(&mut noop_cx).is_ready());
    let mut turn1 = pin!(engine.turn(ticket1));
    drop(filler);
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    let _g_hi1 = placed_guard(place(-5, Some(ticket1)).expect("ticket1 refills 3/3"));

    let Err(Unplaced::Held(ticket2)) = place(-5, None) else {
        panic!("expected ticket2 to wait at 3/3");
    };
    let mut turn2 = pin!(engine.turn(ticket2));
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());

    let barrier = Arc::new(Barrier::new(2));
    list[0].set_completion_sink(Some(Arc::new(BarrierSink(barrier))));
    let t1 = thread::spawn(move || drop(g1));
    let t2 = thread::spawn(move || drop(g2));
    t1.join().expect("g1 drop thread");
    t2.join().expect("g2 drop thread");
    list[0].set_completion_sink(None);

    assert_eq!(
        turn2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "one of two concurrent unsent guard_ahead drops freed an in-flight unit and must wake ticket2 at 2/3"
    );
    drop((victim, preempted, _g_hi1));
}

#[tokio::test]
async fn first_fit_reopen_on_request_path_defers_wake_to_upkeep_without_inline_book_scan() {
    let spec = queued(
        random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        ),
        json!([
            {
                "priority": -1,
                "size": 4,
                "timeout_ms": 30_000,
                "order": "first-fit",
                "can_preempt": true
            },
            {
                "priority": -100,
                "size": 4,
                "timeout_ms": 30_000,
                "preemptible": "before_first_byte"
            }
        ]),
    );
    let engine = counting_hosted(&spec);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let filler = placed_guard(place(-100, None).map(Placement::kept).expect("filler"));
    let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let g_victim = placed_guard(victim.expect("victim places"));
    let preempted = preempted.expect("victim listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    drop(filler);

    let wake_orders = engine.ticket_wake();
    let mut noop_cx = Context::from_waker(Waker::noop());
    let Err(Unplaced::Held(t1)) = place(-5, None) else {
        panic!("worker closed in hysteresis at 1/2 must hold first-fit arrival");
    };
    let mut turn1 = pin!(engine.turn(t1));
    assert!(
        turn1.as_mut().poll(&mut noop_cx).is_pending(),
        "request-path first-fit reopen must defer wake to upkeep instead of scanning under file lock"
    );
    assert!(
        pin!(wake_orders.notified()).poll(&mut noop_cx).is_ready(),
        "deferred first-fit reopen must notify upkeep"
    );
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_pending(),
        "victim on hysteresis worker must stay alive"
    );

    engine.wake_tickets(Instant::now());
    assert_eq!(
        turn1.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "upkeep wake_tickets must reopen hysteresis worker and wake first-fit ticket"
    );
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_pending(),
        "upkeep hysteresis reopen must not evict victim"
    );
    let g_hi = placed_guard(
        place(-5, Some(t1))
            .map(Placement::kept)
            .expect("t1 places after upkeep reopen"),
    );
    drop((g_hi, g_victim));
}

#[tokio::test]
async fn auto_share_preemption_weights_reported_credit_by_one() {
    let mut spec = holding(
        stock("round_robin"),
        1,
        json!({
            "single": [{
                "limit": 4,
                "reopen_at_percent": 50,
                "metrics": [
                    { "name": "load.running", "multiplier": 1.0 },
                    { "name": "sent.requests", "multiplier": 1.0 }
                ]
            }]
        }),
        4,
    );
    // `0.0` encodes `share: auto` on `Admission::share`.
    spec.admissions
        .get_mut("batch")
        .expect("batch admission")
        .share = 0.0;
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .stating_hosts()
        .counting_worker_load();
    let applied =
        AppliedSpec::validate_in(&putting_out(spec), &catalog, &[]).expect("auto-share spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    engine.set_hosts(NonZeroU32::new(2).expect("two gateways"));
    engine.admitted_swept(Instant::now());
    assert!(!engine.awaits_hosts());

    let running_snapshot = |workers: &[Arc<dyn Worker>], running: i32| {
        let entries = workers
            .iter()
            .map(|worker| {
                let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
                load.loads[0].num_running_reqs = running;
                (worker.url().to_owned(), load)
            })
            .collect();
        LoadSnapshot::from_loads_for_test(entries)
    };

    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    engine.reported(&running_snapshot(&list, 0), Instant::now());
    let (victim, preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let _victim_guard = placed_guard(victim.expect("victim places"));
    let preempted = preempted.expect("victim is listed");

    engine.reported(&running_snapshot(&list, 5), Instant::now());
    let Err(Unplaced::Held(refused_ticket)) = place(-5, None) else {
        panic!("expected high-priority arrival to wait");
    };
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(preempted.preempted()).poll(&mut cx).is_pending(),
        "victim must not be preempted under share: auto when reported=5 reaches ceiling(4)+1"
    );
    engine.give_up(refused_ticket, ReleaseReason::ClientGone);

    engine.reported(&running_snapshot(&list, 4), Instant::now());
    assert!(matches!(place(-5, None), Err(Unplaced::Held(_))));
    assert!(
        pin!(preempted.preempted()).poll(&mut cx).is_ready(),
        "victim should be preempted once reported=4 drops under ceiling(4)+1"
    );
}

#[tokio::test]
async fn candidate_in_flight_evicted_batch_wakes_new_generation_ticket_after_reload() {
    let spec_for = |generation: u64, limit: u32, reopen: u8| {
        putting_out(random_spec(
            generation,
            json!({
                "single": [{
                    "limit": limit,
                    "reopen_at_percent": reopen,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        ))
    };
    let engine = counting_hosted(&spec_for(1, 2, 25));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members.lent()),
        ))
    };

    let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
    let victim = victim.expect("gen 1 batch places");
    let placed = Placed::by_engine(
        Arc::clone(&victim.worker),
        Some(Box::new(victim.sides().0)),
        None,
    );
    let g1 = placed.guard(None);
    let g2 = placed.guard(None);
    let preempted = preempted.expect("gen 1 batch is listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());

    let Err(Unplaced::Held(ticket_gen1)) = place(-5) else {
        panic!("expected gen 1 arrival to wait and evict batch");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(pin!(preempted.preempted()).poll(&mut noop_cx).is_ready());
    engine.give_up(ticket_gen1, ReleaseReason::ClientGone);
    drop(g1);
    assert_eq!(list[0].load(), 1);

    engine
        .apply(counting_validated(&spec_for(2, 1, 50)))
        .expect("gen 2 applies");
    let Err(Unplaced::Held(ticket_gen2)) = place(-5) else {
        panic!("expected gen 2 arrival to wait while g2 holds worker.load() == 1");
    };
    let mut turn_gen2 = pin!(engine.turn(ticket_gen2));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn_gen2.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));

    drop(g2);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping g2 after reload must wake the gen 2 ticket immediately"
    );
    assert_eq!(turn_gen2.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

#[tokio::test]
async fn candidate_in_flight_preemption_refreshes_load_on_partial_batch_guard_drop() {
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members.lent()),
        ))
    };

    let _filler = placed_guard(place(-100).map(Placement::kept).expect("filler places"));
    let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
    let victim = victim.expect("batch victim places");
    let placed = Placed::by_engine(
        Arc::clone(&victim.worker),
        Some(Box::new(victim.sides().0)),
        None,
    );
    let g1 = placed.guard(None);
    let g2 = placed.guard(None);
    let _end = RequestEnd::of(&g1);
    let preempted = preempted.expect("batch victim is listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[3.0]]);

    drop(g1);
    assert_eq!(list[0].load(), 2);
    assert_eq!(stood(engine).0, [[2.0]]);

    let Err(Unplaced::Held(ticket)) = place(-5) else {
        panic!("expected high-priority arrival to wait while g2 holds load at ceiling 2");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
        "partially completed batch must still be preempted before next report"
    );

    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    drop(g2);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping remaining batch guard must wake the ticket immediately"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

#[tokio::test]
async fn candidate_in_flight_preemption_works_via_direct_placement_sent_and_external_guard() {
    let build = || {
        let spec = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 1,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        );
        counting_hosted(&putting_out(spec))
    };

    let engine = build();
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members.lent()),
        ))
    };

    let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
    let mut victim = victim.expect("victim places");
    let preempted = preempted.expect("victim is listed");
    let guard = victim.guard(None);
    assert_eq!(list[0].load(), 1);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[1.0]]);

    let Err(Unplaced::Held(ticket)) = place(-5) else {
        panic!("expected high-priority arrival to wait at limit 1");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
        "Placement::guard victim must be preempted under candidate.in_flight"
    );

    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));

    drop(guard);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping standalone guard must wake the high-priority ticket immediately"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(victim);

    let engine2 = build();
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = |priority: i32| {
        engine2.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members2.lent()),
        ))
    };

    let (victim2, preempted2) = engine2.preemptible(|| place2(-100).map(Placement::kept));
    let mut victim2 = victim2.expect("victim2 places");
    let preempted2 = preempted2.expect("victim2 is listed");
    let guard2 = victim2.guard(None);
    drop(guard2);
    let _unrelated = WorkerLoadGuard::with_key(Arc::clone(&list2[0]), None);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[1.0]]);

    assert!(matches!(place2(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(preempted2.preempted()).poll(&mut noop_cx).is_pending(),
        "placement whose standalone guard already dropped must not be evicted"
    );
    drop(victim2);
}

#[tokio::test]
async fn candidate_in_flight_normal_guard_drop_wakes_equal_priority_ticket_without_report() {
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&putting_out(spec));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let (first, _preempted) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let g1 = placed_guard(first.expect("first request places"));
    let _end = RequestEnd::of(&g1);
    assert!(!_end.is_empty());
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[1.0]]);

    let Err(Unplaced::Held(ticket)) = place(-100, None) else {
        panic!("expected equal-priority arrival to wait at limit 1");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));

    drop(g1);
    assert_eq!(list[0].load(), 0);
    assert_eq!(stood(engine).0, [[0.0]]);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "normal guard drop must wake equal-priority waiting ticket without another report"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert!(place(-100, Some(ticket)).is_ok());

    let unlisted_spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine_unlisted = counting_hosted(&unlisted_spec);
    let list_unlisted = pool(1);
    let members_unlisted = PublishedList::new(Arc::clone(&list_unlisted));
    let place_unlisted = |priority: i32, ticket: Option<Ticket>| {
        engine_unlisted.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members_unlisted.lent()),
        ))
    };
    let g_unlisted = placed_guard(place_unlisted(-100, None).expect("unlisted request places"));
    let _end_unlisted = RequestEnd::of(&g_unlisted);
    assert!(
        !_end_unlisted.is_empty(),
        "unlisted leased Placed::guard() must still yield a nonempty RequestEnd"
    );
    engine_unlisted.reported(&zero_load_snapshot(&list_unlisted), Instant::now());
    assert_eq!(stood(engine_unlisted).0, [[1.0]]);
    let Err(Unplaced::Held(t_unlisted)) = place_unlisted(-100, None) else {
        panic!("expected second request to wait at limit 1");
    };
    let mut turn_u = pin!(engine_unlisted.turn(t_unlisted));
    let (woke_u, waker_u) = recording_waker();
    let mut cx_u = Context::from_waker(&waker_u);
    assert!(turn_u.as_mut().poll(&mut cx_u).is_pending());
    drop(g_unlisted);
    assert_eq!(list_unlisted[0].load(), 0);
    assert!(
        woke_u.0.load(Ordering::SeqCst),
        "unlisted guard drop must wake waiting ticket even while RequestEnd keeps the lease alive"
    );
    assert_eq!(turn_u.as_mut().poll(&mut cx_u), Poll::Ready(Turn::Now));
    assert!(place_unlisted(-100, Some(t_unlisted)).is_ok());
    drop(_end_unlisted);
}

#[tokio::test]
async fn candidate_in_flight_guard_composition_and_placement_guard_ahead() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    let spec2 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine2 = counting_hosted(&putting_out(spec2));
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = |priority: i32| {
        engine2.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members2.lent()),
        ))
    };

    let (victim2, preempted2) = engine2.preemptible(|| place2(-100).map(Placement::kept));
    let mut victim2 = victim2.expect("victim2 places");
    let preempted2 = preempted2.expect("victim2 is listed");
    let _guard2 = victim2.guard_ahead(None);
    victim2.sent(Side::Single);
    let _unrelated1 = WorkerLoadGuard::with_key(Arc::clone(&list2[0]), None);
    let _unrelated2 = WorkerLoadGuard::with_key(Arc::clone(&list2[0]), None);
    assert_eq!(list2[0].load(), 3);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[3.0]]);

    assert!(matches!(place2(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(preempted2.preempted()).poll(&mut noop_cx).is_pending(),
        "guard_ahead + sent must credit 1 live guard, not 2"
    );

    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine1 = counting_hosted(&putting_out(spec1));
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = |priority: i32| {
        engine1.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members1.lent()),
        ))
    };

    let (victim1, preempted1) = engine1.preemptible(|| place1(-100).map(Placement::kept));
    let mut victim1 = victim1.expect("victim1 places");
    let preempted1 = preempted1.expect("victim1 is listed");
    let guard1 = victim1
        .guard(None)
        .keeping(Box::new(String::from("host-after")));
    assert_eq!(
        guard1
            .kept()
            .and_then(|v| v.downcast_ref::<String>())
            .map(String::as_str),
        Some("host-after")
    );
    engine1.reported(&zero_load_snapshot(&list1), Instant::now());

    let Err(Unplaced::Held(ticket1)) = place1(-5) else {
        panic!("expected high-priority arrival to wait at limit 1");
    };
    assert!(
        pin!(preempted1.preempted()).poll(&mut noop_cx).is_ready(),
        "keeping after Placement::guard must preserve preemption credit"
    );
    let mut turn1 = pin!(engine1.turn(ticket1));
    let (woke1, waker1) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    drop(guard1);
    assert!(
        woke1.0.load(Ordering::SeqCst),
        "dropping tagged guard must still wake the evicted turn immediately"
    );
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    drop(victim1);

    let engine3 = counting_hosted(&putting_out(random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    )));
    let list3 = pool(1);
    let members3 = PublishedList::new(Arc::clone(&list3));
    let (p3, _preempted3) = engine3.preemptible(|| {
        engine3
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members3.lent()),
            ))
            .map(Placement::kept)
    });
    let p3 = p3.expect("placed");
    let placed3 = Placed::by_engine(Arc::clone(&p3.worker), Some(Box::new(p3.sides().0)), None);
    let ahead = placed3
        .ahead(None)
        .keeping(Box::new(String::from("pre-tag")));
    let sent = placed3.sent(ahead);
    assert_eq!(
        sent.kept_ref::<String>().map(String::as_str),
        Some("pre-tag")
    );
    assert!(
        !RequestEnd::of(&sent).is_empty(),
        "RequestEnd::of must find placement side on a pre-tagged Placed::ahead guard"
    );
    let retagged = sent.keeping(Box::new(String::from("post-tag")));
    assert_eq!(
        retagged.kept_ref::<String>().map(String::as_str),
        Some("post-tag")
    );
    assert!(
        !RequestEnd::of(&retagged).is_empty(),
        "RequestEnd::of must still find placement side after post-send keeping"
    );
}

#[tokio::test]
async fn candidate_in_flight_placement_guard_tracks_two_distinct_batch_guards() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    for after_restate in [false, true] {
        let spec = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        );
        let engine = counting_hosted(&putting_out(spec));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |priority: i32| {
            engine.place(&request(
                priority,
                0,
                None,
                WorkerLists::Single(members.lent()),
            ))
        };

        let _filler = placed_guard(place(-100).map(Placement::kept).expect("filler places"));
        let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
        let mut victim = victim.expect("batch victim places");
        let preempted = preempted.expect("batch victim is listed");

        let g1 = victim.guard(None);
        let g2 = victim.guard(None);
        assert_eq!(list[0].load(), 3);

        if after_restate {
            engine.reported(&zero_load_snapshot(&list), Instant::now());
            assert_eq!(stood(engine).0, [[3.0]]);
        }

        let Err(Unplaced::Held(ticket)) = place(-5) else {
            panic!(
                "expected high-priority arrival to wait at limit 2 (after_restate={after_restate})"
            );
        };
        assert!(
            pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
            "2-guard Placement::guard batch must be preempted (after_restate={after_restate})"
        );

        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        drop(g1);
        assert!(
            turn.as_mut().poll(&mut cx).is_pending(),
            "2 live guards remain (>= ceiling 2) before g2 drops (after_restate={after_restate})"
        );
        assert!(!woke.0.load(Ordering::SeqCst));
        drop(g2);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "dropping g2 must wake the evicted ticket immediately (after_restate={after_restate})"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(victim);
    }

    let spec_unlisted = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine_unlisted = counting_hosted(&spec_unlisted);
    let list_unlisted = pool(1);
    let members_unlisted = PublishedList::new(Arc::clone(&list_unlisted));
    let place_unlisted = |priority: i32| {
        engine_unlisted.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members_unlisted.lent()),
        ))
    };

    let mut p = place_unlisted(-100)
        .map(Placement::kept)
        .expect("first unlisted request places");
    let _g1 = p
        .guard(None)
        .keeping(Box::new(String::from("unlisted-ctx")));
    assert_eq!(
        _g1.kept()
            .and_then(|v| v.downcast_ref::<String>())
            .map(String::as_str),
        Some("unlisted-ctx"),
        "unlisted Placement::guard must preserve host keeping() payload in guard.kept()"
    );
    assert_eq!(
        stood(engine_unlisted).0,
        [[1.0]],
        "first unlisted Placement::guard must count once"
    );
    let _g2 = p.guard(None);
    assert_eq!(
        stood(engine_unlisted).0,
        [[2.0]],
        "second distinct guard must fill limit: 2 immediately before any report"
    );
    assert!(
        matches!(place_unlisted(-100), Err(Unplaced::Held(_))),
        "2-guard unlisted batch must saturate limit: 2 before any report"
    );
    drop((p, _g1, _g2));

    let spec_order = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine_order = counting_hosted(&spec_order);
    let list_order = pool(1);
    let members_order = PublishedList::new(Arc::clone(&list_order));
    let place_order = |ticket: Option<Ticket>| {
        engine_order.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members_order.lent()),
        ))
    };

    let mut pa = place_order(None)
        .map(Placement::kept)
        .expect("order (a) places");
    assert!(pa.leased());
    let ga = pa.guard(None);
    let Err(Unplaced::Held(ta)) = place_order(None) else {
        panic!("order (a) waiter must hold at limit 1");
    };
    let mut turn_a = pin!(engine_order.turn(ta));
    let (woke_a, waker_a) = recording_waker();
    let mut cx_a = Context::from_waker(&waker_a);
    assert!(turn_a.as_mut().poll(&mut cx_a).is_pending());
    drop(pa);
    assert!(
        turn_a.as_mut().poll(&mut cx_a).is_pending(),
        "ending Placement while standalone guard lives leaves load at 1"
    );
    drop(ga);
    assert!(
        woke_a.0.load(Ordering::SeqCst),
        "dropping standalone guard after Placement ended must wake the waiter at once"
    );
    assert_eq!(turn_a.as_mut().poll(&mut cx_a), Poll::Ready(Turn::Now));
    drop(place_order(Some(ta)).expect("order (a) waiter takes its turn"));

    let mut pb = place_order(None)
        .map(Placement::kept)
        .expect("order (b) places");
    assert!(pb.leased());
    let gb = pb.guard(None);
    let Err(Unplaced::Held(tb)) = place_order(None) else {
        panic!("order (b) waiter must hold at limit 1");
    };
    let mut turn_b = pin!(engine_order.turn(tb));
    let (woke_b, waker_b) = recording_waker();
    let mut cx_b = Context::from_waker(&waker_b);
    assert!(turn_b.as_mut().poll(&mut cx_b).is_pending());
    drop(gb);
    assert!(
        woke_b.0.load(Ordering::SeqCst),
        "dropping standalone guard while Placement lives must wake the waiter at once"
    );
    assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Ready(Turn::Now));
    drop((
        place_order(Some(tb)).expect("order (b) waiter takes its turn"),
        pb,
    ));

    let spec_other = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "metrics": [{ "name": "sent.requests" }]
            }]
        }),
        4,
    );
    let engine_other = counting_hosted(&spec_other);
    let list_other = pool(1);
    let members_other = PublishedList::new(Arc::clone(&list_other));
    let mut p_other = engine_other
        .place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members_other.lent()),
        ))
        .map(Placement::kept)
        .expect("non-candidate.in_flight placement places");
    let g_other = p_other.guard(None).keeping(Box::new("host-payload"));
    assert_eq!(stood(engine_other).0, [[1.0]]);
    assert_eq!(
        g_other
            .kept()
            .and_then(|v| v.downcast_ref::<&str>())
            .copied(),
        Some("host-payload"),
        "Placement::guard must preserve host keeping() payloads on non-candidate.in_flight placements"
    );
    drop((g_other, p_other));
}

#[tokio::test]
async fn candidate_in_flight_placement_guard_reconciles_refresh_reloads_and_combined_first_fit() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 4,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine1 = counting_hosted(&spec1);
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = || {
        engine1.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members1.lent()),
        ))
    };

    let mut b1 = place1().map(Placement::kept).expect("batch 1 places");
    let b1_g1 = b1.guard(None);
    let mut r2 = place1().map(Placement::kept).expect("request 2 places");
    let r2_g = r2.guard_ahead(None);
    assert_eq!(list1[0].load(), 2);
    let b1_g2 = b1.guard(None);
    assert_eq!(list1[0].load(), 3);
    assert_eq!(
        stood(engine1).0,
        [[3.0]],
        "standalone guard_ahead must never be counted alongside its unsent booking"
    );
    r2.sent(Side::Single);
    engine1.reported(&zero_load_snapshot(&list1), Instant::now());
    assert_eq!(stood(engine1).0, [[3.0]]);
    let mut r3 = place1()
        .map(Placement::kept)
        .expect("worker at 3/4 must stay open under 25% reopen");
    let r3_g = r3.guard(None);
    assert!(matches!(place1(), Err(Unplaced::Held(_))));
    drop((r3_g, r3, r2_g, r2, b1_g2, b1_g1, b1));

    let gen1 = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] }),
        4,
    );
    let gen2 = random_spec(
        2,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine2 = counting_hosted(&gen1);
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = |ticket: Option<Ticket>| {
        engine2.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members2.lent()),
        ))
    };
    let mut r1 = place2(None).map(Placement::kept).expect("gen1 places");
    let r1_g = r1.guard(None);
    assert_eq!(list2[0].load(), 1);

    engine2
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    let Err(Unplaced::Held(t2)) = place2(None) else {
        panic!("expected gen2 arrival to wait at 1/1 behind gen1 guard");
    };
    let mut turn2 = pin!(engine2.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    r1.ended(
        Side::Single,
        Outcome {
            side: Side::Single,
            served: WorkerId(0),
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            duration_micros: 0,
            tokens_in: 1,
            tokens_out: 1,
            tokens_cached: 0,
        },
    );
    drop(r1);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    woke2.0.store(false, Ordering::SeqCst);

    drop(r1_g);
    assert!(
        woke2.0.load(Ordering::SeqCst),
        "dropping gen1 standalone guard after placement-first teardown must wake gen2 waiter"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    assert!(place2(Some(t2)).is_ok());

    let engine2b = counting_hosted(&gen1);
    let list2b = pool(1);
    let members2b = PublishedList::new(Arc::clone(&list2b));
    let place2b = |ticket: Option<Ticket>| {
        engine2b.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members2b.lent()),
        ))
    };
    let g2b = placed_guard(place2b(None).map(Placement::kept).expect("gen1 places"));
    let _end2b = RequestEnd::of(&g2b);
    assert!(!_end2b.is_empty());
    engine2b
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    let Err(Unplaced::Held(t2b)) = place2b(None) else {
        panic!("expected gen2 arrival to wait at 1/1 behind gen1 Placed::guard");
    };
    let mut turn2b = pin!(engine2b.turn(t2b));
    let (woke2b, waker2b) = recording_waker();
    let mut cx2b = Context::from_waker(&waker2b);
    assert!(turn2b.as_mut().poll(&mut cx2b).is_pending());
    drop(g2b);
    assert!(
        woke2b.0.load(Ordering::SeqCst),
        "dropping gen1 Placed::guard with retained RequestEnd must wake gen2 waiter"
    );
    assert_eq!(turn2b.as_mut().poll(&mut cx2b), Poll::Ready(Turn::Now));
    assert!(place2b(Some(t2b)).is_ok());
    drop(_end2b);

    let spec3 = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine3 = counting_hosted(&putting_out(spec3));
    let list3 = pool(1);
    let members3 = PublishedList::new(Arc::clone(&list3));
    let place3 = |priority: i32| {
        engine3.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members3.lent()),
        ))
    };
    let (v3, p3) = engine3.preemptible(|| place3(-100).map(Placement::kept));
    let mut v3 = v3.expect("victim places");
    let p3 = p3.expect("victim listed");
    let g_ctx = v3.guard(None).keeping(Box::new(String::from("host-ctx")));
    assert_eq!(
        g_ctx
            .kept()
            .and_then(|v| v.downcast_ref::<String>())
            .map(String::as_str),
        Some("host-ctx"),
        "listed Placement::guard must preserve host keeping() payload in guard.kept()"
    );
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    let Err(Unplaced::Held(t3)) = place3(-5) else {
        panic!("expected high-priority arrival to wait");
    };
    assert!(pin!(p3.preempted()).poll(&mut noop_cx).is_ready());
    let mut turn3 = pin!(engine3.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());
    drop(g_ctx);
    assert!(woke3.0.load(Ordering::SeqCst));
    assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
    drop(v3);

    let spec4: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "random" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [
                            { "name": "sent.uncached_tokens", "multiplier": 1.0 },
                            { "name": "candidate.in_flight", "multiplier": 25.0 }
                        ]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 4,
                        "timeout_ms": 1000,
                        "starvation_threshold_ms": 500,
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("combined first-fit spec");
    let engine4 = counting_hosted(&spec4);
    let list4 = pool(1);
    let members4 = PublishedList::new(Arc::clone(&list4));
    let tokens1: Vec<u32> = vec![0];
    let tokens20: Vec<u32> = (0..20).collect();
    let tokens40: Vec<u32> = (0..40).collect();
    let place4 = |tokens: &[u32], ticket: Option<Ticket>| {
        engine4
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..request(-100, 0, ticket, WorkerLists::Single(members4.lent()))
            })
            .map(Placement::kept)
    };
    drop(place4(&tokens1, None).expect("warm up"));
    engine4.reported(&zero_load_snapshot(&list4), Instant::now());
    assert_eq!(stood(engine4).0, [[0.0]]);

    let mut p4 = place4(&tokens40, None).expect("40-token request fits at 0/100");
    let g4_1 = p4.guard(None);
    assert_eq!(list4[0].load(), 1);
    let rx4 = place4(&tokens40, None).expect("transient 40-token booking crosses 100/100");
    let Err(Unplaced::Held(t4)) = place4(&tokens20, None) else {
        panic!("20-token ticket (cost 45) must queue at 130/100");
    };
    let mut turn4 = pin!(engine4.turn(t4));
    let (woke4, waker4) = recording_waker();
    let mut cx4 = Context::from_waker(&waker4);
    assert!(turn4.as_mut().poll(&mut cx4).is_pending());

    drop(rx4);
    woke4.0.store(false, Ordering::SeqCst);
    assert!(
        turn4.as_mut().poll(&mut cx4).is_pending(),
        "20-token ticket (cost 45) must stay pending with 35 remaining room at 65/100"
    );

    p4.ended(
        Side::Single,
        Outcome {
            side: Side::Single,
            served: WorkerId(0),
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            duration_micros: 0,
            tokens_in: 40,
            tokens_out: 0,
            tokens_cached: 0,
        },
    );
    assert!(
        woke4.0.load(Ordering::SeqCst),
        "completing request 1's 40-token send must wake 20-token ticket (cost 45)"
    );
    assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Ready(Turn::Now));
    let g4_2 = p4.guard(None);
    assert_eq!(list4[0].load(), 2);
    drop((
        place4(&tokens20, Some(t4)).expect("20-token ticket (cost 45) fits in 50 remaining room"),
        g4_2,
        g4_1,
        p4,
    ));
}

#[tokio::test]
async fn candidate_in_flight_reconciles_ahead_primary_guard_with_booking_and_cross_placement_reuse()
{
    let mut noop_cx = Context::from_waker(Waker::noop());

    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 4,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine1 = counting_hosted(&spec1);
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = || {
        engine1.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members1.lent()),
        ))
    };

    let b1 = place1().map(Placement::kept).expect("batch 1 places");
    let placed_b1 = Placed::by_engine(Arc::clone(&b1.worker), Some(Box::new(b1.sides().0)), None);
    let b1_g1 = placed_b1.guard(None);

    let r2 = place1().map(Placement::kept).expect("request 2 places");
    let placed_r2 = Placed::by_engine(Arc::clone(&r2.worker), Some(Box::new(r2.sides().0)), None);
    let r2_ahead = placed_r2.ahead(None);
    assert_eq!(list1[0].load(), 2);

    let b1_g2 = placed_b1.guard(None);
    assert_eq!(list1[0].load(), 3);
    assert_eq!(
        stood(engine1).0,
        [[3.0]],
        "ahead primary guard must not be counted both in worker.load() and its unsent booking"
    );

    let r2_g = placed_r2.sent(r2_ahead);
    engine1.reported(&zero_load_snapshot(&list1), Instant::now());
    assert_eq!(stood(engine1).0, [[3.0]]);

    let r3 = place1()
        .map(Placement::kept)
        .expect("worker at 3/4 must not be falsely closed under 25% reopen");
    let r3_g = placed_guard(r3);
    assert_eq!(list1[0].load(), 4);
    assert!(matches!(place1(), Err(Unplaced::Held(_))));
    drop((r3_g, r2_g, b1_g2, b1_g1));

    let spec2 = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine2 = counting_hosted(&spec2);
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = || {
        engine2.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members2.lent()),
        ))
    };

    let pa = place2().map(Placement::kept).expect("pa places");
    let placed_a = Placed::by_engine(Arc::clone(&pa.worker), Some(Box::new(pa.sides().0)), None);
    let ahead_a = placed_a.ahead(None);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[1.0]]);
    drop(ahead_a);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[1.0]], "unsent booking still holds 1.0");
    drop(placed_a);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[0.0]]);

    let pb = place2().map(Placement::kept).expect("pb places");
    let placed_b = Placed::by_engine(Arc::clone(&pb.worker), Some(Box::new(pb.sides().0)), None);
    let ahead_b = placed_b.ahead(None);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[1.0]]);
    drop(placed_b);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[1.0]], "live guard still holds 1.0");
    drop(ahead_b);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[0.0]]);

    let spec3 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine3 = counting_hosted(&putting_out(spec3));
    let list3 = pool(1);
    let members3 = PublishedList::new(Arc::clone(&list3));
    let place3 = |priority: i32| {
        engine3.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members3.lent()),
        ))
    };
    let (va, pa) = engine3.preemptible(|| place3(-100).map(Placement::kept));
    let (vb, pb) = engine3.preemptible(|| place3(-100).map(Placement::kept));
    let mut va = va.expect("A places");
    let mut vb = vb.expect("B places");
    let pa = pa.expect("A listed");
    let pb = pb.expect("B listed");

    let ga = va.guard_ahead(None);
    va.sent(Side::Single);
    let gb = vb.guard_ahead(None);
    vb.sent(Side::Single);
    let _unrelated = WorkerLoadGuard::with_key(Arc::clone(&list3[0]), None);
    assert_eq!(list3[0].load(), 3);
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    assert_eq!(stood(engine3).0, [[3.0]]);

    assert!(matches!(place3(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(pa.preempted()).poll(&mut noop_cx).is_pending()
            && pin!(pb.preempted()).poll(&mut noop_cx).is_pending(),
        "neither single-guard victim alone can drop load from 3 below ceiling 2 (would fail if mis-credited with 2 guards)"
    );
    drop((gb, ga, vb, va));

    let spec3b = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine3b = counting_hosted(&putting_out(spec3b));
    let list3b = pool(1);
    let members3b = PublishedList::new(Arc::clone(&list3b));
    let place3b = |priority: i32| {
        engine3b.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members3b.lent()),
        ))
    };
    let (va, pa) = engine3b.preemptible(|| place3b(-100).map(Placement::kept));
    let (vb, pb) = engine3b.preemptible(|| place3b(-100).map(Placement::kept));
    let mut va = va.expect("A places");
    let mut vb = vb.expect("B places");
    let pa = pa.expect("A listed");
    let pb = pb.expect("B listed");

    let ga = va.guard_ahead(None);
    va.sent(Side::Single);
    let gb = vb.guard_ahead(None);
    vb.sent(Side::Single);
    assert_eq!(list3b[0].load(), 2);
    engine3b.reported(&zero_load_snapshot(&list3b), Instant::now());
    assert_eq!(stood(engine3b).0, [[2.0]]);

    let Err(Unplaced::Held(t3b)) = place3b(-5) else {
        panic!("expected high-priority arrival to wait at 2/2");
    };
    assert!(
        pin!(pb.preempted()).poll(&mut noop_cx).is_ready()
            && pin!(pa.preempted()).poll(&mut noop_cx).is_pending(),
        "newer 1-guard victim B must be evicted to drop load from 2 to 1 (<= 1.0)"
    );
    let mut turn3b = pin!(engine3b.turn(t3b));
    let (woke3b, waker3b) = recording_waker();
    let mut cx3b = Context::from_waker(&waker3b);
    assert!(turn3b.as_mut().poll(&mut cx3b).is_pending());
    drop(gb);
    assert!(
        woke3b.0.load(Ordering::SeqCst),
        "dropping evicted ahead guard must wake the waiting arrival"
    );
    assert_eq!(turn3b.as_mut().poll(&mut cx3b), Poll::Ready(Turn::Now));
    drop((ga, vb, va));

    let spec4 = random_spec(
        1,
        json!({
            "single": [
                { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
                { "limit": 1000, "metrics": [{ "name": "sent.uncached_tokens" }] }
            ]
        }),
        4,
    );
    let engine4 = counting_hosted(&spec4);
    let list4 = pool(1);
    let members4 = PublishedList::new(Arc::clone(&list4));
    let place4 = || {
        engine4.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members4.lent()),
        ))
    };
    let f1 = place4().map(Placement::kept).expect("first places");
    let placed_f1 = Placed::by_engine(Arc::clone(&f1.worker), Some(Box::new(f1.sides().0)), None);
    let g1 = placed_f1.guard(None);
    let g2 = placed_guard(place4().map(Placement::kept).expect("second places"));
    let Err(Unplaced::Held(waiting)) = place4() else {
        panic!("expected third arrival to wait at limit 2");
    };
    let mut turn = pin!(engine4.turn(waiting));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));

    let g1_extra = placed_f1.guard(None);
    assert_eq!(list4[0].load(), 3);
    assert!(
        !woke.0.load(Ordering::SeqCst),
        "adding an extra guard on a sized limit must not spuriously wake waiters"
    );
    drop((g1_extra, g2, g1));
}

#[tokio::test]
async fn candidate_in_flight_ahead_guard_preemption_sink_sweep_live_transfer_and_sized_wake() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    for drop_ahead_first in [true, false] {
        let spec = random_spec(
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            4,
        );
        let engine = counting_hosted(&putting_out(spec));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |priority: i32| {
            engine.place(&request(
                priority,
                0,
                None,
                WorkerLists::Single(members.lent()),
            ))
        };

        let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
        let victim = victim.expect("victim places");
        let preempted = preempted.expect("victim listed");
        let placed = Placed::by_engine(
            Arc::clone(&victim.worker),
            Some(Box::new(victim.sides().0)),
            None,
        );
        let ahead = placed.ahead(None);

        let Err(Unplaced::Held(ticket)) = place(-5) else {
            panic!("expected high-priority arrival to wait at limit 1");
        };
        assert!(
            pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
            "unsent ahead victim must be preempted"
        );
        let mut turn = pin!(engine.turn(ticket));
        if drop_ahead_first {
            drop(ahead);
            drop(placed);
            assert_eq!(
                turn.as_mut().poll(&mut noop_cx),
                Poll::Ready(Turn::Now),
                "dropping ahead then preempted unsent Placed wakes ticket without deadlock"
            );
        } else {
            drop(placed);
            assert_eq!(stood(engine).0, [[1.0]]);
            assert!(turn.as_mut().poll(&mut noop_cx).is_pending());
            drop(ahead);
            assert_eq!(stood(engine).0, [[0.0]]);
            assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        }
    }

    #[derive(Debug)]
    struct SweepSink(&'static InProcess);
    impl RequestCompletionSink for SweepSink {
        fn request_completed(&self, _worker: &dyn Worker) {
            self.0.sweep(Instant::now());
        }
    }
    let spec2 = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine2 = counting_hosted(&spec2);
    let list2 = pool(1);
    list2[0].set_completion_sink(Some(Arc::new(SweepSink(engine2))));
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = || {
        engine2.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members2.lent()),
        ))
    };

    let unrelated = WorkerLoadGuard::with_key(Arc::clone(&list2[0]), None);
    let p2 = place2().map(Placement::kept).expect("p2 places at 1/2");
    let placed2 = Placed::by_engine(Arc::clone(&p2.worker), Some(Box::new(p2.sides().0)), None);
    let ahead2 = placed2.ahead(None);
    assert_eq!(list2[0].load(), 2);

    drop(ahead2);
    assert_eq!(list2[0].load(), 1);
    assert_eq!(
        stood(engine2).0,
        [[2.0]],
        "a sweep from the completion sink must still count the unrelated guard and the booking"
    );
    assert!(
        matches!(place2(), Err(Unplaced::Held(_))),
        "worker at 1 unrelated guard + 1 unsent booking must stay closed at limit 2"
    );
    drop((placed2, unrelated));
    list2[0].set_completion_sink(None);

    let spec3 = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine3 = counting_hosted(&spec3);
    let list3 = pool(1);
    let members3 = PublishedList::new(Arc::clone(&list3));
    let place3 = |ticket: Option<Ticket>| {
        engine3.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members3.lent()),
        ))
    };
    let p3 = place3(None).map(Placement::kept).expect("p3 places");
    let placed3 = Placed::by_engine(Arc::clone(&p3.worker), Some(Box::new(p3.sides().0)), None);
    let ahead3 = placed3.ahead(None);
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    assert_eq!(stood(engine3).0, [[1.0]]);
    drop(placed3);
    let Err(Unplaced::Held(ticket3)) = place3(None) else {
        panic!("dropping Placed before its live ahead guard must not reopen limit: 1 before the next report");
    };
    let mut turn3 = pin!(engine3.turn(ticket3));
    assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    assert_eq!(stood(engine3).0, [[1.0]]);
    assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());
    drop(ahead3);
    assert_eq!(stood(engine3).0, [[0.0]]);
    assert_eq!(turn3.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(place3(Some(ticket3)).is_ok());

    for token_metric in ["sent.tokens", "sent.uncached_tokens"] {
        let spec4 = queued(
            random_spec(
                1,
                json!({
                    "single": [
                        { "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] },
                        { "limit": 100, "metrics": [{ "name": token_metric }] }
                    ]
                }),
                4,
            ),
            json!([{ "size": 4, "timeout_ms": 1000, "starvation_threshold_ms": 500, "order": "first-fit" }]),
        );
        let engine4 = counting_hosted(&spec4);
        let list4 = pool(1);
        let members4 = PublishedList::new(Arc::clone(&list4));
        let tokens30: Vec<u32> = (0..30).collect();
        let tokens40: Vec<u32> = (0..40).collect();
        let tokens50: Vec<u32> = (0..50).collect();
        let place_sized = |tokens: &[u32], ticket: Option<Ticket>| {
            engine4
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    ..request(-100, 0, ticket, WorkerLists::Single(members4.lent()))
                })
                .map(Placement::kept)
        };

        let ra = place_sized(&tokens40, None).expect("A (40 tok) places");
        let ga = placed_guard(ra);
        let rb = place_sized(&tokens30, None).expect("B (30 tok) places");
        let placed_b =
            Placed::by_engine(Arc::clone(&rb.worker), Some(Box::new(rb.sides().0)), None);
        let gb1 = placed_b.guard(None);
        let rx = place_sized(&tokens30, None).expect("X (30 tok) crosses 100/100");
        let Err(Unplaced::Held(ticket_c)) = place_sized(&tokens50, None) else {
            panic!("expected C (50 tok) to wait at 100/100 under {token_metric}");
        };
        let mut turn_c = pin!(engine4.turn(ticket_c));
        let (woke_c, waker_c) = recording_waker();
        let mut cx_c = Context::from_waker(&waker_c);
        assert!(turn_c.as_mut().poll(&mut cx_c).is_pending());

        drop(rx);
        engine4.sweep(Instant::now());
        woke_c.0.store(false, Ordering::SeqCst);
        assert!(
            turn_c.as_mut().poll(&mut cx_c).is_pending(),
            "C (50 tok) must stay pending at 70/100 under {token_metric}"
        );
        assert!(!woke_c.0.load(Ordering::SeqCst));

        let gb_noop = placed_b.guard(None);
        assert!(
            !woke_c.0.load(Ordering::SeqCst),
            "extra guard without freed room must not spuriously wake C under {token_metric}"
        );

        drop(ga);
        let gb2 = placed_b.guard(None);
        assert!(
            woke_c.0.load(Ordering::SeqCst),
            "extra-guard restate that drains completed token credits must wake C under {token_metric}"
        );
        assert_eq!(turn_c.as_mut().poll(&mut cx_c), Poll::Ready(Turn::Now));
        assert!(
            place_sized(&tokens50, Some(ticket_c)).is_ok(),
            "C (50 tok) must place immediately after wake under {token_metric}"
        );
        drop((gb2, gb_noop, gb1));
    }
}

#[tokio::test]
async fn candidate_in_flight_ahead_cancel_requests_shared_admission_reconcile_and_reload_eviction()
{
    let mut noop_cx = Context::from_waker(Waker::noop());

    let spec1 = random_spec(
        1,
        json!({
            "single": [
                { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
                { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
            ]
        }),
        4,
    );
    let engine1 = counting_hosted(&spec1);
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = |ticket: Option<Ticket>| {
        engine1
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members1.lent()),
            ))
            .map(Placement::kept)
    };

    let p1 = place1(None).expect("p1 places");
    let placed1 = Placed::by_engine(Arc::clone(&p1.worker), Some(Box::new(p1.sides().0)), None);
    let ahead1 = placed1.ahead(None);
    engine1.reported(&zero_load_snapshot(&list1), Instant::now());

    let Err(Unplaced::Held(t2)) = place1(None) else {
        panic!("expected 2nd request to wait at sent.requests limit 1");
    };
    let mut turn2 = pin!(engine1.turn(t2));
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());

    drop(placed1);
    assert_eq!(
        turn2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "cancelling unsent Placed must release sent.requests immediately while ahead lives"
    );
    let p2 =
        place1(Some(t2)).expect("2nd request places at sent.requests=0, candidate.in_flight=1");
    let placed2 = Placed::by_engine(Arc::clone(&p2.worker), Some(Box::new(p2.sides().0)), None);
    assert!(
        matches!(place1(None), Err(Unplaced::Held(_))),
        "orphaned ahead1 + p2 must hold 3rd request at candidate.in_flight limit 2"
    );
    drop((placed2, ahead1));

    let shared_doc = |a_has_admission: bool, b_limit: u32, b_reopen: u8| -> PolicySpec {
        let mut admissions = json!({
            "other": {
                "load_limits": {
                    "single": [{
                        "limit": b_limit,
                        "reopen_at_percent": b_reopen,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        });
        let mut binding_a = json!({ "match": { "model": "model-a" }, "profile": "p" });
        if a_has_admission {
            admissions["batch"] = json!({
                "load_limits": {
                    "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            });
            binding_a["admission"] = json!("batch");
        }
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": { "filter": ["healthy"], "pick": "random" }
            },
            "admissions": admissions,
            "bindings": [
                binding_a,
                { "match": { "model": "model-b" }, "profile": "p", "admission": "other" }
            ]
        }))
        .expect("shared worker policy spec")
    };

    let engine2a = counting_hosted(&shared_doc(true, 2, 25));
    let list2a = pool(1);
    let members2a_a = PublishedList::new(Arc::clone(&list2a));
    let members2a_b = PublishedList::new(Arc::clone(&list2a));
    let ask_2a = |model: &'static str, members: &PublishedList| {
        engine2a
            .place(&PlaceRequest {
                priority: -100,
                model,
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask_2a("model-b", &members2a_b).expect("B warms up"));
    engine2a.sweep(Instant::now());

    let pa = ask_2a("model-a", &members2a_a).expect("A places");
    let placed_a = Placed::by_engine(Arc::clone(&pa.worker), Some(Box::new(pa.sides().0)), None);
    let ahead_a = placed_a.ahead(None);
    engine2a.sweep(Instant::now());
    let guard_a = placed_a.sent(ahead_a);
    assert!(
        ask_2a("model-b", &members2a_b).is_ok(),
        "B (limit 2, reopen 25%) must stay open with 1 live guard from A"
    );
    drop(guard_a);

    let engine2b = counting_hosted(&shared_doc(false, 2, 25));
    let list2b = pool(1);
    let members2b_a = PublishedList::new(Arc::clone(&list2b));
    let members2b_b = PublishedList::new(Arc::clone(&list2b));
    let ask_2b = |model: &'static str, members: &PublishedList| {
        engine2b
            .place(&PlaceRequest {
                priority: -100,
                model,
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask_2b("model-b", &members2b_b).expect("B warms up"));
    engine2b.sweep(Instant::now());
    let pa_unbooked = ask_2b("model-a", &members2b_a).expect("unbooked A places");
    let guard_unbooked = placed_guard(pa_unbooked);
    engine2b.sweep(Instant::now());
    assert!(
        ask_2b("model-b", &members2b_b).is_ok(),
        "unbooked A dispatch must not double-count on B"
    );
    drop(guard_unbooked);
    let engine2e = counting_hosted(&shared_doc(false, 2, 25));
    let list2e = pool(1);
    let members2e_a = PublishedList::new(Arc::clone(&list2e));
    let members2e_b = PublishedList::new(Arc::clone(&list2e));
    let ask_2e = |model: &'static str, members: &PublishedList| {
        engine2e
            .place(&PlaceRequest {
                priority: -100,
                model,
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask_2e("model-b", &members2e_b).expect("B warms up"));
    engine2e.sweep(Instant::now());
    let pa_ahead = ask_2e("model-a", &members2e_a).expect("unbooked A places");
    let placed_unbooked = Placed::by_engine(
        Arc::clone(&pa_ahead.worker),
        Some(Box::new(pa_ahead.sides().0)),
        None,
    );
    let ahead_unbooked = placed_unbooked.ahead(None);
    engine2e.sweep(Instant::now());
    assert_eq!(
        stood(engine2e).0,
        [[1.0]],
        "the unbooked ahead guard counts once on B"
    );
    let sent_unbooked = placed_unbooked.sent(ahead_unbooked);
    engine2e.sweep(Instant::now());
    assert_eq!(
        stood(engine2e).0,
        [[1.0]],
        "its send adds no second in-flight unit on B"
    );
    assert!(
        ask_2e("model-b", &members2e_b).is_ok(),
        "B (limit 2, reopen 25%) stays open with one live unbooked guard"
    );
    drop(sent_unbooked);

    let engine2d = counting_hosted(&shared_doc(true, 1, 100));
    let list2d = pool(1);
    let members2d_a = PublishedList::new(Arc::clone(&list2d));
    let members2d_b = PublishedList::new(Arc::clone(&list2d));
    let ask_2d = |model: &'static str, members: &PublishedList| {
        engine2d
            .place(&PlaceRequest {
                priority: -100,
                model,
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask_2d("model-b", &members2d_b).expect("B warms up"));
    engine2d.sweep(Instant::now());
    let pa2d = ask_2d("model-a", &members2d_a).expect("A places");
    let placed_2d = Placed::by_engine(
        Arc::clone(&pa2d.worker),
        Some(Box::new(pa2d.sides().0)),
        None,
    );
    let ahead_2d = placed_2d.ahead(None);
    engine2d.sweep(Instant::now());
    let Err(Unplaced::Held(tb_ahead)) = ask_2d("model-b", &members2d_b) else {
        panic!("B (limit 1) must hold while A's ahead guard lives");
    };
    engine2d.give_up(tb_ahead, ReleaseReason::ClientGone);
    let guard_2d = placed_2d.sent(ahead_2d);
    engine2d.sweep(Instant::now());
    let Err(Unplaced::Held(tb_sent)) = ask_2d("model-b", &members2d_b) else {
        panic!("B (limit 1) must hold while A's sent guard lives");
    };
    engine2d.give_up(tb_sent, ReleaseReason::ClientGone);
    drop(guard_2d);
    assert!(
        ask_2d("model-b", &members2d_b).is_ok(),
        "B reopens the moment A's sent ahead guard drops"
    );

    let engine2c = counting_hosted(&shared_doc(true, 1, 100));
    let list2c = pool(1);
    let members2c_a = PublishedList::new(Arc::clone(&list2c));
    let members2c_b = PublishedList::new(Arc::clone(&list2c));
    let ask_2c = |model: &'static str, members: &PublishedList, ticket: Option<Ticket>| {
        engine2c
            .place(&PlaceRequest {
                priority: -100,
                model,
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask_2c("model-b", &members2c_b, None).expect("B warms up"));
    engine2c.sweep(Instant::now());
    let pa2c = ask_2c("model-a", &members2c_a, None).expect("A places");
    let placed_2c = Placed::by_engine(
        Arc::clone(&pa2c.worker),
        Some(Box::new(pa2c.sides().0)),
        None,
    );
    let ahead_2c = placed_2c.ahead(None);
    engine2c.sweep(Instant::now());
    drop(placed_2c);
    let Err(Unplaced::Held(tb)) = ask_2c("model-b", &members2c_b, None) else {
        panic!("sibling B (limit 1) must hold while A's orphaned ahead guard lives");
    };
    let mut turn_b = pin!(engine2c.turn(tb));
    assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());
    drop(ahead_2c);
    assert_eq!(
        turn_b.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping orphaned ahead guard must wake sibling B immediately"
    );
    assert!(ask_2c("model-b", &members2c_b, Some(tb)).is_ok());

    let reload_evict_spec = |generation: u64| -> PolicySpec {
        putting_out(random_spec(
            generation,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        ))
    };
    let engine3 = counting_hosted(&reload_evict_spec(1));
    let list3 = pool(1);
    let members3 = PublishedList::new(Arc::clone(&list3));
    let place3 = |priority: i32, ticket: Option<Ticket>| {
        engine3
            .place(&request(
                priority,
                0,
                ticket,
                WorkerLists::Single(members3.lent()),
            ))
            .map(Placement::kept)
    };

    let unrelated3 = WorkerLoadGuard::with_key(Arc::clone(&list3[0]), None);
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    let (victim3, preempted3) = engine3.preemptible(|| place3(-100, None));
    let victim3 = victim3.expect("victim places at 1+1=2");
    let preempted3 = preempted3.expect("victim listed");
    let placed3 = Placed::by_engine(
        Arc::clone(&victim3.worker),
        Some(Box::new(victim3.sides().0)),
        None,
    );
    let ahead3 = placed3.ahead(None);

    let Err(Unplaced::Held(t1)) = place3(-5, None) else {
        panic!("expected gen 1 high-priority arrival to wait and evict");
    };
    assert!(
        pin!(preempted3.preempted()).poll(&mut noop_cx).is_ready(),
        "unsent ahead victim must be preempted"
    );
    engine3.give_up(t1, ReleaseReason::ClientGone);

    engine3
        .apply(counting_validated(&reload_evict_spec(2)))
        .expect("gen 2 applies");
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());

    let Err(Unplaced::Held(t2_gen2)) = place3(-5, None) else {
        panic!("expected gen 2 arrival to wait at 2/2");
    };
    let mut turn_gen2 = pin!(engine3.turn(t2_gen2));
    assert!(turn_gen2.as_mut().poll(&mut noop_cx).is_pending());

    drop(placed3);
    assert!(
        turn_gen2.as_mut().poll(&mut noop_cx).is_pending(),
        "gen 2 ticket must wait while ahead3 stays live"
    );

    drop(ahead3);
    assert_eq!(
        turn_gen2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping evicted unsent ahead guard after reload must wake gen 2 ticket immediately"
    );
    drop(unrelated3);

    let unlisted_reload_spec = |generation: u64| -> PolicySpec {
        random_spec(
            generation,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            4,
        )
    };
    let engine3b = counting_hosted(&unlisted_reload_spec(1));
    let list3b = pool(1);
    let members3b = PublishedList::new(Arc::clone(&list3b));
    let place3b = |ticket: Option<Ticket>| {
        engine3b
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members3b.lent()),
            ))
            .map(Placement::kept)
    };
    let p3b = place3b(None).expect("gen 1 places");
    let placed3b = Placed::by_engine(Arc::clone(&p3b.worker), Some(Box::new(p3b.sides().0)), None);
    let ahead3b = placed3b.ahead(None);
    engine3b
        .apply(counting_validated(&unlisted_reload_spec(2)))
        .expect("gen 2 applies");
    engine3b.reported(&zero_load_snapshot(&list3b), Instant::now());
    let Err(Unplaced::Held(t3b)) = place3b(None) else {
        panic!("expected gen 2 arrival to wait at 1/1");
    };
    let mut turn3b = pin!(engine3b.turn(t3b));
    assert!(turn3b.as_mut().poll(&mut noop_cx).is_pending());
    drop(placed3b);
    assert!(turn3b.as_mut().poll(&mut noop_cx).is_pending());
    drop(ahead3b);
    assert_eq!(
        turn3b.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping unlisted ahead guard after reload must wake gen 2 ticket immediately"
    );
    assert!(place3b(Some(t3b)).is_ok());
}

#[tokio::test]
async fn candidate_in_flight_live_count_survives_cancel_and_wakes_sibling_after_eviction() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine1 = counting_hosted(&spec1);
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = || {
        engine1
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members1.lent()),
            ))
            .map(Placement::kept)
    };
    let p1 = place1().expect("p1 places");
    let placed1 = Placed::by_engine(Arc::clone(&p1.worker), Some(Box::new(p1.sides().0)), None);
    let ahead1 = placed1.ahead(None);
    engine1.sweep(Instant::now());
    assert_eq!(
        stood(engine1).0,
        [[1.0]],
        "the ahead guard carries the booking's one unit"
    );
    drop(placed1);
    assert_eq!(
        stood(engine1).0,
        [[1.0]],
        "cancelling moves nothing: the live guard counts once"
    );
    engine1.sweep(Instant::now());
    assert_eq!(stood(engine1).0, [[1.0]]);
    let p2 = place1().expect("one live guard leaves room at limit 2, reopen 25%");
    drop(ahead1);
    assert_eq!(
        stood(engine1).0,
        [[1.0]],
        "only p2's unsent booking stays once the orphaned guard drops"
    );
    drop(p2);
    assert_eq!(stood(engine1).0, [[0.0]]);

    let evict_doc: PolicySpec = putting_out(
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": { "filter": ["healthy"], "pick": "random" }
            },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                },
                "other": {
                    "load_limits": {
                        "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "model-a" }, "profile": "p", "admission": "batch" },
                { "match": { "model": "model-b" }, "profile": "p", "admission": "other" }
            ]
        }))
        .expect("an evicting admission and its sibling"),
    );
    let engine2 = counting_hosted(&evict_doc);
    let list2 = pool(1);
    let members2_a = PublishedList::new(Arc::clone(&list2));
    let members2_b = PublishedList::new(Arc::clone(&list2));
    let ask2 =
        |model: &'static str, priority: i32, members: &PublishedList, ticket: Option<Ticket>| {
            engine2
                .place(&PlaceRequest {
                    model,
                    ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
        };
    drop(ask2("model-b", -100, &members2_b, None).expect("B warms up"));
    engine2.sweep(Instant::now());

    let (victim, preempted) = engine2.preemptible(|| ask2("model-a", -100, &members2_a, None));
    let victim = victim.expect("A's victim places");
    let preempted = preempted.expect("A's victim is listed");
    let placed2 = Placed::by_engine(
        Arc::clone(&victim.worker),
        Some(Box::new(victim.sides().0)),
        None,
    );
    let ahead2 = placed2.ahead(None);

    let Err(Unplaced::Held(t_a)) = ask2("model-a", -5, &members2_a, None) else {
        panic!("A's arrival waits and puts the victim out");
    };
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
        "the unsent victim is put out"
    );
    engine2.give_up(t_a, ReleaseReason::ClientGone);

    let Err(Unplaced::Held(t_b)) = ask2("model-b", -100, &members2_b, None) else {
        panic!("B waits behind the victim's live ahead guard");
    };
    let mut turn_b = pin!(engine2.turn(t_b));
    assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());

    drop(placed2);
    assert!(
        turn_b.as_mut().poll(&mut noop_cx).is_pending(),
        "B waits while the evicted victim's guard lives"
    );
    drop(ahead2);
    assert_eq!(
        turn_b.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping the evicted guard wakes the sibling admission's ticket at once"
    );
    assert!(ask2("model-b", -100, &members2_b, Some(t_b)).is_ok());
}

fn two_in_flight_admissions(
    a_limit: Option<(u32, u8)>,
    a_puts_out: bool,
    b_limit: u32,
) -> PolicySpec {
    let in_flight = |limit: u32, reopen: u8| {
        json!({
            "load_limits": {
                "single": [{
                    "limit": limit,
                    "reopen_at_percent": reopen,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
            }
        })
    };
    let mut admissions = json!({ "other": in_flight(b_limit, 100) });
    let mut binding_a = json!({ "match": { "model": "model-a" }, "profile": "p" });
    if let Some((limit, reopen)) = a_limit {
        admissions["batch"] = in_flight(limit, reopen);
        binding_a["admission"] = json!("batch");
    }
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "admissions": admissions,
        "bindings": [
            binding_a,
            { "match": { "model": "model-b" }, "profile": "p", "admission": "other" }
        ]
    }))
    .expect("two admissions over one worker");
    if a_puts_out {
        putting_out(document)
    } else {
        document
    }
}

#[tokio::test]
async fn candidate_in_flight_live_read_is_one_snapshot_and_every_release_rechecks_siblings() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine1 = counting_hosted(&spec1);
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = || {
        engine1
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members1.lent()),
            ))
            .map(Placement::kept)
    };
    let document1 = engine1.in_force();
    let admitted1 = document1.spec.engine().admitted().expect("an admission");

    let p1 = place1().expect("X places");
    let worker1 = (p1.id(), 0);
    let x = placed_guard(p1);
    assert_eq!(admitted1.in_flight_of(worker1), [1]);
    let picked_late = Rc::new(RefCell::new(None));
    let picked_in_step = Rc::clone(&picked_late);
    let list_in_step = Arc::clone(&list1);
    at_the_in_flight_read(move || {
        drop(x);
        let members = PublishedList::new(list_in_step);
        let y = engine1
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(Placement::kept)
            .expect("Y places");
        *picked_in_step.borrow_mut() = Some(y);
    });
    assert_eq!(
        admitted1.in_flight_of(worker1),
        [1],
        "a read across X's end and Y's pick counts one request, never both"
    );
    let y = picked_late.borrow_mut().take().expect("Y was picked");
    let placed_y = Placed::by_engine(Arc::clone(&y.worker), Some(Box::new(y.sides().0)), None);
    let ahead_y = placed_y.ahead(None);
    at_the_in_flight_read(move || drop(ahead_y));
    assert_eq!(
        admitted1.in_flight_of(worker1),
        [1],
        "a move back to the booking inside a read counts once"
    );
    drop(placed_y);
    assert_eq!(admitted1.in_flight_of(worker1), [0]);
    drop(document1);

    let engine2 = counting_hosted(&spec1);
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let p2 = engine2
        .place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members2.lent()),
        ))
        .map(Placement::kept)
        .expect("places");
    let placed2 = Placed::by_engine(Arc::clone(&p2.worker), Some(Box::new(p2.sides().0)), None);
    let first = placed2.ahead(None);
    let second = placed2.ahead(None);
    assert_eq!(
        stood(engine2).0,
        [[2.0]],
        "two live guards, the booking carried once"
    );
    drop(first);
    assert_eq!(
        stood(engine2).0,
        [[1.0]],
        "the guard that lives on carries the booking"
    );
    drop(second);
    assert_eq!(
        stood(engine2).0,
        [[1.0]],
        "the last guard moves the booking's unit back"
    );
    drop(placed2);
    assert_eq!(stood(engine2).0, [[0.0]]);

    let engine3 = counting_hosted(&two_in_flight_admissions(Some((2, 100)), false, 1));
    let list3 = pool(1);
    let members3_a = PublishedList::new(Arc::clone(&list3));
    let members3_b = PublishedList::new(Arc::clone(&list3));
    let ask3 = |model: &'static str, members: &PublishedList, ticket: Option<Ticket>| {
        engine3
            .place(&PlaceRequest {
                model,
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask3("model-b", &members3_b, None).expect("B warms up"));
    engine3.sweep(Instant::now());
    let pa = ask3("model-a", &members3_a, None).expect("A places");
    let placed_a = Placed::by_engine(Arc::clone(&pa.worker), Some(Box::new(pa.sides().0)), None);
    let ahead_a = placed_a.ahead(None);
    let Err(Unplaced::Held(tb)) = ask3("model-b", &members3_b, None) else {
        panic!("B (limit 1) waits behind A's ahead guard");
    };
    let mut turn_b = pin!(engine3.turn(tb));
    assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());
    drop(ahead_a);
    assert_eq!(
        turn_b.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "the guard's unit went back to A's booking, which B never counted: B wakes at once"
    );
    assert!(ask3("model-b", &members3_b, Some(tb)).is_ok());
    drop(placed_a);

    let engine4 = counting_hosted(&two_in_flight_admissions(None, false, 1));
    let list4 = pool(1);
    let members4_a = PublishedList::new(Arc::clone(&list4));
    let members4_b = PublishedList::new(Arc::clone(&list4));
    let ask4 = |model: &'static str, members: &PublishedList, ticket: Option<Ticket>| {
        engine4
            .place(&PlaceRequest {
                model,
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask4("model-b", &members4_b, None).expect("B warms up"));
    engine4.sweep(Instant::now());
    let unbooked = placed_guard(ask4("model-a", &members4_a, None).expect("A places"));
    let Err(Unplaced::Held(tb_sync)) = ask4("model-b", &members4_b, None) else {
        panic!("B (limit 1) waits behind A's unbooked guard");
    };
    let mut turn_sync = pin!(engine4.turn(tb_sync));
    assert!(turn_sync.as_mut().poll(&mut noop_cx).is_pending());
    drop(unbooked);
    assert_eq!(
        turn_sync.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "an unbooked guard's end wakes B at once"
    );
    drop(ask4("model-b", &members4_b, Some(tb_sync)).expect("B takes its turn"));

    let pa_ahead = ask4("model-a", &members4_a, None).expect("A places again");
    let placed_unbooked = Placed::by_engine(
        Arc::clone(&pa_ahead.worker),
        Some(Box::new(pa_ahead.sides().0)),
        None,
    );
    let ahead_unbooked = placed_unbooked.ahead(None);
    let Err(Unplaced::Held(tb_ahead)) = ask4("model-b", &members4_b, None) else {
        panic!("B (limit 1) waits behind A's unbooked ahead guard");
    };
    let mut turn_ahead = pin!(engine4.turn(tb_ahead));
    assert!(turn_ahead.as_mut().poll(&mut noop_cx).is_pending());
    drop(ahead_unbooked);
    assert_eq!(
        turn_ahead.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "an unbooked ahead guard's drop wakes B at once"
    );
    assert!(ask4("model-b", &members4_b, Some(tb_ahead)).is_ok());
    drop(placed_unbooked);

    let engine5 = counting_hosted(&two_in_flight_admissions(Some((2, 50)), true, 1));
    let list5 = pool(1);
    let members5_a = PublishedList::new(Arc::clone(&list5));
    let members5_b = PublishedList::new(Arc::clone(&list5));
    let ask5 =
        |model: &'static str, priority: i32, members: &PublishedList, ticket: Option<Ticket>| {
            engine5
                .place(&PlaceRequest {
                    model,
                    ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
        };
    drop(ask5("model-b", -100, &members5_b, None).expect("B warms up"));
    engine5.sweep(Instant::now());
    let (victim, preempted) = engine5.preemptible(|| ask5("model-a", -100, &members5_a, None));
    let victim = victim.expect("A's victim places");
    let preempted = preempted.expect("A's victim is listed");
    let placed_v = Placed::by_engine(
        Arc::clone(&victim.worker),
        Some(Box::new(victim.sides().0)),
        None,
    );
    let g1 = placed_v.guard(None);
    let g2 = placed_v.guard(None);
    let Err(Unplaced::Held(t_a)) = ask5("model-a", -5, &members5_a, None) else {
        panic!("A's arrival waits and puts the victim out");
    };
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
        "the two-guard victim is put out"
    );
    let Err(Unplaced::Held(t_b)) = ask5("model-b", -100, &members5_b, None) else {
        panic!("B waits behind the victim's two guards");
    };
    let mut turn_a = pin!(engine5.turn(t_a));
    let mut turn_b5 = pin!(engine5.turn(t_b));
    assert!(turn_a.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_b5.as_mut().poll(&mut noop_cx).is_pending());
    drop(g1);
    assert_eq!(
        turn_a.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "the first drop reopens A at its 50% mark and hands it the evicted turn"
    );
    assert!(
        turn_b5.as_mut().poll(&mut noop_cx).is_pending(),
        "B still reads one live guard at its limit of one"
    );
    drop(g2);
    assert_eq!(
        turn_b5.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "the last drop restates the worker after the handoff and wakes B"
    );
    assert!(ask5("model-b", -100, &members5_b, Some(t_b)).is_ok());
    drop(placed_v);
}

#[tokio::test]
async fn candidate_in_flight_ahead_races_unleased_guards_and_deferred_restate_wake() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    let spec1 = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine1 = counting_hosted(&spec1);
    let list1 = pool(1);
    let members1 = PublishedList::new(Arc::clone(&list1));
    let place1 = |ticket: Option<Ticket>| {
        engine1.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members1.lent()),
        ))
    };
    let p1 = place1(None).expect("booking fits limit 1").kept();
    let placed1 = Placed::by_engine(Arc::clone(&p1.worker), Some(Box::new(p1.sides().0)), None);
    let g1 = placed1.ahead(None);
    let Err(Unplaced::Held(t1)) = place1(None) else {
        panic!("second request must wait behind limit 1");
    };
    let mut turn1 = pin!(engine1.turn(t1));
    let (woke1, waker1) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());

    let (drop_tx, drop_rx) = mpsc::channel();
    let dropper = thread::spawn(move || {
        drop_rx.recv().expect("signal to drop first ahead guard");
        drop(g1);
    });
    let w1 = Arc::clone(&list1[0]);
    at_the_ahead_join(move || {
        drop_tx.send(()).expect("wake dropper");
        while w1.load() != 0 {
            thread::yield_now();
        }
    });
    let g2 = placed1.ahead(None);
    dropper.join().expect("dropper finishes");
    assert_eq!(list1[0].load(), 1);
    assert!(
        !woke1.0.load(Ordering::SeqCst),
        "first guard dropping between join() and make_guard() must never expose 0 load"
    );
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    assert!(
        matches!(place1(None), Err(Unplaced::Held(_))),
        "worker stays closed at 1/1 while g2 lives"
    );
    drop(g2);
    assert!(
        turn1.as_mut().poll(&mut cx1).is_pending(),
        "dropping the last ahead guard restores the unsent booking unit"
    );
    drop(placed1);
    assert!(woke1.0.load(Ordering::SeqCst));
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    assert!(place1(Some(t1)).is_ok());

    let spec2 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    );
    let engine2 = counting_hosted(&spec2);
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = || {
        engine2.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members2.lent()),
        ))
    };
    let p2 = place2().expect("first request places at 1/2").kept();
    let placed2 = Placed::by_engine(Arc::clone(&p2.worker), Some(Box::new(p2.sides().0)), None);
    let g_ahead2 = placed2.ahead(None);
    let (start_tx, start_rx) = mpsc::channel();
    let releaser = thread::spawn(move || {
        at_the_ahead_release(move |ended| {
            start_tx.send(()).expect("signal sync guard");
            while !ended() {
                thread::yield_now();
            }
        });
        drop(g_ahead2);
    });
    start_rx
        .recv()
        .expect("ahead guard paused mid-release with worker.load() == 0");
    let g_sync2 = placed2.guard(None);
    releaser.join().expect("ahead guard release finishes");
    assert_eq!(list2[0].load(), 1);
    let p2_second = place2().expect(
        "synchronous guard racing ahead() cancellation must never judge 2 units and lock limit 2",
    );
    drop((p2_second, g_sync2, placed2));

    let engine2b = counting_hosted(&spec2);
    let list2b = pool(1);
    let members2b = PublishedList::new(Arc::clone(&list2b));
    let place2b = || {
        engine2b.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members2b.lent()),
        ))
    };
    let pb1 = place2b().expect("places at 1/2").kept();
    let placed_b1 = Placed::by_engine(Arc::clone(&pb1.worker), Some(Box::new(pb1.sides().0)), None);
    let ga_done = placed_b1.ahead(None);
    drop(ga_done);
    let gs_after = placed_b1.guard(None);
    let pb2 = place2b().expect("guard() after ahead() drop takes the restored unit cleanly");
    drop((pb2, gs_after, placed_b1));

    let pb3 = place2b().expect("places again at 1/2").kept();
    let placed_b3 = Placed::by_engine(Arc::clone(&pb3.worker), Some(Box::new(pb3.sides().0)), None);
    let ga_live = placed_b3.ahead(None);
    let gs_live = placed_b3.guard(None);
    assert_eq!(list2b[0].load(), 2);
    drop(ga_live);
    assert_eq!(list2b[0].load(), 1);
    let key2b = (worker_id(list2b[0].as_ref()), 0_u16);
    assert_eq!(
        engine2b
            .in_force()
            .spec
            .engine()
            .admitted()
            .unwrap()
            .in_flight_of(key2b),
        vec![1],
        "dropping earlier ahead() after sync guard takeover must leave unsent_in_flight at 0"
    );
    drop((gs_live, placed_b3));
    assert_eq!(
        engine2b
            .in_force()
            .spec
            .engine()
            .admitted()
            .unwrap()
            .in_flight_of(key2b),
        vec![0]
    );

    let spec3: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
        },
        "admissions": {
            "other": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "reopen_at_percent": 100,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "p" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "other" }
        ]
    }))
    .expect("two models sharing a worker with standard random filters");
    let engine3 = counting_hosted(&spec3);
    let list3 = pool(1);
    let members3_a = PublishedList::new(Arc::clone(&list3));
    let members3_b = PublishedList::new(Arc::clone(&list3));
    let ask3 = |model: &'static str, members: &PublishedList, ticket: Option<Ticket>| {
        engine3
            .place(&PlaceRequest {
                model,
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    drop(ask3("model-b", &members3_b, None).expect("B warms up"));
    engine3.sweep(Instant::now());

    let pa_sync = ask3("model-a", &members3_a, None).expect("A places unleased");
    assert!(
        !pa_sync.leased(),
        "standard random filters on an unadmitted model must take unleased SingleFirst::Owing"
    );
    let g_unleased = placed_guard(pa_sync);
    let Err(Unplaced::Held(tb_sync)) = ask3("model-b", &members3_b, None) else {
        panic!("B waits behind A's unleased synchronous guard");
    };
    let mut turn_b_sync = pin!(engine3.turn(tb_sync));
    assert!(turn_b_sync.as_mut().poll(&mut noop_cx).is_pending());
    drop(g_unleased);
    assert_eq!(
        turn_b_sync.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping an unleased synchronous guard must wake the sibling admission at once"
    );
    drop(ask3("model-b", &members3_b, Some(tb_sync)).expect("B takes its turn"));

    let pa_batch = ask3("model-a", &members3_a, None).expect("A places unleased batch");
    assert!(!pa_batch.leased());
    let placed_unleased = Placed::by_engine(
        Arc::clone(&pa_batch.worker),
        Some(Box::new(pa_batch.sides().0)),
        None,
    );
    let gb1 = placed_unleased.guard(None);
    let gb2 = placed_unleased.guard(None);
    let Err(Unplaced::Held(tb_batch)) = ask3("model-b", &members3_b, None) else {
        panic!("B waits behind A's two unleased guards");
    };
    let mut turn_b_batch = pin!(engine3.turn(tb_batch));
    assert!(turn_b_batch.as_mut().poll(&mut noop_cx).is_pending());
    drop(gb1);
    assert!(
        turn_b_batch.as_mut().poll(&mut noop_cx).is_pending(),
        "B stays pending while the second unleased guard still lives"
    );
    drop(gb2);
    assert_eq!(
        turn_b_batch.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping the last unleased extra guard wakes B at once"
    );
    drop(ask3("model-b", &members3_b, Some(tb_batch)).expect("B takes its turn"));
    drop(placed_unleased);

    let mut pa_ext =
        ask3("model-a", &members3_a, None).expect("A places unleased for Placement::guard");
    assert!(!pa_ext.leased());
    let g_ext = pa_ext.guard(None);
    let Err(Unplaced::Held(tb_ext)) = ask3("model-b", &members3_b, None) else {
        panic!("B waits behind A's unleased Placement::guard");
    };
    let mut turn_b_ext = pin!(engine3.turn(tb_ext));
    assert!(turn_b_ext.as_mut().poll(&mut noop_cx).is_pending());
    drop(g_ext);
    assert_eq!(
        turn_b_ext.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping an unleased Placement::guard wakes B even before Placement drops"
    );
    drop((
        ask3("model-b", &members3_b, Some(tb_ext)).expect("B takes its turn"),
        pa_ext,
    ));

    let spec4 = putting_out(random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    ));
    let engine4 = counting_hosted(&spec4);
    let list4 = pool(1);
    let members4 = PublishedList::new(Arc::clone(&list4));
    let place4 = |ticket: Option<Ticket>| {
        engine4.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members4.lent()),
        ))
    };
    let (p_listed, _preempted) = engine4.preemptible(|| place4(None).map(Placement::kept));
    let g_listed = placed_guard(p_listed.expect("listed request places at 1/2"));
    let _end_listed = RequestEnd::of(&g_listed);
    assert!(
        !_end_listed.is_empty(),
        "retaining RequestEnd keeps the lease open so GuardHold::drop runs Held::restate directly"
    );
    let g_unlisted = placed_guard(place4(None).expect("unlisted request places at 2/2"));
    let Err(Unplaced::Held(t4)) = place4(None) else {
        panic!("third request waits on unsized queue behind 2/2");
    };
    let mut turn4 = pin!(engine4.turn(t4));
    let (woke4, waker4) = recording_waker();
    let mut cx4 = Context::from_waker(&waker4);
    assert!(turn4.as_mut().poll(&mut cx4).is_pending());

    // `_end_listed` stays alive so `GuardedSide`'s side drop does not run the lease-end recheck
    // ahead of `GuardHold::drop`. The restate samples load 1, above the 25% reopen mark of 0.5,
    // so only the deferred recheck can wake `t4`.
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_c = Arc::clone(&hook_ran);
    let woke4_c = Arc::clone(&woke4);
    at_the_in_flight_read(move || {
        hook_ran_c.store(true, Ordering::SeqCst);
        drop(g_unlisted);
        assert!(
            !woke4_c.0.load(Ordering::SeqCst),
            "nested drop during Held::restate must defer its recheck rather than wake inline"
        );
    });
    drop(g_listed);
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "at_the_in_flight_read hook must have fired inside Held::restate"
    );
    assert_eq!(list4[0].load(), 0);
    assert!(
        woke4.0.load(Ordering::SeqCst),
        "listed_guard_dropped must notify waiters reopened by a deferred recheck"
    );
    assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Ready(Turn::Now));
    assert!(place4(Some(t4)).is_ok());
    drop(_end_listed);
}

#[tokio::test]
async fn candidate_in_flight_unleased_sibling_and_unsent_multi_ahead_preemption() {
    let noop_waker = Waker::noop();
    let mut noop_cx = Context::from_waker(noop_waker);

    let spec1: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "plain" }, "profile": "p" },
            { "match": { "model": "gated" }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("two-binding sibling spec");

    #[derive(Clone, Copy, Debug)]
    enum GuardMode {
        PlacementGuard,
        PlacementGuardAhead,
        PlacedGuard,
    }
    for mode in [
        GuardMode::PlacementGuard,
        GuardMode::PlacementGuardAhead,
        GuardMode::PlacedGuard,
    ] {
        let engine = counting_hosted(&spec1);
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place_model = |model: &'static str, ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
            req.model = model;
            engine.place(&req)
        };

        let mut p_plain = place_model("plain", None)
            .map(Placement::kept)
            .expect("plain places unleased before sibling lists worker");
        assert!(
            !p_plain.leased(),
            "{mode:?}: plain binding must stay unleased (SingleFirst::Owing)"
        );

        let probe = place_model("gated", None).expect("gated joins worker at 0/1");
        drop(probe);
        assert_eq!(list[0].load(), 0);

        let g_plain = match mode {
            GuardMode::PlacementGuard => {
                let g = p_plain.guard(None);
                drop(p_plain);
                g
            }
            GuardMode::PlacementGuardAhead => {
                let g = p_plain.guard_ahead(None);
                p_plain.sent(Side::Single);
                drop(p_plain);
                g
            }
            GuardMode::PlacedGuard => placed_guard(p_plain),
        };
        assert_eq!(list[0].load(), 1);

        let Err(Unplaced::Held(t)) = place_model("gated", None) else {
            panic!("{mode:?}: sibling gated admission (limit 1) must hold behind unleased guard");
        };
        let mut turn = pin!(engine.turn(t));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(g_plain);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "{mode:?}: dropping unleased guard must wake sibling waiter immediately"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        assert!(place_model("gated", Some(t)).is_ok());
    }

    let spec2 = putting_out(random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        }),
        4,
    ));
    for placement_first in [true, false] {
        let engine = counting_hosted(&spec2);
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |priority: i32, ticket: Option<Ticket>| {
            engine.place(&request(
                priority,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
        };
        let _filler = placed_guard(
            place(-100, None)
                .map(Placement::kept)
                .expect("filler places"),
        );
        let (v, p) = engine.preemptible(|| place(-100, None).map(Placement::kept));
        let v = v.expect("victim places");
        let p = p.expect("victim listed");
        let g1 = v.guard_ahead(None);
        let g2 = v.guard_ahead(None);
        assert_eq!(list[0].load(), 3);
        engine.reported(&zero_load_snapshot(&list), Instant::now());
        assert_eq!(stood(engine).0, [[3.0]]);

        let Err(Unplaced::Held(t)) = place(-5, None) else {
            panic!("high-priority arrival must wait at 3/2");
        };
        assert!(
            pin!(p.preempted()).poll(&mut noop_cx).is_ready(),
            "placement_first={placement_first}: unsent 2-guard ahead victim must be evicted to drop load 3 -> 1 (< 2)"
        );
        let mut turn = pin!(engine.turn(t));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        if placement_first {
            drop(v);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "three live guards still hold worker at 3/2"
            );
            drop(g1);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "two live guards still hold worker at ceiling 2/2"
            );
            woke.0.store(false, Ordering::SeqCst);
            drop(g2);
        } else {
            drop(g1);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "two live guards still hold worker at ceiling 2/2"
            );
            drop(g2);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "last unsent ahead guard restored unsent_in_flight=1 (total 2/2) until placement drops"
            );
            woke.0.store(false, Ordering::SeqCst);
            drop(v);
        }
        assert!(
            woke.0.load(Ordering::SeqCst),
            "placement_first={placement_first}: final teardown of evicted unsent 2-guard batch must wake waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        assert!(place(-5, Some(t)).is_ok());
    }

    let engine2c = counting_hosted(&spec2);
    let list2c = pool(1);
    let members2c = PublishedList::new(Arc::clone(&list2c));
    let place2c = |priority: i32| {
        engine2c.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members2c.lent()),
        ))
    };
    let (va, pa) = engine2c.preemptible(|| place2c(-100).map(Placement::kept));
    let (vb, pb) = engine2c.preemptible(|| place2c(-100).map(Placement::kept));
    let va = va.expect("A places");
    let vb = vb.expect("B places");
    let pa = pa.expect("A listed");
    let pb = pb.expect("B listed");
    let ga = va.guard_ahead(None);
    let gb = vb.guard_ahead(None);
    let _unrelated = WorkerLoadGuard::with_key(Arc::clone(&list2c[0]), None);
    assert_eq!(list2c[0].load(), 3);
    engine2c.reported(&zero_load_snapshot(&list2c), Instant::now());
    assert_eq!(stood(engine2c).0, [[3.0]]);
    assert!(matches!(place2c(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(pa.preempted()).poll(&mut noop_cx).is_pending()
            && pin!(pb.preempted()).poll(&mut noop_cx).is_pending(),
        "neither unsent 1-guard victim alone drops load from 3 below ceiling 2"
    );
    drop((gb, ga, vb, va));
}

#[tokio::test]
async fn candidate_in_flight_pre_reload_alone_placements_notify_limit_and_wake_waiters() {
    let gen1_no_admission: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("plain SingleFirst::Place gen1 spec");

    let gen1_unlisted_sibling: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 2,
                        "metrics": [{ "name": "sent.requests" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "plain" }, "profile": "p" },
            { "match": { "model": "gated" }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("unlisted sibling gen1 spec");

    let gen2_in_flight: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 2,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "plain" }, "profile": "p" },
            { "match": { "model": "gated" }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("gen2 candidate.in_flight spec");

    #[derive(Clone, Copy, Debug)]
    enum BareGuardMode {
        PlacementGuard,
        PlacementGuardAhead,
        PlacedFromWorker,
    }

    for (label, gen1) in [
        ("no_admission", &gen1_no_admission),
        ("unlisted_sibling", &gen1_unlisted_sibling),
    ] {
        for mode in [
            BareGuardMode::PlacementGuard,
            BareGuardMode::PlacementGuardAhead,
            BareGuardMode::PlacedFromWorker,
        ] {
            let engine = counting_hosted(gen1);
            let list = pool(1);
            let members = PublishedList::new(Arc::clone(&list));
            let place_model = |model: &'static str, ticket: Option<Ticket>| {
                let mut req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
                req.model = model;
                engine.place(&req)
            };

            let mut p_pre = place_model("plain", None)
                .map(Placement::kept)
                .expect("gen1 Placement::alone places");
            assert!(
                !p_pre.leased() && !p_pre.owes_events(),
                "{label}/{mode:?}: gen1 placement must be bare Placement::alone"
            );

            engine
                .apply(counting_validated(&gen2_in_flight))
                .expect("gen2 applies");
            let probe = place_model("gated", None).expect("gen2 probe staffs worker at 0/1");
            drop(probe);
            assert_eq!(list[0].load(), 0);

            let g_pre = match mode {
                BareGuardMode::PlacementGuard => p_pre.guard(None),
                BareGuardMode::PlacementGuardAhead => {
                    let g = p_pre.guard_ahead(None);
                    p_pre.sent(Side::Single);
                    g
                }
                BareGuardMode::PlacedFromWorker => {
                    Placed::from(Arc::clone(&p_pre.worker)).guard(None)
                }
            };
            assert!(
                g_pre.kept().is_none(),
                "{label}/{mode:?}: bare Placement::alone guard keeps no internal hook"
            );
            assert_eq!(list[0].load(), 1);

            let Err(Unplaced::Held(t2)) = place_model("gated", None) else {
                panic!(
                    "{label}/{mode:?}: gen2 arrival must wait at 1/1 behind pre-reload alone guard"
                );
            };
            let mut turn2 = pin!(engine.turn(t2));
            let (woke2, waker2) = recording_waker();
            let mut cx2 = Context::from_waker(&waker2);
            assert!(turn2.as_mut().poll(&mut cx2).is_pending());

            drop(p_pre);
            assert!(turn2.as_mut().poll(&mut cx2).is_pending());
            woke2.0.store(false, Ordering::SeqCst);

            drop(g_pre);
            assert!(
                woke2.0.load(Ordering::SeqCst),
                "{label}/{mode:?}: dropping pre-reload bare guard must wake gen2 waiter immediately"
            );
            assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
            assert!(place_model("gated", Some(t2)).is_ok());
        }
    }

    for (label, gen1) in [
        ("no_admission", &gen1_no_admission),
        ("unlisted_sibling", &gen1_unlisted_sibling),
    ] {
        let engine = counting_hosted(gen1);
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place_model = |model: &'static str, ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
            req.model = model;
            engine.place(&req)
        };

        let mut p_pre = place_model("plain", None)
            .map(Placement::kept)
            .expect("gen1 Placement::alone places");
        assert!(!p_pre.leased() && !p_pre.owes_events());
        let g_pre = p_pre.guard(None);
        assert!(
            g_pre.kept().is_none(),
            "{label}: guard acquired under gen1 alone path must stay bare"
        );
        assert_eq!(list[0].load(), 1);

        engine
            .apply(counting_validated(&gen2_in_flight))
            .expect("gen2 applies");
        let Err(Unplaced::Held(t2)) = place_model("gated", None) else {
            panic!("{label}: gen2 arrival must wait at 1/1 behind pre-reload live bare guard");
        };
        let mut turn2 = pin!(engine.turn(t2));
        let (woke2, waker2) = recording_waker();
        let mut cx2 = Context::from_waker(&waker2);
        assert!(turn2.as_mut().poll(&mut cx2).is_pending());

        drop(p_pre);
        assert!(turn2.as_mut().poll(&mut cx2).is_pending());
        woke2.0.store(false, Ordering::SeqCst);

        drop(g_pre);
        assert!(
            woke2.0.load(Ordering::SeqCst),
            "{label}: dropping pre-reload bare guard after reload must wake gen2 waiter immediately"
        );
        assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
        assert!(place_model("gated", Some(t2)).is_ok());
    }
}

#[tokio::test]
async fn candidate_in_flight_observer_deadlock_freedom_races_and_unobservable_workers() {
    let two_model_spec = |limit_a: u64, limit_b: u64| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
            },
            "admissions": {
                "adm_a": {
                    "load_limits": {
                        "single": [{ "limit": limit_a, "metrics": [{ "name": "candidate.in_flight" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                },
                "adm_b": {
                    "load_limits": {
                        "single": [{ "limit": limit_b, "metrics": [{ "name": "candidate.in_flight" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "ma" }, "profile": "p", "admission": "adm_a" },
                { "match": { "model": "mb" }, "profile": "p", "admission": "adm_b" }
            ]
        }))
        .expect("two-admission spec")
    };

    {
        let engine = counting_hosted(&two_model_spec(2, 1));
        let list = pool(1);
        let members_a = PublishedList::new(Arc::clone(&list));
        let members_b = PublishedList::new(Arc::clone(&list));
        let place_a = |ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members_a.lent()));
            req.model = "ma";
            engine.place(&req)
        };
        let place_b = |ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members_b.lent()));
            req.model = "mb";
            engine.place(&req)
        };

        drop(place_a(None).expect("ma staffs"));
        drop(place_b(None).expect("mb staffs"));

        let pa = place_a(None).map(Placement::kept).expect("pa places");
        let ga = pa.guard_ahead(None);
        assert_eq!(list[0].load(), 1);

        let Err(Unplaced::Held(tb)) = place_b(None) else {
            panic!("mb must wait at 1/1 while ma ahead guard holds worker");
        };
        let mut turn_b = pin!(engine.turn(tb));
        let (woke_b, waker_b) = recording_waker();
        let mut cx_b = Context::from_waker(&waker_b);
        assert!(turn_b.as_mut().poll(&mut cx_b).is_pending());

        let woke_inside_tx = Arc::new(AtomicBool::new(false));
        let woke_b_probe = Arc::clone(&woke_b);
        let woke_inside_tx_clone = Arc::clone(&woke_inside_tx);
        at_the_ahead_release(move |_| {
            woke_inside_tx_clone.store(woke_b_probe.0.load(Ordering::SeqCst), Ordering::SeqCst);
        });

        drop(ga);
        assert!(
            !woke_inside_tx.load(Ordering::SeqCst),
            "sibling observer wakeup must be deferred until InFlightTx closes"
        );
        assert!(
            woke_b.0.load(Ordering::SeqCst),
            "deferred sibling observer must wake mb waiter once InFlightTx closes"
        );
        assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Ready(Turn::Now));
        drop(place_b(Some(tb)).expect("tb places after deferred wake"));
        drop(pa);

        // `pa` moves into T1 so a timeout panic on the main thread unwinds no engine handle.
        let mut noop_cx = Context::from_waker(Waker::noop());
        for _ in 0..32 {
            let pa = place_a(None).map(Placement::kept).expect("pa places");
            let ga = pa.guard_ahead(None);
            let Err(Unplaced::Held(tb)) = place_b(None) else {
                panic!("mb must wait at 1/1");
            };
            let barrier = Arc::new(Barrier::new(2));
            let b1 = Arc::clone(&barrier);
            let b2 = Arc::clone(&barrier);
            let (tx1, rx1) = mpsc::channel();
            let (tx2, rx2) = mpsc::channel();
            let t1 = thread::spawn(move || {
                b1.wait();
                drop(ga);
                let _ = tx1.send(pa);
            });
            let t2 = thread::spawn(move || {
                b2.wait();
                engine.sweep(Instant::now());
                let _ = tx2.send(());
            });
            let pa = rx1
                .recv_timeout(Duration::from_secs(5))
                .expect("drop(ga) must not deadlock with concurrent sweep");
            rx2.recv_timeout(Duration::from_secs(5))
                .expect("sweep() must not deadlock with concurrent ahead release");
            t1.join().expect("t1 joins");
            t2.join().expect("t2 joins");
            let mut turn_b = pin!(engine.turn(tb));
            assert_eq!(
                turn_b.as_mut().poll(&mut noop_cx),
                Poll::Ready(Turn::Now),
                "mb waiter must wake after concurrent ahead release + sweep"
            );
            drop(place_b(Some(tb)).expect("tb places after concurrent release"));
            drop(pa);
        }
    }

    {
        let engine = counting_hosted(&two_model_spec(2, 2));
        let list = pool(1);
        let members_a = PublishedList::new(Arc::clone(&list));
        let members_b = PublishedList::new(Arc::clone(&list));
        let place_a = |ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members_a.lent()));
            req.model = "ma";
            engine.place(&req)
        };
        let place_b = |ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members_b.lent()));
            req.model = "mb";
            engine.place(&req)
        };

        let mut noop_cx = Context::from_waker(Waker::noop());
        for _ in 0..32 {
            let mut pa = place_a(None).map(Placement::kept).expect("pa places");
            let mut pb = place_b(None).map(Placement::kept).expect("pb places");
            let barrier = Arc::new(Barrier::new(2));
            let b1 = Arc::clone(&barrier);
            let b2 = Arc::clone(&barrier);
            let (tx1, rx1) = mpsc::channel();
            let (tx2, rx2) = mpsc::channel();
            let t1 = thread::spawn(move || {
                b1.wait();
                let g = pa.guard(None);
                let _ = tx1.send((g, pa));
            });
            let t2 = thread::spawn(move || {
                b2.wait();
                let g = pb.guard(None);
                let _ = tx2.send((g, pb));
            });
            let (ga, pa) = rx1
                .recv_timeout(Duration::from_secs(5))
                .expect("pa.guard must not AB-BA deadlock with pb.guard");
            let (gb, pb) = rx2
                .recv_timeout(Duration::from_secs(5))
                .expect("pb.guard must not AB-BA deadlock with pa.guard");
            t1.join().expect("t1 joins");
            t2.join().expect("t2 joins");
            assert_eq!(list[0].load(), 2);
            let Err(Unplaced::Held(ta)) = place_a(None) else {
                panic!("adm_a must see load 2/2 after concurrent pair_primary_guard");
            };
            let Err(Unplaced::Held(tb)) = place_b(None) else {
                panic!("adm_b must see load 2/2 after concurrent pair_primary_guard");
            };
            drop((ga, gb, pa, pb));
            assert_eq!(list[0].load(), 0);
            assert_eq!(
                pin!(engine.turn(ta)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            assert_eq!(
                pin!(engine.turn(tb)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place_a(Some(ta)).expect("adm_a reopens after drop"));
            drop(place_b(Some(tb)).expect("adm_b reopens after drop"));
        }
    }

    // The whole scenario, engine and turn futures included, runs in the monitored thread so a
    // timeout panic on the main thread cannot block in `Leaving::drop`.
    {
        let rt_handle = tokio::runtime::Handle::current();
        let (done_tx, done_rx) = mpsc::channel();
        let runner = thread::spawn(move || {
            let _enter = rt_handle.enter();
            let spec3: PolicySpec = serde_json::from_value(json!({
                "apiVersion": "smg.policy/v1",
                "generation": 1,
                "profiles": {
                    "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
                },
                "admissions": {
                    "adm_a": {
                        "load_limits": {
                            "single": [
                                { "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] },
                                { "limit": 100, "metrics": [{ "name": "sent.uncached_tokens" }] }
                            ]
                        },
                        "scheduler": {
                            "retry_after_s": { "min": 1, "max": 2 },
                            "queues": [{
                                "priority": -1,
                                "size": 4,
                                "timeout_ms": 1000,
                                "starvation_threshold_ms": 500,
                                "order": "first-fit"
                            }]
                        }
                    },
                    "adm_b": {
                        "load_limits": {
                            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                        },
                        "scheduler": {
                            "retry_after_s": { "min": 1, "max": 2 },
                            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                        }
                    }
                },
                "bindings": [
                    { "match": { "model": "ma" }, "profile": "p", "admission": "adm_a" },
                    { "match": { "model": "mb" }, "profile": "p", "admission": "adm_b" }
                ]
            }))
            .expect("sized first-fit + sibling spec");

            let engine = counting_hosted(&spec3);
            let list = pool(1);
            let members_a = PublishedList::new(Arc::clone(&list));
            let members_b = PublishedList::new(Arc::clone(&list));
            let tokens40: Vec<u32> = (0..40).collect();
            let tokens50: Vec<u32> = (0..50).collect();
            let tokens60: Vec<u32> = (0..60).collect();
            let place_a = |tokens: &[u32], ticket: Option<Ticket>| {
                let mut req = PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    ..request(-100, 0, ticket, WorkerLists::Single(members_a.lent()))
                };
                req.model = "ma";
                engine.place(&req).map(Placement::kept)
            };
            let place_b = |ticket: Option<Ticket>| {
                let mut req = request(-100, 0, ticket, WorkerLists::Single(members_b.lent()));
                req.model = "mb";
                engine.place(&req)
            };

            drop(place_b(None).expect("mb staffs"));
            let pa1 = place_a(&tokens60, None).expect("pa1 (60 tok) places");
            let ahead1 = pa1.guard_ahead(None);
            assert_eq!(list[0].load(), 1);

            let pa2 = place_a(&tokens40, None).expect("pa2 (40 tok) crosses 100/100");
            let Err(Unplaced::Held(ta)) = place_a(&tokens50, None) else {
                panic!("50-token arrival must wait in adm_a first-fit queue");
            };
            drop(pa2);
            let mut turn_a = pin!(engine.turn(ta));
            let mut noop_cx = Context::from_waker(Waker::noop());
            assert!(turn_a.as_mut().poll(&mut noop_cx).is_pending());

            let Err(Unplaced::Held(tb)) = place_b(None) else {
                panic!("mb arrival must wait at 1/1 behind ahead1");
            };
            let mut turn_b = pin!(engine.turn(tb));
            let (woke_b, waker_b) = recording_waker();
            let mut cx_b = Context::from_waker(&waker_b);
            assert!(turn_b.as_mut().poll(&mut cx_b).is_pending());

            drop(ahead1);

            assert!(
                woke_b.0.load(Ordering::SeqCst),
                "mb waiter must wake immediately once adm_a ahead guard drops"
            );
            assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Ready(Turn::Now));
            assert!(
                turn_a.as_mut().poll(&mut noop_cx).is_pending(),
                "adm_a 50-token ticket still waits at 60/100 tokens"
            );
            drop(pa1);
            let _ = done_tx.send(());
        });
        done_rx.recv_timeout(Duration::from_secs(5)).expect(
            "dropping unlisted ahead guard must not self-deadlock on first-fit sibling wake",
        );
        runner.join().expect("isolated Case 3 runner joins");
    }

    {
        let spec4 = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }]
            }),
            4,
        );
        let engine = counting_hosted(&spec4);
        let list = pool(1);
        let members = Arc::new(PublishedList::new(Arc::clone(&list)));
        let place = |ticket: Option<Ticket>| {
            engine.place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
        };

        drop(place(None).expect("staffs worker 0"));
        let g1 = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
        assert_eq!(list[0].load(), 1);

        let queued_ticket: Arc<parking_lot::Mutex<Option<Ticket>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let queued_ticket_hook = Arc::clone(&queued_ticket);
        let members_hook = Arc::clone(&members);
        let g1_slot = RefCell::new(Some(g1));
        at_the_in_flight_read(move || {
            at_the_in_flight_read(move || {
                drop(g1_slot.borrow_mut().take());
                at_the_in_flight_read(move || {
                    if let Err(Unplaced::Held(ticket)) = engine.place(&request(
                        -100,
                        0,
                        None,
                        WorkerLists::Single(members_hook.lent()),
                    )) {
                        *queued_ticket_hook.lock() = Some(ticket);
                    }
                });
            });
        });

        let g2 = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
        assert_eq!(list[0].load(), 1);

        let waited = queued_ticket
            .lock()
            .take()
            .expect("hook must have queued a ticket against the transiently closed latch");
        let mut turn = pin!(engine.turn(waited));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert_eq!(
            turn.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "stale-cross revalidation must clear the mark and wake the waiter immediately"
        );
        assert!(
            place(Some(waited)).is_ok(),
            "worker must not remain stuck overloaded at 1/2 after stale-cross race"
        );
        drop(g2);

        let g1b = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
        assert_eq!(list[0].load(), 1);
        let g3_kept: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let g3_hook = Arc::clone(&g3_kept);
        let worker_for_g3 = Arc::clone(&list[0]);
        let members_mid = Arc::clone(&members);
        let mid_admitted = Arc::new(AtomicBool::new(false));
        let mid_admitted_hook = Arc::clone(&mid_admitted);
        let mid_ticket: Arc<parking_lot::Mutex<Option<Ticket>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let mid_ticket_hook = Arc::clone(&mid_ticket);
        let g1b_slot = RefCell::new(Some(g1b));
        at_the_in_flight_read(move || {
            // Step 1 (`in_flight_past_near`): arm Step 2 inside `crossed()`.
            at_the_in_flight_read(move || {
                drop(g1b_slot.borrow_mut().take());
                at_the_in_flight_read(move || {
                    let g3 = WorkerLoadGuard::with_key(Arc::clone(&worker_for_g3), None);
                    *g3_hook.lock() = Some(g3);
                    at_the_in_flight_read(move || {
                        // Step 4: after clearing CAS and before re-cross/flush,
                        // `PoolRoom::free` must still stay <= 0 so `Tickets::admit`
                        // (`room.arrives`) cannot admit at 2/2.
                        match engine.place(&request(
                            -100,
                            0,
                            None,
                            WorkerLists::Single(members_mid.lent()),
                        )) {
                            Ok(_) => mid_admitted_hook.store(true, Ordering::SeqCst),
                            Err(Unplaced::Held(t)) => *mid_ticket_hook.lock() = Some(t),
                            Err(other) => panic!("unexpected refusal mid-stabilize: {other:?}"),
                        }
                    });
                });
            });
        });

        let g2b = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
        assert_eq!(list[0].load(), 2);
        assert!(
            !mid_admitted.load(Ordering::SeqCst),
            "deferred +free must prevent room.arrives from admitting between clearing CAS and re-cross"
        );
        let t_mid = mid_ticket
            .lock()
            .take()
            .expect("mid-stabilize arrival must be held");
        let Err(Unplaced::Held(t_full)) = place(None) else {
            panic!("worker at 2/2 after revalidation-vs-increment race must stay marked full");
        };
        let mut turn_mid = pin!(engine.turn(t_mid));
        let mut turn_full = pin!(engine.turn(t_full));
        let (woke_mid, waker_mid) = recording_waker();
        let mut cx_mid = Context::from_waker(&waker_mid);
        assert!(turn_mid.as_mut().poll(&mut cx_mid).is_pending());
        assert!(turn_full.as_mut().poll(&mut noop_cx).is_pending());
        drop(g2b);
        assert!(woke_mid.0.load(Ordering::SeqCst));
        assert_eq!(turn_mid.as_mut().poll(&mut cx_mid), Poll::Ready(Turn::Now));
        drop(place(Some(t_mid)).expect("t_mid places once load drops to 1/2"));
        drop(g3_kept.lock().take());
        assert_eq!(
            turn_full.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now)
        );
        drop(place(Some(t_full)).expect("t_full places once all guards drop"));

        let spec4c = queued(
            random_spec(
                1,
                json!({
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 80,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                }),
                4,
            ),
            json!([
                { "priority": -11, "size": 4, "timeout_ms": 1000, "limit_percent": 50 },
                { "priority": -1, "size": 4, "timeout_ms": 1000 }
            ]),
        );
        let engine4c = counting_hosted(&spec4c);
        let list4c = pool(1);
        let members4c = Arc::new(PublishedList::new(Arc::clone(&list4c)));
        let place4c = |priority: i32, ticket: Option<Ticket>| {
            engine4c.place(&request(
                priority,
                0,
                ticket,
                WorkerLists::Single(members4c.lent()),
            ))
        };
        drop(place4c(-1, None).expect("staffs banded worker at 0/3"));

        let b1 = WorkerLoadGuard::with_key(Arc::clone(&list4c[0]), None);
        let b2 = WorkerLoadGuard::with_key(Arc::clone(&list4c[0]), None);
        assert_eq!(list4c[0].load(), 2);
        let b_extra_kept: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let b_extra_hook = Arc::clone(&b_extra_kept);
        let high_ticket: Arc<parking_lot::Mutex<Option<Ticket>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let high_ticket_hook = Arc::clone(&high_ticket);
        let members4c_hook = Arc::clone(&members4c);
        let w4c_hook = Arc::clone(&list4c[0]);
        let b12_slot = RefCell::new(Some((b1, b2)));
        at_the_in_flight_read(move || {
            at_the_in_flight_read(move || {
                drop(b12_slot.borrow_mut().take());
                at_the_in_flight_read(move || {
                    if let Err(Unplaced::Held(t)) = engine4c.place(&request(
                        -1,
                        0,
                        None,
                        WorkerLists::Single(members4c_hook.lent()),
                    )) {
                        *high_ticket_hook.lock() = Some(t);
                    }
                    let extra = WorkerLoadGuard::with_key(Arc::clone(&w4c_hook), None);
                    *b_extra_hook.lock() = Some(extra);
                });
            });
        });

        let b3 = WorkerLoadGuard::with_key(Arc::clone(&list4c[0]), None);
        assert_eq!(list4c[0].load(), 2);
        let t_high = high_ticket
            .lock()
            .take()
            .expect("high-band ticket must have queued while stale high mark was set");
        assert_eq!(
            pin!(engine4c.turn(t_high)).poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "re-crossing only the low-band mark must preserve net_cleared and wake high-band waiter"
        );
        drop(place4c(-1, Some(t_high)).expect("high-band ticket places at 2/3"));
        assert!(
            matches!(place4c(-100, None), Err(Unplaced::Held(_))),
            "low band must remain held at 2/3 (above 50% reserve threshold)"
        );
        drop(b3);
        drop(b_extra_kept.lock().take());

        let raw4c = pool(1);
        let custom4c = smg_worker::test_support::without_runtime_state(Arc::clone(&raw4c[0]));
        let list4c_u: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom4c)]);
        let members4c_u = PublishedList::new(Arc::clone(&list4c_u));
        let engine4c_u = counting_hosted(&spec4c);
        let place4c_u = |priority: i32| {
            engine4c_u.place(&request(
                priority,
                0,
                None,
                WorkerLists::Single(members4c_u.lent()),
            ))
        };
        drop(place4c_u(-1).expect("staffs unobservable banded worker at 0/3"));
        let u1 = Placed::from(Arc::clone(&custom4c)).guard(None);
        let u2 = Placed::from(Arc::clone(&custom4c)).guard(None);
        assert!(matches!(place4c_u(-100), Err(Unplaced::Held(_))));
        let u3 = Placed::from(Arc::clone(&custom4c)).guard(None);
        let u3_slot = RefCell::new(Some(u3));
        at_the_in_flight_read(move || {
            drop(u3_slot.borrow_mut().take());
        });
        assert!(
            place4c_u(-1).is_ok(),
            "set-only CAS adding stale high-band mark must revalidate and keep high band open at 2/3"
        );
        drop((u1, u2));

        {
            let list4d = pool(2);
            let members4d = Arc::new(PublishedList::new(Arc::clone(&list4d)));
            let engine4d = counting_hosted(&spec4);
            let place4d = |ticket: Option<Ticket>| {
                engine4d.place(&request(
                    -100,
                    0,
                    ticket,
                    WorkerLists::Single(members4d.lent()),
                ))
            };
            drop(place4d(None).expect("staffs 2-worker pool at 0/2 each"));
            let doc4d = engine4d.in_force();
            let room4d = Rooms::room(&*doc4d, "batch", MODEL, FIRST).expect("room4d exists");
            assert!(room4d.open(), "2-worker pool starts open");

            let g1d = WorkerLoadGuard::with_key(Arc::clone(&list4d[0]), None);
            let g3d_kept: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g3d_hook = Arc::clone(&g3d_kept);
            let worker_a = Arc::clone(&list4d[0]);
            let members4d_hook = Arc::clone(&members4d);
            let room4d_hook = Arc::clone(&room4d);
            let step4_ran = Arc::new(AtomicBool::new(false));
            let step4_ran_hook = Arc::clone(&step4_ran);
            let step4_open = Arc::new(AtomicBool::new(false));
            let step4_open_hook = Arc::clone(&step4_open);
            let step4_placed = Arc::new(AtomicBool::new(false));
            let step4_placed_hook = Arc::clone(&step4_placed);
            let g1d_slot = RefCell::new(Some(g1d));
            at_the_in_flight_read(move || {
                at_the_in_flight_read(move || {
                    drop(g1d_slot.borrow_mut().take());
                    at_the_in_flight_read(move || {
                        let g3d = WorkerLoadGuard::with_key(Arc::clone(&worker_a), None);
                        *g3d_hook.lock() = Some(g3d);
                        // These two levels pass the `in_flight_past_near` and
                        // `crossed_with_pending` reads, so Step 4 runs in the `rejudged_step` after
                        // the re-cross.
                        at_the_in_flight_read(move || {
                            at_the_in_flight_read(move || {
                                at_the_in_flight_read(move || {
                                    step4_ran_hook.store(true, Ordering::SeqCst);
                                    step4_open_hook.store(room4d_hook.open(), Ordering::SeqCst);
                                    if let Ok(p) = engine4d.place(&request(
                                        -100,
                                        0,
                                        None,
                                        WorkerLists::Single(members4d_hook.lent()),
                                    )) {
                                        step4_placed_hook.store(true, Ordering::SeqCst);
                                        drop(p);
                                    }
                                });
                            });
                        });
                    });
                });
            });

            let g2d = WorkerLoadGuard::with_key(Arc::clone(&list4d[0]), None);
            assert_eq!(list4d[0].load(), 2);
            assert_eq!(list4d[1].load(), 0);
            assert!(
                step4_ran.load(Ordering::SeqCst),
                "Case 4d must execute the post-recross check before pending.flush()"
            );
            assert!(
                step4_open.load(Ordering::SeqCst),
                "re-crossing worker A while worker B is idle must not transiently close the latch"
            );
            assert!(
                step4_placed.load(Ordering::SeqCst),
                "arrival during worker A re-cross must place on idle worker B without stranding a FIFO ticket"
            );
            assert!(
                room4d.open(),
                "latch must remain open after worker A's clear-then-recross stabilizes with idle worker B"
            );
            drop(place4d(None).expect("arrival places on idle worker B after stabilize"));
            drop(g2d);
            drop(g3d_kept.lock().take());
        }
    }

    {
        let engine = counting_hosted(&two_model_spec(1, 1));
        let list = pool(1);
        let members_a = PublishedList::new(Arc::clone(&list));
        let members_b = PublishedList::new(Arc::clone(&list));
        let place_a = |ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members_a.lent()));
            req.model = "ma";
            engine.place(&req)
        };
        let place_b = |ticket: Option<Ticket>| {
            let mut req = request(-100, 0, ticket, WorkerLists::Single(members_b.lent()));
            req.model = "mb";
            engine.place(&req)
        };

        drop(place_a(None).expect("ma staffs worker 0"));
        let bare = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
        assert_eq!(list[0].load(), 1);
        let Err(Unplaced::Held(ta)) = place_a(None) else {
            panic!("ma arrival must wait at 1/1 behind bare guard");
        };
        let mut turn_a = pin!(engine.turn(ta));
        let (woke_a, waker_a) = recording_waker();
        let mut cx_a = Context::from_waker(&waker_a);
        assert!(turn_a.as_mut().poll(&mut cx_a).is_pending());

        let bare_slot = RefCell::new(Some(bare));
        at_the_in_flight_read(move || {
            drop(bare_slot.borrow_mut().take());
        });

        let pb = place_b(None);
        assert_eq!(list[0].load(), 0);
        assert!(
            woke_a.0.load(Ordering::SeqCst),
            "reopening drained at the end of Admitted::staffed must wake waiting ma ticket immediately"
        );
        assert_eq!(turn_a.as_mut().poll(&mut cx_a), Poll::Ready(Turn::Now));
        drop(pb);
        assert!(place_a(Some(ta)).is_ok());
    }

    {
        let raw = pool(1);
        let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
        assert!(
            custom.runtime_state().is_none(),
            "custom test worker must return runtime_state() == None"
        );
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom)]);
        let members = Arc::new(PublishedList::new(Arc::clone(&list)));
        let spec6 = random_spec(
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            4,
        );
        let engine = counting_hosted(&spec6);
        let place = |ticket: Option<Ticket>| {
            engine.place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
        };

        drop(place(None).expect("staffs unobservable worker at 0/1"));
        assert_eq!(custom.load(), 0);

        let classic = Placed::from(Arc::clone(&custom)).guard(None);
        assert!(classic.kept().is_none());
        assert_eq!(custom.load(), 1);

        let Err(Unplaced::Held(ticket)) = place(None) else {
            panic!("unobservable worker with live classic guard must enforce limit 1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(classic);
        assert_eq!(custom.load(), 0);
        let Err(Unplaced::Held(other_ticket)) = place(None) else {
            panic!("new arrival must queue behind already-waiting ticket");
        };
        assert!(
            woke.0.load(Ordering::SeqCst),
            "rechecking unobservable worker after classic guard drop must wake waiting ticket"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(place(Some(ticket)).expect("ticket places after unobservable recheck wake"));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert_eq!(
            pin!(engine.turn(other_ticket)).poll(&mut noop_cx),
            Poll::Ready(Turn::Now)
        );
        drop(place(Some(other_ticket)).expect("queued arrival places next"));

        let p = place(None).map(Placement::kept).expect("p places");
        let g = placed_guard(p);
        let Err(Unplaced::Held(t2)) = place(None) else {
            panic!("unobservable worker must hold behind Placed::guard");
        };
        let mut turn2 = pin!(engine.turn(t2));
        let (woke2, waker2) = recording_waker();
        let mut cx2 = Context::from_waker(&waker2);
        assert!(turn2.as_mut().poll(&mut cx2).is_pending());
        drop(g);
        assert!(
            woke2.0.load(Ordering::SeqCst),
            "dropping Placed::guard on unobservable worker must wake waiter immediately"
        );
        assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
        assert!(place(Some(t2)).is_ok());

        {
            let (in_restate_tx, in_restate_rx) = mpsc::channel();
            let (release_sweep_tx, release_sweep_rx) = mpsc::channel();
            let (recheck_entered_tx, recheck_entered_rx) = mpsc::channel();
            let (arrival_done_tx, arrival_done_rx) = mpsc::channel();
            let saw_contended = Arc::new(AtomicBool::new(false));
            let saw_contended_hook = Arc::clone(&saw_contended);
            let sweep_thread = thread::spawn(move || {
                at_the_in_flight_read(move || {
                    let _ = in_restate_tx.send(());
                    release_sweep_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("main releases sweep after confirming arrival blocked on kept");
                });
                engine.sweep(Instant::now());
            });
            in_restate_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("sweep enters Held::restate");
            let racing_classic = Placed::from(Arc::clone(&custom)).guard(None);
            assert_eq!(custom.load(), 1);
            let members_arrival = Arc::clone(&members);
            let arrival_thread = thread::spawn(move || {
                at_the_unobservable_recheck(move |contended| {
                    saw_contended_hook.store(contended, Ordering::SeqCst);
                    let _ = recheck_entered_tx.send(());
                });
                let result = engine
                    .place(&request(
                        -100,
                        0,
                        None,
                        WorkerLists::Single(members_arrival.lent()),
                    ))
                    .map(Placement::kept);
                let _ = arrival_done_tx.send(result);
            });
            recheck_entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("arrival reaches recheck_unobservable_in_flight while sweep holds kept");
            assert!(
                saw_contended.load(Ordering::SeqCst),
                "recheck_unobservable_in_flight must observe self.kept already locked by Held::restate"
            );
            assert!(
                arrival_done_rx
                    .recv_timeout(Duration::from_millis(20))
                    .is_err(),
                "arrival must stay blocked on self.kept until Held::restate finishes"
            );
            let _ = release_sweep_tx.send(());
            sweep_thread.join().expect("sweep thread joins");
            let arrival_res = arrival_done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("arrival completes once Held::restate releases kept");
            arrival_thread.join().expect("arrival thread joins");
            let Err(Unplaced::Held(t_sync)) = arrival_res else {
                panic!(
                    "arrival racing sweep on unobservable worker must synchronize with restate and enforce limit 1"
                );
            };
            drop(racing_classic);
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_sync)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_sync)).expect("t_sync places after classic guard drops"));
        }

        {
            let g_hold = Placed::from(Arc::clone(&custom)).guard(None);
            assert_eq!(custom.load(), 1);
            let Err(Unplaced::Held(t_first)) = place(None) else {
                panic!("t_first must queue at 1/1");
            };
            let Err(Unplaced::Held(t_second)) = place(None) else {
                panic!("t_second must queue behind t_first at 1/1");
            };
            let mut turn_first = Box::pin(engine.turn(t_first));
            let mut turn_second = pin!(engine.turn(t_second));
            let (woke_second, waker_second) = recording_waker();
            let mut cx_second = Context::from_waker(&waker_second);
            assert!(turn_first.as_mut().poll(&mut noop_cx).is_pending());
            assert!(turn_second.as_mut().poll(&mut cx_second).is_pending());

            drop(g_hold);
            engine.sweep(Instant::now());
            assert!(turn_second.as_mut().poll(&mut cx_second).is_pending());

            let g_block = Placed::from(Arc::clone(&custom)).guard(None);
            assert_eq!(custom.load(), 1);

            drop(turn_first);
            assert!(
                !woke_second.0.load(Ordering::SeqCst),
                "cancellation handoff must not wake t_second while classic guard holds unobservable worker at 1/1"
            );
            assert!(turn_second.as_mut().poll(&mut cx_second).is_pending());
            assert!(
                matches!(place(Some(t_second)), Err(Unplaced::Held(_))),
                "re-asking with t_second must still be held at 1/1"
            );

            drop(g_block);
            engine.sweep(Instant::now());
            assert!(woke_second.0.load(Ordering::SeqCst));
            assert_eq!(
                turn_second.as_mut().poll(&mut cx_second),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_second)).expect("t_second places once blocking classic guard drops"));
        }

        {
            let g_hold = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_only)) = place(None) else {
                panic!("t_only must queue at 1/1");
            };
            let mut turn_only = Box::pin(engine.turn(t_only));
            assert!(turn_only.as_mut().poll(&mut noop_cx).is_pending());
            assert_eq!(stood(engine).1, 0, "no turn is booked before sweep");

            drop(g_hold);
            engine.sweep(Instant::now());
            assert_eq!(
                stood(engine).1,
                1,
                "sweep must grant t_only the single booked turn"
            );
            let doc6c = engine.in_force();
            let room6c = Rooms::room(&*doc6c, "batch", MODEL, FIRST).expect("room6c exists");
            assert!(
                !room6c.open(),
                "latch must stay closed while t_only holds the booked turn"
            );

            let g_block = Placed::from(Arc::clone(&custom)).guard(None);
            assert_eq!(custom.load(), 1);

            let rechecked_before_unbook = Arc::new(AtomicBool::new(false));
            let rechecked_hook = Arc::clone(&rechecked_before_unbook);
            let open_at_recheck = Arc::new(AtomicBool::new(true));
            let open_hook = Arc::clone(&open_at_recheck);
            let room_hook = Arc::clone(&room6c);
            at_the_unobservable_recheck(move |_| {
                rechecked_hook.store(true, Ordering::SeqCst);
                open_hook.store(room_hook.open(), Ordering::SeqCst);
            });

            drop(turn_only);
            assert_eq!(
                stood(engine).1,
                0,
                "canceling t_only must release its booked turn"
            );
            assert!(
                rechecked_before_unbook.load(Ordering::SeqCst),
                "File::left must refresh unobservable workers before releasing the sole booked turn"
            );
            assert!(
                !open_at_recheck.load(Ordering::SeqCst),
                "unobservable refresh must run before room.unbook opens the latch"
            );
            assert!(
                !room6c.open(),
                "canceling the only booked turn while classic guard holds 1/1 must not open the latch"
            );
            let Err(Unplaced::Held(t_after)) = place(None) else {
                panic!("arrival must still be held at 1/1 behind classic guard");
            };
            drop(g_block);
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after)).expect("t_after places once classic guard drops"));
        }

        {
            let g_hold = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_first)) = place(None) else {
                panic!("t_first must queue at 1/1");
            };
            let Err(Unplaced::Held(t_second)) = place(None) else {
                panic!("t_second must queue behind t_first at 1/1");
            };
            let mut turn_first = Box::pin(engine.turn(t_first));
            let mut turn_second = pin!(engine.turn(t_second));
            let (woke_second, waker_second) = recording_waker();
            let mut cx_second = Context::from_waker(&waker_second);
            assert!(turn_first.as_mut().poll(&mut noop_cx).is_pending());
            assert!(turn_second.as_mut().poll(&mut cx_second).is_pending());

            drop(g_hold);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1, "t_first must hold the one booked turn");
            assert!(turn_second.as_mut().poll(&mut cx_second).is_pending());

            // `recheck_unobservable` reads `in_flight()` twice; `g_mid` is acquired in the second
            // read, after `stabilize` sampled 0 and before `room.unbook`.
            let g_mid_kept: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_mid_hook = Arc::clone(&g_mid_kept);
            let custom_hook = Arc::clone(&custom);
            at_the_in_flight_read(move || {
                at_the_in_flight_read(move || {
                    let g = Placed::from(Arc::clone(&custom_hook)).guard(None);
                    *g_mid_hook.lock() = Some(g);
                });
            });

            drop(turn_first);
            assert_eq!(custom.load(), 1);
            assert_eq!(
                stood(engine).1,
                0,
                "post-unbook refresh must catch guard acquired between pre-unbook refresh and unbook"
            );
            assert!(
                !woke_second.0.load(Ordering::SeqCst),
                "t_second must not be granted a turn while g_mid holds 1/1"
            );
            assert!(turn_second.as_mut().poll(&mut cx_second).is_pending());

            drop(g_mid_kept.lock().take());
            engine.sweep(Instant::now());
            assert!(woke_second.0.load(Ordering::SeqCst));
            assert_eq!(
                turn_second.as_mut().poll(&mut cx_second),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_second)).expect("t_second places once g_mid drops"));
        }

        // Case 6c-iv: contained `Worker::load()` panics during `File::left` refresh release the
        // turn, close the room with zero faults, and reopen on the next healthy sweep.
        {
            let load_panic: Arc<parking_lot::Mutex<Option<&'static str>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let fired_tag: Arc<parking_lot::Mutex<Option<&'static str>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let load_panic_cb = Arc::clone(&load_panic);
            let fired_tag_cb = Arc::clone(&fired_tag);
            let _load_hook = on_worker_load(move |_| {
                if let Some(tag) = *load_panic_cb.lock() {
                    *fired_tag_cb.lock() = Some(tag);
                    panic_any(tag);
                }
            });

            // 1) Pre-unbook refresh load panic while a classic guard holds 1/1.
            let g_hold = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic)) = place(None) else {
                panic!("t_panic must queue at 1/1");
            };
            let mut turn_panic = Box::pin(engine.turn(t_panic));
            assert!(turn_panic.as_mut().poll(&mut noop_cx).is_pending());

            drop(g_hold);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1, "t_panic must hold the one booked turn");
            let doc_p1 = engine.in_force();
            let room_p1 = Rooms::room(&*doc_p1, "batch", MODEL, FIRST).expect("room_p1 exists");
            let g_pre = Placed::from(Arc::clone(&custom)).guard(None);
            assert_eq!(custom.load(), 1);

            let lp1 = Arc::clone(&load_panic);
            *fired_tag.lock() = None;
            at_the_unobservable_recheck(move |_| {
                *lp1.lock() = Some("6c-iv-1");
            });
            drop(turn_panic);
            assert_eq!(fired_tag.lock().take(), Some("6c-iv-1"));
            assert_eq!(engine.faults(), 0, "contained load panic counts no fault");
            assert_eq!(
                stood(engine).1,
                0,
                "contained pre-unbook load panic must release the booked turn"
            );
            assert!(
                !room_p1.open(),
                "contained pre-unbook load panic must keep latch closed"
            );
            *load_panic.lock() = None;
            let Err(Unplaced::Held(t_after_p1)) = place(None) else {
                panic!("arrival after pre-unbook panic must still enforce limit 1 behind g_pre");
            };
            drop(g_pre);
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after_p1)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after_p1)).expect("t_after_p1 places once g_pre drops"));

            // 2) Post-unbook refresh load panic with a late classic guard keeps latch closed.
            let g_hold2 = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic2)) = place(None) else {
                panic!("t_panic2 must queue at 1/1");
            };
            let mut turn_panic2 = Box::pin(engine.turn(t_panic2));
            assert!(turn_panic2.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold2);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1, "t_panic2 must hold the one booked turn");
            let doc_p2 = engine.in_force();
            let room_p2 = Rooms::room(&*doc_p2, "batch", MODEL, FIRST).expect("room_p2 exists");
            let g_late_p2: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_late_p2_hook = Arc::clone(&g_late_p2);
            let custom_p2 = Arc::clone(&custom);
            let lp2 = Arc::clone(&load_panic);
            *fired_tag.lock() = None;
            at_the_in_flight_read(move || {
                at_the_in_flight_read(move || {
                    let g = Placed::from(Arc::clone(&custom_p2)).guard(None);
                    *g_late_p2_hook.lock() = Some(g);
                    at_the_unobservable_recheck(move |_| {
                        *lp2.lock() = Some("6c-iv-2");
                    });
                });
            });
            drop(turn_panic2);
            assert_eq!(fired_tag.lock().take(), Some("6c-iv-2"));
            assert_eq!(engine.faults(), 0);
            assert_eq!(stood(engine).1, 0);
            assert!(
                !room_p2.open(),
                "contained post-unbook load panic must keep latch closed while g_late holds 1/1"
            );
            *load_panic.lock() = None;
            let Err(Unplaced::Held(t_after_p2)) = place(None) else {
                panic!("arrival after post-unbook panic must observe g_late and be held at 1/1");
            };
            drop(g_late_p2.lock().take());
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after_p2)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after_p2)).expect("t_after_p2 places once g_late drops"));

            // 3) Post-unbook refresh load panic on an idle worker stays closed until sweep retries.
            let g_hold3 = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic3)) = place(None) else {
                panic!("t_panic3 must queue at 1/1");
            };
            let mut turn_panic3 = Box::pin(engine.turn(t_panic3));
            assert!(turn_panic3.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold3);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1);
            let doc_p3 = engine.in_force();
            let room_p3 = Rooms::room(&*doc_p3, "batch", MODEL, FIRST).expect("room_p3 exists");
            let lp3 = Arc::clone(&load_panic);
            *fired_tag.lock() = None;
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    *lp3.lock() = Some("6c-iv-3");
                });
            });
            drop(turn_panic3);
            assert_eq!(fired_tag.lock().take(), Some("6c-iv-3"));
            assert_eq!(engine.faults(), 0);
            assert_eq!(stood(engine).1, 0);
            assert!(
                !room_p3.open(),
                "contained post-unbook load panic must leave room closed until a healthy restate"
            );
            *load_panic.lock() = None;
            engine.sweep(Instant::now());
            drop(place(None).expect("next arrival places cleanly after sweep retries load"));
            assert!(
                room_p3.open(),
                "successful restate on idle worker must reopen the latch"
            );

            // 4) Pre-unbook refresh load panic with late classic guard holds latch across unbook.
            let g_hold4 = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic4)) = place(None) else {
                panic!("t_panic4 must queue at 1/1");
            };
            let mut turn_panic4 = Box::pin(engine.turn(t_panic4));
            assert!(turn_panic4.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold4);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1);
            let doc_p4 = engine.in_force();
            let room_p4 = Rooms::room(&*doc_p4, "batch", MODEL, FIRST).expect("room_p4 exists");
            let g_late_p4: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_late_p4_hook = Arc::clone(&g_late_p4);
            let custom_p4 = Arc::clone(&custom);
            let room_p4_hook = Arc::clone(&room_p4);
            let post_hook_ran = Arc::new(AtomicBool::new(false));
            let post_hook_ran_cb = Arc::clone(&post_hook_ran);
            let closed_at_post = Arc::new(AtomicBool::new(false));
            let closed_at_post_cb = Arc::clone(&closed_at_post);
            let lp4 = Arc::clone(&load_panic);
            let lp4_post = Arc::clone(&load_panic);
            *fired_tag.lock() = None;
            at_the_unobservable_recheck(move |_| {
                *lp4.lock() = Some("6c-iv-4");
                at_the_unobservable_recheck(move |_| {
                    post_hook_ran_cb.store(true, Ordering::SeqCst);
                    closed_at_post_cb.store(
                        !room_p4_hook.open()
                            && room_p4_hook.unbooking_closed()
                            && stood(engine).1 == 0,
                        Ordering::SeqCst,
                    );
                    let g = Placed::from(Arc::clone(&custom_p4)).guard(None);
                    *g_late_p4_hook.lock() = Some(g);
                    *lp4_post.lock() = None;
                });
            });
            drop(turn_panic4);
            assert_eq!(fired_tag.lock().take(), Some("6c-iv-4"));
            assert_eq!(engine.faults(), 0);
            assert!(post_hook_ran.load(Ordering::SeqCst));
            assert!(
                closed_at_post.load(Ordering::SeqCst),
                "unbook hold must keep latch closed between unbook and post-unbook refresh"
            );
            assert_eq!(stood(engine).1, 0, "turn must be released");
            assert!(
                !room_p4.open(),
                "latch must stay closed behind g_late_p4 at 1/1"
            );
            let Err(Unplaced::Held(t_after_p4)) = place(None) else {
                panic!("arrival after pre-unbook panic must observe g_late_p4 and be held at 1/1");
            };
            drop(g_late_p4.lock().take());
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after_p4)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after_p4)).expect("t_after_p4 places once g_late_p4 drops"));
        }

        // Case 6c-iv (non-load unwind): direct hook panics verify `LeftCleanup::drop` ordering.
        {
            // 1) Pre-unbook non-load unwind releases turn and marks capacity stale.
            let g_hold = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic)) = place(None) else {
                panic!("t_panic must queue at 1/1");
            };
            let mut turn_panic = Box::pin(engine.turn(t_panic));
            assert!(turn_panic.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1);
            let doc_u1 = engine.in_force();
            let room_u1 = Rooms::room(&*doc_u1, "batch", MODEL, FIRST).expect("room_u1 exists");
            let g_pre = Placed::from(Arc::clone(&custom)).guard(None);
            at_the_unobservable_recheck(move |_| {
                panic!("simulated non-load panic during pre-unbook refresh");
            });
            assert!(catch_unwind(AssertUnwindSafe(|| drop(turn_panic))).is_err());
            assert_eq!(stood(engine).1, 0);
            assert!(!room_u1.open() && room_u1.unbooking_closed());
            let Err(Unplaced::Held(t_after)) = place(None) else {
                panic!("arrival after pre-unbook unwind must queue behind g_pre");
            };
            drop(g_pre);
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after)).expect("t_after places once g_pre drops"));

            // 2) Post-unbook non-load unwind with late classic guard keeps latch closed.
            let g_hold2 = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic2)) = place(None) else {
                panic!("t_panic2 must queue at 1/1");
            };
            let mut turn_panic2 = Box::pin(engine.turn(t_panic2));
            assert!(turn_panic2.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold2);
            engine.sweep(Instant::now());
            let doc_u2 = engine.in_force();
            let room_u2 = Rooms::room(&*doc_u2, "batch", MODEL, FIRST).expect("room_u2 exists");
            let g_late_u2: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_late_u2_hook = Arc::clone(&g_late_u2);
            let custom_u2 = Arc::clone(&custom);
            at_the_in_flight_read(move || {
                at_the_in_flight_read(move || {
                    *g_late_u2_hook.lock() = Some(Placed::from(Arc::clone(&custom_u2)).guard(None));
                    at_the_unobservable_recheck(move |_| {
                        panic!("simulated non-load panic during post-unbook refresh");
                    });
                });
            });
            assert!(catch_unwind(AssertUnwindSafe(|| drop(turn_panic2))).is_err());
            assert_eq!(stood(engine).1, 0);
            assert!(!room_u2.open() && room_u2.unbooking_closed());
            let Err(Unplaced::Held(t_after2)) = place(None) else {
                panic!("arrival must queue behind g_late_u2");
            };
            drop(g_late_u2.lock().take());
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after2)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after2)).expect("t_after2 places once g_late_u2 drops"));

            // 3) Post-unbook non-load unwind on idle worker stays stale until next recheck.
            let g_hold3 = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic3)) = place(None) else {
                panic!("t_panic3 must queue at 1/1");
            };
            let mut turn_panic3 = Box::pin(engine.turn(t_panic3));
            assert!(turn_panic3.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold3);
            engine.sweep(Instant::now());
            let doc_u3 = engine.in_force();
            let room_u3 = Rooms::room(&*doc_u3, "batch", MODEL, FIRST).expect("room_u3 exists");
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    panic!("simulated post-unbook non-load panic on idle worker");
                });
            });
            assert!(catch_unwind(AssertUnwindSafe(|| drop(turn_panic3))).is_err());
            assert_eq!(stood(engine).1, 0);
            assert!(!room_u3.open());
            drop(place(None).expect("next recheck clears stale flag and places"));
            assert!(room_u3.open());

            // 4) `LeftCleanup::drop` keeps unbook hold across `room.unbook` and marks stale after.
            let g_hold4 = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_panic4)) = place(None) else {
                panic!("t_panic4 must queue at 1/1");
            };
            let mut turn_panic4 = Box::pin(engine.turn(t_panic4));
            assert!(turn_panic4.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold4);
            engine.sweep(Instant::now());
            let doc_u4 = engine.in_force();
            let room_u4 = Rooms::room(&*doc_u4, "batch", MODEL, FIRST).expect("room_u4 exists");
            let g_late_u4: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_late_u4_hook = Arc::clone(&g_late_u4);
            let custom_u4 = Arc::clone(&custom);
            let room_u4_hook = Arc::clone(&room_u4);
            let cleanup_hook_ran = Arc::new(AtomicBool::new(false));
            let cleanup_hook_ran_cb = Arc::clone(&cleanup_hook_ran);
            let closed_before = Arc::new(AtomicBool::new(false));
            let closed_before_cb = Arc::clone(&closed_before);
            let closed_after = Arc::new(AtomicBool::new(false));
            let closed_after_cb = Arc::clone(&closed_after);
            at_the_unobservable_recheck(move |_| {
                panic!("simulated non-load panic during pre-unbook refresh");
            });
            at_the_left_cleanup_unbook(move || {
                cleanup_hook_ran_cb.store(true, Ordering::SeqCst);
                closed_before_cb.store(
                    !room_u4_hook.open() && room_u4_hook.unbooking_closed(),
                    Ordering::SeqCst,
                );
                let doc = engine.in_force();
                let adm = doc.spec.engine().admitted().expect("admitted exists");
                let _ = adm.recheck_unobservable_in_flight(&room_u4_hook);
                closed_after_cb.store(
                    !room_u4_hook.open() && room_u4_hook.unbooking_closed(),
                    Ordering::SeqCst,
                );
                *g_late_u4_hook.lock() = Some(Placed::from(Arc::clone(&custom_u4)).guard(None));
            });
            assert!(catch_unwind(AssertUnwindSafe(|| drop(turn_panic4))).is_err());
            assert!(cleanup_hook_ran.load(Ordering::SeqCst));
            assert!(closed_before.load(Ordering::SeqCst) && closed_after.load(Ordering::SeqCst));
            assert_eq!(stood(engine).1, 0);
            assert!(!room_u4.open() && room_u4.unbooking_closed());
            let Err(Unplaced::Held(t_after4)) = place(None) else {
                panic!("arrival must queue behind g_late_u4");
            };
            drop(g_late_u4.lock().take());
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after4)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after4)).expect("t_after4 places once g_late_u4 drops"));
        }

        {
            let g_hold = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_sole)) = place(None) else {
                panic!("t_sole must queue at 1/1");
            };
            let mut turn_sole = Box::pin(engine.turn(t_sole));
            assert!(turn_sole.as_mut().poll(&mut noop_cx).is_pending());

            drop(g_hold);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1, "t_sole must hold the sole booked turn");
            let doc6v = engine.in_force();
            let room6v = Rooms::room(&*doc6v, "batch", MODEL, FIRST).expect("room6v exists");
            assert!(!room6v.open());

            let g_late_kept: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_late_hook = Arc::clone(&g_late_kept);
            let custom_hook = Arc::clone(&custom);
            let room_hook = Arc::clone(&room6v);
            let second_refresh_ran = Arc::new(AtomicBool::new(false));
            let second_refresh_hook = Arc::clone(&second_refresh_ran);
            let open_before_second_refresh = Arc::new(AtomicBool::new(true));
            let open_hook = Arc::clone(&open_before_second_refresh);
            let turns_before_second_refresh = Arc::new(AtomicU32::new(u32::MAX));
            let turns_hook = Arc::clone(&turns_before_second_refresh);

            at_the_in_flight_read(move || {
                at_the_in_flight_read(move || {
                    let g = Placed::from(Arc::clone(&custom_hook)).guard(None);
                    *g_late_hook.lock() = Some(g);
                    at_the_unobservable_recheck(move |_| {
                        second_refresh_hook.store(true, Ordering::SeqCst);
                        open_hook.store(room_hook.open(), Ordering::SeqCst);
                        turns_hook.store(stood(engine).1, Ordering::SeqCst);
                    });
                });
            });

            drop(turn_sole);
            assert!(
                second_refresh_ran.load(Ordering::SeqCst),
                "post-unbook refresh must run after releasing the sole booked turn"
            );
            assert_eq!(
                turns_before_second_refresh.load(Ordering::SeqCst),
                0,
                "room.unbook must have decremented turns_out before the second refresh"
            );
            assert!(
                !open_before_second_refresh.load(Ordering::SeqCst),
                "latch must remain closed between room.unbook and the second refresh"
            );
            assert!(
                !room6v.open(),
                "latch must remain closed after the second refresh observes the late classic guard"
            );
            assert_eq!(stood(engine).1, 0);
            let Err(Unplaced::Held(t_after)) = place(None) else {
                panic!("arrival must be held at 1/1 behind late classic guard");
            };
            drop(g_late_kept.lock().take());
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after)).expect("t_after places once late classic guard drops"));
        }

        {
            let raw_end = pool(1);
            let custom_end =
                smg_worker::test_support::without_runtime_state(Arc::clone(&raw_end[0]));
            let list_end: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_end)]);
            let members_end = PublishedList::new(Arc::clone(&list_end));
            let spec_end = random_spec(
                1,
                json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                4,
            );
            let engine_end = counting_hosted(&spec_end);
            let place_end = |ticket: Option<Ticket>| {
                engine_end.place(&request(
                    -100,
                    0,
                    ticket,
                    WorkerLists::Single(members_end.lent()),
                ))
            };
            drop(place_end(None).expect("staffs custom_end at 0/2"));
            let g1 = Placed::from(Arc::clone(&custom_end)).guard(None);
            let g2 = Placed::from(Arc::clone(&custom_end)).guard(None);
            let Err(Unplaced::Held(t_turn)) = place_end(None) else {
                panic!("t_turn must queue at 2/2");
            };
            let mut turn_f = pin!(engine_end.turn(t_turn));
            assert!(turn_f.as_mut().poll(&mut noop_cx).is_pending());
            drop((g1, g2));
            engine_end.sweep(Instant::now());
            assert_eq!(stood(engine_end).1, 1);
            assert_eq!(turn_f.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
            let doc_end = engine_end.in_force();
            let room_end = Rooms::room(&*doc_end, "batch", MODEL, FIRST).expect("room_end exists");

            let g_late_end: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_late_end_hook = Arc::clone(&g_late_end);
            let custom_end_hook = Arc::clone(&custom_end);
            let room_end_hook = Arc::clone(&room_end);
            let end_second_ran = Arc::new(AtomicBool::new(false));
            let end_second_hook = Arc::clone(&end_second_ran);
            let end_open_between = Arc::new(AtomicBool::new(true));
            let end_open_hook = Arc::clone(&end_open_between);
            let end_turns_between = Arc::new(AtomicU32::new(u32::MAX));
            let end_turns_hook = Arc::clone(&end_turns_between);

            // Hooks fire in order: 1 `Loaded::holding_limits`, 2 `Loaded::worker_verdicts`, 3
            // `Booking::end` pre-unbook refresh, 4 `Booking::end` post-unbook refresh.
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_in_flight_read(move || {
                            at_the_in_flight_read(move || {
                                let g = Placed::from(Arc::clone(&custom_end_hook)).guard(None);
                                *g_late_end_hook.lock() = Some(g);
                                at_the_unobservable_recheck(move |_| {
                                    end_second_hook.store(true, Ordering::SeqCst);
                                    end_open_hook.store(room_end_hook.open(), Ordering::SeqCst);
                                    end_turns_hook.store(stood(engine_end).1, Ordering::SeqCst);
                                });
                            });
                        });
                    });
                });
            });

            let p_turn = place_end(Some(t_turn))
                .map(Placement::kept)
                .expect("t_turn places at 1/2");
            assert!(
                end_second_ran.load(Ordering::SeqCst),
                "Booking::end post-unbook refresh must run"
            );
            assert_eq!(
                end_turns_between.load(Ordering::SeqCst),
                0,
                "Booking::drop must decrement turns_out before Booking::end's second refresh"
            );
            assert!(
                !end_open_between.load(Ordering::SeqCst),
                "Booking::end unbook hold must keep the latch closed until the second refresh completes"
            );
            assert!(
                !room_end.open(),
                "latch must stay closed at 2/2 (1 unsent booking + 1 late classic guard)"
            );
            assert!(
                matches!(place_end(None), Err(Unplaced::Held(_))),
                "next arrival must be held at 2/2"
            );
            drop(p_turn);
            drop(g_late_end.lock().take());

            // 2) Contained `Worker::load()` panic in `Booking::end`'s post-unbook refresh keeps
            // placement with zero faults; worker reads as full until a healthy sweep retries.
            let load_panic: Arc<parking_lot::Mutex<Option<&'static str>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let fired_tag: Arc<parking_lot::Mutex<Option<&'static str>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let load_panic_cb = Arc::clone(&load_panic);
            let fired_tag_cb = Arc::clone(&fired_tag);
            let _load_hook = on_worker_load(move |_| {
                if let Some(tag) = *load_panic_cb.lock() {
                    *fired_tag_cb.lock() = Some(tag);
                    panic_any(tag);
                }
            });

            let g_hold_keep = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_keep_panic)) = place(None) else {
                panic!("t_keep_panic must queue at 1/1");
            };
            let mut turn_kp = pin!(engine.turn(t_keep_panic));
            assert!(turn_kp.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold_keep);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1);
            assert_eq!(turn_kp.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
            let doc_kp = engine.in_force();
            let room_kp = Rooms::room(&*doc_kp, "batch", MODEL, FIRST).expect("room_kp exists");

            let lp_keep = Arc::clone(&load_panic);
            *fired_tag.lock() = None;
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            *lp_keep.lock() = Some("case-2");
                        });
                    });
                });
            });
            let p_kp = place(Some(t_keep_panic))
                .expect("contained load panic in Booking::end must not fail placement");
            assert_eq!(fired_tag.lock().take(), Some("case-2"));
            assert_eq!(engine.faults(), 0, "contained load panic counts no fault");
            assert_eq!(stood(engine).1, 0, "turn must be released");
            assert!(
                !room_kp.open(),
                "worker reading as full must keep room closed"
            );
            *load_panic.lock() = None;
            drop(p_kp);
            engine.sweep(Instant::now());
            assert!(room_kp.open());
            drop(place(None).expect("next arrival places cleanly once p_kp drops"));

            // 2b) Pre-unbook refresh load panic in `Booking::end` with a late classic guard keeps
            // placement with zero faults; dropping it leaves g_late_pre holding 1/1.
            let g_hold_pre = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_pre_panic)) = place(None) else {
                panic!("t_pre_panic must queue at 1/1");
            };
            let mut turn_pre = pin!(engine.turn(t_pre_panic));
            assert!(turn_pre.as_mut().poll(&mut noop_cx).is_pending());
            drop(g_hold_pre);
            engine.sweep(Instant::now());
            assert_eq!(stood(engine).1, 1);
            assert_eq!(turn_pre.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
            let doc_pre = engine.in_force();
            let room_pre = Rooms::room(&*doc_pre, "batch", MODEL, FIRST).expect("room_pre exists");
            let g_late_pre: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let g_late_pre_hook = Arc::clone(&g_late_pre);
            let custom_pre = Arc::clone(&custom);
            let lp_pre = Arc::clone(&load_panic);
            *fired_tag.lock() = None;
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        let g = Placed::from(Arc::clone(&custom_pre)).guard(None);
                        *g_late_pre_hook.lock() = Some(g);
                        *lp_pre.lock() = Some("case-2b");
                    });
                });
            });
            let p_pre = place(Some(t_pre_panic))
                .expect("contained pre-unbook load panic must not fail placement");
            assert_eq!(fired_tag.lock().take(), Some("case-2b"));
            assert_eq!(engine.faults(), 0);
            assert_eq!(stood(engine).1, 0);
            assert!(!room_pre.open());
            *load_panic.lock() = None;
            drop(p_pre);
            let Err(Unplaced::Held(t_after_pre)) = place(None) else {
                panic!("arrival must be held at 1/1 behind g_late_pre");
            };
            drop(g_late_pre.lock().take());
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_after_pre)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_after_pre)).expect("t_after_pre places once g_late_pre drops"));

            // 2c) Contained `Worker::load()` panic inside `Admitted::record -> Since::picked ->
            // judged()` marks the worker full without failing the placement or counting a fault.
            let doc_rec = engine.in_force();
            let room_rec = Rooms::room(&*doc_rec, "batch", MODEL, FIRST).expect("room_rec exists");
            assert!(room_rec.open());
            let lp_rec = Arc::clone(&load_panic);
            *fired_tag.lock() = None;
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    at_the_in_flight_read(move || {
                        at_the_in_flight_read(move || {
                            *lp_rec.lock() = Some("case-2c");
                        });
                    });
                });
            });
            let p_rec = place(None)
                .expect("contained load panic inside Since::picked must not fail placement");
            assert_eq!(fired_tag.lock().take(), Some("case-2c"));
            assert_eq!(engine.faults(), 0);
            assert!(
                !room_rec.open(),
                "contained load panic in Since::picked must close the room"
            );
            let Err(Unplaced::Held(t_rec_held)) = place(None) else {
                panic!("arrival while p_rec and load panic hold room closed must queue");
            };
            assert_eq!(engine.faults(), 0);
            *load_panic.lock() = None;
            drop(p_rec);
            engine.sweep(Instant::now());
            assert_eq!(
                pin!(engine.turn(t_rec_held)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_rec_held)).expect("queued arrival places once p_rec drops"));
            assert!(room_rec.open());

            drop(_load_hook);

            // 2 / 2b (non-load unwind): direct hook panics in `Booking::end` verify
            // `RollbackBooking`, `Booking::drop`, and `UnbookHoldGuard`.
            {
                let g_h1 = Placed::from(Arc::clone(&custom)).guard(None);
                let Err(Unplaced::Held(t_u1)) = place(None) else {
                    panic!("t_u1 must queue at 1/1");
                };
                let mut turn_u1 = pin!(engine.turn(t_u1));
                assert!(turn_u1.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_h1);
                engine.sweep(Instant::now());
                let doc_u1 = engine.in_force();
                let room_u1 = Rooms::room(&*doc_u1, "batch", MODEL, FIRST).expect("room_u1 exists");
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            at_the_unobservable_recheck(move |_| {
                                panic!("non-load panic in Booking::end post-unbook refresh");
                            });
                        });
                    });
                });
                assert!(place(Some(t_u1)).is_err());
                assert_eq!(stood(engine).1, 0);
                assert!(!room_u1.open());
                drop(place(None).expect("rolled-back booking must not leak 1/1 slot"));
                assert!(room_u1.open());

                let g_h2 = Placed::from(Arc::clone(&custom)).guard(None);
                let Err(Unplaced::Held(t_u2)) = place(None) else {
                    panic!("t_u2 must queue at 1/1");
                };
                let mut turn_u2 = pin!(engine.turn(t_u2));
                assert!(turn_u2.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_h2);
                engine.sweep(Instant::now());
                let doc_u2 = engine.in_force();
                let room_u2 = Rooms::room(&*doc_u2, "batch", MODEL, FIRST).expect("room_u2 exists");
                let g_late_u2: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let g_late_u2_hook = Arc::clone(&g_late_u2);
                let custom_u2 = Arc::clone(&custom);
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            *g_late_u2_hook.lock() =
                                Some(Placed::from(Arc::clone(&custom_u2)).guard(None));
                            panic!("non-load panic in Booking::end pre-unbook refresh");
                        });
                    });
                });
                assert!(place(Some(t_u2)).is_err());
                assert_eq!(stood(engine).1, 0);
                assert!(!room_u2.open() && room_u2.unbooking_closed());
                let Err(Unplaced::Held(t_after_u2)) = place(None) else {
                    panic!("arrival must queue behind g_late_u2");
                };
                drop(g_late_u2.lock().take());
                engine.sweep(Instant::now());
                assert_eq!(
                    pin!(engine.turn(t_after_u2)).poll(&mut noop_cx),
                    Poll::Ready(Turn::Now)
                );
                drop(place(Some(t_after_u2)).expect("t_after_u2 places once g_late_u2 drops"));
            }

            // 3) Warm `cache_aware` ticket with dual token budgets: contained `Worker::load()`
            // panics keep placement and charge with zero faults; non-load unwinds roll both back.
            {
                const BODY_TOKENS: u32 = 4_096;
                const BUDGET_SLACK: f64 = 1_000.0;
                struct WarmEntry<'a>(&'a [u32]);
                impl PromptEntry for WarmEntry<'_> {
                    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
                        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
                    }
                }
                let mut spec_warm = holding(
                    stock("cache_aware"),
                    1,
                    json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                    4,
                );
                spec_warm
                    .admissions
                    .get_mut("batch")
                    .expect("batch admission")
                    .rate_limits = serde_json::from_value(json!([{
                    "by": "admission",
                    "uncached_tokens_per_minute": 20_000,
                    "cached_tokens_per_minute": 12_000,
                    "mode": "enforce"
                }]))
                .expect("valid dual-budget token rate limit");
                let (engine_warm, _tree) = lending(counting_validated(&spec_warm));
                let engine_warm: &'static InProcess = Box::leak(Box::new(engine_warm));
                let raw_warm = pool(1);
                let custom_warm =
                    smg_worker::test_support::without_runtime_state(Arc::clone(&raw_warm[0]));
                let list_warm: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_warm)]);
                let members_warm = PublishedList::new(Arc::clone(&list_warm));
                let prompt_tokens: Vec<u32> = (0..BODY_TOKENS).collect();
                let prompt_entry = WarmEntry(&prompt_tokens);
                let place_warm = |priority: i32, ticket: Option<Ticket>| {
                    engine_warm.place(&PlaceRequest {
                        body_tokens: BODY_TOKENS,
                        prompt: Prompt {
                            tokens: Some(&prompt_tokens),
                            entry: Some(&prompt_entry),
                            ..Prompt::NONE
                        },
                        ..request(
                            priority,
                            0,
                            ticket,
                            WorkerLists::Single(members_warm.lent()),
                        )
                    })
                };
                let spent_inputs = || -> [f64; 2] {
                    let doc = engine_warm.in_force();
                    let adm = doc.spec.engine().admitted().expect("admitted");
                    let lim = &adm.limits_of(0)[0];
                    [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
                        .map(|amt| lim.spent_of(0, amt).expect("budget tracked"))
                };
                let kept_words = || -> usize {
                    let doc = engine_warm.in_force();
                    kept_charged_words(doc.spec.engine().admitted().expect("admitted"))
                };
                let assert_budgets = |expected_uncached: f64, expected_cached: f64, ctx: &str| {
                    let [u, c] = spent_inputs();
                    assert!(
                        (expected_uncached - BUDGET_SLACK..=expected_uncached).contains(&u),
                        "{ctx}: uncached spent {u} not near {expected_uncached}"
                    );
                    assert!(
                        (expected_cached - BUDGET_SLACK..=expected_cached).contains(&c),
                        "{ctx}: cached spent {c} not near {expected_cached}"
                    );
                };

                let mut warm_p = place_warm(0, None).expect("warm placement passes");
                warm_p.sent(Side::Single);
                let mut warm_ok = Outcome::reported(200, TransportClass::Ok);
                warm_ok.tokens_in = BODY_TOKENS;
                warm_ok.tokens_out = 1;
                warm_ok.tokens_cached = 0;
                warm_p.ended(Side::Single, warm_ok);
                drop(warm_p);
                let whole = f64::from(BODY_TOKENS);
                assert_budgets(whole, 0.0, "after warm");

                let load_panic: Arc<parking_lot::Mutex<Option<&'static str>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let fired_tag: Arc<parking_lot::Mutex<Option<&'static str>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let load_panic_cb = Arc::clone(&load_panic);
                let fired_tag_cb = Arc::clone(&fired_tag);
                let _load_hook = on_worker_load(move |_| {
                    if let Some(tag) = *load_panic_cb.lock() {
                        *fired_tag_cb.lock() = Some(tag);
                        panic_any(tag);
                    }
                });

                // (a) Contained load panic in `Booking::end` post-unbook refresh.
                let g_hold_w1 = Placed::from(Arc::clone(&custom_warm)).guard(None);
                let Err(Unplaced::Held(t_w1)) = place_warm(-100, None) else {
                    panic!("warm ticket t_w1 must queue at 1/1");
                };
                assert_budgets(whole, whole, "after queueing warm t_w1");
                let mut turn_w1 = pin!(engine_warm.turn(t_w1));
                assert!(turn_w1.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_hold_w1);
                engine_warm.sweep(Instant::now());
                assert_eq!(stood(engine_warm).1, 1);
                assert_eq!(turn_w1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                let doc_w = engine_warm.in_force();
                let room_w = Rooms::room(&*doc_w, "batch", MODEL, FIRST).expect("room_w exists");

                let lp_w1 = Arc::clone(&load_panic);
                *fired_tag.lock() = None;
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            at_the_unobservable_recheck(move |_| {
                                *lp_w1.lock() = Some("case-3a");
                            });
                        });
                    });
                });
                let p_w1 = place_warm(-100, Some(t_w1))
                    .expect("contained load panic in Booking::end must not fail warm placement");
                assert_eq!(fired_tag.lock().take(), Some("case-3a"));
                assert_eq!(engine_warm.faults(), 0);
                assert_eq!(stood(engine_warm).1, 0);
                assert!(!room_w.open());
                assert_eq!(
                    kept_words(),
                    1,
                    "live warm placement retains its stored charge entry"
                );
                assert_budgets(whole, whole, "warm placement keeps cached estimate");
                *load_panic.lock() = None;
                drop(p_w1);
                engine_warm.sweep(Instant::now());
                assert_eq!(kept_words(), 0);
                assert_budgets(
                    2.0 * whole,
                    0.0,
                    "dropping unsent warm placement untrues cached estimate to uncached",
                );

                // (b) Contained load panic in `Admitted::record_charged -> Since::picked`.
                let g_hold_w2 = Placed::from(Arc::clone(&custom_warm)).guard(None);
                let Err(Unplaced::Held(t_w2)) = place_warm(-100, None) else {
                    panic!("warm ticket t_w2 must queue at 1/1");
                };
                assert_budgets(2.0 * whole, whole, "after queueing warm t_w2");
                let mut turn_w2 = pin!(engine_warm.turn(t_w2));
                assert!(turn_w2.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_hold_w2);
                engine_warm.sweep(Instant::now());
                assert_eq!(stood(engine_warm).1, 1);
                assert_eq!(turn_w2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                let lp_w2 = Arc::clone(&load_panic);
                *fired_tag.lock() = None;
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_in_flight_read(move || {
                            at_the_in_flight_read(move || {
                                *lp_w2.lock() = Some("case-3b");
                            });
                        });
                    });
                });
                let p_w2 = place_warm(-100, Some(t_w2))
                    .expect("contained load panic in record_charged must not fail warm placement");
                assert_eq!(fired_tag.lock().take(), Some("case-3b"));
                assert_eq!(engine_warm.faults(), 0);
                assert_eq!(stood(engine_warm).1, 0);
                assert!(!room_w.open());
                assert_eq!(kept_words(), 1);
                *load_panic.lock() = None;
                drop(p_w2);
                engine_warm.sweep(Instant::now());
                assert_eq!(kept_words(), 0);
                assert_budgets(
                    3.0 * whole,
                    0.0,
                    "dropping unsent warm placement untrues cached estimate to uncached",
                );
                let p_after_warm = engine_warm
                    .place(&request(
                        -100,
                        0,
                        None,
                        WorkerLists::Single(members_warm.lent()),
                    ))
                    .map(Placement::kept)
                    .expect("next arrival places cleanly after warm placements drop");
                drop(p_after_warm);
                assert!(room_w.open());

                drop(_load_hook);

                // (a)/(b) non-load unwind: verify `RollbackBooking`'s `give_up_key` and `untrued`.
                let (engine_wu, _tree_wu) = lending(counting_validated(&spec_warm));
                let engine_wu: &'static InProcess = Box::leak(Box::new(engine_wu));
                let raw_wu = pool(1);
                let custom_wu =
                    smg_worker::test_support::without_runtime_state(Arc::clone(&raw_wu[0]));
                let list_wu: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_wu)]);
                let members_wu = PublishedList::new(Arc::clone(&list_wu));
                let place_wu = |priority: i32, ticket: Option<Ticket>| {
                    engine_wu.place(&PlaceRequest {
                        body_tokens: BODY_TOKENS,
                        prompt: Prompt {
                            tokens: Some(&prompt_tokens),
                            entry: Some(&prompt_entry),
                            ..Prompt::NONE
                        },
                        ..request(priority, 0, ticket, WorkerLists::Single(members_wu.lent()))
                    })
                };
                let assert_wu_budgets = |expected_u: f64, expected_c: f64, ctx: &str| {
                    let doc = engine_wu.in_force();
                    let lim = &doc.spec.engine().admitted().expect("admitted").limits_of(0)[0];
                    let [u, c] = [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
                        .map(|amt| lim.spent_of(0, amt).expect("budget tracked"));
                    assert!(
                        (expected_u - BUDGET_SLACK..=expected_u).contains(&u),
                        "{ctx}: u={u}"
                    );
                    assert!(
                        (expected_c - BUDGET_SLACK..=expected_c).contains(&c),
                        "{ctx}: c={c}"
                    );
                };
                let kept_wu = || {
                    kept_charged_words(engine_wu.in_force().spec.engine().admitted().expect("adm"))
                };
                let mut wp = place_wu(0, None).expect("warm placement passes");
                wp.sent(Side::Single);
                let mut ok = Outcome::reported(200, TransportClass::Ok);
                ok.tokens_in = BODY_TOKENS;
                ok.tokens_out = 1;
                ok.tokens_cached = 0;
                wp.ended(Side::Single, ok);
                drop(wp);

                let g_u1 = Placed::from(Arc::clone(&custom_wu)).guard(None);
                let Err(Unplaced::Held(t_u1)) = place_wu(-100, None) else {
                    panic!("t_u1 must queue at 1/1");
                };
                let mut turn_u1 = pin!(engine_wu.turn(t_u1));
                assert!(turn_u1.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_u1);
                engine_wu.sweep(Instant::now());
                assert_eq!(turn_u1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                let doc_wu = engine_wu.in_force();
                let room_wu = Rooms::room(&*doc_wu, "batch", MODEL, FIRST).expect("room_wu");
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            at_the_unobservable_recheck(move |_| {
                                panic!("non-load panic in Booking::end after warm keep_charged");
                            });
                        });
                    });
                });
                assert!(place_wu(-100, Some(t_u1)).is_err());
                assert_eq!(stood(engine_wu).1, 0);
                assert!(!room_wu.open());
                assert_eq!(kept_wu(), 0, "give_up_key removes stored charge entry");
                assert_wu_budgets(2.0 * whole, 0.0, "Booking::end charge rollback");

                let g_u2 = Placed::from(Arc::clone(&custom_wu)).guard(None);
                let Err(Unplaced::Held(t_u2)) = place_wu(-100, None) else {
                    panic!("t_u2 must queue at 1/1");
                };
                let mut turn_u2 = pin!(engine_wu.turn(t_u2));
                assert!(turn_u2.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_u2);
                engine_wu.sweep(Instant::now());
                assert_eq!(turn_u2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_in_flight_read(move || {
                            at_the_in_flight_read(move || {
                                at_the_in_flight_read(move || {
                                    panic!("non-load panic in record_charged -> Since::picked");
                                });
                            });
                        });
                    });
                });
                assert!(place_wu(-100, Some(t_u2)).is_err());
                assert_eq!(stood(engine_wu), (vec![vec![0.0]], 0));
                assert!(!room_wu.open());
                assert_eq!(kept_wu(), 0);
                assert_wu_budgets(3.0 * whole, 0.0, "unrecorded charge rollback");
                let p_after_wu = engine_wu
                    .place(&request(
                        -100,
                        0,
                        None,
                        WorkerLists::Single(members_wu.lent()),
                    ))
                    .map(Placement::kept)
                    .expect("next arrival places cleanly after rolled-back Since::picked");
                drop(p_after_wu);
                assert!(room_wu.open());
            }

            // 3c) `single_sized`: contained `Worker::load()` panic in `worker_verdicts` keeps
            // granted turn with zero faults; non-load unwinds verify `UntrueOnUnwind`.
            {
                const BODY_TOKENS: u32 = 4_096;
                const BUDGET_SLACK: f64 = 1_000.0;
                struct WarmSizedEntry<'a>(&'a [u32]);
                impl PromptEntry for WarmSizedEntry<'_> {
                    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
                        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
                    }
                }
                let mut spec_sized = holding(
                    stock("cache_aware"),
                    1,
                    json!({
                        "single": [
                            { "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] },
                            { "limit": 100_000, "metrics": [{ "name": "sent.uncached_tokens" }] }
                        ]
                    }),
                    4,
                );
                spec_sized
                    .admissions
                    .get_mut("batch")
                    .expect("batch admission")
                    .rate_limits = serde_json::from_value(json!([{
                    "by": "admission",
                    "uncached_tokens_per_minute": 20_000,
                    "cached_tokens_per_minute": 12_000,
                    "mode": "enforce"
                }]))
                .expect("valid dual-budget token rate limit");
                let (engine_sized, _tree) = lending(counting_validated(&spec_sized));
                let engine_sized: &'static InProcess = Box::leak(Box::new(engine_sized));
                let raw_sized = pool(1);
                let custom_sized =
                    smg_worker::test_support::without_runtime_state(Arc::clone(&raw_sized[0]));
                let list_sized: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_sized)]);
                let members_sized = PublishedList::new(Arc::clone(&list_sized));
                let prompt_tokens: Vec<u32> = (0..BODY_TOKENS).collect();
                let prompt_entry = WarmSizedEntry(&prompt_tokens);
                let place_sized = |priority: i32, ticket: Option<Ticket>| {
                    engine_sized.place(&PlaceRequest {
                        body_tokens: BODY_TOKENS,
                        prompt: Prompt {
                            tokens: Some(&prompt_tokens),
                            entry: Some(&prompt_entry),
                            ..Prompt::NONE
                        },
                        ..request(
                            priority,
                            0,
                            ticket,
                            WorkerLists::Single(members_sized.lent()),
                        )
                    })
                };
                let spent_inputs = || -> [f64; 2] {
                    let doc = engine_sized.in_force();
                    let adm = doc.spec.engine().admitted().expect("admitted");
                    let lim = &adm.limits_of(0)[0];
                    [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
                        .map(|amt| lim.spent_of(0, amt).expect("budget tracked"))
                };
                let assert_budgets = |expected_uncached: f64, expected_cached: f64, ctx: &str| {
                    let [u, c] = spent_inputs();
                    assert!(
                        (expected_uncached - BUDGET_SLACK..=expected_uncached).contains(&u),
                        "{ctx}: uncached spent {u} not near {expected_uncached}"
                    );
                    assert!(
                        (expected_cached - BUDGET_SLACK..=expected_cached).contains(&c),
                        "{ctx}: cached spent {c} not near {expected_cached}"
                    );
                };

                let mut warm_p = place_sized(0, None).expect("warm placement passes");
                warm_p.sent(Side::Single);
                let mut warm_ok = Outcome::reported(200, TransportClass::Ok);
                warm_ok.tokens_in = BODY_TOKENS;
                warm_ok.tokens_out = 1;
                warm_ok.tokens_cached = 0;
                warm_p.ended(Side::Single, warm_ok);
                drop(warm_p);
                let whole = f64::from(BODY_TOKENS);
                assert_budgets(whole, 0.0, "sized after warm");

                let g_hold_s = Placed::from(Arc::clone(&custom_sized)).guard(None);
                let Err(Unplaced::Held(t_sized)) = place_sized(-100, None) else {
                    panic!("warm ticket t_sized must queue at 1/1");
                };
                assert_budgets(whole, whole, "sized after queueing warm t_sized");
                let mut turn_s = pin!(engine_sized.turn(t_sized));
                assert!(turn_s.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_hold_s);
                engine_sized.sweep(Instant::now());
                assert_eq!(stood(engine_sized).1, 1);
                assert_eq!(turn_s.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

                let load_panic: Arc<parking_lot::Mutex<Option<&'static str>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let fired_tag: Arc<parking_lot::Mutex<Option<&'static str>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let load_panic_cb = Arc::clone(&load_panic);
                let fired_tag_cb = Arc::clone(&fired_tag);
                let _load_hook = on_worker_load(move |_| {
                    if let Some(tag) = *load_panic_cb.lock() {
                        *fired_tag_cb.lock() = Some(tag);
                        panic_any(tag);
                    }
                });

                let lp_s = Arc::clone(&load_panic);
                *fired_tag.lock() = None;
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        *lp_s.lock() = Some("case-3c");
                    });
                });
                let Err(Unplaced::Held(t_sized_again)) = place_sized(-100, Some(t_sized)) else {
                    panic!(
                        "contained load panic in worker_verdicts must fail closed and re-hold returning turn"
                    );
                };
                assert_eq!(t_sized_again.id, t_sized.id);
                assert_eq!(fired_tag.lock().take(), Some("case-3c"));
                assert_eq!(engine_sized.faults(), 0);
                assert_eq!(stood(engine_sized).1, 0);
                assert_budgets(whole, whole, "re-held t_sized keeps cached estimate");
                let Err(Unplaced::Held(t_held_s)) = place_sized(-100, None) else {
                    panic!("fresh arrival while load panics must be held as full");
                };
                assert_eq!(engine_sized.faults(), 0);
                *load_panic.lock() = None;
                engine_sized.sweep(Instant::now());
                assert_eq!(
                    pin!(engine_sized.turn(t_sized_again)).poll(&mut noop_cx),
                    Poll::Ready(Turn::Now)
                );
                let mut placed_s = place_sized(-100, Some(t_sized_again))
                    .expect("re-held turn places once healed");
                placed_s.sent(Side::Single);
                let mut ok_s = Outcome::reported(200, TransportClass::Ok);
                ok_s.tokens_in = BODY_TOKENS;
                ok_s.tokens_out = 1;
                ok_s.tokens_cached = 0;
                placed_s.ended(Side::Single, ok_s);
                drop(placed_s);
                assert_budgets(
                    2.0 * whole,
                    whole,
                    "after completion of t_sized once healed while t_held_s waits",
                );
                engine_sized.sweep(Instant::now());
                assert_eq!(
                    pin!(engine_sized.turn(t_held_s)).poll(&mut noop_cx),
                    Poll::Ready(Turn::Now)
                );
                drop(place_sized(-100, Some(t_held_s)).expect("held arrival places next"));
                drop(_load_hook);

                // Non-load unwind twice on one granted ticket verifies `UntrueOnUnwind`.
                let (engine_su, _tree_su) = lending(counting_validated(&spec_sized));
                let engine_su: &'static InProcess = Box::leak(Box::new(engine_su));
                let raw_su = pool(1);
                let custom_su =
                    smg_worker::test_support::without_runtime_state(Arc::clone(&raw_su[0]));
                let list_su: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_su)]);
                let members_su = PublishedList::new(Arc::clone(&list_su));
                let place_su = |priority: i32, ticket: Option<Ticket>| {
                    engine_su.place(&PlaceRequest {
                        body_tokens: BODY_TOKENS,
                        prompt: Prompt {
                            tokens: Some(&prompt_tokens),
                            entry: Some(&prompt_entry),
                            ..Prompt::NONE
                        },
                        ..request(priority, 0, ticket, WorkerLists::Single(members_su.lent()))
                    })
                };
                let assert_su_budgets = |expected_u: f64, expected_c: f64, ctx: &str| {
                    let doc = engine_su.in_force();
                    let lim = &doc.spec.engine().admitted().expect("admitted").limits_of(0)[0];
                    let [u, c] = [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
                        .map(|amt| lim.spent_of(0, amt).expect("budget tracked"));
                    assert!(
                        (expected_u - BUDGET_SLACK..=expected_u).contains(&u),
                        "{ctx}: u={u}"
                    );
                    assert!(
                        (expected_c - BUDGET_SLACK..=expected_c).contains(&c),
                        "{ctx}: c={c}"
                    );
                };
                let mut wp_su = place_su(0, None).expect("warm placement passes");
                wp_su.sent(Side::Single);
                let mut ok_su = Outcome::reported(200, TransportClass::Ok);
                ok_su.tokens_in = BODY_TOKENS;
                ok_su.tokens_out = 1;
                ok_su.tokens_cached = 0;
                wp_su.ended(Side::Single, ok_su);
                drop(wp_su);
                let g_su = Placed::from(Arc::clone(&custom_su)).guard(None);
                let Err(Unplaced::Held(t_su)) = place_su(-100, None) else {
                    panic!("t_su must queue at 1/1");
                };
                let mut turn_su = pin!(engine_su.turn(t_su));
                assert!(turn_su.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_su);
                engine_su.sweep(Instant::now());
                assert_eq!(turn_su.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                for attempt in 1..=2 {
                    let panicked_s = Arc::new(AtomicBool::new(false));
                    let panicked_cb = Arc::clone(&panicked_s);
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            panicked_cb.store(true, Ordering::SeqCst);
                            panic!("non-load panic in single_sized -> worker_verdicts");
                        });
                    });
                    assert!(place_su(-100, Some(t_su)).is_err());
                    assert!(panicked_s.load(Ordering::SeqCst));
                    assert_eq!(stood(engine_su).1, 1);
                    assert_su_budgets(2.0 * whole, 0.0, &format!("attempt {attempt}"));
                }
                let mut final_su = place_su(-100, Some(t_su)).expect("resubmission places cleanly");
                final_su.sent(Side::Single);
                final_su.ended(Side::Single, ok_su);
                drop(final_su);
                assert_eq!(stood(engine_su).1, 0);
                assert_su_budgets(2.0 * whole, 0.0, "after clean resubmission");
            }

            {
                let raw_mix = pool(2);
                let w_obs = Arc::clone(&raw_mix[0]);
                let w_unobs =
                    smg_worker::test_support::without_runtime_state(Arc::clone(&raw_mix[1]));
                let list_mix: Arc<[Arc<dyn Worker>]> =
                    Arc::from([Arc::clone(&w_obs), Arc::clone(&w_unobs)]);
                let members_mix = PublishedList::new(Arc::clone(&list_mix));
                let spec_mix = holding(
                    serde_json::from_value(json!({
                        "apiVersion": "smg.policy/v1",
                        "generation": 1,
                        "profiles": {
                            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
                        },
                        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
                    }))
                    .expect("mixed-pool policy spec"),
                    1,
                    json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                    4,
                );
                let engine_mix = counting_hosted(&spec_mix);
                let place_mix = |ticket: Option<Ticket>| {
                    engine_mix.place(&request(
                        -100,
                        0,
                        ticket,
                        WorkerLists::Single(members_mix.lent()),
                    ))
                };
                drop(place_mix(None).expect("staffs mixed pool"));
                let g_obs = Placed::from(Arc::clone(&w_obs)).guard(None);
                let g_unobs = Placed::from(Arc::clone(&w_unobs)).guard(None);
                let Err(Unplaced::Held(t_mix)) = place_mix(None) else {
                    panic!("t_mix must queue when both A and B are at 1/1");
                };
                let mut turn_mix = pin!(engine_mix.turn(t_mix));
                assert!(turn_mix.as_mut().poll(&mut noop_cx).is_pending());

                drop(g_obs);
                assert_eq!(stood(engine_mix).1, 1);
                assert_eq!(turn_mix.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                let doc_mix = engine_mix.in_force();
                let room_mix =
                    Rooms::room(&*doc_mix, "batch", MODEL, FIRST).expect("room_mix exists");

                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            at_the_unobservable_recheck(move |_| {
                                panic!("simulated unobservable B panic after picking observable A");
                            });
                        });
                    });
                });
                assert!(place_mix(Some(t_mix)).is_err());
                assert_eq!(stood(engine_mix).1, 0);
                assert!(!room_mix.open());

                let placed_on_obs = place_mix(None).expect(
                    "next arrival must rejudge rolled-back observable A and place without sweep",
                );
                assert!(
                    Arc::ptr_eq(&placed_on_obs.worker, &w_obs),
                    "arrival must land on idle observable A while unobservable B holds g_unobs"
                );
                drop((placed_on_obs, g_unobs));
            }
        }

        {
            let raw_p = pool(2);
            let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_p[0]));
            let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_p[1]));
            let list_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
            let members_p = Arc::new(PublishedList::new(Arc::clone(&list_p)));
            let spec_p = putting_out(holding(
                serde_json::from_value(json!({
                    "apiVersion": "smg.policy/v1",
                    "generation": 1,
                    "profiles": {
                        "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
                    },
                    "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
                }))
                .expect("not-overloaded preemption policy spec"),
                1,
                json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                4,
            ));
            let engine_p = counting_hosted(&spec_p);
            let place_p = |priority: i32, ticket: Option<Ticket>| {
                engine_p.place(&request(
                    priority,
                    0,
                    ticket,
                    WorkerLists::Single(members_p.lent()),
                ))
            };
            drop(place_p(-100, None).expect("staffs 2-worker preemption pool"));

            let g0 = Placed::from(Arc::clone(&w0)).guard(None);
            let g1a = Placed::from(Arc::clone(&w1)).guard(None);
            let g1b = Placed::from(Arc::clone(&w1)).guard(None);
            let (victim_res, victim_preempted) = engine_p.preemptible(|| place_p(-100, None));
            let victim_p = victim_res.expect("low-band victim places on W0 at 1/2 -> 2/2");
            assert!(
                Arc::ptr_eq(&victim_p.worker, &w0),
                "not-overloaded must select W0 for the victim"
            );
            let victim_guard = placed_guard(victim_p);
            let victim_preempted = victim_preempted.expect("victim is listed for preemption");
            let mut victim_wait = pin!(victim_preempted.preempted());
            assert!(victim_wait.as_mut().poll(&mut noop_cx).is_pending());

            let Err(Unplaced::Held(t_turn)) = place_p(-100, None) else {
                panic!("t_turn must queue when both workers are at 2/2");
            };
            let mut turn_p = pin!(engine_p.turn(t_turn));
            assert!(turn_p.as_mut().poll(&mut noop_cx).is_pending());
            drop((g1a, g1b));
            engine_p.sweep(Instant::now());
            assert_eq!(stood(engine_p).1, 1);
            assert_eq!(turn_p.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

            let doc_p = engine_p.in_force();
            let room_p = Rooms::room(&*doc_p, "batch", MODEL, FIRST).expect("room_p exists");
            let members_p_hook = Arc::clone(&members_p);
            let room_p_hook = Arc::clone(&room_p);
            let high_ticket: Arc<parking_lot::Mutex<Option<Ticket>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let high_ticket_hook = Arc::clone(&high_ticket);
            let hold_active_observed = Arc::new(AtomicBool::new(false));
            let hold_active_hook = Arc::clone(&hold_active_observed);
            let loads_observed: Arc<parking_lot::Mutex<Option<Vec<Vec<f64>>>>> =
                Arc::new(parking_lot::Mutex::new(None));
            let loads_hook = Arc::clone(&loads_observed);
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            let (loads, turns) = stood(engine_p);
                            *loads_hook.lock() = Some(loads);
                            hold_active_hook
                                .store(!room_p_hook.open() && turns == 0, Ordering::SeqCst);
                            if let Err(Unplaced::Held(t_high)) = engine_p.place(&request(
                                -5,
                                0,
                                None,
                                WorkerLists::Single(members_p_hook.lent()),
                            )) {
                                *high_ticket_hook.lock() = Some(t_high);
                            }
                        });
                    });
                });
            });

            let p_w1 = place_p(-100, Some(t_turn)).expect("t_turn places on W1 at 0/2 -> 1/2");
            assert!(
                Arc::ptr_eq(&p_w1.worker, &w1),
                "not-overloaded must select W1 before booking"
            );
            assert_eq!(
                *loads_observed.lock(),
                Some(vec![vec![2.0, 1.0]]),
                "worker loads inside post-unbook hook must be [2.0, 1.0] so victim on W0 is genuinely reopenable"
            );
            assert!(
                hold_active_observed.load(Ordering::SeqCst),
                "high-band arrival must land while Booking::end unbook hold is active"
            );
            assert!(
                victim_wait.as_mut().poll(&mut noop_cx).is_pending(),
                "temporary unbook hold must NOT evict lower-band victim on W0 while W1 still has room"
            );
            let t_high = high_ticket
                .lock()
                .take()
                .expect("high-band arrival must have queued during the temporary unbook hold");
            assert_eq!(
                pin!(engine_p.turn(t_high)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now),
                "high-band arrival must wake immediately onto W1 once unbook hold releases"
            );
            let p_high =
                place_p(-5, Some(t_high)).expect("high-band arrival places on W1 at 1/2 -> 2/2");
            assert!(Arc::ptr_eq(&p_high.worker, &w1));
            drop((p_high, p_w1, victim_guard, g0));
        }

        {
            {
                let raw_d = pool(2);
                let w_a = Arc::clone(&raw_d[0]);
                let w_b = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_d[1]));
                let list_d: Arc<[Arc<dyn Worker>]> =
                    Arc::from([Arc::clone(&w_a), Arc::clone(&w_b)]);
                let members_d = Arc::new(PublishedList::new(Arc::clone(&list_d)));
                let spec_d = putting_out(holding(
                    serde_json::from_value(json!({
                        "apiVersion": "smg.policy/v1",
                        "generation": 1,
                        "profiles": {
                            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
                        },
                        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
                    }))
                    .expect("deferred preemption policy spec"),
                    1,
                    json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                    4,
                ));
                let engine_d = counting_hosted(&spec_d);
                let place_d = |priority: i32, ticket: Option<Ticket>| {
                    engine_d.place(&request(
                        priority,
                        0,
                        ticket,
                        WorkerLists::Single(members_d.lent()),
                    ))
                };
                drop(place_d(-100, None).expect("staffs deferred preemption pool"));

                let g_b = Placed::from(Arc::clone(&w_b)).guard(None);
                let (vic_res, vic_preempted) = engine_d.preemptible(|| place_d(-100, None));
                let vic_p = vic_res.expect("victim places on A at 0/1 -> 1/1");
                assert!(Arc::ptr_eq(&vic_p.worker, &w_a));
                let vic_guard = placed_guard(vic_p);
                let vic_preempted = vic_preempted.expect("victim is listed");
                let mut vic_wait = pin!(vic_preempted.preempted());
                assert!(vic_wait.as_mut().poll(&mut noop_cx).is_pending());

                let Err(Unplaced::Held(t_b)) = place_d(-100, None) else {
                    panic!("t_b must queue when A and B are both at 1/1");
                };
                let mut turn_b = Box::pin(engine_d.turn(t_b));
                assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_b);
                engine_d.sweep(Instant::now());
                assert_eq!(stood(engine_d).1, 1);

                let (tx_cancel, rx_cancel) = mpsc::channel::<()>();
                let (tx_in_hold, rx_in_hold) = mpsc::channel::<()>();
                let (tx_deferred, rx_deferred) = mpsc::channel::<()>();
                let hit_deferred = Arc::new(AtomicBool::new(false));
                let hit_deferred_hook = Arc::clone(&hit_deferred);
                let g_b_late_slot: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let g_b_late_thread = Arc::clone(&g_b_late_slot);
                let w_b_thread = Arc::clone(&w_b);
                let doc_d = engine_d.in_force();
                let room_d = Rooms::room(&*doc_d, "batch", MODEL, FIRST).expect("room_d exists");
                let room_d_thread = Arc::clone(&room_d);
                let saw_hold_at_second = Arc::new(AtomicBool::new(false));
                let saw_hold_thread = Arc::clone(&saw_hold_at_second);
                let cancel_thread = thread::spawn(move || {
                    rx_cancel.recv().expect("start cancel");
                    at_the_in_flight_read(move || {
                        at_the_in_flight_read(move || {
                            let g = Placed::from(Arc::clone(&w_b_thread)).guard(None);
                            *g_b_late_thread.lock() = Some(g);
                            at_the_unobservable_recheck(move |_| {
                                saw_hold_thread.store(
                                    !room_d_thread.open()
                                        && room_d_thread.unbooking_closed()
                                        && stood(engine_d).1 == 0,
                                    Ordering::SeqCst,
                                );
                                tx_in_hold.send(()).expect("signal in unbook hold");
                                rx_deferred
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("arrival must hit PutOut::Deferred during unbook hold");
                            });
                        });
                    });
                    drop(turn_b);
                });

                at_the_put_out_look(move || {
                    tx_cancel.send(()).expect("trigger cancel");
                    rx_in_hold.recv().expect("wait for unbook hold");
                });
                at_the_seek_deferred(move || {
                    hit_deferred_hook.store(true, Ordering::SeqCst);
                    tx_deferred.send(()).expect("signal PutOut::Deferred");
                });

                let Err(Unplaced::Held(t_high_d)) = place_d(-5, None) else {
                    panic!("high-band arrival must queue when A holds victim and B is taken");
                };
                cancel_thread.join().expect("cancel thread finishes");
                assert!(
                    saw_hold_at_second.load(Ordering::SeqCst),
                    "cancel thread must have paused inside File::left unbook hold"
                );
                assert!(
                    hit_deferred.load(Ordering::SeqCst),
                    "arrival must have executed the PutOut::Deferred branch during the unbook hold"
                );
                assert!(
                    vic_wait.as_mut().poll(&mut noop_cx).is_ready(),
                    "deferred preemption must still evict victim A once File::left post-unbook refresh finishes"
                );
                drop((vic_guard, g_b_late_slot.lock().take()));
                engine_d.give_up(t_high_d, ReleaseReason::ClientGone);
            }

            {
                let raw_b = pool(2);
                let w_a = Arc::clone(&raw_b[0]);
                let w_b = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_b[1]));
                let list_b: Arc<[Arc<dyn Worker>]> =
                    Arc::from([Arc::clone(&w_a), Arc::clone(&w_b)]);
                let members_b = Arc::new(PublishedList::new(Arc::clone(&list_b)));
                let spec_b = putting_out(holding(
                    serde_json::from_value(json!({
                        "apiVersion": "smg.policy/v1",
                        "generation": 1,
                        "profiles": {
                            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
                        },
                        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
                    }))
                    .expect("deferred Booking::end preemption spec"),
                    1,
                    json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                    4,
                ));
                let engine_b = counting_hosted(&spec_b);
                let place_b = |priority: i32, ticket: Option<Ticket>| {
                    engine_b.place(&request(
                        priority,
                        0,
                        ticket,
                        WorkerLists::Single(members_b.lent()),
                    ))
                };
                drop(place_b(-100, None).expect("staffs deferred Booking::end pool"));

                let g_a0 = Placed::from(Arc::clone(&w_a)).guard(None);
                let g_b1 = Placed::from(Arc::clone(&w_b)).guard(None);
                let g_b2 = Placed::from(Arc::clone(&w_b)).guard(None);
                let (vic_res, vic_preempted) = engine_b.preemptible(|| place_b(-100, None));
                let vic_p = vic_res.expect("victim places on A at 1/2 -> 2/2");
                assert!(Arc::ptr_eq(&vic_p.worker, &w_a));
                let vic_guard = placed_guard(vic_p);
                let vic_preempted = vic_preempted.expect("victim is listed");
                let mut vic_wait = pin!(vic_preempted.preempted());
                let (vic_woke, vic_waker) = recording_waker();
                let mut vic_cx = Context::from_waker(&vic_waker);
                assert!(vic_wait.as_mut().poll(&mut vic_cx).is_pending());

                let Err(Unplaced::Held(t_b2)) = place_b(-100, None) else {
                    panic!("t_b2 must queue at [2/2, 2/2]");
                };
                let mut turn_b2 = pin!(engine_b.turn(t_b2));
                assert!(turn_b2.as_mut().poll(&mut noop_cx).is_pending());
                drop((g_b1, g_b2));
                engine_b.sweep(Instant::now());
                assert_eq!(stood(engine_b).1, 1);
                assert_eq!(turn_b2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

                let g_b_fill: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let g_b_fill_hook = Arc::clone(&g_b_fill);
                let w_b_hook = Arc::clone(&w_b);
                let members_b_hook = Arc::clone(&members_b);
                let high_b: Arc<parking_lot::Mutex<Option<Ticket>>> =
                    Arc::new(parking_lot::Mutex::new(None));
                let high_b_hook = Arc::clone(&high_b);
                let evicted_during_hold = Arc::new(AtomicBool::new(true));
                let evicted_during_hold_hook = Arc::clone(&evicted_during_hold);
                let vic_woke_hook = Arc::clone(&vic_woke);
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            at_the_unobservable_recheck(move |_| {
                                let g = Placed::from(Arc::clone(&w_b_hook)).guard(None);
                                *g_b_fill_hook.lock() = Some(g);
                                if let Err(Unplaced::Held(t_high)) = engine_b.place(&request(
                                    -5,
                                    0,
                                    None,
                                    WorkerLists::Single(members_b_hook.lent()),
                                )) {
                                    *high_b_hook.lock() = Some(t_high);
                                }
                                evicted_during_hold_hook.store(
                                    vic_woke_hook.0.load(Ordering::SeqCst),
                                    Ordering::SeqCst,
                                );
                            });
                        });
                    });
                });

                let p_b2 = place_b(-100, Some(t_b2)).expect("t_b2 places on B");
                assert!(Arc::ptr_eq(&p_b2.worker, &w_b));
                assert!(
                    !evicted_during_hold.load(Ordering::SeqCst),
                    "eviction must be deferred while Booking::end unbook hold is active"
                );
                assert!(
                    vic_wait.as_mut().poll(&mut vic_cx).is_ready(),
                    "once Booking::end post-unbook refresh observes B at 2/2, wake_owed must run deferred preemption and evict victim A"
                );
                let t_high_b = high_b.lock().take().expect("high-band ticket queued");
                drop((p_b2, vic_guard, g_a0, g_b_fill.lock().take()));
                engine_b.give_up(t_high_b, ReleaseReason::ClientGone);
            }

            {
                struct DropGuardOnWake {
                    guard: parking_lot::Mutex<Option<WorkerLoadGuard>>,
                    dropped: AtomicBool,
                }
                impl Wake for DropGuardOnWake {
                    fn wake(self: Arc<Self>) {
                        self.wake_by_ref();
                    }
                    fn wake_by_ref(self: &Arc<Self>) {
                        if let Some(g) = self.guard.lock().take() {
                            self.dropped.store(true, Ordering::SeqCst);
                            drop(g);
                        }
                    }
                }

                let raw_c = pool(2);
                let w_a = Arc::clone(&raw_c[0]);
                let w_b = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_c[1]));
                let list_c: Arc<[Arc<dyn Worker>]> =
                    Arc::from([Arc::clone(&w_a), Arc::clone(&w_b)]);
                let members_c = Arc::new(PublishedList::new(Arc::clone(&list_c)));
                let spec_c = putting_out(holding(
                    serde_json::from_value(json!({
                        "apiVersion": "smg.policy/v1",
                        "generation": 1,
                        "profiles": {
                            "p": {
                                "filter": ["healthy", "not-overloaded", "not-tried"],
                                "pick": "random"
                            }
                        },
                        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
                    }))
                    .expect("deferred handed deadlock-freedom policy spec"),
                    1,
                    json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                    4,
                ));
                let engine_c = counting_hosted(&spec_c);
                let place_c = |priority: i32, ticket: Option<Ticket>| {
                    engine_c.place(&request(
                        priority,
                        0,
                        ticket,
                        WorkerLists::Single(members_c.lent()),
                    ))
                };
                drop(place_c(-100, None).expect("staffs deferred handed pool"));

                let g_tmp_b1 = Placed::from(Arc::clone(&w_b)).guard(None);
                let g_tmp_b2 = Placed::from(Arc::clone(&w_b)).guard(None);
                let (batch_res, batch_preempted) = engine_c.preemptible(|| place_c(-100, None));
                let batch_p = batch_res.expect("batch places on w_a at 0/2 -> 1/2");
                assert!(Arc::ptr_eq(&batch_p.worker, &w_a));
                let batch_side = Box::new(batch_p.kept().sides().0);
                let batch_placed = Placed::by_engine(Arc::clone(&w_a), Some(batch_side), None);
                let batch_g1 = batch_placed.guard(None);
                // Retaining `RequestEnd` keeps the lease open so `drop(batch_g1)` cannot end it
                // ahead of `GuardHold::drop -> hand_evicted_room`.
                let end_batch = RequestEnd::of(&batch_g1);
                assert!(
                    !end_batch.is_empty(),
                    "retaining RequestEnd keeps the lease open so GuardHold::drop runs hand_evicted_room directly"
                );
                let batch_g2 = batch_placed.guard(None);
                assert_eq!(w_a.load(), 2);
                let batch_preempted = batch_preempted.expect("batch is listed");
                let mut batch_wait = pin!(batch_preempted.preempted());
                assert!(batch_wait.as_mut().poll(&mut noop_cx).is_pending());

                let Err(Unplaced::Held(t_evict_batch)) = place_c(-5, None) else {
                    panic!("high-band arrival must queue when both workers are at 2/2");
                };
                let Poll::Ready(Unplaced::Held(t_put_back)) =
                    batch_wait.as_mut().poll(&mut noop_cx)
                else {
                    panic!("sole listed 2-guard batch must be evicted and put back");
                };
                engine_c.give_up(t_evict_batch, ReleaseReason::ClientGone);
                engine_c.give_up(t_put_back, ReleaseReason::ClientGone);

                drop(g_tmp_b2);
                let (vic_res, vic_preempted) = engine_c.preemptible(|| place_c(-100, None));
                let vic_p = vic_res.expect("second victim places on w_b at 1/2 -> 2/2");
                assert!(Arc::ptr_eq(&vic_p.worker, &w_b));
                let vic_guard = placed_guard(vic_p);
                let vic_preempted = vic_preempted.expect("second victim is listed");
                let mut vic_wait = pin!(vic_preempted.preempted());
                let g_a_extra = Placed::from(Arc::clone(&w_a)).guard(None);
                assert_eq!(w_a.load(), 3);
                let drop_on_wake = Arc::new(DropGuardOnWake {
                    guard: parking_lot::Mutex::new(Some(batch_g2)),
                    dropped: AtomicBool::new(false),
                });
                let drop_waker = Waker::from(Arc::clone(&drop_on_wake));
                let mut drop_cx = Context::from_waker(&drop_waker);
                assert!(vic_wait.as_mut().poll(&mut drop_cx).is_pending());

                let doc_c = engine_c.in_force();
                let room_c = Rooms::room(&*doc_c, "batch", MODEL, FIRST).expect("room_c exists");
                assert!(room_c.begin_unbook_hold());
                let Err(Unplaced::Held(t_def)) = place_c(-5, None) else {
                    panic!("t_def must queue while both workers are full");
                };
                room_c.end_unbook_hold();
                // Drain the owed wake, so only `GuardHold::drop` can run `t_def`'s eviction.
                let _ = doc_c
                    .spec
                    .engine()
                    .admitted()
                    .expect("admitted exists")
                    .takes_owed();
                let mut turn_def = pin!(engine_c.turn(t_def));
                assert!(turn_def.as_mut().poll(&mut noop_cx).is_pending());

                // `end_batch` rides the thread so a timeout unwind never drops it on a held mutex.
                let (tx_drop_done, rx_drop_done) = mpsc::channel::<RequestEnd>();
                let drop_thread = thread::spawn(move || {
                    drop(batch_g1);
                    let _ = tx_drop_done.send(end_batch);
                });
                let end_batch = rx_drop_done
                    .recv_timeout(Duration::from_secs(5))
                    .expect("dropping batch_g1 must not deadlock on the batch handoff mutex");
                drop_thread.join().expect("drop thread finishes cleanly");
                assert!(
                    drop_on_wake.dropped.load(Ordering::SeqCst),
                    "deferred eviction outside handoff lock must wake the second victim and drop the batch's remaining guard without deadlocking"
                );
                if let Poll::Ready(Unplaced::Held(t_vic_back)) =
                    vic_wait.as_mut().poll(&mut drop_cx)
                {
                    engine_c.give_up(t_vic_back, ReleaseReason::ClientGone);
                } else {
                    panic!("second victim must have been evicted by deferred seek");
                }
                assert_eq!(
                    turn_def.as_mut().poll(&mut noop_cx),
                    Poll::Ready(Turn::Now),
                    "dropping the batch's second guard inside the synchronous waker must hand the room to t_def"
                );
                drop(place_c(-5, Some(t_def)).expect("t_def places once both batch guards drop"));
                drop((end_batch, vic_guard, g_tmp_b1, g_a_extra));
            }
        }

        {
            let spec6d = queued(
                random_spec(
                    1,
                    json!({
                        "single": [{
                            "limit": 4,
                            "metrics": [
                                { "name": "sent.tokens" },
                                { "name": "candidate.in_flight" }
                            ]
                        }]
                    }),
                    4,
                ),
                json!([{
                    "size": 4,
                    "timeout_ms": 1000,
                    "starvation_threshold_ms": 500,
                    "order": "first-fit"
                }]),
            );
            let raw6d = pool(1);
            let custom6d = smg_worker::test_support::without_runtime_state(Arc::clone(&raw6d[0]));
            let list6d: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom6d)]);
            let members6d = PublishedList::new(Arc::clone(&list6d));
            let engine6d = counting_hosted(&spec6d);
            let tok1 = [1u32];
            let tok2 = [1u32, 2u32];
            let place6d = |tokens: &[u32], ticket: Option<Ticket>| {
                engine6d
                    .place(&PlaceRequest {
                        prompt: Prompt {
                            tokens: Some(tokens),
                            ..Prompt::NONE
                        },
                        ..request(-100, 0, ticket, WorkerLists::Single(members6d.lent()))
                    })
                    .map(Placement::kept)
            };
            drop(place6d(&tok1, None).expect("staffs unobservable sized worker"));
            let g1 = Placed::from(Arc::clone(&custom6d)).guard(None);
            let g2 = Placed::from(Arc::clone(&custom6d)).guard(None);
            let g3 = Placed::from(Arc::clone(&custom6d)).guard(None);
            let g4 = Placed::from(Arc::clone(&custom6d)).guard(None);
            let Err(Unplaced::Held(t_small)) = place6d(&tok1, None) else {
                panic!("1-token ticket must wait at 4/4");
            };
            let mut turn_small = pin!(engine6d.turn(t_small));
            let (woke_small, waker_small) = recording_waker();
            let mut cx_small = Context::from_waker(&waker_small);
            assert!(turn_small.as_mut().poll(&mut cx_small).is_pending());

            drop(g4);
            engine6d.sweep(Instant::now());
            woke_small.0.store(false, Ordering::SeqCst);
            assert!(turn_small.as_mut().poll(&mut cx_small).is_pending());

            let doc6d = engine6d.in_force();
            let admitted6d = doc6d.spec.engine().admitted().expect("admitted6d exists");
            let _ = admitted6d.takes_owed();
            let Err(Unplaced::Held(t_steady)) = place6d(&tok2, None) else {
                panic!("2-token steady arrival needs 3 > 1 room and must queue");
            };
            assert!(
                !admitted6d.takes_owed(),
                "unchanged load on sized unobservable pool must not leave an owed wake pass"
            );

            drop(g3);
            let Err(Unplaced::Held(t_big)) = place6d(&tok2, None) else {
                panic!("2-token arrival needs 3 > 2 room and must queue");
            };
            assert!(
                woke_small.0.load(Ordering::SeqCst),
                "sizing-only unobservable recheck must wake waiting first-fit ticket even when newcomer does not fit"
            );
            assert!(
                !admitted6d.takes_owed(),
                "delivered sizing wake must not leave a stale owed wake behind"
            );
            assert_eq!(
                turn_small.as_mut().poll(&mut cx_small),
                Poll::Ready(Turn::Now)
            );
            drop(place6d(&tok1, Some(t_small)).expect("t_small places at 2/4"));
            drop((g1, g2));
            engine6d.sweep(Instant::now());
            assert_eq!(
                pin!(engine6d.turn(t_steady)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place6d(&tok2, Some(t_steady)).expect("t_steady places at 0/4"));
            assert_eq!(
                pin!(engine6d.turn(t_big)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place6d(&tok2, Some(t_big)).expect("t_big places at 0/4"));
        }

        {
            let g_last = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_wait)) = place(None) else {
                panic!("t_wait must queue at 1/1");
            };
            let mut turn_wait = pin!(engine.turn(t_wait));
            let (woke_wait, waker_wait) = recording_waker();
            let mut cx_wait = Context::from_waker(&waker_wait);
            assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());

            drop(g_last);
            assert_eq!(custom.load(), 0);
            let rechecked = Arc::new(AtomicBool::new(false));
            let rechecked_hook = Arc::clone(&rechecked);
            at_the_unobservable_recheck(move |_| {
                rechecked_hook.store(true, Ordering::SeqCst);
            });
            let doc = engine.in_force();
            let looked_up = Rooms::room(&*doc, "batch", MODEL, FIRST);
            let room = looked_up.expect("room lookup must succeed");
            assert!(
                !rechecked.load(Ordering::SeqCst),
                "read-only Rooms::room lookup must not invoke recheck_unobservable_in_flight"
            );
            assert!(
                !room.open(),
                "read-only Rooms::room lookup must not clear the overload mark"
            );
            assert!(
                !woke_wait.0.load(Ordering::SeqCst),
                "read-only Rooms::room lookup must not trigger wake side effects"
            );

            let Err(Unplaced::Held(t_next)) = place(None) else {
                panic!("new arrival must queue behind already-waiting t_wait");
            };
            assert!(
                rechecked.load(Ordering::SeqCst),
                "subsequent placement must be the first caller to invoke recheck_unobservable_in_flight"
            );
            assert!(
                woke_wait.0.load(Ordering::SeqCst),
                "read-only Rooms::room lookup must not consume the clearing transition needed to wake t_wait"
            );
            assert_eq!(
                turn_wait.as_mut().poll(&mut cx_wait),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_wait)).expect("t_wait places"));
            assert_eq!(
                pin!(engine.turn(t_next)).poll(&mut noop_cx),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_next)).expect("t_next places"));
        }
    }
}

#[tokio::test]
async fn completion_wake_does_not_scan_unrelated_unobservable_workers() {
    use std::sync::atomic::AtomicUsize;

    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let members = PublishedList::new(Arc::clone(&list));
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [
                    { "name": "sent.requests" },
                    { "name": "candidate.in_flight", "multiplier": 0.5 }
                ]
            }]
        }),
        4,
    );
    let engine = counting_hosted(&spec);
    let place_on = |worker: &Arc<dyn Worker>, ticket: Option<Ticket>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    let mut p0 = place_on(&w0, None).expect("w0 fits");
    p0.sent(Side::Single);
    let mut p1 = place_on(&w1, None).expect("w1 fits");
    p1.sent(Side::Single);
    let Err(Unplaced::Held(ticket)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("third request must wait while both workers are at 1/1");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let scans = Arc::new(AtomicUsize::new(0));
    let scans_hook = Arc::clone(&scans);
    at_the_unobservable_recheck(move |_| {
        scans_hook.fetch_add(1, Ordering::SeqCst);
    });
    p0.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(woke.0.load(Ordering::SeqCst), "completion must wake ticket");
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert_eq!(
        scans.load(Ordering::SeqCst),
        0,
        "completion wake must not invoke a fleet-wide unobservable worker scan"
    );
    drop((p0, p1, place_on(&w0, Some(ticket)).expect("turn places")));
}

fn two_model_spec(model_a: &str, a_limits: Value, model_b: &str, b_limits: Value) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "admissions": {
            "obs": {
                "load_limits": a_limits,
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            },
            "unobs": {
                "load_limits": b_limits,
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": model_a }, "profile": "p", "admission": "obs" },
            { "match": { "model": model_b }, "profile": "p", "admission": "unobs" }
        ]
    }))
    .expect("two-model policy spec")
}

/// Ending a booked turn on observable model A wakes A's next waiter without setting global
/// `Admitted::owes` or refreshing unrelated unobservable model B.
#[tokio::test]
async fn ending_a_booked_turn_wakes_only_its_own_order_and_skips_unrelated_unobservable_models() {
    let spec = two_model_spec(
        "model-a",
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] }),
        "model-b",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    let engine = counting_hosted(&spec);
    let workers = pool(2);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    let members_a = PublishedList::new(list_a);
    let custom_b = smg_worker::test_support::without_runtime_state(Arc::clone(&workers[1]));
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_b)]);
    let members_b = PublishedList::new(list_b);
    let place_a = |ticket: Option<Ticket>| {
        let req = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        };
        engine.place(&req)
    };
    let place_b = |ticket: Option<Ticket>| {
        let req = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
        };
        engine.place(&req)
    };

    drop(place_b(None).expect("staffs unobservable model-b"));
    let classic_b = Placed::from(Arc::clone(&custom_b)).guard(None);
    let Err(Unplaced::Held(tb)) = place_b(None) else {
        panic!("model-b must hold at 1/1");
    };
    let mut turn_b = pin!(engine.turn(tb));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());

    let p1 = place_a(None).expect("a slot 1");
    let p2 = place_a(None).expect("a slot 2");
    let Err(Unplaced::Held(t1)) = place_a(None) else {
        panic!("a ticket 1");
    };
    let Err(Unplaced::Held(t2)) = place_a(None) else {
        panic!("a ticket 2");
    };
    let mut turn_t1 = pin!(engine.turn(t1));
    let mut turn_t2 = pin!(engine.turn(t2));
    drop(p1);
    drop(p2);
    assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn_t2.as_mut().poll(&mut noop_cx).is_pending());

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(
        !admitted.takes_owed(),
        "no owed wake before ending model-a's turn"
    );
    let rechecks = Arc::new(AtomicU32::new(0));
    let rechecks_hook = Arc::clone(&rechecks);
    at_the_unobservable_recheck(move |_| {
        rechecks_hook.fetch_add(1, Ordering::SeqCst);
    });

    let placed_t1 = place_a(Some(t1)).expect("t1 takes its turn");
    assert_eq!(
        rechecks.load(Ordering::SeqCst),
        0,
        "ending observable model-a's turn must not refresh unrelated unobservable model-b"
    );
    assert_eq!(
        turn_t2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "ending model-a's turn must still wake model-a's next waiting ticket"
    );
    assert!(
        !admitted.takes_owed(),
        "quiet turn release must not set shared Admitted::owes"
    );

    drop(placed_t1);
    drop(place_a(Some(t2)).expect("t2 places"));
    drop(classic_b);
}

/// Ending a turn on unobservable model A refreshes and wakes A while leaving unrelated
/// unobservable model B untouched.
#[tokio::test]
async fn ending_an_unobservable_turn_wakes_only_its_own_order() {
    let spec = two_model_spec(
        "model-a",
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        "model-b",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    let engine = counting_hosted(&spec);
    let workers = pool(2);
    let custom_a = smg_worker::test_support::without_runtime_state(Arc::clone(&workers[0]));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_a)]);
    let members_a = PublishedList::new(list_a);
    let custom_b = smg_worker::test_support::without_runtime_state(Arc::clone(&workers[1]));
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_b)]);
    let members_b = PublishedList::new(list_b);
    let place_a = |ticket: Option<Ticket>| {
        let req = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        };
        engine.place(&req)
    };
    let place_b = |ticket: Option<Ticket>| {
        let req = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
        };
        engine.place(&req)
    };

    drop(place_a(None).expect("staffs model-a"));
    drop(place_b(None).expect("staffs model-b"));
    let classic_b = Placed::from(Arc::clone(&custom_b)).guard(None);
    let Err(Unplaced::Held(tb)) = place_b(None) else {
        panic!("model-b must hold at 1/1");
    };
    let mut turn_b = pin!(engine.turn(tb));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());

    let g1 = Placed::from(Arc::clone(&custom_a)).guard(None);
    let g2 = Placed::from(Arc::clone(&custom_a)).guard(None);
    let Err(Unplaced::Held(t1)) = place_a(None) else {
        panic!("a ticket 1");
    };
    let Err(Unplaced::Held(t2)) = place_a(None) else {
        panic!("a ticket 2");
    };
    let mut turn_t1 = pin!(engine.turn(t1));
    let mut turn_t2 = pin!(engine.turn(t2));
    drop(g1);
    drop(g2);
    engine.sweep(Instant::now());
    assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn_t2.as_mut().poll(&mut noop_cx).is_pending());

    // Drop model-b's guard without sweeping: only a refresh of model-b can wake tb.
    drop(classic_b);
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(
        !admitted.takes_owed(),
        "no owed wake before ending unobservable model-a's turn"
    );
    let placed_t1 = place_a(Some(t1)).expect("t1 places at 1/2");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");
    assert!(
        !room_a.unbooking_closed(),
        "unbook hold must clear after model-a's turn ends"
    );
    assert_eq!(
        turn_t2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "ending unobservable model-a's turn must wake model-a's next waiter"
    );
    assert!(
        turn_b.as_mut().poll(&mut noop_cx).is_pending(),
        "ending model-a's turn must not refresh or wake unrelated model-b"
    );
    assert!(
        !admitted.takes_owed(),
        "ending unobservable model-a's turn must not set shared Admitted::owes"
    );

    drop(placed_t1);
    drop(place_a(Some(t2)).expect("t2 places"));
    engine.sweep(Instant::now());
    assert_eq!(turn_b.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    drop(place_b(Some(tb)).expect("tb places after sweep"));
}

/// A classic guard acquired after `Booking::end`'s refresh and before `Tickets::wake_one` locks
/// the file must be observed under the lock so `file.wake` does not grant a turn past capacity.
#[tokio::test]
async fn wake_one_refreshes_unobservable_room_under_ticket_lock() {
    use crate::engine::in_process::tickets::tests::at_the_wake_one;

    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        8,
    );
    let engine = counting_hosted(&spec);
    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom)]);
    let members = PublishedList::new(list);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs unobservable worker"));
    let g1 = Placed::from(Arc::clone(&custom)).guard(None);
    let g2 = Placed::from(Arc::clone(&custom)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("ticket 1 must hold at 2/2");
    };
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("ticket 2 must hold at 2/2");
    };
    let mut turn_t1 = pin!(engine.turn(t1));
    let mut turn_t2 = pin!(engine.turn(t2));
    let mut noop_cx = Context::from_waker(Waker::noop());
    drop(g1);
    drop(g2);
    engine.sweep(Instant::now());
    assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn_t2.as_mut().poll(&mut noop_cx).is_pending());

    let g_race: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let g_race_hook = Arc::clone(&g_race);
    let custom_hook = Arc::clone(&custom);
    at_the_wake_one(move || {
        let g = Placed::from(Arc::clone(&custom_hook)).guard(None);
        *g_race_hook.lock() = Some(g);
    });

    let placed_t1 = place(Some(t1)).expect("t1 places at 1/2");
    assert!(
        g_race.lock().is_some(),
        "classic guard must be acquired at Tickets::wake_one entry before locking file"
    );
    assert!(
        turn_t2.as_mut().poll(&mut noop_cx).is_pending(),
        "wake_one must refresh unobservable room under the lock and not wake t2 at 2/2"
    );

    drop(g_race.lock().take());
    engine.sweep(Instant::now());
    assert_eq!(turn_t2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    drop(placed_t1);
    drop(place(Some(t2)).expect("t2 places once load drops"));
}

/// If another wake drains the order's last waiter between `has_waiters()` and acquiring the ticket
/// lock, `wake_one` must skip refreshing the unobservable room even while the turned ticket is
/// still in `file.tickets`.
#[tokio::test]
async fn wake_one_skips_unobservable_refresh_when_last_waiter_leaves_before_lock() {
    use crate::engine::in_process::tickets::tests::at_the_wake_one;

    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        8,
    );
    let engine = counting_hosted(&spec);
    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom)]);
    let members = PublishedList::new(list);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs unobservable worker"));
    let g1 = Placed::from(Arc::clone(&custom)).guard(None);
    let g2 = Placed::from(Arc::clone(&custom)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("ticket 1 must hold at 2/2");
    };
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("ticket 2 must hold at 2/2");
    };
    let mut turn_t1 = pin!(engine.turn(t1));
    let mut turn_t2 = pin!(engine.turn(t2));
    let mut noop_cx = Context::from_waker(Waker::noop());
    drop(g1);
    drop(g2);
    engine.sweep(Instant::now());
    assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn_t2.as_mut().poll(&mut noop_cx).is_pending());

    let rechecks = Arc::new(AtomicU32::new(0));
    let rechecks_hook = Arc::clone(&rechecks);
    at_the_wake_one(move || {
        // Grant t2 on another path before wake_one locks file: order is empty, t2 stays in file.
        engine.sweep(Instant::now());
        at_the_unobservable_recheck(move |_| {
            rechecks_hook.fetch_add(1, Ordering::SeqCst);
        });
    });

    let placed_t1 = place(Some(t1)).expect("t1 places at 1/2");
    assert_eq!(
        turn_t2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "sweep must have drained t2 from the order before wake_one locked file"
    );
    assert_eq!(
        rechecks.load(Ordering::SeqCst),
        0,
        "wake_one must not refresh an unobservable room after its order emptied"
    );

    drop(placed_t1);
    drop(place(Some(t2)).expect("t2 places"));
}

/// When `wake_one` finds an empty order under the lock, it clears any stale `WAITS` bit without
/// refreshing the unobservable room.
#[tokio::test]
async fn wake_one_clears_stale_waits_on_empty_order_without_refreshing() {
    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        8,
    );
    let engine = counting_hosted(&spec);
    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom)]);
    let members = PublishedList::new(list);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs unobservable worker"));
    let g1 = Placed::from(Arc::clone(&custom)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("ticket must hold at 1/1");
    };
    let mut turn_t1 = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    drop(g1);
    engine.sweep(Instant::now());
    assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
    let rechecks = Arc::new(AtomicU32::new(0));
    let rechecks_hook = Arc::clone(&rechecks);
    at_the_unobservable_recheck(move |_| {
        rechecks_hook.fetch_add(1, Ordering::SeqCst);
    });

    // Stale WAITS while turned t1 is still in file.tickets and the order is empty.
    room.waits(true);
    assert!(room.has_waiters());
    engine
        .tickets
        .wake_one((&room, MODEL), &*doc, Instant::now());
    assert!(
        !room.has_waiters(),
        "wake_one must clear a stale WAITS flag when the order is empty"
    );
    assert_eq!(rechecks.load(Ordering::SeqCst), 0);

    // Also clear stale WAITS when file.tickets itself is empty.
    drop(place(Some(t1)).expect("t1 places"));
    rechecks.store(0, Ordering::SeqCst);
    let rechecks_hook = Arc::clone(&rechecks);
    at_the_unobservable_recheck(move |_| {
        rechecks_hook.fetch_add(1, Ordering::SeqCst);
    });
    room.waits(true);
    assert!(room.has_waiters());
    engine
        .tickets
        .wake_one((&room, MODEL), &*doc, Instant::now());
    assert!(
        !room.has_waiters(),
        "wake_one must clear a stale WAITS flag when file.tickets is empty"
    );
    assert_eq!(rechecks.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn completion_does_not_grant_starved_first_fit_ticket_while_worker_load_panicked() {
    use std::sync::atomic::AtomicUsize;

    use crate::engine::in_process::hold::{step, Step};

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "random" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [
                            { "name": "sent.tokens", "multiplier": 1.0 },
                            { "name": "candidate.in_flight", "multiplier": 25.0 }
                        ]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 4,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 100,
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("valid mixed first-fit spec");
    let engine = counting_hosted(&spec);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens40: Vec<u32> = (0..40).collect();
    let tokens20: Vec<u32> = (0..20).collect();
    let place = |tokens: &[u32], ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };

    let mut p1 = place(&tokens40, None).expect("40 tokens fit");
    let g1 = p1.guard(None);
    let rx = place(&tokens40, None).expect("transient booking crosses 100/100");
    let start = tokio::time::Instant::now().into_std();
    let doc = engine.in_force();
    let room = doc.room("batch", MODEL, FIRST).expect("admission room");
    let facts = RequestFacts {
        model: MODEL,
        priority: -100,
        prompt_tokens: 20,
        ..RequestFacts::default()
    };
    let Step::Answer(Decision::Queue(q1)) = step(
        engine.under(&doc),
        &room,
        &facts,
        FIRST,
        None,
        None,
        start,
        true,
    ) else {
        panic!("20-token ticket (cost 45) must queue at 130/100");
    };
    let t = Ticket {
        id: q1.ticket,
        max_wait_micros: q1.max_wait_micros,
    };
    let mut turn = pin!(engine.turn(t));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(rx);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let armed = Arc::new(AtomicBool::new(true));
    let panicked = Arc::new(AtomicUsize::new(0));
    let armed_hook = Arc::clone(&armed);
    let panicked_hook = Arc::clone(&panicked);
    let _guard = on_worker_load(move |_| {
        if armed_hook.load(Ordering::SeqCst) {
            panicked_hook.fetch_add(1, Ordering::SeqCst);
            panic_any("worker load panics during sizing");
        }
    });
    let Step::Answer(Decision::Queue(q2)) = step(
        engine.under(&doc),
        &room,
        &facts,
        FIRST,
        None,
        None,
        start,
        true,
    ) else {
        panic!("sizing panic must hold arrival");
    };
    assert_eq!(panicked.load(Ordering::SeqCst), 1, "sizing read must panic");
    engine.tickets.give_up(q2.ticket, &*doc, start);
    assert!(
        turn.as_mut().poll(&mut cx).is_pending(),
        "cancelling t2 at the fixed instant must not grant t early"
    );

    tokio::time::advance(Duration::from_millis(200)).await;
    woke.0.store(false, Ordering::SeqCst);

    p1.ended(
        Side::Single,
        Outcome {
            side: Side::Single,
            served: WorkerId(0),
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            duration_micros: 0,
            tokens_in: 40,
            tokens_out: 0,
            tokens_cached: 0,
        },
    );
    assert!(
        !woke.0.load(Ordering::SeqCst),
        "completion must not wake starved ticket while worker load is panicked"
    );
    assert!(
        turn.as_mut().poll(&mut cx).is_pending(),
        "starved first-fit ticket must stay pending until a healthy restate"
    );

    armed.store(false, Ordering::SeqCst);
    engine.sweep(tokio::time::Instant::now().into_std());
    assert!(woke.0.load(Ordering::SeqCst), "healthy restate must wake t");
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop((
        place(&tokens20, Some(t)).expect("t places after healthy restate"),
        g1,
        p1,
    ));
}

fn watch_unobservable_rechecks(
    engine: &'static InProcess,
    active: Arc<AtomicBool>,
    calls: Arc<AtomicU32>,
    saw_file_locked: Arc<AtomicBool>,
) {
    at_the_unobservable_recheck(move |_| {
        if active.load(Ordering::SeqCst) {
            calls.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                saw_file_locked.store(true, Ordering::SeqCst);
            }
            watch_unobservable_rechecks(engine, active, calls, saw_file_locked);
        }
    });
}

#[tokio::test]
async fn unobservable_recheck_runs_without_holding_ticket_file_lock() {
    use crate::{
        engine::{
            framework::admission::{put_out::Carried, Part},
            in_process::tickets::{Back, PutBack},
        },
        tracking::lease::DISPATCH_TTL,
    };

    let mut noop_cx = Context::from_waker(Waker::noop());
    let spec = two_model_spec(
        "model-a",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] }),
        "model-b",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    let engine = counting_hosted(&spec);
    let raw = pool(2);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&raw[0])]);
    let members_a = Arc::new(PublishedList::new(list_a));
    let custom_b = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_b)]);
    let members_b = Arc::new(PublishedList::new(list_b));
    let place_a = |ticket: Option<Ticket>| {
        let req = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        };
        engine.place(&req)
    };
    let place_b = |ticket: Option<Ticket>| {
        let req = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
        };
        engine.place(&req)
    };

    drop(place_a(None).expect("staffs model-a"));
    drop(place_b(None).expect("staffs model-b"));
    let doc = engine.in_force();
    let room_b = Rooms::room(&*doc, "unobs", "model-b", FIRST).expect("room-b");

    let run_watched = |step: &dyn Fn()| -> (u32, bool) {
        let active = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicU32::new(0));
        let saw_locked = Arc::new(AtomicBool::new(false));
        watch_unobservable_rechecks(
            engine,
            Arc::clone(&active),
            Arc::clone(&calls),
            Arc::clone(&saw_locked),
        );
        step();
        active.store(false, Ordering::SeqCst);
        at_the_unobservable_recheck(|_| {});
        (
            calls.load(Ordering::SeqCst),
            saw_locked.load(Ordering::SeqCst),
        )
    };

    // (a) File::left via give_up on booked turn + late classic guard keeps latch closed.
    {
        let g = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(t)) = place_b(None) else {
            panic!("model-b ticket must hold at 1/1");
        };
        let mut turn = Box::pin(engine.turn(t));
        assert!(turn.as_mut().poll(&mut noop_cx).is_pending());
        drop(g);
        engine.sweep(Instant::now());
        let g_block = Placed::from(Arc::clone(&custom_b)).guard(None);
        let (calls, saw_locked) = run_watched(&|| {
            engine.give_up(t, ReleaseReason::ClientGone);
        });
        assert!(
            calls >= 2,
            "give_up on booked turn must run pre and post refresh"
        );
        assert!(
            !saw_locked,
            "give_up must not hold Tickets::file during unobservable recheck"
        );
        assert!(
            !room_b.open(),
            "late classic guard must keep unbook latch closed"
        );
        assert!(
            !room_b.unbooking_closed(),
            "unbook hold must finish cleanly"
        );
        drop(turn);
        drop(g_block);
        engine.sweep(Instant::now());
    }

    // Concurrent progress: unrelated model-a admits and queues while model-b holds `Admitted::kept`
    // inside `Worker::load()` during post-unbook refresh (off `Tickets::file`).
    {
        let g = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(t)) = place_b(None) else {
            panic!("t must hold at 1/1");
        };
        let mut turn = Box::pin(engine.turn(t));
        assert!(turn.as_mut().poll(&mut noop_cx).is_pending());
        drop(g);
        engine.sweep(Instant::now());

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let room_b_ref = Arc::clone(&room_b);
        let saw_hold = Arc::new(AtomicBool::new(false));
        let saw_hold_cb = Arc::clone(&saw_hold);
        let paused = Arc::new(AtomicBool::new(false));
        let paused_cb = Arc::clone(&paused);
        let cancel_thread = thread::spawn(move || {
            let _hook = on_worker_load(move |_| {
                if room_b_ref.unbooking_closed() && !paused_cb.swap(true, Ordering::SeqCst) {
                    saw_hold_cb.store(!room_b_ref.open(), Ordering::SeqCst);
                    let _ = entered_tx.send(());
                    // No limit: the engine catches a panic here, and would let `kept` go.
                    release_rx
                        .recv()
                        .expect("main releases post-unbook Worker::load");
                }
            });
            drop(turn);
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("cancel thread enters post-unbook Worker::load under kept lock");
        let members_a_ref = Arc::clone(&members_a);
        let (progress_tx, progress_rx) = mpsc::channel();
        let progress_thread = thread::spawn(move || {
            let req = || PlaceRequest {
                priority: -100,
                ticket: None,
                ..PlaceRequest::of("model-a", WorkerLists::Single(members_a_ref.lent()))
            };
            let p_a = engine.place(&req()).expect("model-a places");
            let Err(Unplaced::Held(t_a)) = engine.place(&req()) else {
                panic!("model-a ticket must queue without blocking on model-b Worker::load");
            };
            let _ = progress_tx.send(t_a);
            drop(p_a);
        });
        let t_a = progress_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("model-a admit and queue must progress while model-b holds kept");
        release_tx.send(()).expect("model-b still holds kept");
        cancel_thread.join().expect("cancel thread joins");
        progress_thread.join().expect("progress thread joins");
        engine.give_up(t_a, ReleaseReason::ClientGone);
        assert!(
            saw_hold.load(Ordering::SeqCst),
            "unbook hold must stay closed while unlocked"
        );
    }

    // (b) File::left via waited.
    {
        let g = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(t)) = place_b(None) else {
            panic!("t must hold at 1/1");
        };
        drop(g);
        let (calls, saw_locked) = run_watched(&|| {
            assert!(matches!(
                engine.tickets.waited(t.id, &*doc, Instant::now()),
                Waited::Hint(_)
            ));
        });
        assert!(calls >= 1, "waited must refresh unobservable room");
        assert!(
            !saw_locked,
            "waited must not hold Tickets::file during unobservable recheck"
        );
    }

    // (c) File::left via sweep (abandoned booked turn + waiting order wake_all).
    {
        let g = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(t1)) = place_b(None) else {
            panic!("t1 must hold");
        };
        let Err(Unplaced::Held(t2)) = place_b(None) else {
            panic!("t2 must hold");
        };
        let mut turn2 = pin!(engine.turn(t2));
        assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
        drop(g);
        let t0 = Instant::now();
        engine.tickets.sweep(&*doc, t0);
        let (calls, saw_locked) = run_watched(&|| {
            engine.tickets.sweep(&*doc, t0 + DISPATCH_TTL);
        });
        assert!(
            calls >= 2,
            "sweep must refresh unobservable room on leave and wake_all"
        );
        assert!(
            !saw_locked,
            "sweep must not hold Tickets::file during unobservable recheck"
        );
        assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        engine.give_up(t1, ReleaseReason::ClientGone);
        drop(place_b(Some(t2)).expect("t2 places"));
    }

    // (d) File::left via non-own returning ticket in admit and via let_go.
    {
        let g = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(t_b)) = place_b(None) else {
            panic!("t_b must hold");
        };
        drop(g);
        engine.sweep(Instant::now());
        let (calls, saw_locked) = run_watched(&|| {
            drop(place_a(Some(t_b)).expect("non-own ticket leaves model-b and admits on model-a"));
        });
        assert_eq!(
            calls, 0,
            "non-own returning turn in admit must defer old-room unobservable refresh off request path"
        );
        assert!(!saw_locked);
        let (wake_calls, wake_saw_locked) = run_watched(&|| {
            engine.wake_tickets(Instant::now());
        });
        assert!(
            wake_calls >= 1,
            "deferred wake must refresh old unobservable room"
        );
        assert!(
            !wake_saw_locked,
            "deferred wake must not hold Tickets::file during unobservable recheck"
        );

        let g2 = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(t_lg)) = place_b(None) else {
            panic!("t_lg must hold");
        };
        drop(g2);
        engine.sweep(Instant::now());
        let (calls, saw_locked) = run_watched(&|| {
            assert!(engine
                .tickets
                .let_go(GatewayId::LOCAL, &*doc, Instant::now()));
        });
        assert!(calls >= 2, "let_go must refresh unobservable room");
        assert!(
            !saw_locked,
            "let_go must not hold Tickets::file during unobservable recheck"
        );
        let _ = t_lg;
    }

    // (e) Tickets::wake_one and Tickets::reported.
    {
        let spec2 = random_spec(
            1,
            json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            8,
        );
        let engine2 = counting_hosted(&spec2);
        let raw2 = pool(1);
        let custom2 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw2[0]));
        let members2 = PublishedList::new(Arc::from([Arc::clone(&custom2)]));
        let place2 = |ticket: Option<Ticket>| {
            engine2.place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members2.lent()),
            ))
        };
        drop(place2(None).expect("staffs engine2"));
        let g1 = Placed::from(Arc::clone(&custom2)).guard(None);
        let g2 = Placed::from(Arc::clone(&custom2)).guard(None);
        let Err(Unplaced::Held(t1)) = place2(None) else {
            panic!("t1 holds");
        };
        let Err(Unplaced::Held(t2)) = place2(None) else {
            panic!("t2 holds");
        };
        let mut turn1 = pin!(engine2.turn(t1));
        let mut turn2 = pin!(engine2.turn(t2));
        drop((g1, g2));
        let doc2 = engine2.in_force();

        let active = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicU32::new(0));
        let saw_locked = Arc::new(AtomicBool::new(false));
        watch_unobservable_rechecks(
            engine2,
            Arc::clone(&active),
            Arc::clone(&calls),
            Arc::clone(&saw_locked),
        );
        engine2.tickets.reported(&*doc2, Instant::now());
        active.store(false, Ordering::SeqCst);
        at_the_unobservable_recheck(|_| {});
        assert!(calls.load(Ordering::SeqCst) >= 1, "reported must refresh");
        assert!(
            !saw_locked.load(Ordering::SeqCst),
            "reported must not hold Tickets::file"
        );
        assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

        let active = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicU32::new(0));
        let saw_locked = Arc::new(AtomicBool::new(false));
        watch_unobservable_rechecks(
            engine2,
            Arc::clone(&active),
            Arc::clone(&calls),
            Arc::clone(&saw_locked),
        );
        let p1 = place2(Some(t1)).expect("t1 places and triggers wake_one");
        active.store(false, Ordering::SeqCst);
        at_the_unobservable_recheck(|_| {});
        assert!(calls.load(Ordering::SeqCst) >= 1, "wake_one must refresh");
        assert!(
            !saw_locked.load(Ordering::SeqCst),
            "wake_one must not hold Tickets::file"
        );
        assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        drop((p1, place2(Some(t2)).expect("t2 places")));
    }

    // (f) Tickets::handed and Tickets::filed_back (Some(lent) and None booked-turn arms).
    {
        let raw_p = pool(1);
        let w_p = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_p[0]));
        let members_p = PublishedList::new(Arc::from([Arc::clone(&w_p)]));
        let spec_p = putting_out(holding(
            serde_json::from_value(json!({
                "apiVersion": "smg.policy/v1",
                "generation": 1,
                "profiles": {
                    "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
                },
                "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
            }))
            .expect("preemption policy spec"),
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            4,
        ));
        let engine_p = counting_hosted(&spec_p);
        let place_p = |priority: i32, ticket: Option<Ticket>| {
            engine_p.place(&request(
                priority,
                0,
                ticket,
                WorkerLists::Single(members_p.lent()),
            ))
        };
        drop(place_p(-100, None).expect("staffs preemption worker"));
        let (vic_res, vic_preempted) = engine_p.preemptible(|| place_p(-100, None));
        let vic_guard = placed_guard(vic_res.expect("victim places at 0/1 -> 1/1"));
        let vic_preempted = vic_preempted.expect("victim is listed");
        let mut vic_wait = pin!(vic_preempted.preempted());
        assert!(vic_wait.as_mut().poll(&mut noop_cx).is_pending());

        let Err(Unplaced::Held(t_high)) = place_p(-5, None) else {
            panic!("high-band arrival must evict victim and queue");
        };
        let mut turn_high = pin!(engine_p.turn(t_high));
        assert!(turn_high.as_mut().poll(&mut noop_cx).is_pending());

        // Polling vic_wait invokes put_back -> Tickets::filed_back(Some(lent)).
        let active = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicU32::new(0));
        let saw_locked = Arc::new(AtomicBool::new(false));
        watch_unobservable_rechecks(
            engine_p,
            Arc::clone(&active),
            Arc::clone(&calls),
            Arc::clone(&saw_locked),
        );
        let Poll::Ready(Unplaced::Held(t_back)) = vic_wait.as_mut().poll(&mut noop_cx) else {
            panic!("victim must be put back");
        };
        active.store(false, Ordering::SeqCst);
        at_the_unobservable_recheck(|_| {});
        assert!(
            calls.load(Ordering::SeqCst) >= 1,
            "filed_back(Some) must refresh"
        );
        assert!(
            !saw_locked.load(Ordering::SeqCst),
            "filed_back(Some) must not hold Tickets::file during unobservable recheck"
        );

        // Dropping vic_guard invokes hand_evicted_room -> Tickets::handed.
        let active = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicU32::new(0));
        let saw_locked = Arc::new(AtomicBool::new(false));
        watch_unobservable_rechecks(
            engine_p,
            Arc::clone(&active),
            Arc::clone(&calls),
            Arc::clone(&saw_locked),
        );
        drop(vic_guard);
        active.store(false, Ordering::SeqCst);
        at_the_unobservable_recheck(|_| {});
        assert!(calls.load(Ordering::SeqCst) >= 1, "handed must refresh");
        assert!(
            !saw_locked.load(Ordering::SeqCst),
            "handed must not hold Tickets::file during unobservable recheck"
        );
        assert_eq!(
            turn_high.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now)
        );
        drop(place_p(-5, Some(t_high)).expect("t_high places"));
        engine_p.give_up(t_back, ReleaseReason::ClientGone);

        // Direct Tickets::filed_back(None) on a booked turn with a late classic guard.
        let doc_p = engine_p.in_force();
        let room_p = Rooms::room(&*doc_p, "batch", MODEL, FIRST).expect("room_p");
        let back = |lent| PutBack {
            room: &room_p,
            lent,
            model: MODEL,
            band: -100,
            part: Part::default(),
            pools: FIRST,
            carried: Carried::default(),
        };
        let now = Instant::now();
        let Back::Filed { id: back_id, .. } =
            engine_p
                .tickets
                .put_back(&back(Some(&*room_p)), &*doc_p, now)
        else {
            panic!("put_back must file");
        };
        assert_eq!(stood(engine_p).1, 1, "put_back must hold booked turn");
        let g_late = Placed::from(Arc::clone(&w_p)).guard(None);
        let active = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicU32::new(0));
        let saw_locked = Arc::new(AtomicBool::new(false));
        watch_unobservable_rechecks(
            engine_p,
            Arc::clone(&active),
            Arc::clone(&calls),
            Arc::clone(&saw_locked),
        );
        engine_p
            .tickets
            .filed_back(back_id, &back(None), &*doc_p, now);
        active.store(false, Ordering::SeqCst);
        at_the_unobservable_recheck(|_| {});
        assert!(
            calls.load(Ordering::SeqCst) >= 2,
            "filed_back(None) must run pre and post refresh"
        );
        assert!(
            !saw_locked.load(Ordering::SeqCst),
            "filed_back(None) must not hold Tickets::file during unobservable recheck"
        );
        assert_eq!(
            stood(engine_p).1,
            0,
            "filed_back(None) must release booked turn"
        );
        assert!(
            !room_p.open(),
            "late classic guard must keep latch closed across filed_back(None)"
        );
        drop(g_late);
        engine_p.give_up(
            Ticket {
                id: back_id,
                max_wait_micros: 0,
            },
            ReleaseReason::ClientGone,
        );
    }
}

#[tokio::test]
async fn recheck_unobservable_in_flight_skips_unrelated_models_and_duplicate_ranks() {
    use std::sync::atomic::AtomicUsize;

    let spec = two_model_spec(
        "model-a",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        "model-b",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    let engine = counting_hosted(&spec);

    let mut multi_spec = WorkerSpec::new("http://127.0.0.1:9900");
    multi_spec.worker_type = WorkerType::Regular;
    multi_spec.connection_mode = ConnectionMode::Http;
    multi_spec.models = vec![ModelCard::new("model-a")].into();
    multi_spec.dp_size = Some(4);
    let multi_raw = Arc::new(
        <BasicWorkerBuilder>::from_spec(multi_spec)
            .health_config(no_health_check())
            .build(),
    );
    multi_raw.set_status(WorkerStatus::Ready);
    let multi_unobs = smg_worker::test_support::without_runtime_state(multi_raw as Arc<dyn Worker>);
    let obs_a = ready_worker("http://127.0.0.1:9901", "model-a");
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&multi_unobs), Arc::clone(&obs_a)]);
    let members_a = PublishedList::new(list_a);

    let mut workers_b: Vec<Arc<dyn Worker>> = (0..32)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 10_000 + i), "model-b"))
        .collect();
    let unobs_b = smg_worker::test_support::without_runtime_state(ready_worker(
        "http://127.0.0.1:10099",
        "model-b",
    ));
    workers_b.push(unobs_b);
    let members_b = PublishedList::new(Arc::from(workers_b));

    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
            })
            .expect("staffs model-a"),
    );
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
            })
            .expect("staffs model-b"),
    );

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    let a_unobs_reads = Arc::new(AtomicUsize::new(0));
    let a_obs_reads = Arc::new(AtomicUsize::new(0));
    let b_reads = Arc::new(AtomicUsize::new(0));
    let a_unobs_cb = Arc::clone(&a_unobs_reads);
    let a_obs_cb = Arc::clone(&a_obs_reads);
    let b_cb = Arc::clone(&b_reads);
    let _hook = on_worker_load(move |w| match w.url() {
        "http://127.0.0.1:9900" => {
            a_unobs_cb.fetch_add(1, Ordering::SeqCst);
        }
        "http://127.0.0.1:9901" => {
            a_obs_cb.fetch_add(1, Ordering::SeqCst);
        }
        _ => {
            b_cb.fetch_add(1, Ordering::SeqCst);
        }
    });

    let _ = admitted.recheck_unobservable_in_flight(&room_a);
    assert_eq!(
        a_unobs_reads.load(Ordering::SeqCst),
        2,
        "4-rank unobservable worker must be rechecked once (2 reads), not once per rank"
    );
    assert_eq!(
        a_obs_reads.load(Ordering::SeqCst),
        0,
        "observable worker on model-a must not be read when stale_gen is 0"
    );
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "unrelated model-b workers must never be read when rechecking model-a"
    );

    a_unobs_reads.store(0, Ordering::SeqCst);
    a_obs_reads.store(0, Ordering::SeqCst);
    b_reads.store(0, Ordering::SeqCst);
    room_a.mark_unobservable_stale();
    let _ = admitted.recheck_unobservable_in_flight(&room_a);
    assert_eq!(
        a_unobs_reads.load(Ordering::SeqCst),
        2,
        "4-rank unobservable worker must still be rechecked once on stale recovery"
    );
    assert!(
        a_obs_reads.load(Ordering::SeqCst) >= 1,
        "observable worker on model-a must be rejudged when stale_gen != 0"
    );
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "unrelated model-b workers must stay untouched on stale recovery"
    );
    assert!(
        !room_a.unbooking_closed(),
        "stale recovery must clear stale flag"
    );
}

#[tokio::test]
async fn sweep_across_reload_during_unlocked_refresh_does_not_leak_new_room_booking() {
    use crate::{
        engine::{
            framework::admission::Part,
            in_process::tickets::{Admitted, Asked},
        },
        tracking::lease::{LeaseId, DISPATCH_TTL},
    };

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec1 = random_spec(1, limits.clone(), 4);
    let spec2 = random_spec(2, limits, 4);
    let engine = counting_hosted(&spec1);
    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let members = PublishedList::new(Arc::from([Arc::clone(&custom)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs gen 1"));
    let g = Arc::new(parking_lot::Mutex::new(Some(
        Placed::from(Arc::clone(&custom)).guard(None),
    )));
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 must hold");
    };
    let doc1 = engine.in_force();
    let room1 = Rooms::room(&*doc1, "batch", MODEL, FIRST).expect("gen-1 room");
    let far = Instant::now() + Duration::from_secs(60) + DISPATCH_TTL;
    let Admitted::Held {
        id: live_id,
        max_wait_micros: live_wait,
        ..
    } = engine.tickets.admit(
        &Asked {
            admission: "batch",
            model: MODEL,
            band: -100,
            part: Part::default(),
            pools: FIRST,
            seed: 99,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: LeaseId::OWN,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        },
        &*room1,
        &*doc1,
        far,
    )
    else {
        panic!("live ticket must hold");
    };
    assert!(
        live_id > t1.id && live_id > t2.id,
        "live ticket must queue behind both expired tickets"
    );
    let t_live = Ticket {
        id: live_id,
        max_wait_micros: live_wait,
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn_live = pin!(engine.turn(t_live));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_live.as_mut().poll(&mut noop_cx).is_pending());

    let g_hook = Arc::clone(&g);
    let members_hook = PublishedList::new(Arc::from([Arc::clone(&custom)]));
    at_the_unobservable_recheck(move |_| {
        drop(g_hook.lock().take());
        engine
            .apply(counting_validated(&spec2))
            .expect("gen 2 applies during unlocked sweep refresh");
        // Staff the new spec's room and wake the surviving ticket onto it.
        let doc2 = engine.in_force();
        match engine.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members_hook.lent()),
        )) {
            Ok(placed) => drop(placed),
            Err(Unplaced::Held(extra)) => engine.give_up(extra, ReleaseReason::ClientGone),
            Err(other) => panic!("unexpected gen-2 staffing result: {other:?}"),
        }
        engine.tickets.reported(&*doc2, Instant::now());
    });

    engine.tickets.sweep(&*doc1, far);

    assert!(
        turn1.as_mut().poll(&mut noop_cx).is_pending()
            && turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "stale tickets detached before unlock must not be booked on gen-2 room"
    );
    assert!(
        matches!(
            turn_live.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now)
        ),
        "non-stale ticket must keep its gen-2 turn across reload"
    );
    drop(place(Some(t_live)).expect("surviving gen-2 turn must place cleanly"));
    assert_eq!(
        stood(engine).1,
        0,
        "gen-2 room must not have a leaked booking after old-spec sweep finishes"
    );
    drop(place(None).expect("fresh request must place without hitting leaked booking"));
}

#[tokio::test]
async fn wake_all_does_not_book_unobservable_order_filed_during_unlock_gap() {
    use crate::engine::{
        framework::admission::Part,
        in_process::tickets::{Admitted, Asked},
    };

    let spec = two_model_spec(
        "model-a",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        "model-b",
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    let engine = counting_hosted(&spec);
    let raw = pool(2);
    let w_a = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w_b = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let members_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let members_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };
    let place_b = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
        })
    };

    drop(place_a(None).expect("staffs model-a"));
    drop(place_b(None).expect("staffs model-b"));
    let g_a = Placed::from(Arc::clone(&w_a)).guard(None);
    let Err(Unplaced::Held(_t_a)) = place_a(None) else {
        panic!("model-a ticket must hold at 1/1");
    };

    let doc = engine.in_force();
    let room_b = Rooms::room(&*doc, "unobs", "model-b", FIRST).expect("room-b");
    let g_b_slot = Arc::new(parking_lot::Mutex::new(None));
    let t_b_slot = Arc::new(parking_lot::Mutex::new(None));
    let g_b_hook = Arc::clone(&g_b_slot);
    let t_b_hook = Arc::clone(&t_b_slot);
    let w_b_hook = Arc::clone(&w_b);
    let room_b_hook = Arc::clone(&room_b);
    at_the_unobservable_recheck(move |_| {
        // Fill model-b's unobservable worker while room_b still caches free == 1.
        *g_b_hook.lock() = Some(Placed::from(Arc::clone(&w_b_hook)).guard(None));
        let doc_hook = engine.in_force();
        let asked = Asked {
            admission: "unobs",
            model: "model-b",
            band: -100,
            part: Part::default(),
            pools: FIRST,
            seed: 7,
            tenant: 0,
            ticket: None,
            wait_left: Some(Duration::from_secs(1)),
            minted_under: 1, // PUT_BACK
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        let filed = engine
            .tickets
            .admit(&asked, &*room_b_hook, &*doc_hook, Instant::now());
        if let Admitted::Held {
            id,
            max_wait_micros,
            ..
        } = filed
        {
            *t_b_hook.lock() = Some(Ticket {
                id,
                max_wait_micros,
            });
        }
    });

    engine.tickets.reported(&*doc, Instant::now());
    let t_b = t_b_slot
        .lock()
        .take()
        .expect("put-back ticket must have filed during unlock gap");
    let mut turn_b = pin!(engine.turn(t_b));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn_b.as_mut().poll(&mut noop_cx).is_pending(),
        "wake_all must not grant a turn to an unrefreshed unobservable room while worker is full"
    );
    engine.give_up(t_b, ReleaseReason::ClientGone);
    drop(g_b_slot.lock().take());
    drop(g_a);
}

#[tokio::test]
async fn incremental_unobservable_index_tracks_rebind_and_departure() {
    use std::sync::atomic::AtomicUsize;

    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine = counting_hosted(&spec);
    let url = "http://127.0.0.1:9920";

    let unobs1 = smg_worker::test_support::without_runtime_state(ready_worker(url, MODEL));
    let members1 = PublishedList::new(Arc::from([unobs1]));
    drop(
        engine
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members1.lent()),
            ))
            .expect("staffs unobservable worker"),
    );

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |w| {
        if w.url() == url {
            reads_cb.fetch_add(1, Ordering::SeqCst);
        }
    });

    reads.store(0, Ordering::SeqCst);
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert_eq!(reads.swap(0, Ordering::SeqCst), 2, "unobservable indexed");

    // Rebind same URL to an observable worker: must unindex from unobservable map.
    let obs = ready_worker(url, MODEL);
    let members2 = PublishedList::new(Arc::from([obs]));
    drop(
        engine
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members2.lent()),
            ))
            .expect("rebinds to observable worker"),
    );
    assert!(!room.needs_unobservable_recheck());
    reads.store(0, Ordering::SeqCst);
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert_eq!(
        reads.swap(0, Ordering::SeqCst),
        0,
        "rebound observable worker must be removed from unobservable index"
    );

    // Rebind same URL back to an unobservable worker: must re-index.
    let unobs2 = smg_worker::test_support::without_runtime_state(ready_worker(url, MODEL));
    let members3 = PublishedList::new(Arc::from([Arc::clone(&unobs2)]));
    drop(
        engine
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members3.lent()),
            ))
            .expect("rebinds to unobservable worker"),
    );
    assert!(room.needs_unobservable_recheck());
    reads.store(0, Ordering::SeqCst);
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert_eq!(
        reads.swap(0, Ordering::SeqCst),
        2,
        "rebound unobservable worker must be re-indexed"
    );

    // Drop all lists and sweep while keeping `unobs2` alive: departed worker must be unindexed.
    drop((members1, members2, members3));
    engine.sweep(Instant::now());
    reads.store(0, Ordering::SeqCst);
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert_eq!(
        reads.swap(0, Ordering::SeqCst),
        0,
        "departed unobservable worker must be unindexed on sweep"
    );
    drop(unobs2);
}

#[tokio::test]
async fn sweep_does_not_grant_fresh_turn_to_second_expired_waiter() {
    use crate::tracking::lease::DISPATCH_TTL;

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = random_spec(1, limits, 4);
    let engine = counting_hosted(&spec);
    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let members = PublishedList::new(Arc::from([Arc::clone(&custom)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g = Placed::from(Arc::clone(&custom)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 must hold");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());

    // Free the slot without waking either waiter, so both expired waiters are still waiting.
    drop(g);
    assert!(
        turn1.as_mut().poll(&mut noop_cx).is_pending()
            && turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "dropping guard on unobservable worker must leave both waiters waiting before sweep"
    );
    let doc = engine.in_force();
    let far = Instant::now() + Duration::from_secs(60) + DISPATCH_TTL;
    engine.tickets.sweep(&*doc, far);

    assert!(
        turn1.as_mut().poll(&mut noop_cx).is_pending(),
        "first expired waiter must not receive a fresh turn during sweep"
    );
    assert!(
        turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "second expired waiter must not receive a fresh turn during sweep"
    );
    assert_eq!(
        stood(engine).1,
        0,
        "sweep must not leave a fresh booking on an expired waiter"
    );
    drop(place(None).expect("fresh request must place immediately after expired waiters swept"));
}

#[tokio::test]
async fn let_go_across_reload_during_unlocked_refresh_does_not_leak_new_room_booking() {
    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec1 = random_spec(1, limits.clone(), 4);
    let spec2 = random_spec(2, limits, 4);
    let engine = counting_hosted(&spec1);
    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let members = PublishedList::new(Arc::from([Arc::clone(&custom)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs gen 1"));
    let g = Arc::new(parking_lot::Mutex::new(Some(
        Placed::from(Arc::clone(&custom)).guard(None),
    )));
    let Err(Unplaced::Held(_t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(_t2)) = place(None) else {
        panic!("t2 must hold");
    };

    let doc1 = engine.in_force();
    let g_hook = Arc::clone(&g);
    let members_hook = PublishedList::new(Arc::from([Arc::clone(&custom)]));
    at_the_unobservable_recheck(move |_| {
        drop(g_hook.lock().take());
        engine
            .apply(counting_validated(&spec2))
            .expect("gen 2 applies during unlocked let_go refresh");
        let doc2 = engine.in_force();
        match engine.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(members_hook.lent()),
        )) {
            Ok(placed) => drop(placed),
            Err(Unplaced::Held(extra)) => engine.give_up(extra, ReleaseReason::ClientGone),
            Err(other) => panic!("unexpected gen-2 staffing result: {other:?}"),
        }
        engine.tickets.reported(&*doc2, Instant::now());
    });

    assert!(engine
        .tickets
        .let_go(GatewayId::LOCAL, &*doc1, Instant::now()));
    assert_eq!(
        stood(engine).1,
        0,
        "gen-2 room must not have a leaked booking after old-spec let_go finishes"
    );
    drop(place(None).expect("fresh request must place without hitting leaked booking"));
}

#[tokio::test]
async fn sweep_unwind_in_refresh_releases_remaining_detached_booked_turns() {
    use crate::tracking::lease::DISPATCH_TTL;

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = random_spec(1, limits, 4);
    let engine = counting_hosted(&spec);
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(_t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(_t2)) = place(None) else {
        panic!("t2 must hold");
    };
    drop((g0, g1));

    let doc = engine.in_force();
    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(stood(engine).1, 2, "both tickets must hold booked turns");

    let far = Instant::now() + DISPATCH_TTL + Duration::from_secs(1);
    at_the_unobservable_recheck(|_| panic!("refresh panic during sweep"));
    let err = catch_unwind(AssertUnwindSafe(|| engine.tickets.sweep(&*doc, far)))
        .expect_err("sweep must resume the refresh panic");
    assert_eq!(
        err.downcast_ref::<&str>().copied(),
        Some("refresh panic during sweep")
    );

    engine.tickets.sweep(&*doc, far + Duration::from_secs(1));
    assert_eq!(
        stood(engine).1,
        0,
        "remaining detached booked turn must be released after sweep refresh panic"
    );
    let p1 = placed_guard(place(None).expect("first slot must be usable after sweep panic"));
    let p2 = placed_guard(place(None).expect("second slot must be usable after sweep panic"));
    drop((p1, p2));
}

#[tokio::test]
async fn let_go_unwind_in_refresh_releases_remaining_detached_booked_turns() {
    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = random_spec(1, limits, 4);
    let engine = counting_hosted(&spec);
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(_t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(_t2)) = place(None) else {
        panic!("t2 must hold");
    };
    drop((g0, g1));

    let doc = engine.in_force();
    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(stood(engine).1, 2, "both tickets must hold booked turns");

    at_the_unobservable_recheck(|_| {
        at_the_unobservable_recheck(|_| panic!("second refresh panic during let_go"));
        panic!("first refresh panic during let_go");
    });
    let err = catch_unwind(AssertUnwindSafe(|| {
        engine
            .tickets
            .let_go(GatewayId::LOCAL, &*doc, Instant::now())
    }))
    .expect_err("let_go must resume the first refresh panic");
    assert_eq!(
        err.downcast_ref::<&str>().copied(),
        Some("first refresh panic during let_go")
    );
    assert_eq!(
        stood(engine).1,
        0,
        "all detached booked turns must be released even when every refresh panics"
    );

    engine.tickets.reported(&*doc, Instant::now());
    let p1 = placed_guard(place(None).expect("first slot must be usable after let_go panic"));
    let p2 = placed_guard(place(None).expect("second slot must be usable after let_go panic"));
    drop((p1, p2));
}

#[tokio::test]
async fn sweep_wake_panic_does_not_double_book_live_waiter() {
    use crate::tracking::lease::DISPATCH_TTL;

    struct PanicWake;
    impl Wake for PanicWake {
        fn wake(self: Arc<Self>) {
            panic!("waker panic during sweep wake");
        }
        fn wake_by_ref(self: &Arc<Self>) {
            panic!("waker panic during sweep wake");
        }
    }

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = queued(
        random_spec(1, limits, 4),
        json!([{ "priority": -1, "size": 4, "timeout_ms": 60_000 }]),
    );
    let engine = counting_hosted(&spec);
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(_t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(_t2)) = place(None) else {
        panic!("t2 must hold");
    };
    drop((g0, g1));

    let doc = engine.in_force();
    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(stood(engine).1, 2, "both tickets must hold booked turns");

    let Err(Unplaced::Held(live)) = place(None) else {
        panic!("live waiter must hold while both booked turns occupy the room");
    };
    let panic_waker = Waker::from(Arc::new(PanicWake));
    let mut panic_cx = Context::from_waker(&panic_waker);
    let mut live_turn = pin!(engine.turn(live));
    assert!(live_turn.as_mut().poll(&mut panic_cx).is_pending());

    let far = Instant::now() + DISPATCH_TTL + Duration::from_secs(1);
    let err = catch_unwind(AssertUnwindSafe(|| engine.tickets.sweep(&*doc, far)))
        .expect_err("sweep must propagate the waiter waker panic");
    assert_eq!(
        err.downcast_ref::<&str>().copied(),
        Some("waker panic during sweep wake")
    );
    assert_eq!(
        stood(engine).1,
        1,
        "live waiter must be booked once, not double-booked when wake panics during sweep"
    );
    let waiting_after_panic: u32 = engine.tickets.waiting().iter().map(|(_, n)| *n).sum();

    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(
        stood(engine).1,
        1,
        "subsequent report after sweep wake panic must not rebook the granted waiter"
    );
    assert_eq!(
        waiting_after_panic, 0,
        "waiting count must be decremented before waker notification panics"
    );

    engine.give_up(live, ReleaseReason::ClientGone);
    assert_eq!(
        stood(engine).1,
        0,
        "releasing the live waiter must leave zero booked turns"
    );
    let p1 = placed_guard(place(None).expect("first slot must be usable"));
    let p2 = placed_guard(place(None).expect("second slot must be usable"));
    drop((p1, p2));
}

#[tokio::test]
async fn let_go_wake_panic_does_not_double_book_live_waiter() {
    use crate::{
        engine::{
            framework::admission::Part,
            in_process::tickets::{Admitted, Asked},
        },
        tracking::lease::LeaseId,
    };

    struct PanicWake;
    impl Wake for PanicWake {
        fn wake(self: Arc<Self>) {
            panic!("waker panic during let_go wake");
        }
        fn wake_by_ref(self: &Arc<Self>) {
            panic!("waker panic during let_go wake");
        }
    }

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = random_spec(1, limits, 4);
    let engine = counting_hosted(&spec);
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
    doc.refresh_unobservable_limits(&room);
    let remote = GatewayId(7);
    let now = Instant::now();
    for seed in [1u64, 2] {
        let admitted = engine.tickets.admit(
            &Asked {
                admission: "batch",
                model: MODEL,
                band: -100,
                part: Part::default(),
                pools: FIRST,
                seed,
                tenant: 0,
                ticket: None,
                wait_left: None,
                minted_under: LeaseId::OWN,
                holds: true,
                gateway: remote,
                held_tokens: 0,
            },
            &*room,
            &*doc,
            now,
        );
        assert!(matches!(admitted, Admitted::Held { .. }));
    }
    drop((g0, g1));

    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(
        stood(engine).1,
        2,
        "both remote tickets must hold booked turns"
    );

    let Err(Unplaced::Held(live)) = place(None) else {
        panic!("live waiter must hold while both booked turns occupy the room");
    };
    let panic_waker = Waker::from(Arc::new(PanicWake));
    let mut panic_cx = Context::from_waker(&panic_waker);
    let mut live_turn = pin!(engine.turn(live));
    assert!(live_turn.as_mut().poll(&mut panic_cx).is_pending());

    let err = catch_unwind(AssertUnwindSafe(|| {
        engine.tickets.let_go(remote, &*doc, Instant::now())
    }))
    .expect_err("let_go must propagate the waiter waker panic");
    assert_eq!(
        err.downcast_ref::<&str>().copied(),
        Some("waker panic during let_go wake")
    );
    assert_eq!(
        stood(engine).1,
        1,
        "live waiter must be booked once, not double-booked when wake panics during let_go"
    );
    let waiting_after_panic: u32 = engine.tickets.waiting().iter().map(|(_, n)| *n).sum();

    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(
        stood(engine).1,
        1,
        "subsequent report after let_go wake panic must not rebook the granted waiter"
    );
    assert_eq!(
        waiting_after_panic, 0,
        "waiting count must be decremented before waker notification panics"
    );

    engine.give_up(live, ReleaseReason::ClientGone);
    assert_eq!(
        stood(engine).1,
        0,
        "releasing the live waiter must leave zero booked turns"
    );
    let p1 = placed_guard(place(None).expect("first slot must be usable"));
    let p2 = placed_guard(place(None).expect("second slot must be usable"));
    drop((p1, p2));
}

#[tokio::test]
async fn sweep_panicking_secondary_payload_drop_still_releases_third_detached_booking() {
    use crate::tracking::lease::DISPATCH_TTL;

    struct PanicOnDrop {
        engine: &'static InProcess,
        ran: Arc<AtomicBool>,
        saw_locked: Arc<AtomicBool>,
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            self.ran.store(true, Ordering::SeqCst);
            if self.engine.tickets.file_locked() {
                self.saw_locked.store(true, Ordering::SeqCst);
            }
            panic!("secondary payload destructor panic");
        }
    }

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = random_spec(1, limits, 6);
    let engine = counting_hosted(&spec);
    let raw = pool(3);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let w2 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[2]));
    let members = PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&w2),
    ]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let g2 = Placed::from(Arc::clone(&w2)).guard(None);
    let Err(Unplaced::Held(_t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(_t2)) = place(None) else {
        panic!("t2 must hold");
    };
    let Err(Unplaced::Held(_t3)) = place(None) else {
        panic!("t3 must hold");
    };
    drop((g0, g1, g2));

    let doc = engine.in_force();
    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(
        stood(engine).1,
        3,
        "all three tickets must hold booked turns"
    );

    let ran = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let ran_hook = Arc::clone(&ran);
    let saw_locked_hook = Arc::clone(&saw_locked);
    at_the_unobservable_recheck(move |_| {
        let ran_inner = Arc::clone(&ran_hook);
        let saw_locked_inner = Arc::clone(&saw_locked_hook);
        at_the_unobservable_recheck(move |_| {
            panic_any(PanicOnDrop {
                engine,
                ran: Arc::clone(&ran_inner),
                saw_locked: Arc::clone(&saw_locked_inner),
            });
        });
        panic!("first refresh panic during sweep");
    });

    let far = Instant::now() + DISPATCH_TTL + Duration::from_secs(1);
    let err = catch_unwind(AssertUnwindSafe(|| engine.tickets.sweep(&*doc, far)))
        .expect_err("sweep must resume the first refresh panic");
    assert_eq!(
        err.downcast_ref::<&str>().copied(),
        Some("first refresh panic during sweep"),
        "original panic must not be replaced by secondary payload drop panic"
    );
    assert!(
        ran.load(Ordering::SeqCst),
        "secondary panic payload destructor must have run"
    );
    assert!(
        !saw_locked.load(Ordering::SeqCst),
        "secondary panic payload must drop while Tickets::file is unlocked"
    );

    engine.tickets.sweep(&*doc, far + Duration::from_secs(1));
    assert_eq!(
        stood(engine).1,
        0,
        "third detached booked turn must be released despite panicking secondary payload drop"
    );
    let p1 = placed_guard(place(None).expect("first slot must be usable"));
    let p2 = placed_guard(place(None).expect("second slot must be usable"));
    let p3 = placed_guard(place(None).expect("third slot must be usable"));
    drop((p1, p2, p3));
}

#[tokio::test]
async fn wake_panic_then_immediate_give_up_does_not_leave_stale_queue_head() {
    struct PanicWake;
    impl Wake for PanicWake {
        fn wake(self: Arc<Self>) {
            panic!("waker panic on head waiter");
        }
        fn wake_by_ref(self: &Arc<Self>) {
            panic!("waker panic on head waiter");
        }
    }

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = random_spec(1, limits, 4);
    let engine = counting_hosted(&spec);
    let raw = pool(1);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let Err(Unplaced::Held(live)) = place(None) else {
        panic!("live must hold");
    };
    let Err(Unplaced::Held(second)) = place(None) else {
        panic!("second must hold behind live");
    };
    let panic_waker = Waker::from(Arc::new(PanicWake));
    let mut panic_cx = Context::from_waker(&panic_waker);
    let mut live_turn = pin!(engine.turn(live));
    assert!(live_turn.as_mut().poll(&mut panic_cx).is_pending());

    drop(g0);
    let doc = engine.in_force();
    let err = catch_unwind(AssertUnwindSafe(|| {
        engine.tickets.reported(&*doc, Instant::now());
    }))
    .expect_err("reported must propagate the waker panic");
    assert_eq!(
        err.downcast_ref::<&str>().copied(),
        Some("waker panic on head waiter")
    );

    at_the_unobservable_recheck(|_| panic!("give_up refresh panic"));
    let give_up_err = catch_unwind(AssertUnwindSafe(|| {
        engine.give_up(live, ReleaseReason::ClientGone);
    }))
    .expect_err("give_up must propagate refresh panic");
    assert_eq!(
        give_up_err.downcast_ref::<&str>().copied(),
        Some("give_up refresh panic")
    );

    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(
        stood(engine).1,
        1,
        "second waiter must be woken instead of stranded behind a stale head"
    );
    assert_eq!(engine.turn(second).await, Turn::Now);
    engine.give_up(second, ReleaseReason::ClientGone);
    assert_eq!(stood(engine).1, 0);
}

#[tokio::test]
async fn unlocked_unobservable_refresh_preserves_pending_wakes_without_stealing() {
    use crate::tracking::lease::DISPATCH_TTL;

    struct RecordWake {
        engine: &'static InProcess,
        woke: Arc<AtomicBool>,
        saw_locked: Arc<AtomicBool>,
    }
    impl Wake for RecordWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            if self.engine.tickets.file_locked() {
                self.saw_locked.store(true, Ordering::SeqCst);
            }
        }
    }
    fn install(
        engine: &'static InProcess,
        seen_calls: Arc<AtomicU32>,
        woke1: Arc<AtomicBool>,
        woke2: Arc<AtomicBool>,
        stolen: Arc<AtomicBool>,
    ) {
        at_the_unobservable_recheck(move |_| {
            let n = seen_calls.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 3 {
                let _ = engine.tickets.waiting();
                if woke1.load(Ordering::SeqCst) || woke2.load(Ordering::SeqCst) {
                    stolen.store(true, Ordering::SeqCst);
                }
            } else if n < 3 {
                install(
                    engine,
                    Arc::clone(&seen_calls),
                    Arc::clone(&woke1),
                    Arc::clone(&woke2),
                    Arc::clone(&stolen),
                );
            }
        });
    }

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec = queued(
        random_spec(1, limits, 4),
        json!([{ "priority": -1, "size": 4, "timeout_ms": 60_000 }]),
    );
    let engine = counting_hosted(&spec);
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs room"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(_t1)) = place(None) else {
        panic!("t1 must hold");
    };
    let Err(Unplaced::Held(_t2)) = place(None) else {
        panic!("t2 must hold");
    };
    drop((g0, g1));

    let doc = engine.in_force();
    engine.tickets.reported(&*doc, Instant::now());
    assert_eq!(stood(engine).1, 2);

    let Err(Unplaced::Held(live1)) = place(None) else {
        panic!("first live waiter must hold");
    };
    let Err(Unplaced::Held(live2)) = place(None) else {
        panic!("second live waiter must hold");
    };
    let woke1 = Arc::new(AtomicBool::new(false));
    let saw_locked1 = Arc::new(AtomicBool::new(false));
    let waker1 = Waker::from(Arc::new(RecordWake {
        engine,
        woke: Arc::clone(&woke1),
        saw_locked: Arc::clone(&saw_locked1),
    }));
    let mut cx1 = Context::from_waker(&waker1);
    let mut live1_turn = pin!(engine.turn(live1));
    assert!(live1_turn.as_mut().poll(&mut cx1).is_pending());

    let woke2 = Arc::new(AtomicBool::new(false));
    let saw_locked2 = Arc::new(AtomicBool::new(false));
    let waker2 = Waker::from(Arc::new(RecordWake {
        engine,
        woke: Arc::clone(&woke2),
        saw_locked: Arc::clone(&saw_locked2),
    }));
    let mut cx2 = Context::from_waker(&waker2);
    let mut live2_turn = pin!(engine.turn(live2));
    assert!(live2_turn.as_mut().poll(&mut cx2).is_pending());

    let seen_calls = Arc::new(AtomicU32::new(0));
    let stolen = Arc::new(AtomicBool::new(false));
    install(
        engine,
        Arc::clone(&seen_calls),
        Arc::clone(&woke1),
        Arc::clone(&woke2),
        Arc::clone(&stolen),
    );

    let far = Instant::now() + DISPATCH_TTL + Duration::from_secs(1);
    engine.tickets.sweep(&*doc, far);
    assert_eq!(seen_calls.load(Ordering::SeqCst), 3);
    assert!(
        !stolen.load(Ordering::SeqCst),
        "another FileLock during unlocked refresh must not steal pending wakes"
    );
    assert!(
        woke1.load(Ordering::SeqCst),
        "first pending wake must fire when the outer FileLock drops"
    );
    assert!(
        woke2.load(Ordering::SeqCst),
        "second pending wake must fire when the outer FileLock drops"
    );
    assert!(
        !saw_locked1.load(Ordering::SeqCst),
        "first waker must run with Tickets::file unlocked"
    );
    assert!(
        !saw_locked2.load(Ordering::SeqCst),
        "second waker must run with Tickets::file unlocked"
    );
    assert_eq!(live1_turn.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    assert_eq!(live2_turn.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    engine.give_up(live1, ReleaseReason::ClientGone);
    engine.give_up(live2, ReleaseReason::ClientGone);
    assert_eq!(stood(engine).1, 0);
}

#[tokio::test]
async fn candidate_in_flight_synchronous_waker_dropping_guard_does_not_deadlock() {
    use tokio::runtime::Handle;

    struct DropGuardOnWake {
        guard: parking_lot::Mutex<Option<WorkerLoadGuard>>,
        woke: AtomicBool,
    }

    impl Wake for DropGuardOnWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            drop(self.guard.lock().take());
        }
    }

    // Run the whole scenario, turn futures included, in the monitored thread so a timeout panic
    // cannot unwind through `Leaving::drop` on a deadlocked `Tickets::file`.
    let (done_tx, done_rx) = mpsc::channel();
    let rt = Handle::current();
    let runner = thread::spawn(move || {
        let _enter = rt.enter();
        let load_limits = json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
        });
        let engine = counting_hosted(&holding(stock("round_robin"), 1, load_limits, 4));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |ticket: Option<Ticket>| {
            engine.place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
        };

        let g1 = placed_guard(place(None).expect("first worker takes request"));
        let g2 = placed_guard(place(None).expect("second worker takes request"));
        let Err(Unplaced::Held(t1)) = place(None) else {
            panic!("third request must hold when both workers are at 1/1");
        };
        let Err(Unplaced::Held(t2)) = place(None) else {
            panic!("fourth request must hold behind t1");
        };

        let wake1 = Arc::new(DropGuardOnWake {
            guard: parking_lot::Mutex::new(Some(g2)),
            woke: AtomicBool::new(false),
        });
        let waker1 = Waker::from(Arc::clone(&wake1));
        let mut cx1 = Context::from_waker(&waker1);
        let mut turn1 = pin!(engine.turn(t1));
        assert!(turn1.as_mut().poll(&mut cx1).is_pending());

        let (wake2, waker2) = recording_waker();
        let mut cx2 = Context::from_waker(&waker2);
        let mut turn2 = pin!(engine.turn(t2));
        assert!(turn2.as_mut().poll(&mut cx2).is_pending());

        drop(g1);
        assert!(wake1.woke.load(Ordering::SeqCst), "t1 waker ran");
        assert!(wake2.0.load(Ordering::SeqCst), "re-entrant drop woke t2");
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
        assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
        let _p1 = placed_guard(place(Some(t1)).expect("t1 claims its turn"));
        let _p2 = placed_guard(place(Some(t2)).expect("t2 claims its turn"));
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("waking t1 must not deadlock when its synchronous waker drops an in-flight guard");
    runner.join().expect("runner thread exits cleanly");
}

#[tokio::test]
async fn candidate_in_flight_synchronous_waker_reenters_on_give_up_close_sweep_and_apply() {
    use tokio::runtime::Handle;

    use crate::tracking::lease::DISPATCH_TTL;

    struct DropGuardOnWake {
        guard: parking_lot::Mutex<Option<WorkerLoadGuard>>,
        woke: AtomicBool,
    }

    impl Wake for DropGuardOnWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            drop(self.guard.lock().take());
        }
    }

    struct ReenterOnWake {
        action: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
        woke: AtomicBool,
    }

    impl Wake for ReenterOnWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            if let Some(action) = self.action.lock().take() {
                action();
            }
        }
    }

    let run_bounded = |what: &'static str, f: Box<dyn FnOnce() + Send>| {
        let (tx, rx) = mpsc::channel();
        let rt = Handle::current();
        let worker = thread::spawn(move || {
            let _enter = rt.enter();
            f();
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(60))
            .unwrap_or_else(|err| panic!("{what} must not deadlock on synchronous waker: {err}"));
        worker.join().expect("worker thread exits cleanly");
    };

    let limits =
        || json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });

    // 1. give_up unbooks a turned ticket and wakes the next waiter outside Tickets::file.
    run_bounded(
        "give_up",
        Box::new(move || {
            let engine = counting_hosted(&holding(stock("round_robin"), 1, limits(), 4));
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
            let place = |ticket| {
                engine.place(&request(
                    -100,
                    0,
                    ticket,
                    WorkerLists::Single(members.lent()),
                ))
            };
            let g1 = placed_guard(place(None).expect("slot 1"));
            let g2 = placed_guard(place(None).expect("slot 2"));
            let Err(Unplaced::Held(t1)) = place(None) else {
                panic!("t1 held")
            };
            let Err(Unplaced::Held(t2)) = place(None) else {
                panic!("t2 held")
            };
            let Err(Unplaced::Held(t3)) = place(None) else {
                panic!("t3 held")
            };
            drop(g1);

            let wake2 = Arc::new(DropGuardOnWake {
                guard: parking_lot::Mutex::new(Some(g2)),
                woke: AtomicBool::new(false),
            });
            let waker2 = Waker::from(Arc::clone(&wake2));
            let mut cx2 = Context::from_waker(&waker2);
            let mut turn2 = pin!(engine.turn(t2));
            assert!(turn2.as_mut().poll(&mut cx2).is_pending());

            let (wake3, waker3) = recording_waker();
            let mut cx3 = Context::from_waker(&waker3);
            let mut turn3 = pin!(engine.turn(t3));
            assert!(turn3.as_mut().poll(&mut cx3).is_pending());

            engine.give_up(t1, ReleaseReason::ClientGone);
            assert!(wake2.woke.load(Ordering::SeqCst));
            assert!(wake3.0.load(Ordering::SeqCst));
            assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
            assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
        }),
    );

    // 2. sweep abandons a stale turn and wakes the next waiter outside Tickets::file.
    run_bounded(
        "sweep",
        Box::new(move || {
            let spec = queued(
                holding(stock("round_robin"), 1, limits(), 4),
                json!([{ "priority": -1, "size": 4, "timeout_ms": 60_000 }]),
            );
            let engine = counting_hosted(&spec);
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
            let place = |ticket| {
                engine.place(&request(
                    -100,
                    0,
                    ticket,
                    WorkerLists::Single(members.lent()),
                ))
            };
            let g1 = placed_guard(place(None).expect("slot 1"));
            let g2 = placed_guard(place(None).expect("slot 2"));
            let Err(Unplaced::Held(_t1)) = place(None) else {
                panic!("t1 held")
            };
            let Err(Unplaced::Held(t2)) = place(None) else {
                panic!("t2 held")
            };
            let Err(Unplaced::Held(t3)) = place(None) else {
                panic!("t3 held")
            };
            drop(g1);

            let wake2 = Arc::new(DropGuardOnWake {
                guard: parking_lot::Mutex::new(Some(g2)),
                woke: AtomicBool::new(false),
            });
            let waker2 = Waker::from(Arc::clone(&wake2));
            let mut cx2 = Context::from_waker(&waker2);
            let mut turn2 = pin!(engine.turn(t2));
            assert!(turn2.as_mut().poll(&mut cx2).is_pending());

            let (wake3, waker3) = recording_waker();
            let mut cx3 = Context::from_waker(&waker3);
            let mut turn3 = pin!(engine.turn(t3));
            assert!(turn3.as_mut().poll(&mut cx3).is_pending());

            let later = Instant::now() + DISPATCH_TTL + Duration::from_secs(1);
            engine.sweep(later);
            assert!(wake2.woke.load(Ordering::SeqCst));
            assert!(wake3.0.load(Ordering::SeqCst));
            assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
            assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
        }),
    );

    // 3. close wakes multiple waiters (Wakes::Many) outside Tickets::file.
    run_bounded(
        "close",
        Box::new(move || {
            let engine = counting_hosted(&holding(stock("round_robin"), 1, limits(), 4));
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
            let place = |ticket| {
                engine.place(&request(
                    -100,
                    0,
                    ticket,
                    WorkerLists::Single(members.lent()),
                ))
            };
            let _g1 = placed_guard(place(None).expect("slot 1"));
            let g2 = placed_guard(place(None).expect("slot 2"));
            let Err(Unplaced::Held(t1)) = place(None) else {
                panic!("t1 held")
            };
            let Err(Unplaced::Held(t2)) = place(None) else {
                panic!("t2 held")
            };
            let snap = zero_load_snapshot(&list);

            let wake1 = Arc::new(ReenterOnWake {
                action: parking_lot::Mutex::new(Some(Box::new(move || {
                    drop(g2);
                    engine.reported(&snap, Instant::now());
                }))),
                woke: AtomicBool::new(false),
            });
            let waker1 = Waker::from(Arc::clone(&wake1));
            let mut cx1 = Context::from_waker(&waker1);
            let mut turn1 = pin!(engine.turn(t1));
            assert!(turn1.as_mut().poll(&mut cx1).is_pending());

            let (wake2, waker2) = recording_waker();
            let mut cx2 = Context::from_waker(&waker2);
            let mut turn2 = pin!(engine.turn(t2));
            assert!(turn2.as_mut().poll(&mut cx2).is_pending());

            engine.close_admission();
            assert!(wake1.woke.load(Ordering::SeqCst));
            assert!(wake2.0.load(Ordering::SeqCst));
            assert!(matches!(
                turn1.as_mut().poll(&mut cx1),
                Poll::Ready(Turn::Closed { .. })
            ));
            assert!(matches!(
                turn2.as_mut().poll(&mut cx2),
                Poll::Ready(Turn::Closed { .. })
            ));
        }),
    );

    // 4. apply notifies unheld waiters after releasing Tickets::file and telling.
    run_bounded(
        "apply",
        Box::new(move || {
            let engine = counting_hosted(&holding(stock("round_robin"), 1, limits(), 4));
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
            let place_band =
                |band| engine.place(&request(band, 0, None, WorkerLists::Single(members.lent())));
            let _g1 = placed_guard(place_band(-100).expect("slot 1"));
            let g2 = placed_guard(place_band(-100).expect("slot 2"));
            let Err(Unplaced::Held(t1)) = place_band(-10) else {
                panic!("t1 held")
            };
            let Err(Unplaced::Held(t2)) = place_band(-20) else {
                panic!("t2 held")
            };
            let snap = zero_load_snapshot(&list);
            let stale = counting_validated(&holding(stock("round_robin"), 1, limits(), 4));

            let wake1 = Arc::new(ReenterOnWake {
                action: parking_lot::Mutex::new(Some(Box::new(move || {
                    drop(g2);
                    engine.reported(&snap, Instant::now());
                    assert!(engine.apply(stale).is_err());
                }))),
                woke: AtomicBool::new(false),
            });
            let waker1 = Waker::from(Arc::clone(&wake1));
            let mut cx1 = Context::from_waker(&waker1);
            let mut turn1 = pin!(engine.turn(t1));
            assert!(turn1.as_mut().poll(&mut cx1).is_pending());

            let (wake2, waker2) = recording_waker();
            let mut cx2 = Context::from_waker(&waker2);
            let mut turn2 = pin!(engine.turn(t2));
            assert!(turn2.as_mut().poll(&mut cx2).is_pending());

            let next = counting_validated(&queued(
                holding(stock("round_robin"), 2, limits(), 4),
                json!([{ "priority": -50, "size": 4, "timeout_ms": 1000 }]),
            ));
            engine.apply(next).expect("apply");
            assert!(wake1.woke.load(Ordering::SeqCst));
            assert!(wake2.0.load(Ordering::SeqCst));
            assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
            assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
        }),
    );

    // 5. hand_evicted_room drops Wakes from Tickets::handed after releasing listed.lock_handoff().
    run_bounded(
        "handed",
        Box::new(move || {
            let noop = Waker::noop();
            let mut noop_cx = Context::from_waker(noop);
            let raw = pool(2);
            let w_a = Arc::clone(&raw[0]);
            let w_b = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
            let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_a), Arc::clone(&w_b)]);
            let members = PublishedList::new(Arc::clone(&list));
            let spec = putting_out(holding(
                serde_json::from_value(json!({
                    "apiVersion": "smg.policy/v1",
                    "generation": 1,
                    "profiles": {
                        "p": {
                            "filter": ["healthy", "not-overloaded", "not-tried"],
                            "pick": "random"
                        }
                    },
                    "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
                }))
                .expect("handed policy spec"),
                1,
                json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                4,
            ));
            let engine = counting_hosted(&spec);
            let place = |priority: i32, ticket: Option<Ticket>| {
                engine.place(&request(
                    priority,
                    0,
                    ticket,
                    WorkerLists::Single(members.lent()),
                ))
            };
            drop(place(-100, None).expect("staffs pool"));

            let g_b1 = Placed::from(Arc::clone(&w_b)).guard(None);
            let g_b2 = Placed::from(Arc::clone(&w_b)).guard(None);
            let (batch_res, batch_preempted) = engine.preemptible(|| place(-100, None));
            let batch_p = batch_res.expect("batch places on w_a");
            assert!(Arc::ptr_eq(&batch_p.worker, &w_a));
            let batch_side = Box::new(batch_p.kept().sides().0);
            let batch_placed = Placed::by_engine(Arc::clone(&w_a), Some(batch_side), None);
            let batch_g1 = batch_placed.guard(None);
            let end_batch = RequestEnd::of(&batch_g1);
            assert!(!end_batch.is_empty());
            let batch_g2 = batch_placed.guard(None);
            assert_eq!(w_a.load(), 2);

            let batch_preempted = batch_preempted.expect("batch is listed");
            let mut batch_wait = pin!(batch_preempted.preempted());
            assert!(batch_wait.as_mut().poll(&mut noop_cx).is_pending());

            let Err(Unplaced::Held(t_evict)) = place(-5, None) else {
                panic!("high-band arrival must queue and evict the 2-guard batch");
            };
            let Poll::Ready(Unplaced::Held(t_put_back)) = batch_wait.as_mut().poll(&mut noop_cx)
            else {
                panic!("batch must be evicted");
            };
            engine.give_up(t_put_back, ReleaseReason::ClientGone);

            let wake = Arc::new(DropGuardOnWake {
                guard: parking_lot::Mutex::new(Some(batch_g2)),
                woke: AtomicBool::new(false),
            });
            let waker = Waker::from(Arc::clone(&wake));
            let mut cx = Context::from_waker(&waker);
            let mut turn_evict = pin!(engine.turn(t_evict));
            assert!(turn_evict.as_mut().poll(&mut cx).is_pending());

            // Dropping batch_g1 enters hand_evicted_room under listed.lock_handoff(); Tickets::handed
            // turns t_evict, whose waker drops batch_g2 and re-enters listed.lock_handoff().
            drop(batch_g1);
            assert!(wake.woke.load(Ordering::SeqCst), "handed waker ran");
            assert_eq!(turn_evict.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
            drop((
                place(-5, Some(t_evict)).expect("t_evict claims its handed turn"),
                end_batch,
                g_b1,
                g_b2,
            ));
        }),
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn deferred_recheck_panic_on_unbound_running_window_wakes_fifo_waiter() {
    for (reactivate, with_finite) in [(false, false), (true, false), (false, true)] {
        let load_limits = if with_finite {
            json!({
                "single": [
                    { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] },
                    { "limit": "load.max_running", "metrics": [{ "name": "candidate.in_flight" }] }
                ]
            })
        } else {
            json!({
                "single": [
                    { "limit": "load.max_running", "metrics": [{ "name": "candidate.in_flight" }] }
                ]
            })
        };
        let panic_call = if with_finite { 3 } else { 1 };
        let engine = counting_hosted(&random_spec(1, load_limits, 4));
        let windowed: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new("http://fifo-windowed:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check())
                .label("max_running_requests", "1")
                .build(),
        );
        windowed.set_status(WorkerStatus::Ready);
        let unbound: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new("http://fifo-unbound:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check())
                .build(),
        );
        unbound.set_status(WorkerStatus::Ready);

        let repub_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unbound)]);
        let kept_repub = reactivate.then(|| {
            let first_pub = PublishedList::new(Arc::clone(&repub_list));
            let booked = engine
                .place(&request(
                    -100,
                    0,
                    None,
                    WorkerLists::Single(first_pub.lent()),
                ))
                .expect("staffs unbound before retirement")
                .kept();
            let next_pub = PublishedList::new(Arc::clone(&repub_list));
            drop(first_pub);
            engine.sweep(tokio::time::Instant::now().into_std());
            (booked, next_pub)
        });

        let w0_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&windowed)]);
        let w0_pub = PublishedList::new(Arc::clone(&w0_list));
        let g0 = placed_guard(
            engine
                .place(&request(-100, 0, None, WorkerLists::Single(w0_pub.lent())))
                .expect("fills windowed worker"),
        );
        let Err(Unplaced::Held(ticket)) =
            engine.place(&request(-100, 0, None, WorkerLists::Single(w0_pub.lent())))
        else {
            panic!("second arrival must queue behind saturated windowed worker");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        let fresh_pub = (!reactivate).then(|| {
            let both: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&windowed), Arc::clone(&unbound)]);
            PublishedList::new(both)
        });
        let join_pub = kept_repub
            .as_ref()
            .map(|(_, next_pub)| next_pub)
            .or(fresh_pub.as_ref())
            .expect("join list");

        let drop_guard = RefCell::new(Some(Placed::from(Arc::clone(&unbound)).guard(None)));
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicU32::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let target_url = unbound.url().to_owned();
        let _hook = on_worker_load(move |worker| {
            if worker.url() == target_url && armed_cb.load(Ordering::SeqCst) {
                let n = calls_cb.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    drop(drop_guard.borrow_mut().take());
                } else if n == panic_call {
                    panic_any("unbound running-window rule panics in deferred recheck");
                }
            }
        });

        let above_band = engine
            .place(&request(0, 0, None, WorkerLists::Single(join_pub.lent())))
            .expect("above-band arrival staffs join_pub")
            .kept();
        assert_eq!(calls.load(Ordering::SeqCst), panic_call + 1);
        if with_finite {
            assert!(
                !woke.0.load(Ordering::SeqCst),
                "finite candidate.in_flight rule closed room; FIFO ticket must not wake"
            );
            assert!(turn.as_mut().poll(&mut cx).is_pending());
            armed.store(false, Ordering::SeqCst);
            engine.sweep(tokio::time::Instant::now().into_std());
            assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        } else {
            assert!(
                woke.0.load(Ordering::SeqCst),
                "unbound RunningWindow member must wake waiting FIFO ticket immediately \
                 (reactivate={reactivate})"
            );
            assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        }
        engine.give_up(ticket, ReleaseReason::ClientGone);
        drop((above_band, g0, kept_repub));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_returning_turn_rechecks_capacity_and_guards_unbook_refresh() {
    use std::sync::{atomic::AtomicUsize, Mutex as StdMutex};

    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    assert!(custom.runtime_state().is_none());
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom)]);
    let members = PublishedList::new(list);
    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine = counting_hosted(&spec);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs unobservable worker at 0/1"));
    let g1 = Placed::from(Arc::clone(&custom)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("must hold behind classic guard");
    };
    let mut turn = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut noop_cx).is_pending());

    drop(g1);
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("second arrival queues behind t1 while waking t1");
    };
    assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g2 = Arc::new(StdMutex::new(Some(
        Placed::from(Arc::clone(&custom)).guard(None),
    )));
    assert_eq!(custom.load(), 1);
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");
    let closed_at_deferred = Arc::new(AtomicBool::new(false));
    let rechecks = Arc::new(AtomicUsize::new(0));
    fn arm_recheck<T: Send + 'static>(
        rechecks: Arc<AtomicUsize>,
        g2: Arc<StdMutex<Option<T>>>,
        room: Arc<LoadLimits>,
        engine: &'static InProcess,
        closed_at_deferred: Arc<AtomicBool>,
    ) {
        at_the_unobservable_recheck(move |_| {
            let n = rechecks.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 2 {
                closed_at_deferred.store(
                    !room.open() && room.unbooking_closed() && stood(engine).1 == 0,
                    Ordering::SeqCst,
                );
                // Drop g2 inside the deferred refresh so only it wakes t1_again.
                drop(g2.lock().expect("g2 lock").take());
            } else if n < 2 {
                arm_recheck(
                    Arc::clone(&rechecks),
                    Arc::clone(&g2),
                    Arc::clone(&room),
                    engine,
                    Arc::clone(&closed_at_deferred),
                );
            }
        });
    }
    arm_recheck(
        Arc::clone(&rechecks),
        Arc::clone(&g2),
        Arc::clone(&room),
        engine,
        Arc::clone(&closed_at_deferred),
    );
    let Err(Unplaced::Held(t1_again)) = place(Some(t1)) else {
        panic!(
            "returning turn in unobservable room must not over-admit when sole slot was reclaimed"
        );
    };
    assert_eq!(t1_again.id, t1.id);
    assert_eq!(
        rechecks.load(Ordering::SeqCst),
        1,
        "returning turn must defer release_left refresh off the request path"
    );
    assert!(
        !room.open() && room.unbooking_closed() && stood(engine).1 == 0,
        "latch must stay closed with turn released until deferred refresh runs"
    );

    let mut turn_again = pin!(engine.turn(t1_again));
    assert!(
        turn_again.as_mut().poll(&mut noop_cx).is_pending(),
        "t1_again must wait until deferred refresh runs"
    );

    engine.wake_tickets(Instant::now());
    assert_eq!(rechecks.load(Ordering::SeqCst), 2);
    assert!(
        closed_at_deferred.load(Ordering::SeqCst),
        "deferred refresh must run under closed hold with turn already released"
    );
    assert!(
        g2.lock().expect("g2 lock").is_none(),
        "g2 must have been dropped inside the deferred refresh"
    );
    assert_eq!(
        turn_again.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "deferred refresh must wake t1_again without an extra arrival"
    );
    drop(place(Some(t1_again)).expect("t1_again places once g2 ended inside deferred refresh"));
    engine.give_up(t2, ReleaseReason::ClientGone);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn returning_turn_waits_again_while_unbooking_hold_is_active() {
    let raw = pool(1);
    let custom = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom)]);
    let members = PublishedList::new(list);
    let spec = random_spec(
        1,
        json!({ "single": [{
            "limit": 2,
            "metrics": [{ "name": "candidate.in_flight" }],
            "reopen_at_percent": 100,
        }] }),
        4,
    );
    let engine = counting_hosted(&spec);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs unobservable worker at 0/2"));
    let g1 = Placed::from(Arc::clone(&custom)).guard(None);
    let g2 = Placed::from(Arc::clone(&custom)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("must hold at 2/2");
    };
    let mut turn = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut noop_cx).is_pending());

    drop(g1);
    engine.sweep(Instant::now());
    assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");
    assert!(room.begin_unbook_hold());
    let res = place(Some(t1));
    room.end_unbook_hold();
    let Err(Unplaced::Held(t1_again)) = res else {
        panic!("returning turn must not pass while unbooking hold is active");
    };
    assert_eq!(t1_again.id, t1.id);

    engine.sweep(Instant::now());
    let mut turn_again = pin!(engine.turn(t1_again));
    assert_eq!(
        turn_again.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now)
    );
    drop(place(Some(t1_again)).expect("t1_again places once unbooking hold lifts"));
    drop(g2);
}

#[tokio::test(flavor = "current_thread")]
async fn requeue_wake_defers_reentrant_load_panic_destructor_past_file_lock() {
    struct GiveUpOnDrop {
        engine: &'static InProcess,
        other: Ticket,
        dropped_unlocked: Arc<AtomicBool>,
        saw_locked: Arc<AtomicBool>,
    }
    impl Drop for GiveUpOnDrop {
        fn drop(&mut self) {
            if self.engine.tickets.file_locked() {
                self.saw_locked.store(true, Ordering::SeqCst);
                return;
            }
            self.engine.give_up(self.other, ReleaseReason::ClientGone);
            self.dropped_unlocked.store(true, Ordering::SeqCst);
        }
    }

    let load_limits = json!({ "single": [{
        "limit": 4,
        "metrics": [{ "name": "candidate.in_flight" }],
        "reopen_at_percent": 100,
    }] });
    let queues = json!([
        {
            "priority": -100,
            "size": 4,
            "timeout_ms": 60_000,
            "limit_percent": 50,
            "order": "fifo",
        },
        {
            "priority": -10,
            "size": 4,
            "timeout_ms": 60_000,
            "starvation_threshold_ms": 59_000,
            "limit_percent": 100,
            "order": "first-fit",
        },
    ]);
    let doc = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&doc);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(0, None).expect("staffs observable worker"));
    let g1 = Placed::from(Arc::clone(&list[0])).guard(None);
    let g2 = Placed::from(Arc::clone(&list[0])).guard(None);
    let Err(Unplaced::Held(t_low)) = place(-100, None) else {
        panic!("t_low must hold at 2/4 (50% band closed)");
    };
    let mut turn_low = pin!(engine.turn(t_low));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_low.as_mut().poll(&mut noop_cx).is_pending());

    drop(g2);
    assert_eq!(turn_low.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    // Close level 1 (2/4) while level 0 stays open behind t_low's turn.
    let g3 = Placed::from(Arc::clone(&list[0])).guard(None);
    let Err(Unplaced::Held(t_high)) = place(-10, None) else {
        panic!("t_high must wait behind t_low's turn");
    };
    let Err(Unplaced::Held(t_other)) = place(-100, None) else {
        panic!("t_other must wait behind t_high");
    };

    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let dropped_cb = Arc::clone(&dropped_unlocked);
    let saw_locked_cb = Arc::clone(&saw_locked);
    let _hook = on_worker_load(move |_| {
        if armed_cb.swap(false, Ordering::SeqCst) {
            panic_any(GiveUpOnDrop {
                engine,
                other: t_other,
                dropped_unlocked: Arc::clone(&dropped_cb),
                saw_locked: Arc::clone(&saw_locked_cb),
            });
        }
    });
    let res = place(-100, Some(t_low)).map(|_| ());
    drop(_hook);

    assert!(
        !saw_locked.load(Ordering::SeqCst),
        "load-panic payload dropped while Tickets::file was still locked"
    );
    assert!(
        dropped_unlocked.load(Ordering::SeqCst),
        "reentrant GiveUpOnDrop destructor must have run after unlock"
    );
    let Err(Unplaced::Held(t_low_again)) = res else {
        panic!("stale low-band turn must requeue when 50% band level is closed: {res:?}");
    };
    assert_eq!(t_low_again.id, t_low.id);
    assert!(
        engine.tickets.waiter(t_other.id).is_none(),
        "reentrant give_up must have removed t_other"
    );
    engine.give_up(t_low_again, ReleaseReason::ClientGone);
    engine.give_up(t_high, ReleaseReason::ClientGone);
    drop((g1, g3));
}

struct ReentrantGiveUp {
    engine: &'static InProcess,
    other: Ticket,
    dropped_unlocked: Arc<AtomicBool>,
    saw_locked: Arc<AtomicBool>,
}

impl Drop for ReentrantGiveUp {
    fn drop(&mut self) {
        if self.engine.tickets.file_locked() {
            self.saw_locked.store(true, Ordering::SeqCst);
            return;
        }
        self.engine.give_up(self.other, ReleaseReason::ClientGone);
        self.dropped_unlocked.store(true, Ordering::SeqCst);
    }
}

fn first_fit_tokens_in_flight_limits() -> Value {
    json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": "candidate.in_flight", "multiplier": 10.0 },
            ],
        }]
    })
}

fn open_first_fit_in_flight_bed(
    gen_num: u64,
    preempt: bool,
) -> (
    &'static InProcess,
    PublishedList,
    Placement<'static>,
    Vec<Ticket>,
) {
    let load_limits = first_fit_tokens_in_flight_limits();
    let low_q = json!({
        "priority": -100,
        "size": 4,
        "timeout_ms": 600_000,
    });
    let mid_q = json!({
        "priority": -50,
        "size": 4,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    });
    let mut main_q = json!({
        "priority": -10,
        "size": 6,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    });
    if preempt {
        main_q["can_preempt"] = json!(true);
    }
    let queues = json!([low_q, mid_q, main_q]);
    let doc = queued(
        holding(stock("round_robin"), gen_num, load_limits, 8),
        queues,
    );
    let engine = counting_hosted(&doc);
    let members = PublishedList::new(pool(1));
    let ids = [7_u32; 100];
    let place_tok = |priority: i32, tokens: usize| {
        let mut p = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
            .expect("room");
        p.sent(Side::Single);
        p
    };
    // 50 sent + 10 in_flight each => 120 >= 100 (full) so tickets wait.
    let kept = place_tok(0, 50);
    let dropped = place_tok(0, 50);
    let mut held = Vec::new();
    for _ in 0..3 {
        let Err(Unplaced::Held(t)) = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..50]),
                    ..Prompt::NONE
                },
                ..request(-10, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(|_| ())
        else {
            panic!("50-token ticket must wait while worker is full");
        };
        held.push(t);
    }
    // Dropping half leaves 60/100 (open, free == 1) while 60 + 60 > 100 keeps tickets waiting.
    drop(dropped);
    (engine, members, kept, held)
}

fn arm_reentrant_give_up(
    engine: &'static InProcess,
    other: Ticket,
) -> (impl Drop, Arc<AtomicBool>, Arc<AtomicBool>) {
    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let armed = Arc::new(AtomicBool::new(true));
    let dropped_cb = Arc::clone(&dropped_unlocked);
    let saw_locked_cb = Arc::clone(&saw_locked);
    let hook = on_worker_load(move |_| {
        if engine.tickets.file_locked() && armed.swap(false, Ordering::SeqCst) {
            panic_any(ReentrantGiveUp {
                engine,
                other,
                dropped_unlocked: Arc::clone(&dropped_cb),
                saw_locked: Arc::clone(&saw_locked_cb),
            });
        }
    });
    (hook, saw_locked, dropped_unlocked)
}

fn assert_dropped_unlocked(
    label: &str,
    engine: &'static InProcess,
    other: Ticket,
    saw_locked: &AtomicBool,
    dropped_unlocked: &AtomicBool,
) {
    assert!(
        !saw_locked.load(Ordering::SeqCst),
        "{label}: load-panic payload dropped while Tickets::file was still locked"
    );
    assert!(
        dropped_unlocked.load(Ordering::SeqCst),
        "{label}: reentrant GiveUp destructor must run after unlock"
    );
    assert!(
        engine.tickets.waiter(other.id).is_none(),
        "{label}: reentrant give_up must have removed t_other"
    );
}

#[derive(Clone, Copy)]
enum WakePanicMode {
    Reported,
    Woken,
    WakeOne,
    Sweep,
}

impl WakePanicMode {
    const fn label(self) -> &'static str {
        match self {
            Self::Reported => "reported",
            Self::Woken => "woken",
            Self::WakeOne => "wake_one",
            Self::Sweep => "sweep",
        }
    }
}

fn assert_wake_or_sweep_defers_load_panic(mode: WakePanicMode) {
    let (engine, _members, kept, held) = open_first_fit_in_flight_bed(1, false);
    let [t1, t_other, t_extra] = [held[0], held[1], held[2]];
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
    let now = Instant::now();
    let (hook, saw_locked, dropped_unlocked) = arm_reentrant_give_up(engine, t_other);
    match mode {
        WakePanicMode::Reported => engine.tickets.reported(&*doc, now),
        WakePanicMode::Woken => engine.tickets.woken(&*doc, now),
        WakePanicMode::WakeOne => engine.tickets.wake_one((&room, MODEL), &*doc, now),
        WakePanicMode::Sweep => engine.tickets.sweep(&*doc, now),
    }
    drop(hook);
    assert_dropped_unlocked(
        mode.label(),
        engine,
        t_other,
        &saw_locked,
        &dropped_unlocked,
    );
    engine.give_up(t1, ReleaseReason::ClientGone);
    engine.give_up(t_extra, ReleaseReason::ClientGone);
    drop(kept);
}

#[test]
fn reported_defers_reentrant_load_panic_past_file_lock() {
    assert_wake_or_sweep_defers_load_panic(WakePanicMode::Reported);
}

#[test]
fn woken_defers_reentrant_load_panic_past_file_lock() {
    assert_wake_or_sweep_defers_load_panic(WakePanicMode::Woken);
}

#[test]
fn wake_deferred_orders_defers_reentrant_load_panic_past_file_lock() {
    let load_limits = first_fit_tokens_in_flight_limits();
    let queues = json!([
        {
            "priority": -50,
            "size": 6,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": "first-fit",
        },
        {
            "priority": -10,
            "size": 6,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": "first-fit",
        },
    ]);
    let doc = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&doc);
    let members = PublishedList::new(pool(2));
    let ids = [7_u32; 100];
    let place_on = |at: usize, priority: i32, tokens: usize| {
        let on_one = |worker: &dyn Worker| worker.url() == url(at);
        let mut p = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                admits: Some(&on_one),
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
            .expect("room");
        p.sent(Side::Single);
        p
    };
    let ask = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let kept = [place_on(0, 0, 50), place_on(1, 0, 50)];
    let dropped = [place_on(0, 0, 50), place_on(1, 0, 50)];
    let Err(Unplaced::Held(t_hi1)) = ask(-10, 10, None).map(|_| ()) else {
        panic!("t_hi1 must wait");
    };
    let Err(Unplaced::Held(t_low1)) = ask(-50, 50, None).map(|_| ()) else {
        panic!("t_low1 must wait");
    };
    let Err(Unplaced::Held(t_other)) = ask(-50, 50, None).map(|_| ()) else {
        panic!("t_other must wait");
    };
    let doc_in_force = engine.in_force();
    let room = Rooms::room(&*doc_in_force, "batch", MODEL, FIRST).expect("room");
    // Reopen both workers at 60/100 without waking t_hi1 yet, so t_hi2 triggers fits_behind -> defer_order.
    room.mark_unobservable_stale();
    assert!(room.begin_unbook_hold());
    drop(dropped);
    let _ = room.end_unbook_hold_quiet();
    let admitted = doc_in_force.spec.engine().admitted().expect("admitted");
    let _ = admitted.recheck_unobservable_in_flight(&room);
    let Err(Unplaced::Held(t_hi2)) = ask(-10, 10, None).map(|_| ()) else {
        panic!("t_hi2 must file behind t_hi1 and trigger fits_behind");
    };
    let mut p_hi1 = ask(-10, 10, Some(t_hi1))
        .map(Placement::kept)
        .expect("t_hi1 turned");
    p_hi1.sent(Side::Single);
    let mut p_hi2 = ask(-10, 10, Some(t_hi2))
        .map(Placement::kept)
        .expect("t_hi2 turned");
    p_hi2.sent(Side::Single);

    let (hook, saw_locked, dropped_unlocked) = arm_reentrant_give_up(engine, t_other);
    engine.wake_tickets(Instant::now());
    drop(hook);
    assert_dropped_unlocked(
        "wake_deferred_orders",
        engine,
        t_other,
        &saw_locked,
        &dropped_unlocked,
    );
    engine.give_up(t_low1, ReleaseReason::ClientGone);
    drop((kept, p_hi1, p_hi2));
}

#[test]
fn wake_one_defers_reentrant_load_panic_past_file_lock() {
    assert_wake_or_sweep_defers_load_panic(WakePanicMode::WakeOne);
}

#[test]
fn sweep_defers_reentrant_load_panic_past_file_lock() {
    assert_wake_or_sweep_defers_load_panic(WakePanicMode::Sweep);
}

#[derive(Clone, Copy)]
enum ReleasePanicMode {
    GiveUp,
    GiveUpUntaken,
    Waited,
}

impl ReleasePanicMode {
    const fn label(self) -> &'static str {
        match self {
            Self::GiveUp => "give_up",
            Self::GiveUpUntaken => "give_up_untaken",
            Self::Waited => "waited",
        }
    }
}

fn assert_release_defers_load_panic(mode: ReleasePanicMode) {
    let (engine, _members, kept, held) = open_first_fit_in_flight_bed(1, false);
    let [t_leave, t_stay, t_other] = [held[0], held[1], held[2]];
    let doc = engine.in_force();
    let now = Instant::now();
    let (hook, saw_locked, dropped_unlocked) = arm_reentrant_give_up(engine, t_other);
    match mode {
        ReleasePanicMode::GiveUp => assert!(engine.tickets.give_up(t_leave.id, &*doc, now)),
        ReleasePanicMode::GiveUpUntaken => {
            assert!(engine.tickets.give_up_untaken(t_leave.id, &*doc, now));
        }
        ReleasePanicMode::Waited => {
            let _ = engine.tickets.waited(t_leave.id, &*doc, now);
        }
    }
    drop(hook);
    assert_dropped_unlocked(
        mode.label(),
        engine,
        t_other,
        &saw_locked,
        &dropped_unlocked,
    );
    engine.give_up(t_stay, ReleaseReason::ClientGone);
    drop(kept);
}

#[test]
fn give_up_defers_reentrant_load_panic_past_file_lock() {
    assert_release_defers_load_panic(ReleasePanicMode::GiveUp);
}

#[test]
fn give_up_untaken_defers_reentrant_load_panic_past_file_lock() {
    assert_release_defers_load_panic(ReleasePanicMode::GiveUpUntaken);
}

#[test]
fn waited_defers_reentrant_load_panic_past_file_lock() {
    assert_release_defers_load_panic(ReleasePanicMode::Waited);
}

#[test]
fn handed_defers_reentrant_load_panic_past_file_lock() {
    let load_limits = first_fit_tokens_in_flight_limits();
    let queues = json!([
        {
            "priority": -100,
            "size": 4,
            "timeout_ms": 600_000,
            "preemptible": "before_first_byte",
        },
        {
            "priority": -10,
            "size": 6,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": "first-fit",
            "can_preempt": true,
        },
    ]);
    let doc = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&doc);
    let members = PublishedList::new(pool(1));
    let ids = [7_u32; 100];
    let mut unheld = engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..50]),
                ..Prompt::NONE
            },
            ..request(0, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
        .expect("room");
    unheld.sent(Side::Single);
    let (victim, wait) = engine.preemptible(|| {
        engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..50]),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    });
    let mut victim = victim.expect("room");
    victim.sent(Side::Single);
    let _wait = wait.expect("listed");
    // 30 sent + 10 in_flight fits beside 60/100 once the 50-token victim leaves.
    let Err(Unplaced::Held(t1)) = engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..30]),
                ..Prompt::NONE
            },
            ..request(-10, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(|_| ())
    else {
        panic!("t1 must wait and evict victim");
    };
    let Err(Unplaced::Held(t_other)) = engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..30]),
                ..Prompt::NONE
            },
            ..request(-10, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(|_| ())
    else {
        panic!("t_other must wait");
    };
    let (hook, saw_locked, dropped_unlocked) = arm_reentrant_give_up(engine, t_other);
    drop(victim);
    drop(hook);
    assert_dropped_unlocked("handed", engine, t_other, &saw_locked, &dropped_unlocked);
    engine.give_up(t1, ReleaseReason::ClientGone);
    drop(unheld);
}

#[test]
fn filed_back_defers_reentrant_load_panic_past_file_lock() {
    use crate::engine::{
        framework::admission::{put_out::Carried, Part},
        in_process::tickets::PutBack,
    };

    let (engine, _members, kept, held) = open_first_fit_in_flight_bed(1, false);
    let [t_back, t_other, t_extra] = [held[0], held[1], held[2]];
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
    let back = PutBack {
        room: &room,
        lent: Some(&*room),
        model: MODEL,
        band: -10,
        part: Part::default(),
        pools: FIRST,
        carried: Carried::default(),
    };
    let (hook, saw_locked, dropped_unlocked) = arm_reentrant_give_up(engine, t_other);
    engine
        .tickets
        .filed_back(t_back.id, &back, &*doc, Instant::now());
    drop(hook);
    assert_dropped_unlocked(
        "filed_back",
        engine,
        t_other,
        &saw_locked,
        &dropped_unlocked,
    );
    engine.give_up(t_back, ReleaseReason::ClientGone);
    engine.give_up(t_extra, ReleaseReason::ClientGone);
    drop(kept);
}

#[test]
fn pushing_applied_defers_reentrant_load_panic_past_file_lock() {
    let (engine, _members, kept, held) = open_first_fit_in_flight_bed(1, false);
    let [t1, t_other, t_extra] = [held[0], held[1], held[2]];
    let doc = engine.in_force();
    let (hook, saw_locked, dropped_unlocked) = arm_reentrant_give_up(engine, t_other);
    let push = engine.tickets.pushing();
    let _wakes = push.applied(&*doc, Instant::now());
    drop(hook);
    assert_dropped_unlocked("applied", engine, t_other, &saw_locked, &dropped_unlocked);
    engine.give_up(t1, ReleaseReason::ClientGone);
    engine.give_up(t_extra, ReleaseReason::ClientGone);
    drop(kept);
}

#[derive(Clone, Copy)]
enum ListedPanicMode {
    Direct,
    Nested,
    WakeOrdersSeekAll,
    SweepSeekAll,
}

impl ListedPanicMode {
    const fn label(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Nested => "nested",
            Self::WakeOrdersSeekAll => "wake_orders_seek_all",
            Self::SweepSeekAll => "sweep_seek_all",
        }
    }
}

fn assert_listed_load_panic_deferred(mode: ListedPanicMode) {
    use crate::engine::framework::admission::{DeferredPayloads, LoadDefer, Part, FIRST};

    struct ReentrantSweep {
        engine: &'static InProcess,
        room: Arc<LoadLimits>,
        saw_listed_locked: Arc<AtomicBool>,
        saw_file_locked: Arc<AtomicBool>,
        dropped_unlocked: Arc<AtomicBool>,
    }
    impl Drop for ReentrantSweep {
        fn drop(&mut self) {
            if self.room.listed_locked() {
                self.saw_listed_locked.store(true, Ordering::SeqCst);
                return;
            }
            if self.engine.tickets.file_locked() {
                self.saw_file_locked.store(true, Ordering::SeqCst);
                return;
            }
            let _ = self.engine.admitted_swept(Instant::now());
            self.dropped_unlocked.store(true, Ordering::SeqCst);
        }
    }

    let load_limits = json!({
        "single": [{
            "limit": 2,
            "metrics": [{ "name": "candidate.in_flight" }],
        }],
    });
    let queues = json!([
        {
            "priority": -100,
            "size": 4,
            "timeout_ms": 600_000,
            "preemptible": "before_first_byte",
        },
        {
            "priority": -10,
            "size": 4,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": "first-fit",
            "can_preempt": true,
        },
    ]);
    let doc = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&doc);
    let members = PublishedList::new(pool(1));
    let victims: Vec<_> = (0..2)
        .map(|_| {
            let (p, wait) = engine.preemptible(|| {
                engine
                    .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
                    .map(Placement::kept)
            });
            (placed_guard(p.expect("room")), wait.expect("victim listed"))
        })
        .collect();
    let doc_in_force = engine.in_force();
    let room = Rooms::room(&*doc_in_force, "batch", MODEL, FIRST).expect("room");

    let saw_listed = Arc::new(AtomicBool::new(false));
    let saw_file = Arc::new(AtomicBool::new(false));
    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    let armed = Arc::new(AtomicBool::new(true));

    let make_hook = |room: Arc<LoadLimits>,
                     armed: Arc<AtomicBool>,
                     saw_listed: Arc<AtomicBool>,
                     saw_file: Arc<AtomicBool>,
                     dropped_unlocked: Arc<AtomicBool>| {
        on_worker_load(move |_| {
            if room.listed_locked() && armed.swap(false, Ordering::SeqCst) {
                panic_any(ReentrantSweep {
                    engine,
                    room: Arc::clone(&room),
                    saw_listed_locked: Arc::clone(&saw_listed),
                    saw_file_locked: Arc::clone(&saw_file),
                    dropped_unlocked: Arc::clone(&dropped_unlocked),
                });
            }
        })
    };

    let label = mode.label();
    match mode {
        ListedPanicMode::Direct => {
            let hook = make_hook(
                Arc::clone(&room),
                Arc::clone(&armed),
                Arc::clone(&saw_listed),
                Arc::clone(&saw_file),
                Arc::clone(&dropped_unlocked),
            );
            let _ = room.put_out_checked((-10, false), Some((Part::default(), FIRST)), true);
            drop(hook);
        }
        ListedPanicMode::Nested => {
            let hook = make_hook(
                Arc::clone(&room),
                Arc::clone(&armed),
                Arc::clone(&saw_listed),
                Arc::clone(&saw_file),
                Arc::clone(&dropped_unlocked),
            );
            let mut outer = DeferredPayloads::default();
            {
                let _outer_guard = LoadDefer::enter(&mut outer);
                let _ = room.put_out_checked((-10, false), Some((Part::default(), FIRST)), true);
                assert!(
                    !dropped_unlocked.load(Ordering::SeqCst),
                    "nested: inner put_out_checked guard must not drop payload before outer guard ends"
                );
            }
            drop(outer);
            drop(hook);
        }
        ListedPanicMode::WakeOrdersSeekAll | ListedPanicMode::SweepSeekAll => {
            // Hold unbooking across filing so the waiting head marks Seek::Deferred for seek_all.
            room.mark_unobservable_stale();
            assert!(room.begin_unbook_hold());
            let Err(Unplaced::Held(t_high)) = engine
                .place(&request(-10, 0, None, WorkerLists::Single(members.lent())))
                .map(|_| ())
            else {
                panic!("{label}: arrival must wait while worker is full");
            };
            let _ = room.end_unbook_hold_quiet();
            let admitted = doc_in_force.spec.engine().admitted().expect("admitted");
            let _ = admitted.recheck_unobservable_in_flight(&room);
            let hook = make_hook(
                Arc::clone(&room),
                Arc::clone(&armed),
                Arc::clone(&saw_listed),
                Arc::clone(&saw_file),
                Arc::clone(&dropped_unlocked),
            );
            if matches!(mode, ListedPanicMode::WakeOrdersSeekAll) {
                engine.tickets.reported(&*doc_in_force, Instant::now());
            } else {
                engine.tickets.sweep(&*doc_in_force, Instant::now());
            }
            drop(hook);
            engine.give_up(t_high, ReleaseReason::ClientGone);
        }
    }

    assert!(
        !saw_listed.load(Ordering::SeqCst),
        "{label}: victim load-panic payload dropped while shard.listed was still locked"
    );
    assert!(
        !saw_file.load(Ordering::SeqCst),
        "{label}: victim load-panic payload dropped while Tickets::file was still locked"
    );
    assert!(
        dropped_unlocked.load(Ordering::SeqCst),
        "{label}: reentrant ReentrantSweep destructor must have run after locks released"
    );
    drop(victims);
}

#[test]
fn put_out_checked_defers_reentrant_load_panic_past_listed_lock() {
    assert_listed_load_panic_deferred(ListedPanicMode::Direct);
    assert_listed_load_panic_deferred(ListedPanicMode::Nested);
}

#[test]
fn wake_orders_seek_all_defers_reentrant_load_panic_past_listed_lock() {
    assert_listed_load_panic_deferred(ListedPanicMode::WakeOrdersSeekAll);
}

#[test]
fn sweep_seek_all_defers_reentrant_load_panic_past_listed_lock() {
    assert_listed_load_panic_deferred(ListedPanicMode::SweepSeekAll);
}

fn run_bounded_sync(what: &'static str, body: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    let worker = thread::spawn(move || {
        body();
        let _ = tx.send(());
    });
    match rx.recv_timeout(Duration::from_secs(60)) {
        Ok(()) => worker.join().expect("bounded test thread exited cleanly"),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!(
                "{what} deadlocked on reentrant load-panic payload: timed out waiting on channel"
            );
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            if let Err(payload) = worker.join() {
                std::panic::resume_unwind(payload);
            }
            panic!("{what} exited without sending completion");
        }
    }
}

#[test]
fn hand_evicted_room_defers_reentrant_load_panic_past_handoff_lock() {
    run_bounded_sync("hand_evicted_room", || {
        struct DropSecondGuard {
            second: Option<WorkerLoadGuard>,
            dropped_unlocked: Arc<AtomicBool>,
        }
        impl Drop for DropSecondGuard {
            fn drop(&mut self) {
                drop(self.second.take());
                self.dropped_unlocked.store(true, Ordering::SeqCst);
            }
        }

        let noop = Waker::noop();
        let mut noop_cx = Context::from_waker(noop);
        let raw = pool(2);
        let w_a = Arc::clone(&raw[0]);
        let w_b = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_a), Arc::clone(&w_b)]);
        let members = PublishedList::new(Arc::clone(&list));
        let queues = json!([
            {
                "priority": -100,
                "size": 4,
                "timeout_ms": 600_000,
                "preemptible": "before_first_byte",
            },
            {
                "priority": -10,
                "size": 4,
                "timeout_ms": 600_000,
                "starvation_threshold_ms": 599_999,
                "order": "first-fit",
                "can_preempt": true,
            },
        ]);
        let load_limits = json!({
            "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }]
        });
        let doc = queued(holding(stock("round_robin"), 1, load_limits, 4), queues);
        let engine = counting_hosted(&doc);
        let place = |priority: i32| {
            engine.place(&request(
                priority,
                0,
                None,
                WorkerLists::Single(members.lent()),
            ))
        };
        drop(place(-100).expect("staffs pool"));

        let g_b1 = Placed::from(Arc::clone(&w_b)).guard(None);
        let g_b2 = Placed::from(Arc::clone(&w_b)).guard(None);
        let (batch_res, batch_preempted) = engine.preemptible(|| place(-100));
        let batch_p = batch_res.expect("batch places on w_a");
        assert!(Arc::ptr_eq(&batch_p.worker, &w_a));
        let batch_side = Box::new(batch_p.kept().sides().0);
        let batch_placed = Placed::by_engine(Arc::clone(&w_a), Some(batch_side), None);
        let batch_g1 = batch_placed.guard(None);
        let batch_g2 = batch_placed.guard(None);
        assert_eq!(w_a.load(), 2);

        let batch_preempted = batch_preempted.expect("batch is listed");
        let t_evict = {
            let mut batch_wait = pin!(batch_preempted.preempted());
            assert!(batch_wait.as_mut().poll(&mut noop_cx).is_pending());

            let Err(Unplaced::Held(t_evict)) = place(-10) else {
                panic!("high-band arrival must queue and evict the 2-guard batch");
            };
            let Poll::Ready(Unplaced::Held(t_put_back)) = batch_wait.as_mut().poll(&mut noop_cx)
            else {
                panic!("batch must be evicted");
            };
            engine.give_up(t_put_back, ReleaseReason::ClientGone);
            t_evict
        };

        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let dropped_cb = Arc::clone(&dropped_unlocked);
        let second = parking_lot::Mutex::new(Some(batch_g2));
        let hook = on_worker_load(move |_| {
            if engine.tickets.file_locked() {
                if let Some(g2) = second.lock().take() {
                    panic_any(DropSecondGuard {
                        second: Some(g2),
                        dropped_unlocked: Arc::clone(&dropped_cb),
                    });
                }
            }
        });
        drop(batch_g1);
        drop(hook);

        assert!(
            dropped_unlocked.load(Ordering::SeqCst),
            "hand_evicted_room: second-guard destructor must run after handoff lock releases"
        );
        engine.give_up(t_evict, ReleaseReason::ClientGone);
        drop((batch_preempted, g_b1, g_b2));
    });
}

#[test]
fn put_back_defers_reentrant_load_panic_past_back_oncelock() {
    use crate::engine::Preemptible;

    run_bounded_sync("put_back", || {
        struct ReentrantPreempted {
            preempted: Arc<Preemptible>,
            nested_result: Arc<parking_lot::Mutex<Option<Unplaced>>>,
            dropped_unlocked: Arc<AtomicBool>,
        }
        impl Drop for ReentrantPreempted {
            fn drop(&mut self) {
                let noop = Waker::noop();
                let mut cx = Context::from_waker(noop);
                let mut wait = pin!(self.preempted.preempted());
                let Poll::Ready(res) = wait.as_mut().poll(&mut cx) else {
                    panic!("nested preempted() must resolve immediately once OnceLock publishes");
                };
                *self.nested_result.lock() = Some(res);
                self.dropped_unlocked.store(true, Ordering::SeqCst);
            }
        }

        let load_limits = first_fit_tokens_in_flight_limits();
        let queues = json!([
            {
                "priority": -100,
                "size": 4,
                "timeout_ms": 600_000,
                "starvation_threshold_ms": 599_999,
                "order": "first-fit",
                "preemptible": "before_first_byte",
            },
            {
                "priority": -10,
                "size": 4,
                "timeout_ms": 600_000,
                "starvation_threshold_ms": 599_999,
                "order": "first-fit",
                "can_preempt": true,
            },
        ]);
        let doc = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
        let engine = counting_hosted(&doc);
        let members = PublishedList::new(pool(2));
        let ids = [7_u32; 100];
        let place_on = |at: usize, priority: i32, tokens: usize| {
            let on_one = |worker: &dyn Worker| worker.url() == url(at);
            let mut p = engine
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&ids[..tokens]),
                        ..Prompt::NONE
                    },
                    admits: Some(&on_one),
                    ..request(priority, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("room");
            p.sent(Side::Single);
            p
        };
        let kept0 = place_on(0, 0, 40);
        let (victim, wait) = engine.preemptible(|| {
            let on_zero = |worker: &dyn Worker| worker.url() == url(0);
            engine
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&ids[..60]),
                        ..Prompt::NONE
                    },
                    admits: Some(&on_zero),
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
        });
        let mut victim = victim.expect("room");
        victim.sent(Side::Single);
        let preempted = Arc::new(wait.expect("victim listed"));
        let kept1a = place_on(1, 0, 60);
        let kept1b = place_on(1, 0, 40);

        let Err(Unplaced::Held(t_evict)) = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..50]),
                    ..Prompt::NONE
                },
                ..request(-10, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(|_| ())
        else {
            panic!("t_evict must wait and evict victim on w0");
        };
        // Drop kept1b so w1 opens at 60/100 (free == 1) while t_evict (50 tokens) still waits.
        drop(kept1b);

        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let dropped_cb = Arc::clone(&dropped_unlocked);
        let nested_result = Arc::new(parking_lot::Mutex::new(None));
        let nested_cb = Arc::clone(&nested_result);
        let armed = Arc::new(AtomicBool::new(true));
        let preempted_cb = Arc::clone(&preempted);
        let hook = on_worker_load(move |_| {
            if engine.tickets.file_locked() && armed.swap(false, Ordering::SeqCst) {
                panic_any(ReentrantPreempted {
                    preempted: Arc::clone(&preempted_cb),
                    nested_result: Arc::clone(&nested_cb),
                    dropped_unlocked: Arc::clone(&dropped_cb),
                });
            }
        });

        let res = {
            let noop = Waker::noop();
            let mut cx = Context::from_waker(noop);
            let mut wait = pin!(preempted.preempted());
            let Poll::Ready(res) = wait.as_mut().poll(&mut cx) else {
                panic!("evicted victim must resolve put_back immediately");
            };
            res
        };
        drop(hook);

        assert!(
            dropped_unlocked.load(Ordering::SeqCst),
            "put_back: reentrant preempted() destructor must run after back OnceLock publishes"
        );
        let Unplaced::Held(t_back) = res else {
            panic!("put back, and not refused: {res:?}");
        };
        assert_eq!(
            *nested_result.lock(),
            Some(Unplaced::Held(t_back)),
            "put_back: nested poll must return the same held ticket as the outer poll"
        );
        engine.give_up(t_back, ReleaseReason::ClientGone);
        engine.give_up(t_evict, ReleaseReason::ClientGone);
        drop((preempted, victim, kept0, kept1a));
    });
}

fn first_fit_in_flight_spec(generation: u64, queue_size: u16) -> PolicySpec {
    let queues = json!([
        { "priority": -100, "size": 4, "timeout_ms": 600_000 },
        {
            "priority": -10,
            "size": queue_size,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": "first-fit",
        },
    ]);
    queued(
        holding(
            stock("round_robin"),
            generation,
            first_fit_tokens_in_flight_limits(),
            8,
        ),
        queues,
    )
}

fn staff_reloaded_document_behind_store(
    engine: &'static InProcess,
    list: Arc<[Arc<dyn Worker>]>,
) -> Rc<std::cell::Cell<Option<thread::JoinHandle<()>>>> {
    use crate::engine::in_process::{
        document::tests::behind_the_store, tickets::tests::at_the_file,
    };

    let handle = Rc::new(std::cell::Cell::new(None));
    let slot = Rc::clone(&handle);
    behind_the_store(move || {
        let (tx, rx) = mpsc::channel();
        // Wait until staff_pools finishes staffing gen 2 and parks at Tickets::file (held by push).
        let staffing = thread::spawn(move || {
            let members = PublishedList::new(list);
            at_the_file(move || {
                let _ = tx.send(());
            });
            let p = engine
                .place(&request(0, 0, None, WorkerLists::Single(members.lent())))
                .map(Placement::kept)
                .expect("unqueued priority staffs new generation");
            drop(p);
        });
        assert!(
            rx.recv_timeout(Duration::from_secs(30)).is_ok(),
            "staffing thread must staff gen 2 and reach Tickets::file"
        );
        slot.set(Some(staffing));
    });
    handle
}

fn assert_reload_defers_load_panic<P: Send + 'static>(
    what: &'static str,
    make_payload: impl FnOnce(&'static InProcess, Arc<AtomicBool>) -> P + Send + 'static,
    reload: impl FnOnce(&'static InProcess) + Send + 'static,
) {
    run_bounded_sync(what, move || {
        let engine = counting_hosted(&first_fit_in_flight_spec(1, 6));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let ids = [7_u32; 100];
        let place_tok = |priority: i32, tokens: usize| {
            let mut p = engine
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&ids[..tokens]),
                        ..Prompt::NONE
                    },
                    ..request(priority, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("room");
            p.sent(Side::Single);
            p
        };
        let kept = place_tok(0, 50);
        let dropped = place_tok(0, 50);
        let Err(Unplaced::Held(t1)) = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..50]),
                    ..Prompt::NONE
                },
                ..request(-10, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(|_| ())
        else {
            panic!("t1 must wait while worker is full");
        };
        drop(dropped);

        let staffing = staff_reloaded_document_behind_store(engine, Arc::clone(&list));
        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let dropped_cb = Arc::clone(&dropped_unlocked);
        // Built only inside the hook so an unfired hook leaves `dropped_unlocked` false.
        let make_payload = std::cell::Cell::new(Some(make_payload));
        let hook = on_worker_load(move |_| {
            if engine.tickets.file_locked() {
                if let Some(make) = make_payload.take() {
                    panic_any(make(engine, Arc::clone(&dropped_cb)));
                }
            }
        });
        reload(engine);
        drop(hook);
        staffing
            .take()
            .expect("behind_the_store ran")
            .join()
            .expect("staffing thread exited cleanly");

        assert!(
            dropped_unlocked.load(Ordering::SeqCst),
            "{what}: reentrant destructor must run after reload locks release"
        );
        engine.give_up(t1, ReleaseReason::ClientGone);
        drop(kept);
    });
}

#[test]
fn apply_reload_defers_reentrant_load_panic_past_telling_lock() {
    struct ReentrantJoined {
        engine: &'static InProcess,
        dropped_unlocked: Arc<AtomicBool>,
    }
    impl Drop for ReentrantJoined {
        fn drop(&mut self) {
            self.engine.joined("http://reentrant-worker:8000");
            self.dropped_unlocked.store(true, Ordering::SeqCst);
        }
    }

    assert_reload_defers_load_panic(
        "apply_reload",
        |engine, dropped_unlocked| ReentrantJoined {
            engine,
            dropped_unlocked,
        },
        |engine| {
            engine
                .apply(counting_validated(&first_fit_in_flight_spec(2, 7)))
                .expect("gen 2 applies");
        },
    );
}

#[test]
fn policy_labels_registered_defers_reentrant_load_panic_past_decided_lock() {
    use std::{collections::BTreeMap, fmt};

    use crate::engine::in_process::policy_labels::{PolicyLabelHost, PolicyLabels};

    struct ReloadHost;
    impl PolicyLabelHost for ReloadHost {
        fn respec(
            &self,
            _: &BTreeMap<String, String>,
            generation: u64,
            _: Option<(&str, &str)>,
        ) -> Option<(PolicySpec, AppliedSpec)> {
            let doc = first_fit_in_flight_spec(generation, 7);
            let spec = counting_validated(&doc);
            Some((doc, spec))
        }

        fn before_apply(&self, _: PolicySpec, _: &AppliedSpec) -> Option<PolicySpec> {
            None
        }

        fn applied(&self, _: u64, _: usize) {}

        fn stale(&self, _: Option<PolicySpec>, _: &dyn fmt::Display) {}
    }

    struct ReentrantLabelRead {
        engine: &'static InProcess,
        labels: Arc<PolicyLabels<ReloadHost>>,
        dropped_unlocked: Arc<AtomicBool>,
    }
    impl Drop for ReentrantLabelRead {
        fn drop(&mut self) {
            let _ = self
                .labels
                .places(self.engine, MODEL, "round_robin", "round_robin", false);
            self.engine.joined("http://reentrant-worker:8000");
            self.dropped_unlocked.store(true, Ordering::SeqCst);
        }
    }

    let labels = Arc::new(PolicyLabels::new(ReloadHost));
    let labels_for_payload = Arc::clone(&labels);
    assert_reload_defers_load_panic(
        "policy_labels_registered",
        move |engine, dropped_unlocked| ReentrantLabelRead {
            engine,
            labels: labels_for_payload,
            dropped_unlocked,
        },
        move |engine| {
            assert!(labels.registered(engine, MODEL, Some("round_robin")));
        },
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_waits_again_defers_refresh_and_keeps_hold_closed_until_deferred_wake() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::without_runtime_state;

    let raw = pool(2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let w1 = without_runtime_state(Arc::clone(&raw[1]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine = counting_hosted(&spec);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs both unobservable workers"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("t1 must queue at 2/2");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());

    drop(g0);
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 queues behind t1 while waking t1");
    };
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g0_late = Placed::from(Arc::clone(&w0)).guard(None);
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted exists");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");
    let _ = admitted.takes_owed();

    let wake = engine.ticket_wake();
    let mut wake_fut = pin!(wake.notified());
    assert!(wake_fut.as_mut().poll(&mut noop_cx).is_pending());

    let rechecks = Arc::new(AtomicUsize::new(0));
    fn count_rechecks(rechecks: Arc<AtomicUsize>) {
        at_the_unobservable_recheck(move |_| {
            rechecks.fetch_add(1, Ordering::SeqCst);
            count_rechecks(Arc::clone(&rechecks));
        });
    }
    count_rechecks(Arc::clone(&rechecks));

    let Err(Unplaced::Held(t1_again)) = place(Some(t1)) else {
        panic!("returning turn must wait again when both workers are full");
    };
    assert_eq!(t1_again.id, t1.id);
    assert_eq!(
        rechecks.load(Ordering::SeqCst),
        1,
        "waits_again must not run synchronous release_left refreshes on the request thread"
    );
    assert!(
        !admitted.takes_owed(),
        "deferred unbook hold must stay quiet and not set shared owes"
    );
    assert_eq!(stood(engine).1, 0);
    assert!(!room.open() && room.unbooking_closed());
    assert_eq!(
        wake_fut.as_mut().poll(&mut noop_cx),
        Poll::Ready(()),
        "waits_again must notify the deferred order wake task"
    );

    // Dropping a worker guard and running WakeOrders::Woken (no refresh) must not open prematurely.
    drop(g0_late);
    let mut turn_again = pin!(engine.turn(t1_again));
    engine.tickets.woken(&*doc, Instant::now());
    assert!(
        !room.open() && room.unbooking_closed(),
        "WakeOrders::Woken must not open the latch before refresh_unobservable runs"
    );
    assert!(turn_again.as_mut().poll(&mut noop_cx).is_pending());

    engine.wake_tickets(Instant::now());
    assert_eq!(rechecks.load(Ordering::SeqCst), 2);
    assert!(!room.unbooking_closed());
    assert_eq!(
        turn_again.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "deferred wake must refresh once, clear stale hold, and wake t1_again"
    );
    drop(place(Some(t1_again)).expect("t1_again places after deferred wake"));
    engine.give_up(t2, ReleaseReason::ClientGone);
    drop(g1);
    at_the_unobservable_recheck(|_| {});
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_full_queue_return_defers_refresh_and_keeps_hold_closed_until_deferred_wake() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::without_runtime_state;

    let raw = pool(2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let w1 = without_runtime_state(Arc::clone(&raw[1]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        1,
    );
    let engine = counting_hosted(&spec);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs both unobservable workers"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("t1 must queue at 2/2");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());

    drop(g0);
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 fills queue_size=1 while waking t1");
    };
    let mut turn2 = pin!(engine.turn(t2));
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g0_late = Placed::from(Arc::clone(&w0)).guard(None);
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted exists");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");
    let _ = admitted.takes_owed();

    let rechecks = Arc::new(AtomicUsize::new(0));
    fn count_rechecks(rechecks: Arc<AtomicUsize>) {
        at_the_unobservable_recheck(move |_| {
            rechecks.fetch_add(1, Ordering::SeqCst);
            count_rechecks(Arc::clone(&rechecks));
        });
    }
    count_rechecks(Arc::clone(&rechecks));

    let Err(Unplaced::Shed { .. }) = place(Some(t1)) else {
        panic!("returning turn must shed when queue_size=1 is full");
    };
    assert_eq!(
        rechecks.load(Ordering::SeqCst),
        1,
        "full-queue return must not run release_left refreshes on the request thread"
    );
    assert!(!admitted.takes_owed());
    assert_eq!(stood(engine).1, 0);
    assert!(!room.open() && room.unbooking_closed());
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());

    drop(g0_late);
    engine.wake_tickets(Instant::now());
    assert_eq!(rechecks.load(Ordering::SeqCst), 2);
    assert!(!room.unbooking_closed());
    assert_eq!(
        turn2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "deferred wake must refresh once and wake queued t2"
    );
    drop(place(Some(t2)).expect("t2 places after deferred wake"));
    drop(g1);
    at_the_unobservable_recheck(|_| {});
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_empty_order_deferred_refresh_reopens_room_on_deferred_wake_and_sweep() {
    use smg_worker::test_support::without_runtime_state;

    let other_model = "other-model";
    let w_a = without_runtime_state(ready_worker("http://127.0.0.1:9931", MODEL));
    let w_b = without_runtime_state(ready_worker("http://127.0.0.1:9932", other_model));
    let members_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let members_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        1,
    );
    let engine = counting_hosted(&spec);
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members_a.lent()),
        ))
    };
    let place_b = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            attempt: 0,
            ticket,
            ..PlaceRequest::of(other_model, WorkerLists::Single(members_b.lent()))
        })
    };

    drop(place_a(None).expect("staffs model A"));
    drop(place_b(None).expect("staffs model B"));
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Subcase A: model A's order is empty while model B fills shared queue_size=1; wake_tickets
    // must still refresh and reopen model A's room via stale_rooms.
    let g_a1 = Placed::from(Arc::clone(&w_a)).guard(None);
    let Err(Unplaced::Held(t_a1)) = place_a(None) else {
        panic!("t_a1 must queue on model A");
    };
    let mut turn_a1 = pin!(engine.turn(t_a1));
    assert!(turn_a1.as_mut().poll(&mut noop_cx).is_pending());
    drop(g_a1);
    engine.sweep(Instant::now());
    assert_eq!(turn_a1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g_b = Placed::from(Arc::clone(&w_b)).guard(None);
    let Err(Unplaced::Held(t_b)) = place_b(None) else {
        panic!("t_b fills shared queue_size=1 on model B");
    };
    let g_a1_late = Placed::from(Arc::clone(&w_a)).guard(None);
    let Err(Unplaced::Shed { .. }) = place_a(Some(t_a1)) else {
        panic!("t_a1 must shed when shared queue_size=1 is held by model B");
    };
    let doc = engine.in_force();
    let room_a = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room A exists");
    assert!(!room_a.open() && room_a.unbooking_closed());

    drop(g_a1_late);
    engine.wake_tickets(Instant::now());
    assert!(
        room_a.open() && !room_a.unbooking_closed(),
        "wake_tickets must refresh and reopen an empty-order room from stale_rooms"
    );
    engine.give_up(t_b, ReleaseReason::ClientGone);
    drop(g_b);

    // Subcase B: once every ticket leaves (file.tickets.is_empty()), Tickets::sweep directly
    // must still refresh and reopen room A without needing admitted_swept.
    let g_a2 = Placed::from(Arc::clone(&w_a)).guard(None);
    let Err(Unplaced::Held(t_a2)) = place_a(None) else {
        panic!("t_a2 must queue on model A");
    };
    let mut turn_a2 = pin!(engine.turn(t_a2));
    assert!(turn_a2.as_mut().poll(&mut noop_cx).is_pending());
    drop(g_a2);
    engine.sweep(Instant::now());
    assert_eq!(turn_a2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g_b2 = Placed::from(Arc::clone(&w_b)).guard(None);
    let Err(Unplaced::Held(t_b2)) = place_b(None) else {
        panic!("t_b2 fills shared queue_size=1 on model B");
    };
    let g_a2_late = Placed::from(Arc::clone(&w_a)).guard(None);
    let Err(Unplaced::Shed { .. }) = place_a(Some(t_a2)) else {
        panic!("t_a2 must shed when shared queue_size=1 is full");
    };
    assert!(!room_a.open() && room_a.unbooking_closed());
    engine.give_up(t_b2, ReleaseReason::ClientGone);
    drop(g_b2);
    drop(g_a2_late);
    assert!(
        engine.tickets.any_waits(),
        "any_waits must stay true while stale_rooms has a pending empty-queue refresh"
    );

    engine.tickets.sweep(&*doc, Instant::now());
    assert!(
        room_a.open() && !room_a.unbooking_closed(),
        "Tickets::sweep must drain stale_rooms even when file.tickets is empty"
    );
    assert!(!engine.tickets.any_waits());
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_deferred_refresh_cleans_up_on_spec_reload_without_leaking_hold() {
    use smg_worker::test_support::without_runtime_state;

    let raw = pool(1);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let spec1 = random_spec(1, limits.clone(), 4);
    let engine = counting_hosted(&spec1);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs worker under gen 1"));
    let g1 = Placed::from(Arc::clone(&w0)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("t1 must queue at 1/1");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    drop(g1);
    engine.sweep(Instant::now());
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g1_late = Placed::from(Arc::clone(&w0)).guard(None);
    let doc1 = engine.in_force();
    let old_room = Rooms::room(&*doc1, "batch", MODEL, FIRST).expect("old room exists");
    let Err(Unplaced::Held(t1_again)) = place(Some(t1)) else {
        panic!("t1 must requeue via deferred waits_again");
    };
    assert!(!old_room.open() && old_room.unbooking_closed());

    // Reload to gen 2 that drops the admission (empty queue): stale_rooms must clear without
    // unlocking to run stale refreshes on the replaced spec.
    drop(g1_late);
    let reload_rechecks = Arc::new(AtomicU32::new(0));
    let reload_rechecks_cb = Arc::clone(&reload_rechecks);
    at_the_unobservable_recheck(move |_| {
        reload_rechecks_cb.fetch_add(1, Ordering::SeqCst);
    });
    let spec2: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 2,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("gen 2 policy spec without admission");
    engine
        .apply(counting_validated(&spec2))
        .expect("gen 2 applies");
    assert_eq!(
        reload_rechecks.load(Ordering::SeqCst),
        0,
        "Pushing::applied must clear old stale_rooms without refreshing replaced spec rooms"
    );
    at_the_unobservable_recheck(|_| {});

    // Old room stayed safely closed without premature open; gen 2 immediately serves t1_again.
    assert!(
        old_room.unbooking_closed(),
        "reload must not prematurely open old room without refreshing it"
    );
    assert!(
        !engine.tickets.any_waits(),
        "Pushing::applied must clear stale_rooms from the replaced spec"
    );
    let mut turn_again = pin!(engine.turn(t1_again));
    assert_eq!(
        turn_again.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now)
    );
    drop(place(Some(t1_again)).expect("t1_again places immediately under gen 2"));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_deferred_refresh_clears_hold_after_last_unobservable_worker_retires_or_replaces(
) {
    use smg_worker::test_support::without_runtime_state;

    let url = "http://127.0.0.1:9935";
    let w_unobs = without_runtime_state(ready_worker(url, MODEL));
    let members1 = PublishedList::new(Arc::from([Arc::clone(&w_unobs)]));
    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine = counting_hosted(&spec);
    let place1 = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members1.lent()),
        ))
    };

    drop(place1(None).expect("staffs unobservable worker"));
    let g1 = Placed::from(Arc::clone(&w_unobs)).guard(None);
    let Err(Unplaced::Held(t1)) = place1(None) else {
        panic!("t1 must queue at 1/1");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    drop(g1);
    engine.sweep(Instant::now());
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g1_late = Placed::from(Arc::clone(&w_unobs)).guard(None);
    let Err(Unplaced::Held(t1_again)) = place1(Some(t1)) else {
        panic!("t1 must requeue via deferred waits_again");
    };
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted exists");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");
    assert!(!room.open() && room.unbooking_closed());

    // Replace the sole unobservable worker with an observable worker before wake_tickets runs:
    // unobservable_in_flight drops 1 -> 0 while unobservable_stale keeps needs_unobservable_recheck true.
    drop(g1_late);
    let w_obs = ready_worker(url, MODEL);
    let obs_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_obs)]);
    let obs_live = Arc::new(());
    let members2 = PublishedList::new(Arc::clone(&obs_list));
    let mut drops = Default::default();
    let ids = [worker_id(&*w_obs)];
    let _ = admitted.joined_ahead(
        &room,
        &[Some((0, (&obs_list, Some(&obs_live), &ids, None, 0)))],
        (Some(&mut drops), None),
    );
    drop(drops);
    assert!(
        room.needs_unobservable_recheck() && room.unbooking_closed(),
        "stale hold must stay visible after last unobservable worker is replaced"
    );

    engine.wake_tickets(Instant::now());
    assert!(
        !room.unbooking_closed() && !room.needs_unobservable_recheck(),
        "deferred wake must clear unobservable_stale even after unobservable_in_flight reached 0"
    );
    // Restate the replacement observable worker and verify t1_again wakes and places on it.
    engine.sweep(Instant::now());
    let mut turn_again = pin!(engine.turn(t1_again));
    assert_eq!(
        turn_again.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now)
    );
    let placed = engine
        .place(&request(
            -100,
            0,
            Some(t1_again),
            WorkerLists::Single(members2.lent()),
        ))
        .expect("t1_again places on replacement worker");
    assert!(Arc::ptr_eq(&placed.worker, &w_obs));
    drop(placed);

    // Subcase B: retirement of the last unobservable worker with NO replacement (list dropped)
    // clears deferred unobservable_stale on sweep and never leaks the hold.
    let w_ret = without_runtime_state(ready_worker("http://127.0.0.1:9936", "retire-model"));
    let ret_members = PublishedList::new(Arc::from([Arc::clone(&w_ret)]));
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                attempt: 0,
                ticket: None,
                ..PlaceRequest::of("retire-model", WorkerLists::Single(ret_members.lent()))
            })
            .expect("staffs retire-model unobservable worker"),
    );
    let gr = Placed::from(Arc::clone(&w_ret)).guard(None);
    let Err(Unplaced::Held(tr)) = engine.place(&PlaceRequest {
        priority: -100,
        attempt: 0,
        ticket: None,
        ..PlaceRequest::of("retire-model", WorkerLists::Single(ret_members.lent()))
    }) else {
        panic!("tr must queue at 1/1");
    };
    drop(gr);
    engine.sweep(Instant::now());
    let mut turn_r = pin!(engine.turn(tr));
    assert_eq!(turn_r.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let gr_late = Placed::from(Arc::clone(&w_ret)).guard(None);
    let Err(Unplaced::Held(tr_again)) = engine.place(&PlaceRequest {
        priority: -100,
        attempt: 0,
        ticket: Some(tr),
        ..PlaceRequest::of("retire-model", WorkerLists::Single(ret_members.lent()))
    }) else {
        panic!("tr must requeue via deferred waits_again");
    };
    let ret_room = Rooms::room(&*doc, "batch", "retire-model", FIRST).expect("retire room");
    assert!(!ret_room.open() && ret_room.unbooking_closed());

    drop((ret_members, gr_late));
    engine.sweep(Instant::now());
    assert!(
        !ret_room.unbooking_closed() && !ret_room.needs_unobservable_recheck(),
        "sweep must clear deferred stale hold when sole unobservable worker retires with no replacement"
    );
    engine.give_up(tr_again, ReleaseReason::ClientGone);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_deferred_refresh_handles_load_panic_and_concurrent_stale_bump_without_premature_open(
) {
    use smg_worker::test_support::without_runtime_state;

    let raw = pool(2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let w1 = without_runtime_state(Arc::clone(&raw[1]));
    let w0_url = w0.url().to_owned();
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let base_doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "random" }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("not-overloaded policy spec");
    let spec = holding(
        base_doc,
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let engine = counting_hosted(&spec);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs both workers"));
    let g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g1 = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("t1 must queue at 2/2");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    drop(g0);
    engine.sweep(Instant::now());
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g0_late = Placed::from(Arc::clone(&w0)).guard(None);
    let Err(Unplaced::Held(t1_again)) = place(Some(t1)) else {
        panic!("t1 must requeue via deferred waits_again");
    };
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");
    assert!(!room.open() && room.unbooking_closed());

    // Subcase A: concurrent deferred-unbook bump mid-refresh fails clear_unobservable_stale CAS so
    // the hold stays closed (no premature open) until a subsequent refresh completes.
    drop(g1);
    let room_hook = Arc::clone(&room);
    let bumped = Arc::new(AtomicBool::new(false));
    let bumped_cb = Arc::clone(&bumped);
    let w0_url_cb = w0_url.clone();
    let _bump_hook = on_worker_load(move |w| {
        if w.url() == w0_url_cb && !bumped_cb.swap(true, Ordering::SeqCst) {
            room_hook.defer_unbook(FIRST, false);
        }
    });
    engine.wake_tickets(Instant::now());
    drop(_bump_hook);
    assert!(bumped.load(Ordering::SeqCst));
    let mut turn_again = pin!(engine.turn(t1_again));
    assert!(
        !room.open() && room.unbooking_closed(),
        "concurrent deferred bump during refresh must keep hold closed"
    );
    assert!(turn_again.as_mut().poll(&mut noop_cx).is_pending());
    engine.tickets.sweep(&*doc, Instant::now());
    assert_eq!(
        turn_again.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now)
    );
    drop(place(Some(t1_again)).expect("t1_again places after follow-up sweep"));
    drop(g0_late);

    // Subcase B: fresh deferred return with w0 panicking on Worker::load() inside wake_tickets;
    // w0 stays closed while healthy w1 opens and wakes t2_again with zero upkeep faults.
    let g0_b = Placed::from(Arc::clone(&w0)).guard(None);
    let g1_b = Placed::from(Arc::clone(&w1)).guard(None);
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 must queue at 2/2");
    };
    let mut turn2 = pin!(engine.turn(t2));
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
    drop(g0_b);
    engine.sweep(Instant::now());
    assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g0_b_late = Placed::from(Arc::clone(&w0)).guard(None);
    let Err(Unplaced::Held(t2_again)) = place(Some(t2)) else {
        panic!("t2 must requeue via deferred waits_again");
    };
    assert!(!room.open() && room.unbooking_closed());
    drop(g1_b);

    let upkeep_before = engine.upkeep_faults();
    let panic_w0 = Arc::new(AtomicBool::new(true));
    let panic_w0_cb = Arc::clone(&panic_w0);
    let panicked = Arc::new(AtomicBool::new(false));
    let panicked_cb = Arc::clone(&panicked);
    let _panic_hook = on_worker_load(move |w| {
        if w.url() == w0_url && panic_w0_cb.load(Ordering::SeqCst) {
            panicked_cb.store(true, Ordering::SeqCst);
            panic!("simulated w0 load panic during deferred wake");
        }
    });
    engine.wake_tickets(Instant::now());
    assert!(panicked.load(Ordering::SeqCst));
    assert_eq!(
        engine.upkeep_faults(),
        upkeep_before,
        "contained load panic during wake_tickets must not increment upkeep_faults"
    );
    assert_eq!(engine.faults(), 0, "contained load panic counts no fault");
    assert!(!room.unbooking_closed());
    let mut turn2_again = pin!(engine.turn(t2_again));
    assert_eq!(
        turn2_again.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "healthy sibling w1 must wake t2_again while panicking w0 stays closed"
    );
    // Place while w0 is still closed and g0_b_late is held: not-overloaded must select w1.
    panic_w0.store(false, Ordering::SeqCst);
    drop(_panic_hook);
    let placed =
        place(Some(t2_again)).expect("t2_again places on healthy w1 while w0 stays closed");
    assert!(
        Arc::ptr_eq(&placed.worker, &w1),
        "placement must choose healthy w1 while panicking w0 remains closed"
    );
    drop((placed, g0_b_late));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_empty_order_deferred_refresh_wakes_concurrent_fifo_arrival_queued_during_unlock(
) {
    use std::sync::atomic::AtomicU64;

    use smg_worker::test_support::without_runtime_state;

    use crate::{
        engine::{
            framework::admission::Part,
            in_process::tickets::{Admitted as TicketAdmitted, Asked},
        },
        store::GatewayId,
        tracking::lease::LeaseId,
    };

    let make_asked = |model: &'static str, seed: u64| Asked {
        admission: "batch",
        model,
        band: -100,
        part: Part::default(),
        pools: FIRST,
        seed,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    };

    // Subcase A: direct stale_rooms path wakes a FIFO arrival that queues against the closed latch
    // during wake_tickets's unlocked refresh window.
    {
        let other_model = "other-model-concurrent";
        let w_a = without_runtime_state(ready_worker("http://127.0.0.1:9941", MODEL));
        let w_b = without_runtime_state(ready_worker("http://127.0.0.1:9942", other_model));
        let members_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
        let members_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
        let spec = random_spec(
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            1,
        );
        let engine = counting_hosted(&spec);
        let place_a = |ticket: Option<Ticket>| {
            engine.place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members_a.lent()),
            ))
        };
        let place_b = |ticket: Option<Ticket>| {
            engine.place(&PlaceRequest {
                priority: -100,
                attempt: 0,
                ticket,
                ..PlaceRequest::of(other_model, WorkerLists::Single(members_b.lent()))
            })
        };

        drop(place_a(None).expect("staffs model A"));
        drop(place_b(None).expect("staffs model B"));
        let mut noop_cx = Context::from_waker(Waker::noop());

        let g_a = Placed::from(Arc::clone(&w_a)).guard(None);
        let Err(Unplaced::Held(t_a)) = place_a(None) else {
            panic!("t_a must queue on model A");
        };
        let mut turn_a = pin!(engine.turn(t_a));
        assert!(turn_a.as_mut().poll(&mut noop_cx).is_pending());
        drop(g_a);
        engine.sweep(Instant::now());
        assert_eq!(turn_a.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

        let g_b = Placed::from(Arc::clone(&w_b)).guard(None);
        let Err(Unplaced::Held(t_b)) = place_b(None) else {
            panic!("t_b fills shared queue_size=1 on model B");
        };
        let g_a_late = Placed::from(Arc::clone(&w_a)).guard(None);
        let Err(Unplaced::Shed { .. }) = place_a(Some(t_a)) else {
            panic!("t_a must shed against full shared queue");
        };
        engine.give_up(t_b, ReleaseReason::ClientGone);
        drop((g_b, g_a_late));

        let doc = engine.in_force();
        let room_a = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room A exists");
        assert!(!room_a.open() && room_a.unbooking_closed());

        let queued_id = Arc::new(AtomicU64::new(0));
        let queued_id_cb = Arc::clone(&queued_id);
        let room_hook = Arc::clone(&room_a);
        at_the_unobservable_recheck(move |_| {
            let doc = engine.in_force();
            let ask = make_asked(MODEL, 77);
            if let TicketAdmitted::Held { id, .. } =
                engine
                    .tickets
                    .admit(&ask, &*room_hook, &*doc, Instant::now())
            {
                queued_id_cb.store(id, Ordering::SeqCst);
            }
        });
        engine.wake_tickets(Instant::now());

        let id = queued_id.load(Ordering::SeqCst);
        assert_ne!(
            id, 0,
            "concurrent FIFO arrival must queue during unlocked refresh"
        );
        assert!(!room_a.unbooking_closed());
        let concurrent = Ticket {
            id,
            max_wait_micros: 60_000_000,
        };
        let mut turn_concurrent = pin!(engine.turn(concurrent));
        assert_eq!(
            turn_concurrent.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "wake_tickets must wake a FIFO arrival that queued on a stale empty room during unlock"
        );
        drop(place_a(Some(concurrent)).expect("concurrent FIFO arrival places cleanly"));
    }

    // Subcase B: stale_all (>64 stale rooms) overflow path also wakes a FIFO arrival that queues
    // during wake_tickets's unlocked refresh window.
    {
        const OVERFLOW_MODELS: usize = 66;
        let blocker = "overflow-blocker";
        let w_blocker = without_runtime_state(ready_worker("http://127.0.0.1:9943", blocker));
        let members_blocker = PublishedList::new(Arc::from([Arc::clone(&w_blocker)]));
        let spec = random_spec(
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            1,
        );
        let spec = queued(
            spec,
            json!([{ "priority": -1, "size": 1, "timeout_ms": 30_000 }]),
        );
        let engine = counting_hosted(&spec);
        let mut noop_cx = Context::from_waker(Waker::noop());
        let place_model = |model: &str,
                           members: &PublishedList,
                           ticket: Option<Ticket>|
         -> Result<(), Unplaced> {
            engine
                .place(&PlaceRequest {
                    priority: -100,
                    attempt: 0,
                    ticket,
                    ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
                })
                .map(drop)
        };
        place_model(blocker, &members_blocker, None).expect("staffs blocker");

        let mut entries = Vec::with_capacity(OVERFLOW_MODELS);
        for idx in 0..OVERFLOW_MODELS {
            let model: &'static str = Box::leak(format!("overflow-model-{idx}").into_boxed_str());
            let url = format!("http://127.0.0.1:{}", 10100 + idx);
            let w = without_runtime_state(ready_worker(&url, model));
            let members = PublishedList::new(Arc::from([Arc::clone(&w)]));
            place_model(model, &members, None).expect("staffs overflow model");
            entries.push((model, w, members));
        }

        // Grant turns to all 66 models without any intervening sweep between their returns.
        let mut turns = Vec::with_capacity(OVERFLOW_MODELS);
        for (model, w, members) in &entries {
            let g = Placed::from(Arc::clone(w)).guard(None);
            let Err(Unplaced::Held(t)) = place_model(model, members, None) else {
                panic!("overflow ticket must queue");
            };
            drop(g);
            engine.sweep(Instant::now());
            let mut turn = pin!(engine.turn(t));
            assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
            turns.push(t);
        }

        // Hold shared queue_size=1 full with blocker while all 66 turns return and overflow stale_rooms.
        let gb = Placed::from(Arc::clone(&w_blocker)).guard(None);
        let Err(Unplaced::Held(tb)) = place_model(blocker, &members_blocker, None) else {
            panic!("blocker must fill queue_size=1");
        };
        let mut late_guards = Vec::with_capacity(OVERFLOW_MODELS);
        for ((model, w, members), t) in entries.iter().zip(turns) {
            let g_late = Placed::from(Arc::clone(w)).guard(None);
            let Err(Unplaced::Shed { .. }) = place_model(model, members, Some(t)) else {
                panic!("overflow return must shed and defer stale refresh");
            };
            late_guards.push(g_late);
        }
        engine.give_up(tb, ReleaseReason::ClientGone);
        drop(gb);
        // Drop the last model's guard so target_room opens once refreshed.
        let _ = late_guards.pop();
        let (target_model, _, target_members) = entries.last().expect("target entry");

        let doc = engine.in_force();
        let target_room = Rooms::room(&*doc, "batch", target_model, FIRST).expect("target room");
        assert!(!target_room.open() && target_room.unbooking_closed());

        let queued_id = Arc::new(AtomicU64::new(0));
        let queued_id_cb = Arc::clone(&queued_id);
        let room_hook = Arc::clone(&target_room);
        let target_model_cb = *target_model;
        at_the_unobservable_recheck(move |_| {
            let doc = engine.in_force();
            let ask = make_asked(target_model_cb, 99);
            if let TicketAdmitted::Held { id, .. } =
                engine
                    .tickets
                    .admit(&ask, &*room_hook, &*doc, Instant::now())
            {
                queued_id_cb.store(id, Ordering::SeqCst);
            }
        });
        engine.wake_tickets(Instant::now());

        let id = queued_id.load(Ordering::SeqCst);
        assert_ne!(id, 0, "concurrent FIFO arrival must queue on overflow path");
        assert!(!target_room.unbooking_closed());
        let concurrent = Ticket {
            id,
            max_wait_micros: 60_000_000,
        };
        let mut turn_concurrent = pin!(engine.turn(concurrent));
        assert_eq!(
            turn_concurrent.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "stale_all overflow refresh must wake a FIFO arrival that queued during unlock"
        );
        place_model(target_model, target_members, Some(concurrent))
            .expect("overflow arrival places");
        drop((late_guards, entries));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_deferred_return_next_arrival_does_not_scan_observable_workers() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::without_runtime_state;

    let other_model = "other-observable-model";
    let other_unobs_model = "other-waiting-unobs-model";
    let w_unobs = without_runtime_state(ready_worker("http://127.0.0.1:9951", MODEL));
    let w_obs = ready_worker("http://127.0.0.1:9952", MODEL);
    let w_other_obs = ready_worker("http://127.0.0.1:9953", other_model);
    let w_other_unobs =
        without_runtime_state(ready_worker("http://127.0.0.1:9954", other_unobs_model));
    let obs_url = w_obs.url().to_owned();
    let other_url = w_other_obs.url().to_owned();
    let other_unobs_url = w_other_unobs.url().to_owned();
    let members = PublishedList::new(Arc::from([Arc::clone(&w_unobs), Arc::clone(&w_obs)]));
    let other_members = PublishedList::new(Arc::from([Arc::clone(&w_other_obs)]));
    let other_unobs_members = PublishedList::new(Arc::from([Arc::clone(&w_other_unobs)]));
    let spec = putting_out(random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    ));
    let engine = counting_hosted(&spec);
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs mixed room"));
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                attempt: 0,
                ticket: None,
                ..PlaceRequest::of(other_model, WorkerLists::Single(other_members.lent()))
            })
            .expect("staffs unrelated observable model"),
    );
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                attempt: 0,
                ticket: None,
                ..PlaceRequest::of(
                    other_unobs_model,
                    WorkerLists::Single(other_unobs_members.lent()),
                )
            })
            .expect("staffs unrelated waiting unobservable model"),
    );
    let g_other_unobs = Placed::from(Arc::clone(&w_other_unobs)).guard(None);
    let Err(Unplaced::Held(t_other_wait)) = engine.place(&PlaceRequest {
        priority: -100,
        attempt: 0,
        ticket: None,
        ..PlaceRequest::of(
            other_unobs_model,
            WorkerLists::Single(other_unobs_members.lent()),
        )
    }) else {
        panic!("unrelated unobservable model must hold a waiter");
    };

    let g_unobs = Placed::from(Arc::clone(&w_unobs)).guard(None);
    let g_obs = Placed::from(Arc::clone(&w_obs)).guard(None);
    let Err(Unplaced::Held(t1)) = place(None) else {
        panic!("t1 must queue at 2/2");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    drop(g_unobs);
    engine.sweep(Instant::now());
    assert_eq!(turn1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g_unobs_late = Placed::from(Arc::clone(&w_unobs)).guard(None);
    let Err(Unplaced::Held(t1_again)) = place(Some(t1)) else {
        panic!("t1 must requeue via deferred waits_again");
    };
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted exists");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");
    assert!(!room.open() && room.unbooking_closed());
    let _ = admitted.takes_owed();

    let obs_reads = Arc::new(AtomicUsize::new(0));
    let other_reads = Arc::new(AtomicUsize::new(0));
    let other_unobs_reads = Arc::new(AtomicUsize::new(0));
    let obs_reads_cb = Arc::clone(&obs_reads);
    let other_reads_cb = Arc::clone(&other_reads);
    let other_unobs_reads_cb = Arc::clone(&other_unobs_reads);
    let _hook = on_worker_load(move |w| {
        if w.url() == obs_url {
            obs_reads_cb.fetch_add(1, Ordering::SeqCst);
        } else if w.url() == other_url {
            other_reads_cb.fetch_add(1, Ordering::SeqCst);
        } else if w.url() == other_unobs_url {
            other_unobs_reads_cb.fetch_add(1, Ordering::SeqCst);
        }
    });

    // An arrival before upkeep runs recheck_unobservable_in_flight from admitted.rs:263; an
    // ordinary deferred return must neither scan observable workers nor trigger a full-queue
    // tickets.reported() wake of unrelated waiting models when all workers remain full.
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("new arrival must queue behind t1_again at 2/2");
    };
    assert_eq!(
        obs_reads.load(Ordering::SeqCst),
        0,
        "deferred return must not scan observable members on the next arrival"
    );
    assert_eq!(
        other_reads.load(Ordering::SeqCst),
        0,
        "deferred return must not scan unrelated observable workers on the next arrival"
    );
    assert_eq!(
        other_unobs_reads.load(Ordering::SeqCst),
        0,
        "clearing deferred hold on a still-full room must not set owes or wake unrelated waiting models"
    );
    assert!(
        !room.unbooking_closed(),
        "arrival recheck must still clear the deferred-unbook latch hold"
    );

    // Exceptional unwind recovery (mark_unobservable_stale) still rejudges observable members.
    room.mark_unobservable_stale();
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert!(
        obs_reads.load(Ordering::SeqCst) > 0,
        "unwind recovery stale mark must still rejudge same-room observable workers"
    );
    assert!(!room.unbooking_closed());

    drop(_hook);
    engine.give_up(t1_again, ReleaseReason::ClientGone);
    engine.give_up(t2, ReleaseReason::ClientGone);
    engine.give_up(t_other_wait, ReleaseReason::ClientGone);
    drop((g_obs, g_unobs_late, g_other_unobs));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_lead_taken_preserves_new_leader_ticket_and_keeps_stale_rooms_for_deferred_wake(
) {
    use std::sync::atomic::AtomicU64;

    use smg_worker::test_support::without_runtime_state;

    use crate::{
        engine::{
            framework::admission::Part,
            in_process::tickets::{Admitted as TicketAdmitted, Asked},
        },
        store::GatewayId,
    };

    let other_model = "other-lead-model";
    let w_a = without_runtime_state(ready_worker("http://127.0.0.1:9961", MODEL));
    let w_b = without_runtime_state(ready_worker("http://127.0.0.1:9962", other_model));
    let members_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let members_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    let spec = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        1,
    );
    let engine = counting_hosted(&spec);
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members_a.lent()),
        ))
    };
    let place_b = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            attempt: 0,
            ticket,
            ..PlaceRequest::of(other_model, WorkerLists::Single(members_b.lent()))
        })
    };

    drop(place_a(None).expect("staffs model A"));
    drop(place_b(None).expect("staffs model B"));
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Leave room A in stale_rooms with an empty order while an old-term ticket sits on model B.
    let g_a = Placed::from(Arc::clone(&w_a)).guard(None);
    let Err(Unplaced::Held(t_a)) = place_a(None) else {
        panic!("t_a must queue on model A");
    };
    drop(g_a);
    engine.sweep(Instant::now());
    let mut turn_a = pin!(engine.turn(t_a));
    assert_eq!(turn_a.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g_b = Placed::from(Arc::clone(&w_b)).guard(None);
    let Err(Unplaced::Held(_t_b)) = place_b(None) else {
        panic!("t_b fills shared queue_size=1 on model B");
    };
    let g_a_late = Placed::from(Arc::clone(&w_a)).guard(None);
    let Err(Unplaced::Shed { .. }) = place_a(Some(t_a)) else {
        panic!("t_a must shed and enqueue room A into stale_rooms");
    };
    let doc = engine.in_force();
    let room_a = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room A exists");
    assert!(!room_a.open() && room_a.unbooking_closed());

    // While lead_taken runs drain_left's unlocked refresh of room B for old-term _t_b (after
    // taking old tickets), a new-leader arrival files a ticket under the new term. It must survive
    // in file.tickets and file.held, and room A's stale_rooms entry must survive for wake_tickets.
    let new_term: u64 = 1 << 32;
    let new_ticket_id = Arc::new(AtomicU64::new(0));
    let new_ticket_id_cb = Arc::clone(&new_ticket_id);
    let room_a_hook = Arc::clone(&room_a);
    let fired = Arc::new(AtomicBool::new(false));
    let fired_cb = Arc::clone(&fired);
    fn arm_hook(
        engine: &'static InProcess,
        room_a_hook: Arc<LoadLimits>,
        new_term: u64,
        new_ticket_id_cb: Arc<AtomicU64>,
        fired_cb: Arc<AtomicBool>,
    ) {
        at_the_unobservable_recheck(move |_| {
            if room_a_hook.unbooking_closed() && !fired_cb.swap(true, Ordering::SeqCst) {
                let doc = engine.in_force();
                let ask = Asked {
                    admission: "batch",
                    model: MODEL,
                    band: -100,
                    part: Part::default(),
                    pools: FIRST,
                    seed: 55,
                    tenant: 0,
                    ticket: None,
                    wait_left: None,
                    minted_under: new_term,
                    holds: true,
                    gateway: GatewayId::LOCAL,
                    held_tokens: 0,
                };
                if let TicketAdmitted::Held { id, .. } =
                    engine
                        .tickets
                        .admit(&ask, &*room_a_hook, &*doc, Instant::now())
                {
                    new_ticket_id_cb.store(id, Ordering::SeqCst);
                }
            } else if !fired_cb.load(Ordering::SeqCst) {
                arm_hook(
                    engine,
                    Arc::clone(&room_a_hook),
                    new_term,
                    Arc::clone(&new_ticket_id_cb),
                    Arc::clone(&fired_cb),
                );
            }
        });
    }
    arm_hook(
        engine,
        Arc::clone(&room_a_hook),
        new_term,
        Arc::clone(&new_ticket_id_cb),
        Arc::clone(&fired_cb),
    );

    assert!(engine.tickets.lead_taken(&*doc, new_term, Instant::now()));
    at_the_unobservable_recheck(|_| {});

    let id = new_ticket_id.load(Ordering::SeqCst);
    assert_ne!(
        id, 0,
        "new-leader arrival must file during lead_taken unlock"
    );
    assert!(
        engine.tickets.waiter(id).is_some(),
        "lead_taken must not destroy a new-leader ticket filed during unlocked refresh"
    );
    assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 1)]);
    assert!(
        room_a.unbooking_closed(),
        "leave_all must keep room A's stale_rooms entry for the deferred wake task"
    );

    // Dropping g_a_late and running wake_tickets drains room A from stale_rooms (even though
    // leave_all cleared owed keys) and wakes the surviving new-leader ticket cleanly.
    drop((g_a_late, g_b));
    engine.wake_tickets(Instant::now());
    assert!(!room_a.unbooking_closed());
    let new_ticket = Ticket {
        id,
        max_wait_micros: 60_000_000,
    };
    let mut turn_new = pin!(engine.turn(new_ticket));
    assert_eq!(turn_new.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    engine.give_up(new_ticket, ReleaseReason::ClientGone);
    assert!(engine.tickets.waiting().is_empty());
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_stale_clear_in_full_preempting_room_wakes_deferred_eviction() {
    use smg_worker::test_support::without_runtime_state;

    use crate::{
        engine::{
            framework::admission::Part,
            in_process::tickets::{Admitted as TicketAdmitted, Asked},
        },
        store::GatewayId,
        tracking::lease::LeaseId,
    };

    let raw = pool(1);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let members = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let spec = putting_out(random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    ));
    let engine = counting_hosted(&spec);
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    // Place a listed low-priority victim filling the sole unobservable worker (1/1).
    let (vic_res, vic_preempted) = engine.preemptible(|| place(-100, None));
    let vic_p = vic_res.expect("victim places at 0/1 -> 1/1");
    let vic_guard = placed_guard(vic_p);
    let vic_preempted = vic_preempted.expect("victim is listed for preemption");
    let mut vic_wait = pin!(vic_preempted.preempted());
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(vic_wait.as_mut().poll(&mut noop_cx).is_pending());

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted exists");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room exists");

    // Simulate a booking unwind marking stale capacity while no waiter exists, then drain owes.
    room.mark_unobservable_stale();
    let _ = admitted.takes_owed();
    assert!(!room.open() && room.unbooking_closed());

    // A high-priority arrival already past its load check queues against the stale-closed latch
    // and enters Seek::Deferred without notifying upkeep.
    let ask_high = Asked {
        admission: "batch",
        model: MODEL,
        band: -5,
        part: Part::default(),
        pools: FIRST,
        seed: 42,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    };
    let TicketAdmitted::Held { id: high_id, .. } =
        engine
            .tickets
            .admit(&ask_high, &*room, &*doc, Instant::now())
    else {
        panic!("high-priority arrival must queue behind stale-closed latch");
    };
    assert!(
        vic_wait.as_mut().poll(&mut noop_cx).is_pending(),
        "deferred eviction must wait while stale hold is active"
    );

    // Next request arrives while the worker is still full (1/1): clearing the stale hold must
    // still wake the preempting room so the Seek::Deferred arrival evicts the low-priority victim.
    let Err(Unplaced::Held(t_low2)) = place(-100, None) else {
        panic!("low-priority arrival must queue behind full worker");
    };
    assert!(!room.unbooking_closed());
    let Poll::Ready(Unplaced::Held(t_put_back)) = vic_wait.as_mut().poll(&mut noop_cx) else {
        panic!("clearing stale hold in a full preempting room must wake deferred eviction");
    };

    drop(vic_guard);
    engine.give_up(
        Ticket {
            id: high_id,
            max_wait_micros: 60_000_000,
        },
        ReleaseReason::ClientGone,
    );
    engine.give_up(t_low2, ReleaseReason::ClientGone);
    engine.give_up(t_put_back, ReleaseReason::ClientGone);

    // Subcase B: ordinary deferred return (STALE_OBSERVABLE == 0) in a full preempting room keeps
    // intervening arrivals quiet (no inline reported()) and evicts the listed victim via wake_tickets.
    let raw2 = pool(1);
    let w0_b = without_runtime_state(Arc::clone(&raw2[0]));
    let members2 = PublishedList::new(Arc::from([Arc::clone(&w0_b)]));
    let spec2 = putting_out(random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    ));
    let engine2 = counting_hosted(&spec2);
    let place2 = |priority: i32, ticket: Option<Ticket>| {
        engine2.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members2.lent()),
        ))
    };

    let (vic2_res, vic2_preempted) = engine2.preemptible(|| place2(-100, None));
    let vic2_p = vic2_res.expect("second victim places at 0/2 -> 1/2");
    let vic2_guard = placed_guard(vic2_p);
    let vic2_preempted = vic2_preempted.expect("second victim is listed");
    let mut vic2_wait = pin!(vic2_preempted.preempted());
    assert!(vic2_wait.as_mut().poll(&mut noop_cx).is_pending());

    let g_hold = Placed::from(Arc::clone(&w0_b)).guard(None);
    let Err(Unplaced::Held(t_ret)) = place2(-100, None) else {
        panic!("t_ret must queue at 2/2");
    };
    drop(g_hold);
    engine2.sweep(Instant::now());
    let mut turn_ret = pin!(engine2.turn(t_ret));
    assert_eq!(turn_ret.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let g_late = Placed::from(Arc::clone(&w0_b)).guard(None);
    let Err(Unplaced::Held(t_ret_again)) = place2(-100, Some(t_ret)) else {
        panic!("t_ret must requeue via deferred waits_again");
    };
    let doc2 = engine2.in_force();
    let room2 = Rooms::room(&*doc2, "batch", MODEL, FIRST).expect("room2 exists");
    assert!(!room2.open() && room2.unbooking_closed());

    let ask_high2 = Asked {
        seed: 43,
        ..ask_high
    };
    let TicketAdmitted::Held { id: high2_id, .. } =
        engine2
            .tickets
            .admit(&ask_high2, &*room2, &*doc2, Instant::now())
    else {
        panic!("second high-priority arrival must queue behind deferred-unbook hold");
    };
    assert!(vic2_wait.as_mut().poll(&mut noop_cx).is_pending());

    // Intervening low-priority arrival clears the ordinary deferred hold quietly (no reported()),
    // then wake_tickets drains the queued order and evicts the victim off-path.
    let Err(Unplaced::Held(t_low3)) = place2(-100, None) else {
        panic!("t_low3 must queue behind full worker");
    };
    assert!(!room2.unbooking_closed());
    assert!(
        vic2_wait.as_mut().poll(&mut noop_cx).is_pending(),
        "ordinary deferred-unbook clear in a full room must not run inline reported() wake"
    );
    engine2.wake_tickets(Instant::now());
    let Poll::Ready(Unplaced::Held(t_put_back2)) = vic2_wait.as_mut().poll(&mut noop_cx) else {
        panic!("wake_tickets must run deferred eviction for Seek::Deferred head");
    };

    drop((vic2_guard, g_late));
    engine2.give_up(t_ret_again, ReleaseReason::ClientGone);
    engine2.give_up(
        Ticket {
            id: high2_id,
            max_wait_micros: 60_000_000,
        },
        ReleaseReason::ClientGone,
    );
    engine2.give_up(t_low3, ReleaseReason::ClientGone);
    engine2.give_up(t_put_back2, ReleaseReason::ClientGone);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobservable_overflow_wake_recovers_deferred_eviction_cleared_before_stale_snapshot() {
    use std::sync::atomic::AtomicU64;

    use smg_worker::test_support::without_runtime_state;

    use crate::{
        engine::{
            framework::admission::Part,
            in_process::tickets::{Admitted as TicketAdmitted, Asked},
        },
        store::GatewayId,
        tracking::lease::LeaseId,
    };

    const OVERFLOW_MODELS: usize = 66;
    let anchor = "overflow-anchor";
    let w_anchor = without_runtime_state(ready_worker("http://127.0.0.1:9971", anchor));
    let members_anchor = PublishedList::new(Arc::from([Arc::clone(&w_anchor)]));
    let spec = queued(
        random_spec(
            1,
            json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            2,
        ),
        json!([
            { "priority": -1, "size": 2, "timeout_ms": 30_000, "can_preempt": true },
            { "priority": -11, "size": 2, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
        ]),
    );
    let engine = counting_hosted(&spec);
    let mut noop_cx = Context::from_waker(Waker::noop());
    let place_model = |model: &str,
                       members: &PublishedList,
                       priority: i32,
                       ticket: Option<Ticket>|
     -> Result<(), Unplaced> {
        engine
            .place(&PlaceRequest {
                priority,
                attempt: 0,
                ticket,
                ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
            })
            .map(drop)
    };
    place_model(anchor, &members_anchor, -100, None).expect("staffs anchor");

    let mut entries = Vec::with_capacity(OVERFLOW_MODELS);
    for idx in 0..OVERFLOW_MODELS {
        let model: &'static str = Box::leak(format!("overflow-evict-{idx}").into_boxed_str());
        let url = format!("http://127.0.0.1:{}", 10300 + idx);
        let w = without_runtime_state(ready_worker(&url, model));
        let members = PublishedList::new(Arc::from([Arc::clone(&w)]));
        place_model(model, &members, -100, None).expect("staffs overflow model");
        entries.push((model, w, members));
    }

    // Place a listed low-priority victim on the last overflow model (1/2).
    let (target_model, target_w, target_members) = entries.last().expect("target entry");
    let (vic_res, vic_preempted) = engine.preemptible(|| {
        engine.place(&PlaceRequest {
            priority: -100,
            attempt: 0,
            ticket: None,
            ..PlaceRequest::of(target_model, WorkerLists::Single(target_members.lent()))
        })
    });
    let vic_p = vic_res.expect("victim places on target at 0/2 -> 1/2");
    let vic_guard = placed_guard(vic_p);
    let vic_preempted = vic_preempted.expect("victim is listed for preemption");
    let mut vic_wait = pin!(vic_preempted.preempted());
    assert!(vic_wait.as_mut().poll(&mut noop_cx).is_pending());

    // Grant one turn on each of the 66 models while target's victim remains listed at 1/2.
    let mut turns = Vec::with_capacity(OVERFLOW_MODELS);
    for (idx, (model, w, members)) in entries.iter().enumerate() {
        let g1 = Placed::from(Arc::clone(w)).guard(None);
        let g2 = (idx + 1 < OVERFLOW_MODELS).then(|| Placed::from(Arc::clone(w)).guard(None));
        let Err(Unplaced::Held(t)) = place_model(model, members, -100, None) else {
            panic!("overflow turn ticket must queue at 2/2");
        };
        drop((g1, g2));
        engine.sweep(Instant::now());
        let mut turn = pin!(engine.turn(t));
        assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        turns.push(t);
    }

    // Fill shared queue_size=2 with two anchor waiters so all 66 returning turns shed Full and
    // overflow stale_rooms (>64 -> stale_all = true).
    let ga1 = Placed::from(Arc::clone(&w_anchor)).guard(None);
    let ga2 = Placed::from(Arc::clone(&w_anchor)).guard(None);
    let Err(Unplaced::Held(t_anchor1)) = place_model(anchor, &members_anchor, -100, None) else {
        panic!("t_anchor1 must queue");
    };
    let Err(Unplaced::Held(t_anchor2)) = place_model(anchor, &members_anchor, -100, None) else {
        panic!("t_anchor2 must queue to fill queue_size=2");
    };
    let mut late_guards = Vec::with_capacity(OVERFLOW_MODELS * 2);
    for (idx, ((model, w, members), t)) in entries.iter().zip(turns).enumerate() {
        late_guards.push(Placed::from(Arc::clone(w)).guard(None));
        if idx + 1 < OVERFLOW_MODELS {
            late_guards.push(Placed::from(Arc::clone(w)).guard(None));
        }
        let Err(Unplaced::Shed { .. }) = place_model(model, members, -100, Some(t)) else {
            panic!("overflow turn return must shed Full and defer stale refresh");
        };
    }

    // Free one queue slot while keeping t_anchor1 waiting so wake_all refreshes anchor first
    // before refresh_stale_unobservable snapshots kept.known.
    engine.give_up(t_anchor2, ReleaseReason::ClientGone);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted exists");
    let target_room = Rooms::room(&*doc, "batch", target_model, FIRST).expect("target room");
    assert!(!target_room.open() && target_room.unbooking_closed());

    // During anchor's unlocked refresh (strictly before refresh_stale_unobservable snapshots
    // kept.known), a high-priority arrival enters Seek::Deferred on target_model and a second
    // arrival clears target_room's ordinary stale mark while target remains full (2/2).
    let high_id = Arc::new(AtomicU64::new(0));
    let high_id_cb = Arc::clone(&high_id);
    let cleared_quietly = Arc::new(AtomicBool::new(false));
    let cleared_quietly_cb = Arc::clone(&cleared_quietly);
    let target_room_hook = Arc::clone(&target_room);
    let target_model_cb = *target_model;
    at_the_unobservable_recheck(move |_| {
        let doc = engine.in_force();
        let ask_high = Asked {
            admission: "batch",
            model: target_model_cb,
            band: -5,
            part: Part::default(),
            pools: FIRST,
            seed: 88,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: LeaseId::OWN,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        if let TicketAdmitted::Held { id, .. } =
            engine
                .tickets
                .admit(&ask_high, &*target_room_hook, &*doc, Instant::now())
        {
            high_id_cb.store(id, Ordering::SeqCst);
        }
        let adm = doc.spec.engine().admitted().expect("admitted exists");
        let reopened = adm.recheck_unobservable_in_flight(&target_room_hook);
        cleared_quietly_cb.store(
            !reopened && !target_room_hook.unbooking_closed(),
            Ordering::SeqCst,
        );
    });

    engine.wake_tickets(Instant::now());

    let id = high_id.load(Ordering::SeqCst);
    assert_ne!(
        id, 0,
        "high-priority arrival must queue during overflow unlock"
    );
    assert!(
        cleared_quietly.load(Ordering::SeqCst),
        "target room ordinary stale mark must clear quietly before refresh_stale_unobservable runs"
    );
    assert!(!admitted.takes_owed());
    let Poll::Ready(Unplaced::Held(t_put_back)) = vic_wait.as_mut().poll(&mut noop_cx) else {
        panic!("stale_all overflow relock must recover newly deferred eviction cleared before snapshot");
    };

    drop((vic_guard, ga1, ga2, late_guards));
    engine.give_up(t_anchor1, ReleaseReason::ClientGone);
    engine.give_up(
        Ticket {
            id,
            max_wait_micros: 60_000_000,
        },
        ReleaseReason::ClientGone,
    );
    engine.give_up(t_put_back, ReleaseReason::ClientGone);
    let _ = target_w;
    drop(entries);
}

#[tokio::test]
async fn candidate_in_flight_single_victim_preemption_reopens_at_default_reopen() {
    let spec = queued(
        random_spec(
            1,
            json!({
                "single": [{ "limit": 60, "metrics": [{ "name": "candidate.in_flight" }] }],
            }),
            16,
        ),
        json!([
            { "priority": 100, "size": 8, "timeout_ms": 30_000, "can_preempt": true },
            { "priority": -100, "size": 8, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
        ]),
    );
    let engine = counting_hosted(&spec);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut guards: Vec<_> = (0..59)
        .map(|_| placed_guard(place(-100, None).map(Placement::kept).expect("room")))
        .collect();
    let (victim, wait) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let victim_guard = placed_guard(victim.expect("60th fills worker"));
    let wait = wait.expect("victim listed");
    assert_eq!(list[0].load(), 60);

    let Err(Unplaced::Held(high_ticket)) = place(100, None) else {
        panic!("worker at 60/60 must hold high-priority arrival");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(wait.preempted()).poll(&mut noop_cx).is_ready(),
        "single victim at 60/60 must be evicted despite default reopen_at_percent: 90"
    );

    let mut high_turn = pin!(engine.turn(high_ticket));
    drop((victim_guard, wait));
    assert_eq!(
        high_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "GuardHold drop at 59/60 must reopen worker and wake high-priority ticket"
    );
    let high_guard = placed_guard(
        place(100, Some(high_ticket))
            .map(Placement::kept)
            .expect("woken high-priority ticket places"),
    );
    assert_eq!(list[0].load(), 60);

    let Err(Unplaced::Held(waiter)) = place(100, None) else {
        panic!("worker back at 60/60");
    };
    let mut waiter_turn = pin!(engine.turn(waiter));
    for dropped in 1..=5 {
        drop(guards.pop());
        assert!(
            waiter_turn.as_mut().poll(&mut noop_cx).is_pending(),
            "non-preempted guard drop #{dropped} at {}/60 must honor reopen_at_percent: 90",
            60 - dropped
        );
    }
    drop(guards.pop());
    assert_eq!(
        waiter_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping to 54/60 reopens normally"
    );
    drop((high_guard, guards));
}
