//! End-to-end tests for `sent.in_flight` admission load limits under
//! `StageRegistry::counting_worker_load()`.

use std::{
    borrow::Cow,
    cell::RefCell,
    future::Future,
    num::NonZeroU32,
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
            at_the_ahead_join, at_the_ahead_release, at_the_in_flight_read, at_the_put_out_look,
            at_the_unobservable_recheck, booked::tests::charged as kept_charged_words,
        },
        in_process::{
            single::tests::lending,
            tickets::{
                tests::{at_the_left_cleanup_unbook, at_the_seek_deferred},
                Rooms,
            },
        },
        records::worker_id,
        PromptEntry, TokenKey, WorkerId,
    },
    tracking::{Placed, Placement, RequestEnd},
};

struct RecordingWake(AtomicBool);

impl Wake for RecordingWake {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn recording_waker() -> (Arc<RecordingWake>, Waker) {
    let wake = Arc::new(RecordingWake(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&wake));
    (wake, waker)
}

fn counting_catalog() -> StageRegistry {
    StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
}

fn counting_validated(document: &PolicySpec) -> AppliedSpec {
    AppliedSpec::validate_in(document, &counting_catalog(), &[]).expect("document validates")
}

fn counting_hosted(document: &PolicySpec) -> &'static InProcess {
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

fn zero_load_snapshot(workers: &[Arc<dyn Worker>]) -> Arc<LoadSnapshot> {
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

fn placed_guard(placement: Placement<'_>) -> WorkerLoadGuard {
    let worker = Arc::clone(&placement.worker);
    let side = Box::new(placement.kept().sides().0);
    Placed::by_engine(worker, Some(side), None).guard(None)
}

/// `sent.in_flight` holds capacity across load reports reporting zero load,
/// works with a `random` picker that allocates no `DispatchCredit`, and
/// reopens and wakes waiting tickets once the `WorkerLoadGuard` drops.
#[tokio::test]
async fn sent_in_flight_survives_load_reports_and_reopens_on_guard_drop() {
    let load_limits = json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }]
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

    // First request passes, books on the worker, and acquires a WorkerLoadGuard.
    let guard = placed_guard(place(None).expect("first request passes"));
    assert_eq!(list[0].load(), 1);
    assert_eq!(stood(engine).0, [[1.0]]);

    // A backend load snapshot reporting running=0, waiting=0 does NOT clear
    // `sent.in_flight`: the guard is still live, so the worker stays full.
    let t1 = Instant::now();
    engine.reported(&zero_load_snapshot(&list), t1);
    assert_eq!(stood(engine).0, [[1.0]]);

    // Second request is held on a ticket.
    let ticket = match place(None) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held, got {other:?}"),
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
    assert!(!woke.0.load(Ordering::SeqCst));

    // Dropping the guard releases the worker's in-flight load; the next
    // restate (via report or upkeep sweep) reopens the worker and wakes the ticket.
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

/// A classic `WorkerLoadGuard` (with no Grand Central placement) and an engine
/// `Placed::guard` sharing the same worker are summed in `worker.load()`, so
/// neither is undercounted.
#[tokio::test]
async fn sent_in_flight_counts_mixed_classic_and_engine_guards_on_same_worker() {
    let load_limits = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }]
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

    // One classic request holding a WorkerLoadGuard directly on the worker.
    let classic_guard = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    assert_eq!(list[0].load(), 1);

    // One engine-placed request on the same worker fills capacity (1 + 1 = 2).
    let engine_guard = placed_guard(place(None).expect("engine request passes"));
    assert_eq!(list[0].load(), 2);

    let now = Instant::now();
    engine.reported(&zero_load_snapshot(&list), now);
    assert_eq!(stood(engine).0, [[2.0]]);

    // Third request is held because both in-flight requests are counted.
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

/// Because `sent.in_flight` reads `worker.load()` on the worker object itself,
/// in-flight counts persist seamlessly across policy reloads and across
/// multiple admissions sharing a worker pool without drift.
#[tokio::test]
async fn sent_in_flight_persists_across_policy_reload_and_shared_pools() {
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
                        "single": [{ "limit": limit, "metrics": [{ "name": "sent.in_flight" }] }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                },
                "other": {
                    "load_limits": {
                        "single": [{ "limit": limit, "metrics": [{ "name": "sent.in_flight" }] }]
                    },
                    "scheduler": {
                        "mode": "enforce",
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

    // Place and dispatch one request under gen 1 on model-a.
    let guard1 =
        placed_guard(ask_model("model-a", &members_a, None).expect("gen 1 request passes"));
    assert_eq!(list[0].load(), 1);

    // Join the worker into model-b's admission pool too: it immediately sees
    // the existing in-flight request and holds new arrivals.
    let Err(Unplaced::Held(ticket_b_gen1)) = ask_model("model-b", &members_b, None) else {
        panic!("model-b should hold while guard1 is live");
    };

    // Reload to gen 2 (still limit: 1): gen 2 immediately sees guard1's load
    // and keeps the gen 1 model-b ticket waiting rather than discarding it.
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

    // Drop guard1 and restate: both pools return cleanly to 0 with no drift,
    // and the first waiting ticket in each pool wakes and places.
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

/// `sent.in_flight` pairs cleanly with `limit: load.max_running`.
#[tokio::test]
async fn sent_in_flight_works_with_load_max_running() {
    let load_limits = json!({
        "single": [{ "limit": "load.max_running", "metrics": [{ "name": "sent.in_flight" }] }]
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

/// Preemption (`can_preempt` / `preemptible: before_first_byte`) works under
/// `sent.in_flight`:
/// 1. Alone, even when the profile sets `sent_ttl_ms` (dropping the guard frees
///    the slot immediately without waiting for TTL expiry).
/// 2. Combined with `sent.requests` after a load report (4-unit `Restated`
///    credits each term accurately without double-counting).
#[tokio::test]
async fn sent_in_flight_preemption_works_with_sent_ttl_and_combined_sent_requests() {
    // Case 1: `sent.in_flight` alone on a profile with `sent_ttl_ms`.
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
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

    // High-priority arrival takes a ticket and evicts the victim despite sent_ttl_ms.
    let ticket = match place(-5, None) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held, got {other:?}"),
    };
    let mut wait = pin!(preempted.preempted());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        wait.as_mut().poll(&mut cx).is_ready(),
        "victim must be preempted under sent.in_flight even with sent_ttl_ms"
    );

    // Dropping victim_guard decrements worker.load() BEFORE Placement::drop
    // triggers `restated_of`, waking the high-priority ticket immediately!
    let mut turn = pin!(engine.turn(ticket));
    drop(victim_guard);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "high-priority ticket wakes immediately on victim guard drop"
    );

    // Case 2: combined `sent.requests` + `sent.in_flight` (limit: 2).
    let combined = holding(
        stock("round_robin"),
        1,
        json!({
            "single": [{
                "limit": 2,
                "metrics": [
                    { "name": "sent.requests", "multiplier": 1.0 },
                    { "name": "sent.in_flight", "multiplier": 1.0 }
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
    // Report clears `sent.requests` to 0, leaving `sent.in_flight = 1`, so a
    // second request can place and fill capacity.
    let t2 = Instant::now();
    engine2.reported(&zero_load_snapshot(&list2), t2);
    let (v2, p2) = engine2.preemptible(|| place2(-100).map(Placement::kept));
    let g2 = placed_guard(v2.expect("second victim places"));
    let p2 = p2.expect("second victim listed");
    let t3 = Instant::now();
    engine2.reported(&zero_load_snapshot(&list2), t3);
    assert_eq!(stood(engine2).0, [[2.0]]);

    // High-priority arrival evicts one victim (dropping from 2 -> 1 < 2).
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

/// Acquiring multiple `WorkerLoadGuard`s from the same `Placed` (mirroring
/// `LoadGuards::scaled(&selection, key, 2)` for a two-item gRPC batch) must
/// immediately account for every guard in `sent.in_flight` before any restate,
/// without transferring the booking twice or over-counting `sent.requests`.
#[tokio::test]
async fn sent_in_flight_counts_extra_guards_on_same_placed_immediately() {
    // Case 1: limit 2 fills immediately from a 2-guard batch without restate.
    let load_limits = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }]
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

    // No `reported()` or `swept()` yet: a 3rd request must still be held now.
    let Err(Unplaced::Held(ticket)) = place() else {
        panic!("expected 3rd request to be held immediately after 2-guard batch");
    };

    // Restating while both guards are live keeps exact load 2.0 (no double-count).
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    // Dropping both guards and restating returns cleanly to 0.0 and wakes ticket.
    drop(g1);
    drop(g2);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[0.0]]);
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    // Case 2: limit 3 fills immediately on 2-guard batch + 1 single request.
    let engine3 = counting_hosted(&random_spec(
        1,
        json!({ "single": [{ "limit": 3, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

    // Case 3: extra guards do not double-count `sent.requests`.
    let engine_req = counting_hosted(&holding(
        stock("round_robin"),
        1,
        json!({
            "single": [
                { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                { "limit": 4, "metrics": [{ "name": "sent.in_flight" }] }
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
    // `sent.requests` is 1 (< 2) and `sent.in_flight` is 2 (< 4), so a second
    // request must still pass before any restate.
    let _rg3 = placed_guard(place_req().expect("second request passes; sent.requests is 1"));
    assert!(
        matches!(place_req(), Err(Unplaced::Held(_))),
        "third request is held once sent.requests reaches 2"
    );
}

/// After a report clears `sent.requests` to 0 on a rule with `reported == 0.0`,
/// eviction lookahead must cap dispatch-credit overflow at `reported` so it
/// cannot evict a victim when remaining `sent.in_flight` stays above `reopen`.
#[tokio::test]
async fn sent_in_flight_preemption_caps_cleared_send_credit_at_reported() {
    let spec = holding(
        stock("round_robin"),
        1,
        json!({
            "single": [{
                "limit": 4,
                "reopen_at_percent": 25,
                "metrics": [
                    { "name": "sent.requests", "multiplier": 1.0 },
                    { "name": "sent.in_flight", "multiplier": 2.0 }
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

    // Place 1st victim (load 1 + 2 = 3 < 4), then report clears `sent.requests`
    // (load = 2.0, reported = 0.0).
    let (v1, p1) = engine.preemptible(|| place(-100).map(Placement::kept));
    let _g1 = placed_guard(v1.expect("first victim places"));
    let p1 = p1.expect("first victim listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    // Place 2nd victim (reaches 5 >= 4), then report clears `sent.requests`
    // (load = 4.0 from 2 * sent.in_flight, reported = 0.0, reopen mark = 1.0).
    let (v2, p2) = engine.preemptible(|| place(-100).map(Placement::kept));
    let _g2 = placed_guard(v2.expect("second victim places"));
    let p2 = p2.expect("second victim listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[4.0]]);

    // Dropping one victim leaves `2 * sent.in_flight = 2.0 > 1.0`, so the
    // high-priority arrival must wait without preempting either victim.
    assert!(matches!(place(-5), Err(Unplaced::Held(_))));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(p1.preempted()).poll(&mut cx).is_pending(),
        "first victim must not be preempted when remaining load exceeds reopen"
    );
    assert!(
        pin!(p2.preempted()).poll(&mut cx).is_pending(),
        "second victim must not be preempted when remaining load exceeds reopen"
    );
}

/// Under a finite `sent_ttl_ms` on a mixed `sent.requests + sent.in_flight`
/// rule, eviction retains the TTL-backed `sent.requests` credit while freeing
/// `sent.in_flight`: it evicts when the retained TTL credit fits `reopen`, and
/// refuses eviction when the retained TTL credit alone stays above `reopen`.
#[tokio::test]
async fn sent_in_flight_preemption_reopens_mixed_rule_under_finite_sent_ttl() {
    let build = |reopen: u8| {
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
                    "reopen_at_percent": reopen,
                    "metrics": [
                        { "name": "sent.requests", "multiplier": 1.0 },
                        { "name": "sent.in_flight", "multiplier": 1.0 }
                    ]
                }]
            }),
            4,
        );
        counting_hosted(&putting_out(doc))
    };

    let mut cx = Context::from_waker(Waker::noop());

    // Case 1 (after restate, reopen = 50% -> 1.0): ending victim leaves TTL
    // sent.requests = 1.0 <= 1.0, so eviction succeeds and wakes the ticket.
    let engine = build(50);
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
    // Upkeep sweep moves the send from `load.on` into `Restated` while keeping
    // the TTL-backed `sent.requests` credit alive.
    engine.sweep(Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    let Err(Unplaced::Held(ticket)) = place(-5) else {
        panic!("expected high-priority arrival to take a ticket");
    };
    assert!(
        pin!(p.preempted()).poll(&mut cx).is_ready(),
        "victim must be preempted when dropping sent.in_flight reaches reopen"
    );
    let mut turn = pin!(engine.turn(ticket));
    drop(g);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "high-priority ticket wakes immediately once victim guard drops"
    );

    // Case 2 (after restate, reopen = 25% -> 0.5): TTL sent.requests = 1.0
    // stays above 0.5, so victim must NOT be preempted.
    let engine_tight = build(25);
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
        "victim must not be preempted when retained TTL credit stays above reopen"
    );

    // Case 3 (before restate, still in `load.on`): same semantics hold before
    // any sweep or report moves the send into `Restated`.
    let engine_live = build(50);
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
        "victim still in load.on must be preempted when dropping sent.in_flight reaches reopen"
    );
    let mut turn3 = pin!(engine_live.turn(ticket3));
    drop(g3);
    assert_eq!(turn3.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let engine_live_tight = build(25);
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
        "victim still in load.on must not be preempted when TTL credit stays above reopen"
    );
}

/// Preemption accounts for every live guard held by a listed multi-item batch:
/// on a `limit: 2`, `reopen: 25%` (`0.5`) worker, a 2-guard batch is preempted
/// both before and after restate, and dropping `(g1, g2)` in `LoadGuards::Batch`
/// order immediately reopens the worker and wakes the waiting ticket.
#[tokio::test]
async fn sent_in_flight_preemption_evicts_two_item_batch_under_tight_reopen() {
    let build = || {
        let spec = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "sent.in_flight" }]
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
        assert_eq!(list[0].load(), 2);

        if after_restate {
            engine.reported(&zero_load_snapshot(&list), Instant::now());
            assert_eq!(stood(engine).0, [[2.0]]);
        }

        // High-priority arrival must preempt the 2-guard batch because
        // cancelling it drops load from 2 -> 0 <= 0.5.
        let Err(Unplaced::Held(ticket)) = place(-5) else {
            panic!(
                "expected high-priority arrival to take a ticket (after_restate={after_restate})"
            );
        };
        assert!(
            pin!(preempted.preempted()).poll(&mut cx).is_ready(),
            "2-guard batch must be preempted (after_restate={after_restate})"
        );

        // Drop guards in `LoadGuards::Batch` order (`g1` holding side first,
        // then `g2` holding `GuardHold`): worker reopens and notifies the
        // ticket waker immediately once `g2` drops.
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut turn_cx = Context::from_waker(&waker);
        drop(g1);
        assert!(
            turn.as_mut().poll(&mut turn_cx).is_pending(),
            "worker still has 1 live guard (> 0.5) before g2 drops"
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
    }
}

/// Under a fractional `share`, report credit for cleared `sent.requests` is
/// weighted by the report's share contribution so eviction cannot happen when
/// the remaining live guard alone exceeds the share-weighted reopen mark.
#[tokio::test]
async fn sent_in_flight_preemption_caps_report_credit_by_fractional_share() {
    let build = |reopen: u8| {
        let mut spec = holding(
            stock("round_robin"),
            1,
            json!({
                "single": [{
                    "limit": 5,
                    "reopen_at_percent": reopen,
                    "metrics": [
                        { "name": "load.queued", "multiplier": 1.0 },
                        { "name": "sent.requests", "multiplier": 1.0 },
                        { "name": "sent.in_flight", "multiplier": 1.0 }
                    ]
                }]
            }),
            4,
        );
        spec.view.max_report_age_ms = Some(15_000);
        spec.admissions
            .get_mut("batch")
            .expect("batch admission")
            .share = serde_json::from_value(json!(0.5)).expect("fractional share");
        counting_hosted(&putting_out(spec))
    };
    let queued_one_snapshot = |workers: &[Arc<dyn Worker>]| {
        let entries = workers
            .iter()
            .map(|worker| {
                let mut load = one_rank_load_reqs_only(1, 0.0, 0.0);
                load.loads[0].num_running_reqs = 0;
                (worker.url().to_owned(), load)
            })
            .collect();
        LoadSnapshot::from_loads_for_test(entries)
    };
    let mut cx = Context::from_waker(Waker::noop());

    // Case 1: share=0.5, limit=5, reopen=20% (share-weighted reopen mark = 0.5).
    // Two live guards + 1 reported queued request = 0.5*1 + 2 = 2.5 >= 2.5.
    // Dropping 1 victim leaves 1 live guard = 1.0 > 0.5, so neither may evict.
    let engine = build(20);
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
    let Err(Unplaced::Held(first)) = place(-100, None) else {
        panic!("worker is uncounted before its first report");
    };
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);
    let (v1, p1) = engine.preemptible(|| place(-100, Some(first)).map(Placement::kept));
    let _g1 = placed_guard(v1.expect("first victim places"));
    let p1 = p1.expect("first victim listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    let (v2, p2) = engine.preemptible(|| place(-100, None).map(Placement::kept));
    let _g2 = placed_guard(v2.expect("second victim places"));
    let p2 = p2.expect("second victim listed");
    engine.reported(&queued_one_snapshot(&list), Instant::now());

    assert!(matches!(place(-5, None), Err(Unplaced::Held(_))));
    assert!(
        pin!(p1.preempted()).poll(&mut cx).is_pending(),
        "first victim must not be preempted when remaining guard exceeds fractional reopen"
    );
    assert!(
        pin!(p2.preempted()).poll(&mut cx).is_pending(),
        "second victim must not be preempted when remaining guard exceeds fractional reopen"
    );

    // Case 2: reopen=40% (share-weighted reopen mark = 1.0). Dropping 1 victim
    // and clearing the 0.5-weighted queued report leaves 1 live guard = 1.0 <= 1.0,
    // so eviction succeeds.
    let engine_ok = build(40);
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
    let Err(Unplaced::Held(first_ok)) = place_ok(-100, None) else {
        panic!("worker is uncounted before its first report");
    };
    engine_ok.reported(&zero_load_snapshot(&list_ok), Instant::now());
    assert_eq!(engine_ok.turn(first_ok).await, Turn::Now);
    let (v3, p3) = engine_ok.preemptible(|| place_ok(-100, Some(first_ok)).map(Placement::kept));
    let _g3 = placed_guard(v3.expect("first victim places"));
    let p3 = p3.expect("first victim listed");
    engine_ok.reported(&zero_load_snapshot(&list_ok), Instant::now());
    let (v4, p4) = engine_ok.preemptible(|| place_ok(-100, None).map(Placement::kept));
    let _g4 = placed_guard(v4.expect("second victim places"));
    let p4 = p4.expect("second victim listed");
    engine_ok.reported(&queued_one_snapshot(&list_ok), Instant::now());

    assert!(matches!(place_ok(-5, None), Err(Unplaced::Held(_))));
    assert!(
        pin!(p3.preempted()).poll(&mut cx).is_ready()
            ^ pin!(p4.preempted()).poll(&mut cx).is_ready(),
        "exactly one victim should be preempted when remaining guard fits fractional reopen"
    );
}

/// Before a placement has dispatched, no TTL-backed `DispatchCredit` has been
/// recorded: cancelling that unsent booking removes the full booking from
/// `load.on`, leaving zero load even under finite `sent_ttl_ms` and tight
/// `reopen_at_percent`.
#[tokio::test]
async fn sent_in_flight_preemption_evicts_unsent_booking_under_finite_sent_ttl() {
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
                    { "name": "sent.in_flight", "multiplier": 1.0 }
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

    // Place a low-priority victim WITHOUT dispatching it yet (unsent booking).
    let (victim, preempted) = engine.preemptible(|| place(-100).map(Placement::kept));
    let victim = victim.expect("unsent victim places");
    let preempted = preempted.expect("unsent victim is listed");
    assert_eq!(list[0].load(), 0);

    // High-priority arrival must preempt the unsent victim despite finite
    // `sent_ttl_ms` and `reopen_at_percent: 25` (cancelling removes the entire
    // booking, leaving 0.0 <= 0.5).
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

/// Preemption tracks every guard's real lifetime independently of a retained
/// `RequestEnd`: once the primary guard drops, lookahead does not still credit
/// it against `sent.in_flight` even though the listing remains alive.
#[tokio::test]
async fn sent_in_flight_preemption_tracks_primary_guard_when_request_end_retained() {
    let mut cx = Context::from_waker(Waker::noop());

    // Case 1: 2-guard batch with retained RequestEnd; g1 drops early while g2
    // and an unrelated guard fill `limit: 2`, `reopen: 25%` (0.5). Cancelling
    // the batch frees only g2, leaving load 1.0 > 0.5, so it must not evict.
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Primary guard drops early, then an unrelated guard fills capacity to 2.
    drop(g1);
    let _other = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    assert_eq!(list[0].load(), 2);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    assert!(matches!(place(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(preempted.preempted()).poll(&mut cx).is_pending(),
        "batch with dropped primary guard must not be credited for 2 guards"
    );

    // Case 2: single-guard request whose primary guard already dropped while
    // `RequestEnd` stays live holds 0 live guards and must not be evicted.
    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.in_flight" }]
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
        "listed request with 0 live guards must not be preempted under sent.in_flight"
    );
}

/// One evicted multi-guard batch shares a single handoff state across its
/// guards and retained `RequestEnd`: once the final guard wakes a waiting
/// ticket, dropping the retained `RequestEnd` later grants no second turn and
/// leaves no turn owed.
#[tokio::test]
async fn sent_in_flight_evicted_batch_with_retained_request_end_hands_room_once() {
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // First high-priority arrival evicts the batch; second waits behind it.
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

    // Drop g1, then g2 while `end` is still held: g2 wakes ticket1 once.
    drop(g1);
    assert!(!woke1.0.load(Ordering::SeqCst));
    drop(g2);
    assert!(woke1.0.load(Ordering::SeqCst), "g2 must wake ticket1");
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    assert!(!woke2.0.load(Ordering::SeqCst), "only one turn is handed");
    assert!(!room_is_owed(engine), "handed turn leaves nothing owed");

    // Fill the second slot before placing ticket1 so ticket1's turn refills
    // capacity to 2 without waking ticket2; dropping the retained `RequestEnd`
    // afterwards must not grant a second turn or record an owed turn.
    let _g_hi2 = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    let _g_hi1 = placed_guard(place(-5, Some(ticket1)).expect("ticket1 places"));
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
}

/// Under `share: auto` with `n = 2` gateways, reported load is unscaled in
/// `sides`, so report credit for a cleared `sent.requests` unit is weighted by
/// `1.0` rather than `n`. With `limit: 4`, `reopen: 50%` (2.0), and
/// `reported = 4.0`, eviction is refused (`4.0 > 2.0 + 1.0`), whereas at
/// `reported = 3.0` (still over via hysteresis) eviction succeeds.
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
    spec.view.max_report_age_ms = Some(15_000);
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

    let Err(Unplaced::Held(init)) = place(-100, None) else {
        panic!("worker is uncounted before its first report");
    };
    engine.reported(&running_snapshot(&list, 0), Instant::now());
    assert_eq!(engine.turn(init).await, Turn::Now);
    let (victim, preempted) = engine.preemptible(|| place(-100, Some(init)).map(Placement::kept));
    let _victim_guard = placed_guard(victim.expect("victim places"));
    let preempted = preempted.expect("victim is listed");

    // Reported running=4 hits limit=4 (reopen=2.0). Ending the 1 victim leaves
    // load 3.0 > 2.0, so eviction must be refused (weight 1.0, not n=2.0).
    engine.reported(&running_snapshot(&list, 4), Instant::now());
    let Err(Unplaced::Held(refused_ticket)) = place(-5, None) else {
        panic!("expected high-priority arrival to wait");
    };
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(preempted.preempted()).poll(&mut cx).is_pending(),
        "victim must not be preempted under share: auto when reported=4 exceeds reopen(2)+1"
    );
    // Cancel the first waiter so the next arrival heads the queue and seeks again.
    engine.give_up(refused_ticket, ReleaseReason::ClientGone);

    // Reported running=3 stays over by hysteresis (3.0 > 2.0), and ending the
    // victim now reaches reopen (3.0 <= 2.0 + 1.0), so eviction succeeds.
    engine.reported(&running_snapshot(&list, 3), Instant::now());
    assert!(matches!(place(-5, None), Err(Unplaced::Held(_))));
    assert!(
        pin!(preempted.preempted()).poll(&mut cx).is_ready(),
        "victim should be preempted once reported=3 fits reopen(2)+1"
    );
}

/// If a policy reload replaces the admission room while an evicted multi-guard
/// batch still holds its last guard, dropping that guard resolves the in-force
/// room and wakes the waiting ticket immediately without waiting for upkeep.
#[tokio::test]
async fn sent_in_flight_evicted_batch_wakes_new_generation_ticket_after_reload() {
    let spec_for = |generation: u64, limit: u32, reopen: u8| {
        putting_out(random_spec(
            generation,
            json!({
                "single": [{
                    "limit": limit,
                    "reopen_at_percent": reopen,
                    "metrics": [{ "name": "sent.in_flight" }]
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

    // Evict under gen 1, cancel the gen 1 waiter so the gen 2 waiter is first
    // in line after reload, and drop g1 so g2 remains live across reload.
    let Err(Unplaced::Held(ticket_gen1)) = place(-5) else {
        panic!("expected gen 1 arrival to wait and evict batch");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(pin!(preempted.preempted()).poll(&mut noop_cx).is_ready());
    engine.give_up(ticket_gen1, ReleaseReason::ClientGone);
    drop(g1);
    assert_eq!(list[0].load(), 1);

    // Reload to gen 2 (`limit: 1`): a new arrival waits because g2 fills it.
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

    // Dropping g2 restates gen 2 and wakes the gen 2 ticket immediately.
    drop(g2);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping g2 after reload must wake the gen 2 ticket immediately"
    );
    assert_eq!(turn_gen2.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

/// When the primary guard of a listed 2-guard batch drops cleanly while
/// `RequestEnd` stays retained, `GuardHold::drop` refreshes the worker's
/// restated in-flight load immediately so a high-priority arrival before the
/// next report still sees load 1 (and preempts the remaining guard cleanly).
#[tokio::test]
async fn sent_in_flight_preemption_refreshes_load_on_partial_batch_guard_drop() {
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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
    let g2 = placed.guard(None);
    let _end = RequestEnd::of(&g1);
    let preempted = preempted.expect("batch victim is listed");
    engine.reported(&zero_load_snapshot(&list), Instant::now());
    assert_eq!(stood(engine).0, [[2.0]]);

    // Drop g1 without eviction and WITHOUT another report/sweep: worker load
    // refreshes from 2 -> 1 (still over 0.5), so a high-priority arrival must
    // still preempt the remaining batch guard.
    drop(g1);
    assert_eq!(list[0].load(), 1);
    assert_eq!(stood(engine).0, [[1.0]]);

    let Err(Unplaced::Held(ticket)) = place(-5) else {
        panic!("expected high-priority arrival to wait while g2 holds load 1 > 0.5");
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

/// Hosts that hold a standalone `WorkerLoadGuard` beside `Placement` and
/// acquire it via `Placement::guard` (or `Placement::guard_ahead` + `sent`)
/// tie the listing's `sent.in_flight` credit to the guard's real lifetime:
/// 1. While the guard is live, the request is preempted at `limit: 1` and
///    dropping the guard wakes the waiting arrival immediately.
/// 2. If the standalone guard drops before `Placement` ends and a report counts
///    an unrelated guard, the listing credits 0 slots and is not evicted.
#[tokio::test]
async fn sent_in_flight_preemption_works_via_direct_placement_sent_and_external_guard() {
    let build = || {
        let spec = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 1,
                    "metrics": [{ "name": "sent.in_flight" }]
                }]
            }),
            4,
        );
        counting_hosted(&putting_out(spec))
    };

    // Case 1: standalone guard live -> preempted; dropping guard wakes ticket.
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
        "Placement::guard victim must be preempted under sent.in_flight"
    );

    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));

    // Dropping the standalone guard alone wakes the waiting ticket immediately.
    drop(guard);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping standalone guard must wake the high-priority ticket immediately"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(victim);

    // Case 2: standalone guard drops while Placement stays alive, then an
    // unrelated guard fills limit: 1 and reports -> Placement must not evict.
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

/// When a listed `sent.in_flight` request's guard drops normally while
/// `RequestEnd` stays retained, the guard-drop restate reopens the worker and
/// wakes an equal-priority waiting ticket immediately without waiting for the
/// next load report or upkeep sweep.
#[tokio::test]
async fn sent_in_flight_normal_guard_drop_wakes_equal_priority_ticket_without_report() {
    let spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Equal-priority request waits on a ticket (cannot preempt same band).
    let Err(Unplaced::Held(ticket)) = place(-100, None) else {
        panic!("expected equal-priority arrival to wait at limit 1");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));

    // Normal guard drop (with `_end` still alive and NO report/sweep) reopens
    // capacity and wakes the equal-priority ticket immediately.
    drop(g1);
    assert_eq!(list[0].load(), 0);
    assert_eq!(stood(engine).0, [[0.0]]);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "normal guard drop must wake equal-priority waiting ticket without another report"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert!(place(-100, Some(ticket)).is_ok());

    // Repeat without preemption (unlisted leased `Placed::guard()` with a
    // retained `RequestEnd` keeping the lease alive past the guard's drop).
    let unlisted_spec = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.in_flight" }]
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

/// Covers guard-payload composition and `Placement::guard_ahead`:
/// 1. Acquiring a standalone guard via `Placement::guard_ahead` and then
///    calling `Placement::sent(Side::Single)` credits exactly 1 live guard on
///    `Listed::live_guards` and never double-counts against an unrelated guard.
/// 2. Calling `WorkerLoadGuard::keeping` after `Placement::guard` preserves
///    the attached `GuardHold` release hook so preemption and wakeup still fire.
/// 3. Sending a `Placed::ahead` guard that already carries a host `keeping`
///    payload (or adding another `keeping` payload afterwards) keeps
///    `RequestEnd::of` working across the payload chain.
#[tokio::test]
async fn sent_in_flight_guard_composition_and_placement_guard_ahead() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: `guard_ahead` + `sent(Side::Single)` credits exactly 1 guard.
    let spec2 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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
    let _unrelated = WorkerLoadGuard::with_key(Arc::clone(&list2[0]), None);
    assert_eq!(list2[0].load(), 2);
    engine2.reported(&zero_load_snapshot(&list2), Instant::now());
    assert_eq!(stood(engine2).0, [[2.0]]);

    assert!(matches!(place2(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(preempted2.preempted()).poll(&mut noop_cx).is_pending(),
        "guard_ahead + sent must credit 1 live guard, not 2"
    );

    // Case 2: calling `keeping` after `Placement::guard` keeps `GuardHold` live.
    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Case 3: sending a pre-tagged `Placed::ahead` guard (and tagging again
    // after send) preserves `RequestEnd::of` across the payload chain.
    let engine3 = counting_hosted(&putting_out(random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

/// Calling `Placement::guard` repeatedly on the same placement (such as a
/// multi-guard batch) registers every guard for `sent.in_flight` preemption
/// and immediate admission accounting without duplicating dispatch, wakes
/// unlisted waiters in either teardown order, and preserves host `keeping()`
/// payloads on non-`sent.in_flight` placements while retaining reload-safe
/// release notification.
#[tokio::test]
async fn sent_in_flight_placement_guard_tracks_two_distinct_batch_guards() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: Preemptible `limit: 2, reopen_at_percent: 25` (0.5) both before
    // and after a restating report.
    for after_restate in [false, true] {
        let spec = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "sent.in_flight" }]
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
        let mut victim = victim.expect("batch victim places");
        let preempted = preempted.expect("batch victim is listed");

        let g1 = victim.guard(None);
        let g2 = victim.guard(None);
        assert_eq!(list[0].load(), 2);

        if after_restate {
            engine.reported(&zero_load_snapshot(&list), Instant::now());
            assert_eq!(stood(engine).0, [[2.0]]);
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
            "1 live guard remains (> 0.5) before g2 drops (after_restate={after_restate})"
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

    // Case 2: Unlisted `sent.in_flight` `limit: 2`: first guard sends once,
    // preserves host `keeping()` payload, and a second guard fills `limit: 2`
    // immediately before any report.
    let spec_unlisted = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Case 2b: unlisted leased `Placement::guard` with a single standalone
    // guard wakes a waiting ticket under BOTH teardown orders:
    // (a) `Placement` ends/drops first, then the standalone guard drops;
    // (b) the standalone guard drops first while `Placement` still lives.
    let spec_order = random_spec(
        1,
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Order (a): `Placement` ends/drops while guard still holds load 1, then
    // dropping the standalone guard wakes the waiter immediately.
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

    // Order (b): standalone guard drops first while `Placement` still lives.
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

    // Case 3: Non-`sent.in_flight` document leaves `guard.kept()` empty while
    // still dispatching once.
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
        .expect("non-sent.in_flight placement places");
    let g_other = p_other.guard(None).keeping(Box::new("host-payload"));
    assert_eq!(stood(engine_other).0, [[1.0]]);
    assert_eq!(
        g_other
            .kept()
            .and_then(|v| v.downcast_ref::<&str>())
            .copied(),
        Some("host-payload"),
        "Placement::guard must preserve host keeping() payloads on non-sent.in_flight placements"
    );
    drop((g_other, p_other));
}

/// Covers `Placement::guard` / `Placement::guard_ahead` atomic booking
/// transfer, policy reloads, host `keeping` payloads, and combined
/// `sent.uncached_tokens` + `sent.in_flight` `first-fit` wakeups:
/// 1. Acquiring a standalone primary guard via `Placement::guard_ahead` while
///    a batch refreshes `sent.in_flight` never counts both the standalone guard
///    and its unsent booking on `limit: 4, reopen_at_percent: 25`, and a 2-guard
///    batch stays open at 2/3 under `limit: 3, reopen_at_percent: 25`.
/// 2. Policy reload enabling `sent.in_flight` (`limit: 1`) while a
///    `Placement::guard` or `Placed::guard` (with retained `RequestEnd`) from a
///    non-`sent.in_flight` policy still lives wakes a waiting ticket
///    immediately on guard drop even after placement-first teardown.
/// 3. Host `keeping(ctx)` on a listed `Placement::guard` stays visible via
///    `guard.kept()` without breaking preemption.
/// 4. On a `first-fit` sized pool combining `sent.uncached_tokens` and
///    `sent.in_flight` in one rule, a stale `last_in_flight` from an earlier
///    idle restate never hides completed token credits when an extra guard
///    triggers `restated_of_added`.
#[tokio::test]
async fn sent_in_flight_placement_guard_reconciles_refresh_reloads_and_combined_first_fit() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: Standalone `Placement::guard_ahead` + concurrent batch refresh
    // on `limit: 4, reopen_at_percent: 25` (1.0), plus 2-guard batch on
    // `limit: 3, reopen_at_percent: 25`.
    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 4,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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
    // Standalone `guard_ahead` transfers r2's booking atomically into worker.load().
    let r2_g = r2.guard_ahead(None);
    assert_eq!(list1[0].load(), 2);
    // Batch 1 adds its 2nd guard, refreshing live load while r2 is still unsent.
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

    // Case 2: Policy reload enables `sent.in_flight` (`limit: 1`) while a
    // standalone `Placement::guard` (and a `Placed::guard` with a retained
    // `RequestEnd`) taken under a non-`sent.in_flight` policy is still live.
    // Ending the placement first leaves load at 1; dropping the guard
    // afterward must still wake a waiting ticket immediately without waiting
    // for upkeep or another report.
    let gen1 = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] }),
        4,
    );
    let gen2 = random_spec(
        2,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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
    // Under gen2 (`sent.in_flight` limit 1), live load is already 1/1 so the
    // very first arrival waits.
    let Err(Unplaced::Held(t2)) = place2(None) else {
        panic!("expected gen2 arrival to wait at 1/1 behind gen1 guard");
    };
    let mut turn2 = pin!(engine2.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    // Placement-first teardown: ending/dropping `r1` rechecks while `r1_g`
    // still holds worker load at 1/1, so `t2` stays pending.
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

    // Dropping `r1_g` lowers load 1 -> 0 and must wake `t2` immediately via
    // its preserved release hook.
    drop(r1_g);
    assert!(
        woke2.0.load(Ordering::SeqCst),
        "dropping gen1 standalone guard after placement-first teardown must wake gen2 waiter"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    assert!(place2(Some(t2)).is_ok());

    // Same reload transition for `Placed::guard` with a retained `RequestEnd`:
    // the release flag set under gen1 wakes a gen2 waiter when the guard drops
    // even while the `RequestEnd` handle keeps the lease open.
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

    // Case 3: Host `keeping(ctx)` on a listed `Placement::guard` stays visible
    // via `guard.kept()` without breaking preemption.
    let spec3 = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

    // Case 4: Combined `sent.uncached_tokens` (multiplier 1) + `sent.in_flight`
    // (multiplier 25) rule on a `first-fit` sized pool (`limit: 100`).
    // Initial idle restate records `last_in_flight = 0`. Request 1 (40 tokens,
    // 1 guard -> 65/100) and a transient unsent request (40 tokens -> 130/100)
    // trip overload so a 20-token ticket (cost 20 + 25 = 45) queues. Dropping
    // the transient unsent request clears overload back to 65/100 (remaining
    // room 35 < 45) without restating (`last_in_flight` stays 0). Request 1's
    // 40-token send completes, then adding a 2nd guard (`restated_of_added`,
    // load = 0 + 2*25 = 50, remaining = 50 >= 45) must recognize the freed 40
    // tokens (`prev_total` uses `last_in_flight.max(live) = 2` -> 90 > 50, NOT
    // stale 0 -> 40 < 50) and wake the waiting 20-token ticket immediately.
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
                            { "name": "sent.in_flight", "multiplier": 25.0 }
                        ]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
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
    // Warm up and record `last_in_flight = 0` via an idle restate.
    drop(place4(&tokens1, None).expect("warm up"));
    engine4.reported(&zero_load_snapshot(&list4), Instant::now());
    assert_eq!(stood(engine4).0, [[0.0]]);

    let mut p4 = place4(&tokens40, None).expect("40-token request fits at 0/100");
    let g4_1 = p4.guard(None);
    assert_eq!(list4[0].load(), 1);
    // Transient unsent 40-token booking crosses 100/100 (80 + 50 = 130) so `t4`
    // queues under `first-fit`.
    let rx4 = place4(&tokens40, None).expect("transient 40-token booking crosses 100/100");
    let Err(Unplaced::Held(t4)) = place4(&tokens20, None) else {
        panic!("20-token ticket (cost 45) must queue at 130/100");
    };
    let mut turn4 = pin!(engine4.turn(t4));
    let (woke4, waker4) = recording_waker();
    let mut cx4 = Context::from_waker(&waker4);
    assert!(turn4.as_mut().poll(&mut cx4).is_pending());

    // Dropping the transient booking lowers live load 130 -> 65 (35 room < 45
    // cost) without calling `restate`, so `last_in_flight` stays 0 and `t4`
    // remains pending while the worker is no longer overloaded.
    drop(rx4);
    woke4.0.store(false, Ordering::SeqCst);
    assert!(
        turn4.as_mut().poll(&mut cx4).is_pending(),
        "20-token ticket (cost 45) must stay pending with 35 remaining room at 65/100"
    );

    // Complete request 1's 40-token send while `g4_1` still lives (`last_in_flight`
    // is still 0, no restate yet).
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
        turn4.as_mut().poll(&mut cx4).is_pending(),
        "20-token ticket still waits until a restate drains the completed 40-token send"
    );
    woke4.0.store(false, Ordering::SeqCst);
    // Register a 2nd guard (`restated_of_added`): worker load is now 2 * 25 = 50,
    // leaving 50 >= 45 room for `t4`. Stale `last_in_flight = 0` must not hide
    // the freed 40 tokens.
    let g4_2 = p4.guard(None);
    assert_eq!(list4[0].load(), 2);
    assert!(
        woke4.0.load(Ordering::SeqCst),
        "combined first-fit restate must wake 20-token ticket (cost 45) when 40 tokens freed"
    );
    assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Ready(Turn::Now));
    drop((
        place4(&tokens20, Some(t4)).expect("20-token ticket (cost 45) fits in 50 remaining room"),
        g4_2,
        g4_1,
        p4,
    ));
}

/// Covers `Placed::ahead`, `Placement::guard_ahead`, and sized-admission edge cases:
/// 1. Acquiring a second request's primary guard via `Placed::ahead` before
///    dispatch does not get double-counted when a batch registers its second
///    guard on a `limit: 4, reopen_at_percent: 25` worker (and dropping either
///    `ahead` or `Placed` first preserves exact counts).
/// 2. Listed `Placement::guard_ahead` + `sent(Side::Single)` across two
///    placements credits each victim with 1 live guard.
/// 3. Adding an extra guard on a sized admission (`sent.in_flight` +
///    `sent.uncached_tokens`) does not spuriously wake waiting tickets when no
///    overload bit cleared.
#[tokio::test]
async fn sent_in_flight_reconciles_ahead_primary_guard_with_booking_and_cross_placement_reuse() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: `limit: 4, reopen_at_percent: 25` (1.0): batch 1 sends g1,
    // request 2 acquires `ahead` primary guard (unsent booking still in
    // `load.on`), batch 1 adds g2 (triggering restate). Must stay at 3.0 and
    // accept request 3 (4th guard) both before and after dispatch.
    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 4,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Batch 1 registers its 2nd guard while request 2 holds `r2_ahead` unsent.
    let b1_g2 = placed_b1.guard(None);
    assert_eq!(list1[0].load(), 3);
    assert_eq!(
        stood(engine1).0,
        [[3.0]],
        "ahead primary guard must not be counted both in worker.load() and its unsent booking"
    );

    // Request 2 now dispatches; report keeps load at 3.0 and worker open.
    let r2_g = placed_r2.sent(r2_ahead);
    engine1.reported(&zero_load_snapshot(&list1), Instant::now());
    assert_eq!(stood(engine1).0, [[3.0]]);

    // 3rd request (4th guard) places immediately (not stuck closed at 3/4).
    let r3 = place1()
        .map(Placement::kept)
        .expect("worker at 3/4 must not be falsely closed under 25% reopen");
    let r3_g = placed_guard(r3);
    assert_eq!(list1[0].load(), 4);
    assert!(matches!(place1(), Err(Unplaced::Held(_))));
    drop((r3_g, r2_g, b1_g2, b1_g1));

    // Case 2: Both teardown orders of an unsent `Placed::ahead` guard preserve
    // exact counts (`ahead` dropped first vs `Placed` dropped first).
    let spec2 = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

    // 2a: drop `ahead` guard first while `Placed` (unsent booking) stays live.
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

    // 2b: drop `Placed` first while `ahead` guard stays live.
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

    // Case 3: Listed `Placement::guard_ahead` followed by `sent(Side::Single)`
    // across two placements A and B credits each placement with exactly 1 live
    // guard (not 2, not 0). Under `limit: 2, reopen_at_percent: 25` (back = 0.5),
    // neither single-guard victim alone can drop load from 2 to <= 0.5, so
    // neither is evicted. Under `limit: 2, reopen_at_percent: 50` (back = 1.0),
    // evicting the newer 1-guard victim B drops 2 -> 1 <= 1.0, and dropping B's
    // ahead guard hands the room to the waiting arrival.
    let spec3 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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
    assert_eq!(list3[0].load(), 2);
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    assert_eq!(stood(engine3).0, [[2.0]]);

    assert!(matches!(place3(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(pa.preempted()).poll(&mut noop_cx).is_pending()
            && pin!(pb.preempted()).poll(&mut noop_cx).is_pending(),
        "neither single-guard victim alone can drop load from 2 to <= 0.5 (would fail if mis-credited with 2 guards)"
    );
    drop((gb, ga, vb, va));

    let spec3b = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Case 4: On a sized admission (`sent.in_flight` + `sent.uncached_tokens`),
    // adding an extra guard raises load and clears no overload bit, so it must
    // not spuriously wake a waiting ticket's waker.
    let spec4 = random_spec(
        1,
        json!({
            "single": [
                { "limit": 2, "metrics": [{ "name": "sent.in_flight" }] },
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

    // Adding a 2nd guard to `placed_f1` raises load from 2 -> 3 without
    // clearing any overload bit; must NOT spuriously wake the waiting ticket.
    let g1_extra = placed_f1.guard(None);
    assert_eq!(list4[0].load(), 3);
    assert!(
        !woke.0.load(Ordering::SeqCst),
        "adding an extra guard on a sized limit must not spuriously wake waiters"
    );
    drop((g1_extra, g2, g1));
}

/// Covers deadlock-freedom, completion-sink sweeps, and sized `first-fit` wakeups:
/// 1. Dropping a preempted, unsent `Placed` after `Placed::ahead` completes
///    without deadlocking in both teardown orders (`ahead` first and `Placed`
///    first).
/// 2. Dropping an unsent `Placed::ahead` guard whose `RequestCompletionSink`
///    runs `engine.sweep()` sees `worker.load()` and the booking's unsent unit
///    move back together and never erases an unrelated live guard.
/// 3. Dropping `Placed` before its unsent `Placed::ahead` guard leaves the
///    guard counted, so a `limit: 1` worker stays closed while it lives, and
///    the guard's drop restates and wakes at once.
/// 4. Registering an extra guard on a sized admission (`sent.in_flight` +
///    `sent.uncached_tokens`) wakes a waiting `first-fit` ticket when the
///    restate drains completed dispatch credits and increases usable room.
#[tokio::test]
async fn sent_in_flight_ahead_guard_preemption_sink_sweep_live_transfer_and_sized_wake() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: Preempted unsent `Placed` + `Placed::ahead` in both teardown
    // orders must never deadlock.
    for drop_ahead_first in [true, false] {
        let spec = random_spec(
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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
            // Dropping `placed` first must NOT deadlock and must keep the
            // worker occupied while `ahead` stays live.
            drop(placed);
            assert_eq!(stood(engine).0, [[1.0]]);
            assert!(turn.as_mut().poll(&mut noop_cx).is_pending());
            // Dropping the orphaned live `ahead` guard must immediately
            // restate the worker and wake the waiting ticket without waiting
            // for another load report.
            drop(ahead);
            assert_eq!(stood(engine).0, [[0.0]]);
            assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        }
    }

    // Case 2: Dropping an unsent `Placed::ahead` guard whose completion sink
    // runs `engine.sweep()` must not erase an unrelated live guard.
    #[derive(Debug)]
    struct SweepSink(&'static InProcess);
    impl RequestCompletionSink for SweepSink {
        fn request_completed(&self, _worker: &dyn Worker) {
            self.0.sweep(Instant::now());
        }
    }
    let spec2 = random_spec(
        1,
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

    // Dropping `ahead2` triggers `SweepSink::request_completed -> engine2.sweep`.
    // Must still read 1 unrelated guard + 1 unsent booking = 2.0 (never 1.0).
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

    // Case 3: Dropping `Placed` before its unsent `Placed::ahead` guard on a
    // `limit: 1` worker keeps admission closed immediately before any report.
    let spec3 = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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
    // The report reads the live guard, which carries the booking's one unit.
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    assert_eq!(stood(engine3).0, [[1.0]]);
    drop(placed3);
    // BEFORE any report runs, `ahead3` is still live so a second request must
    // still be held.
    let Err(Unplaced::Held(ticket3)) = place3(None) else {
        panic!("dropping Placed before its live ahead guard must not reopen limit: 1 before the next report");
    };
    let mut turn3 = pin!(engine3.turn(ticket3));
    assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());
    assert_eq!(stood(engine3).0, [[1.0]]);
    assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());
    // Dropping the orphaned `ahead3` must restate the worker to 0 and wake
    // `ticket3` without waiting for another load report.
    drop(ahead3);
    assert_eq!(stood(engine3).0, [[0.0]]);
    assert_eq!(turn3.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(place3(Some(ticket3)).is_ok());

    // Case 4: On a sized `first-fit` admission (`sent.in_flight` paired with
    // `sent.tokens` or `sent.uncached_tokens`), adding an extra guard without
    // freeing room must not spuriously wake a waiting ticket, while adding an
    // extra guard whose restate drains completed dispatch credits and frees
    // usable token room MUST wake an eligible waiting ticket even though no
    // overload bit cleared.
    for token_metric in ["sent.tokens", "sent.uncached_tokens"] {
        let spec4 = queued(
            random_spec(
                1,
                json!({
                    "single": [
                        { "limit": 4, "metrics": [{ "name": "sent.in_flight" }] },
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
        // X (30 tok, unsent) pushes the worker to 100/100 tokens so C (50 tok)
        // queues under `first-fit`.
        let rx = place_sized(&tokens30, None).expect("X (30 tok) crosses 100/100");
        let Err(Unplaced::Held(ticket_c)) = place_sized(&tokens50, None) else {
            panic!("expected C (50 tok) to wait at 100/100 under {token_metric}");
        };
        let mut turn_c = pin!(engine4.turn(ticket_c));
        let (woke_c, waker_c) = recording_waker();
        let mut cx_c = Context::from_waker(&waker_c);
        assert!(turn_c.as_mut().poll(&mut cx_c).is_pending());

        // Dropping unsent X lowers tokens 100 -> 70 (clearing overload,
        // leaving 30 tokens of room). Sweep moves A+B (70 tok) into `stated`
        // without expiring their DispatchCredit; C needs 50 tokens so it stays
        // pending while the worker is no longer overloaded.
        drop(rx);
        engine4.sweep(Instant::now());
        woke_c.0.store(false, Ordering::SeqCst);
        assert!(
            turn_c.as_mut().poll(&mut cx_c).is_pending(),
            "C (50 tok) must stay pending at 70/100 under {token_metric}"
        );
        assert!(!woke_c.0.load(Ordering::SeqCst));

        // Adding an extra guard when NO credits have completed raises
        // `sent.in_flight` (2 -> 3) without freeing token room; must NOT
        // spuriously wake C.
        let gb_noop = placed_b.guard(None);
        assert!(
            !woke_c.0.load(Ordering::SeqCst),
            "extra guard without freed room must not spuriously wake C under {token_metric}"
        );

        // A completes (freeing 40 tokens in DispatchCredit without restating),
        // then B adds another guard (`restated_of_added` drops tokens 70 -> 30
        // without clearing any overload bit). The restate must wake C so it
        // can take its turn immediately.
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

/// Covers ahead-guard cancellation, shared-admission reconciliation, and reload eviction:
/// 1. Cancelling an unsent `Placed` while its `Placed::ahead` guard lives
///    releases `sent.requests` immediately without leaving a phantom request
///    charge, while transferring only the `sent.in_flight` unit (and resetting
///    `near.requests` so a subsequent request still crosses `sent.in_flight`).
/// 2. Across two admissions sharing a worker (both booked A + B and unbooked A
///    + B), a sweep between acquiring A's primary guard and dispatching it
///    never double-counts the guard in B (`limit: 2, reopen_at_percent: 25`
///    stays open at 1 live guard), and cancelling an unsent `Placed` on A while
///    its `ahead` guard lives immediately closes a `limit: 1` sibling B before
///    any report.
/// 3. Dropping an evicted unsent `Placed` *after* a policy reload and *before*
///    its `Placed::ahead` guard preserves eviction handoff (both under tight
///    hysteresis and on unlisted reload teardown) so dropping the orphaned
///    guard wakes the new generation's waiting ticket immediately with no
///    additional report or sweep.
#[tokio::test]
async fn sent_in_flight_ahead_cancel_requests_shared_admission_reconcile_and_reload_eviction() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: `{ sent.requests: 1, sent.in_flight: 2 }`: cancelling unsent
    // `Placed` while `ahead` lives immediately frees `sent.requests` so a 2nd
    // request places before any report, while keeping `sent.in_flight` at 1 so
    // a 3rd request is held at limit 2.
    let spec1 = random_spec(
        1,
        json!({
            "single": [
                { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
                { "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }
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
    // The report reads the live guard, which carries the booking's one
    // `sent.in_flight` unit, while `sent.requests` reads the booking.
    engine1.reported(&zero_load_snapshot(&list1), Instant::now());

    // Queue a 2nd request while p1's booking holds `sent.requests == 1`.
    let Err(Unplaced::Held(t2)) = place1(None) else {
        panic!("expected 2nd request to wait at sent.requests limit 1");
    };
    let mut turn2 = pin!(engine1.turn(t2));
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());

    // Cancel `placed1` while `ahead1` stays live. BEFORE any report or sweep:
    // `sent.requests` must drop to 0 and immediately wake `t2`, while
    // `sent.in_flight` stays at 1.
    drop(placed1);
    assert_eq!(
        turn2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "cancelling unsent Placed must release sent.requests immediately while ahead lives"
    );
    let p2 = place1(Some(t2)).expect("2nd request places at sent.requests=0, sent.in_flight=1");
    let placed2 = Placed::by_engine(Arc::clone(&p2.worker), Some(Box::new(p2.sides().0)), None);
    // Now `ahead1` (orphaned in_flight=1) + `placed2` (booking=1) reaches
    // `sent.in_flight == 2`, so a 3rd request must be held even before any
    // report.
    assert!(
        matches!(place1(None), Err(Unplaced::Held(_))),
        "orphaned ahead1 + p2 must hold 3rd request at sent.in_flight limit 2"
    );
    drop((placed2, ahead1));

    // Case 2a & 2b: Shared worker across admission A and admission B
    // (`limit: 2, reopen_at_percent: 25` on B). A sweep between acquiring A's
    // primary guard and dispatching must never double-count in B.
    let shared_doc = |a_has_admission: bool, b_limit: u32, b_reopen: u8| -> PolicySpec {
        let mut admissions = json!({
            "other": {
                "load_limits": {
                    "single": [{
                        "limit": b_limit,
                        "reopen_at_percent": b_reopen,
                        "metrics": [{ "name": "sent.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        });
        let mut binding_a = json!({ "match": { "model": "model-a" }, "profile": "p" });
        if a_has_admission {
            admissions["batch"] = json!({
                "load_limits": {
                    "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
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

    // Case 2a: Booked admission A + sibling B (`limit: 2, reopen: 25%`).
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
    // Warm up B's membership on the shared worker first.
    drop(ask_2a("model-b", &members2a_b).expect("B warms up"));
    engine2a.sweep(Instant::now());

    let pa = ask_2a("model-a", &members2a_a).expect("A places");
    let placed_a = Placed::by_engine(Arc::clone(&pa.worker), Some(Box::new(pa.sides().0)), None);
    let ahead_a = placed_a.ahead(None);
    // A sweep between `ahead()` and `sent()` reads A's live guard once on B,
    // and the dispatch adds no second unit there.
    engine2a.sweep(Instant::now());
    let guard_a = placed_a.sent(ahead_a);
    assert!(
        ask_2a("model-b", &members2a_b).is_ok(),
        "B (limit 2, reopen 25%) must stay open with 1 live guard from A"
    );
    drop(guard_a);

    // Case 2b: Unbooked route A (no load_limits) + sibling B (`limit: 2, reopen: 25%`).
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
    // The same through `Placed::ahead` on a fresh engine (the ask above left B
    // closed under its 25% reopen), with a sweep between the guard and its
    // send: the unbooked guard counts once on B, before and after its send.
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

    // Case 2d: a booked `A.ahead()` guard counts on sibling B at once, through
    // a sweep ahead of its send: B (`limit: 1`) holds while A's guard lives,
    // and reopens the moment the sent guard drops.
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

    // Case 2c: Booked admission A + sibling B (`limit: 1`). A's live ahead
    // guard counts on B, so cancelling unsent `placed_a` while it lives keeps B
    // closed before any report, then dropping `ahead` wakes B immediately.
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

    // Case 3: Evicted unsent `Placed::ahead` across policy reload (`gen 1` ->
    // `gen 2`), dropping `Placed` after reload and before `ahead` under
    // hysteresis (`limit: 2, reopen_at_percent: 50`) with an unrelated guard.
    let reload_evict_spec = |generation: u64| -> PolicySpec {
        putting_out(random_spec(
            generation,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "sent.in_flight" }]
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

    // High-priority arrival under gen 1 evicts the unsent victim; cancel the
    // gen 1 waiter so the gen 2 waiter is first in line after reload.
    let Err(Unplaced::Held(t1)) = place3(-5, None) else {
        panic!("expected gen 1 high-priority arrival to wait and evict");
    };
    assert!(
        pin!(preempted3.preempted()).poll(&mut noop_cx).is_ready(),
        "unsent ahead victim must be preempted"
    );
    engine3.give_up(t1, ReleaseReason::ClientGone);

    // Reload to gen 2 while both `placed3` and `ahead3` are still live.
    engine3
        .apply(counting_validated(&reload_evict_spec(2)))
        .expect("gen 2 applies");
    engine3.reported(&zero_load_snapshot(&list3), Instant::now());

    // Queue a gen-2 ticket at the overloaded worker (`worker.load() == 2`).
    let Err(Unplaced::Held(t2_gen2)) = place3(-5, None) else {
        panic!("expected gen 2 arrival to wait at 2/2");
    };
    let mut turn_gen2 = pin!(engine3.turn(t2_gen2));
    assert!(turn_gen2.as_mut().poll(&mut noop_cx).is_pending());

    // Drop `placed3` AFTER reload and BEFORE `ahead3`: old lease takes the
    // `Stood` path, while `ahead3`'s `GuardHold` keeps eviction handoff pending.
    drop(placed3);
    assert!(
        turn_gen2.as_mut().poll(&mut noop_cx).is_pending(),
        "gen 2 ticket must wait while ahead3 stays live"
    );

    // Dropping `ahead3` must run `GuardHold`'s eviction handoff against gen 2
    // and wake `t2_gen2` immediately even under 25% hysteresis with NO report
    // or sweep.
    drop(ahead3);
    assert_eq!(
        turn_gen2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dropping evicted unsent ahead guard after reload must wake gen 2 ticket immediately"
    );
    drop(unrelated3);

    // Case 3b: Unlisted unsent `Placed::ahead` across reload (`gen 1` ->
    // `gen 2`), dropping `Placed` after reload and before `ahead` on `limit: 1`
    // also wakes gen 2 immediately without waiting for another report or sweep.
    let unlisted_reload_spec = |generation: u64| -> PolicySpec {
        random_spec(
            generation,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

/// Covers live-snapshot reads and sibling-admission release rechecks:
/// 1. Cancelling an unsent placement while its `Placed::ahead` guard lives
///    moves nothing: the guard counts once, through sweeps before and after
///    the cancel, so a `limit: 2, reopen_at_percent: 25` worker stays open at
///    one live guard.
/// 2. Dropping an evicted unsent `Placed::ahead` guard wakes a waiting ticket
///    of a sibling admission on the same worker even where the eviction's own
///    waiter left, with no report or sweep.
#[tokio::test]
async fn sent_in_flight_live_count_survives_cancel_and_wakes_sibling_after_eviction() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: cancel while the ahead guard lives, swept on both sides.
    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Case 2: admission A (`batch`) puts out; admission B (`other`) shares the
    // worker. A's evicting waiter leaves, and B queues behind the evicted
    // victim's live ahead guard.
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
                        "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                },
                "other": {
                    "load_limits": {
                        "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }]
                    },
                    "scheduler": {
                        "mode": "enforce",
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
    // The evicting waiter leaves: A's order holds no ticket for the room.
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

/// Two admissions over one worker: `batch` (model `model-a`, where `a_limit`
/// is some) and `other` (model `model-b`), each a `sent.in_flight` load limit.
/// With `a_puts_out`, `batch` may put an unsent request out.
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
                    "metrics": [{ "name": "sent.in_flight" }]
                }]
            },
            "scheduler": {
                "mode": "enforce",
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

/// Covers concurrent ahead-guard races, unleased guards, and deferred restate wakeups:
/// 1. A read of a member's live count is one snapshot: a guard that ends and
///    a booking that is picked between its read of the guards and its read
///    of the unsent count are never counted together, and a move between the
///    two inside the read is counted once.
/// 2. Two outstanding `Placed::ahead` guards of one booking share its unit:
///    the first drop leaves the guard that lives on carrying it, and only the
///    last drop moves it back to the booking.
/// 3. Dropping a booked `ahead()` guard ahead of its placement, an unbooked
///    synchronous guard, or an unbooked `ahead()` guard wakes a sibling
///    admission's ticket at once (the sibling never counted the booking).
/// 4. After an eviction's one turn was handed, the evicted request's later
///    guard drops still restate the worker and wake a sibling admission.
#[tokio::test]
async fn sent_in_flight_live_read_is_one_snapshot_and_every_release_rechecks_siblings() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: one snapshot.
    let spec1 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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
        // X ends behind the read of the guards, and Y is picked ahead of the
        // read of the unsent count.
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

    // Case 2: two outstanding ahead guards share the booking's unit.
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

    // Case 3a: a booked ahead guard dropped ahead of its placement.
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

    // Case 3b & 3c: unbooked guards of route A (no admission), synchronous
    // and ahead of the send.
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

    // Case 4: A (`limit: 2, reopen 50%`) puts out a two-guard victim, whose
    // first drop hands A its one turn; the last drop must still wake B.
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

/// Covers the remaining `sent.in_flight` concurrency and release-wakeup cases:
/// 1. A second `Placed::ahead` guard covers `AheadState::join` and guard
///    acquisition in one in-flight transaction so dropping the first guard in
///    between never exposes zero load on a `limit: 1` worker.
/// 2. A synchronous `Placed::guard` racing cancellation of an earlier
///    `Placed::ahead` guard atomically transfers the pairing without briefly
///    counting both the guard and the restored booking unit on `limit: 2,
///    reopen_at_percent: 25`.
/// 3. An unleased `SingleFirst::Owing` synchronous guard (standard `random`
///    filters, `placement.lease().is_none()`) wakes a sibling `sent.in_flight`
///    admission on drop — via `Placed::guard`, extra guards on the same
///    `Placed`, and standalone `Placement::guard`.
/// 4. A guard-release recheck deferred onto an in-progress listed-guard
///    restate wakes waiting tickets on an unsized queue once the restate ends.
#[tokio::test]
async fn sent_in_flight_ahead_races_unleased_guards_and_deferred_restate_wake() {
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Case 1: second `ahead()` racing drop of first `ahead()` inside `join()`.
    let spec1 = random_spec(
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

    // Case 2: synchronous `guard()` racing release of an earlier `ahead()`
    // guard under `limit: 2, reopen_at_percent: 25` (back mark 0.5).
    let spec2 = random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Subcase 2b & 2c: guard() after ahead() already released, and guard()
    // while ahead() still lives (ahead() drop later must not restore unsent).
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

    // Case 3: unleased `SingleFirst::Owing` synchronous guards with standard
    // `random` filters must wake sibling `sent.in_flight` admissions on drop.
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
                        "metrics": [{ "name": "sent.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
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

    // 3a: primary synchronous `Placed::guard` on unleased `SingleFirst::Owing`.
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

    // 3b: extra guard on the same unleased `Placed` outliving the primary guard.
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

    // 3c: standalone `Placement::guard` on an unleased placement
    // where the guard drops while `Placement` still lives.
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

    // Case 4: deferred guard-release recheck during a listed guard's restate
    // must wake waiting tickets on an unsized queue once the restate finishes.
    let spec4 = putting_out(random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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

    // Retaining `_end_listed` prevents `GuardedSide`'s side drop from running
    // the lease-end recheck ahead of `GuardHold::drop`. When `g_listed` drops
    // (2 -> 1), `listed_guard_dropped` enters `Held::restate` (`restating` is
    // odd) and samples `worker.load() == 1` (above the 25% reopen mark of 0.5).
    // Dropping `g_unlisted` inside `at_the_in_flight_read` defers its recheck
    // onto the restate (so `woke4` stays false until `Held::restate` runs the
    // deferred recheck and `listed_guard_dropped` notifies waiters).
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

/// Covers unleased sibling-admission notification and unsent multi-`guard_ahead`
/// preemption lookahead:
/// 1. Under a document that reads `sent.in_flight`, an unleased single
///    placement taken before any `sent.in_flight` admission has listed the
///    worker still keeps its engine notification target, so when a sibling
///    admission joins the worker before the placement acquires its guard
///    (`Placement::guard`, `Placement::guard_ahead`, or `Placed::guard`),
///    acquiring the guard immediately closes the sibling's `limit: 1` latch
///    and dropping the guard after placement-first teardown wakes a waiter.
/// 2. Preempting an unsent listed placement that already holds two live
///    `guard_ahead()` guards on `limit: 2, reopen_at_percent: 25` credits both
///    live guards (not just the single booking unit), evicting the victim and
///    waking the higher-priority arrival in both teardown orders (placement
///    first or guards first), while still rejecting eviction when two separate
///    unsent placements each hold only one `guard_ahead()` guard.
#[tokio::test]
async fn sent_in_flight_unleased_sibling_and_unsent_multi_ahead_preemption() {
    let noop_waker = Waker::noop();
    let mut noop_cx = Context::from_waker(noop_waker);

    // Case 1: Unleased placement taken on model "plain" BEFORE sibling model
    // "gated" (`sent.in_flight`, `limit: 1`) has ever listed worker 0.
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
                        "metrics": [{ "name": "sent.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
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

        // 1a. Place unleased request on "plain" while "gated" has NEVER listed
        // worker 0 yet.
        let mut p_plain = place_model("plain", None)
            .map(Placement::kept)
            .expect("plain places unleased before sibling lists worker");
        assert!(
            !p_plain.leased(),
            "{mode:?}: plain binding must stay unleased (SingleFirst::Owing)"
        );

        // 1b. Sibling "gated" now joins/staffs worker 0 while load is still 0,
        // leaving its limit-1 latch open.
        let probe = place_model("gated", None).expect("gated joins worker at 0/1");
        drop(probe);
        assert_eq!(list[0].load(), 0);

        // 1c. Plain acquires its guard; it must immediately close gated's
        // limit-1 admission latch so the next gated arrival cannot bypass it.
        let g_plain = match mode {
            GuardMode::PlacementGuard => {
                let g = p_plain.guard(None);
                // Placement-first teardown leaves load at 1 until `g` drops.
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

    // Case 2: Unsent listed placement holding two live `guard_ahead()` guards
    // on `limit: 2, reopen_at_percent: 25` (back = 0.5) must be preemptible
    // (off_if = max(1, 2) = 2 -> stays_if = 0 <= 0.5) and wake the waiter in
    // both teardown orders (placement first or guards first).
    let spec2 = putting_out(random_spec(
        1,
        json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.in_flight" }]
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
        let (v, p) = engine.preemptible(|| place(-100, None).map(Placement::kept));
        let v = v.expect("victim places");
        let p = p.expect("victim listed");
        // Acquire two `guard_ahead()` guards BEFORE `sent(Side::Single)`.
        let g1 = v.guard_ahead(None);
        let g2 = v.guard_ahead(None);
        assert_eq!(list[0].load(), 2);
        engine.reported(&zero_load_snapshot(&list), Instant::now());
        assert_eq!(stood(engine).0, [[2.0]]);

        let Err(Unplaced::Held(t)) = place(-5, None) else {
            panic!("high-priority arrival must wait at 2/2");
        };
        assert!(
            pin!(p.preempted()).poll(&mut noop_cx).is_ready(),
            "placement_first={placement_first}: unsent 2-guard ahead victim must be evicted to drop load 2 -> 0 (<= 0.5)"
        );
        let mut turn = pin!(engine.turn(t));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        if placement_first {
            drop(v);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "two live guards still hold worker at 2/2"
            );
            drop(g1);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "one live guard still holds worker at 1/2 (> 0.5)"
            );
            woke.0.store(false, Ordering::SeqCst);
            drop(g2);
        } else {
            drop(g1);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "one live guard still holds worker at 1/2 (> 0.5)"
            );
            drop(g2);
            assert!(
                turn.as_mut().poll(&mut cx).is_pending(),
                "last unsent ahead guard restored unsent_in_flight=1 (> 0.5) until placement drops"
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

    // Case 2c (negative control): Two separate unsent placements each holding
    // one `guard_ahead()` guard on `limit: 2, reopen_at_percent: 25` must NOT
    // be evicted (each has off_if = max(1, 1) = 1 -> stays_if = 1 > 0.5).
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
    assert_eq!(list2c[0].load(), 2);
    engine2c.reported(&zero_load_snapshot(&list2c), Instant::now());
    assert_eq!(stood(engine2c).0, [[2.0]]);
    assert!(matches!(place2c(-5), Err(Unplaced::Held(_))));
    assert!(
        pin!(pa.preempted()).poll(&mut noop_cx).is_pending()
            && pin!(pb.preempted()).poll(&mut noop_cx).is_pending(),
        "neither unsent 1-guard victim alone drops load from 2 to <= 0.5"
    );
    drop((gb, ga, vb, va));
}

/// Covers unleased `Placement::alone` placements created before a policy reload
/// enables `sent.in_flight` (both `SingleFirst::Place` with no admission and
/// `sends_serve_load_limits` over an unlisted worker):
/// 1. Acquiring a bare guard (`Placement::guard`, `Placement::guard_ahead`, or
///    `Placed::from(worker).guard`) on a pre-reload `Placement::alone` after
///    `gen2` (`sent.in_flight`, `limit: 1`) has staffed the worker at `0/1`
///    immediately closes `gen2`'s admission latch via `WorkerRuntime`'s load
///    observer so the next `gen2` arrival cannot bypass `limit: 1`.
/// 2. Dropping a bare guard (`guard.kept().is_none()`) created before a reload
///    from a no-admission `SingleFirst::Place` policy to `gen2` (`sent.in_flight`,
///    `limit: 1`) immediately wakes a waiting `gen2` ticket without waiting for
///    the 1 s upkeep pass or another load report.
#[tokio::test]
async fn sent_in_flight_pre_reload_alone_placements_notify_limit_and_wake_waiters() {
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
                    "mode": "enforce",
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
                        "metrics": [{ "name": "sent.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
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
    .expect("gen2 sent.in_flight spec");

    #[derive(Clone, Copy, Debug)]
    enum BareGuardMode {
        PlacementGuard,
        PlacementGuardAhead,
        PlacedFromWorker,
    }

    // Case 1: Pre-reload `Placement::alone` placed under `gen1`, then `gen2`
    // reloads and staffs worker 0 at `0/1` (latch open), then the pre-reload
    // placement acquires its bare guard -> must immediately close `gen2`'s
    // limit-1 latch and wake a waiting `gen2` ticket when the bare guard drops.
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
            // Staff worker 0 under gen2 at 0/1 so gen2's limit-1 latch is open.
            let probe = place_model("gated", None).expect("gen2 probe staffs worker at 0/1");
            drop(probe);
            assert_eq!(list[0].load(), 0);

            // Acquiring a bare guard on the pre-reload `Placement::alone` must
            // close gen2's limit-1 latch immediately.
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

            // Placement-first teardown leaves load at 1; dropping the bare
            // guard wakes `t2` immediately via `WorkerRuntime`'s load observer.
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

    // Case 2: Bare guard created BEFORE reload under `SingleFirst::Place` (no
    // admission) and `unlisted_sibling`, then `gen2` reloads with
    // `sent.in_flight` (`limit: 1`), a `gen2` arrival waits at `1/1`, and
    // dropping the pre-reload bare guard wakes the waiter immediately without
    // upkeep or another report.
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

/// Covers concurrency, race, and custom-worker invariants for `WorkerRuntime`
/// load observers under `sent.in_flight`:
/// 1. Dropping an `ahead()` guard on admission A while admission B shares the
///    worker defers B's observer callback until A's `InFlightTx` closes, so no
///    lock (`tickets.file` / `Admitted::kept`) is acquired inside `InFlightTx`
///    and concurrent `Held::restate` (`sweep`) never deadlocks.
/// 2. Concurrent `pair_primary_guard` calls on sibling admissions A and B
///    sharing one worker defer observer reads until both `InFlightTx` and the
///    booking shard lock drop, preventing AB-BA spin deadlocks.
/// 3. Single-thread drop of an unlisted `ahead()` guard on a sized `first-fit`
///    admission A while sibling B has a waiting ticket never self-deadlocks
///    when B's wake inspects A's `first-fit` sizing, and wakes B at once.
/// 4. A classic guard release racing `Since::crossed()`'s `over.fetch_or`
///    under `limit: 2, reopen_at_percent: 50` revalidates the newly published
///    mark, clears the stale overload bit, and wakes any waiter that observed
///    the stale latch before revalidation finished.
/// 5. A bare guard release deferred during another pool's `Admitted::staffed`
///    (`Update::Join` -> `Held::restate`) propagates the reopening out of
///    `Held::refresh_until` / `Admitted::restated` / `Admitted::staffed` and
///    wakes waiting tickets immediately once `kept` unlocks.
/// 6. A custom `Worker` whose `runtime_state()` returns `None` (no
///    `WorkerRuntime` observer) still enforces `sent.in_flight` limits against
///    classic guards via `LoadLimits::has_unobservable_in_flight()` rechecks
///    ahead of `hold.rs`'s open-latch fast path.
#[tokio::test]
async fn sent_in_flight_observer_deadlock_freedom_races_and_unobservable_workers() {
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
                        "single": [{ "limit": limit_a, "metrics": [{ "name": "sent.in_flight" }] }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                },
                "adm_b": {
                    "load_limits": {
                        "single": [{ "limit": limit_b, "metrics": [{ "name": "sent.in_flight" }] }]
                    },
                    "scheduler": {
                        "mode": "enforce",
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

    // Case 1: Deferred observer execution on `AheadState::release_guard`
    // avoids calling `wake()` / acquiring locks while `InFlightTx` is open,
    // and never deadlocks against concurrent `Held::restate` (`engine.sweep`).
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

        // Staff both admissions on worker 0.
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

        // Inside `AheadState::release_guard` (after `decrement()` and while A's
        // `InFlightTx` is still open), B's observer must NOT have run `wake()` yet.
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

        // Concurrent stress: drop `ahead()` guard on T1 while T2 runs `sweep()`
        // (`Held::restate` holding `kept` and reading `in_flight()`). Move `pa`
        // into T1 so a timeout panic on the main thread unwinds no engine handle.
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

    // Case 2: Two concurrent `pair_primary_guard` calls on sibling admissions
    // sharing one worker must not AB-BA spin-deadlock on each other's `InFlightTx`.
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

    // Case 3: Single-thread drop of an unlisted `ahead()` guard on a sized
    // `first-fit` admission A while sibling B has a waiting ticket must not
    // self-deadlock when B's wake inspects A's `first-fit` sizing, and must
    // wake B's waiter immediately. Isolate the entire scenario (including the
    // engine and `Leaving` turn futures) inside the monitored thread so a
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
                                { "limit": 4, "metrics": [{ "name": "sent.in_flight" }] },
                                { "limit": 100, "metrics": [{ "name": "sent.uncached_tokens" }] }
                            ]
                        },
                        "scheduler": {
                            "mode": "enforce",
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
                            "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }]
                        },
                        "scheduler": {
                            "mode": "enforce",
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

            // Staff both admissions.
            drop(place_b(None).expect("mb staffs"));
            let pa1 = place_a(&tokens60, None).expect("pa1 (60 tok) places");
            let ahead1 = pa1.guard_ahead(None);
            assert_eq!(list[0].load(), 1);

            // Push adm_a to 100/100 tokens so a 50-token ticket queues under
            // `first-fit`, then drop the 40-token unsent placement so adm_a is open
            // at 60/100 while `ta` remains waiting and requires `in_flight()` sizing
            // inspection on every `tickets.reported()`.
            let pa2 = place_a(&tokens40, None).expect("pa2 (40 tok) crosses 100/100");
            let Err(Unplaced::Held(ta)) = place_a(&tokens50, None) else {
                panic!("50-token arrival must wait in adm_a first-fit queue");
            };
            drop(pa2);
            let mut turn_a = pin!(engine.turn(ta));
            let mut noop_cx = Context::from_waker(Waker::noop());
            assert!(turn_a.as_mut().poll(&mut noop_cx).is_pending());

            // Queue a waiting ticket on sibling adm_b while `ahead1` holds load 1/1.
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

    // Case 4: Classic guard release racing `Since::crossed()` under
    // `limit: 2, reopen_at_percent: 50` (back = 1.0) must revalidate the newly
    // published mark, clear the stale overload bit, and wake any waiter that
    // queued while the stale bit was briefly visible.
    {
        let spec4 = random_spec(
            1,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "sent.in_flight" }]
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

        // Staff worker 0 at 0/2, then acquire classic guard `g1` (load = 1, over = 0).
        drop(place(None).expect("staffs worker 0"));
        let g1 = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
        assert_eq!(list[0].load(), 1);

        // Step 1 fires inside `in_flight_past_near()` and arms Step 2.
        // Step 2 fires inside `Since::crossed()` AFTER reading `guards == 2`
        // and BEFORE `over.fetch_or(marks, SeqCst)`: it drops `g1` (`2 -> 1`,
        // whose observer sees `over == 0`) and arms Step 3.
        // Step 3 fires inside `rejudged_step` AFTER `over.fetch_or` has
        // published the stale overload mark: it queues a waiting ticket `t`
        // against the stale-closed latch so we verify wake delivery too.
        let queued_ticket: Arc<parking_lot::Mutex<Option<Ticket>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let queued_ticket_hook = Arc::clone(&queued_ticket);
        let members_hook = Arc::clone(&members);
        let g1_slot = RefCell::new(Some(g1));
        at_the_in_flight_read(move || {
            at_the_in_flight_read(move || {
                // Drop `g1` mid-`Since::crossed()` before `over.fetch_or`.
                drop(g1_slot.borrow_mut().take());
                at_the_in_flight_read(move || {
                    // Queue a waiter while the stale overload bit is set.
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
        // The worker must be open at 1/2 (<= back 1.0) without any report or sweep.
        assert!(
            place(Some(waited)).is_ok(),
            "worker must not remain stuck overloaded at 1/2 after stale-cross race"
        );
        drop(g2);

        // Case 4b: Revalidation racing a concurrent increment between the
        // revalidation read of 1 and its clearing CAS. The concurrent increment
        // observes the existing overload mark and skips writing; `Since::stabilize`
        // must hold `+free` until the follow-up re-cross finishes (so `room.arrives`
        // cannot admit a 3rd request even between CAS and re-cross) and keep the
        // worker marked full at 2/2.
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
                // Step 2 (`crossed()`): drop `g1b` (`2 -> 1`) before `fetch_or`
                // and arm Step 3 inside `rejudged_step`.
                drop(g1b_slot.borrow_mut().take());
                at_the_in_flight_read(move || {
                    // Step 3 (`rejudged_step` after reading `guards == 1`, before
                    // clearing CAS): acquire `g3` (`1 -> 2`), whose observer sees
                    // the existing mark and skips writing, and arm Step 4 inside
                    // the post-CAS `in_flight_past_near()` BEFORE `pending.flush()`.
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
        // Dropping one guard (`2 -> 1 <= back 1.0`) must reopen and wake `t_mid`.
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

        // Case 4c: Multi-band stabilization (`limit: 3, reopen_at_percent: 80`,
        // 50% `reserved_share` -> high band `-1` ceiling 3 / back 2.4, low band
        // `-100` ceiling 1.5 / back 1.2):
        // 1) Re-crossing only the lower-band mark (`1 -> 2` before clearing CAS)
        //    must preserve `net_cleared` for the higher band and wake a queued
        //    high-band ticket immediately while keeping low band closed.
        // 2) A set-only CAS in `rejudged_step` that adds a stale higher-band
        //    mark (`2 -> 3 -> 2`) must also be revalidated by `stabilize`,
        //    leaving the high band open at 2/3.
        let spec4c = queued(
            random_spec(
                1,
                json!({
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 80,
                        "metrics": [{ "name": "sent.in_flight" }]
                    }]
                }),
                4,
            ),
            json!([
                { "priority": -11, "size": 4, "timeout_ms": 1000 },
                { "priority": -1, "size": 4, "timeout_ms": 1000, "reserved_share": 0.5 }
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

        // 4c-i: Stale sample of 3 sets both high and low marks; queue high-band
        // ticket; drop to 1 before revalidation read, then raise `1 -> 2`
        // before CAS -> retry re-sets only low mark, high-band ticket wakes.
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
            // Step 1 (`in_flight_past_near`): arm Step 2 inside `crossed()`.
            at_the_in_flight_read(move || {
                // Step 2 (`crossed()`): drop BOTH `b1` and `b2` (`3 -> 1`)
                // before `over.fetch_or` sets high+low marks, and arm Step 3.
                drop(b12_slot.borrow_mut().take());
                at_the_in_flight_read(move || {
                    // Step 3 (`rejudged_step` after reading `guards == 1`,
                    // before clearing CAS): queue a high-band ticket against
                    // the stale-closed high band, then acquire a 2nd guard
                    // (`1 -> 2`) so the post-clear re-cross restores ONLY the
                    // low-band mark while high band stays net-cleared.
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

        // 4c-ii: Set-only CAS in `rejudged_step` adding a stale high-band mark
        // must also be revalidated by `stabilize` so high band stays open at 2/3.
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
        // Set low-band mark cleanly at `load == 2`.
        assert!(matches!(place4c_u(-100), Err(Unplaced::Held(_))));
        // Acquire `u3` (`load == 3`) with `over` still holding only low-band mark.
        let u3 = Placed::from(Arc::clone(&custom4c)).guard(None);
        let u3_slot = RefCell::new(Some(u3));
        // Inside `recheck_unobservable_in_flight` -> `rejudged_step`: after
        // reading `guards == 3`, drop `u3` (`3 -> 2`) so the CAS is set-only
        // (`L -> H | L`) with a stale high-band mark. `stabilize` must loop and
        // clear `H`, keeping high band open at 2/3!
        at_the_in_flight_read(move || {
            drop(u3_slot.borrow_mut().take());
        });
        assert!(
            place4c_u(-1).is_ok(),
            "set-only CAS adding stale high-band mark must revalidate and keep high band open at 2/3"
        );
        drop((u1, u2));

        // Case 4d: Two-worker pool (`A` full, `B` idle -> `free == 1`, latch open).
        // When `A` hits Case 4b's clear-then-recross race inside `Since::stabilize`,
        // `PendingFree::apply_closing` must cancel the re-cross's `-1` against the
        // deferred `+1` so `free` never dips `1 -> 0` (which would close the latch
        // and strand a FIFO waiter on an idle worker `B` once `net_cleared == 0`).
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
                // Step 1 (`in_flight_past_near`): arm Step 2 inside `crossed()`.
                at_the_in_flight_read(move || {
                    // Step 2 (`crossed()`): drop `g1d` (`2 -> 1`) before `fetch_or`
                    // sets `over_A` (`free: 2 -> 1`), and arm Step 3 inside `rejudged_step`.
                    drop(g1d_slot.borrow_mut().take());
                    at_the_in_flight_read(move || {
                        // Step 3 (`rejudged_step`, after reading `guards == 1`, before
                        // clearing CAS): re-acquire `g3d` (`1 -> 2`) on `A`, then arm
                        // Step 4 inside the post-recross `rejudged_step` (after
                        // `crossed_with_pending` and before `pending.flush()`).
                        let g3d = WorkerLoadGuard::with_key(Arc::clone(&worker_a), None);
                        *g3d_hook.lock() = Some(g3d);
                        at_the_in_flight_read(move || {
                            // Skip `in_flight_past_near` before re-cross; arm inside `crossed_with_pending`.
                            at_the_in_flight_read(move || {
                                // Inside `crossed_with_pending`: arm Step 4 inside the
                                // post-recross `rejudged_step` iteration (before `flush`).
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

    // Case 5: Bare guard release racing `Admitted::staffed` (`Update::Join` ->
    // `Held::restate` while `restating` is odd) defers recheck to the end of
    // `Held::restate`; `staffed()` must propagate the reopening and wake
    // waiting tickets immediately after `kept` unlocks.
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

        // Staff `adm_a` on worker 0, hold a bare guard at 1/1, and queue `ta`.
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

        // Drop `bare` inside `Held::restate`'s `in_flight()` read for `adm_a`
        // triggered by `adm_b`'s first `place_b` (`Admitted::staffed` ->
        // `Update::Join`). Because `restating` is odd during that read, the
        // observer leaves rechecking to `Held::restate`.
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

    // Case 6: Custom `Worker` with `runtime_state() == None` (no
    // `WorkerRuntime` observer) must still enforce `sent.in_flight` `limit: 1`
    // against classic guards before `hold.rs`'s open-latch fast path.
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
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

        // Staff custom worker at 0/1 so latch starts open.
        drop(place(None).expect("staffs unobservable worker at 0/1"));
        assert_eq!(custom.load(), 0);

        // Acquire a bare classic guard (no observer callback fires).
        let classic = Placed::from(Arc::clone(&custom)).guard(None);
        assert!(classic.kept().is_none());
        assert_eq!(custom.load(), 1);

        // Next arrival must be held (not bypass limit 1 at the open-latch fast path).
        let Err(Unplaced::Held(ticket)) = place(None) else {
            panic!("unobservable worker with live classic guard must enforce limit 1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        // Dropping the classic guard clears load; the next admission check
        // rechecks unobservable members and wakes the waiting ticket immediately
        // while queueing the new arrival behind it.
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

        // Engine-placed `Placed::guard` on an unobservable worker also closes
        // limit 1 and wakes a waiter immediately on guard drop.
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

        // Case 6b: Unobservable worker acquiring a classic guard during a
        // concurrent `sweep()` (`Held::restate` holding `kept`) must block on
        // `self.kept` until the restate publishes both counts and latch
        // (deterministic contention handshake via `at_the_unobservable_recheck`).
        {
            let (in_restate_tx, in_restate_rx) = mpsc::channel();
            let (release_sweep_tx, release_sweep_rx) = mpsc::channel();
            let (recheck_entered_tx, recheck_entered_rx) = mpsc::channel();
            let (arrival_done_tx, arrival_done_rx) = mpsc::channel();
            let saw_contended = Arc::new(AtomicBool::new(false));
            let saw_contended_hook = Arc::clone(&saw_contended);
            let sweep_thread = thread::spawn(move || {
                at_the_in_flight_read(move || {
                    // Inside `Held::restate` right after reading `guards == 0`
                    // with `restating` odd and `kept` locked.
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

        // Case 6c: Ticket cancellation handoff (`Leaving::drop` -> `give_up` ->
        // `File::left`) on an unobservable worker must refresh live load before
        // granting the next FIFO ticket a booked turn so acquiring a classic
        // guard ahead of giving up ticket 1 cannot over-admit ticket 2.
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

            // Release `g_hold` and sweep so `t_first` receives the one booked turn
            // while `t_second` stays waiting.
            drop(g_hold);
            engine.sweep(Instant::now());
            assert!(turn_second.as_mut().poll(&mut cx_second).is_pending());

            // Acquire a new classic guard BEFORE giving up `t_first`'s turn.
            let g_block = Placed::from(Arc::clone(&custom)).guard(None);
            assert_eq!(custom.load(), 1);

            // Dropping `turn_first` unpolled invokes `Leaving::drop -> give_up ->
            // File::left -> room.unbook -> wake`. Must refresh `custom` first
            // and NOT grant `t_second` a booked turn while `g_block` holds 1/1.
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

            // Releasing `g_block` + sweep must then wake `t_second` and allow it to place.
            drop(g_block);
            engine.sweep(Instant::now());
            assert!(woke_second.0.load(Ordering::SeqCst));
            assert_eq!(
                turn_second.as_mut().poll(&mut cx_second),
                Poll::Ready(Turn::Now)
            );
            drop(place(Some(t_second)).expect("t_second places once blocking classic guard drops"));
        }

        // Case 6c-ii: Canceling the only booked turn (with no other waiters)
        // on an unobservable worker while a classic guard holds 1/1 must refresh
        // BEFORE `room.unbook` so the latch NEVER opens (which would let a
        // concurrent arrival paused after `Loaded::worker_limits` bypass limit 1).
        {
            let g_hold = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_only)) = place(None) else {
                panic!("t_only must queue at 1/1");
            };
            let mut turn_only = Box::pin(engine.turn(t_only));
            assert!(turn_only.as_mut().poll(&mut noop_cx).is_pending());
            assert_eq!(stood(engine).1, 0, "no turn is booked before sweep");

            // Release `g_hold` and sweep so `t_only` holds the single booked turn
            // with zero other waiters (`turns_out == 1`).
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

            // Acquire a classic guard BEFORE canceling `t_only`.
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

            // Dropping `turn_only` runs `File::left` for the sole booked turn.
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

        // Case 6c-iii: Acquiring a classic guard AFTER `File::left`'s pre-unbook
        // refresh samples zero guards and BEFORE `room.unbook` releases the turn
        // must still be caught by the post-unbook refresh before `File::wake`
        // grants the next FIFO waiter a turn at 1/1.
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

            // Pre-unbook `recheck_unobservable` reads `in_flight()` once inside
            // `stabilize(false)` and once for `after`. Acquire `g_mid` right
            // inside `after` (after `stabilize` sampled 0 and before `room.unbook`).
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

        // Case 6c-iv: A panic during either `File::left`'s pre-unbook or
        // post-unbook refresh (e.g. from a custom `Worker::load()`) must still
        // release the ticket's booked turn AND keep admission fail-closed
        // (marking capacity stale) until a later successful recheck runs, so a
        // live or late classic guard can never be bypassed with stale counts.
        {
            // 1) Pre-unbook refresh panic while a classic guard holds 1/1.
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

            at_the_unobservable_recheck(move |_| {
                panic!("simulated custom Worker::load panic during pre-unbook refresh");
            });
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                drop(turn_panic);
            }));
            assert!(
                unwound.is_err(),
                "test hook must trigger an unwind inside File::left pre-unbook refresh"
            );
            assert_eq!(
                stood(engine).1,
                0,
                "panic during pre-unbook refresh must release the booked turn instead of leaking it"
            );
            assert!(
                !room_p1.open(),
                "panic during pre-unbook refresh must keep latch closed instead of reopening with stale capacity"
            );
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

            // 2) Post-unbook refresh panic with a late classic guard acquired
            //    after the pre-unbook sample (combined 6c-iv + 6c-v): cleanup
            //    must mark capacity stale before releasing `unbooking` so the
            //    latch stays closed at 1/1 instead of reopening with stale free=1.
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
            at_the_in_flight_read(move || {
                at_the_in_flight_read(move || {
                    let g = Placed::from(Arc::clone(&custom_p2)).guard(None);
                    *g_late_p2_hook.lock() = Some(g);
                    at_the_unobservable_recheck(move |_| {
                        panic!("simulated custom Worker::load panic during post-unbook refresh");
                    });
                });
            });
            let unwound2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                drop(turn_panic2);
            }));
            assert!(
                unwound2.is_err(),
                "test hook must trigger an unwind inside File::left post-unbook refresh"
            );
            assert_eq!(stood(engine).1, 0);
            assert!(
                !room_p2.open(),
                "panic during post-unbook refresh must keep latch closed with stale capacity while g_late holds 1/1"
            );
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

            // 3) Post-unbook refresh panic on an idle worker stays fail-closed
            //    immediately after unwind and recovers on the next successful recheck.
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
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    panic!("simulated post-unbook refresh panic on idle worker");
                });
            });
            let unwound3 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                drop(turn_panic3);
            }));
            assert!(unwound3.is_err());
            assert_eq!(stood(engine).1, 0);
            assert!(
                !room_p3.open(),
                "post-unbook panic must remain fail-closed until a fresh recheck succeeds"
            );
            drop(
                place(None)
                    .expect("next successful arrival recheck must clear stale flag and place"),
            );
            assert!(
                room_p3.open(),
                "successful recheck on idle worker must reopen the latch"
            );

            // 4) Pre-unbook refresh panic (`tickets.rs` first refresh before
            //    `room.unbook`) must keep the latch held across `room.unbook`
            //    and mark unobservable capacity stale AFTER decrementing
            //    `turns_out` and BEFORE releasing the unbook hold, so a
            //    concurrent recheck that sampled 0 while `turns_out == 1`
            //    cannot clear the stale flag and let a subsequent classic guard
            //    reopen admission at 1/1.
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
            let cleanup_hook_ran = Arc::new(AtomicBool::new(false));
            let cleanup_hook_ran_cb = Arc::clone(&cleanup_hook_ran);
            let closed_before_recheck = Arc::new(AtomicBool::new(false));
            let closed_before_recheck_cb = Arc::clone(&closed_before_recheck);
            let closed_after_recheck = Arc::new(AtomicBool::new(false));
            let closed_after_recheck_cb = Arc::clone(&closed_after_recheck);
            at_the_unobservable_recheck(move |_| {
                panic!("simulated pre-unbook refresh panic with late classic guard");
            });
            at_the_left_cleanup_unbook(move || {
                // Runs at entry to `LeftCleanup::drop`'s `room.unbook` while
                // `turns_out == 1` and worker load is still 0. With the old
                // ordering (marking stale before `room.unbook` without holding
                // `unbooking`), this concurrent recheck would clear the stale
                // flag and `room.unbook` would then reopen admission at 1/1.
                cleanup_hook_ran_cb.store(true, Ordering::SeqCst);
                closed_before_recheck_cb.store(
                    !room_p4_hook.open() && room_p4_hook.unbooking_closed(),
                    Ordering::SeqCst,
                );
                let doc = engine.in_force();
                let admitted_p4 = doc.spec.engine().admitted().expect("admitted_p4 exists");
                let _ = admitted_p4.recheck_unobservable_in_flight(&room_p4_hook);
                closed_after_recheck_cb.store(
                    !room_p4_hook.open() && room_p4_hook.unbooking_closed(),
                    Ordering::SeqCst,
                );
                let g = Placed::from(Arc::clone(&custom_p4)).guard(None);
                *g_late_p4_hook.lock() = Some(g);
            });
            let unwound4 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                drop(turn_panic4);
            }));
            assert!(
                unwound4.is_err(),
                "test hook must trigger an unwind inside File::left pre-unbook refresh"
            );
            assert!(
                cleanup_hook_ran.load(Ordering::SeqCst),
                "at_the_left_cleanup_unbook hook must have run at entry to LeftCleanup::drop's room.unbook"
            );
            assert!(
                closed_before_recheck.load(Ordering::SeqCst)
                    && closed_after_recheck.load(Ordering::SeqCst),
                "unbook hold must keep admission closed at entry to room.unbook even across a concurrent recheck"
            );
            assert_eq!(stood(engine).1, 0, "turn must be released on unwind");
            assert!(
                !room_p4.open() && room_p4.unbooking_closed(),
                "LeftCleanup must mark capacity stale after room.unbook so latch stays closed at 1/1"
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

        // Case 6c-v: Canceling the sole booked turn when a classic guard is
        // acquired AFTER the pre-unbook sample and BEFORE `room.unbook` must
        // keep the latch CLOSED between `room.unbook` and the second refresh
        // (preventing an arrival past `Loaded::worker_limits` from bypassing
        // limit 1 via the open-latch fast path).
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
                    // Acquired AFTER pre-unbook `stabilize(false)` sampled 0
                    // and BEFORE `room.unbook` releases `t_sole`.
                    let g = Placed::from(Arc::clone(&custom_hook)).guard(None);
                    *g_late_hook.lock() = Some(g);
                    // Observe latch and `turns_out` at the start of the second
                    // (post-unbook) refresh, AFTER `room.unbook` has run and
                    // BEFORE the second refresh reads `g_late`.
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

        // Case 6c-vi: `Booking::end` path coverage (mirror of 6c-v + panic
        // rollback of newly recorded bookings in `Booking::keep` and
        // `Booking::keep_charged`).
        {
            // 1) Mirror of 6c-v on `Booking::keep -> Booking::end` with limit 2:
            //    acquiring a classic guard after `Booking::end`'s pre-unbook
            //    sample and before `drop(self)` must keep the latch closed
            //    until the post-unbook refresh completes.
            let raw_end = pool(1);
            let custom_end =
                smg_worker::test_support::without_runtime_state(Arc::clone(&raw_end[0]));
            let list_end: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&custom_end)]);
            let members_end = PublishedList::new(Arc::clone(&list_end));
            let spec_end = random_spec(
                1,
                json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

            // Hook 1: `Loaded::holding_limits` -> Hook 2: `Loaded::worker_verdicts`
            // -> Hook 3: `Booking::end` pre-unbook refresh (after `Booking::keep`
            // recorded 1 unsent booking, total 1/2): take `g_late_end` on the
            // `after` read (`stabilize` sampled 1/2), then observe the latch at
            // Hook 4 (`Booking::end` post-unbook refresh, after `drop(self)`).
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

            // 2) Panic during `Booking::end` post-unbook refresh must roll back
            //    the newly recorded unsent booking in `Booking::keep` so the
            //    slot is not permanently leaked once `InProcess::caught` catches it.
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

            at_the_unobservable_recheck(move |_| {
                // 1: holding_limits -> 2: worker_verdicts -> 3: Booking::end pre-unbook
                // -> 4: Booking::end post-unbook panic (after Booking::keep & drop(self))
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            panic!(
                                "simulated Worker::load panic in Booking::end after Booking::keep"
                            );
                        });
                    });
                });
            });
            assert!(
                place(Some(t_keep_panic)).is_err(),
                "InProcess::caught must catch panic in Booking::end and fail the placement"
            );
            assert_eq!(stood(engine).1, 0, "turn must be released on unwind");
            assert!(
                !room_kp.open(),
                "unwound Booking::end must leave room fail-closed until next recheck"
            );
            drop(place(None).expect(
                "rolled-back Booking::keep booking must not leak the 1/1 slot on the next arrival",
            ));
            assert!(room_kp.open());

            // 2b) Pre-unbook refresh panic in `Booking::end` (after `Booking::keep`
            //     recorded a booking and before `Booking::release_turn`) must also
            //     roll back the booking, hold `unbooking` across `unbook`, mark
            //     stale after `turns_out` decrements, and stay closed behind a
            //     late classic guard.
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
            at_the_unobservable_recheck(move |_| {
                // 1: holding_limits -> 2: worker_verdicts -> 3: Booking::end pre-unbook panic
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        let g = Placed::from(Arc::clone(&custom_pre)).guard(None);
                        *g_late_pre_hook.lock() = Some(g);
                        panic!("simulated Worker::load panic in Booking::end pre-unbook refresh");
                    });
                });
            });
            assert!(place(Some(t_pre_panic)).is_err());
            assert_eq!(stood(engine).1, 0);
            assert!(!room_pre.open() && room_pre.unbooking_closed());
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

            // 2c) Panic inside `Admitted::record -> Since::picked -> judged()`
            //     reading custom `Worker::load()` (before `Booking::keep` arms
            //     `RollbackBooking` or inserts into `kept.booked`) must undo
            //     `on` and `unsent_in_flight` so the 1/1 slot does not leak.
            let doc_rec = engine.in_force();
            let room_rec = Rooms::room(&*doc_rec, "batch", MODEL, FIRST).expect("room_rec exists");
            assert!(room_rec.open());
            at_the_unobservable_recheck(move |_| {
                // 1: holding_limits -> 2: worker_verdicts (runs 2 `in_flight` reads
                //    in `recheck_unobservable`), then 3rd `in_flight` read is inside
                //    `Admitted::record -> Since::picked -> judged()`.
                at_the_unobservable_recheck(move |_| {
                    at_the_in_flight_read(move || {
                        at_the_in_flight_read(move || {
                            at_the_in_flight_read(move || {
                                panic!(
                                    "simulated Worker::load panic inside Admitted::record -> Since::picked"
                                );
                            });
                        });
                    });
                });
            });
            assert!(
                place(None).is_err(),
                "InProcess::caught must catch panic inside Admitted::record -> Since::picked"
            );
            assert!(
                !room_rec.open() && room_rec.unbooking_closed(),
                "the rollback of `picked` must mark capacity stale on unwind"
            );
            drop(place(None).expect(
                "rolled-back Since::picked must not leak the 1/1 slot on the next arrival",
            ));
            assert!(room_rec.open());

            // 3) `Booking::keep_charged` rollback on a warm `cache_aware` ticket
            //    with both uncached and cached token budgets and nonzero
            //    `body_tokens`: both a panic in `Booking::end` (after storing
            //    the charge) and a panic in `Admitted::record_charged ->
            //    Since::picked` (before storing the charge) must apply
            //    `untrued`, restoring the cached budget and charging the
            //    estimated tokens to the uncached budget, without leaking
            //    either the charge entry or the 1/1 `sent.in_flight` slot.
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
                    json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

                // Warm the worker with the prompt (uncached ~4096, cached ~0).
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

                // (a) Panic in `Booking::end` post-unbook refresh after `Booking::keep_charged`.
                let g_hold_w1 = Placed::from(Arc::clone(&custom_warm)).guard(None);
                let Err(Unplaced::Held(t_w1)) = place_warm(-100, None) else {
                    panic!("warm ticket t_w1 must queue at 1/1");
                };
                // Queued warm ticket charged its whole body to the cached budget.
                assert_budgets(whole, whole, "after queueing warm t_w1");
                let mut turn_w1 = pin!(engine_warm.turn(t_w1));
                assert!(turn_w1.as_mut().poll(&mut noop_cx).is_pending());
                drop(g_hold_w1);
                engine_warm.sweep(Instant::now());
                assert_eq!(stood(engine_warm).1, 1);
                assert_eq!(turn_w1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                let doc_w = engine_warm.in_force();
                let room_w = Rooms::room(&*doc_w, "batch", MODEL, FIRST).expect("room_w exists");

                at_the_unobservable_recheck(move |_| {
                    // 1: holding_limits -> 2: worker_verdicts -> 3: Booking::end pre-unbook
                    // -> 4: Booking::end post-unbook panic
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            at_the_unobservable_recheck(move |_| {
                                panic!(
                                    "simulated Worker::load panic in Booking::end after warm keep_charged"
                                );
                            });
                        });
                    });
                });
                assert!(place_warm(-100, Some(t_w1)).is_err());
                assert_eq!(stood(engine_warm).1, 0);
                assert!(!room_w.open());
                assert_eq!(
                    kept_words(),
                    0,
                    "rolled-back warm keep_charged must remove its stored charge entry"
                );
                assert_budgets(
                    2.0 * whole,
                    0.0,
                    "after Booking::end rollback (untrued moves cached estimate to uncached)",
                );

                // (b) Panic in `Admitted::record_charged -> Since::picked` before
                //     `kept.charged` is inserted: must ALSO apply `untrued` and
                //     release the 1/1 slot cleanly.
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
                at_the_unobservable_recheck(move |_| {
                    // 1: holding_limits -> 2: worker_verdicts (2 in_flight reads),
                    // then 3rd read is inside `record_charged -> Since::picked`.
                    at_the_unobservable_recheck(move |_| {
                        at_the_in_flight_read(move || {
                            at_the_in_flight_read(move || {
                                at_the_in_flight_read(move || {
                                    panic!(
                                        "simulated Worker::load panic in record_charged -> Since::picked"
                                    );
                                });
                            });
                        });
                    });
                });
                assert!(place_warm(-100, Some(t_w2)).is_err());
                assert_eq!(stood(engine_warm).1, 0);
                assert!(!room_w.open());
                assert_eq!(kept_words(), 0);
                assert_budgets(
                    3.0 * whole,
                    0.0,
                    "after record_charged -> Since::picked rollback (untrued moves cached estimate to uncached)",
                );
                // Slot is NOT leaked: next arrival recovers and places cleanly.
                let p_after_warm = engine_warm
                    .place(&request(
                        -100,
                        0,
                        None,
                        WorkerLists::Single(members_warm.lent()),
                    ))
                    .map(Placement::kept)
                    .expect("next arrival places cleanly after warm keep_charged rollbacks");
                drop(p_after_warm);
                assert!(room_w.open());
            }

            // 3c) `single_sized` (`sent.uncached_tokens` + `sent.in_flight` on
            //     a dual-budget token rate limit): a custom worker panic in
            //     `holding_limits` (before `single_charged` runs) leaves `t_sized`
            //     granted on file without moving budgets; once `single_sized`
            //     consumes `t_sized` ahead of `worker_verdicts`, a panic in
            //     `worker_verdicts` releases the turn and moves the cached
            //     estimate to uncached once without leaking the 1/1 slot.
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
                            { "limit": 1, "metrics": [{ "name": "sent.in_flight" }] },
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

                // Warm the worker so subsequent arrivals estimate 100% cached.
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

                // Hold at 1/1, queue warm ticket `t_sized` (estimated cached = BODY_TOKENS),
                // then release and sweep so `t_sized` is granted its turn.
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

                // 1st attempt: panic inside `holding_limits` before `single_charged`
                // enters `step_ticket` — `t_sized` remains granted with budgets intact.
                let panicked_s0 = Arc::new(AtomicBool::new(false));
                let panicked_s0_cb = Arc::clone(&panicked_s0);
                at_the_unobservable_recheck(move |_| {
                    panicked_s0_cb.store(true, Ordering::SeqCst);
                    panic!("simulated Worker::load panic in holding_limits before single_sized");
                });
                assert!(place_sized(-100, Some(t_sized)).is_err());
                assert!(panicked_s0.load(Ordering::SeqCst));
                assert_eq!(
                    stood(engine_sized).1,
                    1,
                    "t_sized remains granted on file when holding_limits panics before single_charged"
                );
                assert_budgets(
                    whole,
                    whole,
                    "after holding_limits unwind before single_charged",
                );

                // 2nd attempt: `single_sized` consumes `t_sized` via `step_ticket`
                // ahead of `worker_verdicts`; a panic in `worker_verdicts` releases
                // the turn and moves the cached estimate to uncached once.
                let panicked_s1 = Arc::new(AtomicBool::new(false));
                let panicked_s1_cb = Arc::clone(&panicked_s1);
                at_the_unobservable_recheck(move |_| {
                    // 1: holding_limits -> 2: worker_verdicts panic
                    at_the_unobservable_recheck(move |_| {
                        panicked_s1_cb.store(true, Ordering::SeqCst);
                        panic!("simulated Worker::load panic in single_sized -> worker_verdicts");
                    });
                });
                assert!(place_sized(-100, Some(t_sized)).is_err());
                assert!(panicked_s1.load(Ordering::SeqCst));
                assert_eq!(
                    stood(engine_sized).1,
                    0,
                    "step_ticket consumed t_sized before worker_verdicts, so unwind releases its turn"
                );
                assert_budgets(
                    2.0 * whole,
                    0.0,
                    "after worker_verdicts unwind (untrued moves estimate once)",
                );

                // 3rd attempt: the 1/1 slot is not leaked — a fresh request places
                // cleanly and completes as fully uncached.
                let mut placed_s = place_sized(-100, None)
                    .expect("fresh request places cleanly after single_sized unwind");
                placed_s.sent(Side::Single);
                let mut ok_s = Outcome::reported(200, TransportClass::Ok);
                ok_s.tokens_in = BODY_TOKENS;
                ok_s.tokens_out = 1;
                ok_s.tokens_cached = 0;
                placed_s.ended(Side::Single, ok_s);
                drop(placed_s);
                assert_eq!(stood(engine_sized).1, 0);
                assert_budgets(
                    3.0 * whole,
                    0.0,
                    "after clean follow-up placement completion",
                );
            }

            // 4) Mixed pool (observable worker A + unobservable worker B at
            //    limit 1): when a turn fills observable A and B's `load()`
            //    panics during `Booking::end`, rolling back A's pick leaves
            //    A's overload mark set until the next recheck. With B full
            //    behind a classic guard, the very next arrival's recheck must
            //    rejudge observable A before clearing stale capacity and place
            //    immediately on idle A without waiting for a sweep.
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
                    json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

                // Free observable A while unobservable B stays full at 1/1.
                drop(g_obs);
                assert_eq!(stood(engine_mix).1, 1);
                assert_eq!(turn_mix.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
                let doc_mix = engine_mix.in_force();
                let room_mix =
                    Rooms::room(&*doc_mix, "batch", MODEL, FIRST).expect("room_mix exists");

                // `t_mix` picks observable A (`not-overloaded` excludes full B),
                // filling A to 1/1, then unobservable B panics in `Booking::end`.
                at_the_unobservable_recheck(move |_| {
                    // 1: holding_limits -> 2: worker_verdicts -> 3: Booking::end pre-unbook
                    // -> 4: Booking::end post-unbook panic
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

                // Without any `sweep()`, the next arrival must rejudge idle
                // observable A before clearing stale capacity and place on A!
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

        // Case 6c-vii: A temporary unbook hold (`unbooking != 0`) must defer
        // preemption instead of reporting the pool full or evicting a
        // lower-band victim while another worker still has room. Uses
        // `not-overloaded` so W0 (at 2/2) is excluded before booking and W1 is
        // deterministically booked to 1/2 (`[2.0, 1.0]`).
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
                json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

            // Put W0 at 1/2 (`g0`) and W1 at 2/2 (`g1a`, `g1b`), then place a
            // preemptible low-band victim deterministically on W0 (`not-overloaded`
            // excludes W1, taking W0 to 2/2).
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

            // Both W0 and W1 are now at 2/2. Queue a low-band ticket `t_turn`,
            // then release W1's guards (`W1` at 0/2) and sweep so `t_turn` gets
            // the booked turn (`turns_out == 1`, `free == 1`).
            let Err(Unplaced::Held(t_turn)) = place_p(-100, None) else {
                panic!("t_turn must queue when both workers are at 2/2");
            };
            let mut turn_p = pin!(engine_p.turn(t_turn));
            assert!(turn_p.as_mut().poll(&mut noop_cx).is_pending());
            drop((g1a, g1b));
            engine_p.sweep(Instant::now());
            assert_eq!(stood(engine_p).1, 1);
            assert_eq!(turn_p.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

            // Place `t_turn` onto W1 (`not-overloaded` excludes overloaded W0
            // before booking, taking W1 to 1/2 -> still has room `free == 1`!).
            // Inside `Booking::end`'s post-unbook refresh (where `unbooking == 1`
            // and `turns_out == 0`), send a `can_preempt` high-band arrival `-5`.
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
                // 1: holding_limits -> 2: worker_verdicts -> 3: Booking::end pre-unbook
                // -> 4: Booking::end post-unbook (unbooking == 1, turns_out == 0)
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

        // Case 6c-viii: Deferred preemption recovery when an unobservable
        // unbook hold overlaps a `can_preempt` arrival and a classic guard
        // fills the unobservable worker before the post-unbook refresh.
        {
            // (a) `File::left` turn cancel + classic guard on unobservable B
            //     between `serves` and `holds` (`at_the_put_out_look`): `holds`
            //     defers instead of rejecting victim A on stale `free=1`, and
            //     retries once the post-unbook refresh completes (`free=0`),
            //     evicting victim A.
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
                    json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

                // Hold B at 1/1 (`g_b`), place low-band victim on A (`1/1`),
                // queue low-band `t_b`, drop `g_b` and sweep so B backs the
                // granted turn (`turns_out == 1`, stale `free == 1`).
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

                // Spawn a thread that waits to cancel `turn_b`, acquires a
                // classic guard on B between `File::left`'s pre-unbook refresh
                // and `room.unbook`, and signals while holding `unbooking == 1`
                // before the post-unbook refresh runs.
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
                                // Wait for a deterministic acknowledgment from the
                                // arrival's `PutOut::Deferred` branch (before it
                                // blocks on `file.lock()`) so we prove deferred
                                // preemption actually ran during the unbook hold.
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

            // (b) `Booking::end` unbook hold + classic guard on unobservable B
            //     while a high-band arrival queues inside `Booking::end`'s
            //     post-unbook refresh hook: the arrival defers (`Seek::Deferred`)
            //     and returns without evicting during the hold, and once
            //     `Booking::end` finishes its post-unbook refresh (`free == 0`)
            //     and runs `wake_owed`, `Tickets::reported` rechecks the
            //     eligible deferred head and evicts victim A.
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
                    json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

                // Put A at 1/2 (`g_a0`) + low-band victim (`2/2`), B at 2/2 (`g_b1`, `g_b2`).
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

                // Queue `t_b2`, free B (`0/2`), sweep so `t_b2` takes the booked turn.
                let Err(Unplaced::Held(t_b2)) = place_b(-100, None) else {
                    panic!("t_b2 must queue at [2/2, 2/2]");
                };
                let mut turn_b2 = pin!(engine_b.turn(t_b2));
                assert!(turn_b2.as_mut().poll(&mut noop_cx).is_pending());
                drop((g_b1, g_b2));
                engine_b.sweep(Instant::now());
                assert_eq!(stood(engine_b).1, 1);
                assert_eq!(turn_b2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

                // `t_b2` places onto B (unsent booking 1/2); inside `Booking::end`'s
                // post-unbook hook (while `unbooking == 1`, `turns_out == 0`, stale
                // `free == 1`), acquire a classic guard on B (making B 2/2!) and
                // send a high-band arrival `-5`. The arrival defers during the hold
                // without evicting, then `Booking::end`'s post-unbook refresh sees
                // B at 2/2 (`free == 0`) and `wake_owed` triggers the deferred
                // eviction of victim A!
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
                    // 1: holding_limits -> 2: worker_verdicts -> 3: Booking::end pre-unbook
                    // -> 4: Booking::end post-unbook (unbooking == 1, turns_out == 0)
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

            // (c) Dropping one guard of a 2-guard evicted batch while a
            //     `Seek::Deferred` high-band head waits on the still-full pool:
            //     `Tickets::handed` must return the deferred seek to
            //     `hand_evicted_room` so it runs AFTER releasing the batch's
            //     handoff mutex; otherwise another victim's synchronous waker
            //     dropping the batch's second guard would self-deadlock on the
            //     handoff mutex.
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
                    json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.in_flight" }] }] }),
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

                // Hold `w_b` at 2/2 with classic guards so the 2-guard batch
                // lands on `w_a` (2/2, pool 4/4) and is the sole listed victim.
                let g_tmp_b1 = Placed::from(Arc::clone(&w_b)).guard(None);
                let g_tmp_b2 = Placed::from(Arc::clone(&w_b)).guard(None);
                let (batch_res, batch_preempted) = engine_c.preemptible(|| place_c(-100, None));
                let batch_p = batch_res.expect("batch places on w_a at 0/2 -> 1/2");
                assert!(Arc::ptr_eq(&batch_p.worker, &w_a));
                let batch_side = Box::new(batch_p.kept().sides().0);
                let batch_placed = Placed::by_engine(Arc::clone(&w_a), Some(batch_side), None);
                let batch_g1 = batch_placed.guard(None);
                // Retain the placement's `RequestEnd` across `drop(batch_g1)` so
                // dropping `batch_g1` cannot end the lease or drain an owed wake
                // through `told_own` ahead of `GuardHold::drop -> hand_evicted_room`.
                // Move it into the helper thread so a timeout unwind on the test
                // thread never drops the last `RequestEnd` against a deadlocked
                // handoff mutex.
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

                // Evict the 2-guard batch first, then cancel both the evicting
                // ticket and the batch's put-back ticket so the queue is empty.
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

                // Free one slot on `w_b` (pool 3/4) and place the second listed
                // victim on `w_b` (pool 4/4), then add a classic guard on `w_a`
                // (`w_a = 3/2`, pool 5/4) so dropping `batch_g1` leaves the pool
                // full at 4/4 while `batch_g2` is still held by `vic_p`'s
                // synchronous eviction waker.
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

                // Queue a high-band arrival while `unbooking` hold is active so
                // it becomes `Seek::Deferred` at the head of the order, then
                // end the hold without sweeping.
                let doc_c = engine_c.in_force();
                let room_c = Rooms::room(&*doc_c, "batch", MODEL, FIRST).expect("room_c exists");
                assert!(room_c.begin_unbook_hold());
                let Err(Unplaced::Held(t_def)) = place_c(-5, None) else {
                    panic!("t_def must queue while both workers are full");
                };
                room_c.end_unbook_hold();
                // Drain the owed wake published by `end_unbook_hold()` so only
                // `GuardHold::drop -> hand_evicted_room -> Tickets::handed` can
                // drive `t_def`'s deferred eviction.
                let _ = doc_c
                    .spec
                    .engine()
                    .admitted()
                    .expect("admitted exists")
                    .takes_owed();
                let mut turn_def = pin!(engine_c.turn(t_def));
                assert!(turn_def.as_mut().poll(&mut noop_cx).is_pending());

                // Drop the evicted batch's FIRST guard (`batch_g1`) on a helper
                // thread with a bounded wait so a handoff-mutex deadlock fails
                // with a named assertion instead of hanging CI: pool drops from
                // 5/4 -> 4/4 (still full), `hand_evicted_room` calls
                // `Tickets::handed`, releases the handoff mutex, then runs
                // `seek_deferred`, which evicts `vic_p` whose synchronous waker
                // drops `batch_g2` (re-entering `hand_evicted_room` without
                // deadlocking) and frees the slot (`3/4`) for `t_def`!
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

        // Case 6d: Sizing-only reopening on an unobservable worker under
        // `first-fit` (`sent.tokens + sent.in_flight` limit 4): queue a 1-token
        // ticket behind 4 classic guards, drop to 3 and sweep (clearing `over`
        // while 1-token ticket still needs 2 > 1 room), then drop another guard
        // (`load == 2`, room == 2). A 2-token newcomer (needs 3 > 2) must still
        // deliver the sizing-only wake for the waiting 1-token ticket.
        {
            let spec6d = queued(
                random_spec(
                    1,
                    json!({
                        "single": [{
                            "limit": 4,
                            "metrics": [
                                { "name": "sent.tokens" },
                                { "name": "sent.in_flight" }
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

            // Drop to 3 and sweep: clears `over`, but 1-token + 1 in_flight = 2 > 1 room.
            drop(g4);
            engine6d.sweep(Instant::now());
            woke_small.0.store(false, Ordering::SeqCst);
            assert!(turn_small.as_mut().poll(&mut cx_small).is_pending());

            // Steady backlog at unchanged load 3 must NOT owe a wake or trigger a
            // redundant `wake_all` pass per arrival.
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

            // Drop another guard -> load == 2 (room == 2, so `t_small` fits).
            // A 2-token newcomer (needs 3 > 2) must still wake `t_small`, and
            // drain the owed flag without re-setting it during `wake_all`.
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

        // Case 6e: Non-granting `Rooms::room` lookups (such as `Tickets::waited`'s
        // retry-hint lookup) must NOT run unobservable rechecks or silently
        // consume an unobservable worker's reopening without waking the waiter.
        {
            let g_last = Placed::from(Arc::clone(&custom)).guard(None);
            let Err(Unplaced::Held(t_wait)) = place(None) else {
                panic!("t_wait must queue at 1/1");
            };
            let mut turn_wait = pin!(engine.turn(t_wait));
            let (woke_wait, waker_wait) = recording_waker();
            let mut cx_wait = Context::from_waker(&waker_wait);
            assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());

            // Drop the last classic guard, then run a read-only `Rooms::room`
            // lookup (mirroring `Tickets::waited`'s retry-hint lookup).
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

            // Subsequent arrival MUST invoke `recheck_unobservable_in_flight`
            // for the first time and immediately wake `t_wait`.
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
