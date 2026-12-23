//! End-to-end rollback unwind reconciliation in O(1) with immediate waiter wakeups.

use std::{
    collections::HashSet,
    future::Future,
    panic::panic_any,
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use serde_json::{json, Value};
use smg_worker::{
    identity::basic::{RequestCompletionSink, Worker, WorkerLoadGuard},
    test_support::{ready_worker, without_runtime_state},
};
use tokio::runtime::Handle;

use super::{
    in_flight::{counting_hosted, recording_waker},
    put_out::putting_out,
    *,
};
use crate::{
    engine::{
        decision::Target,
        framework::admission::{
            at_before_claim, at_before_clear_stale, at_the_claim, at_the_put_out_look,
            at_the_room_step, at_the_unobservable_recheck, on_worker_load, Admitted, LoadLimits,
            Part,
        },
        in_process::{
            tickets::{tests::at_the_wake_one, Rooms},
            InProcess,
        },
        records::WorkerVerdict,
        worker_id, Role,
    },
    tracking::{Placed, RequestEnd},
};

const FLEET: usize = 64;

fn two_model_spec(model_a: &str, a_limits: Value, model_b: &str, b_limits: Value) -> PolicySpec {
    two_model_spec_with(model_a, a_limits, model_b, b_limits, None)
}

fn two_model_spec_with(
    model_a: &str,
    a_limits: Value,
    model_b: &str,
    b_limits: Value,
    order: Option<&str>,
) -> PolicySpec {
    let mut queue = json!({ "priority": -1, "size": 8, "timeout_ms": 1000 });
    if let Some(order) = order {
        queue["order"] = json!(order);
        queue["starvation_threshold_ms"] = json!(500);
    }
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" }
        },
        "admissions": {
            "obs": {
                "load_limits": a_limits,
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [queue.clone()]
                }
            },
            "other": {
                "load_limits": b_limits,
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [queue]
                }
            }
        },
        "bindings": [
            { "match": { "model": model_a }, "profile": "p", "admission": "obs" },
            { "match": { "model": model_b }, "profile": "p", "admission": "other" }
        ]
    }))
    .expect("two-model policy spec")
}

#[tokio::test]
async fn observable_rollback_unwind_reconciles_o1_and_wakes_waiter_immediately() {
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let workers_a: Vec<Arc<dyn Worker>> = (0..FLEET)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 21_000 + i), "model-a"))
        .collect();
    let workers_b: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 22_000 + i), "model-b"))
        .collect();
    let members_a = PublishedList::new(Arc::from(workers_a.clone()));
    let members_b = PublishedList::new(Arc::from(workers_b));

    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };
    let place_b = || {
        engine.place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
        })
    };

    drop(place_a(None).expect("staffs model-a"));
    drop(place_b().expect("staffs model-b"));

    let g0 = Placed::from(Arc::clone(&workers_a[0])).guard(None);
    let _g_rest: Vec<_> = workers_a[1..]
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();

    let Err(Unplaced::Held(t1)) = place_a(None) else {
        panic!("t1 must queue when all 64 workers are at 1/1");
    };
    let Err(Unplaced::Held(t2)) = place_a(None) else {
        panic!("t2 must queue behind t1");
    };

    let mut noop_cx = Context::from_waker(Waker::noop());
    let (woke_t2, waker_t2) = recording_waker();
    let mut cx_t2 = Context::from_waker(&waker_t2);
    let mut turn_t1 = pin!(engine.turn(t1));
    let mut turn_t2 = pin!(engine.turn(t2));
    assert!(turn_t1.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_t2.as_mut().poll(&mut cx_t2).is_pending());

    // Releasing w0 wakes t1 via the live observer; t2 stays queued behind t1's turn.
    drop(g0);
    assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn_t2.as_mut().poll(&mut cx_t2).is_pending());
    assert!(!woke_t2.0.load(Ordering::SeqCst));

    // Unwind inside `Booking::end_turn`'s `wake_one` so `RollbackBooking::drop` rolls back w0.
    at_the_wake_one(|| panic!("simulated unwind in Booking::end_turn wake_one"));
    assert!(
        place_a(Some(t1)).is_err(),
        "ticketed placement must fault when wake_one unwinds"
    );

    let doc = engine.in_force();
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");
    assert!(room_a.needs_unobservable_recheck());
    assert!(room_a.unbooking_closed());
    assert!(!woke_t2.0.load(Ordering::SeqCst));

    let w0_reads = Arc::new(AtomicUsize::new(0));
    let other_a_reads = Arc::new(AtomicUsize::new(0));
    let b_reads = Arc::new(AtomicUsize::new(0));
    let w0_cb = Arc::clone(&w0_reads);
    let other_a_cb = Arc::clone(&other_a_reads);
    let b_cb = Arc::clone(&b_reads);
    let hook = on_worker_load(move |w| match w.url() {
        "http://127.0.0.1:21000" => {
            w0_cb.fetch_add(1, Ordering::SeqCst);
        }
        u if u.starts_with("http://127.0.0.1:21") => {
            other_a_cb.fetch_add(1, Ordering::SeqCst);
        }
        _ => {
            b_cb.fetch_add(1, Ordering::SeqCst);
        }
    });

    // Next placement reconciles w0 in O(1), reopens capacity, and immediately wakes t2.
    let Err(Unplaced::Held(t3)) = place_a(None) else {
        panic!("new arrival must queue behind already-waiting t2");
    };
    drop(hook);

    assert!(
        w0_reads.load(Ordering::SeqCst) >= 1,
        "rolled-back w0 must be rejudged"
    );
    assert_eq!(
        other_a_reads.load(Ordering::SeqCst),
        0,
        "other 63 observable workers in model-a must not be scanned"
    );
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "unrelated model-b workers must not be scanned"
    );
    assert!(!room_a.needs_unobservable_recheck());
    assert!(!room_a.unbooking_closed());
    assert!(
        woke_t2.0.load(Ordering::SeqCst),
        "waiting ticket t2 must wake immediately after rollback reconciliation"
    );
    assert_eq!(turn_t2.as_mut().poll(&mut cx_t2), Poll::Ready(Turn::Now));
    drop(place_a(Some(t2)).expect("t2 places on reopened w0"));
    drop(engine.turn(t3));
}

#[tokio::test]
async fn mixed_room_drop_turn_and_unbook_hold_guard_do_not_scan_observable_workers() {
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let u0 = without_runtime_state(ready_worker("http://127.0.0.1:23000", "model-a"));
    let mut workers_a: Vec<Arc<dyn Worker>> = Vec::with_capacity(FLEET + 1);
    workers_a.push(Arc::clone(&u0));
    for i in 0..FLEET {
        workers_a.push(ready_worker(
            &format!("http://127.0.0.1:{}", 23_100 + i),
            "model-a",
        ));
    }
    let members_a = PublishedList::new(Arc::from(workers_a.clone()));
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };

    drop(place_a(None).expect("staffs mixed room"));
    let _g_obs: Vec<_> = workers_a[1..]
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();

    let doc = engine.in_force();
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Both `Booking::drop_turn` (3rd recheck) and `UnbookHoldGuard::drop` (4th recheck).
    for (label, panic_at_fourth) in [
        ("Booking::drop_turn", false),
        ("UnbookHoldGuard::drop", true),
    ] {
        let g_u0 = Placed::from(Arc::clone(&u0)).guard(None);
        let Err(Unplaced::Held(t1)) = place_a(None) else {
            panic!("{label}: t1 must queue when u0 and all 64 observable peers are at 1/1");
        };
        let Err(Unplaced::Held(t2)) = place_a(None) else {
            panic!("{label}: t2 must queue behind t1");
        };
        let (woke_t2, waker_t2) = recording_waker();
        let mut cx_t2 = Context::from_waker(&waker_t2);
        let mut turn_t1 = pin!(engine.turn(t1));
        let mut turn_t2 = pin!(engine.turn(t2));
        assert!(turn_t1.as_mut().poll(&mut noop_cx).is_pending());
        assert!(turn_t2.as_mut().poll(&mut cx_t2).is_pending());

        drop(g_u0);
        engine.sweep(Instant::now());
        assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        assert!(turn_t2.as_mut().poll(&mut cx_t2).is_pending());

        if panic_at_fourth {
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        at_the_unobservable_recheck(move |_| {
                            panic!("simulated unwind at Booking::end_turn post-unbook refresh");
                        });
                    });
                });
            });
        } else {
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    at_the_unobservable_recheck(move |_| {
                        panic!("simulated unwind at Booking::end_turn pre-unbook refresh");
                    });
                });
            });
        }

        assert!(place_a(Some(t1)).is_err(), "{label}: placement must fault");
        assert!(room_a.unbooking_closed(), "{label}: room must stay closed");

        let u0_reads = Arc::new(AtomicUsize::new(0));
        let obs_reads = Arc::new(AtomicUsize::new(0));
        let u0_cb = Arc::clone(&u0_reads);
        let obs_cb = Arc::clone(&obs_reads);
        let hook = on_worker_load(move |w| {
            if w.url() == "http://127.0.0.1:23000" {
                u0_cb.fetch_add(1, Ordering::SeqCst);
            } else {
                obs_cb.fetch_add(1, Ordering::SeqCst);
            }
        });

        let Err(Unplaced::Held(t3)) = place_a(None) else {
            panic!("{label}: new arrival must queue behind t2");
        };
        drop(hook);

        assert_eq!(
            obs_reads.load(Ordering::SeqCst),
            0,
            "{label}: untouched 64 observable workers must not be scanned"
        );
        assert!(
            u0_reads.load(Ordering::SeqCst) >= 2,
            "{label}: unobservable u0 must still be rechecked"
        );
        assert!(!room_a.unbooking_closed());
        assert!(
            woke_t2.0.load(Ordering::SeqCst),
            "{label}: waiting ticket t2 must wake immediately"
        );
        assert_eq!(turn_t2.as_mut().poll(&mut cx_t2), Poll::Ready(Turn::Now));
        drop(place_a(Some(t2)).expect("t2 places once u0 reopens"));
        drop(engine.turn(t3));
    }
}

#[tokio::test]
async fn observable_rollback_burst_bounds_placement_work_and_drains_via_background_wake() {
    const BURST: usize = 16;
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let workers_a: Vec<Arc<dyn Worker>> = (0..FLEET)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 24_000 + i), "model-a"))
        .collect();
    let workers_b: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 25_000 + i), "model-b"))
        .collect();
    let ids_a: Vec<_> = workers_a.iter().map(|w| worker_id(&**w)).collect();
    let members_a = PublishedList::new(Arc::from(workers_a.clone()));
    let members_b = PublishedList::new(Arc::from(workers_b));

    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };
    let place_b = || {
        engine.place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
        })
    };

    drop(place_a(None).expect("staffs model-a"));
    drop(place_b().expect("staffs model-b"));

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    let _g_rest: Vec<_> = workers_a[BURST..]
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();
    for (i, &id) in ids_a[..BURST].iter().enumerate() {
        let target = Target {
            position: u32::try_from(i).expect("burst index fits u32"),
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(
            Key::Seed(1000 + i as u64),
            &room_a,
            Part::default(),
            FIRST,
            &target
        ));
    }

    let Err(Unplaced::Held(t_wait)) = place_a(None) else {
        panic!("waiter must queue when all 64 workers are saturated");
    };
    let (woke_wait, waker_wait) = recording_waker();
    let mut cx_wait = Context::from_waker(&waker_wait);
    let mut turn_wait = pin!(engine.turn(t_wait));
    assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());

    for i in 0..BURST {
        admitted.rollback_unbook(Key::Seed(1000 + i as u64), FIRST);
    }
    assert!(room_a.needs_unobservable_recheck());
    assert!(room_a.unbooking_closed());

    let seen_placement = Arc::new(Mutex::new(HashSet::<String>::new()));
    let placement_reads = Arc::new(AtomicUsize::new(0));
    let other_reads = Arc::new(AtomicUsize::new(0));
    let seen_cb = Arc::clone(&seen_placement);
    let reads_cb = Arc::clone(&placement_reads);
    let other_cb = Arc::clone(&other_reads);
    let hook = on_worker_load(move |w| {
        let url = w.url();
        if let Some(port) = url
            .strip_prefix("http://127.0.0.1:")
            .and_then(|s| s.parse::<usize>().ok())
        {
            if (24_000..24_000 + BURST).contains(&port) {
                seen_cb.lock().insert(url.to_owned());
                reads_cb.fetch_add(1, Ordering::SeqCst);
                return;
            }
        }
        other_cb.fetch_add(1, Ordering::SeqCst);
    });

    // Single placement must reconcile only an O(1) bounded slice and schedule background draining.
    let Err(Unplaced::Held(t_arrival)) = place_a(None) else {
        panic!("arrival must queue while burst reconciliation remains pending");
    };
    drop(hook);

    let first_distinct = seen_placement.lock().len();
    assert!(
        (1..=2).contains(&first_distinct),
        "single placement must reconcile O(1) dirty members, got {first_distinct} of {BURST}"
    );
    assert!(
        placement_reads.load(Ordering::SeqCst) <= 4,
        "single placement must do O(1) load reads, got {}",
        placement_reads.load(Ordering::SeqCst)
    );
    assert_eq!(other_reads.load(Ordering::SeqCst), 0);
    assert!(
        room_a.needs_unobservable_recheck() && room_a.unbooking_closed(),
        "pending gate must stay armed while remaining dirty members await background drain"
    );

    // Verify background wake was scheduled and drains the remaining dirty members cleanly.
    tokio::time::timeout(Duration::from_millis(50), engine.ticket_wake().notified())
        .await
        .expect("bounded placement must notify the background wake path");

    let seen_bg = Arc::new(Mutex::new(seen_placement.lock().clone()));
    let seen_bg_cb = Arc::clone(&seen_bg);
    let other_bg = Arc::new(AtomicUsize::new(0));
    let other_bg_cb = Arc::clone(&other_bg);
    let hook_bg = on_worker_load(move |w| {
        let url = w.url();
        if let Some(port) = url
            .strip_prefix("http://127.0.0.1:")
            .and_then(|s| s.parse::<usize>().ok())
        {
            if (24_000..24_000 + BURST).contains(&port) {
                seen_bg_cb.lock().insert(url.to_owned());
                return;
            }
        }
        other_bg_cb.fetch_add(1, Ordering::SeqCst);
    });
    engine.wake_tickets(Instant::now());
    drop(hook_bg);

    assert_eq!(
        seen_bg.lock().len(),
        BURST,
        "background wake must drain all remaining rolled-back members"
    );
    assert_eq!(other_bg.load(Ordering::SeqCst), 0);
    assert!(!room_a.needs_unobservable_recheck());
    assert!(!room_a.unbooking_closed());
    for &id in &ids_a[..BURST] {
        assert_eq!(
            admitted
                .verdicts(&room_a, Some(-100))
                .overloaded(Role::Single, (id, 0)),
            Some(false)
        );
    }
    assert!(woke_wait.0.load(Ordering::SeqCst));
    assert_eq!(
        turn_wait.as_mut().poll(&mut cx_wait),
        Poll::Ready(Turn::Now)
    );
    drop(place_a(Some(t_wait)).expect("waiter places once burst finishes draining"));
    drop(engine.turn(t_arrival));
}

#[tokio::test]
async fn deferred_rollback_panicking_restate_reopens_sized_room_for_idle_worker() {
    let limit = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "candidate.in_flight", "multiplier": 100 },
                { "name": "request.max_output_tokens" }
            ]
        }]
    });
    let engine = counting_hosted(&two_model_spec_with(
        "model-a",
        limit.clone(),
        "model-b",
        limit,
        Some("first-fit"),
    ));

    let w0 = ready_worker("http://127.0.0.1:26000", "model-a");
    let w1 = ready_worker("http://127.0.0.1:26001", "model-a");
    let id0 = worker_id(&*w0);
    let id1 = worker_id(&*w1);
    let members_a = PublishedList::new(Arc::from(vec![Arc::clone(&w0), Arc::clone(&w1)]));

    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            max_output_tokens: 1,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };

    drop(place_a(None).expect("staffs sized model-a room"));

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");
    assert!(room_a.reads_request(), "room must read request size");
    assert!(
        room_a.hold().entries.sizes(-100),
        "queue must enable first-fit sizing"
    );

    // Dirty only w0 via rollback while second worker w1 remains completely idle.
    let target0 = Target {
        position: 0,
        id: id0,
        dp_rank: 0,
        pair: None,
    };
    assert!(admitted.record(Key::Seed(900), &room_a, Part::default(), FIRST, &target0));
    admitted.rollback_unbook(Key::Seed(900), FIRST);
    assert!(room_a.needs_unobservable_recheck() && room_a.unbooking_closed());

    // Race: placement drains sole dirty member w0, then `restated_of_added` starts on w0 and
    // panics on w0's load read, suppressing resize wakes via `!reads_full`.
    let (start_restate_tx, start_restate_rx) = mpsc::channel::<()>();
    let (restate_paused_tx, restate_paused_rx) = mpsc::channel::<()>();
    let (resume_restate_tx, resume_restate_rx) = mpsc::channel::<()>();

    let restater = thread::spawn(move || {
        start_restate_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("wait for drain of sole dirty member");
        at_the_put_out_look(move || {
            let _ = restate_paused_tx.send(());
            let _ = resume_restate_rx.recv_timeout(Duration::from_secs(5));
        });
        let _panic_w0 = on_worker_load(move |w| {
            if w.url() == "http://127.0.0.1:26000" {
                panic_any("simulated w0 load panic during restate");
            }
        });
        let _ = InProcess::in_flight_guard_added(engine, id0, 0, None);
    });

    at_the_room_step(move || {
        start_restate_tx
            .send(())
            .expect("start restated_of_added after drain");
        restate_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("restated_of_added enters Turn::begin");
    });

    let Err(Unplaced::Held(t_wait)) = place_a(None) else {
        panic!("arrival must queue while w0 restate defers sole dirty rollback");
    };
    let (woke_wait, waker_wait) = recording_waker();
    let mut cx_wait = Context::from_waker(&waker_wait);
    let mut turn_wait = pin!(engine.turn(t_wait));
    assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());
    assert!(room_a.unbooking_closed() && room_a.needs_unobservable_recheck());

    resume_restate_tx
        .send(())
        .expect("resume panicking restate");
    restater.join().expect("restater joins");

    assert!(
        admitted.has_stale_rooms(),
        "deferred panicking restate must queue stale retry for background upkeep"
    );
    tokio::time::timeout(Duration::from_millis(50), engine.ticket_wake().notified())
        .await
        .expect("deferred panicking restate must notify background upkeep");
    engine.wake_tickets(Instant::now());

    assert!(
        !room_a.unbooking_closed() && !room_a.needs_unobservable_recheck(),
        "sized room must reopen after deferred panicking restate finishes and upkeep drains it"
    );
    assert!(
        woke_wait.0.load(Ordering::SeqCst),
        "waiter must wake immediately for idle second worker w1"
    );
    assert_eq!(
        turn_wait.as_mut().poll(&mut cx_wait),
        Poll::Ready(Turn::Now)
    );
    let placed = place_a(Some(t_wait)).expect("waiter must place on idle second worker w1");
    assert_eq!(worker_id(&*placed.worker), id1);
    drop(placed);
}

#[tokio::test]
async fn cross_room_reported_and_wake_one_keep_stale_refresh_bounded() {
    const BURST: usize = 16;
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let workers_a: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 27_000 + i), "model-a"))
        .collect();
    let workers_b: Vec<Arc<dyn Worker>> = (0..FLEET)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 28_000 + i), "model-b"))
        .collect();
    let ids_a: Vec<_> = workers_a.iter().map(|w| worker_id(&**w)).collect();
    let ids_b: Vec<_> = workers_b.iter().map(|w| worker_id(&**w)).collect();
    let members_a = PublishedList::new(Arc::from(workers_a));
    let members_b = PublishedList::new(Arc::from(workers_b.clone()));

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

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");
    let room_b = Rooms::room(&*doc, "other", "model-b", FIRST).expect("room-b");

    // Part A: placement on A drains A's sole dirty member -> tickets.reported must NOT drain B's 15 remaining dirty members.
    let _g_b_rest: Vec<_> = workers_b[BURST..]
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();
    for (i, &id) in ids_b[..BURST].iter().enumerate() {
        let target = Target {
            position: u32::try_from(i).expect("idx"),
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(
            Key::Seed(2000 + i as u64),
            &room_b,
            Part::default(),
            FIRST,
            &target
        ));
    }
    let Err(Unplaced::Held(t_b1)) = place_b(None) else {
        panic!("t_b1 must queue when model-b is saturated");
    };
    let (woke_b1, waker_b1) = recording_waker();
    let mut cx_b1 = Context::from_waker(&waker_b1);
    let mut turn_b1 = pin!(engine.turn(t_b1));
    assert!(turn_b1.as_mut().poll(&mut cx_b1).is_pending());

    for i in 0..BURST {
        admitted.rollback_unbook(Key::Seed(2000 + i as u64), FIRST);
    }
    // First bounded pass on B reconciles 1 member and queues B; upkeep has not run yet.
    let Err(Unplaced::Held(t_b2)) = place_b(None) else {
        panic!("t_b2 must queue behind t_b1 while B burst remains pending");
    };
    assert!(room_b.needs_unobservable_recheck() && room_b.unbooking_closed());

    // Dirty 1 member in A so A's placement clears A (!more && reopened) and invokes tickets.reported.
    let target_a0 = Target {
        position: 0,
        id: ids_a[0],
        dp_rank: 0,
        pair: None,
    };
    assert!(admitted.record(Key::Seed(2500), &room_a, Part::default(), FIRST, &target_a0));
    admitted.rollback_unbook(Key::Seed(2500), FIRST);

    let b_seen_on_a = Arc::new(Mutex::new(HashSet::<String>::new()));
    let b_seen_cb = Arc::clone(&b_seen_on_a);
    let hook = on_worker_load(move |w| {
        if w.url().starts_with("http://127.0.0.1:28") {
            b_seen_cb.lock().insert(w.url().to_owned());
        }
    });
    drop(place_a(None).expect("A places after reconciling its sole dirty member"));
    drop(hook);

    let b_inline = b_seen_on_a.lock().len();
    assert!(
        b_inline <= 1,
        "placement on room A calling tickets.reported must not drain room B's backlog inline (got {b_inline} B workers read)"
    );
    assert!(
        room_b.needs_unobservable_recheck() && room_b.unbooking_closed(),
        "room B must remain pending for background upkeep"
    );

    // Consume and assert Part A's wake before manual upkeep so Part B starts with zero permits.
    tokio::time::timeout(Duration::from_millis(50), engine.ticket_wake().notified())
        .await
        .expect("Part A bounded pass must notify background upkeep");

    // Upkeep drains the rest of B and wakes queued waiters.
    engine.wake_tickets(Instant::now());
    assert!(!room_b.needs_unobservable_recheck() && !room_b.unbooking_closed());
    assert!(woke_b1.0.load(Ordering::SeqCst));
    assert_eq!(turn_b1.as_mut().poll(&mut cx_b1), Poll::Ready(Turn::Now));
    drop(place_b(Some(t_b1)).expect("t_b1 places and releases its turn"));
    let mut noop_cx = Context::from_waker(Waker::noop());
    let mut turn_b2 = pin!(engine.turn(t_b2));
    assert_eq!(turn_b2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    drop(place_b(Some(t_b2)).expect("t_b2 places and releases its turn"));

    // Part B: Booking::end_turn -> wake_one hitting a fresh 15-worker burst on B must stay O(1) bounded.
    let g_b0 = Placed::from(Arc::clone(&workers_b[0])).guard(None);
    for (i, &id) in ids_b[1..BURST].iter().enumerate() {
        let target = Target {
            position: u32::try_from(i + 1).expect("idx"),
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(
            Key::Seed(2600 + i as u64),
            &room_b,
            Part::default(),
            FIRST,
            &target
        ));
    }
    let Err(Unplaced::Held(t_w1)) = place_b(None) else {
        panic!("t_w1 must queue when model-b is saturated");
    };
    let Err(Unplaced::Held(t_w2)) = place_b(None) else {
        panic!("t_w2 must queue behind t_w1");
    };
    let mut turn_w1 = pin!(engine.turn(t_w1));
    let mut turn_w2 = pin!(engine.turn(t_w2));
    assert!(turn_w1.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_w2.as_mut().poll(&mut noop_cx).is_pending());

    drop(g_b0);
    assert_eq!(turn_w1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn_w2.as_mut().poll(&mut noop_cx).is_pending());

    let adm_hook = Arc::clone(admitted);
    at_the_wake_one(move || {
        for i in 0..(BURST - 1) {
            adm_hook.rollback_unbook(Key::Seed(2600 + i as u64), FIRST);
        }
    });

    let b_seen_wake_one = Arc::new(Mutex::new(HashSet::<String>::new()));
    let b_wake_cb = Arc::clone(&b_seen_wake_one);
    let hook2 = on_worker_load(move |w| {
        if w.url() != "http://127.0.0.1:28000" && w.url().starts_with("http://127.0.0.1:28") {
            b_wake_cb.lock().insert(w.url().to_owned());
        }
    });
    assert!(
        pin!(engine.ticket_wake().notified())
            .as_mut()
            .poll(&mut noop_cx)
            .is_pending(),
        "no leftover Notify permit may remain before Part B triggers wake_one"
    );
    let _placed =
        place_b(Some(t_w1)).expect("t_w1 places and triggers Booking::end_turn -> wake_one");
    drop(hook2);

    let b_wake_inline = b_seen_wake_one.lock().len();
    assert!(
        b_wake_inline <= 1,
        "Booking::end_turn -> wake_one must stay O(1) bounded on stale burst (got {b_wake_inline} B workers read)"
    );
    assert!(room_b.needs_unobservable_recheck() && room_b.unbooking_closed());
    assert!(admitted.has_stale_rooms());
    tokio::time::timeout(Duration::from_millis(50), engine.ticket_wake().notified())
        .await
        .expect("bounded wake_one must notify background upkeep");
    engine.wake_tickets(Instant::now());
    assert!(!room_b.needs_unobservable_recheck() && !room_b.unbooking_closed());
    assert_eq!(turn_w2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    drop(_placed);
}

#[tokio::test]
async fn in_flight_guard_added_on_stale_burst_queues_upkeep_without_synchronous_drain() {
    const BURST: usize = 16;
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let workers_a: Vec<Arc<dyn Worker>> = (0..FLEET)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 29_000 + i), "model-a"))
        .collect();
    let ids_a: Vec<_> = workers_a.iter().map(|w| worker_id(&**w)).collect();
    let members_a = PublishedList::new(Arc::from(workers_a.clone()));
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };

    drop(place_a(None).expect("staffs model-a"));
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    let _g_rest: Vec<_> = workers_a[BURST..]
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();
    for (i, &id) in ids_a[..BURST].iter().enumerate() {
        let target = Target {
            position: u32::try_from(i).expect("idx"),
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(
            Key::Seed(3000 + i as u64),
            &room_a,
            Part::default(),
            FIRST,
            &target
        ));
    }

    let Err(Unplaced::Held(t_wait)) = place_a(None) else {
        panic!("waiter must queue when all 64 workers are saturated");
    };
    let (woke_wait, waker_wait) = recording_waker();
    let mut cx_wait = Context::from_waker(&waker_wait);
    let mut turn_wait = pin!(engine.turn(t_wait));
    assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());

    // Keep w0 genuinely overloaded at 1/1 while rolling back all 16 burst bookings.
    let _g0 = Placed::from(Arc::clone(&workers_a[0])).guard(None);
    for i in 0..BURST {
        admitted.rollback_unbook(Key::Seed(3000 + i as u64), FIRST);
    }
    assert!(room_a.needs_unobservable_recheck() && room_a.unbooking_closed());

    let other_dirty_reads = Arc::new(Mutex::new(HashSet::<String>::new()));
    let other_cb = Arc::clone(&other_dirty_reads);
    let hook = on_worker_load(move |w| {
        if w.url() != "http://127.0.0.1:29000" {
            other_cb.lock().insert(w.url().to_owned());
        }
    });
    let _ = InProcess::in_flight_guard_added(engine, ids_a[0], 0, None);
    drop(hook);

    let other_count = other_dirty_reads.lock().len();
    assert_eq!(
        other_count, 0,
        "in_flight_guard_added claiming one overloaded stale member must not synchronously drain the other 15 dirty workers (read {other_count})"
    );
    assert!(
        room_a.needs_unobservable_recheck() && room_a.unbooking_closed(),
        "room must stay pending until background upkeep drains remaining 15 dirty workers"
    );
    tokio::time::timeout(Duration::from_millis(50), engine.ticket_wake().notified())
        .await
        .expect("guard restate claiming stale member must schedule background upkeep wake");

    engine.wake_tickets(Instant::now());
    assert!(!room_a.needs_unobservable_recheck() && !room_a.unbooking_closed());
    assert!(woke_wait.0.load(Ordering::SeqCst));
    assert_eq!(
        turn_wait.as_mut().poll(&mut cx_wait),
        Poll::Ready(Turn::Now)
    );
}

#[tokio::test]
async fn upkeep_requeue_after_claim_finishes_before_waits_notifies_upkeep() {
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let w0 = ready_worker("http://127.0.0.1:30000", "model-a");
    let w1 = ready_worker("http://127.0.0.1:30001", "model-a");
    let w2 = ready_worker("http://127.0.0.1:30002", "model-a");
    let w3 = ready_worker("http://127.0.0.1:30003", "model-a");
    let id0 = worker_id(&*w0);
    let id1 = worker_id(&*w1);
    let id2 = worker_id(&*w2);
    let members_a = PublishedList::new(Arc::from(vec![Arc::clone(&w0), w1, w2, w3]));
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };

    drop(place_a(None).expect("staffs model-a"));
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    // Keep w0 at 1/1 so its restate clears no overload mark; roll back w0, w1, w2 with WAITS == false.
    let _g0 = Placed::from(Arc::clone(&w0)).guard(None);
    for (seed, (pos, id)) in [(4000, (0, id0)), (4001, (1, id1)), (4002, (2, id2))] {
        let target = Target {
            position: pos,
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(Key::Seed(seed), &room_a, Part::default(), FIRST, &target));
        admitted.rollback_unbook(Key::Seed(seed), FIRST);
    }

    // Pause guard restate on w0 while holding stale claim (claims == 1, WAITS == false).
    let (paused_tx, paused_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let restater = thread::spawn(move || {
        at_the_put_out_look(move || {
            let _ = paused_tx.send(());
            let _ = resume_rx.recv_timeout(Duration::from_secs(5));
        });
        let _ = InProcess::in_flight_guard_added(engine, id0, 0, None);
    });
    paused_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("restater pauses after claiming w0");

    // Arrival drains 1 of {w1, w2}, leaves 1 dirty, queues room_a, and skips waking while claims == 1.
    let (_, more) = admitted.recheck_stale_bounded(&room_a, true);
    assert!(more);
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(pin!(engine.ticket_wake().notified())
        .as_mut()
        .poll(&mut noop_cx)
        .is_pending());

    // Upkeep drains the last dirty member, requeues room_a inside reconcile_stale while claims == 1,
    // and drops the panic payload after recheck_stale unlocks; the resumed restate then queues and
    // notifies upkeep after releasing kept even though WAITS is false.
    struct FinishGuardOnDrop {
        resume_tx: Option<mpsc::Sender<()>>,
        join: Option<thread::JoinHandle<()>>,
    }
    impl Drop for FinishGuardOnDrop {
        fn drop(&mut self) {
            if let Some(tx) = self.resume_tx.take() {
                let _ = tx.send(());
            }
            if let Some(handle) = self.join.take() {
                handle.join().expect("restater joins");
            }
        }
    }
    let finish_slot = Arc::new(Mutex::new(Some(FinishGuardOnDrop {
        resume_tx: Some(resume_tx),
        join: Some(restater),
    })));
    let finish_cb = Arc::clone(&finish_slot);
    let hook = on_worker_load(move |w| {
        if w.url() == "http://127.0.0.1:30001" || w.url() == "http://127.0.0.1:30002" {
            if let Some(payload) = finish_cb.lock().take() {
                panic_any(payload);
            }
        }
    });
    engine.wake_tickets(Instant::now());
    drop(hook);
    assert!(
        finish_slot.lock().is_none(),
        "remaining dirty member's deferred drop must have run"
    );

    // Room is still gated, and upkeep MUST have a fresh notification so a paused arrival cannot stall.
    assert!(room_a.unbooking_closed());
    tokio::time::timeout(Duration::from_millis(50), engine.ticket_wake().notified())
        .await
        .expect("requeue after claim completes while WAITS==false must notify upkeep");

    engine.wake_tickets(Instant::now());
    assert!(!room_a.unbooking_closed() && !room_a.needs_unobservable_recheck());
    drop(place_a(None).expect("idle w3 accepts arrival once upkeep drains room"));
}

#[tokio::test]
async fn unrelated_guard_does_not_fire_global_upkeep_wake() {
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let wa0 = ready_worker("http://127.0.0.1:31010", "model-a");
    let wa1 = ready_worker("http://127.0.0.1:31011", "model-a");
    let wb = ready_worker("http://127.0.0.1:31210", "model-b");
    let ids_a = [worker_id(&*wa0), worker_id(&*wa1)];
    let id_b = worker_id(&*wb);

    let members_a = PublishedList::new(Arc::from(vec![wa0, wa1]));
    let members_b = PublishedList::new(Arc::from(vec![wb]));
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
            })
            .expect("staffs room-a"),
    );
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
            })
            .expect("staffs room-b"),
    );

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    for (i, &id) in ids_a.iter().enumerate() {
        let target = Target {
            position: u32::try_from(i).expect("idx"),
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(
            Key::Seed(5000 + i as u64),
            &room_a,
            Part::default(),
            FIRST,
            &target
        ));
        admitted.rollback_unbook(Key::Seed(5000 + i as u64), FIRST);
    }
    let (_, more) = admitted.recheck_stale_bounded(&room_a, true);
    assert!(more);
    let _ = tokio::time::timeout(Duration::from_millis(10), engine.ticket_wake().notified()).await;

    let _ = InProcess::in_flight_guard_added(engine, id_b, 0, None);
    assert!(
        tokio::time::timeout(Duration::from_millis(20), engine.ticket_wake().notified())
            .await
            .is_err(),
        "unrelated guard in room-b must not fire a global orders_wake notification"
    );
    engine.wake_tickets(Instant::now());
    assert!(!room_a.unbooking_closed());
}

#[tokio::test]
async fn mixed_room_end_turn_wakes_fifo_waiter_after_upkeep_clears_stale_during_unbook_hold() {
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let u0 = without_runtime_state(ready_worker("http://127.0.0.1:31000", "model-a"));
    let obs_a: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| ready_worker(&format!("http://127.0.0.1:{}", 31_100 + i), "model-a"))
        .collect();
    let obs_ids: Vec<_> = obs_a.iter().map(|w| worker_id(&**w)).collect();
    let mut workers_a = vec![Arc::clone(&u0)];
    workers_a.extend(obs_a);
    let members_a = PublishedList::new(Arc::from(workers_a));

    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };

    drop(place_a(None).expect("staffs mixed room-a"));
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    let g_u0 = Placed::from(Arc::clone(&u0)).guard(None);
    for (i, &id) in obs_ids.iter().enumerate() {
        let target = Target {
            position: u32::try_from(i + 1).expect("idx"),
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(
            Key::Seed(5100 + i as u64),
            &room_a,
            Part::default(),
            FIRST,
            &target
        ));
    }
    let Err(Unplaced::Held(t1)) = place_a(None) else {
        panic!("t1 must queue when mixed room-a is saturated");
    };
    let Err(Unplaced::Held(t2)) = place_a(None) else {
        panic!("t2 must queue behind t1");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    let (woke_t2, waker_t2) = recording_waker();
    let mut cx_t2 = Context::from_waker(&waker_t2);
    let mut turn_t1 = pin!(engine.turn(t1));
    let mut turn_t2 = pin!(engine.turn(t2));
    assert!(turn_t1.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_t2.as_mut().poll(&mut cx_t2).is_pending());

    drop(g_u0);
    engine.sweep(Instant::now());
    assert_eq!(turn_t1.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn_t2.as_mut().poll(&mut cx_t2).is_pending());
    assert!(!woke_t2.0.load(Ordering::SeqCst));

    // Roll back all 8 observable workers so the 4th recheck (hold.rs:238, post-unbook)
    // still returns more=true while unbook hold (unbooking==1) is active, without waking t2 yet.
    for i in 0..obs_ids.len() {
        admitted.rollback_unbook(Key::Seed(5100 + i as u64), FIRST);
    }
    assert!(
        !woke_t2.0.load(Ordering::SeqCst),
        "t2 must remain asleep before t1 ends its turn"
    );

    struct RunUpkeepOnDrop {
        engine: &'static InProcess,
        room_a: Arc<LoadLimits>,
        ran_under_hold: Arc<AtomicBool>,
    }
    impl Drop for RunUpkeepOnDrop {
        fn drop(&mut self) {
            self.engine.wake_tickets(Instant::now());
            // Unbook hold (unbooking==1) must STILL keep unbooking_closed() true even after upkeep
            // drained all stale rollback members!
            if !self.room_a.has_pending_stale() && self.room_a.unbooking_closed() {
                self.ran_under_hold.store(true, Ordering::SeqCst);
            }
        }
    }

    let in_post_unbook = Arc::new(AtomicBool::new(false));
    let in_post_flag = Arc::clone(&in_post_unbook);
    at_the_unobservable_recheck(move |_| {
        at_the_unobservable_recheck(move |_| {
            at_the_unobservable_recheck(move |_| {
                at_the_unobservable_recheck(move |_| {
                    in_post_flag.store(true, Ordering::SeqCst);
                });
            });
        });
    });

    let ran_under_hold = Arc::new(AtomicBool::new(false));
    let ran_cb = Arc::clone(&ran_under_hold);
    let room_cb = Arc::clone(&room_a);
    let in_post_cb = Arc::clone(&in_post_unbook);
    let hook = on_worker_load(move |w| {
        if w.url().starts_with("http://127.0.0.1:3110") && in_post_cb.swap(false, Ordering::SeqCst)
        {
            panic_any(RunUpkeepOnDrop {
                engine,
                room_a: Arc::clone(&room_cb),
                ran_under_hold: Arc::clone(&ran_cb),
            });
        }
    });

    let _placed = place_a(Some(t1)).expect("t1 places and runs Booking::end_turn");
    drop(hook);

    assert!(
        ran_under_hold.load(Ordering::SeqCst),
        "upkeep must have drained room-a while hold.rs unbook hold (unbooking==1) was active"
    );
    assert!(!room_a.unbooking_closed());
    assert!(
        woke_t2.0.load(Ordering::SeqCst),
        "FIFO waiter t2 must wake after lifting unbook hold when upkeep cleared stale work during the hold"
    );
    assert_eq!(turn_t2.as_mut().poll(&mut cx_t2), Poll::Ready(Turn::Now));
    drop(_placed);
}

#[tokio::test]
async fn failed_stale_claim_notifies_upkeep_so_queued_ticket_places_on_idle_peer() {
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let w0 = ready_worker("http://127.0.0.1:32000", "model-a");
    let w1 = ready_worker("http://127.0.0.1:32001", "model-a");
    let id0 = worker_id(&*w0);
    let members_a = PublishedList::new(Arc::from(vec![Arc::clone(&w0), w1]));
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };

    drop(place_a(None).expect("staffs model-a"));
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    let _g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let target0 = Target {
        position: 0,
        id: id0,
        dp_rank: 0,
        pair: None,
    };
    assert!(admitted.record(Key::Seed(6000), &room_a, Part::default(), FIRST, &target0));
    admitted.rollback_unbook(Key::Seed(6000), FIRST);
    assert!(room_a.unbooking_closed());

    let (paused_tx, paused_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let restater = thread::spawn(move || {
        at_the_claim(move || {
            let _ = paused_tx.send(());
            let _ = resume_rx.recv_timeout(Duration::from_secs(5));
        });
        let _ = InProcess::in_flight_guard_added(engine, id0, 0, None);
    });
    paused_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("restater pauses after incrementing claims");

    let Err(Unplaced::Held(t_wait)) = place_a(None) else {
        panic!("arrival must queue while stale gate stays closed behind active claim");
    };
    let (woke_wait, waker_wait) = recording_waker();
    let mut cx_wait = Context::from_waker(&waker_wait);
    let mut turn_wait = pin!(engine.turn(t_wait));
    assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());

    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(engine.ticket_wake().notified())
            .as_mut()
            .poll(&mut noop_cx)
            .is_pending(),
        "arrival must suppress wake while claim is still active"
    );

    resume_tx.send(()).expect("resume restater");
    restater.join().expect("restater joins");

    assert!(room_a.unbooking_closed());
    tokio::time::timeout(Duration::from_millis(50), engine.ticket_wake().notified())
        .await
        .expect("last failed stale claimant must notify pending upkeep");

    engine.wake_tickets(Instant::now());
    assert!(!room_a.unbooking_closed());
    assert!(woke_wait.0.load(Ordering::SeqCst));
    assert_eq!(
        turn_wait.as_mut().poll(&mut cx_wait),
        Poll::Ready(Turn::Now)
    );
    drop(place_a(Some(t_wait)).expect("queued ticket places on idle peer w1"));
}

#[tokio::test]
async fn stale_upkeep_wake_fires_after_dropping_admission_locks_for_synchronous_waker() {
    type BoxRunFut = Pin<Box<dyn Future<Output = ()> + Send>>;

    struct InlineRunWaker {
        run: Mutex<Option<BoxRunFut>>,
        admitted: Arc<Admitted>,
        room_a: Arc<LoadLimits>,
        room_b: Arc<LoadLimits>,
        saw_kept_locked: AtomicBool,
        saw_reconcile_locked: AtomicBool,
        inline_polls: AtomicUsize,
    }

    impl Wake for InlineRunWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            if self.admitted.kept_is_locked() {
                self.saw_kept_locked.store(true, Ordering::SeqCst);
                return;
            }
            if self.room_a.stale_reconcile_is_locked() || self.room_b.stale_reconcile_is_locked() {
                self.saw_reconcile_locked.store(true, Ordering::SeqCst);
                return;
            }
            if let Some(mut slot) = self.run.try_lock() {
                if let Some(fut) = slot.as_mut() {
                    self.inline_polls.fetch_add(1, Ordering::SeqCst);
                    let waker = Waker::from(Arc::clone(self));
                    let mut cx = Context::from_waker(&waker);
                    let _ = fut.as_mut().poll(&mut cx);
                }
            }
        }
    }

    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let a0 = ready_worker("http://127.0.0.1:32100", "model-a");
    let a1 = ready_worker("http://127.0.0.1:32101", "model-a");
    let id_a0 = worker_id(&*a0);
    let id_a1 = worker_id(&*a1);
    let members_a = PublishedList::new(Arc::from(vec![a0, a1]));

    let u0 = without_runtime_state(ready_worker("http://127.0.0.1:32200", "model-b"));
    let b0 = ready_worker("http://127.0.0.1:32201", "model-b");
    let b1 = ready_worker("http://127.0.0.1:32202", "model-b");
    let id_b0 = worker_id(&*b0);
    let id_b1 = worker_id(&*b1);
    let members_b = PublishedList::new(Arc::from(vec![u0, Arc::clone(&b0), b1]));

    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
            })
            .expect("staffs observable room-a"),
    );
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
            })
            .expect("staffs mixed room-b"),
    );

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");
    let room_b = Rooms::room(&*doc, "other", "model-b", FIRST).expect("room-b");

    struct ClearOnDrop(Arc<InlineRunWaker>);
    impl Drop for ClearOnDrop {
        fn drop(&mut self) {
            self.0.run.lock().take();
        }
    }

    let state = Arc::new(InlineRunWaker {
        run: Mutex::new(Some(Box::pin(engine.run()))),
        admitted: Arc::clone(admitted),
        room_a: Arc::clone(&room_a),
        room_b: Arc::clone(&room_b),
        saw_kept_locked: AtomicBool::new(false),
        saw_reconcile_locked: AtomicBool::new(false),
        inline_polls: AtomicUsize::new(0),
    });
    let _clear = ClearOnDrop(Arc::clone(&state));
    {
        let mut slot = state.run.lock();
        let waker = Waker::from(Arc::clone(&state));
        let mut cx = Context::from_waker(&waker);
        assert!(slot
            .as_mut()
            .expect("run")
            .as_mut()
            .poll(&mut cx)
            .is_pending());
    }

    // Path 1: reconcile_stale on observable room-a must drop stale.reconcile before waking.
    for (seed, (pos, id)) in [(6100, (0, id_a0)), (6101, (1, id_a1))] {
        let target = Target {
            position: pos,
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(Key::Seed(seed), &room_a, Part::default(), FIRST, &target));
        admitted.rollback_unbook(Key::Seed(seed), FIRST);
    }
    let (_, more_a) = admitted.recheck_stale_bounded(&room_a, true);
    assert!(more_a);
    assert!(
        !state.saw_reconcile_locked.load(Ordering::SeqCst),
        "reconcile_stale must drop stale.reconcile before notifying upkeep"
    );
    assert!(
        !state.saw_kept_locked.load(Ordering::SeqCst),
        "observable reconcile_stale must not hold kept when notifying upkeep"
    );
    assert!(
        !room_a.unbooking_closed(),
        "synchronous waker polling InProcess::run inline must drain room-a"
    );
    assert!(state.inline_polls.load(Ordering::SeqCst) >= 1);

    // Path 2: restated_of_with on mixed room-b must drop kept before waking.
    let _gb0 = Placed::from(Arc::clone(&b0)).guard(None);
    for (seed, (pos, id)) in [(6200, (1, id_b0)), (6201, (2, id_b1))] {
        let target = Target {
            position: pos,
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(Key::Seed(seed), &room_b, Part::default(), FIRST, &target));
        admitted.rollback_unbook(Key::Seed(seed), FIRST);
    }
    let before_polls = state.inline_polls.load(Ordering::SeqCst);
    let _ = InProcess::in_flight_guard_added(engine, id_b0, 0, None);
    assert!(
        !state.saw_kept_locked.load(Ordering::SeqCst),
        "restated_of_with must drop kept before notifying upkeep"
    );
    assert!(
        !state.saw_reconcile_locked.load(Ordering::SeqCst),
        "restated_of_with must not hold stale.reconcile when notifying upkeep"
    );
    assert!(
        !room_b.unbooking_closed(),
        "synchronous waker polling InProcess::run inline must drain mixed room-b"
    );
    assert!(state.inline_polls.load(Ordering::SeqCst) > before_polls);

    // Path 3: recheck_stale_bounded on mixed room-b must drop kept and stale.reconcile before waking.
    drop(_gb0);
    for (seed, (pos, id)) in [(6300, (1, id_b0)), (6301, (2, id_b1))] {
        let target = Target {
            position: pos,
            id,
            dp_rank: 0,
            pair: None,
        };
        assert!(admitted.record(Key::Seed(seed), &room_b, Part::default(), FIRST, &target));
        admitted.rollback_unbook(Key::Seed(seed), FIRST);
    }
    let before_polls = state.inline_polls.load(Ordering::SeqCst);
    let (_, more_b) = admitted.recheck_stale_bounded(&room_b, true);
    assert!(more_b);
    assert!(
        !state.saw_kept_locked.load(Ordering::SeqCst),
        "mixed recheck_stale_bounded must drop kept before notifying upkeep"
    );
    assert!(
        !state.saw_reconcile_locked.load(Ordering::SeqCst),
        "mixed recheck_stale_bounded must drop stale.reconcile before notifying upkeep"
    );
    assert!(
        !room_b.unbooking_closed(),
        "synchronous waker polling InProcess::run inline must drain mixed room-b after bounded pass"
    );
    assert!(state.inline_polls.load(Ordering::SeqCst) > before_polls);

    state.run.lock().take();
}

#[tokio::test]
async fn handed_stale_upkeep_wake_fires_after_dropping_handoff_lock_for_synchronous_waker() {
    type BoxRunFut = Pin<Box<dyn Future<Output = ()> + Send>>;

    struct InlineRunWaker {
        run: Mutex<Option<BoxRunFut>>,
        inline_polls: AtomicUsize,
    }
    impl Wake for InlineRunWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            if let Some(mut slot) = self.run.try_lock() {
                if let Some(fut) = slot.as_mut() {
                    self.inline_polls.fetch_add(1, Ordering::SeqCst);
                    let waker = Waker::from(Arc::clone(self));
                    let mut cx = Context::from_waker(&waker);
                    let _ = fut.as_mut().poll(&mut cx);
                }
            }
        }
    }

    struct DropGuardOnWake {
        guard: Mutex<Option<WorkerLoadGuard>>,
        woke: AtomicBool,
    }
    impl Wake for DropGuardOnWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            let guard = self.guard.lock().take();
            drop(guard);
        }
    }

    struct ClearOnDrop(Arc<InlineRunWaker>);
    impl Drop for ClearOnDrop {
        fn drop(&mut self) {
            self.0.run.lock().take();
        }
    }

    let (tx, rx) = mpsc::channel();
    let rt = Handle::current();
    let worker = thread::spawn(move || {
        let _enter = rt.enter();
        let noop_cx = &mut Context::from_waker(Waker::noop());
        let w_a = ready_worker("http://127.0.0.1:32400", MODEL);
        let w_b = ready_worker("http://127.0.0.1:32401", MODEL);
        let w_c = ready_worker("http://127.0.0.1:32402", MODEL);
        let id_b = worker_id(&*w_b);
        let id_c = worker_id(&*w_c);
        let members = PublishedList::new(Arc::from([
            Arc::clone(&w_a),
            Arc::clone(&w_b),
            Arc::clone(&w_c),
        ]));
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
        let g_c1 = Placed::from(Arc::clone(&w_c)).guard(None);
        let g_c2 = Placed::from(Arc::clone(&w_c)).guard(None);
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
        assert!(batch_wait.as_mut().poll(noop_cx).is_pending());

        let Err(Unplaced::Held(t_evict)) = place(-5, None) else {
            panic!("high-band arrival must queue and evict the 2-guard batch");
        };
        let Poll::Ready(Unplaced::Held(t_put_back)) = batch_wait.as_mut().poll(noop_cx) else {
            panic!("batch must be evicted");
        };
        engine.give_up(t_put_back, ReleaseReason::ClientGone);

        let run_state = Arc::new(InlineRunWaker {
            run: Mutex::new(Some(Box::pin(engine.run()))),
            inline_polls: AtomicUsize::new(0),
        });
        let _clear = ClearOnDrop(Arc::clone(&run_state));
        {
            let mut slot = run_state.run.lock();
            let waker = Waker::from(Arc::clone(&run_state));
            let mut cx = Context::from_waker(&waker);
            assert!(slot
                .as_mut()
                .expect("run")
                .as_mut()
                .poll(&mut cx)
                .is_pending());
        }

        let wake = Arc::new(DropGuardOnWake {
            guard: Mutex::new(Some(batch_g2)),
            woke: AtomicBool::new(false),
        });
        let waker = Waker::from(Arc::clone(&wake));
        let mut cx = Context::from_waker(&waker);
        let mut turn_evict = pin!(engine.turn(t_evict));
        assert!(turn_evict.as_mut().poll(&mut cx).is_pending());

        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
        for (seed, (pos, id)) in [(6400, (1, id_b)), (6401, (2, id_c))] {
            let target = Target {
                position: pos,
                id,
                dp_rank: 0,
                pair: None,
            };
            assert!(admitted.record(Key::Seed(seed), &room, Part::default(), FIRST, &target));
            admitted.rollback_unbook(Key::Seed(seed), FIRST);
        }
        assert!(room.unbooking_closed());

        drop(batch_g1);

        assert!(
            run_state.inline_polls.load(Ordering::SeqCst) >= 1,
            "deferred stale wake must reach synchronous upkeep waker after lock_handoff drops"
        );
        assert!(
            wake.woke.load(Ordering::SeqCst),
            "evicting waiter waker must run and drop batch_g2 without deadlocking on lock_handoff"
        );
        assert!(!room.unbooking_closed());
        assert_eq!(turn_evict.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop((
            place(-5, Some(t_evict)).expect("t_evict places after inline upkeep drains room"),
            end_batch,
            g_b1,
            g_b2,
            g_c1,
            g_c2,
        ));
        run_state.run.lock().take();
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(2))
        .unwrap_or_else(|err| {
            panic!("handed stale upkeep must not deadlock on synchronous waker: {err}")
        });
    worker.join().expect("worker thread exits cleanly");
}

#[tokio::test]
async fn last_failed_stale_claim_after_generation_clear_relatches_and_wakes_waiter() {
    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let w0 = ready_worker("http://127.0.0.1:32500", "model-a");
    let w1 = ready_worker("http://127.0.0.1:32501", "model-a");
    let id0 = worker_id(&*w0);
    let members_a = PublishedList::new(Arc::from(vec![Arc::clone(&w0), w1]));
    let place_a = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };

    drop(place_a(None).expect("staffs model-a"));
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");

    let _g0 = Placed::from(Arc::clone(&w0)).guard(None);
    let target0 = Target {
        position: 0,
        id: id0,
        dp_rank: 0,
        pair: None,
    };
    assert!(admitted.record(Key::Seed(6500), &room_a, Part::default(), FIRST, &target0));
    admitted.rollback_unbook(Key::Seed(6500), FIRST);
    assert!(room_a.unbooking_closed());

    let (before_claim_tx, before_claim_rx) = mpsc::channel::<()>();
    let (enter_claim_tx, enter_claim_rx) = mpsc::channel::<()>();
    let (at_claim_tx, at_claim_rx) = mpsc::channel::<()>();
    let (finish_claim_tx, finish_claim_rx) = mpsc::channel::<()>();
    let restater = thread::spawn(move || {
        at_before_claim(move || {
            let _ = before_claim_tx.send(());
            let _ = enter_claim_rx.recv_timeout(Duration::from_secs(5));
        });
        at_the_claim(move || {
            let _ = at_claim_tx.send(());
            let _ = finish_claim_rx.recv_timeout(Duration::from_secs(5));
        });
        let _ = InProcess::in_flight_guard_added(engine, id0, 0, None);
    });
    before_claim_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("restater reads stale_pending before incrementing claims");

    // Let the arrival's bounded reconciliation drain w0 and observe claims == 0, then let the
    // restater increment claims before clear_unobservable_stale clears STALE_PENDING so the latch
    // stays closed on claims == 1 and the arrival queues as a waiter with WAITS set.
    at_before_clear_stale(move || {
        enter_claim_tx
            .send(())
            .expect("let restater increment claims");
        at_claim_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("restater increments claims before generation clears");
    });
    let Err(Unplaced::Held(t_wait)) = place_a(None) else {
        panic!("arrival must queue while claims == 1 keeps the latch closed");
    };
    let (woke_wait, waker_wait) = recording_waker();
    let mut cx_wait = Context::from_waker(&waker_wait);
    let mut turn_wait = pin!(engine.turn(t_wait));
    assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());

    assert!(room_a.unbooking_closed());
    assert!(!room_a.needs_unobservable_recheck());
    assert!(
        !woke_wait.0.load(Ordering::SeqCst),
        "waiter must stay refused while claims == 1 holds the latch closed"
    );

    finish_claim_tx
        .send(())
        .expect("resume losing claimant to drop claims 1 -> 0");
    restater.join().expect("restater joins");

    assert!(!room_a.unbooking_closed());
    assert!(
        woke_wait.0.load(Ordering::SeqCst),
        "last failed stale claimant must relatch and owe a ticket wake even after stale_gen cleared"
    );
    assert_eq!(
        turn_wait.as_mut().poll(&mut cx_wait),
        Poll::Ready(Turn::Now)
    );
    drop(place_a(Some(t_wait)).expect("queued waiter places on idle peer w1"));
}

#[tokio::test]
async fn deferred_stale_wake_contains_panicking_upkeep_waker_during_worker_drop_unwind() {
    #[derive(Debug)]
    struct DropsLoudly {
        armed: Arc<AtomicBool>,
        fired: Arc<AtomicBool>,
    }
    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }
    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            if self.armed.load(Ordering::SeqCst) {
                self.fired.store(true, Ordering::SeqCst);
                panic!("retired worker drop panic");
            }
        }
    }

    struct PanicWake(AtomicBool);
    impl Wake for PanicWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
            panic!("upkeep waker panic");
        }
    }

    let limit =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = counting_hosted(&two_model_spec("model-a", limit.clone(), "model-b", limit));

    let w0 = ready_worker("http://127.0.0.1:32600", "model-a");
    let w1 = ready_worker("http://127.0.0.1:32601", "model-a");
    let id1 = worker_id(&*w1);
    let drop_armed = Arc::new(AtomicBool::new(false));
    let drop_fired = Arc::new(AtomicBool::new(false));
    let sink: Arc<dyn RequestCompletionSink> = Arc::new(DropsLoudly {
        armed: Arc::clone(&drop_armed),
        fired: Arc::clone(&drop_fired),
    });
    w0.set_completion_sink(Some(sink));

    let members_v1 = PublishedList::new(Arc::from(vec![Arc::clone(&w0), Arc::clone(&w1)]));
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-a", WorkerLists::Single(members_v1.lent()))
            })
            .expect("staffs v1"),
    );
    drop(members_v1);
    assert_eq!(Arc::strong_count(&w0), 2);
    drop(w0);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs", "model-a", FIRST).expect("room-a");
    let target1 = Target {
        position: 1,
        id: id1,
        dp_rank: 0,
        pair: None,
    };
    assert!(admitted.record(Key::Seed(6600), &room_a, Part::default(), FIRST, &target1));
    admitted.rollback_unbook(Key::Seed(6600), FIRST);
    assert!(room_a.unbooking_closed());

    let wake_flag = Arc::new(PanicWake(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&wake_flag));
    let mut cx = Context::from_waker(&waker);
    let ticket_wake = engine.ticket_wake();
    let mut notified = pin!(ticket_wake.notified());
    assert!(notified.as_mut().poll(&mut cx).is_pending());

    let w0_new = ready_worker("http://127.0.0.1:32600", "model-a");
    let members_v2 = PublishedList::new(Arc::from(vec![w0_new, w1]));
    drop_armed.store(true, Ordering::SeqCst);
    let result = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-a", WorkerLists::Single(members_v2.lent()))
    });
    drop_armed.store(false, Ordering::SeqCst);

    assert!(
        matches!(result, Err(Unplaced::Refused(DecisionRefused::Faulted))),
        "retired worker drop panic must fault placement without double-panic abort"
    );
    assert!(
        drop_fired.load(Ordering::SeqCst),
        "retired worker destructor must run during DeferredDrops::drain_drop"
    );
    assert!(
        wake_flag.0.load(Ordering::SeqCst),
        "deferred stale wake must still fire under contained() during unwind"
    );
}
