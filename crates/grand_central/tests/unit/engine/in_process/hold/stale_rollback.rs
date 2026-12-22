//! End-to-end rollback unwind reconciliation in O(1) with immediate waiter wakeups.

use std::{
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll, Waker},
    time::Instant,
};

use serde_json::{json, Value};
use smg_worker::{
    identity::basic::Worker,
    test_support::{ready_worker, without_runtime_state},
};

use super::{
    in_flight::{counting_hosted, recording_waker},
    *,
};
use crate::{
    engine::{
        framework::admission::{at_the_unobservable_recheck, on_worker_load},
        in_process::tickets::{tests::at_the_wake_one, Rooms},
    },
    tracking::Placed,
};

const FLEET: usize = 64;

fn two_model_spec(model_a: &str, a_limits: Value, model_b: &str, b_limits: Value) -> PolicySpec {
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
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            },
            "other": {
                "load_limits": b_limits,
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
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
