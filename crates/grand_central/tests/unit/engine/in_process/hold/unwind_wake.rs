use std::{
    collections::BTreeMap,
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    task::{Context, Poll, Wake, Waker},
    time::Instant,
};

use parking_lot::Mutex;
use smg_worker::{identity::basic::WorkerLoadGuard, test_support::without_runtime_state};

use super::*;
use crate::{
    document::spec::ShadowSpec,
    engine::{
        framework::{admission::at_the_unobservable_recheck, Filter},
        in_process::tickets::tests::at_the_wake_one,
        view::Constraints,
    },
    tracking::{Placed, Placement},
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

struct PanickingWake;

impl Wake for PanickingWake {
    fn wake(self: Arc<Self>) {
        panic!("simulated waker panic during booking drop recovery");
    }

    fn wake_by_ref(self: &Arc<Self>) {
        panic!("simulated waker panic during booking drop recovery");
    }
}

#[derive(Debug)]
struct TriggerPanicFilter {
    name: &'static str,
    armed: Arc<AtomicBool>,
}

impl Filter for TriggerPanicFilter {
    fn name(&self) -> &'static str {
        self.name
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        assert!(
            !self.armed.swap(false, Ordering::SeqCst),
            "simulated stage panic on ticketed placement"
        );
        true
    }
}

fn one_pair_sides() -> Sides {
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    Sides {
        published: [prefills, decodes].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..], &[0][..]]),
    }
}

fn pair_request(sides: &Sides, ticket: Option<Ticket>) -> PlaceRequest<'_> {
    PlaceRequest {
        decode_again: false,
        ..request(-100, 0, ticket, WorkerLists::Pair(sides.lists()))
    }
}

fn armed_catalog(
    filters: &[(&'static str, Arc<AtomicBool>)],
    counting_in_flight: bool,
) -> StageRegistry {
    let mut catalog = StageRegistry::builtin().holding_requests();
    if counting_in_flight {
        catalog = catalog.counting_worker_load();
    }
    for (name, armed) in filters {
        let flag = Arc::clone(armed);
        let filter_name = *name;
        catalog
            .filter(filter_name, move || {
                Box::new(TriggerPanicFilter {
                    name: filter_name,
                    armed: Arc::clone(&flag),
                })
            })
            .expect("free filter name");
    }
    catalog
}

fn placed_guard(placement: Placement<'_>) -> WorkerLoadGuard {
    let worker = Arc::clone(&placement.worker);
    let side = Box::new(placement.kept().sides().0);
    Placed::by_engine(worker, Some(side), None).guard(None)
}

#[tokio::test]
async fn stage_panic_during_single_ticketed_placement_wakes_next_waiter() {
    let armed = Arc::new(AtomicBool::new(false));
    let mut spec = holding(
        stock("round_robin"),
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] }),
        4,
    );
    spec.profiles
        .get_mut("round_robin")
        .expect("round_robin profile")
        .filter
        .push(FilterSpec::from("trigger-panic"));
    let catalog = armed_catalog(&[("trigger-panic", Arc::clone(&armed))], false);
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid single spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut p1 = place(None).expect("req1 takes 1/1 slot");
    p1.sent(Side::Single);

    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("req2 must queue at 1/1");
    };
    let Err(Unplaced::Held(t3)) = place(None) else {
        panic!("req3 must queue behind req2");
    };
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn3 = pin!(engine.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p1);
    assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());
    assert!(!woke3.0.load(Ordering::SeqCst));

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(!admitted.takes_owed());

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(t2)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted)),
        "armed stage panic must be caught as Faulted"
    );

    assert!(
        woke3.0.load(Ordering::SeqCst),
        "ticket3 waker must fire immediately when ticket2 unwinds Booking::drop"
    );
    assert_eq!(
        turn3.as_mut().poll(&mut cx3),
        Poll::Ready(Turn::Now),
        "ticket3 must receive Turn::Now immediately on idle pool"
    );
    assert_eq!(stood(engine).1, 1, "ticket3 holds the sole booked turn");
    assert!(
        !admitted.takes_owed(),
        "scoped wake_one recovery must not leave shared Admitted::owes set"
    );

    let mut p3 = place(Some(t3)).expect("ticket3 places cleanly");
    assert_eq!(stood(engine).1, 0);
    p3.sent(Side::Single);
    p3.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p3);
    assert_eq!(held(engine).1, 0);
    assert_eq!(stood(engine).1, 0);
    drop(place(None).expect("idle pool accepts a fresh arrival immediately"));
}

#[tokio::test]
async fn stage_panic_during_pd_pair_ticketed_placement_wakes_next_waiter() {
    for panic_side in ["prefill", "decode"] {
        let armed = Arc::new(AtomicBool::new(false));
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
        let mut spec = holding(presets, 1, load_limits, 4);
        spec.profiles
            .get_mut(panic_side)
            .expect("side profile")
            .filter
            .push(FilterSpec::from("trigger-panic"));
        let catalog = armed_catalog(&[("trigger-panic", Arc::clone(&armed))], false);
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid pair spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

        let sides = one_pair_sides();
        let place = |ticket: Option<Ticket>| engine.place(&pair_request(&sides, ticket));

        let mut p1 = place(None).expect("pair req1 takes 1/1 slot");
        p1.sent(Side::Prefill);
        p1.sent(Side::Decode);

        let Err(Unplaced::Held(t2)) = place(None) else {
            panic!("{panic_side}: pair req2 must queue at 1/1");
        };
        let Err(Unplaced::Held(t3)) = place(None) else {
            panic!("{panic_side}: pair req3 must queue behind req2");
        };
        let mut turn2 = pin!(engine.turn(t2));
        let mut turn3 = pin!(engine.turn(t3));
        let (woke3, waker3) = recording_waker();
        let mut cx3 = Context::from_waker(&waker3);
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
        assert!(turn3.as_mut().poll(&mut cx3).is_pending());

        p1.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
        p1.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
        drop(p1);
        assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        assert!(turn3.as_mut().poll(&mut cx3).is_pending());

        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        assert!(!admitted.takes_owed());

        armed.store(true, Ordering::SeqCst);
        assert_eq!(
            place(Some(t2)).err(),
            Some(Unplaced::Refused(DecisionRefused::Faulted)),
            "{panic_side}: armed pair stage panic must be caught as Faulted"
        );

        assert!(
            woke3.0.load(Ordering::SeqCst),
            "{panic_side}: ticket3 waker must fire immediately after pair panic"
        );
        assert_eq!(
            turn3.as_mut().poll(&mut cx3),
            Poll::Ready(Turn::Now),
            "{panic_side}: ticket3 must receive Turn::Now immediately on idle pair pool"
        );
        assert_eq!(
            stood(engine).1,
            2,
            "{panic_side}: ticket3 holds one turn on prefill and one on decode"
        );
        assert!(
            !admitted.takes_owed(),
            "{panic_side}: scoped pair recovery must not leave shared Admitted::owes set"
        );

        let mut p3 = place(Some(t3)).expect("pair ticket3 places cleanly");
        assert_eq!(stood(engine).1, 0);
        p3.sent(Side::Prefill);
        p3.sent(Side::Decode);
        p3.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
        p3.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
        drop(p3);
        assert_eq!(held(engine).1, 0);
        assert_eq!(stood(engine).1, 0);
        drop(place(None).expect("idle pair pool accepts a fresh arrival immediately"));
    }
}

#[tokio::test]
async fn stage_panic_during_in_flight_ticketed_placement_wakes_only_its_own_order() {
    let make_two_model = |armed: Arc<AtomicBool>| {
        let spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": { "filter": ["healthy", "trigger-panic"], "pick": "random" }
            },
            "admissions": {
                "adm_a": {
                    "load_limits": {
                        "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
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
                { "match": { "model": "model-a" }, "profile": "p", "admission": "adm_a" },
                { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
            ]
        }))
        .expect("valid two-model sent.in_flight spec");
        let catalog = armed_catalog(&[("trigger-panic", armed)], true);
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
        Box::leak(Box::new(InProcess::new(applied)))
    };

    // Case (a): observable model-a panics while unrelated unobservable model-b is pending.
    {
        let armed = Arc::new(AtomicBool::new(false));
        let engine = make_two_model(Arc::clone(&armed));
        let workers = pool(2);
        let members_a = PublishedList::new(Arc::from([Arc::clone(&workers[0])]));
        let custom_b = without_runtime_state(Arc::clone(&workers[1]));
        let members_b = PublishedList::new(Arc::from([Arc::clone(&custom_b)]));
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

        drop(place_b(None).expect("staffs unobservable model-b"));
        let classic_b = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(tb)) = place_b(None) else {
            panic!("model-b must queue at 1/1");
        };
        let mut turn_b = pin!(engine.turn(tb));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());

        let g1 = placed_guard(place_a(None).expect("model-a slot 1/1"));
        let Err(Unplaced::Held(t2)) = place_a(None) else {
            panic!("model-a t2 must queue");
        };
        let Err(Unplaced::Held(t3)) = place_a(None) else {
            panic!("model-a t3 must queue");
        };
        let mut turn2 = pin!(engine.turn(t2));
        let mut turn3 = pin!(engine.turn(t3));
        drop(g1);
        assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());

        drop(classic_b);
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        assert!(!admitted.takes_owed());
        let rechecks = Arc::new(AtomicU32::new(0));
        let rechecks_hook = Arc::clone(&rechecks);
        at_the_unobservable_recheck(move |_| {
            rechecks_hook.fetch_add(1, Ordering::SeqCst);
        });

        armed.store(true, Ordering::SeqCst);
        assert_eq!(
            place_a(Some(t2)).err(),
            Some(Unplaced::Refused(DecisionRefused::Faulted))
        );
        assert_eq!(
            rechecks.load(Ordering::SeqCst),
            0,
            "observable model-a panic recovery must not refresh unrelated unobservable model-b"
        );
        assert_eq!(
            turn3.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "observable model-a panic recovery must wake model-a's next waiter"
        );
        assert!(
            turn_b.as_mut().poll(&mut noop_cx).is_pending(),
            "unrelated model-b must remain pending"
        );
        assert!(!admitted.takes_owed());
        drop(place_a(Some(t3)).expect("model-a t3 places"));
        engine.sweep(Instant::now());
        assert_eq!(turn_b.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        drop(place_b(Some(tb)).expect("model-b tb places after sweep"));
    }

    // Case (b): unobservable model-a panics, refreshes only model-a, and respects a late guard.
    {
        let armed = Arc::new(AtomicBool::new(false));
        let engine = make_two_model(Arc::clone(&armed));
        let workers = pool(2);
        let custom_a = without_runtime_state(Arc::clone(&workers[0]));
        let members_a = PublishedList::new(Arc::from([Arc::clone(&custom_a)]));
        let custom_b = without_runtime_state(Arc::clone(&workers[1]));
        let members_b = PublishedList::new(Arc::from([Arc::clone(&custom_b)]));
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

        drop(place_a(None).expect("staffs unobservable model-a"));
        drop(place_b(None).expect("staffs unobservable model-b"));
        let classic_b = Placed::from(Arc::clone(&custom_b)).guard(None);
        let Err(Unplaced::Held(tb)) = place_b(None) else {
            panic!("model-b must queue");
        };
        let mut turn_b = pin!(engine.turn(tb));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());

        let g_a = Placed::from(Arc::clone(&custom_a)).guard(None);
        let Err(Unplaced::Held(t2)) = place_a(None) else {
            panic!("model-a t2 must queue");
        };
        let Err(Unplaced::Held(t3)) = place_a(None) else {
            panic!("model-a t3 must queue");
        };
        let mut turn2 = pin!(engine.turn(t2));
        let mut turn3 = pin!(engine.turn(t3));
        drop(g_a);
        engine.sweep(Instant::now());
        assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());

        drop(classic_b);
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        assert!(!admitted.takes_owed());

        armed.store(true, Ordering::SeqCst);
        assert_eq!(
            place_a(Some(t2)).err(),
            Some(Unplaced::Refused(DecisionRefused::Faulted))
        );
        assert_eq!(
            turn3.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "unobservable model-a panic recovery must refresh stale state and wake t3"
        );
        assert!(
            turn_b.as_mut().poll(&mut noop_cx).is_pending(),
            "unobservable model-a panic recovery must not wake unrelated model-b"
        );
        assert!(
            !admitted.takes_owed(),
            "clearing stale unobservable state inside wake_one must not dirty Admitted::owes"
        );

        // Late classic guard acquired right before wake_one locks file prevents over-admission.
        let Err(Unplaced::Held(t4)) = place_a(None) else {
            panic!("model-a t4 must queue while t3 holds turn");
        };
        let mut turn4 = pin!(engine.turn(t4));
        assert!(turn4.as_mut().poll(&mut noop_cx).is_pending());
        let late_guard: Arc<Mutex<Option<WorkerLoadGuard>>> = Arc::new(Mutex::new(None));
        let late_guard_hook = Arc::clone(&late_guard);
        let custom_a_hook = Arc::clone(&custom_a);
        at_the_wake_one(move || {
            *late_guard_hook.lock() = Some(Placed::from(Arc::clone(&custom_a_hook)).guard(None));
        });
        armed.store(true, Ordering::SeqCst);
        assert_eq!(
            place_a(Some(t3)).err(),
            Some(Unplaced::Refused(DecisionRefused::Faulted))
        );
        assert!(late_guard.lock().is_some(), "wake_one hook must have fired");
        assert!(
            turn4.as_mut().poll(&mut noop_cx).is_pending(),
            "wake_one must observe late classic guard and keep t4 pending at 1/1"
        );
        drop(late_guard.lock().take());
        engine.sweep(Instant::now());
        assert_eq!(turn4.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        drop(place_a(Some(t4)).expect("t4 places once late guard drops"));
        assert_eq!(turn_b.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        drop(place_b(Some(tb)).expect("tb places after sweep"));
    }
}

#[tokio::test]
async fn panicking_waker_during_booking_drop_recovery_does_not_abort_and_counts_event_fault() {
    let armed = Arc::new(AtomicBool::new(false));
    let mut spec = holding(
        stock("round_robin"),
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] }),
        4,
    );
    spec.profiles
        .get_mut("round_robin")
        .expect("round_robin profile")
        .filter
        .push(FilterSpec::from("trigger-panic"));
    let catalog = armed_catalog(&[("trigger-panic", Arc::clone(&armed))], false);
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let members = PublishedList::new(pool(2));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut p1 = place(None).expect("req1 places");
    p1.sent(Side::Single);
    let mut p1b = place(None).expect("req1b places");
    p1b.sent(Side::Single);
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 must queue");
    };
    let Err(Unplaced::Held(t3)) = place(None) else {
        panic!("t3 must queue");
    };
    let Err(Unplaced::Held(t4)) = place(None) else {
        panic!("t4 must queue");
    };
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn3 = pin!(engine.turn(t3));
    let mut turn4 = pin!(engine.turn(t4));
    let mut noop_cx = Context::from_waker(Waker::noop());
    let bad_waker = Waker::from(Arc::new(PanickingWake));
    let mut bad_cx = Context::from_waker(&bad_waker);
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn3.as_mut().poll(&mut bad_cx).is_pending());
    assert!(turn4.as_mut().poll(&mut noop_cx).is_pending());

    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p1);
    assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(t2)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted)),
        "waker panic during recovery wake must be caught without aborting"
    );
    assert_eq!(engine.faults(), 1, "one decision fault");
    assert_eq!(
        engine.unheard(),
        1,
        "waker panic during recovery wake must count under word_caught"
    );
    p1b.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p1b);
    assert_eq!(
        turn4.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "t4 must wake when the second slot frees without t3 blocking the waiting order"
    );
    assert_eq!(engine.unheard(), 1, "t3 must not be notified a second time");
    assert_eq!(turn3.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    let mut p3 = place(Some(t3)).expect("t3 still places cleanly");
    let mut p4 = place(Some(t4)).expect("t4 places cleanly");
    p3.sent(Side::Single);
    p4.sent(Side::Single);
    p3.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    p4.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop((p3, p4));
}

#[tokio::test]
async fn end_turn_refresh_panics_roll_back_booking_before_waking_next_waiter() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "random" } },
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
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("valid spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(1);
    let custom = without_runtime_state(Arc::clone(&raw[0]));
    let members = PublishedList::new(Arc::from([Arc::clone(&custom)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    drop(place(None).expect("staffs unobservable worker"));
    let mut noop_cx = Context::from_waker(Waker::noop());

    // Pre-unbook (3rd), post-unbook (4th), and wake_one (5th) unwinds in `Booking::end_turn`.
    for recheck_to_panic in [3_usize, 4, 5] {
        let g = Placed::from(Arc::clone(&custom)).guard(None);
        let Err(Unplaced::Held(t2)) = place(None) else {
            panic!("t2 must queue at 1/1");
        };
        let Err(Unplaced::Held(t3)) = place(None) else {
            panic!("t3 must queue behind t2");
        };
        let mut turn2 = pin!(engine.turn(t2));
        let mut turn3 = pin!(engine.turn(t3));
        drop(g);
        engine.sweep(Instant::now());
        assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());

        fn arm_nth_recheck_panic(remaining: usize) {
            at_the_unobservable_recheck(move |_| {
                assert!(
                    remaining != 1,
                    "simulated non-load panic in Booking::end_turn"
                );
                arm_nth_recheck_panic(remaining - 1);
            });
        }
        arm_nth_recheck_panic(recheck_to_panic);

        assert_eq!(
            place(Some(t2)).err(),
            Some(Unplaced::Refused(DecisionRefused::Faulted)),
            "recheck {recheck_to_panic}: end_turn panic must fault placement"
        );
        assert_eq!(
            turn3.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "recheck {recheck_to_panic}: RollbackBooking must clear 1/1 slot before waking t3"
        );
        drop(place(Some(t3)).expect("t3 places cleanly after rolled-back end_turn panic"));
    }
}

#[tokio::test]
async fn shadow_panic_while_live_pair_booking_is_alive_does_not_double_wake() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    let mut spec = holding(presets, 1, load_limits, 4);
    let mut shadow_prefill = spec.profiles.get("prefill").expect("prefill").clone();
    shadow_prefill.pick = "panics".into();
    spec.profiles
        .insert("prefill-shadow".to_owned(), shadow_prefill);
    let mut shadow_sides = BTreeMap::new();
    shadow_sides.insert("prefill".to_owned(), "prefill-shadow".to_owned());
    spec.bindings[0].shadow = Some(ShadowSpec::Sides(shadow_sides));

    let mut catalog = StageRegistry::builtin().holding_requests();
    catalog
        .picker("panics", || Box::new(Panics))
        .expect("free picker name");
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid shadow pair spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let sides = one_pair_sides();
    let place = |ticket: Option<Ticket>| engine.place(&pair_request(&sides, ticket));

    let mut p1 = place(None).expect("pair req1 places despite panicking shadow");
    p1.sent(Side::Prefill);
    p1.sent(Side::Decode);
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 must queue");
    };
    let Err(Unplaced::Held(t3)) = place(None) else {
        panic!("t3 must queue");
    };
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn3 = pin!(engine.turn(t3));
    let mut noop_cx = Context::from_waker(Waker::noop());
    p1.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    p1.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    drop(p1);
    assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(!admitted.takes_owed());

    let mut p2 = place(Some(t2)).expect("live pair places while shadow panics");
    assert!(
        turn3.as_mut().poll(&mut noop_cx).is_pending(),
        "live pair still holds the 1/1 slot; shadow panic must not wake t3 early"
    );
    assert!(
        !admitted.takes_owed(),
        "shadow panic during live booking must not set Admitted::owes"
    );
    p2.sent(Side::Prefill);
    p2.sent(Side::Decode);
    p2.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    p2.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    drop(p2);
    assert_eq!(turn3.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    drop(place(Some(t3)).expect("t3 places after p2 ends"));
}

#[tokio::test]
async fn nested_fault_in_panic_payload_drop_does_not_steal_outer_recovery_wake() {
    struct TriggerNestedOnDrop {
        other: &'static InProcess,
        members: PublishedList,
    }
    impl Drop for TriggerNestedOnDrop {
        fn drop(&mut self) {
            let _ = self.other.place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(self.members.lent()),
            ));
        }
    }
    struct PayloadPanicFilter {
        armed: Arc<AtomicBool>,
        other: &'static InProcess,
        other_members: PublishedList,
    }
    impl std::fmt::Debug for PayloadPanicFilter {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("PayloadPanicFilter")
        }
    }
    impl Filter for PayloadPanicFilter {
        fn name(&self) -> &'static str {
            "payload-panic"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            if self.armed.swap(false, Ordering::SeqCst) {
                std::panic::panic_any(TriggerNestedOnDrop {
                    other: self.other,
                    members: PublishedList::new(Arc::clone(self.other_members.lent().workers)),
                });
            }
            true
        }
    }

    let mut other_spec = stock("round_robin");
    other_spec
        .profiles
        .get_mut("round_robin")
        .expect("round_robin profile")
        .pick = "panics".into();
    let mut other_catalog = StageRegistry::builtin();
    other_catalog
        .picker("panics", || Box::new(Panics))
        .expect("free picker name");
    let other_applied =
        AppliedSpec::validate_in(&other_spec, &other_catalog, &[]).expect("valid other spec");
    let other: &'static InProcess = Box::leak(Box::new(InProcess::new(other_applied)));

    let armed = Arc::new(AtomicBool::new(false));
    let mut spec = holding(
        stock("round_robin"),
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] }),
        4,
    );
    spec.profiles
        .get_mut("round_robin")
        .expect("round_robin profile")
        .filter
        .push(FilterSpec::from("payload-panic"));
    let mut catalog = StageRegistry::builtin().holding_requests();
    let armed_for_filter = Arc::clone(&armed);
    let other_workers = pool(1);
    catalog
        .filter("payload-panic", move || {
            Box::new(PayloadPanicFilter {
                armed: Arc::clone(&armed_for_filter),
                other,
                other_members: PublishedList::new(Arc::clone(&other_workers)),
            })
        })
        .expect("free filter name");
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut p1 = place(None).expect("req1 places");
    p1.sent(Side::Single);
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("t2 must queue");
    };
    let Err(Unplaced::Held(t3)) = place(None) else {
        panic!("t3 must queue");
    };
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn3 = pin!(engine.turn(t3));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn3.as_mut().poll(&mut noop_cx).is_pending());

    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p1);
    assert_eq!(turn2.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(!admitted.takes_owed());

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(t2)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(other.faults(), 1, "nested fault in payload drop must run");
    assert_eq!(
        turn3.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "outer fault handler must retain dropped turn before release(payload) runs"
    );
    assert!(!admitted.takes_owed());
    drop(place(Some(t3)).expect("t3 places cleanly"));
}
