//! Multi-pool `candidate.in_flight` on the `decode` role (and alongside `prefill`).

use std::{
    cell::RefCell,
    future::Future,
    pin::pin,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll},
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker, WorkerLoadGuard},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    runtime::{WorkerLoadObserver, WorkerRuntime},
    test_support::{count_worker_reads, no_health_check, without_runtime_state, WorkerRegistry},
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use super::{
    in_flight::{counting_hosted, counting_validated, recording_waker, zero_load_snapshot},
    put_out::putting_out,
    *,
};
use crate::{
    engine::{
        decision::{Pair, ShedReason, Target},
        framework::admission::{
            at_the_discounted_read, at_the_in_flight_read, at_the_put_out_look,
            at_the_unobservable_recheck, booked::tests::records, clear_set_step, on_set_step,
            on_worker_load,
        },
        in_process::pair::take_decode_kept_copies,
        worker_id,
    },
    tracking::{PlacedPair, Placement, RequestEnd, Stated},
};

fn one_each_sides(decode_window: Option<u32>, unobservable_decode: bool) -> Sides {
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let mut builder = <BasicWorkerBuilder>::from_spec(WorkerSpec {
        worker_type: WorkerType::Decode,
        ..WorkerSpec::new("grpc://decode-0:9000".to_owned())
    })
    .connection_mode(ConnectionMode::Grpc)
    .model(ModelCard::new(MODEL))
    .health_config(no_health_check());
    if let Some(window) = decode_window {
        builder = builder.label("max_running_requests", window.to_string());
    }
    let built = builder.build();
    built.set_status(WorkerStatus::Ready);
    let decode: Arc<dyn Worker> = if unobservable_decode {
        without_runtime_state(Arc::new(built))
    } else {
        Arc::new(built)
    };
    Sides {
        published: [prefills, Arc::from([decode])].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    }
}

fn pair_spec(load_limits: Value) -> PolicySpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    holding(presets, 1, load_limits, 8)
}

fn decode_window_snapshot(decode: &Arc<dyn Worker>, max_running: i32) -> Arc<LoadSnapshot> {
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(Instant::now());
    report.loads[0].num_running_reqs = 0;
    report.loads[0].max_running_requests = max_running;
    LoadSnapshot::from_loads_for_test(vec![(decode.url().to_owned(), report)])
}

fn place_pair<'a>(
    engine: &'static InProcess,
    sides: &'a Sides,
    later: bool,
    ticket: Option<Ticket>,
) -> Result<Placement<'a>, Unplaced> {
    let request = PlaceRequest {
        ticket,
        ..sides.request(later)
    };
    engine.place(&request)
}

fn ok_outcome(side: Side, served: crate::engine::WorkerId) -> Outcome {
    Outcome {
        side,
        served,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    }
}

#[tokio::test]
async fn decode_candidate_in_flight_counts_once_and_wakes_on_guard_drop() {
    for later in [false, true] {
        let mut spec = pair_spec(json!({
            "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
        }));
        if later {
            spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
        }
        let engine = counting_hosted(&spec);
        let sides = one_each_sides(None, false);
        let decode = Arc::clone(&sides.published[1].workers()[0]);

        let mut first = place_pair(engine, &sides, later, None).expect("room for first pair");
        assert_eq!(
            (stood(engine).0, decode.load()),
            (vec![vec![1.0]], 0),
            "later={later}: pick books exactly one decode candidate.in_flight unit"
        );

        let Err(Unplaced::Held(ticket)) = place_pair(engine, &sides, later, None) else {
            panic!("later={later}: second pair must be held at decode limit 1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        engine.reported(
            &zero_load_snapshot(sides.published[1].workers()),
            Instant::now(),
        );
        assert_eq!(
            stood(engine).0,
            vec![vec![1.0]],
            "later={later}: zero-load report clears no decode candidate.in_flight booking"
        );
        assert!(!woke.0.load(Ordering::SeqCst));

        let guard = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
        first.sent(Side::Prefill);
        first.sent(Side::Decode);
        assert_eq!(
            (stood(engine).0, decode.load()),
            (vec![vec![1.0]], 1),
            "later={later}: dispatch consumes unsent unit while live guard keeps count at 1"
        );
        assert!(!woke.0.load(Ordering::SeqCst));

        drop(guard);
        assert_eq!(decode.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "later={later}: dropping decode guard wakes queued pair ticket"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

        let second = place_pair(engine, &sides, later, Some(ticket)).expect("turn places");
        assert_eq!(stood(engine).0, vec![vec![1.0]]);
        let Err(Unplaced::Held(ticket2)) = place_pair(engine, &sides, later, None) else {
            panic!("later={later}: third pair held while second unsent");
        };
        let mut turn2 = pin!(engine.turn(ticket2));
        let (woke2, waker2) = recording_waker();
        let mut cx2 = Context::from_waker(&waker2);
        assert!(turn2.as_mut().poll(&mut cx2).is_pending());

        drop(second);
        assert!(
            woke2.0.load(Ordering::SeqCst),
            "later={later}: dropping unsent pair releases decode unit and wakes waiter"
        );
        assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
        let third = place_pair(engine, &sides, later, Some(ticket2)).expect("third places");
        drop(third);
        first.ended(Side::Prefill, ok_outcome(Side::Prefill, first.id()));
        first.ended(
            Side::Decode,
            ok_outcome(Side::Decode, first.decode_id().expect("decode id")),
        );
        drop(first);

        let document = engine.in_force();
        let admitted = document.spec.engine().admitted().expect("admission on");
        assert_eq!(
            (booked(admitted), records(admitted), stood(engine).1),
            (0, 0, 0),
            "later={later}: no leaked bookings or turns"
        );
    }
}

#[test]
fn decode_later_false_keeps_decode_booking_past_prefill_end_and_does_not_double_count_sent_requests(
) {
    let spec = pair_spec(json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [
            { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
        ],
    }));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);

    let mut first = place_pair(engine, &sides, false, None).expect("room on both pools");
    assert_eq!(
        stood(engine).0,
        vec![vec![1.0], vec![1.0], vec![1.0]],
        "prefill sent.requests=1, decode sent.requests=1 (not 2!), decode candidate.in_flight=1"
    );

    first.sent(Side::Prefill);
    first.ended(Side::Prefill, ok_outcome(Side::Prefill, first.id()));
    assert_eq!(
        stood(engine).0[2],
        vec![1.0],
        "decode candidate.in_flight booking survives prefill completion until decode sends or drops"
    );

    let decode_worker = Arc::clone(&sides.published[1].workers()[0]);
    let guard = WorkerLoadGuard::with_key(decode_worker, None);
    first.sent(Side::Decode);
    assert_eq!(
        stood(engine).0[2],
        vec![1.0],
        "decode dispatch hands over unsent unit to live guard without double-counting"
    );
    drop(guard);
    assert_eq!(stood(engine).0[2], vec![0.0]);
    first.ended(
        Side::Decode,
        ok_outcome(Side::Decode, first.decode_id().expect("decode id")),
    );
    drop(first);

    let (prefill_side, decode_side) = place_pair(engine, &sides, false, None)
        .expect("room")
        .kept()
        .sides();
    assert_eq!(stood(engine).0[2], vec![1.0]);
    drop(prefill_side);
    assert_eq!(
        stood(engine).0[2],
        vec![1.0],
        "dropping prefill side alone keeps decode candidate.in_flight booking"
    );
    drop(decode_side);
    assert_eq!(
        stood(engine).0[2],
        vec![0.0],
        "dropping decode side releases decode candidate.in_flight booking"
    );
}

#[tokio::test]
async fn dual_pool_prefill_and_decode_candidate_in_flight_rolls_back_pool_0_when_pool_1_is_full() {
    for (prefill_cap, decode_cap) in [(2, 1), (1, 2)] {
        let spec = pair_spec(json!({
            "prefill": [{ "limit": prefill_cap, "metrics": [{ "name": "candidate.in_flight" }] }],
            "decode": [{ "limit": decode_cap, "metrics": [{ "name": "candidate.in_flight" }] }],
        }));
        let engine = counting_hosted(&spec);
        let sides = one_each_sides(None, false);
        let prefill = Arc::clone(&sides.published[0].workers()[0]);
        let decode = Arc::clone(&sides.published[1].workers()[0]);

        let first = place_pair(engine, &sides, false, None).expect("first pair places");
        assert_eq!(
            stood(engine).0,
            vec![vec![1.0], vec![1.0]],
            "caps=({prefill_cap},{decode_cap}): both pools count 1"
        );
        let Err(Unplaced::Held(ticket)) = place_pair(engine, &sides, false, None) else {
            panic!("caps=({prefill_cap},{decode_cap}): second pair must be held by tighter pool");
        };
        assert_eq!(
            stood(engine).1,
            0,
            "caps=({prefill_cap},{decode_cap}): failed dual-pool book must roll back pool 0 turns_out"
        );

        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        let pair1 = PlacedPair::by_engine(first, Stated::nothing()).expect("pair");
        let (p_worker, p_unsent, _) = pair1.prefill.unsent();
        let mut p_unsent = p_unsent.expect("prefill unsent");
        let p_ahead = p_unsent.ahead(p_worker, None);
        let p_guard = p_unsent.sent(p_ahead);
        let d_guard = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
        drop(pair1.decode);
        assert_eq!((prefill.load(), decode.load()), (1, 1));
        assert_eq!(stood(engine).0, vec![vec![1.0], vec![1.0]]);
        assert!(!woke.0.load(Ordering::SeqCst));

        if prefill_cap < decode_cap {
            drop(d_guard);
            assert!(
                !woke.0.load(Ordering::SeqCst),
                "freeing non-bottleneck decode pool must not wake while prefill is full"
            );
            drop(p_guard);
        } else {
            drop(p_guard);
            assert!(
                !woke.0.load(Ordering::SeqCst),
                "freeing non-bottleneck prefill pool must not wake while decode is full"
            );
            drop(d_guard);
        }
        assert!(
            woke.0.load(Ordering::SeqCst),
            "caps=({prefill_cap},{decode_cap}): freeing bottleneck pool wakes queued pair ticket"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

        let second = place_pair(engine, &sides, false, Some(ticket)).expect("ticket places");
        drop(second);

        let document = engine.in_force();
        let admitted = document.spec.engine().admitted().expect("admission on");
        let room = admitted
            .room(document.spec.engine(), "batch", MODEL, Phase::Prefill)
            .expect("room");
        assert!(
            room.open(),
            "caps=({prefill_cap},{decode_cap}): room reopens"
        );
        assert_eq!(
            (booked(admitted), records(admitted), stood(engine).1),
            (0, 0, 0),
            "caps=({prefill_cap},{decode_cap}): zero leaked bookings or turns"
        );
    }
}

#[tokio::test]
async fn decode_load_max_running_allows_unreported_worker_and_reopens_when_window_rises() {
    let spec = pair_spec(json!({
        "decode": [{
            "limit": "load.max_running",
            "metrics": [{ "name": "candidate.in_flight" }],
        }],
    }));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let decode = Arc::clone(&sides.published[1].workers()[0]);

    let first = place_pair(engine, &sides, false, None).expect("unreported decode never blocks");
    let second = place_pair(engine, &sides, false, None).expect("still unbounded without window");
    drop(second);

    engine.reported(&decode_window_snapshot(&decode, 1), Instant::now());
    let Err(Unplaced::Held(ticket)) = place_pair(engine, &sides, false, None) else {
        panic!("reported max_running=1 must hold second pair while first is in flight");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    engine.reported(&decode_window_snapshot(&decode, 2), Instant::now());
    assert!(
        woke.0.load(Ordering::SeqCst),
        "raising load.max_running from 1 to 2 must reopen decode room and wake queued ticket"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let third = place_pair(engine, &sides, false, Some(ticket)).expect("queued pair now places");
    assert_eq!(stood(engine).0, vec![vec![2.0]]);
    assert!(
        matches!(
            place_pair(engine, &sides, false, None),
            Err(Unplaced::Held(_))
        ),
        "third concurrent pair is held at raised window 2"
    );
    drop((first, third));

    let labelled_sides = one_each_sides(Some(1), false);
    let labelled_engine = counting_hosted(&spec);
    let held_first = place_pair(labelled_engine, &labelled_sides, false, None)
        .expect("registration label running_window=1 admits first pair");
    assert!(
        matches!(
            place_pair(labelled_engine, &labelled_sides, false, None),
            Err(Unplaced::Held(_))
        ),
        "registration label running_window=1 holds second pair before any load report"
    );
    drop(held_first);
}

#[tokio::test]
async fn decode_candidate_in_flight_preempts_unsent_lower_band_pair() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let spec = putting_out(holding(
        presets,
        1,
        json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        8,
    ));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);

    let (low, preempted) =
        engine.preemptible(|| engine.place(&sides.request(false)).map(Placement::kept));
    let low = low.expect("low priority pair places");
    let preempted = preempted.expect("victim is listed");
    let mut evicted = pin!(preempted.preempted());
    let (evicted_woke, evicted_waker) = recording_waker();
    let mut ev_cx = Context::from_waker(&evicted_waker);
    assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

    let high_req = PlaceRequest {
        priority: -5,
        ..sides.request(false)
    };
    let Err(Unplaced::Held(high_ticket)) = engine.place(&high_req) else {
        panic!("high priority arrival waits for evicted low priority pair");
    };
    assert!(
        evicted_woke.0.load(Ordering::SeqCst),
        "low priority unsent pair holding decode candidate.in_flight must be preempted"
    );
    assert!(evicted.as_mut().poll(&mut ev_cx).is_ready());

    let mut high_turn = pin!(engine.turn(high_ticket));
    let (high_woke, high_waker) = recording_waker();
    let mut hi_cx = Context::from_waker(&high_waker);
    assert!(high_turn.as_mut().poll(&mut hi_cx).is_pending());

    drop(low);
    assert!(high_woke.0.load(Ordering::SeqCst));
    assert_eq!(high_turn.as_mut().poll(&mut hi_cx), Poll::Ready(Turn::Now));
    let high = engine
        .place(&PlaceRequest {
            ticket: Some(high_ticket),
            ..high_req
        })
        .expect("high priority pair places after victim drops");
    drop(high);
}

#[tokio::test]
async fn unobservable_decode_worker_wakes_queued_pair_ticket_on_release_and_completion() {
    let spec = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, true);
    let decode = Arc::clone(&sides.published[1].workers()[0]);

    let first = place_pair(engine, &sides, false, None).expect("first places");
    let Err(Unplaced::Held(ticket1)) = place_pair(engine, &sides, false, None) else {
        panic!("second held on unobservable decode worker");
    };
    let mut turn1 = pin!(engine.turn(ticket1));
    let (woke1, waker1) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());

    drop(first);
    assert!(woke1.0.load(Ordering::SeqCst));
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));

    let mut second = place_pair(engine, &sides, false, Some(ticket1)).expect("second places");
    let guard = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    second.sent(Side::Prefill);
    second.sent(Side::Decode);
    assert_eq!((stood(engine).0, decode.load()), (vec![vec![1.0]], 1));

    let Err(Unplaced::Held(ticket2)) = place_pair(engine, &sides, false, None) else {
        panic!("third held while unobservable decode guard is active");
    };
    let mut turn2 = pin!(engine.turn(ticket2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    drop(guard);
    second.ended(Side::Prefill, ok_outcome(Side::Prefill, second.id()));
    second.ended(
        Side::Decode,
        ok_outcome(Side::Decode, second.decode_id().expect("decode id")),
    );
    drop(second);
    assert!(
        woke2.0.load(Ordering::SeqCst),
        "Completed(Decode) on unobservable decode worker must rejudge and wake waiter"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    let third = place_pair(engine, &sides, false, Some(ticket2)).expect("third places");
    drop(third);
}

#[tokio::test]
async fn decode_worker_load_panic_is_contained_and_recovers_on_restate() {
    let spec = pair_spec(json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let decode = Arc::clone(&sides.published[1].workers()[0]);
    let decode_url = decode.url().to_owned();

    let first = place_pair(engine, &sides, false, None).expect("warm membership");
    drop(first);

    let fail = Arc::new(AtomicBool::new(true));
    let fail_hook = Arc::clone(&fail);
    let url_hook = decode_url.clone();
    let _hook = on_worker_load(move |w| {
        assert!(
            !(fail_hook.load(Ordering::SeqCst) && w.url() == url_hook),
            "simulated decode worker load() panic"
        );
    });

    engine.reported(&decode_window_snapshot(&decode, 2), Instant::now());
    let Err(Unplaced::Held(ticket)) = place_pair(engine, &sides, false, None) else {
        panic!("panicking decode load() must read as full and hold arrival");
    };
    assert_eq!(
        stood(engine).1,
        0,
        "no leaked prefill turns on decode panic"
    );

    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    fail.store(false, Ordering::SeqCst);
    engine.reported(&decode_window_snapshot(&decode, 2), Instant::now());
    assert!(
        woke.0.load(Ordering::SeqCst),
        "clearing decode load() panic and restating reopens room and wakes queued ticket"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = place_pair(engine, &sides, false, Some(ticket)).expect("recovered pair places");
    drop(placed);
}

#[tokio::test]
async fn reload_behind_decode_candidate_in_flight_cleans_up_earlier_booking() {
    let gen1 = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    let mut gen2 = pair_spec(json!({
        "decode": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    gen2.generation = 2;

    let engine = counting_hosted(&gen1);
    let sides = one_each_sides(None, false);
    let decode = Arc::clone(&sides.published[1].workers()[0]);

    let mut p1 = place_pair(engine, &sides, false, None).expect("gen1 pair places");
    let gen1_admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("gen1 admitted"),
    );
    assert_eq!(booked(&gen1_admitted), 1);

    engine
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    let guard = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    p1.sent(Side::Prefill);
    p1.sent(Side::Decode);
    assert_eq!(
        booked(&gen1_admitted),
        0,
        "Dispatched(Decode) after reload must clear earlier generation's decode booking"
    );
    drop(guard);
    p1.ended(Side::Prefill, ok_outcome(Side::Prefill, p1.id()));
    p1.ended(
        Side::Decode,
        ok_outcome(Side::Decode, p1.decode_id().expect("decode id")),
    );
    drop(p1);
    assert_eq!(records(&gen1_admitted), 0);
}

#[test]
fn decode_pair_primary_guard_transfers_unsent_unit_atomically_and_guards_cross_worker_mismatch() {
    use crate::engine::framework::admission::{
        booked::{DECODE_IN_FLIGHT, DECODE_POOL},
        Part,
    };

    let spec = pair_spec(json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let prefill = Arc::clone(&sides.published[0].workers()[0]);
    let decode = Arc::clone(&sides.published[1].workers()[0]);

    let warm = place_pair(engine, &sides, false, None).expect("warm membership");
    let prefill_id = warm.id();
    let decode_id = warm.decode_id().expect("decode id");
    drop(warm);

    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    let room = admitted
        .room(document.spec.engine(), "batch", MODEL, Phase::Prefill)
        .expect("room");
    let target = Target {
        id: prefill_id,
        dp_rank: 0,
        pair: Some(Pair {
            decode_id,
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    };

    let key = Key::Lease(9001);
    assert!(admitted.record(
        key,
        &room,
        Part::default(),
        FIRST | DECODE_POOL | DECODE_IN_FLIGHT,
        &target,
    ));
    assert_eq!(admitted.in_flight_of((prefill_id, 0)), vec![1]);
    assert_eq!(admitted.in_flight_of((decode_id, 0)), vec![1]);

    // A mismatched target worker must not consume the booked decode worker's unsent unit.
    let wrong_worker = crate::engine::WorkerId(decode_id.0.wrapping_add(999));
    let ((), state_wrong, _) =
        admitted.pair_primary_guard(Some(key), DECODE_POOL, Some((wrong_worker, 0)), true, || ());
    assert!(state_wrong.is_none());
    assert_eq!(admitted.in_flight_of((decode_id, 0)), vec![1]);

    // Pairing an Ahead guard on pool 1 transfers the decode unsent unit into `decode.load()`
    // atomically, leaving pool 0 untouched.
    let (ahead_guard, state, _) =
        admitted.pair_primary_guard(Some(key), DECODE_POOL, Some((decode_id, 0)), true, || {
            WorkerLoadGuard::with_key(Arc::clone(&decode), None)
        });
    let state = state.expect("ahead state for pool 1");
    assert_eq!(
        (decode.load(), admitted.in_flight_of((decode_id, 0))),
        (1, vec![1])
    );
    assert_eq!(
        (prefill.load(), admitted.in_flight_of((prefill_id, 0))),
        (0, vec![1])
    );

    // Releasing the Ahead guard restores the unsent unit back to pool 1.
    let mut guard_slot = Some(ahead_guard);
    state.release_guard(&mut || {
        drop(guard_slot.take());
    });
    assert_eq!(
        (decode.load(), admitted.in_flight_of((decode_id, 0))),
        (0, vec![1])
    );

    // Taking a non-ahead primary guard consumes the restored unsent unit permanently.
    let (primary_guard, primary_state, _) =
        admitted.pair_primary_guard(Some(key), DECODE_POOL, Some((decode_id, 0)), false, || {
            WorkerLoadGuard::with_key(Arc::clone(&decode), None)
        });
    assert!(primary_state.is_none());
    assert_eq!(
        (decode.load(), admitted.in_flight_of((decode_id, 0))),
        (1, vec![1])
    );

    // Unbooking both pools drops pool 0's unsent unit while pool 1 stays at `decode.load() == 1`.
    admitted.unbook(key, FIRST | DECODE_POOL);
    assert_eq!(admitted.in_flight_of((prefill_id, 0)), vec![0]);
    assert_eq!(admitted.in_flight_of((decode_id, 0)), vec![1]);
    drop(primary_guard);
    assert_eq!(admitted.in_flight_of((decode_id, 0)), vec![0]);
    assert_eq!((booked(admitted), records(admitted)), (0, 0));
}

#[test]
fn dual_pool_put_on_unwind_in_pool_1_rolls_back_pool_0_without_leaking() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::engine::framework::admission::{
        at_the_crossing,
        booked::{tests::worker_on_reader, DECODE_POOL},
        Part, FIRST,
    };

    let mut spec = pair_spec(json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, true);

    let warm = place_pair(engine, &sides, true, None).expect("warm membership");
    let prefill_id = warm.id();
    let decode_id = warm.decode_id().expect("decode id");
    drop(warm);

    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    let room = admitted
        .room(document.spec.engine(), "batch", MODEL, Phase::Prefill)
        .expect("room");
    let pool0_on = worker_on_reader(admitted, 0);
    let pool1_on = worker_on_reader(admitted, 1);
    let target = Target {
        id: prefill_id,
        dp_rank: 0,
        pair: Some(Pair {
            decode_id,
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    };

    at_the_crossing(|| panic!("simulated unwind in pool 1 put"));
    let result = catch_unwind(AssertUnwindSafe(|| {
        admitted.record(
            Key::Lease(9002),
            &room,
            Part::default(),
            FIRST | DECODE_POOL,
            &target,
        );
    }));
    assert!(result.is_err(), "pool 1 put should unwind");
    assert_eq!(
        (pool0_on(), admitted.in_flight_of((prefill_id, 0))),
        (0, vec![0]),
        "pool 0 load.on and unsent_in_flight must roll back when pool 1 unwinds"
    );
    assert_eq!(
        (pool1_on(), admitted.in_flight_of((decode_id, 0))),
        (0, vec![0]),
        "pool 1 load.on and unsent_in_flight must roll back on unwind too"
    );
    assert_eq!((booked(admitted), records(admitted)), (0, 0));
}

#[tokio::test]
async fn decode_ahead_guard_consumes_unsent_reservation_without_double_counting() {
    let spec = pair_spec(json!({
        "decode": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let decode = Arc::clone(&sides.published[1].workers()[0]);

    let p1 = place_pair(engine, &sides, false, None).expect("first pair places");
    let pair1 = PlacedPair::by_engine(p1, Stated::nothing()).expect("first placed pair");
    let d1_ahead = pair1.decode.ahead(None);
    assert_eq!(decode.load(), 1);
    assert_eq!(
        stood(engine).0,
        vec![vec![1.0]],
        "decode ahead guard must consume unsent reservation instead of double-counting"
    );

    let p2 = place_pair(engine, &sides, false, None)
        .expect("second pair places under decode cap 2 while first holds decode ahead guard");
    let pair2 = PlacedPair::by_engine(p2, Stated::nothing()).expect("second placed pair");
    let d2_ahead = pair2.decode.ahead(None);
    assert_eq!(decode.load(), 2);
    assert_eq!(stood(engine).0, vec![vec![2.0]]);

    let Err(Unplaced::Held(t3)) = place_pair(engine, &sides, false, None) else {
        panic!("third pair must wait once two decode ahead guards fill cap 2");
    };
    let mut turn3 = pin!(engine.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    drop(d1_ahead);
    assert_eq!(
        (decode.load(), stood(engine).0),
        (1, vec![vec![2.0]]),
        "dropping unsent decode ahead guard must restore unsent reservation"
    );
    assert!(!woke3.0.load(Ordering::SeqCst));

    let d1_again = pair1.decode.ahead(None);
    let p1_guard = pair1.prefill.guard(None);
    let d1_sent = pair1.decode.sent(d1_again);
    assert_eq!((decode.load(), stood(engine).0), (2, vec![vec![2.0]]));
    assert!(!woke3.0.load(Ordering::SeqCst));

    drop((p1_guard, d1_sent));
    assert!(woke3.0.load(Ordering::SeqCst));
    assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
    let p3 = place_pair(engine, &sides, false, Some(t3)).expect("third pair places after release");
    drop((p3, d2_ahead, pair2));
}

#[tokio::test]
async fn after_prefill_decode_again_retains_in_flight_reservation_until_dispatch_or_release() {
    let mut spec = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);

    let mut p1 = place_pair(engine, &sides, true, None).expect("first pair places");
    p1.sent(Side::Prefill);
    p1.decode_again(&sides.request(true))
        .expect("direct decode_again re-selects decode worker");
    assert_eq!(
        stood(engine).0,
        vec![vec![1.0]],
        "AfterPrefill decode_again must retain decode in_flight reservation before dispatch"
    );
    let Err(Unplaced::Held(t2)) = place_pair(engine, &sides, true, None) else {
        panic!("second pair must wait while first pair holds post-decode_again reservation");
    };
    let mut turn2 = pin!(engine.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    drop(p1);
    assert!(woke2.0.load(Ordering::SeqCst));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    let p2 = place_pair(engine, &sides, true, Some(t2)).expect("second pair places after release");
    drop(p2);

    let two_decode = Sides {
        published: [
            side("prefill", WorkerType::Prefill, 1),
            side("decode", WorkerType::Decode, 2),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
    };
    let mut move_spec = holding(
        PolicySpec::pair_presets("round_robin", "least_load").expect("presets"),
        1,
        json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        8,
    );
    move_spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    for profile in move_spec.profiles.values_mut() {
        profile.filter = vec!["healthy".into(), "has-capacity".into()];
    }
    let engine2 = counting_hosted(&move_spec);
    let workers = two_decode.published[1].workers();
    let mut m1 = place_pair(engine2, &two_decode, true, None).expect("m1 places");
    let first_idx = usize::from(m1.decode_id() != Some(worker_id(workers[0].as_ref())));
    let other_idx = 1 - first_idx;
    let (first, other) = (
        Arc::clone(&workers[first_idx]),
        Arc::clone(&workers[other_idx]),
    );
    m1.sent(Side::Prefill);
    let busy = (
        WorkerLoadGuard::with_key(Arc::clone(&first), None),
        WorkerLoadGuard::with_key(Arc::clone(&first), None),
    );
    m1.decode_again(&two_decode.request(true))
        .expect("decode_again moves m1 to other decode worker");
    drop(busy);
    assert_eq!(m1.decode_id(), Some(worker_id(other.as_ref())));
    let mut expected = vec![0.0, 0.0];
    expected[other_idx] = 1.0;
    assert_eq!(
        stood(engine2).0,
        vec![expected],
        "moving decode worker on decode_again must free first worker and reserve new one"
    );
    let m2 = place_pair(engine2, &two_decode, true, None).expect("m2 takes freed worker");
    assert_eq!(m2.decode_id(), Some(worker_id(first.as_ref())));
    assert!(
        matches!(
            place_pair(engine2, &two_decode, true, None),
            Err(Unplaced::Held(_))
        ),
        "both original and moved decode workers must now be full"
    );
    drop((m1, m2));

    let engine3 = counting_hosted(&move_spec);
    let p_move = place_pair(engine3, &two_decode, true, None).expect("placed move starts");
    let move_first_idx = usize::from(p_move.decode_id() != Some(worker_id(workers[0].as_ref())));
    let move_other_idx = 1 - move_first_idx;
    let (m_first, m_other) = (
        Arc::clone(&workers[move_first_idx]),
        Arc::clone(&workers[move_other_idx]),
    );
    let pair_move = PlacedPair::by_engine(p_move, Stated::nothing()).expect("placed pair");
    let d_ahead = pair_move.decode.ahead(None);
    let p_guard = pair_move.prefill.guard(None);
    let busy2 = WorkerLoadGuard::with_key(Arc::clone(&m_first), None);
    let (moved, d_moved) = pair_move.decode.decode_again(d_ahead, |side, _, _| {
        side.decode_again(&two_decode.request(true)).ok()
    });
    drop(busy2);
    let moved = moved.expect("decode_again moves Placed to other decode worker");
    assert_eq!((m_first.load(), m_other.load()), (0, 1));
    let mut expected_moved = vec![0.0, 0.0];
    expected_moved[move_other_idx] = 1.0;
    assert_eq!(
        stood(engine3).0,
        vec![expected_moved],
        "Placed::decode_again guard migration must not double-count destination worker"
    );
    let d_sent = moved.sent(d_moved);
    drop((p_guard, d_sent));
}

#[tokio::test]
async fn dispatched_decode_filling_decode_only_in_flight_limit_is_preempted_by_higher_priority() {
    for republish in [None, Some(false), Some(true)] {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let spec = putting_out(holding(
            presets,
            1,
            json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            8,
        ));
        let engine = counting_hosted(&spec);
        let prefills = side("prefill", WorkerType::Prefill, 1);
        let decode = ready_decode("grpc://decode-0:9000");
        let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let mut sides = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&decodes)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };

        let (low, preempted) =
            engine.preemptible(|| engine.place(&sides.request(false)).map(Placement::kept));
        let low = low.expect("low priority pair places");
        let preempted = preempted.expect("victim is listed");
        let pair = PlacedPair::by_engine(low, Stated::nothing()).expect("placed pair");
        let p_guard = pair.prefill.guard(None);
        let d_guard = pair.decode.guard(None);
        let d_replica = RequestEnd::kept_by_replica_of(&d_guard);

        if let Some(fresh_slice) = republish {
            drop(sides);
            engine.sweep(Instant::now());
            let next_decodes = if fresh_slice {
                Arc::from([Arc::clone(&decode)])
            } else {
                Arc::clone(&decodes)
            };
            sides = Sides {
                published: [Arc::clone(&prefills), next_decodes].map(PublishedList::new),
                classes: PartnerClasses::number(1, [&[0_u32][..]]),
            };
        }

        let mut evicted = pin!(preempted.preempted());
        let (evicted_woke, evicted_waker) = recording_waker();
        let mut ev_cx = Context::from_waker(&evicted_waker);
        assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

        let high_req = PlaceRequest {
            priority: -5,
            ..sides.request(false)
        };
        let Err(Unplaced::Held(high_ticket)) = engine.place(&high_req) else {
            panic!(
                "republish={republish:?}: high priority arrival waits for evicted dispatched decode"
            );
        };
        assert!(
            evicted_woke.0.load(Ordering::SeqCst),
            "republish={republish:?}: dispatched decode filling decode-only candidate.in_flight limit must be preempted"
        );
        assert!(evicted.as_mut().poll(&mut ev_cx).is_ready());

        let mut high_turn = pin!(engine.turn(high_ticket));
        let (high_woke, high_waker) = recording_waker();
        let mut hi_cx = Context::from_waker(&high_waker);
        assert!(high_turn.as_mut().poll(&mut hi_cx).is_pending());

        drop((p_guard, d_guard));
        assert!(
            !high_woke.0.load(Ordering::SeqCst),
            "republish={republish:?}: room must wait until replica decode guard also drops"
        );
        drop(d_replica);
        assert!(high_woke.0.load(Ordering::SeqCst));
        assert_eq!(high_turn.as_mut().poll(&mut hi_cx), Poll::Ready(Turn::Now));
        let high = engine
            .place(&PlaceRequest {
                ticket: Some(high_ticket),
                ..high_req
            })
            .expect("high priority pair places after decode guards drop");
        drop(high);
    }
}

#[tokio::test]
async fn reload_from_decode_in_flight_to_sent_requests_clears_earlier_booking() {
    let gen1 = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    let mut gen2 = pair_spec(json!({
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    }));
    gen2.generation = 2;

    let engine = counting_hosted(&gen1);
    let sides = one_each_sides(None, false);

    let mut p1 = place_pair(engine, &sides, false, None).expect("gen1 pair 1 places");
    let gen1_admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("gen1 admitted"),
    );
    assert_eq!(booked(&gen1_admitted), 1);

    engine
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    p1.sent(Side::Prefill);
    p1.sent(Side::Decode);
    assert_eq!(
        booked(&gen1_admitted),
        0,
        "Dispatched(Decode) after reload to sent.requests must clear gen1 decode booking"
    );
    p1.ended(Side::Prefill, ok_outcome(Side::Prefill, p1.id()));
    p1.ended(
        Side::Decode,
        ok_outcome(Side::Decode, p1.decode_id().expect("decode id")),
    );
    drop(p1);
    assert_eq!(records(&gen1_admitted), 0);

    let engine2 = counting_hosted(&gen1);
    let mut p2 = place_pair(engine2, &sides, false, None).expect("gen1 pair 2 places");
    let gen1_admitted2 = Arc::clone(
        engine2
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("gen1 admitted"),
    );
    assert_eq!(booked(&gen1_admitted2), 1);
    engine2
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    p2.ended(Side::Prefill, ok_outcome(Side::Prefill, p2.id()));
    p2.ended(
        Side::Decode,
        ok_outcome(Side::Decode, p2.decode_id().expect("decode id")),
    );
    drop(p2);
    assert_eq!(
        booked(&gen1_admitted2),
        0,
        "Completed(Decode) after reload to sent.requests must clear gen1 decode booking"
    );
    assert_eq!(records(&gen1_admitted2), 0);
}

#[tokio::test]
async fn unobservable_decode_worker_does_not_scan_on_placement_and_wakes_on_sweep() {
    let spec = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, true);
    let decode = Arc::clone(&sides.published[1].workers()[0]);

    drop(place_pair(engine, &sides, false, None).expect("warm membership"));

    let scanned = Arc::new(AtomicBool::new(false));
    let scanned_hook = Arc::clone(&scanned);
    at_the_unobservable_recheck(move |_| {
        scanned_hook.store(true, Ordering::SeqCst);
    });
    let p1 = place_pair(engine, &sides, false, None).expect("p1 places");
    assert!(
        !scanned.load(Ordering::SeqCst),
        "decode worker without runtime observer must not trigger O(n) recheck scan on placement"
    );
    let pair1 = PlacedPair::by_engine(p1, Stated::nothing()).expect("placed pair");
    let p1_guard = pair1.prefill.guard(None);
    let d1_guard = pair1.decode.guard(None);
    let Err(Unplaced::Held(t1)) = place_pair(engine, &sides, false, None) else {
        panic!("second pair must wait while decode guard is held");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let (woke1, waker1) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    drop((p1_guard, d1_guard));
    assert!(woke1.0.load(Ordering::SeqCst));
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    drop(place_pair(engine, &sides, false, Some(t1)).expect("t1 places after guard drop"));

    let external = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    engine.sweep(Instant::now());
    let Err(Unplaced::Held(t2)) = place_pair(engine, &sides, false, None) else {
        panic!("arrival must wait while external guard fills unobservable decode worker");
    };
    let mut turn2 = pin!(engine.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    drop(external);
    engine.sweep(Instant::now());
    assert!(
        woke2.0.load(Ordering::SeqCst),
        "off-path sweep must refresh unobservable decode worker and wake waiter"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    drop(place_pair(engine, &sides, false, Some(t2)).expect("t2 places after sweep"));
}

#[tokio::test]
async fn after_prefill_decode_again_discounts_own_guard_for_request_verdicts() {
    let mut spec = pair_spec(json!({
        "decode": [{
            "limit": 1000,
            "metrics": [
                { "name": "candidate.in_flight", "multiplier": 100.0 },
                { "name": "request.max_output_tokens", "multiplier": 1.0 },
            ],
        }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let decode = Arc::clone(&sides.published[1].workers()[0]);
    let req = |counted: bool| PlaceRequest {
        max_output_tokens: 950,
        counted_on_decode: counted,
        ..sides.request(true)
    };

    let first = engine.place(&req(false)).expect("first pair places");
    let pair = PlacedPair::by_engine(first, Stated::nothing()).expect("placed pair");
    let d_ahead = pair.decode.ahead(None);
    let p_guard = pair.prefill.guard(None);
    assert_eq!((decode.load(), stood(engine).0), (1, vec![vec![100.0]]));

    let mut again_result = None;
    let (moved, d_ahead) = pair.decode.decode_again(d_ahead, |side, _, _| {
        let res = side.decode_again(&req(true));
        let worker = res.as_ref().ok().cloned();
        again_result = Some(res);
        worker
    });
    assert!(moved.is_none(), "idle original decoder stays selected");
    let chosen = again_result
        .expect("decode_again ran")
        .expect("AfterPrefill must discount caller's own ahead guard for RequestVerdicts");
    assert_eq!(worker_id(chosen.as_ref()), worker_id(decode.as_ref()));
    assert_eq!(
        (decode.load(), stood(engine).0),
        (1, vec![vec![100.0]]),
        "discounting caller's own guard must not mutate shared load"
    );
    drop((p_guard, d_ahead, pair));

    let second = engine.place(&req(false)).expect("second pair places");
    let pair2 = PlacedPair::by_engine(second, Stated::nothing()).expect("second placed pair");
    let d2_ahead = pair2.decode.ahead(None);
    let p2_guard = pair2.prefill.guard(None);
    let other = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    let mut busy_result = None;
    let (_, d2_ahead) = pair2.decode.decode_again(d2_ahead, |side, _, _| {
        let res = side.decode_again(&req(true));
        let worker = res.as_ref().ok().cloned();
        busy_result = Some(res);
        worker
    });
    assert!(
        matches!(busy_result, Some(Err(Unplaced::Shed { .. }))),
        "an additional in-flight request must still fail the 1000-token capacity verdict"
    );
    drop((other, p2_guard, d2_ahead, pair2));

    let mut direct = engine.place(&req(false)).expect("direct pair places");
    direct.sent(Side::Prefill);
    direct
        .decode_again(&req(false))
        .expect("direct Placement::decode_again must discount its own unsent decode booking");
    drop(direct);

    let mut plain_spec = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    plain_spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    plain_spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let plain_engine = counting_hosted(&plain_spec);
    let p_plain = plain_engine
        .place(&sides.request(true))
        .expect("plain pair places");
    let plain_pair = PlacedPair::by_engine(p_plain, Stated::nothing()).expect("plain placed pair");
    let dp_ahead = plain_pair.decode.ahead(None);
    let pp_guard = plain_pair.prefill.guard(None);
    let mut plain_result = None;
    let (_, dp_ahead) = plain_pair.decode.decode_again(dp_ahead, |side, _, _| {
        let mut r = sides.request(true);
        r.counted_on_decode = true;
        let res = side.decode_again(&r);
        let worker = res.as_ref().ok().cloned();
        plain_result = Some(res);
        worker
    });
    assert!(
        plain_result.expect("plain decode_again ran").is_ok(),
        "plain candidate.in_flight limit=1 must also discount caller's own ahead guard"
    );
    drop((pp_guard, dp_ahead, plain_pair));
}

#[tokio::test]
async fn unobservable_decode_publish_request_room_panic_closes_enforced_queue() {
    let mut spec = pair_spec(json!({
        "decode": [{
            "limit": 1000,
            "metrics": [
                { "name": "candidate.in_flight", "multiplier": 100.0 },
                { "name": "request.max_output_tokens", "multiplier": 1.0 },
            ],
        }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, true);
    let decode = Arc::clone(&sides.published[1].workers()[0]);
    let decode_url = decode.url().to_owned();
    let req = |ticket: Option<Ticket>| PlaceRequest {
        max_output_tokens: 100,
        ticket,
        ..sides.request(true)
    };

    drop(engine.place(&req(None)).expect("warm membership"));

    let fail = Arc::new(AtomicBool::new(true));
    let reads = Arc::new(AtomicUsize::new(0));
    let fail_hook = Arc::clone(&fail);
    let reads_hook = Arc::clone(&reads);
    let url_hook = decode_url.clone();
    let _hook = on_worker_load(move |w| {
        if w.url() == url_hook && fail_hook.load(Ordering::SeqCst) {
            let n = reads_hook.fetch_add(1, Ordering::SeqCst);
            assert!(
                n == 0,
                "simulated panic on publish_request_room load() read"
            );
        }
    });

    let p1 = engine.place(&req(None)).expect("first arrival places");
    assert_eq!(
        reads.load(Ordering::SeqCst),
        2,
        "threshold read must succeed and publish_request_room read must panic"
    );
    let Err(Unplaced::Held(ticket)) = engine.place(&req(None)) else {
        panic!("panic latched in publish_request_room must close unobservable decode queue");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    fail.store(false, Ordering::SeqCst);
    engine.sweep(Instant::now());
    assert!(
        woke.0.load(Ordering::SeqCst),
        "restate after clearing panic must reopen decode queue and wake waiter"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let p2 = engine
        .place(&req(Some(ticket)))
        .expect("recovered pair places");
    drop((p1, p2));

    struct Reenter(&'static InProcess, Arc<AtomicBool>);
    impl Drop for Reenter {
        fn drop(&mut self) {
            self.0.sweep(Instant::now());
            self.1.store(true, Ordering::SeqCst);
        }
    }

    let engine2 = counting_hosted(&spec);
    let sides2 = one_each_sides(None, true);
    let url2 = sides2.published[1].workers()[0].url().to_owned();
    let req2 = || PlaceRequest {
        max_output_tokens: 100,
        ..sides2.request(true)
    };
    drop(engine2.place(&req2()).expect("warm membership 2"));

    let reads2 = Arc::new(AtomicUsize::new(0));
    let reentered = Arc::new(AtomicBool::new(false));
    let reads2_hook = Arc::clone(&reads2);
    let reentered_hook = Arc::clone(&reentered);
    let _hook2 = on_worker_load(move |w| {
        if w.url() == url2 {
            let n = reads2_hook.fetch_add(1, Ordering::SeqCst);
            if n == 1 {
                std::panic::panic_any(Reenter(engine2, Arc::clone(&reentered_hook)));
            }
            assert!(n == 0, "keep decode panicked during reentrant sweep");
        }
    });

    let p3 = engine2.place(&req2()).expect("reentrant panic case places");
    assert!(
        reentered.load(Ordering::SeqCst),
        "panic payload must drop after room_lock is released without deadlock"
    );
    assert!(
        matches!(engine2.place(&req2()), Err(Unplaced::Held(_))),
        "reentrant panic payload must still leave unobservable decode queue closed"
    );
    drop(p3);
}

fn ready_decode(url: &str) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::from_spec(WorkerSpec {
        worker_type: WorkerType::Decode,
        ..WorkerSpec::new(url.to_owned())
    })
    .connection_mode(ConnectionMode::Grpc)
    .model(ModelCard::new(MODEL))
    .health_config(no_health_check())
    .build();
    built.set_status(WorkerStatus::Ready);
    Arc::new(built)
}

fn place_taking_alternate(
    engine: &'static InProcess,
    sides: &Sides,
    decode_a: &Arc<dyn Worker>,
    decode_b: &Arc<dyn Worker>,
) -> (Placement<'static>, Arc<dyn Worker>, Arc<dyn Worker>) {
    let url_a = decode_a.url().to_owned();
    let url_b = decode_b.url().to_owned();
    let seen_a = AtomicBool::new(false);
    let seen_b = AtomicBool::new(false);
    let rejected_first = AtomicBool::new(false);
    let reject_target_zero = |w: &dyn Worker| {
        let url = w.url();
        let seen = if url == url_a {
            seen_a.swap(true, Ordering::SeqCst)
        } else if url == url_b {
            seen_b.swap(true, Ordering::SeqCst)
        } else {
            return true;
        };
        if !seen {
            return true;
        }
        rejected_first.swap(true, Ordering::SeqCst)
    };
    let req = PlaceRequest {
        admits: Some(&reject_target_zero),
        ..sides.request(true)
    };
    let placed = engine.place(&req).expect("takes alternate decode").kept();
    if placed.decode_id() == Some(worker_id(decode_b.as_ref())) {
        (placed, Arc::clone(decode_a), Arc::clone(decode_b))
    } else {
        (placed, Arc::clone(decode_b), Arc::clone(decode_a))
    }
}

#[tokio::test]
async fn decode_again_discounts_only_booked_or_live_ahead_member() {
    let mut spec = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decode_a = ready_decode("grpc://decode-0:9000");
    let decode_b = ready_decode("grpc://decode-1:9001");
    let sides = Sides {
        published: [
            Arc::clone(&prefills),
            Arc::from([Arc::clone(&decode_a), Arc::clone(&decode_b)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
    };

    let (mut direct, booked_d, taken_d) =
        place_taking_alternate(engine, &sides, &decode_a, &decode_b);
    assert_eq!(
        direct.decode_id(),
        Some(worker_id(taken_d.as_ref())),
        "walk must have selected alternate decode while target 0 booked the other"
    );
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert_eq!(
        admitted.in_flight_of((worker_id(booked_d.as_ref()), 0)),
        vec![1],
        "booking must remain on target 0 decode"
    );
    assert_eq!(
        admitted.in_flight_of((worker_id(taken_d.as_ref()), 0)),
        vec![0],
        "alternate decode must hold no unsent booking unit"
    );
    let other_taken = WorkerLoadGuard::with_key(Arc::clone(&taken_d), None);
    let other_booked = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    direct.sent(Side::Prefill);
    let again = direct.decode_again(&sides.request(true));
    assert!(
        matches!(
            again,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "direct decode_again must not discount alternate decode's unrelated guard: {again:?}"
    );
    drop((other_booked, other_taken, direct));

    let engine_to_booked = counting_hosted(&spec);
    let (mut direct_to_booked, booked_d2, taken_d2) =
        place_taking_alternate(engine_to_booked, &sides, &decode_a, &decode_b);
    assert_eq!(
        direct_to_booked.decode_id(),
        Some(worker_id(taken_d2.as_ref()))
    );
    let other_taken2 = WorkerLoadGuard::with_key(Arc::clone(&taken_d2), None);
    direct_to_booked.sent(Side::Prefill);
    direct_to_booked
        .decode_again(&sides.request(true))
        .expect("booked target-0 decode must still be discounted");
    assert_eq!(
        direct_to_booked.decode_id(),
        Some(worker_id(booked_d2.as_ref()))
    );
    drop((other_taken2, direct_to_booked));

    let engine_alt_ahead = counting_hosted(&spec);
    let (alt_with_ahead, booked_d3, taken_d3) =
        place_taking_alternate(engine_alt_ahead, &sides, &decode_a, &decode_b);
    assert_eq!(
        alt_with_ahead.decode_id(),
        Some(worker_id(taken_d3.as_ref()))
    );
    let pair_alt = PlacedPair::by_engine(alt_with_ahead, Stated::nothing()).expect("placed pair");
    let d_alt = pair_alt.decode.ahead(None);
    let p_alt = pair_alt.prefill.guard(None);
    let other_booked3 = WorkerLoadGuard::with_key(Arc::clone(&booked_d3), None);
    let mut alt_res = None;
    let (_, d_alt) = pair_alt.decode.decode_again(d_alt, |s, _, _| {
        let mut r = sides.request(true);
        r.counted_on_decode = true;
        let res = s.decode_again(&r);
        let worker = res.as_ref().ok().cloned();
        alt_res = Some(res);
        worker
    });
    let chosen_alt = alt_res
        .expect("alt decode_again ran")
        .expect("live ahead guard on alternate decode must discount it separately");
    assert_eq!(worker_id(chosen_alt.as_ref()), worker_id(taken_d3.as_ref()));
    drop((other_booked3, p_alt, d_alt, pair_alt));

    let engine_rep = counting_hosted(&spec);
    let prefill_rep = side("prefill", WorkerType::Prefill, 1);
    let decode_old = ready_decode("grpc://decode-0:9000");
    let sides_old = Sides {
        published: [
            Arc::clone(&prefill_rep),
            Arc::from([Arc::clone(&decode_old)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let mut direct_rep = engine_rep
        .place(&sides_old.request(true))
        .expect("places on original decode");
    direct_rep.sent(Side::Prefill);

    let decode_new = ready_decode("grpc://decode-0:9000");
    let sides_new = Sides {
        published: [
            Arc::clone(&prefill_rep),
            Arc::from([Arc::clone(&decode_new)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let other_new = WorkerLoadGuard::with_key(Arc::clone(&decode_new), None);
    let rep_again = direct_rep.decode_again(&sides_new.request(true));
    assert!(
        matches!(
            rep_again,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "same-address replacement must not inherit retired booking discount: {rep_again:?}"
    );
    drop((other_new, direct_rep));

    let engine_rep_ahead = counting_hosted(&spec);
    let prefill_rep2 = side("prefill", WorkerType::Prefill, 1);
    let decode_old2 = ready_decode("grpc://decode-0:9000");
    let sides_old2 = Sides {
        published: [
            Arc::clone(&prefill_rep2),
            Arc::from([Arc::clone(&decode_old2)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let first_rep2 = engine_rep_ahead
        .place(&sides_old2.request(true))
        .expect("places on original decode for ahead");
    let pair_rep2 = PlacedPair::by_engine(first_rep2, Stated::nothing()).expect("placed pair");
    let d_old2 = pair_rep2.decode.ahead(None);
    let p_old2 = pair_rep2.prefill.guard(None);

    let decode_new2 = ready_decode("grpc://decode-0:9000");
    let sides_new2 = Sides {
        published: [
            Arc::clone(&prefill_rep2),
            Arc::from([Arc::clone(&decode_new2)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let other_new2 = WorkerLoadGuard::with_key(Arc::clone(&decode_new2), None);
    let mut rep_ahead_res = None;
    let (_, d_old2) = pair_rep2.decode.decode_again(d_old2, |s, _, _| {
        let mut r = sides_new2.request(true);
        r.counted_on_decode = true;
        let res = s.decode_again(&r);
        let worker = res.as_ref().ok().cloned();
        rep_ahead_res = Some(res);
        worker
    });
    assert!(
        matches!(
            rep_ahead_res,
            Some(Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            }))
        ),
        "same-address replacement must not inherit retired ahead guard discount: {rep_ahead_res:?}"
    );
    drop((other_new2, p_old2, d_old2, pair_rep2));
}

#[tokio::test]
async fn decode_again_discounted_verdict_honors_reopen_at_percent() {
    let mut spec = pair_spec(json!({
        "decode": [{
            "limit": 4,
            "reopen_at_percent": 25,
            "metrics": [{ "name": "candidate.in_flight" }],
        }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let decode = Arc::clone(&sides.published[1].workers()[0]);

    let first = engine.place(&sides.request(true)).expect("first places");
    let pair = PlacedPair::by_engine(first, Stated::nothing()).expect("placed pair");
    let d_ahead = pair.decode.ahead(None);
    let p_guard = pair.prefill.guard(None);

    let mut others: Vec<_> = (0..4)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&decode), None))
        .collect();
    others.truncate(2);

    let mut band_res = None;
    let (_, d_ahead) = pair.decode.decode_again(d_ahead, |s, _, _| {
        let mut r = sides.request(true);
        r.counted_on_decode = true;
        let res = s.decode_again(&r);
        let worker = res.as_ref().ok().cloned();
        band_res = Some(res);
        worker
    });
    assert!(
        matches!(
            band_res,
            Some(Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            }))
        ),
        "discounted load 2 inside hysteresis band (reopen 1, limit 4) must stay overloaded: {band_res:?}"
    );

    others.truncate(1);
    let mut reopened_res = None;
    let (_, d_ahead) = pair.decode.decode_again(d_ahead, |s, _, _| {
        let mut r = sides.request(true);
        r.counted_on_decode = true;
        let res = s.decode_again(&r);
        let worker = res.as_ref().ok().cloned();
        reopened_res = Some(res);
        worker
    });
    assert!(
        reopened_res.expect("reopened decode_again ran").is_ok(),
        "discounted load 1 at reopen_at_percent=25 mark must reopen"
    );
    drop((others, p_guard, d_ahead, pair));

    let mut direct = engine.place(&sides.request(true)).expect("direct places");
    let mut others2: Vec<_> = (0..4)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&decode), None))
        .collect();
    others2.truncate(2);
    direct.sent(Side::Prefill);
    let direct_band = direct.decode_again(&sides.request(true));
    assert!(
        matches!(
            direct_band,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "booking-only decode_again inside hysteresis band must stay overloaded: {direct_band:?}"
    );
    others2.truncate(1);
    direct
        .decode_again(&sides.request(true))
        .expect("booking-only decode_again at reopen mark must succeed");
    drop((others2, direct));
}

#[tokio::test]
async fn decode_again_discounted_verdict_coherent_across_concurrent_sweep() {
    let mut spec = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let mut direct = engine.place(&sides.request(true)).expect("first places");
    direct.sent(Side::Prefill);

    let in_restate = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let in_restate_bg = Arc::clone(&in_restate);
    let started_bg = Arc::clone(&started);
    let done_bg = Arc::clone(&done);

    let sweeper = thread::spawn(move || {
        on_set_step(move || {
            in_restate_bg.store(true, Ordering::SeqCst);
            while !started_bg.load(Ordering::SeqCst) {
                thread::yield_now();
            }
            let deadline = Instant::now() + Duration::from_millis(50);
            while !done_bg.load(Ordering::SeqCst) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
        });
        engine.sweep(Instant::now());
        clear_set_step();
    });

    while !in_restate.load(Ordering::SeqCst) {
        thread::yield_now();
    }
    started.store(true, Ordering::SeqCst);
    let again = direct.decode_again(&sides.request(true));
    done.store(true, Ordering::SeqCst);
    sweeper.join().expect("sweeper finished");

    again.expect("concurrent sweep must not veto caller's own sole decode reservation");
    drop(direct);

    let mut sized_spec = pair_spec(json!({
        "decode": [{
            "limit": 1000,
            "metrics": [
                { "name": "candidate.in_flight", "multiplier": 100.0 },
                { "name": "request.max_output_tokens", "multiplier": 1.0 },
            ],
        }],
    }));
    sized_spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    sized_spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let sized_engine = counting_hosted(&sized_spec);
    let sized_sides = one_each_sides(None, false);
    let sized_req = || PlaceRequest {
        max_output_tokens: 950,
        ..sized_sides.request(true)
    };
    let mut direct_sized = sized_engine
        .place(&sized_req())
        .expect("sized first places");
    direct_sized.sent(Side::Prefill);

    let in_restate2 = Arc::new(AtomicBool::new(false));
    let started2 = Arc::new(AtomicBool::new(false));
    let done2 = Arc::new(AtomicBool::new(false));
    let in_restate2_bg = Arc::clone(&in_restate2);
    let started2_bg = Arc::clone(&started2);
    let done2_bg = Arc::clone(&done2);

    let sweeper2 = thread::spawn(move || {
        on_set_step(move || {
            in_restate2_bg.store(true, Ordering::SeqCst);
            while !started2_bg.load(Ordering::SeqCst) {
                thread::yield_now();
            }
            let deadline = Instant::now() + Duration::from_millis(50);
            while !done2_bg.load(Ordering::SeqCst) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
        });
        sized_engine.sweep(Instant::now());
        clear_set_step();
    });

    while !in_restate2.load(Ordering::SeqCst) {
        thread::yield_now();
    }
    started2.store(true, Ordering::SeqCst);
    let again_sized = direct_sized.decode_again(&sized_req());
    done2.store(true, Ordering::SeqCst);
    sweeper2.join().expect("sized sweeper finished");

    again_sized.expect("concurrent sweep must not veto sized RequestVerdicts on sole reservation");
    drop(direct_sized);
}

#[tokio::test]
async fn decode_again_renewed_load_panic_closes_shared_admission() {
    let mut spec = pair_spec(json!({
        "decode": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);
    let decode_url = sides.published[1].workers()[0].url().to_owned();

    let mut direct = engine.place(&sides.request(true)).expect("first places");
    direct.sent(Side::Prefill);

    let fail = Arc::new(AtomicBool::new(true));
    let fail_hook = Arc::clone(&fail);
    let url_hook = decode_url.clone();
    let _hook = on_worker_load(move |w| {
        if w.url() == url_hook {
            assert!(
                !fail_hook.load(Ordering::SeqCst),
                "simulated decode load() panic"
            );
        }
    });

    engine.sweep(Instant::now());

    let fail_step = Arc::clone(&fail);
    at_the_discounted_read(move || {
        fail_step.store(false, Ordering::SeqCst);
        engine.sweep(Instant::now());
        fail_step.store(true, Ordering::SeqCst);
    });

    let again = direct.decode_again(&sides.request(true));
    assert!(
        matches!(
            again,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "renewed panic during discounted read must veto decode_again: {again:?}"
    );

    let next = engine.place(&sides.request(true));
    let Err(Unplaced::Held(ticket)) = next else {
        panic!("renewed load() panic in discounted read must close shared admission: {next:?}");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    fail.store(false, Ordering::SeqCst);
    engine.sweep(Instant::now());
    assert!(woke.0.load(Ordering::SeqCst), "recovery sweep wakes waiter");
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let recovered = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("recovered arrival places");
    drop((recovered, direct));
}

#[test]
fn booking_only_decode_again_reuses_kept_decode_rows() {
    let mut spec = pair_spec(json!({
        "decode": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let sides = one_each_sides(None, false);

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let _ = take_decode_kept_copies();
                let mut direct = engine.place(&sides.request(true)).expect("first places");
                assert_eq!(
                    take_decode_kept_copies(),
                    1,
                    "first decision copies decode rows into fresh thread buffer"
                );

                direct.sent(Side::Prefill);
                direct
                    .decode_again(&sides.request(true))
                    .expect("booking-only decode_again succeeds");
                assert_eq!(
                    take_decode_kept_copies(),
                    0,
                    "booking-only decode_again must reuse standing decode rows without copying"
                );

                let second = engine.place(&sides.request(true)).expect("second places");
                assert_eq!(
                    take_decode_kept_copies(),
                    0,
                    "booking-only decode_again must preserve kept.stands for subsequent decisions"
                );

                let pair = PlacedPair::by_engine(second, Stated::nothing()).expect("placed pair");
                let d_ahead = pair.decode.ahead(None);
                let p_guard = pair.prefill.guard(None);
                let _ = take_decode_kept_copies();
                let (_, d_ahead) = pair.decode.decode_again(d_ahead, |s, _, _| {
                    let mut r = sides.request(true);
                    r.counted_on_decode = true;
                    s.decode_again(&r).ok()
                });
                assert_eq!(
                    take_decode_kept_copies(),
                    1,
                    "counted_on_decode decode_again must copy rows before mutating in_flight"
                );
                drop((p_guard, d_ahead, pair, direct));
            })
            .join()
            .expect("worker thread completed");
    });
}

#[test]
fn decode_again_discounted_read_sees_alternate_send_before_guard_drop() {
    let mut spec = pair_spec(json!({
        "decode": [{
            "limit": 2,
            "metrics": [
                { "name": "sent.requests" },
                { "name": "candidate.in_flight" },
            ],
        }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decode_a = ready_decode("grpc://decode-0:9000");
    let decode_b = ready_decode("grpc://decode-1:9001");
    let sides = Sides {
        published: [
            Arc::clone(&prefills),
            Arc::from([Arc::clone(&decode_a), Arc::clone(&decode_b)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
    };

    let (mut alt, booked_d, taken_d) = place_taking_alternate(engine, &sides, &decode_a, &decode_b);
    alt.sent(Side::Prefill);
    let mut direct = engine
        .place(&sides.request(true))
        .expect("caller books the alternate decoder");
    assert_eq!(direct.decode_id(), Some(worker_id(taken_d.as_ref())));

    let fill_b1 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    let fill_b2 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    let alt_guard = WorkerLoadGuard::with_key(Arc::clone(&taken_d), None);
    direct.sent(Side::Prefill);

    let fired = Arc::new(AtomicBool::new(false));
    let fired_hook = Arc::clone(&fired);
    let target_url = taken_d.url().to_owned();
    let pending = Rc::new(RefCell::new(Some((alt, alt_guard))));
    let settled = Rc::new(RefCell::new(None));
    let pending_hook = Rc::clone(&pending);
    let settled_hook = Rc::clone(&settled);
    let _hook = on_worker_load(move |w| {
        if w.url() == target_url && !fired_hook.swap(true, Ordering::SeqCst) {
            let taken = pending_hook.borrow_mut().take();
            if let Some((mut alt, alt_guard)) = taken {
                alt.sent(Side::Decode);
                drop(alt_guard);
                *settled_hook.borrow_mut() = Some(alt);
            }
        }
    });

    let again = direct.decode_again(&sides.request(true));
    assert!(
        fired.load(Ordering::SeqCst),
        "discounted worker load hook must run during decode_again"
    );
    assert!(
        settled.borrow().is_some(),
        "interleaving hook must complete dispatch and guard drop without panicking"
    );
    assert!(
        matches!(
            again,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "alternate dispatch+guard-drop (1+1 -> 2+1 -> 2+0) must not misread as 1+0: {again:?}"
    );
    drop(_hook);
    drop((settled, pending, fill_b1, fill_b2, direct));
}

#[test]
fn decode_again_discounted_read_sees_guard_start_before_send_end() {
    let mut spec = pair_spec(json!({
        "decode": [{
            "limit": 2,
            "metrics": [
                { "name": "sent.requests" },
                { "name": "candidate.in_flight" },
            ],
        }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decode_a = ready_decode("grpc://decode-0:9000");
    let decode_b = ready_decode("grpc://decode-1:9001");
    let sides = Sides {
        published: [
            Arc::clone(&prefills),
            Arc::from([Arc::clone(&decode_a), Arc::clone(&decode_b)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
    };

    let (mut alt, booked_d, taken_d) = place_taking_alternate(engine, &sides, &decode_a, &decode_b);
    alt.sent(Side::Prefill);
    alt.sent(Side::Decode);

    let mut direct = engine
        .place(&sides.request(true))
        .expect("caller books the alternate decoder");
    assert_eq!(direct.decode_id(), Some(worker_id(taken_d.as_ref())));

    let fill_b1 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    let fill_b2 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    direct.sent(Side::Prefill);

    let target = Arc::clone(&taken_d);
    let target_id = worker_id(taken_d.as_ref());
    let held_guard = Rc::new(RefCell::new(None));
    let held_guard_hook = Rc::clone(&held_guard);
    at_the_in_flight_read(move || {
        let new_guard = WorkerLoadGuard::with_key(target, None);
        alt.ended(Side::Decode, ok_outcome(Side::Decode, target_id));
        *held_guard_hook.borrow_mut() = Some(new_guard);
    });

    let again = direct.decode_again(&sides.request(true));
    assert!(
        held_guard.borrow().is_some(),
        "interleaving hook must start the new guard and end the earlier send"
    );
    assert!(
        matches!(
            again,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "guard-start+send-end (2+0 -> 2+1 -> 1+1) must not misread as 1+0: {again:?}"
    );
    drop((held_guard, fill_b1, fill_b2, direct));
}

#[tokio::test]
async fn decode_preemption_reopens_sees_send_before_guard_drop() {
    let mut spec = putting_out(pair_spec(json!({
        "decode": [{
            "limit": 2,
            "metrics": [
                { "name": "sent.requests" },
                { "name": "candidate.in_flight" },
            ],
        }],
    })));
    spec.profiles
        .get_mut("decode")
        .expect("decode profile")
        .sent_ttl_ms = Some(5_000);

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decode_a = ready_decode("grpc://decode-0:9000");
    let decode_b = ready_decode("grpc://decode-1:9001");
    let sides = Sides {
        published: [
            Arc::clone(&prefills),
            Arc::from([Arc::clone(&decode_a), Arc::clone(&decode_b)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
    };

    let (mut alt, booked_d, taken_d) = place_taking_alternate(engine, &sides, &decode_a, &decode_b);
    alt.sent(Side::Prefill);
    let fill_b1 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    let fill_b2 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);

    let (low, preempted) =
        engine.preemptible(|| engine.place(&sides.request(false)).map(Placement::kept));
    let low = low.expect("low priority victim places on taken_d");
    assert_eq!(low.decode_id(), Some(worker_id(taken_d.as_ref())));
    let preempted = preempted.expect("victim is listed");
    let low_pair = PlacedPair::by_engine(low, Stated::nothing()).expect("placed pair");
    let low_p_guard = low_pair.prefill.guard(None);
    let low_d_guard = low_pair.decode.guard(None);

    let mut evicted = pin!(preempted.preempted());
    let (evicted_woke, evicted_waker) = recording_waker();
    let mut ev_cx = Context::from_waker(&evicted_waker);
    assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

    let armed = Arc::new(AtomicBool::new(false));
    let armed_look = Arc::clone(&armed);
    let armed_hook = Arc::clone(&armed);
    let fired = Arc::new(AtomicBool::new(false));
    let fired_hook = Arc::clone(&fired);
    let target_url = taken_d.url().to_owned();
    let pending = Rc::new(RefCell::new(None));
    let settled = Rc::new(RefCell::new(None));
    let pending_look = Rc::clone(&pending);
    let pending_hook = Rc::clone(&pending);
    let settled_hook = Rc::clone(&settled);
    let look_target = Arc::clone(&taken_d);
    at_the_put_out_look(move || {
        let alt_guard = WorkerLoadGuard::with_key(look_target, None);
        *pending_look.borrow_mut() = Some((alt, alt_guard));
        armed_look.store(true, Ordering::SeqCst);
    });
    let _hook = on_worker_load(move |w| {
        if w.url() == target_url
            && armed_hook.load(Ordering::SeqCst)
            && !fired_hook.swap(true, Ordering::SeqCst)
        {
            let taken = pending_hook.borrow_mut().take();
            if let Some((mut alt, alt_guard)) = taken {
                alt.sent(Side::Decode);
                drop(alt_guard);
                *settled_hook.borrow_mut() = Some(alt);
            }
        }
    });

    let high_req = PlaceRequest {
        priority: -5,
        ..sides.request(false)
    };
    let Err(Unplaced::Held(_high_ticket)) = engine.place(&high_req) else {
        panic!("high priority arrival waits when taken_d stays full");
    };
    assert!(
        fired.load(Ordering::SeqCst),
        "worker load hook must run during preemption lookahead"
    );
    assert!(
        settled.borrow().is_some(),
        "interleaving hook must complete dispatch and guard drop without panicking"
    );
    assert!(
        !evicted_woke.0.load(Ordering::SeqCst),
        "victim must not be preempted when send+guard-drop ((1,2) -> (2,1)) keeps decoder full"
    );
    assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());
    drop(_hook);
    drop((settled, pending, low_p_guard, low_d_guard, fill_b1, fill_b2));
}

#[tokio::test]
async fn decode_preemption_reopens_sees_guard_start_before_send_end() {
    let spec = putting_out(pair_spec(json!({
        "decode": [{
            "limit": 3,
            "metrics": [
                { "name": "sent.requests" },
                { "name": "candidate.in_flight" },
            ],
        }],
    })));

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decode_a = ready_decode("grpc://decode-0:9000");
    let decode_b = ready_decode("grpc://decode-1:9001");
    let sides = Sides {
        published: [
            Arc::clone(&prefills),
            Arc::from([Arc::clone(&decode_a), Arc::clone(&decode_b)]),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
    };

    let (mut alt, booked_d, taken_d) = place_taking_alternate(engine, &sides, &decode_a, &decode_b);
    let fill_b1 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    let fill_b2 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);
    let fill_b3 = WorkerLoadGuard::with_key(Arc::clone(&booked_d), None);

    let mut s1 = engine
        .place(&sides.request(false))
        .expect("first credited send places on taken_d");
    assert_eq!(s1.decode_id(), Some(worker_id(taken_d.as_ref())));
    s1.sent(Side::Prefill);
    s1.sent(Side::Decode);

    let mut s2 = engine
        .place(&sides.request(false))
        .expect("second credited send places on taken_d");
    assert_eq!(s2.decode_id(), Some(worker_id(taken_d.as_ref())));
    s2.sent(Side::Prefill);
    s2.sent(Side::Decode);

    let (low, preempted) =
        engine.preemptible(|| engine.place(&sides.request(false)).map(Placement::kept));
    let low = low.expect("low priority victim places on taken_d");
    assert_eq!(low.decode_id(), Some(worker_id(taken_d.as_ref())));
    let preempted = preempted.expect("victim is listed");
    let low_pair = PlacedPair::by_engine(low, Stated::nothing()).expect("placed pair");
    let low_p_guard = low_pair.prefill.guard(None);
    let low_d_guard = low_pair.decode.guard(None);

    let mut evicted = pin!(preempted.preempted());
    let (evicted_woke, evicted_waker) = recording_waker();
    let mut ev_cx = Context::from_waker(&evicted_waker);
    assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

    let target = Arc::clone(&taken_d);
    let target_id = worker_id(taken_d.as_ref());
    let held_guard = Rc::new(RefCell::new(None));
    let held_guard_hook = Rc::clone(&held_guard);
    at_the_put_out_look(move || {
        alt.sent(Side::Prefill);
        alt.sent(Side::Decode);
        at_the_in_flight_read(move || {
            let new_guard = WorkerLoadGuard::with_key(target, None);
            alt.ended(Side::Decode, ok_outcome(Side::Decode, target_id));
            *held_guard_hook.borrow_mut() = Some(new_guard);
        });
    });

    let high_req = PlaceRequest {
        priority: -5,
        ..sides.request(false)
    };
    let Err(Unplaced::Held(_high_ticket)) = engine.place(&high_req) else {
        panic!("high priority arrival waits when taken_d stays full");
    };
    assert!(
        held_guard.borrow().is_some(),
        "interleaving hook must start the new guard and end the earlier send"
    );
    assert!(
        !evicted_woke.0.load(Ordering::SeqCst),
        "victim must not be preempted when guard-start+send-end (3+0 -> 3+1 -> 2+1) keeps decoder full"
    );
    assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());
    drop((
        held_guard,
        low_p_guard,
        low_d_guard,
        s1,
        s2,
        fill_b1,
        fill_b2,
        fill_b3,
    ));
}

#[tokio::test]
async fn decode_again_discounts_relabelled_replacement_sharing_runtime() {
    let mut spec = pair_spec(json!({
        "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let registry = WorkerRegistry::new();
    let decode_old = ready_decode("grpc://decode-0:9000");
    let reg_id = registry
        .register(Arc::clone(&decode_old))
        .expect("register initial decode");
    let sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_old)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let first = engine
        .place(&sides_old.request(true))
        .expect("places on initial decode");
    let pair = PlacedPair::by_engine(first, Stated::nothing()).expect("placed pair");
    let d_ahead = pair.decode.ahead(None);
    let p_guard = pair.prefill.guard(None);
    assert_eq!(decode_old.load(), 1);

    let decode_new: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&decode_old)
            .label("pool", "relabelled")
            .build(),
    );
    assert!(
        registry.replace(&reg_id, Arc::clone(&decode_new)),
        "replace relabels decode worker"
    );
    assert!(!registry.is_current_handle(&decode_old));
    assert!(registry.is_current_handle(&decode_new));
    assert_eq!(
        decode_new.load(),
        1,
        "relabelled replacement shares WorkerRuntime load counter"
    );

    let sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_new)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let mut res = None;
    let (moved, d_moved) = pair.decode.decode_again(d_ahead, |s, _, _| {
        let mut r = sides_new.request(true);
        r.counted_on_decode = true;
        let out = s.decode_again(&r);
        let worker = out.as_ref().ok().cloned();
        res = Some(out);
        worker
    });
    let chosen = res
        .expect("decode_again ran")
        .expect("AfterPrefill must discount caller ahead guard on relabelled replacement");
    assert!(Arc::ptr_eq(&chosen, &decode_new));
    let moved = moved.expect("Placed::decode_again must move onto relabelled replacement");
    assert!(registry.is_current_handle(moved.worker()));
    assert_eq!(decode_new.load(), 1);
    let d_sent = moved.sent(d_moved);
    drop((d_sent, p_guard, pair));
    assert_eq!(decode_new.load(), 0);

    let after = engine
        .place(&sides_new.request(true))
        .expect("follow-up request places cleanly after relabelled decode completes");
    drop(after);

    let engine_full = counting_hosted(&spec);
    let registry_full = WorkerRegistry::new();
    let full_old = ready_decode("grpc://decode-0:9000");
    let full_id = registry_full
        .register(Arc::clone(&full_old))
        .expect("register full_old");
    let full_sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&full_old)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let full_first = engine_full
        .place(&full_sides_old.request(true))
        .expect("places on full_old");
    let full_pair = PlacedPair::by_engine(full_first, Stated::nothing()).expect("placed pair");
    let full_d_ahead = full_pair.decode.ahead(None);
    let full_p_guard = full_pair.prefill.guard(None);
    let full_new: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&full_old)
            .label("pool", "relabelled")
            .build(),
    );
    assert!(registry_full.replace(&full_id, Arc::clone(&full_new)));
    let other_guard = WorkerLoadGuard::with_key(Arc::clone(&full_new), None);
    assert_eq!(full_new.load(), 2);
    let full_sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&full_new)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let mut full_res = None;
    let (_, full_d_ahead) = full_pair.decode.decode_again(full_d_ahead, |s, _, _| {
        let mut r = full_sides_new.request(true);
        r.counted_on_decode = true;
        let out = s.decode_again(&r);
        let worker = out.as_ref().ok().cloned();
        full_res = Some(out);
        worker
    });
    assert!(
        matches!(
            full_res,
            Some(Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            }))
        ),
        "relabelled replacement with an unrelated concurrent guard must stay saturated: {full_res:?}"
    );
    drop((other_guard, full_p_guard, full_d_ahead, full_pair));

    let engine_booked = counting_hosted(&spec);
    let registry_booked = WorkerRegistry::new();
    let booked_old = ready_decode("grpc://decode-0:9000");
    let booked_id = registry_booked
        .register(Arc::clone(&booked_old))
        .expect("register booked_old");
    let booked_sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&booked_old)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let mut direct = engine_booked
        .place(&booked_sides_old.request(true))
        .expect("direct places on booked_old");
    direct.sent(Side::Prefill);
    let booked_new: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&booked_old)
            .label("pool", "relabelled")
            .build(),
    );
    assert!(registry_booked.replace(&booked_id, Arc::clone(&booked_new)));
    let booked_other = WorkerLoadGuard::with_key(Arc::clone(&booked_new), None);
    let booked_sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&booked_new)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let booked_res = direct.decode_again(&booked_sides_new.request(true));
    assert!(
        matches!(
            booked_res,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "booking-only decode_again must keep member identity strict across relabel: {booked_res:?}"
    );
    drop((booked_other, direct));
}

#[tokio::test]
async fn decode_relabel_handoff_preserves_single_unit_without_latching_overload() {
    #[derive(Debug)]
    struct PeakObserver {
        runtime: Arc<WorkerRuntime>,
        peak: Arc<AtomicUsize>,
    }
    impl WorkerLoadObserver for PeakObserver {
        fn on_load_incremented(&self) {
            self.peak.fetch_max(self.runtime.load(), Ordering::SeqCst);
        }
        fn on_load_decremented(&self) {}
    }

    let mut spec = pair_spec(json!({
        "decode": [{
            "limit": 4,
            "reopen_at_percent": 25,
            "metrics": [
                { "name": "candidate.in_flight", "multiplier": 2.0 },
                { "name": "request.max_output_tokens", "multiplier": 1.0 },
            ],
        }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let registry = WorkerRegistry::new();
    let decode_old = ready_decode("grpc://decode-0:9000");
    let runtime = decode_old.runtime_state().expect("basic worker runtime");
    let peak = Arc::new(AtomicUsize::new(0));
    let _obs = runtime.register_load_observer(Arc::new(PeakObserver {
        runtime: Arc::clone(&runtime),
        peak: Arc::clone(&peak),
    }));
    let reg_id = registry
        .register(Arc::clone(&decode_old))
        .expect("register initial decode");
    let sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_old)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let req3_old = PlaceRequest {
        max_output_tokens: 3,
        ..sides_old.request(true)
    };
    let first = engine
        .place(&req3_old)
        .expect("3-token request places on initial decode");
    let pair = PlacedPair::by_engine(first, Stated::nothing()).expect("placed pair");
    let d_ahead = pair.decode.ahead(None);
    let p_guard = pair.prefill.guard(None);
    assert_eq!(decode_old.load(), 1);

    let decode_new: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&decode_old)
            .label("pool", "relabelled")
            .build(),
    );
    assert!(
        registry.replace(&reg_id, Arc::clone(&decode_new)),
        "replace relabels decode worker"
    );
    assert_eq!(decode_new.load(), 1);

    let sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_new)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let mut res = None;
    let (moved, d_moved) = pair.decode.decode_again(d_ahead, |s, _, _| {
        let r = PlaceRequest {
            max_output_tokens: 3,
            counted_on_decode: true,
            ..sides_new.request(true)
        };
        let out = s.decode_again(&r);
        let worker = out.as_ref().ok().cloned();
        res = Some(out);
        worker
    });
    let chosen = res
        .expect("decode_again ran")
        .expect("relabelled replacement admits discounted 3-token request");
    assert!(Arc::ptr_eq(&chosen, &decode_new));
    let moved = moved.expect("Placed::decode_again moves onto relabelled replacement");
    assert!(d_moved.counts(&decode_new));
    assert_eq!(decode_new.load(), 1);

    let req1_new = PlaceRequest {
        max_output_tokens: 1,
        ..sides_new.request(true)
    };
    let followup = engine.place(&req1_new).expect(
        "1-token follow-up must place cleanly before moved guard drops without false overload latch",
    );
    assert_eq!(followup.decode_id(), Some(worker_id(decode_new.as_ref())));
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "shared WorkerRuntime load counter must never exceed 1 during relabel handoff"
    );
    let d_sent = moved.sent(d_moved);
    drop((followup, d_sent, p_guard, pair));
    assert_eq!(decode_new.load(), 0);

    let req3_new = PlaceRequest {
        max_output_tokens: 3,
        ..sides_new.request(true)
    };
    drop(
        engine
            .place(&req3_new)
            .expect("3-token request places after moved guard drops"),
    );

    let engine_sent = counting_hosted(&spec);
    let registry_s = WorkerRegistry::new();
    let s_old = ready_decode("grpc://decode-0:9000");
    let s_id = registry_s
        .register(Arc::clone(&s_old))
        .expect("register s_old");
    let s_sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&s_old)])].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let s_first = engine_sent
        .place(&PlaceRequest {
            max_output_tokens: 3,
            ..s_sides_old.request(true)
        })
        .expect("3-token request places on s_old");
    let s_pair = PlacedPair::by_engine(s_first, Stated::nothing()).expect("placed pair");
    let s_ahead = s_pair.decode.ahead(None);
    let s_p_guard = s_pair.prefill.guard(None);
    let s_new: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&s_old)
            .label("pool", "relabelled")
            .build(),
    );
    assert!(registry_s.replace(&s_id, Arc::clone(&s_new)));
    let s_sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&s_new)])].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let (s_moved, s_d_moved) = s_pair.decode.decode_again(s_ahead, |s, _, _| {
        let r = PlaceRequest {
            max_output_tokens: 3,
            counted_on_decode: true,
            ..s_sides_new.request(true)
        };
        s.decode_again(&r).ok()
    });
    let s_d_sent = s_moved.expect("moves onto s_new").sent(s_d_moved);
    let followup_sent = engine_sent
        .place(&PlaceRequest {
            max_output_tokens: 1,
            ..s_sides_new.request(true)
        })
        .expect("1-token follow-up must place cleanly after moved.sent before guard drops");
    drop((followup_sent, s_d_sent, s_p_guard, s_pair));
    assert_eq!(s_new.load(), 0);

    let engine_unsent = counting_hosted(&spec);
    let registry_u = WorkerRegistry::new();
    let u_old = ready_decode("grpc://decode-0:9000");
    let u_id = registry_u
        .register(Arc::clone(&u_old))
        .expect("register u_old");
    let u_sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&u_old)])].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let u_first = engine_unsent
        .place(&PlaceRequest {
            max_output_tokens: 3,
            ..u_sides_old.request(true)
        })
        .expect("3-token request places on u_old");
    let u_pair = PlacedPair::by_engine(u_first, Stated::nothing()).expect("placed pair");
    let u_ahead = u_pair.decode.ahead(None);
    let u_p_guard = u_pair.prefill.guard(None);
    let u_new: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&u_old)
            .label("pool", "relabelled")
            .build(),
    );
    assert!(registry_u.replace(&u_id, Arc::clone(&u_new)));
    let u_sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&u_new)])].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let (u_moved, u_d_moved) = u_pair.decode.decode_again(u_ahead, |s, _, _| {
        let r = PlaceRequest {
            max_output_tokens: 3,
            counted_on_decode: true,
            ..u_sides_new.request(true)
        };
        s.decode_again(&r).ok()
    });
    let u_moved = u_moved.expect("moves onto u_new");
    drop(u_d_moved);
    assert_eq!(u_new.load(), 0);
    let too_big = engine_unsent.place(&PlaceRequest {
        max_output_tokens: 2,
        ..u_sides_new.request(true)
    });
    assert!(
        matches!(
            too_big,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "dropping transferred ahead guard unsent must restore unsent_in_flight onto relabelled member: {too_big:?}"
    );
    drop(
        engine_unsent
            .place(&PlaceRequest {
                max_output_tokens: 1,
                ..u_sides_new.request(true)
            })
            .expect("1-token request still fits while restored unsent_in_flight is 1"),
    );
    drop((u_moved, u_p_guard, u_pair));
    drop(
        engine_unsent
            .place(&PlaceRequest {
                max_output_tokens: 3,
                ..u_sides_new.request(true)
            })
            .expect("dropping unsent moved placement releases restored unsent_in_flight cleanly"),
    );

    let engine_fresh = counting_hosted(&spec);
    let f_old = ready_decode("grpc://decode-0:9000");
    let f_sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&f_old)])].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let f_first = engine_fresh
        .place(&PlaceRequest {
            max_output_tokens: 3,
            ..f_sides_old.request(true)
        })
        .expect("3-token request places on f_old");
    let f_pair = PlacedPair::by_engine(f_first, Stated::nothing()).expect("placed pair");
    let f_ahead = f_pair.decode.ahead(None);
    let f_p_guard = f_pair.prefill.guard(None);
    let f_fresh = ready_decode("grpc://decode-0:9000");
    assert!(!Arc::ptr_eq(
        &f_old.runtime_state().expect("old runtime"),
        &f_fresh.runtime_state().expect("fresh runtime"),
    ));
    let f_sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&f_fresh)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let (f_moved, f_d_moved) = f_pair.decode.decode_again(f_ahead, |s, _, _| {
        let r = PlaceRequest {
            max_output_tokens: 3,
            counted_on_decode: true,
            ..f_sides_new.request(true)
        };
        s.decode_again(&r).ok()
    });
    let f_moved = f_moved.expect("moves onto fresh-runtime replacement");
    assert!(f_d_moved.counts(&f_fresh));
    assert_eq!(f_old.load(), 0);
    assert_eq!(f_fresh.load(), 1);
    drop(
        engine_fresh
            .place(&PlaceRequest {
                max_output_tokens: 1,
                ..f_sides_new.request(true)
            })
            .expect("fresh-runtime replacement keeps separate single-unit accounting"),
    );
    let f_d_sent = f_moved.sent(f_d_moved);
    drop((f_d_sent, f_p_guard, f_pair));
    assert_eq!(f_fresh.load(), 0);
}

#[tokio::test]
async fn decode_relabel_handoff_keeps_listed_live_guards_at_one() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut spec = putting_out(holding(
        presets,
        1,
        json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        8,
    ));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let registry = WorkerRegistry::new();
    let decode_old = ready_decode("grpc://decode-0:9000");
    let reg_id = registry
        .register(Arc::clone(&decode_old))
        .expect("register initial decode");
    let sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_old)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let (low, preempted) =
        engine.preemptible(|| engine.place(&sides_old.request(true)).map(Placement::kept));
    let low = low.expect("low priority pair places");
    let preempted = preempted.expect("victim is listed");
    let pair = PlacedPair::by_engine(low, Stated::nothing()).expect("placed pair");
    let d_ahead = pair.decode.ahead(None);
    let p_guard = pair.prefill.guard(None);
    assert_eq!(decode_old.load(), 1);
    assert_eq!(preempted.live_guards_on(1), 1);
    assert_eq!(preempted.peak_live_guards_on(1), 1);

    let decode_new: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&decode_old)
            .label("pool", "relabelled")
            .build(),
    );
    assert!(registry.replace(&reg_id, Arc::clone(&decode_new)));
    let sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_new)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let (moved, d_moved) = pair.decode.decode_again(d_ahead, |s, _, _| {
        let mut r = sides_new.request(true);
        r.counted_on_decode = true;
        s.decode_again(&r).ok()
    });
    let moved = moved.expect("moves onto relabelled replacement");
    assert!(d_moved.counts(&decode_new));
    assert_eq!(decode_new.load(), 1);
    assert_eq!(
        preempted.live_guards_on(1),
        1,
        "live_guards_on(DECODE_POOL) must remain 1 after relabel handoff"
    );
    assert_eq!(
        preempted.peak_live_guards_on(1),
        1,
        "in-place relabel handoff must never bump live_guards_on(DECODE_POOL) above 1"
    );

    let d_sent = moved.sent(d_moved);
    assert_eq!(preempted.live_guards_on(1), 1);
    assert_eq!(preempted.peak_live_guards_on(1), 1);

    let mut evicted = pin!(preempted.preempted());
    let (evicted_woke, evicted_waker) = recording_waker();
    let mut ev_cx = Context::from_waker(&evicted_waker);
    assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

    let high_req = PlaceRequest {
        priority: -5,
        ..sides_new.request(true)
    };
    let Err(Unplaced::Held(high_ticket)) = engine.place(&high_req) else {
        panic!("high priority arrival waits for evicted relabelled decode");
    };
    assert!(evicted_woke.0.load(Ordering::SeqCst));
    assert!(evicted.as_mut().poll(&mut ev_cx).is_ready());

    let mut high_turn = pin!(engine.turn(high_ticket));
    let (high_woke, high_waker) = recording_waker();
    let mut hi_cx = Context::from_waker(&high_waker);
    assert!(high_turn.as_mut().poll(&mut hi_cx).is_pending());

    drop((d_sent, p_guard, pair));
    assert_eq!(preempted.live_guards_on(1), 0);
    assert_eq!(decode_new.load(), 0);
    assert!(high_woke.0.load(Ordering::SeqCst));
    assert_eq!(high_turn.as_mut().poll(&mut hi_cx), Poll::Ready(Turn::Now));
    let high = engine
        .place(&PlaceRequest {
            ticket: Some(high_ticket),
            ..high_req
        })
        .expect("high priority pair places after relabelled decode drops");
    drop(high);
}

#[tokio::test]
async fn decode_in_flight_limit_survives_rebuilt_slice_after_sweep() {
    for keep_old_slice in [true, false] {
        let mut spec = pair_spec(json!({
            "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
        }));
        spec.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;

        let engine = counting_hosted(&spec);
        let prefills = side("prefill", WorkerType::Prefill, 1);
        let decode = ready_decode("grpc://decode-0:9000");
        let old_decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let sides_old = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&old_decodes)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };

        let first = engine
            .place(&sides_old.request(false))
            .expect("first pair places and holds unsent decode booking")
            .kept();
        assert_eq!(decode.load(), 0);

        drop(sides_old);
        let retained_old = keep_old_slice.then_some(old_decodes);
        engine.sweep(Instant::now());

        let fresh_decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        if let Some(old) = &retained_old {
            assert!(!Arc::ptr_eq(old, &fresh_decodes));
        }
        let sides_new = Sides {
            published: [Arc::clone(&prefills), fresh_decodes].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };

        let second = engine.place(&sides_new.request(false));
        let Err(Unplaced::Held(second_ticket)) = second else {
            panic!(
                "keep_old_slice={keep_old_slice}: fresh slice containing the identical worker must recover parked unsent decode booking and enforce limit 1: {second:?}"
            );
        };
        let mut turn = pin!(engine.turn(second_ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(first);
        assert!(woke.0.load(Ordering::SeqCst));
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        let third = engine
            .place(&PlaceRequest {
                ticket: Some(second_ticket),
                ..sides_new.request(false)
            })
            .expect("releasing first booking reopens recovered decode member");
        drop((third, retained_old));
    }
}

#[tokio::test]
async fn reactivated_decode_preserves_reopen_at_percent_hysteresis() {
    let mut spec = pair_spec(json!({
        "decode": [{
            "limit": 4,
            "reopen_at_percent": 25,
            "metrics": [{ "name": "candidate.in_flight" }],
        }],
    }));
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    spec.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decode = ready_decode("grpc://decode-0:9000");
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let sides_old = Sides {
        published: [Arc::clone(&prefills), Arc::clone(&decodes)].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let mut direct = engine
        .place(&sides_old.request(true))
        .expect("initial AfterPrefill pair places and holds unsent decode booking")
        .kept();
    direct.sent(Side::Prefill);

    let g1 = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    let g2 = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    let g3 = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    let g4 = WorkerLoadGuard::with_key(Arc::clone(&decode), None);
    assert_eq!(decode.load(), 4);
    drop((g3, g4));
    assert_eq!(decode.load(), 2);

    drop(sides_old);
    engine.sweep(Instant::now());

    let sides_new = Sides {
        published: [Arc::clone(&prefills), Arc::clone(&decodes)].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let at_three = engine.place(&sides_new.request(true));
    let Err(Unplaced::Held(t_three)) = at_three else {
        panic!(
            "reactivated decoder must remain overloaded at load 3 until 25% reopen threshold (1): {at_three:?}"
        );
    };
    engine.give_up(t_three, ReleaseReason::ClientGone);

    let again_at_two = direct.decode_again(&sides_new.request(true));
    assert!(
        matches!(
            again_at_two,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            })
        ),
        "discounted AfterPrefill reselection at load 2 must stay overloaded until 25% reopen threshold (1): {again_at_two:?}"
    );

    drop(g2);
    assert_eq!(decode.load(), 1);
    let at_two = engine.place(&sides_new.request(true));
    let Err(Unplaced::Held(t_two)) = at_two else {
        panic!("undiscounted arrival at load 2 must still stay overloaded until 1: {at_two:?}");
    };
    engine.give_up(t_two, ReleaseReason::ClientGone);
    direct
        .decode_again(&sides_new.request(true))
        .expect("discounted AfterPrefill reselection at load 1 satisfies 25% reopen threshold");

    drop(g1);
    assert_eq!(decode.load(), 0);
    let at_one = engine
        .place(&sides_new.request(true))
        .expect("decoder reopens for arrivals once total load reaches 25% threshold (1)");
    drop((at_one, direct));
}

#[tokio::test]
async fn rebind_back_to_parked_decode_preserves_unsent_booking_across_sweeps() {
    for drop_together in [true, false] {
        let mut spec = pair_spec(json!({
            "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
        }));
        spec.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;

        let engine = counting_hosted(&spec);
        let prefills = side("prefill", WorkerType::Prefill, 1);
        let decode_a = ready_decode("grpc://decode-0:9000");
        let decode_b = ready_decode("grpc://decode-0:9000");
        assert!(!Arc::ptr_eq(&decode_a, &decode_b));

        let orig_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_a)]);
        let sides_a1 = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&orig_a)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let first = engine
            .place(&sides_a1.request(false))
            .expect("first pair holds unsent decode booking on A")
            .kept();
        assert_eq!(decode_a.load(), 0);

        drop(sides_a1);
        engine.sweep(Instant::now());

        let sides_b = Sides {
            published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_b)])]
                .map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let probe_b = engine
            .place(&sides_b.request(false))
            .expect("same-address replacement B places")
            .kept();
        drop(probe_b);

        let fresh_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_a)]);
        assert!(!Arc::ptr_eq(&orig_a, &fresh_a));
        let sides_a2 = Sides {
            published: [Arc::clone(&prefills), fresh_a].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let rebind_enforced = match engine.place(&sides_a2.request(false)) {
            Err(Unplaced::Held(t)) => {
                engine.give_up(t, ReleaseReason::ClientGone);
                true
            }
            Ok(p) => {
                drop(p);
                false
            }
            Err(other) => panic!("unexpected rebind place outcome: {other:?}"),
        };

        if drop_together {
            drop((sides_b, sides_a2));
            engine.sweep(Instant::now());
        } else {
            drop(sides_a2);
            engine.sweep(Instant::now());
            drop(sides_b);
            engine.sweep(Instant::now());
        }

        let sides_a3 = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&orig_a)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let after_sweep = engine.place(&sides_a3.request(false));
        let Err(Unplaced::Held(ticket)) = after_sweep else {
            panic!(
                "drop_together={drop_together}: republishing A after rebind and sweep must still enforce limit 1: {after_sweep:?}"
            );
        };
        assert!(
            rebind_enforced,
            "drop_together={drop_together}: rebinding back to A via fresh slice must resume parked booking immediately"
        );

        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(first);
        assert!(woke.0.load(Ordering::SeqCst));
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        let placed = engine
            .place(&PlaceRequest {
                ticket: Some(ticket),
                ..sides_a3.request(false)
            })
            .expect("releasing A's booking reopens limit 1");
        drop((placed, orig_a));
    }
}

#[tokio::test]
async fn after_prefill_dispatch_on_replaced_decode_does_not_pin_or_evict_unrelated_replacement() {
    for sweep_b in [true, false] {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut spec = putting_out(holding(
            presets,
            1,
            json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            8,
        ));
        spec.plans.pd_pair.decode = DecodePick::AfterPrefill;

        let engine = counting_hosted(&spec);
        let prefills = side("prefill", WorkerType::Prefill, 1);
        let decode_a = ready_decode("grpc://decode-0:9000");
        let decode_b = ready_decode("grpc://decode-0:9000");
        assert!(!Arc::ptr_eq(&decode_a, &decode_b));

        let sides_a = Sides {
            published: [Arc::clone(&prefills), Arc::from([Arc::clone(&decode_a)])]
                .map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let (low, preempted) =
            engine.preemptible(|| engine.place(&sides_a.request(true)).map(Placement::kept));
        let low = low.expect("low priority AfterPrefill pair places on A");
        let preempted = preempted.expect("victim is listed");
        let pair = PlacedPair::by_engine(low, Stated::nothing()).expect("placed pair");
        let p_guard = pair.prefill.guard(None);

        drop(sides_a);
        let decodes_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_b)]);
        let mut sides_b = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&decodes_b)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let probe_b = engine
            .place(&sides_b.request(true))
            .expect("same-address replacement B staffs")
            .kept();
        drop(probe_b);

        let d_guard_a = pair.decode.guard(None);
        assert_eq!((decode_a.load(), decode_b.load()), (1, 0));

        if sweep_b {
            drop(sides_b);
            engine.sweep(Instant::now());
            sides_b = Sides {
                published: [Arc::clone(&prefills), Arc::clone(&decodes_b)].map(PublishedList::new),
                classes: PartnerClasses::number(1, [&[0_u32][..]]),
            };
        }

        let unrelated_b = WorkerLoadGuard::with_key(Arc::clone(&decode_b), None);
        assert_eq!(decode_b.load(), 1);

        let mut evicted = pin!(preempted.preempted());
        let (evicted_woke, evicted_waker) = recording_waker();
        let mut ev_cx = Context::from_waker(&evicted_waker);
        assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

        let high_req = PlaceRequest {
            priority: -5,
            ..sides_b.request(true)
        };
        let Err(Unplaced::Held(high_ticket)) = engine.place(&high_req) else {
            panic!(
                "sweep_b={sweep_b}: high priority arrival must wait while unrelated guard fills B"
            );
        };
        assert!(
            !evicted_woke.0.load(Ordering::SeqCst) && evicted.as_mut().poll(&mut ev_cx).is_pending(),
            "sweep_b={sweep_b}: AfterPrefill guard on A must not pin or authorize eviction against distinct-runtime B"
        );

        let mut high_turn = pin!(engine.turn(high_ticket));
        let (high_woke, high_waker) = recording_waker();
        let mut hi_cx = Context::from_waker(&high_waker);
        assert!(high_turn.as_mut().poll(&mut hi_cx).is_pending());

        drop((d_guard_a, p_guard));
        assert!(
            !high_woke.0.load(Ordering::SeqCst),
            "sweep_b={sweep_b}: dropping A's guard must not wake arrival waiting on full B"
        );

        drop(unrelated_b);
        assert!(high_woke.0.load(Ordering::SeqCst));
        assert_eq!(high_turn.as_mut().poll(&mut hi_cx), Poll::Ready(Turn::Now));
        let high = engine
            .place(&PlaceRequest {
                ticket: Some(high_ticket),
                ..high_req
            })
            .expect("high priority pair places once B's own guard drops");
        drop(high);
    }
}

#[tokio::test]
async fn parked_decode_updates_reopen_at_percent_hysteresis_on_releases_before_republish() {
    for release_via_guards in [false, true] {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut spec = putting_out(holding(
            presets,
            1,
            json!({
                "decode": [{
                    "limit": 4,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "candidate.in_flight" }],
                }],
            }),
            8,
        ));
        spec.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;

        let engine = counting_hosted(&spec);
        let prefills = side("prefill", WorkerType::Prefill, 1);
        let decode = ready_decode("grpc://decode-0:9000");
        let decode_busy = ready_decode("grpc://decode-1:9000");
        let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let busy_decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_busy)]);
        let sides_old = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&decodes)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let sides_busy = Sides {
            published: [Arc::clone(&prefills), busy_decodes].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let _busy_guards: Vec<_> = (0..4)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&decode_busy), None))
            .collect();
        let Err(Unplaced::Held(t_busy)) = engine.place(&sides_busy.request(false)) else {
            panic!(
                "release_via_guards={release_via_guards}: busy decoder must start full at limit 4"
            );
        };
        engine.give_up(t_busy, ReleaseReason::ClientGone);

        let (listed, _preempted) =
            engine.preemptible(|| engine.place(&sides_old.request(false)).map(Placement::kept));
        let pair = PlacedPair::by_engine(listed.expect("listed pair"), Stated::nothing())
            .expect("placed pair");
        let p_guard = pair.prefill.guard(None);
        let d_guard = pair.decode.guard(None);
        assert_eq!(decode.load(), 1);

        let bookings = if release_via_guards {
            Vec::new()
        } else {
            (0..3)
                .map(|_| {
                    engine
                        .place(&sides_old.request(false))
                        .expect("unsent booking fills limit 4")
                        .kept()
                })
                .collect::<Vec<_>>()
        };
        let extra_guards = if release_via_guards {
            (0..3)
                .map(|_| WorkerLoadGuard::with_key(Arc::clone(&decode), None))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };

        let Err(Unplaced::Held(wait_ticket)) = engine.place(&sides_old.request(false)) else {
            panic!("release_via_guards={release_via_guards}: 5th arrival must hold at limit 4");
        };
        let mut wait_turn = pin!(engine.turn(wait_ticket));
        let (wait_woke, wait_waker) = recording_waker();
        let mut wait_cx = Context::from_waker(&wait_waker);
        assert!(wait_turn.as_mut().poll(&mut wait_cx).is_pending());

        drop(sides_old);
        engine.sweep(Instant::now());
        assert!(!wait_woke.0.load(Ordering::SeqCst));

        drop(bookings);
        drop(extra_guards);
        assert_eq!(decode.load(), 1);
        assert!(
            !wait_woke.0.load(Ordering::SeqCst)
                && wait_turn.as_mut().poll(&mut wait_cx).is_pending(),
            "release_via_guards={release_via_guards}: releasing retired load must not publish free capacity or wake before rejoin"
        );

        let d_replica = RequestEnd::kept_by_replica_of(&d_guard);
        assert_eq!(decode.load(), 2);
        assert!(!wait_woke.0.load(Ordering::SeqCst));

        engine.give_up(wait_ticket, ReleaseReason::ClientGone);

        let sides_new = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&decodes)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let at_two = engine.place(&sides_new.request(false));
        let Ok(placed) = at_two else {
            panic!(
                "release_via_guards={release_via_guards}: decoder that dropped to 25% reopen threshold (1) while parked must not remain overloaded at load 2: {at_two:?}"
            );
        };
        drop((placed, d_replica, d_guard, p_guard, sides_busy));
    }
}

#[tokio::test]
async fn after_prefill_alternate_decoder_keeps_preemption_credit_on_reserved_until_dispatch() {
    for dispatch_alternate in [false, true] {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut spec = putting_out(holding(
            presets,
            1,
            json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            8,
        ));
        spec.plans.pd_pair.decode = DecodePick::AfterPrefill;

        let engine = counting_hosted(&spec);
        let prefills = side("prefill", WorkerType::Prefill, 1);
        let decode_a = ready_decode("grpc://decode-0:9000");
        let decode_b = ready_decode("grpc://decode-1:9001");
        let sides = Sides {
            published: [
                Arc::clone(&prefills),
                Arc::from([Arc::clone(&decode_a), Arc::clone(&decode_b)]),
            ]
            .map(PublishedList::new),
            classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
        };

        let (low, preempted) =
            engine.preemptible(|| engine.place(&sides.request(true)).map(Placement::kept));
        let mut low = low.expect("low priority AfterPrefill pair places");
        let preempted = preempted.expect("victim is listed");
        low.sent(Side::Prefill);

        let url_a = decode_a.url().to_owned();
        let url_b = decode_b.url().to_owned();
        let rejected_first = AtomicBool::new(false);
        let reject_target_zero = |w: &dyn Worker| {
            let url = w.url();
            if url != url_a && url != url_b {
                return true;
            }
            rejected_first.swap(true, Ordering::SeqCst)
        };
        let again_req = PlaceRequest {
            admits: Some(&reject_target_zero),
            ..sides.request(true)
        };
        low.decode_again(&again_req)
            .expect("decode_again accepts alternate decoder");
        assert!(rejected_first.load(Ordering::SeqCst));

        let (reserved, alt) = if low.decode_id() == Some(worker_id(decode_b.as_ref())) {
            (Arc::clone(&decode_a), Arc::clone(&decode_b))
        } else {
            (Arc::clone(&decode_b), Arc::clone(&decode_a))
        };

        if dispatch_alternate {
            let pair = PlacedPair::by_engine(low, Stated::nothing()).expect("placed pair");
            let d_guard_alt = pair.decode.guard(None);
            assert_eq!((reserved.load(), alt.load()), (0, 1));

            let unrelated_reserved = WorkerLoadGuard::with_key(Arc::clone(&reserved), None);
            let unrelated_alt = WorkerLoadGuard::with_key(Arc::clone(&alt), None);
            assert_eq!((reserved.load(), alt.load()), (1, 2));

            let mut evicted = pin!(preempted.preempted());
            let (evicted_woke, evicted_waker) = recording_waker();
            let mut ev_cx = Context::from_waker(&evicted_waker);
            assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

            let high_req = PlaceRequest {
                priority: -5,
                ..sides.request(true)
            };
            let Err(Unplaced::Held(high_ticket)) = engine.place(&high_req) else {
                panic!("high priority arrival must wait when neither decoder can reopen");
            };
            assert!(
                !evicted_woke.0.load(Ordering::SeqCst)
                    && evicted.as_mut().poll(&mut ev_cx).is_pending(),
                "after dispatch on alternate decoder, reserved decoder credit must be cleared"
            );
            engine.give_up(high_ticket, ReleaseReason::ClientGone);
            drop((unrelated_alt, unrelated_reserved, d_guard_alt, pair));
        } else {
            let unrelated_alt = WorkerLoadGuard::with_key(Arc::clone(&alt), None);
            assert_eq!((reserved.load(), alt.load()), (0, 1));

            let mut evicted = pin!(preempted.preempted());
            let (evicted_woke, evicted_waker) = recording_waker();
            let mut ev_cx = Context::from_waker(&evicted_waker);
            assert!(evicted.as_mut().poll(&mut ev_cx).is_pending());

            let high_req = PlaceRequest {
                priority: -5,
                ..sides.request(true)
            };
            let Err(Unplaced::Held(high_ticket)) = engine.place(&high_req) else {
                panic!("high priority arrival must hold while reserved and alt are both full");
            };
            assert!(
                evicted_woke.0.load(Ordering::SeqCst)
                    && evicted.as_mut().poll(&mut ev_cx).is_ready(),
                "high priority arrival must preempt alternate AfterPrefill victim to reclaim reserved decoder"
            );

            let mut high_turn = pin!(engine.turn(high_ticket));
            let (high_woke, high_waker) = recording_waker();
            let mut hi_cx = Context::from_waker(&high_waker);
            assert!(high_turn.as_mut().poll(&mut hi_cx).is_pending());

            drop(low);
            assert!(high_woke.0.load(Ordering::SeqCst));
            assert_eq!(high_turn.as_mut().poll(&mut hi_cx), Poll::Ready(Turn::Now));

            let high = engine
                .place(&PlaceRequest {
                    ticket: Some(high_ticket),
                    ..high_req
                })
                .expect("high priority arrival places on reclaimed reserved decoder");
            assert_eq!(high.decode_id(), Some(worker_id(reserved.as_ref())));
            drop((high, unrelated_alt));
        }
    }
}

#[tokio::test]
async fn parked_decode_rejudges_suppressed_replica_drops_without_waking_waiters() {
    for park_before_peak in [true, false] {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut spec = putting_out(holding(
            presets,
            1,
            json!({
                "decode": [{
                    "limit": 4,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "candidate.in_flight" }],
                }],
            }),
            8,
        ));
        spec.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;

        let engine = counting_hosted(&spec);
        let prefills = side("prefill", WorkerType::Prefill, 1);
        let decode = ready_decode("grpc://decode-0:9000");
        let decode_busy = ready_decode("grpc://decode-1:9000");
        let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let busy_decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_busy)]);
        let sides_old = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&decodes)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let sides_busy = Sides {
            published: [Arc::clone(&prefills), busy_decodes].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let _busy_guards: Vec<_> = (0..4)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&decode_busy), None))
            .collect();
        let Err(Unplaced::Held(t_busy)) = engine.place(&sides_busy.request(false)) else {
            panic!("park_before_peak={park_before_peak}: busy decoder must start full");
        };
        engine.give_up(t_busy, ReleaseReason::ClientGone);

        let (listed, _preempted) =
            engine.preemptible(|| engine.place(&sides_old.request(false)).map(Placement::kept));
        let pair = PlacedPair::by_engine(listed.expect("listed pair"), Stated::nothing())
            .expect("placed pair");
        let p_guard = pair.prefill.guard(None);
        let d_guard = pair.decode.guard(None);
        assert_eq!(decode.load(), 1);

        let replicas = if park_before_peak {
            drop(sides_old);
            engine.sweep(Instant::now());
            (0..3)
                .map(|_| RequestEnd::kept_by_replica_of(&d_guard))
                .collect::<Vec<_>>()
        } else {
            let replicas: Vec<_> = (0..3)
                .map(|_| RequestEnd::kept_by_replica_of(&d_guard))
                .collect();
            drop(sides_old);
            engine.sweep(Instant::now());
            replicas
        };
        assert_eq!(decode.load(), 4);

        let Err(Unplaced::Held(wait_ticket)) = engine.place(&sides_busy.request(false)) else {
            panic!("park_before_peak={park_before_peak}: arrival on busy decoder must wait");
        };
        let mut wait_turn = pin!(engine.turn(wait_ticket));
        let (wait_woke, wait_waker) = recording_waker();
        let mut wait_cx = Context::from_waker(&wait_waker);
        assert!(wait_turn.as_mut().poll(&mut wait_cx).is_pending());

        drop(replicas);
        assert_eq!(decode.load(), 1);
        assert!(
            !wait_woke.0.load(Ordering::SeqCst)
                && wait_turn.as_mut().poll(&mut wait_cx).is_pending(),
            "park_before_peak={park_before_peak}: suppressed retired replica drops must not wake waiters"
        );

        let d_replica = RequestEnd::kept_by_replica_of(&d_guard);
        assert_eq!(decode.load(), 2);
        engine.give_up(wait_ticket, ReleaseReason::ClientGone);

        let sides_new = Sides {
            published: [Arc::clone(&prefills), Arc::clone(&decodes)].map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let at_two = engine.place(&sides_new.request(false));
        let Ok(placed) = at_two else {
            panic!(
                "park_before_peak={park_before_peak}: parked decoder that dropped via listed replicas from 4 to 1 must reopen at 2: {at_two:?}"
            );
        };
        drop((placed, d_replica, d_guard, p_guard, sides_busy));
    }
}

#[tokio::test]
async fn repeated_relabels_keep_guard_acquisition_load_reads_o1() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let spec = putting_out(holding(
        presets,
        1,
        json!({
            "decode": [{
                "limit": 100,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "candidate.in_flight" }],
            }],
        }),
        8,
    ));

    let engine = counting_hosted(&spec);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let registry = WorkerRegistry::new();
    let reads = Arc::new(AtomicUsize::new(0));

    let mut raw = ready_decode("grpc://decode-relabel:9000");
    let reg_id = registry.register(Arc::clone(&raw)).expect("register");
    let mut wrapped = count_worker_reads(Arc::clone(&raw), Arc::clone(&reads));

    let mut pinned_guards = Vec::new();
    let mut reads_acquire_at_1 = 0;
    let mut reads_release_at_1 = 0;

    for i in 0..20_usize {
        let sides = Sides {
            published: [Arc::clone(&prefills), Arc::from([Arc::clone(&wrapped)])]
                .map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let (placed, _preempted) =
            engine.preemptible(|| engine.place(&sides.request(false)).map(Placement::kept));
        let pair =
            PlacedPair::by_engine(placed.expect("places"), Stated::nothing()).expect("placed pair");
        let p_guard = pair.prefill.guard(None);
        let d_guard = pair.decode.guard(None);
        pinned_guards.push((p_guard, d_guard));

        if i == 1 {
            reads.store(0, Ordering::SeqCst);
            let probe = WorkerLoadGuard::with_key(Arc::clone(&wrapped), None);
            reads_acquire_at_1 = reads.swap(0, Ordering::SeqCst);
            drop(probe);
            reads_release_at_1 = reads.swap(0, Ordering::SeqCst);
        }

        let next_raw: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::carrying(&raw)
                .label("rev", i.to_string())
                .build(),
        );
        assert!(registry.replace(&reg_id, Arc::clone(&next_raw)));
        raw = next_raw;
        wrapped = count_worker_reads(Arc::clone(&raw), Arc::clone(&reads));
    }

    let sides_final = Sides {
        published: [Arc::clone(&prefills), Arc::from([Arc::clone(&wrapped)])]
            .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let probe_place = engine
        .place(&sides_final.request(false))
        .expect("final relabel staffs")
        .kept();
    drop(probe_place);

    reads.store(0, Ordering::SeqCst);
    let probe_guard = WorkerLoadGuard::with_key(Arc::clone(&wrapped), None);
    let reads_acquire_at_20 = reads.swap(0, Ordering::SeqCst);
    drop(probe_guard);
    let reads_release_at_20 = reads.swap(0, Ordering::SeqCst);

    assert!(
        reads_acquire_at_20 == reads_acquire_at_1 && reads_acquire_at_20 <= 2,
        "guard acquisition load reads must stay O(1) across repeated relabels: after_1={reads_acquire_at_1}, after_20={reads_acquire_at_20}"
    );
    assert!(
        reads_release_at_20 == reads_release_at_1 && reads_release_at_20 <= 2,
        "guard release load reads must stay O(1) across repeated relabels: after_1={reads_release_at_1}, after_20={reads_release_at_20}"
    );

    drop((pinned_guards, sides_final));
}
