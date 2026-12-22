//! Multi-pool `candidate.in_flight` on the `decode` role (and alongside `prefill`).

use std::{
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::Instant,
};

use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker, WorkerLoadGuard},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    test_support::{no_health_check, without_runtime_state},
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use super::{
    in_flight::{counting_hosted, counting_validated, recording_waker, zero_load_snapshot},
    put_out::putting_out,
    *,
};
use crate::{
    engine::{
        decision::{Pair, Target},
        framework::admission::{booked::tests::records, on_worker_load},
    },
    tracking::{PlacedPair, Placement, Stated},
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
