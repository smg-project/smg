//! `sent.in_flight` on the `prefill` role.

use std::{
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::{identity::basic::WorkerLoadGuard, test_support::without_runtime_state};

use super::{
    in_flight::{counting_hosted, counting_validated, recording_waker, zero_load_snapshot},
    put_out::putting_out,
    *,
};
use crate::{
    engine::{
        framework::admission::{
            at_the_in_flight_read,
            booked::tests::{on_worker_load, with_kept_locked},
        },
        in_process::{tickets::tests::at_the_wake_one, InFlightDrop},
    },
    tracking::{Placed, PlacedPair, Placement, RequestEnd, Stated, Unsent},
};

fn unobservable_sides() -> (Sides, Arc<dyn Worker>) {
    let observed = side("prefill", WorkerType::Prefill, 1);
    let prefill = without_runtime_state(Arc::clone(&observed[0]));
    let published = [
        Arc::from([Arc::clone(&prefill)]),
        side("decode", WorkerType::Decode, 1),
    ];
    let sides = Sides {
        published: published.map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    (sides, prefill)
}

struct ReopenSetup {
    engine: &'static InProcess,
    sides: Sides,
    prefill: Arc<dyn Worker>,
    primary: Arc<WorkerLoadGuard>,
    decode: Placed,
    ticket: Ticket,
}

fn reopen_engine() -> &'static InProcess {
    let load_limits = json!({
        "prefill": [{
            "limit": 3,
            "reopen_at_percent": 100,
            "metrics": [{ "name": "sent.in_flight" }]
        }]
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    counting_hosted(&holding(presets, 1, load_limits, 8))
}

fn reopen_setup_on(engine: &'static InProcess) -> ReopenSetup {
    let (sides, prefill) = unobservable_sides();

    let placement = engine.place(&sides.request(false)).expect("room");
    let placed = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
    let (worker, unsent, _) = placed.prefill.unsent();
    let mut unsent = unsent.expect("owed");
    let ahead = unsent.ahead(worker, None);
    let primary = Arc::new(unsent.sent(ahead));
    let classic1 = WorkerLoadGuard::with_key(Arc::clone(&prefill), None);
    let classic2 = WorkerLoadGuard::with_key(Arc::clone(&prefill), None);
    assert_eq!(prefill.load(), 3);

    let ticket = held_pair(engine, &sides);
    drop((classic1, classic2));
    assert_eq!(prefill.load(), 1);
    ReopenSetup {
        engine,
        sides,
        prefill,
        primary,
        decode: placed.decode,
        ticket,
    }
}

fn reopen_setup() -> ReopenSetup {
    reopen_setup_on(reopen_engine())
}

fn prefill_limit(limit: u32) -> PolicySpec {
    let load_limits = json!({
        "prefill": [{ "limit": limit, "metrics": [{ "name": "sent.in_flight" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    holding(presets, 1, load_limits, 8)
}

fn pair(
    engine: &'static InProcess,
    sides: &Sides,
    ticket: Option<Ticket>,
) -> Result<(Arc<dyn Worker>, Unsent, Placed), Unplaced> {
    let request = PlaceRequest {
        ticket,
        ..sides.request(false)
    };
    let placement = engine.place(&request)?;
    let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("a pair's two answers");
    let (worker, unsent, _) = pair.prefill.unsent();
    let unsent = unsent.expect("the engine is owed the pair's events");
    Ok((worker, unsent, pair.decode))
}

fn held_pair(engine: &'static InProcess, sides: &Sides) -> Ticket {
    match pair(engine, sides, None) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no prefill worker has room: {:?}", other.map(|_| ())),
    }
}

fn read(engine: &InProcess) -> f64 {
    stood(engine).0.concat().iter().sum()
}

#[tokio::test]
async fn a_pair_counts_once_on_its_prefill_from_its_pick_to_its_loads_drop() {
    let engine = counting_hosted(&prefill_limit(2));
    let sides = Sides::one_prefill();
    let prefill = Arc::clone(&sides.published[0].workers()[0]);
    let (worker, mut first, _first_decode) = pair(engine, &sides, None).expect("room");
    let (_, mut second, _second_decode) = pair(engine, &sides, None).expect("room");
    assert_eq!(
        (read(engine), prefill.load()),
        (2.0, 0),
        "each pair counts at its pick, by its booking"
    );
    let ticket = held_pair(engine, &sides);
    let load = first.ahead(Arc::clone(&worker), Some("key"));
    let other = second.ahead(Arc::clone(&worker), None);
    assert_eq!(
        (read(engine), prefill.load()),
        (2.0, 2),
        "a load takes its booking's unit: each pair still counts once"
    );
    assert_eq!(
        prefill.routing_key_inflight("key"),
        1,
        "under its route's key"
    );
    let load = first.sent(load);
    assert_eq!(
        (read(engine), prefill.load()),
        (2.0, 2),
        "a send moves no count"
    );

    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));
    engine.reported(
        &zero_load_snapshot(sides.published[0].workers()),
        Instant::now(),
    );
    assert_eq!(
        read(engine),
        2.0,
        "a zero-load report clears no live prefill guard"
    );
    assert!(!woke.0.load(Ordering::SeqCst));
    drop(load);
    assert_eq!((read(engine), prefill.load()), (1.0, 1));
    assert!(
        woke.0.load(Ordering::SeqCst),
        "the load's drop wakes the held pair"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let third = pair(engine, &sides, Some(ticket)).map(|_| ());
    assert!(third.is_ok(), "its turn came: {third:?}");
    drop((other, second));
}

#[tokio::test]
async fn a_prefill_load_dropped_unsent_leaves_its_pair_counted_until_its_release() {
    let engine = counting_hosted(&prefill_limit(1));
    let sides = Sides::one_prefill();
    let prefill = Arc::clone(&sides.published[0].workers()[0]);
    let (worker, mut unsent, decode) = pair(engine, &sides, None).expect("room");
    let ticket = held_pair(engine, &sides);
    drop(unsent.ahead(worker, None));
    assert_eq!(
        (read(engine), prefill.load()),
        (1.0, 0),
        "the unit is its booking's again"
    );
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending(), "no room opened");
    drop((unsent, decode));
    assert_eq!(read(engine), 0.0, "given up ahead of its send");
    assert_eq!(turn.await, Turn::Now);
}

#[test]
fn a_pair_under_no_limit_on_requests_in_flight_takes_a_plain_load() {
    let load_limits =
        json!({ "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = counting_hosted(&holding(presets, 1, load_limits, 8));
    let sides = Sides::one_prefill();
    let (worker, mut unsent, _decode) = pair(engine, &sides, None).expect("room");
    let load = unsent.ahead(worker, Some("key"));
    assert!(
        load.kept().is_none(),
        "nothing of the engine's rides on it ahead of its send"
    );
    assert_eq!(held(engine), (vec![1.0], 1), "its booking stands");
    let load = unsent.sent(load);
    assert_eq!(held(engine), (vec![1.0], 0), "its send is read once");
    drop(load);
}

#[tokio::test]
async fn no_prefill_worker_takes_a_pair_past_its_limit() {
    let engine = counting_hosted(&prefill_limit(1));
    let sides = Sides::two();
    let prefills = sides.published[0].workers();
    let in_flight = || [prefills[0].load(), prefills[1].load()];
    let mut placed = Vec::new();
    for _ in 0..2 {
        let (worker, mut unsent, decode) = pair(engine, &sides, None).expect("room");
        let load = unsent.ahead(Arc::clone(&worker), None);
        placed.push((worker, unsent.sent(load), decode));
    }
    assert_eq!(in_flight(), [1, 1], "one pair a worker");
    let ticket = held_pair(engine, &sides);
    let (freed, load, _decode) = placed.remove(0);
    drop(load);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (worker, mut unsent, _decode) = pair(engine, &sides, Some(ticket)).expect("its turn");
    let _load = unsent.ahead(Arc::clone(&worker), None);
    assert!(
        Arc::ptr_eq(&worker, &freed),
        "it takes the worker that has room"
    );
    assert_eq!(in_flight(), [1, 1]);
}

/// Unobservable worker with a chosen decode: the guard's own drop must wake without `say`.
#[tokio::test]
async fn a_prefill_guard_made_at_its_send_frees_its_place_at_its_drop() {
    let mut spec = prefill_limit(1);
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = counting_hosted(&spec);
    let (sides, prefill) = unobservable_sides();
    let placement = engine.place(&sides.request(true)).expect("room");
    assert!(placement.decode_chosen(), "decode stands chosen");
    let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("a pair's two answers");
    let load = pair.prefill.guard(None);
    assert_eq!((read(engine), prefill.load()), (1.0, 1));
    let ticket = held_pair(engine, &sides);
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    drop(load);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "the guard's drop wakes the held pair"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(pair.decode);
}

#[tokio::test]
async fn an_unsplit_pair_placement_guard_counts_once_and_wakes_on_drop() {
    let engine = counting_hosted(&prefill_limit(2));
    let sides = Sides::one_prefill();
    let prefill = Arc::clone(&sides.published[0].workers()[0]);

    let mut first = engine.place(&sides.request(false)).expect("room for first");
    let guard1 = first.guard_ahead(None);
    assert_eq!(
        (read(engine), prefill.load()),
        (1.0, 1),
        "unsplit guard_ahead transfers the prefill booking unit"
    );
    let mut second = engine
        .place(&sides.request(false))
        .expect("room for second");
    let guard2 = second.guard(None);
    assert_eq!((read(engine), prefill.load()), (2.0, 2));

    let ticket = held_pair(engine, &sides);
    first.sent(Side::Prefill);
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    drop(guard1);
    assert_eq!((read(engine), prefill.load()), (1.0, 1));
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping unsplit guard_ahead wakes the held pair"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop((guard2, first, second));

    let engine1 = counting_hosted(&prefill_limit(1));
    let sides1 = Sides::one_prefill();
    let prefill1 = Arc::clone(&sides1.published[0].workers()[0]);
    let unsent = engine1.place(&sides1.request(false)).expect("room");
    let ticket1 = held_pair(engine1, &sides1);
    drop(unsent.guard_ahead(None));
    assert_eq!((read(engine1), prefill1.load()), (1.0, 0));
    let mut turn1 = pin!(engine1.turn(ticket1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    drop(unsent);
    assert_eq!(turn1.await, Turn::Now);
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_counts_every_replica_for_preemption() {
    let load_limits = json!({
        "prefill": [{
            "limit": 2,
            "reopen_at_percent": 25,
            "metrics": [{ "name": "sent.in_flight" }]
        }]
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = counting_hosted(&putting_out(holding(presets, 1, load_limits, 4)));
    let sides = Sides::one_prefill();
    let prefill = Arc::clone(&sides.published[0].workers()[0]);

    let (victim, preempted) =
        engine.preemptible(|| engine.place(&sides.request(false)).map(Placement::kept));
    let preempted = preempted.expect("victim is listed");
    let pair =
        PlacedPair::by_engine(victim.expect("victim places"), Stated::nothing()).expect("pair");
    let (worker, unsent, _) = pair.prefill.unsent();
    let mut unsent = unsent.expect("owed");
    let ahead = unsent.ahead(Arc::clone(&worker), None);
    let primary = unsent.sent(ahead);
    let replica = RequestEnd::kept_by_replica_of(&primary);
    assert!(!RequestEnd::of(&replica).is_empty());
    assert_eq!((read(engine), prefill.load()), (2.0, 2));

    let high = PlaceRequest {
        priority: -5,
        ..sides.request(false)
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
        panic!("expected high-priority pair to wait at limit 2");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
        "both batch guards count toward live_guards so eviction reopens the worker"
    );

    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    drop(primary);
    assert_eq!(prefill.load(), 1);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!woke.0.load(Ordering::SeqCst));
    drop(replica);
    assert_eq!(prefill.load(), 0);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping the last batch replica wakes the evicted turn"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = engine.place(&PlaceRequest {
        ticket: Some(ticket),
        ..high
    });
    assert!(placed.is_ok(), "high-priority pair places at its turn");
    drop(pair.decode);
}

#[tokio::test]
async fn a_prefill_split_before_reload_wakes_new_in_flight_ticket_before_decode() {
    for with_gen1_admission in [true, false] {
        for via_send_guard in [false, true] {
            let mut gen1 = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
            gen1.plans.pd_pair.decode = DecodePick::AfterPrefill;
            if with_gen1_admission {
                let sent = json!({
                    "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }]
                });
                gen1 = holding(gen1, 1, sent, 8);
            }
            let mut gen2 = prefill_limit(1);
            gen2.generation = 2;
            gen2.plans.pd_pair.decode = DecodePick::AfterPrefill;

            let engine = counting_hosted(&gen1);
            let (sides, prefill) = unobservable_sides();

            let placement = engine.place(&sides.request(true)).expect("gen1 room");
            assert!(placement.decode_chosen(), "decode stands chosen");
            let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
            let load = if via_send_guard {
                let load = pair.prefill.guard(None);
                assert!(
                    !load.has_kept::<InFlightDrop>(|_| true),
                    "send guard relies on PlacementSide::drop rather than InFlightDrop"
                );
                load
            } else {
                let (worker, unsent, _) = pair.prefill.unsent();
                let mut unsent = unsent.expect("owed");
                let ahead = unsent.ahead(worker, None);
                unsent.sent(ahead)
            };
            assert_eq!(prefill.load(), 1);

            engine
                .apply(counting_validated(&gen2))
                .expect("gen2 applies");
            let ticket = held_pair(engine, &sides);
            let mut turn = pin!(engine.turn(ticket));
            let (woke, waker) = recording_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(turn.as_mut().poll(&mut cx).is_pending());

            drop(load);
            assert_eq!(prefill.load(), 0);
            assert!(
                woke.0.load(Ordering::SeqCst),
                "pre-reload prefill drop wakes gen2 ticket before decode (admitted={with_gen1_admission}, send_guard={via_send_guard})"
            );
            assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
            drop(pair.decode);
        }
    }
}

#[tokio::test]
async fn an_unsent_unobservable_prefill_ahead_wakes_ticket_after_disable_and_reenable() {
    let gen1 = prefill_limit(1);
    let mut gen2 = holding(
        PolicySpec::pair_presets("round_robin", "round_robin").expect("presets"),
        2,
        json!({ "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] }),
        8,
    );
    gen2.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let mut gen3 = prefill_limit(1);
    gen3.generation = 3;

    let engine = counting_hosted(&gen1);
    let (sides, prefill) = unobservable_sides();

    let placement = engine.place(&sides.request(false)).expect("gen1 room");
    let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
    let (worker, unsent, _) = pair.prefill.unsent();
    let mut unsent = unsent.expect("owed");

    engine
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    let ahead = unsent.ahead(worker, None);
    assert_eq!(prefill.load(), 1);
    drop((unsent, pair.decode));

    engine
        .apply(counting_validated(&gen3))
        .expect("gen3 applies");
    let ticket = held_pair(engine, &sides);
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(ahead);
    assert_eq!(prefill.load(), 0);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping abandoned unsent ahead guard wakes gen3 ticket"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_updates_without_locking_admitted_kept() {
    let engine = counting_hosted(&prefill_limit(2));
    let (sides, prefill) = unobservable_sides();

    let placement = engine.place(&sides.request(false)).expect("room");
    let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
    let (worker, unsent, _) = pair.prefill.unsent();
    let mut unsent = unsent.expect("owed");
    let ahead = unsent.ahead(worker, None);
    let primary = Arc::new(unsent.sent(ahead));
    assert_eq!(prefill.load(), 1);

    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    let room = admitted
        .room(document.spec.engine(), "batch", MODEL, Phase::Prefill)
        .expect("room exists");
    assert!(room.open(), "room is open before replica pushes load to 2");
    let primary_for_thread = Arc::clone(&primary);
    let (tx, rx) = mpsc::channel();
    let (outcome, handle) = with_kept_locked(admitted, || {
        let handle = thread::spawn(move || {
            let replica = RequestEnd::kept_by_replica_of(&primary_for_thread);
            let _ = tx.send(replica);
        });
        (rx.recv_timeout(Duration::from_secs(5)), handle)
    });
    let replica = outcome.expect("replica registration must not lock Admitted::kept");
    handle.join().expect("replica thread finishes");
    assert!(
        !room.open(),
        "replica registration must close the room before the next arrival"
    );
    assert_eq!((read(engine), prefill.load()), (2.0, 2));
    let _ticket = held_pair(engine, &sides);
    drop((replica, primary, pair.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_catches_judgment_unwind_and_registers_lease() {
    let load_limits = json!({
        "prefill": [{
            "limit": 2,
            "reopen_at_percent": 25,
            "metrics": [{ "name": "sent.in_flight" }]
        }]
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = counting_hosted(&putting_out(holding(presets, 1, load_limits, 4)));
    let (sides, _prefill) = unobservable_sides();

    let (victim, preempted) =
        engine.preemptible(|| engine.place(&sides.request(false)).map(Placement::kept));
    let preempted = preempted.expect("victim is listed");
    let pair =
        PlacedPair::by_engine(victim.expect("victim places"), Stated::nothing()).expect("pair");
    let (worker, unsent, _) = pair.prefill.unsent();
    let mut unsent = unsent.expect("owed");
    let ahead = unsent.ahead(worker, None);
    let primary = unsent.sent(ahead);

    let faults_before = engine.unheard();
    at_the_in_flight_read(|| panic!("simulated unwind during replica judgment"));
    let replica = RequestEnd::kept_by_replica_of(&primary);
    assert_eq!(
        engine.unheard(),
        faults_before + 1,
        "replica judgment unwind is caught and counted"
    );

    let high = PlaceRequest {
        priority: -5,
        ..sides.request(false)
    };
    let Err(Unplaced::Held(_ticket)) = engine.place(&high) else {
        panic!("expected high-priority pair to wait at limit 2");
    };
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        pin!(preempted.preempted()).poll(&mut noop_cx).is_ready(),
        "lease registration still ran after the caught unwind"
    );
    drop((replica, primary, pair.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_reopens_and_wakes_without_locking_admitted_kept() {
    let setup = reopen_setup();
    let mut turn = pin!(setup.engine.turn(setup.ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let document = setup.engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    let room = admitted
        .room(document.spec.engine(), "batch", MODEL, Phase::Prefill)
        .expect("room exists");
    assert!(!room.open(), "stale overload mark still closes room");
    let primary_for_thread = Arc::clone(&setup.primary);
    let (tx, rx) = mpsc::channel();
    let (outcome, handle) = with_kept_locked(admitted, || {
        let handle = thread::spawn(move || {
            let replica = RequestEnd::kept_by_replica_of(&primary_for_thread);
            let _ = tx.send(replica);
        });
        (rx.recv_timeout(Duration::from_secs(5)), handle)
    });
    let replica = outcome.expect("reopening wake must not lock Admitted::kept");
    handle.join().expect("replica thread finishes");
    assert_eq!(setup.prefill.load(), 2);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "indexed wake notifies waiting ticket without locking Admitted::kept"
    );
    assert!(
        !admitted.takes_owed(),
        "targeted replica wake leaves global Admitted::owes clear"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert!(
        pair(setup.engine, &setup.sides, Some(setup.ticket)).is_ok(),
        "woken ticket places in the reopened slot"
    );
    drop((replica, setup.primary, setup.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_revalidates_unobservable_load_under_ticket_lock() {
    let setup = reopen_setup();
    let mut turn = pin!(setup.engine.turn(setup.ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let race_guard: Arc<Mutex<Option<WorkerLoadGuard>>> = Arc::new(Mutex::new(None));
    let race_hook = Arc::clone(&race_guard);
    let prefill_hook = Arc::clone(&setup.prefill);
    at_the_wake_one(move || {
        let guard = WorkerLoadGuard::with_key(prefill_hook, None);
        *race_hook.lock() = Some(guard);
    });
    let replica = RequestEnd::kept_by_replica_of(&setup.primary);
    assert!(
        race_guard.lock().is_some(),
        "racing classic guard was acquired before wake_rooms locked the file"
    );
    assert_eq!(setup.prefill.load(), 3);
    assert!(
        !woke.0.load(Ordering::SeqCst) && turn.as_mut().poll(&mut cx).is_pending(),
        "revalidation under ticket lock must not grant Turn::Now at 3/3 load"
    );
    drop((race_guard, replica, setup.primary, setup.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_leaves_global_owes_clear_and_does_not_deadlock_waker() {
    struct DropGuardWaker {
        woke: AtomicBool,
        guard: Mutex<Option<WorkerLoadGuard>>,
    }
    impl Wake for DropGuardWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            let _ = self.guard.lock().take();
        }
    }

    let rt_handle = tokio::runtime::Handle::current();
    let (done_tx, done_rx) = mpsc::channel();
    let runner = thread::spawn(move || {
        let _enter = rt_handle.enter();
        let engine = reopen_engine();
        let other_published = [
            side("other-prefill", WorkerType::Prefill, 1),
            side("other-decode", WorkerType::Decode, 1),
        ];
        let other_prefill = Arc::clone(&other_published[0][0]);
        let other_sides = Sides {
            published: other_published.map(PublishedList::new),
            classes: PartnerClasses::number(1, [&[0_u32][..]]),
        };
        let other_req = PlaceRequest {
            model: "other-model",
            ..other_sides.request(false)
        };
        drop(engine.place(&other_req).expect("staffs observable model"));
        let other_guard = WorkerLoadGuard::with_key(other_prefill, None);

        let setup = reopen_setup_on(engine);
        let document = setup.engine.in_force();
        let admitted = document.spec.engine().admitted().expect("admission on");
        let _ = admitted.takes_owed();

        let drop_waker = Arc::new(DropGuardWaker {
            woke: AtomicBool::new(false),
            guard: Mutex::new(Some(other_guard)),
        });
        let waker = Waker::from(Arc::clone(&drop_waker));
        let mut turn = pin!(setup.engine.turn(setup.ticket));
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        let replica = RequestEnd::kept_by_replica_of(&setup.primary);
        assert!(drop_waker.woke.load(Ordering::SeqCst));
        assert!(drop_waker.guard.lock().is_none());
        assert!(!admitted.takes_owed());
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop((replica, setup.primary, setup.decode));
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("synchronous waker dropping an observable guard must not deadlock wake_rooms");
    runner.join().expect("runner thread finishes");
}

fn two_room_engine() -> &'static InProcess {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "admissions": {
            "high_cap": {
                "load_limits": {
                    "prefill": [{
                        "limit": 4,
                        "reopen_at_percent": 100,
                        "metrics": [{ "name": "sent.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            },
            "low_cap": {
                "load_limits": {
                    "prefill": [{
                        "limit": 3,
                        "reopen_at_percent": 100,
                        "metrics": [{ "name": "sent.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [
            {
                "match": { "model": "model-a" },
                "plan": "pd-pair",
                "profile": { "prefill": "rr", "decode": "rr" },
                "admission": "high_cap"
            },
            {
                "match": { "model": "model-b" },
                "plan": "pd-pair",
                "profile": { "prefill": "rr", "decode": "rr" },
                "admission": "low_cap"
            }
        ]
    }))
    .expect("two-admission spec");
    counting_hosted(&spec)
}

fn shared_two_room_sides() -> (Arc<dyn Worker>, Sides, Sides) {
    let observed = side("prefill", WorkerType::Prefill, 1);
    let prefill = without_runtime_state(Arc::clone(&observed[0]));
    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
    let decodes = side("decode", WorkerType::Decode, 1);
    let make = || Sides {
        published: [
            PublishedList::new(Arc::clone(&prefills)),
            PublishedList::new(Arc::clone(&decodes)),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    (prefill, make(), make())
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_wakes_second_room_reopened_during_locked_revalidation() {
    let engine = two_room_engine();
    let (prefill, sides_a, sides_b) = shared_two_room_sides();
    let req_a = || PlaceRequest {
        model: "model-a",
        ..sides_a.request(false)
    };
    let req_b = || PlaceRequest {
        model: "model-b",
        ..sides_b.request(false)
    };

    drop(engine.place(&req_b()).expect("staffs low_cap"));
    let placement = engine.place(&req_a()).expect("staffs high_cap");
    let placed = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
    let (worker, unsent, _) = placed.prefill.unsent();
    let mut unsent = unsent.expect("owed");
    let ahead = unsent.ahead(worker, None);
    let primary = unsent.sent(ahead);
    let classic1 = WorkerLoadGuard::with_key(Arc::clone(&prefill), None);
    let classic2 = WorkerLoadGuard::with_key(Arc::clone(&prefill), None);
    let classic3 = Arc::new(Mutex::new(Some(WorkerLoadGuard::with_key(
        Arc::clone(&prefill),
        None,
    ))));
    assert_eq!(prefill.load(), 4);

    let Err(Unplaced::Held(ticket_a)) = engine.place(&req_a()) else {
        panic!("model-a must hold at 4/4");
    };
    let Err(Unplaced::Held(ticket_b)) = engine.place(&req_b()) else {
        panic!("model-b must hold at 4/3");
    };
    let mut turn_a = pin!(engine.turn(ticket_a));
    let mut turn_b = pin!(engine.turn(ticket_b));
    let (woke_a, waker_a) = recording_waker();
    let (woke_b, waker_b) = recording_waker();
    let mut cx_a = Context::from_waker(&waker_a);
    let mut cx_b = Context::from_waker(&waker_b);
    assert!(turn_a.as_mut().poll(&mut cx_a).is_pending());
    assert!(turn_b.as_mut().poll(&mut cx_b).is_pending());

    drop((classic1, classic2));
    assert_eq!(prefill.load(), 2);

    let classic3_hook = Arc::clone(&classic3);
    at_the_wake_one(move || {
        let _ = classic3_hook.lock().take();
    });
    let replica = RequestEnd::kept_by_replica_of(&primary);
    assert!(
        classic3.lock().is_none(),
        "hook dropped classic3 at wake_rooms"
    );
    assert_eq!(prefill.load(), 2);
    assert!(
        woke_a.0.load(Ordering::SeqCst)
            && turn_a.as_mut().poll(&mut cx_a) == Poll::Ready(Turn::Now),
        "high_cap (limit 4) must wake"
    );
    assert!(
        woke_b.0.load(Ordering::SeqCst)
            && turn_b.as_mut().poll(&mut cx_b) == Poll::Ready(Turn::Now),
        "low_cap (limit 3) reopened during locked revalidation must also wake"
    );
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    assert!(!admitted.takes_owed());
    drop((replica, primary, placed.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_wakes_ticket_after_post_cas_unwind() {
    let setup = reopen_setup();
    let mut turn = pin!(setup.engine.turn(setup.ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let document = setup.engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    let _ = admitted.takes_owed();
    let faults_before = setup.engine.unheard();
    at_the_in_flight_read(|| {
        at_the_in_flight_read(|| panic!("simulated post-CAS unwind on second live-load read"));
    });
    let replica = RequestEnd::kept_by_replica_of(&setup.primary);
    assert_eq!(setup.engine.unheard(), faults_before + 1);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "reopening restored during post-CAS unwind still wakes waiting ticket"
    );
    assert!(
        !admitted.takes_owed(),
        "unwind wake is recorded locally without setting global Admitted::owes"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert!(
        pair(setup.engine, &setup.sides, Some(setup.ticket)).is_ok(),
        "woken ticket places in the restored slot"
    );
    drop((replica, setup.primary, setup.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_keeps_ticket_pending_on_worker_load_panic() {
    let setup = reopen_setup();
    let mut turn = pin!(setup.engine.turn(setup.ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let panic_hook = on_worker_load(|_| panic!("worker load read panics"));
    let replica = RequestEnd::kept_by_replica_of(&setup.primary);
    assert_eq!(setup.prefill.load(), 2);
    assert!(
        !woke.0.load(Ordering::SeqCst) && turn.as_mut().poll(&mut cx).is_pending(),
        "contained Worker::load panic reads full sentinel and keeps ticket pending"
    );

    drop(panic_hook);
    setup.engine.sweep(Instant::now());
    assert!(
        woke.0.load(Ordering::SeqCst) && turn.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
        "healthy restate wakes the ticket once Worker::load recovers"
    );
    drop((replica, setup.primary, setup.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_defers_room_with_unverified_second_unobservable_worker() {
    let engine = two_room_engine();
    let observed = side("prefill", WorkerType::Prefill, 2);
    let shared = without_runtime_state(Arc::clone(&observed[0]));
    let second = without_runtime_state(Arc::clone(&observed[1]));
    let decodes = side("decode", WorkerType::Decode, 1);
    let sides_a = Sides {
        published: [
            PublishedList::new(Arc::from([Arc::clone(&shared)])),
            PublishedList::new(Arc::clone(&decodes)),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let sides_b = Sides {
        published: [
            PublishedList::new(Arc::from([Arc::clone(&shared), Arc::clone(&second)])),
            PublishedList::new(decodes),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]]),
    };
    let req_a = || PlaceRequest {
        model: "model-a",
        ..sides_a.request(false)
    };
    let req_b = || PlaceRequest {
        model: "model-b",
        ..sides_b.request(false)
    };

    drop(engine.place(&req_b()).expect("staffs low_cap"));
    let placement = engine.place(&req_a()).expect("staffs high_cap");
    let placed = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
    let (worker, unsent, _) = placed.prefill.unsent();
    let mut unsent = unsent.expect("owed");
    let ahead = unsent.ahead(worker, None);
    let primary = unsent.sent(ahead);
    let classic1 = WorkerLoadGuard::with_key(Arc::clone(&shared), None);
    let classic2 = WorkerLoadGuard::with_key(Arc::clone(&shared), None);
    let classic3 = Arc::new(Mutex::new(Some(WorkerLoadGuard::with_key(
        Arc::clone(&shared),
        None,
    ))));
    let w2_g1 = WorkerLoadGuard::with_key(Arc::clone(&second), None);
    let w2_g2 = WorkerLoadGuard::with_key(Arc::clone(&second), None);
    let w2_temp = WorkerLoadGuard::with_key(Arc::clone(&second), None);
    assert_eq!(shared.load(), 4);
    assert_eq!(second.load(), 3);

    let Err(Unplaced::Held(ticket_a)) = engine.place(&req_a()) else {
        panic!("model-a must hold at 4/4");
    };
    let Err(Unplaced::Held(ticket_b1)) = engine.place(&req_b()) else {
        panic!("first model-b request must hold at 4/3 and 3/3");
    };
    let Err(Unplaced::Held(ticket_b2)) = engine.place(&req_b()) else {
        panic!("second model-b request must hold");
    };
    let mut turn_a = pin!(engine.turn(ticket_a));
    let mut turn_b1 = pin!(engine.turn(ticket_b1));
    let mut turn_b2 = pin!(engine.turn(ticket_b2));
    let (woke_a, waker_a) = recording_waker();
    let (_, waker_b1) = recording_waker();
    let (woke_b2, waker_b2) = recording_waker();
    let mut cx_a = Context::from_waker(&waker_a);
    let mut cx_b1 = Context::from_waker(&waker_b1);
    let mut cx_b2 = Context::from_waker(&waker_b2);
    assert!(turn_a.as_mut().poll(&mut cx_a).is_pending());
    assert!(turn_b1.as_mut().poll(&mut cx_b1).is_pending());
    assert!(turn_b2.as_mut().poll(&mut cx_b2).is_pending());

    drop(w2_temp);
    engine.sweep(Instant::now());
    assert_eq!(
        turn_b1.as_mut().poll(&mut cx_b1),
        Poll::Ready(Turn::Now),
        "second worker at 2/3 grants one outstanding turn"
    );
    assert!(turn_b2.as_mut().poll(&mut cx_b2).is_pending());

    drop((classic1, classic2));
    let classic3_hook = Arc::clone(&classic3);
    let w2_fill: Arc<Mutex<Option<WorkerLoadGuard>>> = Arc::new(Mutex::new(None));
    let w2_fill_hook = Arc::clone(&w2_fill);
    let second_hook = Arc::clone(&second);
    at_the_wake_one(move || {
        let _ = classic3_hook.lock().take();
        *w2_fill_hook.lock() = Some(WorkerLoadGuard::with_key(second_hook, None));
    });
    let replica = RequestEnd::kept_by_replica_of(&primary);
    assert!(classic3.lock().is_none());
    assert!(w2_fill.lock().is_some());
    assert_eq!(shared.load(), 2);
    assert_eq!(second.load(), 3);
    assert!(
        woke_a.0.load(Ordering::SeqCst)
            && turn_a.as_mut().poll(&mut cx_a) == Poll::Ready(Turn::Now),
        "single-worker high_cap still wakes immediately"
    );
    assert!(
        !woke_b2.0.load(Ordering::SeqCst) && turn_b2.as_mut().poll(&mut cx_b2).is_pending(),
        "low_cap with an unverified second worker must not grant a second turn while one is out"
    );
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    assert!(!admitted.takes_owed());

    engine.sweep(Instant::now());
    assert!(
        turn_b2.as_mut().poll(&mut cx_b2).is_pending(),
        "sweep observes second worker at 3/3 and keeps ticket_b2 pending while turn_b1 is out"
    );
    let _ = w2_fill.lock().take();
    engine.sweep(Instant::now());
    assert_eq!(
        turn_b2.as_mut().poll(&mut cx_b2),
        Poll::Ready(Turn::Now),
        "once second worker drops to 2/3, sweep refreshes low_cap and wakes ticket_b2"
    );
    drop((w2_g1, w2_g2, replica, primary, placed.decode));
}

#[tokio::test]
async fn a_replicated_prefill_batch_guard_withholds_unvalidated_room_on_locked_revalidation_unwind()
{
    let setup = reopen_setup();
    let mut turn = pin!(setup.engine.turn(setup.ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let faults_before = setup.engine.unheard();
    let race_guard: Arc<Mutex<Option<WorkerLoadGuard>>> = Arc::new(Mutex::new(None));
    let race_hook = Arc::clone(&race_guard);
    let prefill_hook = Arc::clone(&setup.prefill);
    at_the_wake_one(move || {
        *race_hook.lock() = Some(WorkerLoadGuard::with_key(prefill_hook, None));
        at_the_in_flight_read(|| panic!("unwind during locked revalidation"));
    });
    let replica = RequestEnd::kept_by_replica_of(&setup.primary);
    assert_eq!(setup.engine.unheard(), faults_before + 1);
    assert_eq!(setup.prefill.load(), 3);
    assert!(
        !woke.0.load(Ordering::SeqCst) && turn.as_mut().poll(&mut cx).is_pending(),
        "locked revalidation unwind must withhold unvalidated room instead of failing open at 3/3"
    );
    let _ = race_guard.lock().take();
    setup.engine.sweep(Instant::now());
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "stale mark clears on sweep once load drops below limit"
    );
    drop((replica, setup.primary, setup.decode));

    let engine = two_room_engine();
    let (prefill, sides_a, sides_b) = shared_two_room_sides();
    let req_a = || PlaceRequest {
        model: "model-a",
        ..sides_a.request(false)
    };
    let req_b = || PlaceRequest {
        model: "model-b",
        ..sides_b.request(false)
    };
    drop(engine.place(&req_b()).expect("staffs low_cap"));
    let placement = engine.place(&req_a()).expect("staffs high_cap");
    let placed = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
    let (worker, unsent, _) = placed.prefill.unsent();
    let mut unsent = unsent.expect("owed");
    let ahead = unsent.ahead(worker, None);
    let primary = unsent.sent(ahead);
    let g1 = WorkerLoadGuard::with_key(Arc::clone(&prefill), None);
    let g2 = WorkerLoadGuard::with_key(Arc::clone(&prefill), None);
    let g3 = WorkerLoadGuard::with_key(Arc::clone(&prefill), None);
    let Err(Unplaced::Held(ticket_a)) = engine.place(&req_a()) else {
        panic!("model-a must hold at 4/4");
    };
    let Err(Unplaced::Held(ticket_b)) = engine.place(&req_b()) else {
        panic!("model-b must hold at 4/3");
    };
    let mut turn_a = pin!(engine.turn(ticket_a));
    let mut turn_b = pin!(engine.turn(ticket_b));
    let (_, waker_a) = recording_waker();
    let (_, waker_b) = recording_waker();
    let mut cx_a = Context::from_waker(&waker_a);
    let mut cx_b = Context::from_waker(&waker_b);
    assert!(turn_a.as_mut().poll(&mut cx_a).is_pending());
    assert!(turn_b.as_mut().poll(&mut cx_b).is_pending());

    drop((g1, g2, g3));
    let faults_before = engine.unheard();
    at_the_wake_one(|| {
        at_the_in_flight_read(|| panic!("unwind one room during locked revalidation"));
    });
    let replica = RequestEnd::kept_by_replica_of(&primary);
    assert_eq!(engine.unheard(), faults_before + 1);
    let a_ready = turn_a.as_mut().poll(&mut cx_a) == Poll::Ready(Turn::Now);
    let b_ready = turn_b.as_mut().poll(&mut cx_b) == Poll::Ready(Turn::Now);
    assert!(
        a_ready ^ b_ready,
        "unvalidated room must be withheld while sibling room with clean revalidation wakes (a={a_ready}, b={b_ready})"
    );
    engine.sweep(Instant::now());
    assert!(
        (a_ready || turn_a.as_mut().poll(&mut cx_a) == Poll::Ready(Turn::Now))
            && (b_ready || turn_b.as_mut().poll(&mut cx_b) == Poll::Ready(Turn::Now)),
        "withheld room recovers on sweep"
    );
    drop((replica, primary, placed.decode));
}
