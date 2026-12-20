//! `sent.in_flight` on the `prefill` role.

use std::{
    future::Future,
    pin::pin,
    sync::atomic::Ordering,
    task::{Context, Poll, Waker},
};

use super::{
    in_flight::{counting_hosted, recording_waker, zero_load_snapshot},
    *,
};
use crate::tracking::{Placed, PlacedPair, Stated, Unsent};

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
    let engine = counting_hosted(&prefill_limit(1));
    let observed = side("prefill", WorkerType::Prefill, 1);
    let prefill = smg_worker::test_support::without_runtime_state(Arc::clone(&observed[0]));
    let published = [
        Arc::from([Arc::clone(&prefill)]),
        side("decode", WorkerType::Decode, 1),
    ];
    let sides = Sides {
        published: published.map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let placement = engine.place(&sides.request(true)).expect("room");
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
