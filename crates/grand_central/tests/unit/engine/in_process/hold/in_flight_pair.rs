//! `candidate.in_flight` on the `prefill` role.

use std::{
    future::Future,
    pin::pin,
    sync::{atomic::Ordering, mpsc},
    task::{Context, Poll, Waker},
    thread,
    time::Duration,
};

use smg_worker::identity::basic::WorkerLoadGuard;

use super::{
    in_flight::{counting_hosted, counting_validated, recording_waker, zero_load_snapshot},
    put_out::putting_out,
    *,
};
use crate::{
    engine::framework::admission::{at_the_in_flight_read, booked::tests::with_kept_locked},
    tracking::{Placed, PlacedPair, Placement, RequestEnd, Stated, Unsent},
};

fn unobservable_sides() -> (Sides, Arc<dyn Worker>) {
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
    (sides, prefill)
}

fn prefill_limit(limit: u32) -> PolicySpec {
    let load_limits = json!({
        "prefill": [{ "limit": limit, "metrics": [{ "name": "candidate.in_flight" }] }],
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
    let (freed, load, _decode) = placed.remove(1);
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
            "metrics": [{ "name": "candidate.in_flight" }]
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
    for (with_gen1_admission, after_prefill) in [(true, true), (false, true), (false, false)] {
        let mut gen1 = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        if after_prefill {
            gen1.plans.pd_pair.decode = DecodePick::AfterPrefill;
        }
        if with_gen1_admission {
            let sent = json!({
                "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }]
            });
            gen1 = holding(gen1, 1, sent, 8);
        }
        let mut gen2 = prefill_limit(1);
        gen2.generation = 2;
        if after_prefill {
            gen2.plans.pd_pair.decode = DecodePick::AfterPrefill;
        }

        let engine = counting_hosted(&gen1);
        let (sides, prefill) = unobservable_sides();

        let placement = engine
            .place(&sides.request(after_prefill))
            .expect("gen1 room");
        assert_eq!(placement.decode_chosen(), after_prefill);
        assert_eq!(
            placement.owes_events(),
            with_gen1_admission || after_prefill
        );
        let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
        assert_eq!(
            pair.prefill.tells_end(),
            with_gen1_admission || after_prefill
        );
        let (worker, unsent, _) = pair.prefill.unsent();
        let load = match unsent {
            Some(mut unsent) => {
                let ahead = unsent.ahead(worker, None);
                unsent.sent(ahead)
            }
            None => WorkerLoadGuard::with_key(worker, None),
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
            "pre-reload prefill drop wakes gen2 ticket before decode (admitted={with_gen1_admission}, after_prefill={after_prefill})"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(pair.decode);
    }

    let plain = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = counting_hosted(&plain);
    let obs_sides = Sides::one_prefill();
    let obs_pair = PlacedPair::by_engine(
        engine.place(&obs_sides.request(false)).expect("obs room"),
        Stated::nothing(),
    )
    .expect("obs pair");
    assert!(
        obs_pair.prefill.unsent().1.is_none(),
        "observable BasicWorker unleased prefill carries no DropOnly wrapper"
    );

    let (unobs_sides, prefill) = unobservable_sides();
    let unobs_pair = PlacedPair::by_engine(
        engine
            .place(&unobs_sides.request(false))
            .expect("unobs room"),
        Stated::nothing(),
    )
    .expect("unobs pair");
    let (worker, unsent, _) = unobs_pair.prefill.unsent();
    let primary = unsent.expect("drop target").ahead(worker, None);
    let replica = RequestEnd::kept_by_replica_of(&primary);
    assert_eq!(prefill.load(), 2);

    let mut gen2 = prefill_limit(1);
    gen2.generation = 2;
    engine
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    let ticket = held_pair(engine, &unobs_sides);
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(primary);
    assert_eq!(prefill.load(), 1);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    drop(replica);
    assert_eq!(prefill.load(), 0);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping last replica of unleased pre-reload prefill wakes gen2 ticket"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop((obs_pair.decode, unobs_pair.decode));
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
async fn prefill_only_single_uses_pd_pair_prefill_limits_independent_of_decode_and_survives_reload()
{
    let both_limits = |generation: u64| {
        let mut spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": generation,
            "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
            "profiles": {
                "p": { "filter": ["healthy"], "pick": "round-robin" },
                "s": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "admissions": {
                "gate": {
                    "load_limits": {
                        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 5 },
                        "queues": [{ "size": 4, "timeout_ms": 60_000 }]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "p", "decode": "p" }, "admission": "gate" },
                { "match": { "model": "*" }, "profile": "s" }
            ]
        }))
        .expect("pd-pair + single spec");
        spec.generation = generation;
        spec
    };

    let engine = counting_hosted(&both_limits(1));
    let prefills = PublishedList::new(side("prefill", WorkerType::Prefill, 1));
    let prefill_req = |ticket: Option<Ticket>| PlaceRequest {
        prefill_only: true,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };

    // 1) Passes with zero decode workers and places under the pd-pair prefill profile (`p`), not `s`.
    let first = engine
        .place(&prefill_req(None))
        .expect("first prefill-only passes with no decode workers");
    assert!(first.decode.is_none());
    assert_eq!(first.profile, "p");
    let first_placed = Placed::try_from(first).expect("single placement");
    let (w, unsent, _) = first_placed.unsent();
    let mut unsent = unsent.expect("owed prefill-only send");
    let ahead = unsent.ahead(w, None);
    let sent_first = unsent.sent(ahead);

    // 2) Second prefill-only request holds on `load_limits.prefill`.
    let ticket = match engine.place(&prefill_req(None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("second prefill-only must hold: {:?}", other.map(|_| ())),
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    // 3) Reloading the spec keeps the held ticket in the `Phase::Prefill` room (`InForce::room`).
    engine
        .apply(counting_validated(&both_limits(2)))
        .expect("gen2 applies");
    assert!(
        turn.as_mut().poll(&mut cx).is_pending(),
        "reload must keep held prefill-only ticket rather than shedding it"
    );

    // 4) Even if an empty decode list joins (unstaffed decode), prefill-only stays held on full prefill.
    let empty_decode_sides = Sides {
        published: [
            PublishedList::new(Arc::clone(prefills.workers())),
            PublishedList::new(Arc::from([])),
        ],
        classes: PartnerClasses::number(0, [&[][..]]),
    };
    let _ = engine.place(&empty_decode_sides.request(false));
    assert!(
        turn.as_mut().poll(&mut cx).is_pending(),
        "empty decode pool must not wake a ticket waiting on full prefill"
    );
    assert!(
        matches!(engine.place(&prefill_req(None)), Err(Unplaced::Held(_))),
        "new prefill-only arrival must still hold when prefill is full even if decode is unstaffed"
    );

    // 5) Completing the first prefill-only placement wakes the held ticket.
    drop(sent_first);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

#[test]
fn prefill_only_single_supports_manual_profile_and_sessions_on_pd_pair() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-session"],
            "routing_key": { "sources": [{ "header": "x-session" }] }
        },
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "manual" },
            "d": { "filter": ["healthy"], "pick": "round-robin" },
            "s": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "sessions": { "sticky": { "ttl_s": 60 } },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "d" },
                "sessions": "sticky"
            },
            { "match": { "model": "*" }, "profile": "s" }
        ]
    }))
    .expect("manual pd-pair spec");
    let engine = counting_hosted(&spec);
    let prefills = PublishedList::new(side("prefill", WorkerType::Prefill, 2));

    let unkeyed = PlaceRequest {
        prefill_only: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };
    let placed = engine
        .place(&unkeyed)
        .expect("unkeyed manual prefill-only picks a worker");
    assert_eq!(placed.profile, "p");

    let headers = [("x-session", "sticky-caller")];
    let keyed = PlaceRequest {
        prefill_only: true,
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };
    let first = engine.place(&keyed).expect("first keyed prefill-only");
    let second = engine.place(&keyed).expect("second keyed prefill-only");
    assert_eq!(first.profile, "p");
    assert!(
        Arc::ptr_eq(&first.worker, &second.worker),
        "keyed prefill-only must stick to the same prefill worker"
    );
}

#[tokio::test]
async fn prefill_only_held_ticket_with_zero_body_tokens_returns_under_estimated_rate_limit() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "rate_limits": [
                    { "by": "admission", "requests_per_minute": 2, "mode": "enforce" },
                    { "by": "admission", "uncached_tokens_per_minute": 10_000, "cached_tokens_per_minute": 10_000, "mode": "enforce" }
                ],
                "load_limits": {
                    "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "size": 4, "timeout_ms": 60_000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "p", "decode": "p" }, "admission": "gate" }
        ]
    }))
    .expect("estimated rate limit pd-pair spec");
    let engine = counting_hosted(&spec);
    let prefills = PublishedList::new(side("prefill", WorkerType::Prefill, 1));
    let req = |ticket: Option<Ticket>| PlaceRequest {
        prefill_only: true,
        body_tokens: 0,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };

    let first = Placed::try_from(engine.place(&req(None)).expect("first passes")).expect("single");
    let (w, unsent, _) = first.unsent();
    let mut unsent = unsent.expect("owed prefill send");
    let ahead = unsent.ahead(w, None);
    let sent_first = unsent.sent(ahead);

    let ticket = match engine.place(&req(None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("second must hold: {:?}", other.map(|_| ())),
    };
    let mut turn = pin!(engine.turn(ticket));
    let (_, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(sent_first);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let returned = engine
        .place(&req(Some(ticket)))
        .expect("returning zero-body-token prefill-only ticket must not double-charge FlowLimit");
    assert_eq!(returned.profile, "p");
}

#[tokio::test]
async fn prefill_only_low_priority_is_preemptible_and_high_priority_preempts_without_decode() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [
                        { "priority": -1, "size": 4, "timeout_ms": 60_000, "can_preempt": true },
                        { "priority": -11, "size": 4, "timeout_ms": 60_000, "preemptible": "before_first_byte" }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "p", "decode": "p" }, "admission": "gate" }
        ]
    }))
    .expect("preemptible pd-pair spec");
    let engine = counting_hosted(&spec);
    let prefills = PublishedList::new(side("prefill", WorkerType::Prefill, 1));
    let req = |priority: i32, ticket: Option<Ticket>| PlaceRequest {
        prefill_only: true,
        priority,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };

    let (low_res, low_wait) = engine.preemptible(|| engine.place(&req(-100, None)));
    let low_wait = low_wait.expect("low-priority prefill-only arrival must be listed preemptible");
    let low_placed = Placed::try_from(low_res.expect("low passes")).expect("single");
    let (w, unsent, _) = low_placed.unsent();
    let mut unsent = unsent.expect("owed prefill send");
    let ahead = unsent.ahead(w, None);
    let sent_low = unsent.sent(ahead);

    let high_ticket = match engine.place(&req(-5, None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("high must hold while prefill full: {:?}", other.map(|_| ())),
    };
    assert!(
        !low_wait.first_byte(),
        "high-priority prefill-only must evict low-priority prefill-only even with decode empty"
    );

    let mut turn = pin!(engine.turn(high_ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    drop(sent_low);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&req(-5, Some(high_ticket)))
            .expect("high passes"),
    );

    // Also verify preemption works when decode is staffed and full (1/1) while prefill is full (2/2).
    let full_decode_spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [
                        { "priority": -1, "size": 4, "timeout_ms": 60_000, "can_preempt": true },
                        { "priority": -11, "size": 4, "timeout_ms": 60_000, "preemptible": "before_first_byte" }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "p", "decode": "p" }, "admission": "gate" }
        ]
    }))
    .expect("full-decode preemptible pd-pair spec");
    let engine = counting_hosted(&full_decode_spec);
    let sides = Sides::one_prefill();
    let prefills = PublishedList::new(Arc::clone(sides.published[0].workers()));
    let pair_placed = PlacedPair::by_engine(
        engine
            .place(&sides.request(false))
            .expect("pair fills decode"),
        Stated::nothing(),
    )
    .expect("pair");
    let (pw, pu, _) = pair_placed.prefill.unsent();
    let mut pu = pu.expect("owed pair prefill");
    let pa = pu.ahead(pw, None);
    let _sent_pair_prefill = pu.sent(pa);
    let (dw, du, _) = pair_placed.decode.unsent();
    let mut du = du.expect("owed pair decode");
    let da = du.ahead(dw, None);
    let _sent_pair_decode = du.sent(da);

    let req2 = |priority: i32| PlaceRequest {
        prefill_only: true,
        priority,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };
    let (low2, low2_wait) = engine.preemptible(|| engine.place(&req2(-100)));
    let low2_wait = low2_wait.expect("low prefill-only listed even with decode full");
    let low2_placed = Placed::try_from(low2.expect("low passes on open prefill")).expect("single");
    let (lw, lu, _) = low2_placed.unsent();
    let mut lu = lu.expect("owed low prefill");
    let la = lu.ahead(lw, None);
    let _sent_low2 = lu.sent(la);

    assert!(matches!(engine.place(&req2(-5)), Err(Unplaced::Held(_))));
    assert!(
        !low2_wait.first_byte(),
        "high-priority prefill-only must evict low-priority prefill-only even when decode is full"
    );
}

#[tokio::test]
async fn prefill_only_held_ticket_stays_held_across_decode_snapshot_drop() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "size": 4, "timeout_ms": 60_000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "p", "decode": "p" }, "admission": "gate" }
        ]
    }))
    .expect("both-pools pd-pair spec");
    let engine = counting_hosted(&spec);
    let sides = Sides::one_prefill();
    let prefills = PublishedList::new(Arc::clone(sides.published[0].workers()));

    // Staff both prefill and decode pools via one completed pair.
    drop(engine.place(&sides.request(false)).expect("warm pair"));

    let prefill_req = |ticket: Option<Ticket>| PlaceRequest {
        prefill_only: true,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };
    let first =
        Placed::try_from(engine.place(&prefill_req(None)).expect("first passes")).expect("single");
    let (w, unsent, _) = first.unsent();
    let mut unsent = unsent.expect("owed prefill send");
    let ahead = unsent.ahead(w, None);
    let sent_first = unsent.sent(ahead);

    let ticket = match engine.place(&prefill_req(None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("second must hold: {:?}", other.map(|_| ())),
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    // Drop decode's PublishedList (prefill stays alive) and sweep upkeep.
    drop(sides);
    engine.sweep(Instant::now());
    assert!(
        turn.as_mut().poll(&mut cx).is_pending(),
        "decode snapshot drop must not wake a prefill-only ticket held on a full prefill pool"
    );
    let document = engine.in_force();
    let room = document
        .spec
        .engine()
        .admitted()
        .expect("admitted")
        .room(document.spec.engine(), "gate", MODEL, Phase::Prefill)
        .expect("prefill room");
    assert!(
        room.unlisted(),
        "prefill-only wake check must not consume decode's UNLISTED bit"
    );

    drop(sent_first);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
}

#[test]
fn prefill_only_single_preserves_sessions_on_large_round_robin_pool() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-session"],
            "routing_key": { "sources": [{ "header": "x-session" }] }
        },
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "round-robin" },
            "d": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "sessions": { "sticky": { "ttl_s": 60 } },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "d" },
                "sessions": "sticky"
            }
        ]
    }))
    .expect("large-pool sessions pd-pair spec");
    let engine = counting_hosted(&spec);
    let prefills = PublishedList::new(side("prefill", WorkerType::Prefill, 16));
    let headers = [("x-session", "sticky-large")];
    let keyed = PlaceRequest {
        prefill_only: true,
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    };
    let first = engine.place(&keyed).expect("first keyed");
    let second = engine.place(&keyed).expect("second keyed");
    assert_eq!(first.profile, "p");
    assert!(
        Arc::ptr_eq(&first.worker, &second.worker),
        "keyed prefill-only on 16-worker round-robin pool must keep session stickiness ({} vs {})",
        first.worker.url(),
        second.worker.url()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn prefill_only_first_fit_and_best_fit_ignore_decode_usable_gate_without_queued_pair() {
    use crate::{
        engine::{framework::admission::booked::PREFILL_ONLY, Prompt},
        tracking::lease::{Outcome, Side, TransportClass},
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let (tok1, tok10, tok20, tok35, tok40, tok60, tok80, tok90) = (
        vec![1_u32; 1],
        vec![1_u32; 10],
        vec![1_u32; 20],
        vec![1_u32; 35],
        vec![1_u32; 40],
        vec![1_u32; 60],
        vec![1_u32; 80],
        vec![1_u32; 90],
    );

    let setup = |order: &str| {
        let spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
            "profiles": {
                "p": {
                    "sent_report_delay_ms": 60_000,
                    "filter": ["healthy"],
                    "pick": "round-robin"
                }
            },
            "admissions": {
                "gate": {
                    "load_limits": {
                        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }],
                        "decode": [
                            { "limit": 10, "metrics": [{ "name": "sent.requests" }] },
                            {
                                "limit": 50,
                                "metrics": [
                                    { "name": "load.running", "multiplier": 10 },
                                    { "name": "request.prompt_tokens" }
                                ]
                            }
                        ]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 5 },
                        "queues": [{
                            "size": 16,
                            "timeout_ms": 60_000,
                            "starvation_threshold_ms": 30_000,
                            "order": order
                        }]
                    }
                }
            },
            "bindings": [{
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
                "admission": "gate"
            }]
        }))
        .expect("sized pd-pair spec");
        let engine = counting_hosted(&spec);
        let sides = Sides::two();
        let prefills = PublishedList::new(Arc::clone(sides.published[0].workers()));
        let p = sides.published[0].workers();
        let d = sides.published[1].workers();

        // Warm both pools, then veto decode-0 so decode has free=2, usable=1.
        let mut warm = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tok1),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            })
            .expect("warm pair")
            .kept();
        warm.sent(Side::Prefill);
        warm.sent(Side::Decode);
        warm.ended(Side::Prefill, ok);
        warm.ended(Side::Decode, ok);
        engine.reported(
            &running_snapshot(
                &[(&p[0], 0), (&p[1], 0), (&d[0], 10), (&d[1], 0)],
                Instant::now(),
            ),
            Instant::now(),
        );

        let place_pf = |tokens: &[u32], ticket: Option<Ticket>| {
            engine
                .place(&PlaceRequest {
                    prefill_only: true,
                    ticket,
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
                })
                .map(Placement::kept)
        };
        let mut b_a60 = place_pf(&tok60, None).expect("60 on worker A");
        b_a60.sent(Side::Single);
        let mut b_b90 = place_pf(&tok90, None).expect("90 on worker B");
        b_b90.sent(Side::Single);
        let mut b_a40 = place_pf(&tok40, None).expect("40 fills worker A to 100");
        b_a40.sent(Side::Single);
        let mut b_b10 = place_pf(&tok10, None).expect("10 fills worker B to 100");
        b_b10.sent(Side::Single);

        // Hold one pair, then free 10 tokens on worker B so its unspent turn pins decode turns_out=1 == usable.
        let Err(Unplaced::Held(t_holder)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok10),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: holder pair must wait while prefills are full");
        };
        let mut setup_cx = Context::from_waker(Waker::noop());
        let mut holder_wait = pin!(engine.turn(t_holder));
        assert!(holder_wait.as_mut().poll(&mut setup_cx).is_pending());
        b_b10.ended(Side::Single, ok);
        assert_eq!(
            holder_wait.as_mut().poll(&mut setup_cx),
            Poll::Ready(Turn::Now),
            "{order}: holder pair takes the 1 usable decode turn"
        );
        (
            engine, sides, prefills, b_a60, b_b90, b_a40, b_b10, t_holder,
        )
    };

    for order in ["first-fit", "best-fit"] {
        // 1) No pair waiting: decode usable==turns_out==1 must not block a fitting prefill-only count.
        let (engine, sides, prefills, _a60, _b90, mut b_a40, _b10, _holder) = setup(order);
        let hold_pf = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: prefill-only must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf(&tok80);
        let t_small = hold_pf(&tok20);
        let t_mid = hold_pf(&tok35);
        let mut w_big = pin!(engine.turn(t_big));
        let mut w_small = pin!(engine.turn(t_small));
        let mut w_mid = pin!(engine.turn(t_mid));
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert!(w_small.as_mut().poll(&mut cx).is_pending());
        assert!(w_mid.as_mut().poll(&mut cx).is_pending());

        b_a40.ended(Side::Single, ok);
        assert!(
            w_big.as_mut().poll(&mut cx).is_pending(),
            "{order}: 80-token head count exceeds 40 remaining prefill tokens"
        );
        if order == "first-fit" {
            assert_eq!(
                w_small.as_mut().poll(&mut cx),
                Poll::Ready(Turn::Now),
                "first-fit must wake the first fitting prefill-only count despite decode usable==turns_out"
            );
            assert!(w_mid.as_mut().poll(&mut cx).is_pending());
            let mut placed = engine
                .place(&PlaceRequest {
                    prefill_only: true,
                    ticket: Some(t_small),
                    prompt: Prompt {
                        tokens: Some(&tok20),
                        ..Prompt::NONE
                    },
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
                })
                .expect("first-fit prefill-only count places")
                .kept();
            placed.sent(Side::Single);
        } else {
            assert_eq!(
                w_mid.as_mut().poll(&mut cx),
                Poll::Ready(Turn::Now),
                "best-fit must wake the tightest fitting prefill-only count (35 in 40) despite decode usable==turns_out"
            );
            assert!(w_small.as_mut().poll(&mut cx).is_pending());
            let mut placed = engine
                .place(&PlaceRequest {
                    prefill_only: true,
                    ticket: Some(t_mid),
                    prompt: Prompt {
                        tokens: Some(&tok35),
                        ..Prompt::NONE
                    },
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
                })
                .expect("best-fit prefill-only count places")
                .kept();
            placed.sent(Side::Single);
        }
        drop(sides);

        // 2) Queued pair at head: count behind it must stay queued while decode usable==turns_out==1.
        let (engine, sides, prefills, _a60, _b90, mut b_a40, _b10, _holder) = setup(order);
        let Err(Unplaced::Held(t_pair_head)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok10),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: queued pair must hold");
        };
        let Err(Unplaced::Held(t_after_pair)) = engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(&tok20),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) else {
            panic!("{order}: count behind pair must hold");
        };
        let mut w_pair = pin!(engine.turn(t_pair_head));
        let mut w_after = pin!(engine.turn(t_after_pair));
        b_a40.ended(Side::Single, ok);
        let doc = engine.in_force();
        let room = doc
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .room(doc.spec.engine(), "gate", MODEL, Phase::Prefill)
            .expect("prefill room");
        assert!(
            room.measure(0).full(),
            "{order}: pair measure must be FULL while decode usable==turns_out"
        );
        assert_eq!(
            room.measure_on(0, FIRST | PREFILL_ONLY).room,
            40.0,
            "{order}: prefill-only measure_on must report prefill room directly"
        );
        assert!(w_pair.as_mut().poll(&mut cx).is_pending());
        assert!(
            w_after.as_mut().poll(&mut cx).is_pending(),
            "{order}: count queued behind a pair must not jump ahead when decode is blocked"
        );
        drop(sides);

        // 3) Oversized prefill-only counts ahead of a pair, then a fitting count behind the pair:
        //    FirstFit must invalidate its cached prefill-only measure at the pair, and BestFit must not pass it.
        let (engine, sides, prefills, _a60, _b90, mut b_a40, _b10, _holder) = setup(order);
        let hold_pf3 = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: prefill-only must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf3(&tok80);
        let t_over = hold_pf3(&tok60);
        let Err(Unplaced::Held(t_pair_mid)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok10),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: mid-queue pair must hold");
        };
        let t_behind = hold_pf3(&tok20);
        let mut w_big = pin!(engine.turn(t_big));
        let mut w_over = pin!(engine.turn(t_over));
        let mut w_pair = pin!(engine.turn(t_pair_mid));
        let mut w_behind = pin!(engine.turn(t_behind));
        b_a40.ended(Side::Single, ok);
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert!(w_over.as_mut().poll(&mut cx).is_pending());
        assert!(w_pair.as_mut().poll(&mut cx).is_pending());
        assert!(
            w_behind.as_mut().poll(&mut cx).is_pending(),
            "{order}: count behind a mid-queue pair must wait when decode is blocked"
        );
        drop(sides);

        // 4) Fitting prefill-only count queued ahead of a waiting pair still takes its turn.
        let (engine, sides, prefills, _a60, _b90, mut b_a40, _b10, _holder) = setup(order);
        let hold_pf4 = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: prefill-only must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf4(&tok80);
        let t_fit_ahead = hold_pf4(&tok20);
        let Err(Unplaced::Held(t_pair_tail)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok10),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: tail pair must hold");
        };
        let mut w_big = pin!(engine.turn(t_big));
        let mut w_fit = pin!(engine.turn(t_fit_ahead));
        let mut w_pair = pin!(engine.turn(t_pair_tail));
        b_a40.ended(Side::Single, ok);
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            w_fit.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: fitting prefill-only count queued ahead of a pair must still take its turn"
        );
        assert!(w_pair.as_mut().poll(&mut cx).is_pending());
        drop(sides);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn prefill_only_first_fit_and_best_fit_closed_decode_fits_behind_without_member_scan() {
    use crate::{
        engine::{
            framework::admission::{booked::PREFILL_ONLY, sizing::tests as sizing_tests},
            Prompt,
        },
        tracking::lease::{Outcome, Side, TransportClass},
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let (tok10, tok20, tok35, tok40, tok50, tok80, tok90) = (
        vec![1_u32; 10],
        vec![1_u32; 20],
        vec![1_u32; 35],
        vec![1_u32; 40],
        vec![1_u32; 50],
        vec![1_u32; 80],
        vec![1_u32; 90],
    );

    let setup = |order: &str| {
        let spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
            "profiles": {
                "p": {
                    "sent_report_delay_ms": 60_000,
                    "filter": ["healthy"],
                    "pick": "round-robin"
                }
            },
            "admissions": {
                "gate": {
                    "load_limits": {
                        "prefill": [{
                            "limit": 100,
                            "metrics": [{ "name": "sent.tokens" }],
                            "reopen_at_percent": 100
                        }],
                        "decode": [{
                            "limit": 1,
                            "metrics": [{ "name": "sent.requests" }],
                            "reopen_at_percent": 100
                        }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 5 },
                        "queues": [{
                            "size": 16,
                            "timeout_ms": 60_000,
                            "starvation_threshold_ms": 30_000,
                            "order": order
                        }]
                    }
                }
            },
            "bindings": [{
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
                "admission": "gate"
            }]
        }))
        .expect("closed-decode pd-pair spec");
        let engine = counting_hosted(&spec);
        let sides = Sides::two();
        let prefills = PublishedList::new(Arc::clone(sides.published[0].workers()));

        // Fill both decode workers (free == 0 == turns_out) so decode is closed with no request.* rule.
        let mut d0 = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tok10),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            })
            .expect("first decode-filling pair")
            .kept();
        d0.sent(Side::Prefill);
        d0.sent(Side::Decode);
        let mut d1 = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tok10),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            })
            .expect("second decode-filling pair")
            .kept();
        d1.sent(Side::Prefill);
        d1.sent(Side::Decode);

        let place_pf = |tokens: &[u32]| {
            engine
                .place(&PlaceRequest {
                    prefill_only: true,
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
                })
                .expect("prefill fill")
                .kept()
        };
        let mut p_a50 = place_pf(&tok50);
        p_a50.sent(Side::Single);
        let mut p_b90 = place_pf(&tok90);
        p_b90.sent(Side::Single);
        let mut p_a40 = place_pf(&tok40);
        p_a40.sent(Side::Single);
        (engine, sides, prefills, d0, d1, p_a50, p_b90, p_a40)
    };

    for order in ["first-fit", "best-fit"] {
        // 1) Decode closed (free == turns_out == 0): exact measure_on and synchronous fits_behind
        //    must wake a fitting prefill-only count behind an oversized head with zero member scans.
        let (engine, sides, prefills, _d0, _d1, _a50, _b90, mut p_a40) = setup(order);
        let doc = engine.in_force();
        let room = doc
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .room(doc.spec.engine(), "gate", MODEL, Phase::Prefill)
            .expect("prefill room");

        let scans_full = sizing_tests::member_scans(&room, 0);
        assert!(room.measure(0).full(), "{order}: global measure is FULL");
        assert!(
            room.measure_on(0, FIRST | PREFILL_ONLY).full(),
            "{order}: full prefills measure FULL"
        );
        assert_eq!(
            sizing_tests::member_scans(&room, 0),
            scans_full,
            "{order}: full exact measure_on must not scan members"
        );

        let Err(Unplaced::Held(t_big)) = engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(&tok80),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) else {
            panic!("{order}: 80-token head count must hold");
        };
        let mut w_big = pin!(engine.turn(t_big));
        assert!(w_big.as_mut().poll(&mut cx).is_pending());

        engine.sweep(Instant::now());
        let evals_before_end = sizing_tests::summary_evals(&room, 0);
        let scans_before_end = sizing_tests::member_scans(&room, 0);
        p_a40.ended(Side::Single, ok);
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert!(room.measure(0).full(), "{order}: decode stays closed");
        let prefill_measure = room.measure_on(0, FIRST | PREFILL_ONLY);
        assert_eq!(prefill_measure.room, 40.0);
        assert_eq!(prefill_measure.whole, 100.0);
        assert!(!prefill_measure.full());
        assert_eq!(
            sizing_tests::member_scans(&room, 0),
            scans_before_end,
            "{order}: exact measure_on must reuse Sizing::min_load without scanning members"
        );
        assert!(
            sizing_tests::summary_evals(&room, 0) - evals_before_end <= 1,
            "{order}: dirty drain must evaluate at most the 1 ended worker"
        );

        let evals_clean = sizing_tests::summary_evals(&room, 0);
        let scans_clean = sizing_tests::member_scans(&room, 0);
        assert_eq!(room.measure_on(0, FIRST | PREFILL_ONLY).room, 40.0);
        assert_eq!(sizing_tests::summary_evals(&room, 0), evals_clean);
        assert_eq!(sizing_tests::member_scans(&room, 0), scans_clean);

        let Err(Unplaced::Held(t_fit)) = engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(&tok20),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) else {
            panic!("{order}: fitting count behind head enters via ticket");
        };
        let mut w_fit = pin!(engine.turn(t_fit));
        assert_eq!(
            w_fit.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: fits_behind must wake fitting count while decode free == turns_out"
        );
        assert_eq!(
            sizing_tests::member_scans(&room, 0),
            scans_clean,
            "{order}: fits_behind must not scan prefill members on exact rule"
        );
        let mut placed = engine
            .place(&PlaceRequest {
                prefill_only: true,
                ticket: Some(t_fit),
                prompt: Prompt {
                    tokens: Some(&tok20),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
            })
            .expect("fits_behind prefill-only count places")
            .kept();
        placed.sent(Side::Single);
        drop(sides);

        // 2) Decode closed (free == turns_out == 0): fitting counts ahead of a queued pair wake
        //    under both orders with zero member scans; a count behind a queued pair stays waiting.
        let (engine, sides, prefills, _d0, _d1, _a50, _b90, mut p_a40) = setup(order);
        let doc = engine.in_force();
        let room = doc
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .room(doc.spec.engine(), "gate", MODEL, Phase::Prefill)
            .expect("prefill room");
        let hold_pf = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: count must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf(&tok80);
        let t_small = hold_pf(&tok20);
        let t_mid = hold_pf(&tok35);
        let Err(Unplaced::Held(t_pair)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok10),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: queued pair must hold");
        };
        let mut w_big = pin!(engine.turn(t_big));
        let mut w_small = pin!(engine.turn(t_small));
        let mut w_mid = pin!(engine.turn(t_mid));
        let mut w_pair = pin!(engine.turn(t_pair));
        let scans_before = sizing_tests::member_scans(&room, 0);
        p_a40.ended(Side::Single, ok);
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert!(w_pair.as_mut().poll(&mut cx).is_pending());
        if order == "first-fit" {
            assert_eq!(
                w_small.as_mut().poll(&mut cx),
                Poll::Ready(Turn::Now),
                "first-fit wakes fitting count ahead of queued pair while decode is closed"
            );
            assert!(w_mid.as_mut().poll(&mut cx).is_pending());
        } else {
            assert_eq!(
                w_mid.as_mut().poll(&mut cx),
                Poll::Ready(Turn::Now),
                "best-fit wakes tightest fitting count ahead of queued pair while decode is closed"
            );
            assert!(w_small.as_mut().poll(&mut cx).is_pending());
        }
        assert_eq!(
            sizing_tests::member_scans(&room, 0),
            scans_before,
            "{order}: wake pass with decode closed must not scan exact prefill members"
        );
        drop(sides);

        let (engine, sides, prefills, _d0, _d1, _a50, _b90, mut p_a40) = setup(order);
        let hold_pf = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: count must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf(&tok80);
        let Err(Unplaced::Held(t_pair)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok10),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: mid-queue pair must hold");
        };
        let t_behind = hold_pf(&tok20);
        let mut w_big = pin!(engine.turn(t_big));
        let mut w_pair = pin!(engine.turn(t_pair));
        let mut w_behind = pin!(engine.turn(t_behind));
        p_a40.ended(Side::Single, ok);
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert!(w_pair.as_mut().poll(&mut cx).is_pending());
        assert!(
            w_behind.as_mut().poll(&mut cx).is_pending(),
            "{order}: count behind queued pair stays waiting while decode is closed"
        );
        drop(sides);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn prefill_only_non_exact_first_fit_and_best_fit_defer_fits_behind_off_request_path() {
    use crate::{
        engine::{framework::admission::sizing::tests as sizing_tests, Prompt},
        tracking::lease::{Outcome, Side, TransportClass},
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let (tok10, tok20, tok40, tok50, tok80, tok90) = (
        vec![1_u32; 10],
        vec![1_u32; 20],
        vec![1_u32; 40],
        vec![1_u32; 50],
        vec![1_u32; 80],
        vec![1_u32; 90],
    );

    let setup = |order: &str| {
        let spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
            "profiles": {
                "p": {
                    "sent_report_delay_ms": 60_000,
                    "filter": ["healthy"],
                    "pick": "round-robin"
                }
            },
            "admissions": {
                "gate": {
                    "load_limits": {
                        "prefill": [
                            {
                                "limit": 100,
                                "metrics": [{ "name": "sent.tokens" }],
                                "reopen_at_percent": 100
                            },
                            {
                                "limit": 10,
                                "metrics": [{ "name": "sent.requests" }],
                                "reopen_at_percent": 100
                            }
                        ],
                        "decode": [{
                            "limit": 1,
                            "metrics": [{ "name": "sent.requests" }],
                            "reopen_at_percent": 100
                        }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 5 },
                        "queues": [{
                            "size": 16,
                            "timeout_ms": 60_000,
                            "starvation_threshold_ms": 30_000,
                            "order": order
                        }]
                    }
                }
            },
            "bindings": [{
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
                "admission": "gate"
            }]
        }))
        .expect("non-exact closed-decode pd-pair spec");
        let engine = counting_hosted(&spec);
        let sides = Sides::two();
        let prefills = PublishedList::new(Arc::clone(sides.published[0].workers()));

        let mut d0 = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tok10),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            })
            .expect("first decode-filling pair")
            .kept();
        d0.sent(Side::Prefill);
        d0.sent(Side::Decode);
        let mut d1 = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tok10),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            })
            .expect("second decode-filling pair")
            .kept();
        d1.sent(Side::Prefill);
        d1.sent(Side::Decode);

        let place_pf = |tokens: &[u32]| {
            engine
                .place(&PlaceRequest {
                    prefill_only: true,
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
                })
                .expect("prefill fill")
                .kept()
        };
        let mut p_a50 = place_pf(&tok50);
        p_a50.sent(Side::Single);
        let mut p_b90 = place_pf(&tok90);
        p_b90.sent(Side::Single);
        let mut p_a40 = place_pf(&tok40);
        p_a40.sent(Side::Single);
        (engine, sides, prefills, d0, d1, p_a50, p_b90, p_a40)
    };

    for order in ["first-fit", "best-fit"] {
        let (engine, sides, prefills, _d0, _d1, _a50, _b90, mut p_a40) = setup(order);
        let doc = engine.in_force();
        let room = doc
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .room(doc.spec.engine(), "gate", MODEL, Phase::Prefill)
            .expect("prefill room");
        let wake_orders = engine.ticket_wake();

        let hold_pf = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: count must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf(&tok80);
        let mut w_big = pin!(engine.turn(t_big));
        assert!(w_big.as_mut().poll(&mut cx).is_pending());

        // Drain any prior wake permit, then verify filing while prefill is full neither scans nor wakes upkeep.
        {
            let mut drain = pin!(wake_orders.notified());
            let _ = drain.as_mut().poll(&mut cx);
        }
        let scans_full = sizing_tests::member_scans(&room, 0);
        let t_full = hold_pf(&tok80);
        let mut w_full = pin!(engine.turn(t_full));
        assert_eq!(
            sizing_tests::member_scans(&room, 0),
            scans_full,
            "{order}: full non-exact prefill arrival must not scan prefill members"
        );
        {
            let mut no_wake = pin!(wake_orders.notified());
            assert!(
                no_wake.as_mut().poll(&mut cx).is_pending(),
                "{order}: full non-exact prefill arrival must not spuriously notify upkeep"
            );
        }
        assert!(w_full.as_mut().poll(&mut cx).is_pending());

        p_a40.ended(Side::Single, ok);
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        {
            let mut drain = pin!(wake_orders.notified());
            let _ = drain.as_mut().poll(&mut cx);
        }

        let scans_before = sizing_tests::member_scans(&room, 0);
        let t_fit = hold_pf(&tok20);
        let mut w_fit = pin!(engine.turn(t_fit));
        assert_eq!(
            sizing_tests::member_scans(&room, 0),
            scans_before,
            "{order}: non-exact prefill-only fits_behind must not scan prefill members on request path"
        );
        assert!(
            w_fit.as_mut().poll(&mut cx).is_pending(),
            "{order}: non-exact prefill-only fits_behind must defer off the request path"
        );
        {
            let mut woke = pin!(wake_orders.notified());
            assert_eq!(
                woke.as_mut().poll(&mut cx),
                Poll::Ready(()),
                "{order}: deferred non-exact fits_behind must notify the upkeep wake handle"
            );
        }

        engine.wake_tickets(Instant::now());
        assert!(
            sizing_tests::member_scans(&room, 0) > scans_before,
            "{order}: deferred upkeep pass must scan the non-exact prefill pool off the request path"
        );
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            w_fit.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: deferred upkeep wake must grant turn to fitting prefill-only count"
        );
        let mut placed = engine
            .place(&PlaceRequest {
                prefill_only: true,
                ticket: Some(t_fit),
                prompt: Prompt {
                    tokens: Some(&tok20),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
            })
            .expect("deferred prefill-only count places")
            .kept();
        placed.sent(Side::Single);
        drop(sides);

        // Ordering behind a queued pair is still preserved when the pass runs off the request path.
        let (engine, sides, prefills, _d0, _d1, _a50, _b90, mut p_a40) = setup(order);
        let doc = engine.in_force();
        let room = doc
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .room(doc.spec.engine(), "gate", MODEL, Phase::Prefill)
            .expect("prefill room");
        let hold_pf2 = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: count must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf2(&tok80);
        let Err(Unplaced::Held(t_pair)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok10),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: queued pair must hold");
        };
        let mut w_big = pin!(engine.turn(t_big));
        let mut w_pair = pin!(engine.turn(t_pair));
        p_a40.ended(Side::Single, ok);

        let scans_before = sizing_tests::member_scans(&room, 0);
        let t_behind = hold_pf2(&tok20);
        let mut w_behind = pin!(engine.turn(t_behind));
        assert_eq!(
            sizing_tests::member_scans(&room, 0),
            scans_before,
            "{order}: non-exact arrival behind queued pair must not scan prefill members"
        );
        engine.wake_tickets(Instant::now());
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert!(w_pair.as_mut().poll(&mut cx).is_pending());
        assert!(
            w_behind.as_mut().poll(&mut cx).is_pending(),
            "{order}: deferred pass must keep count behind queued pair waiting while decode is closed"
        );
        drop(sides);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn prefill_only_first_fit_and_best_fit_advance_queued_pair_behind_oversized_count_when_decode_open(
) {
    use crate::{
        engine::Prompt,
        tracking::lease::{Outcome, Side, TransportClass},
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let (tok10, tok20, tok30, tok35, tok40, tok60, tok80, tok90) = (
        vec![1_u32; 10],
        vec![1_u32; 20],
        vec![1_u32; 30],
        vec![1_u32; 35],
        vec![1_u32; 40],
        vec![1_u32; 60],
        vec![1_u32; 80],
        vec![1_u32; 90],
    );

    let setup = |order: &str| {
        let spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
            "profiles": {
                "p": {
                    "sent_report_delay_ms": 60_000,
                    "filter": ["healthy"],
                    "pick": "round-robin"
                }
            },
            "admissions": {
                "gate": {
                    "load_limits": {
                        "prefill": [{
                            "limit": 100,
                            "metrics": [{ "name": "sent.tokens" }],
                            "reopen_at_percent": 100
                        }],
                        "decode": [{
                            "limit": 2,
                            "metrics": [{ "name": "sent.requests" }],
                            "reopen_at_percent": 100
                        }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 5 },
                        "queues": [{
                            "size": 16,
                            "timeout_ms": 60_000,
                            "starvation_threshold_ms": 30_000,
                            "order": order
                        }]
                    }
                }
            },
            "bindings": [{
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
                "admission": "gate"
            }]
        }))
        .expect("open-decode pd-pair spec");
        let engine = counting_hosted(&spec);
        let sides = Sides::two();
        let prefills = PublishedList::new(Arc::clone(sides.published[0].workers()));

        // Warm both pools, then keep decode open while filling both prefill workers to 100.
        let mut warm = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tok10),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            })
            .expect("warm pair")
            .kept();
        warm.sent(Side::Prefill);
        warm.sent(Side::Decode);
        warm.ended(Side::Prefill, ok);
        warm.ended(Side::Decode, ok);

        let place_pf = |tokens: &[u32]| {
            engine
                .place(&PlaceRequest {
                    prefill_only: true,
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
                })
                .expect("prefill fill")
                .kept()
        };
        let mut b_a60 = place_pf(&tok60);
        b_a60.sent(Side::Single);
        let mut b_b90 = place_pf(&tok90);
        b_b90.sent(Side::Single);
        let mut b_a40 = place_pf(&tok40);
        b_a40.sent(Side::Single);
        let mut b_b10 = place_pf(&tok10);
        b_b10.sent(Side::Single);
        (engine, sides, prefills, b_a60, b_b90, b_a40, b_b10)
    };

    for order in ["first-fit", "best-fit"] {
        // [count(80), pair(30), count(20)] with decode open and 40 prefill room: pair(30) goes.
        let (engine, sides, prefills, _a60, _b90, mut b_a40, _b10) = setup(order);
        let hold_pf = |tokens: &[u32]| match engine.place(&PlaceRequest {
            prefill_only: true,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
        }) {
            Err(Unplaced::Held(t)) => t,
            other => panic!("{order}: count must hold: {:?}", other.map(|_| ())),
        };
        let t_big = hold_pf(&tok80);
        let Err(Unplaced::Held(t_pair)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tok30),
                ..Prompt::NONE
            },
            ..sides.request(false)
        }) else {
            panic!("{order}: pair must hold");
        };
        let t_small = hold_pf(&tok20);
        let mut w_big = pin!(engine.turn(t_big));
        let mut w_pair = pin!(engine.turn(t_pair));
        let mut w_small = pin!(engine.turn(t_small));
        b_a40.ended(Side::Single, ok);
        assert!(w_big.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            w_pair.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: queued pair behind oversized count must wake when decode is open"
        );
        assert!(w_small.as_mut().poll(&mut cx).is_pending());
        let mut placed = engine
            .place(&PlaceRequest {
                ticket: Some(t_pair),
                prompt: Prompt {
                    tokens: Some(&tok30),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            })
            .expect("queued pair places with its turn")
            .kept();
        placed.sent(Side::Prefill);
        placed.sent(Side::Decode);
        drop(sides);
    }

    // Best-fit also compares counts behind the pair when decode is open: count(35) beats pair(10).
    let (engine, sides, prefills, _a60, _b90, mut b_a40, _b10) = setup("best-fit");
    let hold_pf = |tokens: &[u32]| match engine.place(&PlaceRequest {
        prefill_only: true,
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
    }) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("best-fit: count must hold: {:?}", other.map(|_| ())),
    };
    let t_big = hold_pf(&tok80);
    let Err(Unplaced::Held(t_pair)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tok10),
            ..Prompt::NONE
        },
        ..sides.request(false)
    }) else {
        panic!("best-fit: pair must hold");
    };
    let t_tight = hold_pf(&tok35);
    let mut w_big = pin!(engine.turn(t_big));
    let mut w_pair = pin!(engine.turn(t_pair));
    let mut w_tight = pin!(engine.turn(t_tight));
    b_a40.ended(Side::Single, ok);
    assert!(w_big.as_mut().poll(&mut cx).is_pending());
    assert!(w_pair.as_mut().poll(&mut cx).is_pending());
    assert_eq!(
        w_tight.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "best-fit with decode open wakes tighter count behind queued pair"
    );
    drop(sides);
}

#[test]
fn prefill_only_aged_arrival_recheck_and_fits_summary_scope_to_prefill() {
    use std::sync::atomic::AtomicBool;

    use crate::{
        engine::{
            framework::admission::{
                booked::{FastFit, Under, DECODES, FIRST, PREFILL_ONLY},
                sizing::tests as sizing_tests,
                Part,
            },
            in_process::tickets::{Admitted, Asked, Room, Rooms},
            Prompt,
        },
        tracking::lease::Side,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": {
            "p": {
                "sent_report_delay_ms": 60_000,
                "filter": ["healthy"],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "gate": {
                "load_limits": {
                    "prefill": [{
                        "limit": 100,
                        "metrics": [{ "name": "sent.tokens" }],
                        "reopen_at_percent": 100
                    }],
                    "decode": [{
                        "limit": 1,
                        "metrics": [{ "name": "sent.requests" }],
                        "reopen_at_percent": 100
                    }]
                },
                "scheduler": {
                    "size": 2,
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{
                        "priority": -100,
                        "size": 2,
                        "timeout_ms": 600_000,
                        "starvation_threshold_ms": 500,
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "p" },
            "admission": "gate"
        }]
    }))
    .expect("exact pd-pair aged spec");

    let tok20 = [1_u32; 20];
    let tok30 = [1_u32; 30];
    let tok40 = [1_u32; 40];
    let tok70 = [1_u32; 70];

    // Closed decode still leaves `fits_fast` and `fits_exact` open for prefill-only counts.
    let engine = counting_hosted(&spec);
    let sides = Sides {
        published: [
            PublishedList::new(side("prefill", WorkerType::Prefill, 1)),
            PublishedList::new(side("decode", WorkerType::Decode, 1)),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let mut d0 = engine
        .place(&PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&tok40),
                ..Prompt::NONE
            },
            ..sides.request(false)
        })
        .expect("fill decode worker")
        .kept();
    d0.sent(Side::Prefill);
    d0.sent(Side::Decode);
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "gate", MODEL, FIRST | PREFILL_ONLY).expect("room");
    let part = Under {
        part: Part {
            tokens: u32::try_from(tok20.len()).expect("len fits u32"),
            ..Part::default()
        },
        level: room.entries().level_of(-100),
    };
    assert_eq!(room.fits_fast(part, FIRST | DECODES), FastFit::NoRoom);
    assert_eq!(room.fits_fast(part, FIRST | PREFILL_ONLY), FastFit::Dirty);
    assert_eq!(room.fits_exact(part, FIRST | PREFILL_ONLY), FastFit::Fits);
    assert_eq!(room.fits_fast(part, FIRST | PREFILL_ONLY), FastFit::Fits);
    drop((d0, sides));

    // Unstaffed decode with staffed prefill must keep holding after `maybe_starved_ahead` unlocks.
    let engine = counting_hosted(&spec);
    let prefills = PublishedList::new(side("prefill", WorkerType::Prefill, 1));
    let place_pf = |tokens: &[u32]| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                prefill_only: true,
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(prefills.lent()))
            })
            .expect("prefill fill")
            .kept()
    };
    let mut p1 = place_pf(&tok70);
    let p2 = place_pf(&tok30);
    let empty_decode = Sides {
        published: [
            PublishedList::new(Arc::clone(prefills.workers())),
            PublishedList::new(Arc::from([])),
        ],
        classes: PartnerClasses::number(0, [&[][..]]),
    };
    let _ = engine.place(&empty_decode.request(false));
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "gate", MODEL, FIRST | PREFILL_ONLY).expect("room");
    assert!(room.unstaffed(), "decode side has no workers");
    assert!(
        !room.unstaffed_on(FIRST | PREFILL_ONLY),
        "prefill side is staffed"
    );
    let ask = |tokens: u32, seed: u64| Asked {
        admission: "gate",
        model: MODEL,
        band: -100,
        part: Part {
            tokens,
            ..Part::default()
        },
        pools: FIRST | PREFILL_ONLY,
        seed,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: 0,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    };
    let t0 = Instant::now();
    let Admitted::Held { id: l1, .. } = engine.tickets.admit(&ask(50, 1), &*room, &*doc, t0) else {
        panic!("full prefill pool must hold l1");
    };
    let Admitted::Held { id: l2, .. } = engine.tickets.admit(&ask(50, 2), &*room, &*doc, t0) else {
        panic!("full prefill pool must hold l2");
    };
    drop(p2);
    p1.sent(Side::Single);
    assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), 1);
    let p50 = Under {
        part: Part {
            tokens: 50,
            ..Part::default()
        },
        level: room.entries().level_of(-100),
    };
    assert_eq!(room.fits_fast(p50, FIRST | PREFILL_ONLY), FastFit::Dirty);

    let drained = Arc::new(AtomicBool::new(false));
    let drained_flag = Arc::clone(&drained);
    let _hook = sizing_tests::on_drain_dirty(move || {
        assert!(!engine.tickets.file_is_locked());
        drained_flag.store(true, Ordering::SeqCst);
    });

    let t_age = t0 + Duration::from_millis(500);
    let admitted = engine.tickets.admit(&ask(10, 3), &*room, &*doc, t_age);
    assert!(
        drained.load(Ordering::SeqCst),
        "dirty aged head must unlock and drain prefill exact summary; got {admitted:?}"
    );
    assert!(
        matches!(admitted, Admitted::Held { .. }),
        "unstaffed decode must not make recheck_unlocked bypass prefill admission, got {admitted:?}"
    );
    assert!(engine.tickets.turned_for(l1, MODEL, FIRST | PREFILL_ONLY));
    assert!(!engine.tickets.turned_for(l2, MODEL, FIRST | PREFILL_ONLY));
    drop((p1, prefills));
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
            "metrics": [{ "name": "candidate.in_flight" }]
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
async fn a_keyed_drop_only_prefill_dispatches_and_wakes_without_locking_admitted_kept() {
    use crate::document::spec::{KeySourceSpec, RoutingKeySpec};

    let key_spec = || {
        Some(RoutingKeySpec {
            sources: vec![KeySourceSpec {
                rid: true,
                ..KeySourceSpec::default()
            }],
            strip_lineage: false,
        })
    };
    let mut gen1 = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    gen1.view.routing_key = key_spec();
    let mut gen2 = prefill_limit(1);
    gen2.generation = 2;
    gen2.view.routing_key = key_spec();

    let engine = counting_hosted(&gen1);
    let (sides, prefill) = unobservable_sides();
    let keyed_request = || PlaceRequest {
        request_id: Some("engine-key"),
        ..sides.request(false)
    };

    let p1 = engine.place(&keyed_request()).expect("gen1 pair 1");
    assert!(!p1.owes_events());
    assert_eq!(p1.routing_key, Some("engine-key"));
    let pair1 = PlacedPair::by_engine(p1, Stated::nothing()).expect("pair 1");

    let p2 = engine.place(&keyed_request()).expect("gen1 pair 2");
    assert!(!p2.owes_events());
    assert_eq!(p2.routing_key, Some("engine-key"));
    let pair2 = PlacedPair::by_engine(p2, Stated::nothing()).expect("pair 2");

    engine
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    let room = admitted
        .room(document.spec.engine(), "batch", MODEL, Phase::Prefill)
        .expect("room exists");
    drop(pair(engine, &sides, None).expect("gen2 staffs prefill membership"));
    assert!(
        room.open(),
        "room opens once gen2 staffs its prefill worker"
    );

    let (worker, unsent, _) = pair1.prefill.unsent();
    let mut unsent = unsent.expect("keyed prefill keeps Unsent");
    assert!(unsent.owes_send());
    let (tx, rx) = mpsc::channel();
    let (outcome, handle) = with_kept_locked(admitted, || {
        let handle = thread::spawn(move || {
            let ahead = unsent.ahead(worker, Some("route-key"));
            let sent = unsent.sent(ahead);
            let _ = tx.send(sent);
        });
        (rx.recv_timeout(Duration::from_secs(60)), handle)
    });
    let load1 = outcome.expect("keyed drop-only Unsent::sent must not lock Admitted::kept");
    handle.join().expect("send thread finishes");
    assert_eq!(prefill.routing_key_inflight("route-key"), 0);
    assert_eq!(prefill.routing_key_inflight("engine-key"), 1);
    assert!(!room.open(), "room closes after keyed drop-only send");

    let ticket1 = held_pair(engine, &sides);
    {
        let mut turn1 = pin!(engine.turn(ticket1));
        let (woke1, waker1) = recording_waker();
        let mut cx1 = Context::from_waker(&waker1);
        assert!(turn1.as_mut().poll(&mut cx1).is_pending());
        drop(load1);
        assert_eq!(prefill.load(), 0);
        assert!(woke1.0.load(Ordering::SeqCst));
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    }
    drop(pair(engine, &sides, Some(ticket1)).expect("ticket1 places at its turn"));
    drop(pair1.decode);
    assert!(room.open(), "room reopens after ticket1 releases");

    let (tx, rx) = mpsc::channel();
    let pair2_prefill = pair2.prefill;
    let (outcome, handle) = with_kept_locked(admitted, || {
        let handle = thread::spawn(move || {
            let guard = pair2_prefill.guard(Some("route-key"));
            let _ = tx.send(guard);
        });
        (rx.recv_timeout(Duration::from_secs(60)), handle)
    });
    let load2 = outcome.expect("keyed drop-only Placed::guard must not lock Admitted::kept");
    handle.join().expect("guard thread finishes");
    assert_eq!(prefill.routing_key_inflight("engine-key"), 1);
    assert!(!room.open());

    let ticket2 = held_pair(engine, &sides);
    let mut turn2 = pin!(engine.turn(ticket2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    drop(load2);
    assert!(woke2.0.load(Ordering::SeqCst));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    drop(pair2.decode);
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn an_unkeyed_drop_only_prefill_with_follower_count_keeps_no_end_and_counts_at_send() {
    use crate::engine::ByHost;

    let count_no_session = |engine: &InProcess| -> u64 {
        let mut out = String::new();
        engine.render_series(&mut out);
        let prefix = "smg_policy_placed_without_controller_total{reason=\"no-session\"} ";
        out.lines()
            .find_map(|line| line.strip_prefix(prefix))
            .map_or(0, |v| v.parse().expect("counter value"))
    };

    let gen1 = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut gen2 = prefill_limit(1);
    gen2.generation = 2;

    let engine = counting_hosted(&gen1);
    let (sides, prefill) = unobservable_sides();
    let req = PlaceRequest {
        without_controller: Some(ByHost::NoSession),
        ..sides.request(false)
    };
    let placement = engine.place(&req).expect("gen1 room");
    assert!(!placement.owes_events());
    assert!(placement.without_controller().is_some());

    let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair");
    let placement2 = engine.place(&req).expect("gen1 room 2");
    let mut headers = http::HeaderMap::new();
    headers.insert("x-request-id", http::HeaderValue::from_static("req-drop"));
    let issued = crate::engine::IssuedSession::over(&headers, "x-request-id");
    assert!(issued.asked("x-session-id").is_some());
    let pair_issued = PlacedPair::by_engine(placement2, Stated::nothing()).expect("pair 2");
    let prefill_issued = pair_issued.prefill.issuing(&issued);
    assert!(prefill_issued.issued_session().is_some());
    assert!(
        !pair.prefill.tells_end(),
        "counted drop-only prefill must not report tells_end"
    );
    assert!(
        !pair.prefill.owed_behind_prefill(),
        "counted drop-only prefill must not report owed_behind_prefill"
    );
    assert!(pair
        .prefill
        .end_of(|| panic!("counted drop-only prefill must not invoke end_of"))
        .is_empty());
    assert_eq!(count_no_session(engine), 0);

    let (worker, unsent, count) = pair.prefill.unsent();
    let mut unsent = unsent.expect("drop target");
    assert!(!unsent.owes_send());
    let ahead = unsent.ahead(worker, None);
    let load = unsent.sent(ahead);
    assert_eq!(count_no_session(engine), 0);
    count.count();
    assert_eq!(count_no_session(engine), 1);

    engine
        .apply(counting_validated(&gen2))
        .expect("gen2 applies");
    let ticket = held_pair(engine, &sides);
    {
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(load);
        assert_eq!(prefill.load(), 0);
        assert!(woke.0.load(Ordering::SeqCst));
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    }
    drop(self::pair(engine, &sides, Some(ticket)).expect("ticket places at its turn"));
    drop(pair.decode);

    let (w2, u2, count2) = prefill_issued.unsent();
    let mut u2 = u2.expect("issued drop-only keeps Unsent");
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("admission on");
    let (tx, rx) = mpsc::channel();
    let (outcome, handle) = with_kept_locked(admitted, || {
        let handle = thread::spawn(move || {
            let ahead = u2.ahead(w2, None);
            let _ = tx.send(u2.sent(ahead));
        });
        (rx.recv_timeout(Duration::from_secs(60)), handle)
    });
    let load2 = outcome.expect("issued drop-only send must not lock Admitted::kept");
    handle.join().expect("issued send thread finishes");
    count2.count();
    assert_eq!(count_no_session(engine), 2);
    let ticket2 = held_pair(engine, &sides);
    let mut turn2 = pin!(engine.turn(ticket2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    drop(load2);
    assert!(woke2.0.load(Ordering::SeqCst));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    drop(pair_issued.decode);
}

#[tokio::test]
async fn canceling_an_extra_ahead_guard_on_a_sent_unleased_prefill_wakes_ticket_after_reload() {
    for (via_unsent, after_reload) in [(false, false), (false, true), (true, false), (true, true)] {
        let gen1 = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut gen2 = prefill_limit(1);
        gen2.generation = 2;

        let engine = counting_hosted(&gen1);
        let (sides, prefill) = unobservable_sides();

        let placement = engine.place(&sides.request(false)).expect("gen1 room");
        assert!(!placement.owes_events());
        let worker = Arc::clone(&placement.worker);
        let (prefill_side, _decode_side) = placement.kept().sides();
        let placed = Placed::by_engine(worker, Some(Box::new(prefill_side)), None);

        let primary = placed.guard(None);
        assert_eq!(prefill.load(), 1);

        if after_reload {
            engine
                .apply(counting_validated(&gen2))
                .expect("gen2 applies");
        }
        let extra = if via_unsent {
            let (worker, unsent, _) = placed.unsent();
            unsent.expect("sent side keeps Unsent").ahead(worker, None)
        } else {
            placed.ahead(None)
        };
        assert_eq!(prefill.load(), 2);

        if !after_reload {
            engine
                .apply(counting_validated(&gen2))
                .expect("gen2 applies");
        }
        let ticket = held_pair(engine, &sides);
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(primary);
        assert_eq!(prefill.load(), 1);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(extra);
        assert_eq!(prefill.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "canceled extra ahead guard wakes gen2 ticket (via_unsent={via_unsent}, after_reload={after_reload})"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    }
}
