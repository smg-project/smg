use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    future::Future,
    panic::{catch_unwind, AssertUnwindSafe},
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc,
    },
    task::{Context, Poll, Wake, Waker},
};

use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};
use tokio::time::{sleep, Duration};

use super::*;
use crate::{
    engine::{
        framework::admission::{
            booked::{tests::records, DECODES, FIRST},
            clear_set_step, on_set_step,
        },
        in_process::task::tests::{monitor, settle, spawned},
        records::worker_id,
    },
    tracking::{
        rank_credit::tests::ended::{clear_live_read_step, on_live_read_step},
        DecisionGuard,
    },
};

fn load_limits(decodes: u32) -> Value {
    json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": decodes, "metrics": [{ "name": "sent.requests" }] }],
    })
}

fn later() -> PolicySpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits(4), 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

/// The names must match `Sides::two`. Each report samples zero requests at call time.
fn reports() -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let report = |name: &str| {
        let stated = WorkerLoadResponse {
            sampled_at,
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        (format!("grpc://{name}:9000"), stated)
    };
    let names = ["prefill-0", "prefill-1", "decode-0", "decode-1"];
    names.into_iter().map(report).collect()
}

fn kept_records(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    records(admitted.expect("an admission is on"))
}

#[tokio::test(start_paused = true)]
async fn a_decode_call_that_takes_no_decode_books_the_pairs_part_again() {
    let engine = hosted(&later());
    let sides = Sides::two();
    let (feed, channel) = monitor(&reports());
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    let asked_in_vain = || {
        let mut pair = engine.place(&request).expect("room on both pools");
        pair.sent(Side::Prefill);
        refuses.set(true);
        let asked = pair.decode_again(&request);
        refuses.set(false);
        assert_eq!(asked, Err(Unplaced::NoWorkers));
        assert!(pair.decode_chosen(), "the pair stands as before the call");
        pair
    };

    let mut sent = asked_in_vain();
    assert_eq!(held(engine).1, 1, "its part stands booked again");
    // Reports sampled after both issues clear the send counts but leave the restored booking.
    sleep(Duration::from_secs(2)).await;
    feed.publish(&reports());
    settle().await;
    assert_eq!(
        held(engine),
        (vec![0.0, 1.0], 1),
        "the decodes' load limit reads the pair by its part"
    );
    sent.sent(Side::Decode);
    assert_eq!(held(engine), (vec![0.0, 1.0], 0), "its send is read once");

    let mut asked = asked_in_vain();
    assert_eq!(held(engine).1, 1);
    assert_eq!(asked.decode_again(&request), Ok(()));
    assert_eq!(held(engine).1, 0, "the call's issue is the decode's send");
    asked.sent(Side::Decode);

    let ended = asked_in_vain();
    assert_eq!(held(engine).1, 1);
    drop(ended);
    assert_eq!(held(engine).1, 0, "the prefill's end takes the part");

    sleep(Duration::from_secs(2)).await;
    feed.publish(&reports());
    settle().await;
    assert_eq!(held(engine), (vec![0.0, 0.0], 0));
    drop((sent, asked));
    assert_eq!(kept_records(engine), 0, "no record outlives its pair");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn under_count_only_at_a_share_under_one_the_part_booked_again_is_counted() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = logging(presets, 1, load_limits(1), 0.5);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = log_hosted(&document);
    let sides = Sides::two();
    let (feed, channel) = monitor(&reports());
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    refuses.set(true);
    assert_eq!(pair.decode_again(&request), Err(Unplaced::NoWorkers));
    refuses.set(false);
    sleep(Duration::from_secs(2)).await;
    feed.publish(&reports());
    settle().await;
    assert_eq!(held(engine), (vec![0.0, 1.0], 1), "its part stands again");

    let second = engine.place(&request).expect("placed at once");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    assert_eq!(counted(engine, AdmissionResult::Held), 0);
    assert_eq!(held(engine), (vec![1.0, 2.0], 2), "the second's part");
    let third = engine.place(&request);
    assert!(matches!(third, Err(Unplaced::Held(_))));
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    assert_eq!(
        counted(engine, AdmissionResult::Held),
        1,
        "the part that stands again counts among this host's parts"
    );
    assert_eq!(held(engine), (vec![1.0, 2.0], 2), "it books none");
    drop((pair, second));
    assert_eq!(kept_records(engine), 0);
    task.abort();
}

#[test]
fn a_kept_decode_whose_call_takes_no_decode_books_its_part_again() {
    let mut document = later();
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let sides = Sides::two();
    let talks = [("x-talk", "talk-1")];
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        headers: &talks,
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    assert_eq!(first.decode_again(&request), Ok(()));
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));

    let asked_in_vain = || {
        let mut pair = engine.place(&request).expect("room on both pools");
        pair.sent(Side::Prefill);
        refuses.set(true);
        let asked = pair.decode_again(&request);
        refuses.set(false);
        assert_eq!(asked, Err(Unplaced::NoWorkers));
        pair
    };
    let ended = asked_in_vain();
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 1),
        "the part stands again behind the call's release"
    );
    drop(ended);
    assert_eq!(
        held(engine),
        (vec![2.0, 1.0], 0),
        "the prefill's end takes the part of a decode that stands chosen"
    );

    let mut sent = asked_in_vain();
    assert_eq!(held(engine), (vec![3.0, 2.0], 1));
    sent.sent(Side::Decode);
    assert_eq!(held(engine), (vec![3.0, 2.0], 0), "its send is read once");
    drop((first, sent));
    assert_eq!(kept_records(engine), 0, "no record outlives its pair");
}

#[test]
fn a_rule_that_panics_in_a_decode_calls_walk_leaves_the_part_booked() {
    let engine = hosted(&later());
    let sides = Sides::two();
    let fails = Cell::new(false);
    let admits = |_: &dyn Worker| -> bool {
        assert!(!fails.get(), "the route's rule failed");
        true
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    let mut pair = engine.place(&request).expect("room on both pools");
    pair.sent(Side::Prefill);
    assert_eq!(held(engine).1, 1, "the chosen decode books on");
    fails.set(true);
    let asked = catch_unwind(AssertUnwindSafe(|| pair.decode_again(&request).is_ok()));
    fails.set(false);
    assert!(asked.is_err(), "the rule's panic reaches the caller");
    assert!(pair.decode_chosen(), "the pair stands as before the call");
    assert_eq!(held(engine).1, 1, "its part stands booked again");
    drop(pair);
    assert_eq!(held(engine).1, 0, "the prefill's end takes the part");
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_prefills_end_that_takes_its_chosen_decodes_part_wakes_the_pair_that_waits() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits(1), 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Sides::two();
    let request = sides.request(true);
    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    let second = engine.place(&request).expect("room on both pools");
    assert_eq!(stood(engine).0[1], [1.0, 1.0], "a chosen decode a worker");
    let waits = engine.place(&request).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("no decode has room: {waits:?}");
    };
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(!turned(), "it waits for a decode");

    drop(first);
    assert_eq!(stood(engine).0[1].iter().sum::<f64>(), 1.0, "the part left");
    assert!(turned(), "the prefill's end is the call that wakes it");
    drop(second);
}

#[tokio::test]
async fn a_decode_call_wakes_a_ticket_filed_under_a_late_mark() {
    struct ClearLiveRead;
    impl Drop for ClearLiveRead {
        fn drop(&mut self) {
            clear_live_read_step();
        }
    }

    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits(2), 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Arc::new(Sides {
        published: [
            PublishedList::new(side("prefill", WorkerType::Prefill, 1)),
            PublishedList::new(side("decode", WorkerType::Decode, 2)),
        ],
        classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
    });
    let d0 = worker_id(sides.published[1].workers()[0].as_ref());
    let d1 = worker_id(sides.published[1].workers()[1].as_ref());
    let tried_d1 = [d1];
    let tried_d0 = [d0];
    let on_d0 = || PlaceRequest {
        tried: &tried_d1,
        ..sides.request(true)
    };
    let on_d1 = || PlaceRequest {
        tried: &tried_d0,
        ..sides.request(true)
    };

    let mut pair_b = engine.place(&on_d0()).expect("pair_b fits");
    pair_b.sent(Side::Prefill);

    let mut pair_c = engine.place(&on_d1()).expect("pair_c fits").kept();
    pair_c.sent(Side::Prefill);
    pair_c.sent(Side::Decode);
    pair_c.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));

    sides.published[1].workers()[0].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());

    let walk_accepted = Arc::new(AtomicBool::new(false));
    let phase = Arc::new(AtomicU8::new(0));
    let queued: Arc<parking_lot::Mutex<Option<Ticket>>> = Arc::new(parking_lot::Mutex::new(None));

    let pair_c_slot = RefCell::new(Some(pair_c));
    let walk_accepted_hook = Arc::clone(&walk_accepted);
    let phase_hook = Arc::clone(&phase);
    let queued_hook = Arc::clone(&queued);
    let sides_hook = Arc::clone(&sides);
    let _clear = ClearLiveRead;
    on_live_read_step(move |point| {
        let current = phase_hook.load(Ordering::SeqCst);
        if current == 0 && point == 1 && walk_accepted_hook.load(Ordering::SeqCst) {
            phase_hook.store(1, Ordering::SeqCst);
            if let Some(pair_c) = pair_c_slot.borrow_mut().as_mut() {
                pair_c.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
            }
        } else if current == 1 && point == 0 {
            phase_hook.store(2, Ordering::SeqCst);
            if let Err(Unplaced::Held(ticket)) = engine.place(&sides_hook.request(true)) {
                *queued_hook.lock() = Some(ticket);
            }
        }
    });

    let walk_accepted_admits = Arc::clone(&walk_accepted);
    let admits = |_: &dyn Worker| {
        walk_accepted_admits.store(true, Ordering::SeqCst);
        true
    };
    let pick_d1 = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    assert_eq!(pair_b.decode_again(&pick_d1), Ok(()));
    assert!(!pair_b.decode_chosen());
    assert_eq!(phase.load(Ordering::SeqCst), 2);

    let ticket = queued
        .lock()
        .take()
        .expect("ticket filed while the late mark stood");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "commit_decode must take the wake owed by its recheck"
    );
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("granted turn places");
    drop((placed, pair_b));
}

#[tokio::test]
async fn a_decode_call_between_an_applys_two_stores_keeps_a_waiting_ticket_pending_until_capacity_frees(
) {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut doc1 = holding(presets.clone(), 1, load_limits(2), 8);
    doc1.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let mut doc2 = holding(presets, 3, load_limits(2), 8);
    doc2.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&doc1);

    let standing = engine.in_force().applied;
    assert_eq!(engine.in_force().spec.generation(), 1);
    engine.apply(validated(&doc2)).expect("gen 3 applies");
    let next = engine.applied.swap(standing, Ordering::Release);
    assert_eq!(
        engine.in_force().spec.generation(),
        1,
        "test thread keeps gen 1 between apply's two stores"
    );

    let sides = single_pair_sides();
    let (pair_a, mut pair_b, ticket) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert_eq!(engine.in_force().spec.generation(), 3);
                let pair_a = engine.place(&sides.request(true)).expect("pair_a fits");
                let mut pair_b = engine.place(&sides.request(true)).expect("pair_b fits");
                pair_b.sent(Side::Prefill);
                let Err(Unplaced::Held(ticket)) = engine.place(&sides.request(true)) else {
                    panic!("gen 3 decode worker is full");
                };
                (pair_a, pair_b, ticket)
            })
            .join()
            .expect("gen 3 placement thread")
    });

    assert_eq!(engine.in_force().spec.generation(), 1);
    let outcome = pair_b.decode_again(&sides.request(true));
    engine.applied.store(next, Ordering::Release);
    assert_eq!(outcome, Ok(()));
    assert!(!pair_b.decode_chosen());

    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Pending,
        "same-worker decode call must convert gen-3 booking in place and keep ticket pending while decoder is full"
    );
    let still_held = engine.place(&PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    });
    assert!(
        matches!(still_held, Err(Unplaced::Held(again)) if again.id == ticket.id),
        "waiting ticket must stay held while both original pairs remain live"
    );
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 1),
        "gen-3 decoder keeps both requests charged with only pair_a's booking remaining"
    );

    drop(pair_a);
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "waiting ticket wakes once capacity actually opens"
    );
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("granted turn places");
    drop((placed, pair_b));
    assert_eq!(kept_records(engine), 0);
}

#[tokio::test]
async fn a_direct_decode_call_between_an_applys_two_stores_keeps_a_waiting_ticket_pending_until_capacity_frees(
) {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut doc1 = holding(presets.clone(), 1, load_limits(2), 8);
    doc1.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let mut doc2 = holding(presets, 3, load_limits(2), 8);
    doc2.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&doc1);

    let standing = engine.in_force().applied;
    assert_eq!(engine.in_force().spec.generation(), 1);
    engine.apply(validated(&doc2)).expect("gen 3 applies");
    let next = engine.applied.swap(standing, Ordering::Release);
    assert_eq!(
        engine.in_force().spec.generation(),
        1,
        "test thread keeps gen 1 between apply's two stores"
    );

    let sides = single_pair_sides();
    let now = Instant::now();
    let mut base_req = stated();
    base_req.facts.priority = -100;
    base_req.facts.phase = Phase::Prefill;
    base_req.constraints.decode_later = true;
    let (pair_a, mut pair_b, ticket) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert_eq!(engine.in_force().spec.generation(), 3);
                let pair_a = engine.place(&sides.request(true)).expect("pair_a fits");
                let asks = Asks {
                    members: WorkerLists::Pair(sides.lists()),
                    ..Asks::of(base_req, None)
                };
                let mut pair_b = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, now)
                    .expect("pair_b fits");
                pair_b.dispatched(now);
                let Err(Unplaced::Held(ticket)) = engine.place(&sides.request(true)) else {
                    panic!("gen 3 decode worker is full");
                };
                (pair_a, pair_b, ticket)
            })
            .join()
            .expect("gen 3 placement thread")
    });

    assert_eq!(engine.in_force().spec.generation(), 1);
    let asks = Asks {
        members: WorkerLists::Pair(sides.lists()),
        ..Asks::of(base_req, None)
    };
    let outcome = pair_b.decide_decode_under(&asks, now);
    engine.applied.store(next, Ordering::Release);
    assert!(outcome.is_ok(), "direct decode call succeeds: {outcome:?}");
    assert!(!pair_b.decode_chosen());

    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Pending,
        "direct same-worker decode call must convert gen-3 booking in place and keep ticket pending while decoder is full"
    );
    let still_held = engine.place(&PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    });
    assert!(
        matches!(still_held, Err(Unplaced::Held(again)) if again.id == ticket.id),
        "waiting ticket must stay held while both original pairs remain live"
    );
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 1),
        "gen-3 decoder keeps both requests charged with only pair_a's booking remaining"
    );

    drop(pair_a);
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "waiting ticket wakes once capacity actually opens"
    );
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("granted turn places");
    drop((placed, pair_b));
    assert_eq!(kept_records(engine), 0);
}

#[tokio::test]
async fn a_cross_worker_decode_call_between_an_applys_two_stores_wakes_a_ticket_in_the_newer_document(
) {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut doc1 = holding(presets.clone(), 1, load_limits(1), 8);
    doc1.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let mut doc2 = holding(presets, 3, load_limits(1), 8);
    doc2.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&doc1);

    let standing = engine.in_force().applied;
    assert_eq!(engine.in_force().spec.generation(), 1);
    engine.apply(validated(&doc2)).expect("gen 3 applies");
    let next = engine.applied.swap(standing, Ordering::Release);
    assert_eq!(
        engine.in_force().spec.generation(),
        1,
        "test thread keeps gen 1 between apply's two stores"
    );

    let sides = Sides::two();
    let (pair_a, mut pair_b, chosen, ticket) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert_eq!(engine.in_force().spec.generation(), 3);
                let pair_a = engine.place(&sides.request(true)).expect("pair_a fits");
                let first_is_zero = stood(engine).0[1][0] == 1.0;
                let second_idx = usize::from(first_is_zero);
                let mut pair_b = engine.place(&sides.request(true)).expect("pair_b fits");
                pair_b.sent(Side::Prefill);
                let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
                let Err(Unplaced::Held(ticket)) = engine.place(&sides.request(true)) else {
                    panic!("gen 3 decode workers are full");
                };
                (pair_a, pair_b, chosen, ticket)
            })
            .join()
            .expect("gen 3 placement thread")
    });

    assert_eq!(engine.in_force().spec.generation(), 1);
    let tried = [chosen];
    let pick_other = PlaceRequest {
        tried: &tried,
        ..sides.request(true)
    };
    let outcome = pair_b.decode_again(&pick_other);
    engine.applied.store(next, Ordering::Release);
    assert_eq!(outcome, Ok(()));
    assert!(!pair_b.decode_chosen());

    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "cross-worker decode call freeing its booked decoder must wake the newer document's ticket"
    );
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("granted turn places");
    drop((placed, pair_a, pair_b));
    assert_eq!(kept_records(engine), 0);
}

fn single_pair_sides() -> Sides {
    Sides {
        published: [
            PublishedList::new(side("prefill", WorkerType::Prefill, 1)),
            PublishedList::new(side("decode", WorkerType::Decode, 1)),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    }
}

fn later_with_limit(decodes: u32) -> PolicySpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits(decodes), 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

#[tokio::test]
async fn a_rejected_decode_retry_does_not_wake_a_waiting_ticket_past_the_decode_limit() {
    let engine = hosted(&later_with_limit(1));
    let sides = single_pair_sides();
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut first = engine.place(&request).expect("first pair fits");
    first.sent(Side::Prefill);
    let Err(Unplaced::Held(ticket)) = engine.place(&request) else {
        panic!("decode worker is at its one-request limit");
    };
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(!turned(), "second pair waits while first holds decode");

    refuses.set(true);
    assert_eq!(first.decode_again(&request), Err(Unplaced::NoWorkers));
    refuses.set(false);
    assert!(first.decode_chosen(), "pair keeps its standing decode");
    assert!(
        !turned(),
        "rejected decode retry must not wake waiting ticket while standing booking remains"
    );
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Pending);
    assert_eq!(held(engine).1, 1, "standing decode booking remains");
    let still_held = engine.place(&PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    });
    assert!(
        matches!(still_held, Err(Unplaced::Held(again)) if again.id == ticket.id),
        "waiting ticket must stay held past rollback"
    );

    drop(first);
    assert!(turned(), "dropping the first pair wakes the waiting ticket");
    let second = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("woken ticket places once capacity is truly free");
    drop(second);
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_rejected_decode_retry_picking_another_worker_does_not_wake_a_waiting_ticket() {
    let engine = hosted(&later_with_limit(1));
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let mut second = engine.place(&sides.request(true)).expect("second pair");
    second.sent(Side::Prefill);
    assert_eq!(stood(engine).0[1], [1.0, 1.0], "both decodes full");

    let Err(Unplaced::Held(ticket)) = engine.place(&sides.request(true)) else {
        panic!("both decodes are at their one-request limit");
    };
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(!turned(), "third pair waits while both decodes are full");

    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let tried = [chosen];
    let rejects = |_: &dyn Worker| false;
    let unsendable = PlaceRequest {
        tried: &tried,
        admits: Some(&rejects),
        ..sides.request(true)
    };
    assert_eq!(second.decode_again(&unsendable), Err(Unplaced::NoWorkers));
    assert!(second.decode_chosen());
    assert!(
        !turned(),
        "rejected decode retry onto another worker must not wake waiting ticket"
    );
    assert_eq!(held(engine).1, 2, "both pairs keep their bookings");

    drop(second);
    assert!(turned(), "dropping second pair opens room for the waiter");
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("woken ticket places");
    drop((first, third));
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_rejected_kept_decode_retry_does_not_wake_a_waiting_ticket() {
    let mut document = later_with_limit(1);
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let sides = single_pair_sides();
    let talks = [("x-talk", "talk-1")];
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        headers: &talks,
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut seed = engine.place(&request).expect("seed pair fits");
    seed.sent(Side::Prefill);
    assert_eq!(seed.decode_again(&request), Ok(()));
    seed.sent(Side::Decode);
    drop(seed);

    let mut first = engine.place(&request).expect("pinned pair fits");
    first.sent(Side::Prefill);
    let Err(Unplaced::Held(ticket)) = engine.place(&request) else {
        panic!("decode worker is at its one-request limit");
    };
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(!turned());

    refuses.set(true);
    assert_eq!(first.decode_again(&request), Err(Unplaced::NoWorkers));
    refuses.set(false);
    assert!(first.decode_chosen());
    assert!(
        !turned(),
        "rejected kept decode retry must not wake waiting ticket"
    );
    assert_eq!(held(engine).1, 1);

    drop(first);
    assert!(turned());
    let second = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request
        })
        .expect("woken ticket places");
    drop(second);
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_panicking_decode_retry_walk_does_not_wake_a_waiting_ticket() {
    let engine = hosted(&later_with_limit(1));
    let sides = single_pair_sides();
    let fails = Cell::new(false);
    let admits = |_: &dyn Worker| -> bool {
        assert!(!fails.get(), "the route rule failed");
        true
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut first = engine.place(&request).expect("first pair fits");
    first.sent(Side::Prefill);
    let Err(Unplaced::Held(ticket)) = engine.place(&request) else {
        panic!("decode worker is at its one-request limit");
    };
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(!turned());

    fails.set(true);
    let asked = catch_unwind(AssertUnwindSafe(|| first.decode_again(&request).is_ok()));
    fails.set(false);
    assert!(asked.is_err(), "walk panic propagates to caller");
    assert!(first.decode_chosen());
    assert!(
        !turned(),
        "panicking decode retry walk must not wake waiting ticket"
    );
    assert_eq!(held(engine).1, 1);

    drop(first);
    assert!(turned());
    let second = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request
        })
        .expect("woken ticket places");
    drop(second);
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_rejected_decode_retry_under_preemption_does_not_wake_a_waiting_ticket() {
    let engine = hosted(&put_out::putting_out(later_with_limit(1)));
    let sides = single_pair_sides();
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };

    let (placed, wait) = engine.preemptible(|| engine.place(&request));
    let mut first = placed.expect("first pair fits");
    let _wait = wait.expect("first pair is listed as preemptible");
    first.sent(Side::Prefill);
    let Err(Unplaced::Held(ticket)) = engine.place(&request) else {
        panic!("decode worker is at its one-request limit");
    };
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(!turned());

    refuses.set(true);
    assert_eq!(first.decode_again(&request), Err(Unplaced::NoWorkers));
    refuses.set(false);
    assert!(first.decode_chosen());
    assert!(
        !turned(),
        "rejected decode retry under preemption must not wake waiting ticket"
    );
    assert_eq!(held(engine).1, 1);

    drop(first);
    assert!(turned());
    let second = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request
        })
        .expect("woken ticket places");
    drop(second);
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_rejected_same_worker_decode_retry_does_not_double_count_under_concurrent_sweep() {
    struct ClearSetStep;
    impl Drop for ClearSetStep {
        fn drop(&mut self) {
            clear_set_step();
        }
    }

    let load_limits = json!({
        "decode": [{
            "limit": 3,
            "reopen_at_percent": 50,
            "metrics": [{ "name": "sent.requests" }],
        }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = single_pair_sides();

    let mut first = engine.place(&sides.request(true)).expect("1/3");
    let second = engine.place(&sides.request(true)).expect("2/3");
    first.sent(Side::Prefill);

    let (in_walk_tx, in_walk_rx) = mpsc::channel();
    let (go_reject_tx, go_reject_rx) = mpsc::channel();
    let (walk_done_tx, walk_done_rx) = mpsc::channel();
    let fired = Arc::new(AtomicBool::new(false));
    let fired_hook = Arc::clone(&fired);

    let sides_ref = &sides;
    let first_ref = &mut first;
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let admits = |_: &dyn Worker| {
                in_walk_tx.send(()).expect("signal walk entered");
                go_reject_rx.recv().expect("wait for restate midpoint");
                false
            };
            let unsendable = PlaceRequest {
                admits: Some(&admits),
                ..sides_ref.request(true)
            };
            assert_eq!(
                first_ref.decode_again(&unsendable),
                Err(Unplaced::NoWorkers)
            );
            assert!(first_ref.decode_chosen());
            walk_done_tx.send(()).expect("signal rollback done");
        });

        in_walk_rx.recv().expect("walk entered");
        let _clear = ClearSetStep;
        on_set_step(move || {
            if !fired_hook.swap(true, Ordering::SeqCst) {
                go_reject_tx.send(()).expect("signal reject");
                walk_done_rx.recv().expect("wait for rollback");
            }
        });
        engine.sweep(Instant::now());
        clear_set_step();
    });
    assert!(
        fired.load(Ordering::SeqCst),
        "restate midpoint hook ran during concurrent sweep"
    );

    engine.sweep(Instant::now());
    let third = engine
        .place(&sides.request(true))
        .expect("decode worker stayed open at 2/3 below limit 3");
    drop((first, second, third));
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_cross_worker_rejected_decode_retry_keeps_its_standing_slot_across_concurrent_sweep() {
    let engine = hosted(&later_with_limit(1));
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let mut second = engine.place(&sides.request(true)).expect("second pair");
    second.sent(Side::Prefill);
    assert_eq!(stood(engine).0[1], [1.0, 1.0], "both decodes full");

    let Err(Unplaced::Held(ticket)) = engine.place(&sides.request(true)) else {
        panic!("both decodes are at their one-request limit");
    };
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(!turned());

    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let tried = [chosen];
    let checked = Cell::new(false);
    let rejects = |_: &dyn Worker| {
        checked.set(true);
        engine.sweep(Instant::now());
        assert!(
            !turned(),
            "concurrent sweep during cross-worker walk must not grant waiting ticket"
        );
        false
    };
    let unsendable = PlaceRequest {
        tried: &tried,
        admits: Some(&rejects),
        ..sides.request(true)
    };
    assert_eq!(second.decode_again(&unsendable), Err(Unplaced::NoWorkers));
    assert!(checked.get(), "walk ran the rejection callback");
    assert!(second.decode_chosen());
    assert!(!turned());
    assert_eq!(held(engine).1, 2);

    drop(second);
    assert!(turned());
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("woken ticket places once capacity is truly free");
    drop((first, third));
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn a_cross_worker_rejected_decode_retry_keeps_its_standing_slot_against_concurrent_place() {
    let engine = hosted(&later_with_limit(1));
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let mut second = engine.place(&sides.request(true)).expect("second pair");
    second.sent(Side::Prefill);
    assert_eq!(stood(engine).0[1], [1.0, 1.0], "both decodes full");

    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let tried = [chosen];
    let filed = Cell::new(None);
    let rejects = |_: &dyn Worker| {
        let rival = engine.place(&sides.request(true));
        let Err(Unplaced::Held(ticket)) = rival else {
            panic!("concurrent placement with no prior waiter must not steal standing slot");
        };
        filed.set(Some(ticket));
        false
    };
    let unsendable = PlaceRequest {
        tried: &tried,
        admits: Some(&rejects),
        ..sides.request(true)
    };
    assert_eq!(second.decode_again(&unsendable), Err(Unplaced::NoWorkers));
    let ticket = filed.get().expect("walk ran rival placement");
    let turned = || engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES);
    assert!(second.decode_chosen());
    assert!(!turned());
    assert_eq!(held(engine).1, 2);

    drop(second);
    assert!(turned());
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("woken ticket places once capacity is truly free");
    drop((first, third));
    assert_eq!(kept_records(engine), 0);
}

struct PanicWaker(AtomicBool);

impl Wake for PanicWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
        panic!("ticket waker panicked");
    }
}

#[tokio::test]
async fn a_panicking_ticket_waker_on_accepted_decode_retry_completes_the_placement_handoff() {
    let engine = hosted(&later_with_limit(1));
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let other_idx = 1 - second_idx;
    let mut second = engine.place(&sides.request(true)).expect("second pair");
    second.sent(Side::Prefill);

    let Err(Unplaced::Held(ticket)) = engine.place(&sides.request(true)) else {
        panic!("both decodes are at their one-request limit");
    };
    let panic_waker = Arc::new(PanicWaker(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&panic_waker));
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let other = worker_id(sides.published[1].workers()[other_idx].as_ref());
    let tried = [chosen];
    let pick_other = PlaceRequest {
        tried: &tried,
        ..sides.request(true)
    };
    assert_eq!(second.decode_again(&pick_other), Ok(()));
    assert!(
        panic_waker.0.load(Ordering::SeqCst),
        "panicking waker was invoked"
    );
    assert_eq!(engine.unheard(), 1, "waker panic was contained");
    assert_eq!(second.decode_id(), Some(other), "guard switched decode");
    assert_eq!(
        second.decode.as_deref().map(worker_id),
        Some(other),
        "placement installed the new decode worker"
    );

    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("woken ticket places");
    drop((first, second, third));
    assert_eq!(kept_records(engine), 0);
}

#[tokio::test]
async fn a_panicking_ticket_waker_on_decide_decode_under_completes_the_guard_handoff() {
    let engine = hosted(&later_with_limit(1));
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let other_idx = 1 - second_idx;

    let now = Instant::now();
    let mut base_req = stated();
    base_req.facts.priority = -100;
    base_req.facts.phase = Phase::Prefill;
    base_req.constraints.decode_later = true;
    let asks = Asks {
        members: WorkerLists::Pair(sides.lists()),
        ..Asks::of(base_req, None)
    };
    let mut second =
        DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, now).expect("second guard");
    assert!(second.decode_chosen());
    second.dispatched(now);
    assert_eq!(stood(engine).0[1], [1.0, 1.0]);

    let Err(Unplaced::Held(ticket)) = engine.place(&sides.request(true)) else {
        panic!("both decodes are at their one-request limit");
    };
    let panic_waker = Arc::new(PanicWaker(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&panic_waker));
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);

    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let other = worker_id(sides.published[1].workers()[other_idx].as_ref());
    let tried = [chosen];
    let mut retry_req = base_req;
    retry_req.constraints.excluded = &tried;
    let retry_asks = Asks {
        members: WorkerLists::Pair(sides.lists()),
        ..Asks::of(retry_req, None)
    };
    let again = *second
        .decide_decode_under(&retry_asks, now)
        .expect("waker panic must not abort direct decode handoff");
    assert!(
        panic_waker.0.load(Ordering::SeqCst),
        "panicking waker was invoked"
    );
    assert_eq!(engine.unheard(), 1, "waker panic was contained");
    assert!(!second.decode_chosen());
    assert_eq!(
        again
            .pick()
            .and_then(|p| p.targets.first())
            .and_then(|t| t.pair)
            .map(|p| p.decode_id),
        Some(other)
    );
    assert_eq!(second.target().pair.map(|p| p.decode_id), Some(other));

    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("woken ticket places");
    drop((first, second, third));
    assert_eq!(kept_records(engine), 0);
}

#[test]
fn decode_replay_under_shed_when_all_vetoed_does_not_admit_stalled_overload_vetoed_partner() {
    use smg_worker::runtime::StallReason;

    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits(2), 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let engine = hosted(&document);
    let sides = Sides {
        published: [
            PublishedList::new(side("prefill", WorkerType::Prefill, 1)),
            PublishedList::new(side("decode", WorkerType::Decode, 3)),
        ],
        classes: PartnerClasses::number_first(3, [(&[0_u32, 1, 2][..], &[0_u32][..])]),
    };
    let p0 = worker_id(sides.published[0].workers()[0].as_ref());
    let d0 = worker_id(sides.published[1].workers()[0].as_ref());
    let d2 = worker_id(sides.published[1].workers()[2].as_ref());
    let request_for = |later: bool| PlaceRequest {
        priority: 0,
        ..sides.request(later)
    };
    let only_d0 = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id == p0 || id == d0
    };
    let only_d2 = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id == p0 || id == d2
    };

    let mut pair = engine
        .place(&PlaceRequest {
            admits: Some(&only_d0),
            ..request_for(true)
        })
        .expect("initial pair chooses preferred decode d0");
    pair.sent(Side::Prefill);

    let fill_req = PlaceRequest {
        admits: Some(&only_d2),
        ..request_for(false)
    };
    let fill_1 = engine.place(&fill_req).expect("fill d2 first slot");
    let fill_2 = engine.place(&fill_req).expect("fill d2 second slot");

    let decodes = sides.published[1].workers();
    assert!(decodes[0].set_overloaded(true));
    assert!(decodes[1].set_overloaded(true));
    assert!(decodes[1].set_stall(Some(StallReason::Unreachable)));
    engine.sweep(Instant::now());

    let replayed = pair.decode_again(&request_for(true));
    assert!(
        matches!(replayed, Err(Unplaced::Shed { .. })),
        "decode replay under shed_when_all_vetoed must shed instead of admitting stalled+vetoed d1: {replayed:?}"
    );
    drop((pair, fill_1, fill_2));
}
