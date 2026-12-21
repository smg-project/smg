use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    future::Future,
    panic::{catch_unwind, AssertUnwindSafe},
    pin::pin,
    sync::atomic::{AtomicBool, AtomicU8, Ordering},
    task::{Context, Poll, Waker},
};

use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};
use tokio::time::{sleep, Duration};

use super::*;
use crate::{
    engine::{
        framework::admission::booked::{
            tests::{records, worker_on_reader},
            DECODES, FIRST,
        },
        in_process::task::tests::{monitor, settle, spawned},
    },
    tracking::rank_credit::tests::ended::{clear_live_read_step, on_live_read_step},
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
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 0);
    assert_eq!(held(engine), (vec![1.0, 2.0], 2), "the second's part");
    let third = engine.place(&request).expect("placed at once");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    assert_eq!(
        counted(engine, AdmissionResult::WouldHold),
        1,
        "the part that stands again counts among this host's parts"
    );
    assert_eq!(held(engine), (vec![1.0, 2.0], 2), "it books none");
    drop((pair, second, third));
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
async fn a_decode_call_that_takes_no_decode_wakes_a_ticket_filed_under_a_late_mark() {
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
            PublishedList::new(side("decode", WorkerType::Decode, 1)),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    });

    let mut pair_a = engine
        .place(&sides.request(true))
        .expect("pair_a fits")
        .kept();
    pair_a.sent(Side::Prefill);
    pair_a.sent(Side::Decode);

    let mut pair_b = engine.place(&sides.request(true)).expect("pair_b fits");
    pair_b.sent(Side::Prefill);

    let decode_on = {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admission");
        worker_on_reader(admitted, 1)
    };
    let walk_rejected = Arc::new(AtomicBool::new(false));
    let phase = Arc::new(AtomicU8::new(0));
    let queued: Arc<parking_lot::Mutex<Option<Ticket>>> = Arc::new(parking_lot::Mutex::new(None));

    let pair_a_slot = RefCell::new(Some(pair_a));
    let walk_rejected_hook = Arc::clone(&walk_rejected);
    let phase_hook = Arc::clone(&phase);
    let queued_hook = Arc::clone(&queued);
    let sides_hook = Arc::clone(&sides);
    let _clear = ClearLiveRead;
    on_live_read_step(move |point| {
        let current = phase_hook.load(Ordering::SeqCst);
        if current == 0
            && point == 1
            && walk_rejected_hook.load(Ordering::SeqCst)
            && decode_on() == 3
        {
            phase_hook.store(1, Ordering::SeqCst);
            if let Some(pair_a) = pair_a_slot.borrow_mut().as_mut() {
                pair_a.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
            }
        } else if current == 1 && point == 0 {
            phase_hook.store(2, Ordering::SeqCst);
            if let Err(Unplaced::Held(ticket)) = engine.place(&sides_hook.request(true)) {
                *queued_hook.lock() = Some(ticket);
            }
        }
    });

    let walk_rejected_admits = Arc::clone(&walk_rejected);
    let admits = |_: &dyn Worker| {
        walk_rejected_admits.store(true, Ordering::SeqCst);
        false
    };
    let unsendable = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    assert_eq!(pair_b.decode_again(&unsendable), Err(Unplaced::NoWorkers));
    assert!(pair_b.decode_chosen());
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
        "decode_stands_again must take the wake owed by its recheck"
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
async fn a_decode_call_between_an_applys_two_stores_wakes_a_ticket_in_the_newer_document() {
    struct ClearLiveRead;
    impl Drop for ClearLiveRead {
        fn drop(&mut self) {
            clear_live_read_step();
        }
    }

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

    let sides = Arc::new(Sides {
        published: [
            PublishedList::new(side("prefill", WorkerType::Prefill, 1)),
            PublishedList::new(side("decode", WorkerType::Decode, 1)),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    });

    let (pair_a, mut pair_b) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert_eq!(engine.in_force().spec.generation(), 3);
                let mut pair_a = engine
                    .place(&sides.request(true))
                    .expect("pair_a fits")
                    .kept();
                pair_a.sent(Side::Prefill);
                pair_a.sent(Side::Decode);

                let mut pair_b = engine.place(&sides.request(true)).expect("pair_b fits");
                pair_b.sent(Side::Prefill);
                (pair_a, pair_b)
            })
            .join()
            .expect("gen 3 placement thread")
    });

    let decode_on = {
        let doc = engine.document.load_full();
        assert_eq!(doc.spec.generation(), 3);
        let admitted = doc.spec.engine().admitted().expect("admission");
        worker_on_reader(admitted, 1)
    };
    let walk_rejected = Arc::new(AtomicBool::new(false));
    let phase = Arc::new(AtomicU8::new(0));
    let queued: Arc<parking_lot::Mutex<Option<Ticket>>> = Arc::new(parking_lot::Mutex::new(None));

    let pair_a_slot = RefCell::new(Some(pair_a));
    let walk_rejected_hook = Arc::clone(&walk_rejected);
    let phase_hook = Arc::clone(&phase);
    let queued_hook = Arc::clone(&queued);
    let sides_hook = Arc::clone(&sides);
    let _clear = ClearLiveRead;
    on_live_read_step(move |point| {
        let current = phase_hook.load(Ordering::SeqCst);
        if current == 0
            && point == 1
            && walk_rejected_hook.load(Ordering::SeqCst)
            && decode_on() == 2
        {
            phase_hook.store(1, Ordering::SeqCst);
            if let Some(pair_a) = pair_a_slot.borrow_mut().as_mut() {
                pair_a.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
            }
        } else if current == 1 && point == 0 {
            phase_hook.store(2, Ordering::SeqCst);
            let filed = std::thread::scope(|scope| {
                scope
                    .spawn(|| engine.place(&sides_hook.request(true)))
                    .join()
                    .expect("gen 3 ticket thread")
            });
            if let Err(Unplaced::Held(ticket)) = filed {
                *queued_hook.lock() = Some(ticket);
            }
        }
    });

    let walk_rejected_admits = Arc::clone(&walk_rejected);
    let admits = |_: &dyn Worker| {
        walk_rejected_admits.store(true, Ordering::SeqCst);
        false
    };
    let unsendable = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    assert_eq!(engine.in_force().spec.generation(), 1);
    let outcome = pair_b.decode_again(&unsendable);
    engine.applied.store(next, Ordering::Release);
    assert_eq!(outcome, Err(Unplaced::NoWorkers));
    assert!(pair_b.decode_chosen());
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
        "decode_stands_again must read the cell and wake the newer document's ticket"
    );
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("granted turn places");
    drop((placed, pair_b));
}
