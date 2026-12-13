//! The cases of a pair's booking across its decode call: a call that
//! takes no decode leaves the pair as it stood before the call, and the
//! part it booked on the decodes' load limits with it.

use std::{
    cell::Cell,
    collections::HashMap,
    panic::{catch_unwind, AssertUnwindSafe},
};

use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};
use tokio::time::{sleep, Duration};

use super::*;
use crate::engine::{
    framework::admission::booked::{tests::records, DECODES, FIRST},
    in_process::task::tests::{monitor, settle, spawned},
};

/// The load limits of a pair's cases: a load limit a side that counts the
/// side's sends, four of them a prefill and `decodes` a decode.
fn load_limits(decodes: u32) -> Value {
    json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": decodes, "metrics": [{ "name": "sent.requests" }] }],
    })
}

/// A pair's document under `enforce` whose decode is decided behind its
/// prefill, with four sends a decode.
fn later() -> PolicySpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits(4), 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

/// One report of each worker of [`Sides::two`], sampled now, that states
/// no request of its own.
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

/// How many records the engine in force keeps of its bookings, with a
/// pool or with none.
fn kept_records(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    records(admitted.expect("an admission is on"))
}

/// A decode call that can send to none of its decodes leaves the pair as
/// it stood before the call, its decode chosen again. The part the pair
/// booked stands on the decodes' load limits again, with no test of room. A
/// count of sends took the side the call issued, and a report of that
/// decode sampled behind the issue ends that count: the load limit then reads
/// the pair by its part, until the pair's next word. The send of the
/// chosen decode ends the part and is counted once, a later call that
/// takes its decode ends it at its issue, and the prefill's end takes it.
/// No record outlives its pair.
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
    // A pair whose prefill was sent, and whose decode call took no decode.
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
    // A report of each worker sampled behind the call ends the count of
    // the side the call issued, and of the prefill's send.
    sleep(Duration::from_secs(2)).await;
    feed.publish(&reports());
    settle().await;
    assert_eq!(
        held(engine),
        (vec![0.0, 1.0], 1),
        "the decodes' load limit reads the pair by its part"
    );
    // The host sends the decode that stands chosen.
    sent.sent(Side::Decode);
    assert_eq!(held(engine), (vec![0.0, 1.0], 0), "its send is read once");

    // A later call that takes its decode ends the part at its issue.
    let mut asked = asked_in_vain();
    assert_eq!(held(engine).1, 1);
    assert_eq!(asked.decode_again(&request), Ok(()));
    assert_eq!(held(engine).1, 0, "the call's issue is the decode's send");
    asked.sent(Side::Decode);

    // The prefill's end takes the part of a decode that stands chosen.
    let ended = asked_in_vain();
    assert_eq!(held(engine).1, 1);
    drop(ended);
    assert_eq!(held(engine).1, 0, "the prefill's end takes the part");

    // Reports sampled behind every send: each part ended once.
    sleep(Duration::from_secs(2)).await;
    feed.publish(&reports());
    settle().await;
    assert_eq!(held(engine), (vec![0.0, 0.0], 0));
    drop((sent, asked));
    assert_eq!(kept_records(engine), 0, "no record outlives its pair");
    task.abort();
}

/// Under `count-only` at a `share` under 1 the admission keeps a booking
/// too, and holds no request. The part that stands again behind such a
/// call fills this host's share of the decodes' room. One pair more
/// passes beside it, as beside any part of the host's own, and the pair
/// behind that one is counted `would-hold`, and placed at once with no
/// part booked.
#[tokio::test(start_paused = true)]
async fn under_count_only_at_a_share_under_one_the_part_booked_again_is_counted() {
    // Two decodes of one send each: this host's half of their room is one.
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

    // The part that stands again is this host's half of the decodes' room:
    // one pair more passes beside it, and books its own.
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

/// The same of a decode its sessions rule keeps from the profile. No
/// count took its issue, so its part stood on through the call, and the
/// call's release of the side ended it. It stands again behind the call
/// and leaves as a chosen decode's part leaves: with its prefill's end,
/// or at the send of the chosen decode, which the admissions' own count
/// takes.
#[test]
fn a_kept_decode_whose_call_takes_no_decode_books_its_part_again() {
    let mut document = later();
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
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

    // The talk's first pair is its profiles': a count of sends takes each
    // side, the decode at its call.
    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    assert_eq!(first.decode_again(&request), Ok(()));
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));

    // Its next pairs follow the pins: the rule places each side alone.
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

/// A route's rule that panics in a decode call's walk passes its panic to
/// the call's caller, and the pair stands as before the call there too:
/// its part stands booked again, and leaves with its prefill's end.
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

/// A prefill's end that takes its chosen decode's part off a decode wakes a waiting pair there.
#[test]
fn a_prefills_end_that_takes_its_chosen_decodes_part_wakes_the_pair_that_waits() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits(1), 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Sides::two();
    let request = sides.request(true);
    // Each decode holds one pair's part: both stand at their limit of one.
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
