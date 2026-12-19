//! A word of a lease that is told behind a later document ends its request's booking in the
//! lease's own document, while that document lives. The document in force never held the
//! booking, and counts none of it.

use std::cell::Cell;

use super::*;
use crate::engine::{
    framework::admission::booked::tests::records, in_process::SpecHandle, view::WorkerId,
};

fn singles(generation: u64) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    holding(stock("round_robin"), generation, load_limits, 8)
}

/// Both pools enforce a limit of sends, and a pair's decode is decided behind its prefill.
fn pairs(generation: u64) -> PolicySpec {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, generation, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

/// [`pairs`] under a sessions rule that keeps a pinned side from its profile.
fn kept_pairs(generation: u64) -> PolicySpec {
    let mut document = pairs(generation);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

/// What `document`'s own load limits count, a sum for each limit, and how many of its requests
/// stand booked ahead of a send.
fn own(document: &SpecHandle) -> (Vec<f64>, usize) {
    let admitted = document.engine().admitted().expect("an admission is on");
    let loads = on_workers(admitted).0;
    let sums = loads.iter().map(|limit| limit.iter().sum()).collect();
    (sums, booked(admitted))
}

fn prefill_ended(served: WorkerId) -> Outcome {
    Outcome {
        side: Side::Prefill,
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

#[test]
fn a_release_behind_a_reload_ends_a_singles_booking_in_its_own_document() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let earlier = engine.spec();
    let first = place().expect("room under two");
    assert_eq!(own(&earlier), (vec![1.0], 1), "booked under generation 1");
    engine.apply(validated(&singles(2))).expect("applies");
    drop(place().expect("generation 2 staffs its pool"));

    drop(first);
    assert_eq!(own(&earlier), (vec![0.0], 0), "ended where it was booked");
    assert_eq!(held(engine), (vec![0.0], 0), "generation 2 held none of it");
}

#[test]
fn a_dispatch_behind_a_reload_ends_a_singles_booking_in_its_own_document() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let earlier = engine.spec();
    let mut first = place().expect("room under two");
    engine.apply(validated(&singles(2))).expect("applies");
    drop(place().expect("generation 2 staffs its pool"));

    first.sent(Side::Single);
    assert_eq!(own(&earlier), (vec![0.0], 0), "the part ended with no send");
    assert_eq!(held(engine), (vec![1.0], 0), "generation 2 counts the send");
    drop(first);
}

#[test]
fn a_pairs_dispatches_behind_a_reload_end_its_parts_in_its_own_document() {
    let engine = hosted(&pairs(1));
    let sides = Sides::two();
    let request = sides.request(true);
    let earlier = engine.spec();
    let mut pair = engine.place(&request).expect("room on both pools");
    assert_eq!(own(&earlier), (vec![1.0, 1.0], 1), "both parts book");
    engine.apply(validated(&pairs(2))).expect("applies");

    pair.sent(Side::Prefill);
    assert_eq!(own(&earlier), (vec![0.0, 1.0], 1), "the prefills' part");
    pair.sent(Side::Decode);
    assert_eq!(own(&earlier), (vec![0.0, 0.0], 0), "the chosen decode's");
    drop(pair);
}

#[test]
fn a_prefills_end_behind_a_reload_takes_its_chosen_decodes_part_in_its_own_document() {
    let engine = hosted(&pairs(1));
    let sides = Sides::two();
    let request = sides.request(true);
    let earlier = engine.spec();
    let mut pair = engine.place(&request).expect("room on both pools");
    pair.sent(Side::Prefill);
    assert_eq!(own(&earlier), (vec![1.0, 1.0], 1), "the decode books on");
    engine.apply(validated(&pairs(2))).expect("applies");

    pair.ended(Side::Prefill, prefill_ended(pair.id()));
    assert_eq!(
        own(&earlier),
        (vec![1.0, 0.0], 0),
        "the prefill's send stands as generation 1 read it, and the decodes' part left"
    );
    drop(pair);
}

#[test]
fn a_pairs_release_behind_a_reload_ends_both_parts_in_its_own_document() {
    let engine = hosted(&pairs(1));
    let sides = Sides::two();
    let request = sides.request(true);
    let earlier = engine.spec();
    let pair = engine.place(&request).expect("room on both pools");
    engine.apply(validated(&pairs(2))).expect("applies");

    drop(pair);
    assert_eq!(own(&earlier), (vec![0.0, 0.0], 0), "given up whole");
    let admitted = earlier.engine().admitted().expect("an admission is on");
    assert_eq!(records(admitted), 0, "no record outlives its pair");
}

/// The call's issue ends the decodes' part, as a count of the engine in force took the decode
/// there. A call that takes no decode gives the side up by name and books the part again.
#[test]
fn a_decode_call_behind_a_reload_moves_its_pairs_part_in_its_own_document() {
    let engine = hosted(&pairs(1));
    let sides = Sides::two();
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    let earlier = engine.spec();
    let mut pair = engine.place(&request).expect("room on both pools");
    pair.sent(Side::Prefill);
    engine.apply(validated(&pairs(2))).expect("applies");

    refuses.set(true);
    assert_eq!(pair.decode_again(&request), Err(Unplaced::NoWorkers));
    refuses.set(false);
    assert_eq!(
        own(&earlier),
        (vec![1.0, 1.0], 1),
        "a call that took no decode left the part booked again"
    );
    assert_eq!(pair.decode_again(&request), Ok(()));
    assert_eq!(
        own(&earlier),
        (vec![1.0, 0.0], 0),
        "the call's issue ended the decodes' part"
    );
    drop(pair);
    let admitted = earlier.engine().admitted().expect("an admission is on");
    assert_eq!(records(admitted), 0, "no record outlives its pair");
}

/// No count takes a kept decode at its call's issue: its part books on past its prefill's end,
/// to its own send.
#[test]
fn a_kept_decode_called_behind_a_reload_books_on_to_its_send_in_its_own_document() {
    let engine = hosted(&kept_pairs(1));
    let sides = Sides::two();
    let talks = [("x-talk", "talk-1")];
    let request = PlaceRequest {
        headers: &talks,
        ..sides.request(true)
    };
    // The first pair goes through the profiles and pins its session's two sides.
    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    assert_eq!(first.decode_again(&request), Ok(()));
    first.sent(Side::Decode);
    let earlier = engine.spec();
    let mut kept = engine.place(&request).expect("room on both pools");
    kept.sent(Side::Prefill);
    assert_eq!(own(&earlier), (vec![2.0, 2.0], 1), "the decode books on");
    engine.apply(validated(&kept_pairs(2))).expect("applies");

    assert_eq!(kept.decode_again(&request), Ok(()));
    kept.ended(Side::Prefill, prefill_ended(kept.id()));
    assert_eq!(
        own(&earlier),
        (vec![2.0, 2.0], 1),
        "the part stands past its call and its prefill's end"
    );
    kept.sent(Side::Decode);
    assert_eq!(own(&earlier), (vec![2.0, 1.0], 0), "its send ended it");
    drop((first, kept));
}

/// How many documents the engine keeps the admissions of.
fn kept_documents(engine: &InProcess) -> usize {
    let kept = engine.admitted_under.get();
    kept.map_or(0, |kept| kept.lock().len())
}

#[test]
fn the_engine_keeps_the_admissions_of_no_document_that_is_gone() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let earlier = engine.spec();
    for generation in 2..8 {
        engine
            .apply(validated(&singles(generation)))
            .expect("applies");
        // This thread reads the document in force, and lets the one before go.
        drop(place().expect("room under two"));
    }
    assert_eq!(
        kept_documents(engine),
        3,
        "generation 1, which a handle holds, the one in force and the one before it"
    );
    drop(earlier);
    engine.apply(validated(&singles(8))).expect("applies");
    assert_eq!(
        kept_documents(engine),
        2,
        "the one in force and the one before"
    );

    let mut plain = stock("round_robin");
    plain.generation = 9;
    engine.apply(validated(&plain)).expect("applies");
    drop(place().expect("a place"));
    plain.generation = 10;
    engine.apply(validated(&plain)).expect("applies");
    assert_eq!(
        kept_documents(engine),
        0,
        "no document that lives keeps a booking"
    );
}

#[test]
fn a_word_of_a_lease_whose_document_is_gone_ends_nothing() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let first = place().expect("room under two");
    let gone = {
        let earlier = engine.spec();
        Arc::downgrade(earlier.engine().admitted().expect("an admission is on"))
    };
    engine.apply(validated(&singles(2))).expect("applies");
    let second = place().expect("room under two");
    assert_eq!(gone.strong_count(), 0, "nobody holds generation 1");

    drop(first);
    assert_eq!(
        held(engine),
        (vec![1.0], 1),
        "generation 2 stands as it stood"
    );
    drop(second);
}
