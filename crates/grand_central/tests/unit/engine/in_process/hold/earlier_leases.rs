//! A word of a lease that is told behind a later document ends its request's booking in the
//! lease's own table, while that document lives or still holds a booking. The document in force
//! never held the booking, and counts none of it.

use std::{
    cell::{Cell, RefCell},
    future::Future,
    pin::pin,
    rc::Rc,
    sync::mpsc,
    task::{Context, Poll, Waker},
    thread,
    time::Duration,
};

use smg_worker::identity::basic::WorkerLoadGuard;

use super::*;
use crate::engine::{
    framework::admission::{
        at_the_in_flight_read,
        booked::tests::{bookings_charged, records, worker_on_reader},
    },
    in_process::{
        tests::{keeping_admitted, lookups},
        SpecHandle,
    },
    records::worker_id,
    view::WorkerId,
};

fn singles(generation: u64) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    holding(stock("round_robin"), generation, load_limits, 8)
}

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

fn kept_pairs(generation: u64) -> PolicySpec {
    let mut document = pairs(generation);
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

fn own(document: &SpecHandle) -> (Vec<f64>, usize) {
    let admitted = document.engine().admitted().expect("an admission is on");
    let loads = on_workers(admitted).0;
    let sums = loads.iter().map(|limit| limit.iter().sum()).collect();
    (sums, booked(admitted))
}

fn ended(side: Side, served: WorkerId) -> Outcome {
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
    assert_eq!(
        own(&earlier),
        (vec![1.0], 0),
        "converted in place on the shared slot, with no booking left"
    );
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

    pair.ended(Side::Prefill, ended(Side::Prefill, pair.id()));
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
    engine.sweep(Instant::now());
    assert_eq!(
        own(&earlier),
        (vec![0.0, 1.0], 1),
        "a call that took no decode left the part booked again"
    );
    assert_eq!(pair.decode_again(&request), Ok(()));
    assert_eq!(
        own(&earlier),
        (vec![0.0, 1.0], 0),
        "the call's issue ended the booking as gen 2 counted the send"
    );
    engine.sweep(Instant::now());
    assert_eq!(own(&earlier), (vec![0.0, 0.0], 0));
    drop(pair);
    let admitted = earlier.engine().admitted().expect("an admission is on");
    assert_eq!(records(admitted), 0, "no record outlives its pair");
}

#[test]
fn a_kept_decode_called_behind_a_reload_books_on_to_its_send_in_its_own_document() {
    let engine = hosted(&kept_pairs(1));
    let sides = Sides::two();
    let talks = [("x-talk", "talk-1")];
    let request = PlaceRequest {
        headers: &talks,
        ..sides.request(true)
    };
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
    kept.ended(Side::Prefill, ended(Side::Prefill, kept.id()));
    assert_eq!(
        own(&earlier),
        (vec![0.0, 1.0], 1),
        "the part stands past its call and its prefill's end"
    );
    kept.sent(Side::Decode);
    assert_eq!(own(&earlier), (vec![0.0, 1.0], 0), "its send converted it");
    engine.sweep(Instant::now());
    assert_eq!(own(&earlier), (vec![0.0, 0.0], 0));
    drop((first, kept));
}

fn kept_documents(engine: &InProcess) -> usize {
    engine
        .bookings
        .get()
        .and_then(|active| active.load().as_deref().map(Vec::len))
        .unwrap_or(0)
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
    assert!(
        engine
            .bookings
            .get()
            .is_none_or(|active| active.load().is_none()),
        "unset once no living document keeps a booking"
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

fn lookups_during(words: impl FnOnce()) -> u32 {
    let before = lookups();
    words();
    lookups() - before
}

#[test]
fn a_word_behind_a_reload_looks_its_document_up_only_to_end_a_part() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let (mut sent, given_up, mut unbooked) = (place(-100), place(-100), place(0));
    assert!(unbooked.leased(), "an unbooked single still holds a lease");
    engine.apply(validated(&singles(2))).expect("applies");
    drop(place(0));
    let served = sent.id();
    let single_looked = [
        lookups_during(|| sent.sent(Side::Single)),
        lookups_during(|| sent.ended(Side::Single, ended(Side::Single, served))),
        lookups_during(|| drop(given_up)),
        lookups_during(|| unbooked.sent(Side::Single)),
        lookups_during(|| drop(unbooked)),
    ];

    let engine = hosted(&pairs(1));
    let sides = Sides::two();
    let mut pair = engine.place(&sides.request(true)).expect("room");
    engine.apply(validated(&pairs(2))).expect("applies");
    drop(engine.place(&sides.request(true)).expect("room"));
    let (prefill, decode) = (pair.id(), pair.decode_id().expect("a pair"));
    let pair_looked = [
        lookups_during(|| pair.sent(Side::Prefill)),
        lookups_during(|| pair.sent(Side::Decode)),
        lookups_during(|| pair.ended(Side::Decode, ended(Side::Decode, decode))),
        lookups_during(|| pair.ended(Side::Prefill, ended(Side::Prefill, prefill))),
    ];
    assert_eq!(
        (single_looked, pair_looked),
        ([1, 0, 1, 0, 0], [1, 1, 0, 1]),
        "a single's dispatch, completion, release and unbooked words; a pair's dispatches and completions"
    );
}

#[test]
fn a_lease_of_the_document_in_force_looks_no_document_up() {
    let single_engine = hosted(&singles(1));
    single_engine
        .apply(validated(&singles(2)))
        .expect("applies");
    let members = PublishedList::new(pool(1));
    let single =
        || single_engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let single_looked = lookups_during(|| {
        let mut sent = single().expect("room");
        let served = sent.id();
        sent.sent(Side::Single);
        sent.ended(Side::Single, ended(Side::Single, served));
        drop(single().expect("room"));
    });
    assert_eq!(
        kept_documents(single_engine),
        2,
        "both single documents keep bookings"
    );
    assert_eq!(single_looked, 0, "each word of generation 2's single");

    let engine = hosted(&pairs(1));
    engine.apply(validated(&pairs(2))).expect("applies");
    let sides = Sides::two();
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    let looked = lookups_during(|| {
        let mut pair = engine.place(&request).expect("room on both pools");
        pair.sent(Side::Prefill);
        refuses.set(true);
        assert_eq!(pair.decode_again(&request), Err(Unplaced::NoWorkers));
        refuses.set(false);
        assert_eq!(pair.decode_again(&request), Ok(()));
        pair.sent(Side::Decode);
        pair.ended(Side::Prefill, ended(Side::Prefill, pair.id()));
        drop(pair);
        drop(engine.place(&request).expect("room on both pools"));
    });
    assert_eq!(
        kept_documents(engine),
        2,
        "both pair documents keep bookings"
    );
    assert_eq!(looked, 0, "each word and each decode call of generation 2");
}

/// While an apply is inside `keep_bookings`, another thread's decode call of an earlier lease
/// reads the index and finishes with no wait on the apply.
#[test]
fn a_decode_call_behind_a_reload_finishes_while_an_apply_updates_the_index() {
    let engine = hosted(&pairs(1));
    let earlier = engine.spec();
    let (says, said) = mpsc::channel();
    let (answers, answered) = mpsc::channel();
    let (places, placed) = mpsc::channel();
    let calling = thread::spawn(move || {
        let sides = Sides::two();
        let request = sides.request(true);
        let mut pair = engine.place(&request).expect("room on both pools");
        pair.sent(Side::Prefill);
        places.send(()).expect("the case waits for the pair");
        said.recv().expect("the case says when to call");
        let mut called = Ok(());
        let looked = lookups_during(|| called = pair.decode_again(&request));
        answers
            .send((called, looked))
            .expect("the case reads the answer");
        said.recv().ok();
    });
    placed.recv().expect("a pair of generation 1");
    engine.apply(validated(&pairs(2))).expect("applies");
    let ended = Rc::new(Cell::new(None));
    let (ends, calls) = (Rc::clone(&ended), says.clone());
    keeping_admitted(move || {
        calls
            .send(())
            .expect("the pair's thread waits for the word");
        ends.set(Some(answered.recv_timeout(Duration::from_secs(5))));
    });
    engine.apply(validated(&pairs(3))).expect("applies");
    assert_eq!(
        ended.take(),
        Some(Ok((Ok(()), 1))),
        "the call looked generation 1 up and finished while the apply updated the index"
    );
    assert_eq!(
        own(&earlier),
        (vec![0.0, 1.0], 0),
        "and its issue ended the booking while gen 2 counted the send on the shared slot"
    );
    drop(says);
    calling.join().expect("the pair's thread");
}

#[test]
fn a_booking_table_outlives_its_dropped_document_and_settles_every_word() {
    let single_after_drop = |dispatch: bool| {
        let engine = hosted(&singles(1));
        let members = PublishedList::new(pool(1));
        let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
        let mut first = place().expect("room");
        let (gone, on) = {
            let earlier = engine.spec();
            let admitted = earlier.engine().admitted().expect("admission");
            (Arc::downgrade(admitted), worker_on_reader(admitted, 0))
        };
        assert_eq!(on(), 1);
        engine.apply(validated(&singles(2))).expect("applies");
        drop(place().expect("gen 2 drops gen 1"));
        assert_eq!(gone.strong_count(), 0, "gen 1 Admitted was dropped");
        if dispatch {
            first.sent(Side::Single);
            assert_eq!(on(), 1, "dispatch converts in place on shared slot");
            drop(first);
            engine.sweep(Instant::now());
        } else {
            drop(first);
        }
        on()
    };

    let pair_after_drop = |decode_call: bool| {
        let engine = hosted(&pairs(1));
        let sides = Sides::two();
        let refuses = Cell::new(false);
        let admits = |_: &dyn Worker| !refuses.get();
        let req = PlaceRequest {
            admits: Some(&admits),
            ..sides.request(true)
        };
        let mut pair = engine.place(&req).expect("room");
        pair.sent(Side::Prefill);
        let (gone, decode_on) = {
            let earlier = engine.spec();
            let admitted = earlier.engine().admitted().expect("admission");
            (Arc::downgrade(admitted), worker_on_reader(admitted, 1))
        };
        assert_eq!(decode_on(), 1);
        engine.apply(validated(&pairs(2))).expect("applies");
        drop(engine.place(&req).expect("gen 2 drops gen 1"));
        assert_eq!(gone.strong_count(), 0, "gen 1 Admitted was dropped");
        if decode_call {
            refuses.set(true);
            assert_eq!(pair.decode_again(&req), Err(Unplaced::NoWorkers));
            refuses.set(false);
            engine.sweep(Instant::now());
            assert_eq!(decode_on(), 1, "failed call restores booking");
            assert_eq!(pair.decode_again(&req), Ok(()));
            engine.sweep(Instant::now());
        } else {
            pair.ended(Side::Prefill, ended(Side::Prefill, pair.id()));
        }
        let after = decode_on();
        drop(pair);
        after
    };

    let after = [
        single_after_drop(false),
        single_after_drop(true),
        pair_after_drop(false),
        pair_after_drop(true),
    ];
    assert_eq!(
        after,
        [0, 0, 0, 0],
        "release, dispatch, prefill end and decode call behind a dropped document"
    );
}

#[test]
fn a_surviving_booking_table_leaves_the_index_once_its_last_booking_ends() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let first = place().expect("room");
    let gone = {
        let earlier = engine.spec();
        Arc::downgrade(earlier.engine().admitted().expect("admission"))
    };
    for generation in 2..6 {
        engine
            .apply(validated(&singles(generation)))
            .expect("applies");
        drop(place().expect("gen drops earlier"));
    }
    assert_eq!(gone.strong_count(), 0, "gen 1 Admitted was dropped");
    assert_eq!(
        kept_documents(engine),
        3,
        "gen 1 table survives while booked, beside gen 4 and gen 5"
    );
    drop(first);
    engine.apply(validated(&singles(6))).expect("applies");
    assert_eq!(
        kept_documents(engine),
        2,
        "empty gen 1 table is pruned at the next apply"
    );
}

#[test]
fn a_load_panic_during_release_still_removes_the_record_and_prunes_the_table() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64| {
        let ll =
            json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] });
        let document = holding(stock("round_robin"), generation, ll, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1))));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let first = place().expect("room");
    let (gone, on) = {
        let earlier = engine.spec();
        let admitted = earlier.engine().admitted().expect("admission");
        (Arc::downgrade(admitted), worker_on_reader(admitted, 0))
    };
    assert_eq!(on(), 1);
    let plain_spec = |generation: u64| {
        let mut doc = stock("round_robin");
        doc.generation = generation;
        validated(&doc)
    };
    engine.apply(plain_spec(2)).expect("applies");
    drop(place().expect("gen 2 drops gen 1"));
    assert_eq!(gone.strong_count(), 0, "gen 1 Admitted was dropped");

    at_the_in_flight_read(|| panic!("load read panics during release"));
    drop(first);
    assert_eq!(
        engine.held_faults()[1],
        1,
        "the release's load read panicked under word_caught"
    );
    assert_eq!(on(), 0, "booking tally cleared before rejudge panicked");

    engine.apply(plain_spec(3)).expect("applies");
    assert_eq!(
        kept_documents(engine),
        0,
        "gen 1 table pruned despite panic during release"
    );
}

#[test]
fn dropping_admitted_clears_auxiliary_maps_of_a_surviving_booking_table() {
    let charged_singles = |generation: u64| {
        let mut doc = singles(generation);
        let rate =
            json!([{ "by": "admission", "output_tokens_per_minute": 100_000, "mode": "enforce" }]);
        doc.admissions.get_mut("batch").expect("batch").rate_limits =
            serde_json::from_value(rate).expect("rate limits");
        doc
    };
    let engine = hosted(&charged_singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let first = place().expect("room");
    let (gone, table, on) = {
        let earlier = engine.spec();
        let admitted = earlier.engine().admitted().expect("admission");
        let weak_table = Arc::downgrade(&admitted.shared_bookings());
        assert_eq!(
            bookings_charged(&weak_table.upgrade().expect("live")),
            1,
            "charge recorded beside booking"
        );
        (
            Arc::downgrade(admitted),
            weak_table,
            worker_on_reader(admitted, 0),
        )
    };
    engine
        .apply(validated(&charged_singles(2)))
        .expect("applies");
    drop(place().expect("gen 2 drops gen 1"));
    assert_eq!(gone.strong_count(), 0, "gen 1 Admitted was dropped");
    {
        let surviving = table.upgrade().expect("table survives for booked request");
        assert_eq!(
            bookings_charged(&surviving),
            0,
            "auxiliary charge maps cleared when Admitted dropped"
        );
        assert!(surviving.has_bookings(), "booking record preserved");
    }
    drop(first);
    assert_eq!(on(), 0);
    engine
        .apply(validated(&charged_singles(3)))
        .expect("applies");
    assert_eq!(kept_documents(engine), 2);
}

#[test]
fn a_pending_decode_retry_record_keeps_its_dropped_documents_table_alive() {
    let engine = hosted(&pairs(1));
    let sides = Sides::two();
    let req = sides.request(true);
    let mut pair = engine.place(&req).expect("room");
    pair.sent(Side::Prefill);
    let (gone, decode_on) = {
        let earlier = engine.spec();
        let admitted = earlier.engine().admitted().expect("admission");
        (Arc::downgrade(admitted), worker_on_reader(admitted, 1))
    };
    assert_eq!(decode_on(), 1);
    engine.apply(validated(&pairs(2))).expect("gen 2 applies");
    drop(engine.place(&req).expect("gen 2 drops gen 1"));
    assert_eq!(gone.strong_count(), 0, "gen 1 Admitted was dropped");
    let rejects = |_: &dyn Worker| false;
    let unsendable = PlaceRequest {
        admits: Some(&rejects),
        ..sides.request(true)
    };
    assert_eq!(pair.decode_again(&unsendable), Err(Unplaced::NoWorkers));
    assert_eq!(decode_on(), 1, "rejected retry kept gen 1 decode booking");

    engine.apply(validated(&pairs(3))).expect("gen 3 applies");
    assert_eq!(
        kept_documents(engine),
        3,
        "standing decode booking keeps gen 1 table alive past rejected retry"
    );

    assert_eq!(pair.decode_again(&req), Ok(()));
    engine.sweep(Instant::now());
    assert_eq!(decode_on(), 0, "accepted retry cleared decode pool");
    drop(pair);
    assert_eq!(decode_on(), 0);
    engine.apply(validated(&pairs(4))).expect("gen 4 applies");
    assert_eq!(kept_documents(engine), 2);
}

#[test]
fn a_release_whose_load_read_drops_the_last_spec_handle_does_not_deadlock() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64| {
        let ll =
            json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] });
        let document = holding(stock("round_robin"), generation, ll, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1))));
    let members = PublishedList::new(pool(1));
    let place = || {
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(crate::tracking::Placement::kept)
    };
    let first = place().expect("room");
    let old = engine.spec();
    let (gone, on) = {
        let admitted = old.engine().admitted().expect("admission");
        (Arc::downgrade(admitted), worker_on_reader(admitted, 0))
    };
    assert_eq!(on(), 1);
    let plain_spec = |generation: u64| {
        let mut doc = stock("round_robin");
        doc.generation = generation;
        validated(&doc)
    };
    engine.apply(plain_spec(2)).expect("applies");
    drop(place().expect("gen 2 drops thread-local ref to gen 1"));
    assert_eq!(
        gone.strong_count(),
        1,
        "old is the last ref to gen 1 Admitted"
    );

    let (done_tx, done_rx) = mpsc::channel();
    let releasing = thread::spawn(move || {
        let ran = Rc::new(Cell::new(false));
        let mark = Rc::clone(&ran);
        at_the_in_flight_read(move || {
            drop(old);
            mark.set(true);
        });
        drop(first);
        done_tx
            .send((ran.get(), gone.strong_count()))
            .expect("test waits for release");
    });
    assert_eq!(
        done_rx.recv_timeout(Duration::from_secs(5)),
        Ok((true, 0)),
        "the retired generation's load read dropped the last SpecHandle without deadlocking"
    );
    releasing.join().expect("release thread");
    assert_eq!(on(), 0);
    engine.apply(plain_spec(3)).expect("applies");
    assert_eq!(kept_documents(engine), 0);
}

#[test]
fn a_retained_guard_pairing_whose_observer_drops_the_last_spec_handle_does_not_deadlock() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use parking_lot::Mutex;
    use smg_worker::runtime::WorkerLoadObserver;

    #[derive(Debug)]
    struct DropSpecOnIncrement {
        spec: Mutex<Option<SpecHandle>>,
        ran: Arc<AtomicBool>,
    }
    impl WorkerLoadObserver for DropSpecOnIncrement {
        fn on_load_incremented(&self) {
            if let Some(handle) = self.spec.lock().take() {
                drop(handle);
                self.ran.store(true, Ordering::SeqCst);
            }
        }
        fn on_load_decremented(&self) {}
    }

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64| {
        let ll =
            json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] });
        let document = holding(stock("round_robin"), generation, ll, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1))));
    let list = pool(1);
    let worker = Arc::clone(&list[0]);
    let members = PublishedList::new(list);
    let place = || {
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(crate::tracking::Placement::kept)
    };
    let first = place().expect("room");
    let old = engine.spec();
    let gone = Arc::downgrade(old.engine().admitted().expect("admission"));
    engine.apply(spec(2)).expect("applies gen 2");
    drop(place().expect("gen 2 drops thread-local ref to gen 1"));
    assert_eq!(
        gone.strong_count(),
        1,
        "old is the last ref to gen 1 Admitted"
    );

    let ran = Arc::new(AtomicBool::new(false));
    let _observer = worker
        .runtime_state()
        .expect("worker runtime")
        .register_load_observer(Arc::new(DropSpecOnIncrement {
            spec: Mutex::new(Some(old)),
            ran: Arc::clone(&ran),
        }));

    let (done_tx, done_rx) = mpsc::channel();
    let pairing = thread::spawn(move || {
        let ahead = first.guard_ahead(None);
        done_tx
            .send((ran.load(Ordering::SeqCst), gone.strong_count()))
            .expect("test waits for pairing");
        drop((ahead, first));
    });
    assert_eq!(
        done_rx.recv_timeout(Duration::from_secs(2)),
        Ok((true, 0)),
        "pairing a retained booking must drop the last old SpecHandle without deadlocking"
    );
    pairing.join().expect("pairing thread");
    assert_eq!(worker.load(), 0);
    engine.apply(spec(3)).expect("applies gen 3");
    assert!(
        engine.bookings_of(1).is_none(),
        "gen 1 table collected after drop"
    );
}

#[test]
fn a_retained_guard_pairing_whose_observer_drops_another_placement_on_the_same_shard_does_not_deadlock(
) {
    use std::sync::atomic::{AtomicBool, Ordering};

    use parking_lot::Mutex;
    use smg_worker::runtime::WorkerLoadObserver;

    #[derive(Debug)]
    struct DropPlacementOnIncrement {
        other: Mutex<Option<crate::tracking::Placement<'static>>>,
        ran: Arc<AtomicBool>,
    }
    impl WorkerLoadObserver for DropPlacementOnIncrement {
        fn on_load_incremented(&self) {
            if let Some(placement) = self.other.lock().take() {
                drop(placement);
                self.ran.store(true, Ordering::SeqCst);
            }
        }
        fn on_load_decremented(&self) {}
    }

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let in_flight_spec = |generation: u64| {
        let ll =
            json!({ "single": [{ "limit": 20, "metrics": [{ "name": "candidate.in_flight" }] }] });
        let document = holding(stock("round_robin"), generation, ll, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let plain_spec = |generation: u64| {
        let mut doc = stock("round_robin");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(in_flight_spec(1))));
    let list = pool(1);
    let worker = Arc::clone(&list[0]);
    let members = PublishedList::new(list);
    let place = || {
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(crate::tracking::Placement::kept)
    };

    let mut by_shard: [Option<crate::tracking::Placement<'static>>; 16] =
        std::array::from_fn(|_| None);
    let (first, second) = loop {
        let mut placement = place().expect("room");
        let seed = placement
            .lease_mut()
            .expect("leased")
            .decision()
            .trace()
            .seed;
        let shard = usize::try_from(seed % 16).unwrap_or(0);
        if let Some(earlier) = by_shard[shard].take() {
            break (earlier, placement);
        }
        by_shard[shard] = Some(placement);
    };
    drop(by_shard);

    engine
        .apply(plain_spec(2))
        .expect("reloads without admission");

    let ran = Arc::new(AtomicBool::new(false));
    let _observer = worker
        .runtime_state()
        .expect("worker runtime")
        .register_load_observer(Arc::new(DropPlacementOnIncrement {
            other: Mutex::new(Some(second)),
            ran: Arc::clone(&ran),
        }));

    let (done_tx, done_rx) = mpsc::channel();
    let pairing = thread::spawn(move || {
        let ahead = first.guard_ahead(None);
        done_tx
            .send((ran.load(Ordering::SeqCst), worker.load()))
            .expect("test waits for pairing");
        drop((ahead, first));
    });
    assert_eq!(
        done_rx.recv_timeout(Duration::from_secs(2)),
        Ok((true, 1)),
        "pairing a retained booking must defer worker observers past shard unlock and transfer"
    );
    pairing.join().expect("pairing thread");
    engine.apply(in_flight_spec(3)).expect("restores admission");
    drop(place().expect("gen 3 sees clean slot after both gen 1 placements ended"));
    assert_eq!(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .in_flight_of((worker_id(members.workers()[0].as_ref()), 0)),
        vec![0]
    );
}

#[tokio::test]
async fn a_dispatch_of_an_older_documents_lease_wakes_a_ticket_filed_under_a_late_mark() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64, name: &str, load_limits: Value| {
        let mut document = holding(stock("round_robin"), generation, load_limits, 8);
        if name != "batch" {
            let batch = document.admissions.remove("batch").expect("batch");
            document.admissions.insert(name.to_owned(), batch);
            document.bindings[0].admission = Some(name.to_owned());
        }
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let sent_only = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }]
    });
    let both = json!({
        "single": [{
            "limit": 2,
            "metrics": [{ "name": "candidate.in_flight" }, { "name": "sent.requests" }]
        }]
    });
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(spec(1, "earlier", sent_only))));
    let list = pool(1);
    let members = Arc::new(PublishedList::new(Arc::clone(&list)));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut older = place(None).expect("gen 1 issues a lease");
    engine.apply(spec(2, "batch", both)).expect("gen 2 applies");
    drop(place(None).expect("gen 2 staffs its worker"));

    let guard = WorkerLoadGuard::with_key(Arc::clone(&list[0]), None);
    assert_eq!(list[0].load(), 1);

    let queued: Arc<parking_lot::Mutex<Option<Ticket>>> = Arc::new(parking_lot::Mutex::new(None));
    let queued_hook = Arc::clone(&queued);
    let members_hook = Arc::clone(&members);
    let guard_slot = RefCell::new(Some(guard));
    at_the_in_flight_read(move || {
        drop(guard_slot.borrow_mut().take());
        at_the_in_flight_read(move || {
            if let Err(Unplaced::Held(ticket)) = engine.place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members_hook.lent()),
            )) {
                *queued_hook.lock() = Some(ticket);
            }
        });
    });

    older.sent(Side::Single);

    let ticket = queued
        .lock()
        .take()
        .expect("ticket filed while the late mark stood");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "dispatch under an older document's lease must take the wake owed by its recheck"
    );
    drop(place(Some(ticket)).expect("granted turn places"));
    drop(older);
}

#[test]
fn a_delayed_decode_issue_converts_in_place_without_closing_the_worker_and_restores_on_retry() {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{
            "limit": 3,
            "reopen_at_percent": 50,
            "metrics": [{ "name": "sent.requests" }],
        }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut doc = holding(presets, 1, load_limits, 8);
    doc.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&doc);
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let sides = Sides {
        published: [prefills, decodes].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let req = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut first = engine.place(&req).expect("1/3");
    let second = engine.place(&req).expect("2/3");
    first.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![2.0, 2.0], 2));

    refuses.set(true);
    assert_eq!(first.decode_again(&req), Err(Unplaced::NoWorkers));
    refuses.set(false);
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine).0[1],
        2.0,
        "failed decode walk restored the decode booking"
    );

    assert_eq!(first.decode_again(&req), Ok(()));
    assert_eq!(
        held(engine).0[1],
        2.0,
        "delayed decode issue converted in place without peaking to 3.0"
    );
    let third = engine
        .place(&req)
        .expect("decode worker stayed open below limit 3");
    assert_eq!(held(engine).0[1], 3.0);
    drop((first, second, third));
    let spec = engine.spec();
    let admitted = spec.engine().admitted().expect("admission");
    assert_eq!(records(admitted), 0, "no booking record leaked");
}

#[tokio::test]
async fn wake_owed_on_a_replaced_document_wakes_a_ticket_waiting_on_the_document_in_force() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::engine::framework::admission::booked::{Key, FIRST};

    let spec = |generation: u64| {
        let ll = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        holding(stock("round_robin"), generation, ll, 8)
    };
    let engine = hosted(&spec(1));
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };
    let replaced = engine.in_force();
    engine.apply(validated(&spec(2))).expect("applies gen 2");

    let mut first = place(None).expect("fills gen 2");
    let key = Key::Seed(first.lease_mut().expect("leased").decision().trace().seed);
    let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
        panic!("gen 2 must hold while full");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let current = engine.in_force();
    current
        .spec
        .engine()
        .admitted()
        .expect("gen 2 admission")
        .unbook(key, FIRST);
    assert!(
        turn.as_mut().poll(&mut cx).is_pending(),
        "unbook set owes without waking yet"
    );

    engine.wake_owed(&replaced);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "wake_owed on replaced document woke the ticket of the document in force"
    );
    drop(first);
}

#[test]
fn a_dispatch_behind_a_reload_to_report_only_limits_ends_the_earlier_booking() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let earlier = engine.spec();
    let mut first = place().expect("booked under gen 1");
    assert_eq!(own(&earlier), (vec![1.0], 1));

    let mut report_only = stock("round_robin");
    report_only.generation = 2;
    let admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "load.queued" }] }] },
    }))
    .expect("report-only admission");
    report_only.admissions.insert("batch".to_owned(), admission);
    report_only.bindings[0].admission = Some("batch".to_owned());
    engine.apply(validated(&report_only)).expect("applies");
    let current = engine.spec();
    assert!(current.engine().ends_sends());
    assert!(!current.engine().admitted().expect("admitted").reads_sends());

    first.sent(Side::Single);
    assert_eq!(
        own(&earlier),
        (vec![0.0], 0),
        "fallback unbook ran when report-only gen 2 skipped load_limits_take"
    );
    let admitted = earlier.engine().admitted().expect("gen 1 admission");
    assert_eq!(records(admitted), 0, "no booking leaked");
    drop(first);
}

#[test]
fn share_active_installs_registry_for_cross_generation_dispatch_in_enforce_and_count_only_mode() {
    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let earlier = engine.spec();
    let mut first = place().expect("booked under gen 1");
    engine.apply(validated(&singles(2))).expect("applies gen 2");
    drop(place().expect("gen 2 staffs its pool"));
    first.sent(Side::Single);
    assert_eq!(
        own(&earlier),
        (vec![1.0], 0),
        "enforce gen 2 resolved gen 1 through shared ActiveBookings"
    );
    assert_eq!(held(engine), (vec![1.0], 0));
    drop(first);

    let engine = hosted(&singles(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let earlier = engine.spec();
    let mut first = place().expect("booked under gen 1");
    let mut count_only = stock("round_robin");
    count_only.generation = 2;
    let admission = serde_json::from_value(json!({
        "share": 1.0,
        "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": "count-only",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("count-only admission");
    count_only.admissions.insert("batch".to_owned(), admission);
    count_only.bindings[0].admission = Some("batch".to_owned());
    engine.apply(validated(&count_only)).expect("applies");
    let current = engine.spec();
    let admitted = current.engine().admitted().expect("admitted");
    assert!(!admitted.holds(), "count-only mode does not hold");
    assert!(admitted.reads_sends(), "count-only mode reads sends");
    drop(place().expect("count-only gen 2 staffs its pool"));

    first.sent(Side::Single);
    assert_eq!(
        own(&earlier),
        (vec![1.0], 0),
        "count-only gen 2 ended gen 1 booking without holds() gate"
    );
    assert_eq!(held(engine), (vec![1.0], 0));
    drop(first);
}
