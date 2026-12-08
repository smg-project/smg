//! An encode request under an admission of its binding. A request with an
//! item is asked of its admission ahead of its call's first decision, as
//! its pair is: its rate limits charge it, and its load limits judge it
//! over the pools of its prefills and of its decodes. Under `count-only` it
//! is counted and placed at once. Three lists with no item take the pair's
//! own road, and are asked there: at a `share` under 1 such a request books
//! as a pair.

use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::{Admission, BindingAdmission},
    engine::{decision::ADMISSION_LIMIT, framework::admission::AdmissionResult},
    tracking::lease::Side,
};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// The encode presets, each side by turns.
pub(super) fn by_turns() -> PolicySpec {
    PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("the presets")
}

/// An engine under `document`, whose first binding names the admission
/// `batch` as `written` states it, under a host that states each request's
/// priority band.
pub(super) fn admitting(mut document: PolicySpec, written: Value) -> &'static InProcess {
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    // The host holds a binding's labels too: one case lists them.
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// An admission of `load_limits` that is on under `count-only`: it holds every
/// band under zero.
pub(super) fn load_limited(load_limits: Value) -> Value {
    json!({
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }],
        },
    })
}

/// What `engine` counted of the admission `batch` in the band -100: the
/// requests that passed, then those it would hold.
pub(super) fn counted(engine: &InProcess) -> (u64, u64) {
    let mut counts = (0, 0);
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) {
            match row.result {
                AdmissionResult::Passed => counts.0 = row.count,
                AdmissionResult::WouldHold => counts.1 = row.count,
                // The answers of an admission that holds requests.
                AdmissionResult::Held
                | AdmissionResult::Full
                | AdmissionResult::Closed
                | AdmissionResult::BandFull => {}
            }
        }
    });
    counts
}

/// Each load limit of `engine` as a reader is told it: its use and its ceiling.
fn load_limits_of(engine: &InProcess) -> Vec<(f64, f64)> {
    let mut load_limits = Vec::new();
    engine.admission_load_limits(|load_limit| {
        load_limits.push((load_limit.used, load_limit.ceiling));
    });
    load_limits
}

/// An encode request with an item is judged once, ahead of its decision,
/// over the pool of each side of its pair: its prefills' load limit reads the
/// prefills and its decodes' load limit the decodes. Under `count-only` it is
/// placed at once whatever the answer. Its part is a pair's. Its decode is
/// in the decodes' load limit from its issue, as a pair's decode that is issued
/// with its prefill, and nothing of it is in the prefills' load limit ahead of
/// the prefill's send. Behind its sends each side's load limit holds one
/// request, with an item as with none. A request of a band the admission
/// does not hold is not judged. Three lists with no item take the pair's
/// road, and are judged there.
#[test]
fn an_encode_request_is_judged_once_over_the_pools_of_its_pair() {
    // Two prefills of one send each, and two decodes of two.
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 1 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 2 },
    ]);
    let engine = admitting(by_turns(), load_limited(load_limits));
    let three = Three::of([2, 2, 1], |_, _| false);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |priority: i32, encode: Option<EncodeItems<'static>>| {
        let lists = three.lists((&[PLAIN; 1], &[1; 2]));
        let request = PlaceRequest {
            priority,
            encode,
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        engine.place(&request).expect("a placement")
    };
    let sent = |priority: i32, encode: Option<EncodeItems<'static>>| {
        let mut placement = place(priority, encode);
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        placement
    };

    let mut first = place(-100, Some(item));
    assert_eq!(first.encoders.workers().len(), 1, "the item's encoder");
    assert_eq!(counted(engine), (1, 0));
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 2.0), (1.0, 4.0)],
        "the decode at its issue, and no prefill ahead of its send"
    );
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 2.0), (1.0, 4.0)],
        "one request a side: its item adds nothing"
    );
    let second = sent(-100, Some(item));
    assert_eq!(counted(engine), (2, 0), "one answer a request");
    assert_eq!(load_limits_of(engine), [(2.0, 2.0), (2.0, 4.0)]);

    let third = sent(-100, Some(item));
    assert_eq!(counted(engine), (2, 1), "the prefills' load limit is full");
    assert_eq!(load_limits_of(engine), [(3.0, 2.0), (3.0, 4.0)]);
    let other = sent(0, Some(item));
    assert_eq!(
        counted(engine),
        (2, 1),
        "a band the admission does not hold"
    );

    let bare = sent(-100, None);
    assert!(bare.encoders.workers().is_empty(), "no item: no encoder");
    assert_eq!(counted(engine), (2, 2), "judged on the pair's road");
    assert_eq!(load_limits_of(engine), [(5.0, 2.0), (5.0, 4.0)]);
    drop((first, second, third, other, bare));
}

/// The load limits of an admission on an `epd` binding that lists labels count
/// the workers that carry them, a list at a time: the prefills' load limit the
/// prefills that do, and the decodes' load limit the decodes that do. So each
/// load limit's ceiling is that of those workers, and a request is judged over
/// them alone. The request goes to workers that carry the labels on each
/// of its three lists, as under no admission.
#[test]
fn a_labelled_epd_bindings_load_limits_count_the_workers_that_carry_its_labels() {
    // Each prefill takes one send, and each decode two.
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 1 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 2 },
    ]);
    let mut document = by_turns();
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
    let engine = admitting(document, load_limited(load_limits));
    // Prefills 0 and 2 carry the label, decode 1 and the one encoder.
    let three = named::gold_lists([&[true, false, true], &[false, true], &[true]]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let sent = || {
        let lists = three.lists((&[PLAIN; 1], &[1; 3]));
        let request = PlaceRequest {
            priority: -100,
            encode: Some(item),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        let (prefill, decode, encoders) = three.places(&placement);
        assert!(prefill != 1 && decode == 1, "({prefill}, {decode})");
        assert_eq!(encoders, [0], "the encoder that carries the label");
        placement
    };

    let first = sent();
    assert_eq!(counted(engine), (1, 0));
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 2.0), (1.0, 2.0)],
        "two prefills carry the label, and one decode"
    );
    let second = sent();
    assert_eq!(counted(engine), (2, 0));
    let third = sent();
    assert_eq!(
        counted(engine),
        (2, 1),
        "full over the workers that carry it"
    );
    assert_eq!(load_limits_of(engine), [(3.0, 2.0), (3.0, 2.0)]);
    drop((first, second, third));
}

/// A call that decides again judges its request once: the request was
/// asked at the call's first decision. The first decision takes an encoder
/// whose breaker is open, so the call gives it up and decides again.
#[test]
fn an_encode_requests_call_that_decides_again_judges_it_once() {
    let load_limits =
        json!([{ "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 }]);
    let engine = admitting(keeping(), load_limited(load_limits));
    let three = Three::of([1, 1, 2], |_, _| false);
    // The first encoder holds fewer requests, and its breaker is open.
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        priority: -100,
        ..asking(three.lists((&[PLAIN; 2], &[1])), item)
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![1]), "decided again");
    assert_eq!(counted(engine), (1, 0), "two decisions, one answer");
}

/// An encode request is charged once in each limit of its admission, at
/// its call's first decision, with an item as with none: three lists with
/// no item are charged on the pair's road. A limit in `enforce` that has
/// no room refuses the request: the limits' shed is its answer, and it is
/// placed nowhere.
#[test]
fn an_encode_request_is_charged_at_its_first_decision() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]);
    let engine = admitting(by_turns(), json!({ "rate_limits": limits }));
    let three = Three::of([2, 2, 1], |_, _| false);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode: Option<EncodeItems<'static>>| {
        let lists = three.lists((&[PLAIN; 1], &[1; 2]));
        let request = PlaceRequest {
            encode,
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        engine.place(&request).map(drop)
    };
    assert_eq!(place(Some(item)), Ok(()), "the first of two a minute");
    assert_eq!(place(None), Ok(()), "the second, with no item");
    for encode in [Some(item), None] {
        let refused = place(encode).expect_err("the limit has no room");
        let Unplaced::Shed { emptied_by, .. } = refused else {
            panic!("another answer: {refused:?}");
        };
        assert_eq!(emptied_by, ADMISSION_LIMIT);
    }
}

/// A limit under `count-only` charges an encode request too, and refuses
/// none. One with no room counts the request as one it would refuse, and
/// the request is placed all the same, with an item as with none.
#[test]
fn a_limit_under_count_only_counts_an_encode_request_and_places_it() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 2 }]);
    let engine = admitting(by_turns(), json!({ "rate_limits": limits }));
    let three = Three::of([2, 2, 1], |_, _| false);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode: Option<EncodeItems<'static>>| {
        let lists = three.lists((&[PLAIN; 1], &[1; 2]));
        let request = PlaceRequest {
            encode,
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        drop(engine.place(&request).expect("a placement"));
    };
    // What the limit counted: the requests it passed, then those it
    // would refuse.
    let charged = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let mut counts = [0; 5];
        admitted
            .expect("an admission is on")
            .limit_counts(|_, _, of_the_limit| counts = of_the_limit.results);
        (counts[0], counts[2])
    };
    place(Some(item));
    place(None);
    assert_eq!(
        charged(),
        (2, 0),
        "one charge a request, with an item as with none"
    );
    place(Some(item));
    place(None);
    assert_eq!(
        charged(),
        (2, 2),
        "no room: counted, and placed all the same"
    );
}

/// At a `share` under 1 an admission under `count-only` keeps a booking. An
/// encode request books its part as a pair does, with an item as with
/// none: the part is kept under its pair's lease, and that lease's word
/// ends the booking. A request that finds no room behind the kept bookings
/// is counted as one the admission would hold, and is placed all the same
/// with nothing booked. The host's half of the room and one part more
/// book: the request behind them is the one that finds no room.
#[test]
fn at_a_share_under_one_an_encode_request_books_as_its_pair_does() {
    // Two prefills of two sends each: this host's half of that room is two,
    // and it places one part more.
    let load_limits =
        json!([{ "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 2 }]);
    let mut written = load_limited(load_limits);
    written["share"] = json!(0.5);
    let engine = admitting(by_turns(), written);
    let three = Three::of([2, 2, 1], |_, _| false);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode: Option<EncodeItems<'static>>| {
        let lists = three.lists((&[PLAIN; 1], &[1; 2]));
        let request = PlaceRequest {
            priority: -100,
            encode,
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        engine.place(&request).expect("a placement")
    };

    // With an item, three requests book their parts: this host's half and
    // one part more.
    let mut with_item: Vec<_> = (0..3).map(|_| place(Some(item))).collect();
    assert_eq!(counted(engine), (3, 0));
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 4.0)],
        "three parts stand booked"
    );
    let fourth = place(Some(item));
    assert_eq!(counted(engine), (3, 1), "no room behind the kept bookings");
    let late = place(None);
    assert_eq!(
        counted(engine),
        (3, 2),
        "three lists with no item are judged against that room too"
    );
    assert_eq!(load_limits_of(engine), [(3.0, 4.0)], "neither books a part");

    // A lease's word ends its booking: the host gives one placement up.
    drop(with_item.pop());
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0)],
        "the given-up part ended"
    );
    // Three lists with no item book in the room that opened: the one part
    // past the half.
    let bare = place(None);
    assert_eq!(counted(engine), (4, 2));
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 4.0)],
        "its part stands booked"
    );
    drop((with_item, bare, fourth, late));
}
