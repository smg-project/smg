//! Here admission runs once before the first decision. Each rate limit with room charges
//! once per request. Load limits judge the pair by role. Without items, the pair path
//! handles admission even with three lists. `count-only` records what would have been
//! held or refused and allows placement either way.

use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::Admission,
    engine::{decision::ADMISSION_LIMIT, framework::admission::AdmissionResult},
    tracking::lease::Side,
};

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

pub(super) fn by_turns() -> PolicySpec {
    PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("the presets")
}

pub(super) fn admitting(mut document: PolicySpec, written: Value) -> &'static InProcess {
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// The scheduler defaults to `count-only`. The queue covers priorities below zero.
pub(super) fn load_limited(load_limits: Value) -> Value {
    json!({
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    })
}

/// Passed and would-hold counts for `batch` at priority -100.
pub(super) fn counted(engine: &InProcess) -> (u64, u64) {
    let mut counts = (0, 0);
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) {
            match row.result {
                AdmissionResult::Passed => counts.0 = row.count,
                AdmissionResult::WouldHold => counts.1 = row.count,
                AdmissionResult::Held
                | AdmissionResult::Full
                | AdmissionResult::Closed
                | AdmissionResult::BandFull => {}
            }
        }
    });
    counts
}

fn load_limits_of(engine: &InProcess) -> Vec<(f64, f64)> {
    let mut load_limits = Vec::new();
    engine.admission_load_limits(|load_limit| {
        load_limits.push((load_limit.used, load_limit.ceiling));
    });
    load_limits
}

/// In this `count-only` case the decode counts at issue and the prefill at send. A request
/// outside the queue's priorities skips this check but its sends still count.
#[test]
fn an_encode_request_is_judged_once_over_the_pools_of_its_pair() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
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

/// Labels restrict the prefill and decode ceilings independently. Placement still checks
/// labels on all three lists.
#[test]
fn a_labelled_epd_bindings_load_limits_count_the_workers_that_carry_its_labels() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
    let mut document = by_turns();
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let engine = admitting(document, load_limited(load_limits));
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

/// The lighter encoder's open breaker forces a second decision after admission.
#[test]
fn an_encode_requests_call_that_decides_again_judges_it_once() {
    let load_limits =
        json!({ "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = admitting(keeping(), load_limited(load_limits));
    let three = Three::of([1, 1, 2], |_, _| false);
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

/// The rate limit defaults to `count-only` when the spec omits its mode.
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
    // Result slots 0 and 2 count passes and would-be refusals.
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

#[test]
fn at_a_share_under_one_an_encode_request_books_as_its_pair_does() {
    // Half of two sends per prefill lets this host book one on each, even under `count-only`.
    let load_limits =
        json!({ "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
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

    let mut with_item: Vec<_> = (0..2).map(|_| place(Some(item))).collect();
    assert_eq!(counted(engine), (2, 0));
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0)],
        "two parts stand booked"
    );
    let third = place(Some(item));
    assert_eq!(counted(engine), (2, 1), "no room behind the kept bookings");
    let late = place(None);
    assert_eq!(
        counted(engine),
        (2, 2),
        "three lists with no item are judged against that room too"
    );
    assert_eq!(load_limits_of(engine), [(2.0, 4.0)], "neither books a part");

    // A lease's word ends its booking: the host gives one placement up.
    drop(with_item.pop());
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 4.0)],
        "the given-up part ended"
    );
    let bare = place(None);
    assert_eq!(counted(engine), (3, 2));
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0)],
        "its part stands booked"
    );
    drop((with_item, bare, third, late));
}
