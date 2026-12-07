//! The cases of an admission's `bands`: what an entry may state, each of
//! its words at an edge of its range, and the refusals of a list that
//! names a band twice, reaches outside the admission's own bands, or
//! stands in an admission with no load limit.

use serde_json::json;

use super::*;
use crate::document::QueueOrder;

/// An admission that holds every band up to 100, with the entries
/// `entries` under its `bands`.
fn banded(entries: Value) -> PolicySpec {
    holding(admission(
        json!({ "priority": { "max": 100 }, "bands": entries }),
    ))
}

/// An entry states its bands and, where it has its own, a cap and a
/// longest wait. The document writes each entry back as it was written.
#[test]
fn an_admission_lists_entries_with_their_own_cap_and_longest_wait() {
    let entries = json!([
        { "priority": { "min": 100, "max": 100 }, "queue_size": 2, "queue_timeout_ms": 250 },
        { "priority": { "min": 0, "max": 0 }, "queue_size": 8 },
        { "priority": { "max": -1 }, "queue_timeout_ms": 3_599_999 }
    ]);
    let document = banded(entries.clone());
    assert!(document.validate().is_ok());
    let held = &document.admissions["held"];
    assert_eq!(held.bands.len(), 3);
    assert_eq!(held.bands[0].queue_size, Some(2));
    assert_eq!(held.bands[0].queue_timeout_ms, Some(250));
    assert_eq!(held.bands[1].queue_timeout_ms, None);
    assert_eq!(held.bands[2].queue_size, None);
    assert_eq!(serde_json::to_value(held).expect("JSON")["bands"], entries);
}

/// An entry that states its bands alone is taken: its bands read the
/// admission's own two words. So is a list of four entries, and an
/// admission that lists none writes no `bands` back.
#[test]
fn an_entry_of_its_bands_alone_and_a_list_of_four_are_taken() {
    let alone = banded(json!([{ "priority": { "min": 1, "max": 9 } }]));
    assert!(alone.validate().is_ok());
    let four = banded(json!([
        { "priority": { "min": 100, "max": 100 } },
        { "priority": { "min": 1, "max": 99 } },
        { "priority": { "min": 0, "max": 0 } },
        { "priority": { "max": -1 } }
    ]));
    assert!(four.validate().is_ok());
    let none = holding(least());
    assert!(none.admissions["held"].bands.is_empty());
    let written = serde_json::to_value(&none.admissions["held"]).expect("JSON");
    assert!(written.get("bands").is_none());
}

/// A fifth entry is refused at the list.
#[test]
fn a_fifth_entry_is_refused() {
    let entry = |band: i32| json!({ "priority": { "min": band, "max": band } });
    let five: Vec<Value> = (0..5).map(entry).collect();
    let refused = refused_field(&banded(json!(five)));
    assert_eq!(refused, bad("admissions.held.bands", "5 entries"));
}

/// An entry's bands stand inside the admission's own: an end outside
/// them is refused, and so is an end left open where the admission's is
/// written.
#[test]
fn an_entry_that_reaches_outside_the_admissions_bands_is_refused() {
    let above = banded(json!([{ "priority": { "min": 100, "max": 101 } }]));
    let path = "admissions.held.bands[0].priority";
    assert_eq!(refused_field(&above), bad(path, "{ min: 100, max: 101 }"));
    let open = banded(json!([{ "priority": { "min": 0 } }]));
    assert_eq!(refused_field(&open), bad(path, "{ min: 0 }"));
    let under = holding(admission(json!({
        "priority": { "min": -100, "max": -1 },
        "bands": [{ "priority": { "max": -50 } }]
    })));
    assert_eq!(refused_field(&under), bad(path, "{ max: -50 }"));
    // The admission's own two ends are an entry's ends too.
    let whole = holding(admission(json!({
        "priority": { "min": -100, "max": -1 },
        "bands": [{ "priority": { "min": -100, "max": -1 } }]
    })));
    assert!(whole.validate().is_ok());
}

/// No band stands in two entries: the later entry is refused, where the
/// two share one band or many.
#[test]
fn a_band_that_two_entries_name_is_refused_at_the_later_entry() {
    let one = banded(json!([
        { "priority": { "min": 0, "max": 10 } },
        { "priority": { "min": 10, "max": 20 } }
    ]));
    let path = "admissions.held.bands[1].priority";
    assert_eq!(refused_field(&one), bad(path, "{ min: 10, max: 20 }"));
    let inside = banded(json!([
        { "priority": { "max": 50 } },
        { "priority": { "min": 100, "max": 100 } },
        { "priority": { "min": -5, "max": -5 } }
    ]));
    let path = "admissions.held.bands[2].priority";
    assert_eq!(refused_field(&inside), bad(path, "{ min: -5, max: -5 }"));
    let apart = banded(json!([
        { "priority": { "min": 0, "max": 9 } },
        { "priority": { "min": 10, "max": 20 } }
    ]));
    assert!(apart.validate().is_ok());
}

/// An entry's range is written as a match's is: one bound or both, the
/// least at or under the most.
#[test]
fn an_entrys_range_is_held_to_a_ranges_shape() {
    let empty = banded(json!([{ "priority": {} }]));
    assert_eq!(
        refused_field(&empty),
        bad("admissions.held.bands[0].priority", "{}")
    );
    let turned = banded(json!([{ "priority": { "min": 5, "max": 4 } }]));
    assert_eq!(
        refused_field(&turned),
        bad("admissions.held.bands[0].priority.min", "5")
    );
    let unnamed = json!({ "held": admission(json!({ "bands": [{ "queue_size": 1 }] })) });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": unnamed
    });
    let refused = serde_json::from_value::<PolicySpec>(written).expect_err("no `priority`");
    assert!(
        refused.to_string().contains("missing field `priority`"),
        "{refused}"
    );
}

/// An entry's cap runs from 1 to the admission's own, and its longest
/// wait from 1 to 3599999.
#[test]
fn an_entrys_two_words_are_held_to_their_ranges() {
    let entry = |words: Value| {
        let mut entry = json!({ "priority": { "min": 0, "max": 0 } });
        for (word, value) in words.as_object().expect("an object of words") {
            entry[word] = value.clone();
        }
        banded(json!([entry]))
    };
    // The least admission's cap is 8.
    assert!(entry(json!({ "queue_size": 1 })).validate().is_ok());
    assert!(entry(json!({ "queue_size": 8 })).validate().is_ok());
    let path = "admissions.held.bands[0].queue_size";
    assert_eq!(
        refused_field(&entry(json!({ "queue_size": 0 }))),
        bad(path, "0")
    );
    assert_eq!(
        refused_field(&entry(json!({ "queue_size": 9 }))),
        bad(path, "9")
    );
    assert!(entry(json!({ "queue_timeout_ms": 1 })).validate().is_ok());
    assert!(entry(json!({ "queue_timeout_ms": 3_599_999 }))
        .validate()
        .is_ok());
    let path = "admissions.held.bands[0].queue_timeout_ms";
    assert_eq!(
        refused_field(&entry(json!({ "queue_timeout_ms": 0 }))),
        bad(path, "0")
    );
    let over = entry(json!({ "queue_timeout_ms": 3_600_000 }));
    assert_eq!(refused_field(&over), bad(path, "3600000"));
    // An entry's longest wait may pass the admission's own, which is 1000.
    assert!(entry(json!({ "queue_timeout_ms": 60_000 }))
        .validate()
        .is_ok());
}

/// An entry states the age at which its first ticket is starved: from 1
/// to under the longest wait of its bands, which is its own where it
/// states one and the admission's where it does not. A ticket ends at
/// that wait, so an age at or over it is refused. The document writes the
/// word back as it was written, and an entry that states none writes none.
#[test]
fn an_entrys_threshold_stands_under_the_longest_wait_of_its_bands() {
    let entry = |wait: Option<u32>, starves: u32| {
        let mut entry = json!({
            "priority": { "min": 0, "max": 0 },
            "starvation_threshold_ms": starves
        });
        if let Some(wait) = wait {
            entry["queue_timeout_ms"] = json!(wait);
        }
        banded(json!([entry]))
    };
    let path = "admissions.held.bands[0].starvation_threshold_ms";
    // Under the entry's own wait, to a millisecond.
    let own = entry(Some(250), 249);
    assert!(own.validate().is_ok());
    let held = &own.admissions["held"];
    assert_eq!(held.bands[0].starvation_threshold_ms, Some(249));
    let written = serde_json::to_value(held).expect("JSON");
    assert_eq!(written["bands"][0]["starvation_threshold_ms"], 249);
    assert_eq!(refused_field(&entry(Some(250), 250)), bad(path, "250"));
    assert_eq!(refused_field(&entry(Some(250), 251)), bad(path, "251"));
    assert_eq!(refused_field(&entry(Some(250), 0)), bad(path, "0"));
    // The least admission's wait is 1000: an entry that states none of
    // its own is held to that one.
    assert!(entry(None, 1).validate().is_ok());
    assert!(entry(None, 999).validate().is_ok());
    assert_eq!(refused_field(&entry(None, 1000)), bad(path, "1000"));
    // An entry's own longer wait lifts the bound with it.
    assert!(entry(Some(60_000), 59_999).validate().is_ok());

    let unaged = banded(json!([{ "priority": { "min": 0, "max": 0 } }]));
    let held = &unaged.admissions["held"];
    assert_eq!(held.bands[0].starvation_threshold_ms, None);
    let written = serde_json::to_value(held).expect("JSON");
    assert!(written["bands"][0].get("starvation_threshold_ms").is_none());
}

/// An entry states the order of its bands' waiting tickets. `fifo` is the
/// default, and an entry may write it with no other word. `first-fit` lets
/// a ticket pass an earlier one, so it is taken only beside the entry's
/// threshold. The document writes the word back as it was written, and an
/// entry that states none writes none.
#[test]
fn an_entrys_order_but_fifo_needs_its_threshold() {
    let entry = |order: &str, starves: Option<u32>| {
        let mut entry = json!({ "priority": { "min": 0, "max": 0 }, "queue_order": order });
        if let Some(starves) = starves {
            entry["starvation_threshold_ms"] = json!(starves);
        }
        banded(json!([entry]))
    };
    let path = "admissions.held.bands[0].queue_order";
    let plain = entry("fifo", None);
    assert!(plain.validate().is_ok());
    let stated = plain.admissions["held"].bands[0].queue_order;
    assert_eq!(stated, Some(QueueOrder::Fifo));
    assert!(entry("fifo", Some(500)).validate().is_ok());

    let fitted = entry("first-fit", Some(500));
    assert!(fitted.validate().is_ok());
    let held = &fitted.admissions["held"];
    assert_eq!(held.bands[0].queue_order, Some(QueueOrder::FirstFit));
    let written = serde_json::to_value(held).expect("JSON");
    assert_eq!(written["bands"][0]["queue_order"], "first-fit");

    let unaged = entry("first-fit", None);
    assert_eq!(refused_field(&unaged), bad(path, "first-fit"));
    let words = refusal(&unaged).to_string();
    assert!(words.contains("`starvation_threshold_ms`"), "{words}");

    let unordered = banded(json!([{ "priority": { "min": 0, "max": 0 } }]));
    let held = &unordered.admissions["held"];
    assert_eq!(held.bands[0].queue_order, None);
    let written = serde_json::to_value(held).expect("JSON");
    assert!(written["bands"][0].get("queue_order").is_none());
}

/// Three orders are listed and not built. The reader takes each word, and
/// the validator refuses it in words that name it, beside a threshold or
/// with none. A word that is no order at all is the reader's refusal.
#[test]
fn an_order_that_no_build_has_is_refused_by_its_name() {
    let path = "admissions.held.bands[0].queue_order";
    for order in ["best-fit", "smallest-first", "tenant-fair"] {
        for starves in [None, Some(500)] {
            let mut entry = json!({ "priority": { "min": 0, "max": 0 }, "queue_order": order });
            if let Some(starves) = starves {
                entry["starvation_threshold_ms"] = json!(starves);
            }
            let listed = banded(json!([entry]));
            assert_eq!(refused_field(&listed), bad(path, order), "{order}");
            let words = refusal(&listed).to_string();
            let own = format!("no build has `{order}` yet");
            assert!(words.contains(&own), "{words}");
        }
    }
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": { "held": admission(json!({
            "bands": [{ "priority": { "max": -1 }, "queue_order": "lifo" }]
        })) }
    });
    let refused = serde_json::from_value::<PolicySpec>(written).expect_err("no order");
    assert!(refused.to_string().contains("lifo"), "{refused}");
}

/// An entry's words are the hold's: an admission with no load limit that lists
/// one is refused at the list.
#[test]
fn an_admission_with_no_load_limit_that_lists_an_entry_is_refused() {
    let limited = json!({
        "rate_limits": [{ "by": "admission", "requests_per_minute": 60 }],
        "bands": [{ "priority": { "max": -1 } }]
    });
    let refused = refused_field(&holding(limited));
    assert_eq!(refused, bad("admissions.held.bands", "1 entry"));
}

/// An entry takes no word but its five.
#[test]
fn an_entry_takes_no_unknown_word() {
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": { "held": admission(json!({
            "bands": [{ "priority": { "max": -1 }, "can_preempt": true }]
        })) }
    });
    let refused = serde_json::from_value::<PolicySpec>(written).expect_err("an unknown word");
    assert!(refused.to_string().contains("can_preempt"), "{refused}");
}

/// An entry's reserve runs from 0 to under 1. The document writes a
/// reserve back as it was written, and writes none where it is 0.
#[test]
fn an_entrys_reserve_is_held_to_its_range() {
    let entry = |share: Value| {
        banded(json!([
            { "priority": { "min": 100, "max": 100 }, "reserved_share": share }
        ]))
    };
    assert!(entry(json!(0)).validate().is_ok());
    assert!(entry(json!(0.25)).validate().is_ok());
    assert!(entry(json!(0.999)).validate().is_ok());
    let path = "admissions.held.bands[0].reserved_share";
    assert_eq!(refused_field(&entry(json!(-0.1))), bad(path, "-0.1"));
    assert_eq!(refused_field(&entry(json!(1))), bad(path, "1"));
    assert_eq!(refused_field(&entry(json!(1.5))), bad(path, "1.5"));
    let written = |share: Value| {
        let document = entry(share);
        serde_json::to_value(&document.admissions["held"]).expect("JSON")
    };
    assert_eq!(
        written(json!(0.25))["bands"][0]["reserved_share"],
        json!(0.25)
    );
    assert_eq!(written(json!(0))["bands"][0].get("reserved_share"), None);
}

/// The reserves of an admission's entries sum under 1: the bands under
/// them all keep a part of every load limit.
#[test]
fn reserves_that_sum_to_a_whole_load_limit_are_refused_at_the_list() {
    let entries = |shares: [f64; 2]| {
        banded(json!([
            { "priority": { "min": 100, "max": 100 }, "reserved_share": shares[0] },
            { "priority": { "min": 0, "max": 0 }, "reserved_share": shares[1] }
        ]))
    };
    assert!(entries([0.25, 0.1]).validate().is_ok());
    assert!(entries([0.5, 0.25]).validate().is_ok());
    let path = "admissions.held.bands";
    assert_eq!(refused_field(&entries([0.5, 0.5])), bad(path, "1"));
    assert_eq!(refused_field(&entries([0.75, 0.5])), bad(path, "1.25"));
}

/// A reserve keeps room from the held bands under its entry. Where no
/// held band lies under the entry, a reserve above 0 is refused: the entry
/// reaches the admission's least band, written or left open. Such an entry
/// is taken with no reserve, and a reserve is taken one band above that
/// end.
#[test]
fn a_reserve_with_no_held_band_under_its_entry_is_refused() {
    // An admission that holds the bands from -50 to 100.
    let within = |entries: Value| {
        holding(admission(
            json!({ "priority": { "min": -50, "max": 100 }, "bands": entries }),
        ))
    };
    let path = "admissions.held.bands[0].reserved_share";
    let least = json!([{ "priority": { "min": -50, "max": 0 }, "reserved_share": 0.25 }]);
    assert_eq!(refused_field(&within(least)), bad(path, "0.25"));
    let above = json!([{ "priority": { "min": -49, "max": 0 }, "reserved_share": 0.25 }]);
    assert!(within(above).validate().is_ok());
    let no_reserve = json!([{ "priority": { "min": -50, "max": 0 } }]);
    assert!(within(no_reserve).validate().is_ok());
    // Both least bands left open: the entry holds the admission's lowest.
    let open = json!([{ "priority": { "max": 100 }, "reserved_share": 0.25 }]);
    assert_eq!(refused_field(&banded(open)), bad(path, "0.25"));
}
