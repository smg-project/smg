//! The cases of a scheduler's `queues`: what a queue states, each of its
//! words at an edge of its range, and the refusals of a list that names a
//! band twice, leaves a band between two queues, holds more than four
//! queues or none, or sums over a cap that no host keeps.

use serde_json::json;

use super::*;
use crate::document::{AdmissionQueue, QueueOrder};

/// An admission that no binding names, whose scheduler lists `queues` and
/// writes no cap.
fn queues(queues: Value) -> PolicySpec {
    listing(scheduled(json!({ "queues": queues })))
}

/// An admission that no binding names, whose scheduler lists `queues`
/// under the cap `cap`.
fn capped(cap: u32, queues: Value) -> PolicySpec {
    listing(scheduled(json!({ "size": cap, "queues": queues })))
}

/// A queue of the bands `range` that holds one ticket for a second.
fn queue(range: Value) -> Value {
    json!({ "priority": range, "size": 1, "timeout_ms": 1000 })
}

/// A queue of `range` with each word of `words` written over it.
fn queue_with(range: Value, words: Value) -> Value {
    let mut queue = queue(range);
    for (word, value) in words.as_object().expect("an object of words") {
        queue[word] = value.clone();
    }
    queue
}

/// The queues of `document`'s admission, as the document holds them.
fn listed(document: &PolicySpec) -> Vec<AdmissionQueue> {
    let scheduler = document.admissions["held"].scheduler.clone();
    scheduler.expect("a scheduler").queues
}

/// The queues of `document`'s admission, as the document writes them.
fn written(document: &PolicySpec) -> Value {
    let held = serde_json::to_value(&document.admissions["held"]).expect("JSON");
    held["scheduler"]["queues"].clone()
}

/// A queue states its bands, its size and its longest wait. The document
/// writes each queue back as it was written.
#[test]
fn a_scheduler_lists_queues_with_their_size_and_longest_wait() {
    let four = json!([
        { "priority": { "min": 100, "max": 100 }, "size": 2, "timeout_ms": 250 },
        { "priority": { "min": 1, "max": 99 }, "size": 8, "timeout_ms": 1000 },
        { "priority": { "min": 0, "max": 0 }, "size": 8, "timeout_ms": 1000 },
        { "priority": { "max": -1 }, "size": 8, "timeout_ms": 3_599_999 }
    ]);
    let document = capped(8, four.clone());
    assert!(document.validate().is_ok());
    let held = listed(&document);
    assert_eq!(held.len(), 4);
    assert_eq!(held[0].size, Some(2));
    assert_eq!(held[0].timeout_ms, Some(250));
    assert_eq!(held[3].timeout_ms, Some(3_599_999));
    assert_eq!(written(&document), four);
}

/// A queue's size and its longest wait have no default: a queue that
/// leaves one out is refused at the word. A queue that states no range
/// takes every band, and is its scheduler's one queue.
#[test]
fn a_queue_states_its_size_and_its_longest_wait() {
    let range = json!({ "max": 100 });
    let bare = queues(json!([{ "priority": range }]));
    let path = "admissions.held.scheduler.queues[0].size";
    assert_eq!(refused_field(&bare), bad(path, "unset"));
    let unsized_ = queues(json!([{ "priority": range, "timeout_ms": 1000 }]));
    assert_eq!(refused_field(&unsized_), bad(path, "unset"));
    let unwaited = queues(json!([{ "priority": range, "size": 8 }]));
    let path = "admissions.held.scheduler.queues[0].timeout_ms";
    assert_eq!(refused_field(&unwaited), bad(path, "unset"));
    let every = queues(json!([{ "size": 8, "timeout_ms": 1000 }]));
    assert!(every.validate().is_ok());
    assert_eq!(listed(&every)[0].priority, None);
    assert!(written(&every)[0].get("priority").is_none());
}

/// A scheduler lists from one queue to four. A fifth is refused at the
/// list, in words that say this build holds four at the most, and so is a
/// list of none. A list of four is taken.
#[test]
fn a_fifth_queue_and_a_list_of_none_are_refused() {
    let of = |band: i32| queue(json!({ "min": band, "max": band }));
    let path = "admissions.held.scheduler.queues";
    let five: Vec<Value> = (0..5).map(of).collect();
    let five = queues(json!(five));
    assert_eq!(refused_field(&five), bad(path, "5 entries"));
    let words = refusal(&five).to_string();
    assert!(
        words.contains("this build holds four at the most"),
        "{words}"
    );
    let none = queues(json!([]));
    assert_eq!(refused_field(&none), bad(path, "0 entries"));
    let four: Vec<Value> = (0..4).map(of).collect();
    assert!(queues(json!(four)).validate().is_ok());
}

/// The queues' ranges make one range: a band between two queues that no
/// queue takes is refused at the list, in words that name the two queues.
/// Ranges that touch are taken, in either order of the list, and so are an
/// open end above and an open end below.
#[test]
fn a_band_between_two_queues_that_no_queue_takes_is_refused() {
    let apart = queues(json!([
        queue(json!({ "min": 10, "max": 20 })),
        queue(json!({ "min": 0, "max": 8 }))
    ]));
    let (path, value) = refused_field(&apart);
    assert_eq!(path, "admissions.held.scheduler.queues");
    assert!(
        value.contains("queues[0]") && value.contains("queues[1]"),
        "{value}"
    );
    let words = refusal(&apart).to_string();
    assert!(words.contains("leave no band between them"), "{words}");
    for touching in [
        json!([
            queue(json!({ "min": 10, "max": 20 })),
            queue(json!({ "min": 0, "max": 9 }))
        ]),
        json!([
            queue(json!({ "min": 0, "max": 9 })),
            queue(json!({ "min": 10, "max": 20 }))
        ]),
        json!([queue(json!({ "min": 0 })), queue(json!({ "max": -1 }))]),
    ] {
        assert!(queues(touching.clone()).validate().is_ok(), "{touching}");
    }
}

/// No band stands in two queues: the later queue is refused, where the two
/// share one band or many. A queue that states no range takes every band,
/// so it shares a band with any other queue.
#[test]
fn a_band_that_two_queues_name_is_refused_at_the_later_queue() {
    let one = queues(json!([
        queue(json!({ "min": 0, "max": 10 })),
        queue(json!({ "min": 10, "max": 20 }))
    ]));
    let path = "admissions.held.scheduler.queues[1].priority";
    assert_eq!(refused_field(&one), bad(path, "{ min: 10, max: 20 }"));
    let inside = queues(json!([
        queue(json!({ "max": 50 })),
        queue(json!({ "min": 51, "max": 100 })),
        queue(json!({ "min": -5, "max": -5 }))
    ]));
    let path = "admissions.held.scheduler.queues[2].priority";
    assert_eq!(refused_field(&inside), bad(path, "{ min: -5, max: -5 }"));
    let apart = queues(json!([
        queue(json!({ "min": 0, "max": 9 })),
        queue(json!({ "min": 10, "max": 20 }))
    ]));
    assert!(apart.validate().is_ok());
    let every = json!({ "size": 1, "timeout_ms": 1000 });
    let path = "admissions.held.scheduler.queues[1].priority";
    let behind = queues(json!([every.clone(), queue(json!({ "max": -1 }))]));
    assert_eq!(refused_field(&behind), bad(path, "{ max: -1 }"));
    let ahead = queues(json!([queue(json!({ "max": -1 })), every]));
    assert_eq!(refused_field(&ahead), bad(path, "every band"));
}

/// A queue's range is written as a match's is: one bound or both, the
/// least at or under the most.
#[test]
fn a_queues_range_is_held_to_a_ranges_shape() {
    let empty = queues(json!([queue(json!({}))]));
    assert_eq!(
        refused_field(&empty),
        bad("admissions.held.scheduler.queues[0].priority", "{}")
    );
    let turned = queues(json!([queue(json!({ "min": 5, "max": 4 }))]));
    assert_eq!(
        refused_field(&turned),
        bad("admissions.held.scheduler.queues[0].priority.min", "5")
    );
}

/// A queue's size runs from 1 to 65535, and to the scheduler's cap where
/// one is written. Its longest wait runs from 1 to 3599999.
#[test]
fn a_queues_two_words_are_held_to_their_ranges() {
    let range = || json!({ "min": 0, "max": 0 });
    let under_a_cap = |words: Value| capped(8, json!([queue_with(range(), words)]));
    let alone = |words: Value| queues(json!([queue_with(range(), words)]));
    assert!(under_a_cap(json!({ "size": 1 })).validate().is_ok());
    assert!(under_a_cap(json!({ "size": 8 })).validate().is_ok());
    let path = "admissions.held.scheduler.queues[0].size";
    assert_eq!(
        refused_field(&under_a_cap(json!({ "size": 0 }))),
        bad(path, "0")
    );
    assert_eq!(
        refused_field(&under_a_cap(json!({ "size": 9 }))),
        bad(path, "9")
    );
    let words = refusal(&under_a_cap(json!({ "size": 9 }))).to_string();
    assert!(words.contains("the scheduler's `size`"), "{words}");
    // With no cap written a queue's size runs to 65535.
    assert_eq!(refused_field(&alone(json!({ "size": 0 }))), bad(path, "0"));
    assert!(alone(json!({ "size": 65_535 })).validate().is_ok());
    assert!(alone(json!({ "timeout_ms": 1 })).validate().is_ok());
    assert!(alone(json!({ "timeout_ms": 3_599_999 })).validate().is_ok());
    let path = "admissions.held.scheduler.queues[0].timeout_ms";
    assert_eq!(
        refused_field(&alone(json!({ "timeout_ms": 0 }))),
        bad(path, "0")
    );
    let over = alone(json!({ "timeout_ms": 3_600_000 }));
    assert_eq!(refused_field(&over), bad(path, "3600000"));
}

/// A written cap bounds all queues together, so the queues' sizes may sum
/// over it. Where no cap is written the cap is the sizes' sum, which one
/// host keeps to 65535: a sum over it is refused at the cap, in words that
/// ask for one.
#[test]
fn sizes_that_sum_over_what_a_host_keeps_ask_for_a_cap() {
    let two = |first: u32, second: u32| {
        json!([
            queue_with(json!({ "min": 0 }), json!({ "size": first })),
            queue_with(json!({ "max": -1 }), json!({ "size": second }))
        ])
    };
    assert!(queues(two(65_534, 1)).validate().is_ok());
    let over = queues(two(65_535, 1));
    let path = "admissions.held.scheduler.size";
    assert_eq!(refused_field(&over), bad(path, "unset"));
    let words = refusal(&over).to_string();
    assert!(words.contains("write one from 1 to 65535"), "{words}");
    assert!(capped(65_535, two(65_535, 1)).validate().is_ok());
    assert!(capped(8, two(8, 8)).validate().is_ok());
}

/// A queue states the age at which its first ticket is starved: from 1 to
/// under its own longest wait. A ticket ends at that wait, so an age at or
/// over it is refused. The document writes the word back as it was
/// written, and a queue that states none writes none.
#[test]
fn a_queues_threshold_stands_under_its_longest_wait() {
    let aged = |wait: u32, starves: u32| {
        let words = json!({ "timeout_ms": wait, "starvation_threshold_ms": starves });
        queues(json!([queue_with(json!({ "min": 0, "max": 0 }), words)]))
    };
    let path = "admissions.held.scheduler.queues[0].starvation_threshold_ms";
    // Under the queue's own wait, to a millisecond.
    let own = aged(250, 249);
    assert!(own.validate().is_ok());
    assert_eq!(listed(&own)[0].starvation_threshold_ms, Some(249));
    assert_eq!(written(&own)[0]["starvation_threshold_ms"], 249);
    assert_eq!(refused_field(&aged(250, 250)), bad(path, "250"));
    assert_eq!(refused_field(&aged(250, 251)), bad(path, "251"));
    assert_eq!(refused_field(&aged(250, 0)), bad(path, "0"));
    assert!(aged(1000, 1).validate().is_ok());
    assert!(aged(1000, 999).validate().is_ok());
    assert_eq!(refused_field(&aged(1000, 1000)), bad(path, "1000"));
    // A longer wait lifts the bound with it.
    assert!(aged(60_000, 59_999).validate().is_ok());

    let unaged = queues(json!([queue(json!({ "min": 0, "max": 0 }))]));
    assert_eq!(listed(&unaged)[0].starvation_threshold_ms, None);
    assert!(written(&unaged)[0].get("starvation_threshold_ms").is_none());
}

/// A queue states the order of its bands' waiting tickets. `fifo` is the
/// default, and a queue may write it with no other word. `first-fit`,
/// `best-fit`, `smallest-first` and `tenant-fair` let a ticket pass an
/// earlier one, so each is taken only beside the queue's threshold. The
/// document writes the word back as it was written, and a queue that
/// states none writes none.
#[test]
fn a_queues_order_but_fifo_needs_its_threshold() {
    let ordered = |order: &str, starves: Option<u32>| {
        let mut words = json!({ "order": order });
        if let Some(starves) = starves {
            words["starvation_threshold_ms"] = json!(starves);
        }
        queues(json!([queue_with(json!({ "min": 0, "max": 0 }), words)]))
    };
    let path = "admissions.held.scheduler.queues[0].order";
    let plain = ordered("fifo", None);
    assert!(plain.validate().is_ok());
    assert_eq!(listed(&plain)[0].order, Some(QueueOrder::Fifo));
    assert!(ordered("fifo", Some(500)).validate().is_ok());

    let passing = [
        ("first-fit", QueueOrder::FirstFit),
        ("best-fit", QueueOrder::BestFit),
        ("smallest-first", QueueOrder::SmallestFirst),
        ("tenant-fair", QueueOrder::TenantFair),
    ];
    for (word, order) in passing {
        let stated = ordered(word, Some(500));
        assert!(stated.validate().is_ok(), "{word}");
        assert_eq!(listed(&stated)[0].order, Some(order));
        assert_eq!(written(&stated)[0]["order"], word);

        let unaged = ordered(word, None);
        assert_eq!(refused_field(&unaged), bad(path, word));
        let words = refusal(&unaged).to_string();
        assert!(words.contains("`starvation_threshold_ms`"), "{words}");
    }

    let unordered = queues(json!([queue(json!({ "min": 0, "max": 0 }))]));
    assert_eq!(listed(&unordered)[0].order, None);
    assert!(written(&unordered)[0].get("order").is_none());
}

/// `tenant-fair` files a ticket by its request's tenant. Under a host that
/// states no tenant, an admission that a binding names is refused at its
/// first queue that says the word, as not in this build, as a rate limit
/// by tenant is refused there. A host that states tenants takes it, and
/// every host takes the same admission where no binding names it.
#[test]
fn a_host_that_states_no_tenant_refuses_the_tenant_fair_order() {
    let fair = json!({ "order": "tenant-fair", "starvation_threshold_ms": 500 });
    let listed = json!([
        queue(json!({ "min": 1, "max": 100 })),
        queue_with(json!({ "min": 0, "max": 0 }), fair.clone()),
        queue_with(json!({ "max": -1 }), fair)
    ]);
    let on = holding(scheduled(json!({ "queues": listed.clone() })));
    let told = SpecError::NotInBuild {
        path: "admissions.held.scheduler.queues[1].order".to_owned(),
        what: TENANT_FAIR_WITH_NO_TENANT,
    };
    refused_where_built(&on, &banded_host(), &told);
    assert!(taken_where_built(&on, &banded_host().stating_tenants()));
    assert!(queues(listed).validate_in(&banded_host(), &[]).is_ok());
}

/// Every order that the word lists is built. A word that is no order at
/// all is the reader's refusal.
#[test]
fn a_word_that_is_no_order_is_the_readers_refusal() {
    let unknown = queue_with(json!({ "max": -1 }), json!({ "order": "lifo" }));
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": { "held": scheduled(json!({ "queues": [unknown] })) }
    });
    let refused = serde_json::from_value::<PolicySpec>(written).expect_err("no order");
    assert!(refused.to_string().contains("lifo"), "{refused}");
}

/// A queue's words are the hold's: an admission with no load limit that
/// states a scheduler with a queue is refused at the scheduler.
#[test]
fn an_admission_with_no_load_limit_that_lists_a_queue_is_refused() {
    let limited = json!({
        "rate_limits": [{ "by": "admission", "requests_per_minute": 60 }],
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [queue(json!({ "max": -1 }))]
        }
    });
    let refused = refusal(&listing(limited));
    assert_eq!(refused.field_path(), "admissions.held.scheduler");
}

/// A queue takes no word but its seven: any other is refused as an
/// unknown word is.
#[test]
fn a_queue_takes_no_unknown_word() {
    let word = "reserved_per_slot";
    let unknown = queue_with(json!({ "max": -1 }), json!({ word: 0.25 }));
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": { "held": scheduled(json!({ "queues": [unknown] })) }
    });
    let refused = serde_json::from_value::<PolicySpec>(written).expect_err("an unknown word");
    assert!(refused.to_string().contains(word), "{refused}");
}

/// A queue that still writes `reserved_share` is refused by that word's
/// path, with the value as written, and the refusal names `limit_percent`.
/// The two are not the same number: the old word was the part that the
/// bands under a queue left free, and the new one is the queue's own
/// ceiling. So the refusal says that no value moves over as it stands.
#[test]
fn a_queue_that_writes_reserved_share_is_told_its_limit_percent() {
    let old = queue_with(json!({ "max": -1 }), json!({ "reserved_share": 0.25 }));
    let written = queues(json!([old]));
    let path = "admissions.held.scheduler.queues[0].reserved_share";
    assert_eq!(refused_field(&written), bad(path, "0.25"));
    let told = refusal(&written).to_string();
    assert!(told.contains("`limit_percent`"), "{told}");
    assert!(told.contains("not the same number"), "{told}");
}

/// A queue may say that its bands put a placed request of a lower band
/// out. The word is taken where another queue's band lies under the queue:
/// with none there, nobody could be put out. It asks no other word of the
/// queue, and the document writes it back only where it is said.
#[test]
fn the_right_to_put_a_request_out_needs_a_held_band_under_its_queue() {
    let right = |said: bool| json!({ "can_preempt": said });
    let path = "admissions.held.scheduler.queues[0].can_preempt";
    // A scheduler's one queue holds its lowest band.
    let alone = queue_with(json!({ "min": -50, "max": 100 }), right(true));
    assert_eq!(refused_field(&queues(json!([alone]))), bad(path, "true"));
    // The lower of two queues does too, with its least band left open.
    let lower = queues(json!([
        queue_with(json!({ "max": 0 }), right(true)),
        queue(json!({ "min": 1, "max": 100 }))
    ]));
    assert_eq!(refused_field(&lower), bad(path, "true"));
    // Over another queue's band the word is taken, and written back.
    let over = queues(json!([
        queue_with(json!({ "min": 1, "max": 100 }), right(true)),
        queue(json!({ "min": -50, "max": 0 }))
    ]));
    assert!(over.validate().is_ok());
    assert!(listed(&over)[0].can_preempt);
    assert!(!listed(&over)[1].can_preempt);
    assert_eq!(written(&over)[0]["can_preempt"], json!(true));
    assert_eq!(written(&over)[1].get("can_preempt"), None);
    // Said `false`: taken at the scheduler's lowest band, and not written
    // back.
    let unsaid = queue_with(json!({ "min": -50, "max": 100 }), right(false));
    let document = queues(json!([unsaid]));
    assert!(document.validate().is_ok());
    assert_eq!(written(&document)[0].get("can_preempt"), None);
}

/// A queue's own ceiling (`limit_percent`) is a whole number from 1 to
/// 100. The document writes a percent back, and writes none where it is
/// 100. A scheduler's one queue may state one too.
#[test]
fn a_queues_limit_percent_is_held_to_its_range() {
    let stating = |percent: Value| {
        queues(json!([
            queue(json!({ "min": 100, "max": 100 })),
            queue_with(json!({ "max": 99 }), json!({ "limit_percent": percent }))
        ]))
    };
    for taken in [json!(1), json!(25), json!(99), json!(100)] {
        assert!(stating(taken.clone()).validate().is_ok(), "{taken}");
    }
    let path = "admissions.held.scheduler.queues[1].limit_percent";
    assert_eq!(refused_field(&stating(json!(0))), bad(path, "0"));
    assert_eq!(refused_field(&stating(json!(101))), bad(path, "101"));
    assert_eq!(written(&stating(json!(25)))[1]["limit_percent"], json!(25));
    assert_eq!(written(&stating(json!(100)))[1].get("limit_percent"), None);
    let alone = queue_with(json!({ "max": 100 }), json!({ "limit_percent": 50 }));
    assert!(queues(json!([alone])).validate().is_ok());
}

/// A queue's own ceiling is a whole number: one with a fraction is refused
/// where the document is read, and so is one under zero. A whole percent
/// of a whole ceiling is exact, and a percent with a fraction is no exact
/// float. The reader's own case holds the path that the refusal names.
#[test]
fn a_queues_limit_percent_takes_no_fraction() {
    let fractions = [0.5, 5.1, 99.9, 100.5, 0.003_942_871_093_75];
    let unread = fractions.into_iter().map(|fraction| json!(fraction));
    for unread in unread.chain([json!(-1)]) {
        let stating = json!({ "limit_percent": unread });
        let fraction = queue_with(json!({ "max": -1 }), stating);
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": { "held": scheduled(json!({ "queues": [fraction] })) }
        });
        let refused = serde_json::from_value::<PolicySpec>(written).expect_err("no whole percent");
        assert!(refused.to_string().contains("u8"), "{unread}: {refused}");
    }
}

/// No queue states a higher ceiling than the queue above it: what a queue
/// leaves over its own ceiling stays free for the bands above. A queue that
/// states more is refused at its word, and so is one that leaves the word
/// out under a queue that states less than the whole. The percent of the
/// queue above is taken, and the highest queue may state less than the
/// whole. The queues are read by their bands, whatever the list's order.
#[test]
fn a_queue_that_states_more_than_the_queue_above_it_is_refused() {
    // The percents of the highest queue, the middle one and the lowest: the
    // list names the middle one first.
    let stating = |percents: [Option<u8>; 3]| {
        let of = |range: Value, percent: Option<u8>| match percent {
            Some(percent) => queue_with(range, json!({ "limit_percent": percent })),
            None => queue(range),
        };
        queues(json!([
            of(json!({ "min": 0, "max": 0 }), percents[1]),
            of(json!({ "min": 1, "max": 100 }), percents[0]),
            of(json!({ "max": -1 }), percents[2]),
        ]))
    };
    assert!(stating([None, Some(70), Some(50)]).validate().is_ok());
    assert!(stating([None, Some(70), Some(70)]).validate().is_ok());
    assert!(stating([Some(80), Some(80), Some(1)]).validate().is_ok());
    assert!(stating([None, None, Some(50)]).validate().is_ok());
    // The middle queue states more than the highest.
    let path = "admissions.held.scheduler.queues[0].limit_percent";
    let over = stating([Some(70), Some(80), Some(50)]);
    assert_eq!(refused_field(&over), bad(path, "80"));
    // Left out, the word is the whole: more than the queue above states.
    let unsaid = stating([Some(70), None, Some(50)]);
    assert_eq!(refused_field(&unsaid), bad(path, "100"));
    // The lowest queue states more than the middle one.
    let path = "admissions.held.scheduler.queues[2].limit_percent";
    let lowest = stating([None, Some(50), Some(60)]);
    assert_eq!(refused_field(&lowest), bad(path, "60"));
    let words = refusal(&lowest).to_string();
    assert!(
        words.contains("at most the `limit_percent` of the queue above it"),
        "{words}"
    );
}
