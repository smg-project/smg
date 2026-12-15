//! The cases of a scheduler's `queues`: what a queue states, each of its
//! words at an edge of its range, the bands a queue's priority gives it,
//! and the refusals of a bad list of queues or a cap no host keeps.

use serde_json::json;

use super::*;
use crate::document::{AdmissionQueue, QueueOrder, QueuePreemptible};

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

/// A queue of the priority `priority` that holds one ticket for a second.
fn queue(priority: i32) -> Value {
    json!({ "priority": priority, "size": 1, "timeout_ms": 1000 })
}

/// A queue of `priority` with each word of `words` written over it.
fn queue_with(priority: i32, words: Value) -> Value {
    let mut queue = queue(priority);
    for (word, value) in words.as_object().expect("an object of words") {
        queue[word] = value.clone();
    }
    queue
}

fn queue_of_every_priority() -> Value {
    json!({ "size": 1, "timeout_ms": 1000 })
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

/// A queue states its priority, its size and its longest wait. The
/// document writes each queue back as it was written.
#[test]
fn a_scheduler_lists_queues_with_their_size_and_longest_wait() {
    let four = json!([
        { "priority": 100, "size": 2, "timeout_ms": 250 },
        { "priority": 99, "size": 8, "timeout_ms": 1000 },
        { "priority": 0, "size": 8, "timeout_ms": 1000 },
        { "priority": -1, "size": 8, "timeout_ms": 3_599_999 }
    ]);
    let document = capped(8, four.clone());
    assert!(document.validate().is_ok());
    let held = listed(&document);
    assert_eq!(held.len(), 4);
    assert_eq!(held[0].priority, Some(100));
    assert_eq!(held[0].size, Some(2));
    assert_eq!(held[0].timeout_ms, Some(250));
    assert_eq!(held[3].timeout_ms, Some(3_599_999));
    assert_eq!(written(&document), four);
}

/// A queue's size and its longest wait have no default: a queue that
/// leaves one out is refused at the word. A queue that states no priority
/// takes every band, and is its scheduler's one queue.
#[test]
fn a_queue_states_its_size_and_its_longest_wait() {
    let bare = queues(json!([{ "priority": 100 }]));
    let path = "admissions.held.scheduler.queues[0].size";
    assert_eq!(refused_field(&bare), bad(path, "unset"));
    let unsized_ = queues(json!([{ "priority": 100, "timeout_ms": 1000 }]));
    assert_eq!(refused_field(&unsized_), bad(path, "unset"));
    let unwaited = queues(json!([{ "priority": 100, "size": 8 }]));
    let path = "admissions.held.scheduler.queues[0].timeout_ms";
    assert_eq!(refused_field(&unwaited), bad(path, "unset"));
    let every = queues(json!([{ "size": 8, "timeout_ms": 1000 }]));
    assert!(every.validate().is_ok());
    assert_eq!(listed(&every)[0].priority, None);
    assert!(written(&every)[0].get("priority").is_none());
}

/// A scheduler lists from one queue to eight. A ninth is refused at the
/// list, in words that say this build holds eight at the most, and so is a
/// list of none. A list of eight is taken.
#[test]
fn a_ninth_queue_and_a_list_of_none_are_refused() {
    let path = "admissions.held.scheduler.queues";
    let nine: Vec<Value> = (0..9).map(queue).collect();
    let nine = queues(json!(nine));
    assert_eq!(refused_field(&nine), bad(path, "9 entries"));
    let words = refusal(&nine).to_string();
    assert!(
        words.contains("this build holds eight at the most"),
        "{words}"
    );
    let none = queues(json!([]));
    assert_eq!(refused_field(&none), bad(path, "0 entries"));
    let eight: Vec<Value> = (0..8).map(queue).collect();
    assert!(queues(json!(eight)).validate().is_ok());
}

/// A queue holds its priority and every number under it, down to the next
/// queue, in any list order; one that states none holds every band.
#[test]
fn a_queue_holds_its_priority_and_every_number_under_it_down_to_the_next_queue() {
    for two in [json!([queue(100), queue(0)]), json!([queue(0), queue(100)])] {
        let document = queues(two);
        assert!(document.validate().is_ok());
        let held = listed(&document);
        let of = |priority: i32| {
            let own = held.iter().find(|queue| queue.priority == Some(priority));
            bands_of(&held, own.expect("a queue of the priority"))
        };
        assert_eq!(of(100), (1, 100));
        assert_eq!(of(0), (i32::MIN, 0));
    }
    let every = listed(&queues(json!([queue_of_every_priority()])));
    assert_eq!(bands_of(&every, &every[0]), (i32::MIN, i32::MAX));
    let ends = queues(json!([queue(i32::MAX), queue(i32::MIN)]));
    assert!(ends.validate().is_ok());
    let held = listed(&ends);
    assert_eq!(bands_of(&held, &held[0]), (i32::MIN + 1, i32::MAX));
    assert_eq!(bands_of(&held, &held[1]), (i32::MIN, i32::MIN));
}

/// No two queues state one priority: the later queue is refused at the
/// word. Two priorities one apart are taken.
#[test]
fn a_priority_that_two_queues_state_is_refused_at_the_later_queue() {
    let twice = queues(json!([queue(10), queue(0), queue(10)]));
    let path = "admissions.held.scheduler.queues[2].priority";
    assert_eq!(refused_field(&twice), bad(path, "10"));
    let words = refusal(&twice).to_string();
    assert!(words.contains("no earlier queue states"), "{words}");
    let apart = queues(json!([queue(9), queue(10)]));
    assert!(apart.validate().is_ok());
}

/// One queue at most leaves `priority` out: the top queue with no ceiling,
/// over the highest stated priority. Two such queues are refused.
#[test]
fn a_queue_that_states_no_priority_is_the_open_top() {
    let every = queue_of_every_priority();
    let open = queues(json!([queue(-1), every.clone(), queue(100)]));
    assert!(open.validate().is_ok());
    let held = listed(&open);
    assert_eq!(bands_of(&held, &held[1]), (101, i32::MAX));
    assert_eq!(bands_of(&held, &held[2]), (0, 100));
    let twice = queues(json!([every.clone(), queue(-1), every.clone()]));
    let path = "admissions.held.scheduler.queues[2].priority";
    assert_eq!(refused_field(&twice), bad(path, "unset"));
    assert!(refusal(&twice).to_string().contains("one queue at most"));
    let beside_max = queues(json!([queue(i32::MAX), every.clone()]));
    let path = "admissions.held.scheduler.queues[1].priority";
    assert_eq!(refused_field(&beside_max), bad(path, "unset"));
    assert!(queues(json!([every])).validate().is_ok());
}

/// A range of priorities is the reader's refusal, which names the form
/// that replaces it: its `max`, or no `priority` for a range with none. A
/// `min` has no replacement, and an end out of a priority's range is refused.
#[test]
fn a_range_of_priorities_is_the_readers_refusal() {
    let refusal_of = |range: Value| {
        let queue = json!({ "priority": range, "size": 1, "timeout_ms": 1000 });
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": { "held": scheduled(json!({ "queues": [queue] })) }
        });
        let refused = serde_json::from_value::<PolicySpec>(written).expect_err("a range");
        refused.to_string()
    };
    let ranges = [
        (json!({ "max": -1 }), "`priority: -1`", false),
        (json!({ "min": 0, "max": 9 }), "`priority: 9`", true),
        (json!({ "min": 0 }), "leaves `priority` out", true),
        (
            json!({ "min": 0, "max": null }),
            "leaves `priority` out",
            true,
        ),
    ];
    for (range, named, min) in ranges {
        let words = refusal_of(range);
        assert!(
            words.contains(named) && words.contains("no range"),
            "{words}"
        );
        assert_eq!(words.contains("a `min` has no replacement"), min, "{words}");
    }
    let words = refusal_of(json!({ "max": 2_147_483_648_i64 }));
    assert!(!words.contains("`priority: 2147483648`"), "{words}");
}

/// A queue's size runs from 1 to 65535, and to the scheduler's cap where
/// one is written. Its longest wait runs from 1 to 3599999.
#[test]
fn a_queues_two_words_are_held_to_their_ranges() {
    let under_a_cap = |words: Value| capped(8, json!([queue_with(0, words)]));
    let alone = |words: Value| queues(json!([queue_with(0, words)]));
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
            queue_with(0, json!({ "size": first })),
            queue_with(-1, json!({ "size": second }))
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
        queues(json!([queue_with(0, words)]))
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

    let unaged = queues(json!([queue(0)]));
    assert_eq!(listed(&unaged)[0].starvation_threshold_ms, None);
    assert!(written(&unaged)[0].get("starvation_threshold_ms").is_none());
}

/// A queue states the order of its waiting tickets. `fifo` is the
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
        queues(json!([queue_with(0, words)]))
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

    let unordered = queues(json!([queue(0)]));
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
        queue(100),
        queue_with(0, fair.clone()),
        queue_with(-1, fair)
    ]);
    let on = holding(scheduled(json!({ "queues": listed.clone() })));
    let told = SpecError::NotInBuild {
        path: "admissions.held.scheduler.queues[1].order".to_owned(),
        what: TENANT_FAIR_WITH_NO_TENANT,
    };
    refused_where_built(&on, &StageRegistry::builtin(), &told);
    assert!(taken_where_built(
        &on,
        &StageRegistry::builtin().stating_tenants()
    ));
    assert!(queues(listed)
        .validate_in(&StageRegistry::builtin(), &[])
        .is_ok());
}

/// Every order that the word lists is built. A word that is no order at
/// all is the reader's refusal.
#[test]
fn a_word_that_is_no_order_is_the_readers_refusal() {
    let unknown = queue_with(-1, json!({ "order": "lifo" }));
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
            "queues": [queue(-1)]
        }
    });
    let refused = refusal(&listing(limited));
    assert_eq!(refused.field_path(), "admissions.held.scheduler");
}

/// A queue takes no word but its eight.
#[test]
fn a_queue_takes_no_unknown_word() {
    let unknown = queue_with(-1, json!({ "reserved_per_slot": 1 }));
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": { "held": scheduled(json!({ "queues": [unknown] })) }
    });
    let refused = serde_json::from_value::<PolicySpec>(written).expect_err("an unknown word");
    assert!(
        refused.to_string().contains("reserved_per_slot"),
        "{refused}"
    );
}

/// A queue may say that its bands put a placed request of a lower queue
/// out. The word is taken where a queue under it lets its requests be put
/// out: that queue says `preemptible`, and not `never`. A queue that leaves
/// `preemptible` out says `never`, so `can_preempt` alone puts nobody out,
/// and the refusal names the word to write. It asks no other word of the
/// queue, and the document writes each word back only where it is said.
#[test]
fn the_right_to_put_a_request_out_needs_a_lower_queue_that_can_be_put_out() {
    let right = |said: bool| json!({ "can_preempt": said });
    let reach = |said: &str| json!({ "preemptible": said });
    let path = "admissions.held.scheduler.queues[0].can_preempt";
    // A scheduler's one queue has no queue under it.
    let alone = queue_with(100, right(true));
    assert_eq!(refused_field(&queues(json!([alone]))), bad(path, "true"));
    // The lower of two queues has none either, whatever the upper one says
    // of its own requests.
    let lower = queues(json!([
        queue_with(0, right(true)),
        queue_with(100, reach("always"))
    ]));
    assert_eq!(refused_field(&lower), bad(path, "true"));
    // Over a queue that says nothing of its own requests, or `never`, the
    // word is refused: nobody could be put out. The refusal says so, with
    // the word to write on the lower queue.
    for lower in [queue(0), queue_with(0, reach("never"))] {
        let document = queues(json!([queue_with(100, right(true)), lower]));
        assert_eq!(refused_field(&document), bad(path, "true"));
        let refusal = document.validate().expect_err("nobody to put out");
        let refusal = refusal.to_string();
        let asked = "a queue under it writes `preemptible: before_first_byte` or `always`";
        assert!(refusal.contains(asked), "{refusal}");
        assert!(
            refusal.ends_with("`can_preempt` alone evicts nobody"),
            "{refusal}"
        );
    }
    // Over a queue that lets its requests be put out the word is taken,
    // and each queue writes its own word back.
    for said in ["before_first_byte", "always"] {
        let over = queues(json!([
            queue_with(100, right(true)),
            queue_with(0, reach(said))
        ]));
        assert!(over.validate().is_ok(), "{said}");
        assert!(listed(&over)[0].can_preempt);
        assert!(!listed(&over)[1].can_preempt);
        assert_eq!(written(&over)[0]["can_preempt"], json!(true));
        assert_eq!(written(&over)[1].get("can_preempt"), None);
        assert_eq!(written(&over)[0].get("preemptible"), None);
        assert_eq!(written(&over)[1]["preemptible"], json!(said));
    }
    // Any queue under it serves, the lowest of three too.
    let three = queues(json!([
        queue_with(100, right(true)),
        queue(0),
        queue_with(-51, reach("before_first_byte"))
    ]));
    assert!(three.validate().is_ok());
    // Said `false`: taken at the scheduler's lowest band, and not written
    // back.
    let unsaid = queue_with(100, right(false));
    let document = queues(json!([unsaid]));
    assert!(document.validate().is_ok());
    assert_eq!(written(&document)[0].get("can_preempt"), None);
}

/// A queue says how far a put-out reaches into its own requests:
/// `never`, `before_first_byte` or `always`. Left out, it is `never`, and
/// the document writes `never` back nowhere. The word asks no `can_preempt`
/// of any queue: with no queue over it that holds the right, nobody is put
/// out. Any other value is no document.
#[test]
fn a_queue_says_how_far_a_put_out_reaches_into_its_own_requests() {
    let unsaid = queues(json!([queue(100)]));
    assert_eq!(listed(&unsaid)[0].preemptible, QueuePreemptible::Never);
    let words = [
        ("never", QueuePreemptible::Never),
        ("before_first_byte", QueuePreemptible::BeforeFirstByte),
        ("always", QueuePreemptible::Always),
    ];
    for (said, read) in words {
        let word = json!({ "preemptible": said });
        let document = queues(json!([queue_with(100, word)]));
        assert!(document.validate().is_ok(), "{said}");
        assert_eq!(listed(&document)[0].preemptible, read, "{said}");
        let back = written(&document)[0].get("preemptible").cloned();
        let expected = (read != QueuePreemptible::Never).then(|| json!(said));
        assert_eq!(back, expected, "{said}");
    }
    for unknown in [json!("before-first-byte"), json!("sometimes"), json!(true)] {
        let word = json!({ "preemptible": unknown });
        let queue = queue_with(100, word);
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": { "held": scheduled(json!({ "queues": [queue] })) }
        });
        let refused = serde_json::from_value::<PolicySpec>(written);
        assert!(refused.is_err(), "{unknown}");
    }
}

/// A queue's reserve runs from 0 to under 1. The document writes a
/// reserve back as it was written, and writes none where it is 0.
#[test]
fn a_queues_reserve_is_held_to_its_range() {
    let reserving = |share: Value| {
        queues(json!([
            queue_with(100, json!({ "reserved_share": share })),
            queue(99)
        ]))
    };
    assert!(reserving(json!(0)).validate().is_ok());
    assert!(reserving(json!(0.25)).validate().is_ok());
    assert!(reserving(json!(0.999)).validate().is_ok());
    let path = "admissions.held.scheduler.queues[0].reserved_share";
    assert_eq!(refused_field(&reserving(json!(-0.1))), bad(path, "-0.1"));
    assert_eq!(refused_field(&reserving(json!(1))), bad(path, "1"));
    assert_eq!(refused_field(&reserving(json!(1.5))), bad(path, "1.5"));
    assert_eq!(
        written(&reserving(json!(0.25)))[0]["reserved_share"],
        json!(0.25)
    );
    assert_eq!(written(&reserving(json!(0)))[0].get("reserved_share"), None);
}

/// The reserves of a scheduler's queues sum under 1: the bands under them
/// all keep a part of every load limit.
#[test]
fn reserves_that_sum_to_a_whole_load_limit_are_refused_at_the_list() {
    let reserving = |shares: [f64; 2]| {
        queues(json!([
            queue_with(100, json!({ "reserved_share": shares[0] })),
            queue(99),
            queue_with(0, json!({ "reserved_share": shares[1] })),
            queue(-1)
        ]))
    };
    assert!(reserving([0.25, 0.1]).validate().is_ok());
    assert!(reserving([0.5, 0.25]).validate().is_ok());
    let path = "admissions.held.scheduler.queues";
    assert_eq!(refused_field(&reserving([0.5, 0.5])), bad(path, "1"));
    assert_eq!(refused_field(&reserving([0.75, 0.5])), bad(path, "1.25"));
}

/// A reserve keeps room from the held bands under its queue. Where no
/// held band lies under the queue, a reserve above 0 is refused: the queue
/// is the scheduler's lowest, and every number under its own is its own.
/// Such a queue is taken with no reserve, and a reserve is taken where a
/// queue stands under it.
#[test]
fn a_reserve_with_no_held_band_under_its_queue_is_refused() {
    let reserve = json!({ "reserved_share": 0.25 });
    let above = queue(100);
    let path = "admissions.held.scheduler.queues[0].reserved_share";
    let least = queues(json!([queue_with(0, reserve.clone()), above.clone()]));
    assert_eq!(refused_field(&least), bad(path, "0.25"));
    let over = queues(json!([
        queue_with(0, reserve.clone()),
        queue(-50),
        above.clone()
    ]));
    assert!(over.validate().is_ok());
    let no_reserve = queues(json!([queue(0), above]));
    assert!(no_reserve.validate().is_ok());
    // A scheduler's one queue is its lowest.
    let alone = queues(json!([queue_with(100, reserve)]));
    assert_eq!(refused_field(&alone), bad(path, "0.25"));
}

/// An admission of the old layout with a load limit wrote its cap, its
/// longest wait and its retry range: none had a default. It wrote no range
/// of bands where it held the bands under 0, the old default. So every such
/// admission meets the cap's refusal, and that sentence names the priority
/// that holds the old bands. It names it every time, beside the new
/// layout's words too: an old range is refused ahead of the cap, so no
/// document that meets the cap's refusal still writes one. A queue that
/// writes the named priority holds the bands under 0, as before. A queue
/// that leaves its priority out holds band 0 and every band above it too.
#[test]
fn the_old_caps_refusal_names_the_priority_that_holds_the_old_bands() {
    let old = json!({
        "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] },
        "queue_size": 8,
        "queue_timeout_ms": 1000,
        "retry_after_s": { "min": 1, "max": 2 }
    });
    let told = "admissions.held.queue_size = 8 is not left out: a queue under `scheduler.queues` \
                states its `size` and holds its `priority` and every number under it, every \
                priority where it states none; an admission of the old layout that wrote no \
                `priority` held the bands under 0, and its queue writes `priority: -1`; the cap \
                over all queues is `scheduler.size`";
    let beside = admission(json!({ "queue_size": 8 }));
    for document in [listing(old), listing(beside)] {
        assert_eq!(refusal(&document).to_string(), told);
    }
    // The priority between the sentence's ticks, as a queue writes it.
    let named = "priority: -1";
    assert!(told.contains(&format!("`{named}`")), "{told}");
    let queue = |priority: &str| -> AdmissionQueue {
        let written = format!("{{ {priority}size: 8, timeout_ms: 1000 }}");
        serde_yaml::from_str(&written).expect("a well-formed queue")
    };
    let bands = |queue: AdmissionQueue| bands_of(std::slice::from_ref(&queue), &queue);
    assert_eq!(bands(queue(&format!("{named}, "))), (i32::MIN, -1));
    assert_eq!(bands(queue("")), (i32::MIN, i32::MAX));
}
