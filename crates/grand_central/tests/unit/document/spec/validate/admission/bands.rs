use serde_json::json;

use super::*;
use crate::document::{AdmissionQueue, QueueOrder, QueuePreemptible};

fn queues(queues: Value) -> PolicySpec {
    listing(scheduled(json!({ "queues": queues })))
}

fn capped(cap: u32, queues: Value) -> PolicySpec {
    listing(scheduled(json!({ "size": cap, "queues": queues })))
}

fn queue(priority: i32) -> Value {
    json!({ "priority": priority, "size": 1, "timeout_ms": 1000 })
}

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

fn listed(document: &PolicySpec) -> Vec<AdmissionQueue> {
    let scheduler = document.admissions["held"].scheduler.clone();
    scheduler.expect("a scheduler").queues
}

fn written(document: &PolicySpec) -> Value {
    let held = serde_json::to_value(&document.admissions["held"]).expect("JSON");
    held["scheduler"]["queues"].clone()
}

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

#[test]
fn a_queues_threshold_stands_under_its_longest_wait() {
    let aged = |wait: u32, starves: u32| {
        let words = json!({ "timeout_ms": wait, "starvation_threshold_ms": starves });
        queues(json!([queue_with(0, words)]))
    };
    let path = "admissions.held.scheduler.queues[0].starvation_threshold_ms";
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
    assert!(aged(60_000, 59_999).validate().is_ok());

    let unaged = queues(json!([queue(0)]));
    assert_eq!(listed(&unaged)[0].starvation_threshold_ms, None);
    assert!(written(&unaged)[0].get("starvation_threshold_ms").is_none());
}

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
    refused_where_built(&on, &StageRegistry::builtin().holding_requests(), &told);
    assert!(taken_where_built(
        &on,
        &StageRegistry::builtin()
            .holding_requests()
            .stating_tenants()
    ));
    assert!(queues(listed)
        .validate_in(&StageRegistry::builtin(), &[])
        .is_ok());
}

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

#[test]
fn the_right_to_put_a_request_out_needs_a_lower_queue_that_can_be_put_out() {
    let right = |said: bool| json!({ "can_preempt": said });
    let reach = |said: &str| json!({ "preemptible": said });
    let path = "admissions.held.scheduler.queues[0].can_preempt";
    let alone = queue_with(100, right(true));
    assert_eq!(refused_field(&queues(json!([alone]))), bad(path, "true"));
    let lower = queues(json!([
        queue_with(0, right(true)),
        queue_with(100, reach("always"))
    ]));
    assert_eq!(refused_field(&lower), bad(path, "true"));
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
    let three = queues(json!([
        queue_with(100, right(true)),
        queue(0),
        queue_with(-51, reach("before_first_byte"))
    ]));
    assert!(three.validate().is_ok());
    let unsaid = queue_with(100, right(false));
    let document = queues(json!([unsaid]));
    assert!(document.validate().is_ok());
    assert_eq!(written(&document)[0].get("can_preempt"), None);
}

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

#[test]
fn a_queue_that_writes_reserved_share_is_told_its_limit_percent() {
    let old = queue_with(-1, json!({ "reserved_share": 0.25 }));
    let written = queues(json!([old]));
    let path = "admissions.held.scheduler.queues[0].reserved_share";
    assert_eq!(refused_field(&written), bad(path, "0.25"));
    let told = refusal(&written).to_string();
    assert!(told.contains("`limit_percent`"), "{told}");
    assert!(told.contains("not the same number"), "{told}");
}

#[test]
fn a_queues_limit_percent_is_held_to_its_range() {
    let stating = |percent: Value| {
        queues(json!([
            queue(100),
            queue_with(99, json!({ "limit_percent": percent }))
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
    let alone = queue_with(100, json!({ "limit_percent": 50 }));
    assert!(queues(json!([alone])).validate().is_ok());
}

#[test]
fn a_queues_limit_percent_takes_no_fraction() {
    let fractions = [0.5, 5.1, 99.9, 100.5, 0.003_942_871_093_75];
    let unread = fractions.into_iter().map(|fraction| json!(fraction));
    for unread in unread.chain([json!(-1)]) {
        let stating = json!({ "limit_percent": unread });
        let fraction = queue_with(-1, stating);
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": { "held": scheduled(json!({ "queues": [fraction] })) }
        });
        let refused = serde_json::from_value::<PolicySpec>(written).expect_err("no whole percent");
        assert!(refused.to_string().contains("u8"), "{unread}: {refused}");
    }
}

#[test]
fn a_queue_that_states_more_than_the_queue_above_it_is_refused() {
    // Percents of [highest, middle, lowest]; middle is listed first to test priority ordering.
    let stating = |percents: [Option<u8>; 3]| {
        let of = |priority: i32, percent: Option<u8>| match percent {
            Some(percent) => queue_with(priority, json!({ "limit_percent": percent })),
            None => queue(priority),
        };
        queues(json!([
            of(0, percents[1]),
            of(100, percents[0]),
            of(-1, percents[2]),
        ]))
    };
    assert!(stating([None, Some(70), Some(50)]).validate().is_ok());
    assert!(stating([None, Some(70), Some(70)]).validate().is_ok());
    assert!(stating([Some(80), Some(80), Some(1)]).validate().is_ok());
    assert!(stating([None, None, Some(50)]).validate().is_ok());
    let path = "admissions.held.scheduler.queues[0].limit_percent";
    let over = stating([Some(70), Some(80), Some(50)]);
    assert_eq!(refused_field(&over), bad(path, "80"));
    let unsaid = stating([Some(70), None, Some(50)]);
    assert_eq!(refused_field(&unsaid), bad(path, "100"));
    let path = "admissions.held.scheduler.queues[2].limit_percent";
    let lowest = stating([None, Some(50), Some(60)]);
    assert_eq!(refused_field(&lowest), bad(path, "60"));
    let words = refusal(&lowest).to_string();
    assert!(
        words.contains("at most the `limit_percent` of the queue above it"),
        "{words}"
    );
}
