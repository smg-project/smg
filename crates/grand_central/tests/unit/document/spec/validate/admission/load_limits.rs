//! A load limit: each field at its edge, the words that left the layout, the order of its roles,
//! the report age it needs, and its place beside a scheduler.

use serde_json::json;

use super::*;

/// A load limit's fields, each at an edge. A load limit reads the workers
/// of a role.
#[test]
fn each_field_of_a_load_limit_is_held_at_its_edge() {
    // The metric `sent.requests` at `first`, and each of `more` behind it.
    let counted = |first: f64, more: Value| {
        let mut metrics = vec![json!({ "name": "sent.requests", "multiplier": first })];
        for (name, multiplier) in more.as_object().expect("metrics") {
            metrics.push(json!({ "name": name, "multiplier": multiplier }));
        }
        json!({ "metrics": metrics })
    };
    let outside = [
        (json!({ "metrics": [] }), "metrics", "[]"),
        (
            counted(1.0, json!({ "request.prompt_tokens": 1.0 })),
            "metrics[1].name",
            "request.prompt_tokens",
        ),
        (
            counted(1.0, json!({ "candidate.in_flight": 1.0 })),
            "metrics[1].name",
            "candidate.in_flight",
        ),
        (
            counted(1.0, json!({ "load.unread": 1.0 })),
            "metrics[1].name",
            "load.unread",
        ),
        (
            counted(1.0, json!({ "signal.undeclared": 1.0 })),
            "metrics[1].name",
            "signal.undeclared",
        ),
        (
            counted(1.0, json!({ "sent.requests": 2.0 })),
            "metrics[1].name",
            "sent.requests",
        ),
        (counted(0.0, json!({})), "metrics[0].multiplier", "0"),
        (counted(-1.0, json!({})), "metrics[0].multiplier", "-1"),
        (
            counted(1.0, json!({ "load.queued": 0.0 })),
            "metrics[1].multiplier",
            "0",
        ),
        (
            counted(1.0, json!({ "load.queued": -1.0 })),
            "metrics[1].multiplier",
            "-1",
        ),
        (
            counted(1.0, json!({ "load.queued": 1.1e15 })),
            "metrics[1].multiplier",
            "1100000000000000",
        ),
        (json!({ "limit": null }), "limit", "unset"),
        (json!({ "limit": 0.0 }), "limit", "0"),
        (json!({ "limit": 1.1e12 }), "limit", "1100000000000"),
        (json!({ "limit": 9e-13 }), "limit", "0.0000000000009"),
        (json!({ "limit": "queued" }), "limit", "queued"),
        // The running window is the one field of a report that is a limit.
        (json!({ "limit": "load.queued" }), "limit", "load.queued"),
        (
            json!({ "limit": "signal.undeclared" }),
            "limit",
            "signal.undeclared",
        ),
        (
            json!({ "headroom_percent": -50 }),
            "headroom_percent",
            "-50",
        ),
        (
            json!({ "headroom_percent": 100 }),
            "headroom_percent",
            "100",
        ),
        (json!({ "reopen_at_percent": 0 }), "reopen_at_percent", "0"),
        (
            json!({ "reopen_at_percent": 150 }),
            "reopen_at_percent",
            "150",
        ),
        // A percent is a whole number: one with a fraction is refused.
        (
            json!({ "headroom_percent": 7.2 }),
            "headroom_percent",
            "7.2",
        ),
        (
            json!({ "headroom_percent": 99.5 }),
            "headroom_percent",
            "99.5",
        ),
        (
            json!({ "reopen_at_percent": 89.6 }),
            "reopen_at_percent",
            "89.6",
        ),
        (
            json!({ "reopen_at_percent": 0.5 }),
            "reopen_at_percent",
            "0.5",
        ),
    ];
    for (changed, field, value) in outside {
        let path = format!("admissions.held.load_limits.single[0].{field}");
        let document = listing(load_limit(changed.clone()));
        assert_eq!(refused_field(&document), bad(&path, value), "{changed}");
    }
    let under = listing(load_limit(counted(1.0, json!({ "load.queued": -1.0 }))));
    let told = refusal(&under).to_string();
    let why = "each metric adds to a load limit's use, and none takes from it";
    assert!(told.contains(why), "{told}");
    let wide = refusal(&listing(load_limit(json!({ "limit": 1e308 })))).to_string();
    assert!(wide.contains("from 1e-12 to 1e12"), "{wide}");
    let at_the_edge = [
        counted(1.0, json!({ "load.queued": 1e15 })),
        counted(1.0, json!({ "sent.tokens": 0.001 })),
        json!({ "limit": 0.001 }),
        json!({ "limit": 1e12 }),
        json!({ "limit": 1e-12 }),
        json!({ "limit": "load.max_running" }),
        json!({ "limit": "load.max_running", "headroom_percent": 20 }),
        json!({ "headroom_percent": 0 }),
        json!({ "headroom_percent": 99 }),
        json!({ "reopen_at_percent": 100 }),
        json!({ "reopen_at_percent": 1 }),
    ];
    for changed in at_the_edge {
        let document = listing(load_limit(changed.clone()));
        assert!(document.validate().is_ok(), "{changed}");
    }
    for named in ["load.queued", "sent.requests", "queued"] {
        let document = listing(load_limit(json!({ "limit": named })));
        let Err(told) = document.validate() else {
            panic!("a limit of {named} is refused");
        };
        let said = told.to_string();
        assert!(
            said.contains("signal.<name>") && said.contains("load.max_running"),
            "{said}"
        );
    }
    for (changed, said) in [
        (
            json!({ "headroom_percent": 7.2 }),
            "a whole number from 0 to 99",
        ),
        (
            json!({ "reopen_at_percent": 89.6 }),
            "a whole number from 1 to 100",
        ),
    ] {
        let document = listing(load_limit(changed.clone()));
        let Err(told) = document.validate() else {
            panic!("a fraction is refused: {changed}");
        };
        assert!(told.to_string().contains(said), "{changed}: {told}");
    }
    let no_role = listing(under_role("left", least()));
    let told = bad("admissions.held.load_limits", "left");
    assert_eq!(refused_field(&no_role), told);
    let mut none_listed = least();
    none_listed["load_limits"]["decode"] = json!([]);
    let told = bad("admissions.held.load_limits.decode", "[]");
    assert_eq!(refused_field(&listing(none_listed)), told);
    // The limit left out is read as the key with nothing under it: the
    // document parses, and the validator tells the word.
    let mut lacking = least();
    let limit = lacking["load_limits"]["single"][0].as_object_mut();
    limit.expect("an object of fields").remove("limit");
    let told = bad("admissions.held.load_limits.single[0].limit", "unset");
    assert_eq!(refused_field(&listing(lacking)), told);
    // No load limit counts the engine's own sends.
    let uncounted = listing(load_limit(
        json!({ "metrics": [{ "name": "load.queued" }] }),
    ));
    let told = bad("admissions.held.load_limits", "no `sent.` metric");
    assert_eq!(refused_field(&uncounted), told);
}

/// The list form is refused by words that name the map by role; each old
/// word by its path, with the word written now.
#[test]
fn a_load_limit_in_the_old_words_is_told_what_to_write() {
    let listed = admission(json!({ "load_limits": [least()["load_limits"]["single"][0]] }));
    let told = serde_json::from_value::<Admission>(listed)
        .expect_err("a list")
        .to_string();
    assert_eq!(told, LOAD_LIMITS_LISTED, "{told}");
    for (word, value, now) in [
        ("pool", json!("decode"), "`load_limits.<role>`"),
        ("used", json!({ "sent.requests": 1 }), "`metrics`"),
        ("capacity", json!(4), "`limit`"),
        ("capacity_per_worker", json!(4), "`limit`"),
        ("headroom", json!(0.1), "`headroom_percent`"),
        ("reopen", json!(0.9), "`reopen_at_percent`"),
    ] {
        let document = listing(load_limit(json!({ word: value })));
        let path = format!("admissions.held.load_limits.single[0].{word}");
        let SpecError::BadField {
            path: at, reason, ..
        } = refusal(&document)
        else {
            panic!("{word}: no refusal of a field");
        };
        assert_eq!(at, path, "{word}");
        assert!(reason.contains(now), "{word}: {reason}");
    }
    let nameless = load_limit(json!({ "metrics": [{ "multiplier": 2.0 }] }));
    assert!(serde_json::from_value::<Admission>(nameless).is_err());
}

/// The engine keeps its rules in this order, and a load limit's use states its place in it.
#[test]
fn the_load_limits_are_listed_by_role_in_one_order() {
    let of = |limit: f64| json!({ "limit": limit, "metrics": [{ "name": "sent.requests" }] });
    let written = json!({ "load_limits": {
        "encode": [of(1.0)],
        "decode": [of(2.0), of(3.0)],
        "single": [of(4.0)],
    }});
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    let listed = admission.load_limits_listed();
    let listed: Vec<(&str, usize)> = listed.map(|(role, index, _)| (role, index)).collect();
    let in_order = [("single", 0), ("decode", 0), ("decode", 1), ("encode", 0)];
    assert_eq!(listed, in_order);
}

fn reports_only() -> Value {
    json!({ "load_limits": { "single": [{ "limit": 3, "metrics": [{ "name": "load.queued" }] }] } })
}

#[test]
fn a_report_only_admission_needs_no_scheduler() {
    let document = holding(reports_only());
    assert!(taken_where_built(&document, &StageRegistry::builtin()));
}

#[test]
fn six_role_limits_fit_and_a_seventh_is_refused() {
    let two = vec![reports_only()["load_limits"]["single"][0].clone(); 2];
    let mut limits = json!({ "encode": two, "prefill": two, "decode": two });
    let binding = json!({
        "plan": "epd", "profile": { "encode": "p", "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let epd = |limits: &Value| {
        document(
            json!({ "held": { "load_limits": limits } }),
            json!([binding]),
        )
    };
    assert!(taken_where_built(&epd(&limits), &StageRegistry::builtin()));
    limits["encode"] = json!([two[0], two[1], two[0]]);
    let told = bad("admissions.held.load_limits", "7 load limits");
    assert_eq!(refused_field(&epd(&limits)), told);
}

#[test]
fn a_report_limit_without_an_age_names_the_missing_age() {
    let mut document = holding(reports_only());
    document.view.max_report_age_ms = None;
    let missing = bad("view.max_report_age_ms", "unset");
    assert_eq!(refused_field(&document), missing);
    document.view.max_report_age_ms = Some(1);
    assert!(taken_where_built(&document, &StageRegistry::builtin()));
}

#[test]
fn a_load_limit_that_reads_a_report_needs_its_age_limit() {
    let under = |signals: Value, admissions: Value| -> PolicySpec {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "signals": signals,
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": admissions
        });
        serde_json::from_value(written).expect("a well-formed document")
    };
    let metrics = |read: &str| json!([{ "name": read }, { "name": "sent.requests" }]);
    let reads_load = load_limit(json!({ "metrics": metrics("load.queued") }));
    let no_limit = under(json!({}), json!({ "held": reads_load.clone() }));
    assert_eq!(
        refused_field(&no_limit),
        bad("view.max_report_age_ms", "unset")
    );
    assert!(listing(reads_load).validate().is_ok());
    let aged = json!({ "room": { "unit": "tokens", "max_age_ms": 4000 } });
    let ageless = json!({ "room": { "unit": "tokens" } });
    let reads = [
        json!({ "metrics": metrics("signal.room") }),
        json!({ "limit": "signal.room" }),
    ];
    for read in reads {
        let admissions = json!({ "held": load_limit(read.clone()) });
        let no_limit = under(ageless.clone(), admissions.clone());
        let told = bad("signals.room.max_age_ms", "unset");
        assert_eq!(refused_field(&no_limit), told, "{read}");
        assert!(under(aged.clone(), admissions).validate().is_ok(), "{read}");
    }
    // A stale report closes nothing here: a worker's registration states its window too.
    let by_window = load_limit(json!({ "limit": "load.max_running" }));
    let no_age = under(json!({}), json!({ "held": by_window }));
    assert!(no_age.validate().is_ok());
}

/// An empty list of limits holds no limit: it reads as the key left out,
/// and so does the key with nothing under it, down to the document's bytes
/// and its digest.
#[test]
fn an_empty_list_of_limits_reads_as_left_out() {
    let plain = listing(least());
    let digest = plain.digest().expect("a digest").to_string();
    let bytes = serde_json::to_string(&plain).expect("JSON");
    for written in [json!([]), Value::Null] {
        let empty = listing(admission(json!({ "rate_limits": written })));
        assert!(empty.validate().is_ok(), "{written}");
        assert!(empty.admissions["held"].rate_limits.is_empty(), "{written}");
        assert_eq!(empty.digest().expect("a digest").to_string(), digest);
        assert_eq!(serde_json::to_string(&empty).expect("JSON"), bytes);
    }
}

/// An admission states load limits, rate limits or both. With no load limit
/// the hold's rules fall away: it states no scheduler, and no load limit
/// names a `sent.` metric. An admission that no binding names may state
/// neither, and one that a binding names with neither is refused by its
/// name.
#[test]
fn an_admission_states_load_limits_rate_limits_or_both() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    for written in [
        json!({ "rate_limits": limits }),
        admission(json!({ "rate_limits": limits })),
        json!({ "share": 0.5, "rate_limits": limits }),
        json!({}),
    ] {
        assert!(listing(written.clone()).validate().is_ok(), "{written}");
    }
    let bare = holding(json!({}));
    let told = bad(
        "admissions.held",
        "on, with no load limit and no rate limit",
    );
    assert_eq!(refused_field(&bare), told);
    // The share is held to its range with no load limit too.
    let none = listing(json!({ "share": 1.5, "rate_limits": [{ "requests_per_minute": 1 }] }));
    assert_eq!(refused_field(&none), bad("admissions.held.share", "1.5"));
}

#[test]
fn a_limit_on_sends_and_a_scheduler_come_together() {
    let alone = |scheduler: Value| {
        listing(json!({
            "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }],
            "scheduler": scheduler
        }))
    };
    let path = "admissions.held.scheduler";
    for scheduler in [
        least()["scheduler"].clone(),
        json!({ "mode": "enforce" }),
        json!({ "mode": "count-only" }),
        json!({}),
    ] {
        let refused = refusal(&alone(scheduler.clone()));
        assert_eq!(refused.field_path(), path, "{scheduler}");
        let words = refused.to_string();
        assert!(words.contains("the admission states none"), "{words}");
    }
    // An admission with no limit either is held to the same word.
    let empty = listing(json!({ "scheduler": least()["scheduler"] }));
    assert_eq!(refusal(&empty).field_path(), path);
    // The key with nothing under it reads as the key left out.
    assert!(alone(Value::Null).validate().is_ok());
    // A load limit with no scheduler.
    let mut bare = least();
    let fields = bare.as_object_mut().expect("an object of fields");
    fields.remove("scheduler");
    let bare = listing(bare);
    assert_eq!(refused_field(&bare), bad(path, "unset"));
    let words = refusal(&bare).to_string();
    let states = "an admission with a `sent.` metric states one";
    assert!(words.contains(states), "{words}");
}

/// A word that left the layout is refused first, by its old path, with the
/// value as the document writes it, in a sentence that names the word's
/// new place: at its old default too, and ahead of every word of the new
/// layout. Among several the first of the layout's old order is told. A
/// print of such a document keeps the word, so a copy that is printed and
/// read again is refused as the document is.
#[test]
fn each_word_that_left_the_layout_is_refused_by_its_old_path() {
    let left = [
        (
            json!({ "mode": "count-only" }),
            "mode",
            "count-only",
            "`scheduler.mode`",
        ),
        (
            json!({ "priority": { "max": -1 } }),
            "priority",
            "{ max: -1 }",
            "`scheduler.queues[N].priority`",
        ),
        (
            json!({ "queue_size": 8 }),
            "queue_size",
            "8",
            "`scheduler.size`",
        ),
        (
            json!({ "queue_timeout_ms": 1000 }),
            "queue_timeout_ms",
            "1000",
            "`timeout_ms`",
        ),
        (
            json!({ "retry_after_s": { "min": 1 } }),
            "retry_after_s",
            "{ min: 1 }",
            "`scheduler.retry_after_s`",
        ),
        (
            json!({ "bands": [{ "priority": { "max": -1 } }] }),
            "bands",
            "1 entry",
            "`scheduler.queues`",
        ),
    ];
    for (written, word, value, place) in left {
        let path = format!("admissions.held.{word}");
        // Beside the new layout's words, and in an admission that writes
        // the old word alone: the old word is told, never an unset one.
        for document in [
            listing(admission(written.clone())),
            listing(written.clone()),
        ] {
            assert_eq!(refused_field(&document), bad(&path, value), "{written}");
            let words = refusal(&document).to_string();
            assert!(words.contains(place), "{words}");
            // A print of the document keeps the word, as its text: a copy
            // that is printed and read again is refused as the document is.
            let printed = serde_json::to_string(&document).expect("JSON");
            let copy: PolicySpec = serde_json::from_str(&printed).expect("a well-formed copy");
            assert_eq!(refused_field(&copy), bad(&path, value), "{printed}");
        }
    }
    // The first of several, in the order the old layout listed them.
    let several = admission(json!({ "bands": [], "queue_size": 8 }));
    let told = bad("admissions.held.queue_size", "8");
    assert_eq!(refused_field(&listing(several)), told);
    // An old word inside a queue is a word no queue has: the reader
    // refuses it as any unknown one.
    let inside = queued(json!({ "queue_size": 8 }));
    assert!(serde_json::from_value::<Admission>(inside).is_err());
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
