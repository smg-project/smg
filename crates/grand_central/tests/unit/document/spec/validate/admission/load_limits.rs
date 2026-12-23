use serde_json::json;

use super::*;

#[test]
fn each_field_of_a_load_limit_is_held_at_its_edge() {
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
            counted(1.0, json!({ "request.unknown": 1.0 })),
            "metrics[1].name",
            "request.unknown",
        ),
        (
            counted(1.0, json!({ "candidate.unread": 1.0 })),
            "metrics[1].name",
            "candidate.unread",
        ),
        (
            counted(1.0, json!({ "sent.in_flight": 1.0 })),
            "metrics[1].name",
            "sent.in_flight",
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
    let mut lacking = least();
    let limit = lacking["load_limits"]["single"][0].as_object_mut();
    limit.expect("an object of fields").remove("limit");
    let told = bad("admissions.held.load_limits.single[0].limit", "unset");
    assert_eq!(refused_field(&listing(lacking)), told);
    let uncounted = listing(load_limit(
        json!({ "metrics": [{ "name": "load.queued" }] }),
    ));
    let told = bad(
        "admissions.held.load_limits.single",
        "no `sent.` or `candidate.in_flight` metric",
    );
    assert_eq!(refused_field(&uncounted), told);
}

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
fn a_load_limit_needs_an_age_limit_only_where_it_reads_a_signal() {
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
    assert!(no_limit.validate().is_ok());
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
    let by_window = load_limit(json!({ "limit": "load.max_running" }));
    let no_age = under(json!({}), json!({ "held": by_window }));
    assert!(no_age.validate().is_ok());
}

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
    let none = listing(json!({ "share": 1.5, "rate_limits": [{ "requests_per_minute": 1 }] }));
    assert_eq!(refused_field(&none), bad("admissions.held.share", "1.5"));
}

#[test]
fn a_scheduler_needs_a_load_limit_and_a_sends_limit_stands_alone() {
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
    let empty = listing(json!({ "scheduler": least()["scheduler"] }));
    assert_eq!(refusal(&empty).field_path(), path);
    assert!(alone(Value::Null).validate().is_ok());
    let mut bare = least();
    let fields = bare.as_object_mut().expect("an object of fields");
    fields.remove("scheduler");
    assert!(listing(bare).validate().is_ok());
}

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
        for document in [
            listing(admission(written.clone())),
            listing(written.clone()),
        ] {
            assert_eq!(refused_field(&document), bad(&path, value), "{written}");
            let words = refusal(&document).to_string();
            assert!(words.contains(place), "{words}");
            let printed = serde_json::to_string(&document).expect("JSON");
            let copy: PolicySpec = serde_json::from_str(&printed).expect("a well-formed copy");
            assert_eq!(refused_field(&copy), bad(&path, value), "{printed}");
        }
    }
    let several = admission(json!({ "bands": [], "queue_size": 8 }));
    let told = bad("admissions.held.queue_size", "8");
    assert_eq!(refused_field(&listing(several)), told);
    let inside = queued(json!({ "queue_size": 8 }));
    assert!(serde_json::from_value::<Admission>(inside).is_err());
}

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

#[test]
fn sent_load_limits_validate_without_a_scheduler() {
    let single_sent = holding(json!({
        "load_limits": {
            "single": [{
                "limit": 4,
                "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }]
            }]
        }
    }));
    assert!(taken_where_built(&single_sent, &StageRegistry::builtin()));

    let single_tokens = holding(json!({
        "load_limits": {
            "single": [{ "limit": 4000, "metrics": [{ "name": "sent.tokens" }] }]
        }
    }));
    assert!(taken_where_built(&single_tokens, &StageRegistry::builtin()));

    let single_in_flight = holding(json!({
        "load_limits": {
            "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }]
        }
    }));
    let refused = single_in_flight
        .validate_in(&StageRegistry::builtin(), &[])
        .expect_err("host without worker load still refuses candidate.in_flight");
    assert_eq!(
        refused,
        SpecError::NotInBuild {
            path: "admissions.held.load_limits.single[0].metrics[0].name".to_owned(),
            what: IN_FLIGHT_WITHOUT_WORKER_LOAD,
        }
    );
    #[cfg(feature = "in-process")]
    {
        let counting = StageRegistry::builtin().counting_worker_load();
        assert!(single_in_flight.validate_in(&counting, &[]).is_ok());
    }

    let pair = json!({
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let pair_mixed = document(
        json!({
            "held": {
                "load_limits": {
                    "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 8, "metrics": [{ "name": "load.queued" }] }],
                }
            }
        }),
        json!([pair]),
    );
    assert!(taken_where_built(&pair_mixed, &StageRegistry::builtin()));

    #[cfg(feature = "in-process")]
    {
        let single_uncached = holding(json!({
            "load_limits": {
                "single": [{ "limit": 4096, "metrics": [{ "name": "sent.uncached_tokens" }] }]
            }
        }));
        assert!(single_uncached
            .validate_in(&StageRegistry::builtin(), &[])
            .is_ok());
    }
}

#[test]
fn a_scheduler_requires_a_send_metric_for_each_non_encode_role() {
    let missing = "no `sent.` or `candidate.in_flight` metric";
    let single_no_send = listing(load_limit(json!({
        "metrics": [{ "name": "load.queued" }]
    })));
    assert_eq!(
        refused_field(&single_no_send),
        bad("admissions.held.load_limits.single", missing)
    );

    let pair = json!({
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let decode_missing_send = document(
        json!({
            "held": admission(json!({
                "load_limits": {
                    "prefill": [{ "limit": 200_000.0, "metrics": [{ "name": "sent.tokens" }] }],
                    "decode": [{ "limit": 750.0, "metrics": [{ "name": "load.active_kv_permille" }] }],
                }
            }))
        }),
        json!([pair.clone()]),
    );
    assert_eq!(
        refused_field(&decode_missing_send),
        bad("admissions.held.load_limits.decode", missing)
    );
    let words = refusal(&decode_missing_send).to_string();
    assert!(
        words.contains(
            "is not valid with a scheduler: a `single`, `prefill` or `decode` role needs a `sent.` metric or `candidate.in_flight`"
        ),
        "{words}"
    );

    let prefill_missing_send = document(
        json!({
            "held": admission(json!({
                "load_limits": {
                    "prefill": [{ "limit": 8.0, "metrics": [{ "name": "load.queued" }] }],
                    "decode": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }],
                }
            }))
        }),
        json!([pair.clone()]),
    );
    assert_eq!(
        refused_field(&prefill_missing_send),
        bad("admissions.held.load_limits.prefill", missing)
    );
    let words = refusal(&prefill_missing_send).to_string();
    assert!(
        words.contains(
            "is not valid with a scheduler: a `single`, `prefill` or `decode` role needs a `sent.` metric or `candidate.in_flight`"
        ),
        "{words}"
    );

    let both_have_send = document(
        json!({
            "held": admission(json!({
                "load_limits": {
                    "prefill": [{ "limit": 200_000.0, "metrics": [{ "name": "sent.tokens" }] }],
                    "decode": [
                        { "limit": 750.0, "metrics": [{ "name": "load.active_kv_permille" }] },
                        { "limit": 4.0, "metrics": [{ "name": "sent.requests" }] },
                    ],
                }
            }))
        }),
        json!([pair.clone()]),
    );
    assert!(taken_where_built(
        &both_have_send,
        &StageRegistry::builtin()
    ));

    #[cfg(feature = "in-process")]
    {
        let prefill_in_flight = document(
            json!({
                "held": admission(json!({
                    "load_limits": {
                        "prefill": [{ "limit": 2.0, "metrics": [{ "name": "candidate.in_flight" }] }],
                        "decode": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }],
                    }
                }))
            }),
            json!([pair]),
        );
        let counting = StageRegistry::builtin().counting_worker_load();
        assert!(prefill_in_flight.validate_in(&counting, &[]).is_ok());
    }

    let epd = json!({
        "plan": "epd",
        "profile": { "encode": "p", "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let epd_with_encode_report = document(
        json!({
            "held": admission(json!({
                "load_limits": {
                    "prefill": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }],
                    "encode": [{ "limit": 4.0, "metrics": [{ "name": "load.queued" }] }],
                }
            }))
        }),
        json!([epd.clone()]),
    );
    assert!(taken_where_built(
        &epd_with_encode_report,
        &StageRegistry::builtin()
    ));

    let encode_only = document(
        json!({
            "held": admission(json!({
                "load_limits": {
                    "encode": [{ "limit": 4.0, "metrics": [{ "name": "load.queued" }] }],
                }
            }))
        }),
        json!([epd]),
    );
    assert_eq!(
        refused_field(&encode_only),
        bad("admissions.held.load_limits", missing)
    );
    let words = refusal(&encode_only).to_string();
    assert!(
        words.contains(
            "a scheduler needs a load limit with a `sent.` metric, or `candidate.in_flight` on `single`, `prefill` or `decode`"
        ),
        "{words}"
    );
}

#[test]
fn request_token_metrics_validate_roles_worker_pairing_and_bounds() {
    let valid_cases = [
        json!({
            "single": [{
                "limit": 200_000.0,
                "metrics": [
                    { "name": "load.waiting_uncached_tokens" },
                    { "name": "sent.tokens" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        }),
        json!({
            "single": [{
                "limit": 1000.0,
                "metrics": [
                    { "name": "load.running", "multiplier": 100.0 },
                    { "name": "request.prompt_tokens" },
                    { "name": "request.max_output_tokens", "multiplier": 0.5 }
                ]
            }]
        }),
    ];
    for load_limits in valid_cases {
        let doc = holding(json!({ "load_limits": load_limits }));
        assert!(
            taken_where_built(&doc, &StageRegistry::builtin()),
            "{load_limits}"
        );
    }

    let mut with_signal = holding(json!({
        "load_limits": {
            "single": [{
                "limit": "signal.kv_cap",
                "metrics": [
                    { "name": "request.prompt_tokens" },
                    { "name": "request.max_output_tokens" }
                ]
            }]
        }
    }));
    with_signal.signals.insert(
        "kv_cap".to_owned(),
        serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 1000 })).expect("signal"),
    );
    assert!(taken_where_built(&with_signal, &StageRegistry::builtin()));

    let epd = json!({
        "plan": "epd",
        "profile": { "encode": "p", "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let epd_doc = document(
        json!({
            "held": {
                "load_limits": {
                    "prefill": [{
                        "limit": 1000.0,
                        "metrics": [{ "name": "load.running" }, { "name": "request.prompt_tokens" }]
                    }],
                    "decode": [{
                        "limit": 1000.0,
                        "metrics": [{ "name": "load.running" }, { "name": "request.max_output_tokens" }]
                    }],
                    "encode": [{
                        "limit": 1000.0,
                        "metrics": [{ "name": "load.queued" }, { "name": "request.prompt_tokens" }]
                    }]
                }
            }
        }),
        json!([epd]),
    );
    assert!(taken_where_built(&epd_doc, &StageRegistry::builtin()));

    for (load_limit_json, field, value) in [
        (
            json!({ "limit": 1000.0, "metrics": [{ "name": "request.prompt_tokens" }] }),
            "metrics",
            "request.prompt_tokens",
        ),
        (
            json!({ "limit": 1000.0, "metrics": [{ "name": "request.max_output_tokens" }] }),
            "metrics",
            "request.max_output_tokens",
        ),
        (
            json!({ "limit": "load.max_running", "metrics": [{ "name": "request.prompt_tokens" }] }),
            "metrics",
            "request.prompt_tokens",
        ),
        (
            json!({ "limit": 1000.0, "metrics": [{ "name": "load.running" }, { "name": "request.unknown" }] }),
            "metrics[1].name",
            "request.unknown",
        ),
        (
            json!({ "limit": 1000.0, "metrics": [{ "name": "load.running" }, { "name": "request.prompt_tokens" }, { "name": "request.prompt_tokens" }] }),
            "metrics[2].name",
            "request.prompt_tokens",
        ),
        (
            json!({ "limit": 1000.0, "metrics": [{ "name": "load.running" }, { "name": "request.max_output_tokens", "multiplier": 0.0 }] }),
            "metrics[1].multiplier",
            "0",
        ),
    ] {
        let doc = holding(json!({ "load_limits": { "single": [load_limit_json] } }));
        let path = format!("admissions.held.load_limits.single[0].{field}");
        assert_eq!(refused_field(&doc), bad(&path, value));
    }

    let scheduled_without_send = listing(load_limit(json!({
        "metrics": [
            { "name": "load.queued" },
            { "name": "request.prompt_tokens" }
        ]
    })));
    assert_eq!(
        refused_field(&scheduled_without_send),
        bad(
            "admissions.held.load_limits.single",
            "no `sent.` or `candidate.in_flight` metric"
        )
    );
}
