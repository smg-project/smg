use serde_json::json;

use super::*;
use crate::document::RefusalSpec;

const OF_LIMIT: &str = "admissions.held.rate_limits[0].refusal";

const OF_SCHEDULER: &str = "admissions.held.scheduler.refusal";

fn limited(refusal: Value) -> PolicySpec {
    let limit = json!({ "requests_per_minute": 600, "refusal": refusal });
    listing(json!({ "rate_limits": [limit] }))
}

fn queued_under(refusal: Value) -> PolicySpec {
    listing(scheduled(json!({ "refusal": refusal })))
}

#[test]
fn a_place_writes_its_block_and_is_written_back_as_written() {
    let block = json!({ "status": 529, "headers": { "x-busy": "queue", "x-team": "a b" } });
    let limit = limited(block.clone());
    assert!(limit.validate().is_ok());
    let stated = &limit.admissions["held"].rate_limits[0].refusal;
    assert_eq!(stated.status, Some(529));
    assert_eq!(stated.headers["x-busy"], "queue");
    assert_eq!(stated.status_or(RefusalSpec::RATE_LIMIT_STATUS), 529);
    let back = serde_json::to_value(&limit.admissions["held"]).expect("JSON");
    assert_eq!(back["rate_limits"][0]["refusal"], block);

    let scheduler = queued_under(block.clone());
    assert!(scheduler.validate().is_ok());
    let held = &scheduler.admissions["held"];
    let stated = &held.scheduler.as_ref().expect("a scheduler").refusal;
    assert_eq!(stated.status_or(RefusalSpec::SCHEDULER_STATUS), 529);
    let back = serde_json::to_value(held).expect("JSON");
    assert_eq!(back["scheduler"]["refusal"], block);

    for written in [
        json!({ "status": 400 }),
        json!({ "headers": { "x-busy": "1" } }),
    ] {
        assert!(limited(written.clone()).validate().is_ok(), "{written}");
        assert!(
            queued_under(written.clone()).validate().is_ok(),
            "{written}"
        );
    }

    let plain = listing(least());
    let scheduler = plain.admissions["held"].scheduler.as_ref();
    let unwritten = &scheduler.expect("a scheduler").refusal;
    assert_eq!(*unwritten, RefusalSpec::default());
    assert_eq!(unwritten.status_or(RefusalSpec::SCHEDULER_STATUS), 429);
    assert_eq!(unwritten.status_or(RefusalSpec::RATE_LIMIT_STATUS), 429);
    let empty = queued_under(json!({}));
    assert!(empty.validate().is_ok());
    let bytes = |document: &PolicySpec| serde_json::to_string(document).expect("JSON");
    assert_eq!(bytes(&empty), bytes(&plain));
    let digest = |document: &PolicySpec| document.digest().expect("a digest").to_string();
    assert_eq!(digest(&empty), digest(&plain));

    let unknown = json!({ "requests_per_minute": 1, "refusal": { "code": 429 } });
    let read = serde_json::from_value::<Admission>(json!({ "rate_limits": [unknown] }));
    assert!(read.is_err());
}

#[test]
fn a_status_is_held_from_400_to_599_at_its_path() {
    for status in [400, 429, 503, 599] {
        let written = json!({ "status": status });
        assert!(limited(written.clone()).validate().is_ok(), "{status}");
        assert!(queued_under(written).validate().is_ok(), "{status}");
    }
    for status in [0, 200, 399, 600, 65535] {
        let written = json!({ "status": status });
        let told = bad(&format!("{OF_LIMIT}.status"), &status.to_string());
        assert_eq!(refused_field(&limited(written.clone())), told, "{status}");
        let told = bad(&format!("{OF_SCHEDULER}.status"), &status.to_string());
        assert_eq!(refused_field(&queued_under(written)), told, "{status}");
    }
    for written in [json!(65536), json!(-1), json!("429"), json!(429.5)] {
        let limit = json!({ "requests_per_minute": 1, "refusal": { "status": written } });
        let read = serde_json::from_value::<Admission>(json!({ "rate_limits": [limit] }));
        assert!(read.is_err(), "{written}");
    }
}

#[test]
fn a_header_is_held_to_its_name_its_text_and_the_blocks_bounds() {
    let headers = |headers: Value| limited(json!({ "headers": headers }));
    let at = format!("{OF_LIMIT}.headers");
    let taken = json!({ "x-busy": "queue", "x-note": "", "x.a_b~1": "a b ~" });
    assert!(headers(taken).validate().is_ok());
    for name in ["X-Busy", "x busy", "x:busy", "", "x-b\u{e9}"] {
        let refused = refused_field(&headers(json!({ name: "1" })));
        assert_eq!(refused, bad(&at, name), "{name:?}");
    }
    assert_eq!(RefusalSpec::KEPT_HEADERS.len(), 11);
    for &name in RefusalSpec::KEPT_HEADERS {
        let refused = refused_field(&headers(json!({ name: "1" })));
        assert_eq!(refused, bad(&at, name), "{name}");
    }
    // A byte outside printable ASCII, then a space at either end: such a
    // field's value is malformed where the answer leaves over HTTP/2.
    for text in [
        "a\nb",
        "a\tb",
        "caf\u{e9}",
        "\u{7f}",
        " queue",
        "queue ",
        " ",
    ] {
        let refused = refused_field(&headers(json!({ "x-busy": text })));
        let told = bad(&format!("{at}.x-busy"), &format!("{text:?}"));
        assert_eq!(refused, told, "{text:?}");
    }
    let kept = queued_under(json!({ "headers": { "retry-after": "5" } }));
    let told = bad(&format!("{OF_SCHEDULER}.headers"), "retry-after");
    assert_eq!(refused_field(&kept), told);

    let many = |count: usize| {
        let named = (0..count).map(|at| (format!("x-{at}"), json!("1")));
        headers(Value::Object(named.collect()))
    };
    assert!(many(64).validate().is_ok());
    assert_eq!(refused_field(&many(65)), bad(&at, "65 headers"));
    let long = |bytes: usize| headers(json!({ "x-long": "a".repeat(bytes - "x-long".len()) }));
    assert!(long(8192).validate().is_ok());
    assert_eq!(refused_field(&long(8193)), bad(&at, "8193 bytes"));
}

/// A standard-library map would keep the last text of a repeated header name and say nothing.
#[test]
fn a_header_written_twice_is_refused_where_the_document_is_read() {
    let twice = r#"{ "status": 429, "headers": { "x-busy": "a", "x-busy": "b" } }"#;
    assert!(serde_json::from_str::<RefusalSpec>(twice).is_err());
    let twice = "status: 429\nheaders:\n  x-busy: a\n  x-busy: b\n";
    assert!(serde_yaml::from_str::<RefusalSpec>(twice).is_err());
    let once = r#"{ "headers": { "x-busy": "a", "x-team": "b" } }"#;
    let read = serde_json::from_str::<RefusalSpec>(once).expect("each name once");
    assert_eq!(read.headers.len(), 2);
}

#[test]
fn the_limits_in_enforce_of_one_admission_answer_alike_by_amount() {
    let limits = |limits: Value| listing(json!({ "rate_limits": limits }));
    let enforce = |mut limit: Value| {
        limit["mode"] = json!("enforce");
        limit
    };
    let busy = json!({ "status": 529 });
    let alike = limits(json!([
        enforce(json!({ "requests_per_minute": 600, "refusal": busy })),
        enforce(json!({ "by": "admission", "requests_per_minute": 6000, "refusal": busy })),
    ]));
    assert!(alike.validate().is_ok());
    let own = limits(json!([
        enforce(json!({ "requests_per_minute": 600, "refusal": { "status": 429 } })),
        enforce(json!({ "by": "admission", "requests_per_minute": 6000 })),
    ]));
    assert!(own.validate().is_ok());
    let apart = limits(json!([
        enforce(json!({ "requests_per_minute": 600, "refusal": busy })),
        enforce(json!({ "by": "admission", "tokens_per_minute": 6000 })),
    ]));
    assert!(apart.validate().is_ok());
    let counted = limits(json!([
        enforce(json!({ "requests_per_minute": 600, "refusal": busy })),
        { "by": "admission", "requests_per_minute": 6000 },
    ]));
    assert!(counted.validate().is_ok());

    let third = limits(json!([
        enforce(json!({ "requests_per_minute": 600, "tokens_per_minute": 1000 })),
        enforce(json!({ "by": "admission", "output_tokens_per_minute": 10, "refusal": busy })),
        enforce(json!({ "by": "admission", "tokens_per_minute": 6000, "refusal": busy })),
    ]));
    let told = "another answer than that of rate_limits[0], and both state tokens_per_minute";
    let at = "admissions.held.rate_limits[2].refusal";
    assert_eq!(refused_field(&third), bad(at, told));

    let headed = json!({ "headers": { "x-busy": "1" } });
    let second = limits(json!([
        enforce(json!({ "requests_per_minute": 600, "refusal": headed })),
        enforce(json!({ "by": "admission", "requests_per_minute": 6000 })),
    ]));
    let told = "another answer than that of rate_limits[0], and both state requests_per_minute";
    let at = "admissions.held.rate_limits[1].refusal";
    assert_eq!(refused_field(&second), bad(at, told));
}

#[cfg(feature = "in-process")]
#[test]
fn a_written_block_of_an_admission_that_is_on_asks_its_hosts_word() {
    let silent = || {
        StageRegistry::builtin()
            .holding_requests()
            .stating_tenants()
    };
    let answers = silent().answering_refusal_blocks();
    let lacks = |path: &str| SpecError::NotInBuild {
        path: path.to_owned(),
        what: BLOCK_WITH_NO_ANSWER,
    };
    let busy = json!({ "status": 529 });
    let limit = json!({ "requests_per_minute": 600, "refusal": busy });
    let by_limit = holding(admission(json!({ "rate_limits": [limit] })));
    let by_scheduler = holding(scheduled(json!({ "refusal": busy })));
    let mut by_both = by_limit.clone();
    let held = by_both.admissions.get_mut("held").expect("the admission");
    held.scheduler = by_scheduler.admissions["held"].scheduler.clone();

    let of_limit = lacks("admissions.held.rate_limits[0].refusal");
    refused_where_built(&by_limit, &silent(), &of_limit);
    refused_where_built(&by_both, &silent(), &of_limit);
    let of_scheduler = lacks("admissions.held.scheduler.refusal");
    refused_where_built(&by_scheduler, &silent(), &of_scheduler);
    for document in [&by_limit, &by_scheduler, &by_both] {
        assert!(taken_where_built(document, &answers));
    }
    let second = json!([{ "requests_per_minute": 600 }, {
        "by": "admission", "tokens_per_minute": 6000, "refusal": busy,
    }]);
    let second = holding(admission(json!({ "rate_limits": second })));
    let told = lacks("admissions.held.rate_limits[1].refusal");
    refused_where_built(&second, &silent(), &told);

    assert!(limited(busy.clone()).validate_in(&silent(), &[]).is_ok());
    assert!(queued_under(busy).validate_in(&silent(), &[]).is_ok());
    assert!(taken_where_built(&holding(least()), &silent()));
}

#[test]
fn has_capacity_refusal_validates_bounds_agreement_and_host_support() {
    assert_eq!(
        RefusalSpec::default().status_or(RefusalSpec::OVERLOAD_STATUS),
        503
    );
    let doc = |profiles: Value, bindings: Value| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "profiles": profiles,
            "bindings": bindings,
        }))
        .expect("a policy spec")
    };
    let cap = |refusal: Value| {
        json!({
            "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true, "refusal": refusal } }],
            "pick": "round-robin"
        })
    };
    let unbound = doc(
        json!({
            "p": { "pick": "round-robin" },
            "unused": cap(json!({ "status": 529, "headers": { "x-busy": "workers" } })),
        }),
        json!([{ "profile": "p" }]),
    );
    assert!(unbound.validate().is_ok());

    let conflict = doc(
        json!({
            "p": {
                "filter": [
                    { "has-capacity": { "refusal": { "status": 529 } } },
                    { "has-capacity": { "refusal": { "status": 502 } } },
                ],
                "pick": "round-robin"
            }
        }),
        json!([]),
    );
    let expected = bad(
        "profiles.p.filter[1].has-capacity.refusal",
        "another answer than that of filter[0]",
    );
    assert_eq!(refused_field(&conflict), expected);

    let agrees = doc(
        json!({
            "p": { "pick": "round-robin" },
            "unused": {
                "filter": [
                    { "has-capacity": { "refusal": { "status": 529 } } },
                    { "has-capacity": { "refuse_when_all_overloaded": true } },
                    { "has-capacity": { "refusal": { "status": 529 } } },
                ],
                "pick": "round-robin"
            }
        }),
        json!([{ "profile": "p" }]),
    );
    assert!(agrees.validate().is_ok());

    let lacks = |path: &str| SpecError::NotInBuild {
        path: path.to_owned(),
        what: BLOCK_WITH_NO_ANSWER,
    };
    let silent = StageRegistry::builtin();
    let bound = doc(
        json!({ "p": cap(json!({ "status": 529 })) }),
        json!([{ "profile": "p" }]),
    );
    let bindingless = doc(json!({ "p": cap(json!({ "status": 529 })) }), json!([]));
    assert_eq!(
        bound.validate_in(&silent, &[]).expect_err("refused"),
        lacks("profiles.p.filter[1].has-capacity.refusal")
    );
    assert_eq!(
        bindingless.validate_in(&silent, &[]).expect_err("refused"),
        lacks("profiles.p.filter[1].has-capacity.refusal")
    );
    #[cfg(feature = "in-process")]
    {
        let naming = StageRegistry::builtin().naming_profiles();
        let via_override = doc(
            json!({
                "p": { "pick": "round-robin" },
                "alt": cap(json!({ "headers": { "x-busy": "1" } })),
            }),
            json!([{ "profile": "p", "override": "allowed" }]),
        );
        assert_eq!(
            via_override.validate_in(&naming, &[]).expect_err("refused"),
            lacks("profiles.alt.filter[1].has-capacity.refusal")
        );
        let answers = naming.answering_refusal_blocks();
        for spec in [&bound, &bindingless, &via_override] {
            assert!(spec.validate_in(&answers, &[]).is_ok());
        }
    }
}

#[test]
fn reached_profiles_covers_direct_shadow_canary_override_and_empty_bindings() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "direct": { "pick": "round-robin" },
            "shadowed": { "pick": "round-robin" },
            "canaried": { "pick": "round-robin" },
            "unused": { "pick": "round-robin" }
        },
        "bindings": [{
            "profile": "direct",
            "compare": "shadowed",
            "canary": { "profile": "canaried", "percent": 10 }
        }]
    }))
    .expect("spec parses");
    let reached = spec.reached_profiles();
    assert!(reached("direct"));
    assert!(reached("shadowed"));
    assert!(reached("canaried"));
    assert!(!reached("unused"));

    let empty: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "only": { "pick": "round-robin" } }
    }))
    .expect("spec parses");
    assert!(empty.reached_profiles()("only"));

    let with_override: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "direct": { "pick": "round-robin" },
            "alt": { "pick": "round-robin" }
        },
        "bindings": [{ "profile": "direct", "override": "allowed" }]
    }))
    .expect("spec parses");
    assert!(with_override.reached_profiles()("alt"));
}

#[test]
fn gateway_reserved_headers_match_named_and_prefixed_entries() {
    for reserved in [
        "x-request-id",
        "request-id",
        "traceparent",
        "tracestate",
        "x-smg-error-code",
        "X-SMG-Custom",
        "access-control-allow-origin",
    ] {
        assert!(RefusalSpec::is_gateway_reserved(reserved), "{reserved}");
    }
    for allowed in [
        "x-busy",
        "x-request-id-extra",
        "request-id-extra",
        "x-smg",
        "access-control",
    ] {
        assert!(!RefusalSpec::is_gateway_reserved(allowed), "{allowed}");
    }
}
