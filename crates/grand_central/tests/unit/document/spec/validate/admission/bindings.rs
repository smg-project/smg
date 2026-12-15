//! What an admission is to the bindings, plans and profiles that name it: the order it keeps,
//! the labels it states and the roles it reads.

use serde_json::json;

use super::*;

/// An admission with no load limit keeps no order: two of them stand among the
/// bindings of one model and one plan, and one stands beside a hold. The
/// profiles of its bindings may keep two tallies of sends. An admission
/// with a load limit and a rate limit keeps its order, as any hold does.
#[test]
fn an_admission_with_no_load_limit_keeps_no_order() {
    let limit = json!({ "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }] });
    let limited = admission(json!({ "rate_limits": limit["rate_limits"] }));
    let listed = json!({ "first": limit, "second": limit, "held": least(), "both": limited });
    let bound = |matcher: Value, admission: &str| json!({ "match": matcher, "profile": "p", "admission": admission });
    let small = |admission: &str| {
        let matcher = json!({ "model": "m", "prompt_tokens": { "max": 100 } });
        bound(matcher, admission)
    };
    let rest = |admission: &str| bound(json!({ "model": "m" }), admission);
    // Each admission is on, since a binding names it.
    let host = StageRegistry::builtin();
    for (earlier, later) in [("first", "second"), ("held", "second"), ("first", "both")] {
        let two = document(listed.clone(), json!([small(earlier), rest(later)]));
        assert!(taken_where_built(&two, &host), "{earlier} and {later}");
    }
    let holds = document(listed, json!([small("held"), rest("both")]));
    let apart = SpecError::NotAlikeInBuild {
        path: "bindings[1].admission".to_owned(),
        what: SECOND_ADMISSION,
        other: 0,
    };
    refused_where_built(&holds, &host, &apart);
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "p": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": 2000 },
            "q": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": 3000 }
        },
        "admissions": { "first": limit },
        "bindings": [
            {
                "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                "profile": "p",
                "admission": "first"
            },
            { "match": { "model": "m" }, "profile": "q", "admission": "first" }
        ]
    });
    let tallies: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    assert!(taken_where_built(&tallies, &StageRegistry::builtin()));
}

/// One admission with no load limit can span bindings with different worker labels.
#[cfg(feature = "in-process")]
#[test]
fn the_bindings_of_an_admission_with_no_load_limit_state_other_labels() {
    let catalog = StageRegistry::builtin().holding_labels();
    let limit = json!({ "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }] });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "view": { "labels": ["tier", "zone"] },
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": { "first": limit },
        "bindings": [
            {
                "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                "labels": ["tier"],
                "profile": "p",
                "admission": "first"
            },
            { "match": { "model": "m" }, "labels": ["zone"], "profile": "p", "admission": "first" }
        ]
    });
    let labelled: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    assert!(labelled.validate_in(&catalog, &[]).is_ok());
}

/// A document lists at most sixteen admissions. Their names follow the rules for
/// signal names. Each binding can name a listed admission.
#[test]
fn the_section_lists_sixteen_admissions_each_named_as_a_signal() {
    let listed = |count: usize| {
        let admissions = (0..count).map(|n| (format!("a{n}"), least()));
        let admissions: serde_json::Map<String, Value> = admissions.collect();
        document(Value::Object(admissions), json!([{ "profile": "p" }]))
    };
    assert!(listed(MAX_ADMISSIONS).validate().is_ok());
    assert_eq!(
        refusal(&listed(MAX_ADMISSIONS + 1)),
        SpecError::TooManyListed {
            path: "admissions",
            count: 17,
            max: 16,
        }
    );
    for name in ["Held", "1st", "a-b", ""] {
        let mut admissions = serde_json::Map::new();
        admissions.insert(name.to_owned(), least());
        let misnamed = document(Value::Object(admissions), json!([{ "profile": "p" }]));
        assert_eq!(refused_field(&misnamed), bad("admissions", name), "{name}");
    }
    let named = holding(least());
    assert_eq!(named.bindings[0].admission.as_deref(), Some("held"));
    assert!(taken_where_built(&named, &StageRegistry::builtin()));
    for name in ["other", ""] {
        let mut unlisted = named.clone();
        unlisted.bindings[0].admission = Some(name.to_owned());
        let told = bad("bindings[0].admission", &format!("{name:?}"));
        assert_eq!(refused_field(&unlisted), told, "{name}");
    }
    let binding = r#"{"profile":"p","admission":5}"#;
    let unread = serde_json::from_str::<BindingSpec>(binding).expect_err("a name is required");
    assert!(unread.to_string().contains("expected a string"), "{unread}");
}

#[test]
fn a_load_limit_reads_a_role_of_each_plan_that_names_its_admission() {
    let pair = json!({
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let single = json!({ "profile": "p", "admission": "held" });
    let two_sides = admission(json!({ "load_limits": {
        "prefill": [{ "limit": 200_000.0, "metrics": [{ "name": "sent.tokens" }] }],
        "decode": [{ "limit": 750.0, "metrics": [{ "name": "load.active_kv_permille" }] }],
    }}));
    let of_a_pair = document(json!({ "held": two_sides.clone() }), json!([pair.clone()]));
    assert!(taken_where_built(&of_a_pair, &StageRegistry::builtin()));
    let lacks = document(json!({ "held": two_sides }), json!([single]));
    let told = "\"held\", whose load_limits.decode reads the decode workers";
    assert_eq!(refused_field(&lacks), bad("bindings[0].admission", told));
    let unnamed = document(json!({ "held": least() }), json!([pair]));
    let told = "\"held\", whose load_limits.single reads the single workers";
    assert_eq!(refused_field(&unnamed), bad("bindings[0].admission", told));
}

/// The bindings of one plan that take requests of one model name one
/// admission among them: each names it, or names none. Two names are
/// refused at the later binding, with the earlier binding's position.
#[test]
fn the_bindings_of_one_plan_name_one_admission_among_them() {
    let two = json!({ "first": least(), "second": least() });
    let bound = |matcher: Value, admission: Value| json!({ "match": matcher, "profile": "p", "admission": admission });
    let small = bound(
        json!({ "model": "m", "prompt_tokens": { "max": 100 } }),
        json!("first"),
    );
    let rest = |admission: Value| bound(json!({ "model": "m" }), admission);
    let apart = SpecError::NotAlikeInBuild {
        path: "bindings[1].admission".to_owned(),
        what: SECOND_ADMISSION,
        other: 0,
    };
    // Each admission is on, since a binding names it, and the stock
    // catalog takes each: what two bindings state apart is told.
    let host = StageRegistry::builtin();
    let both = document(two.clone(), json!([small.clone(), rest(json!("second"))]));
    refused_where_built(&both, &host, &apart);
    let one = document(two.clone(), json!([small.clone(), rest(json!("first"))]));
    assert!(taken_where_built(&one, &StageRegistry::builtin()));
    let none = document(two.clone(), json!([small, rest(Value::Null)]));
    assert!(taken_where_built(&none, &StageRegistry::builtin()));
    // The binding of `m` asks nothing: the one of every model takes no
    // request of `m`.
    let own = bound(json!({ "model": "m" }), json!("first"));
    let any = bound(json!({ "model": "*" }), json!("second"));
    let apart_by_model = document(two, json!([own, any]));
    assert!(taken_where_built(
        &apart_by_model,
        &StageRegistry::builtin()
    ));
}

/// One model with a pair binding and a single binding: each names its own
/// admission, or the single one names none. The rule of one admission is
/// over the bindings of one plan.
#[test]
fn a_pair_binding_and_a_single_binding_of_one_model_each_name_their_own() {
    let admissions = json!({
        "pairs": admission(json!({ "load_limits": {
            "prefill": [{ "limit": 200_000.0, "metrics": [{ "name": "sent.tokens" }] }],
        }})),
        "singles": least()
    });
    let pair = json!({
        "match": { "model": "m" },
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "pairs"
    });
    for own in [json!("singles"), Value::Null] {
        let single = json!({ "match": { "model": "m" }, "profile": "p", "admission": own });
        let document = document(admissions.clone(), json!([pair.clone(), single]));
        assert!(
            taken_where_built(&document, &StageRegistry::builtin()),
            "{own}"
        );
    }
}

/// The bindings of one admission that take requests of one model keep one
/// tally of sends on each side: profiles that state another `sent_ttl_ms`
/// are refused at the later binding.
#[test]
fn the_profiles_of_one_admission_keep_one_tally_a_side() {
    let under = |later_ttl: Value| -> PolicySpec {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "p": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": 2000 },
                "q": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": later_ttl }
            },
            "admissions": { "held": least() },
            "bindings": [
                {
                    "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                    "profile": "p",
                    "admission": "held"
                },
                { "match": { "model": "m" }, "profile": "q", "admission": "held" }
            ]
        });
        serde_json::from_value(written).expect("a well-formed document")
    };
    let host = StageRegistry::builtin();
    assert!(taken_where_built(&under(json!(2000)), &host));
    // The admission is on, since a binding names it, and the engine over
    // worker lists keeps one count of sends a side for it: a second one is
    // told at the later binding. A build without that engine runs no
    // admission, and says that first.
    let refused = under(json!(3000)).validate_in(&host, &[]);
    let refused = refused.expect_err("a refused document");
    if cfg!(feature = "in-process") {
        assert_eq!(refused.field_path(), "bindings[1].admission");
        assert!(refused.to_string().contains("`sent_ttl_ms`"), "{refused}");
    } else {
        assert!(matches!(refused, SpecError::NotInBuild { .. }), "{refused}");
    }
}

/// Two bindings of a plan of several sides that take requests of one
/// model may list other labels: each of a pair's decisions holds its
/// sides to the labels of its request's own binding, and an encode
/// request's holds its three lists to them. Beside an admission that is
/// on they may not: the bindings of one admission read the same workers,
/// under either plan as under one profile, and the later one is refused
/// at its `admission`.
#[cfg(feature = "in-process")]
#[test]
fn the_pair_bindings_of_one_admission_state_the_same_labels() {
    let catalog = StageRegistry::builtin().holding_labels();
    let under = |plan: &str, admission: Option<&str>, later: &str| -> PolicySpec {
        let pair = |matcher: Value, label: &str| {
            let mut binding = json!({
                "match": matcher,
                "labels": [label],
                "plan": plan,
                "profile": { "prefill": "p", "decode": "d" }
            });
            if plan == "epd" {
                binding["profile"]["encode"] = json!("p");
            }
            if let Some(name) = admission {
                binding["admission"] = json!(name);
            }
            binding
        };
        let sized = json!({ "model": "m", "prompt_tokens": { "max": 100 } });
        let rest = json!({ "model": "m" });
        // A pair's admission reads a role of its plan: the prefills here.
        let admissions = match admission {
            Some(name) => json!({ name: under_role("prefill", least()) }),
            None => json!({}),
        };
        let mut written = document(admissions, json!([pair(sized, "tier"), pair(rest, later)]));
        written.view.labels = vec!["tier".to_owned(), "zone".to_owned()];
        written
    };
    let refused = |document: PolicySpec| document.validate_in(&catalog, &[]).err();
    for plan in ["pd-pair", "epd"] {
        assert_eq!(refused(under(plan, None, "zone")), None, "{plan}");
        assert_eq!(refused(under(plan, Some("held"), "tier")), None, "{plan}");
        let other = refused(under(plan, Some("held"), "zone"));
        let labels = SpecError::NotAlikeInBuild {
            path: "bindings[1].admission".to_owned(),
            what: OTHER_LABELS,
            other: 0,
        };
        assert_eq!(other, Some(labels), "{plan}");
    }
}

/// The bindings of one admission that take requests of one model state
/// the same `labels`: they read the same workers. The labels are a
/// set, so the order they are listed in says nothing.
#[cfg(feature = "in-process")]
#[test]
fn the_bindings_of_one_admission_state_the_same_labels() {
    let catalog = StageRegistry::builtin().holding_labels();
    let under = |first: &[&str], later: &[&str]| -> PolicySpec {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": { "labels": ["tier", "zone"] },
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": { "held": least() },
            "bindings": [
                {
                    "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                    "labels": first,
                    "profile": "p",
                    "admission": "held"
                },
                { "match": { "model": "m" }, "labels": later, "profile": "p", "admission": "held" }
            ]
        });
        serde_json::from_value(written).expect("a well-formed document")
    };
    assert!(under(&["tier"], &["tier"])
        .validate_in(&catalog, &[])
        .is_ok());
    assert!(under(&["tier", "zone"], &["zone", "tier"])
        .validate_in(&catalog, &[])
        .is_ok());
    assert_eq!(
        under(&["tier"], &["zone"])
            .validate_in(&catalog, &[])
            .expect_err("refused"),
        SpecError::NotAlikeInBuild {
            path: "bindings[1].admission".to_owned(),
            what: OTHER_LABELS,
            other: 0,
        }
    );
}
