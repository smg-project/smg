use serde_json::json;

use super::*;

#[test]
fn a_load_limit_of_the_single_role_or_of_a_pairs_names_the_tokens_left_to_prefill() {
    let named = |role: &str, multiplier: f64| {
        let metrics = json!([{ "name": "sent.uncached_tokens", "multiplier": multiplier }]);
        under_role(role, load_limit(json!({ "metrics": metrics })))
    };
    let single = |role: &str, multiplier: f64| holding(named(role, multiplier));
    let binding = |plan: &str| {
        let mut binding = json!({
            "plan": plan,
            "profile": { "prefill": "p", "decode": "d" },
            "admission": "held"
        });
        if plan == "epd" {
            binding["profile"]["encode"] = json!("p");
        }
        binding
    };
    let bound =
        |role: &str, bindings: Value| document(json!({ "held": named(role, 1.0) }), bindings);
    let paired = |plan: &str, role: &str| bound(role, json!([binding(plan)]));
    let mixed = |plan: &str, role: &str| {
        let alone = json!({ "match": { "model": "solo" }, "profile": "p", "admission": "held" });
        bound(role, json!([alone, binding(plan)]))
    };
    let unknown = |role: &str| {
        let path = format!("admissions.held.load_limits.{role}[0].metrics[0].name");
        bad(&path, "sent.uncached_tokens")
    };
    for role in ["prefill", "decode", "encode"] {
        assert_eq!(refused_field(&single(role, 1.0)), unknown(role), "{role}");
    }
    for plan in ["pd-pair", "epd"] {
        for role in ["prefill", "decode"] {
            let refused = refused_field(&mixed(plan, role));
            assert_eq!(refused, unknown(role), "{plan}, {role}, mixed");
        }
        let refused = refused_field(&paired(plan, "encode"));
        assert_eq!(refused, unknown("encode"), "{plan}, encode");
    }
    let said = paired("epd", "encode").validate().expect_err("refused");
    let said = said.to_string();
    assert!(said.contains("a load limit of the `single` role"), "{said}");
    #[cfg(not(feature = "in-process"))]
    {
        assert_eq!(refused_field(&single("single", 1.0)), unknown("single"));
        for (plan, role) in [
            ("pd-pair", "prefill"),
            ("pd-pair", "decode"),
            ("epd", "prefill"),
            ("epd", "decode"),
        ] {
            let refused = refused_field(&paired(plan, role));
            assert_eq!(refused, unknown(role), "{plan}, {role}");
        }
    }
    #[cfg(feature = "in-process")]
    {
        let host = StageRegistry::builtin();
        let taken = single("single", 1.0).validate_in(&host, &[]);
        assert!(taken.is_ok(), "{:?}", taken.err());
        for role in ["prefill", "decode"] {
            for plan in ["pd-pair", "epd"] {
                let taken = paired(plan, role).validate_in(&host, &[]);
                assert!(taken.is_ok(), "{plan}, {role}: {:?}", taken.err());
            }
            let mut encode = binding("epd");
            encode["match"] = json!({ "model": "seen" });
            let both = bound(role, json!([encode, binding("pd-pair")]));
            let taken = both.validate_in(&host, &[]);
            assert!(taken.is_ok(), "{role}, both plans: {:?}", taken.err());
        }
        for plan in ["pd-pair", "epd"] {
            let written = json!({ "held": named("single", 1.0) });
            let (path, _) = refused_field(&document(written, json!([binding(plan)])));
            assert_eq!(path, "bindings[0].admission", "{plan}");
        }
        let path = "admissions.held.load_limits.single[0].metrics[0].multiplier";
        for (multiplier, written) in [(0.0, "0"), (-1.0, "-1")] {
            let document = single("single", multiplier);
            assert_eq!(refused_field(&document), bad(path, written));
        }
        let serves = StageRegistry::builtin().reading_no_share();
        let taken = single("single", 1.0).validate_in(&serves, &[]);
        assert!(taken.is_ok(), "under a host that reads no share");
        let refused_in = |document: PolicySpec, host: &StageRegistry| match document
            .validate_in(host, &[])
            .expect_err("a refused document")
        {
            SpecError::BadField { path, value, .. } => (path, value),
            other => (other.field_path(), other.to_string()),
        };
        for role in ["prefill", "decode", "encode"] {
            let refused = refused_in(single(role, 1.0), &serves);
            assert_eq!(
                refused,
                unknown(role),
                "{role} under a host that reads no share"
            );
        }
        #[cfg(feature = "controller")]
        {
            let frames = StageRegistry::builtin()
                .reading_no_share()
                .stating_places_by_frames();
            for (plan, role) in [
                ("pd-pair", "prefill"),
                ("pd-pair", "decode"),
                ("epd", "prefill"),
                ("epd", "decode"),
            ] {
                let taken = paired(plan, role).validate_in(&frames, &[]);
                assert!(
                    taken.is_ok(),
                    "{plan}, {role} under a host of frames: {:?}",
                    taken.err()
                );
            }
            for plan in ["pd-pair", "epd"] {
                let refused = refused_in(paired(plan, "encode"), &frames);
                assert_eq!(refused, unknown("encode"), "{plan}, encode under frames");
            }
        }
    }
}

#[test]
fn candidate_in_flight_is_validated_by_role_and_host_capability() {
    let metric = |role: &str, name: &str, multiplier: f64| {
        json!({
            "load_limits": {
                role: [{
                    "limit": 4,
                    "metrics": [{ "name": name, "multiplier": multiplier }],
                }]
            },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }],
            },
        })
    };
    let doc = |admissions: Value, bindings: Value| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "plain": { "filter": ["healthy"], "pick": "random" },
            },
            "admissions": admissions,
            "bindings": bindings,
        }))
        .expect("policy spec")
    };
    let named_single = |role: &str, multiplier: f64| {
        doc(
            json!({ "held": metric(role, "candidate.in_flight", multiplier) }),
            json!([{ "match": { "model": "*" }, "profile": "plain", "admission": "held" }]),
        )
    };
    let unused = |role: &str, name: &str| {
        doc(
            json!({ "held": metric(role, name, 1.0) }),
            json!([{ "match": { "model": "*" }, "profile": "plain" }]),
        )
    };

    for role in ["single", "prefill", "decode"] {
        let taken = unused(role, "candidate.in_flight").validate();
        assert!(taken.is_ok(), "unused {role}: {:?}", taken.err());
    }

    let role = "encode";
    let path = format!("admissions.held.load_limits.{role}[0].metrics[0].name");
    assert_eq!(
        refused_field(&unused(role, "candidate.in_flight")),
        bad(&path, "candidate.in_flight"),
        "unused {role}"
    );
    assert_eq!(
        refused_field(&named_single(role, 1.0)),
        bad(&path, "candidate.in_flight"),
        "named {role}"
    );
    let said = refusal(&unused(role, "candidate.in_flight")).to_string();
    assert!(
        said.contains("a load limit of the `single`, `prefill` or `decode` role reads it"),
        "{role}: {said}"
    );

    for role in ["single", "prefill", "decode", "encode"] {
        let path = format!("admissions.held.load_limits.{role}[0].metrics[0].name");
        let old = unused(role, "sent.in_flight");
        assert_eq!(refused_field(&old), bad(&path, "sent.in_flight"), "{role}");
        let said = refusal(&old).to_string();
        assert!(
            said.contains("written `candidate.in_flight`"),
            "{role}: {said}"
        );
    }

    for role in ["single", "prefill", "decode"] {
        let path = format!("admissions.held.load_limits.{role}[0].metrics[0].name");
        let other = unused(role, "candidate.other");
        assert_eq!(
            refused_field(&other),
            bad(&path, "candidate.other"),
            "{role}"
        );
    }

    let mult_path = "admissions.held.load_limits.single[0].metrics[0].multiplier";
    for (multiplier, written) in [(0.0, "0"), (-1.0, "-1")] {
        assert_eq!(
            refused_field(&named_single("single", multiplier)),
            bad(mult_path, written)
        );
    }

    let metric_path = "admissions.held.load_limits.single[0].metrics[0].name";
    let stock_refusal = SpecError::NotInBuild {
        path: metric_path.to_owned(),
        what: IN_FLIGHT_WITHOUT_WORKER_LOAD,
    };
    let refused_in = |document: &PolicySpec, host: &StageRegistry| {
        document
            .validate_in(host, &[])
            .expect_err("a refused document")
    };
    assert_eq!(
        refused_in(&named_single("single", 1.0), &StageRegistry::builtin()),
        stock_refusal
    );
    assert!(
        IN_FLIGHT_WITHOUT_WORKER_LOAD.contains("`candidate.in_flight`"),
        "{IN_FLIGHT_WITHOUT_WORKER_LOAD}"
    );

    #[cfg(feature = "in-process")]
    {
        let holds_only = StageRegistry::builtin().holding_requests();
        assert_eq!(
            refused_in(&named_single("single", 1.0), &holds_only),
            stock_refusal
        );

        let counting = StageRegistry::builtin().counting_worker_load();
        let applied = named_single("single", 1.0)
            .validate_in(&counting, &[])
            .expect("host counts worker load");
        assert!(applied.needs().loads, "load snapshots stay enabled");

        let mut window_doc = named_single("single", 1.0);
        window_doc
            .admissions
            .get_mut("held")
            .unwrap()
            .load_limits
            .get_mut("single")
            .unwrap()[0]
            .limit = Some(Capacity::Field("load.max_running".to_owned()));
        assert!(window_doc.validate_in(&counting, &[]).is_ok());

        // Standalone controller clears `counting_worker_load` even if set earlier.
        #[cfg(feature = "controller")]
        {
            let frames = StageRegistry::builtin()
                .counting_worker_load()
                .stating_places_by_frames();
            assert_eq!(
                refused_in(&named_single("single", 1.0), &frames),
                stock_refusal
            );
            assert!(unused("single", "candidate.in_flight")
                .validate_in(&frames, &[])
                .is_ok());
        }

        let paired = doc(
            json!({ "held": metric("prefill", "candidate.in_flight", 1.0) }),
            json!([{
                "plan": "pd-pair",
                "profile": { "prefill": "plain", "decode": "plain" },
                "admission": "held",
            }]),
        );
        let prefill_refusal = SpecError::NotInBuild {
            path: "admissions.held.load_limits.prefill[0].metrics[0].name".to_owned(),
            what: IN_FLIGHT_WITHOUT_WORKER_LOAD,
        };
        assert_eq!(refused_in(&paired, &holds_only), prefill_refusal);
        let taken = paired.validate_in(&counting, &[]);
        assert!(taken.is_ok(), "a pair's prefill role: {:?}", taken.err());
        let (path, _) = refused_field(&named_single("prefill", 1.0));
        assert_eq!(path, "bindings[0].admission");

        for order in ["first-fit", "best-fit"] {
            for threshold in [None, Some(500)] {
                let mut sized = paired.clone();
                let queue = &mut sized
                    .admissions
                    .get_mut("held")
                    .unwrap()
                    .scheduler
                    .as_mut()
                    .unwrap()
                    .queues[0];
                queue.order = Some(serde_json::from_value(json!(order)).expect("order"));
                queue.starvation_threshold_ms = threshold;
                match sized
                    .validate()
                    .expect_err("prefill candidate.in_flight refuses order")
                {
                    SpecError::BadField {
                        path,
                        value,
                        reason,
                    } => {
                        assert_eq!(path, "admissions.held.scheduler.queues[0].order");
                        assert_eq!(value, order);
                        assert!(
                            reason.contains("supported with `prefill` `candidate.in_flight`"),
                            "{order} ({threshold:?}): {reason}"
                        );
                    }
                    other => panic!("expected BadField for {order} ({threshold:?}), got {other:?}"),
                }
            }
        }
    }
}

#[test]
fn decode_candidate_in_flight_is_validated_on_pair_and_epd_and_refused_without_worker_load() {
    let metric = |role: &str, limit: Value| {
        json!({
            "load_limits": {
                role: [{
                    "limit": limit,
                    "metrics": [{ "name": "candidate.in_flight" }],
                }]
            },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }],
            },
        })
    };
    let doc = |admissions: Value, bindings: Value| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "plain": { "filter": ["healthy"], "pick": "random" },
            },
            "admissions": admissions,
            "bindings": bindings,
        }))
        .expect("policy spec")
    };

    for limit in [json!(4), json!("load.max_running")] {
        let unused = doc(
            json!({ "held": metric("decode", limit.clone()) }),
            json!([{ "match": { "model": "*" }, "profile": "plain" }]),
        );
        assert!(
            unused.validate().is_ok(),
            "unused decode {limit}: {:?}",
            unused.validate().err()
        );
    }

    let encode_unused = doc(
        json!({ "held": metric("encode", json!(4)) }),
        json!([{ "match": { "model": "*" }, "profile": "plain" }]),
    );
    assert_eq!(
        refused_field(&encode_unused),
        bad(
            "admissions.held.load_limits.encode[0].metrics[0].name",
            "candidate.in_flight"
        )
    );
    let encode_msg = refusal(&encode_unused).to_string();
    assert!(
        encode_msg.contains("`single`, `prefill` or `decode`"),
        "{encode_msg}"
    );

    #[cfg(feature = "in-process")]
    {
        let binding = |plan: &str| {
            let mut entry = json!({
                "plan": plan,
                "profile": { "prefill": "plain", "decode": "plain" },
                "admission": "held",
            });
            if plan == "epd" {
                entry["profile"]["encode"] = json!("plain");
            }
            entry
        };
        let counting = StageRegistry::builtin().counting_worker_load();
        let holds_only = StageRegistry::builtin().holding_requests();
        let decode_refusal = SpecError::NotInBuild {
            path: "admissions.held.load_limits.decode[0].metrics[0].name".to_owned(),
            what: IN_FLIGHT_WITHOUT_WORKER_LOAD,
        };
        for plan in ["pd-pair", "epd"] {
            for limit in [json!(4), json!("load.max_running")] {
                let paired = doc(
                    json!({ "held": metric("decode", limit.clone()) }),
                    json!([binding(plan)]),
                );
                assert_eq!(
                    paired
                        .validate_in(&StageRegistry::builtin(), &[])
                        .unwrap_err(),
                    decode_refusal,
                    "{plan} {limit} without counting_worker_load"
                );
                assert_eq!(
                    paired.validate_in(&holds_only, &[]).unwrap_err(),
                    decode_refusal,
                    "{plan} {limit} with holds_only"
                );
                #[cfg(feature = "controller")]
                {
                    let frames = StageRegistry::builtin()
                        .counting_worker_load()
                        .stating_places_by_frames();
                    assert_eq!(
                        paired.validate_in(&frames, &[]).unwrap_err(),
                        decode_refusal,
                        "{plan} {limit} under controller frames"
                    );
                }
                let applied = paired
                    .validate_in(&counting, &[])
                    .expect("decode candidate.in_flight validates under counting_worker_load");
                assert!(applied.needs().loads, "{plan} {limit}");
            }
        }

        let both_unscheduled = doc(
            json!({
                "held": {
                    "load_limits": {
                        "prefill": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }],
                        "decode": [{ "limit": "load.max_running", "metrics": [{ "name": "candidate.in_flight" }] }],
                    }
                }
            }),
            json!([binding("pd-pair")]),
        );
        assert!(
            both_unscheduled.validate_in(&counting, &[]).is_ok(),
            "both roles unscheduled: {:?}",
            both_unscheduled.validate_in(&counting, &[]).err()
        );

        let paired_decode = doc(
            json!({ "held": metric("decode", json!("load.max_running")) }),
            json!([binding("pd-pair")]),
        );
        for order in ["first-fit", "best-fit"] {
            for threshold in [None, Some(500)] {
                let mut sized = paired_decode.clone();
                let queue = &mut sized
                    .admissions
                    .get_mut("held")
                    .unwrap()
                    .scheduler
                    .as_mut()
                    .unwrap()
                    .queues[0];
                queue.order = Some(serde_json::from_value(json!(order)).expect("order"));
                queue.starvation_threshold_ms = threshold;
                match sized
                    .validate()
                    .expect_err("decode candidate.in_flight refuses order")
                {
                    SpecError::BadField {
                        path,
                        value,
                        reason,
                    } => {
                        assert_eq!(path, "admissions.held.scheduler.queues[0].order");
                        assert_eq!(value, order);
                        assert!(
                            reason.contains("supported with `decode` `candidate.in_flight`"),
                            "{order} ({threshold:?}): {reason}"
                        );
                    }
                    other => panic!("expected BadField for {order} ({threshold:?}), got {other:?}"),
                }
            }
        }
    }
}
