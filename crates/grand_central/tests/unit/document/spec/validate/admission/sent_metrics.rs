//! The `sent.` metrics of a load limit: the tokens left to prefill, and what is in flight.

use serde_json::json;

use super::*;

/// A load limit takes one name more than a stage's rule does,
/// `sent.uncached_tokens`: the tokens of the role's sends that their
/// workers still have to prefill. It is a `sent.` metric: a load limit that
/// names it alone counts the engine's own sends, and its multiplier is
/// held as theirs. The name is taken where the host's engine sizes a held
/// request by its estimate, the engine over worker lists: on a load limit
/// of the `single` role, in a host's own process and in a host that reads
/// no `share`, as the standalone service is, and on one of either role of
/// a pair where bindings of the plans `pd-pair` and `epd` alone name its
/// admission and the host's requests are not made of frames: a request
/// with an item to encode is sized as its pair is. Everywhere else it is
/// refused as any name that a load limit does not know, at the same path
/// and in the same kind: on a load limit of the encoders, on one of a
/// pair's role in an admission that a binding of the plan `single` names
/// or in a host whose requests are made of frames, as the standalone
/// service's are, and in a build without that engine. The reason says
/// which load limit takes the name.
#[test]
fn a_load_limit_of_the_single_role_or_of_a_pairs_names_the_tokens_left_to_prefill() {
    // The least admission, its one load limit under `role` naming it alone at `multiplier`.
    let named = |role: &str, multiplier: f64| {
        let metrics = json!([{ "name": "sent.uncached_tokens", "multiplier": multiplier }]);
        under_role(role, load_limit(json!({ "metrics": metrics })))
    };
    let single = |role: &str, multiplier: f64| holding(named(role, multiplier));
    // One binding of `plan` that names the admission `held`.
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
    // The bindings `bindings`, whose admission's one load limit stands under `role`.
    let bound =
        |role: &str, bindings: Value| document(json!({ "held": named(role, 1.0) }), bindings);
    let paired = |plan: &str, role: &str| bound(role, json!([binding(plan)]));
    // The admission of a binding of `plan` that a binding of the plan
    // `single` names too, for another model.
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
        // No count takes an encoder's send.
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
        // The admission is on, since a binding names it.
        let host = StageRegistry::builtin();
        let taken = single("single", 1.0).validate_in(&host, &[]);
        assert!(taken.is_ok(), "{:?}", taken.err());
        for role in ["prefill", "decode"] {
            for plan in ["pd-pair", "epd"] {
                let taken = paired(plan, role).validate_in(&host, &[]);
                assert!(taken.is_ok(), "{plan}, {role}: {:?}", taken.err());
            }
            // The admission of a `pd-pair` binding that an `epd` binding
            // names too, for another model.
            let mut encode = binding("epd");
            encode["match"] = json!({ "model": "seen" });
            let both = bound(role, json!([encode, binding("pd-pair")]));
            let taken = both.validate_in(&host, &[]);
            assert!(taken.is_ok(), "{role}, both plans: {:?}", taken.err());
        }
        // A load limit of the `single` role reads no role of a pair's plan
        // or of an encode request's, and such a binding refuses its
        // admission: the name reaches their requests by their own roles
        // alone.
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
        // A host that reads no `share` takes the name in the same role alone.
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
        // A host whose requests are made of frames, as the standalone
        // service's are, sizes no pair and no request with an item to
        // encode: it refuses the name in a pair's roles too, where bindings
        // of the plans `pd-pair` and `epd` alone name the admission.
        #[cfg(feature = "controller")]
        for (plan, role) in [
            ("pd-pair", "prefill"),
            ("pd-pair", "decode"),
            ("epd", "prefill"),
            ("epd", "decode"),
        ] {
            let frames = StageRegistry::builtin()
                .reading_no_share()
                .stating_places_by_frames();
            let refused = refused_in(paired(plan, role), &frames);
            assert_eq!(
                refused,
                unknown(role),
                "{plan}, {role} under a host of frames"
            );
        }
    }
}

/// `sent.in_flight` is valid on the `single` role alone, and an admission
/// that a binding names asks its host for `counting_worker_load`. An unused
/// `single` admission passes shape validation on any catalog; non-`single`
/// roles fail shape validation everywhere, even when unused.
#[test]
fn sent_in_flight_is_validated_by_role_and_host_capability() {
    let metric = |role: &str, multiplier: f64| {
        json!({
            "load_limits": {
                role: [{
                    "limit": 4,
                    "metrics": [{ "name": "sent.in_flight", "multiplier": multiplier }],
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
            json!({ "held": metric(role, multiplier) }),
            json!([{ "match": { "model": "*" }, "profile": "plain", "admission": "held" }]),
        )
    };
    let unused = |role: &str| {
        doc(
            json!({ "held": metric(role, 1.0) }),
            json!([{ "match": { "model": "*" }, "profile": "plain" }]),
        )
    };

    // Unused `single` admission passes shape validation on the stock catalog.
    assert!(unused("single").validate().is_ok());

    // Non-`single` roles fail shape validation even when unused.
    for role in ["prefill", "decode", "encode"] {
        let path = format!("admissions.held.load_limits.{role}[0].metrics[0].name");
        assert_eq!(
            refused_field(&unused(role)),
            bad(&path, "sent.in_flight"),
            "unused {role}"
        );
        assert_eq!(
            refused_field(&named_single(role, 1.0)),
            bad(&path, "sent.in_flight"),
            "named {role}"
        );
    }

    // Multiplier bounds still apply.
    let mult_path = "admissions.held.load_limits.single[0].metrics[0].multiplier";
    for (multiplier, written) in [(0.0, "0"), (-1.0, "-1")] {
        assert_eq!(
            refused_field(&named_single("single", multiplier)),
            bad(mult_path, written)
        );
    }

    // Named `single` admission is refused on a catalog without `counting_worker_load`.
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

    #[cfg(feature = "in-process")]
    {
        let holds_only = StageRegistry::builtin().holding_requests();
        assert_eq!(
            refused_in(&named_single("single", 1.0), &holds_only),
            stock_refusal
        );

        // Accepted once the host states `counting_worker_load`.
        let counting = StageRegistry::builtin().counting_worker_load();
        let applied = named_single("single", 1.0)
            .validate_in(&counting, &[])
            .expect("host counts worker load");
        assert!(applied.needs().loads, "load snapshots stay enabled");

        // Works with `limit: load.max_running` too.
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
            assert!(unused("single").validate_in(&frames, &[]).is_ok());
        }
    }
}
