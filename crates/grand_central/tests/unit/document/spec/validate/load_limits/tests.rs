use serde_json::{json, Value};

use super::SECOND_TALLY;
use crate::{
    document::spec::{
        AcrossRanks, Admission, AdmissionMode, AppliedSpec, KeySourceSpec, PolicySpec,
        RoutingKeySpec, SignalSpec, SpecError,
    },
    engine::{
        framework::{limits::Answer, ADMISSIONS},
        view::Phase,
    },
    stages::registry::StageRegistry,
};

fn admitting(mut document: PolicySpec, load_limits: Value) -> PolicySpec {
    let written = json!({
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

fn enforcing(mut document: PolicySpec) -> PolicySpec {
    for admission in document.admissions.values_mut() {
        let scheduler = admission.scheduler.as_mut().expect("a scheduler");
        scheduler.mode = AdmissionMode::Enforce;
    }
    document
}

fn single() -> PolicySpec {
    PolicySpec::preset("round_robin").expect("a built-in preset")
}

fn sends() -> Value {
    json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] })
}

fn validated(document: &PolicySpec) -> Result<AppliedSpec, SpecError> {
    let catalog = StageRegistry::builtin().holding_labels();
    AppliedSpec::validate_in(document, &catalog, &[])
}

fn lacks(document: &PolicySpec) -> (String, &'static str) {
    match validated(document) {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        Err(other) => panic!("another refusal: {other}"),
        Ok(_) => panic!("the document validates"),
    }
}

#[test]
fn a_count_only_admission_validates_and_asks_its_host_what_its_load_limits_read() {
    let mut plain = single();
    plain.generation = 1;
    let plain = validated(&plain).expect("the preset validates");
    assert!(plain.engine().admitted().is_none());
    assert!(!plain.needs().loads && !plain.needs().prompt_size);

    let counted = validated(&admitting(single(), sends())).expect("in this build");
    assert!(counted.engine().admitted().is_some());
    assert!(counted.needs().loads && !counted.needs().prompt_size);

    let by_tokens =
        json!({ "single": [{ "limit": 4000, "metrics": [{ "name": "sent.tokens" }] }] });
    let sized = validated(&admitting(single(), by_tokens)).expect("in this build");
    assert!(sized.needs().loads && sized.needs().prompt_size);
}

#[test]
fn an_admission_that_no_binding_names_is_off_and_builds_nothing() {
    let mut unnamed = admitting(single(), sends());
    unnamed.bindings[0].admission = None;
    let off = enforcing(unnamed.clone());
    let holding_none = AppliedSpec::validate(&off);
    assert!(holding_none.is_ok(), "under a host that holds no request");
    for document in [off, unnamed] {
        let applied = validated(&document).expect("nothing is on");
        assert!(applied.engine().admitted().is_none());
        assert!(!applied.needs().loads);
    }
}

#[test]
fn an_admission_in_enforce_is_built_under_a_host_that_holds_requests() {
    let on = admitting(single(), sends());
    let logged = validated(&on).expect("under count-only");
    let admitted = logged.engine().admitted();
    assert!(admitted.is_some_and(|admitted| !admitted.holds()));
    let mut enforce = enforcing(on);
    for admission in enforce.admissions.values_mut() {
        admission.share = 0.5;
    }
    let holds = StageRegistry::builtin().holding_requests();
    let held = AppliedSpec::validate_in(&enforce, &holds, &[]).expect("the host holds requests");
    let admitted = held.engine().admitted();
    assert!(admitted.is_some_and(|admitted| admitted.holds()));
}

#[test]
fn an_epd_bindings_admission_holds_requests_under_a_host_that_holds_them() {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let sides = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let logged = admitting(presets.expect("presets"), sides);
    let taken = validated(&logged).expect("in this build");
    let admitted = taken.engine().admitted().expect("an admission is on");
    assert!(admitted.has_load_limits() && !admitted.holds());
    assert_eq!(admitted.of_binding(0), Some(0));

    let enforce = enforcing(logged);
    let holds = StageRegistry::builtin().holding_requests();
    let held = AppliedSpec::validate_in(&enforce, &holds, &[]);
    let held = held.expect("a host that holds requests");
    let admitted = held.engine().admitted().expect("an admission is on");
    assert!(admitted.has_load_limits() && admitted.holds());

    let Err(refused) = validated(&enforce) else {
        panic!("a host that holds no request takes `enforce`");
    };
    let SpecError::NotInBuild { path, .. } = refused else {
        panic!("another refusal: {refused}");
    };
    assert_eq!(path, "admissions.batch.scheduler.mode");
}

#[test]
fn a_load_limit_of_the_encode_side_is_taken_where_it_reads_reports() {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let sides = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let gated = admitting(presets.expect("presets"), sides);
    let taken = validated(&gated).expect("in this build");
    let admitted = taken.engine().admitted().expect("an admission is on");
    assert!(admitted.has_load_limits() && !admitted.holds());
    assert!(taken.needs().loads, "a load limit reads the reports");
}

#[test]
fn a_load_limit_that_names_a_signal_is_built() {
    let declare = |mut document: PolicySpec| {
        let held = SignalSpec {
            unit: "tokens".into(),
            max_age_ms: Some(1_000),
            across_ranks: AcrossRanks::default(),
        };
        document.signals.insert("held".into(), held);
        document
    };
    let summed = json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }] }] });
    let bounded =
        json!({ "single": [{ "limit": "signal.held", "metrics": [{ "name": "sent.requests" }] }] });
    let alone = json!({
        "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }, { "limit": "signal.held", "metrics": [{ "name": "signal.held" }] }],
    });
    for load_limits in [summed, bounded, alone] {
        let document = declare(admitting(single(), load_limits));
        let built = validated(&document).expect("in this build");
        assert!(built.engine().admitted().is_some());
        let needs = built.needs();
        assert!(needs.loads && !needs.signal_cells);
    }
}

#[test]
fn what_this_build_does_not_run_of_an_admission_is_noted_by_its_path() {
    let on = admitting(single(), sends());

    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let sides = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let three_sided = admitting(presets.expect("presets"), sides);
    assert_eq!(
        lacks(&three_sided),
        (
            "admissions.batch.load_limits.encode[0].metrics".to_owned(),
            super::ENCODE_LOAD_LIMIT_COUNTS_SENDS
        )
    );

    // Applying a fixed share below 1 requires a booking even in `count-only`.
    let mut shared = on.clone();
    for admission in shared.admissions.values_mut() {
        admission.share = 0.5;
    }
    let books = |document: &PolicySpec| {
        let applied = validated(document).expect("in this build");
        let admitted = applied.engine().admitted();
        admitted.is_some_and(|admitted| admitted.holds())
    };
    assert!(books(&shared), "count-only at a share under 1");
    assert!(!books(&on), "count-only at the whole share");

    let mut labelled = on;
    labelled.view.labels = vec!["tier=gold".to_owned()];
    labelled.bindings[0].labels = vec!["tier=gold".to_owned()];
    let built = validated(&labelled).expect("in this build");
    assert!(built.engine().admitted().is_some());

    // Even across models, `sent_ttl_ms` and `sent_report_delay_ms` must match on shared sides.
    let presets = PolicySpec::preset("least_load").expect("a built-in preset");
    let mut two = admitting(presets, sends());
    let mut slow = two.profiles["least_load"].clone();
    slow.sent_ttl_ms = Some(9_000);
    two.profiles.insert("slow".to_owned(), slow);
    let mut second = two.bindings[0].clone();
    second.matcher.model = "slow-*".to_owned();
    second.profile = Some("slow".into());
    two.bindings.insert(0, second);
    let at = "bindings[1].admission".to_owned();
    assert_eq!(lacks(&two), (at, SECOND_TALLY));
    for profile in two.profiles.values_mut() {
        profile.sent_ttl_ms = Some(9_000);
    }
    assert!(validated(&two).is_ok());
}

fn limiting(mut document: PolicySpec, limits: Value, share: f64) -> PolicySpec {
    let written = json!({ "rate_limits": limits, "share": share });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

#[test]
fn an_admission_with_no_load_limit_is_turned_on_with_its_rate_limits_alone() {
    let requests = json!([{ "by": "admission", "requests_per_minute": 8 }]);
    let counted = validated(&limiting(single(), requests, 0.5)).expect("in this build");
    let engine = counted.engine();
    let admitted = engine.admitted().expect("an admission is on");
    assert!(admitted.has_limits() && !admitted.has_load_limits());
    assert!(
        admitted.named_at(0),
        "the binding names an admission that is on"
    );
    assert_eq!(
        admitted.of_binding(0),
        None,
        "and none that holds a request"
    );
    assert_eq!(
        engine.seat_flags() & ADMISSIONS,
        0,
        "no load limit: no lease and no count out of line"
    );
    assert!(!counted.needs().loads && !counted.needs().prompt_size);
    assert_eq!(engine.asks_of_callers(), (false, false));
    let limit = &admitted.limits_of(0)[0];
    let passed = |_: &u32| limit.charge(0, 0, 0, |_| ()) == Answer::Passed;
    assert_eq!(
        (0..8).filter(passed).count(),
        4,
        "half of eight requests a minute"
    );

    let tokens = json!([{ "tokens_per_minute": 1000 }]);
    let catalog = StageRegistry::builtin().stating_tenants();
    let sized = AppliedSpec::validate_in(&limiting(single(), tokens, 1.0), &catalog, &[]);
    let sized = sized.expect("in this build");
    assert!(
        sized.needs().prompt_size,
        "a limit of tokens charges each request's size"
    );
    assert_eq!(
        sized.engine().asks_of_callers(),
        (true, false),
        "a limit by tenant reads each request's tenant"
    );

    let requests = json!([{ "by": "admission", "requests_per_minute": 8 }]);
    let mut kept = limiting(single(), requests, 1.0);
    let rule = json!({ "rule_placed": "untold" });
    kept.view.headers = vec!["x-session-id".to_owned()];
    kept.view.routing_key = Some(RoutingKeySpec::of(vec![KeySourceSpec {
        header: Some("x-session-id".to_owned()),
        ..KeySourceSpec::default()
    }]));
    kept.set_rule(
        0,
        Some(serde_json::from_value(rule).expect("a well-formed rule")),
    );
    let kept = validated(&kept).expect("in this build");
    let admitted = kept.engine().admitted().expect("an admission is on");
    assert_eq!(
        admitted.untold_counts(),
        0,
        "no load limit: no count of sends"
    );
}

#[test]
fn a_limit_is_built_with_its_documents_seconds_of_burst() {
    let rows = [
        (json!({ "requests_per_minute": 600, "burst_s": 2 }), 0, 10),
        (json!({ "requests_per_minute": 600, "burst_s": 60 }), 0, 300),
        (json!({ "requests_per_minute": 600 }), 0, 300),
        (
            json!({ "uncached_tokens_per_minute": 600, "burst_s": 2 }),
            1,
            10,
        ),
        (json!({ "uncached_tokens_per_minute": 600 }), 1, 300),
    ];
    for (mut limit, tokens, held) in rows {
        limit["by"] = json!("admission");
        let limits = json!([limit]);
        let counted = validated(&limiting(single(), limits.clone(), 0.5)).expect("in this build");
        let engine = counted.engine();
        let admitted = engine.admitted().expect("an admission is on");
        let built = &admitted.limits_of(0)[0];
        let passed = |_: &u32| built.charge(0, tokens, 0, |_| ()) == Answer::Passed;
        assert_eq!((0..1_000).filter(passed).count(), held, "{limits}");
    }
}

#[test]
fn an_admission_of_load_limits_and_rate_limits_is_turned_on_with_both() {
    let mut both = admitting(single(), sends());
    let limits = json!([{ "by": "admission", "requests_per_minute": 8 }]);
    for admission in both.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let counted = validated(&both).expect("in this build");
    let engine = counted.engine();
    let admitted = engine.admitted().expect("an admission is on");
    assert!(admitted.has_limits() && admitted.has_load_limits());
    assert_eq!(admitted.of_binding(0), Some(0));
    assert_eq!(admitted.limits_of(0).len(), 1);
    assert_ne!(engine.seat_flags() & ADMISSIONS, 0);
    assert_eq!(
        engine.asks_of_callers(),
        (false, true),
        "the load limits read the band"
    );

    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let three_sided = limiting(presets.expect("presets"), limits, 1.0);
    let charged = validated(&three_sided).expect("in this build");
    let admitted = charged.engine().admitted();
    assert!(admitted.is_some_and(|admitted| admitted.has_limits() && !admitted.has_load_limits()));
}

#[test]
fn a_load_limit_that_counts_sends_builds_the_admissions_own_count_of_them() {
    let keeps = |mut document: PolicySpec, binding: usize| {
        let rule = json!({ "rule_placed": "untold" });
        document.view.headers = vec!["x-session-id".to_owned()];
        document.view.routing_key = Some(RoutingKeySpec::of(vec![KeySourceSpec {
            header: Some("x-session-id".to_owned()),
            ..KeySourceSpec::default()
        }]));
        let rule = serde_json::from_value(rule).expect("a well-formed rule");
        document.set_rule(binding, Some(rule));
        document
    };
    let own_counts = |document: &PolicySpec| {
        let applied = validated(document).expect("the document validates");
        let admitted = applied.engine().admitted();
        admitted.expect("an admission that is on").untold_counts()
    };
    assert_eq!(own_counts(&keeps(admitting(single(), sends()), 0)), 1);
    let mut beside = admitting(single(), sends());
    let mut other = beside.bindings[0].clone();
    other.matcher.model = "other-*".to_owned();
    other.admission = None;
    beside.bindings.push(other);
    assert_eq!(
        own_counts(&keeps(beside, 1)),
        1,
        "the rule of a binding that names no admission"
    );
    assert_eq!(
        own_counts(&admitting(single(), sends())),
        1,
        "no rule keeps a pick, and the count stands"
    );
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let sides = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let pair = admitting(presets.expect("the pair presets"), sides);
    assert_eq!(own_counts(&keeps(pair, 0)), 2, "one count a pool");
}

#[cfg(feature = "in-process")]
#[test]
fn a_load_limit_of_the_tokens_left_to_prefill_is_built_with_its_sides_floor() {
    // Apply the `mean_prefill_tokens` floor (default 1,024) to requests and sends, then cap at the
    // prompt size.
    let left = || json!({ "single": [{ "limit": 4000, "metrics": [{ "name": "sent.uncached_tokens" }] }] });
    let load_limits_of = |applied: &AppliedSpec| {
        let admitted = applied.engine().admitted();
        let admitted = admitted.expect("an admission is on");
        admitted
            .load_limits(0, "a-model")
            .expect("the admission's load limits")
    };
    let sized = validated(&admitting(single(), left())).expect("in this build");
    assert!(sized.needs().loads && sized.needs().prompt_size);
    assert!(sized.engine().credits_a_remainder(), "a send's holding");
    let load_limits = load_limits_of(&sized);
    assert!(load_limits.sized());
    assert_eq!(
        load_limits.left(4_096, 4_096),
        1_024,
        "never under the floor"
    );
    assert_eq!(load_limits.left(4_096, 1_000), 3_096, "less the holding");
    assert_eq!(load_limits.left(500, 0), 500, "never over the prompt");

    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "p": { "score": [{ "least-load": { "mean_prefill_tokens": 2048 } }], "pick": "best" }
        },
        "bindings": [{ "profile": "p" }]
    });
    let written: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    let floored = validated(&admitting(written, left())).expect("in this build");
    assert_eq!(
        load_limits_of(&floored).left(4_096, 4_096),
        2_048,
        "its own"
    );

    let by_tokens =
        json!({ "single": [{ "limit": 4000, "metrics": [{ "name": "sent.tokens" }] }] });
    let whole = validated(&admitting(single(), by_tokens)).expect("in this build");
    assert!(!load_limits_of(&whole).sized());
    assert!(!whole.engine().credits_a_remainder());
}

#[cfg(feature = "in-process")]
#[test]
fn a_pairs_load_limit_of_the_tokens_left_to_prefill_is_built_by_its_side() {
    let pair = || {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "p": { "score": [{ "least-load": { "mean_prefill_tokens": 2048 } }], "pick": "best" },
                "d": { "score": [{ "least-load": { "mean_prefill_tokens": 512 } }], "pick": "best" }
            },
            "bindings": [{ "plan": "pd-pair", "profile": { "prefill": "p", "decode": "d" } }]
        });
        serde_json::from_value::<PolicySpec>(written).expect("a well-formed document")
    };
    let left = json!([{ "limit": 4000, "metrics": [{ "name": "sent.uncached_tokens" }] }]);
    let load_limits_of = |applied: &AppliedSpec| {
        let admitted = applied.engine().admitted();
        let admitted = admitted.expect("an admission is on");
        admitted
            .load_limits(0, "a-model")
            .expect("the admission's load limits")
    };
    let prefills = validated(&admitting(pair(), json!({ "prefill": left })));
    let prefills = prefills.expect("in this build");
    assert!(prefills.engine().credits_a_remainder(), "a send's holding");
    let load_limits = load_limits_of(&prefills);
    assert!(load_limits.sized());
    assert_eq!(load_limits.left(4_096, 4_096), 2_048, "the prefills' floor");

    let decodes = validated(&admitting(pair(), json!({ "decode": left })));
    let decodes = decodes.expect("in this build");
    assert!(decodes.needs().loads && decodes.needs().prompt_size);
    assert!(!load_limits_of(&decodes).sized(), "a decode sizes whole");
    assert!(!decodes.engine().credits_a_remainder());

    let both = json!({ "prefill": left, "decode": left });
    let both = validated(&admitting(pair(), both)).expect("in this build");
    let load_limits = load_limits_of(&both);
    assert!(load_limits.sized());
    assert_eq!(load_limits.left(4_096, 4_096), 2_048, "the prefills' floor");
}

#[test]
fn sent_settings_are_accepted_when_only_a_bound_load_limit_reads_sends() {
    let least_requests: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": [
                    "healthy",
                    "not-overloaded",
                    { "has-room": { "used": { "candidate.in_flight": 1 }, "capacity_per_worker": 4 } }
                ],
                "score": ["least-requests"],
                "pick": "best",
                "sent_report_delay_ms": 50
            }
        },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{
                        "limit": 4,
                        "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "size": 16, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "gate" }]
    }))
    .expect("a well-formed document");
    let built = validated(&least_requests).expect("bound load limit reads sent.requests");
    assert_eq!(built.engine().sent_credits.len(), 1);
    assert_eq!(
        built.engine().sent_credits[0].settings.report_delay_ms,
        Some(50)
    );

    for (metric, ttl, delay) in [
        ("sent.requests", Some(5_000), None),
        ("sent.tokens", None, Some(25)),
        ("sent.uncached_tokens", Some(5_000), Some(25)),
    ] {
        let mut doc = admitting(
            single(),
            json!({ "single": [{ "limit": 4000, "metrics": [{ "name": metric }] }] }),
        );
        let profile = doc.profiles.get_mut("round_robin").expect("the profile");
        profile.sent_ttl_ms = ttl;
        profile.sent_report_delay_ms = delay;
        let built = validated(&doc).unwrap_or_else(|err| panic!("{metric}: {err}"));
        assert_eq!(built.engine().sent_credits.len(), 1, "{metric}");
        assert_eq!(
            built.engine().sent_credits[0].settings.ttl_ms,
            ttl,
            "{metric}"
        );
        assert_eq!(
            built.engine().sent_credits[0].settings.report_delay_ms,
            delay,
            "{metric}"
        );
    }

    let pair: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "p": { "pick": "round-robin", "sent_report_delay_ms": 40 },
            "d": { "pick": "round-robin" }
        },
        "bindings": [{ "plan": "pd-pair", "profile": { "prefill": "p", "decode": "d" } }]
    }))
    .expect("a well-formed document");
    let prefill_sends =
        json!({ "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let built = validated(&admitting(pair, prefill_sends)).expect("prefill load limit reads sends");
    assert_eq!(
        built.engine().sent_credits[0].settings.report_delay_ms,
        Some(40)
    );
}

#[test]
fn sent_settings_are_still_refused_when_no_stage_or_bound_load_limit_reads_sends() {
    let refused_path = |doc: &PolicySpec| match validated(doc) {
        Err(SpecError::BadField { path, .. }) => path,
        Err(other) => panic!("expected BadField, got {other:?}"),
        Ok(_) => panic!("expected refusal"),
    };

    let mut reports_only = single();
    reports_only.generation = 1;
    reports_only
        .profiles
        .get_mut("round_robin")
        .expect("the profile")
        .sent_report_delay_ms = Some(50);
    let gate: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "load.running" }] }] }
    }))
    .expect("a well-formed admission");
    reports_only.admissions.insert("gate".to_owned(), gate);
    reports_only.bindings[0].admission = Some("gate".to_owned());
    assert_eq!(
        refused_path(&reports_only),
        "profiles.round_robin.sent_report_delay_ms"
    );

    let mut in_flight = admitting(
        single(),
        json!({ "single": [{ "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    in_flight
        .profiles
        .get_mut("round_robin")
        .expect("the profile")
        .sent_report_delay_ms = Some(50);
    assert_eq!(
        refused_path(&in_flight),
        "profiles.round_robin.sent_report_delay_ms"
    );

    let mut unbound = admitting(single(), sends());
    unbound.bindings[0].admission = None;
    unbound
        .profiles
        .get_mut("round_robin")
        .expect("the profile")
        .sent_ttl_ms = Some(5_000);
    assert_eq!(refused_path(&unbound), "profiles.round_robin.sent_ttl_ms");

    let pair: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "p": { "pick": "round-robin" },
            "d": { "pick": "round-robin", "sent_report_delay_ms": 40 }
        },
        "bindings": [{ "plan": "pd-pair", "profile": { "prefill": "p", "decode": "d" } }]
    }))
    .expect("a well-formed document");
    let prefill_sends =
        json!({ "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    assert_eq!(
        refused_path(&admitting(pair, prefill_sends)),
        "profiles.d.sent_report_delay_ms"
    );
}

#[test]
fn sent_load_limits_without_scheduler_keep_one_tally_and_honor_share() {
    let unscheduled = |mut doc: PolicySpec, admission: Value| -> PolicySpec {
        let built: Admission = serde_json::from_value(admission).expect("a well-formed admission");
        doc.generation = 1;
        doc.admissions.insert("batch".to_owned(), built);
        doc.bindings[0].admission = Some("batch".to_owned());
        doc
    };

    let shared = unscheduled(single(), json!({ "share": 0.5, "load_limits": sends() }));
    let built = validated(&shared).expect("unscheduled sent load limit validates");
    let admitted = built.engine().admitted().expect("an admission is on");
    assert!(admitted.has_load_limits());
    assert!(admitted.reads_sends());
    assert!(!admitted.holds());
    assert!(!admitted.queues_requests());
    assert!(admitted.held_bands().is_none());
    assert_eq!(built.engine().sent_credits.len(), 1);

    let auto_sent = unscheduled(single(), json!({ "load_limits": sends() }));
    let stating = StageRegistry::builtin().stating_hosts();
    let counted = AppliedSpec::validate_in(&auto_sent, &stating, &[]).expect("validates");
    let admitted = counted.engine().admitted().expect("admission");
    assert!(admitted.awaits_hosts());
    assert!(!admitted.alone());
    assert!(!admitted.holds());

    let alone = validated(&auto_sent).expect("validates");
    let admitted = alone.engine().admitted().expect("admission");
    assert!(!admitted.awaits_hosts());
    assert!(admitted.alone());

    let report_only = unscheduled(
        single(),
        json!({ "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }] } }),
    );
    let report_counted = AppliedSpec::validate_in(&report_only, &stating, &[]).expect("validates");
    let admitted = report_counted.engine().admitted().expect("admission");
    assert!(!admitted.awaits_hosts());
    assert!(!admitted.alone());

    let presets = PolicySpec::preset("least_load").expect("a built-in preset");
    let mut cross_model = unscheduled(presets, json!({ "load_limits": sends() }));
    let mut slow = cross_model.profiles["least_load"].clone();
    slow.sent_ttl_ms = Some(9_000);
    cross_model.profiles.insert("slow".to_owned(), slow);
    let mut second = cross_model.bindings[0].clone();
    second.matcher.model = "slow-*".to_owned();
    second.profile = Some("slow".into());
    cross_model.bindings.insert(0, second);
    assert_eq!(
        lacks(&cross_model),
        ("bindings[1].admission".to_owned(), SECOND_TALLY)
    );

    let mut same_model = cross_model;
    same_model.bindings[0].matcher.model = "*".to_owned();
    same_model.bindings[0].matcher.prompt_tokens =
        serde_json::from_value(json!({ "max": 100 })).expect("bounds");
    assert_eq!(
        lacks(&same_model),
        ("bindings[1].admission".to_owned(), SECOND_TALLY)
    );
}

#[test]
fn scheduled_in_flight_alone_allows_distinct_profile_sent_timings() {
    let in_flight =
        json!({ "single": [{ "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let presets = PolicySpec::preset("least_load").expect("a built-in preset");
    let mut cross_model = admitting(presets, in_flight);
    let mut slow = cross_model.profiles["least_load"].clone();
    slow.sent_ttl_ms = Some(9_000);
    slow.sent_report_delay_ms = Some(50);
    cross_model.profiles.insert("slow".to_owned(), slow);
    let mut second = cross_model.bindings[0].clone();
    second.matcher.model = "slow-*".to_owned();
    second.profile = Some("slow".into());
    cross_model.bindings.insert(0, second);

    let counting = StageRegistry::builtin().counting_worker_load();
    assert!(AppliedSpec::validate_in(&cross_model, &counting, &[]).is_ok());

    let mut same_model = cross_model;
    same_model.bindings[0].matcher.model = "*".to_owned();
    same_model.bindings[0].matcher.prompt_tokens =
        serde_json::from_value(json!({ "max": 100 })).expect("bounds");
    assert!(AppliedSpec::validate_in(&same_model, &counting, &[]).is_ok());
}

#[test]
fn request_prompt_tokens_propagates_prompt_size_need_per_covered_phase() {
    use crate::engine::view::Phase;

    let unscheduled = |mut document: PolicySpec, load_limits: Value| {
        let admission: Admission =
            serde_json::from_value(json!({ "load_limits": load_limits })).expect("admission");
        document.generation = 1;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document
    };

    let single_prompt = validated(&unscheduled(
        single(),
        json!({
            "single": [{
                "limit": 1000,
                "metrics": [
                    { "name": "load.running" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        }),
    ))
    .expect("single request.prompt_tokens validates");
    assert!(single_prompt.needs().prompt_size);
    assert!(
        single_prompt
            .engine()
            .needs_for_phase(Phase::Single)
            .prompt_size
    );
    assert!(
        single_prompt
            .engine()
            .needs_for_phase(Phase::Prefill)
            .prompt_size
    );
    assert!(
        single_prompt
            .engine()
            .needs_for_phase(Phase::Decode)
            .prompt_size
    );

    let single_output_only = validated(&unscheduled(
        single(),
        json!({
            "single": [{
                "limit": 1000,
                "metrics": [
                    { "name": "load.running" },
                    { "name": "request.max_output_tokens" }
                ]
            }]
        }),
    ))
    .expect("single request.max_output_tokens validates");
    assert!(!single_output_only.needs().prompt_size);
    assert!(
        !single_output_only
            .engine()
            .needs_for_phase(Phase::Single)
            .prompt_size
    );

    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    let pair_prompt = validated(&unscheduled(
        pair,
        json!({
            "prefill": [{
                "limit": 1000,
                "metrics": [
                    { "name": "load.running" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        }),
    ))
    .expect("pair request.prompt_tokens validates");
    assert!(pair_prompt.needs().prompt_size);
    assert!(
        !pair_prompt
            .engine()
            .needs_for_phase(Phase::Single)
            .prompt_size
    );
    assert!(
        pair_prompt
            .engine()
            .needs_for_phase(Phase::Prefill)
            .prompt_size
    );
    assert!(
        pair_prompt
            .engine()
            .needs_for_phase(Phase::Decode)
            .prompt_size
    );
    assert!(
        !pair_prompt
            .engine()
            .needs_for_phase(Phase::Encode)
            .prompt_size
    );

    let epd = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd");
    let epd_prompt = validated(&unscheduled(
        epd,
        json!({
            "decode": [{
                "limit": 1000,
                "metrics": [
                    { "name": "load.running" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        }),
    ))
    .expect("epd request.prompt_tokens validates");
    assert!(epd_prompt.needs().prompt_size);
    assert!(
        !epd_prompt
            .engine()
            .needs_for_phase(Phase::Single)
            .prompt_size
    );
    assert!(
        epd_prompt
            .engine()
            .needs_for_phase(Phase::Prefill)
            .prompt_size
    );
    assert!(
        epd_prompt
            .engine()
            .needs_for_phase(Phase::Decode)
            .prompt_size
    );
    assert!(
        epd_prompt
            .engine()
            .needs_for_phase(Phase::Encode)
            .prompt_size
    );
}

#[test]
fn a_smallest_first_queue_asks_for_prompt_size_while_unsized_orders_do_not() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .stating_tenants();
    let validate_ordered = |mut document: PolicySpec, queues: Value| {
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": sends(),
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": queues,
            },
        }))
        .expect("a well-formed admission");
        document.generation = 1;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
    };

    for (order, sized) in [
        ("smallest-first", true),
        ("fifo", false),
        ("tenant-fair", false),
        ("first-fit", false),
        ("best-fit", false),
    ] {
        let mut queue = json!({ "size": 8, "timeout_ms": 1000, "order": order });
        if order != "fifo" {
            queue["starvation_threshold_ms"] = json!(500);
        }
        let applied = validate_ordered(single(), json!([queue]));
        assert_eq!(applied.needs().prompt_size, sized, "{order}");
        assert_eq!(
            applied.engine().needs_for_phase(Phase::Single).prompt_size,
            sized,
            "{order} single phase"
        );
    }

    let second_queue = json!([
        { "priority": 0, "size": 8, "timeout_ms": 1000, "order": "fifo" },
        {
            "priority": -1,
            "size": 8,
            "timeout_ms": 1000,
            "starvation_threshold_ms": 500,
            "order": "smallest-first",
        },
    ]);
    let applied = validate_ordered(single(), second_queue);
    assert!(applied.needs().prompt_size);
    assert!(applied.engine().needs_for_phase(Phase::Single).prompt_size);

    let mut unnamed = single();
    unnamed.generation = 1;
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": sends(),
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "size": 8,
                "timeout_ms": 1000,
                "starvation_threshold_ms": 500,
                "order": "smallest-first",
            }],
        },
    }))
    .expect("a well-formed admission");
    unnamed.admissions.insert("unused".to_owned(), admission);
    let applied = AppliedSpec::validate_in(&unnamed, &catalog, &[]).expect("validates");
    assert!(!applied.needs().prompt_size);
    assert!(!applied.engine().needs_for_phase(Phase::Single).prompt_size);

    for (name, limits, sized) in [
        ("count-only request limit", sends(), false),
        (
            "count-only token limit",
            json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] }),
            true,
        ),
    ] {
        let mut count_only = single();
        count_only.generation = 1;
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": limits,
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{
                    "size": 8,
                    "timeout_ms": 1000,
                    "starvation_threshold_ms": 500,
                    "order": "smallest-first",
                }],
            },
        }))
        .expect("a well-formed admission");
        count_only.admissions.insert("batch".to_owned(), admission);
        count_only.bindings[0].admission = Some("batch".to_owned());
        let applied = AppliedSpec::validate_in(&count_only, &catalog, &[]).expect("validates");
        assert_eq!(applied.needs().prompt_size, sized, "{name}");
        assert_eq!(
            applied.engine().needs_for_phase(Phase::Single).prompt_size,
            sized,
            "{name} single phase"
        );
    }
}

#[test]
fn sized_admissions_set_prompt_size_for_each_covered_phase_alone() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .stating_tenants();
    let validate_doc = |written: Value| {
        let document: PolicySpec = serde_json::from_value(written).expect("a policy spec");
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
    };
    let queue_admission = |role: &str, metric: &str, order: &str| {
        let mut queue = json!({ "size": 8, "timeout_ms": 1000, "order": order });
        if order != "fifo" {
            queue["starvation_threshold_ms"] = json!(500);
        }
        json!({
            "load_limits": { role: [{ "limit": 100, "metrics": [{ "name": metric }] }] },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [queue],
            },
        })
    };

    for (name, admission) in [
        (
            "sent.tokens",
            queue_admission("single", "sent.tokens", "fifo"),
        ),
        (
            "first-fit + sent.tokens",
            queue_admission("single", "sent.tokens", "first-fit"),
        ),
        (
            "best-fit + sent.tokens",
            queue_admission("single", "sent.tokens", "best-fit"),
        ),
        (
            "sent.uncached_tokens",
            queue_admission("single", "sent.uncached_tokens", "fifo"),
        ),
        (
            "smallest-first",
            queue_admission("single", "sent.requests", "smallest-first"),
        ),
        (
            "token rate limit",
            json!({ "rate_limits": [{ "by": "admission", "tokens_per_minute": 1000 }] }),
        ),
    ] {
        let applied = validate_doc(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "pick": "round-robin" } },
            "admissions": { "gate": admission },
            "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }],
        }));
        assert!(applied.needs().prompt_size, "single {name}");
        assert!(
            applied.engine().needs_for_phase(Phase::Single).prompt_size,
            "single phase {name}"
        );
    }

    for (name, admission) in [
        (
            "smallest-first",
            queue_admission("prefill", "sent.requests", "smallest-first"),
        ),
        (
            "first-fit + sent.tokens",
            queue_admission("prefill", "sent.tokens", "first-fit"),
        ),
        (
            "best-fit + sent.tokens",
            queue_admission("prefill", "sent.tokens", "best-fit"),
        ),
        (
            "prefill uncached",
            queue_admission("prefill", "sent.uncached_tokens", "fifo"),
        ),
        (
            "decode uncached",
            queue_admission("decode", "sent.uncached_tokens", "fifo"),
        ),
        (
            "token rate limit",
            json!({ "rate_limits": [{ "by": "admission", "tokens_per_minute": 1000 }] }),
        ),
    ] {
        let applied = validate_doc(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "pick": "round-robin" } },
            "admissions": { "gate": admission },
            "bindings": [
                {
                    "match": { "model": "pd/*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "p", "decode": "p" },
                    "admission": "gate",
                },
                { "match": { "model": "*" }, "profile": "p" },
            ],
        }));
        let engine = applied.engine();
        assert!(applied.needs().prompt_size, "pair {name}");
        assert!(
            engine.needs_for_phase(Phase::Prefill).prompt_size,
            "pair prefill {name}"
        );
        assert!(
            engine.needs_for_phase(Phase::Decode).prompt_size,
            "pair decode {name}"
        );
        assert!(
            !engine.needs_for_phase(Phase::Single).prompt_size,
            "pair single untouched {name}"
        );
        assert!(
            !engine.needs_for_phase(Phase::Encode).prompt_size,
            "pair encode untouched {name}"
        );
        assert!(
            !engine.needs_for_phase(Phase::Decode).loads,
            "pair decode loads untouched {name}"
        );
    }

    let epd = validate_doc(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "pick": "round-robin" } },
        "admissions": { "gate": queue_admission("prefill", "sent.requests", "smallest-first") },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "epd",
            "profile": { "encode": "p", "prefill": "p", "decode": "p" },
            "admission": "gate",
        }],
    }));
    let engine = epd.engine();
    assert!(epd.needs().prompt_size);
    assert!(engine.needs_for_phase(Phase::Prefill).prompt_size);
    assert!(engine.needs_for_phase(Phase::Decode).prompt_size);
    assert!(engine.needs_for_phase(Phase::Encode).prompt_size);
    assert!(!engine.needs_for_phase(Phase::Single).prompt_size);

    let pair_ahead = validate_doc(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "pick": "round-robin" } },
        "admissions": { "gate": queue_admission("single", "sent.requests", "smallest-first") },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
            },
            { "match": { "model": "*" }, "profile": "p", "admission": "gate" },
        ],
    }));
    let engine = pair_ahead.engine();
    assert!(pair_ahead.needs().prompt_size);
    assert!(engine.needs_for_phase(Phase::Single).prompt_size);
    assert!(!engine.needs_for_phase(Phase::Prefill).prompt_size);
    assert!(!engine.needs_for_phase(Phase::Decode).prompt_size);

    let conditional_pair = validate_doc(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "headers": ["x-tier"] },
        "profiles": { "p": { "pick": "round-robin" } },
        "admissions": { "gate": queue_admission("prefill", "sent.requests", "smallest-first") },
        "bindings": [
            {
                "match": {
                    "model": "*",
                    "header": { "name": "x-tier", "values": ["vip"] },
                },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
            },
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
                "admission": "gate",
            },
        ],
    }));
    let engine = conditional_pair.engine();
    assert!(conditional_pair.needs().prompt_size);
    assert!(engine.needs_for_phase(Phase::Prefill).prompt_size);
    assert!(engine.needs_for_phase(Phase::Decode).prompt_size);
    assert!(!engine.needs_for_phase(Phase::Single).prompt_size);

    let conditional_then_catchall = validate_doc(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "headers": ["x-tier"] },
        "profiles": { "p": { "pick": "round-robin" } },
        "admissions": { "gate": queue_admission("single", "sent.requests", "smallest-first") },
        "bindings": [
            {
                "match": {
                    "model": "*",
                    "header": { "name": "x-tier", "values": ["vip"] },
                },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
            },
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "p" },
            },
            { "match": { "model": "*" }, "profile": "p", "admission": "gate" },
        ],
    }));
    let engine = conditional_then_catchall.engine();
    assert!(conditional_then_catchall.needs().prompt_size);
    assert!(engine.needs_for_phase(Phase::Single).prompt_size);
    assert!(!engine.needs_for_phase(Phase::Prefill).prompt_size);
    assert!(!engine.needs_for_phase(Phase::Decode).prompt_size);
}
