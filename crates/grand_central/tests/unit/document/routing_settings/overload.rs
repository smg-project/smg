//! Cases of the overload settings: the two thresholds as load limits of
//! each binding's roles, the report age they read reports under, and the
//! shed word, in the settings' own document and beside a given one.

use super::*;

/// The settings with the overload protection on, at the two thresholds.
fn protected(waiting: Option<usize>, usage: Option<f64>) -> RoutingSettings {
    RoutingSettings {
        worker_overload_protection: true,
        worker_overload_waiting_requests: waiting,
        worker_overload_token_usage: usage,
        ..defaults()
    }
}

/// The admission of the plan `plan`, over `roles`, each with `limits`.
fn limits_of(document: &PolicySpec, plan: &str) -> Value {
    let admission = document
        .admissions
        .get(&format!("worker_load_{plan}"))
        .unwrap_or_else(|| panic!("the admission of {plan}"));
    serde_json::to_value(admission).expect("an admission serializes")
}

/// One limit of `limit` on the report field `name`. A worker over it is
/// back as soon as it is under it, as under a worker's threshold.
fn limit(name: &str, limit: u32) -> Value {
    json!({ "limit": f64::from(limit), "metrics": [{ "name": name }], "reopen_at_percent": 100.0 })
}

/// The settings that set none, overload protection at its defaults, write
/// the `random` preset with the two thresholds as two limits of the single
/// role: 8 waiting requests, and the usage of 0.8 as 800 permille. A report
/// three polls old is stale.
#[test]
fn the_default_thresholds_are_two_single_load_limits() {
    let expected = edited(preset("random"), |document| {
        document["view"]["max_report_age_ms"] = json!(30_000);
        document["admissions"] = json!({
            "worker_load_single": { "load_limits": { "single": [
                limit("load.queued", 8),
                limit("load.active_kv_permille", 800),
            ] } }
        });
        document["bindings"][0]["admission"] = json!("worker_load_single");
    });
    let said = RoutingSettings::default().policy_document();
    assert_eq!(said, Ok(expected));
    assert_eq!(validated(&said.expect("the document")).err(), None);
}

/// A pair's binding takes limits of its prefill and decode roles, and one
/// of three sides takes the encode role too. A gateway of many routers
/// binds its single request under an admission of its own, over the single
/// role alone. A labelled model's binding takes its plan's admission.
#[test]
fn the_pair_and_epd_limits_follow_their_roles() {
    let both = [
        limit("load.queued", 8),
        limit("load.active_kv_permille", 800),
    ];
    let pair = RoutingSettings {
        mode: pair_mode(None, None),
        ..protected(Some(8), Some(0.8))
    };
    let document = pair.policy_document().expect("the pair's document");
    assert_eq!(
        limits_of(&document, "pd_pair"),
        json!({ "load_limits": { "prefill": both, "decode": both } })
    );
    let named = |binding: &BindingSpec| binding.admission.clone();
    let admissions: Vec<_> = document.bindings.iter().map(named).collect();
    let plans: Vec<_> = document
        .bindings
        .iter()
        .map(|b| b.plan.unwrap_or_default())
        .collect();
    for (admission, plan) in admissions.iter().zip(&plans) {
        assert_eq!(
            admission.as_deref(),
            Some(format!("worker_load_{}", plan.name().replace('-', "_")).as_str())
        );
    }
    assert_eq!(validated(&document).err(), None);

    let three = RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
        ..protected(Some(8), Some(0.8))
    };
    let document = three
        .policy_document()
        .expect("the document of three sides");
    assert_eq!(
        limits_of(&document, "epd"),
        json!({ "load_limits": { "encode": both, "prefill": both, "decode": both } })
    );
    assert_eq!(validated(&document).err(), None);

    let many = many_routers(protected(Some(8), Some(0.8)));
    let document = many
        .policy_document()
        .expect("the document of many routers");
    assert_eq!(
        limits_of(&document, "single"),
        json!({ "load_limits": { "single": both } })
    );
    assert!(document
        .bindings
        .iter()
        .all(|binding| binding.admission.is_some()));
    assert_eq!(validated(&document).err(), None);

    let labelled = config(at_flag_defaults("random"));
    let labelled = RoutingSettings {
        worker_overload_protection: true,
        ..labelled
    };
    let document = with_labels(&labelled, &[("m", "round_robin")]).expect("the labelled document");
    assert_eq!(document.bindings.len(), 2);
    for binding in &document.bindings {
        assert_eq!(binding.admission.as_deref(), Some("worker_load_single"));
    }
    assert_eq!(validated(&document).err(), None);
}

/// With the protection off, and with both thresholds at none, the document
/// is the preset with no limit and no report age. One threshold at none
/// writes the other's limit alone.
#[test]
fn disabled_protection_and_each_missing_threshold_are_printed_exactly() {
    let off = RoutingSettings {
        worker_overload_protection: false,
        ..protected(Some(8), Some(0.8))
    };
    assert_eq!(off.policy_document(), Ok(preset("random")));
    assert_eq!(
        protected(None, None).policy_document(),
        Ok(preset("random"))
    );
    for (waiting, usage, alone) in [
        (Some(8), None, limit("load.queued", 8)),
        (None, Some(0.8), limit("load.active_kv_permille", 800)),
    ] {
        let document = protected(waiting, usage)
            .policy_document()
            .expect("the document");
        assert_eq!(
            limits_of(&document, "single"),
            json!({ "load_limits": { "single": [alone] } })
        );
        assert_eq!(document.view.max_report_age_ms, Some(30_000));
    }
}

/// The usage threshold is a limit on the active KV usage in permille,
/// rounded, and never under one permille: a limit of none would hold every
/// worker with a report overloaded.
#[test]
fn a_usage_flag_reads_active_kv_in_permille() {
    for (usage, permille) in [(0.85, 850), (0.0004, 1), (1.0, 1000), (0.8005, 801)] {
        let document = protected(None, Some(usage))
            .policy_document()
            .expect("the document");
        assert_eq!(
            limits_of(&document, "single"),
            json!({ "load_limits": { "single": [limit("load.active_kv_permille", permille)] } }),
            "{usage}"
        );
    }
}

/// A load limit reads a report up to three polls old, within the bound of
/// the view's report age.
#[test]
fn the_report_age_is_three_load_polls() {
    for (interval, age) in [(250, 750), (10_000, 30_000), (3_600_000, 3_599_999)] {
        let settings = RoutingSettings {
            load_monitor_interval_ms: interval,
            ..protected(Some(8), None)
        };
        let document = settings.policy_document().expect("the document");
        assert_eq!(document.view.max_report_age_ms, Some(age), "{interval}");
    }
}

/// The shed word lands on every binding beside the limits, and alone with
/// the protection off.
#[test]
fn the_shed_word_lands_on_every_binding() {
    let sheds = OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    };
    for protection in [true, false] {
        let settings = RoutingSettings {
            worker_overload_shed: true,
            worker_overload_protection: protection,
            ..many_routers(defaults())
        };
        let document = settings.policy_document().expect("the document");
        assert!(document.bindings.len() > 1);
        for binding in &document.bindings {
            assert_eq!(binding.overload.as_ref(), Some(&sheds), "{protection}");
            assert_eq!(binding.admission.is_some(), protection);
        }
    }
}

/// Beside a given document, a threshold off its default is refused by its
/// name: the document states its own limits. At their defaults, and at
/// another poll interval, the given document is in force, as is one that
/// states the limits the defaults write.
#[test]
fn an_overload_threshold_off_its_default_beside_a_given_document_is_refused() {
    let given = preset("least_load");
    let beside = |settings: RoutingSettings| RoutingSettings {
        policy_spec: Some(given.clone()),
        ..settings
    };
    let own = RoutingSettings::default();
    let polled = RoutingSettings {
        load_monitor_interval_ms: 250,
        ..own.clone()
    };
    for settings in [own.clone(), polled] {
        assert_eq!(
            beside(settings).policy_document_in_force(&own),
            Ok(given.clone())
        );
    }
    let printed = RoutingSettings {
        policy: at_flag_defaults("least_load"),
        ..own.clone()
    };
    let printed = printed.policy_document().expect("the printed document");
    let taken_back = RoutingSettings {
        policy_spec: Some(printed.clone()),
        policy: at_flag_defaults("least_load"),
        ..own.clone()
    };
    assert_eq!(taken_back.policy_document_in_force(&own), Ok(printed));
    for (waiting, usage) in [(Some(32), Some(0.8)), (Some(8), Some(0.9)), (None, None)] {
        let raised = beside(RoutingSettings {
            worker_overload_waiting_requests: waiting,
            worker_overload_token_usage: usage,
            ..own.clone()
        });
        let named = if waiting == Some(8) {
            "worker_overload_token_usage"
        } else {
            "worker_overload_waiting_requests"
        };
        assert!(
            matches!(
                raised.policy_document_in_force(&own),
                Err(RoutingSettingsError::UnsupportedSetting { setting, .. }) if setting == named
            ),
            "{waiting:?} and {usage:?}"
        );
    }
}
