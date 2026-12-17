//! Cases of the overload settings: the two thresholds as load limits of
//! each binding's roles, and the shed word, in the settings' own document
//! and beside a given one.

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

/// A flag's threshold reopens as soon as the load drops below it.
fn limit(name: &str, limit: u32) -> Value {
    json!({ "limit": f64::from(limit), "metrics": [{ "name": name }], "reopen_at_percent": 100.0 })
}

/// The settings that set none, overload protection at its defaults, write
/// the `random` preset with the two thresholds as two limits of the single
/// role: 8 waiting requests, and the usage of 0.8 as 800 permille. The view
/// states no report age.
#[test]
fn the_default_thresholds_are_two_single_load_limits() {
    let expected = edited(
        PolicySpec::preset("random").expect("a preset"),
        |document| {
            document["admissions"] = json!({
                "worker_load_single": { "load_limits": { "single": [
                    limit("load.queued", 8),
                    limit("load.active_kv_permille", 800),
                ] } }
            });
            document["bindings"][0]["admission"] = json!("worker_load_single");
        },
    );
    let said = RoutingSettings::default().policy_document();
    assert_eq!(said, Ok(expected));
    assert_eq!(validated(&said.expect("the document")).err(), None);
}

/// The default limits queue no request, so the engine reads no band and keeps no priority table.
#[cfg(feature = "in-process")]
#[test]
fn the_default_thresholds_keep_no_priority_table() {
    let said = RoutingSettings::default().policy_document();
    let applied = validated(&said.expect("the document")).expect("the document validates");
    assert!(!applied.engine().cuts_bands());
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

    let labelled = RoutingSettings {
        policy: at_flag_defaults("random"),
        ..protected(Some(8), Some(0.8))
    };
    let document = with_labels(&labelled, &[("m", "round_robin")]).expect("the labelled document");
    assert_eq!(document.bindings.len(), 2);
    for binding in &document.bindings {
        assert_eq!(binding.admission.as_deref(), Some("worker_load_single"));
    }
    assert_eq!(validated(&document).err(), None);
}

#[test]
fn disabled_protection_and_each_missing_threshold_are_printed_exactly() {
    let off = RoutingSettings {
        worker_overload_protection: false,
        ..protected(Some(8), Some(0.8))
    };
    let switched_off = edited(
        PolicySpec::preset("random").expect("a preset"),
        |document| {
            document["bindings"][0]["overload"] = json!({ "enabled": false });
        },
    );
    for settings in [off, protected(None, None)] {
        assert_eq!(settings.policy_document().as_ref(), Ok(&switched_off));
    }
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
        assert_eq!(document.view.max_report_age_ms, None);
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

#[test]
fn every_binding_switches_off_controller_defaults_exactly_when_it_has_no_limits() {
    for (protection, waiting, usage, enabled) in [
        (false, Some(8), Some(0.8), false),
        (false, None, None, false),
        (true, None, None, false),
        (true, Some(8), None, true),
        (true, None, Some(0.8), true),
        (true, Some(8), Some(0.8), true),
    ] {
        for shed in [false, true] {
            let settings = RoutingSettings {
                worker_overload_protection: protection,
                worker_overload_shed: shed,
                ..many_routers(protected(waiting, usage))
            };
            let document = settings.policy_document().expect("the document");
            assert!(document.bindings.len() > 1);
            let block = (!enabled || shed).then_some(OverloadSpec {
                enabled,
                shed_when_all_vetoed: shed,
                ..OverloadSpec::default()
            });
            for binding in &document.bindings {
                assert_eq!(binding.overload, block, "{settings:?}");
                assert_eq!(binding.admission.is_some(), enabled);
            }
        }
    }
}

#[test]
fn a_supplied_switch_does_not_change_whether_the_routing_settings_agree() {
    let defaults = RoutingSettings::default();
    for enabled in [None, Some(false), Some(true)] {
        for shed in [false, true] {
            let mut given = PolicySpec::preset("round_robin").expect("a preset");
            given.bindings[0].overload = enabled.map(|enabled| OverloadSpec {
                enabled,
                ..OverloadSpec::default()
            });
            let settings = RoutingSettings {
                policy: PolicySettings::RoundRobin,
                policy_spec: Some(given.clone()),
                worker_overload_shed: shed,
                ..defaults.clone()
            };
            let result = settings.policy_document_in_force(&defaults);
            if shed {
                assert!(matches!(
                    result,
                    Err(RoutingSettingsError::Disagreement { .. })
                ));
            } else {
                assert_eq!(result, Ok(given));
            }
        }
    }
}

/// Beside a given document, a threshold off its default is refused by its
/// name: the document states its own limits. At their defaults the given
/// document is in force, as is one that states the limits the defaults
/// write.
#[test]
fn an_overload_threshold_off_its_default_beside_a_given_document_is_refused() {
    let given = PolicySpec::preset("least_load").expect("a preset");
    let beside = |settings: RoutingSettings| RoutingSettings {
        policy_spec: Some(given.clone()),
        ..settings
    };
    let own = RoutingSettings::default();
    assert_eq!(
        beside(own.clone()).policy_document_in_force(&own),
        Ok(given.clone())
    );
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
