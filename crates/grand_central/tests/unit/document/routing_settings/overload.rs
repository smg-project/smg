use super::*;

fn protected(waiting: Option<usize>, usage: Option<f64>) -> RoutingSettings {
    RoutingSettings {
        worker_overload_protection: true,
        worker_overload_waiting_requests: waiting,
        worker_overload_token_usage: usage,
        worker_overload_stated: (waiting.is_some(), usage.is_some()),
        ..defaults()
    }
}

fn limits_of(document: &PolicySpec, plan: &str) -> Value {
    let admission = document
        .admissions
        .get(&format!("worker_load_{plan}"))
        .unwrap_or_else(|| panic!("the admission of {plan}"));
    serde_json::to_value(admission).expect("an admission serializes")
}

/// A flag's threshold uses the default 90% reopen mark, which serialization omits.
fn limit(name: &str, limit: u32) -> Value {
    json!({ "limit": f64::from(limit), "metrics": [{ "name": name }] })
}

#[test]
fn a_plain_worker_drops_both_limits_while_keeping_pairs() {
    let expected = edited(
        PolicySpec::preset("random").expect("a preset"),
        |document| document["bindings"][0]["overload"] = json!({ "enabled": false }),
    );
    let document = RoutingSettings::default()
        .policy_document()
        .expect("default single");
    assert_eq!(document, expected);
    assert!(document.admissions.is_empty());
    assert_eq!(validated(&document).err(), None);

    let both = [
        limit("load.queued", 8),
        limit("load.active_kv_permille", 800),
    ];
    let mixed = many_routers(RoutingSettings::default())
        .policy_document()
        .expect("many routers");
    if cfg!(feature = "in-process") {
        assert_eq!(
            limits_of(&mixed, "epd"),
            json!({ "load_limits": { "encode": both, "prefill": both, "decode": both } })
        );
    } else {
        assert_eq!(
            limits_of(&mixed, "pd_pair"),
            json!({ "load_limits": { "prefill": both, "decode": both } })
        );
    }
    assert_eq!(mixed.admissions.len(), 1);
    for binding in &mixed.bindings {
        let is_single = binding.plan.unwrap_or_default() == PlanName::Single;
        assert_eq!(binding.admission.is_none(), is_single);
        assert_eq!(binding.overload, None);
    }
    assert_eq!(validated(&mixed).err(), None);
}

#[test]
fn each_overload_flag_turns_on_only_what_it_states() {
    let single_limits = |edit: fn(&mut RoutingSettings)| {
        let mut settings = RoutingSettings::default();
        edit(&mut settings);
        let doc = settings.policy_document().expect("the document");
        assert_eq!(validated(&doc).err(), None);
        limits_of(&doc, "single")
    };
    let queued = |n| limit("load.queued", n);
    let kv = |n| limit("load.active_kv_permille", n);
    assert_eq!(
        single_limits(|s| s.worker_overload_stated = (true, false)),
        json!({ "load_limits": { "single": [queued(8)] } })
    );
    assert_eq!(
        single_limits(|s| s.worker_overload_stated = (false, true)),
        json!({ "load_limits": { "single": [kv(800)] } })
    );
    assert_eq!(
        single_limits(|s| s.worker_overload_stated = (true, true)),
        json!({ "load_limits": { "single": [queued(8), kv(800)] } })
    );
    assert_eq!(
        single_limits(|s| {
            s.worker_overload_waiting_requests = Some(32);
            s.worker_overload_stated = (true, false);
        }),
        json!({ "load_limits": { "single": [queued(32)] } })
    );
    let shed_only = RoutingSettings {
        worker_overload_shed: true,
        ..RoutingSettings::default()
    }
    .policy_document()
    .expect("shed only");
    assert!(shed_only.admissions.is_empty());
    assert_eq!(
        shed_only.bindings[0].overload,
        Some(OverloadSpec {
            enabled: false,
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        })
    );
    let mixed_shed = RoutingSettings {
        mode: pair_mode(None, None),
        worker_overload_shed: true,
        ..RoutingSettings::default()
    }
    .policy_document()
    .expect("mixed HTTP PD shed");
    assert_eq!(mixed_shed.bindings.len(), 2);
    assert_eq!(mixed_shed.admissions.len(), 2);
    assert!(mixed_shed.admissions.contains_key("worker_load_pd_pair"));
    assert!(mixed_shed.admissions.contains_key("worker_load_single"));
    for binding in &mixed_shed.bindings {
        assert_eq!(
            binding.overload,
            Some(OverloadSpec {
                enabled: true,
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            })
        );
    }
}

#[cfg(feature = "in-process")]
#[test]
fn stated_default_thresholds_keep_no_priority_table() {
    let said = protected(Some(8), Some(0.8)).policy_document();
    let applied = validated(&said.expect("the document")).expect("the document validates");
    assert!(!applied.engine().cuts_bands());
}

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
    }
}

/// A limit of none would hold every worker with a report overloaded, so the usage limit is never
/// under one permille.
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
    for (stated, expected_setting) in [
        ((true, false), "worker_overload_waiting_requests"),
        ((false, true), "worker_overload_token_usage"),
    ] {
        let stated_default = beside(RoutingSettings {
            worker_overload_stated: stated,
            ..own.clone()
        });
        assert!(matches!(
            stated_default.policy_document_in_force(&own),
            Err(RoutingSettingsError::UnsupportedSetting { setting, .. })
                if setting == expected_setting
        ));
    }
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

#[test]
fn engine_aware_pd_defaults_follow_the_pools_runtime() {
    fn score_names(doc: &PolicySpec, side: &str) -> Vec<String> {
        doc.profiles[side]
            .score
            .iter()
            .map(|s| s.name().to_owned())
            .collect()
    }
    let grpc_pd = |pd_runtime: Option<&'static str>| RoutingSettings {
        mode: pair_mode(None, None),
        connection_mode: ConnectionModeSetting::Grpc,
        policy: at_flag_defaults("cache_aware"),
        pd_runtime,
        ..RoutingSettings::default()
    };

    // SGLang PD drops worker_load_pd_pair and routes decode by pure least-load.
    let sglang = grpc_pd(Some("sglang")).policy_document().expect("sglang");
    assert!(sglang.admissions.is_empty());
    assert_eq!(sglang.bindings[0].admission, None);
    assert_eq!(
        sglang.bindings[0].overload,
        Some(OverloadSpec {
            enabled: false,
            ..OverloadSpec::default()
        })
    );
    assert_eq!(
        score_names(&sglang, "prefill"),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert!(!sglang.profiles.contains_key("decode"));
    assert_eq!(score_names(&sglang, "least_load"), ["least-load"]);
    assert_eq!(
        sglang.bindings[0].profile,
        Some(ProfileNames::Sides(BTreeMap::from([
            ("prefill".to_owned(), "prefill".to_owned()),
            ("decode".to_owned(), "least_load".to_owned()),
        ])))
    );
    assert_eq!(validated(&sglang).err(), None);

    // Explicit --decode-policy and explicit overload flags remain honored on SGLang PD.
    let sglang_explicit = RoutingSettings {
        mode: pair_mode(None, Some(at_flag_defaults("cache_aware"))),
        worker_overload_stated: (true, false),
        ..grpc_pd(Some("sglang"))
    }
    .policy_document()
    .expect("sglang explicit");
    assert_eq!(
        score_names(&sglang_explicit, "decode"),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert_eq!(
        limits_of(&sglang_explicit, "pd_pair"),
        json!({ "load_limits": { "prefill": [limit("load.queued", 8)], "decode": [limit("load.queued", 8)] } })
    );
    assert_eq!(validated(&sglang_explicit).err(), None);

    // TokenSpeed PD drops worker_load_pd_pair while keeping decode prefix-affinity.
    let tokenspeed = grpc_pd(Some("tokenspeed"))
        .policy_document()
        .expect("tokenspeed");
    assert!(tokenspeed.admissions.is_empty());
    assert_eq!(
        score_names(&tokenspeed, "decode"),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert_eq!(validated(&tokenspeed).err(), None);

    // vLLM PD and unknown/mixed pools retain worker_load_pd_pair and decode prefix-affinity.
    for runtime in [Some("vllm"), Some("mixed"), None] {
        let kept = grpc_pd(runtime).policy_document().expect("kept");
        assert!(kept.admissions.contains_key("worker_load_pd_pair"));
        assert_eq!(
            score_names(&kept, "decode"),
            ["prefix-affinity", "kv-pressure", "least-load"]
        );
        assert_eq!(validated(&kept).err(), None);
    }

    // HTTP PD on SGLang/TokenSpeed also drops its companion single overload limit consistently.
    let http_sglang = RoutingSettings {
        connection_mode: ConnectionModeSetting::Http,
        ..grpc_pd(Some("sglang"))
    }
    .policy_document()
    .expect("http sglang");
    assert_eq!(http_sglang.bindings.len(), 2);
    assert!(http_sglang.admissions.is_empty());
    assert_eq!(validated(&http_sglang).err(), None);

    // Explicit supplied PolicySpec is never altered, and single-pool defaults stay untouched.
    let given = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("pair");
    let defaults = RoutingSettings::default();
    for runtime in [Some("sglang"), Some("tokenspeed"), Some("vllm")] {
        let supplied = RoutingSettings {
            mode: pair_mode(None, None),
            connection_mode: ConnectionModeSetting::Grpc,
            policy_spec: Some(given.clone()),
            pd_runtime: runtime,
            ..defaults.clone()
        };
        assert_eq!(
            supplied.policy_document_in_force(&defaults),
            Ok(given.clone())
        );

        let single = RoutingSettings {
            policy: at_flag_defaults("cache_aware"),
            pd_runtime: runtime,
            ..defaults.clone()
        }
        .policy_document()
        .expect("single");
        let base_single = RoutingSettings {
            policy: at_flag_defaults("cache_aware"),
            ..defaults.clone()
        }
        .policy_document()
        .expect("base single");
        assert_eq!(single, base_single);
    }

    // Non-cache_aware main policy on SGLang PD keeps its own decode profile.
    let sglang_rr = RoutingSettings {
        policy: at_flag_defaults("round_robin"),
        ..grpc_pd(Some("sglang"))
    }
    .policy_document()
    .expect("sglang round_robin");
    assert!(sglang_rr.admissions.is_empty());
    assert_eq!(sglang_rr.profiles["decode"].pick, "round-robin".into());
    assert!(sglang_rr.profiles["decode"].score.is_empty());
    assert_eq!(validated(&sglang_rr).err(), None);

    // Unstated defaults stay omitted under --worker-overload-shed on SGLang/TokenSpeed PD,
    // matching plain single workers; stated thresholds still apply.
    for runtime in [Some("sglang"), Some("tokenspeed")] {
        let shed = RoutingSettings {
            worker_overload_shed: true,
            ..grpc_pd(runtime)
        }
        .policy_document()
        .expect("shed only on engine-aware PD");
        assert!(shed.admissions.is_empty());
        assert_eq!(
            shed.bindings[0].overload,
            Some(OverloadSpec {
                enabled: false,
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            })
        );
        assert_eq!(validated(&shed).err(), None);

        let shed_stated = RoutingSettings {
            worker_overload_shed: true,
            worker_overload_stated: (true, false),
            ..grpc_pd(runtime)
        }
        .policy_document()
        .expect("shed with stated limit on engine-aware PD");
        assert!(shed_stated.admissions.contains_key("worker_load_pd_pair"));
        assert_eq!(
            shed_stated.bindings[0].overload,
            Some(OverloadSpec {
                enabled: true,
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            })
        );
        assert_eq!(validated(&shed_stated).err(), None);
    }
}

#[test]
fn sglang_pd_decode_shortcut_validates_shared_and_profile_settings() {
    let base = || RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: Some(at_flag_defaults("round_robin")),
            decode_policy: None,
        },
        connection_mode: ConnectionModeSetting::Grpc,
        policy: at_flag_defaults("cache_aware"),
        pd_runtime: Some("sglang"),
        ..RoutingSettings::default()
    };

    #[cfg(target_pointer_width = "64")]
    {
        let mut huge_block = at_flag_defaults("cache_aware");
        if let PolicySettings::CacheAware { block_size, .. } = &mut huge_block {
            *block_size = usize::try_from(u32::MAX).expect("u32 fits usize") + 1;
        }
        assert!(matches!(
            RoutingSettings {
                policy: huge_block,
                ..base()
            }
            .policy_document(),
            Err(RoutingSettingsError::UnsupportedSetting {
                setting: "block_size",
                ..
            })
        ));
    }

    let mut hash_no_bounds = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware {
        cache_index,
        cache_boundaries,
        ..
    } = &mut hash_no_bounds
    {
        *cache_index = IndexKind::Hash;
        cache_boundaries.clear();
    }
    assert!(RoutingSettings {
        policy: hash_no_bounds,
        ..base()
    }
    .policy_document()
    .is_err());

    let mut bad_decay = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware { overlap_decay, .. } = &mut bad_decay {
        *overlap_decay = -1.0;
    }
    assert!(RoutingSettings {
        policy: bad_decay,
        ..base()
    }
    .policy_document()
    .is_err());

    let mut prefill_ca = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware { block_size, .. } = &mut prefill_ca {
        *block_size = 16;
    }
    let mut main_ca = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware { block_size, .. } = &mut main_ca {
        *block_size = 32;
    }
    assert!(matches!(
        RoutingSettings {
            mode: pair_mode(Some(prefill_ca), None),
            policy: main_ca,
            ..base()
        }
        .policy_document(),
        Err(RoutingSettingsError::UnsupportedSetting {
            setting: "block_size",
            ..
        })
    ));
}

#[test]
fn sglang_pd_decode_shortcut_still_validates_config_policy() {
    let base = || RoutingSettings {
        mode: pair_mode(Some(at_flag_defaults("round_robin")), None),
        connection_mode: ConnectionModeSetting::Grpc,
        policy: at_flag_defaults("cache_aware"),
        pd_runtime: Some("sglang"),
        ..RoutingSettings::default()
    };

    let mut bad_selection = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware {
        selection_policy, ..
    } = &mut bad_selection
    {
        *selection_policy = Some("another".to_owned());
    }
    let bad_sel_settings = RoutingSettings {
        policy: bad_selection,
        ..base()
    };
    assert!(matches!(
        bad_sel_settings.policy_document(),
        Err(RoutingSettingsError::UnsupportedSetting {
            setting: "selection_policy",
            ..
        })
    ));

    let mut bad_threshold = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware {
        cache_threshold, ..
    } = &mut bad_threshold
    {
        *cache_threshold = 1.5;
    }
    assert!(
        matches!(
            RoutingSettings {
                policy: bad_threshold,
                ..base()
            }
            .policy_document(),
            Err(RoutingSettingsError::Document(_))
        ),
        "out-of-range cache_threshold must fail validation before substituting least-load"
    );

    assert!(
        matches!(
            RoutingSettings {
                worker_warmup_share: 1.5,
                ..base()
            }
            .policy_document(),
            Err(RoutingSettingsError::Document(_))
        ),
        "out-of-range worker_warmup_share must fail validation before substituting least-load"
    );
}
