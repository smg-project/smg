use super::*;

#[test]
fn the_default_policy_without_thresholds_means_random_with_protection_off() {
    assert_eq!(defaults().policy_document(), Ok(preset("random")));
}

#[test]
fn each_policy_name_at_its_flags_defaults_is_its_preset() {
    for name in PRESETS {
        let policy = at_flag_defaults(name);
        assert_eq!(
            policy.name(),
            name,
            "the policy and the preset share one name"
        );
        assert_eq!(
            config(policy).policy_document(),
            Ok(preset(name)),
            "{name} without thresholds"
        );
    }
}

/// The converter replaces a preset's stage at the preset's weight and carries no other parameter,
/// so a preset scorer with parameters must have a weight alone, save `consistent-hash`, which the
/// converter writes whole.
#[test]
fn every_presets_scorer_with_parameters_has_a_weight_alone() {
    for name in PRESETS {
        let form = serde_json::to_value(preset(name)).expect("a document serializes");
        let profiles = form["profiles"].as_object().expect("the profiles");
        for (profile, stages) in profiles {
            for scorer in stages["score"].as_array().into_iter().flatten() {
                let Some(with_parameters) = scorer.as_object() else {
                    continue;
                };
                for (stage, parameters) in with_parameters {
                    if stage == "consistent-hash" {
                        continue;
                    }
                    let named: Vec<&String> = parameters
                        .as_object()
                        .into_iter()
                        .flatten()
                        .map(|(name, _)| name)
                        .collect();
                    assert_eq!(named, ["weight"], "{name}: {profile}: {stage}");
                }
            }
        }
    }
}

#[test]
fn power_of_two_lands_on_the_form_of_its_metric() {
    for (load_metric, form) in [
        (
            LoadMetricSetting::ExpectedWait,
            PowerOfTwoMetric::ExpectedWait,
        ),
        (LoadMetricSetting::Requests, PowerOfTwoMetric::Requests),
        (
            LoadMetricSetting::LeastRequests,
            PowerOfTwoMetric::LeastRequests,
        ),
        (
            LoadMetricSetting::ResidentTokens {
                request_tokens: 512,
            },
            PowerOfTwoMetric::ResidentTokens {
                request_tokens: 512,
            },
        ),
    ] {
        assert_eq!(
            config(PolicySettings::PowerOfTwo { load_metric }).policy_document(),
            Ok(without_thresholds(
                PolicySpec::power_of_two(form).expect("a form of the preset")
            )),
            "{load_metric:?} is the preset in that metric's form"
        );
    }
}

#[test]
fn a_cache_aware_setting_lands_in_the_stage_that_reads_it() {
    let tuned = RoutingSettings {
        policy: PolicySettings::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            balance_prefix_margin_tokens: 1024,
            balance_uncached_credit: true,
            eviction_interval_secs: 60,
            max_tree_size: 16_777_216,
            block_size: 256,
            balance_token_usage_threshold: 0.3,
            overload_token_usage_threshold: 0.9,
            overlap_decay: 0.5,
            selection_temperature: 0.05,
            cache_index: IndexKind::Hash,
            cache_ttl_secs: Some(300),
            cache_boundaries: vec![512, 2048],
            selection_policy: None,
            selection_accounting_ttl_ms: 200,
        },
        worker_warmup_secs: 0,
        worker_warmup_blocks: 2048,
        ..defaults()
    };
    let expected = edited(preset("cache_aware"), |document| {
        document["view"] = json!({ "block_size": 256, "boundaries": [512, 2048] });
        document["index"] = json!({
            "*": { "kind": "hash", "ttl_s": 300, "max_size": 16_777_216, "sweep_s": 60 }
        });
        let profile = &mut document["profiles"]["cache_aware"];
        profile["score"][0] = json!({ "prefix-affinity": {
            "weight": 4.0,
            "threshold": 0.0,
            "temperature": 0.05,
            "accounting_ttl_ms": 200,
            "spill": {
                "abs": 32, "rel": 1.1, "prefix_margin_tokens": 1024, "uncached_credit": true
            },
        }});
        profile["score"][1] = json!({ "kv-pressure": { "spread": 0.3, "ceiling": 0.9 } });
    });
    assert_eq!(tuned.policy_document(), Ok(expected));
}

#[test]
fn cache_aware_default_omits_warmup_slice_while_explicit_tuning_keeps_it() {
    fn names(spec: &PolicySpec) -> Vec<&str> {
        use crate::document::spec::ScoreSpec;
        spec.profiles["cache_aware"]
            .score
            .iter()
            .map(ScoreSpec::name)
            .collect()
    }
    let stock = preset("cache_aware");
    assert_eq!(
        names(&stock),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );

    let plain = config(at_flag_defaults("cache_aware"))
        .policy_document()
        .expect("default cache_aware");
    assert_eq!(
        names(&plain),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );

    let disabled = RoutingSettings {
        worker_warmup_secs: 0,
        ..config(at_flag_defaults("cache_aware"))
    }
    .policy_document()
    .expect("zero warmup secs");
    assert_eq!(
        names(&disabled),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );

    let thin_zero = RoutingSettings {
        worker_warmup_thin_ratio: 0.0,
        ..config(at_flag_defaults("cache_aware"))
    }
    .policy_document()
    .expect("zero thin ratio alone");
    assert_eq!(
        names(&thin_zero),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );

    use crate::document::spec::{ScoreStage, WarmupSliceParams};
    let tuned = RoutingSettings {
        worker_warmup_secs: 45,
        ..config(at_flag_defaults("cache_aware"))
    }
    .policy_document()
    .expect("tuned warmup secs");
    assert_eq!(
        tuned.profiles["cache_aware"].score[0],
        ScoreStage::WarmupSlice(WarmupSliceParams {
            weight: 8.0,
            secs: Some(45),
            ..WarmupSliceParams::default()
        })
        .into()
    );
    assert_eq!(validated(&tuned).err(), None);

    let age_only = RoutingSettings {
        worker_warmup_secs: 45,
        worker_warmup_thin_ratio: 0.0,
        ..config(at_flag_defaults("cache_aware"))
    }
    .policy_document()
    .expect("tuned warmup secs with zero thin ratio");
    assert_eq!(
        names(&age_only),
        [
            "warmup-slice",
            "prefix-affinity",
            "kv-pressure",
            "least-load"
        ]
    );
    assert_eq!(
        age_only.profiles["cache_aware"].score[0],
        ScoreStage::WarmupSlice(WarmupSliceParams {
            weight: 8.0,
            secs: Some(45),
            thin_ratio: Some(0.0),
            ..WarmupSliceParams::default()
        })
        .into()
    );
    assert_eq!(validated(&plain).err(), None);
    assert_eq!(validated(&age_only).err(), None);
}

#[test]
fn invalid_warmup_fractions_fail_spec_validation() {
    let set_threshold = |s: &mut RoutingSettings, v| {
        if let PolicySettings::CacheAware {
            cache_threshold, ..
        } = &mut s.policy
        {
            *cache_threshold = v;
        }
    };
    type Set = fn(&mut RoutingSettings, f32);
    let setters: [(&str, Set); 3] = [
        ("share", |s, v| s.worker_warmup_share = v),
        ("thin_ratio", |s, v| s.worker_warmup_thin_ratio = v),
        ("miss_share", set_threshold),
    ];
    for bad in [-0.1_f32, 1.5] {
        for (field, set) in setters {
            for hash in [false, true] {
                let mut policy = at_flag_defaults("cache_aware");
                if hash {
                    if let PolicySettings::CacheAware {
                        cache_index,
                        cache_boundaries,
                        ..
                    } = &mut policy
                    {
                        *cache_index = IndexKind::Hash;
                        *cache_boundaries = vec![512];
                    }
                }
                let mut settings = config(policy);
                set(&mut settings, bad);
                let document = settings
                    .policy_document()
                    .expect("emits invalid slice for spec validation");
                let json = serde_json::to_string(&document).expect("serializes");
                let roundtripped: PolicySpec = serde_json::from_str(&json).expect("deserializes");
                let err = validated(&roundtripped)
                    .expect_err("spec validation must reject out-of-range warmup fraction");
                assert_eq!(
                    err.field_path(),
                    format!("profiles.cache_aware.score[0].warmup-slice.{field}"),
                    "{field} = {bad} (hash={hash}): {err}"
                );
            }
        }
    }
}

#[test]
fn non_finite_warmup_and_cache_fractions_are_refused_before_planning() {
    let set_threshold = |s: &mut RoutingSettings, v| {
        if let PolicySettings::CacheAware {
            cache_threshold, ..
        } = &mut s.policy
        {
            *cache_threshold = v;
        }
    };
    type Set = fn(&mut RoutingSettings, f32);
    let setters: [(&str, Set); 3] = [
        ("worker_warmup_share", |s, v| s.worker_warmup_share = v),
        ("worker_warmup_thin_ratio", |s, v| {
            s.worker_warmup_thin_ratio = v;
        }),
        ("cache_threshold", set_threshold),
    ];
    let hash_cache = || {
        let mut policy = at_flag_defaults("cache_aware");
        if let PolicySettings::CacheAware {
            cache_index,
            cache_boundaries,
            ..
        } = &mut policy
        {
            *cache_index = IndexKind::Hash;
            *cache_boundaries = vec![512];
        }
        policy
    };
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (setting, set) in setters {
            let bases = [
                ("tree", config(at_flag_defaults("cache_aware"))),
                ("hash", config(hash_cache())),
                (
                    "http_pd",
                    RoutingSettings {
                        mode: pair_mode(
                            Some(at_flag_defaults("round_robin")),
                            Some(at_flag_defaults("round_robin")),
                        ),
                        connection_mode: ConnectionModeSetting::Http,
                        policy: at_flag_defaults("cache_aware"),
                        ..defaults()
                    },
                ),
            ];
            for (kind, mut settings) in bases {
                set(&mut settings, bad);
                let result = settings.policy_document();
                assert!(
                    matches!(
                        &result,
                        Err(RoutingSettingsError::UnsupportedSetting {
                            setting: named,
                            reason: "must be a finite number",
                            ..
                        }) if *named == setting
                    ),
                    "{kind} {setting} = {bad}: got {result:?}"
                );
            }
        }
        let mut bad_cache = at_flag_defaults("cache_aware");
        if let PolicySettings::CacheAware {
            cache_threshold, ..
        } = &mut bad_cache
        {
            *cache_threshold = bad;
        }
        let rr = at_flag_defaults("round_robin");
        let overrides = [
            (
                "prefill_policy",
                pair_mode(Some(bad_cache.clone()), Some(rr.clone())),
            ),
            (
                "decode_policy",
                pair_mode(Some(rr.clone()), Some(bad_cache.clone())),
            ),
            (
                "encode_policy",
                ModeSettings::EncodePrefillDecode {
                    encode_policy: Some(bad_cache),
                    prefill_policy: Some(rr.clone()),
                    decode_policy: Some(rr.clone()),
                },
            ),
        ];
        for (side, mode) in overrides {
            let settings = RoutingSettings {
                mode,
                policy: rr.clone(),
                ..defaults()
            };
            let result = settings.policy_document();
            assert!(
                matches!(
                    &result,
                    Err(RoutingSettingsError::UnsupportedSetting {
                        setting: "cache_threshold",
                        reason: "must be a finite number",
                        ..
                    })
                ),
                "{side} cache_threshold = {bad}: got {result:?}"
            );
        }
    }
}

#[test]
fn invalid_warmup_fraction_in_http_pd_fails_validation_instead_of_dropping_single() {
    let settings = RoutingSettings {
        mode: pair_mode(
            Some(at_flag_defaults("round_robin")),
            Some(at_flag_defaults("round_robin")),
        ),
        connection_mode: ConnectionModeSetting::Http,
        policy: at_flag_defaults("cache_aware"),
        worker_warmup_share: 1.5,
        ..defaults()
    };
    let document = settings
        .policy_document()
        .expect("translation preserves both bindings so spec validation rejects the share");
    assert_eq!(
        document.bindings.len(),
        2,
        "single-request binding must not be dropped"
    );
    let err =
        validated(&document).expect_err("spec validation must reject worker_warmup_share = 1.5");
    assert_eq!(
        err.field_path(),
        "profiles.cache_aware.score[0].warmup-slice.share"
    );
}

#[test]
fn the_settings_write_an_overlap_decay_under_the_tree_index_alone() {
    let decayed = |index: IndexKind, decay: f32| {
        let mut policy = at_flag_defaults("cache_aware");
        if let PolicySettings::CacheAware {
            overlap_decay,
            cache_index,
            cache_boundaries,
            ..
        } = &mut policy
        {
            *overlap_decay = decay;
            if index == IndexKind::Hash {
                *cache_boundaries = vec![512, 2048];
            }
            *cache_index = index;
        }
        config(policy)
            .policy_document()
            .expect("the settings' document")
    };
    let written = |document: &PolicySpec| {
        let form = serde_json::to_value(document).expect("a document serializes");
        form["profiles"]["cache_aware"]["score"]
            .as_array()
            .into_iter()
            .flatten()
            .find_map(|scorer| scorer.get("prefix-affinity"))
            .and_then(|stage| stage.get("decay"))
            .cloned()
    };
    let undecayed = decayed(IndexKind::Hash, 0.0);
    assert_eq!(written(&undecayed), None);
    for decay in [0.01, 0.5, 1.0] {
        let hashed = decayed(IndexKind::Hash, decay);
        assert_eq!(
            hashed, undecayed,
            "beside a hash index a decay of {decay} writes the document of none"
        );
        assert_eq!(validated(&hashed).err(), None, "{decay}");
        let treed = decayed(IndexKind::Tree, decay);
        assert_eq!(
            written(&treed),
            Some(json!(decay)),
            "under the tree index a decay of {decay} lands in the stage"
        );
    }
    assert_eq!(written(&decayed(IndexKind::Tree, 0.0)), None);
}

#[test]
fn the_settings_of_the_other_policies_land_in_their_stages() {
    let least_load = config(PolicySettings::LeastLoad {
        kv_pressure_weight: 0.3,
        mean_prefill_tokens: 1024,
        default_throughput: 2000.0,
    });
    assert_eq!(
        least_load.policy_document(),
        Ok(edited(preset("least_load"), |document| {
            document["profiles"]["least_load"]["score"][0] =
                json!({ "least-load": { "kv_pressure_weight": 0.3 } });
        })),
        "one setting off its default is the one parameter written"
    );
    let bucket = config(PolicySettings::Bucket {
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.5,
        bucket_adjust_interval_secs: 10,
    });
    assert_eq!(
        bucket.policy_document(),
        Ok(edited(preset("bucket"), |document| {
            document["profiles"]["bucket"]["score"][0] =
                json!({ "bucket": { "abs_threshold": 32, "adjust_interval_s": 10 } });
        })),
    );
    let prefix_hash = config(PolicySettings::PrefixHash {
        prefix_token_count: 512,
        load_factor: 1.5,
        balance_abs_threshold: 4,
        cache_boundaries: vec![256, 1024, 4096],
    });
    assert_eq!(
        prefix_hash.policy_document(),
        Ok(edited(preset("prefix_hash"), |document| {
            document["view"]["boundaries"] = json!([256, 1024, 4096]);
            document["profiles"]["prefix_hash"]["score"][0] = json!({ "consistent-hash": {
                "weight": 8.0,
                "prefix_tokens": 512,
                "bounded_load": { "factor": 1.5, "abs_margin": 4 },
            }});
        })),
    );
}

#[test]
fn a_number_past_the_documents_range_is_refused() {
    let for_ever = config(PolicySettings::Manual {
        eviction_interval_secs: 60,
        max_idle_secs: u64::from(u32::MAX),
        assignment_mode: Assignment::Random,
    });
    assert_eq!(refusal(&for_ever).0, "max_idle_secs");
    let wide = config(PolicySettings::PowerOfTwo {
        load_metric: LoadMetricSetting::ResidentTokens {
            request_tokens: u64::from(u32::MAX) + 1,
        },
    });
    assert_eq!(refusal(&wide).0, "load_metric.request_tokens");
}

#[test]
fn a_balance_threshold_past_the_documents_width_lands_as_its_largest_number() {
    let never = usize::MAX;
    let bucket = config(PolicySettings::Bucket {
        balance_abs_threshold: never,
        balance_rel_threshold: 1.5,
        bucket_adjust_interval_secs: 5,
    });
    let prefix_hash = config(PolicySettings::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: never,
        cache_boundaries: Vec::new(),
    });
    let cache_aware = config(cache_aware(0.3, never, 1.5, 120, 67_108_864));
    for (config, at) in [
        (bucket, "/profiles/bucket/score/0/bucket/abs_threshold"),
        (
            prefix_hash,
            "/profiles/prefix_hash/score/0/consistent-hash/bounded_load/abs_margin",
        ),
        (
            cache_aware,
            "/profiles/cache_aware/score/0/prefix-affinity/spill/abs",
        ),
    ] {
        let document = config.policy_document().expect("a document");
        let written = serde_json::to_value(&document).expect("a written form");
        assert_eq!(written.pointer(at), Some(&json!(u32::MAX)), "{at}");
        assert_eq!(validated(&document).err(), None, "{at}");
    }
}

#[test]
fn a_hash_index_the_configuration_never_sweeps_keeps_its_size() {
    let mut policy = cache_aware(0.3, 64, 1.5, 0, 67_108_864);
    if let PolicySettings::CacheAware {
        cache_index,
        cache_boundaries,
        ..
    } = &mut policy
    {
        *cache_index = IndexKind::Hash;
        *cache_boundaries = vec![512, 2048];
    }
    let document = config(policy).policy_document().expect("a document");
    assert_eq!(
        document.index.get("*"),
        Some(&IndexSpec {
            kind: IndexKind::Hash,
            ttl_s: None,
            max_size: 67_108_864,
            sweep_s: u32::MAX,
            peer_reads: None,
        })
    );
    assert_eq!(validated(&document).err(), None);
}

#[test]
fn an_index_the_configuration_never_sweeps_is_never_trimmed() {
    let swept_every = |secs| cache_aware(0.3, 64, 1.5, secs, 67_108_864);
    let unswept = config(swept_every(0));
    let document = unswept.policy_document().expect("a document");
    assert_eq!(
        document.index.get("*"),
        Some(&IndexSpec {
            max_size: u64::MAX,
            sweep_s: u32::MAX,
            ..IndexSpec::default()
        })
    );
    assert_eq!(validated(&document).err(), None);
    let swept = config(cache_aware(0.3, 64, 1.5, 60, 1024))
        .policy_document()
        .expect("a document");
    assert_eq!(
        swept.index.get("*"),
        Some(&IndexSpec {
            max_size: 1024,
            sweep_s: 60,
            ..IndexSpec::default()
        })
    );

    let sides = RoutingSettings {
        mode: pair_mode(Some(swept_every(0)), Some(swept_every(60))),
        ..config(PolicySettings::RoundRobin)
    };
    assert_eq!(
        refusal(&sides).1,
        r#"["tree",null,67108864,0] and ["tree",null,67108864,60]"#
    );
}

#[test]
fn non_finite_policy_and_overload_floats_are_refused_before_planning() {
    let assert_refused = |settings: RoutingSettings, expected: &str, shown: &str| {
        let result = settings.policy_document();
        assert!(
            matches!(
                &result,
                Err(RoutingSettingsError::UnsupportedSetting {
                    setting,
                    value,
                    reason: "must be a finite number",
                }) if *setting == expected && value == shown
            ),
            "{expected} = {shown}: got {result:?}"
        );
    };
    let http_pd_with = |policy: PolicySettings| RoutingSettings {
        mode: pair_mode(
            Some(at_flag_defaults("round_robin")),
            Some(at_flag_defaults("round_robin")),
        ),
        connection_mode: ConnectionModeSetting::Http,
        policy,
        ..defaults()
    };

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let shown = bad.to_string();
        let bad32 = bad as f32;
        for settings in [
            RoutingSettings {
                worker_overload_token_usage: Some(bad),
                ..defaults()
            },
            RoutingSettings {
                worker_overload_token_usage: Some(bad),
                ..http_pd_with(at_flag_defaults("round_robin"))
            },
        ] {
            assert_refused(settings, "worker_overload_token_usage", &shown);
        }

        let cases: Vec<(&str, PolicySettings)> = vec![
            (
                "kv_pressure_weight",
                PolicySettings::LeastLoad {
                    kv_pressure_weight: bad,
                    mean_prefill_tokens: 1024,
                    default_throughput: 2000.0,
                },
            ),
            (
                "default_throughput",
                PolicySettings::LeastLoad {
                    kv_pressure_weight: 0.15,
                    mean_prefill_tokens: 1024,
                    default_throughput: bad,
                },
            ),
            (
                "load_factor",
                PolicySettings::PrefixHash {
                    prefix_token_count: 256,
                    load_factor: bad,
                    balance_abs_threshold: 10,
                    cache_boundaries: Vec::new(),
                },
            ),
            (
                "balance_rel_threshold",
                PolicySettings::Bucket {
                    balance_abs_threshold: 32,
                    balance_rel_threshold: bad32,
                    bucket_adjust_interval_secs: 5,
                },
            ),
            (
                "balance_rel_threshold",
                cache_aware(0.5, 32, bad32, 30, 10_000),
            ),
            ("balance_token_usage_threshold", {
                let mut p = at_flag_defaults("cache_aware");
                if let PolicySettings::CacheAware {
                    balance_token_usage_threshold,
                    ..
                } = &mut p
                {
                    *balance_token_usage_threshold = bad32;
                }
                p
            }),
            ("overload_token_usage_threshold", {
                let mut p = at_flag_defaults("cache_aware");
                if let PolicySettings::CacheAware {
                    overload_token_usage_threshold,
                    ..
                } = &mut p
                {
                    *overload_token_usage_threshold = bad32;
                }
                p
            }),
            ("overlap_decay", {
                let mut p = at_flag_defaults("cache_aware");
                if let PolicySettings::CacheAware { overlap_decay, .. } = &mut p {
                    *overlap_decay = bad32;
                }
                p
            }),
            ("overlap_decay", {
                let mut p = at_flag_defaults("cache_aware");
                if let PolicySettings::CacheAware {
                    overlap_decay,
                    cache_index,
                    cache_boundaries,
                    ..
                } = &mut p
                {
                    *overlap_decay = bad32;
                    *cache_index = IndexKind::Hash;
                    *cache_boundaries = vec![512];
                }
                p
            }),
            ("selection_temperature", {
                let mut p = at_flag_defaults("cache_aware");
                if let PolicySettings::CacheAware {
                    selection_temperature,
                    ..
                } = &mut p
                {
                    *selection_temperature = bad32;
                }
                p
            }),
        ];
        let rr = at_flag_defaults("round_robin");
        for (setting, policy) in cases {
            assert_refused(config(policy.clone()), setting, &shown);
            assert_refused(http_pd_with(policy.clone()), setting, &shown);
            for mode in [
                pair_mode(Some(policy.clone()), Some(rr.clone())),
                pair_mode(Some(rr.clone()), Some(policy.clone())),
                ModeSettings::EncodePrefillDecode {
                    encode_policy: Some(policy.clone()),
                    prefill_policy: Some(rr.clone()),
                    decode_policy: Some(rr.clone()),
                },
            ] {
                assert_refused(
                    RoutingSettings {
                        mode,
                        policy: rr.clone(),
                        ..defaults()
                    },
                    setting,
                    &shown,
                );
            }
        }
    }
}

#[test]
fn least_load_f64_narrowing_refuses_overflow_and_nonzero_underflow() {
    use crate::document::spec::{ScoreSpec, ScoreStage};
    let http_pd_with = |policy: PolicySettings| RoutingSettings {
        mode: pair_mode(
            Some(at_flag_defaults("round_robin")),
            Some(at_flag_defaults("round_robin")),
        ),
        connection_mode: ConnectionModeSetting::Http,
        policy,
        ..defaults()
    };
    let just_over_f32_max = 3.402_823_567_797_336_6e38_f64;
    for bad in [
        1e40_f64,
        -1e40_f64,
        just_over_f32_max,
        1e-50_f64,
        -1e-50_f64,
    ] {
        let shown = bad.to_string();
        for (expected, policy) in [
            (
                "kv_pressure_weight",
                PolicySettings::LeastLoad {
                    kv_pressure_weight: bad,
                    mean_prefill_tokens: 1024,
                    default_throughput: 2000.0,
                },
            ),
            (
                "default_throughput",
                PolicySettings::LeastLoad {
                    kv_pressure_weight: 0.15,
                    mean_prefill_tokens: 1024,
                    default_throughput: bad,
                },
            ),
        ] {
            for settings in [config(policy.clone()), http_pd_with(policy)] {
                let result = settings.policy_document();
                assert!(
                    matches!(
                        &result,
                        Err(RoutingSettingsError::UnsupportedSetting {
                            setting,
                            value,
                            reason: "past the document's range",
                        }) if *setting == expected && value == &shown
                    ),
                    "{expected} = {shown}: got {result:?}"
                );
            }
        }
    }

    let min_subnormal = f32::from_bits(1);
    for (kv, prefill, tp) in [
        (0.0_f64, 1024_u32, f64::from(min_subnormal)),
        (-0.0_f64, 2048_u32, 2000.0_f64),
        (f64::from(min_subnormal), 1024_u32, f64::from(f32::MAX)),
        (f64::from(f32::MAX), 1024_u32, 2000.0_f64),
    ] {
        let doc = config(PolicySettings::LeastLoad {
            kv_pressure_weight: kv,
            mean_prefill_tokens: prefill,
            default_throughput: tp,
        })
        .policy_document()
        .expect("in-range f32 values must translate");
        assert_eq!(validated(&doc).err(), None, "kv={kv}, tp={tp}");
        let json = serde_json::to_string(&doc).expect("serializes");
        let roundtripped: PolicySpec = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(roundtripped, doc, "kv={kv}, tp={tp}");
        let ScoreSpec::Params(ScoreStage::LeastLoad(params)) = &doc.profiles["least_load"].score[0]
        else {
            panic!("expected least-load params stage");
        };
        assert_eq!(params.kv_pressure_weight, Some(kv as f32));
        let expected_prefill = (prefill != 1024).then_some(prefill);
        assert_eq!(params.mean_prefill_tokens, expected_prefill);
        let expected_tp = (tp as f32 != 2000.0).then_some(tp as f32);
        assert_eq!(params.default_throughput, expected_tp);
    }

    let invalid_finite = config(PolicySettings::LeastLoad {
        kv_pressure_weight: -0.1,
        mean_prefill_tokens: 1024,
        default_throughput: 0.0,
    })
    .policy_document()
    .expect("in-range finite invalid values defer to spec validation");
    let err = validated(&invalid_finite).expect_err("spec validation rejects negative weight");
    assert_eq!(
        err.field_path(),
        "profiles.least_load.score[0].least-load.kv_pressure_weight"
    );
}
