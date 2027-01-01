use smg_grand_central::{
    document::{OverloadSpec, PlanName, ShadowSpec, PRESETS},
    engine::{Candidate, Constraints, Filter, Phase, RequestFacts},
};

use super::*;
use crate::config::test_support::with_flag_limits;

fn config(policy: PolicyConfig) -> RouterConfig {
    RouterConfig {
        policy,
        ..RouterConfig::default()
    }
}

/// The policy of a preset's name with every setting at its flag's default.
fn at_flag_defaults(name: &str) -> PolicyConfig {
    match name {
        "random" => PolicyConfig::Random,
        "round_robin" => PolicyConfig::RoundRobin,
        "passthrough" => PolicyConfig::Passthrough,
        "consistent_hashing" => PolicyConfig::ConsistentHashing,
        "cache_aware" => PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864),
        "power_of_two" => PolicyConfig::PowerOfTwo {
            load_metric: PowerOfTwoLoadMetric::ExpectedWait,
        },
        "least_load" => PolicyConfig::LeastLoad {
            kv_pressure_weight: 0.15,
            mean_prefill_tokens: 1024,
            default_throughput: 2000.0,
        },
        "bucket" => PolicyConfig::Bucket {
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            bucket_adjust_interval_secs: 5,
        },
        "manual" => PolicyConfig::Manual {
            eviction_interval_secs: 60,
            max_idle_secs: 14_400,
            assignment_mode: ManualAssignmentMode::Random,
        },
        "prefix_hash" => PolicyConfig::PrefixHash {
            prefix_token_count: 256,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: Vec::new(),
        },
        other => {
            panic!("the controller has a preset this module converts no policy to: {other}")
        }
    }
}

fn preset(name: &str) -> PolicySpec {
    PolicySpec::preset(name).expect("a preset of this build")
}

#[test]
fn each_default_policy_writes_its_preset_with_the_flag_limits() {
    for name in PRESETS {
        let policy = at_flag_defaults(name);
        assert_eq!(
            policy.name(),
            name,
            "the policy and the preset share one name"
        );
        assert_eq!(
            config(policy).policy_document(),
            Ok(with_flag_limits(preset(name))),
            "{name}"
        );
    }
}

/// The policy a classic registry builds from a name alone (`PolicyFactory::create_by_name`), as
/// a configuration: each type at the settings it builds itself with. A worker's `policy` label
/// carries a name and no setting, so a labelled model runs these. Each record is taken apart
/// with no `..`: a setting added to a type does not build until this case carries it.
fn built_by_name(name: &str) -> PolicyConfig {
    use crate::policies::{
        expected_wait::{
            DEFAULT_KV_PRESSURE_WEIGHT, DEFAULT_MEAN_PREFILL_TOKENS, DEFAULT_THROUGHPUT,
        },
        BucketConfig, CacheAwareConfig, ManualConfig, PrefixHashConfig,
    };

    match name {
        "random" => PolicyConfig::Random,
        "round_robin" => PolicyConfig::RoundRobin,
        "passthrough" => PolicyConfig::Passthrough,
        "consistent_hashing" => PolicyConfig::ConsistentHashing,
        "power_of_two" => PolicyConfig::PowerOfTwo {
            load_metric: PowerOfTwoLoadMetric::default(),
        },
        "least_load" => PolicyConfig::LeastLoad {
            kv_pressure_weight: DEFAULT_KV_PRESSURE_WEIGHT,
            mean_prefill_tokens: DEFAULT_MEAN_PREFILL_TOKENS,
            default_throughput: DEFAULT_THROUGHPUT,
        },
        "cache_aware" => {
            let CacheAwareConfig {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                balance_prefix_margin_tokens,
                balance_uncached_credit,
                eviction_interval_secs,
                max_tree_size,
                block_size,
                balance_token_usage_threshold,
                overload_token_usage_threshold,
                overlap_decay,
                selection_temperature,
                cache_index,
                cache_ttl_secs,
                cache_boundaries,
                selection_policy,
                selection_accounting_ttl_ms,
            } = CacheAwareConfig::default();
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                balance_prefix_margin_tokens,
                balance_uncached_credit,
                eviction_interval_secs,
                max_tree_size,
                block_size,
                balance_token_usage_threshold,
                overload_token_usage_threshold,
                overlap_decay,
                selection_temperature,
                cache_index,
                cache_ttl_secs,
                cache_boundaries,
                selection_policy,
                selection_accounting_ttl_ms,
            }
        }
        "bucket" => {
            let BucketConfig {
                balance_abs_threshold,
                balance_rel_threshold,
                bucket_adjust_interval_secs,
            } = BucketConfig::default();
            PolicyConfig::Bucket {
                balance_abs_threshold,
                balance_rel_threshold,
                bucket_adjust_interval_secs,
            }
        }
        "manual" => {
            let ManualConfig {
                eviction_interval_secs,
                max_idle_secs,
                assignment_mode,
            } = ManualConfig::default();
            PolicyConfig::Manual {
                eviction_interval_secs,
                max_idle_secs,
                assignment_mode,
            }
        }
        "prefix_hash" => {
            let PrefixHashConfig {
                prefix_token_count,
                load_factor,
                balance_abs_threshold,
                cache_boundaries,
            } = PrefixHashConfig::default();
            PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor,
                balance_abs_threshold,
                cache_boundaries,
            }
        }
        other => panic!("no policy is built by the name {other}"),
    }
}

/// `PolicySettings::of_label` says each of the ten names of a worker's `policy` label at the
/// settings a classic registry builds it with, number for number: red where they part. For
/// `cache_aware` and `bucket` these are not the name's preset: the flags' defaults are other
/// numbers.
#[tokio::test]
async fn a_label_of_each_name_says_the_policy_a_classic_registry_builds_by_that_name() {
    use crate::policies::PolicyFactory;

    let mut parted = Vec::new();
    for name in PRESETS {
        let built = PolicyFactory::create_by_name(name);
        assert!(built.is_some_and(|policy| policy.name() == name), "{name}");
        let by_name = policy_settings(&built_by_name(name));
        assert_eq!(
            PolicySettings::of_label(name),
            Some(by_name.clone()),
            "{name}"
        );
        if by_name != policy_settings(&at_flag_defaults(name)) {
            parted.push(name);
        }
    }
    assert_eq!(parted, ["cache_aware", "bucket"]);
}

/// With labels, each label's model is placed by a profile named for its policy, ahead of every
/// model's binding; every other model by the settings' own. A refused label answers its reason
/// and no spec.
#[test]
fn a_label_places_its_model_by_the_profile_of_its_policy() {
    let labels = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(model, policy)| ((*model).to_owned(), (*policy).to_owned()))
            .collect()
    };
    let settings = config(PolicyConfig::RoundRobin);
    let stock = StageRegistry::builtin();
    assert_eq!(
        settings.policy_document_with_labels(&labels(&[])),
        settings.policy_document()
    );
    let (_, checked) = settings
        .hosted_policy_with_labels(&labels(&[("llama", "cache_aware")]), 7, &stock)
        .expect("a label that builds");
    assert_eq!(checked.generation(), 7);
    let placing = |model| {
        let (_, profile) = checked.engine().profile_for(model, Phase::Single)?;
        Some(profile.name.as_str())
    };
    let own = RoutingSettings::label_profile("cache_aware", "llama");
    assert_eq!(placing("llama"), Some(own.as_str()));
    assert_eq!(placing("qwen"), Some("round_robin"));

    let refused = settings
        .hosted_policy_with_labels(&labels(&[("llama*", "cache_aware")]), 8, &stock)
        .expect_err("a model's id that holds a `*` names no binding");
    assert!(refused.starts_with("a binding reads a `*`"), "{refused}");
    assert!(!refused.contains("llama"), "{refused}");
}

/// The document answered beside a checked spec is the one the spec was checked from: the
/// builder's own with the same labels, under the spec's number.
#[test]
fn a_checked_spec_is_answered_with_the_document_it_was_checked_from() {
    let labels = BTreeMap::from([("llama".to_owned(), "cache_aware".to_owned())]);
    let settings = config(PolicyConfig::RoundRobin);
    let (document, checked) = settings
        .hosted_policy_with_labels(&labels, 7, &StageRegistry::builtin())
        .expect("a label that builds");
    let mut built = settings
        .policy_document_with_labels(&labels)
        .expect("the same label builds");
    built.generation = 7;
    assert_eq!(document, built);
    assert_eq!(checked.generation(), document.generation);
}

/// The comparison with a supplied document reads the gateway's own default configuration.
#[test]
fn a_given_document_wins_where_no_routing_setting_is_set() {
    for (mode, document) in [
        (RouterConfig::default().mode, preset("round_robin")),
        (
            RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
            },
            PolicySpec::pair_presets("round_robin", "random").expect("paired presets"),
        ),
    ] {
        let config = RouterConfig {
            mode,
            policy_spec: Some(document.clone()),
            ..RouterConfig::default()
        };
        assert_eq!(config.policy_document_in_force(), Ok(document));
    }
}

/// A binding's `overload` block that says `enabled` and `shed`.
fn block(enabled: bool, shed: bool) -> OverloadSpec {
    let mut overload = OverloadSpec::default();
    overload.enabled = enabled;
    overload.shed_when_all_vetoed = shed;
    overload
}

/// The stock document with one binding for each of `blocks`, under that `overload` block or
/// none: the last binding is the stock one, and each before it matches a model of its own.
fn bound(blocks: &[Option<OverloadSpec>]) -> PolicySpec {
    let mut document = preset("round_robin");
    let stock = document.bindings.remove(0);
    let ahead = blocks.len().saturating_sub(1);
    document.bindings = blocks
        .iter()
        .enumerate()
        .map(|(at, block)| {
            let mut binding = stock.clone();
            if at < ahead {
                binding.matcher.model = format!("model-{at}");
            }
            binding.overload = block.clone();
            binding
        })
        .collect();
    document
}

/// A gateway that runs `document` under Grand Central, every routing setting at its default.
fn supplied(document: PolicySpec) -> RouterConfig {
    RouterConfig {
        grand_central: true,
        policy_spec: Some(document),
        ..RouterConfig::default()
    }
}

/// The shed word of a supplied document Grand Central runs is its bindings' (no block: the
/// block's default); with the option off or no document, the configuration's own. The block's
/// switch is not read.
#[test]
fn a_supplied_documents_shed_word_is_the_one_in_force() {
    let own = RouterConfig {
        worker_overload_shed: true,
        ..RouterConfig::default()
    };
    assert!(!RouterConfig::default().shed_word_in_force());
    assert!(own.shed_word_in_force());
    assert_eq!(own.supplied_shed_word(), Ok(None));

    for (blocks, said) in [
        (vec![None], false),
        (vec![Some(block(false, false))], false),
        (vec![Some(block(true, true))], true),
        (
            vec![Some(block(false, true)), Some(block(true, true))],
            true,
        ),
        (
            vec![Some(block(false, false)), Some(block(true, false))],
            false,
        ),
    ] {
        let config = supplied(bound(&blocks));
        assert_eq!(config.supplied_shed_word(), Ok(Some(said)), "{blocks:?}");
        assert_eq!(config.shed_word_in_force(), said, "{blocks:?}");
        // With the option off the document is not read.
        let off = RouterConfig {
            grand_central: false,
            ..config
        };
        assert!(!off.shed_word_in_force());
        assert_eq!(off.supplied_shed_word(), Ok(None));
    }
    // Bindings that differ on the word are refused by the path of the
    // first that differs, and the configuration's own word is read.
    let differs = RouterConfig {
        worker_overload_shed: true,
        ..supplied(bound(&[None, Some(block(true, true))]))
    };
    assert_eq!(
        differs.supplied_shed_word(),
        Err("bindings[1].overload.shed_when_all_vetoed = true is not the false bindings[0] says, by its block or the block's default: a gateway's routes read one shed word for the process, so the bindings of its document say one word".to_owned())
    );
    assert!(differs.shed_word_in_force());
}

/// The reference walk of a pushed document's shed word, for the case below.
fn walked(document: &PolicySpec) -> Result<bool, String> {
    let stock = OverloadSpec::default().shed_when_all_vetoed;
    let mut words = document.bindings.iter().map(|binding| {
        binding
            .overload
            .as_ref()
            .map_or(stock, |block| block.shed_when_all_vetoed)
    });
    let first = words.next().unwrap_or(stock);
    match (1..).zip(words).find(|(_, word)| *word != first) {
        Some((at, word)) => Err(overload_word_differs(
            at,
            "shed_when_all_vetoed",
            word,
            ONE_SHED_WORD,
        )),
        None => Ok(first),
    }
}

/// A pushed document's shed word is its own answer (`PolicySpec::shed_word`), in this gateway's
/// words where bindings differ, and equals `walked`'s over the two cases above and a document
/// with no binding.
#[test]
fn a_pushed_documents_shed_word_is_the_one_the_gateways_walk_gave() {
    let mut bare = preset("round_robin");
    bare.bindings.clear();
    let documents = [
        bound(&[None]),
        bound(&[Some(block(false, false))]),
        bound(&[Some(block(true, true))]),
        bound(&[Some(block(false, true)), Some(block(false, true))]),
        bound(&[None, Some(block(true, false)), None]),
        bound(&[None, Some(block(true, true)), Some(block(false, true))]),
        bound(&[Some(block(false, false)), Some(block(false, false)), None]),
        bound(&[Some(block(true, true)), None]),
        bound(&[None, Some(block(false, true))]),
        bound(&[Some(block(false, false)), None]),
        bound(&[Some(block(true, true)), Some(block(true, true)), None]),
        bare,
    ];
    let answers: Vec<_> = documents.iter().map(walked).collect();
    for (document, answer) in documents.iter().zip(&answers) {
        let blocks: Vec<_> = document
            .bindings
            .iter()
            .map(|binding| &binding.overload)
            .collect();
        assert_eq!(&RouterConfig::shed_word_of(document), answer, "{blocks:?}");
    }
    // Every answer is among them: each word, and a refusal by its path.
    assert!(answers.contains(&Ok(false)) && answers.contains(&Ok(true)));
    let refused: Vec<_> = answers
        .iter()
        .filter_map(|answer| answer.clone().err())
        .collect();
    assert_eq!(refused.len(), 4, "{refused:?}");
    assert_eq!(
        refused.last().map(String::as_str),
        Some("bindings[2].overload.shed_when_all_vetoed = false is not the true bindings[0] says, by its block or the block's default: a gateway's routes read one shed word for the process, so the bindings of its document say one word")
    );
}

/// A supplied document's overload thresholds off their default are refused by name; at their
/// defaults they say the document of a gateway that sets none, so the supplied one is in force.
#[test]
fn an_overload_threshold_off_its_default_beside_a_document_is_refused() {
    let given = preset("round_robin");
    assert_eq!(
        supplied(given.clone()).policy_document_in_force(),
        Ok(given.clone())
    );
    for (waiting, usage) in [(Some(32), Some(0.8)), (Some(8), None), (None, None)] {
        let beside = RouterConfig {
            worker_overload_waiting_requests: waiting,
            worker_overload_token_usage: usage,
            ..supplied(given.clone())
        };
        let refused = beside.policy_document_in_force();
        assert!(
            matches!(
                &refused,
                Err(RoutingSettingsError::UnsupportedSetting { .. })
            ),
            "{waiting:?} and {usage:?}: {refused:?}"
        );
    }
}

#[test]
fn the_pin_to_an_engine_of_a_grouped_worker_moves_no_document() {
    // The dispatch pins a sticky key behind the decision, on the worker
    // the decision names: the document is the same with the pin on.
    let pinned = RouterConfig {
        grouped_dp_sticky: GroupedDpSticky::Hash,
        ..config(PolicyConfig::RoundRobin)
    };
    let printed = with_flag_limits(preset("round_robin"));
    assert_eq!(pinned.policy_document(), Ok(printed.clone()));
    assert_eq!(pinned.policy_document_in_force(), Ok(printed));
    // The pin reads the gateway's own key, and a supplied document names
    // its own key sources: beside one the pin is refused by its name.
    let given = RouterConfig {
        grouped_dp_sticky: GroupedDpSticky::Hash,
        policy_spec: Some(preset("least_load")),
        ..RouterConfig::default()
    };
    assert_eq!(
        given.policy_document_in_force(),
        Err(RoutingSettingsError::UnsupportedSetting {
            setting: "grouped_dp_sticky",
            value: "hash".to_owned(),
            reason: "beside a supplied document the pin would read the gateway's own key, which that document's key sources need not be",
        })
    );
}

/// Each setting holds a value of its own, so a setting the map drops or
/// writes under another name shows.
#[test]
fn every_routing_setting_reaches_the_grand_central_crate_under_its_name() {
    let document = preset("round_robin");
    let mut config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_owned()],
        },
        policy: PolicyConfig::RoundRobin,
        enable_igw: true,
        connection_mode: ConnectionMode::Grpc,
        policy_spec: Some(document.clone()),
        grouped_dp_sticky: GroupedDpSticky::Hash,
        prefill_dp_aware: false,
        dp_minimum_tokens_scheduler: true,
        pd_pairing_mode: PdPairingMode::Strict,
        worker_warmup_secs: 7,
        worker_warmup_share: 0.75,
        worker_warmup_blocks: 9,
        worker_warmup_thin_ratio: 0.125,
        worker_warmup_divert_every: 11,
        worker_overload_protection: false,
        worker_overload_waiting_requests: Some(13),
        worker_overload_token_usage: Some(0.625),
        worker_overload_shed: true,
        ..RouterConfig::default()
    };
    config.routing_key_override = RoutingKeyOverrideConfig {
        enabled: true,
        eviction_interval_secs: 17,
        max_idle_secs: 19,
        assignment_mode: ManualAssignmentMode::MinGroup,
        headers: vec!["x-session".to_owned()],
    };
    assert_eq!(
        config.routing_settings(),
        RoutingSettings {
            mode: ModeSettings::Regular,
            policy: PolicySettings::RoundRobin,
            enable_igw: true,
            connection_mode: ConnectionModeSetting::Grpc,
            policy_spec: Some(document),
            grouped_dp_sticky: Some("hash"),
            dp_minimum_tokens_scheduler: true,
            pd_pairing_mode: Pairing::Strict,
            worker_warmup_secs: 7,
            worker_warmup_share: 0.75,
            worker_warmup_blocks: 9,
            worker_warmup_thin_ratio: 0.125,
            worker_warmup_divert_every: 11,
            routing_key_override: RoutingKeyOverrideSettings {
                enabled: true,
                headers: vec!["x-session".to_owned()],
                eviction_interval_secs: 17,
                max_idle_secs: 19,
                assignment_mode: Assignment::MinGroup,
            },
            worker_overload_protection: false,
            worker_overload_waiting_requests: Some(13),
            worker_overload_token_usage: Some(0.625),
            worker_overload_stated: (false, false),
            worker_overload_shed: true,
            pd_runtime: None,
        }
    );

    // Separate rank workers ignore dp_minimum_tokens_scheduler (the flag does nothing there).
    config.prefill_dp_aware = true;
    assert!(!config.routing_settings().dp_minimum_tokens_scheduler);

    // The pin off is no pin, and each pairing mode is its namesake.
    let plain = RouterConfig::default().routing_settings();
    assert_eq!(plain.grouped_dp_sticky, None);
    for (mode, pairing) in [
        (PdPairingMode::Off, Pairing::Off),
        (PdPairingMode::Lenient, Pairing::Lenient),
        (PdPairingMode::Strict, Pairing::Strict),
    ] {
        let config = RouterConfig {
            pd_pairing_mode: mode,
            ..RouterConfig::default()
        };
        assert_eq!(config.routing_settings().pd_pairing_mode, pairing);
    }
}

#[test]
fn builder_overload_setters_match_cli_explicitness() {
    let metric_names = |config: RouterConfig| -> Vec<String> {
        let doc = config.policy_document().expect("policy document");
        doc.admissions
            .get("worker_load_single")
            .map(|admission| {
                admission.load_limits["single"]
                    .iter()
                    .map(|limit| limit.metrics[0].name.clone())
                    .collect()
            })
            .unwrap_or_default()
    };
    let build =
        |edit: fn(crate::config::RouterConfigBuilder) -> crate::config::RouterConfigBuilder| {
            edit(RouterConfig::builder().policy(PolicyConfig::RoundRobin)).build_unchecked()
        };
    assert_eq!(metric_names(build(|b| b)), Vec::<String>::new());
    assert_eq!(
        metric_names(build(|b| b.worker_overload_protection(true))),
        ["load.queued", "load.active_kv_permille"]
    );
    assert_eq!(
        metric_names(build(|b| b.worker_overload_waiting_requests(Some(8)))),
        ["load.queued"]
    );
    assert_eq!(
        metric_names(build(|b| b.worker_overload_token_usage(Some(0.8)))),
        ["load.active_kv_permille"]
    );
    assert_eq!(
        metric_names(build(|b| {
            b.worker_overload_protection(true)
                .worker_overload_waiting_requests(None)
        })),
        ["load.active_kv_permille"]
    );
    assert_eq!(
        metric_names(build(|b| b.worker_overload_protection(false))),
        Vec::<String>::new()
    );
}

#[test]
fn stated_overload_defaults_survive_serde_and_redacted_config() {
    use crate::config::redacted::{redacted, KeysInForce};

    let unstated = RouterConfig::default();
    let unstated_view = redacted(&unstated, &KeysInForce::default()).expect("redacted default");
    assert!(unstated_view.get("worker_overload_stated").is_none());

    let stated = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        worker_overload_stated: (true, false),
        ..RouterConfig::default()
    };
    let json = serde_json::to_string(&stated).expect("serializes");
    let restored: RouterConfig = serde_json::from_str(&json).expect("deserializes");
    assert_eq!(restored.worker_overload_stated, (true, false));
    let doc = restored.policy_document().expect("restored document");
    let limits = &doc.admissions["worker_load_single"].load_limits["single"];
    assert_eq!(limits.len(), 1);
    assert_eq!(limits[0].metrics[0].name, "load.queued");

    let stated_view = redacted(&stated, &KeysInForce::default()).expect("redacted stated");
    assert_eq!(
        stated_view["worker_overload_stated"],
        serde_json::json!([true, false])
    );

    let mut legacy: serde_json::Value = serde_json::from_str(&json).expect("json value");
    legacy
        .as_object_mut()
        .expect("object")
        .remove("worker_overload_stated");
    let from_legacy: RouterConfig = serde_json::from_value(legacy).expect("backward compatible");
    assert_eq!(from_legacy.worker_overload_stated, (false, false));
}

/// The crate's translation tests run over [`RoutingSettings::default`] and a cache-aware
/// literal at its flags' defaults (`cache_aware()` in its `document/routing_settings.rs`); this
/// gateway's default configuration means the first, the literal below the second. A default
/// that moves on either side fails this; the usage threshold is compared in 64 bits here, 32
/// there.
#[test]
fn the_gateways_defaults_are_the_grand_central_crates_fixtures_of_them() {
    assert_eq!(
        RouterConfig::default().routing_settings(),
        RoutingSettings::default()
    );
    assert_eq!(
        policy_settings(&PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864)),
        PolicySettings::CacheAware {
            cache_threshold: 0.3,
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            balance_prefix_margin_tokens: 0,
            balance_uncached_credit: false,
            eviction_interval_secs: 120,
            max_tree_size: 67_108_864,
            block_size: 16,
            balance_token_usage_threshold: 1.0,
            overload_token_usage_threshold: 1.0,
            overlap_decay: 0.0,
            selection_temperature: 0.0,
            cache_index: IndexKind::Tree,
            cache_ttl_secs: None,
            cache_boundaries: Vec::new(),
            selection_policy: None,
            selection_accounting_ttl_ms: 0,
        }
    );
}

#[test]
fn every_policy_reaches_the_grand_central_crate_with_its_settings() {
    let cache_aware = PolicyConfig::CacheAware {
        cache_threshold: 0.5,
        balance_abs_threshold: 2,
        balance_rel_threshold: 3.5,
        balance_prefix_margin_tokens: 4,
        balance_uncached_credit: true,
        eviction_interval_secs: 5,
        max_tree_size: 6,
        block_size: 7,
        balance_token_usage_threshold: 0.25,
        overload_token_usage_threshold: 0.75,
        overlap_decay: 0.125,
        selection_temperature: 0.0625,
        cache_index: CacheIndexKind::Hash,
        cache_ttl_secs: Some(8),
        cache_boundaries: vec![9, 10],
        selection_policy: Some("another".to_owned()),
        selection_accounting_ttl_ms: 11,
    };
    assert_eq!(
        policy_settings(&cache_aware),
        PolicySettings::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 2,
            balance_rel_threshold: 3.5,
            balance_prefix_margin_tokens: 4,
            balance_uncached_credit: true,
            eviction_interval_secs: 5,
            max_tree_size: 6,
            block_size: 7,
            balance_token_usage_threshold: 0.25,
            overload_token_usage_threshold: 0.75,
            overlap_decay: 0.125,
            selection_temperature: 0.0625,
            cache_index: IndexKind::Hash,
            cache_ttl_secs: Some(8),
            cache_boundaries: vec![9, 10],
            selection_policy: Some("another".to_owned()),
            selection_accounting_ttl_ms: 11,
        }
    );
    for (policy, expected) in [
        (PolicyConfig::Random, PolicySettings::Random),
        (PolicyConfig::RoundRobin, PolicySettings::RoundRobin),
        (PolicyConfig::Passthrough, PolicySettings::Passthrough),
        (
            PolicyConfig::ConsistentHashing,
            PolicySettings::ConsistentHashing,
        ),
        (
            PolicyConfig::LeastLoad {
                kv_pressure_weight: 0.5,
                mean_prefill_tokens: 2,
                default_throughput: 3.5,
            },
            PolicySettings::LeastLoad {
                kv_pressure_weight: 0.5,
                mean_prefill_tokens: 2,
                default_throughput: 3.5,
            },
        ),
        (
            PolicyConfig::Bucket {
                balance_abs_threshold: 1,
                balance_rel_threshold: 2.5,
                bucket_adjust_interval_secs: 3,
            },
            PolicySettings::Bucket {
                balance_abs_threshold: 1,
                balance_rel_threshold: 2.5,
                bucket_adjust_interval_secs: 3,
            },
        ),
        (
            PolicyConfig::PrefixHash {
                prefix_token_count: 1,
                load_factor: 2.5,
                balance_abs_threshold: 3,
                cache_boundaries: vec![4, 5],
            },
            PolicySettings::PrefixHash {
                prefix_token_count: 1,
                load_factor: 2.5,
                balance_abs_threshold: 3,
                cache_boundaries: vec![4, 5],
            },
        ),
    ] {
        assert_eq!(policy_settings(&policy), expected);
    }

    // Each value of the three enums the policies hold is its namesake.
    for (assignment_mode, assignment) in [
        (ManualAssignmentMode::Random, Assignment::Random),
        (ManualAssignmentMode::MinLoad, Assignment::MinLoad),
        (ManualAssignmentMode::MinGroup, Assignment::MinGroup),
        (ManualAssignmentMode::Delegate, Assignment::Delegate),
    ] {
        let manual = PolicyConfig::Manual {
            eviction_interval_secs: 1,
            max_idle_secs: 2,
            assignment_mode,
        };
        assert_eq!(
            policy_settings(&manual),
            PolicySettings::Manual {
                eviction_interval_secs: 1,
                max_idle_secs: 2,
                assignment_mode: assignment,
            }
        );
    }
    for (load_metric, expected) in [
        (
            PowerOfTwoLoadMetric::ExpectedWait,
            LoadMetricSetting::ExpectedWait,
        ),
        (PowerOfTwoLoadMetric::Requests, LoadMetricSetting::Requests),
        (
            PowerOfTwoLoadMetric::LeastRequests,
            LoadMetricSetting::LeastRequests,
        ),
        (
            PowerOfTwoLoadMetric::ResidentTokens { request_tokens: 6 },
            LoadMetricSetting::ResidentTokens { request_tokens: 6 },
        ),
    ] {
        assert_eq!(
            policy_settings(&PolicyConfig::PowerOfTwo { load_metric }),
            PolicySettings::PowerOfTwo {
                load_metric: expected
            }
        );
    }
    let tree = policy_settings(&at_flag_defaults("cache_aware"));
    assert!(matches!(
        tree,
        PolicySettings::CacheAware {
            cache_index: IndexKind::Tree,
            ..
        }
    ));
}

#[test]
fn a_mode_reaches_the_grand_central_crate_with_its_side_policies_and_no_pool() {
    let mode = |mode: RoutingMode| config_of(mode).routing_settings().mode;
    assert_eq!(
        mode(RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_owned(), Some(9000))],
            decode_urls: vec!["http://decode:8000".to_owned()],
            prefill_policy: Some(PolicyConfig::RoundRobin),
            decode_policy: None,
        }),
        ModeSettings::PrefillDecode {
            prefill_policy: Some(PolicySettings::RoundRobin),
            decode_policy: None,
        }
    );
    assert_eq!(
        mode(RoutingMode::EncodePrefillDecode {
            encode_urls: vec![("http://encode:8000".to_owned(), None)],
            prefill_urls: vec![("http://prefill:8000".to_owned(), None)],
            decode_urls: vec!["http://decode:8000".to_owned()],
            encode_policy: Some(PolicyConfig::Random),
            prefill_policy: None,
            decode_policy: Some(PolicyConfig::ConsistentHashing),
        }),
        ModeSettings::EncodePrefillDecode {
            encode_policy: Some(PolicySettings::Random),
            prefill_policy: None,
            decode_policy: Some(PolicySettings::ConsistentHashing),
        }
    );

    // A provider mode goes by its name in the configuration: alone it places by no policy and
    // is refused by that name; beside the routers of self-hosted workers it reads as the
    // regular mode.
    let regular = RouterConfig {
        enable_igw: true,
        ..RouterConfig::default()
    }
    .policy_document();
    assert!(regular.is_ok(), "{regular:?}");
    for (provider, name) in [
        (
            RoutingMode::OpenAI {
                worker_urls: Vec::new(),
            },
            "openai",
        ),
        (
            RoutingMode::Anthropic {
                worker_urls: Vec::new(),
            },
            "anthropic",
        ),
        (
            RoutingMode::Gemini {
                worker_urls: Vec::new(),
            },
            "gemini",
        ),
    ] {
        let alone = config_of(provider);
        assert_eq!(alone.routing_settings().mode, ModeSettings::Provider(name));
        assert!(matches!(
            alone.policy_document(),
            Err(RoutingSettingsError::UnsupportedSetting { setting: "mode", value, .. }) if value == name
        ));
        let beside = RouterConfig {
            enable_igw: true,
            ..alone
        };
        assert_eq!(beside.policy_document(), regular, "{name}");
    }
}

fn config_of(mode: RoutingMode) -> RouterConfig {
    RouterConfig {
        mode,
        ..RouterConfig::default()
    }
}

/// What every reader of the option asks: Grand Central places a configuration's requests unless
/// a provider's mode stands alone (multi-router: the regular document); option off, nowhere.
#[test]
fn the_engine_decides_under_the_option_save_in_a_providers_mode_alone() {
    let modes = [
        RoutingMode::Regular {
            worker_urls: Vec::new(),
        },
        RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        RoutingMode::EncodePrefillDecode {
            encode_urls: Vec::new(),
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
        RoutingMode::OpenAI {
            worker_urls: Vec::new(),
        },
        RoutingMode::Anthropic {
            worker_urls: Vec::new(),
        },
        RoutingMode::Gemini {
            worker_urls: Vec::new(),
        },
    ];
    for mode in modes {
        let provider = matches!(
            mode,
            RoutingMode::OpenAI { .. } | RoutingMode::Anthropic { .. } | RoutingMode::Gemini { .. }
        );
        for enable_igw in [false, true] {
            let on = RouterConfig {
                grand_central: true,
                enable_igw,
                ..config_of(mode.clone())
            };
            let row = format!("{} with enable_igw = {enable_igw}", on.mode_type());
            assert_eq!(on.engine_decides(), !provider || enable_igw, "{row}");
            let off = RouterConfig {
                grand_central: false,
                ..on
            };
            assert!(!off.engine_decides(), "{row}, the option off");
        }
    }
}

/// A supplied document is never dropped in silence: beside one a provider's mode alone answers
/// yes too, and the document in force is refused by the mode's name (a path never loaded counts
/// as one).
#[test]
fn a_supplied_document_keeps_the_option_in_force_in_a_providers_mode_alone() {
    let alone = RouterConfig {
        grand_central: true,
        ..config_of(RoutingMode::OpenAI {
            worker_urls: Vec::new(),
        })
    };
    assert!(!alone.engine_decides());

    let supplied = RouterConfig {
        policy_spec: Some(preset("round_robin")),
        ..alone.clone()
    };
    assert!(supplied.engine_decides());
    assert!(matches!(
        supplied.policy_document_in_force(),
        Err(RoutingSettingsError::UnsupportedSetting { setting: "mode", value, .. }) if value == "openai"
    ));

    let named = RouterConfig {
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..alone
    };
    assert!(named.engine_decides());
}

/// A pair gateway counts tokens on a prefill worker over HTTP alone: its document binds that
/// single request behind the pair there, and plans the pair alone over gRPC and ZMQ, where none
/// would reach it.
#[test]
fn a_pair_gateways_document_binds_a_single_request_over_http_alone() {
    for (connection_mode, bindings) in [
        (ConnectionMode::Http, 2),
        (ConnectionMode::Grpc, 1),
        (ConnectionMode::Zmq, 1),
    ] {
        let config = RouterConfig {
            connection_mode,
            ..config_of(RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            })
        };
        let document = config.policy_document().expect("the mode's document");
        assert_eq!(document.bindings.len(), bindings, "{connection_mode:?}");
    }
}

/// A manual policy on one side of a pair, as with Grand Central off
/// (`PolicyRegistry::set_side_policy`), is said as a document the gateway hosts, in the pair
/// and encode-side modes, as one router or many.
#[test]
fn a_gateway_starts_with_the_manual_policy_on_one_side_of_its_pair() {
    use crate::config::validation::ConfigValidator;
    let manual = || Some(at_flag_defaults("manual"));
    let other = || Some(PolicyConfig::RoundRobin);
    for (side, prefill_policy, decode_policy) in [
        ("prefill", manual(), other()),
        ("decode", other(), manual()),
    ] {
        let modes = [
            RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: prefill_policy.clone(),
                decode_policy: decode_policy.clone(),
            },
            RoutingMode::EncodePrefillDecode {
                encode_urls: Vec::new(),
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                encode_policy: None,
                prefill_policy,
                decode_policy,
            },
        ];
        for mode in modes {
            for enable_igw in [false, true] {
                let config = RouterConfig {
                    enable_igw,
                    grand_central: true,
                    policy: PolicyConfig::RoundRobin,
                    ..config_of(mode.clone())
                };
                let row = format!(
                    "manual on the {side} side, {}, enable_igw = {enable_igw}",
                    config.mode_type()
                );
                let checked = ConfigValidator::validate(&config);
                assert!(checked.is_ok(), "{row}: {:?}", checked.err());
                let document = config.policy_document_in_force();
                assert!(document.is_ok(), "{row}: {:?}", document.as_ref().err());
                let document = document.expect("the settings' document");
                let hosted = config.hosted_policy(&document, &StageRegistry::builtin());
                assert!(hosted.is_ok(), "{row}: {:?}", hosted.err());
                let rule = document.bindings[0].sessions.as_ref();
                let rule = rule.and_then(|name| document.sessions.get(name));
                let sides = rule.and_then(|rule| rule.sides.clone());
                assert_eq!(sides, Some(vec![side.to_owned()]), "{row}");
            }
        }
    }
}

/// In the encode mode with many routers, every main policy the check takes (each cache-aware
/// setting and any main prefix ring: the gateway's `stage_table` lends its ring) gets a
/// single-request binding behind the mode's three sides.
#[test]
fn an_encode_gateway_of_many_routers_binds_a_single_request_under_its_main_policy() {
    use crate::config::validation::ConfigValidator;
    let ring = |prefix_token_count, cache_boundaries| PolicyConfig::PrefixHash {
        prefix_token_count,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries,
    };
    let cached = |setting: &str| {
        let mut policy = PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864);
        if let PolicyConfig::CacheAware {
            overlap_decay,
            selection_temperature,
            selection_accounting_ttl_ms,
            balance_uncached_credit,
            cache_index,
            cache_boundaries,
            ..
        } = &mut policy
        {
            match setting {
                "overlap_decay" => *overlap_decay = 0.5,
                "selection_temperature" => *selection_temperature = 0.05,
                "selection_accounting_ttl_ms" => *selection_accounting_ttl_ms = 200,
                "balance_uncached_credit" => *balance_uncached_credit = true,
                "the credit beside a hash index" => {
                    *balance_uncached_credit = true;
                    *cache_index = CacheIndexKind::Hash;
                    *cache_boundaries = vec![512, 2048];
                }
                _ => {}
            }
        }
        policy
    };
    for (row, policy, bindings) in [
        ("a main ring of 15 tokens", ring(15, vec![]), 2),
        ("a main ring of 8 tokens", ring(8, vec![]), 2),
        (
            "a main ring of 8 tokens over a boundary of 65536",
            ring(8, vec![65_536]),
            2,
        ),
        ("a main ring of 65552 tokens", ring(65_552, vec![]), 2),
        ("a main ring over a boundary of 8", ring(256, vec![8]), 2),
        (
            "a main ring over a boundary of 131072",
            ring(256, vec![131_072]),
            2,
        ),
        ("a main ring of 256 tokens", ring(256, vec![]), 2),
        ("an overlap decay", cached("overlap_decay"), 2),
        (
            "a selection temperature",
            cached("selection_temperature"),
            2,
        ),
        (
            "an accounting time",
            cached("selection_accounting_ttl_ms"),
            2,
        ),
        ("the uncached credit", cached("balance_uncached_credit"), 2),
        (
            "the uncached credit beside a hash index",
            cached("the credit beside a hash index"),
            2,
        ),
        ("a cache-aware main policy that sets none", cached(""), 2),
    ] {
        let round_robin = Some(PolicyConfig::RoundRobin);
        let config = RouterConfig {
            enable_igw: true,
            grand_central: true,
            policy,
            ..config_of(RoutingMode::EncodePrefillDecode {
                encode_urls: Vec::new(),
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                encode_policy: round_robin.clone(),
                prefill_policy: round_robin.clone(),
                decode_policy: round_robin,
            })
        };
        let checked = ConfigValidator::validate(&config);
        assert!(checked.is_ok(), "{row}: {:?}", checked.err());
        let document = config
            .policy_document_in_force()
            .expect("the settings' document");
        let hosted = config.hosted_policy(&document, &config.stage_table(None));
        assert!(hosted.is_ok(), "{row}: {:?}", hosted.err());
        assert_eq!(document.bindings.len(), bindings, "{row}");
    }
}

/// A many-router gateway under the sticky routing-key override (its routers share one sticky
/// map, which pins a key a role at a time) says the three-sides binding with the override's
/// rule ahead of every other binding and hosts it. A pair under `bucket` stays refused; the
/// encode-side mode's rule places the pair's two sides and no item.
#[test]
fn a_gateway_of_many_routers_starts_under_the_sticky_override() {
    use crate::config::validation::ConfigValidator;
    let overridden = |policy: PolicyConfig, mode: RoutingMode| RouterConfig {
        enable_igw: true,
        grand_central: true,
        policy,
        routing_key_override: RoutingKeyOverrideConfig {
            enabled: true,
            ..RoutingKeyOverrideConfig::default()
        },
        ..config_of(mode)
    };
    let regular = || RoutingMode::Regular {
        worker_urls: Vec::new(),
    };
    let pair = || RoutingMode::PrefillDecode {
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        prefill_policy: None,
        decode_policy: None,
    };
    for name in [
        "random",
        "round_robin",
        "power_of_two",
        "least_load",
        "passthrough",
        "bucket",
        "cache_aware",
        "prefix_hash",
    ] {
        for (kind, mode) in [("regular", regular()), ("pair", pair())] {
            let row = format!("{name}, {kind}");
            let config = overridden(at_flag_defaults(name), mode);
            let checked = ConfigValidator::validate(&config);
            // The validator takes no `bucket` on a decode side, with the override or without
            // it.
            if (name, kind) == ("bucket", "pair") {
                assert!(checked.is_err(), "{row}");
                continue;
            }
            assert!(checked.is_ok(), "{row}: {:?}", checked.err());
            let document = config
                .policy_document_in_force()
                .expect("the settings' document");
            let hosted = config.hosted_policy(&document, &StageRegistry::builtin());
            assert!(hosted.is_ok(), "{row}: {:?}", hosted.err());
            // The first binding is the one of three sides; a document of the pair's plan and a
            // single request's holds two rules too.
            assert_eq!(document.bindings[0].plan, Some(PlanName::Epd), "{row}");
            let rules: Vec<bool> = document
                .bindings
                .iter()
                .map(|binding| binding.sessions.is_some())
                .collect();
            assert_eq!(rules, [true, true], "{row}");
        }
    }
    let encode = overridden(
        PolicyConfig::RoundRobin,
        RoutingMode::EncodePrefillDecode {
            encode_urls: Vec::new(),
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
    );
    let document = encode
        .policy_document_in_force()
        .expect("the encode mode's document");
    let hosted = encode.hosted_policy(&document, &StageRegistry::builtin());
    assert!(hosted.is_ok(), "the encode mode: {:?}", hosted.err());
    let rules: Vec<bool> = document
        .bindings
        .iter()
        .map(|binding| binding.sessions.is_some())
        .collect();
    assert_eq!(rules, [true, true], "the encode mode");
}

/// The gateway keeps its tenant header to itself: a document that reads it is refused by the
/// header's name, and the same document under another tenant header validates.
#[test]
fn a_document_that_reads_the_tenant_header_is_refused_by_its_name() {
    let mut keyed = config(at_flag_defaults("manual"));
    keyed.routing_key_override.headers = vec!["x-tenant-id".to_owned()];
    let document = keyed
        .policy_document()
        .expect("the manual policy's document");
    let stock = StageRegistry::builtin();
    assert!(keyed.hosted_policy(&document, &stock).is_ok());
    keyed.tenant_resolution.tenant_header_name = "x-tenant-id".to_owned();
    assert!(matches!(
        keyed.hosted_policy(&document, &stock).err(),
        Some(SpecError::DeniedHeader { name, .. }) if name == "x-tenant-id"
    ));
}

/// A filter of a host's own build: it keeps every worker.
#[derive(Debug)]
struct KeepsAll;

impl Filter for KeepsAll {
    fn name(&self) -> &'static str {
        "keeps-all"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }
}

/// A document that names a stage a host's own build added is taken over that build's table, and
/// refused by the stage's name over the stock one.
#[test]
fn a_document_is_validated_against_the_table_of_stages_handed_in() {
    let mut stages = StageRegistry::builtin();
    let added = stages.filter("keeps-all", || Box::new(KeepsAll));
    assert!(added.is_ok(), "the name is free");
    let mut document = preset("random");
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.filter.push("keeps-all".into());

    let config = RouterConfig::default();
    assert!(config.hosted_policy(&document, &stages).is_ok());
    assert!(matches!(
        config.hosted_policy(&document, &StageRegistry::builtin()).err(),
        Some(SpecError::UnknownFilter { name, .. }) if name == "keeps-all"
    ));
}

/// A document that lists labels is taken over the gateway's table
/// (`RouterConfig::hosted_stages`) and a host's own, not the crate's stock table, which has no
/// such word; also beside a sessions rule and a match on a fact of the request.
#[test]
fn a_document_that_lists_labels_is_taken_over_the_gateways_table() {
    let mut document = preset("round_robin");
    document.view.labels.push("tier=gold".to_owned());
    let binding = document.bindings.first_mut();
    let binding = binding.expect("the preset's binding");
    binding.labels.push("tier=gold".to_owned());

    let config = RouterConfig::default();
    let stock = &config.stage_table(None);
    assert!(config.hosted_policy(&document, stock).is_ok());
    let own = RouterConfig::hosted_stages(Some(StageRegistry::builtin()));
    assert!(config.hosted_policy(&document, &own).is_ok());
    assert!(matches!(
        config.hosted_policy(&document, &StageRegistry::builtin()).err(),
        Some(SpecError::NotInBuild { what, .. })
            if what == "holding a binding's workers to labels"
    ));

    // Labels beside a sessions rule beside a match on a fact of the request: the table says the
    // word for that rule too, in the sum of the placing calls.
    let beside = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"labels":["tier=gold"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{}},
        "bindings":[{"match":{"model":"*","prompt_tokens":{"min":8}},"labels":["tier=gold"],
                     "profile":"turns","sessions":"sticky"},
                    {"match":{"model":"*"},"profile":"turns","sessions":"sticky"}]}"#;
    let beside: PolicySpec = serde_json::from_str(beside).expect("a policy document");
    let taken = config.hosted_policy(&beside, stock);
    assert!(taken.is_ok(), "{:?}", taken.err());
}

/// A sessions rule's `issue_session_id` under `x-request-id` is refused by its path, by the
/// start's check and by the table's judge alone (a controller's push), since the request-id
/// layer overwrites that header on every response. The rule without it is taken, as is that
/// header behind the one the id returns under.
#[test]
fn a_rule_whose_issued_id_comes_back_under_x_request_id_is_refused_by_the_words_path() {
    let spec = |sources: &str, rule: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-request-id","x-talk"],"routing_key":{{"sources":[{sources}]}}}},
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "sessions":{{"sticky":{{{rule}}}}},
            "bindings":[{{"match":{{"model":"llama"}},"profile":"turns"}},
                        {{"match":{{"model":"*"}},"profile":"turns","sessions":"sticky"}}]}}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("a policy document")
    };
    let config = RouterConfig::default();
    let table = &config.stage_table(None);
    let hosted =
        |sources: &str, rule: &str| config.hosted_policy(&spec(sources, rule), table).err();

    let under = r#"{"header":"x-request-id"}"#;
    assert_eq!(hosted(under, ""), None, "the rule without the word");
    let word = r#""issue_session_id":true"#;
    let at = || "sessions.sticky.issue_session_id".to_owned();
    let what = ISSUED_UNDER_REQUEST_ID;
    let refused = Some(SpecError::NotInBuild { path: at(), what });
    assert_eq!(hosted(under, word), refused, "the start's check");
    assert_eq!(spec(under, word).validate_in(table, &[]).err(), refused);
    let stock = spec(under, word).validate_in(&StageRegistry::builtin(), &[]);
    let what = "issuing a session id";
    let unbuilt = Some(SpecError::NotInBuild { path: at(), what });
    assert_eq!(stock.err(), unbuilt, "a host that issues no id");
    let behind = r#"{"header":"x-talk"},{"header":"x-request-id"}"#;
    assert_eq!(
        hosted(behind, word),
        None,
        "that header behind the id's own"
    );

    // A document that holds a fault of the crate's own check too reads this refusal first: the
    // validator asks the judge ahead of every check. A host that issues no id reads the fault.
    let mut both = spec(under, word);
    both.api_version = "smg.policy/v0".to_owned();
    assert_eq!(config.hosted_policy(&both, table).err(), refused);
    assert_eq!(both.validate_in(table, &[]).err(), refused);
    let stock = both.validate_in(&StageRegistry::builtin(), &[]).err();
    assert!(matches!(stock, Some(SpecError::ApiVersion(_))), "{stock:?}");
}

/// One model's single binding with a shadow, ahead of a pair's binding, loads its shadow, as do
/// the pair binding's shadows by side. The classic router reads no policy document and runs no
/// second policy beside a request: the load is the engine's own.
#[test]
fn a_pair_bindings_shadows_load_beside_a_single_bindings() {
    let pairs = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = pairs.expect("the presets of a pair");
    document.profiles.extend(preset("random").profiles);
    let mut single = preset("round_robin");
    document.profiles.append(&mut single.profiles);
    let mut ahead = single.bindings.pop().expect("the single binding");
    ahead.matcher.model = "one-model".to_owned();
    ahead.compare = Some(ShadowSpec::Profile("random".to_owned()));
    document.bindings.insert(0, ahead);

    let config = RouterConfig::default();
    let refused = |document: &PolicySpec| {
        config
            .hosted_policy(document, &StageRegistry::builtin())
            .err()
    };
    assert_eq!(refused(&document), None);

    let by_side = ["prefill", "decode"].map(|side| (side.to_owned(), "random".to_owned()));
    let pair = document.bindings.last_mut().expect("the pair's binding");
    pair.compare = Some(ShadowSpec::Sides(by_side.into()));
    assert_eq!(refused(&document), None);
}

#[test]
fn the_default_selection_policy_is_left_out_and_another_is_refused_by_name() {
    let selecting = |named: &str| {
        let mut policy = at_flag_defaults("cache_aware");
        if let PolicyConfig::CacheAware {
            selection_policy, ..
        } = &mut policy
        {
            *selection_policy = Some(named.to_owned());
        }
        config(policy)
    };
    assert_eq!(
        selecting(DEFAULT_SELECTION_POLICY).policy_document(),
        Ok(with_flag_limits(preset("cache_aware")))
    );
    assert!(matches!(
        selecting("another").policy_document(),
        Err(RoutingSettingsError::UnsupportedSetting {
            setting: "selection_policy",
            ..
        })
    ));
}

#[test]
fn gateway_request_id_header_is_reserved_on_refusal_blocks() {
    use crate::middleware::request_id::REQUEST_ID;
    assert!(RefusalSpec::is_gateway_reserved(REQUEST_ID.as_str()));
}

#[test]
fn engine_aware_pd_defaults_follow_startup_runtime_without_touching_supplied_or_single() {
    use smg_grand_central::document::ScoreSpec;
    use smg_worker::identity::basic::RuntimeType;

    let pd_config = |runtime: Option<RuntimeType>| RouterConfig {
        grand_central: true,
        connection_mode: ConnectionMode::Grpc,
        startup_worker_runtime_type: runtime,
        policy: at_flag_defaults("cache_aware"),
        ..config_of(RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        })
    };
    fn score_names<'a>(doc: &'a PolicySpec, side: &str) -> Vec<&'a str> {
        doc.profiles[side]
            .score
            .iter()
            .map(ScoreSpec::name)
            .collect()
    }

    let sglang = pd_config(Some(RuntimeType::Sglang))
        .policy_document()
        .expect("sglang pd doc");
    assert!(!sglang.admissions.contains_key("worker_load_pd_pair"));
    assert_eq!(
        score_names(&sglang, "prefill"),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert!(!sglang.profiles.contains_key("decode"));
    assert_eq!(score_names(&sglang, "least_load"), ["least-load"]);

    let tokenspeed = pd_config(Some(RuntimeType::TokenSpeed))
        .policy_document()
        .expect("tokenspeed pd doc");
    assert!(!tokenspeed.admissions.contains_key("worker_load_pd_pair"));
    assert_eq!(
        score_names(&tokenspeed, "decode"),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );

    for runtime in [Some(RuntimeType::Vllm), None] {
        let doc = pd_config(runtime).policy_document().expect("kept pd doc");
        assert!(doc.admissions.contains_key("worker_load_pd_pair"));
        assert_eq!(
            score_names(&doc, "decode"),
            ["prefix-affinity", "kv-pressure", "least-load"]
        );
    }

    let supplied = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("pair preset");
    for runtime in [
        Some(RuntimeType::Sglang),
        Some(RuntimeType::TokenSpeed),
        Some(RuntimeType::Vllm),
    ] {
        let cfg = RouterConfig {
            policy_spec: Some(supplied.clone()),
            policy: RouterConfig::default().policy,
            ..pd_config(runtime)
        };
        assert_eq!(cfg.policy_document_in_force(), Ok(supplied.clone()));
    }

    let single_base = RouterConfig {
        grand_central: true,
        policy: at_flag_defaults("cache_aware"),
        ..RouterConfig::default()
    };
    let expected_single = single_base.policy_document().expect("single doc");
    for runtime in [
        Some(RuntimeType::Sglang),
        Some(RuntimeType::TokenSpeed),
        Some(RuntimeType::Vllm),
    ] {
        let cfg = RouterConfig {
            startup_worker_runtime_type: runtime,
            ..single_base.clone()
        };
        assert_eq!(cfg.policy_document().expect("single"), expected_single);
    }
}
