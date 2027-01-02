use super::*;

#[test]
fn a_pair_mode_is_the_pair_of_presets_under_its_pairing_rule() {
    let pair = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(PolicySettings::RoundRobin),
            decode_policy: None,
        },
        pd_pairing_mode: Pairing::Strict,
        ..config(at_flag_defaults("least_load"))
    };
    let mut expected =
        PolicySpec::pair_presets("round_robin", "least_load").expect("a pair of presets");
    expected.plans.pd_pair.pairing = Pairing::Strict;
    assert_eq!(
        pair.policy_document(),
        Ok(with_single(expected, preset("least_load"))),
        "a side with no policy of its own takes the main one, and the pairing mode is the plan's"
    );
}

#[test]
fn mesh_defaults_unset_disaggregated_prefill_picker_to_power_of_two() {
    use crate::document::spec::PickSpec;

    let mut mesh_pd = RoutingSettings {
        mode: pair_mode(None, None),
        enable_mesh: true,
        ..config(at_flag_defaults("cache_aware"))
    };
    let doc = mesh_pd.policy_document().expect("mesh PD document");
    let prefill = &doc.profiles["prefill"];
    assert_eq!(prefill.pick, PickSpec::from("power-of-two"));
    assert_eq!(
        prefill.score.iter().map(|s| s.name()).collect::<Vec<_>>(),
        vec!["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert_eq!(
        doc.profiles["decode"].pick,
        preset("cache_aware").profiles["cache_aware"].pick
    );
    assert!(validated(&doc).is_ok(), "mesh PD document validates");

    // Dynamic worker policy labels rebuild single bindings without losing mesh prefill power-of-two.
    let mut labels = BTreeMap::new();
    labels.insert("m-a".to_owned(), "round_robin".to_owned());
    let labelled = mesh_pd
        .policy_document_with_labels(&labels)
        .expect("labelled mesh PD document");
    assert_eq!(
        labelled.profiles["prefill"].pick,
        PickSpec::from("power-of-two")
    );

    // Explicit prefill policy keeps its own picker verbatim even under mesh.
    let explicit = RoutingSettings {
        mode: pair_mode(Some(at_flag_defaults("cache_aware")), None),
        enable_mesh: true,
        ..config(at_flag_defaults("cache_aware"))
    };
    assert_eq!(
        explicit
            .policy_document()
            .expect("explicit prefill")
            .profiles["prefill"]
            .pick,
        preset("cache_aware").profiles["cache_aware"].pick
    );

    // Supplied policy_spec overrides flags verbatim with no false disagreement under enable_mesh.
    let supplied = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("pair preset");
    let ca_defaults = config(at_flag_defaults("cache_aware"));
    mesh_pd.policy_spec = Some(supplied.clone());
    assert_eq!(mesh_pd.policy_document_in_force(&ca_defaults), Ok(supplied));

    // Non-load policies (e.g. round_robin, consistent_hashing) stay unchanged under mesh.
    for policy_name in ["round_robin", "random", "consistent_hashing", "prefix_hash"] {
        let non_load = RoutingSettings {
            mode: pair_mode(None, None),
            enable_mesh: true,
            ..config(at_flag_defaults(policy_name))
        };
        let built = non_load.policy_document().expect("non-load mesh PD");
        assert_eq!(
            built.profiles["prefill"].pick,
            preset(policy_name).profiles[policy_name].pick,
            "{policy_name}"
        );
    }
}

#[test]
fn two_sides_that_name_two_values_of_one_place_are_refused() {
    let sides = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(cache_aware(0.3, 64, 1.5, 120, 67_108_864)),
            decode_policy: Some(cache_aware(0.3, 64, 1.5, 60, 67_108_864)),
        },
        ..config(PolicySettings::RoundRobin)
    };
    let (setting, value) = refusal(&sides);
    assert_eq!(
            setting, "cache_index, cache_ttl_secs, max_tree_size, eviction_interval_secs",
            "the index settings stand once under a model, so two sweep intervals have no document: {value}"
        );
    assert_eq!(
        value,
        r#"["tree",null,67108864,120] and ["tree",null,67108864,60]"#
    );

    let lasting = |ttl| {
        let mut side = cache_aware(0.3, 64, 1.5, 120, 67_108_864);
        if let PolicySettings::CacheAware { cache_ttl_secs, .. } = &mut side {
            *cache_ttl_secs = ttl;
        }
        side
    };
    let agreeing = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(lasting(Some(86_400))),
            decode_policy: Some(lasting(None)),
        },
        ..config(PolicySettings::RoundRobin)
    };
    assert!(agreeing.policy_document().is_ok(), "both mean 24 hours");

    let sized = |blocks: usize| {
        let mut side = cache_aware(0.3, 64, 1.5, 120, 67_108_864);
        if let PolicySettings::CacheAware { block_size, .. } = &mut side {
            *block_size = blocks;
        }
        side
    };
    let blocks = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(sized(16)),
            decode_policy: Some(sized(32)),
        },
        ..config(PolicySettings::RoundRobin)
    };
    assert_eq!(
        refusal(&blocks),
        ("block_size", "16 and 32".to_string()),
        "the view holds one block size, so two sides with two have no document"
    );
}

#[test]
fn a_pair_mode_binds_a_single_request_behind_its_pairs_under_the_main_policy() {
    let settings = round_robin_pairs_under(at_flag_defaults("least_load"));
    let document = settings
        .policy_document()
        .expect("the pair mode's document");
    assert_eq!(
        serde_json::to_value(&document.bindings).expect("a written form"),
        json!([
            {
                "match": { "model": "*" },
                "overload": { "enabled": false, "shed_when_all_vetoed": false },
                "plan": "pd-pair",
                "profile": { "decode": "decode", "prefill": "prefill" },
            },
            {
                "match": { "model": "*" },
                "overload": { "enabled": false, "shed_when_all_vetoed": false },
                "profile": "least_load",
            },
        ]),
    );
    assert_eq!(
        many_routers(settings.clone()).policy_document(),
        Ok(with_encode_side(document.clone()))
    );

    let single_request = |document: &PolicySpec| {
        let applied = validated(document).expect("the controller takes the document");
        let place = applied.engine().place_for("", Phase::Single);
        let main = Place::NotAlone {
            profile: "least_load",
            in_the_way: InTheWay::Scorer("least-load"),
        };
        (place == Place::Unbound, place == main)
    };
    let alone = pair_alone(&settings).expect("the pair's own document");
    assert_eq!(single_request(&alone), (true, false));
    assert_eq!(single_request(&document), (false, true));
}

#[test]
fn a_pair_mode_plans_pairs_alone_where_its_main_policy_has_no_document() {
    let mut unsaid = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware {
        selection_policy, ..
    } = &mut unsaid
    {
        *selection_policy = Some("another".to_string());
    }
    let mut keyed = RoutingSettings {
        mode: pair_mode(
            Some(PolicySettings::ConsistentHashing),
            Some(PolicySettings::ConsistentHashing),
        ),
        ..config(unsaid)
    };
    keyed.routing_key_override.enabled = true;
    let alone = pair_alone(&keyed).expect("the pair's own document");
    assert_eq!(keyed.policy_document().as_ref(), Ok(&alone));
    assert_eq!(alone.bindings.len(), 1);
    let applied = validated(&alone).expect("the controller takes the document");
    assert_eq!(
        applied.engine().place_for("", Phase::Single),
        Place::Unbound
    );

    for main in ["random", "prefix_hash"] {
        keyed.policy = at_flag_defaults(main);
        let both = keyed
            .policy_document()
            .expect("the document of two families");
        let rules: Vec<bool> = both
            .bindings
            .iter()
            .map(|binding| binding.sessions.is_some())
            .collect();
        assert_eq!(rules, [false, true], "{main}");
        assert_eq!(validated(&both).err(), None, "{main}");
    }
}

#[test]
fn a_pair_mode_plans_pairs_alone_where_a_block_size_would_move_a_rings_key() {
    let ring = || at_flag_defaults("prefix_hash");
    let both_ways = |blocks: usize| {
        [
            RoutingSettings {
                mode: pair_mode(Some(ring()), Some(ring())),
                ..config(cache_aware_over(blocks))
            },
            RoutingSettings {
                mode: pair_mode(
                    Some(cache_aware_over(blocks)),
                    Some(cache_aware_over(blocks)),
                ),
                ..config(ring())
            },
        ]
    };
    for blocks in [96, 512] {
        for settings in both_ways(blocks) {
            let alone = pair_alone(&settings).expect("the pair's own document");
            assert_eq!(validated(&alone).err(), None, "{blocks}");
            assert_eq!(settings.policy_document().as_ref(), Ok(&alone), "{blocks}");
            assert_eq!(
                many_routers(settings)
                    .policy_document()
                    .map(|both| both.bindings.len()),
                Ok(2),
                "{blocks}"
            );
        }
    }
    for settings in both_ways(16) {
        let both = settings
            .policy_document()
            .expect("the document of two families");
        assert_eq!(both.bindings.len(), 2);
        assert_eq!(validated(&both).err(), None);
    }
    let mixed = RoutingSettings {
        mode: pair_mode(Some(ring()), Some(cache_aware_over(96))),
        ..config(PolicySettings::RoundRobin)
    };
    let both = mixed
        .policy_document()
        .expect("the document of two families");
    assert_eq!((both.bindings.len(), both.view.block_size), (2, Some(96)));
    assert_eq!(validated(&both).err(), None);
}

#[test]
fn a_pair_mode_of_one_router_binds_a_single_request_over_http_alone() {
    let over = |connection_mode| RoutingSettings {
        connection_mode,
        ..round_robin_pairs_under(at_flag_defaults("cache_aware"))
    };
    let events = |document: &PolicySpec| {
        validated(document)
            .map(|applied| applied.needs().events)
            .ok()
    };
    let both = over(ConnectionModeSetting::Http)
        .policy_document()
        .expect("the document over HTTP");
    assert_eq!((both.bindings.len(), events(&both)), (2, Some(true)));

    let given = preset("round_robin");
    for connection_mode in [ConnectionModeSetting::Grpc, ConnectionModeSetting::Zmq] {
        let settings = over(connection_mode);
        let alone = pair_alone(&settings).expect("the pair's own document");
        assert_eq!(
            (alone.bindings.len(), events(&alone)),
            (1, Some(false)),
            "{connection_mode:?}"
        );
        assert_eq!(
            settings.policy_document().as_ref(),
            Ok(&alone),
            "{connection_mode:?}"
        );
        assert_eq!(
            many_routers(settings).policy_document(),
            Ok(with_encode_side(both.clone())),
            "{connection_mode:?}"
        );
        let unset = RoutingSettings {
            mode: pair_mode(None, None),
            connection_mode,
            policy_spec: Some(given.clone()),
            ..defaults()
        };
        assert_eq!(
            unset.policy_document_in_force(&defaults()),
            Ok(given.clone()),
            "{connection_mode:?}"
        );
    }
}
