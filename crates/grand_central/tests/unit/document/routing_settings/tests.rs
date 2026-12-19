use serde_json::json;

use super::{translation::label_refused, *};
use crate::{
    document::spec::{
        AppliedSpec, BindingSpec, IndexSpec, OverloadSpec, PlanName, ProfileNames, Recovery,
        PRESETS,
    },
    engine::{
        framework::{InTheWay, Place, Plan},
        view::Phase,
    },
    policies::cache_aware::Gates,
    stages::StageRegistry,
};

mod given_document;
mod labels;
mod left_out;
mod lent_rings;
mod many_routers;
mod overload;
mod pair_mode;
mod policy_settings;
mod ring_depths;
mod routing_key_override;
mod short_rings;

/// The settings of a gateway that sets none, as its configuration
/// defaults them, with no overload threshold: the document they mean is the
/// `random` preset, with no load limit. The overload cases state theirs.
fn defaults() -> RoutingSettings {
    RoutingSettings {
        worker_overload_waiting_requests: None,
        worker_overload_token_usage: None,
        ..RoutingSettings::default()
    }
}

/// The stock catalog's word, as a case hands it to the settings' writer:
/// a host that lends no ring.
const LENDS_NO_RING: bool = false;

/// The cache-aware policy with these five settings, and every other at
/// the value a gateway's configuration file gets where it leaves the
/// setting out.
fn cache_aware(
    cache_threshold: f32,
    balance_abs_threshold: usize,
    balance_rel_threshold: f32,
    eviction_interval_secs: u64,
    max_tree_size: usize,
) -> PolicySettings {
    PolicySettings::CacheAware {
        cache_threshold,
        balance_abs_threshold,
        balance_rel_threshold,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
        eviction_interval_secs,
        max_tree_size,
        block_size: 16,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index: IndexKind::Tree,
        cache_ttl_secs: 180,
        cache_boundaries: Vec::new(),
        selection_policy: None,
        selection_accounting_ttl_ms: 0,
    }
}

/// The check a gateway passes a document through before it runs it, with
/// the header a gateway keeps to itself denied to the view.
/// The document as a host checks it. A build without the engine in process
/// refuses every admission as not in it, and the load limits the overload
/// settings write are an admission's: there the document is refused for that
/// alone, and is checked again with no admission.
fn validated(document: &PolicySpec) -> Result<AppliedSpec, SpecError> {
    let checked = AppliedSpec::validate_with(document, &["x-smg-tenant-id"]);
    if cfg!(feature = "in-process") || document.admissions.is_empty() {
        return checked;
    }
    assert!(
        matches!(&checked, Err(SpecError::NotInBuild { path, .. }) if path.contains("admission")),
        "an admission is not in this build: {checked:?}"
    );
    let mut plain = document.clone();
    plain.admissions.clear();
    for binding in &mut plain.bindings {
        binding.admission = None;
    }
    AppliedSpec::validate_with(&plain, &["x-smg-tenant-id"])
}

fn config(policy: PolicySettings) -> RoutingSettings {
    RoutingSettings {
        policy,
        ..defaults()
    }
}

/// The policy of a preset's name with every setting at its flag's
/// default.
fn at_flag_defaults(name: &str) -> PolicySettings {
    match name {
        "random" => PolicySettings::Random,
        "round_robin" => PolicySettings::RoundRobin,
        "passthrough" => PolicySettings::Passthrough,
        "consistent_hashing" => PolicySettings::ConsistentHashing,
        "cache_aware" => cache_aware(0.3, 64, 1.5, 120, 67_108_864),
        "power_of_two" => PolicySettings::PowerOfTwo {
            load_metric: LoadMetricSetting::ExpectedWait,
        },
        "least_load" => PolicySettings::LeastLoad {
            kv_pressure_weight: 0.15,
            mean_prefill_tokens: 1024,
            default_throughput: 2000.0,
        },
        "bucket" => PolicySettings::Bucket {
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            bucket_adjust_interval_secs: 5,
        },
        "manual" => PolicySettings::Manual {
            eviction_interval_secs: 60,
            max_idle_secs: 14_400,
            assignment_mode: Assignment::Random,
        },
        "prefix_hash" => PolicySettings::PrefixHash {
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
    without_thresholds(PolicySpec::preset(name).expect("a preset of this build"))
}

fn without_thresholds(mut document: PolicySpec) -> PolicySpec {
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            enabled: false,
            ..OverloadSpec::default()
        });
    }
    document
}

/// A document with places of its JSON form written over.
fn edited(document: PolicySpec, edit: impl FnOnce(&mut Value)) -> PolicySpec {
    let mut form = serde_json::to_value(document).expect("a document serializes");
    edit(&mut form);
    serde_json::from_value(form).expect("the edited document")
}

fn refusal(config: &RoutingSettings) -> (&'static str, String) {
    match config.policy_document() {
        Err(RoutingSettingsError::UnsupportedSetting { setting, value, .. }) => (setting, value),
        other => panic!("expected a setting refused by name, got {other:?}"),
    }
}

#[test]
fn an_encode_side_with_no_policy_is_placed_by_consistent_hashing() {
    let encode_pair = RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: None,
            decode_policy: Some(PolicySettings::Random),
        },
        ..config(PolicySettings::RoundRobin)
    };
    assert_eq!(
        encode_pair.policy_document(),
        Ok(without_thresholds(
            PolicySpec::epd_presets("consistent_hashing", "round_robin", "random")
                .expect("the encode pair's presets")
        )),
    );
}

#[test]
fn the_manual_policy_writes_the_bindings_session_rule() {
    let manual = PolicySettings::Manual {
        eviction_interval_secs: 30,
        max_idle_secs: 3600,
        assignment_mode: Assignment::MinGroup,
    };
    let rule = |document: &mut Value| {
        let sessions = &mut document["sessions"]["manual"];
        sessions["ttl_s"] = json!(3600);
        sessions["sweep_s"] = json!(30);
        sessions["assignment"] = json!("min_group");
    };
    assert_eq!(
        config(manual.clone()).policy_document(),
        Ok(edited(preset("manual"), rule))
    );

    // Either time at zero sweeps nothing: a key stays pinned for ever.
    let pinned = config(PolicySettings::Manual {
        eviction_interval_secs: 30,
        max_idle_secs: 0,
        assignment_mode: Assignment::Random,
    })
    .policy_document()
    .expect("a document");
    let for_ever = |document: &mut Value| {
        let sessions = &mut document["sessions"]["manual"];
        sessions["ttl_s"] = json!(u32::MAX);
        sessions["sweep_s"] = json!(u32::MAX);
    };
    assert_eq!(pinned, edited(preset("manual"), for_ever));
    assert!(pinned.validate().is_ok(), "the controller takes the rule");

    // The sweep at zero beside an idle time: the gateway starts no
    // sweep, so the key stays pinned for ever too.
    let unswept = config(PolicySettings::Manual {
        eviction_interval_secs: 0,
        max_idle_secs: 3600,
        assignment_mode: Assignment::Random,
    })
    .policy_document()
    .expect("a document");
    assert_eq!(unswept, edited(preset("manual"), for_ever));

    // A pair of manual sides: the pair of presets names no rule, and the
    // manual preset's own is the one written. The single binding behind
    // the pair is the regular document's, under the same rule.
    let mut pair = PolicySpec::pair_presets("manual", "manual").expect("a pair of presets");
    pair.bindings[0].sessions = Some("manual".into());
    let both = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: None,
        },
        ..config(manual.clone())
    };
    assert_eq!(
        both.policy_document(),
        Ok(with_single(pair, edited(preset("manual"), rule)))
    );

    // One manual side of a pair: the same rule, with that side named. It
    // covers the named side alone, and the other side is placed by its
    // own policy, as the gateway's own routing places each side by its
    // own. The view lists the rule's header whichever side is manual,
    // and the gateway's check takes the document.
    let other = || Some(PolicySettings::RoundRobin);
    for (prefill, decode, presets, side) in [
        (None, other(), ("manual", "round_robin"), "prefill"),
        (other(), None, ("round_robin", "manual"), "decode"),
    ] {
        let pair = PolicySpec::pair_presets(presets.0, presets.1);
        let pair = pair.expect("a pair of presets");
        let one_side = RoutingSettings {
            mode: ModeSettings::PrefillDecode {
                prefill_policy: prefill,
                decode_policy: decode,
            },
            ..config(manual.clone())
        };
        let expected = edited(with_single(pair, preset("manual")), |document| {
            rule(document);
            document["bindings"][0]["sessions"] = json!("manual");
            document["bindings"][1]["sessions"] = json!("manual_2");
            document["sessions"]["manual_2"] = document["sessions"]["manual"].clone();
            document["sessions"]["manual"]["sides"] = json!([side]);
            document["view"]["headers"] = json!(["x-smg-routing-key"]);
        });
        assert_eq!(one_side.policy_document().as_ref(), Ok(&expected), "{side}");
        assert_eq!(validated(&expected).err(), None, "{side}");
    }
}

/// The policies under which the sticky override lands as a session
/// rule: each places a single request by nothing its key hands it. The
/// gateway's answers with the override are recorded under the first
/// two.
const PLACED: [&str; 7] = [
    "random",
    "power_of_two",
    "round_robin",
    "least_load",
    "passthrough",
    "bucket",
    "cache_aware",
];

/// The policy of a preset's name at its flags' defaults, under the
/// sticky override.
fn sticky(policy: &str) -> RoutingSettings {
    let mut sticky = config(at_flag_defaults(policy));
    sticky.routing_key_override.enabled = true;
    sticky
}

#[test]
fn the_sides_of_a_spec_share_one_list_of_key_sources() {
    let pair = |prefill: &str, decode: &str| RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(at_flag_defaults(prefill)),
            decode_policy: Some(at_flag_defaults(decode)),
        },
        pd_pairing_mode: Pairing::Strict,
        ..config(PolicySettings::RoundRobin)
    };

    // A keyed side supplies the view's sources, whichever side it is.
    for (prefill, decode) in [
        ("consistent_hashing", "least_load"),
        ("least_load", "consistent_hashing"),
        ("prefix_hash", "prefix_hash"),
        ("prefix_hash", "consistent_hashing"),
    ] {
        let mut expected = PolicySpec::pair_presets(prefill, decode).expect("a pair of presets");
        expected.plans.pd_pair.pairing = Pairing::Strict;
        assert_eq!(
            pair(prefill, decode).policy_document(),
            Ok(with_single(expected, preset("round_robin"))),
            "{prefill} and {decode}"
        );
    }

    // Two sides that read two lists are refused by their policies: with
    // no header configured the prefix ring reads none, and the hash ring
    // still reads the routing key header.
    let mut bare = pair("prefix_hash", "consistent_hashing");
    bare.routing_key_override.headers = Vec::new();
    let clash = unsupported(
        "policy",
        "prefix_hash and consistent_hashing",
        "the two sides read two lists of key sources and a spec names one",
    );
    assert_eq!(bare.policy_document().expect_err("two lists"), clash);

    // The same two lists on separate bindings cost the plan its single
    // binding. The pair's own plan stands, with no configured header.
    let mut apart = pair("prefix_hash", "least_load");
    apart.policy = PolicySettings::ConsistentHashing;
    apart.routing_key_override.headers.clear();
    let alone = pair_alone(&apart).expect("the pair's own document");
    assert_eq!(apart.policy_document().as_ref(), Ok(&alone));
    assert_eq!(
        apart.left_out(&alone),
        Ok(vec![LeftOut {
            plans: vec![PlanName::Single],
            refusal: Some(clash),
        }])
    );

    // A manual side beside the hash ring: the two read one list of a
    // session's sources, and the view names the ring's whole list in
    // its block, its client sources and its target source behind them.
    // The manual policy's rule names its side and no header, and the view
    // lists the session's header alone.
    let ring = preset("consistent_hashing").view.routing_key;
    assert!(ring.is_some(), "the hash ring's block");
    for (prefill, decode, side) in [
        ("manual", "consistent_hashing", "prefill"),
        ("consistent_hashing", "manual", "decode"),
    ] {
        let document = pair(prefill, decode).policy_document();
        let document = document.expect("a document of the two sides");
        let rule = document.rule(0).expect("the manual policy's rule");
        assert_eq!(rule.sides, Some(vec![side.to_string()]), "{side}");
        assert!(rule.sticky_header.is_empty() && rule.headers.is_empty());
        assert_eq!(document.view.routing_key, ring, "{side}");
        assert_eq!(document.view.headers, ["x-smg-routing-key"], "{side}");
        assert_eq!(validated(&document).err(), None, "{side}");

        // The sticky override places neither of the two: each keeps the
        // key's handling to itself. The rule stands with its side named.
        let mut overridden = pair(prefill, decode);
        overridden.routing_key_override.enabled = true;
        let document = overridden.policy_document();
        let document = document.expect("a document under the override");
        let rule = document.rule(0);
        let rule = rule.expect("the manual policy's rule");
        assert_eq!(rule.sides, Some(vec![side.to_string()]), "{side}");
        assert_eq!(validated(&document).err(), None, "{side}");
    }

    // Beside the prefix ring the two read the one configured header, and
    // the rule names it. With none configured the prefix ring reads none
    // and the manual policy still reads the routing key header: the two
    // lists differ, and the settings are refused by the two policies.
    let mut keyed = pair("manual", "prefix_hash");
    keyed.routing_key_override.headers = vec!["x-smg-routing-key".to_string()];
    let document = keyed.policy_document().expect("a document of the two");
    let rule = document.rule(0);
    let rule = rule.expect("the manual policy's rule");
    assert_eq!(rule.sides, Some(vec!["prefill".to_string()]));
    assert_eq!(rule.sticky_header, "x-smg-routing-key");
    assert_eq!(document.view.routing_key, None);
    assert_eq!(validated(&document).err(), None);
    let mut bare = pair("manual", "prefix_hash");
    bare.routing_key_override.headers = Vec::new();
    assert_eq!(
        refusal(&bare),
        ("policy", "manual and prefix_hash".to_string())
    );
}

#[test]
fn a_setting_no_document_says_is_refused_by_its_name() {
    let round_robin = || config(PolicySettings::RoundRobin);
    let mut selection = config(at_flag_defaults("cache_aware"));
    if let PolicySettings::CacheAware {
        selection_policy, ..
    } = &mut selection.policy
    {
        *selection_policy = Some("another".to_string());
    }
    for (refused, setting, value) in [
        (
            RoutingSettings {
                dp_minimum_tokens_scheduler: true,
                ..round_robin()
            },
            "dp_minimum_tokens_scheduler",
            "true",
        ),
        (
            RoutingSettings {
                mode: ModeSettings::Provider("a_provider"),
                ..round_robin()
            },
            "mode",
            "a_provider",
        ),
        (selection, "selection_policy", "another"),
    ] {
        assert_eq!(refusal(&refused), (setting, value.to_string()));
    }
}

/// What a host asks ahead of the document: a provider mode of a gateway
/// of one router is named, and no other configuration is.
#[test]
fn a_provider_mode_of_one_router_is_named_alone() {
    let named = |mode: ModeSettings, enable_igw: bool| {
        RoutingSettings {
            mode,
            enable_igw,
            ..config(PolicySettings::RoundRobin)
        }
        .provider_alone()
    };
    let provider = || ModeSettings::Provider("a_provider");
    assert_eq!(named(provider(), false), Some("a_provider"));
    // Under the multi-router setting the document plans the gateway's
    // self-hosted workers.
    assert_eq!(named(provider(), true), None);
    for many in [false, true] {
        let pair = ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: None,
        };
        let encode = ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        };
        for mode in [ModeSettings::Regular, pair, encode] {
            assert_eq!(named(mode, many), None);
        }
    }
}

#[test]
fn the_pin_to_an_engine_of_a_grouped_worker_moves_no_document() {
    // The dispatch pins a sticky key behind the decision, on the worker
    // the decision names: the document is the same with the pin on.
    let pinned = RoutingSettings {
        grouped_dp_sticky: Some("hash"),
        ..config(PolicySettings::RoundRobin)
    };
    assert_eq!(pinned.policy_document(), Ok(preset("round_robin")));
    assert_eq!(
        pinned.policy_document_in_force(&defaults()),
        Ok(preset("round_robin"))
    );
    // The pin reads the gateway's own key, and a supplied document names
    // its own key sources: beside one the pin is refused by its name.
    let given = RoutingSettings {
        grouped_dp_sticky: Some("hash"),
        policy_spec: Some(preset("least_load")),
        ..defaults()
    };
    assert!(matches!(
        given.policy_document_in_force(&defaults()),
        Err(RoutingSettingsError::UnsupportedSetting {
            setting: "grouped_dp_sticky",
            ..
        })
    ));
}

/// `config` as a gateway of many routers runs it.
fn many_routers(config: RoutingSettings) -> RoutingSettings {
    RoutingSettings {
        enable_igw: true,
        ..config
    }
}

fn pair_mode(prefill: Option<PolicySettings>, decode: Option<PolicySettings>) -> ModeSettings {
    ModeSettings::PrefillDecode {
        prefill_policy: prefill,
        decode_policy: decode,
    }
}

/// `both`, a document of pairs and single requests, with the encode
/// side a gateway of many routers plans ahead of them: the side's
/// default profile, and the pair's binding under the plan of three
/// sides, over the encode phase too. Nothing else of the document
/// differs: the pair's two profiles are the pair plan's.
fn with_encode_side(mut both: PolicySpec) -> PolicySpec {
    let ring = preset("consistent_hashing")
        .profiles
        .remove("consistent_hashing")
        .expect("the preset's profile");
    both.profiles.insert("encode".to_string(), ring);
    let sides = both.bindings.first_mut().expect("the pair's binding");
    sides.plan = Some(PlanName::Epd);
    let Some(ProfileNames::Sides(names)) = &mut sides.profile else {
        panic!("the pair names its sides");
    };
    names.insert("encode".to_string(), "encode".to_string());
    both
}

/// The document `settings` said before a gateway of many routers
/// planned three sides: the plan of two families where it stands, and
/// the mode's own behind it.
fn before_three_sides(settings: &RoutingSettings) -> Result<PolicySpec, RoutingSettingsError> {
    refuse_unsupported(settings)?;
    if let Some(both) = both_families(settings)? {
        let encode_mode = matches!(settings.mode, ModeSettings::EncodePrefillDecode { .. });
        let (mode, main) = (&settings.mode, &settings.policy);
        let overridden = settings.routing_key_override.enabled;
        let checked = encode_mode || override_lands(mode, main, overridden, settings.enable_igw);
        match written(settings, both, LENDS_NO_RING) {
            Err(RoutingSettingsError::UnsupportedSetting { .. }) => {}
            Ok(both) if checked && both.validate().is_err() => {}
            said => return said,
        }
    }
    written(settings, presets(settings)?, LENDS_NO_RING)
}

/// The pair's own document alone, as `presets` plans it: what a pair
/// mode says where its main policy's single binding has no document.
fn pair_alone(config: &RoutingSettings) -> Result<PolicySpec, RoutingSettingsError> {
    presets(config).and_then(|planned| written(config, planned, LENDS_NO_RING))
}

/// A document of two families: `pairs`, a pair's own document, bound over
/// the two phases of a pair, and behind it the binding and the profile
/// of `single`, the main policy's regular document.
fn with_single(mut pairs: PolicySpec, single: PolicySpec) -> PolicySpec {
    pairs.profiles.extend(single.profiles);
    pairs.sessions.extend(single.sessions);
    pairs.bindings.extend(single.bindings);
    without_thresholds(pairs)
}

/// A gateway of one router and the encode mode plan no third side of
/// this kind: each says, to the byte, the document it said before a
/// gateway of many routers planned three sides. One router mounts the
/// three-sided router under the encode mode alone, and the encode
/// mode's plan holds its three sides already.
#[test]
fn one_router_and_the_encode_mode_say_the_document_they_said() {
    let named = |name: &str| Some(at_flag_defaults(name));
    let (mut said, mut manual_pairs) = (0, 0);
    for name in PRESETS {
        let modes = [
            ModeSettings::Regular,
            pair_mode(None, None),
            pair_mode(named(name), named("round_robin")),
            ModeSettings::EncodePrefillDecode {
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            ModeSettings::EncodePrefillDecode {
                encode_policy: named("round_robin"),
                prefill_policy: named(name),
                decode_policy: named("round_robin"),
            },
        ];
        for mode in modes {
            let encode_mode = matches!(mode, ModeSettings::EncodePrefillDecode { .. });
            for connection_mode in [
                ConnectionModeSetting::Http,
                ConnectionModeSetting::Grpc,
                ConnectionModeSetting::Zmq,
            ] {
                let one_router = RoutingSettings {
                    mode: mode.clone(),
                    connection_mode,
                    ..config(at_flag_defaults(name))
                };
                let mut kinds = vec![one_router.clone()];
                if encode_mode {
                    kinds.push(many_routers(one_router));
                }
                for settings in kinds {
                    let row = format!("{name}, {:?}, {connection_mode:?}", settings.mode);
                    let (mode, main) = (&settings.mode, &settings.policy);
                    let three = three_sided(mode, main, settings.enable_igw);
                    assert!(matches!(three, Ok(None)), "{row}");
                    let document = settings.policy_document();
                    assert_eq!(document, before_three_sides(&settings), "{row}");
                    said += usize::from(document.is_ok());
                    let manual = encode_mode && name == "manual";
                    manual_pairs += usize::from(manual && document.is_ok());
                }
            }
        }
    }
    assert_eq!(said, 210, "documents were said");
    // The encode mode under the manual policy says twelve of them: six
    // with the policy on its prefill and its decode side, six with it on
    // the prefill side alone, each of one router and of many, over each
    // connection mode.
    assert_eq!(manual_pairs, 12);
}

/// The plan of three sides falls back to the plan that stood before it,
/// setting by setting. Such a gateway says the document it said, and an
/// encode request meets no binding with an encode side. One kind of
/// setting that falls back so is held here: a main policy the
/// controller's check refuses leaves the plan as it leaves the encode
/// mode's. It does under one manual side of the pair too: the plan of
/// two families then names that side in the manual policy's rule, as
/// the plan of three sides would. Two more have cases of their own: a
/// value the document holds once for every side, as a block size, where
/// the main policy names another than the pair's sides, and a main
/// policy that reads a setting no document says.
#[test]
fn many_routers_keep_the_plan_they_had_where_three_sides_have_no_document() {
    // A ring of more blocks than a request carries: 4,097 of the default
    // size. The settings name no size for it, and the check refuses it.
    let mut ring = at_flag_defaults("prefix_hash");
    if let PolicySettings::PrefixHash {
        prefix_token_count, ..
    } = &mut ring
    {
        *prefix_token_count = 65_552;
    }
    let manual_side = many_routers(RoutingSettings {
        mode: pair_mode(
            Some(at_flag_defaults("manual")),
            Some(PolicySettings::RoundRobin),
        ),
        ..config(ring.clone())
    });
    let unchecked = many_routers(RoutingSettings {
        mode: pair_mode(
            Some(PolicySettings::RoundRobin),
            Some(PolicySettings::RoundRobin),
        ),
        ..config(ring)
    });
    // What the plan of three sides says alone: a document the check
    // refuses.
    let three = |settings: &RoutingSettings| {
        let plan = three_sided(&settings.mode, &settings.policy, settings.enable_igw);
        let plan = plan.expect("the plan's presets");
        written(
            settings,
            plan.expect("a plan of three sides"),
            LENDS_NO_RING,
        )
    };
    for settings in [&unchecked, &manual_side] {
        let checked = three(settings).expect("a written document");
        assert!(checked.validate().is_err());
    }

    for (setting, settings) in [
        ("a main ring past the blocks a request carries", &unchecked),
        ("that ring behind one manual side of a pair", &manual_side),
    ] {
        let said = settings.policy_document();
        assert_eq!(said, before_three_sides(settings), "{setting}");
        let leads = said
            .ok()
            .and_then(|document| document.bindings.first().map(|binding| binding.plan));
        assert_ne!(leads, Some(Some(PlanName::Epd)), "{setting}");
    }
    // The main ring keeps its two families, which the controller's check
    // refuses where it is applied. Behind one manual side of the pair the
    // two families stand too, and the pair's binding names that side in
    // the manual policy's rule.
    let pairs = unchecked
        .policy_document()
        .expect("the plan of two families");
    assert_eq!(pairs.bindings.len(), 2);
    assert_eq!(pairs.bindings[0].plan, Some(PlanName::PdPair));
    let named = manual_side
        .policy_document()
        .expect("the plan of two families");
    assert_eq!(named.bindings.len(), 2);
    assert_eq!(named.bindings[0].plan, Some(PlanName::PdPair));
    let rule = named.rule(0);
    let rule = rule.expect("the manual policy's rule");
    assert_eq!(rule.sides, Some(vec!["prefill".to_string()]));
    // A label is written into the plan that stands: the pair's binding
    // stays ahead of the label's, and no refusal of three sides is its.
    let labelled = with_labels(&unchecked, &[("m", "random")]).expect("a labelled one");
    assert_eq!(labelled.bindings.len(), 3);
    assert_eq!(labelled.bindings[0], pairs.bindings[0]);
    assert_eq!(labelled.bindings[2], pairs.bindings[1]);
}

/// The manual policy on both sides of a pair runs under a plan of three
/// sides. Its rule is the binding's one, and places the pair's two
/// sides: the encode side places an item by its own policy. So a gateway
/// of many routers in a pair mode plans its three sides under that policy
/// as under any other. It does so where both sides name it, and where
/// neither names a policy and the main one is manual. The encode mode
/// says a document, of one router as of many.
///
/// Under the sticky override the pair keeps that plan and its own rule:
/// the override places no manual side. The main policy's single binding
/// behind it takes the override's rule where the override places that
/// policy. The override's header list holds the routing key header, or
/// the settings are refused by that setting's name.
///
/// One manual side of the two is planned as well: the rule names that
/// side and covers it alone. Beside a side the sticky override places it
/// is refused by the override's name, since a binding holds one rule.
/// A manual encode side is refused by its setting's name ahead of the
/// document's check, whatever the pair's two sides run. A regular
/// configuration under the manual policy names no side, so in a gateway
/// of many routers it plans the same three sides, each side of the pair
/// under the main policy, and so does a provider's.
///
/// The gateway's own check starts the encode mode under any policy on
/// its prefill and its decode side: `validate_mode`
/// (`model_gateway/src/config/validation.rs`). It holds the encode side
/// to three policies, the manual one not among them:
/// `validate_encode_policy`, in the same file.
#[test]
fn the_manual_policy_on_both_sides_of_a_pair_runs_under_three_sides() {
    let manual = || Some(at_flag_defaults("manual"));
    let rule = preset("manual").rule(0).cloned();
    assert!(rule.is_some(), "the manual preset's rule");
    let encode_mode = |encode: Option<PolicySettings>, decode: Option<PolicySettings>| {
        ModeSettings::EncodePrefillDecode {
            encode_policy: encode,
            prefill_policy: manual(),
            decode_policy: decode,
        }
    };
    // The stock controller checks a document in a catalog whose leases
    // are on file. It takes each plan of three sides below: the manual
    // policy's rule tells its stages.
    let served = StageRegistry::builtin();
    let on_file = |document: &PolicySpec| document.validate_in(&served, &[]).err();

    // A pair mode of many routers: the document it said under two
    // families, with the encode side ahead of the pair's two.
    let pairs = many_routers(RoutingSettings {
        mode: pair_mode(manual(), manual()),
        ..config(PolicySettings::RoundRobin)
    });
    let two_families = before_three_sides(&pairs).expect("the plan of two families");
    assert_eq!(two_families.bindings[0].plan, Some(PlanName::PdPair));
    let three = pairs.policy_document().expect("the plan of three sides");
    assert_eq!(three, with_encode_side(two_families));
    assert_eq!(three.rule(0), rule.as_ref());
    assert_eq!(validated(&three).err(), None);
    assert_eq!(on_file(&three), None);
    // A label is written into that plan, between its two bindings.
    let labelled = with_labels(&pairs, &[("m", "random")]).expect("a labelled one");
    assert_eq!(labelled.bindings.len(), 3);
    assert_eq!(labelled.bindings[0], three.bindings[0]);
    assert_eq!(labelled.bindings[2], three.bindings[1]);

    // The same plan under a manual main policy whose pair mode names no
    // side. Each side takes the main policy, and the main policy's single
    // binding behind the plan runs under the rule too.
    let unnamed = many_routers(RoutingSettings {
        mode: pair_mode(None, None),
        ..config(at_flag_defaults("manual"))
    });
    let two_families = before_three_sides(&unnamed).expect("the plan of two families");
    assert_eq!(two_families.bindings[0].plan, Some(PlanName::PdPair));
    let three = unnamed.policy_document().expect("the plan of three sides");
    assert_eq!(three, with_encode_side(two_families));
    assert_eq!(three.bindings[0].plan, Some(PlanName::Epd));
    assert_eq!(three.rule(0), rule.as_ref());
    assert_eq!(three.rule(1), rule.as_ref());
    assert_eq!(validated(&three).err(), None);
    assert_eq!(on_file(&three), None);

    // Under the sticky override both keep the plan and their own rule:
    // the override places no manual side. The rule names no header of
    // its own there: its key is read from the view's sources. Behind
    // the named pair the main policy's single binding takes the
    // override's rule, and behind the unnamed one it keeps the manual
    // rule. The override's header list holds the routing key header, or
    // that setting is named.
    let placed = sticky("round_robin").policy_document();
    let placed = placed.expect("the main policy's document under the override");
    let overrides = placed.rule(0).cloned();
    let keyed = rule.clone().map(|mut rule| {
        rule.sticky_header.clear();
        rule
    });
    assert!(overrides.is_some() && overrides != keyed);
    for (settings, single) in [(&pairs, &overrides), (&unnamed, &keyed)] {
        let mut overridden = settings.clone();
        overridden.routing_key_override.enabled = true;
        let two_families = before_three_sides(&overridden).expect("the plan of two families");
        let three = overridden
            .policy_document()
            .expect("the plan of three sides");
        assert_eq!(three, with_encode_side(two_families));
        assert_eq!(three.bindings.len(), 2);
        assert_eq!(three.bindings[0].plan, Some(PlanName::Epd));
        assert_eq!(three.rule(0), keyed.as_ref());
        assert_eq!(three.rule(1), single.as_ref());
        assert_eq!(validated(&three).err(), None);
        overridden.routing_key_override.headers = vec!["x-other".to_string()];
        assert_eq!(
            refusal(&overridden),
            ("routing_key_override.headers", "[\"x-other\"]".to_string())
        );
    }

    // The encode mode of one router: the mode's three presets, with the
    // manual preset's rule on their one binding.
    let one_router = RoutingSettings {
        mode: encode_mode(None, manual()),
        ..config(PolicySettings::RoundRobin)
    };
    let mut own = without_thresholds(
        PolicySpec::epd_presets("consistent_hashing", "manual", "manual")
            .expect("the mode's presets"),
    );
    own.bindings[0].sessions = Some("manual".into());
    own.set_rule(0, rule.clone());
    assert_eq!(one_router.policy_document().as_ref(), Ok(&own));
    assert_eq!(validated(&own).err(), None);
    assert_eq!(on_file(&own), None);
    // Of many routers the main policy's single binding stands behind it.
    let many = many_routers(one_router.clone())
        .policy_document()
        .expect("the document of both families");
    assert_eq!(many.bindings.len(), 2);
    assert_eq!(many.bindings[0].plan, Some(PlanName::Epd));
    assert_eq!(many.rule(0), rule.as_ref());
    assert_eq!(many.bindings[1].sessions, None);
    assert_eq!(validated(&many).err(), None);
    assert_eq!(on_file(&many), None);

    // One manual side of the two, in each mode that plans three sides:
    // the encode mode's prefill side, then the prefill side alone and the
    // decode side alone of a pair mode of many routers. Each says its
    // plan of three sides, and the manual policy's rule names that side
    // and covers it alone. Both checks take the document.
    let one_side = [
        (
            RoutingSettings {
                mode: encode_mode(None, Some(PolicySettings::RoundRobin)),
                ..config(PolicySettings::RoundRobin)
            },
            "prefill",
        ),
        (
            many_routers(RoutingSettings {
                mode: pair_mode(manual(), Some(PolicySettings::RoundRobin)),
                ..config(PolicySettings::RoundRobin)
            }),
            "prefill",
        ),
        (
            many_routers(RoutingSettings {
                mode: pair_mode(Some(PolicySettings::RoundRobin), manual()),
                ..config(PolicySettings::RoundRobin)
            }),
            "decode",
        ),
    ];
    for (settings, side) in &one_side {
        let document = settings.policy_document();
        let document = document.expect("the plan of three sides");
        let binding = &document.bindings[0];
        assert_eq!(binding.plan, Some(PlanName::Epd), "{:?}", settings.mode);
        let named = rule.clone().map(|mut rule| {
            rule.sides = Some(vec![(*side).to_string()]);
            rule
        });
        assert_eq!(document.rule(0), named.as_ref(), "{:?}", settings.mode);
        assert_eq!(validated(&document).err(), None, "{:?}", settings.mode);
        assert_eq!(on_file(&document), None, "{:?}", settings.mode);

        // Under the sticky override the other side is the override's to
        // place, and a binding holds one rule: the settings are refused
        // by the override's name.
        let mut overridden = settings.clone();
        overridden.routing_key_override.enabled = true;
        assert_eq!(
            overridden.policy_document(),
            Err(RoutingSettingsError::UnsupportedSetting {
                setting: "routing_key_override.enabled",
                value: "true".to_string(),
                reason: "the sticky sessions' rule and the manual policy's rule would stand on the two sides of one pair, and a binding holds one rule: run the manual policy on both sides, run consistent_hashing in its place, or switch the override off",
            }),
            "{:?}",
            settings.mode
        );
    }

    // A manual encode side, beside two manual sides, beside one and
    // beside none: its own setting is named whatever the pair's sides run.
    let other = || Some(PolicySettings::RoundRobin);
    for (prefill, decode) in [
        (manual(), manual()),
        (manual(), other()),
        (other(), other()),
    ] {
        let encode = RoutingSettings {
            mode: ModeSettings::EncodePrefillDecode {
                encode_policy: manual(),
                prefill_policy: prefill,
                decode_policy: decode,
            },
            ..config(PolicySettings::RoundRobin)
        };
        for settings in [encode.clone(), many_routers(encode)] {
            assert_eq!(
                settings.policy_document(),
                Err(RoutingSettingsError::UnsupportedSetting {
                    setting: "encode_policy",
                    value: "manual".to_string(),
                    reason:
                        "a session rule places no item: an item goes to its encoder by its side's policy",
                }),
                "{:?}",
                settings.mode
            );
        }
    }

    // A regular configuration under the manual policy names no side, so
    // each side of a pair takes the main policy. In a gateway of many
    // routers it says the document of the pair mode that names no side:
    // the plan of three sides, and its single requests behind it. A
    // gateway's own routing places such a pair the same way: a side with
    // no policy of its own is placed by the main one.
    let pairs_unnamed = unnamed.policy_document();
    let regular = many_routers(config(at_flag_defaults("manual")));
    let said = regular.policy_document();
    assert_eq!(said, pairs_unnamed);
    let said = said.expect("the plan of three sides");
    assert_eq!(said.bindings[0].plan, Some(PlanName::Epd));
    assert_eq!(said.rule(0), rule.as_ref());
    assert_eq!(said.rule(1), rule.as_ref());
    // A provider's configuration under it, the same: of many routers it
    // plans the gateway's own workers as a regular configuration does.
    let provider = many_routers(RoutingSettings {
        mode: ModeSettings::Provider("a_provider"),
        ..config(at_flag_defaults("manual"))
    });
    assert_eq!(provider.policy_document(), pairs_unnamed);
    // Of one router the regular configuration serves no pair, and its
    // document binds its single requests alone.
    let alone = config(at_flag_defaults("manual")).policy_document();
    assert_eq!(alone.map(|document| document.bindings.len()), Ok(1));
}

#[test]
fn many_routers_plan_one_family_where_the_other_has_no_document() {
    // A main policy of `cache_aware` that names a selection policy has
    // no document, while the hash ring on both sides of the pair has
    // one. The pair configuration's document then plans pairs alone.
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
    let pairs_alone = pair_alone(&keyed);
    assert!(pairs_alone.is_ok(), "{pairs_alone:?}");
    assert_eq!(many_routers(keyed.clone()).policy_document(), pairs_alone);
    // The same main policy alone is refused by the setting's name.
    keyed.mode = ModeSettings::Regular;
    assert_eq!(
        refusal(&many_routers(keyed)),
        ("selection_policy", "another".to_string())
    );

    // Under the sticky override the pairs are planned alone the same way.
    // A main hash ring reads the routing key header as sent behind the
    // override's headers where they leave it unnamed, and no document
    // says that read: the sides the override places keep their rule.
    let mut unnamed = many_routers(round_robin_pairs_under(PolicySettings::ConsistentHashing));
    unnamed.routing_key_override.enabled = true;
    unnamed.routing_key_override.headers = vec!["x-other".to_string()];
    let pairs_alone = pair_alone(&unnamed);
    assert!(pairs_alone.is_ok(), "{pairs_alone:?}");
    assert_eq!(unnamed.policy_document(), pairs_alone);
    unnamed.mode = ModeSettings::Regular;
    assert_eq!(refusal(&unnamed).0, "routing_key_override.headers");

    // A main prefix ring of 65,552 tokens holds more blocks than a request
    // carries, and the controller's check refuses its profile. Beside
    // sides that read the key themselves such a gateway said the pair's
    // own document before the override's rule had one under many routers,
    // and it keeps it.
    let mut uncarried = at_flag_defaults("prefix_hash");
    if let PolicySettings::PrefixHash {
        prefix_token_count, ..
    } = &mut uncarried
    {
        *prefix_token_count = 65_552;
    }
    let mut kept = many_routers(RoutingSettings {
        mode: pair_mode(
            Some(PolicySettings::ConsistentHashing),
            Some(PolicySettings::ConsistentHashing),
        ),
        ..config(uncarried)
    });
    kept.routing_key_override.enabled = true;
    let pairs_alone = pair_alone(&kept);
    assert!(pairs_alone.is_ok(), "{pairs_alone:?}");
    assert_eq!(kept.policy_document(), pairs_alone);
    let own = pairs_alone.expect("the pair's own document");
    assert_eq!(validated(&own).err(), None);
    // Beside sides the override places, the same main policy leaves the
    // pair's plan alone too, with the rule on it: main refused that start.
    kept.mode = pair_mode(
        Some(PolicySettings::RoundRobin),
        Some(PolicySettings::RoundRobin),
    );
    let ruled_alone = pair_alone(&kept);
    assert!(ruled_alone.is_ok(), "{ruled_alone:?}");
    assert_eq!(kept.policy_document(), ruled_alone);
}

/// A gateway of many routers in the encode mode serves single workers
/// beside its encoders and pairs: a model of single workers is placed
/// by the main policy. So its document binds the mode's three sides
/// over their phases and every other request behind them, in that
/// order: the first binding that matches a request decides it.
#[test]
fn the_encode_mode_of_many_routers_binds_a_single_request_behind_its_sides() {
    let encode_mode = |encode: Option<PolicySettings>, sides: Option<PolicySettings>| {
        ModeSettings::EncodePrefillDecode {
            encode_policy: encode,
            decode_policy: sides.clone(),
            prefill_policy: sides,
        }
    };
    let settings = many_routers(RoutingSettings {
        mode: encode_mode(None, None),
        ..config(PolicySettings::RoundRobin)
    });
    let document = settings.policy_document().expect("the mode's document");
    assert_eq!(
        serde_json::to_value(&document.bindings).expect("a written form"),
        json!([
            {
                "match": { "model": "*" },
                "overload": { "enabled": false, "shed_when_all_vetoed": false },
                "plan": "epd",
                "profile": { "decode": "decode", "encode": "encode", "prefill": "prefill" },
            },
            {
                "match": { "model": "*" },
                "overload": { "enabled": false, "shed_when_all_vetoed": false },
                "profile": "round_robin",
            },
        ]),
    );
    let applied = validated(&document).expect("the controller takes the document");
    assert_ne!(
        applied.engine().place_for("", Phase::Single),
        Place::Unbound
    );

    // A prefix ring keeps the depth its key ends at. Where the main
    // policy names a size that depth does not end on, blocks of 512
    // under 256 tokens, the mode's own document stands, as it does
    // under one router, and the controller takes it.
    let ringed = RoutingSettings {
        mode: encode_mode(None, Some(at_flag_defaults("prefix_hash"))),
        ..config(cache_aware_over(512))
    };
    let own = ringed.policy_document().expect("the mode's own document");
    assert!(validated(&own).is_ok());
    assert_eq!(many_routers(ringed).policy_document().as_ref(), Ok(&own));

    // A main policy the controller's check refuses is no document of
    // the single family: a prefix ring the view carries no block for
    // (its depth past the blocks a request carries, or a boundary under
    // one block). The mode's own document stands there too, the
    // controller takes it, and no binding takes a single request under
    // it. A ring under one block is no such policy: the settings name the
    // size it counts in, unless a boundary would then count more blocks
    // than a request carries.
    let mut mains = Vec::new();
    for (depth, boundaries, alone) in [
        (15, vec![], false),
        (8, vec![], false),
        (8, vec![65_536], true),
        (16, vec![], false),
        (65_551, vec![], false),
        (65_552, vec![], true),
        (256, vec![8], true),
    ] {
        let named = format!("a main ring of {depth} tokens over {boundaries:?}");
        let mut main = at_flag_defaults("prefix_hash");
        if let PolicySettings::PrefixHash {
            prefix_token_count,
            cache_boundaries,
            ..
        } = &mut main
        {
            (*prefix_token_count, *cache_boundaries) = (depth, boundaries);
        }
        mains.push((named, main, alone));
    }
    // A selection temperature, an overlap decay, an accounting time and
    // the uncached credit are settings the build runs, the credit beside
    // a hash index too: the check takes each, as it takes a policy that
    // sets none.
    for (setting, alone) in [
        ("", false),
        ("overlap_decay", false),
        ("selection_temperature", false),
        ("selection_accounting_ttl_ms", false),
        ("balance_uncached_credit", false),
        ("the credit beside a hash index", false),
    ] {
        let mut main = at_flag_defaults("cache_aware");
        if let PolicySettings::CacheAware {
            overlap_decay,
            selection_temperature,
            selection_accounting_ttl_ms,
            balance_uncached_credit,
            cache_index,
            cache_boundaries,
            ..
        } = &mut main
        {
            match setting {
                "overlap_decay" => *overlap_decay = 0.5,
                "selection_temperature" => *selection_temperature = 0.05,
                "selection_accounting_ttl_ms" => *selection_accounting_ttl_ms = 200,
                "balance_uncached_credit" => *balance_uncached_credit = true,
                "the credit beside a hash index" => {
                    *balance_uncached_credit = true;
                    *cache_index = IndexKind::Hash;
                    *cache_boundaries = vec![512, 2048];
                }
                _ => {}
            }
        }
        let named = format!("a cache-aware main policy that sets {setting:?}");
        mains.push((named, main, alone));
    }
    for (named, main, alone) in mains {
        let round_robin = Some(PolicySettings::RoundRobin);
        let uncarried = RoutingSettings {
            mode: encode_mode(round_robin.clone(), round_robin),
            ..config(main)
        };
        let own = uncarried
            .policy_document()
            .expect("the mode's own document");
        let said = many_routers(uncarried)
            .policy_document()
            .expect("the settings' document");
        let applied = validated(&said).unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
        let unplaced = applied.engine().place_for("", Phase::Single) == Place::Unbound;
        assert_eq!((said == own, unplaced), (alone, alone), "{named}");
    }

    // No configuration of the mode loses its document to its single
    // request. Every policy is the main one in turn, the encode side
    // and the pair's sides are unnamed or of one policy, and the sticky
    // override is off and on. Where the mode's own document, as
    // `presets` plans it, is refused, the settings' is refused by the
    // same sentence. Where the controller's check takes the mode's
    // own, it takes the settings', which binds a single request behind
    // the mode's sides. Under the override the rule stands on that
    // second binding for every main policy the override places,
    // whatever the mode's sides: the gateway's sticky map places the
    // single request. The mode's binding holds the rule too, on the
    // sides of its pair the override places. Beside sides of the hash
    // ring the second binding's is the document's one rule, and beside
    // sides of the manual policy the mode's binding holds that policy's
    // own rule.
    let unnamed_or_each = || std::iter::once(None).chain(PRESETS.iter().copied().map(Some));
    let placed = [
        "random",
        "round_robin",
        "passthrough",
        "power_of_two",
        "least_load",
        "prefix_hash",
        "cache_aware",
        "bucket",
    ];
    let mut ruled_behind = Vec::new();
    for main in PRESETS {
        for encode in unnamed_or_each() {
            for sides in unnamed_or_each() {
                for sticky in [false, true] {
                    let named = format!("{main} over {encode:?} and {sides:?}, {sticky}");
                    let mut swept = many_routers(RoutingSettings {
                        mode: encode_mode(
                            encode.map(at_flag_defaults),
                            sides.map(at_flag_defaults),
                        ),
                        ..config(at_flag_defaults(main))
                    });
                    swept.routing_key_override.enabled = sticky;
                    let alone =
                        presets(&swept).and_then(|planned| written(&swept, planned, LENDS_NO_RING));
                    let said = swept.policy_document();
                    let (Ok(one), Ok(both)) = (&alone, &said) else {
                        assert_eq!(said, alone, "{named}");
                        continue;
                    };
                    let taken = validated(one).is_ok();
                    assert_eq!(validated(both).is_ok(), taken, "{named}");
                    if !taken {
                        continue;
                    }
                    assert_eq!(both.bindings.len(), 2, "{named}");
                    let ruled = |at: usize| both.bindings[at].sessions.is_some();
                    // Under each encode side, so none of them alone can
                    // lose the rule.
                    if sticky && placed.contains(&main) {
                        assert!(ruled(1), "{named}");
                    }
                    // A rule on the single request's binding that is not
                    // the manual policy's own: the override's, with
                    // whether the mode's binding holds a rule beside it.
                    if sticky && main != "manual" && ruled(1) {
                        let behind = (main, sides, ruled(0));
                        if !ruled_behind.contains(&behind) {
                            ruled_behind.push(behind);
                        }
                    }
                }
            }
        }
    }
    // Beside the ring's sides the mode's binding holds no rule. Beside
    // the manual policy's sides it holds that policy's, and beside every
    // other the override's.
    let behind = |main| {
        let ruled = move |sides| (main, sides, sides != Some("consistent_hashing"));
        unnamed_or_each().map(ruled)
    };
    let expected: Vec<_> = placed.into_iter().flat_map(behind).collect();
    assert_eq!(ruled_behind, expected);
}

/// The labels of these models, each with the preset name its label
/// resolves to.
fn labels(named: &[(&str, &str)]) -> BTreeMap<String, String> {
    named
        .iter()
        .map(|&(model, policy)| (model.to_owned(), policy.to_owned()))
        .collect()
}

/// The settings' document with these labels.
fn with_labels(
    settings: &RoutingSettings,
    named: &[(&str, &str)],
) -> Result<PolicySpec, RoutingSettingsError> {
    settings.policy_document_with_labels(&labels(named))
}

/// A label's refusal, in its three parts.
fn label_error(model: &str, policy: &str, reason: &str) -> RoutingSettingsError {
    RoutingSettingsError::Label {
        model: model.to_owned(),
        policy: policy.to_owned(),
        reason: reason.to_owned(),
    }
}

/// A main policy that is not the label's: round robin, and `random`
/// beside a label of round robin.
fn main_beside(label: &str) -> PolicySettings {
    at_flag_defaults(if label == "round_robin" {
        "random"
    } else {
        "round_robin"
    })
}

/// The profile the document binds a single request of `model` to, as
/// the controller's check builds the document.
fn single_profile(document: &PolicySpec, model: &str) -> String {
    let engine = document
        .validate_with(&["x-smg-tenant-id"])
        .expect("the controller's check takes the document");
    let binding = engine
        .binding(model, Phase::Single)
        .expect("a binding for the model's single request");
    engine.profiles()[usize::from(binding.profile)].name.clone()
}

/// The index the document answers for `model`: its most specific entry,
/// or the defaults where no entry names the model.
fn index_of(document: &PolicySpec, model: &str) -> IndexSpec {
    let entry = document.index_for(model);
    entry.map_or_else(IndexSpec::default, |(_, index)| index.clone())
}

/// A pair configuration with round robin on both sides, under `main`.
fn round_robin_pairs_under(main: PolicySettings) -> RoutingSettings {
    RoutingSettings {
        mode: pair_mode(
            Some(PolicySettings::RoundRobin),
            Some(PolicySettings::RoundRobin),
        ),
        ..config(main)
    }
}

/// The cache-aware policy at its flags' defaults, over blocks of `blocks`.
fn cache_aware_over(blocks: usize) -> PolicySettings {
    let mut policy = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware { block_size, .. } = &mut policy {
        *block_size = blocks;
    }
    policy
}

/// No pair mode loses its document to its single request. Every policy
/// is the main one in turn, the sides are unnamed or both of one policy,
/// and the sticky override is off and on. Where the pair's own document
/// is refused, the mode's is refused by the same sentence. Where the
/// controller's check takes the pair's own document, it takes the
/// mode's, which binds a single request behind the pair in every one.
#[test]
fn no_pair_mode_loses_its_document_to_its_single_request() {
    for main in PRESETS {
        for sides in std::iter::once(None).chain(PRESETS.iter().copied().map(Some)) {
            for sticky in [false, true] {
                let mut settings = RoutingSettings {
                    mode: pair_mode(sides.map(at_flag_defaults), sides.map(at_flag_defaults)),
                    ..config(at_flag_defaults(main))
                };
                settings.routing_key_override.enabled = sticky;
                let named = format!("{main} over {sides:?}, the override {sticky}");
                let (alone, said) = (pair_alone(&settings), settings.policy_document());
                let (Ok(own), Ok(both)) = (&alone, &said) else {
                    assert_eq!(said, alone, "{named}");
                    continue;
                };
                let taken = validated(own).is_ok();
                assert_eq!(validated(both).is_ok(), taken, "{named}");
                assert!(!taken || both.bindings.len() == 2, "{named}");
            }
        }
    }
}
