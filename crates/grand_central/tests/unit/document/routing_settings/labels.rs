//! Cases of a label, the policy a model's workers name for it. They hold
//! a label's session rule, where it adds no binding, its index, and
//! what it changes in the view. Refusals stand here too: the settings'
//! own under a label, a label that cannot stand beside the settings, and
//! a parting of the presets, which is no label's refusal.
//! A label's profile and its binding stand here as well: the numbers its
//! policies are built at, the profile's name and text, the binding and its
//! place, a label's own refusal and its bounds, labels beside the settings,
//! the labelled models' order and counts, and a profile beside a pair's side.

use super::*;

/// Each policy keeps its own session rule. Under a main policy of
/// `manual` a round robin label has no rule, so its requests take
/// turns. In a gateway of many routers under the sticky override that
/// main policy keeps its bindings, and the label takes the override's
/// rule. Under round robin a `manual` label brings the manual rule and
/// its header to the view. A hash ring label puts its sources in the view.
#[test]
fn a_label_keeps_its_own_rule_and_shares_the_views_key() {
    let manual = config(at_flag_defaults("manual"));
    let own = manual.policy_document().expect("the manual document");
    let document = with_labels(&manual, &[("m", "round_robin")]).expect("a labelled one");
    assert_eq!(document.bindings[0].sessions, None);
    assert_eq!(document.view.routing_key, None);
    assert!(own.bindings[0].sessions.is_some());
    assert_eq!(document.bindings[1], own.bindings[0]);
    assert_eq!(document.view, own.view);

    // A gateway of many routers under the sticky override, the same way
    // round. The manual main keeps its two bindings and its own rule: the
    // override places no manual side. The round robin label takes the
    // rule its policy gets as the main policy there. Both rules read
    // the view's key. A label changes no family the document binds.
    let mut sticky = many_routers(manual);
    sticky.routing_key_override.enabled = true;
    let own = sticky.policy_document().expect("the manual document");
    let document = with_labels(&sticky, &[("m", "round_robin")]).expect("a labelled one");
    let [sides, single] = own.bindings.as_slice() else {
        panic!("three sides and a single binding, not {:?}", own.bindings);
    };
    assert_eq!(sides.plan, Some(PlanName::Epd));
    assert_eq!(document.bindings.len(), 3);
    assert_eq!(&document.bindings[0], sides);
    assert_eq!(&document.bindings[2], single);
    let as_main = RoutingSettings {
        policy: at_flag_defaults("round_robin"),
        ..sticky.clone()
    };
    let as_main = as_main.policy_document().expect("the round robin document");
    assert_eq!(document.view.routing_key, as_main.view.routing_key);
    let single_at = as_main.bindings.len() - 1;
    let label = &document.bindings[1];
    assert_eq!(label.matcher.model, "m");
    assert!(document.rule(1).is_some());
    assert_eq!(document.rule(1), as_main.rule(single_at));
    assert_ne!(document.rule(1), own.rule(1));
    assert_eq!(sticky.left_out(&document), Ok(Vec::new()));

    let turns = config(at_flag_defaults("round_robin"));
    let own = turns.policy_document().expect("the round robin document");
    assert!(own.view.headers.is_empty());
    let document = with_labels(&turns, &[("m", "manual")]).expect("a labelled one");
    assert_eq!(document.rule(0), preset("manual").rule(0));
    assert_eq!(document.view.headers, ["x-smg-routing-key"]);
    assert_eq!(document.bindings[1], own.bindings[0]);
    let document = with_labels(&turns, &[("m", "consistent_hashing")]).expect("a labelled one");
    let mut view = own.view;
    view.routing_key = preset("consistent_hashing").view.routing_key;
    assert_eq!(document.view, view);
    assert_eq!(document.bindings[0].sessions, None);
}

/// A `manual` label stands beside a prefix ring that names no source.
/// With no routing key header configured and the override off, the
/// prefix ring reads no key: its binding names no rule, and its ring
/// places by the prompt alone. The label's own rule names the routing key
/// header, so the view writes no block and the prefix ring's requests
/// still read no key. The settings' own binding stands as it does with
/// no label.
#[test]
fn a_manual_label_names_its_header_beside_a_prefix_ring_with_no_source() {
    let mut settings = config(at_flag_defaults("prefix_hash"));
    settings.routing_key_override.headers.clear();
    let own = settings
        .policy_document()
        .expect("the prefix ring's document");
    assert_eq!(own.view.routing_key, None);
    let document = with_labels(&settings, &[("m", "manual")]).expect("a labelled one");
    let [label, prefix] = document.bindings.as_slice() else {
        panic!(
            "the label and the main binding, not {:?}",
            document.bindings
        );
    };
    assert_eq!(document.view.routing_key, None);
    assert_eq!(document.view.headers, ["x-smg-routing-key"]);
    assert_eq!(label.matcher.model, "m");
    assert_eq!(label.profile, Some("manual:m".into()));
    let rule = document.rule(0).expect("the manual label's rule");
    assert_eq!(rule.sticky_header, "x-smg-routing-key");
    assert!(rule.headers.is_empty());
    assert_eq!(prefix.sessions, None);
    assert_eq!(prefix, &own.bindings[0]);
}

/// A prefix ring's label that names no source is refused beside the hash
/// ring, whose list the view writes: every binding's requests read the
/// view's block, and the label's ring would place by a key that its
/// policy never read. The refusal is the label's, and names the two
/// policies in the order their sides are read.
#[test]
fn a_prefix_label_with_no_source_is_refused_beside_the_hash_ring() {
    let mut settings = config(at_flag_defaults("consistent_hashing"));
    settings.routing_key_override.headers.clear();
    assert_eq!(
        with_labels(&settings, &[("m", "prefix_hash")]),
        Err(label_error(
            "m",
            "prefix_hash",
            "policy = consistent_hashing and prefix_hash: the two sides read two lists of key sources and a spec names one"
        )),
    );
}

/// A `manual` label and a prefix ring's label that names no source stand
/// together, in either order: each side is read once, and the rule names
/// its own header. The label behind them is the hash ring's, whose list
/// the view writes. It brings the refusal in both orders, by the prefix
/// ring's name and its own.
#[test]
fn the_label_that_needs_the_key_in_the_view_is_refused_in_either_order() {
    let mut settings = config(at_flag_defaults("random"));
    settings.routing_key_override.headers.clear();
    for (first, second) in [("manual", "prefix_hash"), ("prefix_hash", "manual")] {
        let named = [("a", first), ("b", second), ("c", "consistent_hashing")];
        assert_eq!(
            with_labels(&settings, &named),
            Err(label_error(
                "c",
                "consistent_hashing",
                "policy = prefix_hash and consistent_hashing: the two sides read two lists of key sources and a spec names one"
            )),
            "{first} and {second}"
        );
    }
}

/// Where the settings' document binds no single request, no label is
/// bound and the model's single requests stay refused: a pair mode of
/// one router over gRPC, the encode mode of one router, and a pair
/// planned alone for a main policy's setting no document says.
#[test]
fn a_label_adds_no_binding_where_no_single_request_is_bound() {
    let pairs = || round_robin_pairs_under(at_flag_defaults("least_load"));
    let mut unsaid = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware {
        selection_policy, ..
    } = &mut unsaid
    {
        *selection_policy = Some("another".to_owned());
    }
    for (settings, sides) in [
        (
            RoutingSettings {
                connection_mode: ConnectionModeSetting::Grpc,
                ..pairs()
            },
            2,
        ),
        (
            RoutingSettings {
                mode: ModeSettings::EncodePrefillDecode {
                    encode_policy: None,
                    prefill_policy: None,
                    decode_policy: None,
                },
                ..config(at_flag_defaults("round_robin"))
            },
            3,
        ),
        (round_robin_pairs_under(unsaid), 2),
    ] {
        let own = settings
            .policy_document()
            .expect("a document of the mode alone");
        assert_eq!(own.bindings.len(), 1);
        let names = own.bindings[0].profile.as_ref().expect("the sided plan");
        assert_eq!(names.sides().count(), sides);
        assert_eq!(with_labels(&settings, &[("m", "random")]), Ok(own));
        // A label's own id and name are checked here as everywhere.
        assert_eq!(
            with_labels(&settings, &[("m", "none")]),
            Err(label_error(
                "m",
                "none",
                &SpecError::UnknownPreset("none".to_owned()).to_string()
            ))
        );
        assert!(matches!(
            with_labels(&settings, &[("m*", "random")]),
            Err(RoutingSettingsError::Label { model, .. }) if model == "m*"
        ));
    }
    // What a label's binding would cost the document is checked only
    // where the binding is written: a ring another block size refuses
    // beside a single binding is passed over where there is none.
    let blocks = round_robin_pairs_under(cache_aware_over(48));
    assert!(matches!(
        with_labels(&blocks, &[("m", "prefix_hash")]),
        Err(RoutingSettingsError::Label { reason, .. }) if reason.starts_with("block_size = 16 and 48: ")
    ));
    let unbound = RoutingSettings {
        connection_mode: ConnectionModeSetting::Grpc,
        ..blocks
    };
    let own = unbound.policy_document().expect("the pair's document");
    assert_eq!(own.bindings.len(), 1);
    assert_eq!(with_labels(&unbound, &[("m", "prefix_hash")]), Ok(own));
}

/// Settings no document says are refused as before, whatever the
/// labels: the settings' own refusal comes first.
#[test]
fn settings_no_document_says_are_refused_as_before_under_a_label() {
    let rank = RoutingSettings {
        dp_minimum_tokens_scheduler: true,
        ..config(at_flag_defaults("round_robin"))
    };
    let mut sticky_ring = config(at_flag_defaults("consistent_hashing"));
    sticky_ring.routing_key_override.enabled = true;
    sticky_ring.routing_key_override.headers = vec!["x-session".to_owned()];
    for settings in [rank, sticky_ring] {
        let refusal = settings.policy_document().expect_err("no document");
        for named in [
            &[("m", "random")][..],
            &[("m*", "random")],
            &[("m", "none")],
        ] {
            assert_eq!(with_labels(&settings, named).as_ref(), Err(&refusal));
        }
    }
}

/// The builder's refusal of a setting under a label's policy is the
/// label's, by its model and its policy. A parting of the presets and
/// this module is not: it passes as it is, so a host that leaves a
/// refused label out does not leave it unsaid.
#[test]
fn a_parting_of_the_presets_is_no_labels_refusal() {
    let policy = PolicySettings::Random;
    let parted = || {
        [
            RoutingSettingsError::NoStage {
                policy: "random",
                stage: "picker",
            },
            RoutingSettingsError::NoPart {
                policy: "random",
                part: "profile",
            },
            RoutingSettingsError::Document(SpecError::UnknownPreset("random".to_owned())),
        ]
    };
    for (passed, parted) in parted().into_iter().zip(parted()) {
        assert_eq!(label_refused("m", &policy, passed), parted);
    }
    let setting = || unsupported("worker_warmup_secs", 7, "no document says it");
    assert_eq!(
        label_refused("m", &policy, setting()),
        label_error("m", "random", &setting().to_string())
    );
}

/// A label's policy that cannot stand beside the settings' own is
/// refused as two sides of the settings are, by the builder's own
/// sentence. The settings' document keeps its families: the refusal is
/// the label's, and no family is left out for it. A prefix ring keeps
/// the depth its key ends at, which blocks of 48 would cut short, and
/// the builder holds one list of cache boundaries and one list of key
/// sources for the document.
///
/// A label's ring is held to the document's block size in a gateway of
/// many routers too, where the settings' own document stands as it
/// stood. Unrefused, that label's ring would have no whole block. The
/// controller's check would then refuse the document of every model,
/// with no label named.
#[test]
fn a_label_that_cannot_stand_beside_the_settings_is_refused_by_name() {
    let mut bare = config(at_flag_defaults("prefix_hash"));
    bare.routing_key_override.headers.clear();
    assert_eq!(
        with_labels(&bare, &[("m", "consistent_hashing")]),
        Err(label_error(
            "m",
            "consistent_hashing",
            "policy = prefix_hash and consistent_hashing: the two sides read two lists of key sources and a spec names one"
        )),
    );

    let blocks = config(cache_aware_over(48));
    assert_eq!(
            with_labels(&blocks, &[("m", "prefix_hash")]),
            Err(label_error(
                "m",
                "prefix_hash",
                "block_size = 16 and 48: a prefix ring counts its key in the document's one block size, and its depth or a cache boundary ends on no whole block of the size another binding's policy names, or holds more of those blocks than a request carries"
            )),
        );
    let fleet = many_routers(config(cache_aware_over(512)));
    let own = fleet.policy_document().expect("the fleet's own document");
    assert_eq!(own.bindings.len(), 2);
    assert_eq!(
            with_labels(&fleet, &[("m", "prefix_hash")]),
            Err(label_error(
                "m",
                "prefix_hash",
                "block_size = 16 and 512: a prefix ring counts its key in the document's one block size, and its depth or a cache boundary ends on no whole block of the size another binding's policy names, or holds more of those blocks than a request carries"
            )),
        );
    assert_eq!(
        with_labels(&fleet, &[("m", "random")]).map(|document| document.bindings.len()),
        Ok(3)
    );

    let mut cut = at_flag_defaults("prefix_hash");
    if let PolicySettings::PrefixHash {
        cache_boundaries, ..
    } = &mut cut
    {
        *cache_boundaries = vec![64];
    }
    let cut = config(cut);
    assert!(cut.policy_document().is_ok());
    match with_labels(&cut, &[("m", "cache_aware")]) {
        Err(RoutingSettingsError::Label {
            model,
            policy,
            reason,
        }) => {
            assert_eq!((model.as_str(), policy.as_str()), ("m", "cache_aware"));
            assert!(reason.starts_with("cache_boundaries = "), "{reason}");
        }
        other => panic!("expected the label refused by its boundaries, got {other:?}"),
    }
}

/// A label's index stands under its model's own id, where it says
/// another thing than the document answers for that model without it.
/// So a `cache_aware` label builds beside a pair's `cache_aware` side
/// that names another index, and each model reads its own. Two sides of
/// the settings that name two indexes are refused, as before.
///
/// A label whose index is the one the settings wrote adds no entry, and
/// neither does a label of a policy that names no index. Under settings
/// that write none, each `cache_aware` label writes its model's entry.
#[test]
fn a_labels_index_stands_under_its_models_id() {
    let of_label = IndexSpec {
        max_size: 10_000,
        sweep_s: 30,
        ..IndexSpec::default()
    };
    let indexed =
        |prefill: Option<PolicySettings>, decode: Option<PolicySettings>| RoutingSettings {
            mode: pair_mode(prefill, decode),
            ..config(at_flag_defaults("round_robin"))
        };
    let at_flags = || Some(at_flag_defaults("cache_aware"));
    let as_a_label = || PolicySettings::of_label("cache_aware");
    let two_sides = indexed(at_flags(), as_a_label()).policy_document();
    assert!(two_sides.is_err(), "two sides of two indexes");

    let settings = indexed(at_flags(), None);
    let own = settings.policy_document().expect("the settings' document");
    assert_ne!(
        index_of(&own, "m"),
        of_label,
        "the pair's side names another"
    );
    let labels = [("m", "cache_aware"), ("n", "random")];
    let document = with_labels(&settings, &labels).expect("each model its own index");
    assert_eq!(document.index.get("m"), Some(&of_label));
    assert_eq!(document.index.get("n"), None, "`random` names no index");
    assert_eq!(document.index.get("*"), own.index.get("*"));
    assert_eq!(document.index.len(), own.index.len() + 1);
    assert_eq!(index_of(&document, "m"), of_label);
    assert_eq!(index_of(&document, "n"), index_of(&own, "n"));

    // A pair's side at a size of its own writes a `*` of another value.
    // The label's entry stands beside it, and each model reads its own.
    let sized = indexed(Some(cache_aware(0.3, 64, 1.5, 60, 1024)), None);
    let own = sized.policy_document().expect("the settings' document");
    let star = own.index.get("*").cloned().expect("a `*` of the settings");
    assert_ne!(star, of_label, "the pair's side names another");
    let document = with_labels(&sized, &[("m", "cache_aware")]).expect("beside a `*`");
    assert_eq!(document.index.get("*"), Some(&star));
    assert_eq!(document.index.get("m"), Some(&of_label));
    assert_eq!(index_of(&document, "n"), star);

    let same = indexed(as_a_label(), None);
    let own = same.policy_document().expect("the settings' document");
    assert_eq!(
        index_of(&own, "m"),
        of_label,
        "the settings wrote the label's"
    );
    let document = with_labels(&same, &[("m", "cache_aware")]).expect("a labelled one");
    assert_eq!(document.index, own.index);

    let none = config(at_flag_defaults("round_robin"));
    let labels = [("m", "cache_aware"), ("n", "cache_aware")];
    let document = with_labels(&none, &labels).expect("two labelled ones");
    assert_eq!(
        document.index.into_iter().collect::<Vec<_>>(),
        [
            ("m".to_owned(), of_label.clone()),
            ("n".to_owned(), of_label)
        ]
    );
}

/// What a label changes outside its own profile and binding. Under
/// settings that set nothing, `manual` lists its header in the view
/// and the rings write the view's key. `cache_aware` alone writes the
/// index block, its model's own entry at the label's size and sweep.
/// No label writes a signal. Under the sticky override beside a main
/// policy of the hash ring, whose view lists no header, a label the
/// override places adds the override's headers to the view.
#[test]
fn a_label_changes_the_view_for_its_headers_or_its_routing_key() {
    let mut changed = Vec::new();
    for name in PRESETS {
        let settings = config(main_beside(name));
        let own = settings.policy_document().expect("the settings' document");
        let document = with_labels(&settings, &[("m", name)]).expect("a labelled one");
        assert_eq!(document.signals, own.signals, "{name}");
        assert_eq!(document.plans, own.plans, "{name}");
        assert_eq!(document.view, preset(name).view, "{name}");
        if document.view != own.view {
            changed.push(("view", name));
        }
        if document.index != own.index {
            changed.push(("index", name));
        }
    }
    assert_eq!(
        changed,
        [
            ("view", "consistent_hashing"),
            ("view", "prefix_hash"),
            ("view", "manual"),
            ("index", "cache_aware"),
        ]
    );
    let labelled = with_labels(
        &config(at_flag_defaults("round_robin")),
        &[("m", "cache_aware")],
    )
    .expect("a labelled one");
    let index = IndexSpec {
        max_size: 10_000,
        sweep_s: 30,
        ..IndexSpec::default()
    };
    assert_eq!(
        labelled.index.into_iter().collect::<Vec<_>>(),
        [("m".to_owned(), index)]
    );

    let mut ring = config(at_flag_defaults("consistent_hashing"));
    ring.routing_key_override.enabled = true;
    let own = ring.policy_document().expect("the ring's document");
    assert!(own.view.headers.is_empty());
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        let document = with_labels(&ring, &[("m", name)]).expect("a labelled one");
        assert_eq!(document.view.headers, ["x-smg-routing-key"], "{name}");
    }
}

/// A label builds each policy as the gateway's registry builds it from
/// a name alone. Eight of the ten are the policy at its flags' defaults,
/// the preset. `cache_aware` and `bucket` are not: seven numbers are the
/// registry's own, and tidying them to the presets' turns this case red.
/// A name's spelling is its host's to resolve: only a preset's name
/// names a policy here.
#[test]
fn a_label_builds_two_policies_at_other_numbers_than_their_presets() {
    for name in PRESETS {
        let by_label = PolicySettings::of_label(name).expect("a policy of each preset's name");
        assert_eq!(by_label.name(), name);
        let preset = by_label == at_flag_defaults(name);
        assert_eq!(preset, !["cache_aware", "bucket"].contains(&name), "{name}");
    }
    assert_eq!(
        PolicySettings::of_label("cache_aware"),
        Some(cache_aware(0.5, 32, 1.1, 30, 10_000))
    );
    assert_eq!(
        PolicySettings::of_label("bucket"),
        Some(PolicySettings::Bucket {
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.0001,
            bucket_adjust_interval_secs: 5,
        })
    );
    for unnamed in ["cacheaware", "Bucket", "least_loaded", ""] {
        assert_eq!(PolicySettings::of_label(unnamed), None, "{unnamed:?}");
    }
    // A label's `cache_aware` names the block size a silent ring counts
    // in: beside it no ring of the settings' sides loses its blocks.
    let silent = usize::try_from(Gates::default().block_size).expect("a block size");
    assert!(matches!(
        PolicySettings::of_label("cache_aware"),
        Some(PolicySettings::CacheAware { block_size, .. }) if block_size == silent
    ));
}

/// The rule of a labelled model's profile name: the policy, a colon,
/// the model's id. No stock policy's name holds a colon, so the first
/// colon parts the two, whatever the id holds.
#[test]
fn a_labels_profile_is_named_for_its_policy_and_its_model() {
    assert_eq!(RoutingSettings::label_profile("random", "m"), "random:m");
    let tagged = RoutingSettings::label_profile("least_load", "org/m:v1");
    assert_eq!(tagged, "least_load:org/m:v1");
    for name in PRESETS {
        assert!(!name.contains(':'), "{name}");
    }
}

/// Read the other way, a labelled model's profile name gives its policy
/// and its model's id: the first colon parts them, whatever the id holds,
/// a colon at its end too. A name without a colon, as the settings' own
/// profiles bear, gives neither. Nor does a name with nothing behind its
/// first colon: the settings build no labelled model's profile for an
/// empty id.
#[cfg(feature = "in-process")]
#[test]
fn a_labels_profile_name_reads_back_its_policy_and_its_model() {
    let tagged = RoutingSettings::label_profile("least_load", "org/m:v1");
    let read = RoutingSettings::label_policy(&tagged);
    assert_eq!(read, Some(("least_load", "org/m:v1")));
    let ended = RoutingSettings::label_profile("least_load", "m:");
    let read = RoutingSettings::label_policy(&ended);
    assert_eq!(read, Some(("least_load", "m:")));
    assert_eq!(RoutingSettings::label_policy("least_load"), None);
    assert_eq!(RoutingSettings::label_policy("least_load:"), None);
    for name in PRESETS {
        let own = RoutingSettings::label_profile(name, "m");
        let read = RoutingSettings::label_policy(&own);
        assert_eq!(read, Some((name, "m")), "{name}");
        assert_eq!(RoutingSettings::label_policy(name), None, "{name}");
    }
}

/// With no label the labelled document is the settings' own, to the
/// byte. A label that names the main policy is a label too. Its model
/// gets a profile of its own: the main profile's text under the label's
/// name. Its binding is the one of every model's single requests, for
/// that model alone, right ahead of it. Nothing else of the document
/// moves.
///
/// Short of the document's bounds that label never fails where the
/// settings' own document builds. Where that document binds no single
/// request, it adds nothing.
#[test]
fn a_label_of_the_main_policy_gets_the_main_profiles_text_under_its_own_name() {
    let mut labelled = 0;
    for name in PRESETS {
        for settings in [
            config(at_flag_defaults(name)),
            round_robin_pairs_under(at_flag_defaults(name)),
            many_routers(config(at_flag_defaults(name))),
        ] {
            let own = settings.policy_document();
            assert_eq!(with_labels(&settings, &[]), own, "{name}");
            let said = with_labels(&settings, &[("m", name)]);
            let Ok(own) = own else {
                assert_eq!(said, own, "{name}");
                continue;
            };
            let document = said.unwrap_or_else(|refusal| panic!("{name}: {refusal}"));
            let Some(single) = own
                .bindings
                .last()
                .filter(|last| matches!(last.profile, Some(ProfileNames::One(_))))
            else {
                assert_eq!(document, own, "{name}: no single request is bound");
                continue;
            };
            labelled += 1;
            let own_name = RoutingSettings::label_profile(name, "m");
            let mut expected = own.clone();
            let main_profile = own.profiles[name].clone();
            expected.profiles.insert(own_name.clone(), main_profile);
            let mut binding = single.clone();
            binding.matcher.model = "m".to_owned();
            binding.profile = Some(ProfileNames::One(own_name.clone()));
            let at = own.bindings.len() - 1;
            expected.bindings.insert(at, binding);
            assert_eq!(document, expected, "{name}");
            if validated(&own).is_ok() {
                assert_eq!(single_profile(&document, "m"), own_name, "{name}");
                assert_eq!(single_profile(&document, "another"), name, "{name}");
            }
        }
    }
    assert!(
        labelled >= PRESETS.len(),
        "{labelled} documents took the label"
    );
    // A main policy's ring that the settings' own document keeps beside
    // another block size keeps its label too. Another main policy's
    // label of that ring is refused there, by the builder's sentence.
    let sides = pair_mode(Some(cache_aware_over(48)), Some(cache_aware_over(48)));
    let fleet = |main: &str| RoutingSettings {
        mode: sides.clone(),
        ..many_routers(config(at_flag_defaults(main)))
    };
    let own = fleet("prefix_hash")
        .policy_document()
        .expect("the fleet's own document");
    assert!(own
        .bindings
        .last()
        .is_some_and(|last| matches!(last.profile, Some(ProfileNames::One(_)))));
    let document = with_labels(&fleet("prefix_hash"), &[("m", "prefix_hash")]);
    let document = document.expect("the main policy's own ring as a label");
    assert_eq!(document.bindings.len(), own.bindings.len() + 1);
    assert!(matches!(
        with_labels(&fleet("round_robin"), &[("m", "prefix_hash")]),
        Err(RoutingSettingsError::Label { reason, .. }) if reason.starts_with("block_size = 16 and 48: ")
    ));
}

/// Each stock policy as a label, beside another main policy: the
/// label's binding stands ahead of the settings' own, which stays as it
/// was with its profile. The controller's check takes the document, and
/// its engine binds a single request of the labelled model to the
/// label's profile and another model's to the main policy's.
#[test]
fn each_stock_policy_as_a_label_binds_its_model_ahead_of_every_model() {
    for name in PRESETS {
        let settings = config(main_beside(name));
        let main = settings.policy.name();
        let own = settings.policy_document().expect("the settings' document");
        let document = with_labels(&settings, &[("labelled", name)]).expect("a labelled one");
        assert_eq!(document.bindings.len(), 2, "{name}");
        assert_eq!(document.bindings[0].matcher.model, "labelled", "{name}");
        let own_name = RoutingSettings::label_profile(name, "labelled");
        assert_eq!(
            document.bindings[0].profile,
            Some(ProfileNames::One(own_name.clone()))
        );
        assert_eq!(document.bindings[1], own.bindings[0], "{name}");
        assert_eq!(document.profiles[main], own.profiles[main], "{name}");
        assert_eq!(single_profile(&document, "labelled"), own_name);
        assert_eq!(single_profile(&document, "another"), main);
    }
}

/// One way to set a configuration, by its name in a case's messages.
type Way<'a> = (&'a str, &'a dyn Fn(&mut RoutingSettings));

/// In a regular gateway of one router, a label's binding is the one its
/// policy would get as the main policy of the same settings: its own
/// profile and session rule. Here the main policy reads the override's
/// key or none, so the label's policy supplies any sources beyond those.
/// The warm-up settings land in a labelled `cache_aware` profile,
/// configured headers lead the key's sources, and a label carries the
/// override's rule where the override places its policy. Where the
/// policy has no document as the main policy there, the label is refused
/// by that sentence. A mode whose side takes the main policy is no such
/// comparison: as the main policy the label's would place that side too.
#[test]
fn a_labels_binding_is_the_one_its_policy_gets_as_the_main_policy() {
    let warm = |settings: &mut RoutingSettings| settings.worker_warmup_secs = 7;
    let headed = |settings: &mut RoutingSettings| {
        settings.routing_key_override.headers = vec!["x-session".to_owned()];
    };
    let sticky = |settings: &mut RoutingSettings| settings.routing_key_override.enabled = true;
    let both = |settings: &mut RoutingSettings| {
        settings.routing_key_override.enabled = true;
        settings.routing_key_override.headers = vec!["x-session".to_owned()];
    };
    let plain = |_: &mut RoutingSettings| {};
    let limited = |settings: &mut RoutingSettings| {
        settings.worker_overload_waiting_requests = Some(8);
        settings.worker_overload_token_usage = Some(0.8);
    };
    let unprotected = |settings: &mut RoutingSettings| settings.worker_overload_protection = false;
    let ways: [Way<'_>; 7] = [
        ("as set by none", &plain),
        ("the overload thresholds", &limited),
        ("the overload protection off", &unprotected),
        ("a warm-up of seven seconds", &warm),
        ("a configured header", &headed),
        ("the sticky override", &sticky),
        ("the override over a configured header", &both),
    ];
    let mut refused = Vec::new();
    for name in PRESETS {
        for (way, set) in ways {
            let mut settings = config(main_beside(name));
            set(&mut settings);
            let main = settings.policy.name();
            let own = settings
                .policy_document()
                .expect("the main policy's document");
            let as_main = RoutingSettings {
                policy: PolicySettings::of_label(name).expect("the label's policy"),
                ..settings.clone()
            }
            .policy_document();
            let said = with_labels(&settings, &[("m", name)]);
            let as_main = match as_main {
                Ok(document) => document,
                Err(refusal) => {
                    let expected = label_error("m", name, &refusal.to_string());
                    assert_eq!(said, Err(expected), "{name}, {way}");
                    refused.push((name, way));
                    continue;
                }
            };
            let document = said.unwrap_or_else(|refusal| panic!("{name}, {way}: {refusal}"));
            let own_name = RoutingSettings::label_profile(name, "m");
            let mut expected = as_main.bindings[0].clone();
            expected.matcher.model = "m".to_owned();
            expected.profile = Some(ProfileNames::One(own_name.clone()));
            assert_eq!(document.bindings[0], expected, "{name}, {way}");
            assert_eq!(document.bindings[1], own.bindings[0], "{name}, {way}");
            assert_eq!(
                document.profiles[&own_name], as_main.profiles[name],
                "{name}, {way}"
            );
            assert!(!document.profiles.contains_key(name), "{name}, {way}");
            assert_eq!(document.profiles[main], own.profiles[main], "{name}, {way}");
            // The label's model reads the index its policy gets as the
            // main policy, and every other model the settings' own.
            let index = index_of(&document, "m");
            assert_eq!(index, index_of(&as_main, "m"), "{name}, {way}");
            let index = index_of(&document, "another");
            assert_eq!(index, index_of(&own, "another"), "{name}, {way}");
            // The view's headers: the main binding's, then the label's.
            let mut headers = own.view.headers.clone();
            for header in &as_main.view.headers {
                if !headers.contains(header) {
                    headers.push(header.clone());
                }
            }
            assert_eq!(document.view.headers, headers, "{name}, {way}");
            assert_eq!(
                document.view.routing_key, as_main.view.routing_key,
                "{name}, {way}"
            );
            assert!(validated(&document).is_ok(), "{name}, {way}");
        }
    }
    // The settings' overload block stands on a label's binding.
    let mut exposed = config(main_beside("random"));
    unprotected(&mut exposed);
    exposed.worker_overload_shed = true;
    let document = with_labels(&exposed, &[("m", "random")]).expect("a labelled one");
    let block = Some(OverloadSpec {
        enabled: false,
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    assert_eq!(document.bindings[0].overload, block);
    assert_eq!(document.bindings[1].overload, block);
    // The warm-up setting is in the labelled profile, not the preset's.
    let mut warmed = config(main_beside("cache_aware"));
    warm(&mut warmed);
    let cold = config(main_beside("cache_aware"));
    let profile = |settings: &RoutingSettings| {
        let document = with_labels(settings, &[("m", "cache_aware")]).expect("a labelled one");
        document.profiles["cache_aware:m"].clone()
    };
    assert_ne!(profile(&warmed), profile(&cold));
    // Under the override a policy that places by the key itself reads
    // the routing key header as sent, behind a configured header.
    assert_eq!(
        refused,
        [
            (
                "consistent_hashing",
                "the override over a configured header"
            ),
            ("manual", "the override over a configured header"),
        ]
    );
}

/// A pair mode keeps its pair's binding under a label: the label's
/// stands behind it and ahead of the binding of every model's single
/// requests. The engine binds a prefill of the labelled model to the
/// pair plan and its single request to the label's profile.
#[test]
fn a_pair_mode_keeps_its_pair_binding_ahead_of_a_labels() {
    for (settings, three_sides) in [
        (
            round_robin_pairs_under(at_flag_defaults("least_load")),
            false,
        ),
        (many_routers(config(at_flag_defaults("least_load"))), true),
    ] {
        let own = settings
            .policy_document()
            .expect("a document of two families");
        assert_eq!(own.bindings.len(), 2);
        let document = with_labels(&settings, &[("m", "random")]).expect("a labelled one");
        assert_eq!(document.bindings.len(), 3);
        assert_eq!(document.bindings[0], own.bindings[0]);
        assert_eq!(document.bindings[1].matcher.model, "m");
        assert_eq!(document.bindings[1].profile, Some("random:m".into()));
        assert_eq!(document.bindings[1].overload, own.bindings[1].overload);
        assert_eq!(document.bindings[2], own.bindings[1]);
        let engine = document
            .validate_with(&["x-smg-tenant-id"])
            .expect("the controller's check takes the document");
        let plan = |phase| engine.binding("m", phase).map(|binding| binding.plan);
        // A gateway of many routers plans the pair among three sides.
        for phase in [Phase::Prefill, Phase::Decode] {
            let pairs = match plan(phase) {
                Some(Plan::PdPair) => !three_sides,
                Some(Plan::Epd { .. }) => three_sides,
                _ => false,
            };
            assert!(pairs, "{phase:?}");
        }
        assert_eq!(plan(Phase::Single), Some(Plan::Single));
        assert_eq!(single_profile(&document, "m"), "random:m");
        assert_eq!(single_profile(&document, "another"), "least_load");
    }
}

/// A label the document has no binding for is refused by its model and
/// its policy. Such a label names a model's id that holds a `*` or is
/// empty, or a name with no preset. A label of the main policy on such
/// an id is left out and refuses nothing: its model runs the main
/// policy's profile. That label is the main policy's name as a preset
/// spells it: another letter case is a name with no preset.
#[test]
fn a_label_is_refused_by_its_model_and_its_policy() {
    let settings = config(at_flag_defaults("round_robin"));
    let own = settings.policy_document();
    let pattern = "a binding reads a `*` at the start or the end of a model's name as a pattern and the document refuses one anywhere else, so no binding names this model alone";
    for model in ["*", "m*", "*m", "a*b"] {
        assert_eq!(
            with_labels(&settings, &[(model, "random")]),
            Err(label_error(model, "random", pattern)),
        );
        assert_eq!(with_labels(&settings, &[(model, "round_robin")]), own);
    }
    assert_eq!(
        with_labels(&settings, &[("", "random")]),
        Err(label_error(
            "",
            "random",
            "a binding names its model by the model's id, and this id is empty"
        )),
    );
    assert_eq!(with_labels(&settings, &[("", "round_robin")]), own);
    let unknown = |name: &str| SpecError::UnknownPreset(name.to_owned()).to_string();
    assert_eq!(
        with_labels(&settings, &[("a", "random"), ("m", "least_loaded")]),
        Err(label_error("m", "least_loaded", &unknown("least_loaded"))),
    );
    assert_eq!(
        with_labels(&settings, &[("m", "Round_Robin")]),
        Err(label_error("m", "Round_Robin", &unknown("Round_Robin"))),
    );
    // Every label's name and id is read before a side is written, so
    // the refusal need not be the first label's in the ids' order.
    let blocks = config(cache_aware_over(48));
    assert!(with_labels(&blocks, &[("a", "prefix_hash")]).is_err());
    assert_eq!(
        with_labels(&blocks, &[("a", "prefix_hash"), ("z", "least_loaded")]),
        Err(label_error("z", "least_loaded", &unknown("least_loaded"))),
    );
}

/// A refused label fails alone. Short of the document's bounds, two
/// labels whose policies read one list of key sources never refuse one
/// another, so each stands or falls beside the settings alone: the
/// refusal names the one that falls, and every subset of the labels that
/// build builds. A subset's document holds its labels' bindings as the
/// whole one holds them, in their order, ahead of the settings' own, and
/// no other.
#[test]
fn labels_that_agree_on_the_key_stand_or_fall_alone_beside_the_settings() {
    let settings = config(cache_aware_over(48));
    let named = [
        ("a", "random"),
        ("b", "prefix_hash"),
        ("c", "manual"),
        ("d", "cache_aware"),
        ("e", "bucket"),
    ];
    let falls = |label: &(&str, &str)| with_labels(&settings, &[*label]).is_err();
    let fallen: Vec<_> = named.iter().filter(|label| falls(label)).collect();
    assert_eq!(fallen, [&("b", "prefix_hash")]);
    match with_labels(&settings, &named) {
        Err(RoutingSettingsError::Label { model, policy, .. }) => {
            assert_eq!((model.as_str(), policy.as_str()), ("b", "prefix_hash"));
        }
        other => panic!("expected the ring's label refused, got {other:?}"),
    }
    // The main policy is `cache_aware`: its own label is a label too.
    let built = [named[0], named[2], named[3], named[4]];
    let whole = with_labels(&settings, &built).expect("the labels that build");
    let models = |document: &PolicySpec| -> Vec<String> {
        document
            .bindings
            .iter()
            .map(|binding| binding.matcher.model.clone())
            .collect()
    };
    assert_eq!(models(&whole), ["a", "c", "d", "e", "*"]);
    let own = settings.policy_document().expect("the settings' document");
    for picked in 0..(1_u32 << built.len()) {
        let subset: Vec<_> = built
            .iter()
            .enumerate()
            .filter(|(at, _)| picked & (1 << at) != 0)
            .map(|(_, label)| *label)
            .collect();
        let document = with_labels(&settings, &subset).expect("a subset builds");
        let of_subset = |binding: &&BindingSpec| {
            subset
                .iter()
                .any(|(model, _)| binding.matcher.model == *model)
        };
        let mut expected: Vec<_> = whole.bindings.iter().filter(of_subset).cloned().collect();
        expected.extend(own.bindings.iter().cloned());
        assert_eq!(document.bindings, expected, "{subset:?}");
        for (name, profile) in &document.profiles {
            assert_eq!(whole.profiles.get(name), Some(profile), "{subset:?}");
        }
    }
}

/// A label whose binding would pass a bound of the document is refused
/// by its model and its policy, in the words of that bound. A key block
/// names eight sources at most: the builder's own sentence, as for a
/// main policy. The view lists 256 headers at most, which the
/// controller's check holds for the whole document and for no model by
/// name: a label that would list the 257th is refused here, and the
/// settings' own document and every other label stand.
#[test]
fn a_label_past_a_bound_of_the_document_is_refused_by_name() {
    let headed = |count: usize| {
        let mut settings = config(at_flag_defaults("round_robin"));
        settings.routing_key_override.headers = (0..count).map(|at| format!("x-k{at}")).collect();
        settings
    };
    let eight = headed(8);
    let as_main = RoutingSettings {
        policy: at_flag_defaults("consistent_hashing"),
        ..eight.clone()
    }
    .policy_document()
    .expect_err("a ninth source of the ring's key");
    assert_eq!(
        with_labels(&eight, &[("m", "consistent_hashing")]),
        Err(label_error("m", "consistent_hashing", &as_main.to_string())),
    );
    assert!(with_labels(&headed(7), &[("m", "consistent_hashing")]).is_ok());

    // The manual rule names its headers by the rule's own fields, which
    // no key block bounds: its headers are the view's.
    let full = headed(255);
    let document = with_labels(&full, &[("b", "manual"), ("m", "manual")]).expect("256 headers");
    assert_eq!(document.view.headers.len(), 256);
    assert!(validated(&document).is_ok());
    let over = headed(256);
    let own = over.policy_document().expect("the settings' own document");
    assert!(own.view.headers.is_empty());
    let too_many = SpecError::TooManyHeaders {
        count: 257,
        max: 256,
    };
    assert_eq!(
        with_labels(&over, &[("a", "random"), ("m", "manual")]),
        Err(label_error("m", "manual", &too_many.to_string())),
    );
    assert_eq!(
        with_labels(&over, &[("a", "random")]).map(|document| document.bindings.len()),
        Ok(2)
    );
    // A list the settings' own policy took past the bound is the
    // settings': a label that adds no header is not refused for it.
    let own_over = RoutingSettings {
        policy: at_flag_defaults("manual"),
        ..headed(256)
    };
    let headers = |document: PolicySpec| document.view.headers.len();
    assert_eq!(own_over.policy_document().map(headers), Ok(257));
    assert_eq!(
        with_labels(&own_over, &[("m", "random")]).map(headers),
        Ok(257)
    );
}

/// The spec holds 65,535 profiles at most, which its own check holds
/// for the whole spec and for no model by name. Each labelled model is
/// one profile. So beside the settings' one profile 65,534 labels
/// build. One more is refused by its model and its policy, in that
/// check's words: the last one in the ids' order. A label of the
/// settings' own policy is one profile too, and is refused the same way.
#[test]
fn a_label_past_the_bound_of_profiles_is_refused_by_name() {
    let settings = config(at_flag_defaults("round_robin"));
    let most = usize::from(u16::MAX);
    let models: Vec<String> = (0..most).map(|at| format!("m{at:05}")).collect();
    let named = |count: usize| -> BTreeMap<String, String> {
        let models = models.iter().take(count);
        models
            .map(|model| (model.clone(), "random".to_owned()))
            .collect()
    };
    let full = settings
        .policy_document_with_labels(&named(most - 1))
        .expect("as many profiles as the spec holds");
    assert_eq!(full.profiles.len(), most);
    assert_eq!(full.bindings.len(), most);
    let too_many = SpecError::TooManyProfiles {
        count: most + 1,
        max: u16::MAX,
    };
    assert_eq!(
        settings.policy_document_with_labels(&named(most)),
        Err(label_error("m65534", "random", &too_many.to_string())),
    );
    let mut own = named(most - 1);
    own.insert(models[most - 1].clone(), "round_robin".to_owned());
    assert_eq!(
        settings.policy_document_with_labels(&own),
        Err(label_error("m65534", "round_robin", &too_many.to_string())),
    );
}

/// Models in the order of their ids, and a profile for each. Two models
/// that name one policy have two profiles of one text, and the same
/// labels give the same document.
#[test]
fn labelled_models_stand_in_id_order_each_under_a_profile_of_its_own() {
    let settings = config(at_flag_defaults("round_robin"));
    let named = [
        ("zeta", "random"),
        ("alpha", "least_load"),
        ("mid", "random"),
    ];
    let document = with_labels(&settings, &named).expect("a labelled document");
    let bound: Vec<_> = document
        .bindings
        .iter()
        .map(|binding| {
            let profile = binding.profile.as_ref().and_then(ProfileNames::one);
            (binding.matcher.model.as_str(), profile)
        })
        .collect();
    assert_eq!(
        bound,
        [
            ("alpha", Some("least_load:alpha")),
            ("mid", Some("random:mid")),
            ("zeta", Some("random:zeta")),
            ("*", Some("round_robin")),
        ]
    );
    let profiles: Vec<_> = document.profiles.keys().map(String::as_str).collect();
    assert_eq!(
        profiles,
        [
            "least_load:alpha",
            "random:mid",
            "random:zeta",
            "round_robin"
        ]
    );
    assert_eq!(
        document.profiles["random:mid"],
        document.profiles["random:zeta"]
    );
    let again = [named[2], named[0], named[1]];
    assert_eq!(with_labels(&settings, &again), Ok(document.clone()));
    assert!(validated(&document).is_ok());
    assert_eq!(single_profile(&document, "mid"), "random:mid");
    assert_eq!(single_profile(&document, "alpha"), "least_load:alpha");
    // A second model that names the policy adds a profile of the first
    // one's text under its own name, and leaves every other as it was.
    for name in PRESETS {
        let settings = config(main_beside(name));
        let once = with_labels(&settings, &[("a", name)]).expect("one model");
        let twice = with_labels(&settings, &[("a", name), ("b", name)]).expect("two models");
        assert_eq!(twice.bindings.len(), 3, "{name}");
        let (of_a, of_b) = (
            RoutingSettings::label_profile(name, "a"),
            RoutingSettings::label_profile(name, "b"),
        );
        let mut profiles = once.profiles.clone();
        profiles.insert(of_b.clone(), once.profiles[&of_a].clone());
        assert_eq!(twice.profiles, profiles, "{name}");
        assert_eq!(twice.view, once.view, "{name}");
        // Each labelled model reads the same index, and no other model
        // reads another than it read.
        for model in ["a", "b"] {
            assert_eq!(index_of(&twice, model), index_of(&once, "a"), "{name}");
        }
        let index = index_of(&twice, "another");
        assert_eq!(index, index_of(&once, "another"), "{name}");
        // The second model's binding is the first's but for its model
        // and its profile. Its session rule is written again.
        assert_eq!(twice.bindings[0], once.bindings[0], "{name}");
        let mut second = twice.bindings[1].clone();
        assert_eq!(second.matcher.model, "b", "{name}");
        assert_eq!(second.profile, Some(ProfileNames::One(of_b)), "{name}");
        second.matcher.model = "a".to_owned();
        second.profile = Some(ProfileNames::One(of_a));
        assert_eq!(second, twice.bindings[0], "{name}");
    }
}

/// Two models that name one policy by their labels have a profile
/// each, so a stage that keeps a history of its own keeps one for each.
/// Round robin draws the start of a list it sees first from a count of
/// its own. In one labelled document the second model's first turn
/// starts where the first model's did, as in a document that labels it
/// alone. A gateway's own registry builds a policy for each labelled
/// model, so there every labelled model starts as the first too.
///
/// Models with no label share the main policy's profile, and its
/// count: the second one starts behind the first. A model whose label
/// names the main policy has a profile of its own, and starts as the
/// first.
#[test]
fn each_labelled_model_keeps_what_its_own_stages_count() {
    use crate::engine::{
        framework::{Engine, Scratch},
        view::{Candidate, Constraints, Health, PoolFacts, RequestFacts, WorkerId},
    };
    let settings = config(at_flag_defaults("random"));
    let engine = |named: &[(&str, &str)]| {
        with_labels(&settings, named)
            .expect("a labelled document")
            .validate_with(&["x-smg-tenant-id"])
            .expect("the controller's check takes the document")
    };
    let pool: Vec<Candidate> = (0..32)
        .map(|position| Candidate {
            position,
            id: WorkerId(100 + u64::from(position)),
            key: 100 + position,
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        })
        .collect();
    let first_turn = |engine: &Engine, model: &'static str| {
        let facts = RequestFacts {
            model,
            ..RequestFacts::default()
        };
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let pick = decision.pick().expect("a pick");
        pick.targets.iter().next().expect("a target").position
    };
    let both = engine(&[("a", "round_robin"), ("b", "round_robin")]);
    let a_first = first_turn(&both, "a");
    let b_behind_a = first_turn(&both, "b");
    let alone = engine(&[("b", "round_robin")]);
    let b_alone = first_turn(&alone, "b");
    assert_eq!(b_alone, a_first);
    assert_eq!(b_behind_a, a_first);

    let turns = config(at_flag_defaults("round_robin"));
    let shared = with_labels(&turns, &[("a", "round_robin")])
        .expect("a label of the main policy")
        .validate_with(&["x-smg-tenant-id"])
        .expect("the controller's check takes the document");
    let x_first = first_turn(&shared, "x");
    let y_behind_x = first_turn(&shared, "y");
    assert_ne!(y_behind_x, x_first, "models with no label share a count");
    assert_eq!(first_turn(&shared, "a"), x_first);
}

/// No name holds two profiles. A pair's sides are named for the side
/// and a label's profile for its policy and its model. So a `bucket`
/// label beside a pair whose prefill policy is `bucket` adds a profile
/// of its own name. That profile stands at the numbers a label builds
/// it with, and the side's stays at the settings'.
#[test]
fn a_labels_profile_stands_beside_a_side_of_the_same_policy() {
    let settings = RoutingSettings {
        mode: pair_mode(Some(at_flag_defaults("bucket")), None),
        ..config(at_flag_defaults("round_robin"))
    };
    let own = settings
        .policy_document()
        .expect("the pair mode's document");
    let document = with_labels(&settings, &[("m", "bucket")]).expect("a labelled one");
    let profiles: Vec<_> = document.profiles.keys().map(String::as_str).collect();
    assert_eq!(profiles, ["bucket:m", "decode", "prefill", "round_robin"]);
    for side in ["decode", "prefill", "round_robin"] {
        assert_eq!(document.profiles[side], own.profiles[side], "{side}");
    }
    let by_label = config(PolicySettings::of_label("bucket").expect("the label's policy"))
        .policy_document()
        .expect("the label's policy as a main policy");
    assert_eq!(document.profiles["bucket:m"], by_label.profiles["bucket"]);
    assert_ne!(
        document.profiles["bucket:m"].score,
        own.profiles["prefill"].score
    );
}
