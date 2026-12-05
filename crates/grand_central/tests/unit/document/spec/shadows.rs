//! Cases of a binding's shadow in a spec: left out, named for one profile
//! or by a pair's side, refused by its field, and a shadow that holds a
//! stage of a plugin's scope.

use super::*;

#[test]
fn shadow_absent_keeps_every_preset_digest() {
    let expected = [
        (
            "random",
            "sha256:12f28a338634ac96fb8d5883f9e354341329ffb8cf23417c4b6ace700d03d3ec",
        ),
        (
            "round_robin",
            "sha256:62e5652e4940b185ed50b247c68b27c4a3f7ac43683f66b97404d449669720fc",
        ),
        (
            "passthrough",
            "sha256:3defa376775031aa71f5d87b1dd2c7dbdaf7eaf42f7f0f0616ac345cdddd6f1d",
        ),
        (
            "power_of_two",
            "sha256:4c4b153064585f5e23a4b62e1fd4cf2d6b07c0dea6340c24834260d2e4281f66",
        ),
        (
            "least_load",
            "sha256:80d7fcef3d2df7ee25aa79c1ccfa784cad0dbc91785194d48e108e660e8cda88",
        ),
        (
            "consistent_hashing",
            "sha256:c9bb5fdc96f68381ac99700d79a793499cdf915ab2ce590ffb82942b398e6745",
        ),
        (
            "prefix_hash",
            "sha256:f5bc21e35bb782d5ee2a559ece6b18c0905cebcd20c354b294ecf1c1e1c5d871",
        ),
        (
            "manual",
            "sha256:d12dd3db8aa8ece3fbb62bd354c3db14d97d92e57079dc191ac3546ccd04593e",
        ),
        (
            "cache_aware",
            "sha256:864958791685f8894b437e698f0bcee6ad48a81b56d248b230c93dd75b9b0513",
        ),
        (
            "bucket",
            "sha256:168a1e9a62410e6bba35226e96c40715392d7fe5e73b88cf242e2c48a0686f3c",
        ),
    ];
    assert_eq!(expected.map(|(name, _)| name), PRESETS);
    for (name, digest) in expected {
        let spec = PolicySpec::preset(name).expect("a preset");
        assert_eq!(
            spec.digest().expect("a digest").to_string(),
            digest,
            "{name}"
        );
    }
}

#[test]
fn shadow_round_trips_as_a_profile_name() {
    let spec = spec_with_binding(r#"{"profile":"p","shadow":"q"}"#);
    let json = serde_json::to_value(&spec).expect("writes JSON");
    assert_eq!(json["bindings"][0]["shadow"], "q");
    assert_eq!(
        serde_json::from_value::<PolicySpec>(json).expect("reads JSON"),
        spec
    );
    let yaml = serde_yaml::to_string(&spec).expect("writes YAML");
    assert_eq!(
        serde_yaml::from_str::<PolicySpec>(&yaml).expect("reads YAML"),
        spec
    );
    let engine = spec.validate().expect("a separate shadow profile is valid");
    let binding = engine.binding("m", Phase::Single).expect("the binding");
    assert_eq!(binding.shadow, Some(1));
    assert_eq!(binding.decode_shadow, None);
    assert_eq!(engine.profiles()[1].name, "q");
}

#[test]
fn shadow_refuses_an_unknown_profile_at_the_field() {
    let spec = spec_with_binding(r#"{"profile":"p","shadow":"absent"}"#);
    assert_eq!(
        spec.validate().expect_err("the profile is absent"),
        SpecError::UnknownProfileAt {
            path: "bindings[0].shadow".into(),
            name: "absent".into(),
        }
    );
}

#[test]
fn shadow_refuses_a_profile_named_live_anywhere() {
    for (bindings, name) in [
        (r#"{"profile":"p","shadow":"p"}"#, "p"),
        (r#"{"profiles":{"single":"p"},"shadow":"p"}"#, "p"),
        (r#"{"profile":"p","shadow":"q"},{"profile":"q"}"#, "q"),
        (
            r#"{"profile":"p","shadow":"q"},{"plan":"pd-pair","profiles":{"prefill":"p","decode":"q"}}"#,
            "q",
        ),
        (
            r#"{"profile":"p","shadow":"q"},{"profile":"p","canary":{"profile":"q","percent":19}}"#,
            "q",
        ),
    ] {
        let error = spec_with_binding(bindings)
            .validate()
            .expect_err("the shadow is also named live");
        assert!(
            matches!(
                error,
                SpecError::BadField { ref path, ref value, .. }
                    if path == "bindings[0].shadow" && value == name
            ),
            "{error} for {bindings}"
        );
    }
}

#[test]
fn shadow_on_a_pair_refuses_a_single_name_at_the_field() {
    let spec = spec_with_binding(
        r#"{"plan":"pd-pair","profiles":{"prefill":"p","decode":"p"},"shadow":"q"}"#,
    );
    let error = spec.validate().expect_err("a pair names its sides");
    assert!(
        matches!(
            error,
            SpecError::BadField { ref path, .. } if path == "bindings[0].shadow"
        ),
        "{error}"
    );
}

/// A pair names its shadows by side: the map's keys are `prefill` and
/// `decode`, and a side it leaves out is not shadowed. Each value is a
/// profile no binding decides by live. Any other key, and a map on a
/// binding of one profile, are refused by path.
#[test]
fn a_pairs_shadow_map_names_a_profile_a_side() {
    let pair = |shadow: &str| {
        spec_with_binding(&format!(
            r#"{{"plan":"pd-pair","profiles":{{"prefill":"p","decode":"p"}},"shadow":{shadow}}}"#,
        ))
    };
    let sides = |shadow: &str| {
        let engine = pair(shadow).validate().expect("a pair's shadow map");
        let binding = engine.binding("m", Phase::Prefill);
        let binding = binding.expect("the pair's binding");
        (binding.shadow, binding.decode_shadow)
    };
    // `q` is the document's second profile.
    assert_eq!(sides(r#"{"decode":"q"}"#), (None, Some(1)));
    assert_eq!(sides(r#"{"prefill":"q"}"#), (Some(1), None));
    assert_eq!(sides(r#"{"prefill":"q","decode":"q"}"#), (Some(1), Some(1)));
    assert_eq!(
        bad_field(&pair(r#"{"encode":"q"}"#)),
        "bindings[0].shadow.encode"
    );
    // A binding of one profile takes no map, and no plan an empty
    // one: either would load as a document that shadows nothing.
    let single = spec_with_binding(r#"{"profile":"p","shadow":{"decode":"q"}}"#);
    assert_eq!(bad_field(&single), "bindings[0].shadow");
    let empty = spec_with_binding(r#"{"profile":"p","shadow":{}}"#);
    assert_eq!(bad_field(&empty), "bindings[0].shadow");
    assert_eq!(bad_field(&pair("{}")), "bindings[0].shadow");
    assert_eq!(
        pair(r#"{"decode":"absent"}"#)
            .validate()
            .expect_err("unknown profile"),
        SpecError::UnknownProfileAt {
            path: "bindings[0].shadow.decode".into(),
            name: "absent".into(),
        }
    );
    assert_eq!(
        bad_field(&pair(r#"{"decode":"p"}"#)),
        "bindings[0].shadow.decode"
    );
    let doubled = r#"{"profile":"p","shadow":{"single":"q","single":"q"}}"#;
    assert!(serde_json::from_str::<BindingSpec>(doubled).is_err());
}

/// A bad `shadow` value is refused by what is wrong with it: a side
/// written twice by its key, and a value of neither form by the forms
/// the field takes.
#[test]
fn shadow_refuses_a_bad_value_by_its_key_or_its_form() {
    let doubled = r#"{"profile":"p","shadow":{"single":"q","single":"q"}}"#;
    let refusal = serde_json::from_str::<BindingSpec>(doubled)
        .expect_err("a side written twice")
        .to_string();
    assert!(
        refusal.contains("the key `single` is written twice"),
        "{refusal}"
    );
    let number = r#"{"profile":"p","shadow":5}"#;
    let refusal = serde_json::from_str::<BindingSpec>(number)
        .expect_err("a number in the field")
        .to_string();
    assert!(
        refusal.contains("expected a profile name, or a map of sides to profile names"),
        "{refusal}"
    );
}

/// A shadow profile may hold a stage that opens a plugin's scope, at any
/// of its three places: under a binding of one profile, and on either
/// side of a pair.
#[test]
fn a_shadow_takes_a_stage_that_opens_a_plugin_scope_under_a_single_and_on_a_pairs_side() {
    #[derive(Debug)]
    struct Scoped;

    impl crate::engine::DecisionScope for Scoped {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl Lifecycle for Scoped {}

    impl Filter for Scoped {
        fn name(&self) -> &'static str {
            "scoped-filter"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
        fn scope(&self) -> Option<&dyn crate::engine::DecisionScope> {
            Some(self)
        }
    }

    impl Scorer for Scoped {
        fn name(&self) -> &'static str {
            "scoped-scorer"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &mut [f32],
        ) -> TieBand {
            TieBand::NORMALIZED
        }
        fn scope(&self) -> Option<&dyn crate::engine::DecisionScope> {
            Some(self)
        }
    }

    impl Picker for Scoped {
        fn name(&self) -> &'static str {
            "scoped-picker"
        }
        fn pick(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            _: &mut Targets,
        ) {
        }
        fn scope(&self) -> Option<&dyn crate::engine::DecisionScope> {
            Some(self)
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("scoped-filter", || Box::new(Scoped))
        .and_then(|catalog| catalog.scorer("scoped-scorer", || Box::new(Scoped)))
        .and_then(|catalog| catalog.picker("scoped-picker", || Box::new(Scoped)))
        .expect("the stage names are available");
    let pair = r#"{"plan":"pd-pair","profiles":{"prefill":"p","decode":"p"},"shadow":"#;
    for profile in [
        r#"{"filter":["scoped-filter"],"pick":"best"}"#,
        r#"{"score":["scoped-scorer"],"pick":"best"}"#,
        r#"{"pick":"scoped-picker"}"#,
    ] {
        let with = |binding: &str| {
            let mut spec = spec_with_binding(binding);
            let scoped = serde_json::from_str(profile).expect("a profile");
            spec.profiles.insert("q".into(), scoped);
            spec.validate_in(&catalog, &[])
        };
        // Under a binding of one profile the engine opens the scope for
        // the shadow's run.
        let single = with(r#"{"profile":"p","shadow":"q"}"#);
        let single = single.expect("a single's shadow may hold such a stage");
        let binding = single.binding("m", Phase::Single);
        assert_eq!(binding.expect("the binding").shadow, Some(1));
        // A side of a pair takes one too: the engine opens the scope for
        // that side's run.
        for (side, shadows) in [("prefill", [Some(1), None]), ("decode", [None, Some(1)])] {
            let pair = with(&format!(r#"{pair}{{"{side}":"q"}}}}"#));
            let pair = pair.expect("a side's shadow may hold such a stage");
            let binding = pair.binding("m", Phase::Prefill).expect("the binding");
            assert_eq!([binding.shadow, binding.decode_shadow], shadows, "{side}");
        }
    }
}
