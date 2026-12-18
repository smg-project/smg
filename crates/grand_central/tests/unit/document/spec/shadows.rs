//! Cases of a binding's shadow in a spec: left out, named for one profile
//! or by a pair's side, refused by its field, and a shadow that holds a
//! stage of a plugin's scope.

use super::*;

#[test]
fn shadow_absent_keeps_every_preset_digest() {
    let expected = [
        (
            "random",
            "sha256:20fb2525c84623a9e5a7e37d8da9f980bc68aea09cb486e76b4de0230600f15f",
        ),
        (
            "round_robin",
            "sha256:45cc69a4ce71e21ec505d706e447bc7784dd4ddea6c59ff3c46131d23c2bdf46",
        ),
        (
            "passthrough",
            "sha256:3ebd13481a9a3f6e7422201888a4fc860c7206628ad93ec1cc868911f792ec6e",
        ),
        (
            "power_of_two",
            "sha256:8a5b17b4cec501ab7ddf1a23436e2689a6e944d357f619d632af3eb0d4fe05da",
        ),
        (
            "least_load",
            "sha256:2accaecdce83b5077878c59ab6f0e0256214852ff8c97b0687fee6249ff292e3",
        ),
        (
            "consistent_hashing",
            "sha256:9e517f43ffbab80e629dad9c16fdd848a2f064f312a63115375b501a3727fc1d",
        ),
        (
            "prefix_hash",
            "sha256:cad11405d482560d68143a889b0a1cf87773c3caa30995e260ef0fe9ac61156b",
        ),
        (
            "manual",
            "sha256:0602513b6c3253715c8861595a4f6105e2f5d13d6c730efe8812c329221a90e9",
        ),
        (
            "cache_aware",
            "sha256:37441c4f464d9ee6a3ba1f242c3a176f231f11b413fa014c23458db6c1da104f",
        ),
        (
            "bucket",
            "sha256:908c6dcd262817a8eecdb34db4260da38f46d697c114417407f67812420c6017",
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
        (r#"{"profile":"p","shadow":"q"},{"profile":"q"}"#, "q"),
        (
            r#"{"profile":"p","shadow":"q"},
               {"plan":"pd-pair","profile":{"prefill":"p","decode":"q"}}"#,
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
        r#"{"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"shadow":"q"}"#,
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
            r#"{{"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"shadow":{shadow}}}"#,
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
    let pair = r#"{"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"shadow":"#;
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
