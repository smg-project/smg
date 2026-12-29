use super::*;
use crate::{engine::view::Phase, stages::StageRegistry};

const PAIR: &str = r#"{"prefill":"q","decode":"q"}"#;

const EPD: &str = r#"{"encode":"q","prefill":"q","decode":"q"}"#;

fn refused(binding: &str) -> SpecError {
    let Err(refused) = spec_with_binding(binding).validate() else {
        panic!("{binding} validated");
    };
    refused
}

#[test]
fn a_bindings_profile_takes_the_form_its_plan_asks() {
    for (plan, sides) in [("pd-pair", PAIR), ("epd", EPD)] {
        let named = refused(&format!(r#"{{"plan":"{plan}","profile":"q"}}"#));
        assert_eq!(named, SpecError::ProfileUnderPlan { index: 0, plan });
        let sentence =
            format!("binding 0: the {plan} plan takes a profile for each side, not one name");
        assert_eq!(named.to_string(), sentence);
        assert_eq!(named.field_path(), "bindings[0].profile");
        let taken = format!(r#"{{"plan":"{plan}","profile":{sides}}}"#);
        assert_eq!(spec_with_binding(&taken).validate().err(), None, "{plan}");
    }
    for written in [
        format!(r#"{{"profile":{PAIR}}}"#),
        format!(r#"{{"plan":"single","profile":{PAIR}}}"#),
        r#"{"profile":{"single":"q"}}"#.to_owned(),
    ] {
        let sided = refused(&written);
        let plan = "single";
        assert_eq!(
            sided,
            SpecError::ProfileUnderPlan { index: 0, plan },
            "{written}"
        );
        assert_eq!(
            sided.to_string(),
            "binding 0: the single plan takes one profile's name, not a map by side"
        );
        assert_eq!(sided.field_path(), "bindings[0].profile");
    }
    let single = spec_with_binding(r#"{"profile":"q"}"#);
    assert_eq!(single.validate().err(), None);
}

#[test]
fn a_canarys_profile_takes_the_form_its_bindings_plan_asks() {
    for (plan, sides) in [("pd-pair", PAIR), ("epd", EPD)] {
        let canary = r#"{"profile":"p","percent":5}"#;
        let written = format!(r#"{{"plan":"{plan}","profile":{sides},"canary":{canary}}}"#);
        let named = refused(&written);
        let sentence = format!(
            "bindings[0].canary: the {plan} plan takes a profile for each side, not one name"
        );
        assert_eq!(named.to_string(), sentence);
        assert_eq!(named.field_path(), "bindings[0].canary.profile");
    }
    let sided = refused(r#"{"profile":"q","canary":{"profile":{"decode":"p"},"percent":5}}"#);
    assert_eq!(
        sided.to_string(),
        "bindings[0].canary: the single plan takes one profile's name, not a map by side"
    );
    assert_eq!(sided.field_path(), "bindings[0].canary.profile");
    let taken = spec_with_binding(r#"{"profile":"q","canary":{"profile":"p","percent":5}}"#);
    assert_eq!(taken.validate().err(), None);
}

#[test]
fn a_shadow_takes_the_form_its_bindings_plan_asks() {
    let bad = |value: &str, reason| SpecError::BadField {
        path: "bindings[0].compare".to_owned(),
        value: value.to_owned(),
        reason,
    };
    for (plan, sides) in [("pd-pair", PAIR), ("epd", EPD)] {
        let named = refused(&format!(
            r#"{{"plan":"{plan}","profile":{sides},"compare":"p"}}"#
        ));
        assert_eq!(
            named,
            bad("p", "a map of compare profiles by side"),
            "{plan}"
        );
    }
    let sided = refused(r#"{"profile":"q","compare":{"prefill":"p","decode":"p"}}"#);
    assert_eq!(sided, bad("a map", "one compare profile's name"));
    assert_eq!(
        sided.to_string(),
        "bindings[0].compare = a map is not one compare profile's name"
    );
    let single = spec_with_binding(r#"{"profile":"q","compare":"p"}"#);
    assert_eq!(single.validate().err(), None);
    let by_side = r#"{"prefill":"p","decode":"p"}"#;
    let pair = format!(r#"{{"plan":"pd-pair","profile":{PAIR},"compare":{by_side}}}"#);
    assert_eq!(spec_with_binding(&pair).validate().err(), None);
}

#[test]
fn a_request_passes_over_a_binding_whose_plan_has_no_profile_for_its_phase() {
    let ahead_of_a_single = |plan: &str, sides: &str| {
        let written = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"pick":"random"}},"q":{{"pick":"random"}}}},
                "bindings":[{{"plan":"{plan}","profile":{sides}}},{{"profile":"p"}}]}}"#
        );
        doc(&written)
            .validate()
            .expect("a pair's binding ahead of a single's")
    };
    let alone = |binding: &str| spec_with_binding(binding).validate().expect("one binding");
    let taken = |engine: &Engine, phase| engine.binding_position("m", phase);

    let pair = ahead_of_a_single("pd-pair", PAIR);
    assert_eq!(taken(&pair, Phase::Prefill), Some(0));
    assert_eq!(taken(&pair, Phase::Decode), Some(0));
    assert_eq!(taken(&pair, Phase::Single), Some(1), "a single request");
    assert_eq!(taken(&pair, Phase::Encode), Some(1), "an encode request");

    let epd = ahead_of_a_single("epd", EPD);
    for side in [Phase::Encode, Phase::Prefill, Phase::Decode] {
        assert_eq!(taken(&epd, side), Some(0), "{side:?}");
    }
    assert_eq!(taken(&epd, Phase::Single), Some(1), "a single request");

    let pair = alone(&format!(r#"{{"plan":"pd-pair","profile":{PAIR}}}"#));
    assert_eq!(taken(&pair, Phase::Single), None);
    assert_eq!(taken(&pair, Phase::Encode), None);
    let epd = alone(&format!(r#"{{"plan":"epd","profile":{EPD}}}"#));
    assert_eq!(taken(&epd, Phase::Single), None);

    let single = alone(r#"{"profile":"q"}"#);
    for phase in [Phase::Single, Phase::Encode, Phase::Prefill, Phase::Decode] {
        assert_eq!(taken(&single, phase), Some(0), "{phase:?}");
    }

    let plans = [
        (PlanName::Single, &single),
        (PlanName::PdPair, &pair),
        (PlanName::Epd, &epd),
    ];
    for (plan, engine) in plans {
        for phase in [Phase::Single, Phase::Encode, Phase::Prefill, Phase::Decode] {
            let found = taken(engine, phase).is_some();
            assert_eq!(plan.serves(phase), found, "{plan:?} at {phase:?}");
        }
    }
}

#[test]
fn the_words_that_left_a_binding_are_refused_at_the_read() {
    let read = |binding: &str| {
        let written = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"q":{{"pick":"random"}}}},"bindings":[{binding}]}}"#
        );
        let read = serde_json::from_str::<PolicySpec>(&written);
        read.map(|_| ()).map_err(|refused| refused.to_string())
    };
    for (binding, word) in [
        (
            r#"{"match":{"phase":["single"]},"profile":"q"}"#,
            "unknown field `phase`",
        ),
        (
            r#"{"match":{"labels":["a=b"]},"profile":"q"}"#,
            "unknown field `labels`",
        ),
        (
            r#"{"plan":"pd-pair","profiles":{"prefill":"q","decode":"q"}}"#,
            "unknown field `profiles`",
        ),
        (
            r#"{"profile":"q","canary":{"profile":"q","profiles":{"decode":"q"},"percent":5}}"#,
            "unknown field `profiles`",
        ),
        (
            r#"{"profile":"q","admission":{"enabled":false}}"#,
            "invalid type: map, expected a string",
        ),
    ] {
        let refused = read(binding).expect_err(binding);
        assert!(refused.contains(word), "{binding}: {refused}");
    }
    assert_eq!(read(r#"{"profile":"q","labels":["a=b"]}"#), Ok(()));
}

#[test]
fn a_tenant_a_binding_names_is_listed_under_tenants() {
    let written = |tenants: &str, binding: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"pick":"random"}},"q":{{"pick":"random"}}}},
                "tenants":{tenants},"bindings":[{binding}]}}"#
        ))
    };
    let unlisted = |path: &str, name: &str| SpecError::TenantNotListed {
        path: path.to_owned(),
        name: name.to_owned(),
    };
    let matched = r#"{"match":{"tenant":"acme"},"profile":"q"}"#;
    for tenants in ["{}", r#"{"*":{}}"#, r#"{"globex":{}}"#] {
        let refused = written(tenants, matched).validate().err();
        let named = unlisted("bindings[0].match.tenant", "acme");
        assert_eq!(refused, Some(named), "{tenants}");
    }
    let canary = r#"{"profile":"q","canary":{"profile":"p","tenants":["acme","globex"]}}"#;
    let refused = written(r#"{"acme":{}}"#, canary).validate().err();
    let named = unlisted("bindings[0].canary.tenants[1]", "globex");
    assert_eq!(
        named.to_string(),
        r#"bindings[0].canary.tenants[1]: tenant "globex" is not in tenants"#
    );
    assert_eq!(named.field_path(), "bindings[0].canary.tenants[1]");
    assert_eq!(refused, Some(named));

    let stating = StageRegistry::builtin().stating_tenants();
    let listed = written(r#"{"acme":{}}"#, matched);
    assert_eq!(listed.validate_in(&stating, &[]).err(), None);
    let listed = written(r#"{"acme":{},"globex":{}}"#, canary);
    assert_eq!(listed.validate_in(&stating, &[]).err(), None);

    let plain = r#"{"profile":"q"}"#;
    assert_eq!(written(r#"{"acme":{}}"#, plain).validate().err(), None);
    let capped = written(r#"{"acme":{"max_priority":0}}"#, plain);
    let noted = ("tenants".to_owned(), "a tenant's priority");
    assert_eq!(not_in_build(&capped), noted);
}
