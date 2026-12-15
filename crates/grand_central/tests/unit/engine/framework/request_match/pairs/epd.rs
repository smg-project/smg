//! Every host matches an `epd` request without a separate capability flag. Its binding supplies
//! the encode profile as well as the pair profiles. See `pairs` for later decode calls.

use super::*;

const EPD: &str =
    r#""plan":"epd","profile":{"encode":"first","prefill":"second","decode":"third"}"#;

fn lacks(refused: SpecError) -> (String, &'static str) {
    match refused {
        SpecError::NotInBuild { path, what } => (path, what),
        other => panic!("refused as {other:?}"),
    }
}

fn rest(profiles: &str, more: &str) -> String {
    format!(r#"{{"match":{{"model":"m"}},"plan":"epd","profile":{profiles}{more}}}"#)
}

#[test]
fn the_epd_plan_stands_beside_a_match_on_the_request() {
    let stock = StageRegistry::builtin();
    let behind = rest(
        r#"{"encode":"first","prefill":"third","decode":"third"}"#,
        "",
    );
    let other = format!(r#"{{"match":{{"model":"other"}},{EPD}}}"#);
    for bindings in [
        format!("{{{SIZED},{EPD}}},{behind}"),
        format!(r#"{{{SIZED},"profile":"first"}},{other}"#),
    ] {
        let validated = document(&bindings).validate_in(&stock, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
    }
    let tiered = format!(
        r#"{{"match":{{"model":"m","header":{{"name":"x-tier","values":["gold"]}}}},{EPD}}},{behind}"#
    );
    let mut tiered = document(&tiered);
    tiered.view.headers = vec!["x-tier".to_owned()];
    assert!(tiered.validate().is_ok());
}

#[test]
fn a_models_epd_bindings_state_one_plan_and_one_overload_block() {
    let stock = StageRegistry::builtin();
    let alike = rest(
        r#"{"encode":"first","prefill":"third","decode":"third"}"#,
        "",
    );
    let alike = format!("{{{SIZED},{EPD}}},{alike}");
    assert!(document(&alike).validate().is_ok(), "{alike}");
    for profiles in [
        r#"{"encode":"first","prefill":"second","decode":"second"}"#,
        r#"{"encode":"first","prefill":"third","decode":"second"}"#,
        r#"{"encode":"third","prefill":"second","decode":"third"}"#,
        r#"{"encode":"third","prefill":"third","decode":"second"}"#,
    ] {
        let apart = format!("{{{SIZED},{EPD}}},{}", rest(profiles, ""));
        let validated = document(&apart).validate();
        assert!(validated.is_ok(), "{apart}: {:?}", validated.err());
    }

    for (later, path, what) in [
        (
            format!(r#"{{"match":{{"model":"m"}},{PAIR}}}"#),
            "bindings[1].plan",
            "a plan chosen by a fact of the request",
        ),
        (
            rest(
                r#"{"encode":"third","prefill":"second","decode":"third"}"#,
                r#","overload":{"shed_when_all_vetoed":true}"#,
            ),
            "bindings[1].overload",
            "an overload block chosen by a fact of the request under the epd plan",
        ),
        (
            rest(
                r#"{"encode":"first","prefill":"second","decode":"third"}"#,
                r#","overload":{"shed_when_all_vetoed":true}"#,
            ),
            "bindings[1].overload",
            "an overload block chosen by a fact of the request under the epd plan",
        ),
        (
            rest(
                r#"{"encode":"first","prefill":"second","decode":"second"}"#,
                r#","overload":{"shed_when_all_vetoed":true}"#,
            ),
            "bindings[1].overload",
            "an overload block chosen by a fact of the request under the epd plan",
        ),
    ] {
        let bindings = format!("{{{SIZED},{EPD}}},{later}");
        assert_eq!(
            refusal(&bindings, &stock),
            differs(path, what, 0),
            "{later}"
        );
    }
    let plan = "a plan chosen by a fact of the request";
    assert_eq!(
        differs("bindings[1].plan", plan, 0).to_string(),
        concat!(
            "bindings[1].plan: a plan chosen by a fact of the request ",
            "is not in this build: it differs from that of bindings[0], ",
            "which takes requests of the same model"
        )
    );
    let apart = format!(
        r#"{{{SIZED},{EPD}}},{{"match":{{"model":"other"}},"plan":"epd",
            "profile":{{"encode":"third","prefill":"second","decode":"third"}}}}"#
    );
    let validated = document(&apart).validate();
    assert!(validated.is_ok(), "{apart}: {:?}", validated.err());
}

/// The selected binding's mask applies to all three lists. An unmatched model has no mask.
#[cfg(feature = "in-process")]
#[test]
fn a_models_epd_bindings_list_labels_of_their_own() {
    let holding = StageRegistry::builtin().holding_labels();
    let checked = |bindings: &str| {
        let mut document = document(bindings);
        document.view.labels = vec!["tier=gold".to_owned(), "zone=a".to_owned()];
        document.validate_in(&holding, &[])
    };
    let long = concat!(
        r#""match":{"model":"m","prompt_tokens":{"min":4096}},"#,
        r#""labels":["tier=gold","zone=a"]"#
    );
    let rest = |labels: &str| format!(r#"{{"match":{{"model":"m"}}{labels},{EPD}}}"#);
    for (later, mask) in [
        (rest(r#","labels":["zone=a","tier=gold"]"#), 0b11),
        (rest(r#","labels":["tier=gold"]"#), 0b01),
        (rest(""), 0),
    ] {
        let bindings = format!("{{{long},{EPD}}},{later}");
        let engine = checked(&bindings);
        let engine = engine.unwrap_or_else(|refused| panic!("{later}: {refused}"));
        let held = |model, tokens| engine.pair_labels_lent(&sized(model, tokens), &mut None);
        assert_eq!([held("m", 4096), held("m", 4095)], [0b11, mask], "{later}");
        assert_eq!(held("other", 4096), 0, "{later}");
    }
}

#[test]
fn what_is_not_built_on_an_epd_binding_beside_a_match_is_refused_by_its_path() {
    let stock = StageRegistry::builtin();
    let (tenant, band) = (r#""tenant":"acme""#, r#""priority":{"max":-1}"#);
    let matchers: &[&str] = if cfg!(feature = "in-process") {
        &[tenant, band]
    } else {
        &[tenant]
    };
    for &matcher in matchers {
        let bindings = format!(r#"{{"match":{{"model":"m",{matcher}}},{EPD}}}"#);
        let validated = document(&bindings).validate_in(&stating(), &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        if matcher == band {
            let validated = document(&bindings).validate_in(&stock, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
            continue;
        }
        let unstated = ("bindings[0].match.tenant".to_owned(), "the tenant matcher");
        assert_eq!(lacks(refusal(&bindings, &stock)), unstated, "{matcher}");
    }

    // A request match anywhere in the spec rules out holder reads on every `epd` side.
    const HELD: &str = "a side of the epd plan whose profile reads who holds a prompt in a document that matches by a fact of the request";
    for (profiles, path) in [
        (
            r#"{"encode":"held","prefill":"second","decode":"third"}"#,
            "bindings[1].profile.encode",
        ),
        (
            r#"{"encode":"first","prefill":"held","decode":"third"}"#,
            "bindings[1].profile.prefill",
        ),
        (
            r#"{"encode":"first","prefill":"second","decode":"held"}"#,
            "bindings[1].profile.decode",
        ),
    ] {
        let bindings = format!(
            r#"{{{SIZED},"profile":"first"}},
               {{"match":{{"model":"other"}},"plan":"epd","profile":{profiles}}}"#
        );
        let mut document = document(&bindings);
        document.profiles.insert("held".to_owned(), aware());
        let refused = document.validate().expect_err("refused");
        assert_eq!(lacks(refused), (path.to_owned(), HELD), "{profiles}");
    }

    // An override to a different profile changes prefill and decode but keeps the encoder.
    #[cfg(feature = "in-process")]
    {
        let naming = StageRegistry::builtin().naming_profiles();
        let allowed = r#","override":"allowed""#;
        let profiles = r#"{"encode":"first","prefill":"second","decode":"third"}"#;
        let asks = format!(r#"{{{SIZED},{EPD},"override":"allowed"}}"#);
        let named = [
            format!("{asks},{}", rest(profiles, "")),
            format!("{{{SIZED},{EPD}}},{}", rest(profiles, allowed)),
        ];
        for bindings in &named {
            let validated = document(bindings).validate_in(&naming, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
        let plain = rest(profiles, allowed);
        assert!(document(&plain).validate_in(&naming, &[]).is_ok());

        // The override drops the binding's canary so it cannot draw the overriding request.
        let follows = StageRegistry::builtin()
            .naming_profiles()
            .following_first_decisions();
        let canary = concat!(
            r#"{"match":{"model":"other"},"plan":"pd-pair","#,
            r#""profile":{"prefill":"second","decode":"third"},"#,
            r#""canary":{"profile":{"prefill":"first"},"percent":5}}"#
        );
        for bindings in &named {
            let beside = format!("{bindings},{canary}");
            let validated = document(&beside).validate_in(&follows, &[]);
            assert!(validated.is_ok(), "{beside}: {:?}", validated.err());
        }
        let own = r#","canary":{"profile":{"prefill":"first"},"percent":5}"#;
        let both = format!("{allowed}{own}");
        for bindings in [
            format!("{{{SIZED},{EPD}{both}}},{}", rest(profiles, "")),
            format!("{{{SIZED},{EPD}}},{}", rest(profiles, &both)),
            format!("{{{SIZED},{EPD}{allowed}}},{}", rest(profiles, own)),
            format!("{{{SIZED},{EPD}{own}}},{}", rest(profiles, allowed)),
        ] {
            let validated = document(&bindings).validate_in(&follows, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
    }
}

#[test]
fn an_epd_bindings_sessions_rule_stands_beside_a_match_on_the_request() {
    const ONE_KEY: &str = "a sessions key chosen by a fact of the request";
    const SESSIONS: &str = r#","sessions":"sticky""#;
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let profiles = r#"{"encode":"first","prefill":"second","decode":"third"}"#;
    let both = format!("{{{SIZED},{EPD}{SESSIONS}}},{}", rest(profiles, SESSIONS));
    let alike = ruled(&both);
    let validated = alike.validate_in(&stock, &[]);
    assert!(validated.is_ok(), "{both}: {:?}", validated.err());
    for bindings in [
        format!("{{{SIZED},{EPD}{SESSIONS}}},{}", rest(profiles, "")),
        format!("{{{SIZED},{EPD}}},{}", rest(profiles, SESSIONS)),
    ] {
        let headed = ruled(&bindings);
        let validated = headed.validate_in(&by_binding, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        assert_eq!(
            headed.validate_in(&stock, &[]).err(),
            Some(differs("bindings[1].sessions", ONE_KEY, 0)),
            "{bindings}"
        );
        #[cfg(feature = "in-process")]
        {
            let placing = StageRegistry::builtin().asking_by_placing_calls();
            let validated = headed.validate_in(&placing, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
    }
}

/// An `epd` canary requires the host to pass the first decision to decode even without a match.
#[test]
fn an_epd_bindings_canary_stands_beside_a_match_on_the_request() {
    let stock = StageRegistry::builtin();
    let says = StageRegistry::builtin().following_first_decisions();
    let two = r#"{"encode":"first","prefill":"second","decode":"second"}"#;
    let stated = |asks: &str, behind: &str| {
        let asks = format!(r#"{{{SIZED},"plan":"epd","profile":{two}{asks}}}"#);
        format!("{asks},{}", rest(two, behind))
    };
    let taken = |bindings: &str, catalog: &StageRegistry| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-canary".to_owned()];
        let validated = document.validate_in(catalog, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
    };
    let canary = r#","canary":{"profile":{"decode":"third"},"percent":5}"#;
    let sided = rest(two, canary);
    let beside = stated("", canary);
    for bindings in [
        &sided,
        &beside,
        &stated(canary, ""),
        &stated(canary, canary),
    ] {
        taken(bindings, &says);
    }
    let siding = |sides: &str| format!(r#","canary":{{"profile":{sides},"percent":5}}"#);
    for (asks, behind) in [
        (r#"{"encode":"third"}"#, ""),
        (r#"{"prefill":"third"}"#, ""),
        (
            r#"{"encode":"third","prefill":"third","decode":"third"}"#,
            "",
        ),
        (r#"{"decode":"third"}"#, r#"{"decode":"first"}"#),
        (r#"{"encode":"third"}"#, r#"{"encode":"second"}"#),
    ] {
        let behind = Some(behind).filter(|sides| !sides.is_empty());
        let behind = behind.map(siding).unwrap_or_default();
        taken(&stated(&siding(asks), &behind), &says);
        taken(&stated(&behind, &siding(asks)), &says);
    }
    // Tenant canaries require a host that supplies tenants.
    let by_header = r#","canary":{"profile":{"decode":"third"},"header":{"name":"x-canary"}}"#;
    let by_tenants = r#","canary":{"profile":{"decode":"third"},"tenants":["acme"]}"#;
    let states = StageRegistry::builtin()
        .following_first_decisions()
        .stating_tenants();
    for (asks, behind) in [(by_header, ""), ("", by_header)] {
        taken(&stated(asks, behind), &says);
    }
    for (asks, behind, at) in [(by_tenants, "", 0), ("", by_tenants, 1)] {
        let bindings = stated(asks, behind);
        taken(&bindings, &states);
        let path = format!("bindings[{at}].canary.tenants");
        let unstated = (path, "a canary by tenants");
        assert_eq!(lacks(refusal(&bindings, &says)), unstated, "{bindings}");
    }
    for (bindings, path) in [
        (&sided, "bindings[0].canary"),
        (&beside, "bindings[1].canary"),
    ] {
        assert_eq!(
            lacks(refusal(bindings, &stock)),
            (path.to_owned(), "a canary under the epd plan"),
            "{bindings}"
        );
    }
}

/// With request matching, prefill and decode shadows cannot read holders or a hash ring.
#[test]
fn an_epd_request_takes_the_views_key_and_its_sides_shadows_beside_a_match() {
    const HELD: &str = "a side of the epd plan whose shadow reads who holds a prompt in a document that matches by a fact of the request";
    const RINGED: &str = "a side of the epd plan whose shadow reads a hash ring in a document that matches by a fact of the request";
    const KEY: &str = r#"{"sources":[{"rid":true}]}"#;
    const NUMBERED: &str =
        r#"{"sources":[{"rid":true},{"header":"x-smg-target-worker","target":true}]}"#;
    const SHADOW: &str = r#","shadow":{"prefill":"third"}"#;
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    // Reserve `third` for the shadow so it never decides a live request here.
    let profiles = r#"{"encode":"first","prefill":"second","decode":"second"}"#;
    let asks = |stated: &str| format!(r#"{{{SIZED},"plan":"epd","profile":{profiles}{stated}}}"#);
    let on_each = |stated: &str| {
        [
            format!("{},{}", asks(stated), rest(profiles, "")),
            format!("{},{}", asks(""), rest(profiles, stated)),
        ]
    };
    let bindings = format!("{},{}", asks(""), rest(profiles, ""));
    for key in [KEY, NUMBERED] {
        let mut spec = document(&bindings);
        spec.view.routing_key = Some(serde_json::from_str(key).expect("a routing key"));
        for catalog in [&stock, &by_binding] {
            let validated = spec.validate_in(catalog, &[]);
            assert!(validated.is_ok(), "{key}: {:?}", validated.err());
        }
    }
    for bindings in on_each(SHADOW) {
        for catalog in [&stock, &by_binding] {
            let validated = document(&bindings).validate_in(catalog, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
    }
    let reads = [("cache_aware", HELD), ("consistent_hashing", RINGED)];
    for side in ["prefill", "decode"] {
        for (preset, what) in reads {
            let shadow = format!(r#","shadow":{{"{side}":"reads"}}"#);
            for (at, bindings) in on_each(&shadow).iter().enumerate() {
                let document = with_presets(bindings, &[("reads", preset)]);
                let path = format!("bindings[{at}].shadow.{side}");
                for catalog in [&stock, &by_binding] {
                    let lacks = lacks_in(&document, catalog);
                    assert_eq!(lacks, Some((path.clone(), what)), "{bindings}");
                }
            }
        }
    }
    let mut keyed = document(&rest(profiles, ""));
    keyed.view.routing_key = Some(serde_json::from_str(KEY).expect("a routing key"));
    let shadowed = document(&rest(profiles, SHADOW));
    for spec in [keyed, shadowed] {
        for catalog in [&stock, &by_binding] {
            let validated = spec.validate_in(catalog, &[]);
            assert!(validated.is_ok(), "{:?}", validated.err());
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn an_encode_requests_shadow_word_is_its_requests_bindings() {
    const SHADOW: &str = r#","shadow":{"prefill":"third","decode":"third"}"#;
    const SHORT: &str = r#""match":{"model":"m","prompt_tokens":{"max":99}}"#;
    let profiles = r#"{"encode":"first","prefill":"second","decode":"second"}"#;
    let epd =
        |asks: &str, more: &str| format!(r#"{{{asks},"plan":"epd","profile":{profiles}{more}}}"#);
    let mut scratch = Scratch::new();
    let mut word = |engine: &Engine, tokens, again| kept_word(engine, &mut scratch, tokens, again);
    for (named, at, [own, other]) in [
        ([SHADOW, ""], 0_u32, [4_096, 9]),
        (["", SHADOW], 1, [9, 4_096]),
    ] {
        let bindings = format!("{},{}", epd(SIZED, named[0]), epd(SHORT, named[1]));
        let engine = engine_of(&bindings);
        for again in [false, true] {
            assert_eq!(word(&engine, own, again), Some((at, true)), "{at}");
            assert_eq!(word(&engine, other, again), None, "{at}");
        }
        assert_eq!(word(&engine, own, false), Some((at, true)), "{at}");
        assert_eq!(word(&engine, 1_000, false), None, "{at}");
        let first = (at == 0).then_some((0, true));
        assert_eq!(word(&engine, 1_000, true), first, "{at}");
    }
}

/// Both bindings agree on the plan and decode profile, so the first can answer for the model.
#[test]
fn a_question_of_an_epd_models_encode_side_is_answered_by_its_first_binding() {
    // `first` reads load reports: it picks the encoders of both bindings.
    let by_size = r#"
        {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
         "plan":"epd","profile":{"encode":"first","prefill":"second","decode":"third"}},
        {"match":{"model":"chat-*"},
         "plan":"epd","profile":{"encode":"first","prefill":"third","decode":"third"}}"#;
    let engine = engine_of(by_size);
    assert!(engine.binding("chat-1", Phase::Prefill).is_none());
    let encode = engine.needs_for("chat-1", Phase::Encode);
    assert!(encode.loads && encode.prompt_size, "{encode:?}");
    for side in [Phase::Prefill, Phase::Decode] {
        let needs = engine.needs_for("chat-1", side);
        assert!(!needs.loads && needs.prompt_size, "{side:?}: {needs:?}");
    }
    assert!(!engine.needs_for("embed-1", Phase::Encode).loads);
    #[cfg(feature = "in-process")]
    {
        for side in [Phase::Encode, Phase::Prefill, Phase::Decode] {
            assert!(engine.pairs("chat-1", side), "{side:?}");
        }
        assert!(!engine.pairs("chat-1", Phase::Single));
        assert_eq!(engine.decode_profile_of("chat-1"), Some(2));
    }
}

/// Combine encoder needs across reachable bindings without adding them to prefill.
#[test]
fn an_epd_models_encode_side_is_answered_for_each_encode_profile_of_its_model() {
    let stated = |long: &str, rest: &str| {
        format!(
            r#"{{"match":{{"model":"chat-*","prompt_tokens":{{"min":4096}}}},
                "plan":"epd","profile":{{"encode":"{long}","prefill":"second","decode":"third"}}}},
               {{"match":{{"model":"chat-*"}},
                "plan":"epd","profile":{{"encode":"{rest}","prefill":"second","decode":"third"}}}}"#
        )
    };
    for (long, rest, loads) in [
        ("first", "third", true),
        ("third", "first", true),
        ("first", "first", true),
        ("third", "third", false),
    ] {
        let bindings = stated(long, rest);
        let engine = engine_of(&bindings);
        let needs = engine.needs_for("chat-1", Phase::Encode);
        assert_eq!(needs.loads, loads, "{long} and {rest}");
        let (read, _, _) = engine.reads_for("chat-1", Phase::Encode);
        assert_eq!(read.loads, loads, "{long} and {rest}");
        assert!(!engine.needs_for("chat-1", Phase::Prefill).loads);
    }
}
