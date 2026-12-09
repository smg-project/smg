//! The cases of the `epd` plan beside a binding that asks a fact of the
//! request: what a document's check takes of it and what it refuses by its
//! path, in words that name the plan, and what a question of the model
//! alone answers for its encode side. An encode request's own decision is
//! held in the encode side's cases.

use super::*;

/// The `epd` plan: `first` picks an item's encoder, `second` the prefill
/// and `third` the decode.
const EPD: &str =
    r#""plan":"epd","profiles":{"encode":"first","prefill":"second","decode":"third"}"#;

/// What a refusal says this build lacks, behind its path.
fn lacks(refused: SpecError) -> (String, &'static str) {
    match refused {
        SpecError::NotInBuild { path, what } => (path, what),
        other => panic!("refused as {other:?}"),
    }
}

/// An `epd` binding of the model `m` that asks nothing, of `profiles`, with
/// `more` of its fields.
fn rest(profiles: &str, more: &str) -> String {
    format!(r#"{{"match":{{"model":"m"}},"plan":"epd","profiles":{profiles}{more}}}"#)
}

/// The `epd` plan stands beside a match on a fact of the request, as a
/// pair's does: on the binding that asks, on one behind it, and on one of
/// another model. Every host finds an encode request's binding by the
/// request it decides, so no catalog says a word for it.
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
    // A header is the request's own on an `epd` binding too.
    let tiered = format!(
        r#"{{"match":{{"model":"m","header":{{"name":"x-tier","values":["gold"]}}}},{EPD}}},{behind}"#
    );
    let mut tiered = document(&tiered);
    tiered.view.headers = vec!["x-tier".to_owned()];
    assert!(tiered.validate().is_ok());
}

/// The bindings one model's requests can take state alike what a host asks
/// of the `epd` plan ahead of a request's facts: one plan and one overload
/// block. A field that differs is refused by its path on the later
/// binding, with the place of the earlier one, and the overload block's
/// word names the plan. What their `match` asks of a request and their
/// three profiles differ freely: an encode request's pass runs the encode
/// profile of its request's own binding, and a pair's decisions run that
/// binding's decode profile.
#[test]
fn a_models_epd_bindings_state_one_plan_and_one_overload_block() {
    let stock = StageRegistry::builtin();
    let alike = rest(
        r#"{"encode":"first","prefill":"third","decode":"third"}"#,
        "",
    );
    let alike = format!("{{{SIZED},{EPD}}},{alike}");
    assert!(document(&alike).validate().is_ok(), "{alike}");
    // A decode profile each, with one prefill profile and with two. Then
    // an encode profile each, alone and with every profile its own.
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
        // An encode profile of its own beside another overload block: the
        // refusal names the block.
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
        // A decode profile of its own beside another overload block: the
        // refusal names the block.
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
    // The refusal says the two bindings and what is not built.
    let plan = "a plan chosen by a fact of the request";
    assert_eq!(
        differs("bindings[1].plan", plan, 0).to_string(),
        concat!(
            "bindings[1].plan: a plan chosen by a fact of the request ",
            "is not in this build: it differs from that of bindings[0], ",
            "which takes requests of the same model"
        )
    );
    // Two `epd` bindings of two models share no request: each names its
    // own encode profile.
    let apart = format!(
        r#"{{{SIZED},{EPD}}},{{"match":{{"model":"other"}},"plan":"epd","profiles":{{"encode":"third","prefill":"second","decode":"third"}}}}"#
    );
    let validated = document(&apart).validate();
    assert!(validated.is_ok(), "{apart}: {:?}", validated.err());
}

/// A model's `epd` bindings list labels of their own, as two bindings of a
/// pair do: an encode request's pass holds its three lists to the labels of
/// its request's own binding, so the labels are asked of no model ahead of
/// a request's facts. A later binding lists the same labels in another
/// order, others, or none, and the mask an encode request is held to is
/// that of the binding it takes. One of a model no binding names is held to
/// none.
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
        r#""match":{"model":"m","prompt_tokens":{"min":4096},"#,
        r#""labels":["tier=gold","zone=a"]}"#
    );
    let rest = |labels: &str| format!(r#"{{"match":{{"model":"m"{labels}}},{EPD}}}"#);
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

/// What this build lacks on an `epd` binding beside a match on the request
/// is refused by its path, in words that name the `epd` plan: a side whose
/// profile reads who holds a prompt, the encode side among them. An `epd`
/// binding that lets a request name its profile is taken there, beside a
/// canary too. An `epd` binding matches by a tenant or a priority band as
/// a pair's binding and a binding of one profile do: taken under a host
/// that states the fact, and refused by the field's own name under one
/// that does not.
#[test]
fn what_is_not_built_on_an_epd_binding_beside_a_match_is_refused_by_its_path() {
    // A tenant and a band are the request's own on an `epd` binding too,
    // under a host that states them. A host that states neither refuses
    // each by the field's own name, as on every plan.
    let stock = StageRegistry::builtin();
    for (matcher, path, what) in [
        (
            r#""tenant":"acme""#,
            "bindings[0].match.tenant",
            "the tenant matcher",
        ),
        (
            r#""priority":{"max":-1}"#,
            "bindings[0].match.priority",
            "the priority matcher",
        ),
    ] {
        let bindings = format!(r#"{{"match":{{"model":"m",{matcher}}},{EPD}}}"#);
        let validated = document(&bindings).validate_in(&stating(), &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        assert_eq!(
            lacks(refusal(&bindings, &stock)),
            (path.to_owned(), what),
            "{matcher}"
        );
    }

    // A side whose profile reads who holds a prompt, on each of the three
    // sides and on an `epd` binding that asks nothing too.
    const HELD: &str = "a side of the epd plan whose profile reads who holds a prompt in a document that matches by a fact of the request";
    for (profiles, path) in [
        (
            r#"{"encode":"held","prefill":"second","decode":"third"}"#,
            "bindings[1].profiles.encode",
        ),
        (
            r#"{"encode":"first","prefill":"held","decode":"third"}"#,
            "bindings[1].profiles.prefill",
        ),
        (
            r#"{"encode":"first","prefill":"second","decode":"held"}"#,
            "bindings[1].profiles.decode",
        ),
    ] {
        let bindings = format!(
            r#"{{{SIZED},"profile":"first"}},
               {{"match":{{"model":"other"}},"plan":"epd","profiles":{profiles}}}"#
        );
        let mut document = document(&bindings);
        document.profiles.insert("held".to_owned(), aware());
        let refused = document.validate().expect_err("refused");
        assert_eq!(lacks(refused), (path.to_owned(), HELD), "{profiles}");
    }

    // An `epd` binding lets a request name its profile, under a host that
    // hands names: the one that asks, and one that asks nothing. The
    // document held for a name writes it on that one binding's two sides,
    // and a model's `epd` bindings may name a decode profile each. Under
    // no match the binding says the word, as before.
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

        // A canary refuses the word on no binding of either plan: a pair's
        // canary of another model, and an `epd` binding's own, on the
        // binding that says the word and on the one beside it. The
        // document held for a name writes no canary on its binding, so no
        // canary draws a request that names another profile.
        let follows = StageRegistry::builtin()
            .naming_profiles()
            .following_first_decisions();
        let canary = concat!(
            r#"{"match":{"model":"other"},"plan":"pd-pair","#,
            r#""profiles":{"prefill":"second","decode":"third"},"#,
            r#""canary":{"profiles":{"prefill":"first"},"percent":5}}"#
        );
        for bindings in &named {
            let beside = format!("{bindings},{canary}");
            let validated = document(&beside).validate_in(&follows, &[]);
            assert!(validated.is_ok(), "{beside}: {:?}", validated.err());
        }
        let own = r#","canary":{"profiles":{"prefill":"first"},"percent":5}"#;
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

/// A sessions rule on an `epd` binding stands beside a match on the
/// request under a host that keys a request by the request's own binding,
/// as a pair's does: an encode request's pass decides its pair under the
/// binding its request takes. A host that says the sum of the placing
/// calls says that word, and takes the rule alike. The stock catalog
/// holds the model's `epd` bindings to one key, as it holds a pair's: it
/// refuses a rule one of them states alone, by the later binding's rule
/// and with the place of the earlier one, and takes the rule both state.
#[test]
fn an_epd_bindings_sessions_rule_stands_beside_a_match_on_the_request() {
    const ONE_KEY: &str = "a sessions key chosen by a fact of the request";
    const SESSIONS: &str = r#","sessions":{"sticky_header":"x-tier"}"#;
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let profiles = r#"{"encode":"first","prefill":"second","decode":"third"}"#;
    // Where both of the model's `epd` bindings state the rule they name one
    // key, and the stock catalog takes the document too.
    let both = format!(
        r#"{{{SIZED},{EPD},"sessions":{{"sticky_header":"x-tier"}}}},{}"#,
        rest(profiles, SESSIONS)
    );
    let mut alike = document(&both);
    alike.view.headers = vec!["x-tier".to_owned()];
    let validated = alike.validate_in(&stock, &[]);
    assert!(validated.is_ok(), "{both}: {:?}", validated.err());
    // The rule on the binding that asks, and on the one behind it.
    for bindings in [
        format!(
            r#"{{{SIZED},{EPD},"sessions":{{"sticky_header":"x-tier"}}}},{}"#,
            rest(profiles, "")
        ),
        format!("{{{SIZED},{EPD}}},{}", rest(profiles, SESSIONS)),
    ] {
        let headed = || {
            let mut document = document(&bindings);
            document.view.headers = vec!["x-tier".to_owned()];
            document
        };
        let validated = headed().validate_in(&by_binding, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        assert_eq!(
            refusal(&bindings, &stock),
            differs("bindings[1].sessions", ONE_KEY, 0),
            "{bindings}"
        );
        // A host that asks by the placing calls alone says that word in
        // their sum.
        #[cfg(feature = "in-process")]
        {
            let placing = StageRegistry::builtin().asking_by_placing_calls();
            let validated = headed().validate_in(&placing, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
    }
}

/// An `epd` binding's canary stands beside a match on the request, as a
/// pair's does, under a host that hands a later decode its pair's first
/// decision: on the binding that asks, on one behind it, and on both. An
/// encode request's pass asks the canary of the binding its request takes.
/// The canary names a profile for any of its three sides, and the canaries
/// of a model's `epd` bindings may name a decode profile each and an
/// encode profile each. It takes its requests by a share, by a header, or
/// by tenants under a host that states a request's tenant. A host that
/// does not say the word of a later decode refuses the canary by its own
/// word, beside a match and beside none.
#[test]
fn an_epd_bindings_canary_stands_beside_a_match_on_the_request() {
    let stock = StageRegistry::builtin();
    let says = StageRegistry::builtin().following_first_decisions();
    let two = r#"{"encode":"first","prefill":"second","decode":"second"}"#;
    // The two bindings: the one that asks, then the one that asks nothing,
    // each with `more` of its fields.
    let stated = |asks: &str, behind: &str| {
        let asks = format!(r#"{{{SIZED},"plan":"epd","profiles":{two}{asks}}}"#);
        format!("{asks},{}", rest(two, behind))
    };
    let taken = |bindings: &str, catalog: &StageRegistry| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-canary".to_owned()];
        let validated = document.validate_in(catalog, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
    };
    let canary = r#","canary":{"profiles":{"decode":"third"},"percent":5}"#;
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
    // A profile for each side, and for the three. Then two canaries that
    // name a decode profile each, and two that name an encode profile each.
    let siding = |sides: &str| format!(r#","canary":{{"profiles":{sides},"percent":5}}"#);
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
    // By a header, and by tenants under a host that states them: a host
    // that states none refuses the list by its own path.
    let by_header = r#","canary":{"profiles":{"decode":"third"},"header":{"name":"x-canary"}}"#;
    let by_tenants = r#","canary":{"profiles":{"decode":"third"},"tenants":["acme"]}"#;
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
    // The stock catalog does not say the word of a later decode.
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

/// A routing key on an `epd` binding stands beside a match on the request
/// under a host that keys a request by the request's own binding, as a
/// pair's does: on the binding that asks, and on one that asks nothing.
/// Over the stock catalog it stays refused, by its path and in the words
/// of every plan. A target source in a key that stands is taken with it,
/// and the key's refusal stands ahead of the source's.
///
/// A shadow on an `epd` binding stands there by side, over both catalogs:
/// on the binding that asks, and on one that asks nothing. Two stay
/// refused, each by the side's own path under the shadow and in words
/// that name the plan: a side's shadow whose profile reads who holds a
/// prompt, and one whose profile reads a hash ring. An `epd` binding
/// states a key and a shadow under no match, as before.
#[test]
fn an_epd_bindings_routing_key_beside_a_match_stands_by_binding_and_its_shadows_by_side() {
    const EVERY_PLAN: &str = "a routing key in a document that matches by a fact of the request";
    const HELD: &str = "a side of the epd plan whose shadow reads who holds a prompt in a document that matches by a fact of the request";
    const RINGED: &str = "a side of the epd plan whose shadow reads a hash ring in a document that matches by a fact of the request";
    const KEY: &str = r#","routing_key":{"sources":[{"rid":true}]}"#;
    const NUMBERED: &str = r#","routing_key":{"sources":[{"rid":true},{"header":"x-smg-target-worker","target":true}]}"#;
    const SHADOW: &str = r#","shadow":{"prefill":"third"}"#;
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    // No side of the bindings names `third`: a shadow's profile decides
    // for no live request.
    let profiles = r#"{"encode":"first","prefill":"second","decode":"second"}"#;
    let asks = |stated: &str| format!(r#"{{{SIZED},"plan":"epd","profiles":{profiles}{stated}}}"#);
    // On the `epd` binding that asks, and on one that asks nothing.
    let on_each = |stated: &str| {
        [
            format!("{},{}", asks(stated), rest(profiles, "")),
            format!("{},{}", asks(""), rest(profiles, stated)),
        ]
    };
    for (at, bindings) in on_each(KEY).iter().enumerate() {
        let validated = document(bindings).validate_in(&by_binding, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        let path = format!("bindings[{at}].routing_key");
        assert_eq!(
            lacks(refusal(bindings, &stock)),
            (path, EVERY_PLAN),
            "{bindings}"
        );
    }
    // A key that stands names its target too. Over the stock catalog the
    // key's own refusal stands ahead of the source's.
    for (at, bindings) in on_each(NUMBERED).iter().enumerate() {
        let validated = document(bindings).validate_in(&by_binding, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        let path = format!("bindings[{at}].routing_key");
        assert_eq!(
            lacks(refusal(bindings, &stock)),
            (path, EVERY_PLAN),
            "{bindings}"
        );
    }
    // A side's shadow stands on either binding, over both catalogs.
    for bindings in on_each(SHADOW) {
        for catalog in [&stock, &by_binding] {
            let validated = document(&bindings).validate_in(catalog, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
    }
    // One whose profile reads who holds a prompt, or the ring, is refused
    // by the side's own path under the shadow.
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
    // Under no match an `epd` binding states each, as before.
    for stated in [KEY, SHADOW] {
        let plain = rest(profiles, stated);
        for catalog in [&stock, &by_binding] {
            let validated = document(&plain).validate_in(catalog, &[]);
            assert!(validated.is_ok(), "{plain}: {:?}", validated.err());
        }
    }
}

/// An encode request's pair asks its sides' shadows of the binding its
/// request takes, as a pair's own request does: the pair's decision
/// under an `epd` binding keeps that binding's place, and the word is
/// read there. A request is answered its own binding's word, whichever
/// of the model's `epd` bindings names the shadows. A decode call behind
/// its prefill that no binding takes is answered by the first of them,
/// and a first decision no binding takes keeps no place: it forgets the
/// one the decision before it kept, on the case's one scratch.
#[cfg(feature = "in-process")]
#[test]
fn an_encode_requests_shadow_word_is_its_requests_bindings() {
    const SHADOW: &str = r#","shadow":{"prefill":"third","decode":"third"}"#;
    // Short prompts are decided under a binding of their own, and a
    // prompt of a size between the two is no binding's.
    const SHORT: &str = r#""match":{"model":"m","prompt_tokens":{"max":99}}"#;
    let profiles = r#"{"encode":"first","prefill":"second","decode":"second"}"#;
    let epd =
        |asks: &str, more: &str| format!(r#"{{{asks},"plan":"epd","profiles":{profiles}{more}}}"#);
    // One scratch for every call of this case, as a host's thread keeps
    // one for its decisions.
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
        // A first decision that no binding takes forgets the place that
        // the decision before it kept on the same scratch.
        assert_eq!(word(&engine, own, false), Some((at, true)), "{at}");
        assert_eq!(word(&engine, 1_000, false), None, "{at}");
        // No binding's: the first one answers a decode call.
        let first = (at == 0).then_some((0, true));
        assert_eq!(word(&engine, 1_000, true), first, "{at}");
    }
}

/// A question of an `epd` model alone is answered by the first binding the
/// model's requests can take, where those bindings answer it alike: whether
/// a phase is a side of the plan, and here the decode profile and what the
/// model's encoders are fed, since the two bindings name one decode profile
/// and one encode profile. No one binding is the model's. What a host feeds
/// each side is the union over the model's bindings, with the fact each
/// one's field reads of a request: the case below holds it for two encode
/// profiles. A binding of the encode phase listed ahead of the plan's
/// leaves the encode phase the plan's encode side.
#[test]
fn a_question_of_an_epd_models_encode_side_is_answered_by_its_first_binding() {
    // `first` reads load reports: it picks the encoders of both bindings.
    let by_size = r#"
        {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
         "plan":"epd","profiles":{"encode":"first","prefill":"second","decode":"third"}},
        {"match":{"model":"chat-*"},
         "plan":"epd","profiles":{"encode":"first","prefill":"third","decode":"third"}}"#;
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

    // A binding of the encode phase ahead of the plan's takes an encode
    // request asked alone. The phase still carries the plan's encode side,
    // by the `epd` bindings a request of the model can take: the encoders
    // are fed load reports.
    let ahead = format!(
        r#"{{"match":{{"model":"chat-*","phase":["encode"]}},"profile":"third"}},{by_size}"#
    );
    let ahead = engine_of(&ahead);
    assert_eq!(ahead.binding_position("chat-1", Phase::Encode), Some(0));
    assert!(ahead.needs_for("chat-1", Phase::Encode).loads);
    assert!(!ahead.needs_for("chat-1", Phase::Prefill).loads);
}

/// What a host feeds a model's encoders ahead of a request is answered for
/// every `epd` binding the model's requests can take: the union of what
/// each one's encode profile reads. Here one encode profile reads load
/// reports and the other nothing a host feeds. The answer carries the
/// reports whichever binding stands first, with a binding of the encode
/// phase ahead of them and with none. Two bindings that name one encode
/// profile answer as one binding does, and the prefill's answer holds no
/// encode profile's needs.
#[test]
fn an_epd_models_encode_side_is_answered_for_each_encode_profile_of_its_model() {
    let stated = |long: &str, rest: &str| {
        format!(
            r#"{{"match":{{"model":"chat-*","prompt_tokens":{{"min":4096}}}},
                "plan":"epd","profiles":{{"encode":"{long}","prefill":"second","decode":"third"}}}},
               {{"match":{{"model":"chat-*"}},
                "plan":"epd","profiles":{{"encode":"{rest}","prefill":"second","decode":"third"}}}}"#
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
        let ahead = engine_of(&format!(
            r#"{{"match":{{"model":"chat-*","phase":["encode"]}},"profile":"third"}},{bindings}"#
        ));
        assert_eq!(ahead.binding_position("chat-1", Phase::Encode), Some(0));
        let needs = ahead.needs_for("chat-1", Phase::Encode);
        assert_eq!(needs.loads, loads, "{long} and {rest}, behind a binding");
    }
}
