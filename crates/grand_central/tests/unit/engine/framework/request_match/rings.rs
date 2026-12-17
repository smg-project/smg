//! With request matching, a host that builds requests itself and lends a ring uses the model's
//! first reachable ring profile to supply places. Distinct reachable ring profiles for the same
//! model must agree on prefix rules or all use routing key text. The lender rejects the later
//! profile by name. Other models may differ.

use super::*;

const SECOND_RING_RULE: &str = concat!(
    "a second profile that reads a hash ring by a rule of its own for one model's ",
    "requests in a document that matches by a fact of the request"
);

#[test]
fn the_profiles_one_models_requests_reach_read_a_ring_alike_beside_a_request_match() {
    let (heads, key) = ("prefix_hash", "consistent_hashing");
    // A profile that cuts a prompt at another depth than the preset's.
    let deep = |mut document: PolicySpec, name: &str| {
        let profile = serde_json::json!({
            "score": [{ "consistent-hash": { "prefix_tokens": 512 } }],
            "pick": "best",
        });
        let profile = serde_json::from_value(profile).expect("a profile");
        document.profiles.insert(name.to_owned(), profile);
        document
    };
    // Stock stages use their own rings because requests carry no supplied places.
    let stock = StageRegistry::builtin();
    let lender = StageRegistry::builtin().lending_rings();
    let over = |catalog: &StageRegistry, bindings: &str, profiles: &[(&str, &str)]| {
        lacks_in(&with_presets(bindings, profiles), catalog)
    };
    let lacks = |bindings: &str, profiles: &[(&str, &str)]| over(&stock, bindings, profiles);
    let lent = |bindings: &str, profiles: &[(&str, &str)]| over(&lender, bindings, profiles);
    let refused = |name: &str| Some((format!("profiles.{name}"), SECOND_RING_RULE));
    let two_models = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring"},
        {"match":{"model":"m"},"profile":"first"},
        {"match":{"model":"n"},"profile":"zone"}"#;
    for host in [&stock, &lender] {
        let alike = [("ring", heads), ("zone", heads)];
        assert_eq!(over(host, two_models, &alike), None);
        assert_eq!(
            over(host, two_models, &[("ring", heads), ("zone", key)]),
            None
        );
    }
    let apart = deep(with_presets(two_models, &[("ring", heads)]), "zone");
    assert_eq!(lacks_in(&apart, &stock), None);
    assert_eq!(lacks_in(&apart, &lender), None);
    let one_model = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring"},
        {"match":{"model":"m"},"profile":"zone"}"#;
    for host in [&stock, &lender] {
        let by_heads = [("ring", heads), ("zone", heads)];
        assert_eq!(over(host, one_model, &by_heads), None);
        assert_eq!(over(host, one_model, &[("ring", key), ("zone", key)]), None);
    }
    for two in [
        [("ring", heads), ("zone", key)],
        [("ring", key), ("zone", heads)],
    ] {
        assert_eq!(lent(one_model, &two), refused("zone"), "{two:?}");
        assert_eq!(lacks(one_model, &two), None, "{two:?}");
    }
    let apart = deep(with_presets(one_model, &[("ring", heads)]), "zone");
    assert_eq!(lacks_in(&apart, &lender), refused("zone"));
    assert_eq!(lacks_in(&apart, &stock), None);
    // A shadow uses the live profile's supplied place. The stock host supplies none and permits
    // different rules here.
    let shadowed = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring",
          "shadow":"zone"},
        {"match":{"model":"m"},"profile":"first"}"#;
    assert_eq!(lacks(shadowed, &[("ring", heads), ("zone", heads)]), None);
    let other = [("ring", heads), ("zone", key)];
    assert_eq!(lent(shadowed, &other), refused("zone"));
    assert_eq!(lacks(shadowed, &other), None);
    // Allowing overrides makes every profile count for this model. Profile naming and the
    // placing calls below require `in-process`.
    #[cfg(feature = "in-process")]
    {
        let names = StageRegistry::builtin().naming_profiles();
        let names_lent = StageRegistry::builtin().naming_profiles().lending_rings();
        let named = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring",
              "override":"allowed"},
            {"match":{"model":"m"},"profile":"first"}"#;
        let taken = with_presets(named, &[("ring", heads), ("zone", heads)]);
        assert_eq!(lacks_in(&taken, &names), None);
        let other = with_presets(named, &[("ring", heads), ("zone", key)]);
        assert_eq!(lacks_in(&other, &names_lent), refused("zone"));
        assert_eq!(lacks_in(&other, &names), None);
        // Placing calls use the deciding profile's places, allowing rules to vary by binding.
        let by_calls = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        for two in [
            [("ring", heads), ("zone", key)],
            [("ring", key), ("zone", heads)],
        ] {
            let document = with_presets(one_model, &two);
            assert_eq!(lacks_in(&document, &by_calls), None, "{two:?}");
        }
        let apart = deep(with_presets(one_model, &[("ring", heads)]), "zone");
        assert_eq!(lacks_in(&apart, &by_calls), None);
    }
    // Each host here rejects a canary with a different rule at the canary path. Frame validation
    // rejects a canary's own ring place earlier, even without request matching.
    let canary = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring",
          "canary":{"profile":"zone","percent":5}},
        {"match":{"model":"m"},"profile":"first"}"#;
    assert_eq!(lacks(canary, &[("ring", heads), ("zone", heads)]), None);
    let other = [("ring", heads), ("zone", key)];
    let by_canary = lacks(canary, &other);
    let own = "a canary profile that reads a hash ring by a place of its own";
    assert_eq!(
        by_canary,
        Some(("bindings[0].canary.profile".to_owned(), own))
    );
    assert_eq!(lent(canary, &other), by_canary, "the lender");
    let deeper = deep(with_presets(canary, &[("ring", heads)]), "zone");
    assert_eq!(lacks_in(&deeper, &stock), by_canary);
    assert_eq!(lacks_in(&deeper, &lender), by_canary, "the lender");
    #[cfg(feature = "in-process")]
    {
        let by_calls = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        assert_eq!(over(&by_calls, canary, &other), by_canary, "the sum");
        assert_eq!(lacks_in(&deeper, &by_calls), by_canary, "the sum");
    }
    // Pair and `epd` sides share one list per request. With places per deciding profile,
    // a conflict points to the later side by name.
    const PAIRS: &str = concat!(
        "a pair's side whose profile reads a hash ring by another rule than its other ",
        "side's in a document that matches by a fact of the request"
    );
    const EPDS: &str = concat!(
        "a side of the epd plan whose profile reads a hash ring by another rule than ",
        "another side's in a document that matches by a fact of the request"
    );
    let says = StageRegistry::builtin().following_first_decisions();
    let lends = StageRegistry::builtin()
        .following_first_decisions()
        .lending_rings();
    let sides = |plan: &str, sides: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"{plan}",
                "profile":{{{sides}}}}},
               {{"plan":"{plan}","profile":{{{sides}}}}}"#
        )
    };
    let pair = sides("pd-pair", r#""prefill":"ring","decode":"zone""#);
    let epd = sides(
        "epd",
        r#""encode":"first","prefill":"ring","decode":"zone""#,
    );
    for (bindings, words) in [(&pair, PAIRS), (&epd, EPDS)] {
        let lacks = |host: &StageRegistry, profiles: &[(&str, &str)]| {
            lacks_in(&with_presets(bindings, profiles), host)
        };
        for host in [&says, &lends] {
            let by_heads = [("ring", heads), ("zone", heads)];
            assert_eq!(lacks(host, &by_heads), None, "{bindings}");
            let by_key = [("ring", key), ("zone", key)];
            assert_eq!(lacks(host, &by_key), None, "{bindings}");
        }
        // The sides stand in the names' order: `decode` ahead of `prefill`.
        let side = Some(("bindings[0].profile.prefill".to_owned(), words));
        let two = [("ring", heads), ("zone", key)];
        assert_eq!(lacks(&says, &two), side, "{bindings}");
        assert_eq!(lacks(&lends, &two), refused("zone"), "{bindings}");
        let apart = deep(with_presets(bindings, &[("ring", heads)]), "zone");
        assert_eq!(lacks_in(&apart, &says), side, "{bindings}");
        assert_eq!(lacks_in(&apart, &lends), refused("zone"), "{bindings}");
    }
    // Both sides may share a profile with two depths. It supplies no single list, so each stage
    // uses its own ring.
    let both = |mut document: PolicySpec| {
        let profile = serde_json::json!({
            "score": [
                { "consistent-hash": { "prefix_tokens": 256 } },
                { "consistent-hash": { "prefix_tokens": 512 } },
            ],
            "pick": "best",
        });
        let profile = serde_json::from_value(profile).expect("a profile");
        document.profiles.insert("both".to_owned(), profile);
        document
    };
    let pair = sides("pd-pair", r#""prefill":"both","decode":"both""#);
    let epd = sides(
        "epd",
        r#""encode":"first","prefill":"both","decode":"both""#,
    );
    for bindings in [&pair, &epd] {
        let one = both(with_presets(bindings, &[]));
        assert_eq!(lacks_in(&one, &says), None, "{bindings}");
        assert_eq!(lacks_in(&one, &lends), None, "{bindings}");
    }
    // A side's shadow cannot read a ring here. This error takes precedence over conflicting rules.
    const SHADOWED: &str = concat!(
        "a pair's side whose shadow reads a hash ring in a document that matches by a ",
        "fact of the request"
    );
    let own = r#""prefill":"ring","decode":"second""#;
    let shadowed = format!(
        r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
            "profile":{{{own}}},"shadow":{{"decode":"zone"}}}},
           {{"plan":"pd-pair","profile":{{{own}}}}}"#
    );
    let path = Some(("bindings[0].shadow.decode".to_owned(), SHADOWED));
    for host in [&says, &lends] {
        for zone in [heads, key] {
            let document = with_presets(&shadowed, &[("ring", heads), ("zone", zone)]);
            assert_eq!(lacks_in(&document, host), path, "{zone}");
        }
    }
}

/// Stock validation also compares bindings. Checking every profile pair per binding pair is costly.
#[test]
fn several_hundred_models_read_a_ring_by_a_profile_each_beside_a_request_match() {
    const MODELS: usize = 512;
    let with_rings = |bindings: &[String]| {
        let mut document = document(&bindings.join(","));
        for at in 0..MODELS {
            let depth = if at % 2 == 0 { 256 } else { 512 };
            let profile = serde_json::json!({
                "score": [{ "consistent-hash": { "prefix_tokens": depth } }],
                "pick": "best",
            });
            let profile = serde_json::from_value(profile).expect("a profile");
            document.profiles.insert(format!("ring-{at:03}"), profile);
        }
        document
    };
    let lender = StageRegistry::builtin().lending_rings();
    let stock = StageRegistry::builtin();
    let lacks = |bindings: &[String]| lacks_in(&with_rings(bindings), &lender);
    let stated = |bindings: &[String]| lacks_in(&with_rings(bindings), &stock);
    let refused = |name: &str| Some((format!("profiles.{name}"), SECOND_RING_RULE));
    let sized = |model: usize, profile: usize| {
        format!(
            r#"{{"match":{{"model":"m-{model:03}","prompt_tokens":{{"min":1}}}},
                "profile":"ring-{profile:03}"}}"#
        )
    };
    let rest = |model: usize, profile: usize| {
        format!(r#"{{"match":{{"model":"m-{model:03}"}},"profile":"ring-{profile:03}"}}"#)
    };
    // Reverse name order to distinguish error precedence from binding order.
    let apart: Vec<String> = (0..MODELS).map(|at| sized(at, MODELS - 1 - at)).collect();
    assert_eq!(lacks(&apart), None);
    assert_eq!(stated(&apart), None);
    let mut first = apart.clone();
    first[1] = rest(0, MODELS - 2);
    assert_eq!(lacks(&first), refused("ring-511"));
    assert_eq!(stated(&first), None);
    let mut last = apart;
    last[MODELS - 1] = rest(MODELS - 2, 0);
    assert_eq!(lacks(&last), refused("ring-001"));
    // Both pairs: the name that stands first, of the pair met last.
    last[1] = rest(0, MODELS - 2);
    assert_eq!(lacks(&last), refused("ring-001"));
    assert_eq!(stated(&last), None);
}

/// With request matching, reject the later ring profile by name if either is unreachable.
#[test]
fn one_profile_that_reads_a_ring_stands_beside_a_request_match() {
    const SECOND: &str =
        "a second profile that reads a hash ring in a document that matches by a fact of the request";
    let stock = StageRegistry::builtin();
    let lacks = |bindings: &str, profiles: &[(&str, &str)]| {
        lacks_in(&with_presets(bindings, profiles), &stock)
    };
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first"}"#;
    let bound = format!(r#"{sized},{{"profile":"ring"}}"#);
    let by_heads = ("ring", "prefix_hash");
    assert_eq!(lacks(sized, &[by_heads]), None);
    assert_eq!(lacks(&bound, &[by_heads]), None);
    let second = Some(("profiles.zone".to_owned(), SECOND));
    assert_eq!(lacks(sized, &[by_heads, ("zone", "prefix_hash")]), second);
    assert_eq!(lacks(&bound, &[by_heads, ("zone", "prefix_hash")]), second);
    let by_key = ("ring", "consistent_hashing");
    let others = [
        StageRegistry::builtin().keying_by_binding(),
        StageRegistry::builtin().lending_rings(),
    ];
    for bindings in [sized, bound.as_str()] {
        assert_eq!(lacks(bindings, &[by_key]), None, "{bindings}");
        let document = with_presets(bindings, &[by_key]);
        for catalog in &others {
            assert_eq!(lacks_in(&document, catalog), None, "{bindings}");
        }
    }
    let second_at = |name: &str| Some((format!("profiles.{name}"), SECOND));
    let behind = [by_heads, ("zone", "consistent_hashing")];
    assert_eq!(lacks(&bound, &behind), second_at("zone"));
    let ahead = [("key", "consistent_hashing"), by_heads];
    assert_eq!(lacks(&bound, &ahead), second_at("ring"));
    let twice = [by_key, ("zone", "consistent_hashing")];
    assert_eq!(lacks(&bound, &twice), second_at("zone"));
    // A ring profile used only as a shadow still counts.
    let shadowed = format!(r#"{},"shadow":"ring"}}"#, &sized[..sized.len() - 1]);
    assert_eq!(lacks(&shadowed, &[by_heads]), None);
    assert_eq!(
        lacks(&shadowed, &[by_heads, ("zone", "prefix_hash")]),
        second
    );
    assert_eq!(lacks(&bound, &[by_heads, ("aware", "cache_aware")]), None);
    let every = [
        by_heads,
        ("zone", "prefix_hash"),
        ("key", "consistent_hashing"),
    ];
    assert_eq!(lacks(r#"{"profile":"first"}"#, &every), None);
}

/// With request matches, a pair or `epd` canary bars live and canary ring reads on its binding.
#[test]
fn a_pairs_side_reads_the_ring_beside_a_request_match_where_no_canary_is_named() {
    const SIDE: &str = "a pair's side whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request";
    let says = StageRegistry::builtin().following_first_decisions();
    let sized = |sides: &str, more: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
                "profile":{{{sides}}}{more}}},
               {{"plan":"pd-pair","profile":{{{sides}}}}}"#
        )
    };
    for ring in ["prefix_hash", "consistent_hashing"] {
        let lacks = |bindings: &str| {
            let document = with_presets(bindings, &[("ring", ring)]);
            lacks_in(&document, &says)
        };
        let plain = r#""prefill":"second","decode":"third""#;
        for sides in [
            plain,
            r#""prefill":"ring","decode":"third""#,
            r#""prefill":"second","decode":"ring""#,
            r#""prefill":"ring","decode":"ring""#,
        ] {
            assert_eq!(lacks(&sized(sides, "")), None, "{ring}: {sides}");
        }
        let own = r#""prefill":"second","decode":"ring""#;
        let canary = r#","canary":{"profile":{"prefill":"second"},"percent":5}"#;
        let refused = Some(("bindings[0].profile.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(own, canary)), refused, "{ring}");
        let canary = r#","canary":{"profile":{"decode":"ring"},"percent":5}"#;
        let refused = Some(("bindings[0].canary.profile.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(plain, canary)), refused, "{ring}");
        let apart = |sides: &str| {
            format!(
                r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
                    "profile":{{{sides}}}}},
                   {{"plan":"pd-pair","profile":{{{plain}}},
                    "canary":{{"profile":{{"prefill":"second"}},"percent":5}}}}"#
            )
        };
        let prefill = r#""prefill":"ring","decode":"third""#;
        assert_eq!(lacks(&apart(prefill)), None, "{ring}: {prefill}");
        // Another binding's canary still allows this binding its own decode profile.
        assert_eq!(lacks(&apart(own)), None, "{ring}: {own}");
    }
}

#[test]
fn an_epd_bindings_sides_read_the_ring_beside_a_request_match() {
    const SIDE: &str = "a side of the epd plan whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request";
    let says = StageRegistry::builtin().following_first_decisions();
    let sized = |sides: &str, more: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"epd",
                "profile":{{{sides}}}{more}}},
               {{"plan":"epd","profile":{{{sides}}}}}"#
        )
    };
    for ring in ["prefix_hash", "consistent_hashing"] {
        let lacks = |bindings: &str| {
            let document = with_presets(bindings, &[("ring", ring)]);
            lacks_in(&document, &says)
        };
        for sides in [
            r#""encode":"first","prefill":"second","decode":"third""#,
            r#""encode":"ring","prefill":"second","decode":"third""#,
            r#""encode":"first","prefill":"ring","decode":"third""#,
            r#""encode":"first","prefill":"second","decode":"ring""#,
        ] {
            assert_eq!(lacks(&sized(sides, "")), None, "{ring}: {sides}");
        }
        let own = r#""encode":"first","prefill":"second","decode":"ring""#;
        let canary = r#","canary":{"profile":{"prefill":"second"},"percent":5}"#;
        let refused = Some(("bindings[0].profile.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(own, canary)), refused, "{ring}");
        let plain = r#""encode":"first","prefill":"second","decode":"third""#;
        assert_eq!(lacks(&sized(plain, canary)), None, "{ring}");
        for side in ["encode", "prefill", "decode"] {
            let canary = format!(r#","canary":{{"profile":{{"{side}":"ring"}},"percent":5}}"#);
            let path = format!("bindings[0].canary.profile.{side}");
            let refused = Some((path, SIDE));
            assert_eq!(lacks(&sized(plain, &canary)), refused, "{ring}: {side}");
        }
        let apart = format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"epd",
                "profile":{{{own}}}}},
               {{"plan":"epd","profile":{{{plain}}}{canary}}}"#
        );
        assert_eq!(lacks(&apart), None, "{ring}");
    }
}

/// Requests decided by a non-ring profile ignore the model's supplied head places.
#[test]
fn a_matched_model_is_stated_the_heads_of_its_one_ring_profile() {
    let sized = |model: &str, long: &str, rest: &str| {
        format!(
            r#"{{"match":{{"model":"{model}","prompt_tokens":{{"min":4096}}}},"profile":"{long}"}},
               {{"match":{{"model":"{model}"}},"profile":"{rest}"}}"#
        )
    };
    let bindings = [
        sized("ahead-*", "ring", "second"),
        sized("behind-*", "second", "ring"),
        sized("other-*", "first", "third"),
        r#"{"match":{"model":"*"},"profile":"ring"}"#.to_owned(),
    ];
    let document = with_presets(&bindings.join(","), &[("ring", "prefix_hash")]);
    let engine = document.validate().expect("the document validates");
    let depth = |model: &str| {
        let rule = engine.states_head_places(model, Phase::Single);
        rule.map(|rule| rule.depth)
    };
    for model in ["ahead-1", "behind-1", "other-1", "whole-1"] {
        assert!(!engine.states_key_place(model, Phase::Single), "{model}");
    }
    assert_eq!(depth("ahead-1"), Some(256));
    assert_eq!(depth("behind-1"), Some(256));
    assert_eq!(depth("other-1"), None);
    assert_eq!(depth("whole-1"), Some(256));
    let none = engine_of(&sized("ahead-*", "first", "second"));
    assert!(none.states_head_places("ahead-1", Phase::Single).is_none());
}

#[test]
fn a_matched_model_is_stated_the_key_place_of_its_one_ring_profile() {
    let sized = |model: &str, long: &str, rest: &str| {
        format!(
            r#"{{"match":{{"model":"{model}","prompt_tokens":{{"min":4096}}}},"profile":"{long}"}},
               {{"match":{{"model":"{model}"}},"profile":"{rest}"}}"#
        )
    };
    let bindings = [
        sized("ahead-*", "ring", "second"),
        sized("behind-*", "second", "ring"),
        sized("other-*", "first", "third"),
        r#"{"match":{"model":"*"},"profile":"ring"}"#.to_owned(),
    ];
    let document = with_presets(&bindings.join(","), &[("ring", "consistent_hashing")]);
    let engine = document.validate().expect("the document validates");
    for (model, keyed) in [
        ("ahead-1", true),
        ("behind-1", true),
        ("other-1", false),
        ("whole-1", true),
    ] {
        assert_eq!(
            engine.states_key_place(model, Phase::Single),
            keyed,
            "{model}"
        );
        let rule = engine.states_head_places(model, Phase::Single);
        assert!(rule.is_none(), "{model}");
    }
}

/// Prefill can place both sides, so it needs the decode ring's place when decode reads the ring.
#[test]
fn a_pairs_decode_ring_answers_for_its_own_models_prefill_ask() {
    let sized = |model: &str, sides: &str| {
        format!(
            r#"{{"match":{{"model":"{model}","prompt_tokens":{{"min":4096}}}},"plan":"pd-pair",
                "profile":{{{sides}}}}},
               {{"match":{{"model":"{model}"}},"plan":"pd-pair","profile":{{{sides}}}}}"#
        )
    };
    let bindings = [
        sized("decode-*", r#""prefill":"second","decode":"ring""#),
        sized("prefill-*", r#""prefill":"ring","decode":"third""#),
        sized("other-*", r#""prefill":"second","decode":"third""#),
    ];
    for ring in ["consistent_hashing", "prefix_hash"] {
        let document = with_presets(&bindings.join(","), &[("ring", ring)]);
        let engine = document.validate().expect("the document validates");
        let stated = |model: &str| {
            engine.states_key_place(model, Phase::Prefill)
                || engine.states_head_places(model, Phase::Prefill).is_some()
        };
        for (model, placed) in [
            ("decode-1", true),
            ("prefill-1", true),
            ("other-1", false),
            ("unnamed", false),
        ] {
            assert_eq!(stated(model), placed, "{ring}: {model}");
        }
    }
}

/// Only profiles placed by the lent ring escape block alignment. The shadow here uses its own ring.
#[test]
fn the_lent_ring_places_a_matched_models_one_ring_profile() {
    let lending = StageRegistry::builtin().lending_rings();
    let spec = |ahead: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"block_size":512}},
                "profiles":{{
                  "plain":{{"filter":["healthy"],"pick":"random"}},
                  "ring":{{"score":[{{"consistent-hash":{{"prefix_tokens":256}}}}],"pick":"best"}}}},
                "bindings":[
                  {{"match":{{"model":"m","prompt_tokens":{{"min":8}}}},{ahead}}},
                  {{"profile":"plain"}}]}}"#
        );
        serde_json::from_str(&text).expect("a well-formed document")
    };
    let held = |document: &PolicySpec, catalog: &StageRegistry| {
        let refusal = document.validate_in(catalog, &[]).err();
        refusal.map(|refusal| matches!(refusal, SpecError::BadField { .. }))
    };
    let live = spec(r#""profile":"ring""#);
    assert_eq!(held(&live, &lending), None);
    assert_eq!(held(&live, &StageRegistry::builtin()), Some(true));
    let shadow = spec(r#""profile":"plain","shadow":"ring""#);
    assert_eq!(held(&shadow, &lending), Some(true));
    assert_eq!(held(&shadow, &StageRegistry::builtin()), Some(true));
}
