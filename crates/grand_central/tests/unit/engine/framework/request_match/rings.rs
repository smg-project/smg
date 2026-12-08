//! Cases of a profile that reads a hash ring beside a request match: the
//! profiles one model's requests reach, a document of several hundred
//! models, a profile no request reaches, the sides of a pair and of an
//! `epd` binding, and what a matched model is stated of its ring profile.

use super::*;

/// What a second profile that reads a hash ring by another rule for one
/// model's requests is refused in, beside a match on the request.
const SECOND_RING_RULE: &str = concat!(
    "a second profile that reads a hash ring by a rule of its own for one model's ",
    "requests in a document that matches by a fact of the request"
);

/// Beside a match on the request, a host that lends its ring by a maker of
/// its own states a request the places of its model's first profile that
/// reads a ring. Under it the profiles one model's requests can be decided
/// or asked by read a hash ring alike: by a request's heads cut under one
/// rule, or by the routing key's own text. Two models may read two rules,
/// and one model's bindings may name two profiles of one rule. A second
/// profile of another rule for one model's requests is refused by its own
/// path, the later of the two in the names' order, in words of its own: a
/// binding's own profile, its shadow's, one a request may name, and a
/// side's of a pair or of an `epd` binding beside its other side's.
///
/// A host whose requests state the places of the profile that decides them
/// takes each of those but the last: one that lends no ring, as the stock
/// table, and one that says so, as the placing calls' sum. The two sides
/// of one binding stay refused there, the later side by its own path, in
/// words that name the plan: one request has one list.
///
/// A canary's profile of another rule is refused by the canary's own
/// path, as it was, over each catalog of this case: the stock table, the
/// lender with a maker of its own, and the placing calls' sum. A catalog
/// of frames is none of them: it refuses a canary's own ring place ahead
/// of this, beside a match or not. So is a side's shadow that reads the
/// ring, by its own path under the shadow: its note stands ahead of what
/// a lender says of a second rule.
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
    // The stock table lends no ring: its requests are stated no place, and
    // each ring stage places by its own ring. A lender with a maker of its
    // own states a request its model's first ring profile's places.
    let stock = StageRegistry::builtin();
    let lender = StageRegistry::builtin().lending_rings();
    let over = |catalog: &StageRegistry, bindings: &str, profiles: &[(&str, &str)]| {
        lacks_in(&with_presets(bindings, profiles), catalog)
    };
    let lacks = |bindings: &str, profiles: &[(&str, &str)]| over(&stock, bindings, profiles);
    let lent = |bindings: &str, profiles: &[(&str, &str)]| over(&lender, bindings, profiles);
    let refused = |name: &str| Some((format!("profiles.{name}"), SECOND_RING_RULE));
    // Two models, a ring profile each: of one rule, and of two.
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
    // One model, two bindings told apart by the prompt's size: one rule
    // of heads or the key's text for both stands under either host. Of two
    // rules the lender refuses the later name, and a host that states a
    // request its own profile's places takes both.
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
    // A binding's shadow reads the place its live profile states. One of
    // another rule is refused by the lender, and stands where no place is
    // stated for it.
    let shadowed = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring",
          "shadow":"zone"},
        {"match":{"model":"m"},"profile":"first"}"#;
    assert_eq!(lacks(shadowed, &[("ring", heads), ("zone", heads)]), None);
    let other = [("ring", heads), ("zone", key)];
    assert_eq!(lent(shadowed, &other), refused("zone"));
    assert_eq!(lacks(shadowed, &other), None);
    // A request may name any profile: every one counts for its model. A
    // build without the engine over worker lists has no catalog that
    // hands names, and none that says the placing calls' sum.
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
        // A lender whose requests the placing calls make says their sum:
        // each request is stated the places of the profile that decides
        // it, and two rules stand on two bindings.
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
    // A canary's profile of the binding's own rule stands. One of another
    // rule is refused by the canary's own path, in the canary's words,
    // over each catalog here: the stock table, which is asked nothing of
    // two rules, the lender with a maker of its own, and the placing
    // calls' sum. A catalog of frames is none of these: it refuses a
    // canary's own ring place ahead of this, beside a match or not.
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
    // And so is one that cuts a prompt at another depth.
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
    // A pair's two sides, and two of an `epd` binding's three, may each
    // name one where the binding names no canary: of one rule they stand.
    // Of two, a host that states a request its own profile's places
    // refuses the later side by its own path, in the plan's words, and a
    // lender with a maker of its own refuses the later name.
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
                "profiles":{{{sides}}}}},
               {{"plan":"{plan}","profiles":{{{sides}}}}}"#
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
        let side = Some(("bindings[0].profiles.prefill".to_owned(), words));
        let two = [("ring", heads), ("zone", key)];
        assert_eq!(lacks(&says, &two), side, "{bindings}");
        assert_eq!(lacks(&lends, &two), refused("zone"), "{bindings}");
        let apart = deep(with_presets(bindings, &[("ring", heads)]), "zone");
        assert_eq!(lacks_in(&apart, &says), side, "{bindings}");
        assert_eq!(lacks_in(&apart, &lends), refused("zone"), "{bindings}");
    }
    // Two sides that name ONE profile read the ring by one rule, whatever
    // the profile's word. A profile of two depths states no one list, and
    // each of its stages places by its own ring on either side: neither
    // side is refused, under either host.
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
    // A side's shadow that reads the ring is refused by its own path under
    // the shadow, beside a ring profile that the binding's own side names:
    // of one rule or of two, under either host. Its note stands ahead of
    // what the lender says of a second rule.
    const SHADOWED: &str = concat!(
        "a pair's side whose shadow reads a hash ring in a document that matches by a ",
        "fact of the request"
    );
    let own = r#""prefill":"ring","decode":"second""#;
    let shadowed = format!(
        r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
            "profiles":{{{own}}},"shadow":{{"decode":"zone"}}}},
           {{"plan":"pd-pair","profiles":{{{own}}}}}"#
    );
    let path = Some(("bindings[0].shadow.decode".to_owned(), SHADOWED));
    for host in [&says, &lends] {
        for zone in [heads, key] {
            let document = with_presets(&shadowed, &[("ring", heads), ("zone", zone)]);
            assert_eq!(lacks_in(&document, host), path, "{zone}");
        }
    }
}

/// A document of several hundred models, each under a profile of its own
/// that reads a hash ring, two rules by turns, is taken beside a match on
/// the request: no two of its bindings share a request. Where two bindings
/// of two rules name one model, a lender with a maker of its own refuses
/// the later of their two names. Of two such pairs it is the name that
/// stands first, whichever pair the bindings' order meets first. The stock
/// table, which lends no ring, takes each of those documents: the walk
/// runs there too, for the word the engine is told. The check asks two
/// bindings at a time. One that asked every two profiles over every two
/// bindings would not come back from a document of this size.
#[test]
fn several_hundred_models_read_a_ring_by_a_profile_each_beside_a_request_match() {
    const MODELS: usize = 512;
    // The document's three profiles, and a profile each for the models:
    // `ring-000` onward, cut at 256 and at 512 tokens by turns.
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
    // A model's sized requests, and the rest of a model's.
    let sized = |model: usize, profile: usize| {
        format!(
            r#"{{"match":{{"model":"m-{model:03}","prompt_tokens":{{"min":1}}}},
                "profile":"ring-{profile:03}"}}"#
        )
    };
    let rest = |model: usize, profile: usize| {
        format!(r#"{{"match":{{"model":"m-{model:03}"}},"profile":"ring-{profile:03}"}}"#)
    };
    // Each model under a profile of its own: the bindings' order runs
    // against the names'.
    let apart: Vec<String> = (0..MODELS).map(|at| sized(at, MODELS - 1 - at)).collect();
    assert_eq!(lacks(&apart), None);
    assert_eq!(stated(&apart), None);
    // The first two bindings name one model: the later of their names.
    let mut first = apart.clone();
    first[1] = rest(0, MODELS - 2);
    assert_eq!(lacks(&first), refused("ring-511"));
    assert_eq!(stated(&first), None);
    // So do the last two.
    let mut last = apart;
    last[MODELS - 1] = rest(MODELS - 2, 0);
    assert_eq!(lacks(&last), refused("ring-001"));
    // Both pairs: the name that stands first, of the pair met last.
    last[1] = rest(0, MODELS - 2);
    assert_eq!(lacks(&last), refused("ring-001"));
    assert_eq!(stated(&last), None);
}

/// A second profile that reads a hash ring and that no request can be
/// decided or asked by stays refused beside a match on the request, by its
/// own path and in the words it always was: no binding names it, and no
/// binding lets a request name its profile. So is a profile behind such a
/// one in the names' order. The profile's ring places by a request's heads
/// (`consistent-hash` with `prefix_tokens`), or by the routing key's own
/// text, and each form is refused beside each. One profile that reads a
/// ring stands beside one that reads who holds a prompt. A document that
/// states no request field takes every one of them.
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
    // A second by heads, bound or not, in the names' order.
    let second = Some(("profiles.zone".to_owned(), SECOND));
    assert_eq!(lacks(sized, &[by_heads, ("zone", "prefix_hash")]), second);
    assert_eq!(lacks(&bound, &[by_heads, ("zone", "prefix_hash")]), second);
    // One that places by the routing key's text is the one too, bound or
    // not: over the stock catalog, over one that keys a request by the
    // request's own binding, and over one that lends its ring.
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
    // Beside the one by heads it is the second, behind it and ahead of
    // it, and so is a second of its own form.
    let second_at = |name: &str| Some((format!("profiles.{name}"), SECOND));
    let behind = [by_heads, ("zone", "consistent_hashing")];
    assert_eq!(lacks(&bound, &behind), second_at("zone"));
    let ahead = [("key", "consistent_hashing"), by_heads];
    assert_eq!(lacks(&bound, &ahead), second_at("ring"));
    let twice = [by_key, ("zone", "consistent_hashing")];
    assert_eq!(lacks(&bound, &twice), second_at("zone"));
    // A shadow's profile counts: the one may be a binding's shadow, and a
    // second beside it is refused.
    let shadowed = format!(r#"{},"shadow":"ring"}}"#, &sized[..sized.len() - 1]);
    assert_eq!(lacks(&shadowed, &[by_heads]), None);
    assert_eq!(
        lacks(&shadowed, &[by_heads, ("zone", "prefix_hash")]),
        second
    );
    // Beside a profile that reads who holds a prompt.
    assert_eq!(lacks(&bound, &[by_heads, ("aware", "cache_aware")]), None);
    // A document that states no request field.
    let every = [
        by_heads,
        ("zone", "prefix_hash"),
        ("key", "consistent_hashing"),
    ];
    assert_eq!(lacks(r#"{"profile":"first"}"#, &every), None);
}

/// A pair's side may name the profile that reads a hash ring beside a
/// match on the request, where its binding names no canary: the prefill
/// side, the decode side or both, whichever way the ring places. What
/// answers for a model's place on a lent ring names that profile on a
/// side too. Beside a canary the side stands refused, by the side's own
/// path: the binding's own side, and its canary's. The catalog is one that
/// takes a pair's canary beside such a match, so the canary's side is
/// refused where the canary itself stands. The rule is the binding's own:
/// beside another binding's canary a binding that names none reads the
/// ring on its prefill side, and on its decode side too: beside a canary
/// the bindings one model's requests can take may name a decode profile
/// each.
#[test]
fn a_pairs_side_reads_the_ring_beside_a_request_match_where_no_canary_is_named() {
    const SIDE: &str = "a pair's side whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request";
    let says = StageRegistry::builtin().following_first_decisions();
    let sized = |sides: &str, more: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
                "profiles":{{{sides}}}{more}}},
               {{"plan":"pd-pair","profiles":{{{sides}}}}}"#
        )
    };
    for ring in ["prefix_hash", "consistent_hashing"] {
        let lacks = |bindings: &str| {
            let document = with_presets(bindings, &[("ring", ring)]);
            lacks_in(&document, &says)
        };
        // The binding's own sides: neither, each, and both.
        let plain = r#""prefill":"second","decode":"third""#;
        for sides in [
            plain,
            r#""prefill":"ring","decode":"third""#,
            r#""prefill":"second","decode":"ring""#,
            r#""prefill":"ring","decode":"ring""#,
        ] {
            assert_eq!(lacks(&sized(sides, "")), None, "{ring}: {sides}");
        }
        // Beside a canary: the binding's own side.
        let own = r#""prefill":"second","decode":"ring""#;
        let canary = r#","canary":{"profiles":{"prefill":"second"},"percent":5}"#;
        let refused = Some(("bindings[0].profiles.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(own, canary)), refused, "{ring}");
        // And its canary's side, where the canary itself stands.
        let canary = r#","canary":{"profiles":{"decode":"ring"},"percent":5}"#;
        let refused = Some(("bindings[0].canary.profiles.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(plain, canary)), refused, "{ring}");
        // Beside another binding's canary: the prefill side of a binding
        // that names none.
        let apart = |sides: &str| {
            format!(
                r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
                    "profiles":{{{sides}}}}},
                   {{"plan":"pd-pair","profiles":{{{plain}}},
                    "canary":{{"profiles":{{"prefill":"second"}},"percent":5}}}}"#
            )
        };
        let prefill = r#""prefill":"ring","decode":"third""#;
        assert_eq!(lacks(&apart(prefill)), None, "{ring}: {prefill}");
        // Its decode side too: it differs from the decode profile of the
        // canary's binding, and a decode profile each stands beside a
        // canary.
        assert_eq!(lacks(&apart(own)), None, "{ring}: {own}");
    }
}

/// A side of an `epd` binding may name that profile beside a match on the
/// request too: the encode side, the prefill's and the decode's, whichever
/// way the ring places. Beside a canary the side stands refused by its
/// own path, in words that name the plan: the binding's own side, and its
/// canary's on each of the three sides. The catalog is one that takes an
/// `epd` binding's canary beside such a match, so the canary's side is
/// refused where the canary itself stands. Beside another binding's
/// canary a binding that names none reads the ring on a side.
#[test]
fn an_epd_bindings_sides_read_the_ring_beside_a_request_match() {
    const SIDE: &str = "a side of the epd plan whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request";
    let says = StageRegistry::builtin().following_first_decisions();
    let sized = |sides: &str, more: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"epd",
                "profiles":{{{sides}}}{more}}},
               {{"plan":"epd","profiles":{{{sides}}}}}"#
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
        // Beside a canary: the binding's own side.
        let own = r#""encode":"first","prefill":"second","decode":"ring""#;
        let canary = r#","canary":{"profiles":{"prefill":"second"},"percent":5}"#;
        let refused = Some(("bindings[0].profiles.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(own, canary)), refused, "{ring}");
        // And its canary's side, where the canary itself stands.
        let plain = r#""encode":"first","prefill":"second","decode":"third""#;
        assert_eq!(lacks(&sized(plain, canary)), None, "{ring}");
        for side in ["encode", "prefill", "decode"] {
            let canary = format!(r#","canary":{{"profiles":{{"{side}":"ring"}},"percent":5}}"#);
            let path = format!("bindings[0].canary.profiles.{side}");
            let refused = Some((path, SIDE));
            assert_eq!(lacks(&sized(plain, &canary)), refused, "{ring}: {side}");
        }
        // Beside another binding's canary: a side of a binding that names
        // none.
        let apart = format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"epd",
                "profiles":{{{own}}}}},
               {{"plan":"epd","profiles":{{{plain}}}{canary}}}"#
        );
        assert_eq!(lacks(&apart), None, "{ring}");
    }
}

/// What answers for a matched model's place on a lent ring is the model's
/// own: the rule of the first profile that reads a ring among the bindings
/// its requests can take, whichever of them names it and whichever takes
/// a request. So a host states every request of the model its heads'
/// places, and a request another profile decides reads none. A matched
/// model none of whose bindings reads the ring is stated none, and so is
/// every matched model of a document that holds no such profile. The word
/// of the routing key's own place is false for them all. A model one
/// binding takes whole keeps its lookup.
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
    // A document that holds no profile that reads a ring.
    let none = engine_of(&sized("ahead-*", "first", "second"));
    assert!(none.states_head_places("ahead-1", Phase::Single).is_none());
}

/// A profile that reads a ring beside a request match may place by the
/// routing key's own text. Then the model's answer is the word of the
/// key's place: a host states every request of the model where its key
/// stands on the lent ring, whichever binding names the profile and
/// whichever takes a request, and no head's place. A matched model none of
/// whose bindings reads the ring is stated neither.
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

/// A pair asked at its prefill is placed by its decode profile too: what
/// answers for a matched model's place on a lent ring names the decode
/// profile of a pair whose decode side reads the ring. Each binding's word
/// of the document's build says so of its own pair. So under one document
/// a model whose pairs read the ring on their decode side is stated its
/// place at the prefill ask, and so is a model whose pairs read it on
/// their prefill side. A third matched model, none of whose bindings
/// reads a ring, is stated none, and neither is a model no binding names.
/// Whichever way the ring places.
#[test]
fn a_pairs_decode_ring_answers_for_its_own_models_prefill_ask() {
    let sized = |model: &str, sides: &str| {
        format!(
            r#"{{"match":{{"model":"{model}","prompt_tokens":{{"min":4096}}}},"plan":"pd-pair",
                "profiles":{{{sides}}}}},
               {{"match":{{"model":"{model}"}},"plan":"pd-pair","profiles":{{{sides}}}}}"#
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

/// Over the catalog of a host that lends its ring, the one profile that
/// reads a ring beside a request match is held to no block of the view,
/// as under one binding: what makes a request states its heads' places for
/// every request of the model. The stock catalog holds its depth to the
/// blocks. Named as a shadow there, the profile is held to them over
/// either catalog, as a shadow is under one binding.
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
