//! With request matching and one holder table per model, the first reachable holder profile
//! sets the cap and warm-up rule. Other reachable readers for that model must agree on rows.
//! A host that reads by profile can use separate sets. The first uses the model's table,
//! and equivalent profiles share a set. A request names its deciding profile's set or zero
//! if that profile reads no holders.

use super::*;

#[test]
fn profiles_that_read_rows_of_their_own_are_told_their_sets() {
    let sized = |least: u32, profile: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":{least}}}}},"profile":"{profile}"}}"#
        )
    };
    let bindings = [
        sized(9, "held"),
        sized(5, "apart"),
        sized(3, "twin"),
        sized(1, "unruled"),
        r#"{"match":{"model":"m"},"profile":"first"}"#.to_owned(),
    ];
    let mut spec = document(&bindings.join(","));
    let mut apart = aware();
    apart.filter.truncate(1);
    let mut unruled = aware();
    unruled.score.remove(0);
    for (name, profile) in [
        ("held", aware()),
        ("apart", apart.clone()),
        ("twin", apart),
        ("unruled", unruled),
    ] {
        spec.profiles.insert(name.to_owned(), profile);
    }
    let by_profile = StageRegistry::builtin().reading_holders_by_profile();
    let engine = spec.validate_in(&by_profile, &[]).expect("taken");
    let rows = |tokens: u32| {
        engine.names_holders(&RequestFacts {
            model: "m",
            prompt_tokens: tokens,
            ..RequestFacts::default()
        })
    };
    assert_eq!(
        [rows(9), rows(5), rows(3), rows(1), rows(0)],
        [1, 2, 2, 3, 0]
    );
}

/// Only bindings reachable for a common model count. Specs without request fields skip this check.
#[test]
fn a_matched_models_profiles_that_read_the_holders_are_named_alike() {
    const SECOND: &str = "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
    // The last scorer reads no holders. Removing the first drops the warm-up rule but keeps the
    // filters. `apart` changes the row test instead.
    let with = |bindings: &str| {
        let mut document = document(bindings);
        let mut alike = aware();
        assert!(alike.score.pop().is_some());
        let mut apart = aware();
        assert!(apart.filter.len() > 1);
        apart.filter.truncate(1);
        let mut unruled = aware();
        unruled.score.remove(0);
        for (name, profile) in [
            ("held", aware()),
            ("alike", alike),
            ("apart", apart),
            ("unruled", unruled),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate().map(|_| ())
    };
    let refused = |at: usize, field: &str| {
        Err(SpecError::NotInBuild {
            path: format!("bindings[{at}].{field}"),
            what: SECOND,
        })
    };
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"held"}"#;
    let then = |later: &str| with(&format!("{sized},{later}"));

    assert_eq!(with(sized), Ok(()));
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"first"}"#), Ok(()));
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"alike"}"#), Ok(()));
    for (later, field) in [
        (r#"{"match":{"model":"m"},"profile":"apart"}"#, "profile"),
        (r#"{"match":{"model":"m"},"profile":"unruled"}"#, "profile"),
        (r#"{"match":{"model":"*"},"profile":"apart"}"#, "profile"),
        (
            r#"{"match":{"model":"m","prompt_tokens":{"min":9}},"profile":"apart"}"#,
            "profile",
        ),
    ] {
        assert_eq!(then(later), refused(1, field), "{later}");
    }
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"held"}"#), Ok(()));
    // A model-only binding that covers all shared models blocks later matches for those models.
    let of_m = r#"{"match":{"model":"m"},"profile":"apart"}"#;
    let of_any = r#"{"match":{"model":"*"},"profile":"apart"}"#;
    for (between, later) in [
        (r#"{"match":{"model":"m"},"profile":"first"}"#, of_m),
        (r#"{"match":{"model":"*"},"profile":"first"}"#, of_m),
        (r#"{"match":{"model":"m"},"profile":"first"}"#, of_any),
    ] {
        let taken = then(&format!("{between},{later}"));
        assert_eq!(taken, Ok(()), "{between},{later}");
    }
    // A pattern that leaves shared models open still reaches the later binding.
    let between = r#"{"match":{"model":"m-*"},"profile":"first"}"#;
    let shared = then(&format!("{between},{of_any}"));
    assert_eq!(shared, refused(2, "profile"), "{between}");
    // The holder mismatch takes precedence over the pair's overload mismatch here. Different
    // decode profiles alone are allowed.
    let pairs = concat!(
        r#"{"match":{"model":"p","prompt_tokens":{"min":9}},"plan":"pd-pair","#,
        r#""profile":{"prefill":"second","decode":"third"}},"#,
        r#"{"match":{"model":"p"},"plan":"pd-pair","#,
        r#""profile":{"prefill":"second","decode":"first"},"#,
        r#""overload":{"shed_when_all_vetoed":true}}"#
    );
    assert_eq!(then(&format!("{of_m},{pairs}")), refused(1, "profile"));
    let alone = with(pairs);
    assert!(
        matches!(alone, Err(SpecError::NotAlikeInBuild { other: 0, .. })),
        "{alone:?}"
    );
    for later in [
        r#"{"match":{"model":"n"},"profile":"apart"}"#,
        r#"{"match":{"model":"n-*"},"profile":"apart"}"#,
    ] {
        assert_eq!(then(later), Ok(()), "{later}");
    }
    let unasked = concat!(
        r#"{"match":{"model":"m"},"profile":"held"},"#,
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"apart"}"#
    );
    assert_eq!(with(unasked), Ok(()));
    let plain = concat!(
        r#"{"match":{"model":"m"},"profile":"held"},"#,
        r#"{"match":{"model":"m"},"profile":"apart"}"#
    );
    assert_eq!(with(plain), Ok(()));

    // Even uncapped profiles must agree on the row test because a host may apply it at any cap.
    let whole = |filters: &str, scorers: &str| -> ProfileSpec {
        let text = format!(r#"{{"filter":[{filters}],"score":[{scorers}],"pick":"best"}}"#);
        serde_json::from_str(&text).expect("a profile")
    };
    let both = r#""healthy","not-tried""#;
    let timed = |ms: u32| format!(r#"{{"prefix-affinity":{{"accounting_ttl_ms":{ms}}}}}"#);
    let uncapped = |first: &str, later: &str| {
        let sized = format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"profile":"{first}"}}"#
        );
        let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
        let mut document = document(&format!("{sized},{later}"));
        for (name, profile) in [
            ("whole", whole(both, r#""prefix-affinity""#)),
            (
                "whole-too",
                whole(both, r#""prefix-affinity","least-load""#),
            ),
            ("narrow", whole(r#""healthy""#, r#""prefix-affinity""#)),
            ("timed", whole(both, &timed(200))),
            (
                "timed-too",
                whole(both, &format!(r#"{},"least-load""#, timed(200))),
            ),
            ("timed-longer", whole(both, &timed(300))),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate()
    };
    let engine = uncapped("whole", "whole-too").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    assert_eq!(
        uncapped("whole", "narrow").map(|_| ()),
        refused(1, "profile")
    );
    // Validation must use the same accounting time for each profile as the engine does.
    assert_eq!(uncapped("timed", "timed-too").map(|_| ()), Ok(()));
    assert_eq!(
        uncapped("timed", "timed-longer").map(|_| ()),
        refused(1, "profile")
    );

    // Sample size, holder source, warm-up rules and stages or gates that read all rows matter.
    // Weights, match threshold, spill gate, slice share and other row-wise scorers do not.
    let drawn = |slice: &str, prefix: &str, gate: &str, last: &str, sample: u32| {
        let score = format!(
            r#"{{"warmup-slice":{{{slice}}}}},{{"prefix-affinity":{{{prefix}}}}},{{"kv-pressure":{{{gate}}}}},"{last}""#
        );
        let pick = format!(r#"{{"best":{{"sample":{sample}}}}}"#);
        let text = format!(r#"{{"filter":[{both}],"score":[{score}],"pick":{pick}}}"#);
        serde_json::from_str::<ProfileSpec>(&text).expect("a profile")
    };
    let sampled = |first: &str, later: &str| {
        let sized = format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"profile":"{first}"}}"#
        );
        let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
        let mut document = document(&format!("{sized},{later}"));
        let slice = r#""weight":2.0,"share":0.5,"divert_every":4,"miss_share":0.2"#;
        let prefix = concat!(
            r#""weight":3.0,"threshold":0.5,"#,
            r#""spill":{"abs":8,"rel":2.0,"prefix_margin_tokens":64}"#
        );
        for (name, profile) in [
            ("drawn", drawn("", "", "", "least-load", 16)),
            ("weighed", drawn(slice, prefix, "", "least-requests", 16)),
            (
                "tempered",
                drawn("", r#""temperature":0.5"#, "", "least-load", 16),
            ),
            ("decayed", drawn("", r#""decay":0.5"#, "", "least-load", 16)),
            ("narrower", drawn("", "", "", "least-load", 8)),
            (
                "indexed",
                drawn("", r#""source":"index""#, "", "least-load", 16),
            ),
            ("younger", drawn(r#""secs":30"#, "", "", "least-load", 16)),
            ("gated", drawn("", "", r#""spread":0.5"#, "least-load", 16)),
            (
                "timed-plain",
                drawn("", r#""accounting_ttl_ms":200"#, "", "least-load", 16),
            ),
            (
                "timed-tempered",
                drawn(
                    "",
                    r#""accounting_ttl_ms":200,"temperature":0.5"#,
                    "",
                    "least-load",
                    16,
                ),
            ),
            (
                "indexed-timed",
                drawn(
                    "",
                    r#""source":"index","accounting_ttl_ms":200"#,
                    "",
                    "least-load",
                    16,
                ),
            ),
            (
                "indexed-timed-tempered",
                drawn(
                    "",
                    r#""source":"index","accounting_ttl_ms":200,"temperature":0.5"#,
                    "",
                    "least-load",
                    16,
                ),
            ),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate()
    };
    let engine = sampled("drawn", "weighed").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 16);
    // Here temperature and decay each require every holder.
    let engine = sampled("tempered", "decayed").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    // Here the accounting time already requires every holder, regardless of temperature.
    let engine = sampled("timed-plain", "timed-tempered").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    // With the index as source here, accounting time has no effect on the sample.
    // Temperature still requires every holder.
    let engine = sampled("indexed", "indexed-timed").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 16);
    assert_eq!(
        sampled("indexed-timed", "indexed-timed-tempered").map(|_| ()),
        refused(1, "profile")
    );
    for later in [
        "tempered", "decayed", "narrower", "indexed", "younger", "gated",
    ] {
        let apart = sampled("drawn", later).map(|_| ());
        assert_eq!(apart, refused(1, "profile"), "{later}");
    }

    // Validation cannot assume two profiles with custom rules reject the same rows, even if
    // the rules look identical. Reusing the same profile avoids that ambiguity.
    let ruled = |later: &str| {
        let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ruled"}"#;
        let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
        let mut document = document(&format!("{sized},{later}"));
        let rule = r#"{"has-room":{"used":{"candidate.in_flight":1},"capacity_per_worker":8}}"#;
        let mut ruled = aware();
        ruled
            .filter
            .push(serde_json::from_str(rule).expect("a rule"));
        for name in ["ruled", "ruled-too"] {
            document.profiles.insert(name.to_owned(), ruled.clone());
        }
        document.validate().map(|_| ())
    };
    assert_eq!(ruled("ruled"), Ok(()));
    assert_eq!(ruled("ruled-too"), refused(1, "profile"));

    // Request fields preclude the key mark in a spec, so compare it directly. Both profiles
    // must agree on the mark and accounting time.
    let built = {
        let later = r#"{"match":{"model":"m"},"profile":"alike"}"#;
        let mut document = document(&format!("{sized},{later}"));
        let mut alike = aware();
        assert!(alike.score.pop().is_some());
        document.profiles.insert("held".to_owned(), aware());
        document.profiles.insert("alike".to_owned(), alike);
        document.validate().expect("the document validates")
    };
    let named = |name: &str, within: u32, keyed: bool| {
        let mut profiles = built.profiles().iter();
        let profile = profiles.find(|profile| profile.name == name);
        HoldersNamed::of(profile.expect("a profile of the document"), within, keyed)
    };
    let held = |within: u32, keyed: bool| named("held", within, keyed);
    assert!(held(0, false).alike(&named("alike", 0, false)));
    assert!(
        !held(0, true).alike(&named("alike", 0, false)),
        "one marked"
    );
    assert!(held(0, true).alike(&named("alike", 0, true)), "both marked");
    assert!(
        !held(9, false).alike(&named("alike", 0, false)),
        "one timed"
    );
}

/// Check a canary against its own binding. It must read the same holder rows or none to pass.
#[test]
fn a_canary_that_reads_the_holders_stands_beside_a_second_binding_named_alike() {
    let with = |canary: &str| {
        let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"held""#;
        let canary = format!(r#""canary":{{"profile":"{canary}","percent":5}}"#);
        let rest = r#"{"match":{"model":"m"},"profile":"alike"}"#;
        let mut document = document(&format!("{sized},{canary}}},{rest}"));
        let mut alike = aware();
        assert!(alike.score.pop().is_some());
        let mut apart = aware();
        apart.filter.truncate(1);
        for (name, profile) in [
            ("held", aware()),
            ("alike", alike.clone()),
            ("zz-alike", alike),
            ("apart", apart),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate()
    };
    let engine = with("zz-alike").expect("the document validates");
    let mut alone = document(r#"{"match":{"model":"*"},"profile":"held"}"#);
    alone.profiles.insert("held".to_owned(), aware());
    let alone = alone.validate().expect("the document validates");
    let cap = alone.affinity_rows_cap("m", Phase::Single);
    assert_ne!(cap, 0);
    assert!(engine.binding("m", Phase::Single).is_none());
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), cap);
    assert_eq!(
        engine.warm_up_rule_for("m", Phase::Single),
        alone.warm_up_rule_for("m", Phase::Single)
    );
    assert_eq!(
        with("apart").err(),
        Some(SpecError::NotInBuild {
            path: "bindings[0].canary.profile".to_owned(),
            what:
                "a canary profile that reads affinity rows another way than its binding's profile (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)",
        })
    );
}

#[test]
fn the_holders_of_a_matched_model_are_asked_of_its_one_profile_that_reads_them() {
    let bound = |bindings: &str| {
        let mut document = document(bindings);
        document.profiles.insert("held".to_owned(), aware());
        document.validate().expect("the document validates")
    };
    let engine = bound(
        r#"{"match":{"model":"chat-*","prompt_tokens":{"max":99}},"profile":"second"},
           {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},"profile":"held"},
           {"match":{"model":"chat-*"},"profile":"second"},
           {"match":{"model":"embed-*","prompt_tokens":{"min":1}},"profile":"second"},
           {"match":{"model":"*"},"profile":"held"}"#,
    );
    let alone = bound(r#"{"match":{"model":"*"},"profile":"held"}"#);
    let (cap, rule) = (
        alone.affinity_rows_cap("m", Phase::Single),
        alone.warm_up_rule_for("m", Phase::Single),
    );
    assert_ne!(cap, 0);

    assert!(engine.binding("chat-1", Phase::Single).is_none());
    assert_eq!(engine.affinity_rows_cap("chat-1", Phase::Single), cap);
    assert_eq!(engine.warm_up_rule_for("chat-1", Phase::Single), rule);
    assert!(engine.needs_for("chat-1", Phase::Single).affinity);
    assert_eq!(engine.affinity_rows_cap("other", Phase::Single), cap);
    // The unconditional `embed-*` binding hides the final holder profile.
    let embed = bound(
        r#"{"match":{"model":"embed-*","prompt_tokens":{"min":1}},"profile":"second"},
           {"match":{"model":"embed-*"},"profile":"third"},
           {"match":{"model":"*"},"profile":"held"}"#,
    );
    assert_eq!(embed.affinity_rows_cap("embed-1", Phase::Single), 0);
    assert_eq!(embed.warm_up_rule_for("embed-1", Phase::Single), None);
    assert!(!embed.needs_for("embed-1", Phase::Single).affinity);
    assert!(embed.needs_for_phase(Phase::Single).affinity);

    let named = |engine: &Engine, model: &'static str, tokens: u32| {
        engine.names_holders(&RequestFacts {
            model,
            prompt_tokens: tokens,
            ..RequestFacts::default()
        }) != 0
    };
    for (model, tokens, holders) in [
        ("chat-1", 4096, true),
        ("chat-1", 4095, false),
        ("chat-1", 99, false),
        ("chat-1", 0, false),
        ("embed-1", 4096, false),
        // The size zero falls past the binding that asks one token.
        ("embed-1", 0, true),
        ("other", 0, true),
    ] {
        assert_eq!(named(&engine, model, tokens), holders, "{model} {tokens}");
    }
    assert!(!named(&embed, "embed-1", 4096) && !named(&embed, "embed-1", 0));
    assert!(named(&embed, "other", 0));

    // Ask per request when the first binding tests request facts and a reachable binding
    // reads holders. If the first takes the whole model, the list's table suffices.
    let by_request = |engine: &Engine, model| engine.names_by_request(model, Phase::Single);
    assert!(by_request(&engine, "chat-1") && by_request(&engine, "embed-1"));
    assert!(!by_request(&engine, "other") && !by_request(&embed, "embed-1"));
    // A list keeps that word of such a model in its shadow word's place.
    #[cfg(feature = "in-process")]
    {
        let word = |engine: &Engine, model| {
            engine.list_word_at(
                engine.binding_position(model, Phase::Single),
                model,
                Phase::Single,
            )
        };
        assert_eq!(word(&engine, "chat-1"), Some(Engine::BY_REQUEST));
        assert_eq!(word(&engine, "embed-1"), Some(Engine::BY_REQUEST));
        assert_eq!(word(&engine, "other"), None);
        assert_eq!(word(&embed, "embed-1"), None);
    }

    let plain = bound(
        r#"{"match":{"model":"chat-*"},"profile":"held"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert!(!by_request(&plain, "chat-1") && !by_request(&plain, "embed-1"));
    assert!(named(&plain, "chat-1", 0) && !named(&plain, "embed-1", 0));
    assert!(!named(&engine_of(BY_SIZE), "chat-1", 4096));
    assert!(!named(
        &bound(r#"{"match":{"model":"*"},"profile":"third"}"#),
        "m",
        0
    ));
}

fn two_by_sessions(first: &str, later: &str) -> PolicySpec {
    let sized =
        format!(r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"profile":"{first}"}}"#);
    let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
    by_sessions(&format!("{sized},{later}"))
}

/// Under `best`, `fewest-sessions` and `least-requests` score row by row and preserve the sample.
/// `tempered` needs every holder despite its sample.
fn by_sessions(bindings: &str) -> PolicySpec {
    let profile = |prefix: &str, last: &str, pick: &str| -> ProfileSpec {
        let text = format!(
            r#"{{"filter":["healthy","not-tried"],"score":[{{"prefix-affinity":{{{prefix}}}}},"{last}"],"pick":{pick}}}"#
        );
        serde_json::from_str(&text).expect("a profile")
    };
    let sample = |rows: u32| format!(r#"{{"best":{{"sample":{rows}}}}}"#);
    let plain = r#""weight":4"#;
    let mut document = document(bindings);
    for (name, profile) in [
        ("sampled", profile(plain, "fewest-sessions", &sample(16))),
        (
            "sampled-too",
            profile(plain, "fewest-sessions", &sample(16)),
        ),
        ("counted", profile(plain, "least-requests", &sample(16))),
        ("narrower", profile(plain, "fewest-sessions", &sample(8))),
        ("whole", profile(plain, "fewest-sessions", r#""best""#)),
        (
            "tempered",
            profile(
                r#""weight":4,"temperature":0.5"#,
                "fewest-sessions",
                &sample(16),
            ),
        ),
    ] {
        document.profiles.insert(name.to_owned(), profile);
    }
    document
}

#[test]
fn a_sample_parts_two_bindings_that_score_by_fewest_sessions() {
    const SECOND: &str = "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
    let one_table = |first: &str, later: &str| two_by_sessions(first, later).validate();
    for later in ["sampled-too", "counted"] {
        let engine = one_table("sampled", later).expect("the document validates");
        assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 16, "{later}");
    }
    let engine = one_table("tempered", "whole").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);

    let by_profile = StageRegistry::builtin().reading_holders_by_profile();
    for (first, later) in [
        ("sampled", "narrower"),
        ("sampled", "whole"),
        ("whole", "sampled"),
        ("sampled", "tempered"),
    ] {
        let refused = Err(SpecError::NotInBuild {
            path: "bindings[1].profile".to_owned(),
            what: SECOND,
        });
        assert_eq!(
            one_table(first, later).map(|_| ()),
            refused,
            "{first} then {later}"
        );
        let apart = two_by_sessions(first, later).validate_in(&by_profile, &[]);
        let engine = apart.expect("a host that reads holders by the profile takes both");
        let set = |tokens: u32| {
            engine.names_holders(&RequestFacts {
                model: "m",
                prompt_tokens: tokens,
                ..RequestFacts::default()
            })
        };
        assert_eq!([set(1), set(0)], [1, 2], "{first} then {later}");
    }
}

/// A shadow needing its own rows is accepted here but counted as skipped. No caller supplies them.
#[test]
fn a_sample_parts_a_canary_and_a_shadow_that_score_by_fewest_sessions() {
    use crate::engine::framework::ShadowRows;

    const ANOTHER_WAY: &str =
        "a canary profile that reads affinity rows another way than its binding's profile (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
    let bound = |own: &str, word: &str| {
        let binding = format!(r#"{{"match":{{"model":"m"}},"profile":"{own}",{word}}}"#);
        by_sessions(&binding).validate()
    };
    let canary = |own: &str, second: &str| {
        let word = format!(r#""canary":{{"profile":"{second}","percent":5}}"#);
        bound(own, &word).map(|_| ())
    };
    let shadow = |own: &str, second: &str| {
        let engine = bound(own, &format!(r#""shadow":"{second}""#));
        let engine = engine.expect("a binding with a shadow");
        engine.shadow_for("m", Phase::Single).map(|(_, rows)| rows)
    };
    for (own, second) in [
        ("sampled", "sampled-too"),
        ("counted", "sampled"),
        ("tempered", "whole"),
    ] {
        assert_eq!(canary(own, second), Ok(()), "{second} under {own}");
        assert_eq!(
            shadow(own, second),
            Some(ShadowRows::Same),
            "{second} under {own}"
        );
    }
    for (own, second) in [
        ("whole", "sampled"),
        ("sampled", "whole"),
        ("sampled", "narrower"),
        ("sampled", "tempered"),
    ] {
        let refused = Err(SpecError::NotInBuild {
            path: "bindings[0].canary.profile".to_owned(),
            what: ANOTHER_WAY,
        });
        assert_eq!(canary(own, second), refused, "{second} under {own}");
        assert_eq!(
            shadow(own, second),
            Some(ShadowRows::Own),
            "{second} under {own}"
        );
    }
}
