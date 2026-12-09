//! Cases of the profiles that read who holds a prompt beside a request
//! match: the sets they are told, the names a model's profiles bear, a
//! canary beside a second binding, and the profile a host's questions
//! of a model's holders answer by. And what a sample parts where two
//! profiles score by `fewest-sessions`: two bindings, a binding's canary
//! and its shadow.

use super::*;

/// Over a catalog that says its host reads holders by the profile, the
/// later of two profiles that read rows of their own is taken, and the
/// engine is told the rows each profile reads. The first such profile of
/// a model's bindings reads the table a list keeps by its model. Each
/// profile that a binding ahead reads apart from has a later set, and
/// later profiles that are named alike share one. A request states the
/// word of the profile that decides it, and zero where that profile
/// reads no holder.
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

/// A document that matches by a fact of the request holds its profiles
/// that read who holds a prompt by model: a host keeps one table of a
/// list's holders, read by one profile's words. Two bindings that one
/// model's requests can take name two such profiles only where the two
/// are named alike. Where they are not, the later binding is refused, by
/// the field the document names its profile in. Bindings whose models
/// share none hold a profile each, and so do two that a binding between
/// them keeps every request from reaching both. A profile no binding
/// names counts for no model. A document that states no request field is
/// never asked. Two that are named alike are held to one test of a row
/// under any cap and to one accounting time, and stand under the key's
/// mark both or neither. The refusal stands ahead of what a model's pair
/// bindings are held to.
#[test]
fn a_matched_models_profiles_that_read_the_holders_are_named_alike() {
    const SECOND: &str = "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
    // `alike` is `held` less its last scorer, which reads no holder.
    // `apart` holds a naming to another test of a row: one filter of
    // `held`'s alone. `unruled` is `held` less its first scorer, the
    // warm-up slice: the same filters, and no ruling of the warming rows.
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

    // The three are in the document, and no binding names two of them.
    assert_eq!(with(sized), Ok(()));
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"first"}"#), Ok(()));
    // One model's requests take both, and the two are named alike.
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"alike"}"#), Ok(()));
    // Not alike: the later binding, by the field that names its profile.
    for (later, field) in [
        (r#"{"match":{"model":"m"},"profile":"apart"}"#, "profile"),
        (r#"{"match":{"model":"m"},"profile":"unruled"}"#, "profile"),
        (
            r#"{"match":{"model":"m"},"profiles":{"single":"apart"}}"#,
            "profiles.single",
        ),
        (r#"{"match":{"model":"*"},"profile":"apart"}"#, "profile"),
        (
            r#"{"match":{"model":"m","prompt_tokens":{"min":9}},"profile":"apart"}"#,
            "profile",
        ),
    ] {
        assert_eq!(then(later), refused(1, field), "{later}");
    }
    // One profile under both bindings is one naming.
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"held"}"#), Ok(()));
    // A binding between the two that asks nothing takes each request of
    // the models it names. Where it names every model of one of the two,
    // no request reaches both, and the later one stands.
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
    // One that covers another phase, or names not every model of either,
    // leaves requests that reach both: the later one is refused.
    for between in [
        r#"{"match":{"model":"m","phase":["encode"]},"profile":"first"}"#,
        r#"{"match":{"model":"m-*"},"profile":"first"}"#,
    ] {
        let shared = then(&format!("{between},{of_any}"));
        assert_eq!(shared, refused(2, "profile"), "{between}");
    }
    // The refusal stands ahead of what a model's pair bindings are held
    // to: a document that states both faults is refused as not in this
    // build, and one that states the pairs' alone as not alike. The pairs'
    // fault is two overload blocks: their decode profiles may differ.
    let pairs = concat!(
        r#"{"match":{"model":"p","prompt_tokens":{"min":9}},"plan":"pd-pair","#,
        r#""profiles":{"prefill":"second","decode":"third"}},"#,
        r#"{"match":{"model":"p"},"plan":"pd-pair","#,
        r#""profiles":{"prefill":"second","decode":"first"},"#,
        r#""overload":{"shed_when_all_vetoed":true}}"#
    );
    assert_eq!(then(&format!("{of_m},{pairs}")), refused(1, "profile"));
    let alone = with(pairs);
    assert!(
        matches!(alone, Err(SpecError::NotAlikeInBuild { other: 0, .. })),
        "{alone:?}"
    );
    // Models that share none: each keeps its own table.
    for later in [
        r#"{"match":{"model":"n"},"profile":"apart"}"#,
        r#"{"match":{"model":"n-*"},"profile":"apart"}"#,
    ] {
        assert_eq!(then(later), Ok(()), "{later}");
    }
    // Phases that share none.
    let phased =
        r#"{"match":{"model":"m","phase":["single"],"prompt_tokens":{"min":1}},"profile":"held"}"#;
    let encode = r#"{"match":{"model":"m","phase":["encode"]},"profile":"apart"}"#;
    assert_eq!(with(&format!("{phased},{encode}")), Ok(()));
    // The earlier binding asks nothing: no request of its model reaches
    // the later one.
    let unasked = concat!(
        r#"{"match":{"model":"m"},"profile":"held"},"#,
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"apart"}"#
    );
    assert_eq!(with(unasked), Ok(()));
    // A document that states no request field holds as many as it writes.
    let plain = concat!(
        r#"{"match":{"model":"m","phase":["single"]},"profile":"held"},"#,
        r#"{"match":{"model":"m"},"profile":"apart"}"#
    );
    assert_eq!(with(plain), Ok(()));

    // Two profiles that take no sample are named every holder, and no cap
    // fills. A host may hold a naming to its profile's test of a row
    // under any cap, so the two are held to one test there too.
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
    // The accounting time is a word of the naming: the validator hands
    // each profile's own, as it tells the engine behind the build.
    assert_eq!(uncapped("timed", "timed-too").map(|_| ()), Ok(()));
    assert_eq!(
        uncapped("timed", "timed-longer").map(|_| ()),
        refused(1, "profile")
    );

    // Two profiles that draw a sample are named the sample's rows. What a
    // stage weighs its rows by is no word of the naming: a weight, the
    // match threshold, the spill gate, the slice's share, another scorer
    // that answers row by row. What turns the naming is: the sample's
    // size, a stage that weighs every holder, a gate that reads every
    // row, the source of the holders and the ruling of the warming rows.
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
    // Each of the two weighs every holder, one by a temperature and one
    // by a decay: both are named every holder.
    let engine = sampled("tempered", "decayed").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    // So does each of two under one accounting time, whatever temperature
    // either writes.
    let engine = sampled("timed-plain", "timed-tempered").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    // A source that reads no time keeps a profile on its sample, whatever
    // time it writes: the time is no word of the naming there, and a
    // temperature beside it still parts the two.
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

    // A rule of the document is a stage of its own, asked by a call: no
    // two profiles that hold one are known to refuse the same rows. One
    // such profile under both bindings is still one naming.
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

    // The key's mark is a part of the test, and no document reaches it
    // beside a request field. The words are made here by hand, as the
    // validator makes them: two profiles named alike stand with both
    // under the mark or neither, and under one accounting time.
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

/// A canary's profile counts for no model in that walk: under a document
/// that matches by a fact of the request the engine takes a canary only
/// where its profile reads the rows named for its own binding's profile,
/// or none. So a canary that reads who holds a prompt stands
/// beside a second binding of its model whose profile reads them too,
/// where the three are named alike, and the model's list is named by the
/// first taker's words. A canary held to another test of a row is
/// refused by the canary's own path.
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

/// The holders' questions a host asks of a model alone answer by the one
/// profile of the document that reads who holds a prompt, where a binding
/// the model's requests can take names it: the host reads one table of a
/// list's holders by that profile's cap and ruling. A request is named its
/// holders where the profile that decides it reads them, and no other
/// request of the model is. A model none of whose bindings names that
/// profile has no holders' profile, and none of its requests is named any.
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
    // The same profile where one binding takes a model's every request.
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
    // A model whose requests fall to the last binding whatever they state.
    assert_eq!(engine.affinity_rows_cap("other", Phase::Single), cap);
    // No binding a request of this model can take names the profile: the
    // one behind its last is never reached.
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

    // A host asks the request's word of the lists of a model whose first
    // binding asks a fact of the request, where a binding its requests
    // can take names the holders' profile, and of no other list: a model
    // one binding takes whole is named its holders by its list's table.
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

    // Under a document that states no request field no list asks the
    // request's word. It answers by the request's own profile all the
    // same. A document no profile of which reads the holders names none.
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

/// A document of two bindings one model's requests can take, over the
/// profiles of [`by_sessions`]: the first asks a size and names the
/// profile `first`, the second names `later`.
fn two_by_sessions(first: &str, later: &str) -> PolicySpec {
    let sized =
        format!(r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"profile":"{first}"}}"#);
    let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
    by_sessions(&format!("{sized},{later}"))
}

/// The document of `bindings` with six more profiles. Each holds a prefix
/// stage and one more scorer under `best`. `sampled` and `sampled-too`
/// score by `fewest-sessions` over a sample of 16, `counted` by
/// `least-requests` over that sample, and `narrower` by `fewest-sessions`
/// over a sample of 8. `whole` scores by `fewest-sessions` over the pool.
/// `tempered` is `sampled` under a temperature, which weighs every
/// holder: it is named each of them beside its sample.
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

/// `fewest-sessions` answers row by row, so a profile that names it under
/// `best` with a sample keeps its sample and is named the sample's rows,
/// as beside `least-requests`. It was named every holder while the scorer
/// kept a profile on its whole pass. Under a host that keeps one table of
/// a list's holders, two bindings one model's requests can take stand
/// where their profiles take one sample, whichever of the two scorers the
/// later one names. The later binding is refused where the two are named
/// other rows: another sample, or every holder under no sample, either
/// way round, and under a temperature. Two that are named every holder
/// stand. A host that reads holders by the profile takes each of the
/// four, and tells the two profiles their sets.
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

/// A binding's canary decides over the rows named for the binding's own
/// profile, and its shadow is asked over them. Beside a prefix stage
/// under `best`, two profiles that score by `fewest-sessions` are named
/// the same rows where they take one sample, and so is one beside a
/// `least-requests` profile of that sample. The canary is then taken, and
/// the shadow reads the live decision's rows. So they are where both are
/// named every holder. A canary that is named other rows than its
/// binding's profile is refused by the canary's path: another sample, or
/// every holder beside a sample. A shadow so set is taken and reads rows
/// of its own: no caller names them, and its decision is counted as
/// skipped.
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
