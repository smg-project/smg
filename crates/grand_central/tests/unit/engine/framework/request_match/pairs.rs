//! The cases of the `pd-pair` plan beside a binding that asks a fact of the
//! request: which binding a pair's first decision runs under, what a decode
//! decided after its prefill reads of its binding, what a question of the
//! pair's model alone answers, and what a document's check holds a model's
//! pair bindings to.

use super::*;
use crate::{document::spec::PRESETS, engine::framework::PairPools};

/// Long prompts of the `chat-` models pair under the prefill profile
/// `first`, and their other requests under `second`. Both name the decode
/// profile `third`.
const PAIRS_BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profiles":{"prefill":"first","decode":"third"}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profiles":{"prefill":"second","decode":"third"}}"#;

/// `rows` routable rows of one pair class.
fn side(rows: u32) -> Vec<Candidate> {
    let row = |position| Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        key: 100 + position,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        pair_class: 1,
        ..Candidate::default()
    };
    (0..rows).map(row).collect()
}

/// A request of `tokens` token ids for `model`.
fn sized(model: &str, tokens: u32) -> RequestFacts<'_> {
    RequestFacts {
        model,
        prompt_tokens: tokens,
        ..RequestFacts::default()
    }
}

/// A pair's first decision for the request of `facts`, over three prefills
/// and three decodes that all pair.
fn paired(engine: &Engine, facts: &RequestFacts<'_>) -> Decision {
    let (prefills, decodes) = (side(3), side(3));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let cx = Constraints::default();
    engine.decide_pair(
        facts,
        &PoolFacts::default(),
        pools,
        &cx,
        &cx,
        &mut Scratch::new(),
    )
}

/// A pair's first decision runs under the binding its request takes: the
/// first of the model's pair bindings whose every request field holds for
/// it. The pick's trace names that binding's prefill profile. A model no
/// binding names is declined by the binding, as under any document.
#[test]
fn a_pairs_first_decision_runs_under_the_binding_its_request_takes() {
    let engine = engine_of(PAIRS_BY_SIZE);
    for (tokens, prefill) in [(4096, 0), (u32::MAX, 0), (4095, 1), (0, 1)] {
        let decision = paired(&engine, &sized("chat-1", tokens));
        let pick = decision.pick().expect("a pair");
        assert_eq!(pick.trace.profile, prefill, "{tokens} token ids");
        let first = pick.targets.first().expect("a target");
        assert!(first.pair.is_some(), "{tokens} token ids");
    }
    match paired(&engine, &sized("embed-1", 4096)) {
        Decision::Shed(shed) => assert_eq!(
            (shed.reason, shed.emptied_by),
            (ShedReason::PolicyDeclined, BINDING)
        ),
        other => panic!("decided as {other:?}"),
    }
}

/// A decode decided after its prefill asks no fact of its request. The
/// model's pair bindings name one decode profile, so the call runs it
/// whatever size the call states: one that names the other binding too.
/// The call's trace names that decode profile.
#[test]
fn a_decode_decided_again_runs_the_one_decode_profile_whatever_its_call_states() {
    let engine = engine_of(PAIRS_BY_SIZE);
    let (prefills, decodes) = (side(3), side(3));
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let pools = || PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    for (first, again, prefill) in [(4096, 9, 0), (9, 4096, 1)] {
        let mut scratch = Scratch::new();
        let facts = sized("chat-1", first);
        let decided = engine.decide_pair(&facts, &pool, pools(), &cx, &cx, &mut scratch);
        let pick = decided.pick().expect("a pair");
        assert_eq!(pick.trace.profile, prefill, "{first} token ids");
        let held = pick.targets.first().expect("a target").id;

        let facts = sized("chat-1", again);
        let called = engine.decide_decode(&facts, &pool, pools(), held, None, &cx, &mut scratch);
        let pick = called.pick().expect("a decode");
        assert_eq!(pick.trace.profile, 2, "{first} then {again} token ids");
        let target = pick.targets.first().expect("a target");
        assert_eq!(target.id, held, "{first} then {again} token ids");
        assert!(target.pair.is_some(), "{first} then {again} token ids");
    }
}

/// A question of a pair's model alone is answered by the first binding
/// the model's requests can take, where those bindings answer it alike:
/// whether a phase is a side of a pair, and the decode profile. No one
/// binding is the model's, so the model has no binding of its own. What a
/// host feeds the model's prefills is the union over its bindings, with
/// the size the first reads.
#[test]
fn a_question_of_a_pairs_model_alone_is_answered_by_its_first_binding() {
    let engine = engine_of(PAIRS_BY_SIZE);
    assert!(engine.binding("chat-1", Phase::Prefill).is_none());
    #[cfg(feature = "in-process")]
    {
        assert!(engine.pairs("chat-1", Phase::Prefill));
        assert!(engine.pairs("chat-1", Phase::Decode));
        assert!(!engine.pairs("chat-1", Phase::Single));
        assert!(!engine.pairs("embed-1", Phase::Prefill));
        assert_eq!(engine.decode_profile_of("chat-1"), Some(2));
        assert_eq!(engine.decode_profile_of("embed-1"), None);
        // No side of this pair reads who holds a prompt. So no side reads
        // a record of sent prefixes, and its host keeps none and lends no
        // token tree for it.
        for side in [Phase::Prefill, Phase::Decode] {
            assert!(!engine.side_reads_sent("chat-1", side), "{side:?}");
            assert!(!engine.side_reads_sent_alone("chat-1", side), "{side:?}");
        }
        assert_eq!(engine.pool_record_for("chat-1", Phase::Decode), None);
    }
    let prefill = engine.needs_for("chat-1", Phase::Prefill);
    assert!(prefill.prompt_size && prefill.loads, "{prefill:?}");

    // A binding of the decode phase listed ahead of the pair's decides a
    // decode asked alone. The decode phase still carries the pair's decode
    // side, which reads load reports here, by the first pair binding.
    let ahead = engine_of(
        r#"{"match":{"model":"chat-*","phase":["decode"]},"profile":"third"},
           {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
            "plan":"pd-pair","profiles":{"prefill":"second","decode":"first"}},
           {"match":{"model":"chat-*"},
            "plan":"pd-pair","profiles":{"prefill":"third","decode":"first"}}"#,
    );
    assert_eq!(ahead.binding_position("chat-1", Phase::Decode), Some(0));
    assert!(ahead.needs_for("chat-1", Phase::Decode).loads);
    assert!(!ahead.needs_for("chat-1", Phase::Prefill).loads);
    #[cfg(feature = "in-process")]
    {
        assert!(ahead.pairs("chat-1", Phase::Prefill));
        assert!(!ahead.pairs("chat-1", Phase::Decode));
        assert_eq!(ahead.decode_profile_of("chat-1"), Some(0));
    }
}

/// A document of three profiles that each draw two rows, `long`, `short`
/// and `tail` in that order of their names, under `bindings`.
#[cfg(feature = "in-process")]
fn drawing(bindings: &str) -> Engine {
    let two = r#"{"filter":["healthy","not-overloaded","not-tried"],
                  "score":["least-load"],"pick":"power-of-two"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1",
            "profiles":{{"long":{two},"short":{two},"tail":{two}}},
            "bindings":[{bindings}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    document.validate().expect("the document validates")
}

/// A pair that may be asked by its draws is asked so under a match too,
/// by the two profiles of the binding its request takes.
#[cfg(feature = "in-process")]
#[test]
fn a_pair_under_a_match_is_asked_by_the_draws_of_its_requests_binding() {
    let engine = drawing(
        r#"{"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
            "plan":"pd-pair","profiles":{"prefill":"long","decode":"tail"}},
           {"match":{"model":"chat-*"},
            "plan":"pd-pair","profiles":{"prefill":"short","decode":"tail"}}"#,
    );
    assert!(engine.pairs_drawn());
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    for (tokens, prefill) in [(4096, 0), (4095, 1)] {
        let facts = sized("chat-1", tokens);
        // A pick of two's pair is asked where its records are read whole.
        let drawn = engine.pair_drawn_for::<false>(&facts, &pool, [8, 8], &cx);
        let drawn = drawn.expect("a pair asked by its draws");
        assert_eq!(drawn.profiles, [prefill, 2], "{tokens} token ids");
    }
    let other = engine.pair_drawn_for::<false>(&sized("embed-1", 9), &pool, [8, 8], &cx);
    assert!(other.is_none());
}

/// How a document of `bindings` is refused, over the catalog `catalog`.
fn refusal(bindings: &str, catalog: &StageRegistry) -> SpecError {
    let mut document = document(bindings);
    document.view.headers = vec!["x-tier".to_owned()];
    let refused = document.validate_in(catalog, &[]).err();
    refused.unwrap_or_else(|| panic!("validated: {bindings}"))
}

/// The refusal of a field that differs from the one the binding at `other`
/// states.
fn differs(path: &str, what: &'static str, other: usize) -> SpecError {
    SpecError::NotAlikeInBuild {
        path: path.to_owned(),
        what,
        other,
    }
}

const SIZED: &str = r#""match":{"model":"m","prompt_tokens":{"min":4096}}"#;
const PAIR: &str = r#""plan":"pd-pair","profiles":{"prefill":"second","decode":"third"}"#;

/// The bindings one model's requests can take state alike what a host asks
/// of a pair ahead of a request's facts: one plan, one decode profile and
/// one overload block. A field that differs is refused by its path on the
/// later binding, with the place of the earlier one. Their `match` and
/// their prefill profile differ freely.
#[test]
fn a_models_pair_bindings_differ_in_their_match_and_their_prefill_profile_alone() {
    let stock = StageRegistry::builtin();
    let rest = r#"{"match":{"model":"m"},"plan":"pd-pair","profiles":{"prefill":"first","decode":"third"}}"#;
    let alike = format!("{{{SIZED},{PAIR}}},{rest}");
    assert!(document(&alike).validate().is_ok(), "{alike}");

    for (later, path, what) in [
        (
            r#"{"match":{"model":"m"},"profile":"second"}"#,
            "bindings[1].plan",
            "a plan chosen by a fact of the request",
        ),
        (
            r#"{"match":{"model":"m"},"plan":"pd-pair","profiles":{"prefill":"second","decode":"first"}}"#,
            "bindings[1].profiles.decode",
            "a decode profile chosen by a fact of the request",
        ),
        (
            concat!(
                r#"{"match":{"model":"m"},"plan":"pd-pair","#,
                r#""profiles":{"prefill":"second","decode":"third"},"#,
                r#""overload":{"shed_when_all_vetoed":true}}"#
            ),
            "bindings[1].overload",
            "an overload block chosen by a fact of the request under the pd-pair plan",
        ),
    ] {
        let bindings = format!("{{{SIZED},{PAIR}}},{later}");
        assert_eq!(
            refusal(&bindings, &stock),
            differs(path, what, 0),
            "{later}"
        );
    }
    // A binding of one profile that asks, ahead of a pair's.
    let single = format!(r#"{{{SIZED},"profile":"first"}},{{"match":{{"model":"m"}},{PAIR}}}"#);
    let plan = "a plan chosen by a fact of the request";
    assert_eq!(
        refusal(&single, &stock),
        differs("bindings[1].plan", plan, 0)
    );
    // The refusal says the two bindings and what is not built.
    assert_eq!(
        differs(
            "bindings[1].profiles.decode",
            "a decode profile chosen by a fact of the request",
            0
        )
        .to_string(),
        concat!(
            "bindings[1].profiles.decode: a decode profile chosen by a fact of the request ",
            "is not in this build: it differs from that of bindings[0], ",
            "which takes requests of the same model"
        )
    );
    assert_eq!(
        differs("bindings[1].plan", plan, 0).field_path(),
        "bindings[1].plan"
    );
}

/// Two bindings are held to the rule where one request can be taken by
/// either. A binding ahead of the later one that asks nothing and names
/// every model of either takes each such request first. Two bindings of
/// two models share no request, and neither do two that share no phase of
/// a pair.
#[test]
fn the_rule_holds_the_bindings_one_request_can_be_taken_by() {
    let stock = StageRegistry::builtin();
    let validates = |bindings: &str| {
        let validated = document(bindings).validate();
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
    };
    // The long prompts of one model under one profile, its other requests
    // under another, and a pair for every other model.
    validates(&format!(
        r#"{{{SIZED},"profile":"first"}},
           {{"match":{{"model":"m"}},"profile":"second"}},
           {{"match":{{"model":"*"}},{PAIR}}}"#
    ));
    // The same with no binding between the two: the pair takes the
    // model's short prompts.
    let open = format!(r#"{{{SIZED},"profile":"first"}},{{"match":{{"model":"*"}},{PAIR}}}"#);
    let plan = "a plan chosen by a fact of the request";
    assert_eq!(refusal(&open, &stock), differs("bindings[1].plan", plan, 0));
    // A pair of another model.
    validates(&format!(
        r#"{{{SIZED},"profile":"first"}},{{"match":{{"model":"other"}},{PAIR}}}"#
    ));
    // A binding of single requests alone shares no phase of the pair.
    validates(&format!(
        r#"{{"match":{{"model":"m","phase":["single"],"prompt_tokens":{{"min":1}}}},"profile":"first"}},
           {{"match":{{"model":"m"}},{PAIR}}}"#
    ));
    // One of the decode phase does.
    let decode = format!(
        r#"{{"match":{{"model":"m","phase":["decode"],"prompt_tokens":{{"min":1}}}},"profile":"first"}},
           {{"match":{{"model":"m"}},{PAIR}}}"#
    );
    assert_eq!(
        refusal(&decode, &stock),
        differs("bindings[1].plan", plan, 0)
    );
    // A prefix's binding ahead that asks nothing takes every model of an
    // id it names, and none of an id it does not.
    let behind = |ahead: &str| {
        format!(
            r#"{{"match":{{"model":"chat-1","prompt_tokens":{{"min":1}}}},"profile":"first"}},
               {{"match":{{"model":"{ahead}"}},"profile":"second"}},
               {{"match":{{"model":"*"}},{PAIR}}}"#
        )
    };
    validates(&behind("chat-*"));
    validates(&behind("*-1"));
    assert_eq!(
        refusal(&behind("embed-*"), &stock),
        differs("bindings[2].plan", plan, 0)
    );
}

/// The rule asks two bindings at a time and keeps no list of them, and it
/// finds the binding that takes a binding's requests first once a binding.
/// So a document of many bindings that ask is checked in little time. Here
/// four thousand of one pair's binding validate, each beside every other.
/// With one more of another decode profile behind them, the refusal names
/// the first binding and the last. A check that read the bindings ahead of
/// each two again read 21 billion of them here.
#[test]
fn many_bindings_that_ask_are_held_to_the_rule_in_little_time() {
    const MANY: usize = 4_000;
    let began = std::time::Instant::now();
    let alike = vec![format!("{{{SIZED},{PAIR}}}"); MANY].join(",");
    let validated = document(&alike).validate();
    assert!(validated.is_ok(), "{:?}", validated.err());
    let other = concat!(
        r#"{"match":{"model":"m"},"plan":"pd-pair","#,
        r#""profiles":{"prefill":"second","decode":"first"}}"#
    );
    let refused = refusal(&format!("{alike},{other}"), &StageRegistry::builtin());
    let path = format!("bindings[{MANY}].profiles.decode");
    let what = "a decode profile chosen by a fact of the request";
    assert_eq!(refused, differs(&path, what, 0));
    let took = began.elapsed();
    assert!(took < std::time::Duration::from_secs(60), "{took:?}");
}

/// What this build lacks beside a pair's plan in a document that matches
/// by a fact of the request, each refused by its path: the `epd` plan, a
/// match by a tenant or a priority band on a pair's binding, and a pair's
/// binding that lets a request name its profile. A host that finds a
/// pair's binding by its model alone refuses the pair's plan itself, in
/// the words it always did.
#[test]
fn what_is_not_built_beside_a_pairs_plan_is_refused_by_its_path() {
    let lacks = |refused: SpecError| match refused {
        SpecError::NotInBuild { path, what } => (path, what),
        other => panic!("refused as {other:?}"),
    };
    let stock = StageRegistry::builtin();
    let sized = format!("{{{SIZED},{PAIR}}}");

    // The `epd` plan, on whichever binding states it.
    let epd = concat!(
        r#"{"match":{"model":"other"},"plan":"epd","#,
        r#""profiles":{"encode":"first","prefill":"second","decode":"third"}}"#
    );
    assert_eq!(
        lacks(refusal(&format!("{sized},{epd}"), &stock)),
        (
            "bindings[1].plan".to_owned(),
            "the epd plan in a document that matches by a fact of the request"
        )
    );
    assert!(document(epd).validate().is_ok());

    // A host that finds a pair's binding by its model alone.
    let served = StageRegistry::builtin().without_pairs_by_request();
    let plan = "a plan of several sides in a document that matches by a fact of the request";
    for bindings in [sized.clone(), format!("{sized},{epd}")] {
        assert_eq!(
            lacks(refusal(&bindings, &served)),
            ("bindings[0].plan".to_owned(), plan),
            "{bindings}"
        );
    }
    let plain = format!(r#"{{"match":{{"model":"m"}},{PAIR}}}"#);
    assert!(document(&plain).validate_in(&served, &[]).is_ok());

    // A tenant and a band on a pair's binding, under a host that states
    // them. On a binding of one profile each is taken as before.
    for (matcher, path, what) in [
        (
            r#""tenant":"acme""#,
            "bindings[0].match.tenant",
            "a tenant match on a binding of the pd-pair plan",
        ),
        (
            r#""priority":{"max":-1}"#,
            "bindings[0].match.priority",
            "a priority match on a binding of the pd-pair plan",
        ),
    ] {
        let paired = format!(r#"{{"match":{{"model":"m",{matcher}}},{PAIR}}}"#);
        assert_eq!(
            lacks(refusal(&paired, &stating())),
            (path.to_owned(), what),
            "{matcher}"
        );
        let single = format!(r#"{{"match":{{"model":"m",{matcher}}},"profile":"first"}}"#);
        let validated = document(&single).validate_in(&stating(), &[]);
        assert!(validated.is_ok(), "{matcher}");
    }
    // A header is the request's own on a pair's binding too.
    let tiered = format!(
        r#"{{"match":{{"model":"m","header":{{"name":"x-tier","values":["gold"]}}}},{PAIR}}},{{"match":{{"model":"m"}},{PAIR}}}"#
    );
    let mut tiered = document(&tiered);
    tiered.view.headers = vec!["x-tier".to_owned()];
    assert!(tiered.validate().is_ok());

    // A pair's binding that lets a request name its profile, under a host
    // that hands names: the one that asks, and one that asks nothing. A
    // binding of one profile beside them says the word as before. A build
    // without the engine over worker lists has no catalog that hands names.
    #[cfg(feature = "in-process")]
    {
        const NAMED: &str = "a profile a request names on a binding of the pd-pair plan in a document that matches by a fact of the request";
        let naming = StageRegistry::builtin().naming_profiles();
        let rest = format!(r#"{{"match":{{"model":"m"}},{PAIR}}}"#);
        let allowed = r#""override":"allowed""#;
        for (bindings, path) in [
            (
                format!("{{{SIZED},{PAIR},{allowed}}},{rest}"),
                "bindings[0].override",
            ),
            (
                format!(r#"{sized},{{"match":{{"model":"m"}},{PAIR},{allowed}}}"#),
                "bindings[1].override",
            ),
        ] {
            assert_eq!(
                lacks(refusal(&bindings, &naming)),
                (path.to_owned(), NAMED),
                "{bindings}"
            );
        }
        let single = format!(
            r#"{sized},{rest},{{"match":{{"model":"other"}},"profile":"first",{allowed}}}"#
        );
        let validated = document(&single).validate_in(&naming, &[]);
        assert!(validated.is_ok(), "{:?}", validated.err());
        // Under no match a pair's binding says the word, as before.
        let plain = format!(r#"{{"match":{{"model":"m"}},{PAIR},{allowed}}}"#);
        assert!(document(&plain).validate_in(&naming, &[]).is_ok());
    }
}

/// The document of `bindings` with three profiles more. `held` is the
/// `cache_aware` preset's profile, which reads who holds a prompt. `alike`
/// is `held` less its last scorer, which reads no holder: the two are named
/// the same rows. `apart` holds a naming to one filter of `held`'s alone,
/// so it reads rows of its own.
fn holding(bindings: &str) -> PolicySpec {
    let mut document = document(bindings);
    let mut alike = aware();
    assert!(alike.score.pop().is_some());
    let mut apart = aware();
    assert!(apart.filter.len() > 1);
    apart.filter.truncate(1);
    for (name, profile) in [("held", aware()), ("alike", alike), ("apart", apart)] {
        document.profiles.insert(name.to_owned(), profile);
    }
    document
}

/// A `pd-pair` binding of the model `m` whose `match` states `asks` beside
/// the model, with those two profiles.
fn pair_of(asks: &str, prefill: &str, decode: &str) -> String {
    format!(
        r#"{{"match":{{"model":"m"{asks}}},"plan":"pd-pair","profiles":{{"prefill":"{prefill}","decode":"{decode}"}}}}"#
    )
}

/// A pair's side names a profile that reads who holds a prompt beside a
/// match on the request: its prefill side, its decode side or both, on the
/// binding that asks and on the one that asks nothing. The rule on a second
/// such profile holds a pair's sides as it holds a binding of one profile.
/// Two prefill profiles that are named the same rows stand. Two that read
/// rows of their own are refused at the later binding, by its prefill side,
/// and a pair's decode profile beside a decode binding's by its decode
/// side. A host that finds a pair's binding by its model alone refuses the
/// pair's plan itself, first.
#[test]
fn a_pairs_side_reads_who_holds_a_prompt_beside_a_match() {
    const SECOND: &str = "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request";
    const LONG: &str = r#","prompt_tokens":{"min":4096}"#;
    const GOLD: &str = r#","header":{"name":"x-tier","values":["gold"]}"#;
    let validated = |bindings: &str, catalog: &StageRegistry| {
        let mut document = holding(bindings);
        document.view.headers = vec!["x-tier".to_owned()];
        document.validate_in(catalog, &[]).map(|_| ())
    };
    let stock = StageRegistry::builtin();
    for asks in [LONG, GOLD] {
        for ((prefill, decode), (other, same)) in [
            (("held", "third"), ("second", "third")),
            (("second", "third"), ("held", "third")),
            (("second", "held"), ("first", "held")),
            (("held", "held"), ("second", "held")),
            (("held", "held"), ("held", "held")),
            (("held", "third"), ("alike", "third")),
        ] {
            let bindings = [pair_of(asks, prefill, decode), pair_of("", other, same)].join(",");
            assert_eq!(validated(&bindings, &stock), Ok(()), "{bindings}");
        }
    }
    let refused = |path: &str, what: &'static str| {
        let path = path.to_owned();
        Err(SpecError::NotInBuild { path, what })
    };
    // Two prefill profiles that read rows of their own.
    let apart = [
        pair_of(LONG, "held", "third"),
        pair_of("", "apart", "third"),
    ];
    assert_eq!(
        validated(&apart.join(","), &stock),
        refused("bindings[1].profiles.prefill", SECOND)
    );
    // A binding of the decode phase alone that asks, ahead of a pair whose
    // decode profile reads rows of its own.
    let decode = [
        r#"{"match":{"model":"m","phase":["decode"],"prompt_tokens":{"min":1}},"profile":"apart"}"#,
        &pair_of("", "second", "held"),
    ];
    assert_eq!(
        validated(&decode.join(","), &stock),
        refused("bindings[1].profiles.decode", SECOND)
    );
    // A host that finds a pair's binding by its model alone.
    let served = StageRegistry::builtin().without_pairs_by_request();
    let plan = "a plan of several sides in a document that matches by a fact of the request";
    let sided = [
        pair_of(LONG, "held", "third"),
        pair_of("", "second", "third"),
    ];
    assert_eq!(
        validated(&sided.join(","), &served),
        refused("bindings[0].plan", plan)
    );
}

/// What a list's table reads of a pair's side ahead of a request, where a
/// request's facts choose among the model's pair bindings: the words of
/// the first of them whose prefill profile reads who holds a prompt, and
/// of their one decode profile. They are the words a pair's binding that
/// takes the model's every request gives the same two profiles. A decode
/// pool keeps the record the pair's decode side reads, behind a binding of
/// the decode phase alone that reads none. A model whose requests take no
/// pair binding has no side.
#[cfg(feature = "in-process")]
#[test]
fn a_pairs_side_is_read_by_the_first_of_its_models_bindings_that_reads_holders() {
    let timed = r#"{"filter":["healthy"],"score":[{"prefix-affinity":{"accounting_ttl_ms":250}}],"pick":"best"}"#;
    let engine = |bindings: &str| {
        let mut document = holding(bindings);
        let timed = serde_json::from_str(timed).expect("a profile");
        document.profiles.insert("timed".to_owned(), timed);
        document.validate().expect("the document validates")
    };
    let words = |engine: &Engine, model: &str| {
        [Phase::Prefill, Phase::Decode].map(|side| {
            (
                engine.side_reads_sent(model, side),
                engine.side_reads_sent_alone(model, side),
                engine.side_accounting(model, side),
            )
        })
    };
    const LONG: &str = r#","prompt_tokens":{"min":4096}"#;
    let whole = engine(&pair_of("", "held", "timed"));
    let stated = words(&whole, "m");
    assert_eq!(stated[1].2, 250, "the decode profile's accounting time");
    assert_ne!(stated[0], (false, false, 0), "the prefill profile's words");

    // The first binding's prefill profile reads no holder: the second's
    // answers for the side.
    let asked = [
        pair_of(LONG, "second", "timed"),
        pair_of("", "held", "timed"),
        r#"{"match":{"model":"s","prompt_tokens":{"min":1}},"profile":"held"}"#.to_owned(),
        r#"{"match":{"model":"s"},"profile":"first"}"#.to_owned(),
    ];
    let asked = engine(&asked.join(","));
    assert!(asked.binding("m", Phase::Prefill).is_none());
    assert_eq!(words(&asked, "m"), stated);
    assert_eq!(
        asked.pool_record_for("m", Phase::Decode),
        whole.pool_record_for("m", Phase::Decode)
    );
    for model in ["s", "other"] {
        assert_eq!(words(&asked, model), [(false, false, 0); 2], "{model}");
    }

    // A binding of the decode phase alone, which reads none, listed ahead.
    let ahead = [
        r#"{"match":{"model":"m","phase":["decode"]},"profile":"third"}"#.to_owned(),
        pair_of(LONG, "second", "timed"),
        pair_of("", "held", "timed"),
    ];
    let ahead = engine(&ahead.join(","));
    assert_eq!(ahead.binding_position("m", Phase::Decode), Some(0));
    assert_eq!(words(&ahead, "m"), stated);
    assert_eq!(ahead.pool_record_for("m", Phase::Decode), Some(false));
}

/// A sessions rule on a pair's binding stays refused beside a match on the
/// request, by its path, under a host that keys a request by the request's
/// own binding too: a decode decided again asks the first binding its
/// model's requests can take, whose rule may be another. A host that says
/// the sum of the placing calls says that word, and is refused alike. Such
/// a host takes the rule on a binding of one profile beside the pair, and a
/// pair's binding states it under no match, as before. The stock catalog
/// refuses the rule beside a match in the words of every plan. A host that
/// keys by the binding and finds a pair's binding by its model alone, as a
/// controller, refuses the pair's plan ahead of the rule.
#[test]
fn a_pairs_sessions_rule_beside_a_match_is_refused_by_its_path() {
    const RULED: &str = "a sessions rule on a binding of the pd-pair plan in a document that matches by a fact of the request";
    const EVERY_PLAN: &str = "a sessions rule in a document that matches by a fact of the request";
    const THE_PLAN: &str =
        "a plan of several sides in a document that matches by a fact of the request";
    const SESSIONS: &str = r#""sessions":{"sticky_header":"x-tier"}"#;
    let lacks = |refused: SpecError| match refused {
        SpecError::NotInBuild { path, what } => (path, what),
        other => panic!("refused as {other:?}"),
    };
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let rest = format!(r#"{{"match":{{"model":"m"}},{PAIR}}}"#);
    // On the pair's binding that asks, and on one that asks nothing.
    for (bindings, path) in [
        (
            format!("{{{SIZED},{PAIR},{SESSIONS}}},{rest}"),
            "bindings[0].sessions",
        ),
        (
            format!(r#"{{{SIZED},{PAIR}}},{{"match":{{"model":"m"}},{PAIR},{SESSIONS}}}"#),
            "bindings[1].sessions",
        ),
    ] {
        assert_eq!(
            lacks(refusal(&bindings, &by_binding)),
            (path.to_owned(), RULED),
            "{bindings}"
        );
        assert_eq!(
            lacks(refusal(&bindings, &stock)),
            (path.to_owned(), EVERY_PLAN),
            "{bindings}"
        );
    }
    // A host that asks by the placing calls alone says that word in their
    // sum: the pair's rule is refused there in the same words.
    #[cfg(feature = "in-process")]
    {
        let placing = StageRegistry::builtin().asking_by_placing_calls();
        let bindings = format!("{{{SIZED},{PAIR},{SESSIONS}}},{rest}");
        assert_eq!(
            lacks(refusal(&bindings, &placing)),
            ("bindings[0].sessions".to_owned(), RULED),
            "{bindings}"
        );
    }
    // A host that keys by the binding and finds a pair's binding by its
    // model alone, as a controller: the pair's plan is refused ahead of the
    // rule.
    let by_model = StageRegistry::builtin()
        .keying_by_binding()
        .without_pairs_by_request();
    let bindings = format!("{{{SIZED},{PAIR},{SESSIONS}}},{rest}");
    assert_eq!(
        lacks(refusal(&bindings, &by_model)),
        ("bindings[0].plan".to_owned(), THE_PLAN),
        "{bindings}"
    );
    let headed = |bindings: &str| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-tier".to_owned()];
        document
    };
    // A binding of one profile beside the pair states the rule under such
    // a host.
    let single = format!(
        r#"{{{SIZED},{PAIR}}},{rest},{{"match":{{"model":"other"}},"profile":"first",{SESSIONS}}}"#
    );
    let validated = headed(&single).validate_in(&by_binding, &[]);
    assert!(validated.is_ok(), "{:?}", validated.err());
    // Under no match a pair's binding states the rule, as before.
    let plain = format!(r#"{{"match":{{"model":"m"}},{PAIR},{SESSIONS}}}"#);
    for catalog in [&stock, &by_binding] {
        let validated = headed(&plain).validate_in(catalog, &[]);
        assert!(validated.is_ok(), "{:?}", validated.err());
    }
}

/// The stock presets a pair's side takes beside a match on the request, by
/// name: eight of the ten, on either side and in any two. The pair is
/// [`PolicySpec::pair_presets`]'s, its binding stated twice: ahead for the
/// long prompts, then for every other request. A preset that reads a hash
/// ring is refused by its profile, as beside any match. The preset that
/// reads who holds a prompt stands on either side: both bindings name its
/// one profile. The `manual` preset's profile stands, and its sessions
/// rule does not.
#[test]
fn eight_stock_presets_stand_on_a_pairs_side_beside_a_match() {
    const RING: &str = "a hash ring in a document that matches by a fact of the request";
    const RULE: &str = "a sessions rule in a document that matches by a fact of the request";
    let stock = StageRegistry::builtin();
    // What the document lacks with its first binding stated twice, ahead
    // for the long prompts. As it stands it validates.
    let lacks = |mut document: serde_json::Value, pair: &str| {
        let plain: PolicySpec = serde_json::from_value(document.clone()).expect("well formed");
        assert!(plain.validate_in(&stock, &[]).is_ok(), "{pair}");
        let mut long = document["bindings"][0].clone();
        long["match"] = serde_json::json!({"prompt_tokens": {"min": 4096}});
        let bindings = document["bindings"].as_array_mut().expect("the bindings");
        bindings.insert(0, long);
        let sized: PolicySpec = serde_json::from_value(document).expect("well formed");
        match sized.validate_in(&stock, &[]).err() {
            None => None,
            Some(SpecError::NotInBuild { path, what }) => Some((path, what)),
            Some(other) => panic!("{pair}: refused as {other:?}"),
        }
    };
    let ring = |preset: &str| ["consistent_hashing", "prefix_hash"].contains(&preset);
    let mut taken = 0;
    for prefill in PRESETS {
        for decode in PRESETS {
            let spec = PolicySpec::pair_presets(prefill, decode).expect("two presets");
            let document = serde_json::to_value(&spec).expect("the spec serializes");
            // The check walks the profiles by their names, the decode
            // side's first: two sides that read a ring are refused by the
            // decode side's profile.
            let expected = if ring(decode) {
                Some(("profiles.decode", RING))
            } else if ring(prefill) {
                Some(("profiles.prefill", RING))
            } else {
                None
            };
            let pair = format!("{prefill} over {decode}");
            let refused = lacks(document, &pair);
            let refused = refused.as_ref().map(|(path, what)| (path.as_str(), *what));
            assert_eq!(refused, expected, "{pair}");
            taken += usize::from(expected.is_none());
        }
    }
    assert_eq!(taken, 8 * 8);

    // The `manual` preset states its sessions rule on its binding.
    let manual = PolicySpec::preset("manual").expect("a preset of this build");
    let mut spec = PolicySpec::pair_presets("manual", "manual").expect("two presets");
    spec.bindings[0]
        .sessions
        .clone_from(&manual.bindings[0].sessions);
    let document = serde_json::to_value(&spec).expect("the spec serializes");
    assert_eq!(
        lacks(document, "manual under its rule"),
        Some(("bindings[0].sessions".to_owned(), RULE))
    );
}
