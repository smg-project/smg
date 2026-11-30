//! The cases of a binding that asks a fact of the request beside its model
//! and its phase: which binding takes a request, what a question asked of
//! a model alone answers, and what a document that states no such field
//! keeps.

use super::super::{Engine, InTheWay, NotAlone, Place};
use crate::{
    document::spec::{PolicySpec, SpecError},
    engine::{
        decision::{Decision, ShedReason, BINDING},
        view::{Candidate, Constraints, Health, Phase, PoolFacts, RequestFacts, WorkerId},
        Scratch,
    },
};

/// A document of the three profiles `first`, `second` and `third`, in
/// that order of their names, under `bindings`. `first` reads load
/// reports, and the others read nothing a host feeds.
fn document(bindings: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{
            "first":{{"filter":["healthy"],"score":["least-load"],"pick":"best"}},
            "second":{{"filter":["healthy"],"pick":"passthrough"}},
            "third":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[{bindings}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

fn engine_of(bindings: &str) -> Engine {
    document(bindings)
        .validate()
        .expect("the document validates")
}

/// Long prompts of the `chat-` models under `first`, their other requests
/// under `second`, and every other model under `third`.
const BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},"profile":"first"},
    {"match":{"model":"chat-*"},"profile":"second"},
    {"match":{"model":"*"},"profile":"third"}"#;

fn pool() -> [Candidate; 3] {
    [0, 1, 2].map(|position| Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        key: 100 + position,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    })
}

fn decide(engine: &Engine, facts: &RequestFacts<'_>) -> Decision {
    let (pool, cx) = (pool(), Constraints::default());
    engine.decide(
        facts,
        &PoolFacts::default(),
        &pool,
        &cx,
        &mut Scratch::new(),
    )
}

/// The position of the profile that decided a request of `tokens` token
/// ids for `model`: `None` where no binding took it, which the decision
/// says by its decline under `binding`.
fn decided_by(engine: &Engine, model: &str, tokens: u32) -> Option<u16> {
    let facts = RequestFacts {
        model,
        prompt_tokens: tokens,
        ..RequestFacts::default()
    };
    match decide(engine, &facts) {
        Decision::Pick(pick) => Some(pick.trace.profile),
        Decision::Shed(shed) => {
            assert_eq!(
                (shed.reason, shed.emptied_by),
                (ShedReason::PolicyDeclined, BINDING)
            );
            None
        }
        Decision::Queue(queue) => panic!("neither a pick nor a shed: {queue:?}"),
    }
}

/// A binding that states `match.prompt_tokens` takes the requests of its
/// model whose prompt size lies in its bounds, both ends among them, and
/// no other: a request outside them falls to the next binding that takes
/// it. A bound left out stands at the end of the range. A request of
/// another model is the binding's of that model, whatever its size.
#[test]
fn a_binding_takes_the_requests_whose_prompt_size_lies_in_its_bounds() {
    let engine = engine_of(BY_SIZE);
    for (tokens, profile) in [(0, 1), (4095, 1), (4096, 0), (4097, 0), (u32::MAX, 0)] {
        assert_eq!(
            decided_by(&engine, "chat-1", tokens),
            Some(profile),
            "{tokens}"
        );
    }
    for tokens in [0, 4096] {
        assert_eq!(decided_by(&engine, "embed-1", tokens), Some(2), "{tokens}");
    }

    let both = engine_of(
        r#"{"match":{"prompt_tokens":{"min":100,"max":200}},"profile":"first"},
           {"match":{"prompt_tokens":{"max":0}},"profile":"second"}"#,
    );
    for (tokens, profile) in [
        (0, Some(1)),
        (1, None),
        (99, None),
        (100, Some(0)),
        (200, Some(0)),
        (201, None),
    ] {
        assert_eq!(decided_by(&both, "m", tokens), profile, "{tokens}");
    }
}

/// The size a binding reads is the one every stage reads: the count of
/// the request's token ids, and for a request of text alone its text's
/// bytes over four. A request that states no prompt reads zero.
#[test]
fn a_request_of_text_is_sized_by_its_bytes_over_four() {
    let engine = engine_of(BY_SIZE);
    let by_bytes = |bytes: u32| {
        let facts = RequestFacts {
            model: "chat-1",
            prompt_bytes: bytes,
            ..RequestFacts::default()
        };
        assert_eq!(facts.prompt_size(), bytes / 4);
        decide(&engine, &facts)
            .pick()
            .map(|pick| pick.trace.profile)
    };
    assert_eq!(by_bytes(4 * 4096 - 1), Some(1));
    assert_eq!(by_bytes(4 * 4096), Some(0));
    assert_eq!(by_bytes(0), Some(1));
}

/// Where two bindings take a request, the earlier one in the document's
/// order decides it, and the later one is not asked: no binding is the
/// more specific. A request that no binding takes is declined under
/// `binding`, as a request of a model no binding names is.
#[test]
fn the_first_binding_that_takes_a_request_decides_it() {
    let wide_first = engine_of(
        r#"{"match":{"model":"m","prompt_tokens":{"min":10}},"profile":"first"},
           {"match":{"model":"m","prompt_tokens":{"min":1000}},"profile":"second"},
           {"match":{"model":"m"},"profile":"third"}"#,
    );
    let narrow_first = engine_of(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1000}},"profile":"second"},
           {"match":{"model":"m","prompt_tokens":{"min":10}},"profile":"first"},
           {"match":{"model":"m"},"profile":"third"}"#,
    );
    for (tokens, wide, narrow) in [(5, 2, 2), (500, 0, 0), (2000, 0, 1)] {
        assert_eq!(decided_by(&wide_first, "m", tokens), Some(wide), "{tokens}");
        assert_eq!(
            decided_by(&narrow_first, "m", tokens),
            Some(narrow),
            "{tokens}"
        );
    }

    let alone =
        engine_of(r#"{"match":{"model":"m","prompt_tokens":{"min":1000}},"profile":"first"}"#);
    assert_eq!(decided_by(&alone, "m", 1000), Some(0));
    assert_eq!(decided_by(&alone, "m", 999), None);
    assert_eq!(decided_by(&alone, "other", 1000), None);
}

/// A question asked of a model alone is answered where one binding takes
/// the model's every request, and as for a model no binding names where
/// the first binding that names it asks a fact of the request. What a
/// host feeds such a model is the union over the bindings its requests
/// can take, with the prompt's size the field reads. The document's own
/// summaries hold the size too, so a host that reads a prompt only where
/// a document sizes requests reads it.
#[test]
fn a_question_of_a_model_alone_is_answered_where_one_binding_takes_its_every_request() {
    let engine = engine_of(BY_SIZE);
    assert!(engine.binding("chat-1", Phase::Single).is_none());
    assert_eq!(engine.binding_position("chat-1", Phase::Single), None);
    assert_eq!(engine.binding_position("embed-1", Phase::Single), Some(2));
    assert_eq!(
        engine
            .profile_for("embed-1", Phase::Single)
            .map(|(at, _)| at),
        Some(2)
    );

    let chat = engine.needs_for("chat-1", Phase::Single);
    assert!(chat.prompt_size && chat.loads, "{chat:?}");
    let embed = engine.needs_for("embed-1", Phase::Single);
    assert!(!embed.prompt_size && !embed.loads, "{embed:?}");
    assert!(engine.needs().prompt_size);
    assert!(engine.needs_for_phase(Phase::Single).prompt_size);

    // The same three profiles under bindings that state no request field
    // size no request.
    let plain = engine_of(
        r#"{"match":{"model":"chat-*"},"profile":"second"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert!(!plain.needs().prompt_size);
    assert_eq!(plain.binding_position("chat-1", Phase::Single), Some(0));
}

/// No pick alone decides a place whose first binding asks a fact of the
/// request: a pick reads no request. The place's answer names that
/// binding's profile and the match, and the document's first such place
/// is named the same way. A place of the same document whose one binding
/// takes every request is still one pick's.
#[test]
fn a_place_whose_binding_matches_by_the_request_is_not_one_picks() {
    let mut turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    let mut sized = turns.bindings[0].clone();
    sized.matcher.model = "chat-*".to_owned();
    sized.matcher.prompt_tokens = serde_json::from_str(r#"{"min":4096}"#).ok();
    assert!(sized.matcher.prompt_tokens.is_some());
    turns.bindings.insert(0, sized);
    let engine = turns.validate().expect("the document validates");

    let in_the_way = InTheWay::RequestMatch;
    assert_eq!(
        engine.place_for("chat-1", Phase::Single),
        Place::NotAlone {
            profile: "round_robin",
            in_the_way
        }
    );
    let named = NotAlone {
        model: "chat-*",
        phase: Phase::Single,
        profile: "round_robin",
        in_the_way,
    };
    assert_eq!(engine.not_alone(), Some(named));
    assert_eq!(
        in_the_way.to_string(),
        "the binding's match on a fact of the request"
    );
    let other = engine.place_for("embed-1", Phase::Single);
    assert!(matches!(other, Place::Alone(_)), "{other:?}");
    assert_eq!(
        engine.place_for("chat-1", Phase::Single),
        engine.place_for("chat-2", Phase::Single)
    );
}

/// The engine of a document that states a request field holds a table
/// with no place in it, and what each binding asks beside it. The engine
/// of a document that states none holds what it held: no table where it
/// walks its bindings, and a table that asks nothing where more of them
/// name an id.
#[test]
fn a_document_that_states_no_request_field_keeps_its_lookup() {
    let asking = engine_of(BY_SIZE);
    let table = asking.by_model.as_deref().expect("a table");
    assert!(table.ids.is_empty() && table.places.is_empty() && table.patterns.is_empty());
    let asked: Vec<bool> = table
        .asked
        .iter()
        .map(|asks| !asks.asks_nothing())
        .collect();
    assert_eq!(asked, [true, false, false]);

    let walked = engine_of(r#"{"match":{"model":"*"},"profile":"third"}"#);
    assert!(walked.by_model.is_none());

    let ids = ["a", "b", "c", "d", "e"]
        .map(|id| format!(r#"{{"match":{{"model":"{id}"}},"profile":"second"}}"#))
        .join(",");
    let tabled = engine_of(&ids);
    let table = tabled.by_model.as_deref().expect("a table of ids");
    assert!(table.asked.is_empty() && table.ids.len() == 5);
    assert_eq!(tabled.binding_position("d", Phase::Single), Some(3));
    assert_eq!(tabled.binding_position("z", Phase::Single), None);
    assert_eq!(decided_by(&tabled, "d", 9), Some(1));
    assert_eq!(decided_by(&tabled, "z", 9), None);
}

/// What this build lacks beside a binding that matches by a prompt's
/// size is refused by its own path, on whichever binding states it: a
/// plan of several sides, a routing key, a sessions rule and a shadow,
/// and a profile that reads who holds a prompt or a hash ring. A document
/// that states no request field takes each of them as before.
#[test]
fn what_is_not_built_beside_a_request_match_is_refused_by_its_path() {
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first"}"#;
    let refused = |bindings: &str| match document(bindings).validate() {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("validated as {other:?}"),
    };
    let beside = |binding: &str| refused(&format!("{sized},{binding}"));
    for (binding, path, what) in [
        (
            r#"{"plan":"pd-pair","profiles":{"prefill":"second","decode":"second"}}"#,
            "bindings[1].plan",
            "a plan of several sides in a document that matches by a prompt's size",
        ),
        (
            r#"{"profile":"second","routing_key":{"sources":[{"header":"x-routing-key"}]}}"#,
            "bindings[1].routing_key",
            "a routing key in a document that matches by a prompt's size",
        ),
        (
            r#"{"profile":"second","shadow":"third"}"#,
            "bindings[1].shadow",
            "a shadow in a document that matches by a prompt's size",
        ),
    ] {
        assert_eq!(beside(binding), (path.to_owned(), what), "{binding}");
        assert!(document(binding).validate().is_ok(), "{binding}");
    }

    let ruled = |bindings: &str| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-session-id".to_owned()];
        document
    };
    let sessions = r#"{"profile":"second","sessions":{"sticky_header":"x-session-id"}}"#;
    assert_eq!(
        ruled(&format!("{sized},{sessions}")).validate().err(),
        Some(SpecError::NotInBuild {
            path: "bindings[1].sessions".to_owned(),
            what: "a sessions rule in a document that matches by a prompt's size",
        })
    );
    assert!(ruled(sessions).validate().is_ok());

    // A profile that reads a hash ring, bound or not.
    let mut ring = document(sized);
    let hashing = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let profile = hashing.profiles.into_values().next().expect("its profile");
    ring.profiles.insert("ring".to_owned(), profile);
    assert_eq!(
        ring.validate().err(),
        Some(SpecError::NotInBuild {
            path: "profiles.ring".to_owned(),
            what: "a stage that reads who holds a prompt, or a hash ring, in a document that matches by a prompt's size",
        })
    );
}
