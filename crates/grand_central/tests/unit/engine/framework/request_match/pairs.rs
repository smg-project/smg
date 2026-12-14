//! The cases of the `pd-pair` plan beside a binding that asks a fact of the
//! request: which binding a pair's first decision runs under, what a decode
//! decided after its prefill reads of its binding, what a question of the
//! pair's model alone answers, and what a document's check holds a model's
//! pair bindings to.

use super::*;
#[cfg(feature = "in-process")]
use crate::engine::framework::FollowsBy;
use crate::{
    document::spec::PRESETS,
    engine::{decision::Target, framework::PairPools, DecodeVerdict},
    stages::Lifecycle,
    tracking::lease::{Lease, Side},
};

mod epd;

/// Long prompts of the `chat-` models pair under the prefill profile
/// `first`, and their other requests under `second`. Both name the decode
/// profile `third`.
const PAIRS_BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"third"}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"third"}}"#;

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

/// The shadow word a pair's decision leaves its sides, for a request of
/// `tokens` token ids for the model `m`: the word of the binding at the
/// place the decision kept in its scratch ([`Engine::shadow_found`]), and
/// whether it names shadows by side. The decision is a first one, or a
/// decode call behind its prefill (`again`), over three prefills and
/// three decodes that all pair. It is made on `scratch`, which a case
/// hands to each of its calls in turn: a decision reads no place that the
/// one before it left there. The scratch's own word says whether a place
/// is kept, by one read ([`Scratch::sides_shadowed`]): it is held to the
/// word read at the place.
#[cfg(feature = "in-process")]
fn kept_word(
    engine: &Engine,
    scratch: &mut Scratch,
    tokens: u32,
    again: bool,
) -> Option<(u32, bool)> {
    use crate::engine::framework::ShadowRows;

    let (prefills, decodes) = (side(3), side(3));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let facts = sized("m", tokens);
    let _decided = if again {
        let held = prefills[0].id;
        engine.decide_decode(&facts, &pool, pools, held, None, &cx, scratch)
    } else {
        engine.decide_pair(&facts, &pool, pools, &cx, &cx, scratch)
    };
    let word = engine.shadow_found(scratch);
    assert_eq!(scratch.sides_shadowed(), word.is_some(), "{tokens} {again}");
    word.map(|(at, rows)| (at, rows == ShadowRows::Sides))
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

/// A decode decided after its prefill runs under the binding its call's
/// request takes. The model's pair bindings name one decode profile, so
/// the call runs it whatever size the call states: one that names the
/// other binding too. The call's trace names that decode profile.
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

/// Long prompts of the `chat-` models pair under a canary that takes every
/// pair of theirs. The models' other requests pair under a canary by a
/// header, which no request of these cases carries: it takes none of them.
/// Both canaries name the decode profile `third`, and both bindings the
/// decode profile `second`.
const CANARY_BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
     "canary":{"profile":{"decode":"third"},"percent":100}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"},
     "canary":{"profile":{"decode":"third"},"header":{"name":"x-canary"}}}"#;

/// The two bindings of [`CANARY_BY_SIZE`] the other way round: the first
/// the models' requests can take names the canary by a header.
const CANARY_BEHIND: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"max":4095}},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"},
     "canary":{"profile":{"decode":"third"},"header":{"name":"x-canary"}}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
     "canary":{"profile":{"decode":"third"},"percent":100}}"#;

/// Long prompts of the `chat-` models pair under a canary that takes every
/// pair of theirs and names a prefill profile alone: its pairs' decode side
/// is the bindings' own profile, `second`. The models' other requests pair
/// under a binding that names no canary.
#[cfg(feature = "in-process")]
const PREFILL_CANARY_BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
     "canary":{"profile":{"prefill":"third"},"percent":100}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"}}"#;

/// The engine of `bindings` over a catalog that says a later decode is
/// handed its pair's first decision: a pair's binding names a canary there.
/// The document's view lists the header a canary of these cases asks.
fn canaried(bindings: &str) -> Engine {
    let says = StageRegistry::builtin().following_first_decisions();
    let mut document = document(bindings);
    document.view.headers = vec!["x-canary".to_owned()];
    let engine = document.validate_in(&says, &[]);
    engine.expect("the document validates")
}

/// A caller that holds the pair hands what the pair says, and the decode
/// decided again asks no canary, whatever binding its own request finds. A
/// pair its canary took runs the canary's decode profile whatever size the
/// later call states. A pair its canary left runs the binding's own, also
/// where the later call states a size the other binding takes, whose canary
/// takes every pair. The profile is read off the canary of the binding the
/// later call's request finds: the canaries of each document here name one
/// decode profile, so the size the call states changes none. A binding that
/// names no canary runs its own decode profile there, so beside a canary
/// that names a prefill profile alone the pair's decode is the bindings'
/// own profile under either binding. The model alone answers that one
/// profile for a canary's pair.
#[cfg(feature = "in-process")]
#[test]
fn a_held_pairs_later_decode_follows_its_pair_whatever_size_its_call_states() {
    for (bindings, canarys) in [
        (CANARY_BY_SIZE, 2),
        (CANARY_BEHIND, 2),
        (PREFILL_CANARY_BY_SIZE, 1),
    ] {
        let engine = canaried(bindings);
        assert_eq!(engine.canary_decode("chat-1"), Some(canarys), "{bindings}");
        let (prefills, decodes) = (side(3), side(3));
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let pools = || PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        for (first, under) in [(4096, true), (9, false)] {
            let mut scratch = Scratch::new();
            let facts = sized("chat-1", first);
            let decided = engine.decide_pair(&facts, &pool, pools(), &cx, &cx, &mut scratch);
            let pick = decided.pick().expect("a pair");
            let target = pick.targets.first().expect("a target");
            let said = target.pair.expect("a pair's target").decode_placing;
            assert_eq!(said.under_canary(), under, "{first} token ids");
            let held = (target.id, None, FollowsBy::Pair(under));

            for again in [4096, 9] {
                let facts = sized("chat-1", again);
                let called = engine.decode_again(&facts, &pool, pools(), held, &cx, &mut scratch);
                let pick = called.pick().expect("a decode");
                let profile = if under { canarys } else { 1 };
                assert_eq!(pick.trace.profile, profile, "{first} then {again}");
                let target = pick.targets.first().expect("a target");
                let said = target.pair.expect("a pair's target").decode_placing;
                // The call's own byte says what decided it: a canary where
                // the binding its request finds names one.
                let named = canarys == 2 || again == 4096;
                assert_eq!(said.under_canary(), under && named, "{first} then {again}");
            }
        }
    }
    // A model whose pair bindings name no canary is answered its bindings'
    // own decode profile, as a decode decided again runs there. A model no
    // pair binding names has none.
    let plain = engine_of(PAIRS_BY_SIZE);
    assert_eq!(plain.canary_decode("chat-1"), Some(2));
    assert_eq!(plain.canary_decode("embed-1"), None);
}

/// Long prompts of the `chat-` models pair under a canary that takes every
/// pair of theirs and names the decode profile `third`. The models' other
/// requests pair under a canary that takes every pair of theirs too, and
/// names the decode profile `first`. Both bindings name the decode profile
/// `second` as their own.
#[cfg(feature = "in-process")]
const CANARY_DECODES_BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
     "canary":{"profile":{"decode":"third"},"percent":100}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"},
     "canary":{"profile":{"decode":"first"},"percent":100}}"#;

/// The first binding of [`CANARY_DECODES_BY_SIZE`] ahead of one that names
/// no canary: the models' other requests pair under the bindings' own
/// decode profile, `second`.
#[cfg(feature = "in-process")]
const CANARY_DECODE_BESIDE_NONE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
     "canary":{"profile":{"decode":"third"},"percent":100}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"}}"#;

/// [`CANARY_DECODE_BESIDE_NONE`] with a decode profile of its own for each
/// binding: long prompts pair under `first`, and the models' other
/// requests under `second`.
#[cfg(feature = "in-process")]
const CANARY_OVER_TWO_DECODES: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"first"},
     "canary":{"profile":{"decode":"third"},"percent":100}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"}}"#;

/// Long prompts of the `chat-` models pair under the decode profile `first`
/// and no canary. The models' other requests pair under the decode profile
/// `second` and a canary that takes every pair of theirs, whose decode
/// profile is the long prompts' own, `first`.
#[cfg(feature = "in-process")]
const CANARY_OF_THE_FIRST_DECODE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"first"}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"},
     "canary":{"profile":{"decode":"first"},"percent":100}}"#;

/// Two models' pair bindings in one document. The two of the `chat-`
/// models name no canary, and the decode profiles `second` and `third` as
/// their own. The two of the `code-` models name a canary each, and both
/// canaries name the decode profile `third`.
#[cfg(feature = "in-process")]
const CANARIES_BESIDE_ANOTHER_MODEL: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"second"}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"third"}},
    {"match":{"model":"code-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
     "canary":{"profile":{"decode":"third"},"percent":100}},
    {"match":{"model":"code-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"second"},
     "canary":{"profile":{"decode":"third"},"percent":100}}"#;

/// A fact of the request chooses a canary's decode profile. Two bindings
/// one request can be taken by name a canary's decode profile each, or one
/// names a canary's and the other no canary. A later decode of a pair a
/// canary took runs the canary's decode profile of the binding its own
/// call's request finds. A call that states the facts of the pair's first
/// decision finds that decision's binding, and so the canary that took the
/// pair. A call that states other facts runs the other binding's canary's,
/// or that binding's own profile where it names no canary. A pair no canary
/// took runs the own profile of the binding its call finds.
///
/// The profile that ran such a pair's decode side is asked by the pair's
/// request, and of no model alone: a binding that names no canary answers
/// its own there.
///
/// Beside a canary the two bindings may name a decode profile each of their
/// own too. A pair no canary took then runs the own profile of the binding
/// its call finds, and no model alone answers that profile. Where the
/// canary's decode profile is the other binding's own, the two name one
/// profile for a canary's pair, and the model alone answers it.
///
/// Two bindings that name no canary hold no canary's pair, so a decode
/// profile each of their own is no such question. Another model's
/// canaries, which name one decode profile, are still answered by the
/// model alone.
#[cfg(feature = "in-process")]
#[test]
fn a_fact_of_the_request_chooses_a_canarys_decode_profile() {
    let apart = canaried(CANARIES_BESIDE_ANOTHER_MODEL);
    assert_eq!(apart.canary_decode("code-1"), Some(2));
    assert_eq!(apart.decode_profile_of("chat-1"), None);
    // The decode profile a canary's pair runs under the long prompts'
    // binding and under the other, by position, and whether the other
    // names a canary: one that takes every pair of its binding. Then the
    // own decode profile of the long prompts' binding: the other's own is
    // `second`.
    for (bindings, long, short, both, own) in [
        (CANARY_DECODES_BY_SIZE, 2, 0, true, 1),
        (CANARY_DECODE_BESIDE_NONE, 2, 1, false, 1),
        (CANARY_OVER_TWO_DECODES, 2, 1, false, 0),
    ] {
        let engine = canaried(bindings);
        assert_eq!(engine.canary_decode("chat-1"), None, "{bindings}");
        for (tokens, canarys) in [(4096, long), (9, short)] {
            let by_request = engine.canary_decode_by(&sized("chat-1", tokens));
            assert_eq!(by_request, Some(canarys), "{bindings}: {tokens}");
        }
        // The model answers the bindings' own decode profile where it is
        // one, and none where they name two.
        let of_model = engine.decode_profile_of("chat-1");
        assert_eq!(of_model, (own == 1).then_some(1), "{bindings}");
        let (prefills, decodes) = (side(3), side(3));
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let pools = || PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        for (first, under) in [(4096, true), (9, both)] {
            let mut scratch = Scratch::new();
            let facts = sized("chat-1", first);
            let decided = engine.decide_pair(&facts, &pool, pools(), &cx, &cx, &mut scratch);
            let pick = decided.pick().expect("a pair");
            let target = pick.targets.first().expect("a target");
            let said = target.pair.expect("a pair's target").decode_placing;
            assert_eq!(said.under_canary(), under, "{bindings}: {first}");
            let held = (target.id, None, FollowsBy::Pair(under));

            for (again, canarys, plain) in [(4096, long, own), (9, short, 1)] {
                let facts = sized("chat-1", again);
                let called = engine.decode_again(&facts, &pool, pools(), held, &cx, &mut scratch);
                let pick = called.pick().expect("a decode");
                let profile = if under { canarys } else { plain };
                assert_eq!(
                    pick.trace.profile, profile,
                    "{bindings}: {first} then {again}"
                );
            }
        }
    }
    // A canary behind a binding that names none, of that binding's own
    // decode profile: the two name one profile for a canary's pair, so the
    // model alone answers it, though their own decode profiles are two.
    let behind = canaried(CANARY_OF_THE_FIRST_DECODE);
    assert_eq!(behind.canary_decode("chat-1"), Some(0));
    assert_eq!(behind.decode_profile_of("chat-1"), None);
}

/// The engine's two entries hold no pair. They find their binding by the
/// call's own request and ask that binding's canary again. A call that
/// finds the binding whose canary takes every pair is the canary's, by the
/// first decision's seed or by its own key. A call that finds the other
/// binding asks that one's canary, by a header it does not carry, and is
/// the binding's own, though the first canary would take that seed and
/// that key. So a host that states another size at the later call may meet
/// another binding's canary. A call with no key and no seed is the
/// binding's own, as under a model's one pair binding.
#[test]
fn a_call_that_holds_no_pair_asks_the_canary_of_the_binding_its_request_finds() {
    for bindings in [CANARY_BY_SIZE, CANARY_BEHIND] {
        let engine = canaried(bindings);
        let (prefills, decodes) = (side(3), side(3));
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let pools = || PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let mut scratch = Scratch::new();
        let facts = sized("chat-1", 4096);
        let decided = engine.decide_pair(&facts, &pool, pools(), &cx, &cx, &mut scratch);
        let pick = decided.pick().expect("a pair");
        let held = pick.targets.first().expect("a target").id;
        let seed = pick.trace.seed;

        for (again, profile) in [(4096, 2), (9, 1)] {
            let facts = sized("chat-1", again);
            let called = engine.decide_decode_held(
                &facts,
                &pool,
                pools(),
                held,
                None,
                seed,
                &cx,
                &mut scratch,
            );
            let pick = called.pick().expect("a decode by the seed");
            assert_eq!(
                pick.trace.profile, profile,
                "{bindings}: {again} by the seed"
            );

            let keyed = RequestFacts {
                session_key: Identity::hashed(7),
                ..sized("chat-1", again)
            };
            let called =
                engine.decide_decode(&keyed, &pool, pools(), held, None, &cx, &mut scratch);
            let pick = called.pick().expect("a decode by the key");
            assert_eq!(
                pick.trace.profile, profile,
                "{bindings}: {again} by the key"
            );
        }
        let called = engine.decide_decode(&facts, &pool, pools(), held, None, &cx, &mut scratch);
        let pick = called.pick().expect("a decode with no key");
        assert_eq!(pick.trace.profile, 1, "{bindings}: no key and no seed");
    }
}

/// Long prompts of the `chat-` models pair under the decode profile
/// `first`, and their other requests under `third`. Both name the prefill
/// profile `second`.
const DECODES_BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"first"}},
    {"match":{"model":"chat-*"},
     "plan":"pd-pair","profile":{"prefill":"second","decode":"third"}}"#;

/// A fact of the request chooses a pair's decode profile. A decode decided
/// after its prefill runs the decode profile of the binding its call's
/// request takes, which may be another than the one its first decision
/// ran: the call's trace names it. The profile that picked a pair's decode
/// side is asked by the pair's request, and of no model alone.
#[test]
fn a_fact_of_the_request_chooses_a_pairs_decode_profile() {
    let engine = engine_of(DECODES_BY_SIZE);
    let (prefills, decodes) = (side(3), side(3));
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let pools = || PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    for (first, again, decode) in [(4096, 4096, 0), (9, 9, 2), (4096, 9, 2), (9, 4096, 0)] {
        let mut scratch = Scratch::new();
        let facts = sized("chat-1", first);
        let decided = engine.decide_pair(&facts, &pool, pools(), &cx, &cx, &mut scratch);
        let pick = decided.pick().expect("a pair");
        assert_eq!(pick.trace.profile, 1, "{first} token ids");
        let held = pick.targets.first().expect("a target").id;

        let facts = sized("chat-1", again);
        let called = engine.decide_decode(&facts, &pool, pools(), held, None, &cx, &mut scratch);
        let pick = called.pick().expect("a decode");
        assert_eq!(pick.trace.profile, decode, "{first} then {again} token ids");
    }
    #[cfg(feature = "in-process")]
    {
        assert_eq!(engine.decode_profile_of("chat-1"), None);
        assert_eq!(engine.decode_profile_by(&sized("chat-1", 4096)), Some(0));
        assert_eq!(engine.decode_profile_by(&sized("chat-1", 9)), Some(2));
    }
}

/// The profile that picked a pair's decode side is answered for a model
/// alone by the first binding its requests can take, under a document no
/// two pair bindings of which name a decode profile each for one request:
/// no request is asked for it. Here the two bindings of the `chat-` models
/// name `third` and the two of the `code-` models name `first`, and no
/// request can be taken by one of each. With a decode profile of its own
/// on the long `code-` prompts' binding, a fact of the request chooses
/// one: under that document a model alone is answered `None`, and a
/// pair's request says which decided it.
#[cfg(feature = "in-process")]
#[test]
fn a_models_decode_profile_is_its_first_bindings_where_no_request_chooses_one() {
    let stated = |long: &str| {
        engine_of(&format!(
            r#"{PAIRS_BY_SIZE},
               {{"match":{{"model":"code-*","prompt_tokens":{{"min":4096}}}},
                "plan":"pd-pair","profile":{{"prefill":"second","decode":"{long}"}}}},
               {{"match":{{"model":"code-*"}},
                "plan":"pd-pair","profile":{{"prefill":"second","decode":"first"}}}}"#
        ))
    };
    let alike = stated("first");
    assert_eq!(alike.decode_profile_of("chat-1"), Some(2));
    assert_eq!(alike.decode_profile_of("code-1"), Some(0));
    let apart = stated("third");
    assert_eq!(apart.decode_profile_of("chat-1"), None);
    assert_eq!(apart.decode_profile_of("code-1"), None);
    for (model, tokens, decode) in [("chat-1", 9, 2), ("code-1", 4096, 2), ("code-1", 9, 0)] {
        let asked = sized(model, tokens);
        assert_eq!(apart.decode_profile_by(&asked), Some(decode), "{model}");
    }
}

/// What a host asks of a pair's decode side ahead of a request is answered
/// for every pair binding the model's requests can take: the union of what
/// each one's decode profile reads. The answer carries load reports
/// whichever pair binding stands first. Two pair bindings that name one
/// decode profile answer as one binding does.
#[test]
fn a_pairs_decode_side_is_answered_for_each_decode_profile_of_its_model() {
    let ahead = |long: &str, rest: &str| {
        engine_of(&format!(
            r#"{{"match":{{"model":"chat-*","prompt_tokens":{{"min":4096}}}},
                "plan":"pd-pair","profile":{{"prefill":"second","decode":"{long}"}}}},
               {{"match":{{"model":"chat-*"}},
                "plan":"pd-pair","profile":{{"prefill":"second","decode":"{rest}"}}}}"#
        ))
    };
    for (long, rest, loads) in [
        ("first", "third", true),
        ("third", "first", true),
        ("first", "first", true),
        ("third", "third", false),
        ("second", "third", false),
    ] {
        let engine = ahead(long, rest);
        let needs = engine.needs_for("chat-1", Phase::Decode);
        assert_eq!(needs.loads, loads, "{long} and {rest}");
        let (read, _, _) = engine.reads_for("chat-1", Phase::Decode);
        assert_eq!(read.loads, loads, "{long} and {rest}");
        // The prefill's answer holds no decode profile's needs.
        assert!(!engine.needs_for("chat-1", Phase::Prefill).loads);
        // A model no binding names is answered nothing.
        assert!(!engine.needs_for("embed-1", Phase::Decode).loads);
    }
}

/// A host writes its rows for a decode decision where the profile that
/// decides it shows its rows to a plugin. A model's pair bindings may name
/// a decode profile each, and the word asked of the model alone is true
/// where one of them shows its rows, whichever binding stands first: the
/// host then writes its rows for every decode decision of the model. Where
/// none shows its rows the word is false, and the prefill's word holds no
/// decode profile's.
#[test]
fn a_pairs_decode_side_shows_its_rows_where_one_decode_profile_of_its_model_does() {
    #[derive(Debug)]
    struct Shown;

    impl DecisionScope for Shown {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl Lifecycle for Shown {}

    impl Filter for Shown {
        fn name(&self) -> &'static str {
            "shown"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown", || Box::new(Shown))
        .expect("the stage's name is free");
    let engine = |long: &str, rest: &str| {
        let mut spec = document(&format!(
            r#"{{"match":{{"model":"chat-*","prompt_tokens":{{"min":4096}}}},
                "plan":"pd-pair","profile":{{"prefill":"second","decode":"{long}"}}}},
               {{"match":{{"model":"chat-*"}},
                "plan":"pd-pair","profile":{{"prefill":"second","decode":"{rest}"}}}}"#
        ));
        let shown = serde_json::from_str(r#"{"filter":["shown"],"pick":"random"}"#);
        spec.profiles
            .insert("shown".to_owned(), shown.expect("a profile"));
        spec.validate_in(&catalog, &[])
            .expect("the document validates")
    };
    for (long, rest, shows) in [
        ("shown", "third", true),
        ("third", "shown", true),
        ("third", "first", false),
    ] {
        let engine = engine(long, rest);
        let (_, shown, _) = engine.reads_for("chat-1", Phase::Decode);
        assert_eq!(shown, shows, "{long} and {rest}");
        let (_, prefill, _) = engine.reads_for("chat-1", Phase::Prefill);
        assert!(!prefill, "{long} and {rest}");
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
        for side in [Phase::Prefill, Phase::Decode] {
            assert!(!engine.side_reads_sent("chat-1", side), "{side:?}");
            assert_eq!(engine.pool_record_for("chat-1", side), None, "{side:?}");
        }
    }
    let prefill = engine.needs_for("chat-1", Phase::Prefill);
    assert!(prefill.prompt_size && prefill.loads, "{prefill:?}");
}

/// What a host feeds a model's workers holds what the canary of each pair
/// binding reads. The decode phase carries the union of their decode sides.
/// The decode phase includes load reports even when only the later canary
/// reads them. The prefill phase also includes each canary's needs.
#[test]
fn a_models_reads_hold_what_each_pair_bindings_canary_reads() {
    let engine = |sized: &str, rest: &str| {
        canaried(&format!(
            r#"{{"match":{{"model":"chat-*","prompt_tokens":{{"min":4096}}}},
                "plan":"pd-pair","profile":{{"prefill":"second","decode":"third"}}{sized}}},
               {{"match":{{"model":"chat-*"}},
                "plan":"pd-pair","profile":{{"prefill":"third","decode":"third"}}{rest}}}"#
        ))
    };
    // Neither binding reads a load report.
    let plain = engine("", "");
    assert!(!plain.needs_for("chat-1", Phase::Prefill).loads);
    assert!(!plain.needs_for("chat-1", Phase::Decode).loads);
    // The later pair binding's canary alone names a prefill profile, which
    // reads them: the prefill phase reads them.
    let behind = engine(
        "",
        r#","canary":{"profile":{"prefill":"first"},"percent":5}"#,
    );
    assert!(behind.needs_for("chat-1", Phase::Prefill).loads);
    // Each pair binding's canary names the decode profile that reads them:
    // the decode phase reads them.
    let decode = r#","canary":{"profile":{"decode":"first"},"percent":5}"#;
    let both = engine(decode, decode);
    assert!(both.needs_for("chat-1", Phase::Decode).loads);
    // The later pair binding's canary alone names it: the decode phase
    // reads them still.
    let later = engine("", decode);
    assert!(later.needs_for("chat-1", Phase::Decode).loads);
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
            "plan":"pd-pair","profile":{"prefill":"long","decode":"tail"}},
           {"match":{"model":"chat-*"},
            "plan":"pd-pair","profile":{"prefill":"short","decode":"tail"}}"#,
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
const PAIR: &str = r#""plan":"pd-pair","profile":{"prefill":"second","decode":"third"}"#;

/// The bindings one model's requests can take state alike what a host asks
/// of a pair ahead of a request's facts: one plan and one overload block.
/// A field that differs is refused by its path on the later binding, with
/// the place of the earlier one. Their `match` and their two profiles
/// differ freely, and so does their sessions rule under a host that keys a
/// request by its own binding.
#[test]
fn a_models_pair_bindings_differ_in_match_profiles_and_sessions_rule_alone() {
    let stock = StageRegistry::builtin();
    let rest = r#"{"match":{"model":"m"},"plan":"pd-pair",
        "profile":{"prefill":"first","decode":"third"}}"#;
    let alike = format!("{{{SIZED},{PAIR}}},{rest}");
    assert!(document(&alike).validate().is_ok(), "{alike}");
    // A decode profile of its own on the later binding: each of a pair's
    // decisions runs the decode profile of its request's own binding.
    let other = r#"{"match":{"model":"m"},"plan":"pd-pair",
        "profile":{"prefill":"second","decode":"first"}}"#;
    let decodes = format!("{{{SIZED},{PAIR}}},{other}");
    assert!(document(&decodes).validate().is_ok(), "{decodes}");

    for (later, path, what) in [
        (
            r#"{"match":{"model":"m"},"profile":"second"}"#,
            "bindings[1].plan",
            "a single plan behind a plan chosen by a fact of the request",
        ),
        (
            concat!(
                r#"{"match":{"model":"m"},"plan":"pd-pair","#,
                r#""profile":{"prefill":"second","decode":"third"},"#,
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
    // The first of those refusals says its cure, and the cure loads. Behind
    // the pair's binding that asks, one that asks nothing takes the rest of
    // the model's pairs first, and the single binding behind the two shares
    // no request with the one that asks.
    let behind = "a single plan behind a plan chosen by a fact of the request";
    assert_eq!(
        differs("bindings[1].plan", behind, 0).to_string(),
        concat!(
            "bindings[1].plan: a single plan behind a plan chosen by a fact of the request ",
            "is not in this build: it differs from that of bindings[0], ",
            "which takes requests of the same model: behind that binding, write one ",
            "of the same plan, overload block and models that asks no fact of the request"
        )
    );
    // The binding that asks with `theirs` behind its profiles, and the one
    // written behind it for `model` with `own` behind its.
    let between = |model: &str, theirs: &str, own: &str| {
        format!(
            r#"{{{SIZED},{PAIR}{theirs}}},{{"match":{{"model":"{model}"}},{PAIR}{own}}},
               {{"match":{{"model":"m"}},"profile":"second"}}"#
        )
    };
    let cured = between("m", "", "");
    let validated = document(&cured).validate();
    assert!(validated.is_ok(), "{cured}: {:?}", validated.err());
    // One of another model between the two takes none of the model's
    // pairs, and the single binding is refused as before.
    assert_eq!(
        refusal(&between("other", "", ""), &stock),
        differs("bindings[2].plan", behind, 0)
    );
    // The one written between the two shares a request with the binding
    // that asks, so it states that binding's overload block: the same
    // block loads, and one left out is refused by that field's path.
    let block = r#","overload":{"shed_when_all_vetoed":true}"#;
    let validated = document(&between("m", block, block)).validate();
    assert!(validated.is_ok(), "{:?}", validated.err());
    let overload = "an overload block chosen by a fact of the request under the pd-pair plan";
    assert_eq!(
        refusal(&between("m", block, ""), &stock),
        differs("bindings[1].overload", overload, 0)
    );
    // A binding of one profile that asks, ahead of a pair's.
    let single = format!(r#"{{{SIZED},"profile":"first"}},{{"match":{{"model":"m"}},{PAIR}}}"#);
    let plan = "a plan chosen by a fact of the request";
    assert_eq!(
        refusal(&single, &stock),
        differs("bindings[1].plan", plan, 0)
    );
    // The refusal says the two bindings and what is not built.
    assert_eq!(
        differs("bindings[1].plan", plan, 0).to_string(),
        concat!(
            "bindings[1].plan: a plan chosen by a fact of the request ",
            "is not in this build: it differs from that of bindings[0], ",
            "which takes requests of the same model"
        )
    );
    assert_eq!(
        differs("bindings[1].plan", plan, 0).field_path(),
        "bindings[1].plan"
    );
}

/// A model's pair bindings list labels of their own: each of a pair's
/// decisions holds its sides to the labels of its request's own binding,
/// so the labels are asked of no model ahead of a request's facts. A later
/// binding of the `pd-pair` plan lists the same labels in another order,
/// others, or none, and the mask a pair is held to is that of the binding
/// its request takes. A pair of a model no binding names is held to none.
#[cfg(feature = "in-process")]
#[test]
fn a_models_pair_bindings_list_labels_of_their_own() {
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
    let rest = |labels: &str| {
        let profiles = r#""plan":"pd-pair","profile":{"prefill":"first","decode":"third"}"#;
        format!(r#"{{"match":{{"model":"m"}}{labels},{profiles}}}"#)
    };
    for (later, mask) in [
        (rest(r#","labels":["zone=a","tier=gold"]"#), 0b11),
        (rest(r#","labels":["tier=gold"]"#), 0b01),
        (rest(""), 0),
    ] {
        let engine = checked(&format!("{{{long},{PAIR}}},{later}"));
        let engine = engine.unwrap_or_else(|refused| panic!("{later}: {refused}"));
        let held = |model, tokens| engine.pair_labels_lent(&sized(model, tokens), &mut None);
        assert_eq!([held("m", 4096), held("m", 4095)], [0b11, mask], "{later}");
        assert_eq!(held("other", 4096), 0, "{later}");
    }
}

/// The canaries of the bindings one model's requests can take may name a
/// decode profile each. A decode decided again follows its pair for the
/// canary's word, whatever its own request states, and that request may
/// find another of those bindings than the pair's first decision did. A
/// pair a canary took is decided there by that binding's canary, and by its
/// own decode profile where it names none. A canary that leaves its decode
/// side out names its binding's own decode profile. A canary's share and
/// its prefill profile are its binding's own too. The document's check
/// takes each of these. The bindings' own decode profile is one here, and
/// two in [`two_decode_profiles_stand_beside_a_canary`].
#[test]
fn a_models_canaries_may_name_a_decode_profile_each() {
    let says = StageRegistry::builtin().following_first_decisions();
    let two = |sized: &str, rest: &str| {
        format!(r#"{{{SIZED},{PAIR}{sized}}},{{"match":{{"model":"m"}},{PAIR}{rest}}}"#)
    };
    let taken = |bindings: &str| {
        let validated = document(bindings).validate_in(&says, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
    };
    // The binding's own decode profile is `third`: `own` leaves the side to
    // it, `same` names it, and `other` names another.
    let own = r#","canary":{"profile":{"prefill":"first"},"percent":5}"#;
    let same = r#","canary":{"profile":{"decode":"third"},"percent":50}"#;
    let other = r#","canary":{"profile":{"decode":"first"},"percent":5}"#;
    // One binding names a canary and the other none, either way round: the
    // canary's pairs run the bindings' own decode profile.
    for canary in [own, same] {
        taken(&two(canary, ""));
        taken(&two("", canary));
    }
    // Both name one. Their decode profile is one, and their share and
    // their prefill profile are their own.
    taken(&two(own, same));
    taken(&two(
        other,
        r#","canary":{"profile":{"prefill":"first","decode":"first"},"percent":50}"#,
    ));
    // A binding of the `epd` plan that names no canary counts by its own
    // decode profile: two that share a request and name one decode profile
    // are taken, as before the rule. Their canaries are held in the plan's
    // own cases.
    let epd = r#""plan":"epd","profile":{"encode":"second","prefill":"second","decode":"third"}"#;
    taken(&format!(
        r#"{{{SIZED},{epd}}},{{"match":{{"model":"m"}},{epd}}}"#
    ));
    // A canary that names another decode profile stands beside a binding
    // that names none, and beside a canary of the bindings' own profile,
    // either way round: a fact of the request chooses the canary's decode
    // profile with the binding.
    let differ = [
        (other, ""),
        ("", other),
        (other, own),
        (own, other),
        (same, other),
    ];
    for (sized, rest) in differ {
        taken(&two(sized, rest));
    }
}

/// Two bindings of the `pd-pair` plan that one request can be taken by may
/// name a decode profile each, beside a canary too: whichever of the two
/// names the canary, and whatever decode profile the canary names. A pair
/// the canary left may be decided again under the other binding, and runs
/// that binding's own decode profile there. A pair a canary took runs the
/// canary's decode profile of the binding its call finds, and that
/// binding's own where it names none.
#[test]
fn two_decode_profiles_stand_beside_a_canary() {
    let says = StageRegistry::builtin().following_first_decisions();
    // The earlier binding's decode profile is `third`, the later's `first`.
    let two = |sized: &str, rest: &str| {
        let later = r#""plan":"pd-pair","profile":{"prefill":"second","decode":"first"}"#;
        format!(r#"{{{SIZED},{PAIR}{sized}}},{{"match":{{"model":"m"}},{later}{rest}}}"#)
    };
    let validated = document(&two("", "")).validate_in(&says, &[]);
    assert!(validated.is_ok(), "{:?}", validated.err());
    // `own` leaves the decode side to its binding. `first` and `third`
    // name the decode profile of the later binding and of the earlier.
    let own = r#","canary":{"profile":{"prefill":"first"},"percent":5}"#;
    let first = r#","canary":{"profile":{"decode":"first"},"percent":5}"#;
    let third = r#","canary":{"profile":{"decode":"third"},"percent":5}"#;
    for (sized, rest) in [(own, ""), ("", own), (first, ""), ("", third), (own, own)] {
        let bindings = two(sized, rest);
        let validated = document(&bindings).validate_in(&says, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
    }
}

/// Two bindings are held to the rule where one request can be taken by
/// either. A binding ahead of the later one that asks nothing and names
/// every model of either takes each such request first. Two bindings of
/// two models share no request. A single request passes over a pair binding.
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
    // The pair takes every pair request ahead of the sized single binding.
    validates(&format!(
        r#"{{"match":{{"model":"m"}},{PAIR}}},{{{SIZED},"profile":"first"}}"#
    ));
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
/// With one more of another overload block behind them, the refusal names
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
        r#""profile":{"prefill":"second","decode":"third"},"#,
        r#""overload":{"shed_when_all_vetoed":true}}"#
    );
    let refused = refusal(&format!("{alike},{other}"), &StageRegistry::builtin());
    let path = format!("bindings[{MANY}].overload");
    let what = "an overload block chosen by a fact of the request under the pd-pair plan";
    assert_eq!(refused, differs(&path, what, 0));
    let took = began.elapsed();
    assert!(took < std::time::Duration::from_secs(60), "{took:?}");
}

#[test]
fn a_pairs_side_reads_who_holds_a_prompt_beside_a_match() {
    for bindings in [PAIRS_BY_SIZE, DECODES_BY_SIZE] {
        for name in ["first", "second", "third"] {
            let spec = with_presets(bindings, &[(name, "cache_aware")]);
            spec.validate().expect("either side can read holders");
        }
    }
    let mut spec = with_presets(
        PAIRS_BY_SIZE,
        &[("first", "cache_aware"), ("third", "cache_aware")],
    );
    let mut alike = aware();
    alike.score.pop().expect("the last scorer reads no holders");
    spec.profiles.insert("second".to_owned(), alike);
    spec.validate().expect("the prefill profiles share rows");
}

#[test]
fn a_pairs_sides_find_their_warming_rows_beside_a_request_match() {
    let other = format!(r#"{{{SIZED},"profile":"first"}},{{"match":{{"model":"other"}},{PAIR}}}"#);
    let warmup = r#"{"score":["warmup-slice"],"pick":"best"}"#;
    for (bindings, model) in [
        (PAIRS_BY_SIZE, "chat-1"),
        (DECODES_BY_SIZE, "chat-1"),
        (other.as_str(), "other"),
    ] {
        let mut spec = document(bindings);
        for name in ["second", "third"] {
            let profile = serde_json::from_str(warmup).expect("a warmup profile");
            spec.profiles.insert(name.to_owned(), profile);
        }
        let engine = spec.validate().expect("both sides can read warming rows");
        for phase in [Phase::Prefill, Phase::Decode] {
            assert!(engine.warm_up_rule_for(model, phase).is_some(), "{phase:?}");
            assert_eq!(engine.pool_record_for(model, phase), None, "{phase:?}");
        }
    }
}

#[test]
fn a_second_holder_table_on_a_pairs_side_is_refused_at_the_later_binding() {
    let stock = StageRegistry::builtin();
    let by_profile = StageRegistry::builtin().reading_holders_by_profile();
    for (bindings, later, field) in [
        (PAIRS_BY_SIZE, "second", "bindings[1].profile.prefill"),
        (DECODES_BY_SIZE, "third", "bindings[1].profile.decode"),
    ] {
        let mut spec = with_presets(bindings, &[("first", "cache_aware")]);
        let mut apart = aware();
        apart.filter.truncate(1);
        spec.profiles.insert(later.to_owned(), apart);
        for catalog in [&stock, &by_profile] {
            let (path, what) = lacks_in(&spec, catalog).expect("two sets of rows");
            assert_eq!(path, field);
            assert!(what.contains("rows of its own"), "{what}");
        }
        spec.bindings[1].matcher.model = "embed-*".to_owned();
        spec.validate()
            .expect("different models have separate rows");
    }
}

fn matched_pair_with_canary(plan: &str, side: &str, profile: ProfileSpec) -> PolicySpec {
    pair_with_canary(SIZED, plan, side, profile)
}

fn pair_with_canary(matcher: &str, plan: &str, side: &str, profile: ProfileSpec) -> PolicySpec {
    let canary = serde_json::json!({"profile": {side: "trial"}, "percent": 5});
    let mut spec = document(&format!(r#"{{{matcher},{plan},"canary":{canary}}}"#));
    spec.profiles.insert("trial".into(), profile);
    spec
}

fn prefix_profile(source: &str, time: u32) -> ProfileSpec {
    let prefix = serde_json::json!({"source": source, "accounting_ttl_ms": time});
    let spec = serde_json::json!({"score": [{"prefix-affinity": prefix}], "pick": "best"});
    serde_json::from_value(spec).expect("a prefix profile")
}

#[test]
fn a_matched_pairs_canary_cannot_read_the_index_behind_a_side_that_reads_no_holders() {
    let catalog = StageRegistry::builtin().following_first_decisions();
    for (side, own) in [("prefill", "second"), ("decode", "third")] {
        let indexed = prefix_profile("index", 0);
        let mut spec = matched_pair_with_canary(PAIR, side, indexed.clone());
        let (path, what) = lacks_in(&spec, &catalog).expect("only the canary reads holders");
        assert_eq!(path, format!("bindings[0].canary.profile.{side}"));
        assert!(what.contains("affinity rows of its own"), "{what}");

        spec.profiles.insert(own.to_owned(), indexed);
        assert_eq!(lacks_in(&spec, &catalog), None, "{side}");
    }
}

#[test]
fn a_matched_epd_canary_cannot_read_the_index_on_any_side() {
    let catalog = StageRegistry::builtin().following_first_decisions();
    let epd = r#""plan":"epd","profile":{"encode":"first","prefill":"second","decode":"third"}"#;
    for side in ["encode", "prefill", "decode"] {
        let spec = matched_pair_with_canary(epd, side, prefix_profile("index", 0));
        let (path, _) = lacks_in(&spec, &catalog).expect("the canary needs a column");
        assert_eq!(path, format!("bindings[0].canary.profile.{side}"));
    }
}

#[test]
fn a_pairs_canary_must_share_its_sides_accounting_time_with_or_without_a_match() {
    let catalog = StageRegistry::builtin().following_first_decisions();
    let sides = [("prefill", "second"), ("decode", "third")];
    let matchers = [SIZED, r#""match":{"model":"m"}"#];
    for ((side, own), matcher) in sides.into_iter().flat_map(|s| matchers.map(|m| (s, m))) {
        for source in ["merged", "index", "predictor"] {
            let base = prefix_profile(source, 250);
            let mut spec = pair_with_canary(matcher, PAIR, side, base.clone());
            spec.profiles.insert(own.to_owned(), base);
            assert_eq!(lacks_in(&spec, &catalog), None, "{side} {source}");
            spec.profiles
                .insert("trial".into(), prefix_profile(source, 1_000));
            let refused = lacks_in(&spec, &catalog);
            if source == "merged" {
                let (path, what) = refused.expect("two different accounting times");
                assert_eq!(path, format!("bindings[0].canary.profile.{side}"));
                assert!(what.contains("affinity rows of its own"), "{what}");
            } else {
                assert_eq!(refused, None, "{side} {source} ignores accounting time");
            }
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_pairs_side_is_read_by_the_first_of_its_models_bindings_that_reads_holders() {
    let sent = r#"{"score":[{"prefix-affinity":{"source":"predictor"}}],"pick":"best"}"#;
    let timed = r#"{"score":[{"prefix-affinity":{"accounting_ttl_ms":250}}],"pick":"best"}"#;
    for bindings in [PAIRS_BY_SIZE, DECODES_BY_SIZE] {
        let single = r#"{"match":{"model":"other","prompt_tokens":{"min":1}},"profile":"second"}"#;
        let mut spec = document(&format!("{bindings},{single}"));
        for (name, profile) in [("second", sent), ("third", timed)] {
            let profile = serde_json::from_str(profile).expect("a profile");
            spec.profiles.insert(name.to_owned(), profile);
        }
        let engine = spec.validate().expect("the document validates");
        let model = "chat-1";
        assert!(engine.binding(model, Phase::Prefill).is_none());
        for (side, alone, time) in [(Phase::Prefill, true, 0), (Phase::Decode, false, 250)] {
            assert!(engine.side_reads_sent(model, side), "{side:?}");
            assert_eq!(engine.accounting_for(model, side), time, "{side:?}");
            assert_eq!(engine.pool_record_for(model, side), Some(alone), "{side:?}");
            assert!(!engine.side_reads_sent("other", side));
        }
    }
}

#[test]
fn what_is_not_built_beside_a_pairs_plan_is_refused_by_its_path() {
    let lacks = |refused: SpecError| match refused {
        SpecError::NotInBuild { path, what } => (path, what),
        other => panic!("refused as {other:?}"),
    };
    let stock = StageRegistry::builtin();
    let sized = format!("{{{SIZED},{PAIR}}}");

    // The `epd` plan of another model, beside the pair that asks.
    let epd = concat!(
        r#"{"match":{"model":"other"},"plan":"epd","#,
        r#""profile":{"encode":"first","prefill":"second","decode":"third"}}"#
    );
    let beside = document(&format!("{sized},{epd}")).validate_in(&stock, &[]);
    assert!(beside.is_ok(), "{:?}", beside.err());

    // A tenant and a band are the request's own on a pair's binding too,
    // as on a binding of one profile. A host that states no tenant refuses
    // that match by the field's own name, on either plan. Every host takes
    // a match by a band.
    let (tenant, band) = (r#""tenant":"acme""#, r#""priority":{"max":-1}"#);
    // A build without `in-process` refuses a match by priority.
    let matchers: &[&str] = if cfg!(feature = "in-process") {
        &[tenant, band]
    } else {
        &[tenant]
    };
    for &matcher in matchers {
        let paired = format!(r#"{{"match":{{"model":"m",{matcher}}},{PAIR}}}"#);
        let single = format!(r#"{{"match":{{"model":"m",{matcher}}},"profile":"first"}}"#);
        for bindings in [&paired, &single] {
            let validated = document(bindings).validate_in(&stating(), &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
            if matcher == band {
                let validated = document(bindings).validate_in(&stock, &[]);
                assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
                continue;
            }
            let unstated = ("bindings[0].match.tenant".to_owned(), "the tenant matcher");
            assert_eq!(lacks(refusal(bindings, &stock)), unstated, "{bindings}");
        }
    }
    // A header is the request's own on a pair's binding too.
    let tiered = format!(
        r#"{{"match":{{"model":"m","header":{{"name":"x-tier","values":["gold"]}}}},{PAIR}}},{{"match":{{"model":"m"}},{PAIR}}}"#
    );
    let mut tiered = document(&tiered);
    tiered.view.headers = vec!["x-tier".to_owned()];
    assert!(tiered.validate().is_ok());

    // A pair's binding lets a request name its profile, under a host that
    // hands names: the one that asks, and one that asks nothing. The
    // document held for a name writes it on that one binding's two sides,
    // and a model's pair bindings may name a decode profile each. A
    // binding of one profile beside them says the word as before. A build
    // without the engine over worker lists has no catalog that hands names.
    #[cfg(feature = "in-process")]
    {
        let naming = StageRegistry::builtin().naming_profiles();
        let rest = format!(r#"{{"match":{{"model":"m"}},{PAIR}}}"#);
        let allowed = r#""override":"allowed""#;
        for bindings in [
            format!("{{{SIZED},{PAIR},{allowed}}},{rest}"),
            format!(r#"{sized},{{"match":{{"model":"m"}},{PAIR},{allowed}}}"#),
        ] {
            let validated = document(&bindings).validate_in(&naming, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
        let single = format!(
            r#"{sized},{rest},{{"match":{{"model":"other"}},"profile":"first",{allowed}}}"#
        );
        let validated = document(&single).validate_in(&naming, &[]);
        assert!(validated.is_ok(), "{:?}", validated.err());
        // Under no match a pair's binding says the word, as before.
        let plain = format!(r#"{{"match":{{"model":"m"}},{PAIR},{allowed}}}"#);
        assert!(document(&plain).validate_in(&naming, &[]).is_ok());

        // Beside a pair's canary the word stands too: on the binding that
        // names the canary, and on one beside it. The document held for a
        // name writes it on its binding's two sides and no canary there, so
        // no canary draws a request that names another profile. Under no
        // match the word stands beside the canary, as before.
        let follows = StageRegistry::builtin()
            .naming_profiles()
            .following_first_decisions();
        let canary = r#""canary":{"profile":{"prefill":"first"},"percent":5}"#;
        let named = format!(r#"{{"match":{{"model":"m"}},{PAIR},{allowed}}}"#);
        for bindings in [
            format!("{{{SIZED},{PAIR},{allowed},{canary}}},{rest}"),
            format!("{{{SIZED},{PAIR},{canary}}},{named}"),
        ] {
            let validated = document(&bindings).validate_in(&follows, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
        let plain = format!(r#"{{"match":{{"model":"m"}},{PAIR},{allowed},{canary}}}"#);
        let validated = document(&plain).validate_in(&follows, &[]);
        assert!(validated.is_ok(), "{:?}", validated.err());
    }
}

fn ruled(bindings: &str) -> PolicySpec {
    let mut document = document(bindings);
    document.view.headers = vec!["x-tier".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-tier"}"#).expect("a sessions rule");
    document.sessions.insert("sticky".to_owned(), rule);
    document
}

/// A sessions rule on a pair's binding stands beside a match on the
/// request under a host that keys a request by the request's own binding:
/// on the pair's binding that asks, and on one that asks nothing. A decode
/// decided after its prefill runs under the binding its request takes, as
/// a first decision does, so each call reads that binding's rule. A host
/// that says the sum of the placing calls says that word, and takes the
/// rule alike. The stock catalog holds the model's pair bindings to one
/// key: it refuses a rule one of them states alone, by the later
/// binding's rule and with the place of the earlier one, and takes the
/// rule both state. A binding of one profile beside the pair
/// states the rule under each host where it names another model, and a
/// pair's binding states it under no match, as before.
#[test]
fn a_pairs_sessions_rule_beside_a_match_stands_under_a_host_that_keys_by_binding() {
    const ONE_KEY: &str = "a sessions key chosen by a fact of the request";
    const SESSIONS: &str = r#""sessions":"sticky""#;
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let rest = format!(r#"{{"match":{{"model":"m"}},{PAIR}}}"#);
    // On the pair's binding that asks, and on one that asks nothing.
    for bindings in [
        format!("{{{SIZED},{PAIR},{SESSIONS}}},{rest}"),
        format!(r#"{{{SIZED},{PAIR}}},{{"match":{{"model":"m"}},{PAIR},{SESSIONS}}}"#),
    ] {
        let validated = ruled(&bindings).validate_in(&by_binding, &[]);
        assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        assert_eq!(
            ruled(&bindings).validate_in(&stock, &[]).err(),
            Some(differs("bindings[1].sessions", ONE_KEY, 0)),
            "{bindings}"
        );
        // A host that asks by the placing calls alone says that word in
        // their sum.
        #[cfg(feature = "in-process")]
        {
            let placing = StageRegistry::builtin().asking_by_placing_calls();
            let validated = ruled(&bindings).validate_in(&placing, &[]);
            assert!(validated.is_ok(), "{bindings}: {:?}", validated.err());
        }
    }
    // Where both of the model's pair bindings follow the rule they name one
    // key, and the stock catalog takes the document too.
    let both =
        format!(r#"{{{SIZED},{PAIR},{SESSIONS}}},{{"match":{{"model":"m"}},{PAIR},{SESSIONS}}}"#);
    let validated = ruled(&both).validate_in(&stock, &[]);
    assert!(validated.is_ok(), "{:?}", validated.err());
    // A binding of one profile beside the pair states the rule under each
    // host: it names another model, and shares no request with the pair.
    let single = format!(
        r#"{{{SIZED},{PAIR}}},{rest},{{"match":{{"model":"other"}},"profile":"first",{SESSIONS}}}"#
    );
    for catalog in [&stock, &by_binding] {
        let validated = ruled(&single).validate_in(catalog, &[]);
        assert!(validated.is_ok(), "{:?}", validated.err());
    }
    // Under no match a pair's binding names the rule, as before.
    let plain = format!(r#"{{"match":{{"model":"m"}},{PAIR},{SESSIONS}}}"#);
    for catalog in [&stock, &by_binding] {
        let validated = ruled(&plain).validate_in(catalog, &[]);
        assert!(validated.is_ok(), "{:?}", validated.err());
    }
}

/// Under a model's pair bindings that name no sessions rule, a decode
/// decided after its prefill answers alike whichever of them its request
/// takes. The bindings name one decode profile and one word for a pool
/// the overload veto empties, and the call reads nothing else of its
/// binding. So two calls that differ in their size alone, one under each
/// binding, give one decision to the letter: the pick, its targets and
/// its trace.
///
/// A call whose request none of the model's pair bindings takes runs under
/// the first of them: the pair's prefill has run. Where the one pair
/// binding takes the long prompts alone, a short request is declined at
/// its first decision, and a decode call that states a short prompt is
/// answered as one that states a long prompt is.
#[test]
fn a_decode_decided_again_answers_alike_under_each_of_a_models_pair_bindings() {
    let (prefills, decodes) = (side(3), side(3));
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let again = |engine: &Engine, tokens: u32| {
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let facts = RequestFacts {
            seed: 11,
            ..sized("chat-1", tokens)
        };
        let held = prefills[1].id;
        let mut scratch = Scratch::new();
        let called = engine.decide_decode(&facts, &pool, pools, held, None, &cx, &mut scratch);
        assert!(called.pick().is_some(), "{tokens} token ids");
        format!("{called:?}")
    };
    let engine = engine_of(PAIRS_BY_SIZE);
    assert_eq!(again(&engine, 4096), again(&engine, 9));
    let long_alone = engine_of(
        r#"{"match":{"model":"chat-*","prompt_tokens":{"min":4096}},
            "plan":"pd-pair","profile":{"prefill":"first","decode":"third"}}"#,
    );
    assert!(paired(&long_alone, &sized("chat-1", 9)).pick().is_none());
    assert_eq!(again(&long_alone, 4096), again(&long_alone, 9));
}

/// A decode decided after its prefill runs under the sessions rule of the
/// binding its request takes. Here the long prompts' binding states no
/// rule, and the other one states one. A short request's pair claims its
/// decode for the key, and the decode's dispatch pins it. Its later decode
/// call names that decode as the key's pin, wherever the loads point by
/// then. A long request of the same key runs under no rule at both calls:
/// its later call follows the loads and states no pin.
#[test]
fn a_decode_decided_again_runs_under_the_sessions_rule_of_its_requests_binding() {
    let text = r#"{"apiVersion":"smg.policy/v1","profiles":{
        "loaded":{"filter":["healthy"],"score":["least-requests"],"pick":"best"}},
        "sessions":{"sticky":{"sticky_header":"x-tier"}},
        "bindings":[
        {"match":{"model":"m","prompt_tokens":{"min":4096}},"plan":"pd-pair",
         "profile":{"prefill":"loaded","decode":"loaded"}},
        {"match":{"model":"m"},"plan":"pd-pair",
         "profile":{"prefill":"loaded","decode":"loaded"},
         "sessions":"sticky"}]}"#;
    let mut document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    document.view.headers = vec!["x-tier".to_owned()];
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let engine = document.validate_in(&by_binding, &[]);
    let engine = engine.expect("the document validates");
    let loaded = |loads: [u32; 3], first: u64| -> Vec<Candidate> {
        let mut rows = side(3);
        for (row, load) in rows.iter_mut().zip(loads) {
            (row.id, row.in_flight) = (WorkerId(first + u64::from(row.position)), load);
        }
        rows
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let pinned = (1, DecodeVerdict::PINNED);
    let by_loads = (2, DecodeVerdict::NONE);
    for (tokens, later) in [(9, pinned), (4096, by_loads)] {
        let mut scratch = Scratch::new();
        let facts = RequestFacts {
            session_key: Identity::hashed(7),
            ..sized("m", tokens)
        };
        // The least loaded prefill is the first, the least loaded decode
        // the second.
        let (prefills, decodes) = (loaded([0, 5, 5], 100), loaded([5, 0, 5], 200));
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let decided = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        let pick = decided.pick().expect("a pair");
        let target = *pick.targets.first().expect("a target");
        let pair = target.pair.expect("a decode");
        let places = (target.position, pair.decode_position);
        assert_eq!(places, (0, 1), "{tokens} token ids");
        // Each side is dispatched under its own session, as a host
        // commits it.
        let sessions = [Phase::Prefill, Phase::Decode];
        let [prefill_session, decode_session] =
            sessions.map(|phase| RequestFacts { phase, ..facts }.session());
        let lease = Lease {
            session: prefill_session,
            session_verdict: pick.session_verdict,
            ..Lease::default()
        };
        let went = Target {
            pair: None,
            ..target
        };
        engine.on_dispatched(&lease, &went, Side::Prefill, 0);
        let lease = Lease {
            session: decode_session,
            session_verdict: pair.decode_verdict.on(pair.decode_id),
            ..Lease::default()
        };
        let went = Target {
            position: pair.decode_position,
            id: pair.decode_id,
            dp_rank: pair.decode_dp_rank,
            pair: None,
        };
        engine.on_dispatched(&lease, &went, Side::Decode, 0);
        // The loads point at the third decode by the later call.
        let decodes = loaded([5, 9, 0], 200);
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let held = prefills[0].id;
        let again = engine.decide_decode(&facts, &pool, pools, held, None, &cx, &mut scratch);
        let pair = again.pick().and_then(|pick| pick.targets.first()?.pair);
        let pair = pair.expect("a decode");
        let read = (pair.decode_position, pair.decode_verdict);
        assert_eq!(read, later, "{tokens} token ids");
    }
}

/// The view's key stands beside a request match, with a target source or
/// without one, under both the stock catalog and a host that keys by binding.
///
/// A shadow on a pair's binding stands there by side, over both catalogs:
/// on the pair's binding that asks, and on one that asks nothing. Two
/// stay refused, each by the side's own path under the shadow: a side's
/// shadow whose profile reads who holds a prompt, and one whose profile
/// reads a hash ring. The view's key and the binding's shadow stand under no
/// match, as before.
#[test]
fn a_pair_takes_the_views_key_and_its_sides_shadows_beside_a_match() {
    const HELD: &str = "a pair's side whose shadow reads who holds a prompt in a document that matches by a fact of the request";
    const RINGED: &str = "a pair's side whose shadow reads a hash ring in a document that matches by a fact of the request";
    const KEY: &str = r#"{"sources":[{"rid":true}]}"#;
    const NUMBERED: &str =
        r#"{"sources":[{"rid":true},{"header":"x-smg-target-worker","target":true}]}"#;
    const SHADOW: &str = r#""shadow":{"prefill":"first"}"#;
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    // On the pair's binding that asks, and on one that asks nothing.
    let on_each = |stated: &str| {
        [
            format!(r#"{{{SIZED},{PAIR},{stated}}},{{"match":{{"model":"m"}},{PAIR}}}"#),
            format!(r#"{{{SIZED},{PAIR}}},{{"match":{{"model":"m"}},{PAIR},{stated}}}"#),
        ]
    };
    let bindings = format!(r#"{{{SIZED},{PAIR}}},{{"match":{{"model":"m"}},{PAIR}}}"#);
    for key in [KEY, NUMBERED] {
        let mut spec = document(&bindings);
        spec.view.routing_key = Some(serde_json::from_str(key).expect("a routing key"));
        for catalog in [&stock, &by_binding] {
            let validated = spec.validate_in(catalog, &[]);
            assert!(validated.is_ok(), "{key}: {:?}", validated.err());
        }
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
            let shadow = format!(r#""shadow":{{"{side}":"reads"}}"#);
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
    // A pair also takes the key alone or a shadow alone under a model match.
    let mut keyed = document(&format!(r#"{{"match":{{"model":"m"}},{PAIR}}}"#));
    keyed.view.routing_key = Some(serde_json::from_str(KEY).expect("a routing key"));
    let shadowed = document(&format!(r#"{{"match":{{"model":"m"}},{PAIR},{SHADOW}}}"#));
    for spec in [keyed, shadowed] {
        for catalog in [&stock, &by_binding] {
            let validated = spec.validate_in(catalog, &[]);
            assert!(validated.is_ok(), "{:?}", validated.err());
        }
    }
}

/// A pair's sides ask their shadows of the binding their request takes.
/// Each of the pair's decisions keeps the place of the binding it ran
/// under, and the word is read at that place: no binding is looked up
/// again. The word is that binding's, whichever of a model's pair
/// bindings names the shadows, and none for a request of a binding that
/// names none. A decode call behind its prefill keeps its own request's
/// binding too, and the first of the model's pair bindings where none
/// takes its request. A first decision no binding takes keeps no place,
/// and neither does a decode call that no binding stands for: each
/// forgets the place the decision before it kept, on the one scratch the
/// case makes every decision with. The scratch's own word says by one
/// read whether a place is kept, and it is kept for a binding that names
/// a side's shadow alone.
/// A model one binding takes whole is answered by that binding, whatever
/// its request states. A document none of whose pair bindings names a
/// shadow has no word.
#[cfg(feature = "in-process")]
#[test]
fn a_pairs_shadow_word_is_its_requests_bindings() {
    const SHADOW: &str = r#""shadow":{"prefill":"first","decode":"first"}"#;
    // Short prompts pair under a binding of their own, and a prompt of a
    // size between the two is no binding's.
    const SHORT: &str = r#""match":{"model":"m","prompt_tokens":{"max":99}}"#;
    // One scratch for every call of this case, as a host's thread keeps
    // one for its decisions.
    let mut scratch = Scratch::new();
    let mut word = |engine: &Engine, tokens, again| kept_word(engine, &mut scratch, tokens, again);

    // The long prompts' binding names the shadows.
    let long = engine_of(&format!("{{{SIZED},{PAIR},{SHADOW}}},{{{SHORT},{PAIR}}}"));
    for again in [false, true] {
        assert_eq!(word(&long, 4_096, again), Some((0, true)), "{again}");
        assert_eq!(word(&long, 9, again), None, "{again}");
    }
    // A first decision that no binding takes forgets the place that the
    // decision before it kept on the same scratch.
    assert_eq!(word(&long, 4_096, false), Some((0, true)));
    assert_eq!(word(&long, 1_000, false), None, "a miss behind a hit");
    assert_eq!(
        word(&long, 1_000, true),
        Some((0, true)),
        "the first binding's"
    );
    // So does a decode call that no binding stands for: this spec's one
    // pair binding names another model, and its place is the kept one's.
    let stranger = format!(r#"{{"match":{{"model":"other"}},{PAIR},{SHADOW}}}"#);
    let stranger = engine_of(&stranger);
    assert_eq!(word(&stranger, 1_000, true), None, "a miss behind a hit");

    // The short prompts' binding names them.
    let short = engine_of(&format!("{{{SIZED},{PAIR}}},{{{SHORT},{PAIR},{SHADOW}}}"));
    for again in [false, true] {
        assert_eq!(word(&short, 9, again), Some((1, true)), "{again}");
        assert_eq!(word(&short, 4_096, again), None, "{again}");
        assert_eq!(word(&short, 1_000, again), None, "{again}");
    }

    // One binding takes the model whole, beside another model's match.
    let other = r#"{"match":{"model":"other","prompt_tokens":{"min":1}},"profile":"third"}"#;
    let whole = format!(r#"{other},{{"match":{{"model":"m"}},{PAIR},{SHADOW}}}"#);
    let whole = engine_of(&whole);
    for (tokens, again) in [(0, false), (4_096, false), (1_000, true)] {
        assert_eq!(word(&whole, tokens, again), Some((1, true)), "{tokens}");
    }

    // No pair binding names a shadow: no decision's place has a word.
    let none = engine_of(&format!("{{{SIZED},{PAIR}}},{{{SHORT},{PAIR}}}"));
    for (tokens, again) in [(4_096, false), (9, false), (1_000, true)] {
        assert_eq!(word(&none, tokens, again), None, "{tokens}");
    }
}

#[test]
fn all_stock_presets_stand_on_a_pairs_side_beside_a_match() {
    const RING: &str = "a pair's side whose profile reads a hash ring by another rule than its other side's in a document that matches by a fact of the request";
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
    let by_key = |preset: &str| preset == "consistent_hashing";
    let by_heads = |preset: &str| preset == "prefix_hash";
    let mut taken = 0;
    for prefill in PRESETS {
        for decode in PRESETS {
            let spec = PolicySpec::pair_presets(prefill, decode).expect("two presets");
            let document = serde_json::to_value(&spec).expect("the spec serializes");
            // Decode is checked first. A prefill that reads the ring by
            // another rule is refused by its own path.
            let mixed = by_key(decode) && by_heads(prefill) || by_heads(decode) && by_key(prefill);
            let expected = mixed.then_some(("bindings[0].profile.prefill", RING));
            let pair = format!("{prefill} over {decode}");
            let refused = lacks(document, &pair);
            let refused = refused.as_ref().map(|(path, what)| (path.as_str(), *what));
            assert_eq!(refused, expected, "{pair}");
            taken += usize::from(expected.is_none());
        }
    }
    assert_eq!(taken, PRESETS.len() * PRESETS.len() - 2);

    // The `manual` preset names its sessions rule in its binding. The
    // binding stated twice names one key, so the stock table takes it.
    let manual = PolicySpec::preset("manual").expect("a preset of this build");
    let mut spec = PolicySpec::pair_presets("manual", "manual").expect("two presets");
    spec.set_rule(0, manual.rule(0).cloned());
    let document = serde_json::to_value(&spec).expect("the spec serializes");
    assert_eq!(lacks(document, "manual under its rule"), None);
}
