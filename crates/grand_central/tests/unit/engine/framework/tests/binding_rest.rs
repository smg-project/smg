//! The cases of a binding's own word of its rows
//! ([`Engine::rows_stand_under`]): whether a decision under the binding
//! may write its rows with no read of a worker object, by what such a
//! decision runs and by nothing else of its document.

use super::*;
use crate::document::{
    spec::{Assignment, ShadowSpec},
    PRESETS,
};

/// The model of the binding a case asks about, and the other binding's.
const MINE: &str = "model-a";
const OTHER: &str = "model-b";

/// `document` with its one binding held to [`MINE`], and a second binding
/// behind it: the pair of [`OTHER`] under the preset `other` on both
/// sides.
fn joined(mut document: PolicySpec, other: &str) -> PolicySpec {
    let second = PolicySpec::pair_presets(other, other).expect("the pair presets");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut binding = second.bindings[0].clone();
    for (side, profile) in second.profiles {
        let name = format!("z-{side}");
        document.profiles.insert(name.clone(), profile);
        binding.profiles.insert(side, name);
    }
    binding.matcher.model = OTHER.into();
    document.bindings[0].matcher.model = MINE.into();
    document.bindings.push(binding);
    document
}

/// A document of two pair bindings: the pair of [`MINE`] under the preset
/// `mine` on both sides, and the pair of [`OTHER`] under `other`.
fn beside(mine: &str, other: &str) -> PolicySpec {
    let first = PolicySpec::pair_presets(mine, mine).expect("the pair presets");
    joined(first, other)
}

/// The engine of `document`, and its three words: the document's own,
/// and whether some binding's differs from it, for a pair and for an
/// encode request.
fn built(document: &PolicySpec) -> (Engine, (bool, [bool; 2])) {
    let engine = document.validate().expect("validates");
    let words = (engine.rows_stand, engine.some_stand);
    (engine, words)
}

/// One predicate makes both words: over every preset alone, in every pair
/// and in every document of three sides, the document stands whole
/// exactly where every binding does, and then no decision looks its
/// binding up. So a document that stands whole today answers by the one
/// load it answered by. A document's check refuses `manual` on the encode
/// side, where no rule places an item: those hundred are no documents.
#[test]
fn a_document_stands_whole_exactly_where_each_of_its_bindings_does() {
    let (mut counted, mut refused) = (0, Vec::new());
    let mut whole = Vec::new();
    let mut held = |document: Result<PolicySpec, _>, name: String| {
        let document = document.expect("the presets");
        let Ok(engine) = document.validate() else {
            refused.push(name);
            return false;
        };
        let bindings = engine.bindings.iter().all(|entry| entry.stands[1]);
        let whole = engine.rows_stand;
        assert_eq!(whole, bindings, "{name}");
        let asked = engine.some_stand != [false; 2];
        let by_binding = engine.by_binding != ByBinding::None;
        assert_eq!(by_binding, asked, "{name}: the byte");
        counted += 1;
        whole
    };
    for one in PRESETS {
        if held(PolicySpec::preset(one), one.to_owned()) {
            whole.push(one);
        }
        for two in PRESETS {
            held(PolicySpec::pair_presets(one, two), format!("{one}, {two}"));
            for three in PRESETS {
                let document = PolicySpec::epd_presets(three, one, two);
                held(document, format!("{three}, {one}, {two}"));
            }
        }
    }
    assert!(refused.iter().all(|name| name.starts_with("manual, ")));
    assert_eq!((counted, refused.len()), (1_010, 100), "{refused:?}");
    assert_eq!(whole, ["random", "round_robin", "passthrough", "manual"]);
}

/// The engine's word of its bindings has three values. Every binding
/// stands: the document's own word answers, of a model no binding names
/// too. None stands: no decision rests, and none looks a binding up.
/// Some stand: the binding of the request's model answers for itself.
#[test]
fn a_binding_answers_for_itself_beside_one_that_scores() {
    let (every, words) = built(&beside("round_robin", "random"));
    assert_eq!(words, (true, [false; 2]));
    for model in [MINE, OTHER, "model-c"] {
        assert!(every.rows_stand_under(model, || false), "{model}");
    }
    let (none, words) = built(&beside("least_load", "power_of_two"));
    assert_eq!(words, (false, [false; 2]));
    for model in [MINE, OTHER, "model-c"] {
        assert!(!none.rows_stand_under(model, || false), "{model}");
    }
    let (some, words) = built(&beside("round_robin", "least_load"));
    assert_eq!(words, (false, [true; 2]));
    assert!(some.rows_stand_under(MINE, || false));
    assert!(
        !some.rows_stand_under(OTHER, || false),
        "its own stages score"
    );
    assert!(!some.rows_stand_under("model-c", || false), "no binding");
    // A binding of the single plan answers no pair: beside a pair binding
    // that scores, no decision looks a binding up.
    let single = PolicySpec::preset("round_robin").expect("a built-in preset");
    let (single, words) = built(&joined(single, "least_load"));
    assert_eq!(words, (false, [false; 2]));
    assert!(single.bindings[0].stands[1] && !single.bindings[1].stands[0]);
    // The engine's byte says who answers. Where the pair bindings differ
    // a pair looks its binding up. Where every pair binding stands no
    // pair does: a scorer under a single binding costs a pair no lookup.
    let bytes = [&every, &none, &some, &single].map(|engine| engine.by_binding);
    let (nothing, asked) = (ByBinding::None, ByBinding::Asked);
    assert_eq!(bytes, [nothing, nothing, asked, nothing]);
    let scored = PolicySpec::preset("least_load").expect("a built-in preset");
    let (pairs, words) = built(&joined(scored, "round_robin"));
    assert_eq!(pairs.by_binding, ByBinding::Pairs);
    assert_eq!(words, (false, [true; 2]));
    assert!(pairs.rows_stand_under(OTHER, || false));
}

/// A pair runs its two sides' profiles and no encode profile. Under a
/// document of three sides whose encode side scores, the pair's rows
/// rest and an encode request's do not. A side of the pair that scores
/// holds both.
#[test]
fn a_pair_rests_beside_an_encode_side_that_scores() {
    let side = "round_robin";
    let ringed = PolicySpec::epd_presets("consistent_hashing", side, side);
    let (engine, words) = built(&ringed.expect("the presets"));
    assert_eq!(words, (false, [true, false]));
    assert_eq!(engine.by_binding, ByBinding::Pairs, "its one pair binding");
    assert!(
        engine.rows_stand_under(MINE, || false),
        "the pair's two lists"
    );
    assert!(
        !engine.rows_stand_under(MINE, || true),
        "the request's three"
    );
    let plain = PolicySpec::epd_presets(side, side, side);
    let (engine, words) = built(&plain.expect("the presets"));
    assert_eq!(words, (true, [false; 2]));
    assert!(engine.rows_stand_under(MINE, || false) && engine.rows_stand_under(MINE, || true));
    let scored = PolicySpec::epd_presets(side, "least_load", side);
    let (engine, words) = built(&scored.expect("the presets"));
    assert_eq!(words, (false, [false; 2]));
    assert!(!engine.rows_stand_under(MINE, || false) && !engine.rows_stand_under(MINE, || true));
    // A count of a session's requests is the document's need: it holds
    // the pairs of a document whose every pair binding stands, too.
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    let capped = PolicySpec::epd_presets("power_of_two", "manual", "manual");
    let mut capped = capped.expect("the presets");
    capped.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.bindings[0].sessions.clone().expect("its rule");
    (rule.assignment, rule.inflight_cap) = (Assignment::Random, 2);
    capped.bindings[0].sessions = Some(rule);
    let (engine, words) = built(&capped);
    assert_eq!(engine.by_binding, ByBinding::Pairs);
    assert_eq!(words, (false, [true, false]));
    assert!(!engine.rows_stand_under(MINE, || false), "a key's cap");
}

/// A side's shadow reads the rows its live decision wrote: a binding
/// whose shadow scores does not rest, and one whose shadow reads no
/// count does.
#[test]
fn a_binding_whose_shadow_scores_does_not_rest() {
    let shadowed = |preset: &str| {
        let mut document = beside("round_robin", "least_load");
        let twin = PolicySpec::preset(preset).expect("a built-in preset");
        let twin = twin.profiles[preset].clone();
        document.profiles.insert("twin".into(), twin);
        let sides = [("decode".to_owned(), "twin".to_owned())];
        document.bindings[0].shadow = Some(ShadowSpec::Sides(sides.into()));
        built(&document).0
    };
    assert!(shadowed("random").rows_stand_under(MINE, || false));
    assert!(!shadowed("least_load").rows_stand_under(MINE, || false));
}

/// A binding's own rule and its own pickers say how its sides are
/// placed. Under `manual` a rule that assigns at random reads no count,
/// and one that places by the fewest requests reads it: each binding
/// answers for its own rule. A rule that caps a key's requests, or
/// places by the fewest keys, makes a count of sessions the document's
/// need: no binding of it rests.
#[test]
fn a_binding_answers_for_its_own_rule() {
    let ruled = |rules: [(Assignment, u16); 2]| {
        let mut document = beside("manual", "manual");
        let manual = PolicySpec::preset("manual").expect("a built-in preset");
        let stock = manual.bindings[0].sessions.clone().expect("its rule");
        for (binding, (assignment, cap)) in document.bindings.iter_mut().zip(rules) {
            let mut rule = stock.clone();
            (rule.assignment, rule.inflight_cap) = (assignment, cap);
            binding.sessions = Some(rule);
        }
        let engine = built(&document).0;
        [MINE, OTHER].map(|model| engine.rows_stand_under(model, || false))
    };
    let (random, none) = (Assignment::Random, u16::MAX);
    assert_eq!(ruled([(random, none), (random, none)]), [true, true]);
    for counting in [Assignment::MinLoad, Assignment::Delegate] {
        let words = ruled([(random, none), (counting, none)]);
        assert_eq!(words, [true, false], "{counting:?}");
    }
    assert_eq!(ruled([(random, none), (random, 2)]), [false, false]);
    let by_keys = Assignment::MinGroup;
    assert_eq!(ruled([(random, none), (by_keys, none)]), [false, false]);
}
