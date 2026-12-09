//! The cases of a binding's own word of its rows
//! ([`Engine::rows_stand_under`]): whether a decision under the binding
//! may write its rows with no read of a worker object, by what such a
//! decision runs and by nothing else of its document.

use super::*;
use crate::{
    document::{
        spec::{Assignment, ProfileNames, ShadowSpec},
        PRESETS,
    },
    stages::registry::StageRegistry,
};

/// The model of the binding a case asks about, and the other binding's.
const MINE: &str = "model-a";
const OTHER: &str = "model-b";

/// The word of `engine` for a request of `model` that states nothing more:
/// a pair's, or with `encode` that of a request the encode side lays its
/// pass for. The word is asked by a request, and but for the last case no
/// binding of these documents asks a fact of one.
fn at_rest(engine: &Engine, model: &str, encode: bool) -> bool {
    let request = RequestFacts {
        model,
        ..RequestFacts::default()
    };
    engine.rows_stand_under(&request, || encode)
}

/// `document` with its one binding held to [`MINE`], and a second binding
/// behind it: the pair of [`OTHER`] under the preset `other` on both
/// sides.
fn joined(mut document: PolicySpec, other: &str) -> PolicySpec {
    let second = PolicySpec::pair_presets(other, other).expect("the pair presets");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut binding = second.bindings[0].clone();
    let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
        panic!("expected profiles by side");
    };
    for (side, profile) in second.profiles {
        let name = format!("z-{side}");
        document.profiles.insert(name.clone(), profile);
        sides.insert(side, name);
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
    let rest = [
        "random",
        "round_robin",
        "passthrough",
        "consistent_hashing",
        "manual",
        "bucket",
    ];
    assert_eq!(whole, rest);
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
        assert!(at_rest(&every, model, false), "{model}");
    }
    let (none, words) = built(&beside("least_load", "power_of_two"));
    assert_eq!(words, (false, [false; 2]));
    for model in [MINE, OTHER, "model-c"] {
        assert!(!at_rest(&none, model, false), "{model}");
    }
    let (some, words) = built(&beside("round_robin", "least_load"));
    assert_eq!(words, (false, [true; 2]));
    assert!(at_rest(&some, MINE, false));
    assert!(!at_rest(&some, OTHER, false), "its own stages score");
    assert!(!at_rest(&some, "model-c", false), "no binding");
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
    assert!(at_rest(&pairs, OTHER, false));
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
    assert!(at_rest(&engine, MINE, false), "the pair's two lists");
    assert!(!at_rest(&engine, MINE, true), "the request's three");
    let plain = PolicySpec::epd_presets(side, side, side);
    let (engine, words) = built(&plain.expect("the presets"));
    assert_eq!(words, (true, [false; 2]));
    assert!(at_rest(&engine, MINE, false) && at_rest(&engine, MINE, true));
    let scored = PolicySpec::epd_presets(side, "least_load", side);
    let (engine, words) = built(&scored.expect("the presets"));
    assert_eq!(words, (false, [false; 2]));
    assert!(!at_rest(&engine, MINE, false) && !at_rest(&engine, MINE, true));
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
    assert!(!at_rest(&engine, MINE, false), "a key's cap");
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
    assert!(at_rest(&shadowed("random"), MINE, false));
    assert!(!at_rest(&shadowed("least_load"), MINE, false));
}

/// A pair its binding's canary takes runs the canary's side profiles, so
/// each joins the binding's word. A binding whose canary reads no count
/// rests as before, and one whose canary scores on a side does not. The
/// engine's byte is read again there: beside a single binding that
/// scores, every pair binding stood and no pair looked its binding up, so
/// a pair under that canary would rest on the word of the others.
#[test]
fn a_binding_whose_canary_scores_does_not_rest() {
    let canaried = |preset: &str| {
        let scored = PolicySpec::preset("least_load").expect("a built-in preset");
        let mut document = joined(scored, "round_robin");
        let twin = PolicySpec::preset(preset).expect("a built-in preset");
        let twin = twin.profiles[preset].clone();
        document.profiles.insert("twin".into(), twin);
        let canary = serde_json::json!({ "profile": { "decode": "twin" }, "percent": 5 });
        document.bindings[1].canary = serde_json::from_value(canary).ok();
        assert!(document.bindings[1].canary.is_some(), "the canary reads");
        let says = StageRegistry::builtin().following_first_decisions();
        let engine = document.validate_in(&says, &[]).expect("validates");
        let words = (engine.rows_stand, engine.some_stand);
        (engine, words)
    };
    let (rests, words) = canaried("random");
    assert_eq!(rests.by_binding, ByBinding::Pairs);
    assert_eq!(words, (false, [true; 2]));
    assert!(at_rest(&rests, OTHER, false));
    let (scores, words) = canaried("least_load");
    assert_eq!(scores.by_binding, ByBinding::None);
    assert_eq!(words, (false, [false; 2]));
    assert!(
        !at_rest(&scores, OTHER, false),
        "its canary's decode side scores"
    );
}

/// An encode request its binding's canary takes runs the canary's encode
/// profile on its encode side, so that profile joins the binding's word of
/// such a request, by the encode side's rule: no scorer. `bucket` holds
/// one scorer that reads no count. It rests as a pair's side, and its own
/// word says so where no binding runs it as its own encode side. So a
/// document of round robin on three sides, which stands whole, stands
/// whole no more once its canary names `bucket` for the encode side: a
/// pair rests as it did, with no lookup, and an encode request asks its
/// binding, which says no. Beside a pair binding that scores, the
/// binding's two words part the same way. A canary whose encode profile
/// draws leaves the document whole. So does one that names no encode
/// profile: such a document stands as it stood before a canary named that
/// side.
#[test]
fn a_canarys_encode_profile_that_scores_takes_an_encode_requests_rest() {
    let side = "round_robin";
    // Round robin on three sides, under a canary that names `twin` for the
    // side `named`: the profile of `bucket` where `scored` is set, and else
    // a copy of the binding's own profile of that side. `beside` joins a
    // pair binding of another model that scores.
    let canaried = |named: &str, scored: bool, beside: bool| {
        let plain = PolicySpec::epd_presets(side, side, side).expect("the presets");
        let document = PolicySpec::epd_presets("bucket", side, side);
        let mut document = document.expect("the presets");
        let own = plain.profiles["encode"].clone();
        let bucket = document.profiles.insert("encode".to_owned(), own);
        let twin = match bucket {
            Some(bucket) if scored => bucket,
            _ => plain.profiles[named].clone(),
        };
        document.profiles.insert("twin".to_owned(), twin);
        let canary = serde_json::json!({ "profile": { named: "twin" }, "percent": 5 });
        document.bindings[0].canary = serde_json::from_value(canary).ok();
        assert!(document.bindings[0].canary.is_some(), "the canary reads");
        if beside {
            document = joined(document, "least_load");
        }
        let says = StageRegistry::builtin().following_first_decisions();
        let engine = document.validate_in(&says, &[]).expect("validates");
        let words = (engine.rows_stand, engine.some_stand, engine.by_binding);
        let rests = [false, true].map(|encode| at_rest(&engine, MINE, encode));
        (words, rests)
    };
    let whole = ((true, [false; 2], ByBinding::None), [true; 2]);
    assert_eq!(canaried("encode", false, false), whole, "one that draws");
    assert_eq!(canaried("decode", false, false), whole, "no encode profile");
    let parted = (false, [true, false]);
    let (words, rests) = canaried("encode", true, false);
    assert_eq!(words, (parted.0, parted.1, ByBinding::Pairs));
    assert_eq!(rests, [true, false], "a pair, then an encode request");
    let (words, rests) = canaried("encode", true, true);
    assert_eq!(words, (parted.0, parted.1, ByBinding::Asked));
    assert_eq!(rests, [true, false], "beside a binding that scores");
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
        [MINE, OTHER].map(|model| at_rest(&engine, model, false))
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

/// The hash ring with no load bound reads no count, under the picker of
/// the best score: a pair binding under it answers yes for itself beside
/// a binding that scores. The ring bounded by load reads every
/// survivor's count: the pair of `prefix_hash` answers no, and so does
/// the plain ring's pair once its spec states a bound. On an encode side
/// the ring's profile reads a count too: an encode request's pass holds
/// a key to the encoders under a load bound of its own. So under the
/// ring on all three sides a pair rests and an encode request does not.
#[test]
fn a_binding_under_the_ring_with_no_load_bound_rests() {
    let (ringed, words) = built(&beside("consistent_hashing", "least_load"));
    assert_eq!(words, (false, [true; 2]));
    assert!(at_rest(&ringed, MINE, false));
    assert!(!at_rest(&ringed, OTHER, false));
    let (bounded, words) = built(&beside("prefix_hash", "round_robin"));
    assert_eq!(words, (false, [true; 2]));
    assert!(!at_rest(&bounded, MINE, false), "its bound reads the count");
    assert!(at_rest(&bounded, OTHER, false));
    let mut document = beside("consistent_hashing", "round_robin");
    for name in ["prefill", "decode"] {
        let ring = spec::ConsistentHashParams {
            bounded_load: Some(spec::BoundedLoadParams::default()),
            ..spec::ConsistentHashParams::default()
        };
        let profile = document.profiles.get_mut(name).expect("the side's profile");
        profile.score = vec![spec::ScoreStage::ConsistentHash(ring).into()];
    }
    let (stated, _) = built(&document);
    assert!(
        !at_rest(&stated, MINE, false),
        "a stated bound reads the count"
    );
    assert!(at_rest(&stated, OTHER, false));
    let ring = "consistent_hashing";
    let three = PolicySpec::epd_presets(ring, ring, ring);
    let (three, words) = built(&three.expect("the presets"));
    assert_eq!(words, (false, [true, false]));
    assert!(at_rest(&three, MINE, false), "the pair's lists");
    assert!(!at_rest(&three, MINE, true), "its encoders too");
}

/// `bucket` reads no count that a worker object holds, under the picker
/// of the best score: a pair binding under it answers yes for itself
/// beside a binding that scores, and so does a pair of `bucket` and a
/// side that reads no count. A second scorer beside it reads the count,
/// and so does a picker that compares counts under it. On an encode side
/// a `bucket` profile is held to a read, as the ring's is: under `bucket`
/// on all three sides a pair rests and an encode request does not. Under
/// an encode side that reads no count the encode request rests too.
#[test]
fn a_binding_under_bucket_rests() {
    let (bucketed, words) = built(&beside("bucket", "least_load"));
    assert_eq!(words, (false, [true; 2]));
    assert!(at_rest(&bucketed, MINE, false));
    assert!(!at_rest(&bucketed, OTHER, false));
    for other in ["random", "round_robin", "passthrough", "consistent_hashing"] {
        for (prefill, decode) in [("bucket", other), (other, "bucket")] {
            let pair = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
            let (mixed, _) = built(&joined(pair, "least_load"));
            assert!(at_rest(&mixed, MINE, false), "{prefill}, {decode}");
        }
    }
    // Both sides of the pair restaged.
    let restaged = |restage: &dyn Fn(&mut spec::ProfileSpec)| {
        let mut document = beside("bucket", "round_robin");
        for name in ["prefill", "decode"] {
            restage(document.profiles.get_mut(name).expect("the side's profile"));
        }
        built(&document).0
    };
    let scored = restaged(&|profile| profile.score.push("least-requests".into()));
    assert!(
        !at_rest(&scored, MINE, false),
        "a second scorer reads the count"
    );
    assert!(at_rest(&scored, OTHER, false));
    let compared = restaged(&|profile| profile.pick = "count-first".into());
    assert!(
        !at_rest(&compared, MINE, false),
        "count-first: it reads the count"
    );
    assert!(at_rest(&compared, OTHER, false));
    let three = PolicySpec::epd_presets("bucket", "bucket", "bucket");
    let (three, words) = built(&three.expect("the presets"));
    assert_eq!(words, (false, [true, false]));
    assert!(at_rest(&three, MINE, false), "the pair's lists");
    assert!(!at_rest(&three, MINE, true), "its encoders too");
    let drawn = PolicySpec::epd_presets("round_robin", "bucket", "bucket");
    let (drawn, _) = built(&drawn.expect("the presets"));
    assert!(at_rest(&drawn, MINE, true), "an encode side that draws");
}

/// A picker of a host's own that leaves the placement to its binding's
/// rule, under the name of a stock picker that reads no count.
#[derive(Debug)]
struct ByItsRule;

impl Lifecycle for ByItsRule {}

impl Picker for ByItsRule {
    fn name(&self) -> &'static str {
        "random"
    }

    fn by_assignment(&self) -> bool {
        true
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        if let Some(&row) = kept.first() {
            out.push(target_of(&candidates[row as usize]));
        }
    }
}

/// A picker that leaves the placement to its binding's rule is placed by
/// the fewest requests in flight under `delegate` and under no rule,
/// whatever name it answers: its document's rows are read. An engine
/// built in code may hold such a picker of its host's under a stock
/// name, and the stock picker of that name rests its rows.
#[test]
fn a_picker_of_any_name_placed_by_its_rule_holds_its_document_to_a_read() {
    let under = |picker: Box<dyn Picker>| {
        let profile = Profile {
            name: "own".into(),
            filters: vec![Box::new(Healthy)],
            scorers: Vec::new(),
            picker,
        };
        let binding = Binding {
            model: "m".into(),
            profile: 0,
            ..single_binding()
        };
        Engine::new(vec![profile], vec![binding], 1, Needs::default()).rows_stand
    };
    assert!(under(Box::new(Random)), "the stock picker reads no count");
    assert!(!under(Box::new(ByItsRule)), "placed by the fewest requests");
}

/// Where a fact of the request chooses among a model's `epd` bindings, the
/// word is the word of the binding the request takes, for its pair's two
/// lists and for the three of a request the encode side lays its pass for.
/// Here the long prompts' binding scores its prefills by their load, and
/// every other request's runs round robin on its three sides: a short
/// prompt's rows rest, and a long prompt's are read. No one binding is the
/// model's.
#[test]
fn a_request_under_a_match_rests_by_the_binding_it_takes() {
    use crate::document::spec::Bounds;

    let three = |prefill| {
        PolicySpec::epd_presets("round_robin", prefill, "round_robin").expect("the presets")
    };
    let mut sized = three("round_robin");
    let scored = three("least_load").profiles["prefill"].clone();
    sized.profiles.insert("long".to_owned(), scored);
    let mut long = sized.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(4_096),
        max: None,
    });
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "long".to_owned());
    sized.bindings.insert(0, long);
    let (engine, words) = built(&sized);
    assert_eq!(words, (false, [true; 2]));
    assert!(engine.binding(MINE, Phase::Prefill).is_none());
    let asked = |tokens| RequestFacts {
        model: MINE,
        prompt_tokens: tokens,
        ..RequestFacts::default()
    };
    for encode in [false, true] {
        assert!(
            engine.rows_stand_under(&asked(4_095), || encode),
            "encode {encode}: the short prompt's binding stands"
        );
        assert!(
            !engine.rows_stand_under(&asked(4_096), || encode),
            "encode {encode}: the long prompt's binding scores"
        );
    }
}
