use super::{
    super::{DecisionScope, Picker, Scorer, TieBand, WeightedScorer, PICKS_BY_NO_SCORE},
    *,
};
use crate::{
    document::spec::{PolicySpec, ProfileSpec, ShadowSpec},
    engine::{
        decision::Targets,
        view::{Candidate, PoolFacts, RequestFacts},
    },
    stages::{
        filters::{Healthy, NotOverloaded, NotTried},
        scorers::tests::{candidate, kept},
        Lifecycle,
    },
    tracking::lease::EventSet,
};
#[cfg(feature = "in-process")]
use crate::{
    document::spec::{ProfileNames, ScoreSpec},
    engine::sticky_sessions::SessionVerdict,
};

const MODEL: &str = "model-a";

fn preset(name: &str) -> PolicySpec {
    PolicySpec::preset(name).expect("a built-in preset")
}

fn engine_of(document: &PolicySpec) -> Engine {
    document.validate().expect("the document validates")
}

/// The one profile of `name`'s preset.
fn profile_of(name: &str) -> ProfileSpec {
    let profile = preset(name).profiles.into_values().next();
    profile.expect("the preset's profile")
}

/// `live`'s preset with the profile of `twin`'s named as its binding's
/// shadow, under a name that sorts behind every preset's own.
fn shadowed_by(live: &str, twin: &str) -> PolicySpec {
    let mut document = preset(live);
    document.profiles.insert("twin".into(), profile_of(twin));
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    document
}

/// `live`'s preset under the sessions rule of the `manual` preset.
fn ruled(live: &str) -> PolicySpec {
    let mut document = preset(live);
    let manual = preset("manual");
    document.view.headers.clone_from(&manual.view.headers);
    document.set_rule(0, manual.rule(0).cloned());
    assert!(document.bindings[0].sessions.is_some(), "the preset's rule");
    document
}

/// A binding that names a shadow has each request decided whole, with
/// its shadow profile beside it: one pick would run none. So its place
/// is not one pick's, and both answers name the shadow. The same
/// profile under a binding that names none is picked alone.
#[test]
fn a_place_whose_binding_names_a_shadow_is_not_one_picks() {
    let mut document = shadowed_by("round_robin", "random");
    let mut plain = document.bindings[0].clone();
    plain.matcher.model = "alpha-*".to_owned();
    plain.shadow = None;
    let pattern = document.bindings[0].matcher.model.clone();
    document.bindings.insert(0, plain);
    let engine = engine_of(&document);

    let (profile, in_the_way) = ("round_robin", InTheWay::Shadow);
    let place = engine.place_for(MODEL, Phase::Single);
    assert_eq!(
        place,
        Place::NotAlone {
            profile,
            in_the_way
        }
    );
    let named = NotAlone {
        model: pattern.as_str(),
        phase: Phase::Single,
        profile,
        in_the_way,
    };
    assert_eq!(engine.not_alone(), Some(named));
    assert_eq!(in_the_way.to_string(), "the binding's shadow");

    let unshadowed = engine.place_for("alpha-1", Phase::Single);
    assert!(matches!(unshadowed, Place::Alone(_)), "{unshadowed:?}");
}

/// A sessions rule pins a keyed request ahead of the profile, which one
/// pick would step past. So a place under a rule is not one pick's,
/// whichever picker its profile holds, and both answers name the rule.
#[test]
fn a_place_whose_binding_states_a_sessions_rule_is_not_one_picks() {
    for profile in ["round_robin", "random", "passthrough"] {
        let plain = engine_of(&preset(profile));
        let before = plain.place_for(MODEL, Phase::Single);
        assert!(matches!(before, Place::Alone(_)), "{profile}: {before:?}");

        let engine = engine_of(&ruled(profile));
        let in_the_way = InTheWay::Sessions;
        let place = engine.place_for(MODEL, Phase::Single);
        assert_eq!(
            place,
            Place::NotAlone {
                profile,
                in_the_way
            },
            "{profile}"
        );
        let named = engine
            .not_alone()
            .map(|place| (place.phase, place.in_the_way));
        assert_eq!(named, Some((Phase::Single, in_the_way)), "{profile}");
    }
    let said = InTheWay::Sessions.to_string();
    assert_eq!(said, "the binding's sessions rule");
}

/// A stage of the profile is named ahead of its binding: a place that
/// names a stage says the same word under a sessions rule and under a
/// shadow.
#[test]
fn a_stage_is_named_ahead_of_the_binding() {
    let plain = engine_of(&preset("power_of_two"));
    let before = plain.place_for(MODEL, Phase::Single);
    let in_the_way = InTheWay::Scorer("least-load");
    let profile = "power_of_two";
    assert_eq!(
        before,
        Place::NotAlone {
            profile,
            in_the_way
        }
    );
    for document in [ruled(profile), shadowed_by(profile, "round_robin")] {
        let engine = engine_of(&document);
        assert_eq!(engine.place_for(MODEL, Phase::Single), before);
    }
}

/// A scorer stands in the way of one pick at every place but a single
/// request's, where it says it orders no row of such a request. `bucket`
/// orders a prefill's rows alone. So its preset's place is one pick's for
/// a single request, and at its prefill place the scorer orders. At a
/// decode's and at an encode request's place the scorer says it orders
/// nothing and stands in the way all the same: its word is taken at a
/// single request's place alone. Both sides of a pair under it say so too.
#[test]
fn a_scorer_that_orders_nothing_is_out_of_the_way_at_a_single_requests_place_alone() {
    let in_the_way = InTheWay::Scorer("bucket");
    let engine = engine_of(&preset("bucket"));
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        let place = engine.place_for(MODEL, phase);
        if phase == Phase::Single {
            assert!(matches!(place, Place::Alone(_)), "{place:?}");
            continue;
        }
        let profile = "bucket";
        let named = Place::NotAlone {
            profile,
            in_the_way,
        };
        assert_eq!(place, named, "{phase:?}");
    }
    let pair = PolicySpec::pair_presets("bucket", "bucket").expect("the pair presets");
    let engine = engine_of(&pair);
    for (phase, profile) in [(Phase::Prefill, "prefill"), (Phase::Decode, "decode")] {
        let named = Place::NotAlone {
            profile,
            in_the_way,
        };
        assert_eq!(engine.place_for(MODEL, phase), named, "{phase:?}");
    }
}

/// Every scorer of a profile is asked, not its first alone. A place is one
/// pick's where none of them orders its rows: `bucket`'s profile, and the
/// same profile with no scorer, whose picker draws among rows that all
/// tie. Beside a scorer that orders, the answer names that scorer,
/// ahead of `bucket` in the profile or behind it.
#[test]
fn the_first_scorer_that_orders_is_named_wherever_it_stands() {
    let with = |edit: &dyn Fn(&mut ProfileSpec)| {
        let mut document = preset("bucket");
        let profile = document.profiles.get_mut("bucket");
        edit(profile.expect("the preset's profile"));
        engine_of(&document)
    };
    let unscored = with(&|profile| profile.score.clear());
    let place = unscored.place_for(MODEL, Phase::Single);
    assert!(matches!(place, Place::Alone(_)), "{place:?}");
    for at in [0, 1] {
        let engine = with(&|profile| profile.score.insert(at, "least-load".into()));
        let named = Place::NotAlone {
            profile: "bucket",
            in_the_way: InTheWay::Scorer("least-load"),
        };
        assert_eq!(engine.place_for(MODEL, Phase::Single), named, "at {at}");
    }
}

/// A pair's binding names a shadow a side. The place of the side that
/// names one is not one pick's, and the other side's place says what
/// it says with no shadow named.
#[test]
fn a_pairs_place_is_not_one_picks_on_the_side_that_names_a_shadow() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let pair = pair.expect("the pair presets");
    let mut document = pair.clone();
    let twin = document.profiles["decode"].clone();
    document.profiles.insert("twin".into(), twin);
    let sides = [("decode".to_owned(), "twin".to_owned())];
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides.into()));
    let (plain, engine) = (engine_of(&pair), engine_of(&document));

    let before = plain.place_for(MODEL, Phase::Decode);
    assert!(matches!(before, Place::Alone(_)), "{before:?}");
    let (profile, in_the_way) = ("decode", InTheWay::Shadow);
    let decode = engine.place_for(MODEL, Phase::Decode);
    assert_eq!(
        decode,
        Place::NotAlone {
            profile,
            in_the_way
        }
    );
    let prefill = engine.place_for(MODEL, Phase::Prefill);
    assert_eq!(prefill, plain.place_for(MODEL, Phase::Prefill));
}

/// One pick decides every single place of a document where it decides each
/// binding's. The three presets one pick decides answer yes. One binding
/// whose single place asks more answers no for the whole document: a
/// scorer, a sessions rule and a shadow each ask more, and so does a
/// second binding beside one that asks nothing more, whichever of the two
/// is asked first. A pair's places are no single place: a document that
/// plans pairs alone answers yes, though its sides score.
#[cfg(feature = "in-process")]
#[test]
fn a_document_says_whether_one_pick_decides_each_single_place() {
    for profile in ["round_robin", "random", "passthrough"] {
        assert!(engine_of(&preset(profile)).singles_alone(), "{profile}");
        let under_rule = engine_of(&ruled(profile));
        assert!(!under_rule.singles_alone(), "{profile} under a rule");
    }
    assert!(!engine_of(&preset("power_of_two")).singles_alone());
    let shadowed = engine_of(&shadowed_by("round_robin", "random"));
    assert!(!shadowed.singles_alone());

    // Two bindings: the first names one model's place, the second every
    // other model's. One of the two places scores.
    for (named, others) in [
        ("round_robin", "power_of_two"),
        ("power_of_two", "round_robin"),
    ] {
        let mut document = preset(others);
        document.profiles.insert("named".into(), profile_of(named));
        let mut first = document.bindings[0].clone();
        first.matcher.model = "alpha-*".to_owned();
        first.profile = Some("named".into());
        document.bindings.insert(0, first);
        let engine = engine_of(&document);
        let alone = |model| matches!(engine.place_for(model, Phase::Single), Place::Alone(_));
        let said = (alone("alpha-1"), alone(MODEL));
        assert_eq!(said, (named == "round_robin", others == "round_robin"));
        assert!(!engine.singles_alone(), "{named} ahead of {others}");
    }

    let pair = PolicySpec::pair_presets("power_of_two", "power_of_two");
    let engine = engine_of(&pair.expect("the pair presets"));
    let prefill = engine.place_for(MODEL, Phase::Prefill);
    assert!(matches!(prefill, Place::NotAlone { .. }), "{prefill:?}");
    assert!(engine.singles_alone(), "no single place");
}

/// One pick decides a single place of a document for every request, and
/// the request of every other single place is made: the word a document
/// that counts its sends is asked before its placing call picks a place
/// that owes its send first. Each preset one pick decides answers yes,
/// alone and beside a place whose request is made, here one under a
/// scorer that reads the request's prompt. A document that names no place
/// one pick decides answers no. So does one that names a place whose
/// request the decision's pass answers by its list's word: a sessions
/// rule asks a key there, and a draw of two rows runs over a request's
/// bare facts. So does one a binding of which matches by a fact of the
/// request: no list has a word for its model.
#[cfg(feature = "in-process")]
#[test]
fn a_document_says_whether_one_pick_decides_a_single_place_and_the_others_are_made() {
    for profile in ["round_robin", "random", "passthrough"] {
        let engine = engine_of(&preset(profile));
        assert!(engine.singles_alone_or_made(), "{profile}");
        let under_rule = engine_of(&ruled(profile));
        assert!(!under_rule.singles_alone_or_made(), "{profile}: a key");
    }
    for profile in ["power_of_two", "cache_aware"] {
        let engine = engine_of(&preset(profile));
        assert!(!engine.singles_alone_or_made(), "{profile}: no pick");
    }

    // Two bindings: one pick decides the named model's place, and the
    // second names every other model's.
    let beside = |others: &str| {
        let mut document = preset(others);
        let turns = profile_of("round_robin");
        document.profiles.insert("named".into(), turns);
        let mut first = document.bindings[0].clone();
        first.matcher.model = "alpha-*".to_owned();
        first.profile = Some("named".into());
        document.bindings.insert(0, first);
        document
    };
    for (others, fits) in [("cache_aware", true), ("power_of_two", false)] {
        let engine = engine_of(&beside(others));
        assert_eq!(engine.singles_alone_or_made(), fits, "beside {others}");
    }
    let mut by_size = beside("cache_aware");
    by_size.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    assert!(by_size.bindings[0].matcher.prompt_tokens.is_some());
    let engine = engine_of(&by_size);
    assert!(!engine.singles_alone_or_made(), "a match by the request");
}

/// A place decided whole runs the shadow its binding names in the same
/// pass, over the same records. So a host has such a document decided
/// whole only where it feeds what the shadow profile's stages declare
/// too. Round robin asks nothing of a host. Under a shadow that reads
/// the workers' load reports it asks for them, and under a shadow that
/// reads a worker's record and no more it still asks nothing.
#[test]
fn a_shadows_needs_are_held_to_what_a_host_feeds() {
    let nothing = Needs::default();
    assert!(engine_of(&preset("round_robin")).single_and_fed(nothing));

    let engine = engine_of(&shadowed_by("round_robin", "least_load"));
    let declared = engine.needs_for(MODEL, Phase::Single);
    assert!(declared.loads, "the shadow's scorer reads reports");
    assert!(!engine.single_and_fed(nothing));
    assert!(engine.single_and_fed(declared));

    let engine = engine_of(&shadowed_by("round_robin", "random"));
    assert!(engine.single_and_fed(nothing));
}

/// What the short path of an engine in a gateway's own process is answered
/// of the model's single place under `document`: the place's profile, and
/// what that path asks a request's maker ahead of the place's one pick.
#[cfg(feature = "in-process")]
fn short_path(document: &PolicySpec) -> Option<(AloneProfile, AloneAsks)> {
    engine_of(document).alone_for(MODEL, Phase::Single)
}

/// The `manual` preset with `assignment` as its rule's.
#[cfg(feature = "in-process")]
fn manual_under(assignment: Assignment) -> PolicySpec {
    let mut document = preset("manual");
    let rule = document.rule_mut(0);
    rule.expect("the preset's rule").assignment = assignment;
    document
}

/// A profile whose picker leaves the placement to its binding's sessions
/// rule is one pick's for a request that states no key of the rule, where
/// the rule's assignment is `random`: the short path of an engine in a
/// gateway's own process is answered so, with the place's profile by its
/// position in the document. A caller that asks for picks of a picker
/// alone cannot say whether a request states a key: both of its answers
/// name the picker, as they did. A place nothing stands in the way of is
/// every request's one pick.
#[cfg(feature = "in-process")]
#[test]
fn a_rule_of_assignment_random_leaves_a_request_with_no_key_to_one_pick() {
    // A spare profile ahead of the bound one: the bound is the second.
    let mut document = preset("manual");
    document
        .profiles
        .insert("a_spare".into(), profile_of("random"));
    let engine = engine_of(&document);
    let (profile, in_the_way) = ("manual", InTheWay::Picker("manual"));
    let place = engine.place_for(MODEL, Phase::Single);
    assert_eq!(
        place,
        Place::NotAlone {
            profile,
            in_the_way
        }
    );
    let named = engine
        .not_alone()
        .map(|place| (place.phase, place.in_the_way));
    assert_eq!(named, Some((Phase::Single, in_the_way)));
    let asked = Some((AloneProfile(1), AloneAsks::SessionKey));
    assert_eq!(short_path(&document), asked);

    for every in ["round_robin", "random", "passthrough", "bucket"] {
        let alone = short_path(&preset(every));
        let nothing = Some((AloneProfile(0), AloneAsks::Nothing));
        assert_eq!(alone, nothing, "{every}");
    }
}

/// One pick decides a request with no key under the assignment `random`
/// alone. Under `min_load` and `min_group` the assignment reads every row
/// the filters keep, and under `delegate` and under a binding that states
/// no rule such a picker's profile reads them too. A shadow runs beside a
/// whole decision, and a profile that leaves a health test out is no one
/// pick's. The short path is answered no place under any of these, and a
/// caller is named what stands in the way of each as before.
#[cfg(feature = "in-process")]
#[test]
fn no_other_place_under_a_sessions_rule_is_one_picks() {
    let picker = InTheWay::Picker("manual");
    let mut unruled = preset("manual");
    unruled.set_rule(0, None);
    let mut unfiltered = preset("manual");
    let profile = unfiltered.profiles.get_mut("manual");
    profile.expect("the preset's profile").filter.remove(1);
    let places = [
        ("min_load", manual_under(Assignment::MinLoad), picker),
        ("min_group", manual_under(Assignment::MinGroup), picker),
        ("delegate", manual_under(Assignment::Delegate), picker),
        ("no rule", unruled, picker),
        ("a shadow", shadowed_by("manual", "random"), picker),
        (
            "a health test left out",
            unfiltered,
            InTheWay::NoFilter("not-overloaded"),
        ),
    ];
    for (what, document, in_the_way) in &places {
        assert_eq!(short_path(document), None, "{what}");
        let engine = engine_of(document);
        let place = engine.place_for(MODEL, Phase::Single);
        let named = match place {
            Place::NotAlone { in_the_way, .. } => Some(in_the_way),
            _ => None,
        };
        assert_eq!(named, Some(*in_the_way), "{what}: {place:?}");
    }
}

/// `live`'s preset under the `manual` preset's rule with `assignment`.
#[cfg(feature = "in-process")]
fn ruled_by(live: &str, assignment: Assignment) -> PolicySpec {
    let mut document = ruled(live);
    let rule = document.rule_mut(0);
    rule.expect("the preset's rule").assignment = assignment;
    document
}

/// A place that one pick of its picker decides under no rule is one pick's
/// under a sessions rule too, for a request that states no key of the
/// rule: the rule places no such request, whatever its assignment. The
/// short path is answered the place's profile and the word it asks the
/// request's maker. A caller that asks for picks of a picker alone cannot
/// say whether a request states a key: its answers name the rule, as they
/// did, and the document's single places are not every request's.
///
/// Each place reads the same with the scorer that only scores behind its
/// picker: the picker reads no score, so the scorer is left unasked, and
/// the rule is what a caller is named.
#[cfg(feature = "in-process")]
#[test]
fn a_sessions_rule_leaves_a_request_with_no_key_to_its_profiles_one_pick() {
    let asked = Some((AloneProfile(0), AloneAsks::SessionKeyByPicker));
    let assignments = [
        Assignment::Delegate,
        Assignment::Random,
        Assignment::MinLoad,
        Assignment::MinGroup,
    ];
    for profile in ["round_robin", "random", "passthrough"] {
        for assignment in assignments {
            let unscored = ruled_by(profile, assignment);
            let mut costed = unscored.clone();
            let live = costed.profiles.get_mut(profile);
            let cost = serde_json::from_str(COST).expect("a scorer");
            live.expect("the live profile").score = vec![cost];
            for (road, document) in [("no scorer", unscored), ("a scorer unasked", costed)] {
                let case = format!("{profile} under {assignment:?}, {road}");
                assert_eq!(short_path(&document), asked, "{case}");
                let engine = engine_of(&document);
                let in_the_way = InTheWay::Sessions;
                let place = engine.place_for(MODEL, Phase::Single);
                assert_eq!(
                    place,
                    Place::NotAlone {
                        profile,
                        in_the_way
                    },
                    "{case}"
                );
                assert!(!engine.singles_alone(), "{case}");
            }
        }
    }
}

/// What asks more of a request with no key keeps a ruled place off the
/// short path: a shadow runs beside a whole decision, and a canary
/// decides the requests a fact of each draws. A profile whose stages ask
/// more than one pick is named by its stage, under the rule as under
/// none. A caller is named the rule or the stage, as before. A binding
/// that matches by a fact of the request stands beside a rule over a
/// catalog that says its host keys a request by its own binding. The
/// short path is answered nothing for a model whose first binding asks
/// such a fact. Its answer under a rule stands for a model whose first
/// binding asks none: that place is every request's of the model.
#[cfg(feature = "in-process")]
#[test]
fn no_ruled_place_that_asks_more_is_one_picks() {
    let delegate = Assignment::Delegate;
    let mut shadowed = ruled_by("round_robin", delegate);
    shadowed
        .profiles
        .insert("twin".into(), profile_of("random"));
    shadowed.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    let mut canaried = ruled_by("round_robin", delegate);
    canaried
        .profiles
        .insert("z_next".into(), profile_of("random"));
    let canary = serde_json::json!({ "profile": "z_next", "percent": 5 });
    canaried.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(canaried.bindings[0].canary.is_some(), "the canary parses");
    let named = |document: &PolicySpec, model: &str| {
        let engine = engine_of(document);
        match engine.place_for(model, Phase::Single) {
            Place::NotAlone { in_the_way, .. } => Some(in_the_way),
            _ => None,
        }
    };
    for (what, document) in [("a shadow", &shadowed), ("a canary", &canaried)] {
        assert_eq!(short_path(document), None, "{what}");
        assert_eq!(named(document, MODEL), Some(InTheWay::Sessions), "{what}");
    }
    // A binding ahead that asks a fact of the request, with the rule on
    // both. The two name one key, so the stock table takes the document,
    // as a catalog that says its host keys a request by its own binding
    // does. The short path is answered nothing for a model the asking
    // binding names: each request of it is found its binding by its
    // facts. A model that binding does not name is the ruled binding's
    // whole, and the short path's answer under a rule stands for it.
    let mut sized = ruled_by("round_robin", delegate);
    let mut first = sized.bindings[0].clone();
    first.matcher.model = "chat-*".to_owned();
    first.matcher.prompt_tokens = serde_json::from_str(r#"{"min":4096}"#).ok();
    assert!(first.matcher.prompt_tokens.is_some());
    sized.bindings.insert(0, first);
    let stock = sized.validate().map(|_| ());
    assert!(stock.is_ok(), "{:?}", stock.err());
    let by_binding = crate::stages::StageRegistry::builtin().keying_by_binding();
    let taken = sized.validate_in(&by_binding, &[]);
    let engine = taken.expect("the catalog takes a rule beside a match");
    assert_eq!(engine.alone_for("chat-a", Phase::Single), None);
    assert_eq!(
        engine.place_for("chat-a", Phase::Single),
        Place::NotAlone {
            profile: "round_robin",
            in_the_way: InTheWay::RequestMatch
        }
    );
    let asked = Some((AloneProfile(0), AloneAsks::SessionKeyByPicker));
    assert_eq!(engine.alone_for(MODEL, Phase::Single), asked);
    // A profile whose stages ask more is named by its stage.
    for stage in ["power_of_two", "least_load"] {
        let ruled = ruled_by(stage, delegate);
        assert_eq!(short_path(&ruled), None, "{stage}");
        let unruled = named(&preset(stage), MODEL);
        let staged = unruled.is_some_and(|in_the_way| in_the_way != InTheWay::Sessions);
        assert!(staged, "{stage}: {unruled:?}");
        assert_eq!(named(&ruled, MODEL), unruled, "{stage}");
    }
}

/// The profile of the `consistent_hashing` preset in `document`.
#[cfg(feature = "in-process")]
fn ring_of(document: &mut PolicySpec) -> &mut ProfileSpec {
    let profile = document.profiles.get_mut("consistent_hashing");
    profile.expect("the preset's profile")
}

#[cfg(feature = "in-process")]
fn ring_with_overload_veto() -> ScoreSpec {
    serde_json::from_str(r#"{"consistent-hash":{"session_key_keeps_overloaded_owner":false}}"#)
        .expect("a ring that passes over an overloaded owner")
}

/// Only a caller that can ask about both keys knows when the ring ranks no row.
#[cfg(feature = "in-process")]
#[test]
fn the_plain_ring_alone_leaves_a_request_with_no_key_to_one_pick() {
    let mut bare = preset("consistent_hashing");
    ring_of(&mut bare).score = vec!["consistent-hash".into()];
    let mut disabled = bare.clone();
    ring_of(&mut disabled).score = vec![ring_with_overload_veto()];
    let in_the_way = InTheWay::Scorer("consistent-hash");
    for (what, document) in [
        ("omitted", bare),
        ("false", disabled),
        ("true", preset("consistent_hashing")),
    ] {
        let engine = engine_of(&document);
        let asked = Some((AloneProfile(0), AloneAsks::RingKey));
        assert_eq!(engine.alone_for(MODEL, Phase::Single), asked, "{what}");
        assert_eq!(
            engine.place_for(MODEL, Phase::Single),
            Place::NotAlone {
                profile: "consistent_hashing",
                in_the_way
            },
            "{what}"
        );
        let named = engine
            .not_alone()
            .map(|place| (place.phase, place.in_the_way));
        assert_eq!(named, Some((Phase::Single, in_the_way)), "{what}");
    }
}

/// A keyless draw must respect the binding and the profile's own rules for ranking and picking.
#[cfg(feature = "in-process")]
#[test]
fn no_other_place_of_a_ring_is_one_picks() {
    use crate::document::spec::{
        BestParams, BestWithTemperatureParams, BoundedLoadParams, ConsistentHashParams, PickStage,
        ScoreStage,
    };

    let scorer = InTheWay::Scorer("consistent-hash");
    let mut unfiltered = preset("consistent_hashing");
    ring_of(&mut unfiltered).filter.remove(1);
    let mut prefixed = preset("consistent_hashing");
    let prefix = ConsistentHashParams {
        prefix_tokens: Some(256),
        ..ConsistentHashParams::default()
    };
    ring_of(&mut prefixed).score = vec![ScoreStage::ConsistentHash(prefix).into()];
    let mut bounded = preset("consistent_hashing");
    let rule = ConsistentHashParams {
        bounded_load: Some(BoundedLoadParams::default()),
        ..ConsistentHashParams::default()
    };
    ring_of(&mut bounded).score = vec![ScoreStage::ConsistentHash(rule).into()];
    let mut second = preset("consistent_hashing");
    ring_of(&mut second).score = vec!["consistent-hash".into(), "least-load".into()];
    // A rule under a `view.routing_key` block takes its key from the block's
    // sources and names no header of its own.
    let mut ruled = preset("consistent_hashing");
    let mut rule = preset("manual").rule(0).cloned();
    if let Some(rule) = rule.as_mut() {
        rule.sticky_header = String::new();
        rule.headers = Vec::new();
    }
    assert!(rule.is_some(), "the preset's rule");
    ruled.set_rule(0, rule);
    let mut drawn = preset("consistent_hashing");
    ring_of(&mut drawn).score = vec!["consistent-hash".into()];
    let mut sampled = drawn.clone();
    ring_of(&mut sampled).pick = PickStage::Best(BestParams { sample: 8 }).into();
    let mut cold = drawn.clone();
    let zero = BestWithTemperatureParams { temperature: 0.0 };
    ring_of(&mut cold).pick = PickStage::BestWithTemperature(zero).into();
    ring_of(&mut drawn).pick = "random".into();
    // A canary's profile decides a share of the binding's requests, each
    // drawn by a fact one pick does not read.
    let mut canaried = preset("consistent_hashing");
    let next = profile_of("least_load");
    canaried.profiles.insert("next".into(), next);
    let canary = serde_json::json!({ "profile": "next", "percent": 5 });
    canaried.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(canaried.bindings[0].canary.is_some(), "the canary parses");
    let mut mixed = canaried.clone();
    let mut other = profile_of("consistent_hashing");
    other.score = vec![ring_with_overload_veto()];
    mixed.profiles.insert("next".into(), other);
    let places = [
        ("a sessions rule can assign the request", ruled, scorer),
        (
            "a shadow needs a whole decision",
            shadowed_by("consistent_hashing", "random"),
            scorer,
        ),
        ("a canary", canaried, scorer),
        ("a canary with a different overload setting", mixed, scorer),
        (
            "a health test left out",
            unfiltered,
            InTheWay::NoFilter("not-overloaded"),
        ),
        ("the prefix form", preset("prefix_hash"), scorer),
        ("a prompt can supply a key", prefixed, scorer),
        ("a load bound reads every worker's count", bounded, scorer),
        ("a second scorer can break the tie", second, scorer),
        ("sampled best", sampled, scorer),
        ("zero temperature", cold, scorer),
        ("another picker", drawn, scorer),
    ];
    for (what, document, in_the_way) in &places {
        assert_eq!(short_path(document), None, "{what}");
        let engine = engine_of(document);
        let place = engine.place_for(MODEL, Phase::Single);
        let named = match place {
            Place::NotAlone { in_the_way, .. } => Some(in_the_way),
            _ => None,
        };
        assert_eq!(named, Some(*in_the_way), "{what}: {place:?}");
    }
}

/// The profile of the `power_of_two` preset in `document`.
#[cfg(feature = "in-process")]
fn two_draws_of(document: &mut PolicySpec) -> &mut ProfileSpec {
    let profile = document.profiles.get_mut("power_of_two");
    profile.expect("the preset's profile")
}

/// The stages of the `power_of_two` preset read of a request its seed and
/// the decision's instant alone: its picker draws two rows by the seed,
/// and its scorer costs the rows it is handed. The place asks a whole
/// decision of every request, so a caller that asks for picks of a picker
/// alone is named the scorer by both of its answers, as it was. The short
/// path of an engine in a gateway's own process is answered that no pick
/// decides the place and that its decision reads no request made, with
/// the place's profile by its position in the document.
#[cfg(feature = "in-process")]
#[test]
fn a_place_whose_stages_read_no_request_is_decided_with_none_made() {
    // A spare profile ahead of the bound one: the bound is the second.
    let mut document = preset("power_of_two");
    document
        .profiles
        .insert("a_spare".into(), profile_of("random"));
    let engine = engine_of(&document);
    let (profile, in_the_way) = ("power_of_two", InTheWay::Scorer("least-load"));
    let place = engine.place_for(MODEL, Phase::Single);
    assert_eq!(
        place,
        Place::NotAlone {
            profile,
            in_the_way
        }
    );
    let named = engine
        .not_alone()
        .map(|place| (place.phase, place.in_the_way));
    assert_eq!(named, Some((Phase::Single, in_the_way)));
    assert!(!engine.singles_alone(), "no pick decides the place");
    let asked = Some((AloneProfile(1), AloneAsks::Bare));
    assert_eq!(short_path(&document), asked);
}

/// A whole decision reads no request made at that one kind of place alone.
/// A stage that does not say what it reads is taken to read the request:
/// the picker that compares its two draws by their counts first, the
/// picker that takes the best score, and a second scorer. A sessions rule
/// places by a key the request made states, a shadow decides behind a
/// request made, and a canary draws its requests by a fact of each. A
/// profile that leaves a health test out names the test. The short path
/// is answered no place under any of these, and a caller is named what
/// stands in the way of each as before.
#[cfg(feature = "in-process")]
#[test]
fn no_other_place_is_decided_with_no_request_made() {
    use crate::policies::power_of_two::PowerOfTwoMetric;

    let scorer = InTheWay::Scorer("least-load");
    let counted = PolicySpec::power_of_two(PowerOfTwoMetric::Requests);
    // `session-affinity` does not say what it reads: it scores a row by the
    // request's session.
    let mut second = preset("power_of_two");
    two_draws_of(&mut second)
        .score
        .push("session-affinity".into());
    let mut unfiltered = preset("power_of_two");
    two_draws_of(&mut unfiltered).filter.remove(1);
    let mut canaried = preset("power_of_two");
    canaried
        .profiles
        .insert("next".into(), profile_of("random"));
    let canary = serde_json::json!({ "profile": "next", "percent": 5 });
    canaried.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(canaried.bindings[0].canary.is_some(), "the canary parses");
    let places = [
        (
            "two draws compared by count first",
            counted.expect("a form of the preset"),
            scorer,
        ),
        ("the best score's picker", preset("least_load"), scorer),
        ("a second scorer", second, scorer),
        ("a sessions rule", ruled("power_of_two"), scorer),
        ("a shadow", shadowed_by("power_of_two", "random"), scorer),
        ("a canary", canaried, scorer),
        (
            "a health test left out",
            unfiltered,
            InTheWay::NoFilter("not-overloaded"),
        ),
    ];
    for (what, document, in_the_way) in &places {
        assert_eq!(short_path(document), None, "{what}");
        let engine = engine_of(document);
        let place = engine.place_for(MODEL, Phase::Single);
        let named = match place {
            Place::NotAlone { in_the_way, .. } => Some(in_the_way),
            _ => None,
        };
        assert_eq!(named, Some(*in_the_way), "{what}: {place:?}");
    }
}

/// What keeps a place from a draw or from one pick, and the edit of a
/// profile that states it.
#[cfg(feature = "in-process")]
type Undrawn = (&'static str, fn(&mut ProfileSpec));

/// `document` with a copy of its first binding ahead of it that asks a
/// prompt of eight tokens or more and names `long`, a copy of that
/// binding's profile: a model's requests are found their bindings by
/// their size.
#[cfg(feature = "in-process")]
fn sized(mut document: PolicySpec) -> PolicySpec {
    let named = document.bindings[0]
        .profile
        .as_ref()
        .and_then(ProfileNames::one);
    let long = document.profiles[named.expect("a binding of one profile")].clone();
    document.profiles.insert("long".into(), long);
    let mut first = document.bindings[0].clone();
    first.matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    assert!(first.matcher.prompt_tokens.is_some(), "the size parses");
    first.profile = Some("long".into());
    document.bindings.insert(0, first);
    document
}

/// A document a binding of which states a fact of the request in its
/// `match` says whether each of its single places is drawn but for that
/// match: its picker's draw of two rows decides the place for the requests
/// its binding takes, and the binding asks nothing beside its profile and
/// the facts that find it. A request's profile is then the one of the
/// binding its facts find. No answer a caller reads turns under it: a
/// caller that asks for picks of a picker alone is named the match at the
/// model's place and the scorer by the walk, the short path is answered no
/// place, and the word of a draw for every request stays no. Each thing
/// that keeps a place from a draw, or that a binding asks beside its
/// match, keeps the word at no, under either binding.
#[cfg(feature = "in-process")]
#[test]
fn a_document_says_whether_each_single_place_is_drawn_but_for_its_match() {
    let stock = engine_of(&preset("power_of_two"));
    assert!(stock.singles_drawn(), "every request's draw");
    assert!(!stock.singles_drawn_by_request(), "no request field");

    let document = sized(preset("power_of_two"));
    let engine = engine_of(&document);
    assert!(engine.singles_drawn_by_request());
    assert!(!engine.singles_drawn() && !engine.singles_alone());
    let (profile, in_the_way) = ("long", InTheWay::RequestMatch);
    assert_eq!(
        engine.place_for(MODEL, Phase::Single),
        Place::NotAlone {
            profile,
            in_the_way
        }
    );
    let walked = engine
        .not_alone()
        .map(|place| (place.phase, place.in_the_way));
    let scorer = InTheWay::Scorer("least-load");
    assert_eq!(walked, Some((Phase::Single, scorer)));
    assert_eq!(short_path(&document), None);
    let drawn_by = |prompt_tokens| {
        let facts = RequestFacts {
            model: MODEL,
            phase: Phase::Single,
            prompt_tokens,
            ..RequestFacts::default()
        };
        engine.drawn_profile_of(&facts).0
    };
    assert_eq!(drawn_by(8), Some(AloneProfile(0)), "long");
    assert_eq!(drawn_by(7), Some(AloneProfile(1)), "the preset's own");

    // The rule stands on both bindings: the two name one key.
    let ruled = sized(ruled("power_of_two"));
    let mut turned = vec![("a sessions rule".to_owned(), ruled)];
    let stages: [Undrawn; 5] = [
        ("two draws compared by count first", |own| {
            own.pick = "power-of-two-count-first".into();
        }),
        ("the best score's picker", |own| own.pick = "best".into()),
        ("a picker that takes turns", |own| {
            own.pick = "round-robin".into();
        }),
        ("a second scorer", |own| {
            own.score.push("session-affinity".into());
        }),
        ("a health test left out", |own| {
            own.filter.remove(1);
        }),
    ];
    for name in ["long", "power_of_two"] {
        for (what, edit) in stages {
            let mut document = sized(preset("power_of_two"));
            let own = document.profiles.get_mut(name);
            edit(own.expect("a profile of the document"));
            turned.push((format!("{what} under {name}"), document));
        }
    }
    turned.extend(asking_more(&sized(preset("power_of_two"))));
    let holding = taking();
    for (what, document) in &turned {
        let taken = document.validate_in(&holding, &[]);
        let engine = taken.unwrap_or_else(|refused| panic!("{what}: {refused:?}"));
        assert!(!engine.singles_drawn_by_request(), "{what}");
        assert!(!engine.singles_drawn(), "{what}");
    }
}

/// A request's profile is found ahead of its maker by the lookup that
/// finds its decision's binding. Under a table that asks its bindings,
/// under one that holds them and under a document the engine walks, the
/// two name one profile for a request of each binding, and neither names
/// one for a request no binding takes.
///
/// The lookup ahead hands on the place to lend the decision behind it.
/// Under a table it is the binding's, and the one past the last binding
/// for a request none takes: the lookup's miss is lent too. Under a
/// document the engine walks there is none.
#[cfg(feature = "in-process")]
#[test]
fn a_profile_found_ahead_is_the_one_a_decisions_lookup_finds() {
    type Found = (Option<AloneProfile>, Option<usize>);
    fn found(engine: &Engine, model: &str, prompt_tokens: u32) -> Found {
        let facts = RequestFacts {
            model,
            phase: Phase::Single,
            prompt_tokens,
            ..RequestFacts::default()
        };
        let (ahead, lent) = engine.drawn_profile_of(&facts);
        let decided = engine.resolve_of(&facts, facts.phase);
        let decided = decided.map(|(_, index, _)| AloneProfile(index));
        assert_eq!(ahead, decided, "{model} of {prompt_tokens} tokens");
        (ahead, lent)
    }
    // Each binding names its model whole: a request of another has none.
    let mut asking = sized(preset("power_of_two"));
    for binding in &mut asking.bindings {
        MODEL.clone_into(&mut binding.matcher.model);
    }
    let mut walked = preset("power_of_two");
    MODEL.clone_into(&mut walked.bindings[0].matcher.model);
    // More bindings that name an id than a walk is asked to pass, the
    // last under a profile of its own.
    let mut held = walked.clone();
    for id in ["model-b", "model-c", "model-d", "model-e"] {
        let mut other = held.bindings[0].clone();
        id.clone_into(&mut other.matcher.model);
        held.bindings.push(other);
    }
    held.profiles.insert("long".into(), profile_of("random"));
    held.bindings[4].profile = Some("long".into());

    let (long, own) = (Some(AloneProfile(0)), Some(AloneProfile(1)));
    let engine = engine_of(&asking);
    assert!(engine.by_model.is_some(), "a table that asks");
    assert_eq!(found(&engine, MODEL, 8), (long, Some(0)), "long");
    assert_eq!(found(&engine, MODEL, 7), (own, Some(1)), "its own");
    assert_eq!(found(&engine, "model-z", 8), (None, Some(2)), "nobody's");

    let engine = engine_of(&held);
    assert!(engine.by_model.is_some(), "a table that holds its bindings");
    assert_eq!(found(&engine, MODEL, 8), (own, Some(0)), "the first");
    assert_eq!(found(&engine, "model-e", 8), (long, Some(4)), "long");
    assert_eq!(found(&engine, "model-z", 8), (None, Some(5)), "nobody's");

    let engine = engine_of(&walked);
    assert!(engine.by_model.is_none(), "a document the engine walks");
    assert_eq!(
        found(&engine, MODEL, 8),
        (Some(AloneProfile(0)), None),
        "its one"
    );
    assert_eq!(found(&engine, "model-z", 8), (None, None), "nobody's");
}

/// A model's own bindings find a request what the lookup of every binding
/// finds it: its profile and the place to lend its decision. A list of one
/// model's workers keeps those bindings, each with its place, the sizes it
/// takes and the profile it names, so the two are held alike here for a
/// request of each binding and for one that none takes, with the bindings
/// of two other models ahead of them and behind. They are the bindings
/// whose pattern takes the model at the phase, in the document's order.
/// A document that states no request field has none, under a table that
/// holds its bindings and under one the engine walks.
#[cfg(feature = "in-process")]
#[test]
fn a_models_own_bindings_find_what_the_lookup_of_every_binding_finds() {
    type Found = (Option<AloneProfile>, Option<usize>);
    fn found(engine: &Engine, model: &str, takers: &ModelTakers, prompt_tokens: u32) -> Found {
        let facts = RequestFacts {
            model,
            phase: Phase::Single,
            prompt_tokens,
            ..RequestFacts::default()
        };
        let among = takers.found(&facts);
        let looked = engine.drawn_profile_of(&facts);
        assert_eq!(among, looked, "{model} of {prompt_tokens} tokens");
        among
    }
    // Five bindings: model-b's, then the model's three, then model-c's.
    // The model's first asks a prompt of sixteen tokens or more, its
    // second one of eight or more, and its third asks nothing.
    let mut asking = sized(preset("power_of_two"));
    for binding in &mut asking.bindings {
        MODEL.clone_into(&mut binding.matcher.model);
    }
    let plain = asking.bindings[1].clone();
    let of = |id: &str| {
        let mut other = plain.clone();
        id.clone_into(&mut other.matcher.model);
        other
    };
    let mut longest = plain.clone();
    longest.matcher.prompt_tokens = serde_json::from_str(r#"{"min":16}"#).ok();
    assert!(longest.matcher.prompt_tokens.is_some(), "the size parses");
    asking.bindings.insert(0, longest);
    asking.bindings.insert(0, of("model-b"));
    asking.bindings.push(of("model-c"));
    let engine = engine_of(&asking);
    assert!(engine.matches_requests(), "two bindings ask a request");

    let (long, stock) = (Some(AloneProfile(0)), Some(AloneProfile(1)));
    let takers = |model: &str| engine.takers_of(model, Phase::Single);
    let own = takers(MODEL).expect("a table that asks");
    assert_eq!(own.places(), [1, 2, 3], "the model's three, in order");
    let other = takers("model-b").expect("a table that asks");
    assert_eq!(other.places(), [0], "model-b's one");
    let nobodys = takers("model-z").expect("a table that asks");
    assert!(nobodys.places().is_empty(), "no binding takes the model");

    let model = |size| found(&engine, MODEL, &own, size);
    assert_eq!(model(16), (stock, Some(1)), "the longest, ahead of long");
    assert_eq!(model(15), (long, Some(2)), "long");
    assert_eq!(model(8), (long, Some(2)), "long, at its bound");
    assert_eq!(model(7), (stock, Some(3)), "the one that asks nothing");
    let another = found(&engine, "model-b", &other, 16);
    assert_eq!(another, (stock, Some(0)), "model-b's own");
    let nobody = found(&engine, "model-z", &nobodys, 16);
    assert_eq!(nobody, (None, Some(5)), "the place past the last binding");

    // No request field: no bindings are kept, and the lookup alone answers.
    let mut walked = preset("power_of_two");
    MODEL.clone_into(&mut walked.bindings[0].matcher.model);
    let mut held = walked.clone();
    for id in ["model-b", "model-c", "model-d", "model-e"] {
        let mut other = held.bindings[0].clone();
        id.clone_into(&mut other.matcher.model);
        held.bindings.push(other);
    }
    for (what, document) in [("walked", walked), ("held in a table", held)] {
        let engine = engine_of(&document);
        assert!(!engine.matches_requests(), "{what}");
        assert_eq!(engine.takers_of(MODEL, Phase::Single), None, "{what}");
    }
}

/// `document`, of two bindings, with each thing a binding asks of a
/// request beside its match, on either binding: a shadow, a canary, a
/// label, and an admission that is on, of a load limit and of a rate limit.
#[cfg(feature = "in-process")]
fn asking_more(document: &PolicySpec) -> Vec<(String, PolicySpec)> {
    let mut turned = Vec::new();
    for at in [0, 1] {
        let mut shadowed = document.clone();
        let twin = profile_of("random");
        shadowed.profiles.insert("twin".into(), twin);
        shadowed.bindings[at].shadow = Some(ShadowSpec::Profile("twin".into()));
        turned.push((format!("a shadow on binding {at}"), shadowed));
        let mut canaried = document.clone();
        let next = profile_of("random");
        canaried.profiles.insert("z_next".into(), next);
        let canary = serde_json::json!({ "profile": "z_next", "percent": 5 });
        canaried.bindings[at].canary = serde_json::from_value(canary).ok();
        assert!(canaried.bindings[at].canary.is_some(), "the canary parses");
        turned.push((format!("a canary on binding {at}"), canaried));
        let mut labelled = document.clone();
        labelled.view.labels = vec!["tier=gold".to_owned()];
        labelled.bindings[at].labels = vec!["tier=gold".to_owned()];
        turned.push((format!("a label on binding {at}"), labelled));
        let load_limit = serde_json::json!({
            "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        });
        let limit = serde_json::json!({
            "rate_limits": [{ "by": "admission", "requests_per_minute": 3 }],
        });
        for (what, written) in [
            ("an admission's load limit", load_limit),
            ("a limit", limit),
        ] {
            let mut admitted = document.clone();
            let admission = serde_json::from_value(written);
            let admission = admission.expect("a well-formed admission");
            admitted.admissions.insert("batch".to_owned(), admission);
            let named = serde_json::from_value(serde_json::json!("batch"));
            admitted.bindings[at].admission = named.ok();
            assert!(admitted.bindings[at].admission.is_some(), "its name parses");
            turned.push((format!("{what} on binding {at}"), admitted));
        }
    }
    turned
}

/// The crate's own stages as a host states them that takes each document
/// of these two cases: it holds a request to its binding's labels, keys
/// a request by the binding that takes it, and states each request's
/// priority band.
#[cfg(feature = "in-process")]
fn taking() -> crate::stages::StageRegistry {
    let stages = crate::stages::StageRegistry::builtin();
    stages
        .holding_labels()
        .keying_by_binding()
        .stating_priorities()
}

/// A document a binding of which states a fact of the request in its
/// `match` says whether one pick decides each of its single places but for
/// that match: the binding asks nothing beside its profile and the facts
/// that find it, and the profile's stages ask no more than one pick. No
/// answer a caller reads turns under it: a caller that asks for picks of a
/// picker alone is named the match, by the model's place and by the walk,
/// the short path is answered no place, and the word of one pick for
/// every request stays no. The word of a draw says no of such a document,
/// and this word says no of a document whose places are drawn. It says no
/// where no single place is found by a match too, though a pair's binding
/// states a fact of the request: the word of every request stands there.
/// Each thing that keeps a place from one pick, or that a binding asks
/// beside its match, keeps the word at no, under either binding.
#[cfg(feature = "in-process")]
#[test]
fn a_document_says_whether_one_pick_decides_each_single_place_but_for_its_match() {
    let in_the_way = InTheWay::RequestMatch;
    for name in ["round_robin", "random", "passthrough"] {
        let stock = engine_of(&preset(name));
        assert!(
            !stock.singles_alone_by_request(),
            "{name}: no request field"
        );

        let document = sized(preset(name));
        let engine = engine_of(&document);
        assert!(engine.singles_alone_by_request(), "{name}");
        let others = engine.singles_alone() || engine.singles_drawn_by_request();
        assert!(!others, "{name}: the two other words");
        let profile = "long";
        assert_eq!(
            engine.place_for(MODEL, Phase::Single),
            Place::NotAlone {
                profile,
                in_the_way
            },
            "{name}"
        );
        let walked = engine
            .not_alone()
            .map(|place| (place.phase, place.in_the_way));
        assert_eq!(walked, Some((Phase::Single, in_the_way)), "{name}");
        assert_eq!(short_path(&document), None, "{name}");
    }
    let drawn = engine_of(&sized(preset("power_of_two")));
    assert!(!drawn.singles_alone_by_request(), "a drawn place");

    // Every single place is every request's one pick, beside a pair's
    // binding of other models that states a fact of the request.
    let paired = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut paired = paired.expect("the pair presets");
    "pair-*".clone_into(&mut paired.bindings[0].matcher.model);
    paired.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    let single = preset("round_robin");
    paired.profiles.extend(single.profiles);
    paired.bindings.extend(single.bindings);
    "single-*".clone_into(&mut paired.bindings[1].matcher.model);
    let paired = paired.validate_in(&taking(), &[]);
    let paired = paired.expect("the document validates");
    assert!(paired.matches_requests(), "a pair's binding states a fact");
    assert!(paired.singles_alone(), "every request's one pick");
    assert!(!paired.singles_alone_by_request(), "no place by a match");

    // The rule stands on both bindings, which then name one key, and on
    // either alone: on the binding that matches by a fact, and on the
    // one behind it, a rule's place beside a matched place.
    let ruled = sized(ruled("round_robin"));
    let mut turned = vec![("a sessions rule".to_owned(), ruled.clone())];
    for at in [0, 1] {
        let mut on_one = ruled.clone();
        on_one.bindings[1 - at].sessions = None;
        turned.push((format!("a sessions rule on binding {at} alone"), on_one));
    }
    let stages: [Undrawn; 3] = [
        ("the best score's picker", |own| {
            own.score.push("least-requests".into());
            own.pick = "best".into();
        }),
        ("a draw of two rows", |own| {
            own.score.push("least-load".into());
            own.pick = "power-of-two".into();
        }),
        ("a health test left out", |own| {
            own.filter.remove(1);
        }),
    ];
    for name in ["long", "round_robin"] {
        for (what, edit) in stages {
            let mut document = sized(preset("round_robin"));
            let own = document.profiles.get_mut(name);
            edit(own.expect("a profile of the document"));
            turned.push((format!("{what} under {name}"), document));
        }
    }
    turned.extend(asking_more(&sized(preset("round_robin"))));
    let holding = taking();
    for (what, document) in &turned {
        let taken = document.validate_in(&holding, &[]);
        let engine = taken.unwrap_or_else(|refused| panic!("{what}: {refused:?}"));
        assert!(!engine.singles_alone_by_request(), "{what}");
        assert!(!engine.singles_alone(), "{what}");
    }
}

/// `least-cost` as a document's build makes it where no term names a send
/// or a signal: the scorer that only scores.
const COST: &str = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
    "unreported":"missing-as-zero"}}"#;

/// `picker`'s preset with the scorers `score` in its profile, each as a
/// document writes it.
fn scored(picker: &str, score: &[&str]) -> PolicySpec {
    let mut document = preset(picker);
    let profile = document.profiles.get_mut(picker);
    let profile = profile.expect("the preset's profile");
    let stage = |text: &&str| serde_json::from_str(text).expect("a scorer");
    profile.score = score.iter().map(stage).collect();
    document
}

/// What stands in the way of one pick at the single request's place of
/// `document`: none where one pick decides it. The walk of every place
/// ([`Engine::not_alone`]) is held to the same answer of that place: it
/// asks a binding's single request first, and names it where it is not
/// one pick's.
fn in_the_way_of(document: &PolicySpec) -> Option<InTheWay> {
    let engine = engine_of(document);
    let walked = engine.not_alone();
    let first = walked.map(|place| (place.phase, place.in_the_way));
    match engine.place_for(MODEL, Phase::Single) {
        Place::Alone(_) => {
            let single = first.is_some_and(|(phase, _)| phase == Phase::Single);
            assert!(!single, "the walk names no single request's place");
            None
        }
        Place::NotAlone { in_the_way, .. } => {
            let named = Some((Phase::Single, in_the_way));
            assert_eq!(first, named, "the walk names it first");
            Some(in_the_way)
        }
        place => panic!("a bound place, not {place:?}"),
    }
}

/// The rotation reads no score. So the scorer that only scores orders no
/// pick under it: the engine leaves it unasked at a single request's
/// place, and one pick decides that place as it decides the preset's.
/// The walk of every place then names the binding's next place, a
/// prefill's, where the scorer stands in the way as before.
#[test]
fn round_robin_reads_no_score_and_leaves_a_scorer_that_only_scores_unasked() {
    let document = scored("round_robin", &[COST]);
    assert_eq!(in_the_way_of(&document), None);
    let engine = engine_of(&document);
    let walked = engine.not_alone();
    let next = walked.map(|place| (place.phase, place.in_the_way));
    let scorer = InTheWay::Scorer("least-cost");
    assert_eq!(next, Some((Phase::Prefill, scorer)));
}

/// `random` draws, whatever a scorer wrote: the same scorer is left
/// unasked under it.
#[test]
fn random_reads_no_score_and_leaves_a_scorer_that_only_scores_unasked() {
    assert_eq!(in_the_way_of(&scored("random", &[COST])), None);
}

/// `passthrough` takes the first worker its test keeps, whatever a scorer
/// wrote: the same scorer is left unasked under it.
#[test]
fn passthrough_reads_no_score_and_leaves_a_scorer_that_only_scores_unasked() {
    assert_eq!(in_the_way_of(&scored("passthrough", &[COST])), None);
}

/// `best` takes the best score, and draws only among scores that tie. So
/// it is no picker that reads no score, and the scorer that only scores
/// orders its pick: beside `best` that scorer stands in the way. Its
/// whole pass follows the scores: two score rows that order the same
/// rows in opposite ways name other workers first.
#[test]
fn best_reads_the_scores_so_the_same_scorer_stands_in_the_way() {
    let document = scored("bucket", &[COST]);
    let picker = &document.profiles["bucket"].pick;
    assert_eq!(picker.name(), "best", "the preset's picker");
    let named = Some(InTheWay::Scorer("least-cost"));
    assert_eq!(in_the_way_of(&document), named);

    let (rising, falling) = (
        named_under("bucket", &RISING),
        named_under("bucket", &FALLING),
    );
    assert_eq!(rising[0].first(), Some(&3), "the best of the rising row");
    assert_eq!(falling[0].first(), Some(&0), "the best of the falling row");
}

/// Two score rows that order the same four rows in opposite ways.
const RISING: [f32; 4] = [0.1, 0.4, 0.7, 1.0];
const FALLING: [f32; 4] = [1.0, 0.7, 0.4, 0.1];

/// The workers the picker of `picker`'s preset names over four rows that
/// score as `scores` say, by their places, as a whole pass asks it: three
/// requests in a row under one seed. The picker is the one a spec's
/// build makes, new for this call, so a rotation starts from one word.
fn named_under(picker: &str, scores: &[f32; 4]) -> Vec<Vec<u32>> {
    let engine = engine_of(&preset(picker));
    let stage = &engine.profiles[0].picker;
    let rows: Vec<Candidate> = (0..4).map(|row| candidate(row, 0)).collect();
    let facts = RequestFacts {
        seed: 7,
        ..RequestFacts::default()
    };
    let named = |_| {
        let mut out = Targets::new();
        stage.pick(
            &facts,
            &rows,
            &kept(4),
            scores,
            TieBand::NORMALIZED,
            &mut out,
        );
        out.iter().map(|target| target.position).collect()
    };
    (0..3).map(named).collect()
}

/// Holds a picker of the list to the word that lists it
/// ([`PICKS_BY_NO_SCORE`]): its whole pass names the same workers
/// whatever the scores say. A picker that came to read a score would
/// stay on the list and leave a scorer unasked wrongly: its case here
/// fails first.
fn names_alike(picker: &str) {
    let engine = engine_of(&preset(picker));
    let name = engine.profiles[0].picker.name();
    assert!(PICKS_BY_NO_SCORE.contains(&name), "{name} is listed");
    let rising = named_under(picker, &RISING);
    assert!(rising.iter().all(|named| !named.is_empty()), "{rising:?}");
    assert_eq!(rising, named_under(picker, &FALLING), "{name}");
}

/// The rotation takes the same turns of its set whatever the scores say.
#[test]
fn round_robin_names_the_same_workers_whatever_the_scores_say() {
    names_alike("round_robin");
}

/// `random` draws the same workers by one seed whatever the scores say.
#[test]
fn random_names_the_same_workers_whatever_the_scores_say() {
    names_alike("random");
}

/// `passthrough` names the rows kept in their order whatever the scores
/// say.
#[test]
fn passthrough_names_the_same_workers_whatever_the_scores_say() {
    names_alike("passthrough");
}

/// The scorer's name stands for three types, and one of them only scores.
/// Where a term names a send, the build makes the type that reads its
/// profile's count of sends. Where a term names a signal, it makes the
/// type that reads the signal's cells. Each does more than score, and
/// stands in the way under the rotation.
#[test]
fn least_cost_that_reads_a_send_or_a_signal_stands_in_the_way() {
    let named = Some(InTheWay::Scorer("least-cost"));
    let sends = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1,
        "sent.requests":1000},"unreported":"missing-as-zero"}}"#;
    assert_eq!(in_the_way_of(&scored("round_robin", &[sends])), named);

    let signal = r#"{"least-cost":{"terms":{"signal.backlog":1},
        "unreported":"missing-as-zero"}}"#;
    let mut document = scored("round_robin", &[signal]);
    let tokens = serde_json::from_str(r#"{"unit":"tokens"}"#).expect("a signal");
    document.signals.insert("backlog".into(), tokens);
    assert_eq!(in_the_way_of(&document), named);
}

/// One scorer stands on the list. Any other of the stock catalog stands
/// in the way under the same three pickers, and so does the listed one
/// beside it: every scorer of a profile is asked, or none is.
#[test]
fn no_scorer_off_the_list_is_left_unasked() {
    for picker in ["round_robin", "random", "passthrough"] {
        let other = scored(picker, &[r#""least-requests""#]);
        let named = Some(InTheWay::Scorer("least-requests"));
        assert_eq!(in_the_way_of(&other), named, "{picker}");
        let beside = scored(picker, &[COST, r#""least-requests""#]);
        let named = Some(InTheWay::Scorer("least-cost"));
        assert_eq!(in_the_way_of(&beside), named, "{picker}");
    }
}

/// The scorer is left unasked at a single request's place and at no
/// other: on each side of a pair it stands in the way under the rotation,
/// as a scorer that says it orders no row does.
#[test]
fn a_scorer_is_left_unasked_at_a_single_requests_place_alone() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut pair = pair.expect("the pair presets");
    for profile in pair.profiles.values_mut() {
        profile.score = vec![serde_json::from_str(COST).expect("a scorer")];
    }
    let engine = engine_of(&pair);
    for (phase, profile) in [(Phase::Prefill, "prefill"), (Phase::Decode, "decode")] {
        let named = Place::NotAlone {
            profile,
            in_the_way: InTheWay::Scorer("least-cost"),
        };
        assert_eq!(engine.place_for(MODEL, phase), named, "{phase:?}");
    }
}

/// A host's stage that answers a name of the stock catalog. The picker
/// says it picks alone, the scorer writes one value a row, and neither
/// refuses a request by a report. Every other word is the default's.
#[derive(Debug)]
struct Named(&'static str);

impl Lifecycle for Named {}

impl Picker for Named {
    fn name(&self) -> &'static str {
        self.0
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }
}

impl Scorer for Named {
    fn name(&self) -> &'static str {
        self.0
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }
}

/// The two lists are names, and a name says whose a stage is only where
/// a catalog made it. An engine built in code holds whatever its host
/// handed it: here a picker and a scorer of the host's own that answer
/// the rotation's name and the listed scorer's. Told nothing, the engine
/// names the scorer in the way. The builder's word alone leaves it
/// unasked, and that word is said on the document's road and nowhere
/// else.
#[test]
fn a_name_is_read_only_where_the_builder_says_whose_the_stages_are() {
    let mut profile = Profile::of("turns".to_owned(), Box::new(Named("round-robin")));
    profile.filters = vec![
        Box::new(Healthy),
        Box::new(NotOverloaded),
        Box::new(NotTried),
    ];
    let scorer = WeightedScorer::of(Box::new(Named("least-cost")), 1.0);
    profile.scorers = vec![scorer];
    let binding = Binding::of("*".to_owned(), 0);
    let mut engine = Engine::new(vec![profile], vec![binding], 1, Needs::default());
    let named = Place::NotAlone {
        profile: "turns",
        in_the_way: InTheWay::Scorer("least-cost"),
    };
    assert_eq!(engine.place_for(MODEL, Phase::Single), named);

    // A profile that counts its sends is left as it stands: under the
    // scorer's name the build made the type that reads them.
    engine.leave_unasked(&[Some(0)]);
    assert_eq!(engine.place_for(MODEL, Phase::Single), named);

    engine.leave_unasked(&[None]);
    let place = engine.place_for(MODEL, Phase::Single);
    assert!(matches!(place, Place::Alone(_)), "{place:?}");
}

/// What puts a scorer on the list, word by word, asked of the scorer a
/// document's build makes under the listed name: it hears no word of a
/// lease, refuses no row by a report, states no scope and owns no
/// request. A build that came to make a scorer that says otherwise under
/// that name would leave it unasked wrongly: this case names the word.
#[test]
fn the_listed_scorer_says_each_word_that_puts_it_on_the_list() {
    let engine = engine_of(&scored("round_robin", &[COST]));
    let scorer = &engine.profiles[0].scorers[0].scorer;
    assert_eq!(scorer.name(), "least-cost");
    let lease = scorer.hears().intersects(EventSet::LEASE);
    assert!(!lease, "it hears no lease");
    assert!(
        !scorer.refuses_by_reports(),
        "it refuses no row by a report"
    );
    assert!(scorer.scope().is_none(), "it states no scope");
    assert!(!scorer.owns(), "it owns no request");
    assert!(!scorer.needs().signal_cells, "it reads no signal");
}

/// A document names a place that lets a key's pin be followed where a
/// sessions rule's assignment decides a request with no key and the rule
/// holds no cap of a key's requests. A rule that holds a cap names none:
/// it counts a key's requests, and each is made. Neither does a rule whose
/// assignment reads every row, or a profile under no rule.
#[cfg(feature = "in-process")]
#[test]
fn a_rule_of_assignment_random_with_no_cap_lets_a_pin_be_followed() {
    let mut document = preset("manual");
    assert!(engine_of(&document).follows_settled(), "the preset");
    let rule = document.rule_mut(0);
    rule.expect("the preset's rule").inflight_cap = 4;
    assert!(!engine_of(&document).follows_settled(), "a cap");
    let read = manual_under(Assignment::MinLoad);
    assert!(!engine_of(&read).follows_settled(), "min_load");
    let plain = preset("round_robin");
    assert!(!engine_of(&plain).follows_settled(), "no rule");
}

/// The follow of a settled key ahead of a request's making, by the engine
/// alone, under the preset's one binding. The first of the key's pins that
/// its caller finds fit is followed, at the place in its list that the
/// caller names, and the key is renewed at the instant the caller's clock
/// answers. The answer names that pin and that instant beside the place:
/// the request's send tells the table its dispatch by them. Where a claim
/// stands on the key, or none of its pins is fit, the follow answers none,
/// writes nothing and reads no clock: the request is the whole pass's.
/// Under a rule that holds a cap it answers none for a settled key too.
#[cfg(feature = "in-process")]
#[test]
fn a_settled_keys_first_fit_pin_is_followed_and_the_key_renewed() {
    let engine = engine_of(&preset("manual"));
    let binding = engine.binding_at(0).expect("the preset's binding");
    let rule = binding.sessions.as_ref().expect("the preset's rule");
    let (key, id, table) = (Session::from_raw(7), WorkerId, &engine.sessions);
    let mut reads = 0;
    let seen = table.lookup(key, 10, rule);
    let _ = table.claim(key, seen, id(2), 10, rule);
    let stood = table.held(key);
    let clock = || {
        reads += 1;
        20
    };
    let followed = engine.follow_settled(0, key, clock, |_| Some(0));
    assert_eq!(followed, None, "a claim stands on the key");
    assert_eq!(table.held(key), stood, "nothing is written");
    table.dispatched(key, SessionVerdict::Claimed(id(2)), id(2), 10);
    let stood = table.held(key);
    let clock = || {
        reads += 1;
        20
    };
    assert_eq!(engine.follow_settled(0, key, clock, |_| None), None);
    assert_eq!(table.held(key), stood, "no pin is fit: nothing is written");
    assert_eq!(reads, 0, "no pin is followed: no clock is read");
    // An hour on the key's end stands a sweep behind: the follow moves it.
    let later = || 3_600_000_000;
    let fit = |pin| (pin == id(2)).then_some(5);
    let followed = engine.follow_settled(0, key, later, fit);
    assert_eq!(
        followed,
        Some((5, id(2), later())),
        "the place, the pin, the instant"
    );
    assert_ne!(table.held(key), stood, "the follow renews the key");
    // A second pin joins: the pins are asked in their order.
    table.dispatched(key, SessionVerdict::Pinned, id(3), later());
    let pins = table.pins(key).expect("the key's pins");
    assert!(pins.contains(&id(2)) && pins.contains(&id(3)), "{pins:?}");
    let placed = |pin| {
        pins.iter()
            .position(|held| *held == pin)
            .map(|at| at as u32)
    };
    let first = engine.follow_settled(0, key, later, placed);
    assert_eq!(first, Some((0, pins[0], later())));
    let second = |pin| placed(pin).filter(|&at| at == 1);
    let second = engine.follow_settled(0, key, later, second);
    assert_eq!(second, Some((1, pins[1], later())));

    // The same key, settled under a rule that holds a cap.
    let mut document = preset("manual");
    let rule = document.rule_mut(0);
    rule.expect("the preset's rule").inflight_cap = 4;
    let capped = engine_of(&document);
    let binding = capped.binding_at(0).expect("the preset's binding");
    let rule = binding.sessions.as_ref().expect("the preset's rule");
    let table = &capped.sessions;
    let seen = table.lookup(key, 10, rule);
    let _ = table.claim(key, seen, id(2), 10, rule);
    table.dispatched(key, SessionVerdict::Claimed(id(2)), id(2), 10);
    let stood = table.held(key);
    let clock = || {
        reads += 1;
        20
    };
    assert_eq!(capped.follow_settled(0, key, clock, |_| Some(0)), None);
    assert_eq!(table.held(key), stood, "a cap: nothing is written");
    assert_eq!(reads, 0, "a cap: no clock is read");
}

/// A scorer of the listed scorer's name that says one word the listed
/// type does not say: the word its field names. Every other word is
/// [`Named`]'s.
#[derive(Debug)]
struct Says(&'static str);

/// The scope [`Says`] states where its word is a scope. It opens and
/// closes nothing.
#[derive(Debug)]
struct Idle;

impl DecisionScope for Idle {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {}
}

impl Lifecycle for Says {
    fn hears(&self) -> EventSet {
        if self.0 == "a lease" {
            EventSet::LEASE
        } else {
            EventSet::NONE
        }
    }
}

impl Scorer for Says {
    fn name(&self) -> &'static str {
        "least-cost"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }

    fn refuses_by_reports(&self) -> bool {
        self.0 == "a report"
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        (self.0 == "a scope").then_some(&Idle as &dyn DecisionScope)
    }

    fn owns(&self) -> bool {
        self.0 == "a request"
    }
}

/// The gate asks a scorer of the listed name each word that puts the
/// listed type on the list, and leaves it unasked only where it says all
/// four. A host's scorer that answers the listed name and says each word
/// is left unasked beside the rotation's picker
/// ([`a_name_is_read_only_where_the_builder_says_whose_the_stages_are`]).
/// One that hears a lease, refuses a row by a report, states a scope or
/// owns a request stays in the way under the same name: a type that a
/// later build makes under it is asked whole until it says all four.
#[test]
fn a_scorer_of_the_listed_name_that_says_one_word_more_stays_asked() {
    for word in ["a lease", "a report", "a scope", "a request"] {
        let mut profile = Profile::of("turns".to_owned(), Box::new(Named("round-robin")));
        profile.filters = vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(NotTried),
        ];
        profile.scorers = vec![WeightedScorer::of(Box::new(Says(word)), 1.0)];
        let binding = Binding::of("*".to_owned(), 0);
        let mut engine = Engine::new(vec![profile], vec![binding], 1, Needs::default());
        engine.leave_unasked(&[None]);
        let place = engine.place_for(MODEL, Phase::Single);
        assert!(!matches!(place, Place::Alone(_)), "{word}: {place:?}");
    }
}
