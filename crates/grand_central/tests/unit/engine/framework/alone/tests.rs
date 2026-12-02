use super::*;
use crate::document::spec::{PolicySpec, ProfileSpec, ShadowSpec};
#[cfg(feature = "in-process")]
use crate::engine::sticky_sessions::SessionVerdict;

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
    let rule = manual.bindings.into_iter().next();
    document.bindings[0].sessions = rule.and_then(|binding| binding.sessions);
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
    let rule = document.bindings[0].sessions.as_mut();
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
///
/// The preset's rule holds no cap, so the place says one thing more: a
/// request that states a key follows its key's pin on the short path
/// while that pin stands. Under a rule that holds a cap the place says no
/// such thing: the rule counts a key's requests, and each is made.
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
    let asked = Some((AloneProfile(1), AloneAsks::SessionKeyOrPin));
    assert_eq!(short_path(&document), asked);
    let rule = document.bindings[0].sessions.as_mut();
    rule.expect("the preset's rule").inflight_cap = 4;
    let capped = Some((AloneProfile(1), AloneAsks::SessionKey));
    assert_eq!(short_path(&document), capped);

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
    unruled.bindings[0].sessions = None;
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
    let rule = document.bindings[0].sessions.as_mut();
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
            let document = ruled_by(profile, assignment);
            let case = format!("{profile} under {assignment:?}");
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
    // both. The stock table refuses the document. A catalog that says its
    // host keys a request by its own binding takes it. There the short
    // path is answered nothing for a model the asking binding names: each
    // request of it is found its binding by its facts. A model that
    // binding does not name is the ruled binding's whole, and the short
    // path's answer under a rule stands for it.
    let mut sized = ruled_by("round_robin", delegate);
    let mut first = sized.bindings[0].clone();
    first.matcher.model = "chat-*".to_owned();
    first.matcher.prompt_tokens = serde_json::from_str(r#"{"min":4096}"#).ok();
    assert!(first.matcher.prompt_tokens.is_some());
    sized.bindings.insert(0, first);
    let refused = sized
        .validate()
        .map(|_| ())
        .map_err(|refused| format!("{refused:?}"));
    let beside = "a sessions rule in a document that matches by a fact of the request";
    assert!(
        refused.as_ref().is_err_and(|why| why.contains(beside)),
        "{refused:?}"
    );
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

/// A profile whose one scorer is the hash ring keyed by a key's own text,
/// under the picker that takes the best score, is one pick's for a request
/// that states no key the ring places by: the ring ranks no row for it.
/// The short path of an engine in a gateway's own process is answered so,
/// with the word that it asks for both of a request's keys. A caller that
/// asks for picks of a picker alone cannot say whether a request states a
/// key: both of its answers name the scorer, as they did.
#[cfg(feature = "in-process")]
#[test]
fn the_plain_ring_alone_leaves_a_request_with_no_key_to_one_pick() {
    let document = preset("consistent_hashing");
    let engine = engine_of(&document);
    let in_the_way = InTheWay::Scorer("consistent-hash");
    let place = engine.place_for(MODEL, Phase::Single);
    assert_eq!(
        place,
        Place::NotAlone {
            profile: "consistent_hashing",
            in_the_way
        }
    );
    let named = engine
        .not_alone()
        .map(|place| (place.phase, place.in_the_way));
    assert_eq!(named, Some((Phase::Single, in_the_way)));
    let asked = Some((AloneProfile(0), AloneAsks::RingKey));
    assert_eq!(short_path(&document), asked);
}

/// One pick decides a request with no key under that one shape of profile
/// alone, at a place that asks nothing beside it. A sessions rule places
/// such a request by its assignment, a shadow runs beside a whole
/// decision, and a canary decides a share of the requests. A profile that
/// leaves a health test out is no one pick's. The
/// prefix form keys a request by its prompt, a bounded load passes an
/// owner over by every row's count, a second scorer orders the rows, and
/// another picker than the one that takes the best score does not follow
/// the ring. The short path is answered no place under any of these, and
/// a caller is named what stands in the way of each as before.
#[cfg(feature = "in-process")]
#[test]
fn no_other_place_of_a_ring_is_one_picks() {
    use crate::document::spec::{BoundedLoadParams, ConsistentHashParams, ScoreStage};

    let scorer = InTheWay::Scorer("consistent-hash");
    let mut unfiltered = preset("consistent_hashing");
    ring_of(&mut unfiltered).filter.remove(1);
    let mut bounded = preset("consistent_hashing");
    let rule = ConsistentHashParams {
        bounded_load: Some(BoundedLoadParams::default()),
        ..ConsistentHashParams::default()
    };
    ring_of(&mut bounded).score = vec![ScoreStage::ConsistentHash(rule).into()];
    let mut second = preset("consistent_hashing");
    ring_of(&mut second).score.push("least-load".into());
    // A rule beside a `routing_key` block takes its key from the block's
    // sources and names no header of its own.
    let mut ruled = preset("consistent_hashing");
    let rule = preset("manual").bindings.into_iter().next();
    let mut rule = rule.and_then(|binding| binding.sessions);
    if let Some(rule) = rule.as_mut() {
        rule.sticky_header = String::new();
        rule.headers = Vec::new();
    }
    assert!(rule.is_some(), "the preset's rule");
    ruled.bindings[0].sessions = rule;
    let mut drawn = preset("consistent_hashing");
    ring_of(&mut drawn).pick = "random".into();
    // A canary's profile decides a share of the binding's requests, each
    // drawn by a fact one pick does not read.
    let mut canaried = preset("consistent_hashing");
    let next = profile_of("least_load");
    canaried.profiles.insert("next".into(), next);
    let canary = serde_json::json!({ "profile": "next", "percent": 5 });
    canaried.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(canaried.bindings[0].canary.is_some(), "the canary parses");
    let places = [
        ("a sessions rule", ruled, scorer),
        (
            "a shadow",
            shadowed_by("consistent_hashing", "random"),
            scorer,
        ),
        ("a canary", canaried, scorer),
        (
            "a health test left out",
            unfiltered,
            InTheWay::NoFilter("not-overloaded"),
        ),
        ("the prefix form", preset("prefix_hash"), scorer),
        ("a bounded load", bounded, scorer),
        ("a second scorer", second, scorer),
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
    let mut second = preset("power_of_two");
    two_draws_of(&mut second)
        .score
        .push("least-requests".into());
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

/// The follow of a settled key ahead of a request's making, by the engine
/// alone. The first of the key's pins that its caller finds fit is
/// followed, at the place the caller names, and the key is renewed. Where
/// a claim stands on the key, or none of its pins is fit, the follow
/// answers none and writes nothing: the request is the whole pass's.
#[cfg(feature = "in-process")]
#[test]
fn a_settled_keys_first_fit_pin_is_followed_and_the_key_renewed() {
    let engine = engine_of(&preset("manual"));
    let binding = engine.binding_at(0).expect("the preset's binding");
    let rule = binding.sessions.as_ref().expect("the preset's rule");
    let (key, id, table) = (Session::from_raw(7), WorkerId, &engine.sessions);
    let seen = table.lookup(key, 10, rule);
    let _ = table.claim(key, seen, id(2), 10);
    let stood = table.held(key);
    let followed = engine.follow_settled(MODEL, key, 20, |_| Some(0));
    assert_eq!(followed, None, "a claim stands on the key");
    assert_eq!(table.held(key), stood, "nothing is written");
    table.dispatched(key, SessionVerdict::Claimed(id(2)), id(2), 10);
    let stood = table.held(key);
    assert_eq!(engine.follow_settled(MODEL, key, 20, |_| None), None);
    assert_eq!(table.held(key), stood, "no pin is fit: nothing is written");
    // An hour on the key's end stands a sweep behind: the follow moves it.
    let later = 3_600_000_000;
    let fit = |pin| (pin == id(2)).then_some(5);
    assert_eq!(engine.follow_settled(MODEL, key, later, fit), Some(5));
    assert_ne!(table.held(key), stood, "the follow renews the key");
    // A second pin joins: the pins are asked in their order.
    table.dispatched(key, SessionVerdict::Pinned, id(3), later);
    let pins = table.pins(key).expect("the key's pins");
    assert!(pins.contains(&id(2)) && pins.contains(&id(3)), "{pins:?}");
    let placed = |pin| {
        pins.iter()
            .position(|held| *held == pin)
            .map(|at| at as u32)
    };
    assert_eq!(engine.follow_settled(MODEL, key, later, placed), Some(0));
    let second = |pin| placed(pin).filter(|&at| at == 1);
    assert_eq!(engine.follow_settled(MODEL, key, later, second), Some(1));
}
