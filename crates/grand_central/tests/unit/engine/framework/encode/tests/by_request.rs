//! The cases of an encode request under a document whose `epd` bindings
//! ask a fact of the request: which binding its pass runs under, and whose
//! word answers for encoders the overload veto left none of.
//! Its pair's decode side runs the decode profile of that binding.
//! Its items are placed by that binding's encode profile.

use super::*;
use crate::{document::spec::ProfileNames, engine::view::Header, stages::StageRegistry};

/// The document of [`engine`] with its binding stated three times. A
/// prompt of 4,096 token ids or more pairs under the prefill profile
/// `prefill-long`, a request that carries the header `x-tier: gold` under
/// `prefill-gold`, and every other request under `prefill`: three copies
/// of one profile. The three bindings name the one encode profile and the
/// one decode profile. `sheds` says the overload block of all three.
fn by_request(sheds: bool) -> PolicySpec {
    let mut text = serde_json::to_value(document()).expect("the spec serializes");
    let prefill = text["profiles"]["prefill"].clone();
    let rest = text["bindings"][0].clone();
    let mut bindings = Vec::new();
    for (name, asks) in [
        (
            "prefill-long",
            serde_json::json!({"prompt_tokens": {"min": 4096}}),
        ),
        (
            "prefill-gold",
            serde_json::json!({"header": {"name": "x-tier", "values": ["gold"]}}),
        ),
    ] {
        text["profiles"][name] = prefill.clone();
        let mut binding = rest.clone();
        binding["match"] = asks;
        binding["profile"]["prefill"] = name.into();
        bindings.push(binding);
    }
    bindings.push(rest);
    for binding in &mut bindings {
        binding["overload"] = serde_json::json!({"shed_when_all_vetoed": sheds});
    }
    text["bindings"] = bindings.into();
    text["view"]["headers"] = serde_json::json!(["x-tier"]);
    serde_json::from_value(text).expect("a well-formed document")
}

/// The place of the profile `name` in `engine`, as a decision's trace says
/// a profile: by the order of the profiles' names.
pub(super) fn place_of(spec: &PolicySpec, name: &str) -> u16 {
    let at = spec.profiles.keys().position(|profile| profile == name);
    at.expect("a profile of the document") as u16
}

/// An encode request's pass runs under the binding its request takes: the
/// first of its model's `epd` bindings whose every request field holds for
/// it, by the prompt's size and by a header. The pick's trace names that
/// binding's prefill profile, and each item's encoder is placed. A request
/// with no item is its pair's alone, and takes its binding the same way.
#[test]
fn an_encode_requests_pass_runs_under_the_binding_its_request_takes() {
    let spec = by_request(false);
    let engine = spec.validate().expect("the document validates");
    let gold = [Header {
        name: 0,
        value: "gold",
    }];
    let bronze = [Header {
        name: 0,
        value: "bronze",
    }];
    let mut bare = Bed::new();
    bare.keys.clear();
    bare.images = 0;
    for (bed, encoders) in [(Bed::new(), 1), (bare, 0)] {
        let (facts, pool) = bed.asked();
        for (tokens, headers, prefill) in [
            (4096, &[][..], "prefill-long"),
            (u32::MAX, &gold[..], "prefill-long"),
            (4095, &gold[..], "prefill-gold"),
            (4095, &bronze[..], "prefill"),
            (0, &[][..], "prefill"),
        ] {
            let facts = RequestFacts {
                prompt_tokens: tokens,
                headers,
                ..facts
            };
            let (decision, placed) = bed.decide_asked(&engine, &facts, &pool);
            let pick = decision.pick().expect("a pair");
            let at = place_of(&spec, prefill);
            assert_eq!(pick.trace.profile, at, "{tokens} token ids, {prefill}");
            assert_eq!(placed.encoders().len(), encoders, "{tokens} token ids");
        }
    }
}

/// Encoders the overload veto left none of are answered by the word of the
/// binding the request takes. The model's bindings state one overload
/// block, and no one binding is the model's. Where they steer, the item
/// goes to the encoder that holds fewer requests, under each binding. Where
/// they shed, the fleet is saturated, and the pair is not decided.
#[test]
fn encoders_the_veto_left_none_of_follow_the_word_of_the_requests_binding() {
    let mut bed = Bed::new();
    bed.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 3)),
        overloaded(row(1, Role::Encode, 0, 1)),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    let (facts, pool) = bed.asked();
    let sized = |tokens| RequestFacts {
        prompt_tokens: tokens,
        ..facts
    };
    let steers = by_request(false).validate().expect("validates");
    assert!(steers.binding("m", Phase::Prefill).is_none());
    let sheds = by_request(true).validate().expect("validates");
    for tokens in [4096, 0] {
        let (decision, placed) = bed.decide_asked(&steers, &sized(tokens), &pool);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        let rows = placed.encoders().iter().map(|target| target.position);
        assert_eq!(rows.collect::<Vec<_>>(), [1], "{tokens} token ids");

        let mut scratch = Scratch::new();
        let (shed, _) = bed.decide_asked_in(&sheds, &sized(tokens), &pool, &mut scratch);
        let saturated = (ShedReason::Saturated, "not-overloaded");
        assert_eq!(shed_of(&shed), saturated, "{tokens} token ids");
        assert_eq!(scratch.shed_over, Some(ShedOver::Encoders));
    }
}

/// A hard filter of a host's own. It refuses the first decode of a bed,
/// and it says that it reads the request's text.
#[derive(Debug)]
pub(super) struct RefusesFirstDecode;

impl framework::Filter for RefusesFirstDecode {
    fn name(&self) -> &'static str {
        "refuses-first-decode"
    }

    fn needs(&self) -> spec::Needs {
        spec::Needs {
            text: true,
            ..spec::Needs::default()
        }
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        row.id != WorkerId(2_000)
    }
}

/// The document of [`engine`] with its binding stated twice. A prompt of
/// 4,096 token ids or more pairs under the binding's own decode profile,
/// `decode`. Every other request pairs under `decode-rest`, a copy of it
/// with [`RefusesFirstDecode`]. The two bindings name the one encode
/// profile and the one prefill profile.
fn decodes_by_size() -> PolicySpec {
    let mut stated = document();
    let mut rest = stated.profiles["decode"].clone();
    rest.filter.push("refuses-first-decode".into());
    stated.profiles.insert("decode-rest".to_owned(), rest);
    let mut long = stated.bindings[0].clone();
    long.matcher.prompt_tokens = Some(spec::Bounds {
        min: Some(4096),
        max: None,
    });
    let Some(ProfileNames::Sides(sides)) = &mut stated.bindings[0].profile else {
        panic!("expected profiles by side");
    };
    sides.insert("decode".to_owned(), "decode-rest".to_owned());
    stated.bindings.insert(0, long);
    stated
}

/// A fact of the request chooses the decode profile of an encode request's
/// pair. The pass decides the pair under the binding its request takes, so
/// the pair's decode side runs that binding's decode profile, with an item
/// and with none. Here the first decode of the bed holds no request and
/// the second three. A long prompt's profile takes the first, and every
/// other request's, which refuses the first, the second. A decode decided
/// after its prefill runs the decode profile of the binding its call's
/// request takes, and its trace names it. What a host feeds the model's
/// decode side holds what each of the two profiles reads, and the later
/// binding's reads the text. The profile that picked a pair's decode side
/// is asked by the pair's request, and of no model alone.
#[test]
fn a_fact_of_the_request_chooses_the_decode_profile_of_an_encode_requests_pair() {
    let spec = decodes_by_size();
    let mut catalog = StageRegistry::builtin();
    let added = catalog.filter("refuses-first-decode", || Box::new(RefusesFirstDecode));
    added.expect("a free name");
    let validated = spec.validate_in(&catalog, &[]);
    let engine = validated.expect("the document validates");
    let (mut carries, mut bare) = (Bed::new(), Bed::new());
    bare.keys.clear();
    bare.images = 0;
    for bed in [&mut carries, &mut bare] {
        bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 3)];
    }
    // A prompt's size, the row of its pair's decode and its decode profile.
    let by_size = [(4096, 0, "decode"), (4095, 1, "decode-rest")];
    for (bed, encoders) in [(&carries, 1), (&bare, 0)] {
        let (facts, pool) = bed.asked();
        for (tokens, decode, _) in by_size {
            let facts = RequestFacts {
                prompt_tokens: tokens,
                ..facts
            };
            let (decision, placed) = bed.decide_asked(&engine, &facts, &pool);
            assert_eq!(pair_of(&decision), (0, decode), "{tokens} token ids");
            assert_eq!(placed.encoders().len(), encoders, "{tokens} token ids");
        }
    }
    // A decode decided after its prefill, by its call's own request.
    let (facts, pool) = carries.asked();
    let sized = |tokens| RequestFacts {
        prompt_tokens: tokens,
        ..facts
    };
    let cx = Constraints::default();
    for (tokens, decode, profile) in by_size {
        let (held, pools) = (carries.prefills[0].id, carries.pools());
        let mut scratch = Scratch::new();
        let called =
            engine.decide_decode(&sized(tokens), &pool, pools, held, None, &cx, &mut scratch);
        assert_eq!(pair_of(&called), (0, decode), "{tokens} token ids");
        let named = called.pick().map(|pick| pick.trace.profile);
        assert_eq!(named, Some(place_of(&spec, profile)), "{tokens} token ids");
    }
    assert!(engine.needs_for("m", Phase::Decode).text);
    assert!(!engine.needs_for("m", Phase::Prefill).text);
    #[cfg(feature = "in-process")]
    {
        assert_eq!(engine.decode_profile_of("m"), None);
        for (tokens, _, profile) in by_size {
            let by_request = engine.decode_profile_by(&sized(tokens));
            assert_eq!(by_request, Some(place_of(&spec, profile)), "{profile}");
        }
    }
}

/// The document of [`engine`] with its binding stated twice. A prompt of
/// 4,096 token ids or more has its items placed by the binding's own
/// encode profile, `encode`. Every other request's items are placed by
/// `encode-rest`, a copy of it with [`RefusesOne`]. The two bindings name
/// the one prefill profile and the one decode profile.
fn encodes_by_size() -> PolicySpec {
    let mut stated = document();
    let mut rest = stated.profiles["encode"].clone();
    rest.filter.push("refuses-one".into());
    stated.profiles.insert("encode-rest".to_owned(), rest);
    let mut long = stated.bindings[0].clone();
    long.matcher.prompt_tokens = Some(spec::Bounds {
        min: Some(4096),
        max: None,
    });
    let Some(ProfileNames::Sides(sides)) = &mut stated.bindings[0].profile else {
        panic!("expected profiles by side");
    };
    sides.insert("encode".to_owned(), "encode-rest".to_owned());
    stated.bindings.insert(0, long);
    stated
}

/// A fact of the request chooses an encode request's encode profile. The
/// pass runs under the binding its request takes, so each item is placed
/// by that binding's encode profile. Here the first encoder of the bed
/// holds no request and the second three. A long prompt's profile takes
/// the first, and every other request's, which refuses the first, the
/// second. A shed of the encode side is made under the profile of the
/// request's own binding, and its trace names it: here no encoder is
/// ready.
#[test]
fn a_fact_of_the_request_chooses_an_encode_requests_encode_profile() {
    let spec = encodes_by_size();
    let mut catalog = StageRegistry::builtin();
    let added = catalog.filter("refuses-one", || Box::new(RefusesOne(WorkerId(3_000))));
    added.expect("a free name");
    let validated = spec.validate_in(&catalog, &[]);
    let engine = validated.expect("the document validates");
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 3)];
    bed.facts = vec![pushing(1), pushing(1)];
    let (facts, pool) = bed.asked();
    let sized = |tokens| RequestFacts {
        prompt_tokens: tokens,
        ..facts
    };
    // A prompt's size, the row of its item's encoder and its encode profile.
    let by_size = [(4096, 0, "encode"), (4095, 1, "encode-rest")];
    for (tokens, encoder, _) in by_size {
        let (decision, placed) = bed.decide_asked(&engine, &sized(tokens), &pool);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        let rows = placed.encoders().iter().map(|target| target.position);
        assert_eq!(rows.collect::<Vec<_>>(), [encoder], "{tokens} token ids");
    }
    bed.encoders = vec![unready(row(0, Role::Encode, 0, 0))];
    bed.facts = vec![pushing(1)];
    for (tokens, _, profile) in by_size {
        let (decision, _) = bed.decide_asked(&engine, &sized(tokens), &pool);
        assert!(matches!(decision, Decision::Shed(_)), "{decision:?}");
        let at = place_of(&spec, profile);
        assert_eq!(decision.trace().profile, at, "{profile}");
    }
}
