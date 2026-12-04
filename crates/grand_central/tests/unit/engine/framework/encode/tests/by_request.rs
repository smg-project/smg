//! The cases of an encode request under a document whose `epd` bindings
//! ask a fact of the request: which binding its pass runs under, and whose
//! word answers for encoders the overload veto left none of.

use super::*;
use crate::engine::view::Header;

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
        binding["profiles"]["prefill"] = name.into();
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
