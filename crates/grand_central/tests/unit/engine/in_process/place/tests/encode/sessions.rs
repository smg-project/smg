//! The cases of an encode request under a sessions rule that names the
//! side of the pair it covers (the rule's `sides`).

use super::*;
use crate::{document::spec::ProfileNames, tracking::KeyRead};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// Under the plan of three sides a sessions rule covers the one side of
/// the pair its `sides` names, as under the pair plan. The side it names
/// keeps its key's worker from request to request. The side it leaves out
/// is its profile's: here a rotation, which moves on between the key's
/// requests. The rule places no item. The placement states the key's
/// source for the side the rule names, and none for the other
/// ([`Placement::key_read`]).
#[test]
fn an_encode_requests_rule_covers_the_side_of_the_pair_it_names() {
    for (named, left) in [("decode", 0), ("prefill", 1)] {
        let mut stated = [KeyRead::HEADER; 2];
        stated[left] = KeyRead::NONE;
        let presets = PolicySpec::epd_presets("power_of_two", "round_robin", "round_robin");
        let mut document = presets.expect("presets");
        document.generation = 1;
        document.view.headers = vec![MANUAL_SESSION_HEADER.to_owned()];
        let rule = format!(
            r#"{{"sticky_header":"{MANUAL_SESSION_HEADER}","inflight_cap":65535,"sides":["{named}"]}}"#
        );
        let rule = serde_json::from_str(&rule).expect("a rule");
        document.set_rule(0, Some(rule));
        let engine = hosted(engine_of(&document));
        let three = Three::of([3, 3, 2], |_, _| false);
        let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
        let mut places = Vec::new();
        for _ in 0..6 {
            let items = EncodeItems {
                keys: &KEYS,
                ..EncodeItems::default()
            };
            let request = PlaceRequest {
                headers: &headers,
                ..asking(three.lists((&[PLAIN; 2], &[1; 3])), items)
            };
            let mut placement = engine.place(&request).expect("a placement");
            assert_eq!(placement.key_read(), stated, "{named}: the side it names");
            placement.sent(Side::Prefill);
            placement.sent(Side::Decode);
            let (prefill, decode, encoders) = three.places(&placement);
            assert_eq!(encoders.len(), 1, "{named}: an encoder an item");
            places.push([prefill, decode]);
        }
        let ruled: Vec<usize> = places.iter().map(|pair| pair[1 - left]).collect();
        let stays = ruled.iter().all(|at| *at == ruled[0]);
        assert!(stays, "{named}: {ruled:?} follows its key's pin");
        let own: Vec<usize> = places.iter().map(|pair| pair[left]).collect();
        let moves = own.windows(2).all(|turn| turn[0] != turn[1]);
        assert!(moves, "the side beside {named}: {own:?} is its rotation's");
    }
}

/// Where a request's prompt chooses among a model's `epd` bindings and
/// each names a decode profile of its own, an encode request's pair states
/// the key for its decode side by the decode profile of the binding its
/// request takes, as a pair does. The long prompts' picker here leaves the
/// placement to the rule, and their pair states none for the side. Every
/// other request's is a rotation, and its pair states the key's source.
#[test]
fn an_encode_requests_pair_states_the_key_by_the_decode_profile_its_request_takes() {
    use crate::document::spec::Bounds;

    let of = |decode| PolicySpec::epd_presets("power_of_two", "round_robin", decode);
    let mut document = of("round_robin").expect("presets");
    let ruled = of("manual").expect("presets");
    let ruled = ruled.profiles.get("decode").cloned();
    let profiles = &mut document.profiles;
    profiles.insert("ruled".to_owned(), ruled.expect("the decode profile"));
    document.generation = 1;
    document.view.headers = vec![MANUAL_SESSION_HEADER.to_owned()];
    let rule = format!(r#"{{"sticky_header":"{MANUAL_SESSION_HEADER}","inflight_cap":65535}}"#);
    document.set_rule(0, Some(serde_json::from_str(&rule).expect("a rule")));
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("decode".to_owned(), "ruled".to_owned());
    document.bindings.insert(0, long);
    let engine = hosted(engine_of(&document));
    let three = Three::of([3, 3, 2], |_, _| false);
    let header = KeyRead::HEADER;
    let cells: [(&'static [u32], _, _, _); 2] = [
        (&[7; 8], "ruled", [header, KeyRead::NONE], "talk-1"),
        (&[7; 7], "decode", [header; 2], "talk-2"),
    ];
    for (tokens, label, stated, key) in cells {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let items = EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            headers: &headers,
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..asking(three.lists((&[PLAIN; 2], &[1; 3])), items)
        };
        let placement = engine.place(&request).expect("a placement");
        let named = (placement.decode_profile, placement.key_read());
        assert_eq!(named, (Some(label), stated), "{} token ids", tokens.len());
    }
}

/// The routing settings write the sticky override's rule under the encode
/// mode's plan of three sides, and the engine runs it as the gateway's
/// sticky map places such a request
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`). A key's
/// requests keep the pair of its first, and another key takes a pair of
/// its own: both sides run a rotation here, which moves on between two
/// requests it places. The rule places no item. The encode side's
/// rotation moves on between the requests of one key, as the gateway's
/// encode policy is asked with no key of the request's
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs`,
/// `assign_encode_workers`). The placement states the key's source for
/// both sides of the pair ([`Placement::key_read`]).
#[test]
fn the_settings_override_pins_an_encode_requests_pair_and_no_item() {
    use crate::document::{ModeSettings, PolicySettings, RoutingSettings};

    let mut settings = RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: Some(PolicySettings::RoundRobin),
            prefill_policy: None,
            decode_policy: None,
        },
        policy: PolicySettings::RoundRobin,
        worker_overload_protection: false, // no load reports here
        ..RoutingSettings::default()
    };
    settings.routing_key_override.enabled = true;
    let document = settings.policy_document();
    let mut document = document.expect("the encode mode's document under the override");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let three = Three::of([3, 3, 2], |_, _| false);
    let placed = |key: &'static str| {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let items = EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            headers: &headers,
            ..asking(three.lists((&[PLAIN; 2], &[1; 3])), items)
        };
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(placement.key_read(), [KeyRead::HEADER; 2], "{key}");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        let (prefill, decode, encoders) = three.places(&placement);
        assert_eq!(encoders.len(), 1, "{key}: an encoder an item");
        ((prefill, decode), encoders[0])
    };
    let first: Vec<_> = (0..4).map(|_| placed("talk-1")).collect();
    let pair = first[0].0;
    assert!(first.iter().all(|turn| turn.0 == pair), "{first:?}");
    let encoders: Vec<usize> = first.iter().map(|turn| turn.1).collect();
    let moves = encoders.windows(2).all(|turn| turn[0] != turn[1]);
    assert!(moves, "the items' encoders: {encoders:?} is the rotation's");
    let other = placed("talk-2").0;
    assert!(
        other.0 != pair.0 && other.1 != pair.1,
        "{other:?} beside {pair:?}"
    );
    assert_eq!(placed("talk-2").0, other, "the second key's pin");
    assert_eq!(placed("talk-1").0, pair, "the first key's pin stands");
}

/// A gateway of many routers under the override says its plan of three
/// sides outside the encode mode too, and a pair's request, which carries
/// no item, is decided under that binding's rule. A key's requests keep
/// the pair of its first, and another key takes a pair of its own, as
/// under the pair plan the settings said there before.
#[test]
fn the_settings_override_pins_a_pair_under_the_plan_of_three_sides() {
    use crate::document::{PlanName, PolicySettings, RoutingSettings};

    let mut settings = RoutingSettings {
        policy: PolicySettings::RoundRobin,
        enable_igw: true,
        worker_overload_protection: false, // no load reports here
        ..RoutingSettings::default()
    };
    settings.routing_key_override.enabled = true;
    let document = settings.policy_document();
    let mut document = document.expect("the document of many routers under the override");
    assert_eq!(document.bindings[0].plan, Some(PlanName::Epd));
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let three = Three::of([3, 3, 2], |_, _| false);
    let placed = |key: &'static str| {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let lists = three.lists((&[PLAIN; 2], &[1; 3]));
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.pair))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        let (prefill, decode, encoders) = three.places(&placement);
        assert!(encoders.is_empty(), "{key}: a pair names no encoder");
        (prefill, decode)
    };
    let pair = placed("talk-1");
    for _ in 0..3 {
        assert_eq!(placed("talk-1"), pair, "a key's requests keep its pair");
    }
    let other = placed("talk-2");
    assert!(
        other.0 != pair.0 && other.1 != pair.1,
        "{other:?} beside {pair:?}"
    );
    assert_eq!(placed("talk-2"), other, "the second key's pin");
    assert_eq!(placed("talk-1"), pair, "the first key's pin stands");
}
