//! The cases of an encode request under a sessions rule that names the
//! side of the pair it covers (`sessions.sides`).

use super::*;

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// Under the plan of three sides a sessions rule covers the one side of
/// the pair its `sides` names, as under the pair plan. The side it names
/// keeps its key's worker from request to request. The side it leaves out
/// is its profile's: here a rotation, which moves on between the key's
/// requests. The rule places no item.
#[test]
fn an_encode_requests_rule_covers_the_side_of_the_pair_it_names() {
    for (named, left) in [("decode", 0), ("prefill", 1)] {
        let presets = PolicySpec::epd_presets("power_of_two", "round_robin", "round_robin");
        let mut document = presets.expect("presets");
        document.generation = 1;
        document.view.headers = vec![MANUAL_SESSION_HEADER.to_owned()];
        let rule = format!(
            r#"{{"sticky_header":"{MANUAL_SESSION_HEADER}","inflight_cap":65535,"sides":["{named}"]}}"#
        );
        let rule = serde_json::from_str(&rule).expect("a rule");
        document.bindings[0].sessions = Some(rule);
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
