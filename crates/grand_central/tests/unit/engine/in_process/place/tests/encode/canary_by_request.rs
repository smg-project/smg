//! Without an override, a later decode uses the binding matching its own prompt size.
//! It runs that binding's canary decode profile if the first decision took the canary
//! and the later binding names a canary. Otherwise it runs the binding's own decode
//! profile. The placement keeps the original decode label and encoder.

use super::{super::pair::canary::taking, *};
use crate::document::spec::{Bounds, Override};

const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The host passes the first decision to the later decode. For both decode and encode,
/// worker 0 identifies the binding's own profile, 1 the long canary and 2 the optional
/// short canary. Each canary takes all requests its binding would decide itself.
fn epds_by_size(both: bool) -> (PolicySpec, StageRegistry) {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    let mut catalog = StageRegistry::builtin().following_first_decisions();
    let takes = ["takes-first", "takes-second", "takes-third"];
    for (place, name) in takes.into_iter().enumerate() {
        let added = catalog.picker(name, taking(name, place));
        added.expect("a free name");
    }
    for side in ["decode", "encode"] {
        for (place, of) in ["", "long-", "short-"].into_iter().enumerate() {
            let mut profile = document.profiles[side].clone();
            profile.filter.clear();
            profile.pick = takes[place].into();
            document.profiles.insert(format!("{of}{side}"), profile);
        }
    }
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.insert(0, long);
    for (at, of) in ["long", "short"].into_iter().enumerate() {
        if at == 0 || both {
            let sides = format!(r#"{{ "decode": "{of}-decode", "encode": "{of}-encode" }}"#);
            let canary = format!(r#"{{ "profile": {sides}, "percent": 100 }}"#);
            document.bindings[at].canary = serde_json::from_str(&canary).ok();
            assert!(document.bindings[at].canary.is_some(), "{canary}");
        }
    }
    (document, catalog)
}

#[test]
fn an_encode_request_is_placed_under_the_canary_of_the_binding_it_takes() {
    for both in [true, false] {
        let (document, catalog) = epds_by_size(both);
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine = hosted(InProcess::new(spec.expect("a valid document")));
        let three = Three::of([1, 3, 3], |_, _| false);
        let said: Said<'_> = (&[PLAIN; 3], &[1]);
        let keys = [Identity::plain("item-a")];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let sized = |tokens: &'static [u32]| PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            decode_again: true,
            ..asking(three.lists(said), items)
        };
        let taken = |tokens: &'static [u32]| match (tokens == LONG, both) {
            (true, _) => ("long-decode", 1),
            (false, true) => ("short-decode", 2),
            (false, false) => ("decode", 0),
        };
        for (first, again) in [(LONG, LONG), (LONG, SHORT), (SHORT, SHORT), (SHORT, LONG)] {
            let sizes = (first.len(), again.len(), both);
            let mut placement = engine.place(&sized(first)).expect("a placement");
            let (label, place) = taken(first);
            let labels = (placement.profile, placement.decode_profile);
            assert_eq!(labels, ("prefill", Some(label)), "{sizes:?}");
            let stands = (0, place, vec![place]);
            assert_eq!(three.places(&placement), stands, "{sizes:?}");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&sized(again)), Ok(()), "{sizes:?}");
            let under = first == LONG || both;
            let later = if under { taken(again).1 } else { 0 };
            let stands = (0, later, vec![place]);
            assert_eq!(three.places(&placement), stands, "{sizes:?}, again");
            assert_eq!(placement.decode_profile, Some(label), "{sizes:?}, again");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// An allowed name overrides both pair sides at both calls and bypasses even a 100% canary.
/// The binding's own encode profile places the item.
#[test]
fn a_named_encode_request_beside_a_match_is_not_its_bindings_canarys() {
    let (mut document, catalog) = epds_by_size(true);
    document.bindings[0].profile_override = Override::Allowed;
    let spec = AppliedSpec::validate_in(&document, &catalog.naming_profiles(), &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let three = Three::of([3, 3, 3], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 3], &[1; 3]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(LONG),
            ..Prompt::NONE
        },
        decode_again: true,
        ..asking(three.lists(said), items)
    };
    let cases = [
        (&b""[..], ("prefill", "long-decode"), (1, 1)),
        (
            &b"short-decode"[..],
            ("short-decode", "short-decode"),
            (2, 0),
        ),
    ];
    for (name, (prefill, decode), (place, encoder)) in cases {
        let placed = engine.place_overriding(&request, name);
        let mut placement = placed.expect("a placement");
        let shown = |placement: &Placement<'_>| {
            let (_, decode, encoders) = three.places(placement);
            let labels = (placement.profile, placement.decode_profile);
            (labels, decode, encoders)
        };
        let stands = ((prefill, Some(decode)), place, vec![encoder]);
        assert_eq!(shown(&placement), stands, "{name:?}");
        placement.sent(Side::Prefill);
        assert_eq!(placement.decode_again(&request), Ok(()));
        assert_eq!(shown(&placement), stands, "{name:?}, again");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
