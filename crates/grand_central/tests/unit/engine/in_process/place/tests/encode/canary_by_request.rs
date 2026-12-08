//! The cases of an encode request placed under a document whose `epd`
//! bindings ask a fact of the request and name a canary. The call makes the
//! request, and the canary of the binding the request takes is asked of it:
//! the placement names its pair's sides by the profiles that ran them, and
//! each item's encoder is placed by that canary's encode profile. A decode
//! decided again follows its pair, under the binding its own call's request
//! takes.
//!
//! The classic router holds no canary, so every answer here is the
//! engine's own.

use super::{super::pair::canary::taking, *};
use crate::document::spec::{Bounds, Override};

/// A prompt the first binding of [`epds_by_size`] takes, and one it leaves
/// to the second.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The encode document of [`fewest`], its decode picked after its prefill,
/// stated by two bindings, and its catalog. A prompt of eight token ids or
/// more takes the first binding, and every other request the second. Both
/// name the decode profile `decode` and the encode profile `encode`, each
/// of which takes the first worker of its list. The first binding's canary
/// takes every request of its binding and names `long-decode` and
/// `long-encode`, which take the second. Where `both` is set the second
/// binding's canary does the same with `short-decode` and `short-encode`,
/// which take the third: where not, that binding names no canary. The
/// catalog says that its host hands a later decode its pair's first
/// decision.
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
            let canary = format!(r#"{{ "profiles": {sides}, "percent": 100 }}"#);
            document.bindings[at].canary = serde_json::from_str(&canary).ok();
            assert!(document.bindings[at].canary.is_some(), "{canary}");
        }
    }
    (document, catalog)
}

/// An encode request is asked the canary of the binding it takes. A
/// request its canary took bears the label of that canary's decode
/// profile and the decode that profile takes, and its item goes to the
/// encoder that canary's encode profile takes. No one binding answers for
/// the model there, so the call finds the label by the request. A request
/// no canary took bears its binding's own, on its three sides.
///
/// A decode decided again runs the canary's decode profile of the binding
/// its own call's request takes, for a pair a canary took. A call that
/// states the size of the first call stays on its decode. A call that
/// states the other size takes the decode of the other binding's canary,
/// or of that binding's own profile where it names no canary. A pair no
/// canary took runs the own profile of the binding its later call's
/// request takes. The placement keeps the label of its first decision,
/// and its item keeps its encoder.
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
        // The decode label of a request of each size, and the place of
        // its decode and of its item's encoder: its binding's canary's,
        // or the short prompts' own where their binding names no canary.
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
            // The short prompts' pair is no canary's where its binding
            // names none: its later call runs the own decode profile of
            // the binding that call's request takes.
            let under = first == LONG || both;
            let later = if under { taken(again).1 } else { 0 };
            let stands = (0, later, vec![place]);
            assert_eq!(three.places(&placement), stands, "{sizes:?}, again");
            assert_eq!(placement.decode_profile, Some(label), "{sizes:?}, again");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// Beside a match an `epd` binding lets a request name its profile where
/// the model's `epd` bindings name a canary each ([`epds_by_size`], in a
/// host that hands names). The document held for a name writes it on that
/// binding's pair and no canary there. So a long prompt's request that
/// names another profile is no canary's on any of its three sides, at its
/// first call and at its decode decided again: the named profile runs its
/// pair, and the binding's own encode profile places its item, though the
/// binding's canary takes every request its own profiles would decide. A
/// long prompt's request that names none is the canary's on its decode and
/// on its item, through the same call.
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
    // The name, the two labels, then the decode and the encoder that both
    // calls take.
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
