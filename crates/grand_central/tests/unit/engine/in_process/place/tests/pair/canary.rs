//! The cases of a pair placed under its binding's canary: the labels its
//! placement names the two sides' profiles by ([`Placement::profile`],
//! [`Placement::decode_profile`]), at its first call and behind its decode
//! decided again ([`Placement::decode_again`]).
//!
//! The classic router holds no canary, so every answer here is the
//! engine's own.

use std::collections::BTreeMap;

use super::*;
use crate::{
    document::spec::{Bounds, CanarySpec, Override, ProfileNames},
    engine::in_process::with_shadow::tests::{Rule, Takes},
};

/// The labels of the binding's own two profiles, and of its canary's.
pub(crate) const OWN: [&str; 2] = ["prefill", "decode"];
pub(crate) const NEXT: [&str; 2] = ["next-prefill", "next-decode"];

/// The canary's header, carried.
pub(crate) const CARRIED: [(&str, &str); 1] = [("x-canary", "on")];

/// The maker of a picker under `name` that takes the worker at `place` of
/// the ones its profile's filters left.
pub(crate) fn taking(
    name: &'static str,
    place: usize,
) -> impl Fn() -> Box<dyn Picker> + Send + Sync + 'static {
    move || -> Box<dyn Picker> {
        Box::new(Takes {
            name,
            rule: Rule::Place(place),
            asked: Arc::default(),
            named: Arc::default(),
            heard: Arc::default(),
        })
    }
}

/// An engine under the stock pair document, whose caller asks a pair's
/// decode again behind its prefill, with a canary on its binding
/// ([`canaried_under`]).
fn canaried(named: [bool; 2], by: &str) -> &'static InProcess {
    canaried_where(named, by, false)
}

/// [`canaried`], and where `names` is set, in a host that hands the profile
/// a request names: the binding says `override: allowed`, and the catalog
/// says that word too.
fn canaried_where(named: [bool; 2], by: &str, names: bool) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let mut catalog = StageRegistry::builtin();
    if names {
        document.bindings[0].profile_override = Override::Allowed;
        catalog = catalog.naming_profiles();
    }
    canaried_under(document, catalog, named, by)
}

/// An engine under `document`, whose one binding pairs a prefill with a
/// decode, over `catalog` and the pickers this adds to it. The binding's
/// own profile of a side takes the first worker of the side's list. Its
/// canary names a profile
/// for each side of `named`, which takes the second, and decides the pairs
/// `by` names. A side the document's canary names already stands beside
/// them: the encode side of an `epd` document. The catalog says that its
/// host hands a later decode its
/// pair's first decision and that it states a request's tenant, and the
/// view lists the canary's header first.
pub(crate) fn canaried_under(
    mut document: PolicySpec,
    catalog: StageRegistry,
    named: [bool; 2],
    by: &str,
) -> &'static InProcess {
    let catalog = catalog.following_first_decisions();
    let mut catalog = catalog.stating_tenants();
    document.generation = 1;
    document.view.headers.insert(0, "x-canary".to_owned());
    let ahead = document.bindings[0].canary.take();
    let mut sides = match ahead.map(|canary| canary.profile) {
        Some(ProfileNames::Sides(sides)) => sides,
        None => BTreeMap::new(),
        _ => panic!("expected profiles by side"),
    };
    for (at, side) in OWN.into_iter().enumerate() {
        let (own, next) = (["takes-prefill", "takes-decode"][at], NEXT[at]);
        for (name, place) in [(own, 0), (next, 1)] {
            let added = catalog.picker(name, taking(name, place));
            added.expect("a free name");
        }
        let profile = document.profiles.get_mut(side);
        let profile = profile.expect("the side's profile");
        profile.filter.clear();
        profile.pick = own.into();
        if named[at] {
            let mut twin = profile.clone();
            twin.pick = next.into();
            document.profiles.insert(next.to_owned(), twin);
            sides.insert(side.to_owned(), next.to_owned());
        }
    }
    let sides = serde_json::to_string(&sides).expect("the sides");
    let canary = format!(r#"{{ "profile": {sides}, {by} }}"#);
    let canary: CanarySpec = serde_json::from_str(&canary).expect("a canary");
    for tenant in &canary.tenants {
        document.tenants.entry(tenant.clone()).or_default();
    }
    document.bindings[0].canary = Some(canary);
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("a valid document")))
}

/// What a placement shows of its two sides: each side's label, and the
/// places of its two workers in `lists`.
fn shown(lists: &Lists, placement: &Placement<'_>) -> ([Option<&'static str>; 2], (usize, usize)) {
    let labels = [Some(placement.profile), placement.decode_profile];
    (labels, lists.places(placement))
}

/// A placement names each side by the label of the profile that ran it.
/// For a pair its binding's canary takes, that is the canary's profile of
/// a side the canary names, and the binding's own of a side it leaves out.
/// A pair the canary leaves bears the binding's own two. The pair's decode
/// byte tells the placing call which pair it holds
/// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
/// A decode decided again follows its first decision, so the labels the
/// first call wrote name the profile that ran it too.
#[test]
fn a_placement_labels_each_side_by_the_profile_that_ran_it() {
    let (carried, bare): (&dyn HeaderRead, &dyn HeaderRead) = (&CARRIED, &());
    let cases = [
        ([true, true], NEXT, (1, 1)),
        ([false, true], [OWN[0], NEXT[1]], (0, 1)),
        ([true, false], [NEXT[0], OWN[1]], (1, 0)),
    ];
    for (named, taken, places) in cases {
        let engine = canaried(named, r#""header": { "name": "x-canary" }"#);
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        for (headers, labels, places) in [(carried, taken, places), (bare, OWN, (0, 0))] {
            let request = PlaceRequest {
                decode_again: true,
                headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let mut placement = engine.place(&request).expect("a placement");
            let stands = (labels.map(Some), places);
            assert_eq!(shown(&lists, &placement), stands, "{named:?}");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&request), Ok(()));
            assert_eq!(shown(&lists, &placement), stands, "{named:?}, again");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// A canary by a share takes a pair with no key by its first decision's
/// seed, which the placement's guard holds: the decode decided again
/// follows that decision through the placing call too. So each placement's
/// labels name the profiles that ran its sides at both calls: the canary's
/// two where both of its workers are the canary's, and the binding's own
/// two where neither is. About half of the requests fall to a share of
/// fifty.
#[test]
fn a_placements_labels_follow_its_first_decision_to_its_decode_call() {
    let engine = canaried([true; 2], r#""percent": 50"#);
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let request = PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let mut taken = 0;
    for turn in 0..64 {
        let mut placement = engine.place(&request).expect("a placement");
        let side = usize::from(placement.profile == NEXT[0]);
        let stands = ([OWN, NEXT][side].map(Some), (side, side));
        assert_eq!(shown(&lists, &placement), stands, "turn {turn}");
        placement.sent(Side::Prefill);
        assert_eq!(placement.decode_again(&request), Ok(()));
        assert_eq!(shown(&lists, &placement), stands, "turn {turn}, again");
        taken += side;
    }
    assert!(
        (12..=52).contains(&taken),
        "{taken} of 64 requests at a share of 50"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A canary by `tenants` takes the pair of a request whose host states the
/// tenant by its fingerprint alone ([`PlaceRequest::tenant_hash`]): a pair's
/// request is made as a single request's is. A decode decided again follows
/// what its pair says and asks the canary nothing, whatever tenant its own
/// call states. A request of another tenant is the binding's own, and so is
/// one that states none.
#[test]
fn a_canary_by_tenants_takes_a_pair_whose_tenant_is_stated_by_its_fingerprint() {
    let engine = canaried([true; 2], r#""tenants": ["gold"]"#);
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let cases = [
        (fingerprint(b"gold"), NEXT, (1, 1)),
        (fingerprint(b"silver"), OWN, (0, 0)),
        (0, OWN, (0, 0)),
    ];
    for (tenant_hash, labels, places) in cases {
        let request = PlaceRequest {
            decode_again: true,
            tenant_hash,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let mut placement = engine.place(&request).expect("a placement");
        let stands = (labels.map(Some), places);
        assert_eq!(shown(&lists, &placement), stands, "{tenant_hash:#x}");
        placement.sent(Side::Prefill);
        assert_eq!(placement.decode_again(&request), Ok(()));
        assert_eq!(shown(&lists, &placement), stands, "{tenant_hash:#x}, again");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A pair that names another profile is not its binding's canary's to draw,
/// at its first call or at its decode decided again
/// ([`InProcess::place_overriding`]). The spec held for the name leaves the
/// canary out and the placement keeps the name, so the named profile runs
/// both sides at both calls. Here the canary takes every pair the binding's
/// own profiles would decide: a pair that names none is the canary's at
/// both calls, through the same call.
#[test]
fn a_pair_that_names_another_profile_is_not_the_canarys_at_either_call() {
    let engine = canaried_where([true; 2], r#""percent": 100"#, true);
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let request = PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let cases = [
        (&b""[..], NEXT, (1, 1)),
        (&b"prefill"[..], [OWN[0]; 2], (0, 0)),
    ];
    for (name, labels, places) in cases {
        let placed = engine.place_overriding(&request, name);
        let mut placement = placed.expect("a placement");
        let stands = (labels.map(Some), places);
        assert_eq!(shown(&lists, &placement), stands, "{name:?}");
        placement.sent(Side::Prefill);
        assert_eq!(placement.decode_again(&request), Ok(()));
        assert_eq!(shown(&lists, &placement), stands, "{name:?}, again");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A prompt the first binding of [`canaries_by_size`] takes, and one it
/// leaves to the second.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// An engine under the stock pair document stated by two bindings, whose
/// caller asks a pair's decode again behind its prefill. A prompt of eight
/// token ids or more takes the first binding, and every other request the
/// second. The first names the decode profile `decode`, which takes the
/// first decode of its list, and the second names `short_own`: that
/// profile, or one of its own beside the canary. The first binding's
/// canary takes every pair of its binding and names the decode profile
/// `long-next`, which takes the second decode. Where `both` is set the
/// second binding's canary does the same with `short-next`, which takes
/// the third: where not, that binding names no canary. The catalog says
/// that its host hands a later decode its pair's first decision.
fn canaries_by_size(both: bool, short_own: &str) -> &'static InProcess {
    let (document, catalog) = pairs_by_size(both, short_own);
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("a valid document")))
}

/// The document of [`canaries_by_size`] and its catalog.
fn pairs_by_size(both: bool, short_own: &str) -> (PolicySpec, StageRegistry) {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let mut catalog = StageRegistry::builtin().following_first_decisions();
    let takes = ["takes-first", "takes-second", "takes-third"];
    for (place, name) in ["decode", "long-next", "short-next"]
        .into_iter()
        .enumerate()
    {
        let added = catalog.picker(takes[place], taking(takes[place], place));
        added.expect("a free name");
        let mut profile = document.profiles["decode"].clone();
        profile.filter.clear();
        profile.pick = takes[place].into();
        document.profiles.insert(name.to_owned(), profile);
    }
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.insert(0, long);
    let Some(ProfileNames::Sides(short)) = &mut document.bindings[1].profile else {
        panic!("expected profiles by side");
    };
    short.insert("decode".to_owned(), short_own.to_owned());
    for (at, next) in ["long-next", "short-next"].into_iter().enumerate() {
        if at == 0 || both {
            let canary = format!(r#"{{ "profile": {{ "decode": "{next}" }}, "percent": 100 }}"#);
            document.bindings[at].canary = serde_json::from_str(&canary).ok();
            assert!(document.bindings[at].canary.is_some(), "{canary}");
        }
    }
    (document, catalog)
}

/// A fact of the request chooses a canary's decode profile, and a placement
/// labels its decode side by the binding its request takes. A pair its
/// canary took bears the label of that canary's decode profile, and the
/// decode that profile takes. No one binding answers for the model there,
/// so the call finds the label by the request. A pair no canary took bears
/// its binding's own, and beside the canary the two bindings may name one
/// each.
///
/// A decode decided again runs the canary's decode profile of the binding
/// its own call's request takes, for a pair a canary took. A call that
/// states the size of the first call stays on its decode. A call that
/// states the other size takes the decode of the other binding's canary, or
/// of that binding's own profile where it names no canary. A pair no canary
/// took runs the own profile of the binding its later call's request takes.
/// The placement keeps the label of its first decision.
#[test]
fn a_placement_labels_a_canarys_decode_by_the_binding_its_request_takes() {
    // Whether the second binding names a canary, then its own decode
    // profile and the decode that profile takes.
    let own = ("decode", 0);
    for (both, plain) in [(true, own), (false, own), (false, ("short-next", 2))] {
        let engine = canaries_by_size(both, plain.0);
        let lists = Lists::of(1, 3);
        let classes = lists.every();
        let sized = |tokens: &'static [u32]| {
            let pair = lists.under(&classes, &Open);
            let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
            request.prompt.tokens = Some(tokens);
            request.decode_again = true;
            request
        };
        // The label and the decode of a pair each binding's canary took,
        // and of a pair no canary took under the second binding.
        let short = if both { ("short-next", 2) } else { plain };
        let taken = |tokens: &'static [u32]| {
            if tokens == LONG {
                ("long-next", 1)
            } else {
                short
            }
        };
        for (first, again) in [(LONG, LONG), (LONG, SHORT), (SHORT, SHORT), (SHORT, LONG)] {
            let sizes = (first.len(), again.len(), both, plain.0);
            let mut placement = engine.place(&sized(first)).expect("a placement");
            let (label, decode) = taken(first);
            assert_eq!(placement.decode_profile, Some(label), "{sizes:?}");
            assert_eq!(lists.places(&placement), (0, decode), "{sizes:?}");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&sized(again)), Ok(()), "{sizes:?}");
            // The short prompts' pair is no canary's where its binding
            // names none: its later call runs the own profile of the
            // binding that call's request takes.
            let under = first == LONG || both;
            let (_, later) = match (under, again == LONG) {
                (true, _) => taken(again),
                (false, true) => own,
                (false, false) => plain,
            };
            assert_eq!(lists.places(&placement), (0, later), "{sizes:?}, again");
            assert_eq!(placement.decode_profile, Some(label), "{sizes:?}, again");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// Beside a match a pair's binding lets a request name its profile where
/// the model's pair bindings name a canary each ([`pairs_by_size`], in a
/// host that hands names). The document held for a name writes it on that
/// binding's two sides and no canary there, beside the other binding's
/// canary and its own decode profile. So a long pair that names another
/// profile is no canary's, at its first call and at its decode decided
/// again: the named profile runs both sides, though the binding's canary
/// takes every pair its own profiles would decide. A long pair that names
/// none is the canary's at both calls, through the same call.
#[test]
fn a_named_pair_beside_a_match_is_not_its_bindings_canarys() {
    let (mut document, catalog) = pairs_by_size(true, "decode");
    document.bindings[0].profile_override = Override::Allowed;
    let spec = AppliedSpec::validate_in(&document, &catalog.naming_profiles(), &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    request.prompt.tokens = Some(LONG);
    request.decode_again = true;
    // The name, the two labels, and the decode both calls take.
    let cases = [
        (&b""[..], ("prefill", "long-next"), 1),
        (&b"short-next"[..], ("short-next", "short-next"), 2),
    ];
    for (name, (prefill, decode), place) in cases {
        let placed = engine.place_overriding(&request, name);
        let mut placement = placed.expect("a placement");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some(decode)), "{name:?}");
        assert_eq!(lists.places(&placement).1, place, "{name:?}");
        placement.sent(Side::Prefill);
        assert_eq!(placement.decode_again(&request), Ok(()));
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some(decode)), "{name:?}, again");
        assert_eq!(lists.places(&placement).1, place, "{name:?}, again");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
