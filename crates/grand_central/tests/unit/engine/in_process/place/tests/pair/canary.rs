//! The classic router has no canary. `decode_again` matches its own request without redrawing,
//! even if the tenant changes. It uses the later binding's canary decode profile only if that
//! profile exists and the first decision chose the canary (`DecodePlacing::under_canary`).
//! Otherwise the binding's own profile applies unless overridden. Labels reflect the first pick.

use std::collections::BTreeMap;

use super::*;
use crate::{
    document::spec::{Bounds, CanarySpec, Override, ProfileNames},
    engine::in_process::with_shadow::tests::{Rule, Takes},
};

pub(crate) const OWN: [&str; 2] = ["prefill", "decode"];
pub(crate) const NEXT: [&str; 2] = ["next-prefill", "next-decode"];

pub(crate) const CARRIED: [(&str, &str); 1] = [("x-canary", "on")];

/// `place` indexes the workers left by the profile's filters.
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

fn canaried(named: [bool; 2], by: &str) -> &'static InProcess {
    canaried_where(named, by, false)
}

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

/// Pass one pair binding with any existing canary profiles keyed by side. The canary keeps
/// its encode profile if present. For prefill and decode, the binding's profiles pick worker
/// zero and the canary picks worker one per `named` side. The host declares tenant support and
/// must pass the first decision to the later decode call.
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

fn shown(lists: &Lists, placement: &Placement<'_>) -> ([Option<&'static str>; 2], (usize, usize)) {
    let labels = [Some(placement.profile), placement.decode_profile];
    (labels, lists.places(placement))
}

/// A side omitted from the canary retains its binding's profile even when the pair is drawn.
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

/// For a keyless request the percentage draw uses the first decision's seed, held by the guard.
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

/// The pair keeps the name. The spec for that override omits the canary on that binding alone.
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

const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

fn canaries_by_size(both: bool, short_own: &str) -> &'static InProcess {
    let (document, catalog) = pairs_by_size(both, short_own);
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("a valid document")))
}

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

#[test]
fn a_placement_labels_a_canarys_decode_by_the_binding_its_request_takes() {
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
