//! The checks of a binding's canary and of its shadow: the canary's
//! profiles by side, its one form and what the build lacks for it, and the
//! shadow's profiles by position.

use std::collections::{BTreeMap, BTreeSet};

use super::{check_header_match, check_unique, header_place, At};
use crate::{
    document::spec::{
        BindingSpec, CanarySpec, PlanName, ProfileNames, ShadowSpec, SpecError, ViewSpec, SIDES,
    },
    engine::framework::{CanaryBy, HeaderAsked, Tenant},
};

/// The profile a canary names for each side of its binding's plan, with
/// the path that names it: the one side of the `single` plan first, else
/// the prefill's, the decode's and, under `epd`, the encode's. A side left
/// out of a plan of several sides is `None`: the binding's own profile
/// decides it.
type CanarySides<'a> = [Option<(&'a str, String)>; 3];

/// The canary's profiles by side, read by the rule of its binding's own
/// ([`resolve_plan`](super::resolve_plan)): one name under the `single`
/// plan, and a map by side under a plan of several sides. A form the plan
/// does not take is refused in the sentence the binding's own profile gets
/// for it, behind the canary's path ([`SpecError::CanaryProfiles`]), and so
/// is a map that names no side.
pub(super) fn canary_sides<'a>(
    canary: &'a CanarySpec,
    plan: PlanName,
    index: usize,
    at: &At,
) -> Result<CanarySides<'a>, SpecError> {
    let fault = |fault| SpecError::CanaryProfiles {
        path: at.0.clone(),
        fault: Box::new(fault),
    };
    let sides = match (&canary.profile, plan) {
        (ProfileNames::One(name), PlanName::Single) => {
            return Ok([Some((name.as_str(), at.field("profile"))), None, None]);
        }
        (ProfileNames::One(_), _) | (ProfileNames::Sides(_), PlanName::Single) => {
            let plan = plan.name();
            return Err(fault(SpecError::ProfileUnderPlan { index, plan }));
        }
        (ProfileNames::Sides(sides), _) => sides,
    };
    if sides.is_empty() {
        return Err(fault(SpecError::NoProfile { index }));
    }
    for side in sides.keys() {
        let side = side.clone();
        if !SIDES.contains(&side.as_str()) {
            return Err(fault(SpecError::UnknownSide { index, side }));
        }
        if !plan.sides().contains(&side.as_str()) {
            let plan = plan.name();
            return Err(fault(SpecError::SideNotInPlan { index, plan, side }));
        }
    }
    let named = |side: &str| {
        let profile = sides.get(side)?;
        Some((profile.as_str(), at.sub("profile").field(side)))
    };
    // The key `encode` stands under `epd` alone: the walk above refused
    // it under every other plan.
    Ok([named("prefill"), named("decode"), named("encode")])
}

pub(super) fn check_canary(
    canary: &CanarySpec,
    plan: PlanName,
    index: usize,
    profiles: &BTreeMap<&str, u16>,
    view: &ViewSpec,
    denied: &[&str],
    at: &At,
) -> Result<(), SpecError> {
    for (name, path) in canary_sides(canary, plan, index, at)?.into_iter().flatten() {
        if !profiles.contains_key(name) {
            let name = name.to_owned();
            return Err(SpecError::UnknownProfileAt { path, name });
        }
    }
    let forms = usize::from(canary.percent.is_some())
        + usize::from(!canary.tenants.is_empty())
        + usize::from(canary.header.is_some());
    if forms != 1 {
        return Err(SpecError::CanaryForm {
            path: at.0.clone(),
            count: forms,
        });
    }
    if let Some(percent) = canary.percent.filter(|p| *p == 0 || *p > 100) {
        return Err(at.bad("percent", percent, "between 1 and 100"));
    }
    check_unique(&canary.tenants, &at.field("tenants"))?;
    if canary.tenants.iter().any(String::is_empty) {
        return Err(at.bad("tenants", "\"\"", "a tenant id"));
    }
    if let Some(header) = &canary.header {
        check_header_match(header, view, denied, &at.sub("header"))?;
    }
    Ok(())
}

/// The requests the checked canary `canary` decides, as the engine asks
/// them ([`check_canary`]): it writes one form, and a header of the view's
/// list.
pub(super) fn canary_by(canary: &CanarySpec, view: &ViewSpec) -> Option<CanaryBy> {
    if let Some(percent) = canary.percent {
        return Some(CanaryBy::Share(percent));
    }
    let Some(header) = &canary.header else {
        let tenants = canary.tenants.iter().map(|id| Tenant::of(id));
        return Some(CanaryBy::Tenants(tenants.collect()));
    };
    let place = header_place(view, &header.name)?;
    Some(CanaryBy::Header(HeaderAsked::of(place, &header.values)))
}

/// What this build lacks for the canary of the binding `b`, by the path
/// that asks it: `None` for the canary of a binding of one profile, in
/// any host, and for the canary of a binding of a plan of several sides
/// in a host that hands a decode decided again its pair's first decision.
/// A canary by tenants is taken
/// under a host that states each request's tenant
/// ([`StageRegistry::stating_tenants`](super::StageRegistry::stating_tenants)),
/// as a binding's `match.tenant` is.
/// The engine takes a canary where its profiles decide over what the
/// binding's own are handed
/// ([`Engine::decides_a_share`](super::Engine::decides_a_share),
/// [`Engine::decides_a_pairs_share`](super::Engine::decides_a_pairs_share)).
///
/// A pair's canary is asked once, at the pair's first decision, and
/// decides both of the pair's decisions. So a decode decided again follows
/// its first decision: what the pair says, where its caller holds the
/// pair. A host says that it hands that decode the first decision
/// ([`StageRegistry::following_first_decisions`](super::StageRegistry::following_first_decisions)).
/// Under any other, the stock table's among them, a pair's canary is not
/// in the build.
///
/// An `epd` binding's canary is its pair's, under the same word of the
/// host: it decides the pair of an encode request at both decisions. It
/// names a profile for the prefill side, for the decode side, for the
/// encode side, or for several of them. The one it names for the encode
/// side decides each item's encoder of a request the canary takes. The
/// encode pass asks the canary for it at its start, by the facts the
/// pair's first decision asks by: such a request is asked twice, by one
/// test. Where it names none, each item's encoder runs the binding's own
/// encode profile whichever profile decides the pair. Such a canary by
/// tenants takes the encode requests of its tenants, under a host that
/// states each request's tenant: that word is said of an encode request
/// too.
pub(super) fn canary_lacks(
    b: &BindingSpec,
    canary: &CanarySpec,
    tenants_stated: bool,
    follows_first_decisions: bool,
    at: &At,
) -> Option<(String, &'static str)> {
    if !canary.tenants.is_empty() && !tenants_stated {
        return Some((at.field("tenants"), "a canary by tenants"));
    }
    let lacks = match b.plan.unwrap_or_default() {
        PlanName::Single => return None,
        PlanName::PdPair | PlanName::Epd if follows_first_decisions => {
            // Such a host takes the canary of a plan of several sides.
            return None;
        }
        PlanName::PdPair => "a canary under the pd-pair plan",
        PlanName::Epd => "a canary under the epd plan",
    };
    Some((at.0.clone(), lacks))
}

/// The position of the shadow profile `name`, written at `at`: a
/// single's, or that of a side of a pair. Either may hold a plugin stage:
/// the engine opens a shadow's scope for its run.
fn resolve_shadow_profile(
    name: &str,
    at: At,
    profiles: &BTreeMap<&str, u16>,
    live_profiles: &BTreeSet<&str>,
) -> Result<u16, SpecError> {
    let Some(&position) = profiles.get(name) else {
        return Err(SpecError::UnknownProfileAt {
            path: at.0,
            name: name.to_owned(),
        });
    };
    // Stages may change their state when asked to decide. A live profile
    // must have its own stages.
    if live_profiles.contains(name) {
        return Err(SpecError::BadField {
            path: at.0,
            value: name.to_owned(),
            reason: "a profile unused by live decisions",
        });
    }
    Ok(position)
}

/// The binding's shadow profiles by position: a single's, or the prefill
/// side's of a pair, then the decode side's of a pair. A pair names its
/// shadows by side, and a side the map leaves out is not shadowed. The
/// encode side takes none.
pub(super) fn check_shadow(
    shadow: &ShadowSpec,
    plan: PlanName,
    profiles: &BTreeMap<&str, u16>,
    live_profiles: &BTreeSet<&str>,
    at: &At,
) -> Result<[Option<u16>; 2], SpecError> {
    let shadow_at = at.sub("shadow");
    match shadow {
        ShadowSpec::Profile(name) if plan == PlanName::Single => {
            let single = resolve_shadow_profile(name, shadow_at, profiles, live_profiles)?;
            Ok([Some(single), None])
        }
        ShadowSpec::Profile(name) => {
            Err(at.bad("shadow", name, "a map of shadow profiles by side"))
        }
        // A binding of one profile names its shadow by a profile's
        // name, and a map that names no side names no shadow: either
        // loads as a document that shadows nothing, where its writer
        // meant one.
        ShadowSpec::Sides(_) if plan == PlanName::Single => {
            Err(at.bad("shadow", "a map", "one shadow profile's name"))
        }
        ShadowSpec::Sides(sides) if sides.is_empty() => {
            let sides = "a profile on the prefill or the decode side of a pair";
            Err(at.bad("shadow", "{}", sides))
        }
        ShadowSpec::Sides(sides) => {
            let mut by_side = [None; 2];
            for (side, name) in sides {
                let place = match side.as_str() {
                    "prefill" => 0,
                    "decode" => 1,
                    _ => {
                        let sides = "a profile on the prefill or the decode side of a pair";
                        return Err(shadow_at.bad(side, name, sides));
                    }
                };
                let side_at = shadow_at.sub(side);
                let profile = resolve_shadow_profile(name, side_at, profiles, live_profiles)?;
                by_side[place] = Some(profile);
            }
            Ok(by_side)
        }
    }
}
