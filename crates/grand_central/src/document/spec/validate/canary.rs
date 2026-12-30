use std::collections::{BTreeMap, BTreeSet};

use super::{check_header_match, check_unique, header_place, At};
use crate::{
    document::spec::{
        BindingSpec, CanarySpec, PlanName, ProfileNames, ShadowSpec, SpecError, ViewSpec, SIDES,
    },
    engine::framework::{CanaryBy, HeaderAsked, Tenant},
};

type CanarySides<'a> = [Option<(&'a str, String)>; 3];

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
    // The key `encode` is present under `epd` alone: the walk above refused it under every
    // other plan.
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

/// The engine's form of `canary`, which [`check_canary`] has passed.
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

/// A pair's canary is asked once, at the pair's first decision, and decides both of the pair's
/// decisions, so a decode decided again must follow the first.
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
            return None;
        }
        PlanName::PdPair => "a canary under the pd-pair plan",
        PlanName::Epd => "a canary under the epd plan",
    };
    Some((at.0.clone(), lacks))
}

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
    // Stages may change their state when asked to decide, so a profile that live decisions use
    // cannot be a shadow.
    if live_profiles.contains(name) {
        return Err(SpecError::BadField {
            path: at.0,
            value: name.to_owned(),
            reason: "a profile unused by live decisions",
        });
    }
    Ok(position)
}

pub(super) fn check_shadow(
    shadow: &ShadowSpec,
    plan: PlanName,
    profiles: &BTreeMap<&str, u16>,
    live_profiles: &BTreeSet<&str>,
    at: &At,
) -> Result<[Option<u16>; 2], SpecError> {
    let shadow_at = at.sub("compare");
    match shadow {
        ShadowSpec::Profile(name) if plan == PlanName::Single => {
            let single = resolve_shadow_profile(name, shadow_at, profiles, live_profiles)?;
            Ok([Some(single), None])
        }
        ShadowSpec::Profile(name) => {
            Err(at.bad("compare", name, "a map of compare profiles by side"))
        }
        // A map under the single plan, and an empty map, would each load as a spec that
        // shadows nothing, where its writer meant one.
        ShadowSpec::Sides(_) if plan == PlanName::Single => {
            Err(at.bad("compare", "a map", "one compare profile's name"))
        }
        ShadowSpec::Sides(sides) if sides.is_empty() => {
            let sides = "a profile on the prefill or the decode side of a pair";
            Err(at.bad("compare", "{}", sides))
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
