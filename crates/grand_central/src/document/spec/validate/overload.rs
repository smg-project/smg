//! The rule that ties a binding's overload block to its profiles' filters,
//! and the document a binding's override turns into.

use std::collections::BTreeMap;

use super::canary_names;
use crate::{
    document::spec::{
        BindingSpec, OverloadSpec, Override, PlanName, PolicySpec, ProfileNames, ProfileSpec,
        SpecError,
    },
    engine::framework::Filter as _,
    stages::filters::NotOverloaded,
};

/// Refuses the first of `bindings` whose overload block is on or sheds where
/// a profile that can decide its requests lists no `not-overloaded`. Under
/// `override: allowed` that is also each profile `nameable` takes, by the
/// binding's place and the profile's name.
pub(super) fn check_overload_filters(
    bindings: &[BindingSpec],
    profiles: &BTreeMap<String, ProfileSpec>,
    nameable: impl Fn(usize, &str) -> bool,
) -> Result<(), SpecError> {
    let lacks = |name: &&str| !vetoes(profiles, name);
    for (index, binding) in bindings.iter().enumerate() {
        let asks = |block: &OverloadSpec| block.enabled || block.shed_when_all_vetoed;
        if !binding.overload.as_ref().is_some_and(asks) {
            continue;
        }
        let own = binding.profile.iter().flat_map(ProfileNames::names);
        let mut lacking = own.chain(canary_names(binding)).find(lacks);
        if lacking.is_none() && binding.profile_override == Override::Allowed {
            let mut named = profiles.keys().map(String::as_str).filter(lacks);
            lacking = named.find(|name| nameable(index, name));
        }
        if let Some(profile) = lacking {
            let profile = profile.to_owned();
            return Err(SpecError::OverloadWithoutFilter { index, profile });
        }
    }
    Ok(())
}

/// Whether the profile `name` lists `not-overloaded`; a name the document
/// does not list was refused by its own path.
fn vetoes(profiles: &BTreeMap<String, ProfileSpec>, name: &str) -> bool {
    profiles.get(name).is_none_or(|profile| {
        let mut filters = profile.filter.iter();
        filters.any(|filter| filter.name() == NotOverloaded.name())
    })
}

impl PolicySpec {
    /// This document with the binding at `at` turned to the profile `name`,
    /// as a request that names it under `override: allowed` is decided: on
    /// both sides of a pair, the encode side of `epd` kept, and no canary.
    /// None where `name` is already the binding's one profile.
    pub(in crate::document) fn naming_on(&self, at: usize, name: &str) -> Option<Self> {
        let binding = self.bindings.get(at)?;
        // A pair's one name speaks for its two sides: it is the binding's
        // own where both sides hold it.
        let single = binding.plan.unwrap_or_default() == PlanName::Single;
        let side = |side: &str| binding.profile.as_ref()?.of(side);
        let own = if single {
            side("single")
        } else {
            side("prefill").filter(|prefill| side("decode") == Some(prefill))
        };
        if own == Some(name) {
            return None;
        }
        let mut turned = self.clone();
        let binding = &mut turned.bindings[at];
        match &mut binding.profile {
            Some(ProfileNames::Sides(sides)) if !single => {
                for side in ["prefill", "decode"] {
                    sides.insert(side.into(), name.to_owned());
                }
            }
            own => *own = Some(ProfileNames::One(name.to_owned())),
        }
        binding.canary = None;
        Some(turned)
    }
}
