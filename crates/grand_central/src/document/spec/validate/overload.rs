//! The rule that ties a binding's overload block to its profiles' filters.

use std::collections::{BTreeMap, BTreeSet};

use super::{canary_names, shadow_names};
use crate::{
    document::spec::{BindingSpec, OverloadSpec, Override, ProfileNames, ProfileSpec, SpecError},
    engine::framework::Filter as _,
    stages::filters::NotOverloaded,
};

/// Refuses the first of `bindings` whose overload block is on or sheds where
/// a profile that can decide its requests lists no `not-overloaded`.
pub(super) fn check_overload_filters(
    bindings: &[BindingSpec],
    profiles: &BTreeMap<String, ProfileSpec>,
) -> Result<(), SpecError> {
    let vetoes = |name: &str| {
        profiles.get(name).is_none_or(|profile| {
            let mut filters = profile.filter.iter();
            filters.any(|filter| filter.name() == NotOverloaded.name())
        })
    };
    let shadows: BTreeSet<&str> = bindings.iter().flat_map(shadow_names).collect();
    for (index, binding) in bindings.iter().enumerate() {
        let asks = |block: &OverloadSpec| block.enabled || block.shed_when_all_vetoed;
        if !binding.overload.as_ref().is_some_and(asks) {
            continue;
        }
        let names = deciding(binding, profiles, &shadows);
        if let Some(profile) = names.into_iter().find(|name| !vetoes(name)) {
            let profile = profile.to_owned();
            return Err(SpecError::OverloadWithoutFilter { index, profile });
        }
    }
    Ok(())
}

/// The profiles a request of `binding` can be decided by: none of `shadows`.
fn deciding<'a>(
    binding: &'a BindingSpec,
    profiles: &'a BTreeMap<String, ProfileSpec>,
    shadows: &BTreeSet<&str>,
) -> Vec<&'a str> {
    if binding.profile_override == Override::Allowed {
        let named = profiles.keys().map(String::as_str);
        return named.filter(|name| !shadows.contains(name)).collect();
    }
    let own = binding.profile.iter().flat_map(ProfileNames::names);
    let mut names: Vec<&str> = own.collect();
    names.extend(canary_names(binding));
    names
}
