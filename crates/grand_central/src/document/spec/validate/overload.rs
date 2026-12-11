//! The rule that ties a binding's overload block to its profiles' filters.

use std::collections::BTreeMap;

use super::canary_names;
use crate::{
    document::spec::{BindingSpec, Override, ProfileNames, ProfileSpec, SpecError},
    engine::framework::Filter as _,
    stages::filters::NotOverloaded,
};

/// Refuses the first of `bindings` whose overload block is on where a
/// profile its requests can be decided by lists no `not-overloaded` filter:
/// the veto runs in that filter alone. A name no profile carries is refused
/// elsewhere.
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
    for (index, binding) in bindings.iter().enumerate() {
        if !binding.overload.as_ref().is_some_and(|block| block.enabled) {
            continue;
        }
        let names = deciding(binding, profiles);
        if let Some(profile) = names.into_iter().find(|name| !vetoes(name)) {
            let profile = profile.to_owned();
            return Err(SpecError::OverloadWithoutFilter { index, profile });
        }
    }
    Ok(())
}

/// The profiles a request of `binding` can be decided by, by name: its own
/// and its canary's, and every one of `profiles` where a request may name
/// one. A shadow's decision serves no request.
fn deciding<'a>(
    binding: &'a BindingSpec,
    profiles: &'a BTreeMap<String, ProfileSpec>,
) -> Vec<&'a str> {
    if binding.profile_override == Override::Allowed {
        return profiles.keys().map(String::as_str).collect();
    }
    let own = binding.profile.iter().flat_map(ProfileNames::names);
    let mut names: Vec<&str> = own.collect();
    names.extend(canary_names(binding));
    names
}
