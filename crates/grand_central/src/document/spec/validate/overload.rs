//! The rule that ties a binding's overload block to its profiles' filters,
//! and the document a binding's override turns into.

use std::collections::BTreeMap;
#[cfg(feature = "in-process")]
use std::sync::Arc;

use super::{canary_names, StageRegistry};
#[cfg(feature = "in-process")]
use super::{Engine, HashDepths, SignalColumn};
use crate::{
    document::spec::{
        BindingSpec, FilterSpec, OverloadSpec, Override, PlanName, PolicySpec, ProfileNames,
        ProfileSpec, ShadowSpec, SpecError,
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
        if !asks_veto(binding) {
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

/// Whether `binding` sheds a pool the overload test empties: its overload
/// block says so, or a profile its requests are decided by lists
/// `has-capacity` with `refuse_when_all_overloaded: true`. A bare
/// `has-capacity` says nothing.
///
/// # Errors
///
/// A profile whose word differs from an earlier profile's of the binding,
/// or is `false` beside a block that sheds.
pub(super) fn sheds_all_overloaded(
    binding: &BindingSpec,
    profiles: &BTreeMap<String, ProfileSpec>,
) -> Result<bool, SpecError> {
    let block = binding.overload.as_ref();
    let block = block.is_some_and(|block| block.shed_when_all_vetoed);
    let own = binding.profile.iter().flat_map(ProfileNames::names);
    word_of(block, own.chain(canary_names(binding)), profiles)
}

impl PolicySpec {
    /// Paths that ask to refuse overloaded pools without a load limit.
    /// An implicit binding takes its refusal from the sole profile.
    #[must_use]
    pub fn refusals_without_load_limits(&self) -> Vec<String> {
        let mut paths = Vec::new();
        if self.bindings.is_empty() && implicit_binding_sheds(&self.profiles) == Ok(true) {
            paths.extend(self.profiles.keys().map(|name| format!("profiles.{name}")));
        }
        for (at, binding) in self.bindings.iter().enumerate() {
            let admission = binding
                .admission
                .as_ref()
                .and_then(|name| self.admissions.get(name));
            if admission.is_none_or(|admission| admission.load_limits.is_empty())
                && sheds_all_overloaded(binding, &self.profiles) == Ok(true)
            {
                paths.push(format!("bindings[{at}]"));
            }
        }
        paths
    }
}

/// [`sheds_all_overloaded`] for the binding of a document that states
/// none: its one profile decides every request.
///
/// # Errors
///
/// As [`sheds_all_overloaded`].
pub(super) fn implicit_binding_sheds(
    profiles: &BTreeMap<String, ProfileSpec>,
) -> Result<bool, SpecError> {
    word_of(false, profiles.keys().map(String::as_str), profiles)
}

/// The word the profiles `names` and a block that sheds (`block`) say
/// together; see [`sheds_all_overloaded`].
fn word_of<'a>(
    block: bool,
    names: impl Iterator<Item = &'a str>,
    profiles: &BTreeMap<String, ProfileSpec>,
) -> Result<bool, SpecError> {
    let mut word = block.then_some(true);
    for name in names {
        let filters = profiles.get(name).map(|profile| &profile.filter);
        for (at, filter) in filters.into_iter().flatten().enumerate() {
            let FilterSpec::Params(stage) = filter else {
                continue;
            };
            let Some(said) = stage.refuses_when_all_overloaded() else {
                continue;
            };
            if word.is_some_and(|word| word != said) {
                return Err(SpecError::BadField {
                    path: format!(
                        "profiles.{name}.filter[{at}].has-capacity.refuse_when_all_overloaded"
                    ),
                    value: said.to_string(),
                    reason: "the word of the binding's other profiles and its overload block",
                });
            }
            word = Some(said);
        }
    }
    Ok(word == Some(true))
}

/// Whether `binding`'s overload block switches the veto on or sheds.
fn asks_veto(binding: &BindingSpec) -> bool {
    let asks = |block: &OverloadSpec| block.enabled || block.shed_when_all_vetoed;
    binding.overload.as_ref().is_some_and(asks)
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
    /// None where `name` is already the binding's one profile, or a shadow.
    fn naming_on(&self, at: usize, name: &str) -> Option<Self> {
        let binding = self.bindings.get(at)?;
        let shadow = self.bindings.iter().any(|binding| shadows(binding, name));
        if shadow || self.is_own_profile(at, name) {
            return None;
        }
        let single = binding.plan.unwrap_or_default() == PlanName::Single;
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

    /// Whether `name` is the one profile of the binding at `at`: a pair's
    /// where both its sides hold it.
    pub(in crate::document) fn is_own_profile(&self, at: usize, name: &str) -> bool {
        let Some(binding) = self.bindings.get(at) else {
            return false;
        };
        let side = |side: &str| binding.profile.as_ref()?.of(side);
        let own = if binding.plan.unwrap_or_default() == PlanName::Single {
            side("single")
        } else {
            side("prefill").filter(|prefill| side("decode") == Some(prefill))
        };
        own == Some(name)
    }

    /// Whether the binding at `at` can name `name`: the document it turns
    /// into ([`Self::naming_on`]) passes every rule but the overload rule.
    pub(super) fn can_name(
        &self,
        at: usize,
        name: &str,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> bool {
        self.naming_on(at, name).is_some_and(|turned| {
            turned
                .built_but_the_overload_rule(catalog, denied_headers)
                .is_ok()
        })
    }

    /// The document a request naming `name` on the binding at `at` is
    /// decided under, with its build, where it passes every rule: the
    /// binding's overload block is asked of `name` alone, as the rest of
    /// the rule is the submitted document's.
    #[cfg(feature = "in-process")]
    #[expect(clippy::type_complexity, reason = "the build is `PolicySpec::built`'s")]
    pub(in crate::document) fn named_build(
        &self,
        at: usize,
        name: &str,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Option<(Self, (Engine, HashDepths, Arc<[SignalColumn]>))> {
        if self.bindings.get(at).is_some_and(asks_veto) && !vetoes(&self.profiles, name) {
            return None;
        }
        let turned = self.naming_on(at, name)?;
        let built = turned.built_but_the_overload_rule(catalog, denied_headers);
        Some((turned, built.ok()?))
    }
}

/// Whether `binding` names the profile `name` as its shadow, on any side.
fn shadows(binding: &BindingSpec, name: &str) -> bool {
    match &binding.shadow {
        Some(ShadowSpec::Profile(shadow)) => shadow == name,
        Some(ShadowSpec::Sides(sides)) => sides.values().any(|shadow| shadow == name),
        None => false,
    }
}
