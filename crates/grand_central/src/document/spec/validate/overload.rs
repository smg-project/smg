//! The rule that ties a binding's overload block to its profiles' filters,
//! and the document a binding's override turns into.

use std::collections::{BTreeMap, BTreeSet};

use super::{canary_names, own_names, BuildFor, Engine, StageRegistry};
use crate::{
    document::spec::{
        sheds, BindingSpec, FilterSpec, OverloadSpec, Override, PlanName, PolicySpec, ProfileNames,
        ProfileSpec, ShadowSpec, SpecError, AUDIT_PREFIX,
    },
    engine::framework::Filter as _,
    stages::filters::NotOverloaded,
};
#[cfg(feature = "in-process")]
use crate::{
    document::{Build, NamedBuilds},
    stages::filters::HasCapacity,
};

fn refusals(profile: &ProfileSpec) -> impl Iterator<Item = (usize, bool)> + '_ {
    profile
        .filter
        .iter()
        .enumerate()
        .filter_map(|(at, filter)| {
            let FilterSpec::Params(stage) = filter else {
                return None;
            };
            Some((at, stage.refuses_when_all_overloaded()?))
        })
}

/// Whether `binding`'s overload block switches the veto on or sheds.
fn asks_veto(binding: &BindingSpec) -> bool {
    let asks = |block: &OverloadSpec| block.enabled || block.shed_when_all_vetoed;
    binding.overload.as_ref().is_some_and(asks)
}

/// Whether the profile `name` lists `not-overloaded`; a name the document
/// does not list was refused by its own path.
fn vetoes(profiles: &BTreeMap<String, ProfileSpec>, name: &str) -> bool {
    profiles.get(name).is_none_or(has_overload_veto)
}

fn has_overload_veto(profile: &ProfileSpec) -> bool {
    profile
        .filter
        .iter()
        .any(|filter| filter.name() == NotOverloaded.name())
}

#[cfg(feature = "in-process")]
fn needs_load_limit(profile: &ProfileSpec, steers: bool, sheds: bool) -> bool {
    let capacity = |filter: &FilterSpec| filter.name() == HasCapacity.name();
    ((steers || sheds) && has_overload_veto(profile))
        || (sheds && profile.filter.iter().any(capacity))
}

impl PolicySpec {
    /// A supplied spec owns its limits and controller switch. The shed setting must agree.
    pub(in crate::document) fn match_overload_defaults(&mut self, given: &Self) {
        if given.admissions.is_empty() {
            self.admissions.clear();
            for binding in &mut self.bindings {
                binding.admission = None;
            }
        }
        for (binding, supplied) in self.bindings.iter_mut().zip(&given.bindings) {
            if let Some(block) = &supplied.overload {
                binding.overload.get_or_insert_default().enabled = block.enabled;
            } else if !sheds(Some(binding)) {
                binding.overload = None;
            }
        }
    }

    #[cfg(feature = "in-process")]
    pub(in crate::document) fn overload_without_load_limits<'a, Names>(
        &self,
        engine: &Engine,
        overrides: impl Fn(usize) -> Names,
    ) -> Vec<(String, &'static str)>
    where
        Names: Iterator<Item = &'a str>,
    {
        if self.bindings.is_empty() {
            let [refuses, _] = engine.overload_refusals(0);
            return self
                .profiles
                .iter()
                .filter(|(_, profile)| needs_load_limit(profile, true, refuses))
                .map(|(name, _)| (format!("profiles.{name}"), "single"))
                .collect();
        }
        let mut missing = Vec::new();
        for (at, binding) in self.bindings.iter().enumerate() {
            let [live, shadow] = engine.overload_refusals(at);
            let steers = binding.overload.is_none() || asks_veto(binding);
            let needs = |name: &str, refuses| {
                self.profiles
                    .get(name)
                    .is_some_and(|profile| needs_load_limit(profile, steers, refuses))
            };
            let admission = binding
                .admission
                .as_ref()
                .and_then(|name| self.admissions.get(name));
            for &role in binding.plan.unwrap_or_default().sides() {
                if admission.is_some_and(|admission| admission.load_limits.contains_key(role)) {
                    continue;
                }
                let profile = binding.profile.as_ref().and_then(|names| names.of(role));
                let canary = binding.canary.as_ref().and_then(|c| c.profile.of(role));
                let replacement = match &binding.shadow {
                    Some(ShadowSpec::Profile(name)) => Some(name.as_str()),
                    Some(ShadowSpec::Sides(sides)) => sides.get(role).map(String::as_str),
                    None => None,
                };
                let uses_live_profile = replacement.is_none();
                let handles = |name: &str| needs(name, live || (shadow && uses_live_profile));
                if profile.is_some_and(handles)
                    || canary.is_some_and(|name| needs(name, live || shadow))
                    || replacement.is_some_and(|name| needs(name, shadow))
                    || (role != "encode" && overrides(at).any(handles))
                {
                    missing.push((format!("bindings[{at}]"), role));
                }
            }
        }
        missing
    }

    /// Only explicit settings must agree. A bare filter inherits the binding's rule.
    fn refusal_of<'a>(
        &self,
        mut refusal: Option<bool>,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<Option<bool>, SpecError> {
        for name in names {
            for (at, said) in refusals(&self.profiles[name]) {
                if refusal.is_some_and(|other| other != said) {
                    return Err(SpecError::BadField {
                        path: format!(
                            "profiles.{name}.filter[{at}].has-capacity.refuse_when_all_overloaded"
                        ),
                        value: said.to_string(),
                        reason: "consistent with the binding's other explicit overload settings",
                    });
                }
                refusal = Some(said);
            }
        }
        Ok(refusal)
    }

    fn binding_refusal(
        &self,
        binding: &BindingSpec,
        mut eligible: impl FnMut(&str) -> bool,
    ) -> Result<bool, SpecError> {
        let block = binding
            .overload
            .as_ref()
            .and_then(|block| block.shed_when_all_vetoed.then_some(true));
        let own = binding.profile.iter().flat_map(ProfileNames::names);
        let mut rule = self.refusal_of(block, own.chain(canary_names(binding)))?;
        if binding.profile_override != Override::Allowed {
            return Ok(rule == Some(true));
        }
        for (name, profile) in &self.profiles {
            if refusals(profile).any(|(_, said)| rule != Some(said))
                && self.has_required_veto(binding, name)
                && eligible(name)
            {
                rule = self.refusal_of(rule, [name.as_str()])?;
            }
        }
        Ok(rule == Some(true))
    }

    /// Named variants inherit the binding's rule so they never judge their own eligibility.
    pub(super) fn resolve_overload(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
        mut purpose: BuildFor<'_, Engine>,
    ) -> Result<Option<Vec<(bool, bool)>>, SpecError> {
        if matches!(purpose, BuildFor::Override) {
            return Ok(None);
        }
        let mut rules = Vec::with_capacity(self.bindings.len());
        let mut audit = None;
        if self.bindings.is_empty() {
            let names = self.profiles.keys().map(String::as_str);
            let sheds = self.refusal_of(None, names)? == Some(true);
            rules.push((sheds, false));
        }
        for (at, binding) in self.bindings.iter().enumerate() {
            let live = self.binding_refusal(binding, |name| {
                let Some(turned) = self.naming_on(at, name) else {
                    return false;
                };
                let built = turned.build_for(catalog, denied_headers, BuildFor::Override);
                if let BuildFor::Application(builds) = &mut purpose {
                    return builds.check(at, name, built.ok());
                }
                built.is_ok()
            })?;
            let shadow = match &binding.shadow {
                None => live,
                Some(_) if binding.profile_override == Override::Locked => {
                    let mut promoted = binding.clone();
                    promote(&mut promoted, false);
                    self.binding_refusal(&promoted, |_| false)?
                }
                Some(shadow) => {
                    let ordinary;
                    let promoted: &Self = if is_audit(shadow) {
                        audit.get_or_insert_with(|| self.promoted(None))
                    } else {
                        ordinary = self.promoted(Some(at));
                        &ordinary
                    };
                    promoted.binding_refusal(&promoted.bindings[at], |name| {
                        promoted.can_name(at, name, catalog, denied_headers)
                    })?
                }
            };
            rules.push((live, shadow));
        }
        Ok(Some(rules))
    }

    /// A block that enables the veto or sheds needs `not-overloaded` on
    /// every deciding profile, including overrides the host would accept.
    pub(super) fn check_overload_filters(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<(), SpecError> {
        let lacks = |name: &&str| !vetoes(&self.profiles, name);
        for (index, binding) in self.bindings.iter().enumerate() {
            if !asks_veto(binding) {
                continue;
            }
            let own = binding.profile.iter().flat_map(ProfileNames::names);
            let mut lacking = own.chain(canary_names(binding)).find(lacks);
            if lacking.is_none() && binding.profile_override == Override::Allowed {
                let mut named = self.profiles.keys().map(String::as_str).filter(lacks);
                lacking = named.find(|name| self.can_name(index, name, catalog, denied_headers));
            }
            if let Some(profile) = lacking {
                let profile = profile.to_owned();
                return Err(SpecError::OverloadWithoutFilter { index, profile });
            }
        }
        Ok(())
    }

    /// An ordinary shadow replaces one binding. An audit replaces all its
    /// bindings together, each side running the definition the audited
    /// revision gives it, and carries its override-only profiles under `audit/`.
    fn promoted(&self, ordinary: Option<usize>) -> Self {
        let mut promoted = self.clone();
        if let Some(at) = ordinary {
            promote(&mut promoted.bindings[at], false);
        } else {
            for binding in &mut promoted.bindings {
                if binding.shadow.as_ref().is_some_and(is_audit) {
                    promote(binding, true);
                }
            }
        }
        let bound: BTreeSet<_> = promoted
            .bindings
            .iter()
            .flat_map(|binding| own_names(binding).into_iter().chain(canary_names(binding)))
            .collect();
        if let Some(at) = ordinary {
            for name in self.bindings[at]
                .profile
                .iter()
                .flat_map(ProfileNames::names)
            {
                if !bound.contains(name) {
                    promoted.profiles.remove(name);
                }
            }
        } else {
            promoted
                .profiles
                .retain(|name, _| bound.contains(name.as_str()));
            // An audit shadows every side it names or defines otherwise; no other reads a copy.
            for (name, profile) in &self.profiles {
                if let Some(original) = name.strip_prefix(AUDIT_PREFIX) {
                    promoted
                        .profiles
                        .insert(original.to_owned(), profile.clone());
                }
            }
        }
        promoted.plugins.retain(|name, _| {
            promoted.profiles.values().any(|profile| {
                profile.filter.iter().any(|stage| stage.name() == name)
                    || profile.score.iter().any(|stage| stage.name() == name)
                    || profile.pick.name() == name
            })
        });
        promoted
    }

    /// This document with the binding at `at` turned to the profile `name`,
    /// as a request that names it under `override: allowed` is decided: on
    /// both sides of a pair, the encode side of `epd` kept, and no canary.
    /// None where `name` is already the binding's one profile, or a shadow.
    fn naming_on(&self, at: usize, name: &str) -> Option<Self> {
        let binding = self.bindings.get(at)?;
        let shadow = self.bindings.iter().any(|binding| shadows(binding, name));
        if name.starts_with(AUDIT_PREFIX) || shadow || self.is_own_profile(at, name) {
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

    fn has_required_veto(&self, binding: &BindingSpec, name: &str) -> bool {
        !asks_veto(binding) || vetoes(&self.profiles, name)
    }

    /// Exclude the overload rule here because it depends on which names pass.
    fn can_name(
        &self,
        at: usize,
        name: &str,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> bool {
        self.naming_on(at, name).is_some_and(|turned| {
            turned
                .build_for(catalog, denied_headers, BuildFor::Override)
                .is_ok()
        })
    }

    /// A named variant shares the submitted binding's rules. Reuse any
    /// judgment already made while resolving them.
    #[cfg(feature = "in-process")]
    pub(in crate::document) fn named_build(
        &self,
        at: usize,
        name: &str,
        catalog: &StageRegistry,
        denied_headers: &[&str],
        checked: &mut NamedBuilds<Engine>,
    ) -> Option<(Self, Build<Engine>)> {
        if !self.has_required_veto(self.bindings.get(at)?, name) {
            return None;
        }
        let turned = self.naming_on(at, name)?;
        let built = checked.take(at, name, || {
            turned
                .build_for(catalog, denied_headers, BuildFor::Override)
                .ok()
        })?;
        Some((turned, built))
    }
}

fn promote(binding: &mut BindingSpec, restore_names: bool) {
    let original = |mut name: String| {
        if restore_names && name.starts_with(AUDIT_PREFIX) {
            name.replace_range(..AUDIT_PREFIX.len(), "");
        }
        name
    };
    match (binding.shadow.take(), &mut binding.profile) {
        (Some(ShadowSpec::Profile(name)), own) => *own = Some(ProfileNames::One(original(name))),
        (Some(ShadowSpec::Sides(shadows)), Some(ProfileNames::Sides(sides))) => {
            for (side, name) in shadows {
                sides.insert(side, original(name));
            }
        }
        _ => {}
    }
}

fn is_audit(shadow: &ShadowSpec) -> bool {
    match shadow {
        ShadowSpec::Profile(name) => name.starts_with(AUDIT_PREFIX),
        ShadowSpec::Sides(sides) => sides.values().any(|name| name.starts_with(AUDIT_PREFIX)),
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
