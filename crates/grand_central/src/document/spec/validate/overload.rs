//! The rule that ties a binding's overload block to its profiles' filters,
//! and the document a binding's override turns into.

use std::collections::{BTreeMap, BTreeSet};

use super::{canary_names, own_names, Engine, StageRegistry};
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

/// Refuses the first of `bindings` whose overload block is on or sheds where
/// a profile that can decide its requests lists no `not-overloaded`. Under
/// `override: allowed` that is also each profile `nameable` takes, by the
/// binding's place and the profile's name.
fn check_overload_filters(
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

    fn include_overrides(
        &self,
        at: usize,
        rules: &mut [Option<bool>],
        mut eligible: impl FnMut(&str) -> bool,
    ) -> Result<(), SpecError> {
        for (name, profile) in &self.profiles {
            let changes = |(_, said)| rules.iter().any(|rule| *rule != Some(said));
            if !refusals(profile).any(changes)
                || !self.has_required_veto(at, name)
                || !eligible(name)
            {
                continue;
            }
            for rule in &mut *rules {
                *rule = self.refusal_of(*rule, [name.as_str()])?;
            }
        }
        Ok(())
    }

    /// A shadow replaces just the sides it names. Resolve that binding separately
    /// so an audit cannot change what the live decision serves.
    pub(super) fn resolve_overload(
        &self,
        engine: &mut Engine,
        catalog: &StageRegistry,
        denied_headers: &[&str],
        applying: bool,
    ) -> Result<(), SpecError> {
        #[cfg(not(feature = "in-process"))]
        let _ = applying;
        #[cfg(feature = "in-process")]
        let mut checked = None;
        let mut promotion = None;
        if self.bindings.is_empty() {
            let names = self.profiles.keys().map(String::as_str);
            let sheds = self.refusal_of(None, names)? == Some(true);
            engine.set_overload_refusal(0, sheds, false);
        }
        for (at, binding) in self.bindings.iter().enumerate() {
            let block = binding
                .overload
                .as_ref()
                .and_then(|block| block.shed_when_all_vetoed.then_some(true));
            let canary = canary_names(binding);
            let own = binding.profile.iter().flat_map(ProfileNames::names);
            let live = self.refusal_of(block, own.chain(canary.iter().copied()))?;
            let shadow = match &binding.shadow {
                None => live,
                Some(ShadowSpec::Profile(name)) => {
                    let names = std::iter::once(name.as_str()).chain(canary);
                    self.refusal_of(block, names)?
                }
                Some(ShadowSpec::Sides(sides)) => {
                    let own = binding.profile.iter().flat_map(ProfileNames::sides);
                    let names =
                        own.map(|(side, name)| sides.get(side).map_or(name, String::as_str));
                    self.refusal_of(block, names.chain(canary))?
                }
            };
            let mut rules = [live, shadow];
            if binding.profile_override == Override::Allowed {
                let audited = binding.shadow.as_ref().is_some_and(is_audit);
                let count = if audited { 1 } else { 2 };
                self.include_overrides(at, &mut rules[..count], |name| {
                    let Some(turned) = self.naming_on(at, name) else {
                        return false;
                    };
                    let built = turned.built_but_the_overload_rule(catalog, denied_headers);
                    #[cfg(feature = "in-process")]
                    if applying {
                        let builds = checked.get_or_insert_with(NamedBuilds::new);
                        return builds.check(at, name, built.ok());
                    }
                    built.is_ok()
                })?;
                if audited {
                    let promoted = promotion.get_or_insert_with(|| self.promoted_audit());
                    promoted.include_overrides(at, &mut rules[1..], |name| {
                        promoted.can_name(at, name, catalog, denied_headers)
                    })?;
                }
            }
            let [live, shadow] = rules;
            engine.set_overload_refusal(at, live == Some(true), shadow == Some(true));
        }
        #[cfg(feature = "in-process")]
        if let Some(builds) = checked {
            engine.keep_named_builds(builds);
        }
        check_overload_filters(&self.bindings, &self.profiles, |at, name| {
            self.can_name(at, name, catalog, denied_headers)
        })
    }

    /// Restore audited names before checking overrides. A renamed profile
    /// can still be live on another binding or its canary.
    fn promoted_audit(&self) -> Self {
        let mut promoted = self.clone();
        let mut replaced: BTreeSet<_> = self.bindings.iter().flat_map(own_names).collect();
        for binding in &mut promoted.bindings {
            if !binding.shadow.as_ref().is_some_and(is_audit) {
                continue;
            }
            match (binding.shadow.take(), &mut binding.profile) {
                (Some(ShadowSpec::Profile(name)), own) => {
                    *own = Some(ProfileNames::One(
                        name.trim_start_matches(AUDIT_PREFIX).to_owned(),
                    ));
                }
                (Some(ShadowSpec::Sides(shadows)), Some(ProfileNames::Sides(sides))) => {
                    for (side, name) in shadows {
                        sides.insert(side, name.trim_start_matches(AUDIT_PREFIX).to_owned());
                    }
                }
                _ => {}
            }
        }
        for binding in &promoted.bindings {
            for name in own_names(binding).into_iter().chain(canary_names(binding)) {
                replaced.remove(name);
            }
        }
        promoted
            .profiles
            .retain(|name, _| !replaced.contains(name.as_str()));
        for (name, profile) in &self.profiles {
            if let Some(original) = name.strip_prefix(AUDIT_PREFIX) {
                promoted
                    .profiles
                    .insert(original.to_owned(), profile.clone());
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

    fn has_required_veto(&self, at: usize, name: &str) -> bool {
        !self.bindings.get(at).is_some_and(asks_veto) || vetoes(&self.profiles, name)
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
                .built_but_the_overload_rule(catalog, denied_headers)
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
        checked: Option<&mut NamedBuilds<Engine>>,
    ) -> Option<(Self, Build<Engine>)> {
        if !self.has_required_veto(at, name) {
            return None;
        }
        let turned = self.naming_on(at, name)?;
        let build = || {
            turned
                .built_but_the_overload_rule(catalog, denied_headers)
                .ok()
        };
        let built = match checked {
            Some(builds) => builds.take(at, name, build)?,
            None => build()?,
        };
        Some((turned, built))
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
