use std::{collections::BTreeMap, fmt};

use parking_lot::Mutex;

use super::InProcess;
use crate::{
    document::{
        spec::{AppliedSpec, PolicySpec, PRESETS},
        RoutingSettings,
    },
    engine::{
        framework::admission::{DeferredPayloads, LoadDefer},
        view::Phase,
    },
};

/// [`PolicyLabels`] invokes these callbacks under its lock.
pub trait PolicyLabelHost {
    /// Return `None` and report why if there is no builder or if building or checking fails.
    fn respec(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        added: Option<(&str, &str)>,
    ) -> Option<(PolicySpec, AppliedSpec)>;

    /// Put the data lent to the engine under `document` before applying its checked `spec`, and
    /// return the previous document, if any, for [`Self::stale`].
    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec>;

    /// The engine accepted `generation` with `labels` model labels.
    fn applied(&self, generation: u64, labels: usize);

    /// The rebuilt spec matched the standing digest and needed no apply.
    fn unchanged(&self) {}

    /// On refusal, restore what the host lends the engine to its previous state.
    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decided {
    preset: Option<&'static str>,
    stands: bool,
}

/// Take this lock before the engine's apply lock. Callers must hold no guard a [`PolicyLabelHost`]
/// callback takes.
#[derive(Debug, Default)]
pub struct PolicyLabels<H> {
    decided: Mutex<BTreeMap<String, Decided>>,
    host: H,
}

impl<H> PolicyLabels<H> {
    #[must_use]
    pub fn new(host: H) -> Self {
        Self {
            decided: Mutex::default(),
            host,
        }
    }
}

impl<H: PolicyLabelHost> PolicyLabels<H> {
    #[inline]
    pub fn host(&self) -> &H {
        &self.host
    }

    /// On `true` a new spec took effect and the caller must refresh its copy. A refused label gets
    /// no retry until [`Self::unserved`].
    pub fn registered(&self, engine: &InProcess, model: &str, hint: Option<&str>) -> bool {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let mut decided = self.decided.lock();
        if decided.contains_key(model) {
            return false;
        }
        let preset = hint.and_then(policy_named);
        let (stands, applied) = match preset {
            Some(preset) => self.put_in_force(engine, &decided, Some((model, preset))),
            None => (false, false),
        };
        decided.insert(model.to_owned(), Decided { preset, stands });
        applied
    }

    /// Call when the last worker leaves; return whether a new spec took effect.
    pub fn unserved(&self, engine: &InProcess, model: &str) -> bool {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let mut decided = self.decided.lock();
        match decided.remove(model) {
            Some(was) if was.stands => self.put_in_force(engine, &decided, None).1,
            _ => false,
        }
    }

    pub fn refresh(&self, engine: &InProcess, changed: impl FnOnce() -> bool) -> bool {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let decided = self.decided.lock();
        changed() && self.put_in_force(engine, &decided, None).1
    }

    /// Does `hint` name the policy placing `model`'s single requests?
    pub fn places(
        &self,
        engine: &InProcess,
        model: &str,
        hint: &str,
        own: &str,
        supplied: bool,
    ) -> bool {
        let Some(named) = policy_named(hint) else {
            return false;
        };
        // Prevent a label apply between the spec and table reads.
        let decided = self.decided.lock();
        let Some(placing) = engine.placing_profile(model) else {
            return false;
        };
        if supplied {
            return placing == named;
        }
        match decided.get(model) {
            Some(Decided {
                preset: Some(preset),
                stands: true,
            }) => {
                let own_profile = RoutingSettings::label_profile(preset, model);
                named == *preset && (*preset == own || placing == own_profile)
            }
            _ => named == own,
        }
    }

    /// Return whether the labels stand and whether a spec took effect; both are false if the host
    /// produces no spec or the apply fails.
    fn put_in_force(
        &self,
        engine: &InProcess,
        decided: &BTreeMap<String, Decided>,
        added: Option<(&str, &'static str)>,
    ) -> (bool, bool) {
        let mut labels: BTreeMap<String, String> = decided
            .iter()
            .filter(|(_, decided)| decided.stands)
            .filter_map(|(model, decided)| Some((model.clone(), decided.preset?.to_owned())))
            .collect();
        if let Some((model, preset)) = added {
            labels.insert(model.to_owned(), preset.to_owned());
        }
        let standing = engine.spec();
        let next = standing.generation().saturating_add(1);
        let Some((document, spec)) = self.host.respec(&labels, next, added) else {
            return (false, false);
        };
        if spec.digest() == standing.digest() {
            self.host.unchanged();
            return (true, false);
        }
        let followed = self.host.before_apply(document, &spec);
        match engine.apply(spec) {
            Ok(()) => {
                self.host.applied(next, labels.len());
                (true, true)
            }
            Err(refusal) => {
                self.host.stale(followed, &refusal);
                (false, false)
            }
        }
    }
}

impl InProcess {
    /// Name of the active profile for `model`'s single requests, or `None` if none are bound.
    pub fn placing_profile(&self, model: &str) -> Option<String> {
        let spec = self.spec();
        let (_, profile) = spec.engine().profile_for(model, Phase::Single)?;
        Some(profile.name.clone())
    }
}

fn policy_named(hint: &str) -> Option<&'static str> {
    let hint = hint.to_lowercase();
    PRESETS
        .into_iter()
        .find(|name| hint == *name || hint == name.replace('_', ""))
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/policy_labels/tests.rs"]
mod tests;
