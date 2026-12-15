//! Worker `policy` labels for single requests. Where the engine places every request,
//! [`PolicyLabels`] applies a spec instead of building per-model policy objects.
//! As in the classic registry, the first registration decides regardless of role.
//! The host reports refusals and successful applies through [`PolicyLabelHost`].

use std::{collections::BTreeMap, fmt};

use parking_lot::Mutex;

use super::InProcess;
use crate::{
    document::{
        spec::{AppliedSpec, PolicySpec, PRESETS},
        RoutingSettings,
    },
    engine::view::Phase,
};

/// [`PolicyLabels`] invokes these callbacks under its lock.
pub trait PolicyLabelHost {
    /// Build the document and its checked form for `generation`. `labels` maps exact
    /// model IDs to preset names. `added` is the registering model and preset, or
    /// `None` after a model loses its last worker. Return `None` and report why if
    /// there is no builder or if building or checking fails.
    fn respec(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        added: Option<(&str, &str)>,
    ) -> Option<(PolicySpec, AppliedSpec)>;

    /// Put the data lent to the engine under `document` before applying its checked
    /// `spec`. Return the previous document, if any, for [`Self::stale`].
    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec>;

    /// The engine accepted `generation` with `labels` model labels. Republish worker
    /// lists with empty cells because existing cells can hold the previous spec's value.
    fn applied(&self, generation: u64, labels: usize);

    /// On refusal, restore what the host lends the engine to its previous state.
    /// `followed` is exactly what [`Self::before_apply`] returned, including `None`.
    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decided {
    /// `None` for a missing or unrecognized label.
    preset: Option<&'static str>,
    /// Include the label in each rebuild while it stands. Missing, unknown and refused
    /// labels stay out, as do labels for which the host built no spec.
    stands: bool,
}

/// Keep each model's first decision through its last worker. Hold the table lock
/// through build and apply so competing registrations see the decision in turn.
/// Take this lock before the engine's apply lock. Under its lock the engine calls
/// back into the host only for worker reads. Callers must hold no guard a
/// [`PolicyLabelHost`] callback takes.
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

    /// Decide `model` even for a missing or unknown `hint`. Try to apply a recognized
    /// preset alongside all standing labels. The settings' own preset also goes to the
    /// builder and retains its options. Refusal leaves registration and the active spec
    /// intact. No retry for that label until [`Self::unserved`]. On `true` a new spec
    /// took effect and the caller must refresh its copy.
    pub fn registered(&self, engine: &InProcess, model: &str, hint: Option<&str>) -> bool {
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

    /// Call when the last worker leaves. Forget the decision and try to remove any
    /// standing label from the spec. Return whether a new spec took effect.
    pub fn unserved(&self, engine: &InProcess, model: &str) -> bool {
        let mut decided = self.decided.lock();
        match decided.remove(model) {
            Some(was) if was.stands => self.put_in_force(engine, &decided, None).1,
            _ => false,
        }
    }

    /// Does `hint` name the policy placing `model`'s single requests? Return `false`
    /// for an unknown preset or if the spec binds no single request for this model.
    ///
    /// For a `supplied` spec, compare the preset with the placing profile's name alone.
    /// For settings, match the standing preset or, absent one, the settings' policy
    /// `own`. A standing label normally gives the model a profile named for the preset
    /// and model. `own` needs no such name check. If no binding can name the ID alone,
    /// the main profile already places that model under `own`.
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

    /// Return whether the labels stand and whether a spec took effect. Both are false
    /// if the host produces no spec or the apply fails. An unchanged digest preserves
    /// stage state. A table built between `before_apply` and rollback can read the
    /// host's data under the proposed document and keep it until the next build,
    /// even after a refused apply.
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

/// Match the classic registry's spelling rules. Lowercase the label and accept the
/// preset name with all underscores present or all omitted.
fn policy_named(hint: &str) -> Option<&'static str> {
    let hint = hint.to_lowercase();
    PRESETS
        .into_iter()
        .find(|name| hint == *name || hint == name.replace('_', ""))
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/policy_labels/tests.rs"]
mod tests;
