//! Hosts count decisions by profile label. Build the labels once at startup and
//! on each apply so a placement needs only an indexed read.

use super::Loaded;
use crate::{
    document::{
        spec::{AppliedSpec, PRESETS},
        RoutingSettings,
    },
    engine::view::Phase,
    names::{intern_profile, ProfileCollapses},
};

/// Labels in profile order. For a name of the form `preset:model` (split at the first
/// colon, nonempty model ID), use the preset's own string if the engine routes that
/// model's single requests to this profile. Exact and pattern bindings both count,
/// including in supplied specs. This avoids interning a name per model.
///
/// The label applies to every request the profile places, even for other models.
/// Custom profile names are interned in a bounded table and collapse to `other` past the cap.
pub(super) fn of(spec: &AppliedSpec, collapses: &mut ProfileCollapses) -> Box<[&'static str]> {
    let engine = spec.engine();
    let labels = engine.profile_names().enumerate().map(|(at, name)| {
        let named = RoutingSettings::label_policy(name);
        let policy = named.and_then(|(policy, model)| {
            let preset = PRESETS.into_iter().find(|preset| *preset == policy)?;
            let (placed, _) = engine.profile_for(model, Phase::Single)?;
            (usize::from(placed) == at).then_some(preset)
        });
        policy.unwrap_or_else(|| intern_profile(name, at, collapses))
    });
    labels.collect()
}

impl Loaded<'_, '_> {
    /// Read the placement's label under the document that decided the request.
    /// A profile position from a pick or trace has meaning only within that document.
    /// Save the label before the call ends. A missing position yields the empty label,
    /// as for decisions made before profile selection. See [`of`].
    #[must_use]
    pub(crate) fn label_at(self, position: u16) -> &'static str {
        self.document.label_at(position)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/labels/tests.rs"]
mod tests;
