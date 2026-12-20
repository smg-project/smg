use super::Loaded;
use crate::{
    document::{
        spec::{AppliedSpec, PRESETS},
        RoutingSettings,
    },
    engine::view::Phase,
    names::{intern_profile, ProfileCollapses},
};

/// A `preset:model` name whose model's single requests place here takes the preset's label, for
/// every request the profile places; custom names collapse to `other` past the cap or length limit.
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
    /// A profile position has meaning only within the document that decided the request, so save
    /// the label before the call ends; a missing position yields the empty label.
    #[must_use]
    pub(crate) fn label_at(self, position: u16) -> &'static str {
        self.document.label_at(position)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/labels/tests.rs"]
mod tests;
