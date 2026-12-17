//! Bindings, alone places and traces identify profiles by position in the spec.

use std::sync::Arc;

use super::{slot, Binding, Engine, Marks, Needs, Plan, Profile, PHASES};

impl Engine {
    /// Profiles in spec order.
    pub fn profiles(&self) -> &[Arc<Profile>] {
        &self.profiles
    }

    /// Names in the same order as [`Self::profiles`].
    #[cfg(feature = "in-process")]
    pub(crate) fn profile_names(&self) -> impl Iterator<Item = &str> {
        self.profiles.iter().map(|profile| profile.name.as_str())
    }

    /// The binding's own, decode and EPD encode positions qualify. Under a single binding any
    /// position does: a canary, or a request under `override: allowed`, may pick another profile.
    /// Returns `None` for any other position or an out-of-range index.
    pub(crate) fn profile_under(&self, binding: &Binding, at: u16) -> Option<&Profile> {
        let bound = at == binding.profile
            || binding.decode_profile == Some(at)
            || matches!(binding.plan, Plan::Epd { encode } if encode == at)
            || binding.plan == Plan::Single;
        self.profiles
            .get(usize::from(at))
            .filter(|_| bound)
            .map(Arc::as_ref)
    }

    /// The validator must pass the spec index of a built binding with `override: allowed`.
    /// The request can choose a profile whose reads the binding does not specify.
    /// Include every profile's needs and marks in [`Self::reads_for`] and every profile's
    /// needs in [`Self::needs_for_phase`] and [`Self::needs_rows`] for the phases covered.
    /// This may overstate what the host must supply because some profiles may be ineligible.
    pub(crate) fn allow_override(&mut self, at: usize) {
        let (every, _) = self.every_profile();
        let entry = self.bindings.get_mut(at);
        debug_assert!(entry.is_some(), "binding {at} is not built");
        let Some(entry) = entry else { return };
        entry.override_allowed = true;
        for phase in PHASES {
            if entry.binding.covers(phase) {
                let needs = &mut self.phase_needs[slot(phase)];
                *needs = needs.or(every);
            }
        }
        #[cfg(feature = "in-process")]
        {
            self.names_any = true;
        }
    }

    /// If no binding allows overrides, ignore the name without a binding lookup for it.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn names_any(&self) -> bool {
        self.names_any
    }

    /// The binding at spec index `at` can allow overrides even if no profile qualifies.
    #[cfg(feature = "in-process")]
    pub(crate) fn lets_name(&self, at: u32) -> bool {
        let entry = self.bindings.get(at as usize);
        entry.is_some_and(|entry| entry.override_allowed)
    }

    pub(super) fn every_profile(&self) -> (Needs, Marks) {
        let needs = self.profile_needs.iter();
        let marks = self.marks.iter();
        (
            needs.fold(Needs::default(), |all, &own| all.or(own)),
            marks.fold(Marks::default(), |all, own| Marks(all.0 | own.0)),
        )
    }

    /// Called only when a binding allows overrides ([`Self::allow_override`]).
    #[cold]
    pub(super) fn with_every_profile(&self, (needs, marks): (Needs, Marks)) -> (Needs, Marks) {
        let (every, all) = self.every_profile();
        (needs.or(every), Marks(marks.0 | all.0))
    }
}
