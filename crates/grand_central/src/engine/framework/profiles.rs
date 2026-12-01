//! The engine's profiles, as the engine answers for them. It keeps their
//! list in the document's order: a binding and an alone place name a profile
//! by its position there, and so does a trace made under one.

use std::sync::Arc;

use super::{slot, Binding, Engine, Marks, Needs, Plan, Profile, PHASES};

impl Engine {
    /// The document's profiles, in its order: a profile's place here is its
    /// position.
    pub fn profiles(&self) -> &[Arc<Profile>] {
        &self.profiles
    }

    /// The profiles' names, in the document's order: a name's place here is
    /// its profile's position.
    #[cfg(feature = "in-process")]
    pub(crate) fn profile_names(&self) -> impl Iterator<Item = &str> {
        self.profiles.iter().map(|profile| profile.name.as_str())
    }

    /// The profile at `at` of the document, where `binding` names it for
    /// one of its sides: as its profile, as its decode profile, or as the
    /// encode profile of its plan. `None` for a profile the binding does
    /// not name, and for a position past the list.
    pub(crate) fn profile_under(&self, binding: &Binding, at: u16) -> Option<&Profile> {
        let bound = at == binding.profile
            || binding.decode_profile == Some(at)
            || matches!(binding.plan, Plan::Epd { encode } if encode == at);
        self.profiles
            .get(usize::from(at))
            .filter(|_| bound)
            .map(Arc::as_ref)
    }

    /// Lets a request of the binding at `at`, in the spec's order, name
    /// the profile that decides it. The validator calls it for a binding
    /// that says `override: allowed`.
    ///
    /// Such a request reads what the profile it names reads, and the
    /// binding states none of it. So from here on the engine answers for
    /// the binding with every profile's needs and marks: for a model and a
    /// phase ([`Self::reads_for`]), for a phase
    /// ([`Self::needs_for_phase`]) and as rows ([`Self::needs_rows`]). A
    /// binding could not name every profile, so the answer may say more
    /// than a request reads: a host then feeds more, and misses nothing.
    ///
    /// The index is the validator's own: one the engine does not hold is a
    /// bug, and a debug build refuses it.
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

    /// Whether a binding of the document lets a request name the profile
    /// that decides it ([`Self::allow_override`]): the build's mark, one
    /// read. Under a document where none does, a name is ignored whichever
    /// binding takes its request, and the call that takes a name looks no
    /// binding up for it.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn names_any(&self) -> bool {
        self.names_any
    }

    /// Whether a request of the binding at `at`, in the spec's order, may
    /// name the profile that decides it ([`Self::allow_override`]). The
    /// binding's own word: it stands where no profile is one the binding
    /// could take.
    #[cfg(feature = "in-process")]
    pub(crate) fn lets_name(&self, at: u32) -> bool {
        let entry = self.bindings.get(at as usize);
        entry.is_some_and(|entry| entry.override_allowed)
    }

    /// The needs of every profile of the document, and their marks: what a
    /// request that names its profile may read ([`Self::allow_override`]).
    pub(super) fn every_profile(&self) -> (Needs, Marks) {
        let needs = self.profile_needs.iter();
        let marks = self.marks.iter();
        (
            needs.fold(Needs::default(), |all, &own| all.or(own)),
            marks.fold(Marks::default(), |all, own| Marks(all.0 | own.0)),
        )
    }

    /// `reads` with every profile's ([`Self::every_profile`]): the answer
    /// for a binding that lets a request name its profile. No decision
    /// of a document without such a binding comes here.
    #[cold]
    pub(super) fn with_every_profile(&self, (needs, marks): (Needs, Marks)) -> (Needs, Marks) {
        let (every, all) = self.every_profile();
        (needs.or(every), Marks(marks.0 | all.0))
    }
}
