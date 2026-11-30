//! A binding's canary: a second profile that decides a share of the
//! binding's requests.
//!
//! A shadow profile decides beside the live one and its answer is only
//! counted. A canary's answer serves the request: its decision is a live
//! decision, made under the canary's profile in the place of the
//! binding's own ([`Engine::decide_by_canary`]). The binding's sessions
//! rule, its pins and its word for a pool the overload veto empties stand
//! for both profiles.
//!
//! **The draw.** A request is the canary's by one value of a stream of the
//! canary's own ([`Canary::takes`]), read under the session key's
//! fingerprint where the request carries a key and under the request's
//! seed where it carries none. So every request of a key falls on one
//! side while the share stands, on every host that fingerprints the key,
//! and a raised share only moves keys to the canary. A decision's trace
//! keeps its seed and the position of the profile it was made under, so a
//! decision replays.
//!
//! **Beside a shadow.** A binding may name both. Its shadow is asked beside
//! the requests the binding's own profile decides, and a request the
//! canary decides asks none: a shadow's kinds are an answer against one
//! live profile. A host's own road holds that rule where it draws.
//!
//! **What this build decides.** A canary of a binding of one profile whose
//! canary profile decides over what a decision of the binding's own
//! profile is handed ([`Engine::decides_a_share`]). The validator refuses
//! every other, by the canary's path.

#[cfg(feature = "in-process")]
use super::Scratch;
use super::{placed_by, slot, Engine, HeadPlaces, Plan, ShadowRows, CANARIES, PHASES};
#[cfg(feature = "in-process")]
use crate::engine::{
    decision::Decision,
    view::{Candidate, Constraints, PoolFacts},
};
use crate::{
    document::spec::{Assignment, Needs},
    engine::view::RequestFacts,
    Draw,
};

/// A binding's canary as the engine holds it: the profile, its share, and
/// what the build derived for its decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Canary {
    /// The canary profile's position.
    pub(super) profile: u16,
    /// The share of the binding's requests it decides, in a hundred.
    percent: u8,
    /// The assignment that places a request the canary decides
    /// ([`placed_by`]): the binding's rule as the canary's picker reads it.
    pub(super) placing: Assignment,
    /// Whether the canary profile reads no affinity column: it decides
    /// less the rows named for the binding's own profile
    /// ([`ShadowRows::Unnamed`]), which would turn its pick to a draw.
    pub(super) unnamed: bool,
}

impl Canary {
    /// The canary profile's place among the engine's profiles.
    pub(super) fn at(self) -> usize {
        usize::from(self.profile)
    }

    /// Whether the canary decides the request of `facts`: the first value
    /// of the canary's stream, in a hundred, stands under the share. The
    /// stream is the canary's own, opened by a name no stage answers by
    /// ([`Draw::for_stage`]): under the session key's fingerprint where
    /// the request carries a key, and under the request's seed where it
    /// carries none. The share is so one of the binding's keys, and of its
    /// requests that carry none.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine over worker lists draws")
    )]
    pub(crate) fn takes(self, facts: &RequestFacts<'_>) -> bool {
        let key = facts.session_key.hash;
        let opened = if key == 0 { facts.seed } else { key };
        Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(self.percent)
    }
}

impl Engine {
    /// Makes the profile at `profile` the canary of the binding at `at`,
    /// both in the spec's order: it decides `percent` in a hundred of the
    /// binding's requests ([`Canary::takes`]). The validator calls it for
    /// a binding of one profile whose document names a canary by a share,
    /// behind the marks it sets ([`Self::places_by_key`]). A host that
    /// builds its bindings itself has no door to a canary yet.
    ///
    /// The canary profile decides over what a decision of the binding's
    /// own profile is handed, so it is taken where that is what it would
    /// be handed live. It shows its rows to no plugin. It reads the
    /// affinity rows named for the binding's own profile, or no affinity
    /// column, as the binding's shadow would ([`ShadowRows`]). A pool
    /// keeps one ruling of its warming rows and one record of sent
    /// prefixes, the binding's own profile's, and the canary reads those.
    /// Where rows are named, both profiles hold a naming to one test and
    /// both stand under the key's mark or neither does, as a shadow inside
    /// a lent placement map ([`Self::shadow_held_alike`]). And it reads a
    /// hash ring only by the place the binding's own profile states on
    /// it, as a shadow reads a lent ring ([`Self::unlent`]): a binding
    /// whose own profile reads no ring states no place. The needs of its
    /// stages join the needs of the binding's place ([`Self::needs_for`]).
    ///
    /// # Errors
    ///
    /// What this build does not decide, as the validator prints it behind
    /// the canary's path and ahead of "is not in this build". The engine
    /// is left as it was.
    pub(crate) fn decides_a_share(
        &mut self,
        at: usize,
        profile: u16,
        percent: u8,
    ) -> Result<(), &'static str> {
        let entry = self.bindings.get(at);
        debug_assert!(
            entry.is_some_and(|entry| entry.binding.plan == Plan::Single),
            "binding {at} is not a built binding of one profile"
        );
        let Some(binding) = entry.map(|entry| &entry.binding) else {
            return Ok(());
        };
        let (live, second) = (usize::from(binding.profile), usize::from(profile));
        let marks = |at: usize| self.marks.get(at).copied().unwrap_or_default();
        if marks(second).scoped() {
            return Err("a canary profile that shows its rows to a plugin");
        }
        let mut as_shadow = binding.clone();
        as_shadow.shadow = Some(profile);
        let rows = ShadowRows::of(&as_shadow, &self.named_by, &self.profile_needs, || true);
        let by = |at: usize| self.named_by.get(at);
        let named = by(live).is_some_and(|by| by.cap != 0);
        let held = by(live)
            .zip(by(second))
            .is_some_and(|(own, by)| own.held.same_test(by.held));
        let alike = held && marks(live).keyed() == marks(second).keyed();
        let unnamed = match rows {
            ShadowRows::Unnamed => true,
            ShadowRows::Same if !named || alike => false,
            _ => return Err("a canary profile that reads affinity rows of its own"),
        };
        let reads = |at: usize| self.profile_needs.get(at).is_some_and(|needs| needs.ring);
        let heads = |at: usize| {
            self.head_places
                .get(at)
                .filter(|own| **own != HeadPlaces::Unread)
        };
        let cut = matches!((heads(second), heads(live)), (Some(own), Some(live)) if own != live);
        if reads(second) && (!reads(live) || cut || marks(second).ring_apart(marks(live))) {
            return Err("a canary profile that reads a hash ring by a place of its own");
        }
        let declared = binding
            .sessions
            .map_or(Assignment::Delegate, |rule| rule.assignment);
        let placing = placed_by(declared, marks(second).by_assignment());
        let covered = PHASES.map(|phase| binding.covers(phase));
        let needs = self.profile_needs.get(second).copied().unwrap_or_default();
        for (phase, _) in PHASES
            .into_iter()
            .zip(covered)
            .filter(|(_, covers)| *covers)
        {
            let fed = &mut self.phase_needs[slot(phase)];
            *fed = fed.or(needs);
        }
        if let Some(entry) = self.bindings.get_mut(at) {
            entry.canary = Some(Canary {
                profile,
                percent,
                placing,
                unnamed,
            });
            self.seat_flags |= CANARIES;
        }
        Ok(())
    }

    /// The canary of the binding at `at`, in the spec's order: `None`
    /// where the binding names none. A host reads it where it reads the
    /// binding's shadow word ([`Self::shadow_at`]), by the one lookup of
    /// the binding.
    pub(crate) fn canary_at(&self, at: u32) -> Option<Canary> {
        self.bindings.get(at as usize)?.canary
    }

    /// `needs` with the needs of the profile of `canary`, a binding's: a
    /// decision of the binding's place may be that profile's. One test
    /// under a binding that names none.
    #[inline]
    pub(super) fn with_canary_needs(&self, canary: Option<Canary>, needs: Needs) -> Needs {
        let own = canary.and_then(|canary| self.profile_needs.get(canary.at()));
        own.map_or(needs, |own| needs.or(*own))
    }

    /// [`Self::decide`] for a request its binding's canary decides
    /// ([`Canary::takes`]): the same whole decision, under the canary's
    /// profile and the assignment that places by it, in the place of the
    /// binding's own profile. The binding's sessions rule, its pins and
    /// its word for a pool the overload veto empties are read as
    /// [`Self::decide`] reads them, and the decision's trace names the
    /// canary profile's position. A canary profile that reads no affinity
    /// column decides less the rows named for the binding's own. Under a
    /// binding that names no canary it is [`Self::decide`].
    ///
    /// The decision is a live one: its host issues its lease, and the
    /// lease's words are told as every lease's are, to every stage of the
    /// document that takes them, whichever profile decided.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_by_canary(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, true>(facts, pool, candidates, cx, scratch)
    }
}
