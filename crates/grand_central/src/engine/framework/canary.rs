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
//! **By tenants, by a header.** A canary may name its requests in the
//! place of a share ([`CanaryBy`]): the tenants whose requests it decides,
//! or a header a request carries. Nothing is drawn then. A request is the
//! canary's by what it states, the same at every decision of it.
//!
//! **Beside a shadow.** A binding may name both. Its shadow is asked beside
//! the requests the binding's own profile decides, and a request the
//! canary decides asks none: a shadow's kinds are an answer against one
//! live profile. A host's own road holds that rule where it draws.
//!
//! **Beside a request match.** Under a document that matches by a fact of
//! the request, several bindings take a model's requests, and a host knows
//! no binding ahead of a request. The canary is then read off the binding
//! the engine's own lookup finds: where a request's draw is asked
//! ([`Engine::drawn_by_request`]) and where it is decided
//! ([`Engine::decide_by_request`]). A canary decides for its own binding
//! alone.
//!
//! **What this build decides.** A canary of a binding of one profile whose
//! canary profile decides over what a decision of the binding's own
//! profile is handed ([`Engine::decides_a_share`]). The validator refuses
//! every other, by the canary's path.

use super::{
    placed_by, slot, Engine, HeadPlaces, HeaderAsked, Marks, Plan, ShadowRows, Tenant, CANARIES,
    PHASES,
};
#[cfg(feature = "in-process")]
use super::{Drawn, Scratch};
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

/// What a decision's entry reads of its binding's canary, as the form of
/// the entries' body ([`Engine::decide_as`]): nothing here, and the
/// binding's own profile decides.
pub(super) const OWN: u8 = 0;
/// The canary's profile decides: the entry's caller found that the canary
/// takes the request ([`Engine::decide_by_canary`]).
pub(super) const TAKEN: u8 = 1;
/// The canary is asked of the request where the decision finds its
/// binding, and decides the request it takes
/// ([`Engine::decide_by_request`]).
#[cfg(feature = "in-process")]
pub(super) const ASKED: u8 = 2;

/// The requests a canary decides, by the one form its document writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CanaryBy {
    /// A share of the binding's requests, in a hundred (`percent`).
    Share(u8),
    /// The requests of the tenants listed (`tenants`).
    Tenants(Box<[Tenant]>),
    /// The requests that carry a header (`header`).
    Header(HeaderAsked),
}

/// A binding's canary as the engine holds it: the profile, the requests it
/// decides, and what the build derived for its decisions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Canary {
    /// The canary profile's position.
    pub(super) profile: u16,
    /// The requests of the binding it decides.
    by: CanaryBy,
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
    pub(super) fn at(&self) -> usize {
        usize::from(self.profile)
    }

    /// Whether the canary decides the request of `facts`.
    ///
    /// By a share: the first value of the canary's stream, in a hundred,
    /// stands under the share. The stream is the canary's own, opened by a
    /// name no stage answers by ([`Draw::for_stage`]): under the session
    /// key's fingerprint where the request carries a key, and under the
    /// request's seed where it carries none. The share is so one of the
    /// binding's keys, and of its requests that carry none.
    ///
    /// By tenants: the request states one of the tenants listed. A request
    /// that states no tenant is the binding's own profile's. By a header:
    /// the request carries the header, with one of the values where the
    /// canary names any, as a binding's `match.header` reads it.
    #[inline]
    pub(crate) fn takes(&self, facts: &RequestFacts<'_>) -> bool {
        match &self.by {
            CanaryBy::Share(percent) => {
                let key = facts.session_key.hash;
                let opened = if key == 0 { facts.seed } else { key };
                Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(*percent)
            }
            CanaryBy::Tenants(tenants) => tenants.iter().any(|tenant| tenant.is(facts.tenant)),
            CanaryBy::Header(header) => header.carried_by(facts),
        }
    }
}

impl Engine {
    /// Makes the profile at `profile` the canary of the binding at `at`,
    /// both in the spec's order: it decides the requests of the binding
    /// that `share` names ([`Canary::takes`]). The validator calls it for a
    /// binding of one profile whose document names a canary, behind the
    /// marks it sets ([`Self::places_by_key`]). A host that builds its
    /// bindings itself has no door to a canary yet.
    ///
    /// The canary profile decides over what a decision of the binding's
    /// own profile is handed, so it is taken where that is what it would
    /// be handed live. It reads the affinity rows named for the binding's
    /// own profile, or no affinity column, as the binding's shadow would
    /// ([`ShadowRows`]). A pool keeps one ruling of its warming rows and
    /// one record of sent prefixes, the binding's own profile's, and the
    /// canary reads those. A canary profile that shows its rows to a
    /// plugin is named no row. Where a stage of it reads the column, it
    /// is handed the column whole: beside a profile that is named rows it
    /// would read rows of its own. Over the column it rules its warming
    /// rows by its own numbers, as it does as a binding's own profile.
    /// The record of sent prefixes it reads there as the pool keeps it:
    /// one that reads the record by another source than the binding's
    /// own profile would read another column ([`ShadowRows::Apart`]).
    ///
    /// Under a document that matches by a fact of the request, a request
    /// is named its holders by the word of its binding's own profile
    /// ([`Self::names_holders`]). A canary profile that reads who holds
    /// a prompt would decide over no column behind an own profile that
    /// reads none, so it is refused there as one that reads rows of its
    /// own.
    ///
    /// Where rows are named, both profiles hold a naming to one test and
    /// both stand under the key's mark or neither does, as a shadow inside
    /// a lent placement map ([`Self::shadow_held_alike`]). And it reads a
    /// hash ring only by the place the binding's own profile states on
    /// it, as a shadow reads a lent ring ([`Self::unlent`]): a binding
    /// whose own profile reads no ring states no place. The needs of its
    /// stages join the needs of the binding's place ([`Self::needs_for`]),
    /// and so does a request's headers where the canary asks one.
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
        share: CanaryBy,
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
        let mut as_shadow = binding.clone();
        as_shadow.shadow = Some(profile);
        let rows = ShadowRows::of(&as_shadow, &self.named_by, &self.profile_needs, || true);
        let by = |at: usize| self.named_by.get(at);
        let named = by(live).is_some_and(|by| by.cap != 0);
        let held = by(live)
            .zip(by(second))
            .is_some_and(|(own, by)| own.held.same_test(by.held));
        let alike = held && marks(live).keyed() == marks(second).keyed();
        // A request of a document that matches by a fact of the request is
        // named its holders by its binding's own profile's word.
        let holders = |at: usize| {
            let needs = self.profile_needs.get(at);
            needs.is_some_and(|needs| needs.affinity)
        };
        let unheld = self.matches_requests() && holders(second) && !holders(live);
        let unnamed = match rows {
            ShadowRows::Unnamed => true,
            ShadowRows::Same if !unheld && (!named || alike) => false,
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
        let mut needs = self.profile_needs.get(second).copied().unwrap_or_default();
        needs.headers |= matches!(share, CanaryBy::Header(_));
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
                by: share,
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
    pub(crate) fn canary_at(&self, at: u32) -> Option<&Canary> {
        self.bindings.get(at as usize)?.canary.as_ref()
    }

    /// `needs` with the needs of the profile of `canary`, a binding's: a
    /// decision of the binding's place may be that profile's. A canary by
    /// a header reads the request's headers too. One test under a binding
    /// that names none.
    #[inline]
    pub(super) fn with_canary_needs(&self, canary: Option<&Canary>, needs: Needs) -> Needs {
        let Some(canary) = canary else {
            return needs;
        };
        let own = self.profile_needs.get(canary.at());
        let mut needs = own.map_or(needs, |own| needs.or(*own));
        needs.headers |= matches!(canary.by, CanaryBy::Header(_));
        needs
    }

    /// What a decision of a binding's place reads ([`Self::reads_for`]),
    /// with the reads of the profile of `canary`, the binding's: its
    /// needs ([`Self::with_canary_needs`]), its word that it shows its
    /// rows to a plugin, and its word of a stage that may refuse by a
    /// report of leases. A decision of the place may be that profile's.
    /// So a host that writes its rows for one profile of a place writes
    /// them for each, and a host that applies its gateways' reports late
    /// applies them first for every request of the binding, whichever
    /// profile decides it. One test under a binding that names none.
    #[inline]
    pub(super) fn with_canary_reads(
        &self,
        canary: Option<&Canary>,
        (needs, marks): (Needs, Marks),
    ) -> (Needs, Marks) {
        let Some(canary) = canary else {
            return (needs, marks);
        };
        let own = self.marks.get(canary.at()).copied().unwrap_or_default();
        let needs = self.with_canary_needs(Some(canary), needs);
        (needs, marks.with_scope_of(own).with_reports_of(own))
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
    ///
    /// In line in each caller: the decision under no veto and the one
    /// behind a written veto each hold their own.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn decide_by_canary(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, TAKEN>(facts, pool, candidates, cx, scratch)
    }

    /// [`Self::drawn_for`] for a request whose binding's canary is asked
    /// by the request ([`Self::decide_by_request`]). The draw it names is
    /// the binding's own profile's, so a request the canary of its binding
    /// takes is no draw: its host writes every record and asks
    /// [`Self::decide_by_request`]. The canary is read off the binding
    /// this lookup finds, and asked last.
    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        self.drawn_as::<true>(facts, pool, rows)
    }

    /// [`Self::decide`] for a request whose host knows no binding of it
    /// ahead: under a document that matches by a fact of the request, a
    /// model's requests are taken by several bindings, and one of them
    /// names a canary ([`Self::SECOND_BY_REQUEST`]). The decision finds the
    /// request's binding, as [`Self::decide`] does, and asks that
    /// binding's canary there ([`Canary::takes`]): a request the canary
    /// takes is decided as [`Self::decide_by_canary`] decides it, and
    /// every other as [`Self::decide`] does, a request of a binding that
    /// names no canary among them. The canary is read off the binding the
    /// decision's own lookup finds: no walk beside it names the binding.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, ASKED>(facts, pool, candidates, cx, scratch)
    }
}
