//! [`Loaded`] keeps a decision and its list reads under the same policy document.

#[cfg(feature = "controller")]
use std::sync::atomic::Ordering;
use std::{ops::Deref, sync::Arc};

use smg_worker::identity::basic::Worker;

use super::{
    document::InForce,
    lists::{LentList, ListCell},
    request::PlaceRequest,
    InProcess, PoolMembers,
};
#[cfg(feature = "controller")]
use crate::engine::{decision_engine::RequestMaker, view::Phase};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        framework::admission::Admitted,
        view::{FixedFacts, WorkerId},
    },
    store::GatewayId,
};

/// Read [`InProcess::in_force`] once on entry and pass this value throughout the decision.
/// Read document state only through [`Self::document`], since the engine may already hold
/// another document. Dereference for state that outlives a document, such as the clock,
/// lease counter and prompt records.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loaded<'e, 'd> {
    /// A request guard can keep this reference past the decision.
    pub(crate) object: &'e InProcess,
    pub(in crate::engine) document: &'d InForce,
    /// The room the request's ticket was granted, where it was.
    pub(super) reserved: Option<u64>,
}

impl Deref for Loaded<'_, '_> {
    type Target = InProcess;

    #[inline(always)]
    fn deref(&self) -> &InProcess {
        self.object
    }
}

impl<'d> Loaded<'_, 'd> {
    #[inline(always)]
    pub(super) fn for_request(self, request: &PlaceRequest<'_>) -> Self {
        self.for_ticket(request.ticket.map(|ticket| ticket.id), GatewayId::LOCAL)
    }

    #[inline(always)]
    pub(crate) fn for_ticket(self, id: Option<u64>, gateway: GatewayId) -> Self {
        Self {
            reserved: id.and_then(|id| self.tickets.reserved_room(id, gateway)),
            ..self
        }
    }

    #[inline(always)]
    pub(super) fn with_reserved(self, room: u64) -> Self {
        Self {
            reserved: Some(room),
            ..self
        }
    }

    pub(super) fn reserved(self, room: u64) -> bool {
        self.reserved == Some(room)
    }

    /// Tells `word` the admissions that keep the bookings of the leases of `generation`: this
    /// document's own, read of it alone, or another's while it lives ([`InProcess::admitted_of`]).
    pub(crate) fn booked_under(self, generation: u64, word: impl FnOnce(&Admitted)) {
        let document = self.document;
        if generation == document.spec.generation() {
            if let Some(admitted) = document.spec.engine().admitted() {
                word(admitted);
            }
        } else if let Some(admitted) = self.object.admitted_of(generation) {
            word(&admitted);
        }
    }

    /// Only if a send count credits the remainder should the controller keep the pick's
    /// first-target overlap in the lease record for dispatch.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn credits_a_remainder(self) -> bool {
        self.document.spec.engine().credits_a_remainder()
    }

    /// After a lease event ends a booking, wake ticket orders if this document owes
    /// a wakeup, as the in-process host does ([`InProcess::wake_owed`]).
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn wake_owed_orders(self) {
        self.object.wake_owed(self.document);
    }

    /// Check a document kept with published state before reporting an event that must
    /// use the current document. This tests the applied number without reading the cell.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn still_in_force(self) -> bool {
        self.object.applied.load(Ordering::Acquire) == self.document.applied
    }

    /// Use the deciding front's spec for a frame, including after [`Self::naming`].
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn deciding_spec(self) -> &'d AppliedSpec {
        &self.document.spec
    }

    /// Select the deciding document for a frame as [`InProcess::place_overriding`] does.
    /// The model and phase alone cannot select a binding if the first match depends
    /// on request facts. When the spec allows overrides and matches requests, use
    /// `maker` to resolve such a binding.
    ///
    /// Ignore the name unless the request's binding says `override: allowed`. If that
    /// binding cannot take the name, [`InForce::named`] fails. Return `None` to decline
    /// the request.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn naming(
        self,
        maker: &impl RequestMaker,
        phase: Phase,
        name: &[u8],
    ) -> Option<Self> {
        let document = self.document;
        let engine = document.spec.engine();
        let binding = match engine.binding_position(maker.model(), phase) {
            None if engine.names_any() && engine.matches_requests() => {
                engine.binding_position_of(&maker.make(&document.spec).facts, phase)
            }
            found => found,
        };
        let Some(binding) = binding else {
            return Some(self);
        };
        let named = document.named(binding, name).ok()?;
        let named = named.and_then(|(named, _)| named);
        Some(named.map_or(self, |named| Self {
            document: named,
            ..self
        }))
    }
}

impl Loaded<'_, '_> {
    /// The list's cell retains one value per document number, even across engines.
    /// The first takes one read and comparison. Later entries need a walk from the head.
    /// On a miss for the same document, one caller fills while the others wait.
    /// A fill reads each registration without a host callback, defaulting absent facts.
    /// Upkeep may fill ahead of requests ([`InProcess::set_lists`]), else the first request pays.
    ///
    /// # Panics
    ///
    /// A fill panics in every build if the supplied fact count differs from the worker count.
    /// It installs no value, so another mismatched fill fails again and a corrected one can
    /// succeed. Hits skip the facts check. The decision entry catches the panic as a fault.
    /// Upkeep catches and counts it ([`InProcess::upkeep_faults`]).
    #[inline]
    pub(crate) fn members_of<'a>(self, lent: LentList<'a>) -> &'a PoolMembers {
        let number = self.document.applied;
        let members = match lent.cell.first_under(number) {
            Some(members) => members,
            None => self.found_or_made(lent.workers, lent.cell, lent.facts, number),
        };
        debug_assert!(
            Arc::ptr_eq(members.workers(), lent.workers),
            "a cell is lent with the list it stands beside"
        );
        members
    }

    /// Probe only the first entry without filling. An empty cell or a different
    /// document at the head yields `None`, even if this document appears later.
    /// Use [`Self::members_of`] for a full lookup.
    #[inline]
    pub(crate) fn members_kept<'a>(self, lent: LentList<'a>) -> Option<&'a PoolMembers> {
        lent.cell.first_under(self.document.applied)
    }

    /// Pass the list in parts so the caller need not copy it on a first-entry hit.
    #[cold]
    #[inline(never)]
    fn found_or_made<'a>(
        self,
        workers: &'a Arc<[Arc<dyn Worker>]>,
        cell: &'a ListCell,
        facts: Option<&'a [FixedFacts]>,
        number: u64,
    ) -> &'a PoolMembers {
        let lent = LentList {
            workers,
            cell,
            facts,
        };
        let spec = &self.document.spec;
        cell.found_or_made(number, self.document.thread_keeps_under, workers, || {
            self.object.made_of(spec, lent)
        })
    }
}

impl InProcess {
    fn made_of(&self, spec: &AppliedSpec, lent: LentList<'_>) -> PoolMembers {
        assert!(
            lent.facts
                .is_none_or(|facts| facts.len() == lent.workers.len()),
            "a list is lent with one fact a worker, or with none"
        );
        // The ID contract spans all lists. Debug builds can check only this one at fill time.
        // Release builds use the supplied IDs as given.
        debug_assert!(
            lent.facts.is_none_or(ids_stand),
            "a list's facts state an id for every worker or for none, and no id twice"
        );
        debug_assert!(
            lent.cell
                .summary()
                .is_none_or(|summary| summary.len() == lent.workers.len()),
            "a list's summary must match its worker count"
        );
        // `pool_members_with_fixed_facts` must ask once per worker in list order.
        let mut stated = lent.facts.unwrap_or_default().iter();
        let facts_of = |_: &Arc<dyn Worker>| stated.next().copied().unwrap_or_default();
        let mut members = self.pool_members_with_fixed_facts(spec, lent.workers, facts_of);
        if let (Some(records), Some(summary)) = (members.records.get_mut(), lent.cell.summary()) {
            records.set_summary(summary);
        }
        members
    }

    /// Like [`Loaded::members_of`] for a request maker estimating uncached tokens with only
    /// the spec generation. [`AppliedSpec::held_under`] is zero if no engine holds it in force,
    /// so no list value exists for that generation.
    pub(super) fn members_under<'a>(
        &self,
        spec: &AppliedSpec,
        lent: LentList<'a>,
    ) -> Option<&'a PoolMembers> {
        let number = spec.held_under();
        if number == 0 {
            return None;
        }
        let make = || self.made_of(spec, lent);
        Some(
            lent.cell
                .found_or_made(number, spec.held_base(), lent.workers, make),
        )
    }
}

/// Zero means no ID. A per-list check cannot detect a host that supplies IDs for
/// only some lists, contrary to [`FixedFacts::id`].
fn ids_stand(facts: &[FixedFacts]) -> bool {
    let stated = |fact: &FixedFacts| fact.id.filter(|id| *id != WorkerId(0));
    let mut ids: Vec<WorkerId> = facts.iter().filter_map(stated).collect();
    let count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    ids.len() == count && (count == 0 || count == facts.len())
}

impl InProcess {
    /// For reads outside a decision, such as upkeep. An apply between this call and a
    /// decision can change the document. Inside a decision use [`Loaded::members_of`]
    /// under the decision's document, including the controller's world document.
    #[inline]
    pub(crate) fn members_of<'a>(&self, lent: LentList<'a>) -> &'a PoolMembers {
        let document = self.in_force();
        self.under(&document).members_of(lent)
    }
}
