#[cfg(all(test, feature = "controller"))]
use std::cell::Cell;
#[cfg(feature = "controller")]
use std::sync::atomic::Ordering;
use std::{
    ops::Deref,
    sync::{Arc, OnceLock},
};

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
        framework::admission::booked::Bookings,
        view::{FixedFacts, WorkerId},
    },
    store::GatewayId,
};

/// Read [`InProcess::in_force`] once on entry and read document state only through
/// [`Self::document`], since the engine may already hold another document.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loaded<'e, 'd> {
    pub(crate) object: &'e InProcess,
    pub(in crate::engine) document: &'d InForce,
    pub(super) reserved: Option<u64>,
    #[cfg(feature = "controller")]
    pub(super) list_revision: Option<u64>,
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

    #[cfg(feature = "controller")]
    #[inline(always)]
    pub(crate) fn for_list_revision(self, list_revision: Option<u64>) -> Self {
        Self {
            list_revision,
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

    /// Runs `word` on `generation`'s booking table: own document directly, else the index
    /// ([`InProcess::bookings_of`]).
    pub(crate) fn booked_under(self, generation: u64, word: impl FnOnce(&Bookings)) {
        let document = self.document;
        if generation == document.spec.generation() {
            if let Some(admitted) = document.spec.engine().admitted().filter(|on| on.holds()) {
                word(admitted.bookings());
            }
        } else if let Some(table) = self.object.bookings_of(generation) {
            word(&table);
        }
    }

    /// Only if a send count credits the remainder should the controller keep the pick's
    /// first-target overlap in the lease record for dispatch.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn credits_a_remainder(self) -> bool {
        self.document.spec.engine().credits_a_remainder()
    }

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

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn deciding_spec(self) -> &'d AppliedSpec {
        &self.document.spec
    }

    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn naming(
        self,
        maker: &impl RequestMaker,
        phase: Phase,
        name: &[u8],
    ) -> Option<(Self, bool)> {
        let document = self.document;
        let engine = document.spec.engine();
        let binding = match engine.binding_position(maker.model(), phase) {
            None if engine.names_any() && engine.matches_requests() => {
                engine.binding_position_of(&maker.make(&document.spec).facts, phase)
            }
            found => found,
        };
        let Some(binding) = binding else {
            return Some((self, false));
        };
        let found = document.named(binding, name).ok()?;
        let accepted = found.is_some();
        let named = found.and_then(|(named, _)| named);
        let deciding = named.map_or(self, |named| Self {
            document: named,
            ..self
        });
        Some((deciding, accepted))
    }
}

impl Loaded<'_, '_> {
    /// A fill panics in every build if the fact count differs from the worker count; it installs no
    /// value, so a corrected fill can succeed.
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

    /// Off-path warm: fills the list cell and pre-converts from the standing snapshot when enabled.
    pub(crate) fn warm_members<'a>(self, lent: LentList<'a>) -> &'a PoolMembers {
        let members = self.members_of(lent);
        if self.document.spec.engine().preconvert_loads {
            self.object.preconvert_member(members);
        }
        members
    }

    /// Probes only the first entry: a different document at the head yields `None`, even if this
    /// document appears later.
    #[inline]
    pub(crate) fn members_kept<'a>(self, lent: LentList<'a>) -> Option<&'a PoolMembers> {
        lent.cell.first_under(self.document.applied)
    }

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
        let (base, obj) = (self.document.thread_keeps_under, self.object);
        let track = spec.engine().preconvert_loads.then_some(obj);
        cell.found_or_made(number, base, workers, track, |l| obj.made_of(spec, lent, l))
    }
}

impl InProcess {
    fn made_of(
        &self,
        spec: &AppliedSpec,
        lent: LentList<'_>,
        live: Option<&OnceLock<Arc<()>>>,
    ) -> PoolMembers {
        #[cfg(all(test, feature = "controller"))]
        MADE_OF_CALLS.with(|calls| calls.set(calls.get() + 1));
        assert!(
            lent.facts
                .is_none_or(|facts| facts.len() == lent.workers.len()),
            "a list is lent with one fact a worker, or with none"
        );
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
        if let Some(live) = live.filter(|_| spec.engine().admitted().is_some()) {
            members.live = OnceLock::from(Arc::clone(live.get_or_init(|| Arc::new(()))));
        }
        if let Some(records) = members.records.get_mut() {
            if let Some(summary) = lent.cell.summary() {
                records.set_summary(summary);
            } else if let Some(decode_members) = lent.cell.standalone_members() {
                records.set_decode_members(decode_members);
            }
        }
        members
    }

    /// [`AppliedSpec::held_under`] is zero if no engine holds it in force, so no list value exists
    /// for that generation.
    pub(super) fn members_under<'a>(
        &self,
        spec: &AppliedSpec,
        lent: LentList<'a>,
    ) -> Option<&'a PoolMembers> {
        let number = spec.held_under();
        if number == 0 {
            return None;
        }
        let make = |live: Option<&OnceLock<Arc<()>>>| self.made_of(spec, lent, live);
        let track = spec.engine().preconvert_loads.then_some(self);
        Some(
            lent.cell
                .found_or_made(number, spec.held_base(), lent.workers, track, make),
        )
    }
}

fn ids_stand(facts: &[FixedFacts]) -> bool {
    let stated = |fact: &FixedFacts| fact.id.filter(|id| *id != WorkerId(0));
    let mut ids: Vec<WorkerId> = facts.iter().filter_map(stated).collect();
    let count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    ids.len() == count && (count == 0 || count == facts.len())
}

impl InProcess {
    /// An apply between this call and a decision can change the document; inside a decision use
    /// [`Loaded::members_of`] under the decision's document.
    #[cfg(test)]
    #[inline]
    pub(crate) fn members_of<'a>(&self, lent: LentList<'a>) -> &'a PoolMembers {
        let document = self.in_force();
        self.under(&document).members_of(lent)
    }

    pub(super) fn warm_members<'a>(&self, lent: LentList<'a>) -> &'a PoolMembers {
        let document = self.in_force();
        self.under(&document).warm_members(lent)
    }
}

#[cfg(all(test, feature = "controller"))]
thread_local! {
    static MADE_OF_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(all(test, feature = "controller"))]
pub(crate) fn take_made_of_calls() -> usize {
    MADE_OF_CALLS.with(|calls| calls.replace(0))
}
