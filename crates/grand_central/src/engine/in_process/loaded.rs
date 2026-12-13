//! The engine with a policy document, for one decision ([`Loaded`]): the
//! engine object beside the value the engine holds of that document
//! ([`InForce`]).
//!
//! [`Loaded::members_of`] is a decision's read of a list its request
//! lends: the value the list's cell holds under the document's number,
//! made into the cell first where it holds none ([`ListCell`]).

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
    engine::view::{FixedFacts, WorkerId},
    store::GatewayId,
};

/// The engine as one decision reads it: the engine object, and what it
/// holds of the document the decision runs under.
///
/// An entry of the engine reads the document in force once
/// ([`InProcess::in_force`]) and hands this value to every function of
/// its decision. It reads as the engine for what outlives a document: the clock, the lease
/// counter, the record of prompts. What is one document's is read in
/// [`Self::document`], and a function of a decision reads the document
/// nowhere else: the engine may hold another by then.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loaded<'e, 'd> {
    /// The engine object, for a caller that keeps it past the decision: a
    /// request's guard holds it.
    pub(crate) object: &'e InProcess,
    /// What the engine holds of the document this decision runs under.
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
    /// These reads for `request`, with the room its ticket was granted.
    #[inline]
    pub(super) fn for_request(self, request: &PlaceRequest<'_>) -> Self {
        self.for_ticket(request.ticket.map(|ticket| ticket.id), GatewayId::LOCAL)
    }

    /// These reads for the ticket `id` of `gateway`, with the room it was granted.
    #[inline]
    pub(crate) fn for_ticket(self, id: Option<u64>, gateway: GatewayId) -> Self {
        Self {
            reserved: id.and_then(|id| self.tickets.reserved_room(id, gateway)),
            ..self
        }
    }

    /// Whether the request's ticket was granted the room numbered `room`.
    pub(super) fn reserved(self, room: u64) -> bool {
        self.reserved == Some(room)
    }

    /// Whether a count of sends of the document this decision runs under
    /// credits a send's remainder ([`Engine::credits_a_remainder`]). A
    /// controller asks it where it files a pick's lease: the record keeps
    /// what the pick states of its first target under that word alone, for
    /// the dispatch its file tells later.
    ///
    /// [`Engine::credits_a_remainder`]: crate::engine::Engine::credits_a_remainder
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn credits_a_remainder(self) -> bool {
        self.document.spec.engine().credits_a_remainder()
    }

    /// Wakes the orders of tickets where a word told under this document
    /// owes it ([`InProcess::wake_owed`]). A controller asks it behind a
    /// lease's word that ended a booking, as a host's own engine does
    /// behind the words of its own leases.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn wake_owed_orders(self) {
        self.object.wake_owed(self.document);
    }

    /// Whether the document this value holds is the one in force on its
    /// engine: one atomic load of the engine's number, compared with the
    /// document's own, and no read of the engine's cell. The test an entry
    /// makes of the document its thread kept ([`InProcess::in_force`]).
    /// A host that holds a document beside a state it published asks it,
    /// where it tells a word that goes by the document in force.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn still_in_force(self) -> bool {
        self.object.applied.load(Ordering::Acquire) == self.document.applied
    }

    /// The document this decision runs under, as it was applied: what a
    /// host that decides frames reads beside the front it asks, where that
    /// front may be one held for a profile a frame names ([`Self::naming`]).
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn deciding_spec(self) -> &'d AppliedSpec {
        &self.document.spec
    }

    /// The front that decides a request which names the profile `name`:
    /// this engine under the document this one holds for that name, or
    /// this front itself where its own document decides
    /// ([`InForce::named`]). `maker` makes the request, and `phase` is the
    /// phase its binding is found at. No one binding answers for a model
    /// whose first binding asks a fact of the request: the request's own
    /// is then found by the request `maker` makes, under a document a
    /// binding of which says the word. Under any other document the name
    /// is ignored.
    ///
    /// What a controller's decider asks for a frame that names a profile,
    /// as the placing call asks it in a host's own process
    /// ([`InProcess::place_overriding`]). `None` where the request's
    /// binding says `override: allowed` and cannot take the name: the
    /// request is declined.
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
    /// The engine's value of a lent list under the document it decides
    /// under: read from the list's cell, and made into the cell first where
    /// the cell holds none under that document.
    ///
    /// A value the cell took first costs one read and one compare of the
    /// document's number, in the caller's own code. One made behind it is
    /// found out of line by a walk that starts at the cell again: one more
    /// of both for each value up to its own.
    /// Where the cell holds none under that document, the value is
    /// made here, as [`InProcess::pool_members_with_fixed_facts`] makes it, of
    /// the facts lent with the list, each worker's at its place, and of the
    /// default where the list is lent with none. The fill reads the lent
    /// list and its facts and asks the program nothing. Where several ask
    /// at once for a value the cell does not hold, one of them makes it and
    /// the others wait for it and read the same one.
    ///
    /// A value made under another document stays in the cell beside the new
    /// one, where it stood: a cell asked under a second document, or by a
    /// second engine, holds a value for each.
    ///
    /// The fill reads each worker's registration and writes the list's
    /// records, so its cost grows with the list, once for each document the
    /// list is asked under. The engine's own task pays it ahead of the
    /// list's requests where the program handed its lists
    /// ([`InProcess::set_lists`]). Else the request that asks first
    /// pays it.
    ///
    /// # Panics
    ///
    /// Facts of another count than the list's workers are an error of the
    /// program, refused in every build where the value is made: the ask
    /// panics and the cell takes no value, so each later ask of the list
    /// lent so is refused again, and the list lent right is filled. A
    /// decision's entry catches the panic and answers a fault, and the
    /// engine's task holds it and counts it
    /// ([`InProcess::upkeep_faults`]). The check stands in the fill and
    /// costs a read nothing: a cell that holds the value is read with no
    /// look at the facts.
    #[inline]
    pub(crate) fn members_of<'a>(self, lent: LentList<'a>) -> &'a PoolMembers {
        let number = self.document.applied;
        let members = match lent.cell.first_under(number) {
            // The value the cell took first is read here, in the caller.
            Some(members) => members,
            // One made behind it is found out of line, and one the cell
            // does not hold is made there.
            None => self.found_or_made(lent.workers, lent.cell, lent.facts, number),
        };
        debug_assert!(
            Arc::ptr_eq(members.workers(), lent.workers),
            "a cell is lent with the list it stands beside"
        );
        members
    }

    /// [`Self::members_of`] where the list's cell holds this document's
    /// value as the one it took first: one read of the cell, which fills
    /// nothing and so cannot fail. `None` where the cell holds no value
    /// yet, and where this document's stands behind another's:
    /// [`Self::members_of`] answers both.
    #[inline]
    pub(crate) fn members_kept<'a>(self, lent: LentList<'a>) -> Option<&'a PoolMembers> {
        lent.cell.first_under(self.document.applied)
    }

    /// [`Self::members_of`] out of line: the value of a lent list under
    /// the document `number`, found along the cell's chain, or made where
    /// the chain holds none. Several may come here at once for one empty
    /// cell: one of them makes the value and the others wait for it. It
    /// takes the lent list's three parts: its caller writes no copy of the
    /// list for a call it does not make.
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
        cell.found_or_made(number, workers, || self.object.made_of(spec, lent))
    }
}

impl InProcess {
    /// The value of a lent list, made under the document `spec`: the
    /// fill's two checks of the facts lent with the list, then the list's
    /// records ([`Self::pool_members_with_fixed_facts`]).
    fn made_of(&self, spec: &AppliedSpec, lent: LentList<'_>) -> PoolMembers {
        assert!(
            lent.facts
                .is_none_or(|facts| facts.len() == lent.workers.len()),
            "a list is lent with one fact a worker, or with none"
        );
        // The ids a program states are one id space: asked of this list,
        // once a fill, in a build with debug assertions. A release build
        // writes the records of what the program stated.
        debug_assert!(
            lent.facts.is_none_or(ids_stand),
            "a list's facts state an id for every worker or for none, and no id twice"
        );
        // The entry asks once a worker, in the list's order.
        let mut stated = lent.facts.unwrap_or_default().iter();
        let facts_of = |_: &Arc<dyn Worker>| stated.next().copied().unwrap_or_default();
        self.pool_members_with_fixed_facts(spec, lent.workers, facts_of)
    }

    /// [`Loaded::members_of`] for a caller that holds its decision's
    /// document as the generation alone, as a request's maker does: the
    /// list's value under the number the engine holds that generation in
    /// force under ([`AppliedSpec::held_under`]), found along the cell's
    /// chain and made where the chain holds none, as a decision's own ask
    /// makes it. `None` for a generation no engine holds in force: no list
    /// has a value under it.
    ///
    /// Asked where a request's estimate of its uncached tokens is taken,
    /// and nowhere else: a decision reads its list by [`Loaded::members_of`].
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
        Some(lent.cell.found_or_made(number, lent.workers, make))
    }
}

/// Whether the ids that one list's facts state stand: one for every worker
/// of the list or for none, and no id twice. A zero states none.
/// [`FixedFacts::id`] asks the first of all a program's lists. A fill sees
/// one list, so a program that states ids on some of its lists passes it.
fn ids_stand(facts: &[FixedFacts]) -> bool {
    let stated = |fact: &FixedFacts| fact.id.filter(|id| *id != WorkerId(0));
    let mut ids: Vec<WorkerId> = facts.iter().filter_map(stated).collect();
    let count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    ids.len() == count && (count == 0 || count == facts.len())
}

impl InProcess {
    /// [`Loaded::members_of`] under the document in force at the call: for
    /// a caller that asks a list's value outside a decision of the engine,
    /// as the engine's own task does ahead of a list's requests. Such a
    /// caller reads one document here and at the decision it asks beside
    /// this call only where no document is put in force between the two. A
    /// controller's deciding thread asks the value under its world's
    /// document, which its decision runs under ([`Loaded::members_of`]).
    #[inline]
    pub(crate) fn members_of<'a>(&self, lent: LentList<'a>) -> &'a PoolMembers {
        let document = self.in_force();
        self.under(&document).members_of(lent)
    }
}
