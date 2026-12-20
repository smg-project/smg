//! Holds a request to the workers whose rows carry every label its binding lists under `labels`
//! ([`Engine::hold_to_labels`]).
//!
//! [`decide`] holds each such request ahead of every way its decision can run (the signals' road,
//! a canary's and a shadow's decision, the keyed entry, the draws, the holders' lookup, the
//! demands' door), so all of them stay among those workers ([`Constraints::places`]). One place is
//! decided ahead of the making of a request the engine's own call states (`single::labelled`): the
//! place of a binding that asks nothing but its labels, under one of the crate's pickers that pick
//! among a part of a list.
//!
//! Where none of the workers the request may take carries the labels, it is shed with no endpoint
//! under [`BINDING_LABELS`], the labels' name where they took the last worker of a request the
//! decision would place ([`names_the_shed`]). It goes to no later binding: a binding's labels
//! choose no request.
//!
//! [`Engine::hold_to_labels`]: crate::engine::Engine::hold_to_labels

use std::{cell::Cell, sync::Arc, time::Instant};

use smg_worker::load::state::LoadSnapshot;

use super::{
    lists::LentList, made::Made, signals, single, single::Stepped, with_shadow::Beside, InProcess,
    Loaded, PoolMembers,
};
use crate::engine::{
    decision::{Decision, ShedReason, BINDING_LABELS},
    decision_engine::{Request, RequestMaker},
    view::{Constraints, Phase},
};

thread_local! {
    /// This thread's list for the meet of a labelled binding's places and the places its host
    /// holds the request to, taken for one decision and put back. A request that states a demand
    /// takes the door's own list beside this one, inside the same decision.
    static MEET: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
}

/// One made single request's decision under a document a binding of which holds its workers to
/// labels:
/// a request whose binding lists none is decided as made; one its host holds to no place is held
/// to the list's cut, with no copy; one its host holds to places is decided as a copy held to the
/// meet of the two. The binding is found by the request
/// ([`Engine::labels_lent`](crate::engine::Engine::labels_lent)); only a request whose model a
/// labelled binding can take, or whose profile reads a signal under such a document
/// ([`PoolMembers::asks_ahead`]), pays that lookup. Where the engine holds a table of its
/// bindings, the decision is lent the binding found
/// ([`Engine::lend_binding`](crate::engine::Engine::lend_binding),
/// [`Engine::lend_on`](crate::engine::Engine::lend_on)); a keyed read, a draw that claims, the
/// placement map's test and a decision over a copy naming the holders' rows run their own lookup.
/// Out of line, behind the signals' road's first test ([`signals::decide`]).
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a made single request takes, the word its shadow said and the road's word of a step"
)]
pub(super) fn decide<'a, S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    stepped: S,
) -> Decision {
    let spec = &own.document.spec;
    let (mask, at) = spec.engine().labels_lent(&request.facts);
    if mask == 0 {
        // No labels: decided as made, under the binding found here if the lookup was spared.
        return match at {
            Some(at) => lent(
                own, request, at, members, maker, late, loads, now, said, stepped,
            ),
            None => behind(
                own, request, members, maker, late, loads, now, said, stepped,
            ),
        };
    }
    let records = members.records(spec, &own.clock);
    let Some(stated) = request.constraints.places else {
        let cut = records.carrying(mask);
        if cut.is_empty() && names_the_shed(request, members) {
            return single::shed(own, request, ShedReason::NoEndpoints, BINDING_LABELS);
        }
        request.constraints.places = Some(cut);
        let decision = match at {
            Some(at) => lent(
                own, request, at, members, maker, late, loads, now, said, stepped,
            ),
            None => behind(
                own, request, members, maker, late, loads, now, said, stepped,
            ),
        };
        request.constraints.places = None;
        return decision;
    };
    let mut meet = MEET.take();
    let places = records.carrying_among(mask, Some(stated), &mut meet);
    // The labels left the request no worker, and the shed is theirs to name. Any other request
    // they leave no place is decided as it stands.
    let decision = if places.is_empty() && names_the_shed(request, members) {
        single::shed(own, request, ShedReason::NoEndpoints, BINDING_LABELS)
    } else {
        let mut held = Request {
            constraints: Constraints {
                places: Some(places),
                ..request.constraints
            },
            ..*request
        };
        let decision = match at {
            Some(at) => lent(
                own, &mut held, at, members, maker, late, loads, now, said, stepped,
            ),
            None => behind(
                own, &mut held, members, maker, late, loads, now, said, stepped,
            ),
        };
        signals::hand_back(request, &held);
        decision
    };
    MEET.set(meet);
    decision
}

/// Whether the labels name the shed of a request they leave no place ([`BINDING_LABELS`]): they
/// took the last worker of a request the decision would place. Three requests are not theirs, and
/// each reads what a request of any other binding reads: a request its host already holds to no
/// place; one over a list of no worker which no stage emptied ([`single::over_none`]); one the
/// decision declines ahead of its rows, with a subset hint or wires its list does not hold
/// ([`single::decide`]'s two tests).
/// Cold: asked of such a request only.
#[cold]
#[inline(never)]
fn names_the_shed(request: &Request<'_>, members: &PoolMembers) -> bool {
    let cx = &request.constraints;
    let held_to_none = cx.places.is_some_and(<[u32]>::is_empty);
    let declined = cx.subset_hint.is_some()
        || (!cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()));
    !(held_to_none || declined || members.workers.is_empty())
}

/// [`behind`] with the request's binding at `at` lent to its decision, as the calling thread's
/// word over this request's facts ([`Engine::lend_binding`](crate::engine::Engine::lend_binding));
/// the same request goes to the decision, so its facts stand as long as the word, which ends
/// with the decision.
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision behind the road takes, the place of the request's binding and the road's word of a step"
)]
fn lent<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    at: usize,
    members: &PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    stepped: S,
) -> Decision {
    let _lending = own.document.spec.engine().lend_binding(&request.facts, at);
    behind(
        own, request, members, maker, late, loads, now, said, stepped,
    )
}

/// The decision behind the labels' road: with the list's signal cells where its profile reads a
/// named signal ([`with_cells`]), else over its snapshot ([`Loaded::decide_with_loads`]).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a made single request takes, the word its shadow said and the road's word of a step"
)]
fn behind<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    stepped: S,
) -> Decision {
    let spec = &own.document.spec;
    let (model, phase) = (request.facts.model, request.facts.phase);
    if own.document.signals && members.reads_signal(spec, model, phase) {
        return with_cells(
            own, request, members, maker, late, loads, now, said, stepped,
        );
    }
    own.decide_with_loads(request, members, maker, late, loads, now, said, stepped)
}

/// [`behind`] for a request whose profile reads a named signal: the copy that carries its list's
/// signal cells, and its decision ([`signals::lend`]). Out of line:
/// a request that reads no signal runs none of it.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a made single request takes, the word its shadow said and the road's word of a step"
)]
fn with_cells<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    stepped: S,
) -> Decision {
    signals::lend(
        own, request, members, maker, late, loads, now, said, stepped,
    )
}

impl InProcess {
    /// How many workers of `list` the labels leave a request of `model` at `phase`: those that
    /// carry every label of the binding that takes the model's every request there
    /// ([`Engine::binding`](crate::engine::Engine::binding)).
    ///
    /// `None` where no one count holds for every request of the model at the phase, and the host
    /// weighs the list as it did: the document holds no binding to labels (one read of a flag);
    /// the binding that takes every request lists none; no one binding takes them (its first asks a
    /// fact of the request, or none matches the model at this phase); or the binding has the
    /// `single` plan and the phase is `prefill`, `decode` or `encode`.
    ///
    /// The count is the length of the list's own cut for the binding's labels, made once a list
    /// under the document in force at the call; no worker or its health is read. Nought means every
    /// such request is shed under `binding-labels`.
    ///
    /// # Panics
    ///
    /// A list lent with facts of another count than its workers is an error of the program,
    /// refused where the list's value is made, as a pick refuses it ([`Self::pick`]).
    #[must_use]
    pub fn labelled_count(&self, model: &str, phase: Phase, list: LentList<'_>) -> Option<usize> {
        let document = self.in_force();
        let own = self.under(&document);
        let spec = &own.document.spec;
        let mask = spec.engine().labels_for(model, phase)?;
        let records = own.members_of(list).records(spec, &own.clock);
        Some(records.carrying(mask).len())
    }

    /// Whether the document in force places the request a host's route makes of `model` at
    /// `phase`: true where a binding that such a request can take states a plan with a side for
    /// it (single plan for a single request; `pd-pair` and `epd` for a pair's prefill and decode;
    /// `epd` for an encode request). A route none of whose requests a binding places would decline
    /// each one.
    ///
    /// At a pair's phase it answers for a side of a pair, at the encode's for an encode request;
    /// a lone request of such a phase, which a plan of one profile decides, is another call's
    /// ([`SpecHandle::place_for`](crate::engine::SpecHandle::place_for)).
    ///
    /// False where no binding names the model for the phase. Asked ahead of a request's facts:
    /// where they choose among the model's bindings, true where any has the side. Under a document
    /// that states a request field, a model whose first binding has no side for the request costs
    /// a walk of the bindings behind it; otherwise one load of the thread's document and one
    /// binding lookup, nothing allocated.
    #[must_use]
    pub fn plan_places(&self, model: &str, phase: Phase) -> bool {
        let document = self.in_force();
        let own = self.under(&document);
        own.document.spec.engine().plan_places(model, phase)
    }
}
