//! A request whose binding holds its workers to labels.
//!
//! A document's binding may list label selectors under `labels`.
//! Its requests are placed among the workers whose rows
//! carry every one of them ([`Engine::hold_to_labels`]). The engine over
//! worker lists holds each such request itself, here, ahead of every way
//! its decision can run ([`decide`]). The request is decided held to the
//! places of those rows ([`Constraints::places`]). So every way its
//! decision can run stays among those workers, by the rule of a request
//! held to places. That holds for the signals' road, a canary's decision,
//! a shadow's, the keyed entry, the draws, the lookup that names a
//! prompt's holders and the demands' door.
//!
//! One place is decided ahead of a request's making, for a request the
//! engine's own call states (`single::labelled`). It is the place of a
//! binding that asks nothing but its labels, under one of the crate's own
//! pickers that pick among a part of a list.
//!
//! Where none of the workers the request may take carries the labels, the
//! request is shed with no endpoint under the engine's own name for it
//! ([`BINDING_LABELS`]). The name is the labels' where they took the last
//! worker of a request the decision would place ([`names_the_shed`]). The
//! request is handed to no later binding: a binding's labels choose no
//! request.
//!
//! No record keeps a request's places. A decision kept as a sample and an
//! explained one name the request's binding, and the binding's labels are
//! the document's.
//!
//! [`Engine::hold_to_labels`]: crate::engine::Engine::hold_to_labels

use std::{cell::Cell, sync::Arc, time::Instant};

use smg_worker::load::state::LoadSnapshot;

use super::{
    lists::LentList, made::Made, signals, single, single::Stepped, with_shadow::Beside, InProcess,
    Loaded, PoolMembers,
};
use crate::{
    document::Pairing,
    engine::{
        decision::{Decision, ShedReason, BINDING_LABELS},
        decision_engine::{Request, RequestMaker},
        framework::{EpdBindingRule, EpdView},
        view::{Constraints, HashKind, Phase},
    },
};

thread_local! {
    /// The calling thread's own list of the places a labelled binding's
    /// request is held to where its host holds it to places of its own.
    /// It is the meet of the two, taken for one decision and put back
    /// behind it. Such a request allocates nothing once the list has grown
    /// to its pool. A request that states a demand takes the door's own
    /// list beside this one, inside the same decision.
    static MEET: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
}

/// One made single request's decision under a document a binding of which
/// holds its workers to labels. It is the decision every made single
/// request takes ([`behind`]), made of the request held to the workers
/// that carry its binding's labels. A request whose binding lists none is
/// decided as it was made.
///
/// A request its host holds to no place is held where it stands: its
/// places are the list's own cut for this decision's time. It is given
/// back as it was made, so no copy of the request is made and no list is
/// written. A request its host holds to places of its own is decided as a
/// copy held to the meet of the two.
///
/// The binding is the one the request resolves to, found by the request
/// ([`Engine::labels_lent`](crate::engine::Engine::labels_lent)). A
/// request pays that lookup whose model a labelled binding can take, or
/// whose profile reads a signal under such a document
/// ([`PoolMembers::asks_ahead`]), and no other.
///
/// Under a document the engine walks it is one lookup more than the
/// decision makes itself. Where the engine holds a table of its bindings,
/// the road lends the decision the binding it found
/// ([`Engine::lend_binding`](crate::engine::Engine::lend_binding),
/// [`Engine::lend_on`](crate::engine::Engine::lend_on)), and the
/// decision's own lookup looks nothing up. The draw's question over the
/// same facts looks nothing up either. A keyed read, a draw that claims,
/// the placement map's test and the decision over a copy that names the
/// holders' rows each run their own lookup.
///
/// Out of line, behind the signals' road's first test
/// ([`signals::decide`]). A document none of whose bindings lists a label
/// and none of whose stages reads a signal pays one test for the two.
///
/// `maker` is the request's own, handed on with the request or its copy
/// and taken as a trait object by the trait's own name
/// ([`signals::Maker`]). `late` is handed on with it.
///
/// `stepped` is the road's word of a step taken inside the decision
/// ([`Stepped`]), handed on to the function that states the decision's
/// form.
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
        // Another binding's request is decided as it was made. Under a
        // document whose lookup the word spares, its decision takes the
        // binding found here.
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
        // The labels left the request no worker, and the shed is theirs
        // to name.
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
    // The labels left the request no worker, and the shed is theirs to
    // name. Any other request they leave no place is decided as it stands.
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

/// Whether the shed of a request the labels leave no place is the labels'
/// to name ([`BINDING_LABELS`]): they took the last worker of a request the
/// decision would place. Three requests are not theirs, and each reads
/// what a request of any other binding reads:
///
/// - One its host already holds to no place.
/// - One over a list of no worker, which no stage emptied
///   ([`single::over_none`]).
/// - One the decision declines ahead of its rows: it states a subset hint,
///   or wires its list does not hold ([`single::decide`], whose two tests
///   these are). A request's own word is so answered the same whatever
///   workers its list holds.
///
/// Cold and out of line: asked of a request the labels leave no place, and
/// of no other.
#[cold]
#[inline(never)]
fn names_the_shed(request: &Request<'_>, members: &PoolMembers) -> bool {
    let cx = &request.constraints;
    let held_to_none = cx.places.is_some_and(<[u32]>::is_empty);
    let declined = cx.subset_hint.is_some()
        || (!cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()));
    !(held_to_none || declined || members.workers.is_empty())
}

/// [`behind`] with the request's binding lent its decision. The binding
/// at `at` is stated as the calling thread's word over the facts of the
/// request this is handed
/// ([`Engine::lend_binding`](crate::engine::Engine::lend_binding)), and
/// the same request goes to the decision. So the facts stand where the
/// word names them for as long as it stands, and the word ends with the
/// decision.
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

/// The decision behind the labels' road, of the request as it now stands.
/// It is made with its list's signal cells in its facts where its profile
/// reads a named signal ([`with_cells`]), and else over its snapshot
/// ([`Loaded::decide_with_loads`]). What [`Loaded::decide_made`] runs for
/// a request under a document that holds no binding to labels.
///
/// It holds one test and two calls, and stands in line in each of its
/// callers.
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

/// [`behind`] for a request whose profile reads a named signal: the copy
/// that carries its list's signal cells, and its decision
/// ([`signals::lend`]). Out of line: the copy stands once for the labels'
/// roads, and a request that reads no signal runs none of it.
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
    /// How many workers of `list` the labels leave a request of `model` at
    /// `phase`. They are the workers that carry every label of the binding
    /// that takes the model's every request there
    /// ([`Engine::binding`](crate::engine::Engine::binding)). A host that
    /// weighs its lists by the workers a request may be placed on reads
    /// it, as an SMG gateway does where it draws a router family.
    ///
    /// `None` where no one count holds for every request of the model at
    /// the phase, and the host weighs the list as it did:
    ///
    /// - The document holds no binding to labels: one read of a flag.
    /// - The binding that takes the model's every request lists none.
    /// - No one binding takes them: its first asks a fact of the request,
    ///   or none matches the model at this phase.
    /// - The binding has the `single` plan and the phase is `prefill`,
    ///   `decode` or `encode`.
    ///
    /// The count is the length of the list's own cut for the binding's
    /// labels, made once a list: the cut the engine holds a request of the
    /// binding to. No worker is read here, and no worker's health, as a
    /// list's length reads none. A count of nought is a list over which
    /// every such request is shed under the labels' name,
    /// `binding-labels`.
    ///
    /// The list's value is made at its first asking, here or at a request,
    /// under the document in force at the call.
    ///
    /// # Panics
    ///
    /// A list lent with facts of another count than its workers is an
    /// error of the program, refused where the list's value is made, as a
    /// pick refuses it ([`Self::pick`]).
    #[must_use]
    pub fn labelled_count(&self, model: &str, phase: Phase, list: LentList<'_>) -> Option<usize> {
        let document = self.in_force();
        let own = self.under(&document);
        let spec = &own.document.spec;
        let mask = spec.engine().labels_for(model, phase)?;
        let records = own.members_of(list).records(spec, &own.clock);
        // A request held to no place yet is held to the list's own cut.
        Some(records.carrying(mask).len())
    }

    /// Evaluates `f` against one consistent in-force document snapshot for `model`:
    /// active pair mode, rules for each wire's first prefill model, and a
    /// label-mask resolver. Matching still uses the requested model.
    pub fn with_epd_bindings<R>(
        &self,
        document: &super::SpecHandle,
        model: &str,
        f: impl FnOnce(
            Pairing,
            &dyn Fn(&str) -> Vec<EpdBindingRule>,
            &dyn Fn(u64, LentList<'_>) -> Option<Vec<usize>>,
        ) -> R,
    ) -> R {
        let own = self.under(&document.0);
        let spec = &own.document.spec;
        let engine = spec.engine();
        let rules = |primary: &str| {
            let block_size = self
                .affinity
                .block_size(primary)
                .unwrap_or_else(|| spec.block_size());
            let view = EpdView {
                priority_header: engine.priority_header_index(spec.view_headers()),
                block_size,
                depth: u32::try_from(spec.block_hashes_read(HashKind::Token, block_size))
                    .unwrap_or(u32::MAX),
            };
            engine.epd_binding_rules(model, view)
        };
        let resolve = |mask: u64, list: LentList<'_>| {
            (mask != 0).then(|| {
                let records = own.members_of(list).records(spec, &own.clock);
                records.carrying(mask).iter().map(|&i| i as usize).collect()
            })
        };
        f(spec.pairing(), &rules, &resolve)
    }

    /// Whether the document in force places the request a host's route
    /// makes of `model` at `phase`. It does where a binding that such a
    /// request can take states a plan with a side for it. A single request
    /// is placed under the single plan, a pair's prefill and its decode
    /// under `pd-pair` and under `epd`, and an encode request under `epd`.
    /// A host that sends a model's requests down more routes than one
    /// reads it ahead of them, as an SMG gateway does where it draws a
    /// router family. A route none of whose requests a binding places
    /// would decline each one.
    ///
    /// At a pair's phase it answers for a side of a pair, and at the
    /// encode's for an encode request. A lone request of such a phase,
    /// which a plan of one profile decides, is another call's
    /// ([`SpecHandle::place_for`](crate::engine::SpecHandle::place_for)).
    ///
    /// False where no binding names the model for the phase. It is asked
    /// ahead of a request's facts: where they choose among the model's
    /// bindings, it is true where any of those bindings has the side.
    ///
    /// One load of the document the thread keeps and one lookup of a
    /// binding: no reference of the document is counted, and nothing is
    /// allocated. Under a document that states a request field, a model
    /// whose first binding has no side for the request costs a walk of
    /// the bindings behind it.
    #[must_use]
    pub fn plan_places(&self, model: &str, phase: Phase) -> bool {
        let document = self.in_force();
        let own = self.under(&document);
        own.document.spec.engine().plan_places(model, phase)
    }
}
