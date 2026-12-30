//! Holds a request to the workers whose rows carry every label its binding lists under `labels`;
//! where none carries them and [`names_the_shed`] holds, it is shed under [`BINDING_LABELS`].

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
    static MEET: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
}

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

#[cold]
#[inline(never)]
fn names_the_shed(request: &Request<'_>, members: &PoolMembers) -> bool {
    let cx = &request.constraints;
    let held_to_none = cx.places.is_some_and(<[u32]>::is_empty);
    let declined = cx.subset_hint.is_some()
        || (!cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()));
    !(held_to_none || declined || members.workers.is_empty())
}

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
    /// `None` where no one labelled binding places every request of the model at the phase; nought
    /// means the labels leave such a request no worker of `list`.
    #[must_use]
    pub fn labelled_count(&self, model: &str, phase: Phase, list: LentList<'_>) -> Option<usize> {
        let document = self.in_force();
        let own = self.under(&document);
        let spec = &own.document.spec;
        let mask = spec.engine().labels_for(model, phase)?;
        let records = own.members_of(list).records(spec, &own.clock);
        Some(records.carrying(mask).len())
    }

    /// Whether a binding of the document in force that a request of `model` at `phase` can take
    /// states a plan with a side for it.
    #[must_use]
    pub fn plan_places(&self, model: &str, phase: Phase) -> bool {
        let document = self.in_force();
        let own = self.under(&document);
        own.document.spec.engine().plan_places(model, phase)
    }
}
