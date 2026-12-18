//! Sample after the decision without changing the answer or taking a second turn
//! of the pool. See [`InProcess::explained`] for what counts and how to find a record.
//!
//! Each thread counts independently, like each controller decider. A change of spec
//! number or generation resets the count, including when alternating between engines.
//! A named profile shares the active spec's number. Specs without sampling skip the
//! counter entirely.

use std::{cell::Cell, time::Instant};

use super::{with_shadow::Beside, InProcess, Loaded, PoolMembers};
use crate::engine::{
    decision::Decision,
    decision_engine::{AlonePick, DecideOutcome, Request, RequestMaker},
    explain::{shadow::Shadowed, DecisionRecord, SampleCount},
    framework::Engine,
    records,
    view::Phase,
};

thread_local! {
    static COUNT: Cell<SampleCount> = const { Cell::new(SampleCount::NEW) };
}

/// A place passes `None` because it already represents a pick. Check the lookup id
/// before advancing the count, even when the request itself was never built.
fn nth(own: Loaded<'_, '_>, id: &[u8], decision: Option<&Decision>) -> bool {
    if id.is_empty() {
        return false;
    }
    let document = own.document;
    let (number, engine) = (document.thread_keeps_under, document.spec.engine());
    COUNT.with(|kept| {
        let mut count = kept.get();
        let nth = match decision {
            Some(decision) => count.keeps(number, engine, decision),
            None => count.steps(number, engine),
        };
        kept.set(count);
        nth
    })
}

fn found_by<'m>(maker: &'m impl RequestMaker, own_id: &'m [u8]) -> &'m [u8] {
    if own_id.is_empty() {
        maker.explain_id()
    } else {
        own_id
    }
}

/// Defer extracting the shadow from [`Beside`] so calls with sampling disabled
/// skip that work.
#[inline(always)]
pub(super) fn whole(
    own: Loaded<'_, '_>,
    maker: &impl RequestMaker,
    request: &Request<'_>,
    at: Instant,
    written: Option<&(DecideOutcome, bool)>,
    beside: Option<Beside>,
) {
    if own.document.samples {
        made_and_counted(own, maker, request, at, written, beside);
    }
}

#[cold]
#[inline(never)]
fn made_and_counted(
    own: Loaded<'_, '_>,
    maker: &impl RequestMaker,
    request: &Request<'_>,
    at: Instant,
    written: Option<&(DecideOutcome, bool)>,
    beside: Option<Beside>,
) {
    let facts = &request.facts;
    let id = found_by(maker, request.id);
    let binding = |engine: &Engine| engine.binding_position_of(facts, facts.phase);
    let shadow = beside.and_then(Beside::shadow);
    counted(own, id, binding, at, written, shadow);
}

/// Ask the maker for the id only when sampling is enabled. It may have to build
/// the request to supply it.
#[inline(always)]
pub(super) fn noted(
    own: Loaded<'_, '_>,
    maker: &impl RequestMaker,
    at: Instant,
    written: Option<&(DecideOutcome, bool)>,
    binding_at: Option<usize>,
) {
    if own.document.samples {
        asked_and_counted(own, maker, at, written, binding_at);
    }
}

#[cold]
#[inline(never)]
fn asked_and_counted(
    own: Loaded<'_, '_>,
    maker: &impl RequestMaker,
    at: Instant,
    written: Option<&(DecideOutcome, bool)>,
    binding_at: Option<usize>,
) {
    let id = found_by(maker, maker.request_id(&own.document.spec));
    let binding = |engine: &Engine| {
        binding_at
            .and_then(|at| u32::try_from(at).ok())
            .or_else(|| engine.binding_position(maker.model(), Phase::Single))
    };
    counted(own, id, binding, at, written, None);
}

/// Resolve the decision's binding only for a record we keep.
#[cold]
#[inline(never)]
fn counted(
    own: Loaded<'_, '_>,
    id: &[u8],
    binding: impl FnOnce(&Engine) -> Option<u32>,
    at: Instant,
    written: Option<&(DecideOutcome, bool)>,
    shadow: Option<Shadowed>,
) {
    let Some((decided, _)) = written else { return };
    if nth(own, id, Some(&decided.decision)) {
        let document = own.document;
        let binding = binding(document.spec.engine());
        document.keep_sample(id, binding, at, &decided.decision, shadow);
    }
}

/// Call only when sampling is enabled and neither stages nor send counts need
/// a lease notification. Use the same worker id and rank as a noted pick.
/// Read the clock only if the worker and its id can be recorded.
#[cold]
#[inline(never)]
pub(super) fn place(
    own: Loaded<'_, '_>,
    maker: &impl RequestMaker,
    pick: AlonePick,
    members: &PoolMembers,
    clock: impl FnOnce() -> Instant,
    binding_at: Option<usize>,
) {
    let document = own.document;
    let id = found_by(maker, maker.request_id(&document.spec));
    if !nth(own, id, None) {
        return;
    }
    let position = pick.place as usize;
    let records = members.records(&document.spec, &own.clock);
    let worker = members.workers().get(position);
    if let Some((worker, &named)) = worker.zip(records.ids().get(position)) {
        let decision = pick.decision(named, records::worker_rank(worker.as_ref()));
        let engine = document.spec.engine();
        let binding = binding_at
            .and_then(|at| u32::try_from(at).ok())
            .or_else(|| engine.binding_position(maker.model(), Phase::Single));
        document.keep_sample(id, binding, clock(), &decision, None);
    }
}

impl InProcess {
    /// The newest record for `request_id` in the current spec's 1,024-entry ring.
    /// Applying a new spec starts an empty ring. Resolve [`DecisionRecord::names`]
    /// with the recording spec's engine.
    ///
    /// With `explain.sample`, each thread keeps every Nth identifiable pick or shed.
    /// For an empty request id, use `explain_id` or, if unset, the header named by
    /// `explain_id_header`. An empty result neither advances the count nor gets saved.
    /// Each eligible decision after an unsendable target counts separately.
    ///
    /// Samples include single decisions with their binding's shadow and a pair's first
    /// decision. They omit pair shadows, later decodes and encodes decided with items.
    /// A lone pick keeps its drawn trace with one target and no survivors counted.
    #[must_use]
    pub fn explained(&self, request_id: &[u8]) -> Option<DecisionRecord> {
        self.in_force().kept_sample(request_id)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/sample/tests.rs"]
mod tests;
