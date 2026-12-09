//! What a host answers a refusal of the spec in force with: the `refusal`
//! block of the place that refused ([`RefusalBlock`]), and the blocks of
//! one document by its bindings ([`Refusals`]).
//!
//! Two places of an admission refuse a request, each by its own block: a
//! rate limit, and the scheduler. A block is prepared once, where its
//! document is applied: its status is the place's own where it states
//! none, and its headers are parsed into the forms that an HTTP server's
//! map of headers takes. A refusal hands its host a shared handle to that
//! block, in the cell the request lends
//! ([`PlaceRequest::refusal_block_kept`]): no header is copied there and
//! nothing is allocated.
//!
//! A rate limit's refusal names the amount that had no room, and no
//! limit: the block is found by that amount. So the limits in `enforce`
//! of one admission that state one amount answer alike, which the
//! validator holds, and the first of them answers.
//!
//! The step that refuses names the block, by what it holds of its
//! admission. The limits' step holds the place of the request's binding
//! ([`told_at`]), or the facts that found it ([`told_by`]). The
//! scheduler's step holds its admission's name ([`told_scheduler`]).
//!
//! No other answer writes in the cell, and none clears it, as the cell of
//! a refusal's amount is left ([`PlaceRequest::refusal_amount_kept`]): a
//! host lends each call a cell that holds none, and reads it beside the
//! refusal that a block answers. So a request that is placed pays nothing
//! for the cell.
//!
//! A controller's answer carries no block and names no binding: no step
//! of the host's own engine refused that request. The call that asked
//! names the block off the host's own document, where the request finds
//! its binding as a decision of the host's own engine finds it
//! ([`told_asked`]). The validator holds the bindings that a controller's
//! estimate tells apart to one answer, so the binding that the host finds
//! answers as the controller's does. Where its controller gives no
//! answer, the host holds the request on a ticket of its own, or sheds it
//! at the admission's cap: those are the host's own answers, and each
//! names the scheduler's block as its own step does.

use std::{cell::Cell, sync::Arc};

use http::{HeaderName, HeaderValue, StatusCode};

#[cfg(feature = "follower")]
use super::made::Made;
use super::{loaded::Loaded, request::PlaceRequest};
use crate::{
    document::spec::{Admission, AdmissionMode, AdmissionRateLimit, PolicySpec, RefusalSpec},
    engine::{decision::LimitAmount, framework::limits::AMOUNTS, view::RequestFacts},
};

/// What a host answers a request with where a place of the spec in force
/// refuses it: the status and the headers of that place's `refusal` block.
/// The status is the place's own where the block states none: 429 for a
/// rate limit, and 503 for a scheduler. The retry hint is no part of it:
/// the refusal itself states that.
///
/// A host reads it off the request ([`PlaceRequest::refusal_block`]). The
/// value is a shared handle: a copy of it copies no header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefusalBlock(Arc<Stated>);

/// A block as its document's start prepared it.
#[derive(Debug, PartialEq, Eq)]
struct Stated {
    status: StatusCode,
    headers: Box<[(HeaderName, HeaderValue)]>,
}

impl RefusalBlock {
    /// The block `stated` prepares at a place whose own status is
    /// `unstated`. The validator held the status to a client's or a
    /// server's error and each header to a name and a text that a map of
    /// headers takes. A block it never saw keeps what it holds of them: a
    /// status that is neither error reads as the place's own, and a header
    /// that parses as none is left out.
    fn of(stated: &RefusalSpec, unstated: u16) -> Self {
        let errors = RefusalSpec::LEAST_STATUS..=RefusalSpec::MOST_STATUS;
        let status = stated.status.filter(|status| errors.contains(status));
        let status = StatusCode::from_u16(status.unwrap_or(unstated));
        let status = status.unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
        let headers = stated.headers.iter().filter_map(|(name, text)| {
            let name = HeaderName::from_bytes(name.as_bytes()).ok()?;
            Some((name, HeaderValue::from_str(text).ok()?))
        });
        Self(Arc::new(Stated {
            status,
            headers: headers.collect(),
        }))
    }

    /// The status of the answer.
    #[must_use]
    pub fn status(&self) -> StatusCode {
        self.0.status
    }

    /// The headers that the block adds to the answer, in the order of
    /// their names. Each is in the form a map of headers takes: a host
    /// that inserts a copy of it copies no byte of it.
    #[must_use]
    pub fn headers(&self) -> &[(HeaderName, HeaderValue)] {
        &self.0.headers
    }
}

/// The amounts that one rate limit can refuse with, a bit an amount in
/// the order a refusal names them ([`AMOUNTS`]).
#[derive(Clone, Copy, Debug)]
struct Amounts(u8);

impl Amounts {
    /// Every amount that `limit` states.
    fn of(limit: &AdmissionRateLimit) -> Self {
        let stated = limit.amounts().into_iter().enumerate();
        let bits = stated.filter(|(_, (_, amount))| amount.is_some());
        Self(bits.fold(0, |bits, (at, _)| bits | 1 << at))
    }

    fn holds(self, amount: LimitAmount) -> bool {
        let at = AMOUNTS.iter().position(|known| *known == amount);
        at.is_some_and(|at| self.0 & 1 << at != 0)
    }
}

/// The blocks of one admission.
#[derive(Debug)]
struct OfAdmission {
    /// The block of each rate limit in `enforce`, beside the amounts it
    /// can refuse with, in the document's order. A limit in `count-only`
    /// refuses nobody, and is left out.
    limits: Box<[(Amounts, RefusalBlock)]>,
    /// The scheduler's block.
    scheduler: RefusalBlock,
}

/// The `refusal` blocks of one document, by the place of a binding in it:
/// the blocks of the admission that the binding names. Made once, where
/// the document is applied ([`Self::of`]).
#[derive(Debug)]
pub(crate) struct Refusals {
    /// `None` where the binding names no admission.
    by_binding: Box<[Option<Arc<OfAdmission>>]>,
    /// The blocks of each admission that a binding names, by its name:
    /// the scheduler's step knows the admission it holds a request for by
    /// that.
    by_name: Box<[(Box<str>, Arc<OfAdmission>)]>,
    /// The answer of a rate limit that writes no block. It answers too
    /// where a refusal's binding names no admission, and where its amount
    /// names no limit in `enforce` of that admission.
    limit: RefusalBlock,
    /// The same of a scheduler.
    scheduler: RefusalBlock,
    /// Whether a place of the document writes a block. Under a document
    /// that writes none every refusal is answered by its kind's own, and
    /// no binding is looked up for it.
    written: bool,
}

impl Default for Refusals {
    /// The blocks of no document: the answer of each kind of place that
    /// writes no block.
    fn default() -> Self {
        let unwritten = RefusalSpec::default();
        Self {
            by_binding: Box::default(),
            by_name: Box::default(),
            limit: RefusalBlock::of(&unwritten, RefusalSpec::RATE_LIMIT_STATUS),
            scheduler: RefusalBlock::of(&unwritten, RefusalSpec::SCHEDULER_STATUS),
            written: false,
        }
    }
}

impl Refusals {
    /// The blocks of `spec`, each prepared here: the bindings that name
    /// one admission share its blocks, and a place that writes no block
    /// shares the one answer of its kind.
    pub(crate) fn of(spec: &PolicySpec) -> Self {
        let unwritten = RefusalSpec::default();
        let Self {
            limit, scheduler, ..
        } = Self::default();
        let written = Cell::new(false);
        let prepared = |stated: &RefusalSpec, unstated, shared: &RefusalBlock| {
            if *stated == unwritten {
                shared.clone()
            } else {
                written.set(true);
                RefusalBlock::of(stated, unstated)
            }
        };
        let of_admission = |admission: &Admission| {
            let stated = admission.rate_limits.iter();
            let enforced = stated.filter(|stated| stated.mode == AdmissionMode::Enforce);
            let limits = enforced.map(|stated| {
                let own = RefusalSpec::RATE_LIMIT_STATUS;
                (Amounts::of(stated), prepared(&stated.refusal, own, &limit))
            });
            let limits = limits.collect();
            let stated = admission.scheduler.as_ref().map(|stated| &stated.refusal);
            let own = RefusalSpec::SCHEDULER_STATUS;
            let held = stated.map(|stated| prepared(stated, own, &scheduler));
            Arc::new(OfAdmission {
                limits,
                scheduler: held.unwrap_or_else(|| scheduler.clone()),
            })
        };
        let mut made: Vec<(&str, Arc<OfAdmission>)> = Vec::new();
        let by_binding = spec.bindings.iter().map(|binding| {
            let name = binding.admission.as_ref()?;
            if let Some((_, known)) = made.iter().find(|(known, _)| known == name) {
                return Some(Arc::clone(known));
            }
            let blocks = of_admission(spec.admissions.get(name)?);
            made.push((name, Arc::clone(&blocks)));
            Some(blocks)
        });
        let by_binding = by_binding.collect();
        let by_name = made.into_iter().map(|(name, blocks)| (name.into(), blocks));
        Self {
            by_binding,
            by_name: by_name.collect(),
            limit,
            scheduler,
            written: written.get(),
        }
    }

    /// The blocks of the admission that the binding at `binding` names.
    fn at(&self, binding: Option<u32>) -> Option<&OfAdmission> {
        let named = self.by_binding.get(usize::try_from(binding?).ok()?)?;
        named.as_deref()
    }

    /// The scheduler's block of the admission `name`: the kind's own
    /// where no binding of the document names such an admission. Under a
    /// document that writes no block no name is compared.
    fn of_named(&self, name: &str) -> RefusalBlock {
        if !self.written {
            return self.scheduler.clone();
        }
        let found = self.by_name.iter().find(|(known, _)| **known == *name);
        found.map_or_else(
            || self.scheduler.clone(),
            |(_, blocks)| blocks.scheduler.clone(),
        )
    }

    /// The block that answers a rate limit's refusal which names
    /// `amount`, for a request of the binding at `binding`: the block of
    /// the first limit that can refuse with the amount. A refusal that
    /// names none reads the limits' one block, where they all answer by
    /// one.
    fn of_limit(&self, binding: Option<u32>, amount: Option<LimitAmount>) -> RefusalBlock {
        let limits = self.at(binding).map_or(&[][..], |blocks| &blocks.limits);
        let found = match amount {
            Some(amount) => limits.iter().find(|(amounts, _)| amounts.holds(amount)),
            None => {
                let first = limits.first();
                first.filter(|(_, first)| limits.iter().all(|(_, block)| block == first))
            }
        };
        found.map_or_else(|| self.limit.clone(), |(_, block)| block.clone())
    }

    /// The block that answers a scheduler's refusal of a request of the
    /// binding at `binding`: a full queue's, and that of a wait that ran
    /// out. The call that asks a controller reads it so: its controller's
    /// answer names no admission.
    #[cfg(feature = "follower")]
    fn of_scheduler(&self, binding: Option<u32>) -> RefusalBlock {
        let blocks = self.at(binding);
        blocks.map_or_else(|| self.scheduler.clone(), |blocks| blocks.scheduler.clone())
    }
}

/// Writes the scheduler's block of the admission `admission` in the cell
/// that `request` lends: the step that holds a made request, or finds
/// its queue full, knows the admission by its name, so the block costs
/// no lookup of a binding. A request that lends no cell pays one test of
/// that, in line.
#[inline(always)]
pub(super) fn told_scheduler(own: Loaded<'_, '_>, request: &PlaceRequest<'_>, admission: &str) {
    if request.refusal_block_kept.is_some() {
        scheduler_written_in(own, request, admission);
    }
}

/// [`told_scheduler`] for a request that lends a cell.
#[cold]
#[inline(never)]
fn scheduler_written_in(own: Loaded<'_, '_>, request: &PlaceRequest<'_>, admission: &str) {
    if let Some(kept) = request.refusal_block_kept {
        kept.set(Some(own.document.spec.refusals().of_named(admission)));
    }
}

/// Writes in the cell that `request` lends the block that answers a rate
/// limit's refusal of it which names `amount`
/// ([`PlaceRequest::refusal_block_kept`]), under the document `own`
/// reads: the block of the admission that the request's binding names
/// there, by the `facts` that found that binding. A limits' step that
/// refuses a request ahead of its making holds them. A request that lends
/// no cell pays one test of that, in line.
#[inline(always)]
pub(super) fn told_by(
    own: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    facts: &RequestFacts<'_>,
    amount: Option<LimitAmount>,
) {
    if request.refusal_block_kept.is_some() {
        told_by_lent(own, request, facts, amount);
    }
}

/// [`told_by`] for a request that lends a cell. Under a document that
/// writes no block the binding is not looked up: the kind's own answers.
#[cold]
#[inline(never)]
fn told_by_lent(
    own: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    facts: &RequestFacts<'_>,
    amount: Option<LimitAmount>,
) {
    let spec = &own.document.spec;
    let written = spec.refusals().written;
    let binding = written.then(|| spec.engine().binding_position_of(facts, facts.phase));
    written_in(own, request, binding.flatten(), amount);
}

/// [`told_by`] for a request whose binding stands at `binding` of the
/// document: the limits' step that refuses a made request found the
/// admission's limits by that place, and the block costs no lookup.
#[inline(always)]
pub(super) fn told_at(
    own: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    binding: u32,
    amount: Option<LimitAmount>,
) {
    if request.refusal_block_kept.is_some() {
        written_in(own, request, Some(binding), amount);
    }
}

/// Writes the block that answers a rate limit's refusal which names
/// `amount`, of a request of the binding at `binding`, in the cell that
/// `request` lends. It allocates nothing and copies no header: the
/// block's handle is counted once more.
#[cold]
#[inline(never)]
fn written_in(
    own: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    binding: Option<u32>,
    amount: Option<LimitAmount>,
) {
    if let Some(kept) = request.refusal_block_kept {
        kept.set(Some(own.document.spec.refusals().of_limit(binding, amount)));
    }
}

/// The place of the spec that a controller's answer refused a request at,
/// as that answer says it.
#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug)]
pub(super) enum Asked {
    /// A rate limit, with the amount that the controller's shed names. A
    /// shed of a controller older than the amount's word names none.
    Limit(Option<LimitAmount>),
    /// The scheduler: a full queue's shed, or a ticket that the request
    /// keeps, whose wait may run out.
    Scheduler,
}

/// Writes in the cell that `request` lends the block that answers a
/// controller's refusal of it at `place`
/// ([`PlaceRequest::refusal_block_kept`]), under the document `own` reads,
/// the host's own: the block of the admission that the request's binding
/// names there. The controller's answer carries no block and names no
/// binding, so the call that asked says it, and the request finds its
/// binding by its whole prompt, as the number that it names its worker
/// by is found. A request that lends no cell pays one test of that, in
/// line.
#[cfg(feature = "follower")]
#[inline(always)]
pub(super) fn told_asked(own: Loaded<'_, '_>, request: &PlaceRequest<'_>, place: Asked) {
    if request.refusal_block_kept.is_some() {
        told_asked_lent(own, request, place);
    }
}

/// [`told_asked`] for a request that lends a cell: the binding is found by
/// the facts that the request states of itself, with its whole prompt
/// counted as uncached ([`Made::taker_whole`]). Under a document that
/// writes no block it is not looked up: the kind's own answers.
///
/// The host's own estimate of the request's uncached tokens is not read.
/// The controller found its binding by an estimate of its own, and a
/// host's estimate may lie on either side of that one. The whole prompt
/// lies at or over every estimate. So it finds the controller's binding,
/// or another that the document's check holds to the same answer, or
/// none past an upper end, which that check holds to the answer of no
/// block. An estimate under a binding's lower end would find none where
/// the check holds nothing.
#[cfg(feature = "follower")]
#[cold]
#[inline(never)]
fn told_asked_lent(own: Loaded<'_, '_>, request: &PlaceRequest<'_>, place: Asked) {
    let spec = &own.document.spec;
    let refusals = spec.refusals();
    let binding = refusals.written.then(|| {
        // The band the bindings match by is the one the call decided in.
        // The call counted its cut: this copy counts none.
        let cut;
        let matched = if own.cuts_bands() && !request.band_cut {
            cut = own.cut_copy(request, false);
            &cut
        } else {
            request
        };
        Made::new(own.object, matched, &[]).taker_whole(spec)
    });
    let block = match place {
        Asked::Limit(amount) => refusals.of_limit(binding.flatten(), amount),
        Asked::Scheduler => refusals.of_scheduler(binding.flatten()),
    };
    if let Some(kept) = request.refusal_block_kept {
        kept.set(Some(block));
    }
}
