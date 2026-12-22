//! Prepare admission refusal blocks once when applying the spec.

use std::{cell::Cell, sync::Arc};

use http::{HeaderName, HeaderValue, StatusCode};

#[cfg(feature = "controller")]
use super::place::picked;
use super::{loaded::Loaded, request::PlaceRequest};
#[cfg(feature = "controller")]
use crate::engine::decision::{Decision, ShedReason};
use crate::{
    document::spec::{
        Admission, AdmissionMode, AdmissionRateLimit, FilterSpec, PolicySpec, ProfileSpec,
        RefusalSpec,
    },
    engine::{decision::LimitAmount, framework::limits::AMOUNTS, view::RequestFacts},
};

/// Shared HTTP status and headers for a rate limit or scheduler refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefusalBlock(Arc<Stated>);

#[derive(Debug, PartialEq, Eq)]
struct Stated {
    status: StatusCode,
    headers: Box<[(HeaderName, HeaderValue)]>,
}

impl RefusalBlock {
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

    #[cfg(feature = "follower")]
    pub(crate) fn from_parts(
        status: StatusCode,
        headers: Box<[(HeaderName, HeaderValue)]>,
    ) -> Self {
        Self(Arc::new(Stated { status, headers }))
    }

    #[must_use]
    pub fn status(&self) -> StatusCode {
        self.0.status
    }

    /// Headers in name order, ready to clone into a header map without copying bytes.
    #[must_use]
    pub fn headers(&self) -> &[(HeaderName, HeaderValue)] {
        &self.0.headers
    }
}

/// One bit per amount. `AdmissionRateLimit::amounts` must follow [`AMOUNTS`] order.
#[derive(Clone, Copy, Debug)]
struct Amounts(u8);

impl Amounts {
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

#[derive(Debug)]
struct OfAdmission {
    /// In spec order. `count-only` limits cannot refuse a request.
    limits: Box<[(Amounts, RefusalBlock)]>,
    scheduler: RefusalBlock,
}

#[derive(Debug)]
pub(crate) struct Refusals {
    by_binding: Box<[Option<Arc<OfAdmission>>]>,
    by_name: Box<[(Box<str>, Arc<OfAdmission>)]>,
    by_profile: Box<[RefusalBlock]>,
    limit: RefusalBlock,
    scheduler: RefusalBlock,
    /// Without custom blocks, skip binding resolution by facts and scheduler name searches.
    written: bool,
}

fn default_overload() -> RefusalBlock {
    static DEFAULT: std::sync::OnceLock<RefusalBlock> = std::sync::OnceLock::new();
    DEFAULT
        .get_or_init(|| RefusalBlock::of(&RefusalSpec::default(), RefusalSpec::OVERLOAD_STATUS))
        .clone()
}

impl Default for Refusals {
    fn default() -> Self {
        let unwritten = RefusalSpec::default();
        Self {
            by_binding: Box::default(),
            by_name: Box::default(),
            by_profile: Box::default(),
            limit: RefusalBlock::of(&unwritten, RefusalSpec::RATE_LIMIT_STATUS),
            scheduler: RefusalBlock::of(&unwritten, RefusalSpec::SCHEDULER_STATUS),
            written: false,
        }
    }
}

impl Refusals {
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
        fn overload_of(p: &ProfileSpec) -> Option<&RefusalSpec> {
            p.filter.iter().find_map(|e| match e {
                FilterSpec::Params(s) => s
                    .overload_refusal()
                    .filter(|r| r.status.is_some() || !r.headers.is_empty()),
                _ => None,
            })
        }
        let values = spec.profiles.values();
        let by_profile = if values.clone().any(|p| overload_of(p).is_some()) {
            let def = default_overload();
            let block = |p| match overload_of(p) {
                Some(s) => RefusalBlock::of(s, RefusalSpec::OVERLOAD_STATUS),
                None => def.clone(),
            };
            values.map(block).collect()
        } else {
            Box::default()
        };
        Self {
            by_binding,
            by_name: by_name.collect(),
            by_profile,
            limit,
            scheduler,
            written: written.get(),
        }
    }

    fn of_profile(&self, profile: u16) -> RefusalBlock {
        let block = self.by_profile.get(usize::from(profile));
        block.cloned().unwrap_or_else(default_overload)
    }

    fn at(&self, binding: Option<u32>) -> Option<&OfAdmission> {
        let named = self.by_binding.get(usize::try_from(binding?).ok()?)?;
        named.as_deref()
    }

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

    /// Validation requires enforced limits in one admission to agree on status and headers for a
    /// shared amount, so the first match suffices; without an amount, a block serves only where
    /// all agree.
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

    #[cfg(feature = "controller")]
    pub(crate) fn overload_for(&self, decision: &Decision) -> Option<RefusalBlock> {
        let Decision::Shed(shed) = decision else {
            return None;
        };
        let ok = shed.reason == ShedReason::Saturated
            && picked(decision).is_err_and(|u| u.refusal().is_none());
        let block = ok.then(|| self.by_profile.get(usize::from(shed.trace.profile)))??;
        (!Arc::ptr_eq(&block.0, &default_overload().0)).then(|| block.clone())
    }
}

#[inline(always)]
pub(super) fn told_scheduler(own: Loaded<'_, '_>, request: &PlaceRequest<'_>, admission: &str) {
    if request.refusal_block_kept.is_some() {
        scheduler_written_in(own, request, admission);
    }
}

#[cold]
#[inline(never)]
fn scheduler_written_in(own: Loaded<'_, '_>, request: &PlaceRequest<'_>, admission: &str) {
    if let Some(kept) = request.refusal_block_kept {
        kept.set(Some(own.document.spec.refusals().of_named(admission)));
    }
}

/// Call before making the request, with the facts that selected its binding under `own`.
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

thread_local! {
    /// Read only after a local `Saturated` shed from `placed_under`, before any other call on this thread.
    static SHED_BLOCK: Cell<Option<RefusalBlock>> = const { Cell::new(None) };
}

#[cold]
pub(super) fn note_overload_block(own: Loaded<'_, '_>, profile: u16) {
    SHED_BLOCK.set(Some(own.document.spec.refusals().of_profile(profile)));
}

#[cold]
pub(super) fn restore_overload_block(block: Option<RefusalBlock>) {
    if block.is_some() {
        SHED_BLOCK.set(block);
    }
}

#[cold]
pub(super) fn take_overload_block() -> Option<RefusalBlock> {
    SHED_BLOCK.take()
}

#[cold]
#[inline(never)]
pub(super) fn told_overload(kept: Option<&Cell<Option<RefusalBlock>>>) {
    if let (Some(kept), Some(block)) = (kept, SHED_BLOCK.take()) {
        kept.set(Some(block));
    }
}

thread_local! {
    static ASKED_REFUSAL: Cell<Option<RefusalBlock>> = const { Cell::new(None) };
}

#[cold]
pub(super) fn note_asked_limit(own: Loaded<'_, '_>, at: u32, amount: Option<LimitAmount>) {
    let r = own.document.spec.refusals();
    let block = r.written.then(|| r.of_limit(Some(at), amount));
    ASKED_REFUSAL.set(block.filter(|b| !Arc::ptr_eq(&b.0, &r.limit.0)));
}

#[cold]
pub(super) fn note_asked_scheduler(own: Loaded<'_, '_>, admission: &str) {
    let r = own.document.spec.refusals();
    let block = r.written.then(|| r.of_named(admission));
    ASKED_REFUSAL.set(block.filter(|b| !Arc::ptr_eq(&b.0, &r.scheduler.0)));
}

#[cfg(feature = "controller")]
#[cold]
pub(crate) fn note_asked_refusal(block: RefusalBlock) {
    ASKED_REFUSAL.set(Some(block));
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(dead_code, reason = "a controller's deciding thread calls it")
)]
pub(crate) fn take_asked_refusal() -> Option<RefusalBlock> {
    ASKED_REFUSAL.take()
}
