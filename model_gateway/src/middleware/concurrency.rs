//! Token bucket admission with optional queuing. Outer-queued request bodies stay unread until admission; per-model gates queue after body extraction.

use std::{
    cell::Cell,
    convert::Infallible,
    future::Future,
    num::NonZeroU32,
    ops::Deref,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    task::{ready, Context, Poll},
    time::Duration,
};

use arc_swap::{ArcSwap, ArcSwapOption};
use axum::{
    body::Body,
    extract::Request,
    http::{header::RETRY_AFTER, HeaderValue, Method, StatusCode},
    response::Response,
};
use futures_util::future::BoxFuture;
use openai_protocol::UNKNOWN_MODEL_ID;
use parking_lot::Mutex;
use pin_project_lite::pin_project;
use rustc_hash::FxHashMap;
use smg_worker::{inference_pool::InferencePoolKey, load::capacity::WorkerCapacity};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    task::futures::TaskLocalFuture,
};
use tower::{Layer, Service};
use tracing::{debug, info, warn};

use super::{
    body_timeout::RequestBodyTimeouts,
    edge_body::{BodyDuties, Permit},
    tenant_resolution::{restamp_accepted_at, AcceptedAt},
    token_bucket::{Fail, TokenBucket, Wakes},
    ADMISSION_QUEUE_FULL_CODE, ADMISSION_QUEUE_FULL_STATUS, ADMISSION_QUEUE_TIMEOUT_CODE,
    ADMISSION_QUEUE_TIMEOUT_STATUS, SHED_RETRY_AFTER_SECS,
};
use crate::{
    app_context::AppContext,
    config::RouterConfig,
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::{lora, placement, retry::mark_non_retryable, snapshot::WorkerRegistry},
        error::create_error,
        gateway::effective_generate_model,
        inference_pool::{scope_of_meta, InferencePoolScope},
    },
    server::AppState,
};

struct OuterPermit {
    permit: Option<TokenPermit>,
    wildcard: bool,
    counted: bool,
    wait_budget: Option<Duration>,
    bound: Option<Arc<AutoAdmissionBound>>,
    queue: Option<Arc<AdmissionQueue>>,
}

impl OuterPermit {
    fn scope(
        permit: TokenPermit,
        defer: bool,
        wait_budget: Option<Duration>,
        bound: Option<Arc<AutoAdmissionBound>>,
        queue: Option<Arc<AdmissionQueue>>,
    ) -> Cell<Option<Self>> {
        let o = Self {
            permit: Some(permit),
            wildcard: false,
            counted: false,
            wait_budget,
            bound,
            queue,
        };
        Cell::new(Some(if defer { o } else { o.counted() }))
    }

    fn counted(mut self) -> Self {
        if !std::mem::replace(&mut self.counted, true) {
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
        }
        self
    }
}

impl Drop for OuterPermit {
    fn drop(&mut self) {
        if self.permit.is_some() && !self.counted {
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
        }
    }
}

tokio::task_local! {
    static OUTER: Cell<Option<OuterPermit>>;
}
type ModelGate = Arc<TokenBucket>;

const COUNT_MASK: u64 = (1 << 61) - 1;
const EVICTED_BIT: u64 = 1 << 61;
const CARRIED_BIT: u64 = 1 << 62;
const SYNC_BIT: u64 = 1 << 63;

enum SlotBusy {
    GateActive,
    Evicted,
}

/// Lock-free per-model outer permit counter on ungated paths; `gate` locks only during gate carry.
struct OuterSlot {
    state: AtomicU64,
    gate: Mutex<Option<ModelGate>>,
}

impl OuterSlot {
    fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            gate: Mutex::new(None),
        }
    }

    fn try_acquire_ungated(&self) -> Result<(), SlotBusy> {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if cur & EVICTED_BIT != 0 {
                return Err(SlotBusy::Evicted);
            }
            if cur & (CARRIED_BIT | SYNC_BIT) != 0 {
                return Err(SlotBusy::GateActive);
            }
            match self.state.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(next) => cur = next,
            }
        }
    }

    fn acquire_ungated_locked(&self) {
        let prev = self.state.fetch_add(1, Ordering::AcqRel);
        debug_assert_eq!(prev & (EVICTED_BIT | CARRIED_BIT | SYNC_BIT), 0);
    }

    fn release(&self) {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if cur & (CARRIED_BIT | SYNC_BIT) != 0 {
                let mut wakes = Wakes::default();
                let mut done = false;
                {
                    let guard = self.gate.lock();
                    let now = self.state.load(Ordering::Acquire);
                    if now & CARRIED_BIT != 0 {
                        debug_assert!(now & COUNT_MASK > 0);
                        self.state.fetch_sub(1, Ordering::AcqRel);
                        if let Some(g) = guard.as_ref() {
                            g.adjust_carried_into(-1.0, &mut wakes);
                        }
                        done = true;
                    } else {
                        cur = now;
                    }
                }
                wakes.notify();
                if done {
                    return;
                }
                continue;
            }
            debug_assert!(cur & COUNT_MASK > 0);
            match self.state.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(next) => cur = next,
            }
        }
    }

    fn attach_gate(&self, new_g: &ModelGate) {
        let mut wakes = Wakes::default();
        {
            let mut guard = self.gate.lock();
            if guard.as_ref().is_some_and(|g| Arc::ptr_eq(g, new_g)) {
                return;
            }
            let prev = self.state.fetch_or(SYNC_BIT, Ordering::SeqCst);
            let count = (prev & COUNT_MASK) as usize;
            if let Some(old_g) = guard.take() {
                if count > 0 {
                    old_g.adjust_carried_into(-(count as f64), &mut wakes);
                }
            }
            if count > 0 {
                new_g.adjust_carried(count as f64);
            }
            *guard = Some(Arc::clone(new_g));
            let next = (prev & !(SYNC_BIT | CARRIED_BIT)) | CARRIED_BIT;
            self.state.store(next, Ordering::SeqCst);
        }
        wakes.notify();
    }

    fn detach_gate(&self) {
        let mut wakes = Wakes::default();
        {
            let mut guard = self.gate.lock();
            let Some(old_g) = guard.take() else {
                return;
            };
            let prev = self.state.fetch_or(SYNC_BIT, Ordering::SeqCst);
            let count = (prev & COUNT_MASK) as usize;
            if count > 0 {
                old_g.adjust_carried_into(-(count as f64), &mut wakes);
            }
            let next = prev & !(SYNC_BIT | CARRIED_BIT);
            self.state.store(next, Ordering::SeqCst);
        }
        wakes.notify();
    }

    fn try_evict(&self) -> bool {
        self.state
            .compare_exchange(0, EVICTED_BIT, Ordering::SeqCst, Ordering::Acquire)
            .is_ok()
    }
}

pub(crate) type SelectedWait = BoxFuture<'static, Result<(), Response>>;

pub(crate) enum SelectedAdmission {
    Ready,
    Wait(SelectedWait),
    Shed(Response),
}

pub(crate) enum SelectStep<T> {
    Ready(T),
    RetryUnpinned,
    Wait(String, SelectedWait),
    Respond(Response),
}

pub(crate) fn admit_selected_model(
    model: &str,
    caller: Option<&super::RouteRequestMeta>,
) -> SelectedAdmission {
    let mut out = SelectedAdmission::Ready;
    let _ = OUTER.try_with(|c| {
        let Some(mut o) = c.take() else {
            return;
        };
        if !o.wildcard {
            c.set(Some(o));
            return;
        }
        let Some(bound) = o.bound.as_ref().map(Arc::clone) else {
            c.set(Some(o));
            return;
        };
        let named = !model.is_empty() && model != UNKNOWN_MODEL_ID;
        let target = bound.active_bucket_for_selected(model);
        let gate = if Arc::ptr_eq(&target, &bound.bucket) {
            if let Some(p) = o
                .permit
                .as_mut()
                .filter(|p| Arc::ptr_eq(&p.token_bucket, &bound.bucket))
            {
                if named {
                    let same = p.outer_tag.as_ref().is_some_and(|cur| {
                        bound
                            .outer_slots
                            .load()
                            .get(model)
                            .is_some_and(|s| Arc::ptr_eq(cur, s))
                    });
                    if same {
                        c.set(Some(o.counted()));
                        return;
                    }
                    if let Some(slot) = p.outer_tag.take() {
                        slot.release();
                    }
                    match bound.try_tag_outer_ungated(p, model) {
                        Ok(()) => {
                            c.set(Some(o.counted()));
                            return;
                        }
                        Err(new_gate) => {
                            o.permit = None;
                            new_gate
                        }
                    }
                } else {
                    if let Some(slot) = p.outer_tag.take() {
                        slot.release();
                    }
                    c.set(Some(o.counted()));
                    return;
                }
            } else {
                o.permit = None;
                target
            }
        } else if o.permit.as_ref().is_some_and(|p| {
            Arc::ptr_eq(&p.token_bucket, &target)
                || (Arc::ptr_eq(&p.token_bucket, &bound.bucket)
                    && p.outer_tag.as_ref().is_some_and(|cur| {
                        bound
                            .outer_slots
                            .load()
                            .get(model)
                            .is_some_and(|s| Arc::ptr_eq(cur, s))
                    }))
        }) {
            c.set(Some(o.counted()));
            return;
        } else {
            o.permit = None;
            target
        };

        match try_acquire_bucket(
            &bound,
            gate,
            true,
            || bound.active_bucket_for_selected(model),
            |p| {
                if named {
                    bound.try_tag_outer_ungated(p, model)
                } else {
                    Ok(())
                }
            },
        ) {
            Ok(p) => {
                o.permit = Some(p);
                c.set(Some(o.counted()));
            }
            Err(gate) => {
                let counted = o.counted;
                let (slot, deadline) = match prepare_queue_wait(o.queue.as_ref(), o.wait_budget) {
                    Ok(v) => v,
                    Err(reason) => {
                        c.set(Some(o));
                        out = SelectedAdmission::Shed(shed_m_if(!counted, reason));
                        return;
                    }
                };
                c.set(Some(o));
                let model = model.to_owned();
                let acc = caller.and_then(|m| m.extension::<AcceptedAt>().cloned());
                out = SelectedAdmission::Wait(Box::pin(async move {
                    let _q = QueueDepthGuard::enter();
                    let res = wait_for_bucket(
                        &bound,
                        gate,
                        true,
                        deadline,
                        || bound.active_bucket_for_selected(&model),
                        |p| {
                            if named {
                                bound.try_tag_outer_ungated(p, &model)
                            } else {
                                Ok(())
                            }
                        },
                    )
                    .await;
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    drop((_q, slot));
                    match res {
                        Ok(permit) => {
                            acc.iter().for_each(AcceptedAt::restamp);
                            let _ = OUTER.try_with(|c| {
                                if let Some(mut o) = c.take() {
                                    o.permit = Some(permit);
                                    o.wait_budget = Some(rem);
                                    c.set(Some(o.counted()));
                                }
                            });
                            Ok(())
                        }
                        Err(reason) => {
                            let _ = OUTER.try_with(|c| {
                                if let Some(mut o) = c.take() {
                                    o.wait_budget = Some(Duration::ZERO);
                                    c.set(Some(o));
                                }
                            });
                            Err(shed_m_if(!counted, reason))
                        }
                    }
                }));
            }
        }
    });
    out
}

pub(crate) fn release_wildcard_admission() {
    let _ = OUTER.try_with(|c| {
        if let Some(mut o) = c.take() {
            if o.wildcard {
                if let Some(bound) = o.bound.as_ref() {
                    if let Some(p) = o.permit.as_mut() {
                        if Arc::ptr_eq(&p.token_bucket, &bound.bucket) {
                            if let Some(slot) = p.outer_tag.take() {
                                slot.release();
                            }
                        } else {
                            o.permit = None;
                        }
                    }
                }
            }
            c.set(Some(o));
        }
    });
}

pub(crate) fn try_tag_outer_model(model: &str) -> bool {
    let mut ok = true;
    let _ = OUTER.try_with(|c| {
        if let Some(mut o) = c.take() {
            if !model.is_empty() && model != UNKNOWN_MODEL_ID {
                if let (Some(p), Some(bound)) = (o.permit.as_mut(), o.bound.as_ref()) {
                    if p.outer_tag.is_none() && bound.try_tag_outer_ungated(p, model).is_err() {
                        ok = false;
                    }
                }
            }
            if ok {
                o = o.counted();
            }
            c.set(Some(o));
        }
    });
    ok
}

fn scale_bound(sum: u64, gw: NonZeroU32) -> usize {
    let q = (u128::from(sum) * 9) / (10 * u128::from(gw.get()));
    usize::try_from(q.max(1)).unwrap_or(usize::MAX)
}

#[derive(Clone, Copy)]
pub(crate) enum AdmitModel {
    Exact,
    Lora(bool),
    Generate,
}

struct BoundInputs {
    window_sum: Option<u64>,
    model_sums: Vec<(Arc<str>, u64)>,
    gateways: NonZeroU32,
    spec_holds: bool,
    labeled_pools: bool,
    applied: usize,
    outer_slots: FxHashMap<Arc<str>, Arc<OuterSlot>>,
    retired: FxHashMap<Arc<str>, ModelGate>,
}

/// Keeps `TokenBucket` and `smg_admission_inflight_limit` aligned with server windows.
pub(crate) struct AutoAdmissionBound {
    bucket: Arc<TokenBucket>,
    fallback: usize,
    state: Mutex<BoundInputs>,
    outer_slots: ArcSwap<FxHashMap<Arc<str>, Arc<OuterSlot>>>,
    per_model: ArcSwapOption<FxHashMap<Arc<str>, ModelGate>>,
    capacity: OnceLock<Arc<WorkerCapacity>>,
    #[cfg(test)]
    before_tag_ungated: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

enum UngatedTag {
    Resolved,
    Wildcard,
    WildcardTagged,
}

impl AutoAdmissionBound {
    pub(crate) fn new(bucket: Arc<TokenBucket>, fallback: usize) -> Arc<Self> {
        let spec_holds = bucket.is_bypassed();
        Arc::new(Self {
            bucket,
            fallback,
            state: Mutex::new(BoundInputs {
                window_sum: None,
                model_sums: Vec::new(),
                gateways: NonZeroU32::MIN,
                spec_holds,
                labeled_pools: false,
                applied: if spec_holds { 0 } else { fallback },
                outer_slots: FxHashMap::default(),
                retired: FxHashMap::default(),
            }),
            outer_slots: ArcSwap::from_pointee(FxHashMap::default()),
            per_model: ArcSwapOption::empty(),
            capacity: OnceLock::new(),
            #[cfg(test)]
            before_tag_ungated: Mutex::new(None),
        })
    }

    #[cfg(test)]
    fn set_before_tag_ungated(&self, hook: impl FnOnce() + Send + 'static) {
        *self.before_tag_ungated.lock() = Some(Box::new(hook));
    }

    #[cfg(test)]
    fn run_before_tag_ungated(&self) {
        if let Some(hook) = self.before_tag_ungated.lock().take() {
            hook();
        }
    }

    pub(crate) fn watch_workers(self: &Arc<Self>, registry: Arc<WorkerRegistry>) {
        let weak = Arc::downgrade(self);
        let cap = WorkerCapacity::spawn_model_windows(registry, move |sum, models| {
            if let Some(this) = weak.upgrade() {
                this.update(|s| (s.window_sum, s.model_sums) = (sum, models));
            }
        });
        let _ = self.capacity.set(cap);
    }

    pub(crate) fn set_gateways(&self, gateways: NonZeroU32) {
        self.update(|s| s.gateways = gateways);
    }

    pub(crate) fn set_spec(&self, spec_holds: bool, labeled_pools: bool) {
        self.update(|s| {
            s.spec_holds = spec_holds;
            s.labeled_pools = labeled_pools;
        });
    }

    fn per_model_gate(&self, model: &str) -> Option<ModelGate> {
        self.per_model
            .load()
            .as_deref()
            .and_then(|m| m.get(model))
            .cloned()
    }

    fn active_bucket_for_selected(&self, model: &str) -> Arc<TokenBucket> {
        if !model.is_empty() && model != UNKNOWN_MODEL_ID {
            if let Some(gate) = self.per_model_gate(model) {
                return gate;
            }
        }
        Arc::clone(&self.bucket)
    }

    fn ensure_slot_locked(&self, s: &mut BoundInputs, model: &str) -> Arc<OuterSlot> {
        if let Some(slot) = s.outer_slots.get(model) {
            return Arc::clone(slot);
        }
        let slot = Arc::new(OuterSlot::new());
        s.outer_slots.insert(Arc::from(model), Arc::clone(&slot));
        self.outer_slots.store(Arc::new(s.outer_slots.clone()));
        slot
    }

    fn try_tag_outer_ungated(
        &self,
        permit: &mut TokenPermit,
        model: &str,
    ) -> Result<(), ModelGate> {
        if permit.outer_tag.is_some() {
            return Ok(());
        }
        if let Some(slot) = self.outer_slots.load().get(model) {
            match slot.try_acquire_ungated() {
                Ok(()) => {
                    permit.outer_tag = Some(Arc::clone(slot));
                    return Ok(());
                }
                Err(SlotBusy::GateActive) => {
                    if let Some(gate) = self.per_model_gate(model) {
                        return Err(gate);
                    }
                }
                Err(SlotBusy::Evicted) => {}
            }
        }
        let mut s = self.state.lock();
        if let Some(gate) = self.per_model_gate(model) {
            return Err(gate);
        }
        let slot = self.ensure_slot_locked(&mut s, model);
        slot.acquire_ungated_locked();
        permit.outer_tag = Some(slot);
        Ok(())
    }

    fn try_tag_resolved_ungated(
        &self,
        permit: &mut TokenPermit,
        ctx: &AppContext,
        pool: Option<&InferencePoolKey>,
        model: &str,
        kind: AdmitModel,
    ) -> Result<UngatedTag, ModelGate> {
        let wildcard = model.is_empty() || model == UNKNOWN_MODEL_ID;
        if permit.outer_tag.is_some() {
            return Ok(if wildcard {
                UngatedTag::WildcardTagged
            } else {
                UngatedTag::Resolved
            });
        }
        let Some(target) = resolve_model(ctx, pool, model, kind) else {
            return Ok(if wildcard {
                UngatedTag::Wildcard
            } else {
                UngatedTag::Resolved
            });
        };
        if !ctx.worker_registry.contains_canonical_model(&target) {
            return Ok(if wildcard {
                UngatedTag::Wildcard
            } else {
                UngatedTag::Resolved
            });
        }
        self.try_tag_outer_ungated(permit, &target).map(|()| {
            if wildcard {
                UngatedTag::WildcardTagged
            } else {
                UngatedTag::Resolved
            }
        })
    }

    fn update(&self, mutate: impl FnOnce(&mut BoundInputs)) {
        let (outer_log, logs, wakes, gateways, spec_holds, labeled_pools) = {
            let mut guard = self.state.lock();
            let s = &mut *guard;
            mutate(s);
            let off = s.spec_holds || s.labeled_pools;
            let next = match s.window_sum {
                _ if s.spec_holds => 0,
                Some(sum) if !s.labeled_pools && sum > 0 => scale_bound(sum, s.gateways),
                _ => self.fallback,
            };
            let single_bounded = !off && s.window_sum.is_some_and(|sum| sum > 0);
            let single_sole = single_bounded
                .then(|| s.model_sums.first().map(|(m, _)| Arc::clone(m)))
                .flatten();
            let carries_to_outer =
                |m: &Arc<str>| !single_bounded || single_sole.as_deref() == Some(m.as_ref());
            let multi = !off && s.window_sum.is_none() && !s.model_sums.is_empty();
            let prev = self.per_model.load();
            let (mut logs, mut wakes, mut reactivated) = (Vec::new(), Vec::new(), Vec::new());
            s.retired.retain(|_, b| Arc::strong_count(b) > 1);

            let next_map = if multi {
                let (mut map, mut changed) = (FxHashMap::default(), false);
                for (m, sum) in s.model_sums.iter().filter(|(_, n)| *n > 0) {
                    let b = scale_bound(*sum, s.gateways);
                    let (g, old) = match prev.as_deref().and_then(|p| p.get(m)) {
                        Some(g) => {
                            let old = g.capacity();
                            g.set_capacity(b);
                            (Arc::clone(g), Some(old))
                        }
                        None => {
                            changed = true;
                            let g = s.retired.remove(m).map_or_else(
                                || Arc::new(TokenBucket::new(b, 0)),
                                |g| {
                                    g.reactivate(b);
                                    reactivated.push(Arc::clone(&g));
                                    g
                                },
                            );
                            (g, None)
                        }
                    };
                    if old != Some(b) {
                        logs.push((Arc::clone(m), old, Some(b), *sum));
                    }
                    map.insert(Arc::clone(m), g);
                }
                let same = !changed && prev.as_deref().map_or(0, FxHashMap::len) == map.len();
                (!same).then(|| (!map.is_empty()).then(|| Arc::new(map)))
            } else {
                prev.is_some().then_some(None)
            };

            let target_map = next_map.as_ref().map_or(prev.as_deref(), Option::as_deref);
            let mut slots_changed = false;
            for (m, _) in &s.model_sums {
                if !s.outer_slots.contains_key(m) {
                    s.outer_slots
                        .insert(Arc::clone(m), Arc::new(OuterSlot::new()));
                    slots_changed = true;
                }
            }
            if let Some(map) = target_map {
                for m in map.keys() {
                    if !s.outer_slots.contains_key(m) {
                        s.outer_slots
                            .insert(Arc::clone(m), Arc::new(OuterSlot::new()));
                        slots_changed = true;
                    }
                }
            }
            if slots_changed {
                self.outer_slots.store(Arc::new(s.outer_slots.clone()));
            }
            if let Some(map) = target_map {
                for (m, g) in map {
                    if let Some(slot) = s.outer_slots.get(m) {
                        slot.attach_gate(g);
                    }
                }
            }

            let mut detach_slots = Vec::new();
            if let Some(ref publish) = next_map {
                for (m, g) in prev.as_deref().into_iter().flatten() {
                    if !publish.as_deref().is_some_and(|n| n.contains_key(m)) {
                        logs.push((Arc::clone(m), Some(g.capacity()), None, 0));
                        wakes.extend(g.retire_wakes());
                        s.retired.insert(Arc::clone(m), Arc::clone(g));
                        if let Some(slot) = s.outer_slots.get(m) {
                            detach_slots.push(Arc::clone(slot));
                        }
                    }
                }
            }
            for (m, g) in &s.retired {
                if carries_to_outer(m) {
                    g.carry_inflight_to(&self.bucket);
                }
            }

            let cap = if next == 0 { self.fallback } else { next };
            let rank = |n: usize| if n == 0 { usize::MAX } else { n };
            let old_outer = (next != s.applied).then(|| std::mem::replace(&mut s.applied, next));
            if old_outer.is_some_and(|old| rank(next) < rank(old)) {
                let _ = self.bucket.set_bound(cap, Some(next == 0));
                Metrics::set_admission_inflight_limit(next);
            }
            if let Some(publish) = next_map {
                self.per_model.store(publish);
            }
            for slot in detach_slots {
                slot.detach_gate();
            }
            for g in reactivated {
                g.uncarry_inflight();
            }
            if single_bounded {
                for (m, g) in &s.retired {
                    if !carries_to_outer(m) {
                        g.uncarry_inflight();
                    }
                }
            }
            if old_outer.is_some_and(|old| rank(next) > rank(old)) {
                let _ = self.bucket.set_bound(cap, Some(next == 0));
                Metrics::set_admission_inflight_limit(next);
            }
            let active = self.per_model.load();
            let mut pruned = false;
            s.outer_slots.retain(|m, slot| {
                let live = s.model_sums.iter().any(|(k, _)| k == m)
                    || active.as_deref().is_some_and(|map| map.contains_key(m));
                if live || !slot.try_evict() {
                    true
                } else {
                    pruned = true;
                    false
                }
            });
            if pruned {
                self.outer_slots.store(Arc::new(s.outer_slots.clone()));
            }
            (
                old_outer.map(|old| (old, next, s.window_sum)),
                logs,
                wakes,
                s.gateways.get(),
                s.spec_holds,
                s.labeled_pools,
            )
        };
        wakes.into_iter().for_each(|w| w.notify_one());
        for (model, old, new, sum) in logs {
            match new {
                Some(new) => info!(
                    model = %model, ?old, new, reported_window_sum = sum, gateways,
                    "Per-model admission bound updated"
                ),
                None => info!(
                    model = %model, old = old.unwrap_or(0), gateways, spec_holds, labeled_pools,
                    "Per-model admission bound retired"
                ),
            }
        }
        if let Some((old, next, sum)) = outer_log {
            info!(old, new = next, reported_window_sum = ?sum, gateways, spec_holds, labeled_pools, "Admission bound updated");
        }
    }

    fn gate_for(
        &self,
        ctx: &AppContext,
        pool: Option<&InferencePoolKey>,
        model: &str,
        kind: AdmitModel,
    ) -> Option<ModelGate> {
        let map = self.per_model.load();
        let map = map.as_deref()?;
        let target = resolve_model(ctx, pool, model, kind)?;
        map.get(target.as_ref()).cloned()
    }

    fn active_bucket(
        &self,
        ctx: &AppContext,
        pool: Option<&InferencePoolKey>,
        model: &str,
        kind: AdmitModel,
    ) -> Arc<TokenBucket> {
        self.gate_for(ctx, pool, model, kind)
            .unwrap_or_else(|| Arc::clone(&self.bucket))
    }
}

enum ResolvedName<'a> {
    Borrowed(&'a str),
    Shared(Arc<str>),
}

impl Deref for ResolvedName<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Shared(s) => s,
        }
    }
}

impl AsRef<str> for ResolvedName<'_> {
    fn as_ref(&self) -> &str {
        self
    }
}

fn resolve_model<'a>(
    ctx: &AppContext,
    pool: Option<&InferencePoolKey>,
    model: &'a str,
    kind: AdmitModel,
) -> Option<ResolvedName<'a>> {
    let reg = &ctx.worker_registry;
    let igw = ctx.router_config.enable_igw;
    let resolved = match kind {
        AdmitModel::Exact => ResolvedName::Borrowed(model),
        AdmitModel::Lora(ok) => {
            if let Some((base, adapter)) = lora::selector_base(reg, igw, pool, model) {
                if !ok || adapter.trim().is_empty() {
                    return None;
                }
                ResolvedName::Borrowed(base)
            } else {
                ResolvedName::Borrowed(model)
            }
        }
        AdmitModel::Generate => effective_generate_model(ctx, pool, model)
            .map_or(ResolvedName::Borrowed(model), ResolvedName::Shared),
    };
    let target = match reg.resolve_model_alias(&resolved) {
        Some(canonical) => ResolvedName::Shared(canonical),
        None => resolved,
    };
    if target.is_empty() || &*target == UNKNOWN_MODEL_ID {
        return None;
    }
    if let Some(key) = pool {
        let in_pool = reg
            .model_generation(&target)
            .is_some_and(|s| s.routing().inference_pool(key).is_some());
        if !in_pool {
            return None;
        }
    }
    Some(target)
}

pub(crate) fn lora_ok(model: &str, path: Option<&str>) -> bool {
    path.is_none_or(|p| model.rsplit_once(':').is_some_and(|(_, a)| a == p))
}

fn shed_m_if(record_rate_limit: bool, reason: Option<&'static str>) -> Response {
    use metrics_labels::{ADMISSION_REJECTED_TIMEOUT as T, RATE_LIMIT_REJECTED as R};
    if record_rate_limit {
        Metrics::record_http_rate_limit(R);
    }
    reason
        .into_iter()
        .for_each(Metrics::record_admission_rejected);
    let (st, code) = if reason == Some(T) {
        (ADMISSION_QUEUE_TIMEOUT_STATUS, ADMISSION_QUEUE_TIMEOUT_CODE)
    } else {
        (ADMISSION_QUEUE_FULL_STATUS, ADMISSION_QUEUE_FULL_CODE)
    };
    let msg = match reason {
        Some(T) => "timed out waiting for an admission slot",
        Some(_) => "admission queue is at capacity",
        None => "concurrency limit reached and queuing is disabled",
    };
    let mut r = create_error(st, code, msg);
    r.headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from(SHED_RETRY_AFTER_SECS));
    mark_non_retryable(&mut r);
    r
}

fn try_acquire_bucket(
    bound: &AutoAdmissionBound,
    mut gate: Arc<TokenBucket>,
    paid_rate: bool,
    active: impl Fn() -> Arc<TokenBucket>,
    tag_ungated: impl Fn(&mut TokenPermit) -> Result<(), ModelGate>,
) -> Result<TokenPermit, Arc<TokenBucket>> {
    loop {
        let charge_rate = !(paid_rate && Arc::ptr_eq(&gate, &bound.bucket));
        match TokenPermit::try_acquire_with_rate(Arc::clone(&gate), 1.0, charge_rate) {
            Ok(mut p) => {
                let current = active();
                if Arc::ptr_eq(&gate, &current) {
                    if Arc::ptr_eq(&gate, &bound.bucket) {
                        if let Err(new_gate) = tag_ungated(&mut p) {
                            drop(p);
                            gate = new_gate;
                            continue;
                        }
                    }
                    return Ok(p);
                }
                drop(p);
                gate = current;
            }
            Err(Fail::Retired) => {
                let next = active();
                if Arc::ptr_eq(&gate, &next) {
                    drop(bound.state.lock());
                    gate = active();
                } else {
                    gate = next;
                }
            }
            Err(Fail::Busy) => return Err(gate),
        }
    }
}

fn prepare_queue_wait(
    queue: Option<&Arc<AdmissionQueue>>,
    wait_budget: Option<Duration>,
) -> Result<(OwnedSemaphorePermit, tokio::time::Instant), Option<&'static str>> {
    let Some(queue) = queue else {
        return Err(None);
    };
    let budget = wait_budget.unwrap_or(queue.queue_timeout);
    if budget.is_zero() {
        return Err(Some(metrics_labels::ADMISSION_REJECTED_TIMEOUT));
    }
    let Ok(slot) = Arc::clone(&queue.slots).try_acquire_owned() else {
        return Err(Some(metrics_labels::ADMISSION_REJECTED_FULL));
    };
    Ok((slot, tokio::time::Instant::now() + budget))
}

async fn wait_for_bucket(
    bound: &AutoAdmissionBound,
    mut gate: Arc<TokenBucket>,
    paid_rate: bool,
    deadline: tokio::time::Instant,
    active: impl Fn() -> Arc<TokenBucket>,
    tag_ungated: impl Fn(&mut TokenPermit) -> Result<(), ModelGate>,
) -> Result<TokenPermit, Option<&'static str>> {
    loop {
        let charge_rate = !(paid_rate && Arc::ptr_eq(&gate, &bound.bucket));
        let res = match TokenPermit::try_acquire_with_rate(Arc::clone(&gate), 1.0, charge_rate) {
            Err(Fail::Busy) => {
                let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    Err(Fail::Busy)
                } else {
                    TokenPermit::acquire_timeout_with_rate(Arc::clone(&gate), 1.0, rem, charge_rate)
                        .await
                }
            }
            other => other,
        };
        match res {
            Ok(mut p) => {
                let current = active();
                if Arc::ptr_eq(&gate, &current) {
                    if Arc::ptr_eq(&gate, &bound.bucket) {
                        if let Err(new_gate) = tag_ungated(&mut p) {
                            drop(p);
                            gate = new_gate;
                            continue;
                        }
                    }
                    return Ok(p);
                }
                drop(p);
                gate = current;
            }
            Err(Fail::Retired) => {
                let next = active();
                if Arc::ptr_eq(&gate, &next) {
                    tokio::task::yield_now().await;
                    gate = active();
                } else {
                    gate = next;
                }
            }
            Err(Fail::Busy) => return Err(Some(metrics_labels::ADMISSION_REJECTED_TIMEOUT)),
        }
    }
}

type ModelWaitFuture =
    BoxFuture<'static, Result<(TokenPermit, Duration), (bool, Option<&'static str>)>>;

enum ModelWait {
    Done,
    Permit(TokenPermit),
    Shed(bool, Option<&'static str>),
    Wait(ModelWaitFuture),
}

pin_project! {
    struct AdmitFuture<F> { #[pin] work: F, state: ModelWait, into_outer: bool }
}

impl<F: Future<Output = Response>> Future for AdmitFuture<F> {
    type Output = Response;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Response> {
        let this = self.project();
        if let ModelWait::Wait(w) = this.state {
            *this.state = match ready!(w.as_mut().poll(cx)) {
                Ok((p, rem)) => {
                    if *this.into_outer {
                        let mut p = Some(p);
                        let _ = OUTER.try_with(|c| {
                            if let Some(mut o) = c.take() {
                                o.permit = p.take();
                                o.wait_budget = Some(rem);
                                c.set(Some(o.counted()));
                            }
                        });
                        match p {
                            Some(p) => ModelWait::Permit(p),
                            None => ModelWait::Done,
                        }
                    } else {
                        ModelWait::Permit(p)
                    }
                }
                Err((rec, r)) => ModelWait::Shed(rec, r),
            };
        }
        if let ModelWait::Shed(rec, r) = *this.state {
            *this.state = ModelWait::Done;
            return Poll::Ready(shed_m_if(rec, r));
        }
        let mut resp = ready!(this.work.poll(cx));
        if let ModelWait::Permit(p) = std::mem::replace(this.state, ModelWait::Done) {
            hand_permit(&mut resp, p);
        }
        Poll::Ready(resp)
    }
}

pub(crate) fn admit_watched<F: Future<Output = Response>>(
    state: &AppState,
    meta: &super::RouteRequestMeta,
    model: &str,
    kind: AdmitModel,
    work: F,
) -> impl Future<Output = Response> {
    let ctx = &state.context;
    let work = placement::watched(&ctx.policy_registry, work);
    let pool = scope_of_meta(Some(meta)).map(InferencePoolScope::key);
    let b = ctx.auto_bound.as_ref();
    let wildcard = model.is_empty() || model == UNKNOWN_MODEL_ID;
    let mut initial_gate = b.and_then(|b| b.gate_for(ctx, pool, model, kind));
    if initial_gate.is_none() {
        if let Some(bound) = b {
            #[cfg(test)]
            bound.run_before_tag_ungated();
            let mut retry_gate = None;
            let _ = OUTER.try_with(|c| {
                if let Some(mut o) = c.take() {
                    if let Some(p) = o.permit.as_mut() {
                        match bound.try_tag_resolved_ungated(p, ctx, pool, model, kind) {
                            Ok(UngatedTag::Resolved) => c.set(Some(o.counted())),
                            Ok(UngatedTag::Wildcard) => {
                                o.wildcard = true;
                                c.set(Some(o));
                            }
                            Ok(UngatedTag::WildcardTagged) => {
                                o.wildcard = true;
                                c.set(Some(o.counted()));
                            }
                            Err(gate) => {
                                c.set(Some(o));
                                retry_gate = Some(gate);
                            }
                        }
                    } else {
                        c.set(Some(o.counted()));
                    }
                }
            });
            initial_gate = retry_gate;
        }
    }
    let mut into_outer = false;
    let state = if let Some((bound, gate)) = b.zip(initial_gate) {
        let mut paid_rate = false;
        let mut counted = false;
        let mut wait_budget = None;
        let _ = OUTER.try_with(|c| {
            if let Some(mut o) = c.take() {
                paid_rate = o.permit.is_some();
                counted = o.counted;
                wait_budget = o.wait_budget;
                o.permit = None;
                if wildcard {
                    o.wildcard = true;
                    c.set(Some(o));
                    into_outer = true;
                }
            }
        });
        match try_acquire_bucket(
            bound,
            gate,
            paid_rate,
            || bound.active_bucket(ctx, pool, model, kind),
            |p| {
                bound
                    .try_tag_resolved_ungated(p, ctx, pool, model, kind)
                    .map(|_| ())
            },
        ) {
            Ok(p) => {
                if into_outer {
                    let mut p = Some(p);
                    let _ = OUTER.try_with(|c| {
                        if let Some(mut o) = c.take() {
                            o.permit = p.take();
                            c.set(Some(o.counted()));
                        }
                    });
                    match p {
                        Some(p) => ModelWait::Permit(p),
                        None => ModelWait::Done,
                    }
                } else {
                    if !counted {
                        Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
                    }
                    ModelWait::Permit(p)
                }
            }
            Err(gate) => match prepare_queue_wait(state.admission_queue.as_ref(), wait_budget) {
                Err(reason) => ModelWait::Shed(!counted, reason),
                Ok((slot, deadline)) => {
                    let (ctx, bound, pool, model, acc) = (
                        Arc::clone(ctx),
                        Arc::clone(bound),
                        pool.cloned(),
                        model.to_owned(),
                        meta.extension::<AcceptedAt>().cloned(),
                    );
                    ModelWait::Wait(Box::pin(async move {
                        let _q = QueueDepthGuard::enter();
                        let res = wait_for_bucket(
                            &bound,
                            gate,
                            paid_rate,
                            deadline,
                            || bound.active_bucket(&ctx, pool.as_ref(), &model, kind),
                            |p| {
                                bound
                                    .try_tag_resolved_ungated(p, &ctx, pool.as_ref(), &model, kind)
                                    .map(|_| ())
                            },
                        )
                        .await;
                        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                        drop((_q, slot));
                        match res {
                            Ok(permit) => {
                                acc.iter().for_each(AcceptedAt::restamp);
                                if !into_outer && !counted {
                                    Metrics::record_http_rate_limit(
                                        metrics_labels::RATE_LIMIT_ALLOWED,
                                    );
                                }
                                Ok((permit, rem))
                            }
                            Err(reason) => Err((!counted, reason)),
                        }
                    }))
                }
            },
        }
    } else {
        ModelWait::Done
    };
    AdmitFuture {
        work,
        state,
        into_outer,
    }
}

fn finish_outer(outer: Option<Cell<Option<OuterPermit>>>, resp: &mut Response) {
    if let Some(mut o) = outer.and_then(Cell::into_inner) {
        if let Some(p) = o.permit.take() {
            hand_permit(resp, p);
            let _ = o.counted();
        }
    }
}

fn can_retry_model_gate(request: &Request<Body>) -> bool {
    request.method() == Method::POST
        && matches!(
            request.uri().path(),
            "/generate"
                | "/v1/chat/completions"
                | "/v1/completions"
                | "/rerank"
                | "/v1/rerank"
                | "/v1/responses"
                | "/v1/interactions"
                | "/v1/decisions"
                | "/v1/systemone"
                | "/v1/embeddings"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/v1/classify"
                | "/v1/audio/transcriptions"
        )
}

async fn shed(
    request: Request<Body>,
    timeouts: RequestBodyTimeouts,
    status: StatusCode,
    code: &'static str,
    message: &'static str,
) -> Result<Response, Infallible> {
    timeouts.discard_refused(request).await;
    let mut response = create_error(status, code, message);
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from(SHED_RETRY_AFTER_SECS));
    Ok(response)
}

/// The token one request took from the rate-limit bucket, returned to the bucket on drop.
pub struct TokenPermit {
    token_bucket: Arc<TokenBucket>,
    tokens: f64,
    outer_tag: Option<Arc<OuterSlot>>,
}

impl TokenPermit {
    #[cfg(test)]
    fn try_acquire(token_bucket: Arc<TokenBucket>, tokens: f64) -> Result<Self, ()> {
        Self::try_acquire_with_rate(token_bucket, tokens, true).map_err(|_| ())
    }

    fn try_acquire_with_rate(
        token_bucket: Arc<TokenBucket>,
        tokens: f64,
        charge_rate: bool,
    ) -> Result<Self, Fail> {
        token_bucket.try_acquire_with_rate(tokens, charge_rate)?;
        Metrics::record_admission_inflight_acquired();
        Ok(Self {
            token_bucket,
            tokens,
            outer_tag: None,
        })
    }

    async fn acquire_timeout_with_rate(
        token_bucket: Arc<TokenBucket>,
        tokens: f64,
        timeout: Duration,
        charge_rate: bool,
    ) -> Result<Self, Fail> {
        token_bucket
            .acquire_timeout_with_rate(tokens, timeout, charge_rate)
            .await?;
        Metrics::record_admission_inflight_acquired();
        Ok(Self {
            token_bucket,
            tokens,
            outer_tag: None,
        })
    }
}

impl Drop for TokenPermit {
    fn drop(&mut self) {
        debug!(
            "TokenPermit: request ended, returning {} tokens to bucket",
            self.tokens
        );
        // Drop must return the slot synchronously even outside a runtime.
        self.token_bucket.return_tokens_sync(self.tokens);
        if let Some(slot) = self.outer_tag.take() {
            slot.release();
        }
        Metrics::record_admission_inflight_released();
    }
}

impl Permit for TokenPermit {}

struct QueueDepthGuard;

impl QueueDepthGuard {
    fn enter() -> Self {
        Metrics::record_admission_queue_entered();
        Self
    }
}

impl Drop for QueueDepthGuard {
    fn drop(&mut self) {
        Metrics::record_admission_queue_exited();
    }
}

/// The wait queue of the rate-limit bucket: at most `queue_size` requests wait, each for at most
/// `queue_timeout`.
pub struct AdmissionQueue {
    slots: Arc<Semaphore>,
    queue_timeout: Duration,
}

impl AdmissionQueue {
    pub fn new(queue_size: usize, queue_timeout: Duration) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(queue_size)),
            queue_timeout,
        }
    }

    /// Build the admission queue from `config` when rate limiting and queuing are enabled.
    pub fn for_config(config: &RouterConfig, rate_limited: bool) -> Option<Arc<Self>> {
        if !rate_limited {
            return None;
        }
        let queue_size = config.effective_queue_size();
        (queue_size > 0).then(|| {
            Arc::new(Self::new(
                queue_size,
                Duration::from_secs(config.queue_timeout_secs),
            ))
        })
    }

    /// Log the active legacy admission queue state once `AdmissionMode::Legacy` is selected.
    pub fn log_state(queue: Option<&Self>) {
        match queue {
            Some(q) => info!(
                "Admission queue enabled (size: {}, timeout: {}s)",
                q.slots.available_permits(),
                q.queue_timeout.as_secs()
            ),
            None => info!(
                "Admission queue disabled (queue_size = 0): requests past the in-flight bound are rejected at once"
            ),
        }
    }
}

/// Takes a token from the rate-limit bucket for each request, queueing or shedding the request when
/// the bucket is empty; with no bucket configured, or bypassed beside a scheduler with no rate
/// limit, requests pass through.
#[derive(Clone)]
pub struct ConcurrencyLimitLayer {
    app_state: Option<Arc<AppState>>,
}

impl ConcurrencyLimitLayer {
    pub fn new(app_state: Arc<AppState>) -> Self {
        Self {
            app_state: Some(app_state),
        }
    }

    pub(crate) fn optional(app_state: Option<Arc<AppState>>) -> Self {
        Self { app_state }
    }
}

impl<S> Layer<S> for ConcurrencyLimitLayer {
    type Service = ConcurrencyLimitService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        ConcurrencyLimitService {
            inner,
            app_state: self.app_state.clone(),
        }
    }
}

#[derive(Clone)]
pub struct ConcurrencyLimitService<S> {
    inner: S,
    app_state: Option<Arc<AppState>>,
}

impl<S> Service<Request<Body>> for ConcurrencyLimitService<S>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = Infallible;
    type Future = ConcurrencyLimitFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request<Body>) -> Self::Future {
        let Some(app_state) = &self.app_state else {
            return ConcurrencyLimitFuture::Through {
                inner: self.inner.call(request),
            };
        };
        let Some(token_bucket) = &app_state.context.rate_limiter else {
            return ConcurrencyLimitFuture::Through {
                inner: self.inner.call(request),
            };
        };
        if token_bucket.is_fully_bypassed() {
            return ConcurrencyLimitFuture::Through {
                inner: self.inner.call(request),
            };
        }
        let auto_bound = app_state.context.auto_bound.clone();
        let defer = auto_bound.is_some() && can_retry_model_gate(&request);
        if let Ok(permit) = TokenPermit::try_acquire_with_rate(Arc::clone(token_bucket), 1.0, true)
        {
            debug!("Acquired token immediately");
            let outer_queue = app_state.admission_queue.clone();
            return ConcurrencyLimitFuture::Admitted {
                inner: OUTER.scope(
                    OuterPermit::scope(permit, defer, None, auto_bound, outer_queue),
                    self.inner.call(request),
                ),
            };
        }
        let timeouts = RequestBodyTimeouts::from_config(&app_state.context.router_config);
        let Some(queue) = &app_state.admission_queue else {
            warn!("No tokens available and queuing is disabled, returning 429");
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_REJECTED);
            return ConcurrencyLimitFuture::Shed {
                inner: Box::pin(shed(
                    request,
                    timeouts,
                    ADMISSION_QUEUE_FULL_STATUS,
                    ADMISSION_QUEUE_FULL_CODE,
                    "concurrency limit reached and queuing is disabled",
                )),
            };
        };
        let Ok(slot) = Arc::clone(&queue.slots).try_acquire_owned() else {
            warn!("Request queue is full, returning 429");
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_REJECTED);
            Metrics::record_admission_rejected(metrics_labels::ADMISSION_REJECTED_FULL);
            return ConcurrencyLimitFuture::Shed {
                inner: Box::pin(shed(
                    request,
                    timeouts,
                    ADMISSION_QUEUE_FULL_STATUS,
                    ADMISSION_QUEUE_FULL_CODE,
                    "admission queue is at capacity",
                )),
            };
        };
        // Tower requires calling the instance that reported ready. Leave the clone here.
        let clone = self.inner.clone();
        let route = std::mem::replace(&mut self.inner, clone);
        ConcurrencyLimitFuture::Queued {
            inner: Box::pin(admit_from_queue(
                route,
                request,
                slot,
                Arc::clone(token_bucket),
                Arc::clone(queue),
                timeouts,
                auto_bound,
            )),
        }
    }
}

/// The caller must reserve a queue slot. A wait that exceeds `queue_timeout` sheds.
async fn admit_from_queue<S>(
    mut route: S,
    mut request: Request<Body>,
    slot: OwnedSemaphorePermit,
    token_bucket: Arc<TokenBucket>,
    queue: Arc<AdmissionQueue>,
    timeouts: RequestBodyTimeouts,
    auto_bound: Option<Arc<AutoAdmissionBound>>,
) -> Result<Response, Infallible>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    debug!("No tokens available, waiting in admission queue");
    let queue_timeout = queue.queue_timeout;
    let started = tokio::time::Instant::now();
    let permit_result = {
        let _queued = QueueDepthGuard::enter();
        TokenPermit::acquire_timeout_with_rate(token_bucket, 1.0, queue_timeout, true).await
    };
    // Neither an admitted request nor a refused one that still sends its body is a waiter.
    drop(slot);
    match permit_result {
        Ok(permit) => {
            debug!("Acquired token from queue");
            let rem = queue_timeout.saturating_sub(started.elapsed());
            let defer = auto_bound.is_some() && can_retry_model_gate(&request);
            let outer_queue = Some(queue);
            // The limit on waiting before worker selection starts here, excluding queue time.
            restamp_accepted_at(request.extensions_mut());
            let mut s = std::pin::pin!(OUTER.scope(
                OuterPermit::scope(permit, defer, Some(rem), auto_bound, outer_queue),
                route.call(request),
            ));
            let Ok(mut response) = s.as_mut().await;
            finish_outer(s.take_value(), &mut response);
            Ok(response)
        }
        Err(_) => {
            warn!("Request timed out in admission queue");
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_REJECTED);
            Metrics::record_admission_rejected(metrics_labels::ADMISSION_REJECTED_TIMEOUT);
            shed(
                request,
                timeouts,
                ADMISSION_QUEUE_TIMEOUT_STATUS,
                ADMISSION_QUEUE_TIMEOUT_CODE,
                "timed out waiting for an admission slot",
            )
            .await
        }
    }
}

fn hand_permit(response: &mut Response, permit: TokenPermit) {
    BodyDuties::hand(response, |duties| {
        duties.permit = Some(Box::new(permit));
    });
}

pin_project! {
    #[project = ConcurrencyLimitProj]
    pub enum ConcurrencyLimitFuture<F> {
        Through { #[pin] inner: F },
        Admitted { #[pin] inner: TaskLocalFuture<Cell<Option<OuterPermit>>, F> },
        Queued { #[pin] inner: BoxFuture<'static, Result<Response, Infallible>> },
        Shed { #[pin] inner: BoxFuture<'static, Result<Response, Infallible>> },
    }
}

impl<F> Future for ConcurrencyLimitFuture<F>
where
    F: Future<Output = Result<Response, Infallible>>,
{
    type Output = Result<Response, Infallible>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.project() {
            ConcurrencyLimitProj::Through { inner } => inner.poll(cx),
            ConcurrencyLimitProj::Admitted { mut inner } => {
                let Ok(mut response) = ready!(inner.as_mut().poll(cx));
                finish_outer(inner.take_value(), &mut response);
                Poll::Ready(Ok(response))
            }
            ConcurrencyLimitProj::Queued { inner } | ConcurrencyLimitProj::Shed { inner } => {
                inner.poll(cx)
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/concurrency/tests.rs"]
mod tests;
