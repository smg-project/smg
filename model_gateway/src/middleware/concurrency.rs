//! Token bucket admission with optional queuing. Outer-queued request bodies stay unread until admission; per-model gates queue after body extraction.

use std::{
    borrow::Cow,
    cell::Cell,
    convert::Infallible,
    future::Future,
    num::NonZeroU32,
    pin::Pin,
    sync::{Arc, OnceLock},
    task::{ready, Context, Poll},
    time::Duration,
};

use arc_swap::ArcSwapOption;
use axum::{
    body::Body,
    extract::Request,
    http::{header::RETRY_AFTER, HeaderValue, StatusCode},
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
    token_bucket::{Fail, TokenBucket},
    ADMISSION_QUEUE_FULL_CODE, ADMISSION_QUEUE_FULL_STATUS, ADMISSION_QUEUE_TIMEOUT_CODE,
    ADMISSION_QUEUE_TIMEOUT_STATUS, SHED_RETRY_AFTER_SECS,
};
use crate::{
    app_context::AppContext,
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::{lora, placement, snapshot::WorkerRegistry},
        error::create_error,
        gateway::effective_generate_model,
        inference_pool::{scope_of_meta, InferencePoolScope},
    },
    server::AppState,
};

struct OuterPermit(
    Option<TokenPermit>,
    bool,
    Option<Duration>,
    Option<Arc<AutoAdmissionBound>>,
);

impl OuterPermit {
    fn scope(
        p: TokenPermit,
        defer: bool,
        budget: Option<Duration>,
        bound: Option<Arc<AutoAdmissionBound>>,
    ) -> Cell<Option<Self>> {
        let o = Self(Some(p), false, budget, bound);
        Cell::new(Some(if defer { o } else { o.counted() }))
    }

    fn counted(mut self) -> Self {
        if !std::mem::replace(&mut self.1, true) {
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
        }
        self
    }
}

impl Drop for OuterPermit {
    fn drop(&mut self) {
        if self.0.is_some() && !self.1 {
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
        }
    }
}

tokio::task_local! {
    static OUTER: Cell<Option<OuterPermit>>;
}
type ModelGate = Arc<TokenBucket>;

pub(crate) fn tag_outer_model(model: &str) {
    if model.is_empty() || model == UNKNOWN_MODEL_ID {
        return;
    }
    let _ = OUTER.try_with(|c| {
        if let Some(mut o) = c.take() {
            if let (Some(p), Some(bound)) = (o.0.as_mut(), o.3.as_ref()) {
                bound.tag_outer_permit(p, model);
            }
            c.set(Some(o));
        }
    });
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
    outer_by_model: FxHashMap<Arc<str>, (usize, Option<ModelGate>)>,
    retired: FxHashMap<Arc<str>, ModelGate>,
}

/// Keeps `TokenBucket` and `smg_admission_inflight_limit` aligned with server windows.
pub(crate) struct AutoAdmissionBound {
    bucket: Arc<TokenBucket>,
    fallback: usize,
    state: Mutex<BoundInputs>,
    per_model: ArcSwapOption<FxHashMap<Arc<str>, ModelGate>>,
    capacity: OnceLock<Arc<WorkerCapacity>>,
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
                outer_by_model: FxHashMap::default(),
                retired: FxHashMap::default(),
            }),
            per_model: ArcSwapOption::empty(),
            capacity: OnceLock::new(),
        })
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

    fn has_per_model(&self) -> bool {
        self.per_model.load().is_some()
    }

    fn tag_outer_permit(self: &Arc<Self>, permit: &mut TokenPermit, model: &str) {
        if permit.outer_tag.is_some() {
            return;
        }
        let key = {
            let mut s = self.state.lock();
            let key = s
                .outer_by_model
                .get_key_value(model)
                .map_or_else(|| Arc::from(model), |(k, _)| Arc::clone(k));
            let active = self.per_model.load();
            let entry = s
                .outer_by_model
                .entry(Arc::clone(&key))
                .or_insert_with(|| (0, active.as_deref().and_then(|m| m.get(model)).cloned()));
            entry.0 += 1;
            if let Some(g) = &entry.1 {
                g.adjust_carried(1.0);
            }
            key
        };
        permit.outer_tag = Some((Arc::clone(self), key));
    }

    fn tag_resolved(
        self: &Arc<Self>,
        permit: &mut TokenPermit,
        ctx: &AppContext,
        pool: Option<&InferencePoolKey>,
        model: &str,
        kind: AdmitModel,
    ) {
        if let Some(t) = resolve_model(ctx, pool, model, kind)
            .filter(|t| ctx.worker_registry.model_generation(t).is_some())
        {
            self.tag_outer_permit(permit, &t);
        }
    }

    fn release_outer_model(&self, model: &str) {
        let mut s = self.state.lock();
        let Some(entry) = s.outer_by_model.get_mut(model) else {
            return;
        };
        entry.0 = entry.0.saturating_sub(1);
        let gate = entry.1.clone();
        if entry.0 == 0 {
            s.outer_by_model.remove(model);
        }
        if let Some(g) = gate {
            g.adjust_carried(-1.0);
        }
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
            let single_sole = (!off && s.window_sum.is_some())
                .then(|| s.model_sums.first().map(|(m, _)| Arc::clone(m)))
                .flatten();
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
            let mut detach_outer = Vec::new();
            for (m, (count, gate)) in &mut s.outer_by_model {
                let desired = target_map.and_then(|map| map.get(m));
                if gate.as_ref().map(Arc::as_ptr) != desired.map(Arc::as_ptr) {
                    if let Some(old_g) = gate.take() {
                        detach_outer.push((old_g, *count as f64));
                    }
                    if let Some(new_g) = desired {
                        new_g.adjust_carried(*count as f64);
                        *gate = Some(Arc::clone(new_g));
                    }
                }
            }

            if let Some(ref publish) = next_map {
                for (m, g) in prev.as_deref().into_iter().flatten() {
                    if !publish.as_deref().is_some_and(|n| n.contains_key(m)) {
                        logs.push((Arc::clone(m), Some(g.capacity()), None, 0));
                        wakes.extend(g.retire_wakes());
                        s.retired.insert(Arc::clone(m), Arc::clone(g));
                    }
                }
            }
            if let Some(g) = single_sole.as_ref().and_then(|m| s.retired.get(m)) {
                g.carry_inflight_to(&self.bucket);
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
            for g in reactivated {
                g.uncarry_inflight();
            }
            for (m, g) in &s.retired {
                if single_sole.as_ref() != Some(m) {
                    g.uncarry_inflight();
                }
            }
            for (old_g, count) in detach_outer {
                old_g.adjust_carried(-count);
            }
            if old_outer.is_some_and(|old| rank(next) > rank(old)) {
                let _ = self.bucket.set_bound(cap, Some(next == 0));
                Metrics::set_admission_inflight_limit(next);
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

fn resolve_model<'a>(
    ctx: &AppContext,
    pool: Option<&InferencePoolKey>,
    model: &'a str,
    kind: AdmitModel,
) -> Option<Cow<'a, str>> {
    let reg = &ctx.worker_registry;
    let igw = ctx.router_config.enable_igw;
    let resolved: Cow<'a, str> = match kind {
        AdmitModel::Exact => Cow::Borrowed(model),
        AdmitModel::Lora(ok) => {
            if let Some((base, adapter)) = lora::selector_base(reg, igw, pool, model) {
                if !ok || adapter.trim().is_empty() {
                    return None;
                }
                Cow::Borrowed(base)
            } else {
                Cow::Borrowed(model)
            }
        }
        AdmitModel::Generate => {
            effective_generate_model(reg, igw, ctx.router_config.connection_mode, pool, model)
                .map_or(Cow::Borrowed(model), Cow::Owned)
        }
    };
    let target: Cow<'a, str> = match reg.resolve_model_alias(&resolved) {
        Some(canonical) => Cow::Owned(canonical.to_string()),
        None => resolved,
    };
    if target.is_empty() || target == UNKNOWN_MODEL_ID {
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

fn shed_m(reason: Option<&'static str>) -> Response {
    use metrics_labels::{ADMISSION_REJECTED_TIMEOUT as T, RATE_LIMIT_REJECTED as R};
    Metrics::record_http_rate_limit(R);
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
    r
}

enum ModelWait {
    Done,
    Permit(TokenPermit),
    Shed(Option<&'static str>),
    Wait(BoxFuture<'static, Result<TokenPermit, Option<&'static str>>>),
}

pin_project! {
    struct AdmitFuture<F> { #[pin] work: F, state: ModelWait }
}

impl<F: Future<Output = Response>> Future for AdmitFuture<F> {
    type Output = Response;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Response> {
        let this = self.project();
        if let ModelWait::Wait(w) = this.state {
            *this.state = match ready!(w.as_mut().poll(cx)) {
                Ok(p) => ModelWait::Permit(p),
                Err(r) => ModelWait::Shed(r),
            };
        }
        if let ModelWait::Shed(r) = *this.state {
            *this.state = ModelWait::Done;
            return Poll::Ready(shed_m(r));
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
    let state = if let Some((bound, mut gate)) =
        b.and_then(|b| b.gate_for(ctx, pool, model, kind).map(|g| (b, g)))
    {
        let outer = OUTER.try_with(Cell::take).ok().flatten();
        let (paid_rate, counted, wait_budget) = outer
            .as_ref()
            .map_or((false, false, None), |o| (o.0.is_some(), o.1, o.2));
        if let Some(mut o) = outer {
            o.0 = None;
        }
        loop {
            let charge_rate = !(paid_rate && Arc::ptr_eq(&gate, &bound.bucket));
            match TokenPermit::try_acquire_with_rate(Arc::clone(&gate), 1.0, charge_rate) {
                Ok(mut p) => {
                    let current = bound.active_bucket(ctx, pool, model, kind);
                    if Arc::ptr_eq(&gate, &current) {
                        if Arc::ptr_eq(&gate, &bound.bucket) {
                            bound.tag_resolved(&mut p, ctx, pool, model, kind);
                        }
                        if !counted {
                            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
                        }
                        break ModelWait::Permit(p);
                    }
                    drop(p);
                    gate = current;
                }
                Err(Fail::Retired) => gate = bound.active_bucket(ctx, pool, model, kind),
                Err(Fail::Busy) => {
                    let Some(queue) = &state.admission_queue else {
                        break ModelWait::Shed(None);
                    };
                    let budget = wait_budget.unwrap_or(queue.queue_timeout);
                    if budget.is_zero() {
                        break ModelWait::Shed(Some(metrics_labels::ADMISSION_REJECTED_TIMEOUT));
                    }
                    let Ok(slot) = Arc::clone(&queue.slots).try_acquire_owned() else {
                        break ModelWait::Shed(Some(metrics_labels::ADMISSION_REJECTED_FULL));
                    };
                    let (ctx, bound, pool, model, acc) = (
                        Arc::clone(ctx),
                        Arc::clone(bound),
                        pool.cloned(),
                        model.to_owned(),
                        meta.extension::<AcceptedAt>().cloned(),
                    );
                    let deadline = tokio::time::Instant::now() + budget;
                    break ModelWait::Wait(Box::pin(async move {
                        let _q = QueueDepthGuard::enter();
                        let active = || bound.active_bucket(&ctx, pool.as_ref(), &model, kind);
                        let permit = loop {
                            let charge_rate = !(paid_rate && Arc::ptr_eq(&gate, &bound.bucket));
                            let res = match TokenPermit::try_acquire_with_rate(
                                Arc::clone(&gate),
                                1.0,
                                charge_rate,
                            ) {
                                Err(Fail::Busy) => {
                                    let rem = deadline
                                        .saturating_duration_since(tokio::time::Instant::now());
                                    if rem.is_zero() {
                                        Err(Fail::Busy)
                                    } else {
                                        TokenPermit::acquire_timeout_with_rate(
                                            Arc::clone(&gate),
                                            1.0,
                                            rem,
                                            charge_rate,
                                        )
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
                                            bound.tag_resolved(
                                                &mut p,
                                                &ctx,
                                                pool.as_ref(),
                                                &model,
                                                kind,
                                            );
                                        }
                                        break p;
                                    }
                                    drop(p);
                                    gate = current;
                                }
                                Err(Fail::Retired) => gate = active(),
                                Err(Fail::Busy) => {
                                    drop((_q, slot));
                                    return Err(Some(metrics_labels::ADMISSION_REJECTED_TIMEOUT));
                                }
                            }
                        };
                        drop((_q, slot));
                        acc.iter().for_each(AcceptedAt::restamp);
                        if !counted {
                            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
                        }
                        Ok(permit)
                    }));
                }
            }
        }
    } else {
        if let Some(bound) = b {
            let _ = OUTER.try_with(|c| {
                if let Some(mut o) = c.take() {
                    if let Some(p) = o.0.as_mut() {
                        bound.tag_resolved(p, ctx, pool, model, kind);
                    }
                    c.set(Some(o.counted()));
                }
            });
        }
        ModelWait::Done
    };
    AdmitFuture { work, state }
}

fn finish_outer(outer: Option<Cell<Option<OuterPermit>>>, resp: &mut Response) {
    if let Some(mut o) = outer.and_then(Cell::into_inner) {
        if let Some(p) = o.0.take() {
            hand_permit(resp, p);
            let _ = o.counted();
        }
    }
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
    outer_tag: Option<(Arc<AutoAdmissionBound>, Arc<str>)>,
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
        if let Some((bound, model)) = self.outer_tag.take() {
            bound.release_outer_model(&model);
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
}

/// Takes a token from the rate-limit bucket for each request, queueing or shedding the request when
/// the bucket is empty; with no bucket configured, or bypassed beside a scheduler with no rate
/// limit, requests pass through.
#[derive(Clone)]
pub struct ConcurrencyLimitLayer {
    app_state: Arc<AppState>,
}

impl ConcurrencyLimitLayer {
    pub fn new(app_state: Arc<AppState>) -> Self {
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
    app_state: Arc<AppState>,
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
        let Some(token_bucket) = &self.app_state.context.rate_limiter else {
            return ConcurrencyLimitFuture::Through {
                inner: self.inner.call(request),
            };
        };
        if token_bucket.is_fully_bypassed() {
            return ConcurrencyLimitFuture::Through {
                inner: self.inner.call(request),
            };
        }
        let auto_bound = self.app_state.context.auto_bound.clone();
        let defer = auto_bound
            .as_deref()
            .is_some_and(AutoAdmissionBound::has_per_model);
        if let Ok(permit) = TokenPermit::try_acquire_with_rate(Arc::clone(token_bucket), 1.0, true)
        {
            debug!("Acquired token immediately");
            return ConcurrencyLimitFuture::Admitted {
                inner: OUTER.scope(
                    OuterPermit::scope(permit, defer, None, auto_bound),
                    self.inner.call(request),
                ),
            };
        }
        let timeouts = RequestBodyTimeouts::from_config(&self.app_state.context.router_config);
        let Some(queue) = &self.app_state.admission_queue else {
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
                queue.queue_timeout,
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
    queue_timeout: Duration,
    timeouts: RequestBodyTimeouts,
    auto_bound: Option<Arc<AutoAdmissionBound>>,
) -> Result<Response, Infallible>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    debug!("No tokens available, waiting in admission queue");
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
            let defer = auto_bound
                .as_deref()
                .is_some_and(AutoAdmissionBound::has_per_model);
            // The limit on waiting before worker selection starts here, excluding queue time.
            restamp_accepted_at(request.extensions_mut());
            let mut s = std::pin::pin!(OUTER.scope(
                OuterPermit::scope(permit, defer, Some(rem), auto_bound),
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
