//! Token bucket admission with optional queuing. Outer-queued request bodies stay unread until admission; per-model gates queue after body extraction.

use std::{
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
use parking_lot::Mutex;
use pin_project_lite::pin_project;
use rustc_hash::FxHashMap;
use smg_worker::load::capacity::WorkerCapacity;
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    task::futures::TaskLocalFuture,
    time::error::Elapsed,
};
use tower::{Layer, Service};
use tracing::{debug, info, warn};

use super::{
    body_timeout::RequestBodyTimeouts,
    edge_body::{BodyDuties, Permit},
    tenant_resolution::{restamp_accepted_at, AcceptedAt},
    token_bucket::TokenBucket,
    ADMISSION_QUEUE_FULL_CODE, ADMISSION_QUEUE_FULL_STATUS, ADMISSION_QUEUE_TIMEOUT_CODE,
    ADMISSION_QUEUE_TIMEOUT_STATUS, SHED_RETRY_AFTER_SECS,
};
use crate::{
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::{lora, placement, snapshot::WorkerRegistry},
        error::create_error,
        inference_pool::{scope_of_meta, InferencePoolScope},
    },
    server::AppState,
};

struct OuterPermit(Option<TokenPermit>, bool);

impl OuterPermit {
    fn scope(p: TokenPermit, defer: bool) -> Cell<Option<Self>> {
        let o = Self(Some(p), false);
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
type ModelGate = (Arc<TokenBucket>, OnceLock<Arc<Semaphore>>);

fn scale_bound(sum: u64, gw: NonZeroU32) -> usize {
    let q = (u128::from(sum) * 9) / (10 * u128::from(gw.get()));
    usize::try_from(q.max(1)).unwrap_or(usize::MAX)
}

struct BoundInputs {
    window_sum: Option<u64>,
    model_sums: Vec<(Arc<str>, u64)>,
    gateways: NonZeroU32,
    spec_holds: bool,
    labeled_pools: bool,
    applied: usize,
}

/// Keeps `TokenBucket` and `smg_admission_inflight_limit` aligned with server windows.
pub(crate) struct AutoAdmissionBound {
    bucket: Arc<TokenBucket>,
    fallback: usize,
    state: Mutex<BoundInputs>,
    per_model: ArcSwapOption<FxHashMap<Arc<str>, Arc<ModelGate>>>,
    capacity: OnceLock<Arc<WorkerCapacity>>,
}

impl AutoAdmissionBound {
    pub(crate) fn new(bucket: Arc<TokenBucket>, fallback: usize) -> Arc<Self> {
        Arc::new(Self {
            bucket,
            fallback,
            state: Mutex::new(BoundInputs {
                window_sum: None,
                model_sums: Vec::new(),
                gateways: NonZeroU32::MIN,
                spec_holds: false,
                labeled_pools: false,
                applied: fallback,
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

    fn sync_models(&self, s: &BoundInputs, off: bool) {
        let prev = self.per_model.load();
        if prev.is_none() && (off || s.model_sums.is_empty()) {
            return;
        }
        let (mut map, mut changed) = (FxHashMap::default(), false);
        for (m, sum) in s.model_sums.iter().filter(|(_, n)| !off && *n > 0) {
            let b = scale_bound(*sum, s.gateways);
            let g = match prev.as_deref().and_then(|p| p.get(m)) {
                Some(g) => Arc::clone(g),
                None => {
                    changed = true;
                    Arc::new((Arc::new(TokenBucket::new(b, 0)), OnceLock::new()))
                }
            };
            g.0.set_capacity(b);
            map.insert(Arc::clone(m), g);
        }
        if !changed && prev.as_deref().map_or(0, FxHashMap::len) == map.len() {
            return;
        }
        let next = (!map.is_empty()).then(|| Arc::new(map));
        self.per_model.store(next.clone());
        for (m, g) in prev.as_deref().into_iter().flatten() {
            if !next.as_deref().is_some_and(|n| n.contains_key(m)) {
                g.0.set_capacity(usize::MAX);
            }
        }
    }

    fn update(&self, mutate: impl FnOnce(&mut BoundInputs)) {
        let (old, next, sum, gateways, spec_holds, labeled_pools) = {
            let mut s = self.state.lock();
            mutate(&mut s);
            let off = s.spec_holds || s.labeled_pools;
            let next = match s.window_sum {
                Some(sum) if !off && sum > 0 => scale_bound(sum, s.gateways),
                _ => self.fallback,
            };
            self.sync_models(&s, off);
            if next == s.applied {
                return;
            }
            let old = std::mem::replace(&mut s.applied, next);
            self.bucket.set_capacity(next);
            Metrics::set_admission_inflight_limit(next);
            (
                old,
                next,
                s.window_sum,
                s.gateways.get(),
                s.spec_holds,
                s.labeled_pools,
            )
        };
        info!(old, new = next, reported_window_sum = ?sum, gateways, spec_holds, labeled_pools, "Admission bound updated");
    }

    fn gate_for(
        &self,
        ctx: &crate::app_context::AppContext,
        meta: &super::RouteRequestMeta,
        model: &str,
        lora_ok: bool,
    ) -> Option<Arc<ModelGate>> {
        let map = self.per_model.load();
        let map = map.as_deref()?;
        let reg = &ctx.worker_registry;
        let find = |id: &str| {
            map.get(id)
                .or_else(|| map.get(reg.resolve_model_alias(id)?.as_ref()))
                .cloned()
        };
        find(model).or_else(|| {
            let (base, a) = lora_ok.then(|| model.rsplit_once(':')).flatten()?;
            let pool = scope_of_meta(Some(meta)).map(InferencePoolScope::key);
            let ok = !a.trim().is_empty() && !reg.contains_model(model);
            (ok && lora::has_sglang_grpc(reg, ctx.router_config.enable_igw, pool, base))
                .then(|| find(base))?
        })
    }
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
    lora_ok: bool,
    work: F,
) -> impl Future<Output = Response> {
    let ctx = &state.context;
    let work = placement::watched(&ctx.policy_registry, work);
    let b = ctx.auto_bound.as_deref();
    let state = if let Some(g) = b.and_then(|b| b.gate_for(ctx, meta, model, lora_ok)) {
        let _ = OUTER.try_with(|c| c.take().map(|mut o| o.0 = None));
        let rc = &ctx.router_config;
        match TokenPermit::try_acquire(Arc::clone(&g.0), 1.0) {
            Ok(p) => {
                Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
                ModelWait::Permit(p)
            }
            Err(()) if rc.queue_size == 0 => ModelWait::Shed(None),
            Err(()) => {
                let slots = g.1.get_or_init(|| Arc::new(Semaphore::new(rc.queue_size)));
                match Arc::clone(slots).try_acquire_owned() {
                    Ok(slot) => {
                        let acc = meta.extension::<AcceptedAt>().cloned();
                        let w = Duration::from_secs(rc.queue_timeout_secs);
                        ModelWait::Wait(Box::pin(async move {
                            let _q = QueueDepthGuard::enter();
                            let res = TokenPermit::acquire_timeout(Arc::clone(&g.0), 1.0, w).await;
                            drop((_q, slot));
                            let p =
                                res.map_err(|_| Some(metrics_labels::ADMISSION_REJECTED_TIMEOUT))?;
                            acc.iter().for_each(AcceptedAt::restamp);
                            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
                            Ok(p)
                        }))
                    }
                    Err(_) => ModelWait::Shed(Some(metrics_labels::ADMISSION_REJECTED_FULL)),
                }
            }
        }
    } else {
        if b.is_some() {
            let _ = OUTER.try_with(|c| c.set(c.take().map(OuterPermit::counted)));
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
}

impl TokenPermit {
    fn try_acquire(token_bucket: Arc<TokenBucket>, tokens: f64) -> Result<Self, ()> {
        token_bucket.try_acquire(tokens)?;
        Metrics::record_admission_inflight_acquired();
        Ok(Self {
            token_bucket,
            tokens,
        })
    }

    async fn acquire_timeout(
        token_bucket: Arc<TokenBucket>,
        tokens: f64,
        timeout: Duration,
    ) -> Result<Self, Elapsed> {
        token_bucket.acquire_timeout(tokens, timeout).await?;
        Metrics::record_admission_inflight_acquired();
        Ok(Self {
            token_bucket,
            tokens,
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
/// the bucket is empty; with no bucket configured, requests pass through.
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
        let defer = self.app_state.context.auto_bound.is_some();
        if let Ok(permit) = TokenPermit::try_acquire(Arc::clone(token_bucket), 1.0) {
            debug!("Acquired token immediately");
            return ConcurrencyLimitFuture::Admitted {
                inner: OUTER.scope(OuterPermit::scope(permit, defer), self.inner.call(request)),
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
                defer,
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
    defer: bool,
) -> Result<Response, Infallible>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    debug!("No tokens available, waiting in admission queue");
    let permit_result = {
        let _queued = QueueDepthGuard::enter();
        TokenPermit::acquire_timeout(token_bucket, 1.0, queue_timeout).await
    };
    // Neither an admitted request nor a refused one that still sends its body is a waiter.
    drop(slot);
    match permit_result {
        Ok(permit) => {
            debug!("Acquired token from queue");
            // The limit on waiting before worker selection starts here, excluding queue time.
            restamp_accepted_at(request.extensions_mut());
            let mut s =
                std::pin::pin!(OUTER.scope(OuterPermit::scope(permit, defer), route.call(request)));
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
