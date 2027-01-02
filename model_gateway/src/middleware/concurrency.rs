//! Token bucket admission with optional queuing. Queued request bodies stay unread until admission.

use std::{
    convert::Infallible,
    future::Future,
    num::NonZeroU32,
    pin::Pin,
    sync::{Arc, OnceLock},
    task::{ready, Context, Poll},
    time::Duration,
};

use axum::{
    body::Body,
    extract::Request,
    http::{header::RETRY_AFTER, HeaderValue, StatusCode},
    response::Response,
};
use futures_util::future::BoxFuture;
use parking_lot::Mutex;
use pin_project_lite::pin_project;
use smg_worker::load::{
    capacity::{serving_window, ServingWindow, WorkerCapacity},
    state::LoadReceiver,
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    task::JoinHandle,
    time::error::Elapsed,
};
use tower::{Layer, Service};
use tracing::{debug, info, warn};

use super::{
    body_timeout::RequestBodyTimeouts,
    edge_body::{BodyDuties, Permit},
    tenant_resolution::restamp_accepted_at,
    token_bucket::TokenBucket,
    ADMISSION_QUEUE_FULL_CODE, ADMISSION_QUEUE_FULL_STATUS, ADMISSION_QUEUE_TIMEOUT_CODE,
    ADMISSION_QUEUE_TIMEOUT_STATUS, SHED_RETRY_AFTER_SECS,
};
use crate::{
    config::RouterConfig,
    observability::metrics::{metrics_labels, Metrics},
    routers::{common::snapshot::WorkerRegistry, error::create_error},
    server::AppState,
};

const KV_HIGH_WATER: u16 = 800;
const KV_TARGET: u16 = 750;
const KV_LOW_WATER: u16 = 650;
const KV_FLOOR_PER_WORKER: u64 = 4;
// +20% per step: 0.65 * 1.20 = 0.78 stays below the 0.80 high-water mark.
const KV_RECOVERY_DIVISOR: u64 = 5;
const KV_TICK_COOLDOWN: Duration = Duration::from_millis(500);

struct BoundInputs {
    window_sum: Option<u64>,
    kv_bound: Option<u64>,
    gateways: NonZeroU32,
    spec_holds: bool,
    labeled_pools: bool,
    applied: usize,
}

fn step_kv(cur: Option<u64>, (obs, active): (u16, u64), slot: u64, floor: u64) -> Option<u64> {
    let cur = cur.map(|c| c.clamp(floor, slot));
    let next = if obs >= KV_HIGH_WATER {
        let raw = u128::from(active) * u128::from(KV_TARGET) / u128::from(obs);
        let target = u64::try_from(raw).unwrap_or(u64::MAX).clamp(floor, slot);
        cur.map_or(target, |c| if target < c { c.midpoint(target) } else { c })
    } else if obs < KV_LOW_WATER {
        let c = cur?;
        c.saturating_add((c / KV_RECOVERY_DIVISOR).max(1))
    } else {
        cur?
    };
    (next < slot).then_some(next)
}

/// Keeps `TokenBucket` and `smg_admission_inflight_limit` aligned with server windows and KV load.
pub(crate) struct AutoAdmissionBound {
    bucket: Arc<TokenBucket>,
    fallback: usize,
    state: Mutex<BoundInputs>,
    capacity: OnceLock<Arc<WorkerCapacity>>,
    kv_task: OnceLock<JoinHandle<()>>,
}

impl Drop for AutoAdmissionBound {
    fn drop(&mut self) {
        if let Some(task) = self.kv_task.get() {
            task.abort();
        }
    }
}

impl AutoAdmissionBound {
    pub(crate) fn new(bucket: Arc<TokenBucket>, fallback: usize) -> Arc<Self> {
        let spec_holds = bucket.is_bypassed();
        Arc::new(Self {
            bucket,
            fallback,
            state: Mutex::new(BoundInputs {
                window_sum: None,
                kv_bound: None,
                gateways: NonZeroU32::MIN,
                spec_holds,
                labeled_pools: false,
                applied: if spec_holds { 0 } else { fallback },
            }),
            capacity: OnceLock::new(),
            kv_task: OnceLock::new(),
        })
    }

    pub(crate) fn watch_workers(
        self: &Arc<Self>,
        registry: Arc<WorkerRegistry>,
        loads: Option<LoadReceiver>,
    ) {
        let weak = Arc::downgrade(self);
        let cap = WorkerCapacity::spawn_windows(Arc::clone(&registry), move |sum| {
            if let Some(this) = weak.upgrade() {
                this.update(|s| s.window_sum = sum);
            }
        });
        if self.capacity.set(cap).is_err() {
            return;
        }
        let Some(mut rx) = loads else { return };
        let sw = serving_window(&registry, Some(&rx.borrow_and_update().clone()));
        let (mut cool, mut idle) = (sw.is_some_and(|w| w.kv.is_some()), self.apply_kv(sw));
        let (weak_b, weak_r) = (Arc::downgrade(self), Arc::downgrade(&registry));
        #[expect(clippy::disallowed_methods, reason = "aborted on drop")]
        let task = tokio::spawn(async move {
            loop {
                if std::mem::replace(&mut cool, true) {
                    tokio::time::sleep(KV_TICK_COOLDOWN).await;
                }
                let ok = if idle {
                    rx.has_changed().is_ok()
                } else {
                    rx.changed().await.is_ok()
                };
                let snap = ok.then(|| rx.borrow_and_update().clone());
                match weak_b.upgrade().zip(weak_r.upgrade()) {
                    Some((this, reg)) => {
                        idle = this.apply_kv(serving_window(&reg, snap.as_deref()));
                    }
                    None => break,
                }
                if !ok {
                    break;
                }
            }
        });
        let _ = self.kv_task.set(task);
    }

    fn apply_kv(&self, serving: Option<ServingWindow>) -> bool {
        let mut idle = false;
        self.update(|s| {
            s.window_sum = serving.map(|w| w.window_sum).filter(|&w| w > 0);
            s.kv_bound = serving.filter(|w| w.window_sum > 0).and_then(|w| {
                let slot = ((u128::from(w.window_sum) * 9) / 10).max(1) as u64;
                let floor = (u64::from(w.workers) * KV_FLOOR_PER_WORKER).clamp(1, slot);
                w.kv.and_then(|kv| step_kv(s.kv_bound, kv, slot, floor))
            });
            idle = !s.spec_holds
                && !s.labeled_pools
                && s.kv_bound.is_some()
                && serving.is_some_and(|w| w.kv == Some((0, 0)));
        });
        idle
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

    fn update(&self, mutate: impl FnOnce(&mut BoundInputs)) {
        let (old, next, sum, gateways, spec_holds, labeled_pools) = {
            let mut s = self.state.lock();
            mutate(&mut s);
            if s.spec_holds || s.labeled_pools || s.window_sum.unwrap_or(0) == 0 {
                s.kv_bound = None;
            }
            let next = match s.window_sum {
                _ if s.spec_holds => 0,
                Some(sum) if !s.labeled_pools && sum > 0 => {
                    let slot_raw = u128::from(sum) * 9 / 10;
                    s.kv_bound = s.kv_bound.filter(|&c| c < slot_raw.max(1) as u64);
                    let eff = s.kv_bound.map_or(slot_raw, u128::from);
                    usize::try_from((eff / u128::from(s.gateways.get())).max(1))
                        .unwrap_or(usize::MAX)
                }
                _ => self.fallback,
            };
            if next == s.applied {
                return;
            }
            let old = std::mem::replace(&mut s.applied, next);
            let cap = if next == 0 { self.fallback } else { next };
            let _ = self.bucket.set_bound(cap, Some(next == 0));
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
        if let Ok(permit) = TokenPermit::try_acquire(Arc::clone(token_bucket), 1.0) {
            debug!("Acquired token immediately");
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
            return ConcurrencyLimitFuture::Admitted {
                inner: self.inner.call(request),
                permit: Some(permit),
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
                queue.queue_timeout,
                timeouts,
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
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_ALLOWED);
            // The limit on waiting before worker selection starts here, excluding queue time.
            restamp_accepted_at(request.extensions_mut());
            let Ok(mut response) = route.call(request).await;
            hand_permit(&mut response, permit);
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
        Admitted { #[pin] inner: F, permit: Option<TokenPermit> },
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
            ConcurrencyLimitProj::Admitted { inner, permit } => {
                let Ok(mut response) = ready!(inner.poll(cx));
                if let Some(permit) = permit.take() {
                    hand_permit(&mut response, permit);
                }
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
