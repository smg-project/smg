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
use smg_worker::load::capacity::WorkerCapacity;
use tokio::{
    sync::{watch, OwnedSemaphorePermit, Semaphore},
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

struct BoundInputs {
    window_sum: Option<u64>,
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
    capacity: OnceLock<Arc<WorkerCapacity>>,
    hold_room: OnceLock<TokenBucket>,
}

impl AutoAdmissionBound {
    pub(crate) fn new(bucket: Arc<TokenBucket>, fallback: usize) -> Arc<Self> {
        let spec_holds = bucket.is_bypassed();
        Arc::new(Self {
            bucket,
            fallback,
            state: Mutex::new(BoundInputs {
                window_sum: None,
                gateways: NonZeroU32::MIN,
                spec_holds,
                labeled_pools: false,
                applied: if spec_holds { 0 } else { fallback },
            }),
            capacity: OnceLock::new(),
            hold_room: OnceLock::new(),
        })
    }

    pub(crate) fn watch_workers(self: &Arc<Self>, registry: Arc<WorkerRegistry>) {
        let weak = Arc::downgrade(self);
        let cap = WorkerCapacity::spawn_windows(registry, move |sum| {
            if let Some(this) = weak.upgrade() {
                this.update(|s| s.window_sum = sum);
            }
        });
        let _ = self.capacity.set(cap);
    }

    pub(crate) fn watch_controller(
        self: &Arc<Self>,
        mut bounds: watch::Receiver<(u32, Option<u64>)>,
        hold_room: Option<TokenBucket>,
    ) {
        let _ = hold_room.map(|room| self.hold_room.set(room));
        let weak = Arc::downgrade(self);
        let apply = move |(gw, sum)| {
            weak.upgrade()?.update(|s| {
                (s.window_sum, s.gateways) = (sum, NonZeroU32::new(gw).unwrap_or(s.gateways));
            });
            Some(())
        };
        let _ = apply(*bounds.borrow_and_update());
        #[expect(clippy::disallowed_methods, reason = "exits on drop or Link close")]
        tokio::spawn(async move {
            while bounds.changed().await.is_ok() && apply(*bounds.borrow_and_update()).is_some() {}
        });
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
            let next = match s.window_sum {
                _ if s.spec_holds => 0,
                Some(sum) if !s.labeled_pools && sum > 0 => usize::try_from(
                    ((u128::from(sum) * 9) / (10 * u128::from(s.gateways.get()))).max(1),
                )
                .unwrap_or(usize::MAX),
                _ => self.fallback,
            };
            if next == s.applied {
                return;
            }
            let old = std::mem::replace(&mut s.applied, next);
            let cap = if next == 0 { self.fallback } else { next };
            let old_cap = if old == 0 { self.fallback } else { old };
            if let Some(h) = self.hold_room.get().filter(|_| cap < old_cap) {
                h.set_capacity(cap.saturating_sub(1));
            }
            let _ = self.bucket.set_bound(cap, Some(next == 0));
            if let Some(h) = self.hold_room.get().filter(|_| cap > old_cap) {
                h.set_capacity(cap.saturating_sub(1));
            }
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
