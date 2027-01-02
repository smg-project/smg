//! Run after tenant resolution so the clamp sees `RouteRequestMeta`, and before the handler so it
//! can watch the permit's preemption token.

use std::{
    convert::Infallible,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    task::{Context, Poll},
};

use axum::{
    body::Body,
    extract::State,
    http::{Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures_util::future::{BoxFuture, Either};
use smg_auth::RequestId;
use tokio_util::sync::CancellationToken;
use tower::{Layer, Service};
use tracing::trace;

use super::{
    metrics as sched_metrics, state::SchedulerState, AdmitOutcome, Class, RejectionReason,
    SchedulerError, SchedulerPermit, HEADER_X_SMG_PREEMPTED, PRIORITY_HEADER,
};
use crate::{
    middleware::{edge_body::BodyDuties, tenant_resolution::restamp_accepted_at, RouteRequestMeta},
    observability::metrics::{metrics_labels, Metrics},
    tenant::TenantKey,
};

/// Client `x-request-id` values may repeat. Keep them for logs and use unique admission IDs.
static NEXT_ADMISSION_ID: AtomicU64 = AtomicU64::new(0);

fn next_registry_id() -> RequestId {
    let n = NEXT_ADMISSION_ID.fetch_add(1, Ordering::Relaxed);
    RequestId(format!("sched-{n}"))
}

struct ResolvedPriority {
    effective: Class,
    requested: Class,
    unknown: bool,
}

fn resolve_priority(
    req: &Request<Body>,
    state: &SchedulerState,
    tenant: &TenantKey,
) -> ResolvedPriority {
    let raw = req
        .headers()
        .get(PRIORITY_HEADER)
        .and_then(|h| h.to_str().ok());
    let requested = raw.map(Class::parse_header).unwrap_or(Class::Default);
    let unknown = raw.map(str::trim).is_some_and(|v| {
        !v.is_empty() && !v.eq_ignore_ascii_case("default") && requested == Class::Default
    });
    let max_class = state.resolver.policy(tenant).max_class;
    ResolvedPriority {
        effective: requested.min(max_class),
        requested,
        unknown,
    }
}

fn rejection_outcome(reason: RejectionReason) -> &'static str {
    match reason {
        RejectionReason::QueueFull => sched_metrics::outcome::REJECTED_QUEUE_FULL,
        RejectionReason::QueueTimeout => sched_metrics::outcome::REJECTED_QUEUE_TIMEOUT,
        RejectionReason::Preempted => sched_metrics::outcome::PREEMPTED,
        RejectionReason::ClientCancelled => sched_metrics::outcome::CLIENT_CANCELLED,
    }
}

async fn run_priority_admission<S>(
    state: Arc<SchedulerState>,
    mut req: Request<Body>,
    mut next: S,
) -> Response
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    let tenant = req
        .extensions()
        .get::<RouteRequestMeta>()
        .map(|m| m.tenant_key().clone())
        .unwrap_or_else(|| TenantKey::new("anonymous"));
    let resolved = resolve_priority(&req, &state, &tenant);
    let class = resolved.effective;

    if resolved.unknown {
        sched_metrics::record_unknown_priority(state.tenant_labels.intern(tenant.as_str()));
    }
    if class < resolved.requested {
        sched_metrics::record_clamp(
            resolved.requested,
            class,
            state.tenant_labels.intern(tenant.as_str()),
        );
    }

    if let Some(bucket) = &state.rate_limiter {
        if bucket.try_take(1.0).is_err() {
            // Counted as a rate-limit refusal only, not as a scheduler rejection.
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_REJECTED);
            state.refused_body.discard_refused(req).await;
            return SchedulerError::QueueFull.into_response();
        }
    }

    let request_id = next_registry_id();

    // Axum gives no disconnect signal before `next.run`. The queue timeout bounds the wait,
    // and dropping the response future while queued runs `QueuedWait` cleanup.
    let cancel = CancellationToken::new();

    match state.scheduler.admit(class, request_id, cancel).await {
        AdmitOutcome::Admitted(permit) => {
            req.extensions_mut().insert(permit.cancel_token());
            restamp_accepted_at(req.extensions_mut());
            let mut response = match next.call(req).await {
                Ok(response) => response,
                Err(err) => match err {},
            };
            // Preemption after 200 headers but before the first byte cannot add the tag, so an
            // untagged 200 counts as admitted.
            let outcome = if response.headers().contains_key(HEADER_X_SMG_PREEMPTED) {
                sched_metrics::outcome::PREEMPTED
            } else {
                sched_metrics::outcome::ADMITTED
            };
            sched_metrics::record_admit(class, outcome);
            trace!(
                scheduler.class = class.as_str(),
                scheduler.requested_class = resolved.requested.as_str(),
                scheduler.tenant = %tenant,
                scheduler.admit_outcome = outcome,
                "scheduler admission decision"
            );
            carry_permit(&mut response, permit);
            response
        }
        AdmitOutcome::Rejected(reason) => {
            let outcome = rejection_outcome(reason);
            sched_metrics::record_admit(class, outcome);
            trace!(
                scheduler.class = class.as_str(),
                scheduler.requested_class = resolved.requested.as_str(),
                scheduler.tenant = %tenant,
                scheduler.admit_outcome = outcome,
                "scheduler admission decision"
            );
            state.refused_body.discard_refused(req).await;
            SchedulerError::from(reason).into_response()
        }
    }
}

pub async fn priority_admission_middleware(
    State(state): State<Arc<SchedulerState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    run_priority_admission(state, req, next).await
}

/// Optional priority-admission layer keeping `S` unnested in a single `ServiceBuilder` stack.
#[derive(Clone)]
pub(crate) struct PriorityAdmissionLayer(pub(crate) Option<Arc<SchedulerState>>);

impl<S> Layer<S> for PriorityAdmissionLayer {
    type Service = PriorityAdmissionService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        PriorityAdmissionService {
            inner,
            state: self.0.clone(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct PriorityAdmissionService<S> {
    inner: S,
    state: Option<Arc<SchedulerState>>,
}

impl<S> Service<Request<Body>> for PriorityAdmissionService<S>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = Infallible;
    type Future = Either<S::Future, BoxFuture<'static, Result<Response, Infallible>>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: Request<Body>) -> Self::Future {
        let Some(state) = &self.state else {
            return Either::Left(self.inner.call(req));
        };
        let clone = self.inner.clone();
        let ready = std::mem::replace(&mut self.inner, clone);
        let state = Arc::clone(state);
        Either::Right(Box::pin(async move {
            Ok(run_priority_admission(state, req, ready).await)
        }))
    }
}

/// The edge normally marks TTFT on the first data frame and holds the slot until body end or
/// drop. Release here for a local preemption 503 so the edge won't truncate it like a preempted
/// 200, even if the Messages layer rebuilds the body and keeps the extensions. A relayed header
/// on any other status keeps the permit on the body, so a preempted 200 is still cut. Before the
/// first frame, only local preemption can make the handle ineligible.
fn carry_permit(response: &mut Response, permit: SchedulerPermit) {
    if response.status() == StatusCode::SERVICE_UNAVAILABLE
        && response.headers().contains_key(HEADER_X_SMG_PREEMPTED)
        && !permit.is_preemptible()
    {
        drop(permit);
        return;
    }
    BodyDuties::hand(response, |duties| {
        duties.permit = Some(Box::new(permit));
    });
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/admission/permit_tests.rs"]
mod permit_tests;

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/admission/priority_tests.rs"]
mod priority_tests;
