//! When enabled on protected routes, run after tenant resolution so the clamp sees
//! `RouteRequestMeta` and before the handler so it can watch the permit's preemption token
//! in request extensions.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use axum::{
    body::Body,
    extract::State,
    http::{Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use smg_auth::RequestId;
use tokio_util::sync::CancellationToken;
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
    /// Header carried a non-empty value that didn't name a known class.
    unknown: bool,
}

/// Clamp the requested class to the tenant's `max_class` to prevent self-promotion.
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

pub async fn priority_admission_middleware(
    State(state): State<Arc<SchedulerState>>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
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

    // Check rate before taking a slot. Count rejections in `smg_http_rate_limit_total`
    // without also counting a scheduler rejection.
    if let Some(bucket) = &state.rate_limiter {
        if bucket.try_take(1.0).is_err() {
            Metrics::record_http_rate_limit(metrics_labels::RATE_LIMIT_REJECTED);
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
            // Exclude the separately timed queue wait from the wait before worker selection.
            restamp_accepted_at(req.extensions_mut());
            let mut response = next.run(req).await;
            // `PreemptionGuard` tags a pre-response 503. Preemption after 200 headers but before
            // the first byte truncates the body and can't add the tag, so an untagged 200 counts
            // as admitted. Use the preemptor's `smg_scheduler_preemption_total` for actual counts.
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
            SchedulerError::from(reason).into_response()
        }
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
