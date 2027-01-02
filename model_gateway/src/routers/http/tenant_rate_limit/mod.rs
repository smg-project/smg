//! Each HTTP router reserves once per logical request before any dispatch and resolves once on the
//! converged response; a streamed success keeps its estimate.

use axum::{
    body::{to_bytes, Body},
    response::Response,
};

use super::token_estimate::usage_from_body;
pub(crate) use super::token_estimate::TenantCharge;
use crate::{
    middleware::{edge_body::BodyDuties, TenantRequestMeta},
    rate_limit::{RateLimitManager, ReservationAttachment},
    routers::{
        common::{
            rate_limit_cell::RateLimitCell, retry::mark_non_retryable, stream::GuardedStream,
        },
        error,
    },
};

pub(crate) struct TenantReservation {
    cell: RateLimitCell,
    samples_per_prompt: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct TenantEstimate<'a> {
    manager: &'a RateLimitManager,
    tenant_meta: &'a TenantRequestMeta,
    pub(crate) estimated_input_tokens: u32,
    samples_per_prompt: u32,
}

pub(crate) fn estimate<'a, T: TenantCharge>(
    manager: Option<&'a RateLimitManager>,
    tenant_meta: Option<&'a TenantRequestMeta>,
    request: &T,
    routing_text: Option<&str>,
) -> Option<TenantEstimate<'a>> {
    Some(TenantEstimate {
        manager: manager?,
        tenant_meta: tenant_meta?,
        estimated_input_tokens: request.estimated_input_tokens(routing_text),
        samples_per_prompt: request.samples_per_prompt(),
    })
}

/// Every attempt dispatches under this one reservation; a denial is the request's answer and is
/// never retried.
pub(crate) async fn reserve(
    estimate: Option<TenantEstimate<'_>>,
    model_id: &str,
) -> (Option<TenantReservation>, Option<Response>) {
    let Some(estimate) = estimate else {
        return (None, None);
    };
    let cell = RateLimitCell::new();
    match cell
        .reserve(
            estimate.manager,
            estimate.tenant_meta,
            model_id,
            estimate.estimated_input_tokens,
        )
        .await
    {
        Ok(()) => (
            Some(TenantReservation {
                cell,
                samples_per_prompt: estimate.samples_per_prompt,
            }),
            None,
        ),
        Err(mut denied) => {
            mark_non_retryable(&mut denied);
            (None, Some(denied))
        }
    }
}

/// `max_body_bytes` is the bound the router read the buffered answer under, or `usize::MAX` for a
/// router that holds the body whole already.
pub(crate) async fn resolve(
    reservation: Option<&TenantReservation>,
    route: &str,
    is_stream: bool,
    response: Response,
    max_body_bytes: usize,
) -> Response {
    let Some(TenantReservation {
        cell,
        samples_per_prompt,
    }) = reservation
    else {
        return response;
    };
    if !response.status().is_success() {
        cell.close_unsettled().await;
        return response;
    }
    if is_stream {
        return match cell.take_for_streaming_handoff() {
            Some(handle) => hold_in_body(response, ReservationAttachment::new(handle)),
            None => response,
        };
    }

    // The buffered answer is already in memory, read capped at the same
    // limit (`Router::forward_worker_response`): this takes the bytes back.
    let (parts, body) = response.into_parts();
    let bytes = match to_bytes(body, max_body_bytes).await {
        Ok(bytes) => bytes,
        Err(e) => {
            cell.close_unsettled().await;
            let answer = error::internal_error(
                "read_response_body_failed",
                format!("Failed to get response body: {e}"),
            );
            return BodyDuties::replace(parts, answer);
        }
    };
    match usage_from_body(route, *samples_per_prompt, &bytes) {
        Some(usage) => cell.settle(usage).await,
        None => cell.close_unsettled().await,
    }
    Response::from_parts(parts, Body::from(bytes))
}

fn hold_in_body(response: Response, attachment: ReservationAttachment) -> Response {
    let (parts, body) = response.into_parts();
    let body = Body::from_stream(GuardedStream::new(body.into_data_stream(), attachment));
    Response::from_parts(parts, body)
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/http/tenant_rate_limit/tests.rs"]
mod tests;
