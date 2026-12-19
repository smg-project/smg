//! Metrics helper functions (shared by HTTP routers and gRPC pipeline).

use axum::response::Response;
use http::StatusCode;
use llm_multimodal::MediaErrorCode;
use smg_external_router::retry::REQUEST_TIMEOUT_CODE;

use super::tonic_ext::CONSTRAINT_FAILED_CODE;
use crate::{
    observability::metrics::{error_reason_from_status, metrics_labels},
    rate_limit::RATE_LIMIT_ERROR_CODE,
    routers::{
        common::{
            attempt_ledger::WORKER_BODY_TOO_LARGE,
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
            placement::{
                MODEL_NOT_FOUND_CODE, NO_AVAILABLE_WORKERS_CODE, NO_MEDIA_REF_CAPABLE_WORKER_CODE,
                NO_PLAN_BOUND_CODE, NO_TRUSTED_WORKERS_CODE,
            },
        },
        error::{extract_error_code_from_response, is_admission_refusal},
        grpc::common::stages::SELECTION_QUEUE_TIMEOUT_ERROR_CODE,
        PD_PREFILL_QUEUE_FULL, PD_PREFILL_QUEUE_TIMEOUT,
    },
};

/// Map route path to endpoint label for metrics
pub(crate) fn route_to_endpoint(route: &str) -> &'static str {
    match route {
        "/v1/chat/completions" => metrics_labels::ENDPOINT_CHAT,
        "/generate" => metrics_labels::ENDPOINT_GENERATE,
        "/v1/completions" => metrics_labels::ENDPOINT_COMPLETIONS,
        "/v1/rerank" => metrics_labels::ENDPOINT_RERANK,
        "/v1/responses" => metrics_labels::ENDPOINT_RESPONSES,
        "/v1/decisions" => metrics_labels::ENDPOINT_DECISIONS,
        "/v1/systemone" => metrics_labels::ENDPOINT_SYSTEMONE,
        "/v1/messages" => metrics_labels::ENDPOINT_MESSAGES,
        "/v1/interactions" => metrics_labels::ENDPOINT_INTERACTIONS,
        "/v1/audio/transcriptions" => metrics_labels::ENDPOINT_AUDIO_TRANSCRIPTIONS,
        _ => "other",
    }
}

/// Map HTTP status code to error type label for metrics.
///
/// A 429 is capacity pushback, counted as the `rate_limit_error` the client
/// reads in the error body, not as an internal error of the router.
pub(crate) fn error_type_from_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 => metrics_labels::ERROR_VALIDATION,
        404 => metrics_labels::ERROR_NO_WORKERS,
        408 | 504 => metrics_labels::ERROR_TIMEOUT,
        429 => metrics_labels::ERROR_RATE_LIMIT,
        500..=599 => metrics_labels::ERROR_BACKEND,
        _ => metrics_labels::ERROR_INTERNAL,
    }
}

/// The codes of the refusals the gateway answers on its own ahead of any
/// worker, each paced by a `Retry-After`: every worker of the model
/// unavailable (unhealthy or behind an open circuit breaker), every worker
/// of the model refused by its certificate, the overload shed, a wait past
/// the selection queue's bound. The gateway's other
/// self-made 503s, `no_compatible_pd_pair` and `no_media_ref_capable_worker`,
/// are left out on purpose: they are configuration and capability
/// mismatches that no wait clears (no `Retry-After`), not the capacity
/// refusals this label names, and they keep their class by status until
/// one of their own is decided. So does the 501 for a request of a kind the
/// policy spec in force binds no plan for (`no_policy_plan_for_model`): a
/// verdict on the spec that no wait clears either.
const GATEWAY_REFUSAL_CODES: &[&str] = &[
    NO_AVAILABLE_WORKERS_CODE,
    NO_TRUSTED_WORKERS_CODE,
    WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
    SELECTION_QUEUE_TIMEOUT_ERROR_CODE,
];

/// The `error_type` label of a response the gateway answers.
///
/// A policy rate limit, full queue or timeout counts as `rate_limit_error`
/// even when its refusal block changes the status. Other capacity refusals
/// in `GATEWAY_REFUSAL_CODES` count as `unavailable` because no worker took
/// the request. The one relay that copies a worker's own code
/// into the response, the Decisions path, counts a worker that answers with
/// one of these codes the same way. A failure of the request's media
/// (a response under one of the [`MediaErrorCode`]s, from the router's own
/// media pipeline or a worker's report) counts as the request's error,
/// `validation_error`, whichever status tells the client what to do about
/// it: a 400 to fix the reference, a 502 to try the host again later; the
/// reference is the request's input, and a host a client names must not
/// count as a backend's failure. Every other response counts by its status
/// through [`error_type_from_status`], the map a worker's status takes at
/// dispatch and after the first chunk alike. The client's `error.type` is
/// untouched: a 503 reads `server_error` as before.
pub(crate) fn error_type_for_response(response: &Response) -> &'static str {
    let code = extract_error_code_from_response(response);
    if is_admission_refusal(code) {
        return metrics_labels::ERROR_RATE_LIMIT;
    }
    if GATEWAY_REFUSAL_CODES.contains(&code) {
        return metrics_labels::ERROR_UNAVAILABLE;
    }
    // The engine could not continue the request under its constraint: the
    // request's outcome, counted on its own (see
    // `TonicStatusExt::constraint_failure_response`).
    if code == CONSTRAINT_FAILED_CODE {
        return metrics_labels::ERROR_CONSTRAINT;
    }
    // The request's media failed (see `TonicStatusExt::media_fault`,
    // `multimodal::processing_failed_response`): the request's error whichever
    // status tells the client what to do about it.
    if MediaErrorCode::parse(code).is_some() {
        return metrics_labels::ERROR_VALIDATION;
    }
    error_type_from_status(response.status())
}

/// Response extension: the `reason` label of the router error this response
/// ends a request with, decided where the cause was known (the worker's
/// status, see `TonicStatusExt::error_reason`) and read where the error is
/// counted (see [`error_reason_for_response`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ErrorReason(pub(crate) &'static str);

/// Carry `reason` on `response` for the router that counts the error.
pub(crate) fn mark_error_reason(response: &mut Response, reason: &'static str) {
    response.extensions_mut().insert(ErrorReason(reason));
}

/// The `reason` label of a response the gateway answers: the cause behind
/// [`error_type_for_response`]'s class, one of the `metrics_labels::REASON_*`
/// values.
///
/// A response made of a worker's status carries the reason the status named
/// ([`ErrorReason`], set by `TonicStatusExt::to_http_error`). Else the
/// gateway's own code names the refusal: a pool with no available worker (the
/// placement's verdict, the HTTP routers' and the prefill side's own words
/// for it), policy admission refusals, overload and a full prefill queue,
/// the bound of the selection queue or of the prefill admission queue, a
/// model nobody serves, the tenant limit, a constraint the engine could not
/// continue under, a pool with no capable worker or a policy spec with no
/// plan of the request's kind, an upstream call that
/// timed out or whose connection failed before or under the call, a worker's
/// answer that could not be read or decoded. A response with no gateway code
/// is a worker's answer relayed as it came, classed by its status; one with
/// another gateway code is the gateway's own: its 429 is a shed of its own
/// (a budget or a cap the gateway holds), its other 4xx the request's fault,
/// its 504 a deadline (the silence verdicts), any other 5xx its own
/// processing.
pub(crate) fn error_reason_for_response(response: &Response) -> &'static str {
    use metrics_labels::*;
    if let Some(ErrorReason(reason)) = response.extensions().get::<ErrorReason>() {
        return reason;
    }
    let status = response.status();
    match extract_error_code_from_response(response) {
        code if is_admission_refusal(code) => REASON_OVERLOAD_SHED,
        // routers/http/router.rs and pd_router.rs answer their empty pools
        // under `no_workers` and `no_prefill_servers`.
        NO_AVAILABLE_WORKERS_CODE | "no_workers" | "no_prefill_servers" => {
            REASON_NO_AVAILABLE_WORKERS
        }
        // Every worker of the model refused by its certificate: a reason of
        // its own, since no worker's recovery clears it.
        NO_TRUSTED_WORKERS_CODE => REASON_NO_TRUSTED_WORKERS,
        WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE | PD_PREFILL_QUEUE_FULL => REASON_OVERLOAD_SHED,
        // A wait past an admission bound inside the gateway: the selection
        // queue's or the prefill admission queue's.
        SELECTION_QUEUE_TIMEOUT_ERROR_CODE | PD_PREFILL_QUEUE_TIMEOUT => {
            REASON_SELECTION_QUEUE_TIMEOUT
        }
        MODEL_NOT_FOUND_CODE => REASON_MODEL_NOT_FOUND,
        RATE_LIMIT_ERROR_CODE => REASON_RATE_LIMITED,
        CONSTRAINT_FAILED_CODE => REASON_CONSTRAINT_FAILED,
        // The disaggregated routers' pair verdict (`no_compatible_pd_pair`),
        // and a policy spec that binds no plan of the request's kind: a
        // configuration verdict like the two before it, and no failure of
        // the gateway's own processing.
        NO_MEDIA_REF_CAPABLE_WORKER_CODE | "no_compatible_pd_pair" | NO_PLAN_BOUND_CODE => {
            REASON_NO_CAPABLE_WORKER
        }
        REQUEST_TIMEOUT_CODE => REASON_DEADLINE,
        // The HTTP router's codes for a worker connection that failed before
        // the call (a connect fault), under it (a reset or a close before the
        // head, filed by the client as a request fault) or under the body
        // (the client's body fault, or the capped read of a buffered answer
        // that ended before the body did).
        "call_upstream_connection_failed"
        | "call_upstream_request_error"
        | "call_upstream_body_error"
        | "read_response_body_failed" => REASON_TRANSPORT_DISCONNECT,
        // The decisions route's code for an answer it could not read, the
        // HTTP router's for one it could not decode or one over the payload
        // limit.
        "invalid_decisions_response" | "call_upstream_decode_error" | WORKER_BODY_TOO_LARGE => {
            REASON_BAD_RESPONSE
        }
        "" => error_reason_from_status(status),
        // Another code of the gateway's own: a 429 under it is a shed of the
        // gateway's (a budget or a cap it holds), never a worker's pushback.
        _ => match status.as_u16() {
            408 | 504 => REASON_DEADLINE,
            429 => REASON_OVERLOAD_SHED,
            400..=499 => REASON_INVALID_REQUEST,
            _ => REASON_INTERNAL,
        },
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/metrics/tests.rs"]
mod tests;
