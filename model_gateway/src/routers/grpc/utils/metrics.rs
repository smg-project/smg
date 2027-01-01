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
                NO_PLAN_BOUND_CODE, PREEMPTED_CODE,
            },
        },
        error::{extract_error_code_from_response, is_admission_refusal, is_client_fault},
        grpc::common::{
            responses::{history, utils},
            stages::SELECTION_QUEUE_TIMEOUT_ERROR_CODE,
        },
        PD_PREFILL_QUEUE_FULL, PD_PREFILL_QUEUE_TIMEOUT,
    },
};

pub(crate) fn route_to_endpoint(route: &str) -> &'static str {
    match route {
        "/v1/chat/completions" => metrics_labels::ENDPOINT_CHAT,
        "/generate" => metrics_labels::ENDPOINT_GENERATE,
        "/v1/completions" => metrics_labels::ENDPOINT_COMPLETIONS,
        "/v1/rerank" => metrics_labels::ENDPOINT_RERANK,
        "/v1/embeddings" => metrics_labels::ENDPOINT_EMBEDDINGS,
        "/v1/classify" => metrics_labels::ENDPOINT_CLASSIFY,
        "/v1/responses" => metrics_labels::ENDPOINT_RESPONSES,
        "/v1/decisions" => metrics_labels::ENDPOINT_DECISIONS,
        "/v1/systemone" => metrics_labels::ENDPOINT_SYSTEMONE,
        "/v1/messages" => metrics_labels::ENDPOINT_MESSAGES,
        "/v1/interactions" => metrics_labels::ENDPOINT_INTERACTIONS,
        "/v1/audio/transcriptions" => metrics_labels::ENDPOINT_AUDIO_TRANSCRIPTIONS,
        _ => "other",
    }
}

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
/// unavailable (unhealthy or behind an open circuit breaker), the overload
/// shed, a wait past the selection queue's bound, or preemption. The gateway's other
/// self-made 503s, `no_compatible_pd_pair` and `no_media_ref_capable_worker`,
/// are left out on purpose: they are configuration and capability
/// mismatches that no wait clears (no `Retry-After`), not the capacity
/// refusals this label names, and they keep their class by status until
/// one of their own is decided. So does the 501 for a request of a kind the
/// policy spec in force binds no plan for (`no_policy_plan_for_model`): a
/// verdict on the spec that no wait clears either.
const GATEWAY_REFUSAL_CODES: &[&str] = &[
    NO_AVAILABLE_WORKERS_CODE,
    WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
    SELECTION_QUEUE_TIMEOUT_ERROR_CODE,
    PREEMPTED_CODE,
];

/// A media failure counts as the request's error whatever its status: a host a client names must
/// not count as a backend's failure.
pub(crate) fn error_type_for_response(response: &Response) -> &'static str {
    let code = extract_error_code_from_response(response);
    if is_admission_refusal(code) {
        return metrics_labels::ERROR_RATE_LIMIT;
    }
    if GATEWAY_REFUSAL_CODES.contains(&code) {
        return metrics_labels::ERROR_UNAVAILABLE;
    }
    if code == CONSTRAINT_FAILED_CODE {
        return metrics_labels::ERROR_CONSTRAINT;
    }
    if MediaErrorCode::parse(code).is_some()
        || is_client_fault(response)
        || matches!(
            code,
            utils::PREVIOUS_RESPONSE_NOT_FOUND_CODE
                | history::CONVERSATION_NOT_FOUND_CODE
                | history::ITEM_NOT_FOUND_CODE
        )
    {
        return metrics_labels::ERROR_VALIDATION;
    }
    error_type_from_status(response.status())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ErrorReason(pub(crate) &'static str);

pub(crate) fn mark_error_reason(response: &mut Response, reason: &'static str) {
    response.extensions_mut().insert(ErrorReason(reason));
}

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
        WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE | PD_PREFILL_QUEUE_FULL | PREEMPTED_CODE => {
            REASON_OVERLOAD_SHED
        }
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
        "get_backend_client_failed" if status == 503 => REASON_ENGINE_UNAVAILABLE,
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
