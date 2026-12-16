use super::*;
use crate::routers::error::error_type_for_status;

#[test]
fn a_429_counts_as_the_rate_limit_error_the_client_reads() {
    let status = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(error_type_from_status(status), "rate_limit_error");
    // The label the counter carries is the type the error body carries.
    assert_eq!(
        error_type_from_status(status),
        error_type_for_status(status)
    );
    // The rest of the map stands.
    for (status, error_type) in [
        (StatusCode::BAD_REQUEST, "validation_error"),
        (StatusCode::NOT_FOUND, "no_workers"),
        (StatusCode::REQUEST_TIMEOUT, "timeout"),
        (StatusCode::GATEWAY_TIMEOUT, "timeout"),
        (StatusCode::INTERNAL_SERVER_ERROR, "backend_error"),
        (StatusCode::SERVICE_UNAVAILABLE, "backend_error"),
        (StatusCode::CONFLICT, "internal_error"),
    ] {
        assert_eq!(error_type_from_status(status), error_type, "{status}");
    }
}

#[test]
fn a_refusal_block_changes_the_status_but_keeps_the_admission_metrics() {
    use crate::routers::error;

    for (status, code) in [
        (StatusCode::FORBIDDEN, "policy_rate_limit_exceeded"),
        (StatusCode::BAD_GATEWAY, "policy_hold_full"),
        (StatusCode::SERVICE_UNAVAILABLE, "policy_hold_timeout"),
    ] {
        let response = error::create_error(status, code, "busy");
        assert_eq!(
            error_type_for_response(&response),
            "rate_limit_error",
            "{code}"
        );
        assert_eq!(
            error_reason_for_response(&response),
            "overload_shed",
            "{code}"
        );
    }
}

/// A worker's report that the engine could not continue the request under
/// its constraint counts as `constraint_error`, under the code the client
/// reads; a 422 of another making keeps the status's class.
#[test]
fn a_constraint_failure_counts_as_a_constraint_error() {
    use smg_grpc_client::constraint_failed_status;

    use crate::routers::{error, grpc::utils::tonic_ext::TonicStatusExt};

    let response = constraint_failed_status("the scheduler aborted the request: Aborted")
        .constraint_failure_response()
        .expect("the report is answered");
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(error_type_for_response(&response), "constraint_error");
    let other = error::create_error(StatusCode::UNPROCESSABLE_ENTITY, "other", "other");
    assert_eq!(error_type_for_response(&other), "internal_error");
}

/// A failure of the request's media counts as the request's error on both
/// paths that answer it before any stream exists, the router's media
/// pipeline and a worker's report, whichever status the client reads: the
/// host's trouble (a 502) as much as the reference the request got wrong
/// (a 400); a 502 of another making keeps the status's class.
#[test]
fn a_failure_of_the_requests_media_counts_as_the_requests_error_whatever_its_status() {
    use std::time::Duration;

    use llm_multimodal::{MediaConnectorError, MultiModalError};

    use crate::routers::{
        error,
        grpc::{multimodal::processing_failed_response, utils::tonic_ext::TonicStatusExt},
    };

    // The router's own pipeline: the host's trouble and the request's fault.
    for (media, status) in [
        (
            MediaConnectorError::Timeout {
                url: "https://media.example/clip.mp4".to_string(),
                budget: Duration::from_secs(30),
            },
            StatusCode::BAD_GATEWAY,
        ),
        (
            MediaConnectorError::UnsupportedScheme("ftp".to_string()),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let failed = anyhow::Error::new(MultiModalError::Media(media))
            .context("Failed to finalize multimodal tracker");
        let response = processing_failed_response(&failed);
        assert_eq!(response.status(), status);
        assert_eq!(error_type_for_response(&response), "validation_error");
    }
    // A worker's report, in the pre-trailer form: answered a 502, counted
    // as the request's.
    let report = tonic::Status::unavailable(
        "media fetch of https://media.example/a.png timed out after 10s",
    );
    let response = report.to_http_error(report.media_code().as_str(), report.message().into());
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(error_type_for_response(&response), "validation_error");
    // A 502 of another making keeps the status's class.
    let other = error::bad_gateway("upstream_failed", "the worker's connection reset");
    assert_eq!(error_type_for_response(&other), "backend_error");
}

/// The reason behind a response's class: the status's own reason when
/// the response was made of a worker's status; else the gateway's code
/// (its refusals, the HTTP router's upstream-call codes, an answer it
/// could not read); else the status, read as a relayed worker's answer
/// when the response carries no gateway code and as the gateway's own
/// when it does.
#[test]
fn a_response_names_the_reason_behind_its_class() {
    use metrics_labels::*;
    use smg_grpc_client::constraint_failed_status;

    use crate::{
        rate_limit::rejection_response,
        routers::{
            common::{overload, placement},
            error,
            grpc::{common::responses::background, utils::tonic_ext::TonicStatusExt},
            prefill_queue_full, prefill_queue_timeout,
        },
    };

    // A worker's status, whatever code the answer is minted under.
    let from_status = |status: tonic::Status| {
        status.to_http_error("start_generation_failed", "failed".to_string())
    };
    for (response, reason) in [
        (
            from_status(tonic::Status::unavailable("draining")),
            REASON_ENGINE_UNAVAILABLE,
        ),
        (
            from_status(tonic::Status::internal("boom")),
            REASON_ENGINE_INTERNAL,
        ),
        (
            from_status(tonic::Status::cancelled("reset")),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            from_status(tonic::Status::resource_exhausted("full")),
            REASON_OVERLOADED,
        ),
        (
            constraint_failed_status("the scheduler aborted the request: Aborted")
                .constraint_failure_response()
                .expect("answered"),
            REASON_CONSTRAINT_FAILED,
        ),
    ] {
        assert_eq!(
            error_reason_for_response(&response),
            reason,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
    // The gateway's own refusals, by their code.
    for (response, reason) in [
        (
            placement::no_available_workers("every worker is down"),
            REASON_NO_AVAILABLE_WORKERS,
        ),
        (
            error::service_unavailable("no_workers", "No available workers"),
            REASON_NO_AVAILABLE_WORKERS,
        ),
        (
            error::service_unavailable("no_prefill_servers", "none"),
            REASON_NO_AVAILABLE_WORKERS,
        ),
        (
            overload::shed_pd_admission("decode-1", "m", 4, 2),
            REASON_OVERLOAD_SHED,
        ),
        (
            overload::refuse_wider_than_decode_window("m", 4, 5),
            REASON_INVALID_REQUEST,
        ),
        (prefill_queue_full(), REASON_OVERLOAD_SHED),
        (
            error::service_unavailable(SELECTION_QUEUE_TIMEOUT_ERROR_CODE, "waited too long"),
            REASON_SELECTION_QUEUE_TIMEOUT,
        ),
        // The prefill admission queue's own bound is a wait of the
        // gateway's, not a worker's pushback (its 429 alone would say so).
        (prefill_queue_timeout(), REASON_SELECTION_QUEUE_TIMEOUT),
        // The gateway's other 429s are sheds of its own budgets and caps.
        (
            error::too_many_requests("multimodal_inflight_budget", "busy"),
            REASON_OVERLOAD_SHED,
        ),
        (background::limit_reached(4), REASON_OVERLOAD_SHED),
        (error::model_not_found("m"), REASON_MODEL_NOT_FOUND),
        (rejection_response(3), REASON_RATE_LIMITED),
        (
            placement::no_media_ref_capable_worker("no vision worker"),
            REASON_NO_CAPABLE_WORKER,
        ),
        (
            error::bad_request("token_ids_logprob_rows_invalid", "invalid lists"),
            REASON_INVALID_REQUEST,
        ),
        (
            error::bad_request("token_ids_logprob_rows_not_supported", "unsupported worker"),
            REASON_NO_CAPABLE_WORKER,
        ),
        (
            error::service_unavailable("no_compatible_pd_pair", "no pair"),
            REASON_NO_CAPABLE_WORKER,
        ),
        // A spec that binds no plan of the request's kind is a
        // configuration verdict too: its 501 alone would read as the
        // gateway's own processing.
        (
            placement::no_plan_bound("m", "pair"),
            REASON_NO_CAPABLE_WORKER,
        ),
        (
            smg_external_router::retry::request_timeout_response("upstream timed out"),
            REASON_DEADLINE,
        ),
        (
            error::bad_gateway("call_upstream_connection_failed", "refused"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        // The client files a reset or a close before the head as a
        // request fault, and a body cut short as a body fault: both are
        // the worker's connection failing under the call.
        (
            error::bad_gateway("call_upstream_request_error", "reset"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            error::internal_error("call_upstream_body_error", "cut"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        // The capped read of a buffered answer: a body that ended before
        // it was whole is the connection's fault, one over the limit the
        // answer's.
        (
            error::bad_gateway("read_response_body_failed", "cut"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            error::bad_gateway("upstream_response_too_large", "big"),
            REASON_BAD_RESPONSE,
        ),
        (
            error::bad_gateway("invalid_generate_response", "unreadable"),
            REASON_BAD_RESPONSE,
        ),
        (
            error::bad_gateway("invalid_decisions_response", "unreadable"),
            REASON_BAD_RESPONSE,
        ),
        (
            error::internal_error("call_upstream_decode_error", "garbled"),
            REASON_BAD_RESPONSE,
        ),
        // The client's own fault building the request stays the gateway's.
        (
            error::internal_error("call_upstream_builder_error", "bad url"),
            REASON_INTERNAL,
        ),
        // The gateway's other codes: by the status's side of the fault.
        (
            error::bad_request("invalid_request", "bad"),
            REASON_INVALID_REQUEST,
        ),
        (
            error::create_error(StatusCode::GATEWAY_TIMEOUT, "decode_worker_silent", "quiet"),
            REASON_DEADLINE,
        ),
        (
            error::internal_error("no_response_produced", "none"),
            REASON_INTERNAL,
        ),
        // A decision Grand Central itself failed is the gateway's own
        // processing: its code has no arm, and its 500 says so.
        (placement::decision_failed("m"), REASON_INTERNAL),
        (
            error::service_unavailable("tokenizer_not_ready", "loading"),
            REASON_INTERNAL,
        ),
    ] {
        assert_eq!(
            error_reason_for_response(&response),
            reason,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
    // A worker's answer relayed as it came carries no gateway code: the
    // status is the worker's.
    for (status, reason) in [
        (StatusCode::INTERNAL_SERVER_ERROR, REASON_ENGINE_INTERNAL),
        (StatusCode::BAD_GATEWAY, REASON_TRANSPORT_DISCONNECT),
        (StatusCode::SERVICE_UNAVAILABLE, REASON_ENGINE_UNAVAILABLE),
        (StatusCode::GATEWAY_TIMEOUT, REASON_DEADLINE),
    ] {
        let relayed = Response::builder()
            .status(status)
            .body(axum::body::Body::empty())
            .expect("a response");
        assert_eq!(error_reason_for_response(&relayed), reason, "{status}");
    }
}

/// Capacity refusals count as unavailable without changing the client-visible type.
#[test]
fn a_gateway_capacity_refusal_counts_as_unavailable() {
    use crate::routers::{
        common::{overload, placement},
        error,
    };

    let refusals = [
        placement::no_available_workers("every worker is down"),
        overload::shed_pd_admission("decode-1", "m", 4, 2),
        error::service_unavailable(SELECTION_QUEUE_TIMEOUT_ERROR_CODE, "waited too long"),
    ];
    for refusal in &refusals {
        let code = extract_error_code_from_response(refusal);
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE, "{code}");
        assert_eq!(error_type_for_response(refusal), "unavailable", "{code}");
        assert_eq!(
            error_type_for_status(refusal.status()),
            "server_error",
            "the client reads the status's type, as before"
        );
    }
    // A worker's answers keep their classes, by status.
    for (response, error_type) in [
        (
            error::service_unavailable("engine_unavailable", "the worker is overloaded"),
            "backend_error",
        ),
        (
            error::internal_error("engine_failed", "the worker failed"),
            "backend_error",
        ),
        (
            error::too_many_requests("engine_busy", "kv cache full"),
            "rate_limit_error",
        ),
        (error::model_not_found("m"), "no_workers"),
        (
            error::bad_request("invalid_request", "bad"),
            "validation_error",
        ),
    ] {
        assert_eq!(
            error_type_for_response(&response),
            error_type,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
    // Waiting cannot fix an unbound plan, a failed decision or an oversized request.
    for (response, error_type) in [
        (
            placement::no_plan_bound("m", "single-request"),
            "backend_error",
        ),
        (placement::decision_failed("m"), "backend_error"),
        (
            overload::refuse_wider_than_decode_window("m", 4, 5),
            "validation_error",
        ),
    ] {
        assert_eq!(
            error_type_for_response(&response),
            error_type,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
}
