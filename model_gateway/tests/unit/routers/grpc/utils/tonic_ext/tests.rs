use smg_worker::health::resilience::{
    DEFAULT_CAPACITY_STATUS_CODES, DEFAULT_RETRYABLE_STATUS_CODES,
};

use super::*;

#[test]
fn an_http2_fault_under_the_call_is_a_retryable_502_whatever_its_code() {
    use smg_grpc_client::h2::{Error, Reason};

    for (reason, code) in [
        (Reason::ENHANCE_YOUR_CALM, Code::ResourceExhausted),
        (Reason::PROTOCOL_ERROR, Code::Internal),
        (Reason::FLOW_CONTROL_ERROR, Code::Internal),
        (Reason::REFUSED_STREAM, Code::Unavailable),
        (Reason::CANCEL, Code::Cancelled),
    ] {
        let status = tonic::Status::from_error(Box::new(Error::from(reason)));
        assert_eq!(status.code(), code, "tonic's own code for {reason:?}");
        assert_eq!(status.http_status(), StatusCode::BAD_GATEWAY, "{reason:?}");
        let result: Result<(), tonic::Status> = Err(status);
        assert_eq!(result.breaker_status(), Some(502), "{reason:?}");
    }
    assert!(DEFAULT_RETRYABLE_STATUS_CODES.contains(&502));
    assert_eq!(
        tonic::Status::resource_exhausted("busy").http_status(),
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[test]
fn a_constraint_failure_is_a_terminal_422_the_breaker_does_not_sample() {
    use smg_grpc_client::constraint_failed_status;

    use crate::routers::{common::retry::is_retryable_response, error};

    let status = constraint_failed_status("the scheduler aborted the request: Aborted");
    assert_eq!(status.http_status(), StatusCode::UNPROCESSABLE_ENTITY);
    let result: Result<(), tonic::Status> = Err(status.clone());
    assert_eq!(result.breaker_status(), None);
    let response = status
        .constraint_failure_response()
        .expect("the report is answered");
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        CONSTRAINT_FAILED_CODE
    );
    assert!(!is_retryable_response(&response));
    let plain = tonic::Status::failed_precondition("the scheduler aborted the request");
    assert_eq!(plain.http_status(), StatusCode::BAD_REQUEST);
    assert!(plain.constraint_failure_response().is_none());
}

#[test]
fn a_constraint_refusal_is_a_terminal_400_the_breaker_does_not_sample() {
    use smg_grpc_client::constraint_refused_status;

    use crate::routers::{common::retry::NonRetryable, error};

    let status = constraint_refused_status("The JSON schema constraint cannot be enforced");
    assert_eq!(status.http_status(), StatusCode::BAD_REQUEST);
    let result: Result<(), tonic::Status> = Err(status.clone());
    assert_eq!(result.breaker_status(), None);
    let response = status
        .constraint_refusal_response()
        .expect("the refusal is answered");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        UNSUPPORTED_CONSTRAINT_CODE
    );
    // `NonRetryable` must hold even if the operator makes 400 retryable.
    assert!(response.extensions().get::<NonRetryable>().is_some());
    let plain = tonic::Status::invalid_argument("The JSON schema constraint cannot be enforced");
    assert!(plain.constraint_refusal_response().is_none());
    assert_eq!(plain.breaker_status(), Some(400));
}

#[test]
fn a_status_names_the_reason_behind_its_class() {
    use metrics_labels::*;
    use smg_grpc_client::{constraint_failed_status, h2::Reason};

    for reason in [
        Reason::ENHANCE_YOUR_CALM,
        Reason::PROTOCOL_ERROR,
        Reason::REFUSED_STREAM,
        Reason::CANCEL,
    ] {
        let status = tonic::Status::from_error(Box::new(smg_grpc_client::h2::Error::from(reason)));
        assert_eq!(
            status.error_reason(),
            REASON_TRANSPORT_DISCONNECT,
            "{reason:?}"
        );
    }
    for (status, reason) in [
        (
            tonic::Status::cancelled("operation was canceled"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            tonic::Status::deadline_exceeded("too slow"),
            REASON_DEADLINE,
        ),
        (
            tonic::Status::resource_exhausted("kv cache full"),
            REASON_OVERLOADED,
        ),
        (
            tonic::Status::unavailable("draining"),
            REASON_ENGINE_UNAVAILABLE,
        ),
        (
            tonic::Status::invalid_argument("bad"),
            REASON_INVALID_REQUEST,
        ),
        (
            tonic::Status::failed_precondition("bad"),
            REASON_INVALID_REQUEST,
        ),
        (tonic::Status::out_of_range("bad"), REASON_INVALID_REQUEST),
        (
            tonic::Status::internal(ENGINE_ERROR_MESSAGE),
            REASON_ENGINE_ERROR,
        ),
        (
            tonic::Status::internal("the servicer failed"),
            REASON_ENGINE_INTERNAL,
        ),
        (tonic::Status::unknown("no idea"), REASON_ENGINE_INTERNAL),
        (tonic::Status::data_loss("lost"), REASON_ENGINE_INTERNAL),
        (
            constraint_failed_status("the scheduler aborted the request: Aborted"),
            REASON_CONSTRAINT_FAILED,
        ),
        (
            tonic::Status::unavailable(
                "HTTP error while fetching media from https://example.invalid/a.png",
            ),
            REASON_MEDIA_FAULT,
        ),
        (tonic::Status::not_found("gone"), REASON_OTHER),
        (tonic::Status::unimplemented("no"), REASON_OTHER),
        (tonic::Status::permission_denied("no"), REASON_OTHER),
    ] {
        assert_eq!(status.error_reason(), reason, "{status:?}");
    }
}

#[test]
fn the_http_answer_of_a_status_carries_its_reason() {
    use super::super::metrics::ErrorReason;

    let response = tonic::Status::deadline_exceeded("too slow").to_http_error(
        "start_generation_failed",
        "Failed to start generation".to_string(),
    );
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        response.extensions().get::<ErrorReason>().map(|r| r.0),
        Some(metrics_labels::REASON_DEADLINE)
    );
    let plain = error::internal_error("no_response_produced", "No response produced");
    assert!(plain.extensions().get::<ErrorReason>().is_none());
}

#[tokio::test]
async fn a_status_says_whether_the_worker_answered() {
    use smg_grpc_client::h2::{Error, Reason};
    use smg_worker::test_support::RefusedAddress;

    // Reserve the port throughout so a concurrent listener cannot answer the dial.
    let nobody = RefusedAddress::reserve();
    let closed = format!("grpc://{}", nobody.addr());
    let Err(refused) = smg_grpc_client::connect_channel(&closed).await else {
        panic!("nothing listens on {closed}");
    };
    for (status, no_answer) in [
        (
            tonic::Status::from_error(Box::new(Error::from(Reason::PROTOCOL_ERROR))),
            true,
        ),
        (tonic::Status::cancelled("operation was canceled"), true),
        (tonic::Status::from_error(refused), true),
        (smg_grpc_client::keep_alive_timeout_status(), true),
        (tonic::Status::internal("the servicer failed"), false),
        (tonic::Status::unavailable("draining"), false),
        (tonic::Status::unimplemented("no"), false),
        (tonic::Status::deadline_exceeded("too slow"), false),
        (tonic::Status::invalid_argument("bad"), false),
        (tonic::Status::resource_exhausted("kv cache full"), false),
    ] {
        assert_eq!(status.is_no_answer(), no_answer, "{status:?}");
    }
}

#[test]
fn a_failure_tells_the_engine_what_the_breaker_samples_and_who_answered() {
    assert_eq!(
        tonic::Status::internal("the engine failed").end_status(),
        Some((500, true))
    );
    assert_eq!(
        tonic::Status::invalid_argument("a bad request").end_status(),
        Some((400, true))
    );
    assert_eq!(
        tonic::Status::cancelled("the worker's side ended the call").end_status(),
        Some((502, false))
    );
    let constraint = smg_grpc_client::constraint_failed_status("no token fits the grammar");
    assert_eq!(constraint.breaker_status(), None);
    assert_eq!(constraint.end_status(), None);
}

#[test]
fn invalid_argument_maps_to_400_and_is_not_a_circuit_breaker_failure() {
    for status in [
        tonic::Status::invalid_argument("bad"),
        tonic::Status::failed_precondition("bad"),
        tonic::Status::out_of_range("bad"),
    ] {
        assert_eq!(status.http_status(), StatusCode::BAD_REQUEST);
        let result: Result<(), tonic::Status> = Err(status);
        assert_eq!(result.breaker_status(), Some(400));
    }
    assert!(!DEFAULT_RETRYABLE_STATUS_CODES.contains(&400));
}

#[test]
fn a_cancelled_call_maps_to_502_and_is_a_retryable_circuit_breaker_failure() {
    let status = tonic::Status::cancelled("operation was canceled");
    assert_eq!(status.http_status(), StatusCode::BAD_GATEWAY);
    let result: Result<(), tonic::Status> = Err(status);
    assert_eq!(result.breaker_status(), Some(502));
    assert!(DEFAULT_RETRYABLE_STATUS_CODES.contains(&502));
    assert!(!DEFAULT_RETRYABLE_STATUS_CODES.contains(&400));
}

#[test]
fn internal_and_unknown_map_to_500() {
    for status in [
        tonic::Status::internal("boom"),
        tonic::Status::unknown("boom"),
        tonic::Status::data_loss("boom"),
    ] {
        assert_eq!(status.http_status(), StatusCode::INTERNAL_SERVER_ERROR);
        let result: Result<(), tonic::Status> = Err(status);
        assert_eq!(result.breaker_status(), Some(500));
    }
    assert!(DEFAULT_RETRYABLE_STATUS_CODES.contains(&500));
}

#[test]
fn resource_exhausted_maps_to_429_capacity_pushback() {
    assert_eq!(
        tonic::Status::resource_exhausted("busy").http_status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        tonic::Status::unavailable("down").http_status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert!(DEFAULT_CAPACITY_STATUS_CODES.contains(&429));
    let ok: Result<(), tonic::Status> = Ok(());
    assert_eq!(ok.breaker_status(), Some(200));
}

#[test]
fn a_media_fault_answers_for_the_media_and_is_no_breaker_sample() {
    let client = WorkerMediaFault::Client.stamp(tonic::Status::invalid_argument(
        "HTTP error while fetching media: HTTP status client error (404 Not Found) for \
             url (https://media.example/missing.png)",
    ));
    assert_eq!(client.media_fault(), Some(WorkerMediaFault::Client));
    assert_eq!(client.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(client.media_code(), MediaErrorCode::FetchFailed);
    assert_eq!(client.breaker_status(), None);
    assert_eq!(
        client.media_message(WorkerMediaFault::Client),
        MEDIA_FETCH_FAILED_CLIENT
    );

    let transient = WorkerMediaFault::Transient.stamp(tonic::Status::unavailable(
        "media fetch of https://media.example/a.png timed out after 10s",
    ));
    assert_eq!(transient.media_fault(), Some(WorkerMediaFault::Transient));
    assert_eq!(transient.http_status(), StatusCode::BAD_GATEWAY);
    assert_eq!(transient.media_code(), MediaErrorCode::FetchFailed);
    assert_eq!(
        transient.media_message(WorkerMediaFault::Transient),
        MEDIA_FETCH_FAILED_TRANSIENT
    );
    let result: Result<(), tonic::Status> = Err(transient);
    assert_eq!(result.breaker_status(), None);

    let too_large = smg_grpc_client::stamp_media_code(
        WorkerMediaFault::Client.stamp(tonic::Status::invalid_argument(
            "decoded video RGB payload would be 2208384000 bytes, exceeding \
                 SMG_VIDEO_MAX_DECODED_BYTES=1073741824",
        )),
        "media_too_large",
    );
    assert_eq!(too_large.media_fault(), Some(WorkerMediaFault::Client));
    assert_eq!(too_large.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(too_large.media_code(), MediaErrorCode::TooLarge);
    assert_eq!(too_large.breaker_status(), None);
    assert_eq!(
        too_large.media_message(WorkerMediaFault::Client),
        too_large.message()
    );

    let refused = smg_grpc_client::stamp_media_code(
        WorkerMediaFault::Client.stamp(tonic::Status::invalid_argument(
            "data URL parse error: missing comma in data url",
        )),
        "invalid_multimodal_request",
    );
    assert_eq!(refused.media_fault(), Some(WorkerMediaFault::Client));
    assert_eq!(refused.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(refused.media_code(), MediaErrorCode::InvalidRequest);
    assert_eq!(refused.breaker_status(), None);
    assert_eq!(
        refused.media_message(WorkerMediaFault::Client),
        "data URL parse error: missing comma in data url"
    );

    let named = smg_grpc_client::stamp_media_code(
        WorkerMediaFault::Client.stamp(tonic::Status::invalid_argument(
            "the reference could not be followed",
        )),
        "media_fetch_failed",
    );
    assert_eq!(named.media_code(), MediaErrorCode::FetchFailed);
    assert_eq!(
        named.media_message(WorkerMediaFault::Client),
        MEDIA_FETCH_FAILED_CLIENT
    );

    // Generate requests with pixel tensors can exceed the 4 GiB cap of gRPC's length prefix.
    // Here `RESOURCE_EXHAUSTED` signals request size. Capacity pushback remains a retryable 429.
    let framing = tonic::Status::resource_exhausted(
        "Cannot return body with more than 4GB of data but got 5065026759 bytes",
    );
    assert_eq!(framing.media_fault(), Some(WorkerMediaFault::Client));
    assert_eq!(framing.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(framing.media_code(), MediaErrorCode::TooLarge);
    assert_eq!(framing.breaker_status(), None);
    assert_eq!(
        framing.media_message(WorkerMediaFault::Client),
        framing.message()
    );
    let pushback = tonic::Status::resource_exhausted("the engine is at capacity");
    assert_eq!(pushback.media_fault(), None);
    assert_eq!(pushback.http_status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(pushback.breaker_status(), Some(429));
    // A lower `max_encoding_message_size` triggers the same size rule via `OUT_OF_RANGE`.
    let limited = tonic::Status::out_of_range(
        "Error, encoded message length too large: found 5065026759 bytes, the limit is: 4194304 bytes",
    );
    assert_eq!(limited.media_fault(), Some(WorkerMediaFault::Client));
    assert_eq!(limited.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(limited.media_code(), MediaErrorCode::TooLarge);
    assert_eq!(limited.breaker_status(), None);
    let plain_range = tonic::Status::out_of_range("position 9 is past the end");
    assert_eq!(plain_range.media_fault(), None);
    assert_eq!(plain_range.http_status(), StatusCode::BAD_REQUEST);

    let unknown = smg_grpc_client::stamp_media_code(
        WorkerMediaFault::Client.stamp(tonic::Status::invalid_argument("new words")),
        "media_from_the_future",
    );
    assert_eq!(unknown.media_code(), MediaErrorCode::FetchFailed);
    assert_eq!(unknown.media_message(WorkerMediaFault::Client), "new words");
}

/// The refusal requires gRPC core's server prefix on `RESOURCE_EXHAUSTED`.
#[test]
fn a_workers_refusal_of_a_message_above_its_receive_limit_is_the_requests_size() {
    use crate::routers::{
        common::retry::is_retryable_response,
        grpc::common::stages::request_execution::start_failure_response,
    };

    let message = "SERVER: Received message larger than max (268435516 vs. 268435456)";
    let refused = tonic::Status::resource_exhausted(message);
    assert_eq!(refused.media_fault(), Some(WorkerMediaFault::Client));
    assert_eq!(refused.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(refused.media_code(), MediaErrorCode::TooLarge);
    assert_eq!(refused.breaker_status(), None);
    assert_eq!(refused.end_status(), None);
    assert_eq!(refused.error_reason(), metrics_labels::REASON_MEDIA_FAULT);
    assert_eq!(refused.media_message(WorkerMediaFault::Client), message);
    let answer = start_failure_response(
        &refused,
        "test",
        "Failed to start generation",
        "start_generation_failed",
    );
    assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&answer),
        "media_too_large"
    );
    assert!(!is_retryable_response(&answer));
    // `CLIENT` can refer to an oversized response on a worker's own upstream call.
    for message in [
        "CLIENT: Received message larger than max (8388608 vs. 4194304)",
        "Received message larger than max (268435516 vs. 268435456)",
        "grpc: received message larger than max (268435516 vs. 268435456)",
        "upstream call failed: SERVER: Received message larger than max (5 vs. 4)",
    ] {
        let other = tonic::Status::resource_exhausted(message);
        assert_eq!(other.media_fault(), None, "{message}");
        assert_eq!(
            other.http_status(),
            StatusCode::TOO_MANY_REQUESTS,
            "{message}"
        );
    }
    let internal = tonic::Status::internal("SERVER: Received message larger than max (1 vs. 0)");
    assert_eq!(internal.media_fault(), None);
    assert_eq!(internal.http_status(), StatusCode::INTERNAL_SERVER_ERROR);
    let pushback = tonic::Status::resource_exhausted("the engine is at capacity");
    assert_eq!(pushback.media_fault(), None);
    assert_eq!(pushback.http_status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(pushback.breaker_status(), Some(429));
}

#[test]
fn a_worker_message_above_the_receive_bound_is_an_upstream_fault() {
    use crate::routers::common::retry::is_retryable_response;

    let refused = tonic::Status::out_of_range(
        "Error, decoded message length too large: found 9886731 bytes, the limit is: 4194304 bytes",
    );
    assert_eq!(refused.http_status(), StatusCode::BAD_GATEWAY);
    assert_eq!(refused.error_reason(), metrics_labels::REASON_BAD_RESPONSE);
    // The worker is blameless. A retry would get the same size answer, so keep the caller's
    // error code and suppress replay.
    assert_eq!(refused.breaker_status(), None);
    assert_eq!(refused.end_status(), None);
    let answer = refused.to_http_error("worker_stream_failed", "too large".to_string());
    assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
    assert!(!is_retryable_response(&answer));
    let plain = tonic::Status::out_of_range("position 9 is past the end");
    assert_eq!(plain.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(plain.error_reason(), metrics_labels::REASON_INVALID_REQUEST);
    assert_eq!(plain.breaker_status(), Some(400));
}

#[test]
fn a_fault_without_a_code_keeps_the_words_that_name_no_fetch() {
    for message in [
        "data URL parse error: missing comma in data url",
        "image decode error: The image format could not be determined",
        "video input payload exceeds the maximum size of 536870912 bytes",
    ] {
        let payload = WorkerMediaFault::Client.stamp(tonic::Status::invalid_argument(message));
        assert_eq!(payload.media_fault(), Some(WorkerMediaFault::Client));
        assert_eq!(payload.http_status(), StatusCode::BAD_REQUEST);
        assert_eq!(payload.breaker_status(), None);
        assert_eq!(
            payload.media_message(WorkerMediaFault::Client),
            message,
            "{message}"
        );
    }
}

#[test]
fn a_fetch_failure_in_the_connectors_words_is_read_without_the_trailer() {
    for message in [
        "Failed to finalize multimodal tracker: HTTP error while fetching media: error \
             sending request for url (https://media.example/a.png)",
        "Failed to finalize multimodal tracker: media fetch timed out after 10s",
        "Failed to finalize multimodal tracker: media fetch of https://media.example/a.png \
             timed out after 30s",
    ] {
        let legacy = tonic::Status::unavailable(message);
        assert_eq!(
            legacy.media_fault(),
            Some(WorkerMediaFault::Transient),
            "{message}"
        );
        assert_eq!(legacy.http_status(), StatusCode::BAD_GATEWAY);
        assert_eq!(legacy.media_code(), MediaErrorCode::FetchFailed);
        assert_eq!(
            legacy.media_message(WorkerMediaFault::Transient),
            MEDIA_FETCH_FAILED_TRANSIENT
        );
        assert_eq!(legacy.breaker_status(), None);
    }
    let sidecar = tonic::Status::unavailable("sidecar_timeout: no result");
    assert_eq!(sidecar.media_fault(), None);
    assert_eq!(sidecar.breaker_status(), Some(503));
    let engine = tonic::Status::unavailable("engine is restarting");
    assert_eq!(engine.breaker_status(), Some(503));
    let decode = tonic::Status::invalid_argument(
        "Failed to finalize multimodal tracker: image decode error: The image format \
             could not be determined",
    );
    assert_eq!(decode.media_fault(), None);
    assert_eq!(decode.breaker_status(), Some(400));
}

#[tokio::test]
async fn only_a_connection_that_failed_is_a_connection_failure() {
    use std::time::Duration;

    use smg_grpc_client::RequestDeadline;
    use smg_worker::worker::GrpcPolicyRefusal;

    use crate::routers::grpc::testing::{call_ended, call_refused, PeerEnd};

    let deadline = RequestDeadline::after(Duration::from_secs(1));
    let mut unsent = tonic::Status::unavailable("refused before the send");
    unsent.set_source(std::sync::Arc::new(GrpcPolicyRefusal("a local policy")));
    let mut zmq_lost = tonic::Status::unavailable("engine core dead");
    zmq_lost.set_source(std::sync::Arc::new(engine_zmq_adapter::EngineLost));
    assert!(zmq_lost.is_no_answer());
    let zmq_full = tonic::Status::unavailable("engine input queue full");
    assert!(!zmq_full.is_no_answer());
    let reset = call_ended(PeerEnd::ResetsTheStream).await;
    let goaway = call_ended(PeerEnd::RefusesByGoaway).await;
    assert!(is_transport_failure(&reset), "{reset:?}");
    assert!(is_transport_failure(&goaway), "{goaway:?}");
    for (status, cause) in [
        (call_ended(PeerEnd::Dies).await, Some("connection lost")),
        (call_refused().await, Some("connect failed")),
        (
            smg_grpc_client::keep_alive_timeout_status(),
            Some("keep-alive timeout"),
        ),
        (zmq_lost, Some("engine lost")),
        (zmq_full, None),
        (reset, None),
        (goaway, None),
        (unsent, None),
        (deadline.status(), None),
        (
            tonic::Status::cancelled("the engine's server stopped"),
            None,
        ),
        (tonic::Status::unavailable("Connection refused"), None),
        (tonic::Status::unknown("transport error"), None),
        (tonic::Status::internal("the engine failed"), None),
    ] {
        assert_eq!(status.connection_failure(), cause, "{status:?}");
    }
}

#[test]
fn an_engines_failure_text_is_logged_at_debug_only() {
    use crate::{
        observability::logging::test_support::every_line,
        routers::grpc::common::stages::request_execution::start_failure_response,
    };

    for (code, line) in [
        (Code::InvalidArgument, "engine rejected the request"),
        (Code::Internal, "Failed to start generation"),
    ] {
        let logs = every_line();
        let refused = tonic::Status::new(code, "bad value: my private prompt");

        let answer = start_failure_response(
            &refused,
            "test",
            "Failed to start generation",
            "start_generation_failed",
        );

        assert!(!answer.status().is_success());
        assert!(logs.contain(line));
        assert!(logs.contain(&format!("{code:?} ({})", refused.error_reason())));
        logs.assert_only_debug_quotes("my private prompt");
    }
}

#[test]
fn a_connections_own_failure_keeps_its_words_in_the_log() {
    let silent = smg_grpc_client::channel::keep_alive_timeout_status();
    assert!(LogStatus(&silent)
        .to_string()
        .ends_with(": keep-alive timed out"));
    let engines = tonic::Status::unavailable("keep-alive timed out");
    assert!(LogStatus(&engines)
        .to_string()
        .ends_with(", message of 20 bytes"));
    let too_large = "Error, decoded message length too large: found 9 bytes, the limit is: 4 bytes";
    assert!(LogStatus(&tonic::Status::out_of_range(too_large))
        .to_string()
        .ends_with(": a message is over the receiver's size limit"));
}

#[test]
fn a_worker_cannot_pass_its_text_off_as_the_gateways() {
    let words = "my private prompt";
    let marked = |code, key: &'static str| {
        let mut status = tonic::Status::new(code, words);
        status.metadata_mut().insert(key, "1".parse().unwrap());
        status
    };
    let own = smg_grpc_client::RequestDeadline::after(std::time::Duration::from_secs(1)).status();
    assert!(LogStatus(&own)
        .to_string()
        .ends_with(": the request timeout passed"));
    for forged in [
        marked(Code::DeadlineExceeded, "smg-request-timeout"),
        marked(Code::Unavailable, "smg-zmq-own-report"),
        tonic::Status::out_of_range(format!("{words}: decoded message length too large")),
    ] {
        assert!(
            !LogStatus(&forged).to_string().contains(words),
            "{forged:?}"
        );
    }
}
