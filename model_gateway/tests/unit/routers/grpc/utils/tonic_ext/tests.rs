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

#[test]
fn local_dial_abort_is_excluded_from_worker_breaker_accounting() {
    use std::{io, time::Duration};

    use smg_grpc_client::h2;
    use smg_worker::test_support::RefusedAddress;
    use tokio::{net::TcpListener, runtime::Builder};
    use tower::Service;

    use crate::{
        observability::metrics::metrics_labels,
        routers::grpc::utils::{metrics::error_reason_for_response, stream_failure::UpstreamClass},
    };

    let rt_peer = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let (url, peer_task) = rt_peer.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let url = format!("grpc://{}", listener.local_addr().expect("local addr"));
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only peer aborted before return"
        )]
        let task = tokio::spawn(async move {
            let mut conns = Vec::new();
            while let Ok((stream, _)) = listener.accept().await {
                if let Ok(conn) = h2::server::handshake(stream).await {
                    conns.push(conn);
                }
            }
        });
        (url, task)
    });

    let rt_a = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_a");
    let rt_b = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_b");
    let rt_c = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_c");
    let rt_d = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_d");

    let channel = rt_a
        .block_on(smg_grpc_client::connect_channel(&url))
        .expect("rt_a connects");
    let mut ch = channel.clone();
    let req = http::Request::builder()
        .uri("/health")
        .body(tonic::body::Body::empty())
        .expect("request");
    let mut rpc = Box::pin(ch.call(req));
    rt_b.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    rt_c.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    let err = rt_d.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), rpc)
            .await
            .expect("rt_d completes immediately")
            .expect_err("migration exhaustion fails locally")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("dial produced a connection on another runtime")
    );
    assert_eq!(
        status.client_message(),
        "dial produced a connection on another runtime"
    );
    assert!(status.is_no_answer());
    assert_eq!(status.breaker_status(), None);
    assert_eq!(status.end_status(), None);
    assert_eq!(status.error_reason(), metrics_labels::REASON_INTERNAL);
    assert_eq!(
        error_reason_for_response(
            &status.to_http_error("unavailable", status.client_message().to_string())
        ),
        metrics_labels::REASON_INTERNAL
    );
    let abort_class = UpstreamClass::of(&status);
    assert_eq!(abort_class.breaker_sample, None);
    assert_eq!(abort_class.reason, metrics_labels::REASON_INTERNAL);

    let nobody = RefusedAddress::reserve();
    let closed = format!("grpc://{}", nobody.addr());
    let Err(refused) = rt_a.block_on(smg_grpc_client::connect_channel(&closed)) else {
        panic!("nothing listens on {closed}");
    };
    let refused_status = tonic::Status::from_error(Box::new(tonic::ConnectError(refused)));
    assert_eq!(refused_status.code(), Code::Unavailable);
    assert_eq!(refused_status.breaker_status(), Some(503));
    assert_eq!(
        refused_status.error_reason(),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );
    let refused_class = UpstreamClass::of(&refused_status);
    assert_eq!(refused_class.breaker_sample, Some(503));
    assert_eq!(
        refused_class.reason,
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );

    let connect_interrupted = tonic::Status::from_error(Box::new(tonic::ConnectError(Box::new(
        io::Error::new(io::ErrorKind::Interrupted, "eintr"),
    ))));
    assert_eq!(connect_interrupted.code(), Code::Unavailable);
    assert_eq!(connect_interrupted.breaker_status(), Some(503));
    assert_eq!(
        connect_interrupted.error_reason(),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );

    let mut raw_eintr = tonic::Status::unavailable("dial ended without an outcome");
    raw_eintr.set_source(std::sync::Arc::new(io::Error::from_raw_os_error(4)));
    assert_eq!(raw_eintr.breaker_status(), Some(503));
    assert_eq!(
        raw_eintr.error_reason(),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );

    let mut bare_interrupted = tonic::Status::unavailable("dial ended without an outcome");
    bare_interrupted.set_source(std::sync::Arc::new(io::Error::from(
        io::ErrorKind::Interrupted,
    )));
    assert_eq!(bare_interrupted.breaker_status(), Some(503));
    assert_eq!(
        bare_interrupted.error_reason(),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );

    let mut unmarked_io_other =
        tonic::Status::unavailable("127.0.0.1:1: dial ended without an outcome");
    unmarked_io_other.set_source(std::sync::Arc::new(io::Error::new(
        io::ErrorKind::Interrupted,
        io::Error::other("127.0.0.1:1: dial ended without an outcome"),
    )));
    assert_eq!(unmarked_io_other.breaker_status(), Some(503));
    assert_eq!(
        unmarked_io_other.error_reason(),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );

    for wire_msg in [
        "dial ended without an outcome",
        "dial produced a connection on another runtime",
    ] {
        let wire = tonic::Status::unavailable(wire_msg);
        assert_eq!(wire.breaker_status(), Some(503), "{wire_msg}");
        assert_eq!(
            wire.error_reason(),
            metrics_labels::REASON_ENGINE_UNAVAILABLE,
            "{wire_msg}"
        );
    }

    drop(ch);
    drop(channel);
    peer_task.abort();
    drop(rt_a);
    drop(rt_b);
    drop(rt_c);
    drop(rt_d);
    drop(rt_peer);
}
