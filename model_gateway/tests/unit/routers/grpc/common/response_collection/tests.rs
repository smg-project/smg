use std::{
    net::TcpListener,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

use axum::http::StatusCode;
use smg_grpc_client::{sglang_proto as sglang, tokenspeed_proto as tokenspeed, RequestDeadline};
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::basic::{ConnectionMode, RuntimeType, WorkerLoadGuard, WorkerType},
    test_support::RefusedAddress,
};

use super::*;
use crate::routers::{
    common::{
        attempt_ledger::AttemptLedger, placement::tests::heard_request,
        retry::is_retryable_response,
    },
    grpc::{
        backend_client::BasicWorkerBuilder,
        common::stages::request_execution::PdSides,
        context::WorkerSelection,
        proto_wrapper::{
            FanoutStream, ProtoGenerateRequest, ProtoGenerateResponse, ENGINE_ERROR_MESSAGE,
        },
        regular::streaming::tests::eof::{complete, scripted_stream, status_stream},
        sequential_pd::sequential_prefill_side,
    },
};

/// A stream that is already at EOF, as sequential PD hands to the
/// streaming layer after draining prefill in the execution stage.
struct ExhaustedStream;

impl FanoutChild for ExhaustedStream {
    async fn next_item(&mut self) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        None
    }

    fn mark_completed(&mut self) {}

    fn defer_abort_within(self, _bound: Duration) -> Self {
        self
    }
}

/// A stream the engine ends with `status` before any response.
struct FailingStream(Option<tonic::Status>);

impl FanoutChild for FailingStream {
    async fn next_item(&mut self) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        self.0.take().map(Err)
    }

    fn mark_completed(&mut self) {}

    fn defer_abort_within(self, _bound: Duration) -> Self {
        self
    }
}

/// A stream that yields one chunk (nothing a collected answer keeps),
/// then the engine's report.
struct ChunkThenFailing(Option<tonic::Status>, bool);

impl FanoutChild for ChunkThenFailing {
    async fn next_item(&mut self) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        if !self.1 {
            self.1 = true;
            return Some(Ok(ProtoGenerateResponse::Sglang(Box::new(
                sglang::GenerateResponse {
                    response: Some(sglang::generate_response::Response::Chunk(
                        sglang::GenerateStreamChunk::default(),
                    )),
                    ..Default::default()
                },
            ))));
        }
        self.0.take().map(Err)
    }

    fn mark_completed(&mut self) {}

    fn defer_abort_within(self, _bound: Duration) -> Self {
        self
    }
}

/// A stream that yields one `Complete`, then the engine's report.
struct CompleteThenFailing(Option<tonic::Status>, bool);

impl FanoutChild for CompleteThenFailing {
    async fn next_item(&mut self) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        if !self.1 {
            self.1 = true;
            return Some(Ok(ProtoGenerateResponse::Sglang(Box::new(
                sglang::GenerateResponse {
                    response: Some(sglang::generate_response::Response::Complete(
                        sglang::GenerateComplete::default(),
                    )),
                    ..Default::default()
                },
            ))));
        }
        self.0.take().map(Err)
    }

    fn mark_completed(&mut self) {}

    fn defer_abort_within(self, _bound: Duration) -> Self {
        self
    }
}

#[tokio::test]
async fn a_worker_credential_refusal_in_trailers_is_safe_in_collected_and_streamed_answers() {
    use axum::body::to_bytes;
    use http::{HeaderMap, HeaderValue};

    use crate::routers::{
        common::sse::sse_channel,
        grpc::{
            context::DispatchMetadata,
            utils::stream_failure::{send_stream_failure, StreamFailure, StreamSource},
        },
    };

    let dispatch = DispatchMetadata {
        request_id: "request".into(),
        model: "model".into(),
        created: 1,
        weight_version: None,
        selection: None,
    };
    let source = StreamSource::new(None, &dispatch, metrics_labels::ENDPOINT_CHAT);
    let check = |bytes: &[u8]| {
        let text = std::str::from_utf8(bytes).expect("text");
        assert!(!text.contains("echoed-key"), "{text}");
        assert!(
            text.contains("the worker refused the gateway's credentials"),
            "{text}"
        );
    };
    for code in ["7", "16"] {
        let mut trailers = HeaderMap::new();
        trailers.insert("grpc-status", HeaderValue::from_static(code));
        trailers.insert(
            "grpc-message",
            HeaderValue::from_static("Bearer%20echoed-key"),
        );
        let status = tonic::Status::from_header_map(&trailers).expect("the worker's status");
        assert!(status.message().contains("echoed-key"));
        for side in [None, Some(PdSide::Decode), Some(PdSide::Prefill)] {
            let mut stream = ChunkThenFailing(Some(status.clone()), false);
            let response = collect_stream_responses(&mut stream, "Worker", side, None)
                .await
                .err()
                .expect("failed after the chunk");
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            assert!(is_retryable_response(&response));
            check(&to_bytes(response.into_body(), 4096).await.expect("body"));
        }
        for failure in [
            StreamFailure::upstream(status.clone(), 1),
            StreamFailure::prefill(status),
        ] {
            let (tx, mut rx) = sse_channel();
            send_stream_failure(&tx, &failure, &source).await;
            drop(tx);
            check(&rx.recv().await.expect("error event").expect("frame"));
        }
    }
}

/// A prefill side on the loopback host whose partners are handed `port`.
fn prefill_on(port: u16) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:30000")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .bootstrap_port(Some(port))
            .build(),
    )
}

#[tokio::test]
async fn a_prefill_side_retired_at_its_rendezvous_is_counted_while_draining() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let status = tonic::Status::internal(
        "Prefill bootstrap failed for request rank=0 req.rid='r1' req.bootstrap_room=41 \
             with exception KVTransferError(bootstrap_room=41): Request 41 timed out after \
             120.0s in KVPoll.Bootstrapping",
    );
    let result = {
        let _guard = metrics::set_default_local_recorder(&recorder);
        drain_prefill(
            &mut FailingStream(Some(status)),
            vec![None],
            true,
            StreamedAnswer,
            |_complete| {},
        )
        .await
    };
    assert_eq!(
        result.expect_err("the failure propagates").code(),
        tonic::Code::Internal
    );
    let rendered = handle.render();
    assert!(
        rendered.lines().any(|line| {
            line.starts_with("smg_pd_rendezvous_failures_total{")
                && line.contains(r#"leg="prefill""#)
                && line.contains(r#"phase="bootstrap""#)
                && line.ends_with(" 1")
        }),
        "{rendered}"
    );
}

/// The decode side of a non-streamed request (every unary chat,
/// completion and generate request collects it here) that the
/// engine retired at its handshake is counted, as the streaming path's
/// decode side is; a single worker's stream ending the same way is not a
/// rendezvous failure.
#[tokio::test]
async fn a_decode_side_retired_at_its_handshake_is_counted_while_collecting() {
    let status = tonic::Status::internal(
        "Decode handshake failed for request rank=0 req.rid='r2' req.bootstrap_room=42 \
             with exception KVTransferError(bootstrap_room=42): Request 42 timed out after \
             120.0s in KVPoll.Bootstrapping",
    );
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let (decode, single) = {
        let _guard = metrics::set_default_local_recorder(&recorder);
        (
            collect_stream_responses(
                &mut FailingStream(Some(status.clone())),
                "Decode",
                Some(PdSide::Decode),
                None,
            )
            .await,
            collect_stream_responses(&mut FailingStream(Some(status)), "Single", None, None).await,
        )
    };
    assert!(decode.is_err(), "the failure becomes the answer");
    assert!(single.is_err(), "the failure becomes the answer");
    let rendered = handle.render();
    let counted: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_pd_rendezvous_failures_total{"))
        .collect();
    assert_eq!(counted.len(), 1, "{rendered}");
    assert!(
        counted[0].contains(r#"leg="decode""#)
            && counted[0].contains(r#"phase="bootstrap""#)
            && counted[0].ends_with(" 1"),
        "{rendered}"
    );
}

/// The engine's reasonless report after a `Complete` already came from
/// the decode stream (a later choice of an `n > 1` request) is the
/// engine's report alone: the sides met, so the port is not probed and
/// nothing is counted under the request phase, dead port or not.
#[tokio::test]
async fn a_decode_leg_failed_after_a_response_came_keeps_the_engines_report() {
    let refused = RefusedAddress::reserve();
    let prefill = prefill_on(refused.port());
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let answer = {
        let _guard = metrics::set_default_local_recorder(&recorder);
        collect_stream_responses(
            &mut CompleteThenFailing(Some(tonic::Status::internal(ENGINE_ERROR_MESSAGE)), false),
            "Decode",
            Some(PdSide::Decode),
            Some(&prefill),
        )
        .await
        .err()
        .expect("the failure becomes the answer")
    };
    assert_eq!(
        answer
            .headers()
            .get("X-SMG-Error-Code")
            .and_then(|code| code.to_str().ok()),
        Some("decode_stream_error")
    );
    let rendered = handle.render();
    assert!(
        !rendered
            .lines()
            .any(|line| line.starts_with("smg_pd_rendezvous_failures_total{")),
        "nothing is probed once a response came:\n{rendered}"
    );
}

/// A chunk the decode stream handed before the engine's reasonless report
/// means the sides met as much as a `Complete` does, though a collected
/// answer keeps nothing of it: the port is not probed, dead or not.
#[tokio::test]
async fn a_decode_side_failed_after_a_chunk_came_keeps_the_engines_report() {
    let refused = RefusedAddress::reserve();
    let prefill = prefill_on(refused.port());
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let answer = {
        let _guard = metrics::set_default_local_recorder(&recorder);
        collect_stream_responses(
            &mut ChunkThenFailing(Some(tonic::Status::internal(ENGINE_ERROR_MESSAGE)), false),
            "Decode",
            Some(PdSide::Decode),
            Some(&prefill),
        )
        .await
        .err()
        .expect("the failure becomes the answer")
    };
    assert_eq!(
        answer
            .headers()
            .get("X-SMG-Error-Code")
            .and_then(|code| code.to_str().ok()),
        Some("decode_stream_error")
    );
    let rendered = handle.render();
    assert!(
        !rendered
            .lines()
            .any(|line| line.starts_with("smg_pd_rendezvous_failures_total{")),
        "nothing is probed once a chunk came:\n{rendered}"
    );
}

/// A decode side the engine failed without a reason, behind a prefill side
/// whose bootstrap port nothing listens on: the non-streamed answer
/// names the rendezvous in its code and its message (the status's own
/// HTTP class kept), and the rendezvous family counts it under the
/// request phase on the prefill side. Behind a port that accepts, the
/// answer is the decode side's stream failure, as on the HTTP router.
#[tokio::test]
async fn a_decode_leg_the_engine_failed_without_a_reason_names_the_dead_rendezvous_port() {
    let report = || tonic::Status::internal(ENGINE_ERROR_MESSAGE);
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let live = listener.local_addr().expect("address").port();
    let refused = RefusedAddress::reserve();
    let dead = refused.port();

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let (known, answer) = {
        let _guard = metrics::set_default_local_recorder(&recorder);
        (
            collect_stream_responses(
                &mut FailingStream(Some(report())),
                "Decode",
                Some(PdSide::Decode),
                Some(&prefill_on(live)),
            )
            .await
            .err()
            .expect("the failure becomes the answer"),
            collect_stream_responses(
                &mut FailingStream(Some(report())),
                "Decode",
                Some(PdSide::Decode),
                Some(&prefill_on(dead)),
            )
            .await
            .err()
            .expect("the failure becomes the answer"),
        )
    };
    assert_eq!(
        known
            .headers()
            .get("X-SMG-Error-Code")
            .and_then(|code| code.to_str().ok()),
        Some("decode_stream_error"),
        "behind a port that accepts, the side's own stream failure"
    );
    assert_eq!(answer.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        answer
            .headers()
            .get("X-SMG-Error-Code")
            .and_then(|code| code.to_str().ok()),
        Some("pd_rendezvous_failed")
    );
    let body = axum::body::to_bytes(answer.into_body(), 1 << 20)
        .await
        .expect("a body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("an error envelope");
    assert_eq!(body["error"]["code"], "pd_rendezvous_failed", "{body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.starts_with(&format!(
            "Decode stream failed: {ENGINE_ERROR_MESSAGE}; the prefill side's bootstrap port \
                 did not accept a connection ("
        )) && message.ends_with("), so the sides could not rendezvous"),
        "{message}"
    );
    let rendered = handle.render();
    let counted: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_pd_rendezvous_failures_total{"))
        .collect();
    assert_eq!(counted.len(), 1, "{rendered}");
    assert!(
        counted[0].contains(r#"leg="prefill""#)
            && counted[0].contains(r#"phase="request""#)
            && counted[0].ends_with(" 1"),
        "{rendered}"
    );
}

/// The dead-rendezvous error line names the prefill side by the address
/// a log may carry: a side registered with userinfo and a query is
/// written with the userinfo masked and the query cut, never as
/// registered.
#[tokio::test]
async fn the_dead_rendezvous_line_masks_the_prefill_sides_userinfo_and_query() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let refused = RefusedAddress::reserve();
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://engine:hunter2@127.0.0.1:30000?token=t0ken")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .bootstrap_port(Some(refused.port()))
            .build(),
    );
    assert!(
        prefill.url().contains("hunter2") && prefill.url().contains("t0ken"),
        "the registered address keeps both"
    );
    collect_stream_responses(
        &mut FailingStream(Some(tonic::Status::internal(ENGINE_ERROR_MESSAGE))),
        "Decode",
        Some(PdSide::Decode),
        Some(&prefill),
    )
    .await
    .err()
    .expect("the failure becomes the answer");
    assert!(
        logs.contain("the sides could not rendezvous"),
        "the dead-rendezvous line is the one written"
    );
    assert!(
        !logs.contain("hunter2"),
        "the userinfo stays out of the log"
    );
    assert!(!logs.contain("t0ken"), "the query stays out of the log");
    assert!(
        logs.contain("127.0.0.1:30000"),
        "the line still names the prefill side by host and port"
    );
}

/// A stream a worker's message above the receive bound ended, a single
/// worker's or a side's: a 502 under the code each failure has, and
/// never replayed, since another worker's answer would be as large.
#[test]
fn a_stream_the_receive_bound_ended_is_an_upstream_fault_and_final() {
    let code = |response: &Response| {
        let header = response.headers().get(error::HEADER_X_SMG_ERROR_CODE);
        header.and_then(|v| v.to_str().ok()).map(str::to_owned)
    };
    let refused = tonic::Status::out_of_range(
        "Error, decoded message length too large: found 9886731 bytes, the limit is: 4194304 bytes",
    );
    let single = stream_failed(None, "worker", &refused, None);
    assert_eq!(single.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(code(&single).as_deref(), Some("worker_stream_failed"));
    assert!(!is_retryable_response(&single));
    for side in [PdSide::Prefill, PdSide::Decode] {
        let response = stream_failed(Some(side), side.name(), &refused, None);
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            code(&response).as_deref(),
            Some(side.code(SidePhase::Stream))
        );
        assert!(!is_retryable_response(&response));
    }
}

/// A side's stream the request timeout cut is answered as on every other
/// path: under the timeout's code, and never replayed. A worker's own
/// deadline is still the side's failure: its code, and a replay.
#[test]
fn a_side_stream_the_request_timeout_cut_is_the_timeouts_answer_and_final() {
    let code = |response: &Response| {
        let header = response.headers().get(error::HEADER_X_SMG_ERROR_CODE);
        header.and_then(|v| v.to_str().ok()).map(str::to_owned)
    };
    let cut = RequestDeadline::after(Duration::from_secs(3)).status();
    let workers_own = tonic::Status::deadline_exceeded("engine deadline");
    for side in [PdSide::Prefill, PdSide::Decode] {
        let response = stream_failed(Some(side), side.name(), &cut, None);
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(code(&response).as_deref(), Some("call_upstream_timeout"));
        assert!(!is_retryable_response(&response));

        let response = stream_failed(Some(side), side.name(), &workers_own, None);
        let sides_own = side.code(SidePhase::Stream);
        assert_eq!(code(&response).as_deref(), Some(sides_own));
        assert!(is_retryable_response(&response));
    }
}

/// A side's stream failure read into a non-streamed answer is counted
/// under the side's own labels, and only when it is the worker's failure.
#[test]
fn a_collected_side_failure_counts_against_the_sides_worker_when_it_is_the_workers_failure() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode-under-test:30000")
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    {
        let _guard = metrics::set_default_local_recorder(&recorder);
        UpstreamClass::account_collected_failure(
            decode.as_ref(),
            &tonic::Status::internal(ENGINE_ERROR_MESSAGE),
        );
        UpstreamClass::account_collected_failure(
            decode.as_ref(),
            &tonic::Status::unavailable("gone"),
        );
        // Capacity pushback and the request's own fault are not the worker's.
        UpstreamClass::account_collected_failure(
            decode.as_ref(),
            &tonic::Status::resource_exhausted("full"),
        );
        UpstreamClass::account_collected_failure(
            decode.as_ref(),
            &tonic::Status::invalid_argument("bad"),
        );
    }
    let rendered = handle.render();
    let decode_lines: Vec<&str> = rendered
        .lines()
        .filter(|line| {
            line.starts_with("smg_worker_errors_total{")
                && line.contains(r#"worker_type="decode""#)
                && line.contains(r#"connection_mode="grpc""#)
        })
        .collect();
    assert_eq!(decode_lines.len(), 2, "{rendered}");
    for (error_type, count) in [("engine_error", " 1"), ("backend_error", " 1")] {
        let line = decode_lines
            .iter()
            .find(|line| line.contains(&format!(r#"error_type="{error_type}""#)))
            .unwrap_or_else(|| panic!("{error_type} is counted:\n{rendered}"));
        assert!(line.ends_with(count), "{line}");
    }
}

/// Two attempts of one request each lose the prefill side's stream while
/// it is drained: the failures are that request's one word on the prefill
/// worker, so a breaker set to two stays closed.
#[tokio::test]
async fn the_prefill_streams_one_request_loses_charge_one_breaker_failure() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30001")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .build(),
    );
    let ledger = AttemptLedger::default();
    for _attempt in 0..2 {
        // The stream opens and ends UNAVAILABLE before any response.
        let (stream, _server) = scripted_stream(Vec::new(), "14").await;
        let Err(failure) = collect_prefill_decode(
            stream.tracked_prefill_side_booked(Arc::clone(&prefill), None),
            ProtoStream::Fanout(FanoutStream::new(Vec::new())),
            vec![None],
            false,
        )
        .await
        else {
            panic!("the prefill stream failed");
        };
        // The dispatch loop charges an attempt's failure before its retry.
        ledger.charge_pending(&failure);
    }
    assert!(
        prefill.circuit_breaker_can_execute(),
        "one request charges the prefill worker once, however many attempts lost its stream"
    );
    // ...and it did charge it: the next request's failure is the second
    // one the breaker counts, and opens it.
    AttemptLedger::default().record_outcome(prefill.as_ref(), 503);
    assert!(
        !prefill.circuit_breaker_can_execute(),
        "the request's one charge reached the prefill worker's breaker"
    );
}

/// The engine's own report (a `Complete` finished with reason `error`)
/// that ends the prefill side's stream charges no breaker, as on the
/// decode side: a breaker set to one stays closed, whichever dispatch
/// shape drains the side, unless the answer streams.
#[tokio::test]
async fn the_engines_own_report_on_the_prefill_stream_charges_no_breaker() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30001")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
    );
    let (stream, _server) = scripted_stream(vec![complete(0, "error")], "0").await;
    let Err(failure) = collect_prefill_decode(
        stream.tracked_prefill_side_booked(Arc::clone(&prefill), None),
        ProtoStream::Fanout(FanoutStream::new(Vec::new())),
        vec![None],
        false,
    )
    .await
    else {
        panic!("the prefill stream failed");
    };
    AttemptLedger::default().charge_pending(&failure);
    assert!(
        prefill.circuit_breaker_can_execute(),
        "the engine's own report on the prefill stream charges no breaker"
    );

    // The sequential shape drains the side in its execution stage; there
    // a streamed answer charges the report.
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&prefill).into(),
        runtime_type: RuntimeType::Vllm,
    };
    let request = ProtoGenerateRequest::Vllm(Box::default());
    for streaming in [false, true] {
        let (stream, _server) = scripted_stream(vec![complete(0, "error")], "0").await;
        let ledger = AttemptLedger::default();
        let drained = sequential_prefill_side(
            &PdSides::of(&workers, &ledger, &request, streaming),
            Box::pin(async move { Ok::<_, tonic::Status>(stream) }),
            PrefillLoadGuard::Unbounded {
                _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
            },
        )
        .await;
        assert!(drained.is_err(), "the sequential prefill drain failed");
        assert_eq!(
            prefill.circuit_breaker_can_execute(),
            !streaming,
            "the engine's own report on the sequential prefill drain charges no breaker \
                 unless the answer streams (streaming {streaming})"
        );
    }
}

/// A prefill stream that fails under its reader tells Grand Central
/// what the circuit breaker samples of it there, through the load its
/// reader holds. A collected answer does not charge the engine's own
/// report and tells nothing of it. A streamed answer charges it and
/// tells it. Both tell a failure that is not the engine's own report. A
/// stream read to its end tells nothing here: the prefill's good answer
/// was its dispatch's to tell.
#[tokio::test]
async fn a_prefill_stream_that_fails_under_its_reader_is_told_as_that_reader_samples_it() {
    const UNTOLD: &str = "completed Cancelled";
    const LOST: &str = "completed ServerError 503";
    /// What the stage hears of the end of a prefill load whose stream
    /// `reader` drains to `failure`, or to its end.
    async fn heard_under(reader: impl PrefillReader, failure: Option<tonic::Status>) -> String {
        let (heard, guard, end) = heard_request();
        drop(end);
        let load = PrefillLoadGuard::Unbounded { _guard: guard };
        let failed = failure.is_some();
        let mut stream = FailingStream(failure);
        let drained = drain_prefill(&mut stream, vec![Some(load)], false, reader, |_| {});
        assert_eq!(drained.await.is_err(), failed);
        let heard = heard.lock().expect("the stage heard");
        assert_eq!(heard[..2], ["issued", "dispatched Single"]);
        heard[2..].join(", ")
    }
    let own_report = || Some(tonic::Status::internal(ENGINE_ERROR_MESSAGE));
    let lost = || Some(tonic::Status::unavailable("the worker went away"));

    assert_eq!(heard_under(CollectedAnswer, own_report()).await, UNTOLD);
    let streamed = heard_under(StreamedAnswer, own_report()).await;
    assert_eq!(streamed, "completed ServerError 500");
    assert_eq!(heard_under(CollectedAnswer, lost()).await, LOST);
    assert_eq!(heard_under(StreamedAnswer, lost()).await, LOST);
    assert_eq!(heard_under(CollectedAnswer, None).await, UNTOLD);
    assert_eq!(heard_under(StreamedAnswer, None).await, UNTOLD);
}

/// A collected answer's failed prefill stream is one charge of its
/// request on the worker's breaker, however many attempts lost the
/// stream. Grand Central hears each attempt's failure: each attempt
/// is a placement of its own.
#[tokio::test]
async fn each_attempt_that_loses_its_prefill_stream_is_told_its_own_failure() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30001")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .build(),
    );
    let ledger = AttemptLedger::default();
    for _attempt in 0..2 {
        let (heard, guard, end) = heard_request();
        drop(end);
        let load = PrefillLoadGuard::Unbounded { _guard: guard };
        // The stream opens and ends UNAVAILABLE before any response.
        let (stream, _server) = scripted_stream(Vec::new(), "14").await;
        let Err(failure) = collect_prefill_decode(
            stream.tracked_prefill_side_booked(Arc::clone(&prefill), None),
            ProtoStream::Fanout(FanoutStream::new(Vec::new())),
            vec![Some(load)],
            false,
        )
        .await
        else {
            panic!("the prefill stream failed");
        };
        ledger.charge_pending(&failure);
        assert_eq!(
            heard.lock().expect("the stage heard")[2..],
            ["completed ServerError 503"],
            "each attempt's failure is heard"
        );
    }
    assert!(
        prefill.circuit_breaker_can_execute(),
        "one request charges the prefill worker once"
    );
}

/// A prefill message above the receive bound ends the sequential drain
/// as it ends the collector's: a 502 that is never replayed, since
/// another prefill worker's answer would be as large.
#[tokio::test]
async fn a_prefill_message_above_the_receive_bound_ends_the_sequential_drain_for_good() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30001")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&prefill).into(),
        runtime_type: RuntimeType::Vllm,
    };
    let request = ProtoGenerateRequest::Vllm(Box::default());
    // A finish reason of five million bytes: one message above the 4 MiB
    // the stream's decoder reads by default.
    let oversized = complete(0, &"e".repeat(5_000_000));
    let (stream, _server) = scripted_stream(vec![oversized], "0").await;
    let ledger = AttemptLedger::default();
    let Err(failure) = sequential_prefill_side(
        &PdSides::of(&workers, &ledger, &request, false),
        Box::pin(async move { Ok::<_, tonic::Status>(stream) }),
        PrefillLoadGuard::Unbounded {
            _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
        },
    )
    .await
    else {
        panic!("the drain met a message above the receive bound");
    };
    assert_eq!(failure.status(), StatusCode::BAD_GATEWAY);
    assert!(!is_retryable_response(&failure));
}

/// A collected stream's constraint refusal is a 400 in the worker's words, on any side.
#[tokio::test]
async fn a_collected_constraint_refusal_is_the_requests_400_in_the_workers_words() {
    let why = "Invalid structured outputs: Invalid range: minimum greater than maximum";
    let status = smg_grpc_client::constraint_refused_status(why);
    for side in [None, Some(PdSide::Prefill), Some(PdSide::Decode)] {
        let response = stream_failed(side, "Single", &status, None);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{side:?}");
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "unsupported_constraint",
            "{side:?}"
        );
        assert!(!is_retryable_response(&response), "{side:?}");
        let body = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .expect("body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(body["error"]["message"], why, "{side:?}");
    }
}

/// A constraint refusal on the sequential prefill drain is the request's 400, charging no breaker.
#[tokio::test]
async fn a_constraint_refusal_on_the_sequential_prefill_drain_is_the_requests_400() {
    let why = "Invalid structured outputs: Invalid range: minimum greater than maximum";
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30001")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
    );
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&prefill).into(),
        runtime_type: RuntimeType::Vllm,
    };
    let request = ProtoGenerateRequest::Vllm(Box::default());
    for streaming in [false, true] {
        let refusal = smg_grpc_client::constraint_refused_status(why);
        // The drain samples the breaker only for a status that has a sample:
        // a refusal has none. (A 400 is no breaker failure under the default
        // retryable codes, so the breaker's state alone would not show it.)
        assert_eq!(refusal.breaker_status(), None, "{streaming}");
        let (stream, _server) = status_stream(&refusal).await;
        let ledger = AttemptLedger::default();
        let Err(response) = sequential_prefill_side(
            &PdSides::of(&workers, &ledger, &request, streaming),
            Box::pin(async move { Ok::<_, tonic::Status>(stream) }),
            PrefillLoadGuard::Unbounded {
                _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
            },
        )
        .await
        else {
            panic!("the sequential prefill drain failed (streaming {streaming})");
        };
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{streaming}");
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "unsupported_constraint",
            "{streaming}"
        );
        assert!(!is_retryable_response(&response), "{streaming}");
        let body = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .expect("body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(body["error"]["message"], why, "{streaming}");
        assert!(prefill.circuit_breaker_can_execute(), "{streaming}");
    }
}

#[tokio::test]
async fn drain_prefill_accepts_exhausted_stream_with_released_guard() {
    // Sequential PD releases the prefill guard in the execution stage, so
    // the streaming layer receives an exhausted stream with `vec![None]`.
    let mut stream = ExhaustedStream;
    let completions = AtomicUsize::new(0);
    let result = drain_prefill(&mut stream, vec![None], true, StreamedAnswer, |_complete| {
        completions.fetch_add(1, Ordering::SeqCst);
    })
    .await;
    assert!(result.is_ok());
    assert_eq!(completions.load(Ordering::SeqCst), 0);
}

/// A prefill answer's prompt logprobs, scored once for the whole
/// request, land on every collected decode answer; a prefill that
/// scored nothing leaves the decode answers as the engine sent them.
#[test]
fn prefill_prompt_logprobs_land_on_every_decode_answer() {
    let prompt_logprobs = sglang::InputLogProbs {
        token_ids: vec![11, 12, 13],
        token_logprobs: vec![
            sglang::InputTokenLogProb { value: None },
            sglang::InputTokenLogProb { value: Some(-0.25) },
            sglang::InputTokenLogProb { value: Some(-1.5) },
        ],
        ..Default::default()
    };
    let prefill = [ProtoGenerateComplete::Sglang(sglang::GenerateComplete {
        input_logprobs: Some(prompt_logprobs.clone()),
        ..Default::default()
    })];
    let mut decodes: Vec<ProtoGenerateComplete> = (0..3)
        .map(|_| ProtoGenerateComplete::Sglang(sglang::GenerateComplete::default()))
        .collect();

    merge_prefill_logprobs(Vec::from(prefill), &mut decodes);

    for (position, decode) in decodes.iter().enumerate() {
        assert_eq!(
            decode.as_sglang().input_logprobs.as_ref(),
            Some(&prompt_logprobs),
            "decode answer {position}"
        );
    }

    let unscored = [ProtoGenerateComplete::Sglang(
        sglang::GenerateComplete::default(),
    )];
    let engine_sent = sglang::InputLogProbs {
        token_ids: vec![11],
        ..Default::default()
    };
    let mut untouched: Vec<ProtoGenerateComplete> = (0..2)
        .map(|_| {
            ProtoGenerateComplete::Sglang(sglang::GenerateComplete {
                input_logprobs: Some(engine_sent.clone()),
                ..Default::default()
            })
        })
        .collect();

    merge_prefill_logprobs(Vec::from(unscored), &mut untouched);

    for (position, decode) in untouched.iter().enumerate() {
        assert_eq!(
            decode.as_sglang().input_logprobs.as_ref(),
            Some(&engine_sent),
            "untouched decode answer {position}"
        );
    }
}

/// The last decode answer takes the prefill answer's prompt logprobs as
/// they are: its list keeps the heap address the prefill answer's had,
/// which a copy made while the original lives cannot. So the only answer
/// of a request costs no copy, and of several each other one takes a copy.
#[test]
fn the_last_decode_answer_takes_the_prefill_prompt_logprobs_without_a_copy() {
    let scored = |tokens: u32| {
        ProtoGenerateComplete::Sglang(sglang::GenerateComplete {
            input_logprobs: Some(sglang::InputLogProbs {
                token_ids: (0..tokens).collect(),
                token_logprobs: (0..tokens)
                    .map(|_| sglang::InputTokenLogProb { value: Some(-0.25) })
                    .collect(),
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    let ids_address = |answer: &ProtoGenerateComplete| {
        answer
            .as_sglang()
            .input_logprobs
            .as_ref()
            .map(|logprobs| logprobs.token_ids.as_ptr())
    };
    for answers in [1_usize, 3] {
        let prefill = vec![scored(64)];
        let prompt_logprobs = prefill
            .first()
            .and_then(|answer| answer.as_sglang().input_logprobs.clone());
        let address = prefill.first().and_then(ids_address);
        assert!(address.is_some(), "the prefill answer holds its list");
        let mut decodes: Vec<ProtoGenerateComplete> = (0..answers)
            .map(|_| ProtoGenerateComplete::Sglang(sglang::GenerateComplete::default()))
            .collect();

        merge_prefill_logprobs(prefill, &mut decodes);

        let moved: Vec<bool> = decodes
            .iter()
            .map(|decode| ids_address(decode) == address)
            .collect();
        let expected: Vec<bool> = (0..answers).map(|at| at + 1 == answers).collect();
        assert_eq!(
            moved, expected,
            "which of {answers} decode answers hold the prefill answer's list"
        );
        for decode in &decodes {
            assert_eq!(decode.as_sglang().input_logprobs, prompt_logprobs);
        }
    }
}

/// Whatever the two sides hold, the merge leaves the decode answers the
/// copying merge left: the first prefill answer alone gives, an answer of
/// another engine's variant neither gives nor takes, and a prefill that
/// scored nothing leaves what the engine sent.
#[test]
fn the_merge_reads_every_shape_as_the_copying_merge() {
    fn copying_merge(prefill: &[ProtoGenerateComplete], decodes: &mut [ProtoGenerateComplete]) {
        if let Some(ProtoGenerateComplete::Sglang(first)) = prefill.first() {
            if let Some(prompt_logprobs) = &first.input_logprobs {
                for decode in decodes.iter_mut() {
                    if let ProtoGenerateComplete::Sglang(answer) = decode {
                        answer.input_logprobs = Some(prompt_logprobs.clone());
                    }
                }
            }
        }
    }
    fn same(ours: &ProtoGenerateComplete, theirs: &ProtoGenerateComplete) -> bool {
        match (ours, theirs) {
            (ProtoGenerateComplete::Sglang(a), ProtoGenerateComplete::Sglang(b)) => a == b,
            (ProtoGenerateComplete::TokenSpeed(a), ProtoGenerateComplete::TokenSpeed(b)) => a == b,
            _ => false,
        }
    }
    fn all_same(ours: &[ProtoGenerateComplete], theirs: &[ProtoGenerateComplete]) -> bool {
        ours.len() == theirs.len() && ours.iter().zip(theirs).all(|(a, b)| same(a, b))
    }
    let scored = |first_id: u32| {
        ProtoGenerateComplete::Sglang(sglang::GenerateComplete {
            input_logprobs: Some(sglang::InputLogProbs {
                token_ids: vec![first_id, 12],
                token_logprobs: vec![
                    sglang::InputTokenLogProb { value: None },
                    sglang::InputTokenLogProb { value: Some(-0.25) },
                ],
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    let unscored = || ProtoGenerateComplete::Sglang(sglang::GenerateComplete::default());
    let other = || ProtoGenerateComplete::TokenSpeed(tokenspeed::GenerateComplete::default());
    let prefills = [
        vec![],
        vec![scored(11)],
        vec![unscored()],
        vec![other()],
        vec![unscored(), scored(11)],
        vec![scored(11), scored(21)],
        vec![other(), scored(11)],
    ];
    let decodes = [
        vec![],
        vec![unscored()],
        vec![scored(31)],
        vec![other()],
        vec![unscored(), other()],
        vec![other(), scored(31), unscored()],
        vec![unscored(), scored(31), other(), other()],
    ];
    let mut given = 0;
    for (prefill_shape, prefill) in prefills.iter().enumerate() {
        for (decode_shape, sent) in decodes.iter().enumerate() {
            let mut expected = sent.clone();
            copying_merge(prefill, &mut expected);
            let mut merged = sent.clone();

            merge_prefill_logprobs(prefill.clone(), &mut merged);

            assert!(
                all_same(&merged, &expected),
                "prefill shape {prefill_shape}, decode shape {decode_shape}"
            );
            given += usize::from(!all_same(&merged, sent));
        }
    }
    assert_eq!(
        given, 10,
        "two prefill shapes give, each to the five decode shapes that take"
    );
}
