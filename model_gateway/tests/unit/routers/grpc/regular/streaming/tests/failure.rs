use std::{net::TcpListener, time::Instant};

use smg_grpc_client::vllm_engine::proto;
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    test_support::{no_health_check, RefusedAddress},
};

use super::{
    super::*,
    eof::{chat_spec, chunk, complete, runtime, scripted_stream, CharacterTokenizer},
};
use crate::{
    observability::metrics::test_support::render_with_recorder,
    routers::grpc::{
        backend_client::BasicWorkerBuilder,
        context::WorkerSelection,
        proto_wrapper::ENGINE_ERROR_MESSAGE,
        utils::{stream_failure::UpstreamStream, StreamFailure, StreamSource},
    },
};

const REQUEST_ID: &str = "chatcmpl-failure";
const PREFILL_URL: &str = "grpc://prefill-1:30000";
const DECODE_URL: &str = "grpc://decode-1:30000";
const LOOPBACK_PREFILL_URL: &str = "grpc://127.0.0.1:30000";

fn processor() -> StreamingProcessor {
    StreamingProcessor::new(metrics_labels::BACKEND_PD)
}

fn dispatch() -> context::DispatchMetadata {
    context::DispatchMetadata {
        request_id: REQUEST_ID.to_string(),
        model: "failure-test".to_string(),
        created: 1,
        weight_version: None,
        selection: None,
        span: Span::none(),
    }
}

fn worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .health_config(no_health_check())
            .build(),
    )
}

fn pd_source() -> StreamSource {
    pd_source_with(worker(PREFILL_URL))
}

fn pd_source_with(prefill: Arc<dyn Worker>) -> StreamSource {
    let selection = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill,
        decode: worker(DECODE_URL).into(),
        runtime_type: Default::default(),
    };
    StreamSource::new(Some(&selection), &dispatch(), metrics_labels::ENDPOINT_CHAT)
        .with_backend(metrics_labels::BACKEND_PD)
}

fn loopback_prefill(bootstrap_port: u16) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(LOOPBACK_PREFILL_URL)
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(bootstrap_port))
            .health_config(no_health_check())
            .build(),
    )
}

fn decode_leg_failed_before_its_first_token(rt: &tokio::runtime::Runtime) -> StreamFailure {
    let failure = rt.block_on(stream_pd(
        vec![complete(0, "stop")],
        "0",
        vec![complete(0, "error")],
    ));
    assert!(
        matches!(
            &failure,
            StreamFailure::Upstream {
                stream: UpstreamStream::Answer,
                completion_tokens: 0,
                ..
            }
        ),
        "{failure:?}"
    );
    failure
}

fn client_error_event(
    rt: &tokio::runtime::Runtime,
    failure: &StreamFailure,
    source: &StreamSource,
) -> (Value, String) {
    let (tx, mut rx) = sse_channel();
    let rendered =
        render_with_recorder(|| rt.block_on(utils::send_stream_failure(&tx, failure, source)));
    drop(tx);
    let frame = rt
        .block_on(rx.recv())
        .expect("the error event")
        .expect("a frame");
    let frame = String::from_utf8(frame.to_vec()).expect("utf-8");
    let event = serde_json::from_str(frame.trim_start_matches("data: ").trim())
        .unwrap_or_else(|e| panic!("{e}: {frame}"));
    (event, rendered)
}

fn series<'a>(rendered: &'a str, family: &str, labels: &[&str]) -> Option<&'a str> {
    rendered.lines().find(|line| {
        line.starts_with(&format!("{family}{{")) && labels.iter().all(|label| line.contains(label))
    })
}

async fn stream_pd(
    prefill: Vec<proto::GenerateResponse>,
    prefill_status: &'static str,
    decode: Vec<proto::GenerateResponse>,
) -> StreamFailure {
    let (prefill, prefill_server) = scripted_stream(prefill, prefill_status).await;
    let (decode, decode_server) = scripted_stream(decode, "0").await;
    let (tx, rx) = sse_channel();
    let result = processor()
        .process_prefill_decode_streaming_chunks(
            prefill,
            decode,
            &dispatch(),
            Arc::new(CharacterTokenizer::default()),
            false,
            &mut chat_spec(false),
            &tx,
            context::PdTiming {
                prefill_start: Instant::now(),
                decode_sent: Instant::now(),
                runtime: "test",
            },
            None,
            vec![None],
            None,
        )
        .await;
    drop(tx);
    drop(rx);
    prefill_server.abort();
    decode_server.abort();
    result.expect_err("the stream failed")
}

fn the_warn(lines: &[&str], needles: &[&str]) -> Result<(), String> {
    let line = lines
        .iter()
        .find(|line| line.contains("Stream ended by the engine before completion"))
        .ok_or_else(|| "no WARN for the failed stream".to_string())?;
    for needle in needles {
        if !line.contains(needle) {
            return Err(format!("{needle:?} missing from the WARN: {line}"));
        }
    }
    Ok(())
}

#[test]
fn a_decode_side_the_engine_fails_is_an_engine_error_of_the_decode_worker() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let failure = runtime().block_on(stream_pd(
        vec![complete(0, "stop")],
        "0",
        vec![chunk(0, "a"), complete(0, "error")],
    ));
    assert!(
        matches!(
            &failure,
            StreamFailure::Upstream {
                stream: UpstreamStream::Answer,
                completion_tokens: 1,
                ..
            }
        ),
        "{failure:?}"
    );
    assert_eq!(
        failure.to_string(),
        format!("Stream error: {ENGINE_ERROR_MESSAGE}"),
        "the client's error event carries the engine's failure, as before"
    );
    let rendered = render_with_recorder(|| pd_source().account(&failure));
    assert!(
        series(
            &rendered,
            "smg_router_request_errors_total",
            &[
                r#"backend_type="pd""#,
                r#"endpoint="chat""#,
                r#"error_type="engine_error""#,
                r#"reason="engine_error""#,
                r#"model="failure-test""#,
            ],
        )
        .is_some_and(|line| line.ends_with(" 1")),
        "the request's outcome is one engine_error:\n{rendered}"
    );
    assert!(
        series(
            &rendered,
            "smg_worker_errors_total",
            &[r#"worker_type="decode""#, r#"error_type="engine_error""#],
        )
        .is_some_and(|line| line.ends_with(" 1")),
        "the decode side carries the failure:\n{rendered}"
    );
    assert!(
        series(
            &rendered,
            "smg_worker_errors_total",
            &[r#"worker_type="prefill""#]
        )
        .is_none(),
        "the prefill side, which completed, is not blamed:\n{rendered}"
    );
    logs.assert(|lines: &[&str]| {
        the_warn(
            lines,
            &[
                "WARN",
                REQUEST_ID,
                DECODE_URL,
                r#"worker_type="decode""#,
                r#"error_type="engine_error""#,
                "completion_tokens=1",
                ENGINE_ERROR_MESSAGE,
            ],
        )
    });
}

#[test]
fn a_decode_leg_failed_before_its_first_token_names_the_pairs_dead_bootstrap_port() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let refused = RefusedAddress::reserve();
    let port = refused.port();
    let source = pd_source_with(loopback_prefill(port));
    let rt = runtime();
    let failure = decode_leg_failed_before_its_first_token(&rt);
    let (event, rendered) = client_error_event(&rt, &failure, &source);
    assert_eq!(event["error"]["type"], "stream_error", "{event}");
    let message = event["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.starts_with(&format!(
            "Stream error: {ENGINE_ERROR_MESSAGE}; the prefill side's bootstrap port did not \
             accept a connection ("
        )) && message.ends_with("), so the sides could not rendezvous"),
        "{message}"
    );
    assert!(
        !message.contains("127.0.0.1"),
        "the port's address is the log line's, not the client's: {message}"
    );
    assert!(
        series(
            &rendered,
            "smg_pd_rendezvous_failures_total",
            &[r#"leg="prefill""#, r#"phase="request""#],
        )
        .is_some_and(|line| line.ends_with(" 1")),
        "the dead port is counted under the request phase:\n{rendered}"
    );
    assert!(
        series(
            &rendered,
            "smg_router_request_errors_total",
            &[r#"backend_type="pd""#, r#"error_type="engine_error""#],
        )
        .is_some_and(|line| line.ends_with(" 1")),
        "the request's outcome stays one engine_error:\n{rendered}"
    );
    assert!(
        series(
            &rendered,
            "smg_worker_errors_total",
            &[r#"worker_type="decode""#, r#"error_type="engine_error""#],
        )
        .is_some_and(|line| line.ends_with(" 1")),
        "the decode side carries the failure:\n{rendered}"
    );
    let port_field = format!("bootstrap_port={port}");
    logs.assert(|lines: &[&str]| {
        the_warn(
            lines,
            &[
                "WARN",
                REQUEST_ID,
                DECODE_URL,
                LOOPBACK_PREFILL_URL,
                r#"worker_type="decode""#,
                r#"error_type="engine_error""#,
                r#"bootstrap_host="127.0.0.1""#,
                port_field.as_str(),
                r#"bootstrap_port_source="registered""#,
                "probe_error=",
                "could not rendezvous",
            ],
        )
    });
}

#[test]
fn a_decode_leg_failed_behind_a_live_bootstrap_port_keeps_the_engines_report() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("address").port();
    let source = pd_source_with(loopback_prefill(port));
    let rt = runtime();
    let failure = decode_leg_failed_before_its_first_token(&rt);
    let (event, rendered) = client_error_event(&rt, &failure, &source);
    assert_eq!(event["error"]["type"], "stream_error", "{event}");
    assert_eq!(
        event["error"]["message"],
        format!("Stream error: {ENGINE_ERROR_MESSAGE}"),
        "{event}"
    );
    assert!(
        !rendered.contains(r#"phase="request""#),
        "nothing is counted under the request phase:\n{rendered}"
    );
}

#[test]
fn a_prefill_side_lost_before_its_completion_is_a_backend_error_of_the_prefill_worker() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let failure = runtime().block_on(stream_pd(
        vec![],
        "14",
        vec![chunk(0, "a"), complete(0, "stop")],
    ));
    assert!(
        matches!(
            &failure,
            StreamFailure::Upstream {
                stream: UpstreamStream::Prefill,
                completion_tokens: 0,
                ..
            }
        ),
        "{failure:?}"
    );
    assert!(
        failure.to_string().starts_with("Prefill stream error: "),
        "{failure}"
    );
    let rendered = render_with_recorder(|| pd_source().account(&failure));
    assert!(
        series(
            &rendered,
            "smg_worker_errors_total",
            &[r#"worker_type="prefill""#, r#"error_type="backend_error""#],
        )
        .is_some_and(|line| line.ends_with(" 1")),
        "the prefill side carries the failure as a backend error:\n{rendered}"
    );
    assert!(
        series(
            &rendered,
            "smg_worker_errors_total",
            &[r#"worker_type="decode""#]
        )
        .is_none(),
        "the decode side is not blamed:\n{rendered}"
    );
    assert!(
        series(
            &rendered,
            "smg_router_request_errors_total",
            &[r#"backend_type="pd""#, r#"error_type="backend_error""#],
        )
        .is_some_and(|line| line.ends_with(" 1")),
        "the request's outcome is one backend_error:\n{rendered}"
    );
    logs.assert(|lines: &[&str]| {
        the_warn(
            lines,
            &[
                "WARN",
                REQUEST_ID,
                PREFILL_URL,
                r#"worker_type="prefill""#,
                r#"error_type="backend_error""#,
            ],
        )
    });
}
