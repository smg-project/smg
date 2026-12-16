//! Shared mock engine and stream fixtures for end-to-end wire tests.

use std::{path::Path, time::Duration};

use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, sglang_ready_response, MockEngine},
    protocol::{
        handshake::EngineCoreReadyResponse, vllm::structured_outputs::StructuredOutputBackend,
    },
    EngineId,
};
use openai_protocol::worker::RuntimeType;
use smg_grpc_client::vllm_proto as vllm;
use tempfile::TempDir;

use crate::{
    client::ZmqEngineClient,
    eos::EosTokenIds,
    stream::ZmqGenerateStream,
    structured_outputs::{
        ConstraintKinds, StructuredOutputsBackendConfig, StructuredOutputsSupport,
    },
};

/// Unsorted keys expose wires that sort schema properties.
pub(crate) const ANSWER_SCHEMA: &str = r#"{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta","alpha"]}"#;

/// The gateway's tag for [`ANSWER_SCHEMA`] alone with a whitespace bound.
pub(crate) fn answer_tag() -> String {
    format!(
        r#"{{"format":{{"type":"json_schema","json_schema":{ANSWER_SCHEMA},"max_whitespace_cnt":32}}}}"#
    )
}

/// A forced call to one tool with parameters between the template tags.
pub(crate) fn call_tag() -> String {
    format!(
        r#"{{"format":{{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[{{"begin":"<tool_call>","content":{{"type":"json_schema","json_schema":{ANSWER_SCHEMA}}},"end":"</tool_call>"}}],"at_least_one":true}}}}"#
    )
}

/// Guidance spells a forced call with `structures` and `triggers`, here accepting any JSON object.
pub(crate) fn structures_call_tag() -> String {
    serde_json::json!({"type": "structural_tag",
        "structures": [{"begin": "<tool_call>", "schema": {"type": "object"},
                        "end": "</tool_call>"}],
        "triggers": ["<tool_call>"]})
    .to_string()
}

/// Guidance supports all kinds in this fixture but expects a different tag format.
pub(crate) fn pinned_other_backend() -> StructuredOutputsSupport {
    StructuredOutputsSupport::new(
        StructuredOutputsBackendConfig::Pinned(StructuredOutputBackend::Guidance),
        ConstraintKinds::ALL,
    )
}

/// [`connected_pair_declaring_in`] with the default mock handshake and no EOS IDs.
pub(crate) async fn connected_pair_in(
    dir: &Path,
    runtime: RuntimeType,
) -> (ZmqEngineClient, MockEngine) {
    connected_pair_declaring_in(
        dir,
        runtime,
        default_ready_response(),
        EosTokenIds::default(),
    )
    .await
}

/// One rank for model `m` over three IPC sockets under `dir`, with a ten-second connect timeout.
/// The client starts with `eos`. For SGLang, if `ready` lacks the `sglang-` version prefix,
/// supply the plugin version and missing layouts that the default mock omits.
pub(crate) async fn connected_pair_declaring_in(
    dir: &Path,
    runtime: RuntimeType,
    mut ready: EngineCoreReadyResponse,
    eos: EosTokenIds,
) -> (ZmqEngineClient, MockEngine) {
    if runtime == RuntimeType::Sglang && !ready.vllm_version.starts_with("sglang-") {
        let plugin = sglang_ready_response();
        ready.vllm_version = plugin.vllm_version;
        for (name, fields) in plugin.positional_layouts {
            ready.positional_layouts.entry(name).or_insert(fields);
        }
    }
    let ep = |name: &str| format!("ipc://{}", dir.join(name).display());
    let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &handshake,
            &input,
            &output,
            1,
            "m".to_string(),
            eos,
            runtime,
            Duration::from_secs(10)
        ),
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
    );
    (
        client.expect("adapter connect"),
        engine.expect("mock engine"),
    )
}

/// Like [`connected_pair_in`]. Keep the returned temporary directory alive until the sockets close.
pub(crate) async fn connected_pair(runtime: RuntimeType) -> (ZmqEngineClient, MockEngine, TempDir) {
    connected_pair_declaring(runtime, default_ready_response()).await
}

/// Like [`connected_pair`], with the handshake rules of [`connected_pair_declaring_in`].
pub(crate) async fn connected_pair_declaring(
    runtime: RuntimeType,
    ready: EngineCoreReadyResponse,
) -> (ZmqEngineClient, MockEngine, TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let (client, engine) =
        connected_pair_declaring_in(dir.path(), runtime, ready, EosTokenIds::default()).await;
    (client, engine, dir)
}

/// The finish tick adds a token, so its chunk precedes `Complete`. The non-streaming renderer
/// reads only `Complete` and needs cumulative logprobs aligned with `output_ids`.
/// Return the first chunk for wire-specific assertions.
pub(crate) async fn two_logprob_chunks_then_the_complete(
    stream: &mut ZmqGenerateStream,
) -> vllm::GenerateStreamChunk {
    let first = stream.next().await.expect("chunk item").expect("chunk ok");
    let first = match first.response {
        Some(vllm::generate_response::Response::Chunk(chunk)) => chunk,
        other => panic!("expected chunk, got {other:?}"),
    };
    assert_eq!(first.token_ids, vec![10]);
    let logprobs = first.output_logprobs.as_ref().expect("chunk logprobs");
    assert_eq!(logprobs.token_logprobs, vec![-0.5]);
    assert_eq!(logprobs.token_ids, vec![10]);

    let second = stream.next().await.expect("chunk item").expect("chunk ok");
    match second.response {
        Some(vllm::generate_response::Response::Chunk(chunk)) => {
            assert_eq!(chunk.token_ids, vec![11]);
            let logprobs = chunk.output_logprobs.expect("chunk logprobs");
            assert_eq!(logprobs.token_logprobs, vec![-1.25]);
            assert_eq!(logprobs.token_ids, vec![11]);
        }
        other => panic!("expected chunk, got {other:?}"),
    }

    let third = stream
        .next()
        .await
        .expect("complete item")
        .expect("complete ok");
    match third.response {
        Some(vllm::generate_response::Response::Complete(complete)) => {
            assert_eq!(complete.output_ids, vec![10, 11]);
            assert_eq!(complete.finish_reason, "length");
            assert_eq!(complete.completion_tokens, 2);
            let logprobs = complete.output_logprobs.expect("complete logprobs");
            assert_eq!(logprobs.token_logprobs, vec![-0.5, -1.25]);
            assert_eq!(logprobs.token_ids, vec![10, 11]);
        }
        other => panic!("expected complete, got {other:?}"),
    }
    assert!(stream.next().await.is_none());
    first
}
