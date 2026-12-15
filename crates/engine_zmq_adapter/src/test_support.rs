//! Test support shared by the engine modules' tests: one connected client and
//! the mock engine behind it, over a throwaway ipc endpoint triple, and the
//! stream read the typed wires' end-to-end tests share.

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

/// A JSON answer's schema with its keys out of alphabet order: a wire that
/// writes them back sorted is caught.
pub(crate) const ANSWER_SCHEMA: &str = r#"{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta","alpha"]}"#;

/// [`ANSWER_SCHEMA`] as the structural tag a gateway spells for it: the
/// schema node alone, under a bound on its white space.
pub(crate) fn answer_tag() -> String {
    format!(
        r#"{{"format":{{"type":"json_schema","json_schema":{ANSWER_SCHEMA},"max_whitespace_cnt":32}}}}"#
    )
}

/// A forced call's structural tag: one tool, its parameters between the
/// template's tags.
pub(crate) fn call_tag() -> String {
    format!(
        r#"{{"format":{{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[{{"begin":"<tool_call>","content":{{"type":"json_schema","json_schema":{ANSWER_SCHEMA}}},"end":"</tool_call>"}}],"at_least_one":true}}}}"#
    )
}

/// A forced call as a tag by its `structures` and `triggers`, the spelling
/// the guidance backend reads: one tool, any JSON object between the
/// template's tags.
pub(crate) fn structures_call_tag() -> String {
    serde_json::json!({"type": "structural_tag",
        "structures": [{"begin": "<tool_call>", "schema": {"type": "object"},
                        "end": "</tool_call>"}],
        "triggers": ["<tool_call>"]})
    .to_string()
}

/// An engine whose grammar backend is pinned to another name than the one
/// structural tags are spelled for, compiling every kind.
pub(crate) fn pinned_other_backend() -> StructuredOutputsSupport {
    StructuredOutputsSupport::new(
        StructuredOutputsBackendConfig::Pinned(StructuredOutputBackend::Guidance),
        ConstraintKinds::ALL,
    )
}

/// A connected client of `runtime`'s dialect and the mock engine behind it,
/// joined over the three ipc endpoints `hs.sock`, `in.sock` and `out.sock`
/// under `dir`: one engine rank, model `m`, no EOS ids, a ten-second connect
/// timeout. The prologue every end-to-end test of the engine modules opened
/// with.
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

/// [`connected_pair_in`] with the mock engine answering the handshake with
/// `ready` (an engine that declares an output layout, a window, ...) and the
/// client holding `eos` from its connect.
pub(crate) async fn connected_pair_declaring_in(
    dir: &Path,
    runtime: RuntimeType,
    mut ready: EngineCoreReadyResponse,
    eos: EosTokenIds,
) -> (ZmqEngineClient, MockEngine) {
    // An SGLang plugin reports its release and declares the structs it
    // decodes; the mock's default names neither.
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

/// [`connected_pair_in`] over a fresh temporary directory, returned so it
/// outlives the sockets for the test's duration.
pub(crate) async fn connected_pair(runtime: RuntimeType) -> (ZmqEngineClient, MockEngine, TempDir) {
    connected_pair_declaring(runtime, default_ready_response()).await
}

/// [`connected_pair`] with the mock engine answering the handshake with `ready`.
pub(crate) async fn connected_pair_declaring(
    runtime: RuntimeType,
    ready: EngineCoreReadyResponse,
) -> (ZmqEngineClient, MockEngine, TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let (client, engine) =
        connected_pair_declaring_in(dir.path(), runtime, ready, EosTokenIds::default()).await;
    (client, engine, dir)
}

/// The stream of a two-token generation with sampled-token logprobs, as the
/// typed wires' end-to-end tests read it: a chunk per token (10 at -0.5, then
/// 11 at -1.25: the finish tick carried a new token, so its delta is emitted
/// as a chunk before the terminal item), then the `Complete` with the
/// cumulative ids and logprobs parallel to `output_ids` (the non-streaming
/// renderer reads only the `Complete`), the `length` finish and two completion
/// tokens, and nothing after it. Returns the first chunk for the wire's own
/// claims on it.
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
